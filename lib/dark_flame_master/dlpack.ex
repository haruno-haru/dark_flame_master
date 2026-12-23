defmodule DarkFlameMaster.DLPack do
  @moduledoc """
  Zero-copy tensor exchange using the official DLPack v0.8 (`DLManagedTensor`) and
  v1.0 (`DLManagedTensorVersioned`) C ABI.

  `DarkFlameMaster.DLPack` enables memory-safe, lifetime-managed zero-copy interop
  between `DarkFlameMaster` tensors (CPU and GPU) and external C, C++, Rust, Python,
  NumPy, PyTorch, JAX, or MLX runtimes within the same OS process.

  ## Honest Device Mapping

    * CPU tensors (`DarkFlameMaster.Backend` `device: :cpu` or `Nx.BinaryBackend`) export
      as `kDLCPU (1)`, pinning the backing binary in an isolated `ErlNifEnv` until the
      consumer invokes `deleter`.
    * Host-wrapped unified-memory GPU tensors (Apple Silicon Metal) export as
      `kDLCPU (1)` pointing at the shared physical virtual address, enabling genuine
      zero-copy RAM sharing with CPU/unified consumers without mislabeling a raw pointer
      as `kDLMetal (8)` (which expects an `id<MTLBuffer>` handle).
    * CUDA (including unified-memory CUDA SoCs) and ROCm GPU tensors export as
      `kDLCUDA (2)` and `kDLROCM (10)` with their real device pointer
      (`CUdeviceptr` / `hipDeviceptr_t`) and `device_id`.

  ## Ownership & Lifetime

  Every capsule returned by `to_dlpack/2` enforces atomic single-consumer ownership:

    * Passing a capsule to `from_dlpack/2` transfers ownership atomically to the imported
      tensor (a second consume returns `{:error, :already_consumed}`).
    * If a capsule is never consumed and gets garbage-collected by the BEAM, its resource
      destructor invokes `deleter` automatically with zero memory leaks.
    * When handing a capsule's C pointer to an external FFI consumer that takes ownership
      (will invoke `deleter`), use `take_capsule_address/1` (or `capsule_address/1`
      followed by `mark_consumed/1` once accepted) so BEAM GC never double-deletes.
  """

  alias DarkFlameMaster.{Backend, GPU, NIF, Types}
  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Tensor, as: T

  @type capsule :: reference()

  @dl_cpu 1
  @dl_cuda 2
  @dl_metal 8
  @dl_rocm 10

  @dl_int 0
  @dl_uint 1
  @dl_float 2
  @dl_bfloat 4
  @dl_complex 5
  @dl_f8_e4m3fn 10
  @dl_f8_e5m2 12

  @doc """
  Exports an `Nx.Tensor` (`DarkFlameMaster.Backend` CPU/GPU or `Nx.BinaryBackend`)
  as a lifetime-managed DLPack capsule.

  ## Options

    * `:sync` - synchronize pending GPU writes on the producer stream before exporting
      (default `true`; ignored for CPU tensors)
    * `:version` - `:v0` (default, `DLManagedTensor`) or `:v1` (`DLManagedTensorVersioned`,
      DLPack 1.0 with `DLPACK_FLAG_BITMASK_READ_ONLY` set because Elixir tensors are immutable)
  """
  @spec to_dlpack(Nx.Tensor.t(), keyword()) :: {:ok, capsule()} | {:error, term()}
  def to_dlpack(%T{} = tensor, opts \\ []) when is_list(opts) do
    with {:ok, sync?, versioned?} <- validate_export_opts(opts),
         {:ok, type_code, bits} <- nx_type_to_dlpack(tensor.type) do
      case tensor.data do
        %Backend{device: :cpu, ref: bin} when is_binary(bin) ->
          NIF.dlpack_from_cpu_binary(bin, type_code, bits, tensor.shape, versioned?)

        %Nx.BinaryBackend{state: bin} when is_binary(bin) ->
          NIF.dlpack_from_cpu_binary(bin, type_code, bits, tensor.shape, versioned?)

        %Backend{device: :gpu, ref: ref} when is_reference(ref) ->
          NIF.dlpack_from_gpu(ref, type_code, bits, tensor.shape, sync?, versioned?)

        %{__struct__: mod} ->
          {:error, {:unsupported_backend, mod}}
      end
    end
  end

  @doc """
  Same as `to_dlpack/2`, raising on error.
  """
  @spec to_dlpack!(Nx.Tensor.t(), keyword()) :: capsule()
  def to_dlpack!(%T{} = tensor, opts \\ []) do
    case to_dlpack(tensor, opts) do
      {:ok, capsule} -> capsule
      {:error, reason} -> raise_dlpack_error!(:to_dlpack, reason)
    end
  end

  @doc """
  Imports a tensor from a DLPack capsule (returned by `to_dlpack/2`) or a raw
  C `DLManagedTensor*` / `DLManagedTensorVersioned*` integer address.

  Performs zero-copy import by default; every copying fallback is strictly opt-in.

  ## Options

    * `:device` - target device: `:auto` (default: `kDLCPU` -> `:cpu`,
      `kDLCUDA`/`kDLROCM` -> `:gpu`), `:cpu`, or `:gpu`
    * `:device_id` - target GPU device index (`nil` inherits source device ID or `0`)
    * `:copy_if_unaligned` - when importing `kDLCPU` onto a host-wrapped Metal GPU
      and the pointer is not page-aligned (16 KiB on Apple Silicon), copy into a
      DFM-owned buffer instead of returning `{:error, {:unaligned_pointer, page_size}}`
      (default `false`)
    * `:copy_if_strided` - when importing a non-contiguous `kDLCPU` tensor, copy into a
      contiguous buffer instead of returning `{:error, :non_contiguous}` (default `false`)
    * `:copy_if_host` - when importing `kDLCPU` onto a GPU without host-pointer wrapping
      (CUDA, including CUDA UMA, and ROCm), upload into a DFM-owned GPU buffer instead of
      returning `{:error, :host_to_discrete_copy_required}` (default `false`)
    * `:version` - `:v0` (default) or `:v1` when importing a raw integer pointer address;
      ignored for BEAM capsules which carry their own version tag
    * `:names` - optional list of Nx axis names matching the tensor rank

  ## Raw Pointer Ownership Caveat

  When importing a raw `DLManagedTensor*` integer address (rather than a BEAM capsule
  from `to_dlpack/2`), ownership transfers only once `from_dlpack/2` returns `{:ok, tensor}`.
  If the calling BEAM process is brutally killed (`:kill`) mid-call before a GPU import
  reaches the device worker, BEAM has no capsule destructor to invoke `deleter` automatically,
  so callers passing raw pointers should ensure the calling process remains alive until
  `from_dlpack/2` returns.
  """
  @spec from_dlpack(capsule() | pos_integer(), keyword()) ::
          {:ok, Nx.Tensor.t()} | {:error, term()}
  def from_dlpack(capsule_or_ptr, opts \\ [])
      when (is_reference(capsule_or_ptr) or (is_integer(capsule_or_ptr) and capsule_or_ptr >= 0)) and
             is_list(opts) do
    with :ok <- validate_capsule_or_ptr(capsule_or_ptr),
         {:ok, cfg} <- validate_import_opts(opts),
         {:ok, info} <- NIF.dlpack_inspect(capsule_or_ptr, cfg.versioned),
         {:ok, nx_type} <- dlpack_to_nx_type(info.dtype_code, info.dtype_bits, info.dtype_lanes),
         {:ok, names} <- resolve_names(cfg.names, info.ndim),
         {:ok, target} <- resolve_import_target(info, cfg) do
      do_import(capsule_or_ptr, info, nx_type, names, target, cfg)
    end
  end

  @doc """
  Same as `from_dlpack/2`, raising on error.
  """
  @spec from_dlpack!(capsule() | pos_integer(), keyword()) :: Nx.Tensor.t()
  def from_dlpack!(capsule_or_ptr, opts \\ []) do
    case from_dlpack(capsule_or_ptr, opts) do
      {:ok, tensor} -> tensor
      {:error, reason} -> raise_dlpack_error!(:from_dlpack, reason)
    end
  end

  @doc """
  Returns the raw C pointer address (`DLManagedTensor*` or `DLManagedTensorVersioned*`)
  held by an unconsumed DLPack capsule without transferring ownership.

  Returns `{:error, :already_consumed}` if the capsule has already been consumed.
  If an external FFI consumer takes ownership of the pointer (and will call `deleter`),
  use `take_capsule_address/1` or call `mark_consumed/1` to prevent a double-delete on GC.
  """
  @spec capsule_address(capsule()) :: {:ok, pos_integer()} | {:error, :already_consumed}
  def capsule_address(capsule) when is_reference(capsule) do
    NIF.dlpack_capsule_address(capsule)
  end

  @doc """
  Atomically transfers ownership of the capsule's raw C pointer (`DLManagedTensor*` or
  `DLManagedTensorVersioned*`) to an external FFI consumer and marks the capsule consumed.

  After a successful call, BEAM GC will NOT invoke `deleter`; the external consumer is
  solely responsible for invoking `deleter` once finished.
  """
  @spec take_capsule_address(capsule()) :: {:ok, pos_integer()} | {:error, :already_consumed}
  def take_capsule_address(capsule) when is_reference(capsule) do
    NIF.dlpack_capsule_take(capsule)
  end

  @doc """
  Marks an unconsumed capsule as consumed after an external FFI consumer has accepted
  ownership of the `DLManagedTensor*` obtained from `capsule_address/1`.
  """
  @spec mark_consumed(capsule()) :: :ok | {:error, :already_consumed}
  def mark_consumed(capsule) when is_reference(capsule) do
    NIF.dlpack_capsule_mark_consumed(capsule)
  end

  @doc """
  Returns `true` if the capsule has already been consumed (or is currently being consumed),
  `false` otherwise.
  """
  @spec consumed?(capsule()) :: boolean()
  def consumed?(capsule) when is_reference(capsule) do
    NIF.dlpack_capsule_consumed(capsule)
  end

  @doc """
  Inspects DLPack metadata (`device_type`, `device_id`, `ndim`, `shape`, `dtype`,
  `byte_offset`, `contiguous`, `version`) without consuming the capsule.
  """
  @spec inspect_capsule(capsule() | pos_integer(), keyword()) ::
          {:ok, map()} | {:error, term()}
  def inspect_capsule(capsule_or_ptr, opts \\ [])
      when (is_reference(capsule_or_ptr) or (is_integer(capsule_or_ptr) and capsule_or_ptr >= 0)) and
             is_list(opts) do
    with :ok <- validate_capsule_or_ptr(capsule_or_ptr),
         {:ok, versioned?} <- validate_inspect_opts(opts),
         {:ok, info} <- NIF.dlpack_inspect(capsule_or_ptr, versioned?),
         {:ok, nx_type} <- dlpack_to_nx_type(info.dtype_code, info.dtype_bits, info.dtype_lanes) do
      {:ok, Map.put(info, :type, nx_type)}
    end
  end

  ## Private Helpers

  defp do_import(cap_or_ptr, info, _nx_type, names, :cpu, cfg) do
    res =
      cond do
        info.contiguous ->
          NIF.dlpack_import_cpu(cap_or_ptr, cfg.versioned, false)

        cfg.copy_if_strided ->
          NIF.dlpack_import_cpu_strided(cap_or_ptr, cfg.versioned, true)

        true ->
          {:error, :non_contiguous}
      end

    case res do
      {:ok, bin, shape, code, bits} ->
        with {:ok, final_type} <- dlpack_to_nx_type(code, bits, 1) do
          build_tensor(final_type, shape, names, %Backend{
            ref: bin,
            device: :cpu,
            device_id: nil
          })
        end

      {:error, _} = err ->
        err
    end
  end

  defp do_import(cap_or_ptr, info, nx_type, names, {:gpu, device_id}, cfg) do
    with :ok <- check_gpu_dtype(nx_type) do
      cond do
        not info.contiguous and info.device_type in [@dl_cuda, @dl_rocm] ->
          if cfg.copy_if_strided do
            {:error, :strided_device_copy_unsupported}
          else
            {:error, :non_contiguous}
          end

        not info.contiguous and info.device_type == @dl_cpu and not cfg.copy_if_strided ->
          {:error, :non_contiguous}

        not info.contiguous and info.device_type == @dl_cpu and cfg.copy_if_strided ->
          import_strided_cpu_to_gpu(cap_or_ptr, device_id, names, cfg)

        true ->
          case GPU.from_dlpack(cap_or_ptr,
                 device_id: device_id,
                 versioned: cfg.versioned,
                 copy_if_unaligned: cfg.copy_if_unaligned,
                 copy_if_host: cfg.copy_if_host
               ) do
            {:ok, ref, shape, code, bits} ->
              with {:ok, final_type} <- dlpack_to_nx_type(code, bits, 1) do
                build_tensor(final_type, shape, names, %Backend{
                  ref: ref,
                  device: :gpu,
                  device_id: device_id
                })
              end

            {:error, _} = err ->
              err
          end
      end
    end
  end

  defp import_strided_cpu_to_gpu(cap_or_ptr, device_id, names, cfg) do
    with {:ok, host_wrap?} <- GPU.host_wrap?(device_id: device_id),
         :ok <- check_host_to_gpu_allowed(host_wrap?, cfg.copy_if_host),
         {:ok, bin, shape, code, bits} <-
           NIF.dlpack_claim_copy_strided_cpu(cap_or_ptr, cfg.versioned) do
      try do
        with {:ok, final_type} <- dlpack_to_nx_type(code, bits, 1),
             {:ok, ref} <- GPU.from_binary(bin, device_id: device_id),
             {:ok, tensor} <-
               build_tensor(final_type, shape, names, %Backend{
                 ref: ref,
                 device: :gpu,
                 device_id: device_id
               }) do
          _ = NIF.dlpack_finish_claimed(cap_or_ptr, cfg.versioned, true)
          {:ok, tensor}
        else
          {:error, _} = err ->
            _ = NIF.dlpack_finish_claimed(cap_or_ptr, cfg.versioned, false)
            err
        end
      catch
        kind, reason ->
          _ = NIF.dlpack_finish_claimed(cap_or_ptr, cfg.versioned, false)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end
    end
  end

  defp check_host_to_gpu_allowed(true, _copy_if_host), do: :ok
  defp check_host_to_gpu_allowed(false, true), do: :ok
  defp check_host_to_gpu_allowed(false, false), do: {:error, :host_to_discrete_copy_required}

  defp validate_capsule_or_ptr(ref) when is_reference(ref), do: :ok

  defp validate_capsule_or_ptr(addr)
       when is_integer(addr) and addr > 0 and addr <= 0xFFFF_FFFF_FFFF_FFFF,
       do: :ok

  defp validate_capsule_or_ptr(_other), do: {:error, :invalid_dlpack}

  defp validate_inspect_opts(opts) do
    case Keyword.validate(opts, version: :v0) do
      {:ok, valid} -> parse_version_opt(Keyword.fetch!(valid, :version))
      {:error, unknown} -> {:error, {:unknown_options, unknown}}
    end
  end

  defp build_tensor(type, shape, names, backend_data) do
    tmpl = Nx.template(shape, type, names: names)
    {:ok, %{tmpl | data: backend_data, donatable?: false}}
  end

  defp resolve_import_target(%{device_type: @dl_metal}, _cfg) do
    {:error, :unsupported_device}
  end

  defp resolve_import_target(%{device_type: @dl_cpu}, %{device: :auto}), do: {:ok, :cpu}
  defp resolve_import_target(%{device_type: @dl_cpu}, %{device: :cpu}), do: {:ok, :cpu}

  defp resolve_import_target(%{device_type: @dl_cpu}, %{device: :gpu, device_id: did}) do
    {:ok, {:gpu, did || 0}}
  end

  defp resolve_import_target(%{device_type: dt, device_id: src_id}, cfg)
       when dt in [@dl_cuda, @dl_rocm] do
    cond do
      src_id < 0 ->
        {:error, :invalid_dlpack}

      cfg.device == :cpu ->
        {:error, :device_mismatch}

      cfg.device_id != nil and cfg.device_id != src_id ->
        {:error, :device_mismatch}

      true ->
        {:ok, {:gpu, src_id}}
    end
  end

  defp resolve_import_target(_info, _cfg) do
    {:error, :unsupported_device}
  end

  defp check_gpu_dtype(type) do
    Types.validate_target_type!(type, :gpu)
    :ok
  rescue
    e in ArgumentError -> {:error, {:unsupported_target_dtype, type, Exception.message(e)}}
  end

  defp resolve_names(nil, ndim), do: {:ok, List.duplicate(nil, ndim)}

  defp resolve_names(names, ndim) when is_list(names) do
    if length(names) == ndim and Enum.all?(names, &(is_nil(&1) or is_atom(&1))) do
      {:ok, names}
    else
      {:error, {:invalid_names, names, ndim}}
    end
  end

  defp resolve_names(other, ndim), do: {:error, {:invalid_names, other, ndim}}

  defp validate_export_opts(opts) do
    case Keyword.validate(opts, sync: true, version: :v0) do
      {:ok, valid} ->
        sync? = Keyword.fetch!(valid, :sync)
        ver = Keyword.fetch!(valid, :version)

        if not is_boolean(sync?) do
          {:error, {:invalid_option, :sync, sync?}}
        else
          with {:ok, versioned?} <- parse_version_opt(ver) do
            {:ok, sync?, versioned?}
          end
        end

      {:error, unknown} ->
        {:error, {:unknown_options, unknown}}
    end
  end

  defp validate_import_opts(opts) do
    case Keyword.validate(opts,
           device: :auto,
           device_id: nil,
           copy_if_unaligned: false,
           copy_if_strided: false,
           copy_if_host: false,
           version: :v0,
           names: nil
         ) do
      {:ok, valid} ->
        device = Keyword.fetch!(valid, :device)
        device_id = Keyword.fetch!(valid, :device_id)
        copy_unaligned? = Keyword.fetch!(valid, :copy_if_unaligned)
        copy_strided? = Keyword.fetch!(valid, :copy_if_strided)
        copy_host? = Keyword.fetch!(valid, :copy_if_host)
        names = Keyword.fetch!(valid, :names)

        cond do
          device not in [:auto, :cpu, :gpu] ->
            {:error, {:invalid_option, :device, device}}

          not (is_nil(device_id) or (is_integer(device_id) and device_id >= 0)) ->
            {:error, {:invalid_option, :device_id, device_id}}

          not is_boolean(copy_unaligned?) ->
            {:error, {:invalid_option, :copy_if_unaligned, copy_unaligned?}}

          not is_boolean(copy_strided?) ->
            {:error, {:invalid_option, :copy_if_strided, copy_strided?}}

          not is_boolean(copy_host?) ->
            {:error, {:invalid_option, :copy_if_host, copy_host?}}

          true ->
            with {:ok, versioned?} <- parse_version_opt(Keyword.fetch!(valid, :version)) do
              {:ok,
               %{
                 device: device,
                 device_id: device_id,
                 copy_if_unaligned: copy_unaligned?,
                 copy_if_strided: copy_strided?,
                 copy_if_host: copy_host?,
                 versioned: versioned?,
                 names: names
               }}
            end
        end

      {:error, unknown} ->
        {:error, {:unknown_options, unknown}}
    end
  end

  defp parse_version_opt(:v0), do: {:ok, false}
  defp parse_version_opt(:v1), do: {:ok, true}
  defp parse_version_opt(other), do: {:error, {:invalid_option, :version, other}}

  @doc false
  def nx_type_to_dlpack({:s, 8}), do: {:ok, @dl_int, 8}
  def nx_type_to_dlpack({:s, 16}), do: {:ok, @dl_int, 16}
  def nx_type_to_dlpack({:s, 32}), do: {:ok, @dl_int, 32}
  def nx_type_to_dlpack({:s, 64}), do: {:ok, @dl_int, 64}
  def nx_type_to_dlpack({:u, 8}), do: {:ok, @dl_uint, 8}
  def nx_type_to_dlpack({:u, 16}), do: {:ok, @dl_uint, 16}
  def nx_type_to_dlpack({:u, 32}), do: {:ok, @dl_uint, 32}
  def nx_type_to_dlpack({:u, 64}), do: {:ok, @dl_uint, 64}
  def nx_type_to_dlpack({:f, 16}), do: {:ok, @dl_float, 16}
  def nx_type_to_dlpack({:f, 32}), do: {:ok, @dl_float, 32}
  def nx_type_to_dlpack({:f, 64}), do: {:ok, @dl_float, 64}
  def nx_type_to_dlpack({:bf, 16}), do: {:ok, @dl_bfloat, 16}
  def nx_type_to_dlpack({:c, 64}), do: {:ok, @dl_complex, 64}
  def nx_type_to_dlpack({:c, 128}), do: {:ok, @dl_complex, 128}
  def nx_type_to_dlpack({:f8_e4m3fn, 8}), do: {:ok, @dl_f8_e4m3fn, 8}
  def nx_type_to_dlpack({:f, 8}), do: {:ok, @dl_f8_e5m2, 8}
  def nx_type_to_dlpack(other), do: {:error, {:unsupported_dtype, other}}

  @doc false
  def dlpack_to_nx_type(@dl_int, 8, 1), do: {:ok, {:s, 8}}
  def dlpack_to_nx_type(@dl_int, 16, 1), do: {:ok, {:s, 16}}
  def dlpack_to_nx_type(@dl_int, 32, 1), do: {:ok, {:s, 32}}
  def dlpack_to_nx_type(@dl_int, 64, 1), do: {:ok, {:s, 64}}
  def dlpack_to_nx_type(@dl_uint, 8, 1), do: {:ok, {:u, 8}}
  def dlpack_to_nx_type(@dl_uint, 16, 1), do: {:ok, {:u, 16}}
  def dlpack_to_nx_type(@dl_uint, 32, 1), do: {:ok, {:u, 32}}
  def dlpack_to_nx_type(@dl_uint, 64, 1), do: {:ok, {:u, 64}}
  def dlpack_to_nx_type(@dl_float, 16, 1), do: {:ok, {:f, 16}}
  def dlpack_to_nx_type(@dl_float, 32, 1), do: {:ok, {:f, 32}}
  def dlpack_to_nx_type(@dl_float, 64, 1), do: {:ok, {:f, 64}}
  def dlpack_to_nx_type(@dl_bfloat, 16, 1), do: {:ok, {:bf, 16}}
  def dlpack_to_nx_type(@dl_complex, 64, 1), do: {:ok, {:c, 64}}
  def dlpack_to_nx_type(@dl_complex, 128, 1), do: {:ok, {:c, 128}}
  def dlpack_to_nx_type(@dl_f8_e4m3fn, 8, 1), do: {:ok, {:f8_e4m3fn, 8}}
  def dlpack_to_nx_type(@dl_f8_e5m2, 8, 1), do: {:ok, {:f, 8}}

  def dlpack_to_nx_type(code, bits, lanes),
    do: {:error, {:unsupported_dtype, {code, bits, lanes}}}

  defp raise_dlpack_error!(_op, %OutOfMemoryError{} = err), do: raise(err)

  defp raise_dlpack_error!(_op, :already_consumed) do
    raise ArgumentError, "DLPack capsule has already been consumed"
  end

  defp raise_dlpack_error!(_op, :non_contiguous) do
    raise ArgumentError,
          "DLPack tensor has non-contiguous strides; pass copy_if_strided: true to copy"
  end

  defp raise_dlpack_error!(_op, {:unaligned_pointer, page_size}) do
    raise ArgumentError,
          "DLPack import onto unified GPU memory requires #{page_size}-byte " <>
            "(#{div(page_size, 1024)} KiB) page alignment for zero-copy wrapping; " <>
            "pass copy_if_unaligned: true to copy or import onto device: :cpu"
  end

  defp raise_dlpack_error!(_op, :host_to_discrete_copy_required) do
    raise ArgumentError,
          "cannot zero-copy wrap kDLCPU tensor onto discrete GPU memory; " <>
            "pass copy_if_host: true to upload or omit device: :gpu for zero-copy CPU import"
  end

  defp raise_dlpack_error!(_op, :metal_discrete_dlpack_unsupported) do
    raise ArgumentError,
          "DLPack export is not supported on Metal in forced :discrete memory mode; " <>
            "use :auto or :unified memory mode or transfer to :cpu first"
  end

  defp raise_dlpack_error!(_op, :unsupported_device) do
    raise ArgumentError,
          "unsupported DLPack device_type (kDLMetal handles are not raw pointers; " <>
            "only kDLCPU, kDLCUDA, and kDLROCM are supported)"
  end

  defp raise_dlpack_error!(_op, :buffer_deallocated) do
    raise ArgumentError, "cannot export DLPack from a deallocated GPU tensor"
  end

  defp raise_dlpack_error!(op, reason) do
    raise ArgumentError, "#{op} failed: #{inspect(reason)}"
  end
end
