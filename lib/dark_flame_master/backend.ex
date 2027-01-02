defmodule DarkFlameMaster.Backend do
  @moduledoc """
  Native CPU/GPU `Nx.Backend` executing compiled kernels on either CPU (`device: :cpu`, default)
  or GPU (`device: :gpu`, with optional `device_id: 0`, using persistent refcounted
  `DeviceBuffer` NIF resources).

  Compute operations execute through shape-polymorphic cached plain-data plans (compiling
  once per canonical operation, dtype, and rank/broadcast pattern rather than per concrete
  tensor shape, with zero closures stored in ETS), with static compilation fallback for
  specialized ops.

  ## Options

    * `:device` - `:cpu` (default) or `:gpu`
    * `:device_id` - non-negative GPU device index (default `0`, used when `device: :gpu`)

  ## Mixed-Device Operands

  When an eager backend operation receives both CPU and GPU tensors, the operation runs on the
  GPU device and returns a GPU tensor. Combining GPU tensors on different `device_id`s raises
  `ArgumentError`.

  ## Distributed Erlang / Multi-Node Notes

  * Tensors on `device: :cpu` store plain BEAM binaries and serialize cleanly across Erlang
    distribution.
  * Tensors on `device: :gpu` hold node-local NIF resource handles referencing local GPU
    memory. Before sending a GPU tensor to another BEAM node (or returning it across nodes),
    transfer it to host binaries via `Nx.backend_copy(tensor, Nx.BinaryBackend)` or
    `Nx.backend_transfer(tensor, Nx.BinaryBackend)`.
  """

  @behaviour Nx.Backend

  alias DarkFlameMaster.Codegen.Ops
  alias DarkFlameMaster.{Codegen, Coordinator, CustomKernel, Dynamic, GPU, Metal4Plan, Types}
  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Tensor, as: T

  @host_init_max_bytes 262_144
  @slice_witness_max_len 65_536

  @reduce_ops [:all, :any, :sum, :product, :reduce_max, :reduce_min]
  @arg_reduce_ops [:argmax, :argmin]
  @sort_ops [:sort, :argsort]

  @enforce_keys [:ref]
  defstruct [:ref, device: :cpu, device_id: nil]

  @type t :: %__MODULE__{
          ref: reference() | binary(),
          device: :gpu | :cpu,
          device_id: non_neg_integer() | nil
        }

  @unary_ops [
    :exp,
    :expm1,
    :log,
    :log1p,
    :sigmoid,
    :cos,
    :sin,
    :tan,
    :cosh,
    :sinh,
    :tanh,
    :acosh,
    :asinh,
    :atanh,
    :sqrt,
    :rsqrt,
    :cbrt,
    :negate,
    :sign,
    :abs,
    :bitwise_not,
    :is_nan,
    :is_infinity,
    :population_count,
    :count_leading_zeros,
    :floor,
    :ceil,
    :round,
    :erf,
    :erfc,
    :erf_inv,
    :acos,
    :asin,
    :atan,
    :conjugate,
    :real,
    :imag
  ]

  @binary_ops [
    :add,
    :subtract,
    :multiply,
    :pow,
    :remainder,
    :divide,
    :atan2,
    :min,
    :max,
    :quotient,
    :bitwise_and,
    :bitwise_or,
    :bitwise_xor,
    :left_shift,
    :right_shift,
    :equal,
    :not_equal,
    :greater,
    :less,
    :greater_equal,
    :less_equal,
    :logical_and,
    :logical_or,
    :logical_xor
  ]

  @impl true
  def init(opts) do
    validate_opts!(opts)
  end

  @impl true
  def from_binary(%T{type: type} = out, binary, backend_options) when is_binary(binary) do
    {device, device_id} = target_from_opts(backend_options)
    Types.validate_target_type!(type, device)

    case device do
      :cpu ->
        wrap_out(out, %__MODULE__{ref: binary, device: :cpu, device_id: nil})

      :gpu ->
        case GPU.from_binary(binary, device_id: device_id) do
          {:ok, ref} ->
            wrap_out(out, %__MODULE__{ref: ref, device: :gpu, device_id: device_id})

          {:error, %OutOfMemoryError{} = err} ->
            raise err

          {:error, reason} ->
            raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
        end
    end
  end

  @impl true
  def to_binary(%T{type: type, data: %__MODULE__{ref: bin, device: :cpu}}, limit)
      when is_binary(bin) do
    byte_limit = limit * Types.byte_width(type)
    if byte_limit < byte_size(bin), do: binary_part(bin, 0, byte_limit), else: bin
  end

  def to_binary(
        %T{type: type, data: %__MODULE__{ref: ref, device: :gpu}},
        limit
      ) do
    byte_limit = limit * Types.byte_width(type)

    case GPU.to_binary(ref, byte_limit) do
      {:ok, bin} ->
        bin

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot read from a deallocated DarkFlameMaster.Backend tensor"

      {:error, reason} ->
        raise RuntimeError, "GPU download failed: #{inspect(reason)}"
    end
  end

  @impl true
  def backend_copy(%T{} = tensor, Nx.BinaryBackend, backend_options) do
    Nx.BinaryBackend.from_binary(
      %{tensor | donatable?: false},
      full_binary(tensor),
      backend_options
    )
  end

  def backend_copy(
        %T{data: %__MODULE__{device: :cpu}} = tensor,
        __MODULE__,
        backend_options
      ) do
    case target_from_opts(backend_options) do
      {:cpu, _} -> %{tensor | donatable?: false}
      {:gpu, _} -> from_binary(tensor, full_binary(tensor), backend_options)
    end
  end

  def backend_copy(
        %T{data: %__MODULE__{ref: ref, device: :gpu, device_id: did}} = tensor,
        __MODULE__,
        backend_options
      ) do
    case target_from_opts(backend_options) do
      {:gpu, ^did} ->
        wrap_out(tensor, %__MODULE__{ref: alias_gpu_buf!(ref), device: :gpu, device_id: did})

      _other ->
        from_binary(tensor, full_binary(tensor), backend_options)
    end
  end

  def backend_copy(%T{} = tensor, backend, backend_options) do
    backend.from_binary(%{tensor | donatable?: false}, full_binary(tensor), backend_options)
  end

  @impl true
  def backend_transfer(
        %T{data: %__MODULE__{device: dev, device_id: did}} = tensor,
        __MODULE__,
        backend_options
      ) do
    same_target? =
      case {dev, target_from_opts(backend_options)} do
        {:cpu, {:cpu, _}} -> true
        {:gpu, {:gpu, target_id}} -> did == target_id
        _ -> false
      end

    if same_target? do
      %{tensor | donatable?: false}
    else
      transferred = backend_copy(tensor, __MODULE__, backend_options)
      backend_deallocate(tensor)
      transferred
    end
  end

  def backend_transfer(%T{} = tensor, backend, backend_options) do
    transferred = backend_copy(tensor, backend, backend_options)
    backend_deallocate(tensor)
    transferred
  end

  @impl true
  def backend_deallocate(%T{data: %__MODULE__{device: :cpu}}), do: :ok

  def backend_deallocate(%T{data: %__MODULE__{ref: ref, device: :gpu}}) do
    GPU.deallocate(ref)
  end

  @impl true
  def constant(%T{} = out, scalar, backend_options) do
    {device, _device_id} = target = target_from_opts(backend_options)
    Types.validate_target_type!(out.type, device)
    size = Types.shape_size(out.shape)
    bytes = size * Types.byte_width(out.type)

    cond do
      size == 0 ->
        from_binary(out, <<>>, backend_options)

      device == :cpu or bytes <= @host_init_max_bytes ->
        bin_tensor = Nx.BinaryBackend.constant(out, scalar, [])
        from_binary(out, Nx.to_binary(bin_tensor), backend_options)

      true ->
        scalar_t = Nx.BinaryBackend.constant(%T{type: out.type, shape: {}, names: []}, scalar, [])
        run_eager_fill_1d(out, scalar_t, size, target)
    end
  end

  @impl true
  def eye(%T{} = out, backend_options) do
    {device, _device_id} = target = target_from_opts(backend_options)
    Types.validate_target_type!(out.type, device)
    size = Types.shape_size(out.shape)
    bytes = size * Types.byte_width(out.type)

    cond do
      size == 0 ->
        from_binary(out, <<>>, backend_options)

      bytes <= @host_init_max_bytes ->
        bin_tensor = Nx.BinaryBackend.eye(out, [])
        from_binary(out, Nx.to_binary(bin_tensor), backend_options)

      true ->
        out_tmpl = out_template(out)
        jit_op(target, fn -> Nx.Defn.Expr.eye(out_tmpl, []) end, [])
    end
  end

  @impl true
  def iota(%T{} = out, axis, backend_options) do
    {device, _device_id} = target = target_from_opts(backend_options)
    Types.validate_target_type!(out.type, device)
    size = Types.shape_size(out.shape)
    bytes = size * Types.byte_width(out.type)

    cond do
      size == 0 ->
        from_binary(out, <<>>, backend_options)

      bytes <= @host_init_max_bytes ->
        bin_tensor = Nx.BinaryBackend.iota(out, axis, [])
        from_binary(out, Nx.to_binary(bin_tensor), backend_options)

      true ->
        out_tmpl = out_template(out)
        jit_op(target, fn -> Nx.Defn.Expr.iota(out_tmpl, axis, []) end, [])
    end
  end

  @impl true
  def to_batched(
        %T{} = out,
        %T{data: %__MODULE__{device: dev, device_id: did}} = tensor,
        opts
      ) do
    target = {dev, did}
    leftover = opts[:leftover]
    batch_size = elem(out.shape, 0)
    axis_size = elem(tensor.shape, 0)
    remainder = rem(axis_size, batch_size)
    num_full = div(axis_size, batch_size)

    range =
      if remainder != 0 and leftover == :repeat do
        0..num_full
      else
        0..(num_full - 1)//1
      end

    out_size = Types.shape_size(out.shape)

    cond do
      out_size == 0 ->
        Stream.map(range, fn _ -> empty_tensor(out, target) end)

      dev == :cpu ->
        inner_bytes =
          div(Types.shape_size(tensor.shape), axis_size) * Types.byte_width(tensor.type)

        bin = tensor.data.ref

        Stream.map(range, fn
          ^num_full ->
            tail = binary_part(bin, num_full * batch_size * inner_bytes, remainder * inner_bytes)
            head = binary_part(bin, 0, (batch_size - remainder) * inner_bytes)
            wrap_out(out, %__MODULE__{ref: tail <> head, device: :cpu, device_id: nil})

          i ->
            part = binary_part(bin, i * batch_size * inner_bytes, batch_size * inner_bytes)
            wrap_out(out, %__MODULE__{ref: part, device: :cpu, device_id: nil})
        end)

      true ->
        safe_tensor = %{tensor | donatable?: false}
        inner = div(Types.shape_size(safe_tensor.shape), axis_size)

        Stream.map(range, fn
          ^num_full ->
            jit_op(
              target,
              fn t ->
                Nx.concatenate([
                  Nx.slice_along_axis(t, num_full * batch_size, remainder),
                  Nx.slice_along_axis(t, 0, batch_size - remainder)
                ])
              end,
              [safe_tensor]
            )

          i ->
            if batch_size <= @slice_witness_max_len do
              run_eager_slice_3d(
                out,
                safe_tensor,
                1,
                axis_size,
                inner,
                i * batch_size,
                batch_size,
                target
              )
            else
              start = i * batch_size
              jit_op(target, fn t -> Nx.slice_along_axis(t, start, batch_size) end, [safe_tensor])
            end
        end)
    end
  end

  @impl true
  def inspect(%T{} = tensor, inspect_opts) do
    limit = if inspect_opts.limit == :infinity, do: :infinity, else: inspect_opts.limit + 1

    tensor
    |> to_binary(min_elements(tensor, limit))
    |> then(&Nx.Backend.inspect(tensor, &1, inspect_opts))
    |> maybe_add_signature(tensor)
  end

  @impl true
  def from_pointer(pointer, type, shape, backend_options, opts) do
    {device, device_id} = target_from_opts(backend_options)

    if device == :cpu do
      raise ArgumentError,
            "from_pointer/5 is not supported on DarkFlameMaster.Backend with device: :cpu " <>
              "because raw pointers carry no destructor for BEAM binary lifetime management; " <>
              "use DarkFlameMaster.DLPack.from_dlpack/2 instead"
    end

    unless match?(%Nx.Pointer{}, pointer) do
      raise ArgumentError,
            "from_pointer/5 expects an %Nx.Pointer{} struct, got: #{inspect(pointer)}"
    end

    if pointer.kind != :local do
      raise ArgumentError,
            "DarkFlameMaster.Backend.from_pointer/5 only supports kind: :local " <>
              "(got #{inspect(pointer.kind)}); IPC pointer handles are not supported"
    end

    type = Nx.Type.normalize!(type)
    Nx.Shape.validate!(shape, :shape)
    Types.validate_target_type!(type, :gpu)

    opts =
      Keyword.validate!(opts,
        names: List.duplicate(nil, tuple_size(shape)),
        writable: false,
        copy_if_unaligned: false
      )

    writable? = Keyword.fetch!(opts, :writable)
    copy_if_unaligned? = Keyword.fetch!(opts, :copy_if_unaligned)

    unless is_boolean(writable?) do
      raise ArgumentError,
            "invalid :writable option for from_pointer/5: #{inspect(writable?)}, expected a boolean"
    end

    unless is_boolean(copy_if_unaligned?) do
      raise ArgumentError,
            "invalid :copy_if_unaligned option for from_pointer/5: #{inspect(copy_if_unaligned?)}, expected a boolean"
    end

    if writable? and copy_if_unaligned? do
      raise ArgumentError,
            "from_pointer/5 cannot combine writable: true with copy_if_unaligned: true " <>
              "because copying an unaligned buffer would silently detach mutations from the caller's memory; " <>
              "align the pointer to the device page size for writable zero-copy wrapping, or pass writable: false"
    end

    out = Nx.template(shape, type, names: Keyword.fetch!(opts, :names))
    nbytes = Types.shape_size(shape) * Types.byte_width(type)

    if nbytes > 0x7FFF_FFFF_FFFF_FFFF do
      raise ArgumentError,
            "from_pointer/5 tensor byte size (#{nbytes}) exceeds 64-bit signed integer limit"
    end

    case pointer.data_size do
      nil ->
        :ok

      ds when is_integer(ds) and ds >= 0 ->
        if ds < nbytes do
          raise ArgumentError,
                "from_pointer/5 pointer data_size (#{ds} bytes) is smaller than expected " <>
                  "tensor size (#{nbytes} bytes for #{inspect(type)} #{inspect(shape)})"
        end

      other ->
        raise ArgumentError,
              "invalid pointer data_size for from_pointer/5: #{inspect(other)}, expected a non-negative integer or nil"
    end

    if nbytes == 0 do
      addr =
        case pointer.address do
          nil ->
            0

          a when is_integer(a) and a >= 0 and a <= 0xFFFF_FFFF_FFFF_FFFF ->
            a

          other ->
            raise ArgumentError,
                  "invalid pointer address for from_pointer/5: #{inspect(other)}"
        end

      case GPU.from_pointer(addr, 0,
             device_id: device_id,
             writable: writable?,
             copy_if_unaligned: copy_if_unaligned?
           ) do
        {:ok, ref} ->
          wrap_out(out, %__MODULE__{ref: ref, device: :gpu, device_id: device_id})

        {:error, :metal_discrete_pointer_unsupported} ->
          raise ArgumentError,
                "from_pointer/5 is not supported on Metal in forced :discrete memory mode; " <>
                  "use :auto or :unified memory mode"

        {:error, %OutOfMemoryError{} = err} ->
          raise err

        {:error, reason} ->
          raise RuntimeError, "GPU from_pointer failed: #{inspect(reason)}"
      end
    else
      addr = pointer.address

      unless is_integer(addr) and addr > 0 and addr <= 0xFFFF_FFFF_FFFF_FFFF do
        raise ArgumentError,
              "from_pointer/5 requires a non-zero unsigned 64-bit pointer address for non-empty tensors, " <>
                "got: #{inspect(addr)}"
      end

      if addr + nbytes > 0xFFFF_FFFF_FFFF_FFFF do
        raise ArgumentError,
              "from_pointer/5 pointer range overflows 64-bit address space"
      end

      case GPU.from_pointer(addr, nbytes,
             device_id: device_id,
             writable: writable?,
             copy_if_unaligned: copy_if_unaligned?
           ) do
        {:ok, ref} ->
          wrap_out(out, %__MODULE__{ref: ref, device: :gpu, device_id: device_id})

        {:error, {:unaligned_pointer, page_size}} ->
          raise ArgumentError,
                "from_pointer/5 on unified GPU memory requires #{page_size}-byte " <>
                  "(#{div(page_size, 1024)} KiB) page alignment for zero-copy wrapping " <>
                  "(got 0x#{Integer.to_string(addr, 16)}, misaligned by #{rem(addr, page_size)} bytes); " <>
                  "allocate with posix_memalign(#{page_size})/mmap or DarkFlameMaster unified tensors, " <>
                  "or pass copy_if_unaligned: true to copy"

        {:error, :metal_discrete_pointer_unsupported} ->
          raise ArgumentError,
                "from_pointer/5 is not supported on Metal in forced :discrete memory mode; " <>
                  "use :auto or :unified memory mode"

        {:error, %OutOfMemoryError{} = err} ->
          raise err

        {:error, reason} ->
          raise RuntimeError, "GPU from_pointer failed: #{inspect(reason)}"
      end
    end
  end

  @impl true
  def to_pointer(%T{data: %__MODULE__{device: :cpu}}, opts) do
    validate_to_pointer_opts!(opts)

    raise ArgumentError,
          "to_pointer/2 is not supported on DarkFlameMaster.Backend with device: :cpu " <>
            "because BEAM binaries may relocate on GC and %Nx.Pointer{} has no destructor; " <>
            "use DarkFlameMaster.DLPack.to_dlpack/2 for safe zero-copy CPU export"
  end

  def to_pointer(%T{data: %__MODULE__{ref: ref, device: :gpu}}, opts) do
    sync? = validate_to_pointer_opts!(opts)

    case GPU.to_pointer(ref, sync: sync?) do
      {:ok, addr, data_size} ->
        %Nx.Pointer{kind: :local, address: addr, data_size: data_size, handle: nil}

      {:error, :buffer_deallocated} ->
        raise ArgumentError,
              "cannot export pointer from a deallocated DarkFlameMaster.Backend tensor"

      {:error, :metal_discrete_pointer_unsupported} ->
        raise ArgumentError,
              "to_pointer/2 is not supported on Metal in forced :discrete memory mode " <>
                "because Metal private buffers have no CPU-dereferenceable virtual address; " <>
                "use :auto or :unified memory mode"

      {:error, reason} ->
        raise RuntimeError, "GPU to_pointer failed: #{inspect(reason)}"
    end
  end

  defp validate_to_pointer_opts!(opts) do
    opts = Keyword.validate!(opts, mode: :local, sync: true)
    mode = Keyword.fetch!(opts, :mode)
    sync? = Keyword.fetch!(opts, :sync)

    if mode != :local do
      raise ArgumentError,
            "DarkFlameMaster.Backend.to_pointer/2 only supports mode: :local " <>
              "(got #{inspect(mode)}); IPC pointer handles are not supported"
    end

    unless is_boolean(sync?) do
      raise ArgumentError,
            "invalid :sync option for to_pointer/2: #{inspect(sync?)}, expected a boolean"
    end

    sync?
  end

  @impl true
  def block(%CustomKernel{} = spec, output, args, fun) do
    tensor_args = Enum.take_while(args, &(not is_list(&1)))
    {device, device_id} = target = infer_target(Nx.Defn.Composite.flatten_list(tensor_args))

    use_native_jit? =
      CustomKernel.supports_target?(spec, device) and
        (not CustomKernel.builtin?(spec) or
           (device == :gpu and device_id == 0 and Metal4Plan.bridge_enabled?()))

    if use_native_jit? do
      out_tmpl = out_template_deep(output)
      preserve? = device == :gpu and spec.in_place != []
      prepared_args = prepare_custom_kernel_block_args(args, spec, preserve?)

      jit_op(
        target,
        fn arg_tuple -> Nx.block(spec, Tuple.to_list(arg_tuple), out_tmpl, fun) end,
        [List.to_tuple(prepared_args)],
        preserve?
      )
      |> clear_donatable_deep()
    else
      safe_args = clear_donatable_deep(args)
      apply(fun, [spec | safe_args]) |> clear_donatable_deep()
    end
  end

  def block(%Nx.Block.LinAlg.Eigh{} = spec, output, [tensor], fun) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(tensor.type, device)
    in_size = Types.shape_size(tensor.shape)
    rank = tuple_size(tensor.shape)

    with {%T{} = w_out, %T{} = v_out} <- output,
         true <-
           in_size > 0 and rank >= 2 and
             elem(tensor.shape, rank - 1) == elem(tensor.shape, rank - 2) and
             elem(tensor.type, 0) in [:f, :bf, :c] and tensor.type == v_out.type do
      Types.validate_target_type!(w_out.type, device)
      Types.validate_target_type!(v_out.type, device)
      n = elem(tensor.shape, rank - 1)
      batch = div(in_size, n * n)

      {w_res, v_res} =
        run_eager_plan(
          {:eigh, tensor.type, w_out.type, v_out.type, spec.max_iter,
           resolve_linalg_eps(spec.eps, w_out.type)},
          [view_tensor(tensor, {batch, n, n})],
          target
        )

      {wrap_out(w_out, w_res.data), wrap_out(v_out, v_res.data)}
    else
      _ ->
        out_tmpl = out_template_deep(output)

        jit_op(target, fn t -> Nx.block(spec, [t], out_tmpl, fun) end, [
          %{tensor | donatable?: false}
        ])
        |> clear_donatable_deep()
    end
  end

  def block(%struct{} = spec, output, [tensor], fun)
      when struct in [
             Nx.Block.LinAlg.SVD,
             Nx.Block.LinAlg.Cholesky,
             Nx.Block.LinAlg.LU,
             Nx.Block.LinAlg.Determinant,
             Nx.Block.LinAlg.QR
           ] do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(tensor.type, device)
    out_tmpl = out_template_deep(output)

    jit_op(target, fn t -> Nx.block(spec, [t], out_tmpl, fun) end, [
      %{tensor | donatable?: false}
    ])
    |> clear_donatable_deep()
  end

  def block(%Nx.Block.LinAlg.Solve{} = spec, output, [a, b], fun) do
    {device, _device_id} = target = infer_target([a, b])
    Types.validate_target_type!(a.type, device)
    Types.validate_target_type!(b.type, device)
    out_tmpl = out_template_deep(output)

    jit_op(target, fn ta, tb -> Nx.block(spec, [ta, tb], out_tmpl, fun) end, [
      %{a | donatable?: false},
      %{b | donatable?: false}
    ])
    |> clear_donatable_deep()
  end

  def block(%Nx.Block.CumulativeSum{axis: axis, reverse: rev} = spec, output, [tensor], fun) do
    run_eager_cumulative_scan(:sum, axis, rev, spec, output, tensor, fun)
  end

  def block(%Nx.Block.CumulativeProduct{axis: axis, reverse: rev} = spec, output, [tensor], fun) do
    run_eager_cumulative_scan(:product, axis, rev, spec, output, tensor, fun)
  end

  def block(%Nx.Block.CumulativeMin{axis: axis, reverse: rev} = spec, output, [tensor], fun) do
    run_eager_cumulative_scan(:min, axis, rev, spec, output, tensor, fun)
  end

  def block(%Nx.Block.CumulativeMax{axis: axis, reverse: rev} = spec, output, [tensor], fun) do
    run_eager_cumulative_scan(:max, axis, rev, spec, output, tensor, fun)
  end

  def block(%Nx.Block.TopK{k: k} = spec, {%T{} = val_out, %T{} = idx_out}, [tensor], fun) do
    {device, _device_id} = target = infer_target([tensor])
    rank = tuple_size(tensor.shape)
    max_k = if device == :gpu and Metal4Plan.bridge_enabled?(), do: 64, else: 32

    if device == :gpu and is_integer(k) and k >= 1 and k <= max_k and rank >= 1 and
         tensor.type in [{:bf, 16}, {:f, 16}, {:f, 32}] and val_out.type == tensor.type and
         idx_out.type == {:s, 32} do
      cols = elem(tensor.shape, rank - 1)
      total = Types.shape_size(tensor.shape)
      rows = if cols > 0, do: div(total, cols), else: 0

      if rows >= 1 and cols >= k and (k <= 32 or rows <= 4096) do
        {vals_2d, idxs_2d} =
          run_eager_plan(
            {:top_k_2d, tensor.type, k},
            [view_tensor(tensor, {rows, cols})],
            target
          )

        {wrap_out(val_out, vals_2d.data), wrap_out(idx_out, idxs_2d.data)}
      else
        safe_args = clear_donatable_deep([tensor])
        apply(fun, [spec | safe_args]) |> clear_donatable_deep()
      end
    else
      safe_args = clear_donatable_deep([tensor])
      apply(fun, [spec | safe_args]) |> clear_donatable_deep()
    end
  end

  def block(%Nx.Block.AllClose{} = spec, _output, [a, b], fun) do
    {device, device_id} = infer_target([a, b])

    if device == :gpu and Types.int_type?(a.type) and Types.int_type?(b.type) and
         metal_gpu?(device_id) do
      a_cpu = Nx.backend_copy(%{a | donatable?: false}, {__MODULE__, device: :cpu})
      b_cpu = Nx.backend_copy(%{b | donatable?: false}, {__MODULE__, device: :cpu})

      result =
        Nx.with_default_backend({__MODULE__, device: :cpu}, fn ->
          fun.(spec, a_cpu, b_cpu)
        end)

      result
      |> Nx.backend_copy({__MODULE__, device: :gpu, device_id: device_id})
      |> clear_donatable_deep()
    else
      safe_args = clear_donatable_deep([a, b])
      apply(fun, [spec | safe_args]) |> clear_donatable_deep()
    end
  end

  def block(struct, _output, args, fun) do
    safe_args = clear_donatable_deep(args)
    apply(fun, [struct | safe_args]) |> clear_donatable_deep()
  end

  defp resolve_linalg_eps(nil, type) do
    type
    |> Nx.Type.to_floating()
    |> Nx.Type.to_real()
    |> Nx.Constants.epsilon(backend: Nx.BinaryBackend)
    |> Nx.to_number()
  end

  defp resolve_linalg_eps(eps, _type), do: eps * 1.0

  defp metal_gpu?(device_id) do
    case Coordinator.runtime_get({GPU, :device_api, device_id || 0}) do
      {:ok, api} -> api == "metal"
      :miss -> match?({:unix, :darwin}, :os.type())
    end
  end

  defp run_eager_cumulative_scan(scan_op, axis, rev, spec, %T{} = out, %T{} = tensor, fun) do
    {device, _device_id} = target = infer_target([tensor])
    size = Types.shape_size(out.shape)

    cond do
      size == 0 ->
        empty_tensor(out, target)

      tuple_size(tensor.shape) >= 1 and tensor.type == out.type and
        not Types.complex_type?(tensor.type) and not Types.fp8_type?(tensor.type) ->
        Types.validate_target_type!(tensor.type, device)
        rank = tuple_size(tensor.shape)
        dims = Tuple.to_list(tensor.shape)
        norm_ax = normalize_axis(axis, rank)
        {o, s, i} = split_3d_axis(dims, norm_ax)

        res =
          run_eager_plan(
            {:cumulative_scan_3d, scan_op, tensor.type, !!rev},
            [view_tensor(tensor, {o, s, i})],
            target
          )

        wrap_out(out, res.data)

      true ->
        safe_args = clear_donatable_deep([tensor])
        apply(fun, [spec | safe_args]) |> clear_donatable_deep()
    end
  end

  defp run_eager_cumulative_scan(_scan_op, _axis, _rev, spec, _out, tensor, fun) do
    safe_args = clear_donatable_deep([tensor])
    apply(fun, [spec | safe_args]) |> clear_donatable_deep()
  end

  defp prepare_custom_kernel_block_args(args, _spec, false), do: clear_donatable_deep(args)

  defp prepare_custom_kernel_block_args([input_tuple | rest], %CustomKernel{} = spec, true)
       when is_tuple(input_tuple) do
    elems = Tuple.to_list(input_tuple)
    target_in_idxs = MapSet.new(spec.in_place, &elem(&1, 1))

    ref_counts =
      Enum.reduce(elems, %{}, fn
        %T{data: %__MODULE__{device: :gpu, ref: ref}}, acc ->
          Map.update(acc, ref, 1, &(&1 + 1))

        _, acc ->
          acc
      end)

    prepared_elems =
      elems
      |> Enum.with_index()
      |> Enum.map(fn {el, idx} ->
        case el do
          %T{donatable?: true, data: %__MODULE__{device: :gpu, ref: ref}} ->
            if MapSet.member?(target_in_idxs, idx) and Map.get(ref_counts, ref, 0) == 1 do
              el
            else
              clear_donatable_deep(el)
            end

          other ->
            clear_donatable_deep(other)
        end
      end)

    [List.to_tuple(prepared_elems) | clear_donatable_deep(rest)]
  end

  defp prepare_custom_kernel_block_args(args, _spec, true), do: clear_donatable_deep(args)

  ## Zero-Copy Views (reshape / squeeze)

  @impl true
  def reshape(%T{} = out, %T{data: %__MODULE__{ref: bin, device: :cpu}}) do
    wrap_out(out, %__MODULE__{ref: bin, device: :cpu, device_id: nil})
  end

  def reshape(%T{} = out, %T{data: %__MODULE__{ref: ref, device: :gpu, device_id: did}}) do
    Types.validate_target_type!(out.type, :gpu)
    wrap_out(out, %__MODULE__{ref: alias_gpu_buf!(ref), device: :gpu, device_id: did})
  end

  @impl true
  def squeeze(%T{} = out, %T{data: %__MODULE__{ref: bin, device: :cpu}}, _axes) do
    wrap_out(out, %__MODULE__{ref: bin, device: :cpu, device_id: nil})
  end

  def squeeze(%T{} = out, %T{data: %__MODULE__{ref: ref, device: :gpu, device_id: did}}, _axes) do
    Types.validate_target_type!(out.type, :gpu)
    wrap_out(out, %__MODULE__{ref: alias_gpu_buf!(ref), device: :gpu, device_id: did})
  end

  ## Dynamic-1D Cached Eager Unary Ops (+ as_type, bitcast)

  for op <- @unary_ops ++ [:as_type, :bitcast] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor) do
      run_eager_unary(unquote(op), out, tensor)
    end
  end

  ## Dynamic-1D Cached Eager Equal-Shape Binary Ops (+ general Mojo broadcast fallback)

  for op <- @binary_ops do
    @impl true
    def unquote(op)(%T{} = out, %T{} = t1, %T{} = t2) do
      run_eager_binary(unquote(op), out, t1, t2)
    end
  end

  ## General Mojo-Compiled Eager Callbacks

  @impl true
  def broadcast(%T{} = out, %T{} = tensor, shape, axes) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    size = Types.shape_size(out.shape)
    in_size = Types.shape_size(tensor.shape)

    cond do
      size == 0 ->
        empty_tensor(out, target)

      tensor.type == out.type and
          Ops.contiguous_identity_broadcast?(tensor.shape, out.shape, axes) ->
        copy_or_alias_same_type(out, tensor, size, target)

      tensor.type == out.type and in_size == 1 and device == :gpu and
          size * Types.byte_width(out.type) > @host_init_max_bytes ->
        run_eager_fill_1d(out, scalar_tensor_view(tensor), size, target)

      tensor.type == out.type and in_size > 0 and
        trailing_repeat_broadcast?(tensor.shape, out.shape, axes) and
          (device == :cpu or size * Types.byte_width(out.type) <= @host_init_max_bytes) ->
        repeats = div(size, in_size)
        from_binary(out, :binary.copy(full_binary(tensor), repeats), backend_opts(target))

      true ->
        out_tmpl = out_template(out)
        jit_op(target, fn t -> Nx.Defn.Expr.broadcast(out_tmpl, t, shape, axes) end, [tensor])
    end
  end

  @impl true
  def transpose(%T{} = out, %T{} = tensor, axes) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    size = Types.shape_size(out.shape)

    cond do
      size == 0 ->
        empty_tensor(out, target)

      identity_transpose?(tensor.shape, axes) ->
        copy_or_alias_same_type(out, tensor, size, target)

      true ->
        res = run_eager_plan({:transpose, axes, tensor.type}, [strip_names(tensor)], target)
        wrap_out(out, res.data)
    end
  end

  @impl true
  def pad(%T{} = out, %T{} = tensor, %T{} = pad_value, padding_config) do
    target = infer_target([tensor, pad_value])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = out_template(out)

      jit_op(
        target,
        fn t, pv -> Nx.Defn.Expr.pad(out_tmpl, t, pv, padding_config) end,
        [tensor, pad_value]
      )
    end
  end

  @impl true
  def reverse(%T{} = out, %T{} = tensor, axes) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    size = Types.shape_size(out.shape)

    if size == 0 do
      empty_tensor(out, target)
    else
      rank = tuple_size(tensor.shape)
      dims = Tuple.to_list(tensor.shape)

      effective_axes =
        axes
        |> Enum.map(&normalize_axis(&1, rank))
        |> Enum.uniq()
        |> Enum.sort()
        |> Enum.filter(&(Enum.at(dims, &1) > 1))

      if effective_axes == [] do
        copy_or_alias_same_type(out, tensor, size, target)
      else
        plan = fetch_or_compile_eager_plan({:reverse_3d, tensor.type}, target)

        {final, _temp?} =
          Enum.reduce(effective_axes, {tensor, false}, fn ax, {cur, temp?} ->
            {o, r, i} = split_3d_axis(dims, ax)

            res =
              try do
                Dynamic.execute_plan(plan, [view_tensor(cur, {o, r, i})])
              after
                if temp?, do: backend_deallocate(cur)
              end

            {wrap_out(tensor, res.data), true}
          end)

        wrap_out(out, final.data)
      end
    end
  end

  @impl true
  def dot(%T{} = out, %T{} = left, c1, b1, %T{} = right, c2, b2) do
    {device, _device_id} = target = infer_target([left, right])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(left.type, device)
    Types.validate_target_type!(right.type, device)
    size = Types.shape_size(out.shape)

    cond do
      size == 0 ->
        empty_tensor(out, target)

      Types.shape_size(left.shape) == 0 or Types.shape_size(right.shape) == 0 ->
        constant(out, 0, backend_opts(target))

      true ->
        r1 = tuple_size(left.shape)
        r2 = tuple_size(right.shape)
        nc1 = Enum.map(c1, &normalize_axis(&1, r1))
        nb1 = Enum.map(b1, &normalize_axis(&1, r1))
        nc2 = Enum.map(c2, &normalize_axis(&1, r2))
        nb2 = Enum.map(b2, &normalize_axis(&1, r2))

        case classify_dynamic_dot(left.shape, nc1, nb1, right.shape, nc2, nb2) do
          {:ok, variant, l_shape, r_shape} ->
            {l_cast, l_temp?} = maybe_cast_eager(left, out.type)

            try do
              {r_cast, r_temp?} = maybe_cast_eager(right, out.type)

              try do
                res =
                  run_eager_plan(
                    {:dot, variant, out.type},
                    [view_tensor(l_cast, l_shape), view_tensor(r_cast, r_shape)],
                    target
                  )

                wrap_out(out, res.data)
              after
                if r_temp?, do: backend_deallocate(r_cast)
              end
            after
              if l_temp?, do: backend_deallocate(l_cast)
            end

          :fallback ->
            out_tmpl = out_template(out)

            jit_op(target, fn l, r -> Nx.Defn.Expr.dot(out_tmpl, l, c1, b1, r, c2, b2) end, [
              left,
              right
            ])
        end
    end
  end

  @impl true
  def clip(%T{} = out, %T{} = tensor, %T{} = min_t, %T{} = max_t) do
    {device, _device_id} = target = infer_target([tensor, min_t, max_t])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    Types.validate_target_type!(min_t.type, device)
    Types.validate_target_type!(max_t.type, device)
    size = Types.shape_size(out.shape)

    cond do
      size == 0 ->
        empty_tensor(out, target)

      tensor.shape == out.shape and min_t.shape == {} and max_t.shape == {} ->
        donate? =
          gpu_donatable?(tensor, target) and
            Types.byte_width(tensor.type) == Types.byte_width(out.type)

        spec =
          if donate?,
            do: {:clip_donate, tensor.type, min_t.type, max_t.type, out.type},
            else: {:clip, tensor.type, min_t.type, max_t.type, out.type}

        res =
          run_eager_plan(
            spec,
            [
              flatten_tensor_view(tensor, size, donate?),
              scalar_tensor_view(min_t),
              scalar_tensor_view(max_t)
            ],
            target
          )

        wrap_out(out, res.data)

      true ->
        out_tmpl = out_template(out)

        jit_op(
          target,
          fn x, lo, hi -> Nx.Defn.Expr.clip(out_tmpl, x, lo, hi) end,
          [tensor, min_t, max_t],
          true
        )
    end
  end

  @impl true
  def select(%T{} = out, %T{} = pred, %T{} = on_true, %T{} = on_false) do
    {device, _device_id} = target = infer_target([pred, on_true, on_false])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(pred.type, device)
    Types.validate_target_type!(on_true.type, device)
    Types.validate_target_type!(on_false.type, device)
    size = Types.shape_size(out.shape)

    if size == 0 do
      empty_tensor(out, target)
    else
      with {:ok, p_kind, p_view} <- classify_1d_arg(pred, size),
           {:ok, t_kind, t_view} <- classify_1d_arg(on_true, size),
           {:ok, f_kind, f_view} <- classify_1d_arg(on_false, size),
           true <- :vec in [p_kind, t_kind, f_kind] do
        out_bw = Types.byte_width(out.type)

        {don_slot, p_arg, t_arg, f_arg} =
          cond do
            t_kind == :vec and gpu_donatable?(on_true, target) and
                Types.byte_width(on_true.type) == out_bw ->
              {:on_true, p_view, %{t_view | donatable?: true}, f_view}

            f_kind == :vec and gpu_donatable?(on_false, target) and
                Types.byte_width(on_false.type) == out_bw ->
              {:on_false, p_view, t_view, %{f_view | donatable?: true}}

            p_kind == :vec and gpu_donatable?(pred, target) and
                Types.byte_width(pred.type) == out_bw ->
              {:pred, %{p_view | donatable?: true}, t_view, f_view}

            true ->
              {:none, p_view, t_view, f_view}
          end

        spec =
          if don_slot == :none do
            {:select, {p_kind, t_kind, f_kind}, pred.type, on_true.type, on_false.type, out.type}
          else
            {:select_donate, don_slot, {p_kind, t_kind, f_kind}, pred.type, on_true.type,
             on_false.type, out.type}
          end

        res = run_eager_plan(spec, [p_arg, t_arg, f_arg], target)

        wrap_out(out, res.data)
      else
        _ ->
          out_tmpl = out_template(out)

          jit_op(
            target,
            fn p, t, f -> Nx.Defn.Expr.select(out_tmpl, p, t, f) end,
            [pred, on_true, on_false],
            true
          )
      end
    end
  end

  @impl true
  def slice(%T{} = out, %T{} = tensor, start_indices, lengths, strides) do
    tensor_starts = Enum.filter(start_indices, &match?(%T{}, &1))
    {device, _device_id} = target = infer_target([tensor | tensor_starts])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    size = Types.shape_size(out.shape)

    cond do
      size == 0 ->
        empty_tensor(out, target)

      Enum.all?(strides, &(&1 == 1)) and Types.shape_size(tensor.shape) > 0 ->
        dims = Tuple.to_list(tensor.shape)

        varying =
          dims
          |> Enum.with_index()
          |> Enum.filter(fn {d, ax} ->
            Enum.at(lengths, ax) != d
          end)

        case varying do
          [] ->
            copy_or_alias_same_type(out, tensor, size, target)

          [{_d, ax}] ->
            {o, d, i} = split_3d_axis(dims, ax)
            len = Enum.at(lengths, ax)
            start = Enum.at(start_indices, ax)

            if len <= @slice_witness_max_len and not match?(%T{type: {:u, 64}}, start) do
              run_eager_slice_3d(out, tensor, o, d, i, start, len, target)
            else
              jit_slice_fallback(
                target,
                out,
                tensor,
                start_indices,
                lengths,
                strides,
                tensor_starts
              )
            end

          _ ->
            jit_slice_fallback(
              target,
              out,
              tensor,
              start_indices,
              lengths,
              strides,
              tensor_starts
            )
        end

      true ->
        jit_slice_fallback(target, out, tensor, start_indices, lengths, strides, tensor_starts)
    end
  end

  @impl true
  def put_slice(%T{} = out, %T{} = tensor, start_indices, %T{} = slice) do
    tensor_starts = Enum.filter(start_indices, &match?(%T{}, &1))
    target = infer_target([tensor, slice | tensor_starts])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = out_template(out)

      # Pass all start indices as runtime s64 scalar tensors so distinct integer positions
      # reuse a single compiled Mojo kernel instead of compiling one .so per start value.
      start_tensors =
        Enum.map(start_indices, fn
          %T{} = t -> %{t | donatable?: false}
          int when is_integer(int) -> scalar_s64_tensor(int)
        end)

      jit_op(
        target,
        fn t, s_tuple, sl ->
          Nx.Defn.Expr.put_slice(out_tmpl, t, Tuple.to_list(s_tuple), sl)
        end,
        [tensor, List.to_tuple(start_tensors), %{slice | donatable?: false}],
        true
      )
    end
  end

  @impl true
  def gather(%T{} = out, %T{} = input, %T{} = indices, opts) do
    target = infer_target([input, indices])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = out_template(out)

      jit_op(target, fn inp, idx -> Nx.Defn.Expr.gather(out_tmpl, inp, idx, opts) end, [
        input,
        indices
      ])
    end
  end

  @impl true
  def concatenate(%T{} = out, tensors, axis) do
    {device, _device_id} = target = infer_target(tensors)
    Types.validate_target_type!(out.type, device)
    size = Types.shape_size(out.shape)

    if size == 0 do
      empty_tensor(out, target)
    else
      norm_axis = normalize_axis(axis, tuple_size(out.shape))
      non_empty = Enum.filter(tensors, &(Types.shape_size(&1.shape) > 0))

      cond do
        non_empty == [hd(non_empty)] ->
          [single] = non_empty
          copy_or_cast_eager(out, single, size, target)

        true ->
          run_eager_concat_list(out, non_empty, norm_axis, target)
      end
    end
  end

  @impl true
  def stack(%T{} = out, tensors, axis) do
    {device, _device_id} = target = infer_target(tensors)
    Types.validate_target_type!(out.type, device)
    size = Types.shape_size(out.shape)

    if size == 0 do
      empty_tensor(out, target)
    else
      norm_axis = normalize_axis(axis, tuple_size(out.shape))

      cond do
        length(tensors) == 1 ->
          [single] = tensors
          copy_or_cast_eager(out, single, size, target)

        true ->
          first = hd(tensors)
          dims = Tuple.to_list(first.shape)
          o = product_range(dims, 0, norm_axis)
          i = product_range(dims, norm_axis, length(dims) - norm_axis)
          views = Enum.map(tensors, &view_tensor(&1, {o, 1, i}))
          run_eager_concat_3d_views(out, views, target)
      end
    end
  end

  @impl true
  def conv(%T{} = out, %T{} = tensor, %T{} = kernel, opts) do
    target = infer_target([tensor, kernel])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = out_template(out)
      jit_op(target, fn t, k -> Nx.Defn.Expr.conv(out_tmpl, t, k, opts) end, [tensor, kernel])
    end
  end

  for op <- @reduce_ops do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, opts) do
      run_eager_reduce(unquote(op), out, tensor, opts)
    end
  end

  for op <- @arg_reduce_ops do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, opts) do
      run_eager_arg_reduce(unquote(op), out, tensor, opts)
    end
  end

  for op <- @sort_ops do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, opts) do
      run_eager_sort(unquote(op), out, tensor, opts)
    end
  end

  @impl true
  def reduce(%T{} = out, %T{} = tensor, %T{} = acc, opts, fun) do
    target = infer_target([tensor, acc])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = out_template(out)
      jit_op(target, fn t, a -> Nx.Defn.Expr.reduce(out_tmpl, t, a, opts, fun) end, [tensor, acc])
    end
  end

  @impl true
  def window_reduce(%T{} = out, %T{} = tensor, %T{} = acc, window_dims, opts, fun) do
    target = infer_target([tensor, acc])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = out_template(out)

      jit_op(
        target,
        fn t, a -> Nx.Defn.Expr.window_reduce(out_tmpl, t, a, window_dims, opts, fun) end,
        [tensor, acc]
      )
    end
  end

  for op <- [:window_sum, :window_product, :window_max, :window_min] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, window_dims, opts) do
      target = infer_target([tensor])

      if Types.shape_size(out.shape) == 0 do
        empty_tensor(out, target)
      else
        out_tmpl = out_template(out)

        jit_op(
          target,
          fn t -> apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, window_dims, opts]) end,
          [tensor]
        )
      end
    end
  end

  for op <- [:window_scatter_max, :window_scatter_min] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, %T{} = source, %T{} = init_val, window_dims, opts) do
      target = infer_target([tensor, source, init_val])

      if Types.shape_size(out.shape) == 0 do
        empty_tensor(out, target)
      else
        out_tmpl = out_template(out)

        jit_op(
          target,
          fn t, s, iv ->
            apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, s, iv, window_dims, opts])
          end,
          [tensor, source, init_val]
        )
      end
    end
  end

  for op <- [:indexed_add, :indexed_put] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = target_t, %T{} = indices, %T{} = updates, opts) do
      target = infer_target([target_t, indices, updates])

      if Types.shape_size(out.shape) == 0 do
        empty_tensor(out, target)
      else
        out_tmpl = out_template(out)

        jit_op(
          target,
          fn tgt, idx, upd ->
            apply(Nx.Defn.Expr, unquote(op), [out_tmpl, tgt, idx, upd, opts])
          end,
          [target_t, %{indices | donatable?: false}, %{updates | donatable?: false}],
          true
        )
      end
    end
  end

  @impl true
  def triangular_solve(%T{} = out, %T{} = a, %T{} = b, opts) do
    target = infer_target([a, b])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = out_template(out)

      jit_op(target, fn ta, tb -> Nx.Defn.Expr.triangular_solve(out_tmpl, ta, tb, opts) end, [
        a,
        b
      ])
    end
  end

  for op <- [:fft, :ifft] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, opts) do
      {device, _device_id} = target = infer_target([tensor])
      Types.validate_target_type!(out.type, device)
      Types.validate_target_type!(tensor.type, device)
      out_size = Types.shape_size(out.shape)
      in_size = Types.shape_size(tensor.shape)

      cond do
        out_size == 0 ->
          empty_tensor(out, target)

        in_size > 0 ->
          rank = tuple_size(tensor.shape)
          axis = normalize_axis(Keyword.fetch!(opts, :axis), rank)
          fft_length = Keyword.fetch!(opts, :length)
          eps = Keyword.get(opts, :eps, 1.0e-10) * 1.0

          if axis == rank - 1 and fft_length == elem(tensor.shape, rank - 1) do
            batch = div(in_size, fft_length)

            res =
              run_eager_plan(
                {:fft, unquote(op), tensor.type, out.type, eps},
                [view_tensor(tensor, {batch, fft_length})],
                target
              )

            wrap_out(out, res.data)
          else
            out_tmpl = out_template(out)

            jit_op(
              target,
              fn t -> apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, opts]) end,
              [tensor]
            )
          end

        true ->
          out_tmpl = out_template(out)

          jit_op(
            target,
            fn t -> apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, opts]) end,
            [tensor]
          )
      end
    end
  end

  @doc false
  def eager_spec_to_mojo(spec, target_device \\ :cpu) when target_device in [:cpu, :gpu] do
    {fun, tmpls} = eager_spec_definition(spec)
    opts = [device: target_device, output_backend: __MODULE__]
    {graph, _schema} = Dynamic.build_graph(fun, tmpls, opts)
    Codegen.generate(graph, opts)
  end

  ## Eager Execution Helpers

  defp run_eager_unary(op, %T{} = out, %T{} = tensor) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    size = Types.shape_size(out.shape)

    if size == 0 do
      empty_tensor(out, target)
    else
      donate? =
        gpu_donatable?(tensor, target) and
          Types.byte_width(tensor.type) == Types.byte_width(out.type)

      spec =
        if donate?,
          do: {:unary_donate, op, tensor.type, out.type},
          else: {:unary, op, tensor.type, out.type}

      res = run_eager_plan(spec, [flatten_tensor_view(tensor, size, donate?)], target)
      wrap_out(out, res.data)
    end
  end

  defp run_eager_binary(op, %T{} = out, %T{} = t1, %T{} = t2) do
    {device, _device_id} = target = infer_target([t1, t2])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(t1.type, device)
    Types.validate_target_type!(t2.type, device)
    size = Types.shape_size(out.shape)
    t1_size = Types.shape_size(t1.shape)
    t2_size = Types.shape_size(t2.shape)
    out_bw = Types.byte_width(out.type)

    t1_donate? = gpu_donatable?(t1, target) and Types.byte_width(t1.type) == out_bw
    t2_donate? = gpu_donatable?(t2, target) and Types.byte_width(t2.type) == out_bw

    cond do
      size == 0 ->
        empty_tensor(out, target)

      t1_size == size and t2_size == size ->
        {variant, d1?, d2?} =
          cond do
            t1_donate? -> {:same_donate_lhs, true, false}
            t2_donate? -> {:same_donate_rhs, false, true}
            true -> {:same, false, false}
          end

        res =
          run_eager_plan(
            {:binary, op, variant, t1.type, t2.type, out.type},
            [flatten_tensor_view(t1, size, d1?), flatten_tensor_view(t2, size, d2?)],
            target
          )

        wrap_out(out, res.data)

      t1_size == size and t2_size == 1 ->
        variant = if t1_donate?, do: :scalar_rhs_donate, else: :scalar_rhs

        res =
          run_eager_plan(
            {:binary, op, variant, t1.type, t2.type, out.type},
            [flatten_tensor_view(t1, size, t1_donate?), scalar_tensor_view(t2)],
            target
          )

        wrap_out(out, res.data)

      t2_size == size and t1_size == 1 ->
        variant = if t2_donate?, do: :scalar_lhs_donate, else: :scalar_lhs

        res =
          run_eager_plan(
            {:binary, op, variant, t1.type, t2.type, out.type},
            [scalar_tensor_view(t1), flatten_tensor_view(t2, size, t2_donate?)],
            target
          )

        wrap_out(out, res.data)

      true ->
        case classify_binary_broadcast(t1.shape, t2.shape, out.shape, t1_size, t2_size, size) do
          {:bcast3d_rhs, o, m, i} ->
            variant = if t1_donate?, do: :bcast3d_rhs_donate, else: :bcast3d_rhs

            res =
              run_eager_plan(
                {:binary, op, variant, t1.type, t2.type, out.type},
                [view_tensor(t1, {o, m, i}, t1_donate?), view_tensor(t2, {1, m, 1})],
                target
              )

            wrap_out(out, res.data)

          {:bcast3d_lhs, o, m, i} ->
            variant = if t2_donate?, do: :bcast3d_lhs_donate, else: :bcast3d_lhs

            res =
              run_eager_plan(
                {:binary, op, variant, t1.type, t2.type, out.type},
                [view_tensor(t1, {1, m, 1}), view_tensor(t2, {o, m, i}, t2_donate?)],
                target
              )

            wrap_out(out, res.data)

          {:outer_bcast, m, n} ->
            res =
              run_eager_plan(
                {:binary, op, :outer_bcast, t1.type, t2.type, out.type},
                [view_tensor(t1, {m, 1}), view_tensor(t2, {1, n})],
                target
              )

            wrap_out(out, res.data)

          {:outer_bcast_rev, m, n} ->
            res =
              run_eager_plan(
                {:binary, op, :outer_bcast_rev, t1.type, t2.type, out.type},
                [view_tensor(t1, {1, n}), view_tensor(t2, {m, 1})],
                target
              )

            wrap_out(out, res.data)

          :fallback ->
            out_tmpl = out_template(out)

            jit_op(
              target,
              fn a, b -> apply(Nx.Defn.Expr, op, [out_tmpl, a, b]) end,
              [t1, t2],
              true
            )
        end
    end
  end

  defp copy_or_alias_same_type(
         %T{} = out,
         %T{data: %__MODULE__{device: :cpu} = data},
         _size,
         {:cpu, _}
       ) do
    wrap_out(out, data)
  end

  defp copy_or_alias_same_type(
         %T{} = out,
         %T{data: %__MODULE__{ref: ref, device: :gpu, device_id: did}},
         _size,
         {:gpu, did}
       ) do
    wrap_out(out, %__MODULE__{ref: alias_gpu_buf!(ref), device: :gpu, device_id: did})
  end

  defp copy_or_alias_same_type(%T{} = out, %T{} = tensor, _size, target) do
    from_binary(out, Nx.to_binary(tensor), backend_opts(target))
  end

  defp alias_gpu_buf!(ref) do
    case GPU.alias(ref) do
      {:ok, aliased} ->
        aliased

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot reference a deallocated DarkFlameMaster.Backend tensor"

      {:error, reason} ->
        raise RuntimeError, "GPU buffer alias failed: #{inspect(reason)}"
    end
  end

  defp copy_or_cast_eager(%T{} = out, %T{} = tensor, size, target) do
    if tensor.type == out.type do
      copy_or_alias_same_type(out, tensor, size, target)
    else
      run_eager_unary(:as_type, out, tensor)
    end
  end

  defp maybe_cast_eager(%T{type: type} = tensor, type), do: {tensor, false}

  defp maybe_cast_eager(%T{} = tensor, target_type) do
    non_don = %{tensor | donatable?: false}
    {run_eager_unary(:as_type, %{non_don | type: target_type}, non_don), true}
  end

  defp run_eager_slice_3d(%T{} = out, %T{} = tensor, o, d, i, start, len, target) do
    view = view_tensor(tensor, {o, d, i})

    len_witness =
      Nx.BinaryBackend.from_binary(
        %T{type: {:u, 8}, shape: {len}, names: [nil]},
        :binary.copy(<<0>>, len),
        []
      )

    {start_t, temp?} =
      case start do
        int when is_integer(int) ->
          {scalar_s64_tensor(int), false}

        %T{type: {:s, 64}} = t ->
          {scalar_tensor_view(t), false}

        %T{} = t ->
          {run_eager_unary(
             :as_type,
             %T{type: {:s, 64}, shape: {}, names: []},
             scalar_tensor_view(t)
           ), true}
      end

    res =
      try do
        run_eager_plan({:slice_3d, tensor.type}, [view, start_t, len_witness], target)
      after
        if temp?, do: backend_deallocate(start_t)
      end

    wrap_out(out, res.data)
  end

  defp jit_slice_fallback(target, out, tensor, start_indices, lengths, strides, _tensor_starts) do
    out_tmpl = out_template(out)

    # Pass all start indices as runtime s64 scalar tensors so distinct integer starts reuse
    # a single compiled Mojo kernel instead of compiling one .so per start position.
    start_tensors =
      Enum.map(start_indices, fn
        %T{} = t -> t
        int when is_integer(int) -> scalar_s64_tensor(int)
      end)

    jit_op(
      target,
      fn t, s_tuple ->
        Nx.Defn.Expr.slice(out_tmpl, t, Tuple.to_list(s_tuple), lengths, strides)
      end,
      [tensor, List.to_tuple(start_tensors)]
    )
  end

  defp scalar_s64_tensor(int) when is_integer(int) do
    # Clamp large Elixir integers to signed 64-bit bounds so values >= 2^63 never wrap negative.
    clamped = int |> max(-0x8000_0000_0000_0000) |> min(0x7FFF_FFFF_FFFF_FFFF)

    Nx.BinaryBackend.from_binary(
      %T{type: {:s, 64}, shape: {}, names: []},
      <<clamped::signed-native-64>>,
      []
    )
  end

  defp run_eager_concat_list(%T{} = out, tensors, axis, target) do
    views =
      Enum.map(tensors, fn t ->
        {o, r, i} = split_3d_axis(Tuple.to_list(t.shape), axis)
        view_tensor(t, {o, r, i})
      end)

    run_eager_concat_3d_views(out, views, target)
  end

  defp run_eager_concat_3d_views(%T{} = out, [single], _target) do
    {cast, _temp?} = maybe_cast_eager(single, out.type)
    wrap_out(out, cast.data)
  end

  defp run_eager_concat_3d_views(%T{} = out, views, target) do
    plan = fetch_or_compile_eager_plan({:concat_3d, out.type}, target)
    tagged = Enum.map(views, fn v -> {v, false} end)
    {final, _final_temp?} = concat_3d_tree(tagged, plan, out.type)
    wrap_out(out, final.data)
  end

  defp concat_3d_tree([single], _plan, _out_type), do: single

  defp concat_3d_tree(items, plan, out_type) do
    next_level = concat_3d_pairs(items, plan, out_type, [])
    concat_3d_tree(next_level, plan, out_type)
  end

  defp concat_3d_pairs([], _plan, _out_type, acc), do: Enum.reverse(acc)
  defp concat_3d_pairs([odd], _plan, _out_type, acc), do: Enum.reverse([odd | acc])

  defp concat_3d_pairs([{a, a_temp?}, {b, b_temp?} | rest], plan, out_type, acc) do
    merged =
      try do
        concat_3d_two(a, a_temp?, b, b_temp?, plan, out_type)
      rescue
        e ->
          cleanup_concat_items(rest)
          cleanup_concat_items(acc)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          cleanup_concat_items(rest)
          cleanup_concat_items(acc)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end

    concat_3d_pairs(rest, plan, out_type, [{merged, true} | acc])
  end

  defp concat_3d_two(a, a_temp?, b, b_temp?, plan, out_type) do
    try do
      {a_cast, a_cast_temp?} = maybe_cast_eager(a, out_type)

      try do
        {b_cast, b_cast_temp?} = maybe_cast_eager(b, out_type)

        try do
          Dynamic.execute_plan(plan, [a_cast, b_cast])
        after
          if b_cast_temp?, do: backend_deallocate(b_cast)
        end
      after
        if a_cast_temp?, do: backend_deallocate(a_cast)
      end
    after
      if a_temp?, do: backend_deallocate(a)
      if b_temp?, do: backend_deallocate(b)
    end
  end

  defp cleanup_concat_items(items) do
    Enum.each(items, fn
      {t, true} -> backend_deallocate(t)
      _ -> :ok
    end)
  end

  defp run_eager_reduce(op, %T{} = out, %T{} = tensor, opts) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    out_size = Types.shape_size(out.shape)
    in_size = Types.shape_size(tensor.shape)

    cond do
      out_size == 0 ->
        empty_tensor(out, target)

      in_size == 0 ->
        out_tmpl = out_template(out)
        jit_op(target, fn t -> apply(Nx.Defn.Expr, op, [out_tmpl, t, opts]) end, [tensor])

      true ->
        rank = tuple_size(tensor.shape)

        norm_axes =
          case Keyword.get(opts, :axes) do
            nil -> Enum.to_list(0..(rank - 1)//1)
            list -> list |> Enum.map(&normalize_axis(&1, rank)) |> Enum.uniq() |> Enum.sort()
          end

        cond do
          norm_axes == [] and op not in [:all, :any] ->
            copy_or_cast_eager(out, tensor, out_size, target)

          out_size == 1 and norm_axes != [] ->
            res =
              run_eager_plan(
                {:reduce_1d, op, tensor.type, out.type},
                [flatten_tensor_view(tensor, in_size)],
                target
              )

            wrap_out(out, res.data)

          contiguous_axes?(norm_axes) ->
            dims = Tuple.to_list(tensor.shape)
            first = hd(norm_axes)
            last = List.last(norm_axes)
            o = product_range(dims, 0, first)
            r = product_range(dims, first, last - first + 1)
            i = product_range(dims, last + 1, rank - last - 1)

            res =
              run_eager_plan(
                {:reduce_3d, op, tensor.type, out.type},
                [view_tensor(tensor, {o, r, i})],
                target
              )

            wrap_out(out, res.data)

          true ->
            out_tmpl = out_template(out)
            jit_op(target, fn t -> apply(Nx.Defn.Expr, op, [out_tmpl, t, opts]) end, [tensor])
        end
    end
  end

  defp run_eager_arg_reduce(op, %T{} = out, %T{} = tensor, opts) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    out_size = Types.shape_size(out.shape)
    in_size = Types.shape_size(tensor.shape)
    tie_break = Keyword.get(opts, :tie_break, :low)

    cond do
      out_size == 0 ->
        empty_tensor(out, target)

      in_size == 0 ->
        out_tmpl = out_template(out)
        jit_op(target, fn t -> apply(Nx.Defn.Expr, op, [out_tmpl, t, opts]) end, [tensor])

      Keyword.get(opts, :axis) == nil ->
        res =
          run_eager_plan(
            {:arg_reduce_1d, op, tensor.type, out.type, tie_break},
            [flatten_tensor_view(tensor, in_size)],
            target
          )

        wrap_out(out, res.data)

      true ->
        rank = tuple_size(tensor.shape)
        ax = normalize_axis(Keyword.fetch!(opts, :axis), rank)
        {o, r, i} = split_3d_axis(Tuple.to_list(tensor.shape), ax)

        res =
          run_eager_plan(
            {:arg_reduce_3d, op, tensor.type, out.type, tie_break},
            [view_tensor(tensor, {o, r, i})],
            target
          )

        wrap_out(out, res.data)
    end
  end

  defp run_eager_sort(op, %T{} = out, %T{} = tensor, opts) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    size = Types.shape_size(out.shape)

    if size == 0 do
      empty_tensor(out, target)
    else
      rank = tuple_size(tensor.shape)
      ax = normalize_axis(Keyword.get(opts, :axis, rank - 1), rank)
      direction = Keyword.get(opts, :direction, :asc)
      stable = Keyword.get(opts, :stable, false)
      {o, r, i} = split_3d_axis(Tuple.to_list(tensor.shape), ax)

      res =
        run_eager_plan(
          {:sort_3d, op, tensor.type, out.type, direction, stable},
          [view_tensor(tensor, {o, r, i})],
          target
        )

      wrap_out(out, res.data)
    end
  end

  ## Unified Canonical Dynamic Eager Plan Cache (Pure Data in ETS, Single Spec Source of Truth)

  defp run_eager_fill_1d(%T{} = out, %T{} = scalar_t, size, target) do
    plan = fetch_or_compile_eager_plan({:fill_1d, out.type}, target)
    res = Dynamic.execute_plan_with_dims(plan, {scalar_t}, {size})
    wrap_out(out, res.data)
  end

  defp run_eager_plan(spec, args, target) do
    plan = fetch_or_compile_eager_plan(spec, target)
    Dynamic.execute_plan(plan, args)
  end

  defp fetch_or_compile_eager_plan(spec, {device, device_id} = target) do
    key = {:dfm_eager_plan, spec, target}

    Coordinator.cache_fetch_or_store(key, fn ->
      {fun, tmpls} = eager_spec_definition(spec)
      compile_opts = compile_opts_for_target(device, device_id)
      {:store, Dynamic.compile_plan(fun, tmpls, compile_opts)}
    end)
  end

  defp eager_spec_definition({:fill_1d, type}) do
    fun = fn s, dummy ->
      Nx.Defn.Expr.broadcast(
        %T{type: type, shape: dummy.shape, names: [nil]},
        s,
        dummy.shape,
        []
      )
    end

    {fun, [Nx.template({}, type), DarkFlameMaster.dyn({:n}, {:u, 8})]}
  end

  defp eager_spec_definition({:unary, op, in_type, out_type}) do
    fun = fn x ->
      apply(Nx.Defn.Expr, op, [%T{type: out_type, shape: x.shape, names: [nil]}, x])
    end

    {fun, [DarkFlameMaster.dyn({:n}, in_type)]}
  end

  defp eager_spec_definition({:unary_donate, op, in_type, out_type}) do
    fun = fn x ->
      apply(Nx.Defn.Expr, op, [%T{type: out_type, shape: x.shape, names: [nil]}, x])
    end

    {fun, [DarkFlameMaster.dyn({:n}, in_type, donatable?: true)]}
  end

  defp eager_spec_definition({:binary, op, variant, t1_type, t2_type, out_type})
       when variant in [:same, :same_donate_lhs, :same_donate_rhs] do
    fun = fn a, b ->
      apply(Nx.Defn.Expr, op, [%T{type: out_type, shape: a.shape, names: [nil]}, a, b])
    end

    {fun,
     [
       DarkFlameMaster.dyn({:n}, t1_type, donatable?: variant == :same_donate_lhs),
       DarkFlameMaster.dyn({:n}, t2_type, donatable?: variant == :same_donate_rhs)
     ]}
  end

  defp eager_spec_definition({:binary, op, variant, t1_type, t2_type, out_type})
       when variant in [:scalar_rhs, :scalar_rhs_donate] do
    fun = fn a, b ->
      apply(Nx.Defn.Expr, op, [%T{type: out_type, shape: a.shape, names: [nil]}, a, b])
    end

    {fun,
     [
       DarkFlameMaster.dyn({:n}, t1_type, donatable?: variant == :scalar_rhs_donate),
       Nx.template({}, t2_type)
     ]}
  end

  defp eager_spec_definition({:binary, op, variant, t1_type, t2_type, out_type})
       when variant in [:scalar_lhs, :scalar_lhs_donate] do
    fun = fn a, b ->
      apply(Nx.Defn.Expr, op, [%T{type: out_type, shape: b.shape, names: [nil]}, a, b])
    end

    {fun,
     [
       Nx.template({}, t1_type),
       DarkFlameMaster.dyn({:n}, t2_type, donatable?: variant == :scalar_lhs_donate)
     ]}
  end

  defp eager_spec_definition({:binary, op, variant, t1_type, t2_type, out_type})
       when variant in [:bcast3d_rhs, :bcast3d_rhs_donate] do
    fun = fn a, b ->
      apply(Nx.Defn.Expr, op, [%T{type: out_type, shape: a.shape, names: [nil, nil, nil]}, a, b])
    end

    {fun,
     [
       DarkFlameMaster.dyn({:o, :m, :i}, t1_type, donatable?: variant == :bcast3d_rhs_donate),
       DarkFlameMaster.dyn({1, :m, 1}, t2_type)
     ]}
  end

  defp eager_spec_definition({:binary, op, variant, t1_type, t2_type, out_type})
       when variant in [:bcast3d_lhs, :bcast3d_lhs_donate] do
    fun = fn a, b ->
      apply(Nx.Defn.Expr, op, [%T{type: out_type, shape: b.shape, names: [nil, nil, nil]}, a, b])
    end

    {fun,
     [
       DarkFlameMaster.dyn({1, :m, 1}, t1_type),
       DarkFlameMaster.dyn({:o, :m, :i}, t2_type, donatable?: variant == :bcast3d_lhs_donate)
     ]}
  end

  defp eager_spec_definition({:binary, op, :outer_bcast, t1_type, t2_type, out_type}) do
    fun = fn a, b ->
      {m, _} = a.shape
      {_, n} = b.shape
      apply(Nx.Defn.Expr, op, [%T{type: out_type, shape: {m, n}, names: [nil, nil]}, a, b])
    end

    {fun,
     [
       DarkFlameMaster.dyn({:m, 1}, t1_type),
       DarkFlameMaster.dyn({1, :n}, t2_type)
     ]}
  end

  defp eager_spec_definition({:binary, op, :outer_bcast_rev, t1_type, t2_type, out_type}) do
    fun = fn a, b ->
      {_, n} = a.shape
      {m, _} = b.shape
      apply(Nx.Defn.Expr, op, [%T{type: out_type, shape: {m, n}, names: [nil, nil]}, a, b])
    end

    {fun,
     [
       DarkFlameMaster.dyn({1, :n}, t1_type),
       DarkFlameMaster.dyn({:m, 1}, t2_type)
     ]}
  end

  defp eager_spec_definition({kind, x_type, lo_type, hi_type, out_type})
       when kind in [:clip, :clip_donate] do
    fun = fn x, lo, hi ->
      Nx.Defn.Expr.clip(%T{type: out_type, shape: x.shape, names: [nil]}, x, lo, hi)
    end

    {fun,
     [
       DarkFlameMaster.dyn({:n}, x_type, donatable?: kind == :clip_donate),
       Nx.template({}, lo_type),
       Nx.template({}, hi_type)
     ]}
  end

  defp eager_spec_definition({:select, {pk, tk, fk}, p_type, t_type, f_type, out_type}) do
    eager_spec_definition({:select_donate, :none, {pk, tk, fk}, p_type, t_type, f_type, out_type})
  end

  defp eager_spec_definition(
         {:select_donate, don_slot, {pk, tk, fk}, p_type, t_type, f_type, out_type}
       ) do
    fun = fn p, t, f ->
      shape =
        cond do
          pk == :vec -> p.shape
          tk == :vec -> t.shape
          true -> f.shape
        end

      Nx.Defn.Expr.select(%T{type: out_type, shape: shape, names: [nil]}, p, t, f)
    end

    {fun,
     [
       select_tmpl(pk, p_type, don_slot == :pred),
       select_tmpl(tk, t_type, don_slot == :on_true),
       select_tmpl(fk, f_type, don_slot == :on_false)
     ]}
  end

  defp eager_spec_definition({:slice_3d, type}) do
    fun = fn t, start, len_w ->
      {o, _d, i} = t.shape
      {len} = len_w.shape

      Nx.Defn.Expr.slice(
        %T{type: type, shape: {o, len, i}, names: [nil, nil, nil]},
        t,
        [0, start, 0],
        [o, len, i],
        [1, 1, 1]
      )
    end

    {fun,
     [
       DarkFlameMaster.dyn({:o, :d, :i}, type),
       Nx.template({}, {:s, 64}),
       DarkFlameMaster.dyn({:len}, {:u, 8})
     ]}
  end

  defp eager_spec_definition({:concat_3d, type}) do
    fun = fn a, b ->
      {o, r1, i} = a.shape
      {_, r2, _} = b.shape

      Nx.Defn.Expr.concatenate(
        %T{type: type, shape: {o, r1 + r2, i}, names: [nil, nil, nil]},
        [a, b],
        1
      )
    end

    {fun,
     [
       DarkFlameMaster.dyn({:o, :r1, :i}, type),
       DarkFlameMaster.dyn({:o, :r2, :i}, type)
     ]}
  end

  defp eager_spec_definition({:reverse_3d, type}) do
    fun = fn x ->
      Nx.Defn.Expr.reverse(%T{type: type, shape: x.shape, names: [nil, nil, nil]}, x, [1])
    end

    {fun, [DarkFlameMaster.dyn({:o, :r, :i}, type)]}
  end

  defp eager_spec_definition({:cumulative_scan_3d, scan_op, type, rev}) do
    nx_fn =
      case scan_op do
        :sum -> &Nx.cumulative_sum/2
        :product -> &Nx.cumulative_product/2
        :min -> &Nx.cumulative_min/2
        :max -> &Nx.cumulative_max/2
      end

    fun = fn x -> nx_fn.(x, axis: 1, reverse: rev) end
    {fun, [DarkFlameMaster.dyn({:o, :s, :i}, type)]}
  end

  defp eager_spec_definition({:transpose, axes, type}) do
    rank = length(axes)
    names = List.duplicate(nil, rank)

    fun = fn x ->
      out_shape = axes |> Enum.map(&elem(x.shape, &1)) |> List.to_tuple()
      Nx.Defn.Expr.transpose(%T{type: type, shape: out_shape, names: names}, x, axes)
    end

    dyn_shape = 0..(rank - 1)//1 |> Enum.map(&:"d#{&1}") |> List.to_tuple()
    {fun, [DarkFlameMaster.dyn(dyn_shape, type)]}
  end

  defp eager_spec_definition({:reduce_1d, op, in_type, out_type}) do
    fun = fn x ->
      apply(Nx.Defn.Expr, op, [
        %T{type: out_type, shape: {}, names: []},
        x,
        [axes: [0], keep_axes: false]
      ])
    end

    {fun, [DarkFlameMaster.dyn({:n}, in_type)]}
  end

  defp eager_spec_definition({:reduce_3d, op, in_type, out_type}) do
    fun = fn x ->
      {o, _r, i} = x.shape

      apply(Nx.Defn.Expr, op, [
        %T{type: out_type, shape: {o, i}, names: [nil, nil]},
        x,
        [axes: [1], keep_axes: false]
      ])
    end

    {fun, [DarkFlameMaster.dyn({:o, :r, :i}, in_type)]}
  end

  defp eager_spec_definition({:arg_reduce_1d, op, in_type, out_type, tie_break}) do
    fun = fn x ->
      apply(Nx.Defn.Expr, op, [
        %T{type: out_type, shape: {}, names: []},
        x,
        [axis: 0, keep_axis: false, tie_break: tie_break]
      ])
    end

    {fun, [DarkFlameMaster.dyn({:n}, in_type)]}
  end

  defp eager_spec_definition({:arg_reduce_3d, op, in_type, out_type, tie_break}) do
    fun = fn x ->
      {o, _r, i} = x.shape

      apply(Nx.Defn.Expr, op, [
        %T{type: out_type, shape: {o, i}, names: [nil, nil]},
        x,
        [axis: 1, keep_axis: false, tie_break: tie_break]
      ])
    end

    {fun, [DarkFlameMaster.dyn({:o, :r, :i}, in_type)]}
  end

  defp eager_spec_definition({:top_k_2d, type, k}) do
    fun = fn x -> Nx.top_k(x, k: k) end
    {fun, [DarkFlameMaster.dyn({:r, :c}, type)]}
  end

  defp eager_spec_definition({:sort_3d, op, in_type, out_type, direction, stable}) do
    fun = fn x ->
      apply(Nx.Defn.Expr, op, [
        %T{type: out_type, shape: x.shape, names: [nil, nil, nil]},
        x,
        [axis: 1, direction: direction, stable: stable]
      ])
    end

    {fun, [DarkFlameMaster.dyn({:o, :r, :i}, in_type)]}
  end

  defp eager_spec_definition({:dot, :dot_1d, type}) do
    fun = fn a, b ->
      Nx.Defn.Expr.dot(%T{type: type, shape: {}, names: []}, a, [0], [], b, [0], [])
    end

    {fun, [DarkFlameMaster.dyn({:k}, type), DarkFlameMaster.dyn({:k}, type)]}
  end

  defp eager_spec_definition({:dot, :dot_2d_nn, type}) do
    fun = fn a, b ->
      {m, _k} = a.shape
      {_k2, n} = b.shape
      Nx.Defn.Expr.dot(%T{type: type, shape: {m, n}, names: [nil, nil]}, a, [1], [], b, [0], [])
    end

    {fun,
     [
       DarkFlameMaster.dyn({:m, :k}, type),
       DarkFlameMaster.dyn({:k, :n}, type)
     ]}
  end

  defp eager_spec_definition({:dot, :dot_2d_nt, type}) do
    fun = fn a, b ->
      {m, _k} = a.shape
      {n, _k2} = b.shape
      Nx.Defn.Expr.dot(%T{type: type, shape: {m, n}, names: [nil, nil]}, a, [1], [], b, [1], [])
    end

    {fun,
     [
       DarkFlameMaster.dyn({:m, :k}, type),
       DarkFlameMaster.dyn({:n, :k}, type)
     ]}
  end

  defp eager_spec_definition({:dot, :dot_2d_tn, type}) do
    fun = fn a, b ->
      {_k, m} = a.shape
      {_k2, n} = b.shape
      Nx.Defn.Expr.dot(%T{type: type, shape: {m, n}, names: [nil, nil]}, a, [0], [], b, [0], [])
    end

    {fun,
     [
       DarkFlameMaster.dyn({:k, :m}, type),
       DarkFlameMaster.dyn({:k, :n}, type)
     ]}
  end

  defp eager_spec_definition({:dot, :dot_3d_nn, type}) do
    fun = fn a, b ->
      {bs, m, _k} = a.shape
      {_bs2, _k2, n} = b.shape

      Nx.Defn.Expr.dot(
        %T{type: type, shape: {bs, m, n}, names: [nil, nil, nil]},
        a,
        [2],
        [0],
        b,
        [1],
        [0]
      )
    end

    {fun,
     [
       DarkFlameMaster.dyn({:b, :m, :k}, type),
       DarkFlameMaster.dyn({:b, :k, :n}, type)
     ]}
  end

  defp eager_spec_definition({:dot, :dot_3d_nt, type}) do
    fun = fn a, b ->
      {bs, m, _k} = a.shape
      {_bs2, n, _k2} = b.shape

      Nx.Defn.Expr.dot(
        %T{type: type, shape: {bs, m, n}, names: [nil, nil, nil]},
        a,
        [2],
        [0],
        b,
        [2],
        [0]
      )
    end

    {fun,
     [
       DarkFlameMaster.dyn({:b, :m, :k}, type),
       DarkFlameMaster.dyn({:b, :n, :k}, type)
     ]}
  end

  defp eager_spec_definition({:dot, :dot_3d_tn, type}) do
    fun = fn a, b ->
      {bs, _k, m} = a.shape
      {_bs2, _k2, n} = b.shape

      Nx.Defn.Expr.dot(
        %T{type: type, shape: {bs, m, n}, names: [nil, nil, nil]},
        a,
        [1],
        [0],
        b,
        [1],
        [0]
      )
    end

    {fun,
     [
       DarkFlameMaster.dyn({:b, :k, :m}, type),
       DarkFlameMaster.dyn({:b, :k, :n}, type)
     ]}
  end

  defp eager_spec_definition({:fft, op, in_type, out_type, eps}) do
    fun = fn x ->
      {b, n} = x.shape

      apply(Nx.Defn.Expr, op, [
        %T{type: out_type, shape: {b, n}, names: [nil, nil]},
        x,
        [axis: 1, length: n, eps: eps]
      ])
    end

    {fun, [DarkFlameMaster.dyn({:b, :n}, in_type)]}
  end

  defp eager_spec_definition({:eigh, in_type, _w_type, _v_type, max_iter, eps}) do
    fun = fn x -> Nx.LinAlg.eigh(x, max_iter: max_iter, eps: eps) end
    {fun, [DarkFlameMaster.dyn({:b, :n, :n}, in_type)]}
  end

  defp select_tmpl(:vec, type, donatable?),
    do: DarkFlameMaster.dyn({:n}, type, donatable?: donatable?)

  defp select_tmpl(:scalar, type, _donatable?), do: Nx.template({}, type)

  ## Canonical Shape Classification Helpers

  defp trailing_repeat_broadcast?(src_shape, out_shape, axes) do
    src_dims = Tuple.to_list(src_shape)
    out_dims = Tuple.to_list(out_shape)

    src_non_unit =
      src_dims
      |> Enum.zip(axes)
      |> Enum.reject(fn {d, _ax} -> d == 1 end)

    case src_non_unit do
      [] ->
        true

      [{_, first_ax} | _] ->
        strictly_asc? =
          src_non_unit
          |> Enum.map(&elem(&1, 1))
          |> then(&(&1 == Enum.sort(Enum.uniq(&1))))

        out_non_unit_tail =
          out_dims
          |> Enum.with_index()
          |> Enum.filter(fn {d, ax} -> ax >= first_ax and d != 1 end)

        strictly_asc? and src_non_unit == out_non_unit_tail
    end
  end

  defp identity_transpose?(shape, axes) do
    dims = Tuple.to_list(shape)
    non_unit_axes = Enum.filter(axes, &(Enum.at(dims, &1) > 1))
    non_unit_axes == Enum.sort(non_unit_axes)
  end

  defp classify_binary_broadcast(s1, s2, out_shape, t1_size, t2_size, size) do
    out_dims = Tuple.to_list(out_shape)
    out_rank = length(out_dims)
    s1_pad = left_pad_ones(Tuple.to_list(s1), out_rank)
    s2_pad = left_pad_ones(Tuple.to_list(s2), out_rank)

    cond do
      t1_size == size ->
        case contiguous_bcast_3d(s2_pad, out_dims) do
          {:ok, o, m, i} -> {:bcast3d_rhs, o, m, i}
          :no -> :fallback
        end

      t2_size == size ->
        case contiguous_bcast_3d(s1_pad, out_dims) do
          {:ok, o, m, i} -> {:bcast3d_lhs, o, m, i}
          :no -> :fallback
        end

      t1_size * t2_size == size ->
        cond do
          outer_split?(s1_pad, s2_pad, out_dims) -> {:outer_bcast, t1_size, t2_size}
          outer_split?(s2_pad, s1_pad, out_dims) -> {:outer_bcast_rev, t2_size, t1_size}
          true -> :fallback
        end

      true ->
        :fallback
    end
  end

  defp contiguous_bcast_3d(small_pad, out_dims) do
    out_rank = length(out_dims)

    non_unit_idxs =
      small_pad
      |> Enum.with_index()
      |> Enum.flat_map(fn {d, ax} -> if d != 1, do: [ax], else: [] end)

    case non_unit_idxs do
      [] ->
        :no

      [first | _] ->
        last = List.last(non_unit_idxs)

        contiguous? =
          Enum.all?(first..last, fn ax ->
            Enum.at(small_pad, ax) == Enum.at(out_dims, ax)
          end)

        if contiguous? do
          o = product_range(out_dims, 0, first)
          m = product_range(out_dims, first, last - first + 1)
          i = product_range(out_dims, last + 1, out_rank - last - 1)
          {:ok, o, m, i}
        else
          :no
        end
    end
  end

  defp outer_split?(lhs_pad, rhs_pad, out_dims) do
    rank = length(out_dims)

    rank >= 2 and
      Enum.any?(1..(rank - 1), fn split ->
        {l_pre, l_suf} = Enum.split(lhs_pad, split)
        {r_pre, r_suf} = Enum.split(rhs_pad, split)
        {o_pre, o_suf} = Enum.split(out_dims, split)

        l_pre == o_pre and Enum.all?(l_suf, &(&1 == 1)) and
          Enum.all?(r_pre, &(&1 == 1)) and r_suf == o_suf
      end)
  end

  defp classify_1d_arg(%T{} = t, size) do
    t_size = Types.shape_size(t.shape)

    cond do
      t_size == size -> {:ok, :vec, flatten_tensor_view(t, size)}
      t_size == 1 -> {:ok, :scalar, scalar_tensor_view(t)}
      true -> :fallback
    end
  end

  defp classify_dynamic_dot(l_shape, c1, b1, r_shape, c2, b2) do
    r1 = tuple_size(l_shape)
    r2 = tuple_size(r_shape)
    l_dims = Tuple.to_list(l_shape)

    cond do
      b1 == [] and b2 == [] ->
        case {r1, c1, r2, c2} do
          {1, [0], 1, [0]} ->
            {:ok, :dot_1d, l_shape, r_shape}

          {2, [1], 2, [0]} ->
            {:ok, :dot_2d_nn, l_shape, r_shape}

          {2, [1], 2, [1]} ->
            {:ok, :dot_2d_nt, l_shape, r_shape}

          {2, [0], 2, [0]} ->
            {:ok, :dot_2d_tn, l_shape, r_shape}

          {2, [1], 1, [0]} ->
            {:ok, :dot_2d_nn, l_shape, {elem(r_shape, 0), 1}}

          {2, [0], 1, [0]} ->
            {:ok, :dot_2d_tn, l_shape, {elem(r_shape, 0), 1}}

          {1, [0], 2, [0]} ->
            {:ok, :dot_2d_nn, {1, elem(l_shape, 0)}, r_shape}

          {1, [0], 2, [1]} ->
            {:ok, :dot_2d_nt, {1, elem(l_shape, 0)}, r_shape}

          {r1, [c1_ax], 2, [0]} when r1 >= 3 and c1_ax == r1 - 1 ->
            k = elem(l_shape, r1 - 1)
            m = div(Types.shape_size(l_shape), k)
            {:ok, :dot_2d_nn, {m, k}, r_shape}

          {r1, [c1_ax], 2, [1]} when r1 >= 3 and c1_ax == r1 - 1 ->
            k = elem(l_shape, r1 - 1)
            m = div(Types.shape_size(l_shape), k)
            {:ok, :dot_2d_nt, {m, k}, r_shape}

          _ ->
            :fallback
        end

      r1 == r2 and r1 >= 3 and b1 == b2 and b1 == Enum.to_list(0..(r1 - 3)) ->
        batch = product_range(l_dims, 0, r1 - 2)
        l_a = elem(l_shape, r1 - 2)
        l_b = elem(l_shape, r1 - 1)
        r_a = elem(r_shape, r2 - 2)
        r_b = elem(r_shape, r2 - 1)

        case {c1, c2} do
          {[c1_ax], [c2_ax]} when c1_ax == r1 - 1 and c2_ax == r2 - 2 ->
            {:ok, :dot_3d_nn, {batch, l_a, l_b}, {batch, r_a, r_b}}

          {[c1_ax], [c2_ax]} when c1_ax == r1 - 1 and c2_ax == r2 - 1 ->
            {:ok, :dot_3d_nt, {batch, l_a, l_b}, {batch, r_a, r_b}}

          {[c1_ax], [c2_ax]} when c1_ax == r1 - 2 and c2_ax == r2 - 2 ->
            {:ok, :dot_3d_tn, {batch, l_a, l_b}, {batch, r_a, r_b}}

          _ ->
            :fallback
        end

      r1 >= 3 and r2 == r1 - 1 and b1 == b2 and b1 == Enum.to_list(0..(r1 - 3)) and
        c1 == [r1 - 1] and c2 == [r2 - 1] ->
        batch = product_range(l_dims, 0, r1 - 2)
        m = elem(l_shape, r1 - 2)
        k = elem(l_shape, r1 - 1)
        {:ok, :dot_3d_nn, {batch, m, k}, {batch, k, 1}}

      true ->
        :fallback
    end
  end

  defp left_pad_ones(dims, target_rank) do
    List.duplicate(1, target_rank - length(dims)) ++ dims
  end

  defp contiguous_axes?([]), do: false
  defp contiguous_axes?([_]), do: true

  defp contiguous_axes?(sorted_axes) do
    first = hd(sorted_axes)
    last = List.last(sorted_axes)
    last - first + 1 == length(sorted_axes)
  end

  defp split_3d_axis(dims, ax) do
    o = product_range(dims, 0, ax)
    r = Enum.at(dims, ax)
    i = product_range(dims, ax + 1, length(dims) - ax - 1)
    {o, r, i}
  end

  defp product_range(_dims, _start, count) when count <= 0, do: 1

  defp product_range(dims, start, count) do
    dims
    |> Enum.slice(start, count)
    |> Enum.reduce(1, &*/2)
  end

  defp normalize_axis(axis, rank) when axis < 0, do: axis + rank
  defp normalize_axis(axis, _rank), do: axis

  defp backend_opts({:cpu, _}), do: [device: :cpu]
  defp backend_opts({:gpu, device_id}), do: [device: :gpu, device_id: device_id]

  defp compile_opts_for_target(:gpu, device_id) do
    [device: :gpu, device_id: device_id, output_backend: __MODULE__]
  end

  defp compile_opts_for_target(:cpu, _device_id) do
    [device: :cpu, output_backend: __MODULE__]
  end

  defp empty_tensor(out, {:cpu, _}), do: from_binary(out, <<>>, device: :cpu)

  defp empty_tensor(out, {:gpu, device_id}),
    do: from_binary(out, <<>>, device: :gpu, device_id: device_id)

  defp wrap_out(%T{} = out, data), do: %{out | data: data, donatable?: false}

  defp out_template(%T{} = out), do: Nx.to_template(%{out | donatable?: false})

  defp clear_donatable_deep(%T{} = t), do: %{t | donatable?: false}

  defp clear_donatable_deep(list) when is_list(list),
    do: Enum.map(list, &clear_donatable_deep/1)

  defp clear_donatable_deep(tuple) when is_tuple(tuple),
    do: tuple |> Tuple.to_list() |> Enum.map(&clear_donatable_deep/1) |> List.to_tuple()

  defp clear_donatable_deep(map) when is_map(map) and not is_struct(map),
    do: Map.new(map, fn {k, v} -> {k, clear_donatable_deep(v)} end)

  defp clear_donatable_deep(%_mod{} = struct) do
    case Nx.Container.impl_for(struct) do
      nil ->
        struct

      _impl ->
        {res, :ok} =
          Nx.Container.traverse(struct, :ok, fn leaf, :ok ->
            {clear_donatable_deep(leaf), :ok}
          end)

        res
    end
  end

  defp clear_donatable_deep(other), do: other

  defp out_template_deep(%T{} = t), do: out_template(t)

  defp out_template_deep(list) when is_list(list),
    do: Enum.map(list, &out_template_deep/1)

  defp out_template_deep(tuple) when is_tuple(tuple),
    do: tuple |> Tuple.to_list() |> Enum.map(&out_template_deep/1) |> List.to_tuple()

  defp out_template_deep(map) when is_map(map) and not is_struct(map),
    do: Map.new(map, fn {k, v} -> {k, out_template_deep(v)} end)

  defp out_template_deep(%_mod{} = struct) do
    case Nx.Container.impl_for(struct) do
      nil ->
        struct

      _impl ->
        {res, :ok} =
          Nx.Container.traverse(struct, :ok, fn leaf, :ok ->
            {out_template_deep(leaf), :ok}
          end)

        res
    end
  end

  defp out_template_deep(other), do: other

  defp gpu_donatable?(
         %T{donatable?: true, data: %__MODULE__{device: :gpu, device_id: did}},
         {:gpu, did}
       ),
       do: true

  defp gpu_donatable?(_, _), do: false

  defp flatten_tensor_view(%T{} = t, size, donatable? \\ false) do
    %{t | shape: {size}, names: [nil], vectorized_axes: [], donatable?: donatable?}
  end

  defp scalar_tensor_view(%T{} = t) do
    %{t | shape: {}, names: [], vectorized_axes: [], donatable?: false}
  end

  defp view_tensor(%T{} = t, shape, donatable? \\ false) do
    %{
      t
      | shape: shape,
        names: List.duplicate(nil, tuple_size(shape)),
        vectorized_axes: [],
        donatable?: donatable?
    }
  end

  defp strip_names(%T{} = t) do
    %{
      t
      | names: List.duplicate(nil, tuple_size(t.shape)),
        vectorized_axes: [],
        donatable?: false
    }
  end

  defp jit_op(target, fun, args, preserve_donation? \\ false)

  defp jit_op({:gpu, device_id}, fun, args, preserve_donation?) do
    call_args = if preserve_donation?, do: args, else: clear_donatable_deep(args)

    Nx.Defn.jit_apply(fun, call_args,
      compiler: DarkFlameMaster,
      device: :gpu,
      device_id: device_id,
      output_backend: __MODULE__,
      on_conflict: :force
    )
  end

  defp jit_op({:cpu, _}, fun, args, _preserve_donation?) do
    Nx.Defn.jit_apply(fun, clear_donatable_deep(args),
      compiler: DarkFlameMaster,
      device: :cpu,
      output_backend: __MODULE__,
      on_conflict: :force
    )
  end

  defp validate_opts!(opts) do
    unless Keyword.keyword?(opts) do
      raise ArgumentError,
            "expected keyword list options for DarkFlameMaster.Backend, got: #{inspect(opts)}"
    end

    if Keyword.has_key?(opts, :target) do
      raise ArgumentError,
            "unknown option :target for DarkFlameMaster.Backend; use :device (:cpu or :gpu) instead"
    end

    case Keyword.keys(opts) -- [:device, :device_id] do
      [] ->
        :ok

      unknown ->
        raise ArgumentError,
              "unknown DarkFlameMaster.Backend option(s): #{inspect(Enum.uniq(unknown))}"
    end

    device = Keyword.get(opts, :device, :cpu)

    unless device in [:cpu, :gpu] do
      raise ArgumentError,
            "invalid :device option for DarkFlameMaster.Backend: #{inspect(device)}, expected :cpu or :gpu"
    end

    device_id = Keyword.get(opts, :device_id, 0)

    unless is_integer(device_id) and device_id >= 0 do
      raise ArgumentError,
            "invalid :device_id option for DarkFlameMaster.Backend: #{inspect(device_id)}, expected a non-negative integer"
    end

    [device: device, device_id: device_id]
  end

  defp target_from_opts(opts) do
    norm = validate_opts!(opts)

    case Keyword.fetch!(norm, :device) do
      :cpu -> {:cpu, nil}
      :gpu -> {:gpu, Keyword.fetch!(norm, :device_id)}
    end
  end

  defp infer_target(tensors) do
    gpu_ids =
      tensors
      |> Enum.flat_map(fn
        %T{data: %__MODULE__{device: :gpu, device_id: did}} -> [did]
        _ -> []
      end)
      |> Enum.uniq()

    case gpu_ids do
      [did] ->
        {:gpu, did}

      [d1, d2 | _] ->
        raise ArgumentError,
              "cannot combine DarkFlameMaster.Backend GPU tensors on different devices: device #{d1} and device #{d2}"

      [] ->
        {:cpu, nil}
    end
  end

  defp full_binary(%T{data: %__MODULE__{ref: bin, device: :cpu}}) when is_binary(bin), do: bin

  defp full_binary(%T{data: %__MODULE__{ref: ref, device: :gpu}}) do
    case GPU.to_binary(ref) do
      {:ok, bin} ->
        bin

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot read from a deallocated DarkFlameMaster.Backend tensor"

      {:error, reason} ->
        raise RuntimeError, "GPU download failed: #{inspect(reason)}"
    end
  end

  defp min_elements(%T{shape: shape}, :infinity), do: Types.shape_size(shape)
  defp min_elements(%T{shape: shape}, limit), do: min(Types.shape_size(shape), limit)

  if Application.compile_env(:dark_flame_master, :add_backend_on_inspect, true) do
    defp maybe_add_signature(result, %T{data: %__MODULE__{device: :cpu}}) do
      Inspect.Algebra.concat(["DarkFlameMaster.Backend<cpu>", Inspect.Algebra.line(), result])
    end

    defp maybe_add_signature(result, %T{data: %__MODULE__{device: :gpu, device_id: did}}) do
      Inspect.Algebra.concat([
        "DarkFlameMaster.Backend<gpu:#{did}>",
        Inspect.Algebra.line(),
        result
      ])
    end
  else
    defp maybe_add_signature(result, _tensor), do: result
  end
end
