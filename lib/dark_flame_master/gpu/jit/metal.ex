defmodule DarkFlameMaster.GPU.JIT.Metal do
  @moduledoc false

  @behaviour DarkFlameMaster.GPU.JIT.Backend

  import Bitwise

  alias DarkFlameMaster.Codegen.MSL.{Elementwise, Movement, Norm, Reduce}
  alias DarkFlameMaster.GPU.JIT.{IR, Kernel, KernelSig}
  alias DarkFlameMaster.GPU.JIT.KernelSig.Arg
  alias DarkFlameMaster.NIF

  @jit_desc_abi 1
  @jit_f_grid_stride 1
  @jit_f_idx32 2
  @no_alias 0xFF
  @no_dyn 0xFF
  @max_args 14
  @zero_arg_desc <<0::size(192)>>
  @desc_bytes 360

  @impl true
  @spec name() :: :metal
  def name, do: :metal

  @impl true
  @spec toolchain_id(map()) :: binary()
  def toolchain_id(device_info) when is_map(device_info) do
    bridge_abi = device_info |> Map.get(:bridge_abi, 10) |> to_string()
    jit_lang = device_info |> Map.get(:jit_lang, 400) |> to_string()
    device_name = device_info |> Map.get(:device_name, "") |> to_string()
    gpu_arch = device_info |> Map.get(:gpu_arch, "") |> to_string()
    os_build = device_info |> Map.get(:os_build, "") |> to_string()

    shader_validation =
      case Map.fetch(device_info, :shader_validation) do
        {:ok, v} -> normalize_flag(v)
        :error -> env_flag("MTL_SHADER_VALIDATION")
      end

    fields = [
      {"backend", "metal"},
      {"bridge_abi", bridge_abi},
      {"jit_lang", jit_lang},
      {"math", "safe"},
      {"fp", "precise"},
      {"shader_validation", shader_validation},
      {"device", device_name},
      {"arch", gpu_arch},
      {"os", os_build}
    ]

    Enum.map_join(fields, "|", fn {k, v} -> "#{k}=#{byte_size(v)}:#{v}" end)
  end

  defp env_flag(var) do
    case System.get_env(var) do
      v when v in [nil, "", "0"] -> "0"
      other -> other
    end
  end

  defp normalize_flag(v) when v in [nil, false, 0, "0", ""], do: "0"
  defp normalize_flag(true), do: "1"
  defp normalize_flag(v), do: to_string(v)

  @doc """
  Partitions a backend-neutral `IR` into Metal-compatible sub-IRs fitting within the
  14-argument ABI and single-alias-pair limits. Returns `{:ok, []}` for statically empty stages.
  """
  @spec partition_ir(IR.t()) :: {:ok, [IR.t()]} | {:unsupported, term()}
  def partition_ir(%IR{kind: kind} = ir) when kind in [:fused_elem, :split_elem] do
    Elementwise.partition_ir(ir)
  end

  def partition_ir(%IR{kind: :reduce} = ir), do: Reduce.partition_ir(ir)

  def partition_ir(%IR{kind: kind} = ir) when kind in [:softmax, :layer_norm],
    do: Norm.partition_ir(ir)

  def partition_ir(%IR{kind: kind} = ir) when kind in [:transpose, :concatenate],
    do: Movement.partition_ir(ir)

  def partition_ir(%IR{} = ir), do: {:ok, [ir]}

  @impl true
  @spec emit(IR.t()) :: {:ok, Kernel.t()} | {:unsupported, term()}
  def emit(%IR{kind: :raw, attrs: attrs}) when is_map(attrs) do
    build_kernel(attrs)
  end

  def emit(%IR{kind: kind} = ir) when kind in [:fused_elem, :split_elem] do
    with {:ok, spec} <- Elementwise.emit(ir) do
      build_kernel(spec)
    end
  end

  def emit(%IR{kind: :reduce} = ir) do
    with {:ok, spec} <- Reduce.emit(ir) do
      build_kernel(spec)
    end
  end

  def emit(%IR{kind: kind} = ir) when kind in [:softmax, :layer_norm] do
    with {:ok, spec} <- Norm.emit(ir) do
      build_kernel(spec)
    end
  end

  def emit(%IR{kind: kind} = ir) when kind in [:transpose, :concatenate] do
    with {:ok, spec} <- Movement.emit(ir) do
      build_kernel(spec)
    end
  end

  def emit(%IR{kind: kind}) do
    {:unsupported, {:stage_not_implemented, kind}}
  end

  @impl true
  @spec compile(
          reference(),
          Kernel.t(),
          {Path.t(), Path.t()} | {Path.t() | nil, Path.t(), Path.t()} | nil
        ) ::
          {:ok, reference(), map()} | {:error, term()}
  def compile(gpu_ctx, %Kernel{} = kernel, archive) do
    with {:ok, desc_bin} <- ensure_desc_bin(kernel) do
      NIF.gpu_jit_compile(
        gpu_ctx,
        kernel.source,
        {kernel.entry, kernel.entry_inplace},
        desc_bin,
        archive
      )
    end
  end

  @doc """
  Builds a content-addressed `%Kernel{}` with a validated 360-byte `DfmM4JitKernelDesc`
  binary and non-zero `key_tag`.
  """
  @spec build_kernel(map()) :: {:ok, Kernel.t()} | {:unsupported, term()}
  def build_kernel(%{source: source, entry: entry, sig: %KernelSig{} = sig} = spec)
      when is_binary(source) and byte_size(source) > 0 and is_binary(entry) and
             byte_size(entry) > 0 do
    entry_inplace = Map.get(spec, :entry_inplace)
    tg = Map.get(spec, :tg, {sig.tg_max, 1, 1})
    params_layout = Map.get(spec, :params_layout)
    grid_spec = Map.get(spec, :grid_spec)
    meta = Map.get(spec, :meta, %{})

    cond do
      :binary.match(source, <<0>>) != :nomatch ->
        {:unsupported, :nul_byte_in_source}

      :binary.match(entry, <<0>>) != :nomatch ->
        {:unsupported, :nul_byte_in_entry}

      not is_nil(entry_inplace) and
          (not is_binary(entry_inplace) or byte_size(entry_inplace) == 0) ->
        {:unsupported, :invalid_entry_inplace}

      is_binary(entry_inplace) and :binary.match(entry_inplace, <<0>>) != :nomatch ->
        {:unsupported, :nul_byte_in_entry_inplace}

      is_binary(entry_inplace) and not KernelSig.has_alias?(sig) ->
        {:unsupported, :inplace_requires_alias}

      true ->
        with :ok <- KernelSig.validate(sig),
             {:ok, template_desc} <- encode_desc(sig, 1) do
          digest = compute_kernel_digest(source, entry, entry_inplace, template_desc, tg)
          key = Base.encode16(digest, case: :lower)
          key_tag = Kernel.key_tag_from_digest(digest)
          {:ok, desc_bin} = encode_desc(sig, key_tag)

          {:ok,
           %Kernel{
             backend: :metal,
             key: key,
             key_tag: key_tag,
             source: source,
             entry: entry,
             entry_inplace: entry_inplace,
             sig: sig,
             desc_bin: desc_bin,
             params_layout: params_layout,
             grid_spec: grid_spec,
             tg: tg,
             meta: meta
           }}
        else
          {:error, reason} -> {:unsupported, reason}
        end
    end
  end

  def build_kernel(_), do: {:unsupported, :invalid_kernel_spec}

  @doc """
  Encodes a validated `KernelSig` and non-zero `key_tag` into the exact 360-byte
  `DfmM4JitKernelDesc` wire format checked by `dfm_m4_jit_desc_audit`.
  """
  @spec encode_desc(KernelSig.t(), pos_integer()) :: {:ok, binary()} | {:error, term()}
  def encode_desc(%KernelSig{} = sig, key_tag)
      when is_integer(key_tag) and key_tag >= 1 and key_tag <= 0xFFFFFFFF do
    with :ok <- KernelSig.validate(sig) do
      nargs = length(sig.args)
      {read_mask, write_mask, full_write_mask} = KernelSig.masks(sig)
      alias_a = sig.alias_a || @no_alias
      alias_b = sig.alias_b || @no_alias

      flags =
        if(sig.grid_stride, do: @jit_f_grid_stride, else: 0) |||
          if(sig.idx32, do: @jit_f_idx32, else: 0)

      header =
        <<@jit_desc_abi::unsigned-little-32, nargs::unsigned-8, sig.params_len::unsigned-8,
          alias_a::unsigned-8, alias_b::unsigned-8, read_mask::unsigned-little-16,
          write_mask::unsigned-little-16, full_write_mask::unsigned-little-16,
          sig.tg_multiple::unsigned-little-16, sig.tg_max::unsigned-little-16,
          flags::unsigned-little-16, key_tag::unsigned-little-32>>

      arg_bins = Enum.map(sig.args, &encode_arg_desc/1)
      pad_bins = List.duplicate(@zero_arg_desc, @max_args - nargs)
      desc_bin = IO.iodata_to_binary([header, arg_bins, pad_bins])
      {:ok, desc_bin}
    end
  end

  def encode_desc(%KernelSig{}, _key_tag), do: {:error, :invalid_key_tag}
  def encode_desc(_, _), do: {:error, :invalid_signature}

  @spec encode_desc!(KernelSig.t(), pos_integer()) :: binary()
  def encode_desc!(%KernelSig{} = sig, key_tag) do
    case encode_desc(sig, key_tag) do
      {:ok, bin} -> bin
      {:error, reason} -> raise ArgumentError, "invalid Metal JIT descriptor: #{inspect(reason)}"
    end
  end

  @spec desc_bytes() :: pos_integer()
  def desc_bytes, do: @desc_bytes

  defp encode_arg_desc(%Arg{} = arg) do
    access = KernelSig.access_bits(arg.access)
    full_write = if arg.full_write, do: 1, else: 0
    align = KernelSig.effective_align(arg)
    ndyn = length(arg.dyn_words)
    [d0, d1, d2, d3] = arg.dyn_words ++ List.duplicate(@no_dyn, 4 - ndyn)

    <<arg.const_elems::unsigned-little-64, access::unsigned-8, full_write::unsigned-8,
      arg.elem_bytes::unsigned-8, align::unsigned-8, ndyn::unsigned-8, d0::unsigned-8,
      d1::unsigned-8, d2::unsigned-8, d3::unsigned-8, 0::size(56)>>
  end

  defp ensure_desc_bin(%Kernel{desc_bin: bin})
       when is_binary(bin) and byte_size(bin) == @desc_bytes do
    {:ok, bin}
  end

  defp ensure_desc_bin(%Kernel{sig: %KernelSig{} = sig, key_tag: key_tag}) do
    encode_desc(sig, key_tag)
  end

  defp compute_kernel_digest(source, entry, entry_inplace, template_desc, {tx, ty, tz}) do
    ip_bin = entry_inplace || ""

    :crypto.hash(:sha256, [
      "dfm_jit_k1:",
      "metal:",
      <<byte_size(entry)::unsigned-little-32>>,
      entry,
      <<byte_size(ip_bin)::unsigned-little-32>>,
      ip_bin,
      <<tx::unsigned-little-32, ty::unsigned-little-32, tz::unsigned-little-32>>,
      <<byte_size(template_desc)::unsigned-little-32>>,
      template_desc,
      <<byte_size(source)::unsigned-little-32>>,
      source
    ])
  end
end
