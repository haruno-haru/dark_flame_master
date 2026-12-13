defmodule DarkFlameMaster.Backend do
  @moduledoc """
  Device-resident GPU `Nx.Backend` backed by persistent refcounted Mojo `DeviceBuffer`
  NIF resources.

  Tensors allocated on `DarkFlameMaster.Backend` stay resident in GPU memory across compiled
  `DarkFlameMaster` `Nx.defn` invocations with zero host-to-device or device-to-host copies.
  """

  @behaviour Nx.Backend

  alias DarkFlameMaster.{CustomKernel, GPU, Types}
  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Tensor, as: T

  @enforce_keys [:ref]
  defstruct [:ref, device: :gpu]

  @type t :: %__MODULE__{ref: reference(), device: :gpu}

  @impl true
  def init(opts) do
    Keyword.validate!(opts, [:device])
  end

  @impl true
  def from_binary(%T{type: type} = out, binary, _backend_options) when is_binary(binary) do
    Types.validate_target_type!(type, :gpu)

    case GPU.from_binary(binary) do
      {:ok, ref} ->
        %{out | data: %__MODULE__{ref: ref, device: :gpu}}

      {:error, %OutOfMemoryError{} = err} ->
        raise err

      {:error, reason} ->
        raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
    end
  end

  @impl true
  def to_binary(%T{type: type, data: %__MODULE__{ref: ref}}, limit) do
    byte_limit = limit * Types.byte_width(type)

    case GPU.to_binary(ref) do
      {:ok, bin} ->
        if byte_limit < byte_size(bin), do: binary_part(bin, 0, byte_limit), else: bin

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot read from a deallocated DarkFlameMaster.Backend tensor"

      {:error, reason} ->
        raise RuntimeError, "GPU download failed: #{inspect(reason)}"
    end
  end

  @impl true
  def backend_copy(%T{} = tensor, Nx.BinaryBackend, backend_options) do
    Nx.BinaryBackend.from_binary(tensor, full_binary(tensor), backend_options)
  end

  def backend_copy(%T{data: %__MODULE__{}} = tensor, __MODULE__, backend_options) do
    from_binary(tensor, full_binary(tensor), backend_options)
  end

  def backend_copy(%T{} = tensor, backend, backend_options) do
    backend.from_binary(tensor, full_binary(tensor), backend_options)
  end

  @impl true
  def backend_transfer(%T{} = tensor, __MODULE__, _backend_options) do
    tensor
  end

  def backend_transfer(%T{} = tensor, backend, backend_options) do
    transferred = backend_copy(tensor, backend, backend_options)
    backend_deallocate(tensor)
    transferred
  end

  @impl true
  def backend_deallocate(%T{data: %__MODULE__{ref: ref}}) do
    GPU.deallocate(ref)
  end

  @impl true
  def constant(%T{} = out, scalar, backend_options) do
    bin_tensor = Nx.BinaryBackend.constant(out, scalar, [])
    from_binary(out, Nx.to_binary(bin_tensor), backend_options)
  end

  @impl true
  def eye(%T{} = out, backend_options) do
    bin_tensor = Nx.BinaryBackend.eye(out, [])
    from_binary(out, Nx.to_binary(bin_tensor), backend_options)
  end

  @impl true
  def iota(%T{} = out, axis, backend_options) do
    bin_tensor = Nx.BinaryBackend.iota(out, axis, [])
    from_binary(out, Nx.to_binary(bin_tensor), backend_options)
  end

  @impl true
  def to_batched(%T{} = out, %T{} = tensor, opts) do
    bin_tensor = to_host_tensor(tensor)

    Nx.BinaryBackend.to_batched(out, bin_tensor, opts)
    |> Stream.map(&from_binary(&1, Nx.to_binary(&1), []))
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
  def from_pointer(_out, _pointer, _mode, _backend_options, _pointer_options) do
    raise ArgumentError, "from_pointer/5 is not supported on DarkFlameMaster.Backend"
  end

  @impl true
  def to_pointer(_tensor, _mode) do
    raise ArgumentError, "to_pointer/2 is not supported on DarkFlameMaster.Backend"
  end

  @impl true
  def block(%CustomKernel{} = spec, output, args, fun) do
    if CustomKernel.supports_target?(spec, :gpu) do
      Nx.Defn.jit_apply(
        fn arg_tuple -> Nx.block(spec, Tuple.to_list(arg_tuple), output, fun) end,
        [List.to_tuple(args)],
        compiler: DarkFlameMaster,
        target: :gpu
      )
    else
      apply(fun, [spec | args])
    end
  end

  def block(struct, _output, args, fun) do
    apply(fun, [struct | args])
  end

  # Delegate remaining eager Nx.Backend callbacks cleanly via host BinaryBackend fallback,
  # re-uploading results to GPU. Hot computation should use `Nx.defn` with `compiler: DarkFlameMaster`.
  @implemented [
    init: 1,
    from_binary: 3,
    to_binary: 2,
    backend_copy: 3,
    backend_transfer: 3,
    backend_deallocate: 1,
    constant: 3,
    eye: 2,
    iota: 3,
    to_batched: 3,
    inspect: 2,
    from_pointer: 5,
    to_pointer: 2,
    block: 4
  ]

  for {fun, arity} <- Nx.Backend.behaviour_info(:callbacks) -- @implemented do
    args = Macro.generate_arguments(arity, __MODULE__)

    @impl true
    def unquote(fun)(unquote_splicing(args)) do
      host_args = Enum.map([unquote_splicing(args)], &convert_arg_to_host/1)
      result = apply(Nx.BinaryBackend, unquote(fun), host_args)
      convert_result_to_gpu(result)
    end
  end

  defp convert_arg_to_host(%T{data: %__MODULE__{}} = t), do: to_host_tensor(t)
  defp convert_arg_to_host(list) when is_list(list), do: Enum.map(list, &convert_arg_to_host/1)
  defp convert_arg_to_host(other), do: other

  defp convert_result_to_gpu(%T{data: %Nx.BinaryBackend{state: bin}} = t) do
    from_binary(t, bin, [])
  end

  defp convert_result_to_gpu(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.map(&convert_result_to_gpu/1) |> List.to_tuple()
  end

  defp convert_result_to_gpu(other), do: other

  defp to_host_tensor(%T{data: %__MODULE__{}} = t) do
    %{t | data: %Nx.BinaryBackend{state: full_binary(t)}}
  end

  defp full_binary(%T{data: %__MODULE__{ref: ref}}) do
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

  defp maybe_add_signature(result, %T{data: %__MODULE__{device: dev}}) do
    Inspect.Algebra.concat(["DarkFlameMaster.Backend<#{dev}>", Inspect.Algebra.line(), result])
  end
end
