defmodule DarkFlameMaster.GPU.BufferChecks do
  @moduledoc """
  Generic GPU buffer ownership, liveness, pointer-alias, and safe unpinned host
  read helpers used before in-place Metal 4 buffer donation.
  """

  alias DarkFlameMaster.{Backend, GPU, Metal4Plan}
  alias DarkFlameMaster.Metal4Plan.Inspect, as: PlanInspect

  @doc """
  Reads a small GPU tensor to a flat Elixir list without leaving a zero-copy NIF
  resource binary pinned on the caller's process heap (which would keep refcount > 1
  and prevent immediate in-place buffer donation).
  """
  @spec read_tensor_flat_list_unpinned!(Nx.Tensor.t()) :: [number()]
  def read_tensor_flat_list_unpinned!(%Nx.Tensor{data: %Backend{device: :gpu}} = tensor) do
    parent = self()
    tag = make_ref()

    {pid, mon} =
      spawn_monitor(fn ->
        res =
          try do
            {:ok, Nx.to_flat_list(tensor)}
          catch
            kind, reason -> {:err, kind, reason, __STACKTRACE__}
          end

        send(parent, {tag, res})
      end)

    res =
      receive do
        {^tag, out} ->
          receive do
            {:DOWN, ^mon, :process, ^pid, _} -> out
          end

        {:DOWN, ^mon, :process, ^pid, reason} ->
          {:down, reason}
      end

    case res do
      {:ok, vals} -> vals
      {:err, kind, reason, stack} -> :erlang.raise(kind, reason, stack)
      {:down, reason} -> exit(reason)
    end
  end

  def read_tensor_flat_list_unpinned!(tensor), do: Nx.to_flat_list(tensor)

  @doc """
  Verifies that a GPU buffer handle `ref` is currently live (not deallocated or invalid).
  """
  @spec validate_live!(reference(), String.t()) :: :ok
  def validate_live!(ref, label) do
    alias_res =
      try do
        GPU.alias(ref)
      rescue
        ArgumentError -> {:error, :invalid_buffer_ref}
      end

    case alias_res do
      {:ok, alias_ref} ->
        _ = GPU.deallocate(alias_ref)
        :ok

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "#{label} references a deallocated GPU buffer"

      {:error, :invalid_buffer_ref} ->
        raise ArgumentError, "#{label} does not reference a valid live GPU buffer"

      {:error, reason} ->
        raise ArgumentError, "#{label} GPU buffer is invalid: #{inspect(reason)}"
    end
  end

  @doc """
  Validates a GPU buffer's byte length and checks that its underlying address does
  not alias any previously recorded buffer in `seen_addrs`.
  """
  @spec validate_pointer!(reference(), non_neg_integer(), String.t(), map()) :: map()
  def validate_pointer!(ref, expected_bytes, label, seen_addrs \\ %{}) do
    case GPU.to_pointer(ref, sync: false) do
      {:ok, addr, nbytes} ->
        if nbytes != expected_bytes do
          raise ArgumentError,
                "#{label} GPU buffer byte size mismatch: expected #{expected_bytes}, got #{nbytes}"
        end

        case Map.fetch(seen_addrs, addr) do
          {:ok, prev_label} ->
            raise ArgumentError,
                  "duplicate GPU buffer handle in caches: #{label} aliases #{prev_label}"

          :error ->
            Map.put(seen_addrs, addr, label)
        end

      {:error, :metal_discrete_pointer_unsupported} ->
        seen_addrs

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "#{label} references a deallocated GPU buffer"

      {:error, {:kernel_error, _}} ->
        raise ArgumentError, "#{label} references a faulted GPU buffer"

      {:error, reason} ->
        raise ArgumentError, "#{label} GPU buffer is invalid: #{inspect(reason)}"
    end
  end

  @doc """
  Validates that every GPU buffer reference in `refs` is owned by the Metal 4
  runtime on `device_id` (rejecting non-owned external storage, deallocated buffers,
  device mismatches, and faulted buffers).
  """
  @spec validate_metal4_owned!([reference()], non_neg_integer()) :: :ok
  def validate_metal4_owned!(refs, device_id) when is_list(refs) do
    info = Metal4Plan.bridge_info()

    if Map.get(info, :enabled, false) == true and Map.get(info, :context_ready, false) == true do
      case GPU.context(device_id: device_id) do
        {:ok, ctx} ->
          case GPU.exec_metal4(ctx, PlanInspect.noop_plan_binary(), refs, [], 0, :device_async) do
            {:ok, []} ->
              :ok

            {:error, :metal4_unsupported} ->
              raise ArgumentError,
                    "GPU cache or input tensor uses non-owned external storage (e.g. from_pointer or DLPack), which is unsupported by Metal 4 in-place cache donation"

            {:error, :buffer_deallocated} ->
              raise ArgumentError, "GPU cache or input tensor references a deallocated GPU buffer"

            {:error, :device_mismatch} ->
              raise ArgumentError,
                    "GPU cache or input tensor does not belong to GPU device #{device_id}"

            {:error, {:kernel_error, _}} ->
              raise ArgumentError, "GPU cache or input tensor references a faulted GPU buffer"

            {:error, reason} ->
              raise ArgumentError,
                    "GPU cache or input tensor failed Metal 4 validation: #{inspect(reason)}"
          end

        _ ->
          :ok
      end
    else
      :ok
    end
  end

  @doc """
  Initializes an empty tracking accumulator for `validate_cache_tensor!/6`.
  """
  @spec new_seen() :: %{refs: map(), addrs: map(), gpu_refs: [reference()]}
  def new_seen, do: %{refs: %{}, addrs: %{}, gpu_refs: []}

  @doc """
  Validates a cache tensor's shape, dtype, unnamed axes, device placement, liveness,
  ref/pointer non-aliasing, and accumulates its GPU handle in `seen`.
  """
  @spec validate_cache_tensor!(term(), tuple(), Nx.Type.t(), String.t(), map(), keyword()) ::
          map()
  def validate_cache_tensor!(
        %Nx.Tensor{shape: shape, type: type, names: names, vectorized_axes: [], data: data},
        expected_shape,
        expected_type,
        label,
        seen,
        opts
      ) do
    expected_names = List.duplicate(nil, tuple_size(expected_shape))

    if shape != expected_shape or type != expected_type or names != expected_names do
      raise ArgumentError,
            "#{label} spec mismatch: expected shape=#{inspect(expected_shape)} type=#{inspect(expected_type)} " <>
              "names=#{inspect(expected_names)}, got shape=#{inspect(shape)} type=#{inspect(type)} names=#{inspect(names)}"
    end

    expected_device_id = Keyword.get(opts, :device_id, 0)
    require_gpu? = Keyword.get(opts, :require_gpu?, false)
    expected_bytes = Tuple.product(expected_shape) * div(elem(expected_type, 1), 8)
    check_ptr? = Keyword.get(opts, :check_metal4_owned?, true)

    case data do
      %Backend{device: :gpu, device_id: ^expected_device_id, ref: ref}
      when is_reference(ref) ->
        validate_live!(ref, label)

        case Map.fetch(seen.refs, ref) do
          {:ok, prev_label} ->
            raise ArgumentError,
                  "duplicate GPU buffer handle in caches: #{label} aliases #{prev_label}"

          :error ->
            :ok
        end

        next_addrs =
          if check_ptr? and expected_bytes > 0 do
            validate_pointer!(ref, expected_bytes, label, seen.addrs)
          else
            seen.addrs
          end

        %{
          seen
          | refs: Map.put(seen.refs, ref, label),
            addrs: next_addrs,
            gpu_refs: [ref | seen.gpu_refs]
        }

      %Backend{device: :gpu, device_id: other_id} ->
        raise ArgumentError,
              "#{label} is on GPU device #{other_id}, expected GPU device #{expected_device_id}"

      %Nx.BinaryBackend{} when not require_gpu? ->
        seen

      %Nx.TemplateBackend{} ->
        raise ArgumentError, "#{label} cannot be an unmaterialized Nx.TemplateBackend tensor"

      other ->
        raise ArgumentError,
              "#{label} must reside on GPU device #{expected_device_id}, got backend #{inspect(other)}"
    end
  end

  def validate_cache_tensor!(other, expected_shape, expected_type, label, _seen, _opts) do
    raise ArgumentError,
          "#{label} must be an unvectorized Nx.Tensor with shape=#{inspect(expected_shape)} type=#{inspect(expected_type)}, got #{inspect(other)}"
  end
end
