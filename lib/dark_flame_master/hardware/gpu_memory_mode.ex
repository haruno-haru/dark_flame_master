defmodule DarkFlameMaster.Hardware.GpuMemoryMode do
  @moduledoc false

  alias DarkFlameMaster.{Coordinator, NIF}

  @doc """
  Resolves the NIF memory mode for `gpu_memory_mode: :auto`.

  On macOS Metal, returns `:auto` (C NIF probes host-pointer wrapping directly).
  On Linux, performs a zero-wake `Silico.GPU` probe and returns `:auto_unified`
  only when `probe.complete` is true and the target Mojo GPU API unambiguously
  maps to a physically unified-memory CUDA compute accelerator (such as
  Grace/Jetson/GB10, where `unified_memory` is `true` while `host_wrap` stays
  `false` and native device allocation + pinned staging are used). AMD ROCm/HIP
  APUs keep `:auto` (`hipMalloc` already allocates from unified KFD GTT memory).
  Explicit `gpu_memory_mode: :unified` is supported only on host-wrapped Metal GPUs.
  """
  @spec resolve_auto_gpu_memory_mode(reference(), non_neg_integer()) :: :auto | :auto_unified
  def resolve_auto_gpu_memory_mode(rt, device_id)
      when is_reference(rt) and is_integer(device_id) and device_id >= 0 do
    case :os.type() do
      {:unix, :linux} ->
        case gpu_probe_snapshot() do
          {:ok, %{probe: %{complete: true}, devices: devices}} when is_list(devices) ->
            if has_auto_unified_linux_compute_gpu?(devices) do
              case resolve_device_api(rt, device_id) do
                {:ok, api} ->
                  if auto_unified_eligible_api?(api) and
                       linux_gpu_unambiguously_unified?(devices, api),
                     do: :auto_unified,
                     else: :auto

                :error ->
                  :auto
              end
            else
              :auto
            end

          _ ->
            :auto
        end

      _ ->
        :auto
    end
  end

  @doc """
  Returns `true` when Linux `Silico.GPU` telemetry (with `probe.complete == true`)
  unambiguously identifies the given Mojo `device_api` as a physically unified-memory
  accelerator under `gpu_memory_mode: :auto`.
  """
  @spec linux_device_unified?(String.t(), String.t()) :: boolean()
  def linux_device_unified?(device_api, _device_name \\ "")
      when is_binary(device_api) do
    case :os.type() do
      {:unix, :linux} ->
        if auto_unified_eligible_api?(device_api) do
          case gpu_probe_snapshot() do
            {:ok, %{probe: %{complete: true}, devices: devices}} when is_list(devices) ->
              linux_gpu_unambiguously_unified?(devices, device_api)

            _ ->
              false
          end
        else
          false
        end

      _ ->
        false
    end
  end

  @doc false
  @spec auto_unified_eligible_api?(String.t()) :: boolean()
  def auto_unified_eligible_api?(device_api) when is_binary(device_api) do
    String.downcase(String.trim(device_api)) == "cuda"
  end

  defp has_auto_unified_linux_compute_gpu?(devices) when is_list(devices) do
    Enum.any?(devices, fn dev ->
      normalize_gpu_vendor(Map.get(dev, :vendor)) == :nvidia and
        ready_compute_gpu?(dev) and
        Map.get(dev, :memory_model) == :unified
    end)
  end

  @doc false
  @spec has_unified_linux_compute_gpu?([map()]) :: boolean()
  def has_unified_linux_compute_gpu?(devices) when is_list(devices) do
    Enum.any?(devices, fn dev ->
      normalize_gpu_vendor(Map.get(dev, :vendor)) in [:amd, :nvidia] and
        ready_compute_gpu?(dev) and
        Map.get(dev, :memory_model) == :unified
    end)
  end

  @doc false
  @spec linux_gpu_unambiguously_unified?([map()], String.t()) :: boolean()
  def linux_gpu_unambiguously_unified?(devices, device_api)
      when is_list(devices) and is_binary(device_api) do
    vendor =
      case String.downcase(String.trim(device_api)) do
        "hip" -> :amd
        "rocm" -> :amd
        "cuda" -> :nvidia
        _ -> nil
      end

    if is_nil(vendor) do
      false
    else
      matching =
        Enum.filter(devices, fn dev ->
          normalize_gpu_vendor(Map.get(dev, :vendor)) == vendor and ready_compute_gpu?(dev)
        end)

      matching != [] and Enum.all?(matching, &(Map.get(&1, :memory_model) == :unified))
    end
  end

  defp gpu_probe_snapshot do
    case Silico.GPU.probe() do
      {:ok, snap} when is_map(snap) -> {:ok, snap}
      _ -> :error
    end
  rescue
    _ -> :error
  end

  defp resolve_device_api(rt, device_id) do
    case Coordinator.runtime_get({DarkFlameMaster.GPU, :device_api, device_id}) do
      {:ok, api} when is_binary(api) and api != "" ->
        {:ok, api}

      _ ->
        case NIF.gpu_device_info(rt, device_id) do
          {:ok, %{device_api: api}} when is_binary(api) and api != "" -> {:ok, api}
          _ -> :error
        end
    end
  end

  defp ready_compute_gpu?(dev) do
    Map.get(dev, :state) == :ready and :compute in (Map.get(dev, :roles) || [])
  end

  defp normalize_gpu_vendor(vendor) when is_binary(vendor) do
    case String.downcase(String.trim(vendor)) do
      "amd" -> :amd
      "nvidia" -> :nvidia
      _ -> :other
    end
  end

  defp normalize_gpu_vendor(_), do: :other
end
