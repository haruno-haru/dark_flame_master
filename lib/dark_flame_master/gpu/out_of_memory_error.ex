defmodule DarkFlameMaster.GPU.OutOfMemoryError do
  @moduledoc """
  Raised when a GPU buffer or scratch allocation exceeds the configured VRAM limit or
  available device memory even after pool eviction and BEAM garbage collection recovery.
  """

  defexception [:message, :requested_bytes, :memory_info]

  @type t :: %__MODULE__{
          message: String.t(),
          requested_bytes: non_neg_integer(),
          memory_info: map()
        }

  @spec new(non_neg_integer(), map()) :: t()
  def new(requested_bytes, info) when is_integer(requested_bytes) and is_map(info) do
    device_label =
      case Map.get(info, :device_id) do
        id when is_integer(id) -> " on device #{id}"
        _ -> ""
      end

    msg =
      "GPU out of memory#{device_label} requesting #{format_bytes(requested_bytes)} " <>
        "(live=#{format_bytes(info.live_bytes)}, pooled=#{format_bytes(info.pooled_bytes)}, " <>
        "scratch=#{format_bytes(info.scratch_bytes)}, limit=#{format_bytes(info.memory_limit)}, " <>
        "device_free=#{format_bytes(info.device_free)}, device_total=#{format_bytes(info.device_total)})"

    %__MODULE__{
      message: msg,
      requested_bytes: requested_bytes,
      memory_info: info
    }
  end

  defp format_bytes(bytes) when bytes >= 1024 * 1024 * 1024 do
    "#{Float.round(bytes / (1024 * 1024 * 1024), 2)} GiB"
  end

  defp format_bytes(bytes) when bytes >= 1024 * 1024 do
    "#{Float.round(bytes / (1024 * 1024), 2)} MiB"
  end

  defp format_bytes(bytes) when bytes >= 1024 do
    "#{Float.round(bytes / 1024, 2)} KiB"
  end

  defp format_bytes(bytes), do: "#{bytes} B"
end
