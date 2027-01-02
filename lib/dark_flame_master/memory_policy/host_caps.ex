defmodule DarkFlameMaster.MemoryPolicy.HostCaps do
  @moduledoc """
  Immutable host and device memory capability snapshot used by
  `DarkFlameMaster.MemoryPolicy` and `DarkFlameMaster.MemoryPolicy.FitPlanner`.

  Use `detect/1` (or `probe/1`) to query live host RAM, page size, and GPU
  capabilities without allocating GPU buffers, or `new/1` to build deterministic
  fixtures for unit tests and cross-machine dry-runs.
  """

  alias DarkFlameMaster.{GPU, Hardware, Metal4Plan}

  @type api :: :metal | :cuda | :hip | :cpu

  @type t :: %__MODULE__{
          device_id: non_neg_integer(),
          api: api(),
          device_name: String.t() | nil,
          unified_memory?: boolean(),
          host_wrap?: boolean(),
          device_total_bytes: non_neg_integer(),
          host_ram_total_bytes: non_neg_integer(),
          recommended_working_set_bytes: pos_integer() | nil,
          gpu_core_count: pos_integer() | nil,
          page_size_bytes: pos_integer()
        }

  defstruct device_id: 0,
            api: :cpu,
            device_name: nil,
            unified_memory?: true,
            host_wrap?: false,
            device_total_bytes: 0,
            host_ram_total_bytes: 0,
            recommended_working_set_bytes: nil,
            gpu_core_count: nil,
            page_size_bytes: 4_096

  @valid_apis [:metal, :cuda, :hip, :cpu]

  @doc """
  Builds and validates an immutable `%HostCaps{}` struct from a keyword list or map.

  When `unified_memory?: true` and only one of `:device_total_bytes` or
  `:host_ram_total_bytes` is provided, the omitted field defaults to match the
  provided total so unified-memory fixtures stay internally consistent.
  """
  @spec new(keyword() | map()) :: t()
  def new(attrs \\ [])

  def new(attrs) when is_list(attrs) do
    attrs |> Map.new() |> new()
  end

  def new(attrs) when is_map(attrs) do
    allowed_keys = MapSet.new(Map.keys(%__MODULE__{}) -- [:__struct__])

    for key <- Map.keys(attrs) do
      unless MapSet.member?(allowed_keys, key) do
        raise ArgumentError, "unknown HostCaps field: #{inspect(key)}"
      end
    end

    device_id = Map.get(attrs, :device_id, 0)

    unless is_integer(device_id) and device_id >= 0 do
      raise ArgumentError,
            "invalid HostCaps :device_id #{inspect(device_id)}, expected non-negative integer"
    end

    api = normalize_api!(Map.get(attrs, :api, :cpu))

    unified_memory? =
      case Map.fetch(attrs, :unified_memory?) do
        {:ok, v} when is_boolean(v) -> v
        {:ok, other} -> raise ArgumentError, "invalid :unified_memory? #{inspect(other)}"
        :error -> api in [:metal, :cpu]
      end

    host_wrap? =
      case Map.fetch(attrs, :host_wrap?) do
        {:ok, v} when is_boolean(v) -> v
        {:ok, other} -> raise ArgumentError, "invalid :host_wrap? #{inspect(other)}"
        :error -> api == :metal and unified_memory?
      end

    device_name =
      case Map.get(attrs, :device_name) do
        nil -> nil
        name when is_binary(name) -> name
        other -> raise ArgumentError, "invalid :device_name #{inspect(other)}"
      end

    raw_dev_total = Map.get(attrs, :device_total_bytes)
    raw_host_ram = Map.get(attrs, :host_ram_total_bytes)

    validate_optional_non_neg_int!(raw_dev_total, :device_total_bytes)
    validate_optional_non_neg_int!(raw_host_ram, :host_ram_total_bytes)

    {device_total_bytes, host_ram_total_bytes} =
      cond do
        unified_memory? and is_nil(raw_host_ram) and is_integer(raw_dev_total) ->
          {raw_dev_total, raw_dev_total}

        unified_memory? and is_nil(raw_dev_total) and is_integer(raw_host_ram) ->
          {raw_host_ram, raw_host_ram}

        true ->
          {raw_dev_total || 0, raw_host_ram || 0}
      end

    recommended_ws =
      case Map.get(attrs, :recommended_working_set_bytes) do
        nil ->
          nil

        v when is_integer(v) and v > 0 ->
          v

        other ->
          raise ArgumentError,
                "invalid :recommended_working_set_bytes #{inspect(other)}, expected positive integer or nil"
      end

    gpu_core_count =
      case Map.get(attrs, :gpu_core_count) do
        nil ->
          nil

        v when is_integer(v) and v > 0 ->
          v

        other ->
          raise ArgumentError,
                "invalid :gpu_core_count #{inspect(other)}, expected positive integer or nil"
      end

    default_page_size = if api == :metal, do: 16_384, else: 4_096

    page_size_bytes =
      case Map.get(attrs, :page_size_bytes, default_page_size) do
        v when is_integer(v) and v > 0 ->
          v

        other ->
          raise ArgumentError,
                "invalid :page_size_bytes #{inspect(other)}, expected positive integer"
      end

    %__MODULE__{
      device_id: device_id,
      api: api,
      device_name: device_name,
      unified_memory?: unified_memory?,
      host_wrap?: host_wrap?,
      device_total_bytes: device_total_bytes,
      host_ram_total_bytes: host_ram_total_bytes,
      recommended_working_set_bytes: recommended_ws,
      gpu_core_count: gpu_core_count,
      page_size_bytes: page_size_bytes
    }
  end

  @doc """
  Detects live host and GPU memory capabilities for `:device_id` (default `0`).

  Queries `GPU.device_info/1`, `Metal4Plan.bridge_info/0`, host OS physical RAM,
  and CPU page size without creating GPU weight allocations. Falls back cleanly
  to `:cpu` capabilities when no GPU is available unless `fallback_cpu: false`.
  """
  @spec detect(keyword()) :: {:ok, t()} | {:error, term()}
  def detect(opts \\ []) when is_list(opts) do
    device_id = Keyword.get(opts, :device_id, 0)

    unless is_integer(device_id) and device_id >= 0 do
      raise ArgumentError,
            "invalid :device_id #{inspect(device_id)}, expected non-negative integer"
    end

    fallback_cpu? = Keyword.get(opts, :fallback_cpu, true)
    device_info_fn = Keyword.get(opts, :device_info_fn, &GPU.device_info/1)
    bridge_info_fn = Keyword.get(opts, :bridge_info_fn, &Metal4Plan.bridge_info/0)
    host_ram_fn = Keyword.get(opts, :host_ram_fn, &detect_host_ram_bytes/0)
    page_size_fn = Keyword.get(opts, :page_size_fn, &detect_page_size_bytes/0)

    host_ram = normalize_non_neg_int(host_ram_fn.())
    page_size = normalize_pos_int(page_size_fn.(), default_host_page_size())

    gpu_query_opts =
      [device_id: device_id]
      |> maybe_put_opt(opts, :gpu_memory_mode)

    case safe_call(fn -> device_info_fn.(gpu_query_opts) end) do
      {:ok, {:ok, info}} when is_map(info) ->
        api = normalize_api(Map.get(info, :api))
        unified? = Map.get(info, :unified_memory, false) == true
        host_wrap? = Map.get(info, :host_wrap, false) == true
        raw_vram = normalize_non_neg_int(Map.get(info, :total_vram, 0))

        bridge =
          if api == :metal do
            case safe_call(bridge_info_fn) do
              {:ok, m} when is_map(m) -> m
              _ -> %{}
            end
          else
            %{}
          end

        gpu_cores = normalize_pos_int(Map.get(bridge, :gpu_core_count), nil)

        recommended_ws =
          if api == :metal and raw_vram > 0 do
            raw_vram
          else
            nil
          end

        resolved_host_ram = if host_ram > 0, do: host_ram, else: raw_vram

        device_total =
          if api == :metal and unified? and resolved_host_ram > 0 do
            max(resolved_host_ram, raw_vram)
          else
            raw_vram
          end

        name =
          Map.get(info, :name) || Map.get(bridge, :device_name)

        {:ok,
         new(
           device_id: device_id,
           api: api,
           device_name: if(is_binary(name) and name != "", do: name, else: nil),
           unified_memory?: unified?,
           host_wrap?: host_wrap?,
           device_total_bytes: device_total,
           host_ram_total_bytes: resolved_host_ram,
           recommended_working_set_bytes: recommended_ws,
           gpu_core_count: gpu_cores,
           page_size_bytes: page_size
         )}

      {:ok, {:error, reason}} ->
        if fallback_cpu? do
          {:ok, build_cpu_caps(device_id, host_ram, page_size)}
        else
          {:error, reason}
        end

      {:error, reason} ->
        if fallback_cpu? do
          {:ok, build_cpu_caps(device_id, host_ram, page_size)}
        else
          {:error, reason}
        end
    end
  end

  @doc """
  Alias for `detect/1`.
  """
  @spec probe(keyword()) :: {:ok, t()} | {:error, term()}
  def probe(opts \\ []), do: detect(opts)

  @doc """
  Same as `detect/1`, raising on failure.
  """
  @spec detect!(keyword()) :: t()
  def detect!(opts \\ []) do
    case detect(opts) do
      {:ok, caps} ->
        caps

      {:error, reason} ->
        raise RuntimeError, "failed to detect host capabilities: #{inspect(reason)}"
    end
  end

  ## Private Helpers

  defp build_cpu_caps(device_id, host_ram, page_size) do
    new(
      device_id: device_id,
      api: :cpu,
      device_name: Hardware.cpu_brand() || "CPU",
      unified_memory?: true,
      host_wrap?: false,
      device_total_bytes: host_ram,
      host_ram_total_bytes: host_ram,
      recommended_working_set_bytes: nil,
      gpu_core_count: nil,
      page_size_bytes: page_size
    )
  end

  defp normalize_api!(api) when api in @valid_apis, do: api

  defp normalize_api!(api) when is_binary(api) do
    case String.downcase(String.trim(api)) do
      "metal" -> :metal
      "cuda" -> :cuda
      "hip" -> :hip
      "rocm" -> :hip
      "cpu" -> :cpu
      _ -> raise ArgumentError, "invalid HostCaps :api #{inspect(api)}"
    end
  end

  defp normalize_api!(other) do
    raise ArgumentError,
          "invalid HostCaps :api #{inspect(other)}, expected one of #{inspect(@valid_apis)}"
  end

  defp normalize_api(api) when api in @valid_apis, do: api

  defp normalize_api(api) when is_binary(api) do
    case String.downcase(String.trim(api)) do
      "metal" -> :metal
      "cuda" -> :cuda
      "hip" -> :hip
      "rocm" -> :hip
      _ -> :cpu
    end
  end

  defp normalize_api(_), do: :cpu

  defp validate_optional_non_neg_int!(nil, _field), do: :ok
  defp validate_optional_non_neg_int!(v, _field) when is_integer(v) and v >= 0, do: :ok

  defp validate_optional_non_neg_int!(other, field) do
    raise ArgumentError,
          "invalid HostCaps :#{field} #{inspect(other)}, expected non-negative integer"
  end

  defp normalize_non_neg_int(v) when is_integer(v) and v >= 0, do: v
  defp normalize_non_neg_int(_), do: 0

  defp normalize_pos_int(v, _default) when is_integer(v) and v > 0, do: v
  defp normalize_pos_int(_, default), do: default

  defp maybe_put_opt(acc, opts, key) do
    case Keyword.fetch(opts, key) do
      {:ok, val} -> Keyword.put(acc, key, val)
      :error -> acc
    end
  end

  defp safe_call(fun) do
    {:ok, fun.()}
  rescue
    e -> {:error, e}
  catch
    kind, reason -> {:error, {kind, reason}}
  end

  @doc false
  @spec detect_host_ram_bytes() :: non_neg_integer()
  def detect_host_ram_bytes do
    case :os.type() do
      {:unix, :darwin} ->
        case safe_call(fn -> System.cmd("sysctl", ["-n", "hw.memsize"]) end) do
          {:ok, {out, 0}} ->
            case Integer.parse(String.trim(out)) do
              {bytes, ""} when bytes > 0 -> bytes
              _ -> 0
            end

          _ ->
            0
        end

      {:unix, :linux} ->
        case File.read("/proc/meminfo") do
          {:ok, content} ->
            case Regex.run(~r/^MemTotal:\s+(\d+)\s+kB$/m, content) do
              [_, kb_str] -> String.to_integer(kb_str) * 1024
              _ -> 0
            end

          _ ->
            0
        end

      _ ->
        0
    end
  end

  @doc false
  @spec detect_page_size_bytes() :: pos_integer()
  def detect_page_size_bytes do
    case Hardware.cpu_topology() do
      {:ok, %{memory: %{page_size: ps}}} when is_integer(ps) and ps > 0 -> ps
      _ -> default_host_page_size()
    end
  end

  defp default_host_page_size do
    case :os.type() do
      {:unix, :darwin} -> 16_384
      _ -> 4_096
    end
  end
end
