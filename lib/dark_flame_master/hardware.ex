defmodule DarkFlameMaster.Hardware do
  @moduledoc false

  alias DarkFlameMaster.{Coordinator, NIF}

  @aarch64_aliases %{
    "fp16" => "fullfp16",
    "fhm" => "fp16fml",
    "svebf16" => "sve-bf16",
    "svei8mm" => "sve-i8mm",
    "crc32" => "crc",
    "fcma" => "complxnum",
    "jscvt" => "jsconv"
  }

  @aarch64_feature_map %{
    "neon" => :neon,
    "lse" => :lse,
    "fullfp16" => :fp16,
    "fp16fml" => :fhm,
    "dotprod" => :dotprod,
    "bf16" => :bf16,
    "ebf16" => :ebf16,
    "i8mm" => :i8mm,
    "sve" => :sve,
    "sve2" => :sve2,
    "sve-bf16" => :sve_bf16,
    "sve-i8mm" => :sve_i8mm,
    "f32mm" => :f32mm,
    "f64mm" => :f64mm,
    "sme" => :sme,
    "sme2" => :sme2,
    "sme2p1" => :sme2p1,
    "sme-f64f64" => :sme_f64f64,
    "sme-i16i64" => :sme_i16i64,
    "sme-f16f16" => :sme_f16f16,
    "sme-b16b16" => :sme_b16b16,
    "crc" => :crc32,
    "aes" => :aes,
    "sha2" => :sha2,
    "sha3" => :sha3,
    "sha512" => :sha512,
    "sm3" => :sm3,
    "sm4" => :sm4,
    "complxnum" => :fcma,
    "jsconv" => :jscvt,
    "rcpc" => :rcpc
  }

  @aarch64_disable_deps %{
    "neon" => [
      "dotprod",
      "fp16fml",
      "bf16",
      "ebf16",
      "i8mm",
      "sve",
      "sve2",
      "sve-bf16",
      "sve-i8mm",
      "f32mm",
      "f64mm"
    ],
    "fullfp16" => [
      "fp16fml",
      "sve",
      "sve2",
      "sve-bf16",
      "sve-i8mm",
      "f32mm",
      "f64mm",
      "sme",
      "sme2",
      "sme2p1",
      "sme-f64f64",
      "sme-i16i64",
      "sme-f16f16",
      "sme-b16b16"
    ],
    "bf16" => [
      "ebf16",
      "sve-bf16",
      "sme",
      "sme2",
      "sme2p1",
      "sme-f64f64",
      "sme-i16i64",
      "sme-f16f16",
      "sme-b16b16"
    ],
    "sve" => ["sve2", "sve-bf16", "sve-i8mm", "f32mm", "f64mm"],
    "sme" => ["sme2", "sme2p1", "sme-f64f64", "sme-i16i64", "sme-f16f16", "sme-b16b16"],
    "sme2" => ["sme2p1", "sme-f16f16", "sme-b16b16"]
  }

  @x86_64_aliases %{
    "sse4_1" => "sse4.1",
    "sse4_2" => "sse4.2",
    "lahf_lm" => "sahf",
    "pclmulqdq" => "pclmul",
    "bmi1" => "bmi",
    "avx512_vnni" => "avx512vnni",
    "avx512_bf16" => "avx512bf16",
    "avx512_fp16" => "avx512fp16",
    "avx_vnni" => "avxvnni",
    "amx_tile" => "amx-tile",
    "amx_bf16" => "amx-bf16",
    "amx_int8" => "amx-int8"
  }

  @x86_64_feature_map %{
    "sse" => :sse,
    "sse2" => :sse2,
    "sse3" => :sse3,
    "ssse3" => :ssse3,
    "sse4.1" => :sse4_1,
    "sse4.2" => :sse4_2,
    "cx16" => :cx16,
    "sahf" => :lahf_lm,
    "popcnt" => :popcnt,
    "movbe" => :movbe,
    "xsave" => :xsave,
    "pclmul" => :pclmulqdq,
    "aes" => :aes,
    "avx" => :avx,
    "avx2" => :avx2,
    "fma" => :fma,
    "f16c" => :f16c,
    "bmi" => :bmi1,
    "bmi2" => :bmi2,
    "lzcnt" => :lzcnt,
    "adx" => :adx,
    "sha" => :sha,
    "avx512f" => :avx512f,
    "avx512dq" => :avx512dq,
    "avx512cd" => :avx512cd,
    "avx512bw" => :avx512bw,
    "avx512vl" => :avx512vl,
    "avx512vnni" => :avx512_vnni,
    "avx512bf16" => :avx512_bf16,
    "avx512fp16" => :avx512_fp16,
    "avxvnni" => :avx_vnni,
    "avx10" => :avx10,
    "avx10.1" => :avx10,
    "avx10.2" => :avx10,
    "avx10.1-256" => :avx10,
    "avx10.1-512" => :avx10,
    "avx10.2-256" => :avx10,
    "avx10.2-512" => :avx10,
    "amx-tile" => :amx_tile,
    "amx-bf16" => :amx_bf16,
    "amx-int8" => :amx_int8
  }

  @x86_avx10_tokens [
    "avx10",
    "avx10.1",
    "avx10.2",
    "avx10.1-256",
    "avx10.1-512",
    "avx10.2-256",
    "avx10.2-512"
  ]

  @x86_avx512_children [
                         "avx512dq",
                         "avx512cd",
                         "avx512bw",
                         "avx512vl",
                         "avx512vnni",
                         "avx512bf16",
                         "avx512fp16"
                       ] ++ @x86_avx10_tokens

  @x86_avx2_children ["avxvnni", "avx512f"] ++ @x86_avx512_children
  @x86_avx_children ["avx2", "fma", "f16c"] ++ @x86_avx2_children

  @x86_64_disable_deps %{
    "sse" => ["sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "avx"] ++ @x86_avx_children,
    "sse2" => ["sse3", "ssse3", "sse4.1", "sse4.2", "avx"] ++ @x86_avx_children,
    "sse3" => ["ssse3", "sse4.1", "sse4.2", "avx"] ++ @x86_avx_children,
    "ssse3" => ["sse4.1", "sse4.2", "avx"] ++ @x86_avx_children,
    "sse4.1" => ["sse4.2", "avx"] ++ @x86_avx_children,
    "sse4.2" => ["avx"] ++ @x86_avx_children,
    "avx" => @x86_avx_children,
    "avx2" => @x86_avx2_children,
    "avx512f" => @x86_avx512_children,
    "avx512bw" => ["avx512fp16"] ++ @x86_avx10_tokens,
    "amx-tile" => ["amx-bf16", "amx-int8"]
  }

  @doc """
  Returns the host CPU topology snapshot from `Silico.CPU`, or `:error` on failure.
  """
  @spec cpu_topology() :: {:ok, Silico.CPU.Types.Topology.t()} | :error
  def cpu_topology do
    case Silico.CPU.topology() do
      {:ok, topo} -> {:ok, topo}
      _ -> :error
    end
  rescue
    _ -> :error
  end

  @doc """
  Returns the host CPU brand string from `Silico.CPU`, or `nil` when unavailable.
  """
  @spec cpu_brand() :: String.t() | nil
  def cpu_brand do
    case cpu_topology() do
      {:ok, %{host: %{brand: brand}}} when is_binary(brand) ->
        trimmed = String.trim(brand)
        if trimmed == "", do: nil, else: trimmed

      _ ->
        nil
    end
  end

  @doc """
  Extracts canonical `Silico.CPU` ISA feature atoms required by a Mojo
  `--print-effective-target` string.

  Evaluates LLVM `+feat` / `-feat` tokens left-to-right on normalized LLVM
  tokens (applying LLVM transitive parent-feature disable dependencies before
  mapping to `Silico.CPU` atoms) and tracks only trapping compute, SIMD,
  crypto, and matrix extensions reliably reported across macOS and Linux.
  """
  @spec extract_required_cpu_features(String.t() | nil) :: [atom()]
  def extract_required_cpu_features(eff_target) when is_binary(eff_target) do
    lines =
      eff_target
      |> String.split("\n", trim: true)
      |> Enum.map(&String.trim/1)

    arch = parse_triple_arch(lines)
    {aliases, feature_map, disable_deps} = arch_feature_tables(arch)

    if map_size(feature_map) == 0 do
      []
    else
      lines
      |> Enum.flat_map(&extract_flag_value(&1, "--target-features"))
      |> Enum.flat_map(&parse_feature_tokens/1)
      |> Enum.reduce(MapSet.new(), fn
        {:enable, raw_name}, acc ->
          tok = Map.get(aliases, raw_name, raw_name)

          if Map.has_key?(feature_map, tok) do
            MapSet.put(acc, tok)
          else
            acc
          end

        {:disable, raw_name}, acc ->
          tok = Map.get(aliases, raw_name, raw_name)
          deps = Map.get(disable_deps, tok, [])
          Enum.reduce([tok | deps], acc, &MapSet.delete(&2, &1))
      end)
      |> Enum.map(&Map.fetch!(feature_map, &1))
      |> Enum.uniq()
      |> Enum.sort()
    end
  end

  def extract_required_cpu_features(_), do: []

  @doc """
  Checks whether the current host CPU supports all `required_features`.

  Returns `:ok` if all required features are present (or when the CPU probe
  degraded to `:beam` with empty ISA visibility), or `{:error, missing}` when
  one or more required ISA features are provably absent on the host.
  """
  @spec check_cpu_features([atom()]) :: :ok | {:error, [atom()]}
  def check_cpu_features([]), do: :ok

  def check_cpu_features(required_features) when is_list(required_features) do
    case cpu_topology() do
      {:ok, topo} -> check_cpu_features_against_topology(required_features, topo)
      :error -> :ok
    end
  end

  @doc """
  Pure variant of `check_cpu_features/1` against an explicit topology struct.
  """
  @spec check_cpu_features_against_topology([atom()], map()) :: :ok | {:error, [atom()]}
  def check_cpu_features_against_topology([], _topo), do: :ok

  def check_cpu_features_against_topology(required_features, topo)
      when is_list(required_features) and is_map(topo) do
    method =
      case Map.get(topo, :probe) do
        %{} = probe -> Map.get(probe, :method)
        _ -> nil
      end

    host_features =
      case Map.get(topo, :isa) do
        %{} = isa -> Map.get(isa, :features) || []
        _ -> []
      end

    cond do
      method == :beam or host_features == [] ->
        :ok

      true ->
        host_set = MapSet.new(host_features)

        missing =
          required_features
          |> Enum.filter(&valid_feature_atom?/1)
          |> Enum.reject(&MapSet.member?(host_set, &1))
          |> Enum.uniq()
          |> Enum.sort()

        if missing == [], do: :ok, else: {:error, missing}
    end
  end

  @doc false
  @spec valid_feature_atom?(term()) :: boolean()
  def valid_feature_atom?(f), do: is_atom(f) and not is_nil(f) and not is_boolean(f)

  @doc """
  Returns the default worker thread count for parallel CPU kernels, cached per
  online BEAM scheduler count.

  Aligns with physical cores within the current process CPU affinity mask,
  respecting Linux cgroup CPU quotas and `System.schedulers_online/0`.
  """
  @spec default_cpu_threads() :: pos_integer()
  def default_cpu_threads do
    schedulers = max(1, System.schedulers_online())

    if schedulers <= 1 do
      1
    else
      Coordinator.fetch_or_store({__MODULE__, :default_cpu_threads, schedulers}, fn ->
        case cpu_topology() do
          {:ok, topo} -> {:store, compute_default_cpu_threads(topo, schedulers)}
          :error -> {:skip, schedulers}
        end
      end)
    end
  end

  @doc """
  Pure computation of default parallel CPU threads from a `Silico.CPU` topology
  snapshot and online BEAM scheduler count.
  """
  @spec compute_default_cpu_threads(map(), pos_integer()) :: pos_integer()
  def compute_default_cpu_threads(topo, schedulers_online)
      when is_map(topo) and is_integer(schedulers_online) and schedulers_online >= 1 do
    phys_cap = physical_cores_in_affinity(topo)

    quota_cap =
      case Map.get(topo, :affinity) do
        %{} = aff ->
          case Map.get(aff, :cgroup_cpu_quota) do
            %{effective_cpus: eff} when is_number(eff) and eff > 0 ->
              max(1, ceil(eff))

            _ ->
              nil
          end

        _ ->
          nil
      end

    [schedulers_online, phys_cap, quota_cap]
    |> Enum.filter(&(is_integer(&1) and &1 > 0))
    |> Enum.min(fn -> 1 end)
    |> max(1)
  end

  @doc """
  Resolves the NIF memory mode for `gpu_memory_mode: :auto`.

  On macOS Metal, returns `:auto` (C NIF probes unified memory directly).
  On Linux, performs a zero-wake `Silico.GPU` probe and returns `:auto_unified`
  only when `probe.complete` is true and the target Mojo GPU API unambiguously
  maps to unified-memory compute hardware (such as an AMD APU or NVIDIA
  Grace/Jetson); otherwise returns `:auto`.
  """
  @spec resolve_auto_gpu_memory_mode(reference(), non_neg_integer()) :: :auto | :auto_unified
  def resolve_auto_gpu_memory_mode(rt, device_id)
      when is_reference(rt) and is_integer(device_id) and device_id >= 0 do
    case :os.type() do
      {:unix, :linux} ->
        case gpu_probe_snapshot() do
          {:ok, %{probe: %{complete: true}, devices: devices}} when is_list(devices) ->
            if has_unified_linux_compute_gpu?(devices) do
              case resolve_device_api(rt, device_id) do
                {:ok, api} ->
                  if linux_gpu_unambiguously_unified?(devices, api),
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
  unambiguously identifies the given Mojo `device_api` (`"hip"` / `"cuda"`) as
  unified memory.
  """
  @spec linux_device_unified?(String.t(), String.t()) :: boolean()
  def linux_device_unified?(device_api, _device_name \\ "")
      when is_binary(device_api) do
    case :os.type() do
      {:unix, :linux} ->
        case gpu_probe_snapshot() do
          {:ok, %{probe: %{complete: true}, devices: devices}} when is_list(devices) ->
            linux_gpu_unambiguously_unified?(devices, device_api)

          _ ->
            false
        end

      _ ->
        false
    end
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

  ## Private Helpers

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

  defp physical_cores_in_affinity(topo) do
    aff_ids =
      case Map.get(topo, :affinity) do
        %{} = aff -> Map.get(aff, :cpu_ids) || []
        _ -> []
      end

    cpus = Map.get(topo, :cpus) || []
    phys_total = Map.get(topo, :physical_cores)

    cond do
      aff_ids != [] and cpus != [] ->
        aff_set = MapSet.new(aff_ids)

        distinct_cores =
          cpus
          |> Enum.filter(fn cpu ->
            is_map(cpu) and MapSet.member?(aff_set, Map.get(cpu, :id)) and
              Map.get(cpu, :online, true) != false
          end)
          |> Enum.map(fn cpu ->
            {
              Map.get(cpu, :package_id, 0),
              Map.get(cpu, :die_id, 0),
              Map.get(cpu, :cluster_id, 0),
              Map.get(cpu, :core_id)
            }
          end)
          |> Enum.reject(fn {_pkg, _die, _cluster, core} -> is_nil(core) end)
          |> MapSet.new()
          |> MapSet.size()

        cond do
          distinct_cores > 0 -> distinct_cores
          is_integer(phys_total) and phys_total > 0 -> min(phys_total, length(aff_ids))
          true -> length(aff_ids)
        end

      is_integer(phys_total) and phys_total > 0 ->
        phys_total

      true ->
        nil
    end
  end

  defp extract_flag_value(line, flag) do
    case String.split(line, flag, parts: 2) do
      ["", rest] ->
        case rest do
          <<sep, _::binary>> when sep in [?\s, ?\t, ?=] ->
            val =
              rest
              |> String.trim_leading()
              |> String.trim_leading("=")
              |> String.trim()

            if val == "", do: [], else: [val]

          _ ->
            []
        end

      _ ->
        []
    end
  end

  defp parse_triple_arch(lines) do
    case Enum.flat_map(lines, &extract_flag_value(&1, "--target-triple")) do
      [raw | _] ->
        triple = String.downcase(raw)

        cond do
          String.starts_with?(triple, "aarch64") or String.starts_with?(triple, "arm64") ->
            :aarch64

          String.starts_with?(triple, "x86_64") or String.starts_with?(triple, "amd64") ->
            :x86_64

          true ->
            :unknown
        end

      [] ->
        host_arch_fallback()
    end
  end

  defp host_arch_fallback do
    sys_arch = :erlang.system_info(:system_architecture) |> List.to_string() |> String.downcase()

    cond do
      String.contains?(sys_arch, "aarch64") or String.contains?(sys_arch, "arm64") -> :aarch64
      String.contains?(sys_arch, "x86_64") or String.contains?(sys_arch, "amd64") -> :x86_64
      true -> :unknown
    end
  end

  defp arch_feature_tables(:aarch64),
    do: {@aarch64_aliases, @aarch64_feature_map, @aarch64_disable_deps}

  defp arch_feature_tables(:x86_64),
    do: {@x86_64_aliases, @x86_64_feature_map, @x86_64_disable_deps}

  defp arch_feature_tables(_), do: {%{}, %{}, %{}}

  defp parse_feature_tokens(val) do
    val
    |> String.split(",", trim: true)
    |> Enum.flat_map(fn raw ->
      tok = raw |> String.trim() |> String.downcase()

      case tok do
        "+" <> name when name != "" -> [{:enable, name}]
        "-" <> name when name != "" -> [{:disable, name}]
        _ -> []
      end
    end)
  end
end
