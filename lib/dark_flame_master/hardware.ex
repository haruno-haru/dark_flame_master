defmodule DarkFlameMaster.Hardware do
  @moduledoc false

  alias DarkFlameMaster.{Coordinator, NIF, Toolchain}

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
  Resolves the CPU scheduling policy (`:auto`, `:performance`, or `:all`) from
  `opts`, application config `:cpu_scheduling`, or `DFM_CPU_SCHEDULING`
  (in that precedence order, matching `Toolchain.config_value/4`).
  """
  @spec cpu_scheduling_mode(keyword()) :: :auto | :performance | :all
  def cpu_scheduling_mode(opts \\ []) when is_list(opts) do
    raw = Toolchain.config_value(opts, :cpu_scheduling, "DFM_CPU_SCHEDULING", :auto)

    case raw do
      m when m in [:auto, :performance, :all] ->
        m

      s when is_binary(s) ->
        case String.downcase(String.trim(s)) do
          "auto" ->
            :auto

          "performance" ->
            :performance

          "all" ->
            :all

          _ ->
            raise ArgumentError,
                  "invalid :cpu_scheduling: #{inspect(raw)}, expected :auto, :performance, or :all"
        end

      other ->
        raise ArgumentError,
              "invalid :cpu_scheduling: #{inspect(other)}, expected :auto, :performance, or :all"
    end
  end

  @doc """
  Resolves an optional CPU worker thread override from `opts[:cpu_threads]`,
  application config `:cpu_threads`, or `DFM_CPU_THREADS`.
  """
  @spec cpu_threads_override(keyword()) :: pos_integer() | nil
  def cpu_threads_override(opts \\ []) when is_list(opts) do
    raw = Toolchain.config_value(opts, :cpu_threads, "DFM_CPU_THREADS", nil)

    case raw do
      nil ->
        nil

      n when is_integer(n) and n >= 1 ->
        n

      s when is_binary(s) ->
        trimmed = String.trim(s)

        if trimmed == "" do
          nil
        else
          case Integer.parse(trimmed) do
            {n, ""} when n >= 1 ->
              n

            _ ->
              raise ArgumentError,
                    "invalid :cpu_threads: #{inspect(raw)}, expected a positive integer"
          end
        end

      other ->
        raise ArgumentError,
              "invalid :cpu_threads: #{inspect(other)}, expected a positive integer"
    end
  end

  @doc """
  Returns the cached CPU execution plan `%{threads: pos_integer(), cpu_ids_bin: binary() | nil}`
  for the active `:cpu_scheduling` policy, optional `:cpu_threads` / `DFM_CPU_THREADS`
  override, and online BEAM scheduler count.
  """
  @spec cpu_execution_plan(keyword()) :: %{threads: pos_integer(), cpu_ids_bin: binary() | nil}
  def cpu_execution_plan(opts \\ []) when is_list(opts) do
    mode = cpu_scheduling_mode(opts)
    schedulers = max(1, System.schedulers_online())
    threads_override = cpu_threads_override(opts)

    Coordinator.fetch_or_store(
      {__MODULE__, :cpu_execution_plan, mode, schedulers, threads_override},
      fn ->
        base =
          case cpu_topology() do
            {:ok, topo} -> {:store, compute_cpu_execution_plan(topo, schedulers, mode)}
            :error -> {:skip, %{threads: schedulers, cpu_ids_bin: nil}}
          end

        case {base, threads_override} do
          {{tag, plan}, nil} ->
            {tag, plan}

          {{tag, plan}, n} ->
            cpu_ids_bin =
              if is_binary(plan.cpu_ids_bin) and n <= div(byte_size(plan.cpu_ids_bin), 4) do
                plan.cpu_ids_bin
              else
                nil
              end

            {tag, %{threads: n, cpu_ids_bin: cpu_ids_bin}}
        end
      end
    )
  end

  @doc """
  Returns the encoded little-endian `uint32` CPU ID binary for Linux affinity
  pinning under the active `:cpu_scheduling` policy, or `nil` when unrestricted.
  """
  @spec cpu_affinity_bin(keyword()) :: binary() | nil
  def cpu_affinity_bin(opts \\ []) when is_list(opts) do
    if :os.type() == {:unix, :linux} do
      cpu_execution_plan(opts).cpu_ids_bin
    else
      nil
    end
  end

  @doc """
  Returns the default worker thread count for parallel CPU kernels, cached per
  scheduling policy and online BEAM scheduler count.
  """
  @spec default_cpu_threads(keyword()) :: pos_integer()
  def default_cpu_threads(opts \\ []) when is_list(opts) do
    cpu_execution_plan(opts).threads
  end

  @doc """
  Pure computation of default parallel CPU threads from a `Silico.CPU` topology
  snapshot and online BEAM scheduler count (using `:all` scheduling semantics).
  """
  @spec compute_default_cpu_threads(map(), pos_integer()) :: pos_integer()
  def compute_default_cpu_threads(topo, schedulers_online)
      when is_map(topo) and is_integer(schedulers_online) and schedulers_online >= 1 do
    compute_cpu_execution_plan(topo, schedulers_online, :all).threads
  end

  @doc """
  Pure computation of `%{threads, cpu_ids_bin}` from a `Silico.CPU` topology
  snapshot, online BEAM scheduler count, and `:auto | :performance | :all` policy.
  """
  @spec compute_cpu_execution_plan(map(), pos_integer(), :auto | :performance | :all) ::
          %{threads: pos_integer(), cpu_ids_bin: binary() | nil}
  def compute_cpu_execution_plan(topo, schedulers_online, mode \\ :auto)
      when is_map(topo) and is_integer(schedulers_online) and schedulers_online >= 1 and
             mode in [:auto, :performance, :all] do
    host_os =
      case Map.get(topo, :host) do
        %{} = host -> Map.get(host, :os)
        _ -> nil
      end

    quota_cap = cgroup_quota_cap(topo)
    active_aff_ids = active_affinity_cpu_ids(topo)

    selected_perf_ids =
      case {host_os, mode} do
        {:linux, :auto} -> auto_performance_cpu_ids(topo)
        {:linux, :performance} -> performance_cpu_ids(topo)
        {:macos, :performance} -> performance_cpu_ids(topo)
        _ -> []
      end

    use_perf_subset? =
      selected_perf_ids != [] and
        ((host_os == :linux and
            (active_aff_ids == [] or length(selected_perf_ids) < length(active_aff_ids))) or
           host_os == :macos)

    if use_perf_subset? do
      phys_cap = physical_cores_in_ids(topo, selected_perf_ids)

      threads =
        [schedulers_online, phys_cap, quota_cap]
        |> Enum.filter(&(is_integer(&1) and &1 > 0))
        |> Enum.min(fn -> 1 end)
        |> max(1)

      cpu_ids_bin = if host_os == :linux, do: encode_cpu_ids(selected_perf_ids), else: nil
      %{threads: threads, cpu_ids_bin: cpu_ids_bin}
    else
      phys_cap = physical_cores_in_affinity(topo)

      threads =
        [schedulers_online, phys_cap, quota_cap]
        |> Enum.filter(&(is_integer(&1) and &1 > 0))
        |> Enum.min(fn -> 1 end)
        |> max(1)

      %{threads: threads, cpu_ids_bin: nil}
    end
  end

  @doc """
  Returns sorted performance-core CPU IDs that `:auto` should pin to on Linux.

  Excludes efficiency tiers only when kernel CPU capacity telemetry confirms
  they are a marginal low-compute tail (per-core capacity `< 35%` of peak AND
  aggregate excluded capacity `< 20%` of total active capacity), avoiding
  work-stealing stragglers without discarding substantial multi-core throughput
  on balanced big.LITTLE designs (such as 4+4 Cortex-A76/A78 + A55 SoCs).
  """
  @spec auto_performance_cpu_ids(map()) :: [non_neg_integer()]
  def auto_performance_cpu_ids(topo) when is_map(topo) do
    levels = Map.get(topo, :perf_levels) || []

    case levels do
      [top | _] when length(levels) >= 2 ->
        top_cap = Map.get(top, :capacity)

        if is_integer(top_cap) and top_cap > 0 and
             Enum.all?(levels, fn l ->
               cap = Map.get(l, :capacity)
               is_integer(cap) and cap > 0
             end) do
          active = active_affinity_cpu_ids(topo)
          active_set = if active != [], do: MapSet.new(active), else: nil

          filter_active = fn ids ->
            ids
            |> Enum.filter(&(is_integer(&1) and &1 >= 0))
            |> Enum.uniq()
            |> then(fn list ->
              if active_set, do: Enum.filter(list, &MapSet.member?(active_set, &1)), else: list
            end)
          end

          {marginal_cap, total_cap, keep_ids} =
            Enum.reduce(levels, {0, 0, []}, fn level, {m_acc, t_acc, k_acc} ->
              ids = filter_active.(Map.get(level, :cpu_ids) || [])
              cap = Map.get(level, :capacity)
              phys = if ids == [], do: 0, else: physical_cores_in_ids(topo, ids)
              tier_cap = cap * phys

              if Map.get(level, :role) == :efficiency and cap * 100 < top_cap * 35 do
                {m_acc + tier_cap, t_acc + tier_cap, k_acc}
              else
                {m_acc, t_acc + tier_cap, k_acc ++ ids}
              end
            end)

          if marginal_cap > 0 and total_cap > 0 and marginal_cap * 5 < total_cap and
               keep_ids != [] do
            keep_ids |> Enum.uniq() |> Enum.sort()
          else
            []
          end
        else
          []
        end

      _ ->
        []
    end
  end

  @doc """
  Returns `true` when `level` represents a genuinely lower-compute efficiency
  core tier relative to the fastest performance tier `top_level`.

  Distinguishes true asymmetric big.LITTLE / P+E cores from homogeneous
  multi-CCD designs (such as dual-CCD 3D V-Cache CPUs with identical core
  microarchitecture, L1 caches, and near-identical boost clocks).
  """
  @spec efficiency_tier?(map(), map(), atom() | nil, atom() | nil) :: boolean()
  def efficiency_tier?(level, top_level, host_os, host_arch \\ nil)
      when is_map(level) and is_map(top_level) do
    if Map.get(level, :role) != :efficiency do
      false
    else
      cap = Map.get(level, :capacity)
      top_cap = Map.get(top_level, :capacity)
      uarch = Map.get(level, :microarch)
      top_uarch = Map.get(top_level, :microarch)
      l1d = Map.get(level, :l1d_bytes)
      top_l1d = Map.get(top_level, :l1d_bytes)
      l1i = Map.get(level, :l1i_bytes)
      top_l1i = Map.get(top_level, :l1i_bytes)
      freq = Map.get(level, :max_freq_khz)
      top_freq = Map.get(top_level, :max_freq_khz)

      cond do
        host_os == :macos ->
          true

        host_arch != :x86_64 and is_integer(cap) and cap > 0 and is_integer(top_cap) and
            top_cap > 0 ->
          cap * 100 < top_cap * 75

        is_binary(uarch) and uarch != "" and is_binary(top_uarch) and top_uarch != "" ->
          uarch != top_uarch

        (is_integer(l1d) and l1d > 0 and is_integer(top_l1d) and top_l1d > 0 and l1d != top_l1d) or
            (is_integer(l1i) and l1i > 0 and is_integer(top_l1i) and top_l1i > 0 and
               l1i != top_l1i) ->
          true

        is_integer(freq) and freq > 0 and is_integer(top_freq) and top_freq > 0 ->
          freq * 100 < top_freq * 85

        true ->
          false
      end
    end
  end

  @doc """
  Returns sorted OS logical CPU IDs belonging to non-efficiency performance
  tiers, intersected with the current process CPU affinity mask (when present).

  Returns `[]` when the topology has no true efficiency tiers or when the
  current affinity mask excludes all performance cores.
  """
  @spec performance_cpu_ids(map()) :: [non_neg_integer()]
  def performance_cpu_ids(topo) when is_map(topo) do
    levels = Map.get(topo, :perf_levels) || []

    {host_os, host_arch} =
      case Map.get(topo, :host) do
        %{} = host -> {Map.get(host, :os), Map.get(host, :arch)}
        _ -> {nil, nil}
      end

    case levels do
      [top | _rest] when length(levels) >= 2 ->
        has_eff? = Enum.any?(levels, &efficiency_tier?(&1, top, host_os, host_arch))

        if has_eff? do
          perf_ids =
            levels
            |> Enum.reject(&efficiency_tier?(&1, top, host_os, host_arch))
            |> Enum.flat_map(&(Map.get(&1, :cpu_ids) || []))
            |> Enum.filter(&(is_integer(&1) and &1 >= 0))
            |> Enum.uniq()

          active = active_affinity_cpu_ids(topo)

          filtered =
            if active != [] do
              active_set = MapSet.new(active)
              Enum.filter(perf_ids, &MapSet.member?(active_set, &1))
            else
              perf_ids
            end

          Enum.sort(filtered)
        else
          []
        end

      _ ->
        []
    end
  end

  @doc false
  @spec encode_cpu_ids([non_neg_integer()]) :: binary() | nil
  def encode_cpu_ids([]), do: nil

  def encode_cpu_ids(ids) when is_list(ids) do
    ids
    |> Enum.filter(&(is_integer(&1) and &1 >= 0 and &1 <= 65_535))
    |> Enum.uniq()
    |> Enum.sort()
    |> case do
      [] -> nil
      valid -> for id <- valid, into: <<>>, do: <<id::unsigned-little-32>>
    end
  end

  @doc """
  Resolves the NIF memory mode for `gpu_memory_mode: :auto`.

  On macOS Metal, returns `:auto` (C NIF probes unified memory directly).
  On Linux, performs a zero-wake `Silico.GPU` probe and returns `:auto_unified`
  only when `probe.complete` is true and the target Mojo GPU API unambiguously
  maps to a zero-copy-eligible unified-memory compute accelerator (currently
  Linux CUDA unified SoCs such as Grace/Jetson). AMD ROCm/HIP APUs keep `:auto`
  (`hipMalloc` already allocates from unified KFD GTT memory without the
  `hipHostRegister` MMU-notifier overhead and concurrent ROCclr hazards); users
  may still opt in via `gpu_memory_mode: :unified`.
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
  unambiguously identifies the given Mojo `device_api` as using zero-copy
  host-wrapped unified memory under `gpu_memory_mode: :auto`.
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

  defp cgroup_quota_cap(topo) do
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
  end

  defp active_affinity_cpu_ids(topo) do
    aff_ids =
      case Map.get(topo, :affinity) do
        %{} = aff -> Map.get(aff, :cpu_ids) || []
        _ -> []
      end

    cpus = Map.get(topo, :cpus) || []

    cond do
      aff_ids != [] and cpus != [] ->
        online_set =
          cpus
          |> Enum.filter(&(is_map(&1) and Map.get(&1, :online, true) != false))
          |> Enum.map(&Map.get(&1, :id))
          |> MapSet.new()

        if MapSet.size(online_set) > 0 do
          Enum.filter(aff_ids, &MapSet.member?(online_set, &1))
        else
          aff_ids
        end

      true ->
        aff_ids
    end
  end

  defp physical_cores_in_affinity(topo) do
    aff_ids = active_affinity_cpu_ids(topo)
    phys_total = Map.get(topo, :physical_cores)

    cond do
      aff_ids != [] ->
        physical_cores_in_ids(topo, aff_ids)

      is_integer(phys_total) and phys_total > 0 ->
        phys_total

      true ->
        nil
    end
  end

  defp physical_cores_in_ids(topo, target_ids) when is_list(target_ids) do
    cpus = Map.get(topo, :cpus) || []
    phys_total = Map.get(topo, :physical_cores)

    if cpus != [] do
      id_set = MapSet.new(target_ids)

      distinct_cores =
        cpus
        |> Enum.filter(fn cpu ->
          is_map(cpu) and MapSet.member?(id_set, Map.get(cpu, :id)) and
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
        is_integer(phys_total) and phys_total > 0 -> min(phys_total, length(target_ids))
        true -> length(target_ids)
      end
    else
      if is_integer(phys_total) and phys_total > 0 do
        min(phys_total, length(target_ids))
      else
        length(target_ids)
      end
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
