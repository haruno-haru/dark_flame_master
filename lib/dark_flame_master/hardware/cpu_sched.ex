defmodule DarkFlameMaster.Hardware.CpuSched do
  @moduledoc false

  alias DarkFlameMaster.{Coordinator, Hardware, Toolchain}

  @ns DarkFlameMaster.Hardware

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
      {@ns, :cpu_execution_plan, mode, schedulers, threads_override},
      fn ->
        base =
          case Hardware.cpu_topology() do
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
end
