defmodule DarkFlameMaster.Hardware do
  @moduledoc false

  alias DarkFlameMaster.Hardware.{
    CpuSched,
    GpuMemoryMode,
    LlvmFeatures,
    Riscv64,
    TargetFlags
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

  @doc false
  @spec ensure_feature_atoms_loaded() :: :ok
  def ensure_feature_atoms_loaded do
    for mod <- [LlvmFeatures, Riscv64, TargetFlags, CpuSched, GpuMemoryMode] do
      _ = Code.ensure_loaded(mod)
    end

    :ok
  end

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
      {:ok, topo} ->
        check_cpu_features_against_topology(
          required_features,
          Riscv64.enrich_riscv64_host_topology(topo)
        )

      :error ->
        :ok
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

  @doc false
  defdelegate extract_required_cpu_features(eff_target, default_arch \\ nil),
    to: LlvmFeatures

  @doc false
  defdelegate extract_required_cpu_constraints(eff_target, default_arch \\ nil),
    to: LlvmFeatures

  @doc false
  defdelegate feature_lists_consistent?(arch, flag_feat_str, eff_feat_str),
    to: LlvmFeatures

  @doc false
  defdelegate parse_riscv64_arch_string(arch_str), to: Riscv64

  @doc false
  defdelegate parse_riscv64_elf_arch_string(arch_str), to: Riscv64

  @doc false
  defdelegate extract_riscv64_arch_string_requirements_checked(arch_str), to: Riscv64

  @doc false
  defdelegate extract_riscv64_arch_string_requirements(arch_str), to: Riscv64

  @doc false
  defdelegate merge_riscv64_constraints(c1, c2), to: Riscv64

  @doc false
  defdelegate check_cpu_constraints(required_constraints), to: Riscv64

  @doc false
  defdelegate check_cpu_constraints_against_topology(required_constraints, topo), to: Riscv64

  @doc false
  defdelegate check_riscv64_rvv_compatibility(required_features), to: Riscv64

  @doc false
  defdelegate check_riscv64_rvv_compatibility_against_topology(required_features, topo),
    to: Riscv64

  @doc false
  defdelegate supported_riscv64_cpus(), to: Riscv64

  @doc false
  defdelegate riscv64_cpu_profile_requirements(cpu_name), to: Riscv64

  @doc false
  defdelegate riscv64_target_cpu_from_topology(topo), to: Riscv64

  @doc false
  defdelegate riscv64_host_target_cpu(), to: Riscv64

  @doc false
  defdelegate expand_riscv64_topology_features(topo), to: Riscv64

  @doc false
  defdelegate enrich_riscv64_topology_from_cpuinfo(topo, content), to: Riscv64

  @doc false
  defdelegate parse_riscv64_cpuinfo_isa_intersection(content), to: Riscv64

  @doc false
  defdelegate cpu_scheduling_mode(opts \\ []), to: CpuSched

  @doc false
  defdelegate cpu_threads_override(opts \\ []), to: CpuSched

  @doc false
  defdelegate cpu_execution_plan(opts \\ []), to: CpuSched

  @doc false
  defdelegate cpu_affinity_bin(opts \\ []), to: CpuSched

  @doc false
  defdelegate default_cpu_threads(opts \\ []), to: CpuSched

  @doc false
  defdelegate compute_default_cpu_threads(topo, schedulers_online), to: CpuSched

  @doc false
  defdelegate compute_cpu_execution_plan(topo, schedulers_online, mode \\ :auto),
    to: CpuSched

  @doc false
  defdelegate auto_performance_cpu_ids(topo), to: CpuSched

  @doc false
  defdelegate efficiency_tier?(level, top_level, host_os, host_arch \\ nil), to: CpuSched

  @doc false
  defdelegate performance_cpu_ids(topo), to: CpuSched

  @doc false
  defdelegate encode_cpu_ids(ids), to: CpuSched

  @doc false
  defdelegate resolve_auto_gpu_memory_mode(rt, device_id), to: GpuMemoryMode

  @doc false
  defdelegate linux_device_unified?(device_api, device_name \\ ""), to: GpuMemoryMode

  @doc false
  defdelegate auto_unified_eligible_api?(device_api), to: GpuMemoryMode

  @doc false
  defdelegate has_unified_linux_compute_gpu?(devices), to: GpuMemoryMode

  @doc false
  defdelegate linux_gpu_unambiguously_unified?(devices, device_api), to: GpuMemoryMode

  @doc false
  defdelegate extract_effective_target_flag_values_strict(eff, flag), to: TargetFlags

  @doc false
  defdelegate valid_feature_list_string?(val), to: TargetFlags

  @doc false
  defdelegate valid_target_scalar_value?(val), to: TargetFlags
end
