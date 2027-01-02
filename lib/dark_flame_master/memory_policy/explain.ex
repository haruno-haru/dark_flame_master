defmodule DarkFlameMaster.MemoryPolicy.Explain do
  @moduledoc false

  alias DarkFlameMaster.MemoryPolicy.{ByteSize, ExecutionPlan, FitError}

  @spec format(
          {:ok, ExecutionPlan.t()}
          | {:error, FitError.t()}
          | ExecutionPlan.t()
          | FitError.t()
        ) :: String.t()
  def format({:ok, %ExecutionPlan{} = p}), do: format(p)
  def format({:error, %FitError{} = e}), do: format(e)

  def format(%ExecutionPlan{} = p) do
    fp = p.footprint
    pol = p.policy
    total_moe = map_size(fp.moe_layer_bytes)
    b = &ByteSize.format/1

    env =
      if pol.unified_memory? do
        "UMA joint (total=#{fmt_b(p.effective_total_budget_bytes)}, vram=#{fmt_b(p.effective_vram_budget_bytes)}, " <>
          "host=#{fmt_b(p.effective_host_budget_bytes)}, headroom=#{b.(p.headroom_bytes)})"
      else
        "Discrete split (vram=#{fmt_b(p.effective_vram_budget_bytes)}, " <>
          "host=#{fmt_b(p.effective_host_budget_bytes)}, headroom=#{b.(p.headroom_bytes)})"
      end

    ple =
      cond do
        fp.ple_weight_bytes == 0 ->
          "none"

        p.ple_offload? ->
          req = if fp.ple_requires_offload?, do: ", required by manifest", else: ""
          "offloaded (SLRU #{p.ple_cache_mib} MiB, saved #{b.(fp.ple_weight_bytes)}#{req})"

        true ->
          "GPU-resident (#{b.(fp.ple_weight_bytes)})"
      end

    moe =
      case {total_moe, length(p.expert_offload_layers)} do
        {0, _} ->
          "none"

        {n, 0} ->
          "0/#{n} offloaded (all GPU-resident)"

        {n, k} ->
          "#{k}/#{n} offloaded (layers #{format_ranges(p.expert_offload_layers)}, " <>
            "SLRU #{p.expert_cache_mib} MiB, ExpertSlots #{b.(p.gpu_expert_slots_bytes)})"
      end

    sl =
      if p.lm_head_shortlist == :off,
        do: "off",
        else: "#{p.lm_head_shortlist} (+#{b.(p.gpu_shortlist_bytes)})"

    base_lines = [
      "Memory Policy Plan (#{fp.model_name})",
      "  Profile        : #{pol.profile} | placement=#{p.placement} | overflow=#{pol.overflow}",
      "  Envelope       : #{env}",
      "  Runtime limits : gpu_memory_limit=#{fmt_lim(p.gpu_memory_limit_bytes)} | gpu_cache_limit=#{b.(p.gpu_cache_limit_bytes)}",
      "  Placement      : PLE=#{ple}",
      "                   MoE=#{moe}",
      "                   shortlist=#{sl} | chunk=#{p.prefill_chunk_size} | max_seq=#{p.max_seq} (#{p.kv_dtype}) | prefault=#{p.prefault_weights?}",
      "  GPU breakdown  : weights=#{b.(p.gpu_weights_bytes)}, shortlist=#{b.(p.gpu_shortlist_bytes)}, kv=#{b.(p.gpu_kv_bytes)}, state=#{b.(p.gpu_state_bytes)}, spec=#{b.(p.gpu_speculative_bytes)}, slots=#{b.(p.gpu_expert_slots_bytes)}, scratch=#{b.(p.gpu_scratch_bytes)}, pool=#{b.(p.gpu_pool_bytes)}",
      "  Totals         : GPU=#{b.(p.total_gpu_bytes)} | Host SLRU=#{b.(p.total_host_cache_bytes)} (PLE=#{b.(p.host_ple_cache_bytes)}, MoE=#{b.(p.host_expert_cache_bytes)}) | Committed=#{b.(p.total_committed_bytes)}",
      "  Surplus        : total=#{fmt_sb(p.surplus_total_bytes)} | vram=#{fmt_sb(p.surplus_vram_bytes)} | host=#{fmt_sb(p.surplus_host_bytes)}"
    ]

    extra =
      if(p.relaxations == [],
        do: [],
        else: ["  Relaxations    : " <> Enum.join(p.relaxations, "; ")]
      ) ++
        Enum.map(p.warnings, &("  WARNING        : " <> &1))

    Enum.join(base_lines ++ extra, "\n")
  end

  def format(%FitError{} = e) do
    bd = e.breakdown || %{}
    g = fn k -> ByteSize.format(Map.get(bd, k, 0)) end

    lines = [
      "Memory Policy Fit FAILED (reason=#{e.reason})",
      "  Budget         : #{fmt_b(e.budget_bytes)}",
      "  Required       : #{ByteSize.format(e.required_bytes)}",
      "  Deficit        : #{ByteSize.format(e.deficit_bytes)}",
      "  Breakdown      : gpu_weights=#{g.(:gpu_weights_bytes)}, shortlist=#{g.(:gpu_shortlist_bytes)}, kv=#{g.(:gpu_kv_bytes)}, state=#{g.(:gpu_state_bytes)}, slots=#{g.(:gpu_expert_slots_bytes)}, scratch=#{g.(:gpu_scratch_bytes)}, pool=#{g.(:gpu_pool_bytes)}, host_cache=#{g.(:total_host_cache_bytes)}, headroom=#{g.(:headroom_bytes)}"
    ]

    suggs =
      case e.suggestions || [] do
        [] -> []
        list -> ["  Suggestions    :" | Enum.map(list, &("    - " <> &1))]
      end

    Enum.join(lines ++ suggs, "\n")
  end

  @spec format_ranges([non_neg_integer()]) :: String.t()
  def format_ranges([]), do: "none"

  def format_ranges(sorted) do
    sorted
    |> Enum.reduce([], fn
      x, [] -> [{x, x}]
      x, [{s, e} | r] when x == e + 1 -> [{s, x} | r]
      x, acc -> [{x, x} | acc]
    end)
    |> Enum.reverse()
    |> Enum.map_join(",", fn
      {s, s} -> "#{s}"
      {s, e} -> "#{s}..#{e}"
    end)
  end

  @spec fmt_b(non_neg_integer() | :unlimited | nil) :: String.t()
  def fmt_b(:unlimited), do: "unlimited"
  def fmt_b(nil), do: "none"
  def fmt_b(n), do: ByteSize.format(n)

  defp fmt_lim(0), do: "unlimited"
  defp fmt_lim(n), do: ByteSize.format(n)
  defp fmt_sb(:unlimited), do: "unlimited"
  defp fmt_sb(n) when n < 0, do: "-" <> ByteSize.format(-n)
  defp fmt_sb(n), do: ByteSize.format(n)
end
