defmodule DarkFlameMaster.MemoryPolicy.FitPlanner do
  @moduledoc """
  Pure pre-flight memory solver that fits a `%ModelFootprint{}` into a
  `%MemoryPolicy{}` without allocating any GPU or host weight buffers.

  Relaxation order (respecting pinned overrides): idle `gpu_cache_limit` ->
  `prefill_chunk_size` -> `Q2` shortlist -> PLE offload -> reverse contiguous
  `superblock_groups` MoE offload (accounting for `ExpertSlots` GPU pool when
  `K >= 1`) -> `max_seq` clamp (if `:auto` or `allow_kv_clamp: true`) ->
  fail-closed `%FitError{}`.
  """

  alias DarkFlameMaster.MemoryPolicy

  alias DarkFlameMaster.MemoryPolicy.{
    ByteSize,
    ExecutionPlan,
    Explain,
    FitError,
    HostCaps,
    ModelFootprint
  }

  @mib 1_048_576
  @cache_ladder [256 * @mib, 64 * @mib, 0]
  @chunk_ladder [1024, 512, 256, 128]
  @ple_cache_ladder [256, 128, 64, 0]

  @eval_plan_fields ~w(
    headroom_bytes gpu_weights_bytes gpu_shortlist_bytes gpu_kv_bytes gpu_state_bytes
    gpu_speculative_bytes gpu_expert_slots_bytes gpu_scratch_bytes gpu_pool_bytes
    total_gpu_bytes host_ple_cache_bytes host_expert_cache_bytes total_host_cache_bytes
    total_committed_bytes
  )a

  @error_bd_fields ~w(
    gpu_weights_bytes gpu_shortlist_bytes gpu_kv_bytes gpu_state_bytes gpu_speculative_bytes
    gpu_expert_slots_bytes gpu_scratch_bytes gpu_pool_bytes total_gpu_bytes
    total_host_cache_bytes headroom_bytes total_committed_bytes
  )a

  @spec plan(ModelFootprint.t(), MemoryPolicy.t(), keyword()) ::
          {:ok, ExecutionPlan.t()} | {:error, FitError.t()}
  def plan(%ModelFootprint{} = raw_fp, %MemoryPolicy{} = policy, opts \\ [])
      when is_list(opts) do
    fp = ModelFootprint.new(Map.from_struct(raw_fp))

    with {:ok, st0} <- init_state(fp, policy) do
      solve(st0, fp, policy, build_host_warnings(policy, Keyword.get(opts, :host_caps)))
    end
  end

  @spec plan!(ModelFootprint.t(), MemoryPolicy.t(), keyword()) :: ExecutionPlan.t()
  def plan!(%ModelFootprint{} = fp, %MemoryPolicy{} = policy, opts \\ []) do
    case plan(fp, policy, opts) do
      {:ok, p} -> p
      {:error, %FitError{} = err} -> raise err
    end
  end

  @spec explain(
          {:ok, ExecutionPlan.t()}
          | {:error, FitError.t()}
          | ExecutionPlan.t()
          | FitError.t()
        ) :: String.t()
  defdelegate explain(plan_or_error), to: Explain, as: :format

  ## Solver Core

  defp init_state(fp, policy) do
    ov = policy.overrides
    has_ple? = fp.ple_weight_bytes > 0

    if has_ple? and fp.ple_requires_offload? and ov.ple_offload == false do
      {:error,
       mk_err(
         :ple_requires_offload,
         policy.memory_budget_bytes || policy.vram_budget_bytes,
         fp.ple_weight_bytes,
         fp.ple_weight_bytes,
         %{ple_weight_bytes: fp.ple_weight_bytes},
         [
           "checkpoint uses a storage-backed PLE manifest (ple-store.json) that cannot be loaded GPU-resident",
           "remove ple_offload: false (or use profile: :auto / :balanced instead of :resident)"
         ]
       )}
    else
      {exp_layers, exp_pin?} = init_experts(ov.expert_offload, fp)
      ple_off? = has_ple? and (fp.ple_requires_offload? or ov.ple_offload == true)
      slru_def = if policy.profile == :low_memory, do: 64, else: 256

      chunk_tgt =
        auto_or(ov.prefill_chunk_size, if(policy.profile == :low_memory, do: 256, else: 1024))

      sl_auto =
        if(fp.shortlist_supported? and fp.shortlist_bytes > 0 and policy.profile != :low_memory,
          do: :q2_top64,
          else: :off
        )

      sl_want = auto_or(ov.lm_head_shortlist, sl_auto)

      {:ok,
       %{
         ple_offload?: ple_off?,
         ple_pinned?: ov.ple_offload != :auto or (has_ple? and fp.ple_requires_offload?),
         ple_cache_mib: if(ple_off?, do: auto_or(ov.ple_cache_mib, slru_def), else: 0),
         ple_cache_pinned?: ov.ple_cache_mib != :auto,
         expert_layers: exp_layers,
         expert_pinned?: exp_pin?,
         expert_cache_mib:
           if(exp_layers != [], do: auto_or(ov.expert_cache_mib, slru_def), else: 0),
         expert_cache_pinned?: ov.expert_cache_mib != :auto,
         expert_io_threads: auto_or(ov.expert_io_threads, 2),
         kv_dtype: auto_or(ov.kv_dtype, fp.default_kv_dtype),
         max_seq: auto_or(ov.max_seq, fp.default_max_seq),
         max_seq_pinned?: ov.max_seq != :auto and not ov.allow_kv_clamp,
         chunk_size: chunk_tgt,
         chunk_target: chunk_tgt,
         chunk_pinned?: ov.prefill_chunk_size != :auto,
         shortlist: sl_want,
         shortlist_want: sl_want,
         shortlist_pinned?: ov.lm_head_shortlist != :auto,
         gpu_cache_bytes: policy.gpu_cache_limit_bytes,
         gpu_cache_target: policy.gpu_cache_limit_bytes,
         gpu_cache_pinned?:
           Map.get(policy.sources, :gpu_cache_limit_bytes, :default) in [
             :opt,
             :policy,
             :app_env,
             :os_env
           ],
         prefault?: auto_or(ov.prefault_weights, policy.profile != :low_memory),
         relaxations: []
       }}
    end
  end

  defp init_experts(:auto, _fp), do: {[], false}
  defp init_experts(false, _fp), do: {[], true}
  defp init_experts(true, fp), do: {fp.moe_layer_bytes |> Map.keys() |> Enum.sort(), true}

  defp init_experts(list, fp) when is_list(list) do
    Enum.each(list, fn i ->
      unless Map.has_key?(fp.moe_layer_bytes, i),
        do:
          raise(ArgumentError, "expert_offload layer #{i} is not a MoE layer in #{fp.model_name}")
    end)

    {Enum.sort(list), true}
  end

  defp auto_or(:auto, fallback), do: fallback
  defp auto_or(v, _fallback), do: v

  defp solve(st0, fp, policy, warnings) do
    st =
      st0
      |> trim_host_ple_cache(fp, policy)
      |> relax_ladder(:gpu_cache_bytes, :gpu_cache_pinned?, @cache_ladder, fp, policy)
      |> relax_ladder(:chunk_size, :chunk_pinned?, @chunk_ladder, fp, policy)
      |> then(fn s ->
        if fits?(eval(s, fp, policy)) or s.shortlist_pinned?, do: s, else: %{s | shortlist: :off}
      end)

    {st, ple_now?} = relax_ple(st, fp, policy)
    {st, moe_now?} = relax_moe(st, fp, policy)

    st =
      st
      |> relax_remaining_slru(fp, policy)
      |> relax_max_seq(fp, policy)
      |> then(fn s ->
        if((ple_now? or moe_now?) and fits?(eval(s, fp, policy)),
          do: reclaim_surplus(s, fp, policy),
          else: s
        )
      end)
      |> size_auto_expert_cache(fp, policy)
      |> enforce_balanced_shortlist(fp, policy)

    st = %{st | relaxations: summarize_relaxations(st0, st, fp, policy)}
    ev = eval(st, fp, policy)

    cond do
      fits?(ev) ->
        {:ok, build_plan(st, ev, fp, policy, warnings)}

      policy.overflow == :warn ->
        {req, bud, defc} = primary_metrics(ev, policy)

        msg =
          "budget overflow allowed by overflow: :warn (deficit=#{fmt_bytes(defc)}, required=#{fmt_bytes(req)}, budget=#{fmt_b(bud)})"

        {:ok, build_plan(st, ev, fp, policy, warnings ++ [msg])}

      true ->
        {:error, build_failure_error(st, ev, fp, policy)}
    end
  end

  defp relax_ladder(st, field, pin, ladder, fp, pol) do
    if fits?(eval(st, fp, pol)) or Map.fetch!(st, pin),
      do: st,
      else: step_ladder(st, field, ladder, &fits?(eval(&1, fp, pol)))
  end

  defp step_ladder(st, field, ladder, stop_fn) do
    Enum.reduce_while(ladder, st, fn tgt, acc ->
      if tgt < Map.fetch!(acc, field) do
        cand = Map.put(acc, field, tgt)
        if stop_fn.(cand), do: {:halt, cand}, else: {:cont, cand}
      else
        {:cont, acc}
      end
    end)
  end

  defp trim_host_ple_cache(st, fp, pol) do
    if eval(st, fp, pol).host_deficit > 0 and st.ple_offload? and not st.ple_cache_pinned?,
      do:
        step_ladder(st, :ple_cache_mib, @ple_cache_ladder, &(eval(&1, fp, pol).host_deficit == 0)),
      else: st
  end

  defp relax_ple(st, fp, pol) do
    cond do
      fits?(eval(st, fp, pol)) or fp.ple_weight_bytes == 0 ->
        {st, false}

      not st.ple_offload? and not st.ple_pinned? ->
        init_mib =
          if st.ple_cache_pinned?,
            do: st.ple_cache_mib,
            else: if(pol.profile == :low_memory, do: 64, else: 256)

        {adjust_ple_cache(%{st | ple_offload?: true, ple_cache_mib: init_mib}, fp, pol), true}

      st.ple_offload? and not st.ple_cache_pinned? and st.ple_cache_mib > 0 ->
        {adjust_ple_cache(st, fp, pol), false}

      true ->
        {st, false}
    end
  end

  defp adjust_ple_cache(st, fp, pol) do
    ev = eval(st, fp, pol)
    {_, _, defc} = primary_metrics(ev, pol)

    cond do
      fits?(ev) or st.ple_cache_pinned? or st.ple_cache_mib == 0 ->
        st

      ev.host_deficit > 0 or defc <= st.ple_cache_mib * @mib ->
        step_ladder(st, :ple_cache_mib, @ple_cache_ladder, fn cand ->
          c = eval(cand, fp, pol)
          fits?(c) or (ev.host_deficit > 0 and c.host_deficit == 0)
        end)

      st.ple_cache_mib > 128 ->
        %{st | ple_cache_mib: 128}

      true ->
        st
    end
  end

  defp relax_moe(st, fp, pol) do
    total_moe = map_size(fp.moe_layer_bytes)

    if fits?(eval(st, fp, pol)) or st.expert_pinned? or total_moe == 0 do
      {st, false}
    else
      ordered =
        fp.superblock_groups
        |> Enum.reverse()
        |> Enum.flat_map(&Enum.reverse/1)
        |> Enum.filter(&Map.has_key?(fp.moe_layer_bytes, &1))
        |> Enum.uniq()

      seen = MapSet.new(ordered)

      rest =
        fp.moe_layer_bytes
        |> Map.keys()
        |> Enum.reject(&MapSet.member?(seen, &1))
        |> Enum.sort(:desc)

      base_cache = if st.expert_cache_pinned?, do: st.expert_cache_mib, else: 0

      picked =
        Enum.reduce_while(ordered ++ rest, [], fn idx, acc ->
          next = Enum.sort([idx | acc])
          cand = %{st | expert_layers: next, expert_cache_mib: base_cache}
          if fits?(eval(cand, fp, pol)), do: {:halt, next}, else: {:cont, next}
        end)

      ple_mib =
        if length(picked) == total_moe and st.ple_offload? and not st.ple_cache_pinned? and
             st.ple_cache_mib > 64,
           do: 64,
           else: st.ple_cache_mib

      {%{st | expert_layers: picked, expert_cache_mib: base_cache, ple_cache_mib: ple_mib},
       picked != []}
    end
  end

  defp relax_remaining_slru(st, fp, pol) do
    st =
      if not fits?(eval(st, fp, pol)) and st.ple_offload? and not st.ple_cache_pinned?,
        do: step_ladder(st, :ple_cache_mib, @ple_cache_ladder, &fits?(eval(&1, fp, pol))),
        else: st

    if not fits?(eval(st, fp, pol)) and st.expert_layers != [] and not st.expert_cache_pinned?,
      do: %{st | expert_cache_mib: 0},
      else: st
  end

  defp relax_max_seq(st, fp, pol) do
    ev = eval(st, fp, pol)
    kv_tok = fp.kv_bytes_per_token_fn.(st.kv_dtype)
    deficit = max(ev.vram_deficit, ev.total_deficit)
    cur_kv = st.max_seq * kv_tok

    if fits?(ev) or st.max_seq_pinned? or kv_tok <= 0 or cur_kv <= deficit do
      st
    else
      toks = div(cur_kv - deficit, kv_tok)
      step = if toks >= 512, do: 128, else: 64

      clamped =
        if toks < fp.min_max_seq, do: toks, else: max(fp.min_max_seq, div(toks, step) * step)

      cand = %{st | max_seq: clamped}

      if clamped >= fp.min_max_seq and clamped < st.max_seq and fits?(eval(cand, fp, pol)),
        do: cand,
        else: st
    end
  end

  defp reclaim_surplus(st, fp, pol) do
    st = restore_up(st, :chunk_size, :chunk_pinned?, st.chunk_target, @chunk_ladder, fp, pol)

    total_moe = map_size(fp.moe_layer_bytes)
    full_moe? = total_moe > 0 and length(st.expert_layers) == total_moe
    partial_moe? = st.expert_layers != [] and not full_moe?

    st =
      if not st.shortlist_pinned? and st.shortlist == :off and st.shortlist_want != :off and
           not full_moe? do
        cand = %{st | shortlist: st.shortlist_want}
        ev = eval(cand, fp, pol)

        ok? =
          fits?(ev) and
            (not (pol.profile == :balanced or partial_moe?) or
               surplus_ge?(ev, pol, fp.shortlist_bytes))

        if ok?, do: cand, else: st
      else
        st
      end

    restore_up(
      st,
      :gpu_cache_bytes,
      :gpu_cache_pinned?,
      st.gpu_cache_target,
      [st.gpu_cache_target, 128 * @mib, 64 * @mib],
      fp,
      pol
    )
  end

  defp restore_up(st, field, pin, target, pool, fp, pol) do
    cur = Map.fetch!(st, field)

    if Map.fetch!(st, pin) or cur >= target do
      st
    else
      cands = pool |> Enum.filter(&(&1 > cur and &1 <= target)) |> Enum.uniq() |> Enum.sort(:desc)

      case Enum.find(cands, &fits?(eval(Map.put(st, field, &1), fp, pol))) do
        nil -> st
        best -> Map.put(st, field, best)
      end
    end
  end

  defp size_auto_expert_cache(st, fp, pol) do
    ev = eval(st, fp, pol)

    if st.expert_layers == [] or st.expert_cache_pinned? or not fits?(ev) do
      st
    else
      max_m =
        cond do
          pol.profile == :low_memory -> 64
          pol.unified_memory? -> 256
          true -> 512
        end

      chosen =
        case min_s(ev.surplus_host, ev.surplus_total) do
          :unlimited ->
            max_m

          n when is_integer(n) and n > 0 ->
            Enum.find([max_m, 128, 64, 32, 16], 0, &(div(div(n, @mib), 2) >= &1))

          _ ->
            0
        end

      cand = %{st | expert_cache_mib: chosen}
      if fits?(eval(cand, fp, pol)), do: cand, else: st
    end
  end

  defp enforce_balanced_shortlist(st, fp, pol) do
    if pol.profile == :balanced and not st.shortlist_pinned? and st.shortlist != :off and
         fp.shortlist_bytes > 0 do
      ev = eval(st, fp, pol)

      if fits?(ev) and not surplus_ge?(ev, pol, fp.shortlist_bytes),
        do: %{st | shortlist: :off},
        else: st
    else
      st
    end
  end

  defp summarize_relaxations(st0, st, fp, pol) do
    b = &fmt_bytes/1

    ple_msg =
      cond do
        not st0.ple_offload? and st.ple_offload? ->
          "offloaded PLE (saved #{b.(fp.ple_weight_bytes)}, SLRU #{st.ple_cache_mib} MiB)"

        st0.ple_offload? and st.ple_offload? and st.ple_cache_mib < st0.ple_cache_mib ->
          "trimmed ple_cache_mib #{st0.ple_cache_mib}->#{st.ple_cache_mib}"

        true ->
          nil
      end

    moe_msg =
      if length(st.expert_layers) > length(st0.expert_layers) do
        saved = Enum.reduce(st.expert_layers, 0, &(Map.fetch!(fp.moe_layer_bytes, &1) + &2))

        "offloaded #{length(st.expert_layers)}/#{map_size(fp.moe_layer_bytes)} MoE layers (#{fmt_ranges(st.expert_layers)}, saved #{b.(saved)}, SLRU #{st.expert_cache_mib} MiB)"
      end

    sl_tail = if pol.profile == :balanced, do: "; :balanced needs >= 2x surplus)", else: ")"

    Enum.reject(
      [
        if(st.gpu_cache_bytes < st0.gpu_cache_bytes,
          do: "trimmed gpu_cache_limit #{b.(st0.gpu_cache_bytes)}->#{b.(st.gpu_cache_bytes)}"
        ),
        if(st.chunk_size < st0.chunk_size,
          do: "shrunk prefill_chunk_size #{st0.chunk_size}->#{st.chunk_size}"
        ),
        if(st0.shortlist != :off and st.shortlist == :off,
          do: "disabled lm_head_shortlist (saved #{b.(fp.shortlist_bytes)}" <> sl_tail
        ),
        ple_msg,
        moe_msg,
        if(st.max_seq < st0.max_seq, do: "clamped max_seq #{st0.max_seq}->#{st.max_seq}")
      ],
      &is_nil/1
    )
  end

  ## Accounting & Builders

  defp eval(st, fp, pol) do
    off = MapSet.new(st.expert_layers)

    res_moe =
      Enum.reduce(fp.moe_layer_bytes, 0, fn {i, b}, a ->
        if MapSet.member?(off, i), do: a, else: a + b
      end)

    gpu_w =
      fp.non_expert_weight_bytes + if(st.ple_offload?, do: 0, else: fp.ple_weight_bytes) + res_moe

    gpu_sl = if st.shortlist == :off, do: 0, else: fp.shortlist_bytes
    gpu_kv = st.max_seq * fp.kv_bytes_per_token_fn.(st.kv_dtype)
    gpu_slots = if st.expert_layers == [], do: 0, else: fp.moe_slot_overhead_fn.(st.chunk_size)
    gpu_scr = fp.prefill_scratch_fn.(st.chunk_size)

    total_gpu =
      gpu_w + gpu_sl + gpu_kv + fp.fixed_state_bytes + fp.speculative_tape_bytes + gpu_slots +
        gpu_scr + st.gpu_cache_bytes

    host_ple = if st.ple_offload?, do: st.ple_cache_mib * @mib, else: 0
    host_exp = if st.expert_layers != [], do: st.expert_cache_mib * @mib, else: 0
    total_host = host_ple + host_exp
    hr = pol.headroom_bytes
    committed = total_gpu + total_host + hr
    vram_used = if pol.unified_memory?, do: total_gpu, else: total_gpu + hr
    {td, stot} = check_cap(committed, pol.memory_budget_bytes)
    {vd, svram} = check_cap(vram_used, pol.vram_budget_bytes)
    {hd, shost} = check_cap(total_host, pol.host_ram_budget_bytes)

    %{
      gpu_weights_bytes: gpu_w,
      gpu_shortlist_bytes: gpu_sl,
      gpu_kv_bytes: gpu_kv,
      gpu_state_bytes: fp.fixed_state_bytes,
      gpu_speculative_bytes: fp.speculative_tape_bytes,
      gpu_expert_slots_bytes: gpu_slots,
      gpu_scratch_bytes: gpu_scr,
      gpu_pool_bytes: st.gpu_cache_bytes,
      total_gpu_bytes: total_gpu,
      host_ple_cache_bytes: host_ple,
      host_expert_cache_bytes: host_exp,
      total_host_cache_bytes: total_host,
      headroom_bytes: hr,
      total_committed_bytes: committed,
      total_deficit: td,
      vram_deficit: vd,
      host_deficit: hd,
      surplus_total: stot,
      surplus_vram: svram,
      surplus_host: shost
    }
  end

  defp check_cap(_, cap) when cap in [:unlimited, nil], do: {0, :unlimited}
  defp check_cap(u, cap) when u <= cap, do: {0, cap - u}
  defp check_cap(u, cap), do: {u - cap, cap - u}

  defp fits?(ev), do: ev.total_deficit == 0 and ev.vram_deficit == 0 and ev.host_deficit == 0

  defp surplus_ge?(ev, _pol, min_b),
    do: s_ok?(ev.surplus_total, min_b) and s_ok?(ev.surplus_vram, min_b)

  defp s_ok?(:unlimited, _), do: true
  defp s_ok?(n, min_b), do: n >= min_b
  defp min_s(:unlimited, b), do: b
  defp min_s(a, :unlimited), do: a
  defp min_s(a, b), do: min(a, b)

  defp primary_metrics(ev, pol) do
    cond do
      pol.unified_memory? and ev.total_deficit >= ev.vram_deficit and
          ev.total_deficit >= ev.host_deficit ->
        {ev.total_committed_bytes, pol.memory_budget_bytes, ev.total_deficit}

      ev.vram_deficit >= ev.host_deficit and ev.vram_deficit >= ev.total_deficit ->
        {if(pol.unified_memory?,
           do: ev.total_gpu_bytes,
           else: ev.total_gpu_bytes + ev.headroom_bytes
         ), pol.vram_budget_bytes, ev.vram_deficit}

      ev.host_deficit > 0 ->
        {ev.total_host_cache_bytes, pol.host_ram_budget_bytes, ev.host_deficit}

      true ->
        {ev.total_committed_bytes, pol.memory_budget_bytes || pol.vram_budget_bytes,
         ev.total_deficit}
    end
  end

  defp build_plan(st, ev, fp, pol, warnings) do
    total_moe = map_size(fp.moe_layer_bytes)
    off = length(st.expert_layers)

    placement =
      cond do
        total_moe > 0 and off == total_moe -> :full_moe_offload
        off > 0 -> :partial_moe_offload
        st.ple_offload? -> :ple_offload
        true -> :resident
      end

    struct!(
      ExecutionPlan,
      Map.merge(Map.take(ev, @eval_plan_fields), %{
        policy: pol,
        footprint: fp,
        placement: placement,
        ple_offload?: st.ple_offload?,
        ple_cache_mib: st.ple_cache_mib,
        expert_offload_layers: st.expert_layers,
        expert_cache_mib: st.expert_cache_mib,
        expert_io_threads: st.expert_io_threads,
        lm_head_shortlist: st.shortlist,
        prefill_chunk_size: st.chunk_size,
        max_seq: st.max_seq,
        kv_dtype: st.kv_dtype,
        prefault_weights?: st.prefault?,
        gpu_memory_limit_bytes:
          MemoryPolicy.effective_gpu_limit_bytes(pol, ev.total_host_cache_bytes),
        gpu_cache_limit_bytes: st.gpu_cache_bytes,
        residency_cap_bytes: pol.residency_cap_bytes,
        scratch_cap_bytes: pol.scratch_cap_bytes,
        effective_vram_budget_bytes: pol.vram_budget_bytes,
        effective_host_budget_bytes: pol.host_ram_budget_bytes,
        effective_total_budget_bytes: pol.memory_budget_bytes,
        surplus_vram_bytes: ev.surplus_vram,
        surplus_host_bytes: ev.surplus_host,
        surplus_total_bytes: ev.surplus_total,
        relaxations: st.relaxations,
        warnings: warnings
      })
    )
  end

  defp build_failure_error(st, ev, fp, pol) do
    moe_n = map_size(fp.moe_layer_bytes)
    rem_moe? = moe_n > 0 and length(st.expert_layers) < moe_n

    pin? =
      (fp.ple_weight_bytes > 0 and not st.ple_offload? and st.ple_pinned?) or
        (rem_moe? and st.expert_pinned?) or
        (st.shortlist != :off and st.shortlist_pinned?) or
        (st.gpu_cache_bytes > 0 and st.gpu_cache_pinned?) or
        (st.max_seq > fp.min_max_seq and st.max_seq_pinned?)

    reason =
      cond do
        pin? ->
          :pinned_overrides_exceed_budget

        ev.host_deficit > 0 and ev.vram_deficit == 0 and ev.total_deficit == 0 ->
          :exceeds_host_ram_budget

        pol.unified_memory? and ev.total_deficit >= ev.vram_deficit ->
          :exceeds_total_budget

        true ->
          :exceeds_vram_budget
      end

    {req, bud, defc} = primary_metrics(ev, pol)
    flag = if pol.unified_memory?, do: "--memory-budget", else: "--vram-budget"
    moe_sum = Enum.sum(Map.values(fp.moe_layer_bytes))

    suggs =
      Enum.reject(
        [
          if(is_integer(req) and req > 0, do: "increase #{flag} to at least #{fmt_bytes(req)}"),
          if(fp.ple_weight_bytes > 0 and not st.ple_offload? and st.ple_pinned?,
            do:
              "allow PLE offload (unpin ple_offload: false or avoid profile: :resident) to save #{fmt_bytes(fp.ple_weight_bytes)}"
          ),
          if(rem_moe? and st.expert_pinned?,
            do: "allow MoE offload (expert_offload: :auto) to offload up to #{fmt_bytes(moe_sum)}"
          ),
          if(st.max_seq_pinned? and ev.gpu_kv_bytes > 0,
            do: "enable allow_kv_clamp: true or lower --max-seq below #{st.max_seq}"
          ),
          if(ev.host_deficit > 0, do: "increase --host-ram-budget or lower SLRU cache sizes")
        ],
        &is_nil/1
      )

    mk_err(reason, bud, req, defc, Map.take(ev, @error_bd_fields), suggs)
  end

  defp mk_err(reason, bud, req, defc, bd, suggs) do
    %FitError{
      reason: reason,
      budget_bytes: bud,
      required_bytes: req,
      deficit_bytes: defc,
      breakdown: bd,
      suggestions: suggs,
      message:
        "model does not fit within memory policy (#{reason}): required=#{fmt_bytes(req)}, budget=#{fmt_b(bud)}, deficit=#{fmt_bytes(defc)}"
    }
  end

  defp build_host_warnings(_, nil), do: []

  defp build_host_warnings(pol, %HostCaps{} = c) do
    [
      if(
        c.unified_memory? and is_integer(pol.memory_budget_bytes) and c.host_ram_total_bytes > 0 and
          pol.memory_budget_bytes > c.host_ram_total_bytes,
        do:
          "explicit memory_budget (#{fmt_bytes(pol.memory_budget_bytes)}) exceeds detected host RAM (#{fmt_bytes(c.host_ram_total_bytes)})"
      ),
      if(
        not c.unified_memory? and is_integer(pol.vram_budget_bytes) and c.device_total_bytes > 0 and
          pol.vram_budget_bytes > c.device_total_bytes,
        do:
          "explicit vram_budget (#{fmt_bytes(pol.vram_budget_bytes)}) exceeds detected device VRAM (#{fmt_bytes(c.device_total_bytes)})"
      )
    ]
    |> Enum.reject(&is_nil/1)
  end

  defp fmt_ranges(sorted), do: Explain.format_ranges(sorted)
  defp fmt_b(v), do: Explain.fmt_b(v)

  @doc false
  def fmt_bytes(n), do: ByteSize.format(n)
end
