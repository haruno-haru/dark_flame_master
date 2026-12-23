defmodule DarkFlameMaster.Dynamic.Probe do
  @moduledoc false

  alias DarkFlameMaster.{Graph, SymDim}
  alias DarkFlameMaster.Dynamic.{Exec, Schema, Unify}

  # Probe coordinate parameters for multi-point symbolic shape inference.
  @probe_base_start 18
  @probe_retry_starts [
    18,
    37,
    71,
    137,
    263,
    521,
    1_031,
    2_053,
    4_099,
    8_209,
    16_411,
    32_771,
    65_539,
    131_077,
    262_147,
    524_309,
    1_048_583
  ]
  @probe_base_step 7
  @probe_var_step 9
  @probe_large_start 65_537
  @probe_large_step 11
  @probe_mid_start 257
  @probe_near_offset 3
  @probe_near_step 7

  @doc false
  def build_dynamic_graph_normalized(
        fun,
        template_args,
        schema,
        norm_opts,
        allow_straddle_throw?
      ) do
    {unified_dag, rejected_probes} =
      trace_and_unify_dynamic(fun, template_args, schema, norm_opts, allow_straddle_throw?)

    verify_rejected_probes!(rejected_probes, unified_dag.domain_guards)
    graph = Graph.optimize_and_fuse(unified_dag, norm_opts)
    {graph, schema}
  end

  defp trace_and_unify_dynamic(fun, template_args, schema, norm_opts, allow_straddle_throw?) do
    {points, dags, rejected_probes, rung_prior, used_start, escalated?} =
      trace_probe_dags(fun, template_args, schema, norm_opts, nil, false)

    {all_points, all_dags} = append_prior_pairs(points, dags, rung_prior)

    try do
      {Unify.unify_dags(all_dags, all_points, schema), rejected_probes}
    catch
      :throw, {:dfm_linalg_aspect_straddle, op, m, n} ->
        retry_dynamic_monotone(
          fun,
          template_args,
          schema,
          norm_opts,
          allow_straddle_throw?,
          op,
          m,
          n,
          used_start,
          escalated?,
          nil,
          2,
          Enum.zip(all_points, all_dags),
          rejected_probes
        )
    end
  end

  defp retry_dynamic_monotone(
         _fun,
         _template_args,
         _schema,
         _norm_opts,
         true,
         op,
         m,
         n,
         _min_floor,
         _base_escalated?,
         _prev_start,
         0,
         _prior_probes,
         _prior_rejected
       ) do
    throw({:dfm_linalg_aspect_straddle, op, m, n})
  end

  defp retry_dynamic_monotone(
         _fun,
         _template_args,
         _schema,
         _norm_opts,
         false,
         op,
         m,
         n,
         _min_floor,
         _base_escalated?,
         _prev_start,
         0,
         _prior_probes,
         _prior_rejected
       ) do
    raise ArgumentError,
          "dynamic compilation failed: #{inspect(op)} shape specialization straddled rows == cols " <>
            "across probe shapes (#{inspect(m)} vs #{inspect(n)})"
  end

  defp retry_dynamic_monotone(
         fun,
         template_args,
         schema,
         norm_opts,
         allow_straddle_throw?,
         op,
         m,
         n,
         min_floor,
         base_escalated?,
         prev_start,
         retries_left,
         prior_probes,
         prior_rejected
       ) do
    bound = straddle_dim_bound(m, n)
    base_start = max(max(@probe_base_start, min_floor), bound + 2)

    min_start =
      if is_integer(prev_start), do: max(base_start, prev_start * 2 + 2), else: base_start

    {points, dags, rejected_probes, retry_rung_prior, retry_used_start, retry_escalated?} =
      try do
        trace_probe_dags(fun, template_args, schema, norm_opts, min_start, base_escalated?)
      rescue
        e ->
          if allow_straddle_throw? do
            throw({:dfm_linalg_aspect_straddle, op, m, n})
          else
            reraise e, __STACKTRACE__
          end
      end

    next_floor = max(min_floor, retry_used_start)
    {cur_points, cur_dags} = append_prior_pairs(points, dags, retry_rung_prior)

    try do
      unified_dag = Unify.unify_dags(cur_dags, cur_points, schema)

      unified_dag =
        verify_straddle_prior_probes!(unified_dag, cur_dags, cur_points, prior_probes, schema)

      {unified_dag, prior_rejected ++ rejected_probes}
    rescue
      e ->
        if allow_straddle_throw? do
          throw({:dfm_linalg_aspect_straddle, op, m, n})
        else
          reraise e, __STACKTRACE__
        end
    catch
      :throw, {:dfm_linalg_aspect_straddle, next_op, next_m, next_n} ->
        retry_dynamic_monotone(
          fun,
          template_args,
          schema,
          norm_opts,
          allow_straddle_throw?,
          next_op,
          next_m,
          next_n,
          next_floor,
          retry_escalated?,
          max(min_start, retry_used_start),
          retries_left - 1,
          prior_probes ++ Enum.zip(cur_points, cur_dags),
          prior_rejected ++ rejected_probes
        )
    end
  end

  defp append_prior_pairs(points, dags, []), do: {points, dags}

  defp append_prior_pairs(points, dags, prior_pairs) do
    existing = MapSet.new(points)

    extra =
      Enum.reject(prior_pairs, fn {pt, _dag} ->
        MapSet.member?(existing, pt)
      end)

    if extra == [] do
      {points, dags}
    else
      {points ++ Enum.map(extra, &elem(&1, 0)), dags ++ Enum.map(extra, &elem(&1, 1))}
    end
  end

  # After resolving a linalg aspect straddle, re-verify all pre-straddle probes except those
  # explicitly excluded by the newly inferred linalg shape-specialization guards. Never discard
  # succeeded probes via unrelated guards inferred only from higher rungs.
  defp verify_straddle_prior_probes!(unified_dag, dags, points, prior_probes, schema) do
    aspect_guards =
      Enum.filter(unified_dag.domain_guards, &Exec.shape_specialization_guard?/1)

    existing = MapSet.new(points)

    matching_prior =
      Enum.filter(prior_probes, fn {pt, _dag} ->
        not MapSet.member?(existing, pt) and not domain_guards_reject_point?(aspect_guards, pt)
      end)

    if matching_prior != [] do
      matching_points = Enum.map(matching_prior, &elem(&1, 0))
      matching_dags = Enum.map(matching_prior, &elem(&1, 1))
      Unify.unify_dags(dags ++ matching_dags, points ++ matching_points, schema)
    else
      unified_dag
    end
  end

  defp straddle_dim_bound(m, n) do
    max(dim_const_bound(m), dim_const_bound(n))
  end

  defp dim_const_bound(c) when is_integer(c), do: abs(c)

  defp dim_const_bound(%SymDim{terms: terms}) do
    Enum.reduce(terms, 0, fn
      {c, []}, acc -> max(acc, abs(c))
      _, acc -> acc
    end)
  end

  defp dim_const_bound(_), do: 0

  ## Probe Point Generation & Tracing

  defp trace_probe_dags(fun, template_args, schema, opts, monotone_start, base_escalated?) do
    sym_names = schema.sym_names
    k = length(sym_names)
    forbidden = schema.static_dims
    monotone? = is_integer(monotone_start)
    min_start = monotone_start || @probe_base_start

    {base_and_var_points, base_and_var_dags, used, rejected_small, rung_prior, used_start} =
      trace_base_and_var_points(
        fun,
        template_args,
        sym_names,
        k,
        forbidden,
        opts,
        min_start,
        monotone?
      )

    escalated? = base_escalated? or used_start > min_start

    max_probe_val =
      base_and_var_points
      |> Enum.flat_map(&Tuple.to_list/1)
      |> Enum.max(fn -> @probe_base_start end)

    {p_check, dag_check, rejected_check} =
      trace_check_point(
        fun,
        template_args,
        sym_names,
        k,
        max_probe_val,
        escalated?,
        used,
        opts,
        monotone?
      )

    {base_and_var_points ++ [p_check], base_and_var_dags ++ [dag_check],
     rejected_small ++ rejected_check, rung_prior, used_start, escalated?}
  end

  defp trace_base_and_var_points(
         fun,
         template_args,
         sym_names,
         k,
         forbidden,
         opts,
         min_start,
         monotone?
       ) do
    starts = [min_start | Enum.filter(@probe_retry_starts, &(&1 > min_start))]

    do_trace_base_and_var_points(
      starts,
      fun,
      template_args,
      sym_names,
      k,
      forbidden,
      opts,
      monotone?,
      [],
      []
    )
  end

  defp do_trace_base_and_var_points(
         [start | rest],
         fun,
         template_args,
         sym_names,
         k,
         forbidden,
         opts,
         monotone?,
         rejected_rev,
         prior_rev
       ) do
    {p_base, p_vars, used} =
      if monotone? do
        build_base_and_var_points_monotone(k, forbidden, start)
      else
        build_base_and_var_points(k, forbidden, start)
      end

    pts = [p_base | p_vars]

    case trace_points_until_arg_error(pts, fun, template_args, sym_names, opts, []) do
      {:ok, dags} ->
        {pts, dags, used, Enum.reverse(rejected_rev), Enum.reverse(prior_rev), start}

      {:error, failed_pt, err, st, succeeded_pairs} ->
        next_rejected = [{failed_pt, err, st} | rejected_rev]
        next_prior = Enum.reverse(succeeded_pairs, prior_rev)

        case rest do
          [] ->
            {_first_pt, first_err, first_st} = List.last(next_rejected)
            reraise first_err, first_st

          _ ->
            do_trace_base_and_var_points(
              rest,
              fun,
              template_args,
              sym_names,
              k,
              forbidden,
              opts,
              monotone?,
              next_rejected,
              next_prior
            )
        end
    end
  end

  defp trace_points_until_arg_error([], _fun, _template_args, _sym_names, _opts, pairs_rev) do
    dags = pairs_rev |> Enum.reverse() |> Enum.map(&elem(&1, 1))
    {:ok, dags}
  end

  defp trace_points_until_arg_error(
         [pt | rest],
         fun,
         template_args,
         sym_names,
         opts,
         pairs_rev
       ) do
    try do
      dag = trace_one_point(fun, template_args, sym_names, pt, opts)

      trace_points_until_arg_error(rest, fun, template_args, sym_names, opts, [
        {pt, dag} | pairs_rev
      ])
    rescue
      e in ArgumentError ->
        {:error, pt, e, __STACKTRACE__, Enum.reverse(pairs_rev)}
    end
  end

  defp build_base_and_var_points_monotone(k, forbidden, start) do
    # Strictly monotone coordinates above `start` so d_0 < d_1 < ... < d_{k-1} across all probes
    # and all probes stay strictly above the straddle bound `start`.
    {base_vals_rev, used, _prev} =
      Enum.reduce(0..(k - 1)//1, {[], forbidden, nil}, fn i, {vals, used_set, prev} ->
        parity = rem(i, 2)
        target = if prev == nil, do: start, else: prev + 14
        v = next_candidate(target, parity, used_set)
        {[v | vals], MapSet.put(used_set, v), v}
      end)

    base_list = Enum.reverse(base_vals_rev)
    p_base = List.to_tuple(base_list)

    {var_points_rev, used} =
      Enum.reduce(0..(k - 1)//1, {[], used}, fn i, {pts, used_set} ->
        base_i = Enum.at(base_list, i)
        opp_parity = 1 - rem(base_i, 2)
        v = next_candidate(base_i + 7, opp_parity, used_set)
        pt = List.to_tuple(List.replace_at(base_list, i, v))
        {[pt | pts], MapSet.put(used_set, v)}
      end)

    {p_base, Enum.reverse(var_points_rev), used}
  end

  defp build_base_and_var_points(k, forbidden, start) do
    # Pairwise-distinct, mixed-parity Vandermonde probe coordinates avoiding all static dims.
    {base_vals_rev, used} =
      Enum.reduce(0..(k - 1)//1, {[], forbidden}, fn i, {vals, used_set} ->
        parity = rem(i, 2)
        v = next_candidate(start + i * @probe_base_step, parity, used_set)
        {[v | vals], MapSet.put(used_set, v)}
      end)

    base_list = Enum.reverse(base_vals_rev)
    p_base = List.to_tuple(base_list)

    {var_points_rev, used} =
      Enum.reduce(0..(k - 1)//1, {[], used}, fn i, {pts, used_set} ->
        base_i = Enum.at(base_list, i)
        opp_parity = 1 - rem(base_i, 2)
        v = next_candidate(base_i + @probe_var_step, opp_parity, used_set)
        pt = List.to_tuple(List.replace_at(base_list, i, v))
        {[pt | pts], MapSet.put(used_set, v)}
      end)

    {p_base, Enum.reverse(var_points_rev), used}
  end

  defp trace_check_point(
         fun,
         template_args,
         sym_names,
         k,
         max_probe_val,
         escalated?,
         used,
         opts,
         monotone?
       ) do
    large_start = max(@probe_large_start, max_probe_val * 2 + 1)
    step = if monotone?, do: 14, else: @probe_large_step
    p_large = build_distinct_point(k, large_start, step, used, monotone?)

    try do
      dag = trace_one_point(fun, template_args, sym_names, p_large, opts)
      {p_large, dag, []}
    rescue
      e in ArgumentError ->
        orig_st = __STACKTRACE__

        # Escalated rungs (@probe_retry_starts) only support unbounded dynamic domains where
        # p_large succeeds; bounded escalated domains fall back cleanly to static compilation.
        if escalated? do
          reraise e, orig_st
        else
          retry_smaller_check_probes(
            fun,
            template_args,
            sym_names,
            k,
            max_probe_val,
            used,
            opts,
            monotone?,
            p_large,
            e,
            orig_st
          )
        end
    end
  end

  defp retry_smaller_check_probes(
         fun,
         template_args,
         sym_names,
         k,
         max_probe_val,
         used,
         opts,
         monotone?,
         p_large,
         orig_err,
         orig_st
       ) do
    mid_start = max(@probe_mid_start, max_probe_val + 1)
    near_start = max_probe_val + @probe_near_offset
    mid_step = if monotone?, do: 14, else: @probe_large_step
    near_step = if monotone?, do: 14, else: @probe_near_step

    candidates =
      if mid_start < elem(p_large, 0) do
        [
          build_distinct_point(k, mid_start, mid_step, used, monotone?),
          build_distinct_point(k, near_start, near_step, used, monotone?)
        ]
      else
        [build_distinct_point(k, near_start, near_step, used, monotone?)]
      end

    Enum.reduce_while(candidates, {[{p_large, orig_err, orig_st}], nil}, fn pt, {rejected, _} ->
      try do
        dag = trace_one_point(fun, template_args, sym_names, pt, opts)
        {:halt, {:ok, pt, dag, Enum.reverse(rejected)}}
      rescue
        e in ArgumentError ->
          {:cont, {[{pt, e, __STACKTRACE__} | rejected], nil}}
      end
    end)
    |> case do
      {:ok, pt, dag, rejected} -> {pt, dag, rejected}
      _ -> reraise orig_err, orig_st
    end
  end

  # Only accept a smaller fallback check probe if the symbolic DAG's proven domain guards
  # actually reject every larger probe that failed; otherwise reraise the original error so
  # unmodeled host-Elixir size checks are never silently skipped.
  defp verify_rejected_probes!([], _domain_guards), do: :ok

  defp verify_rejected_probes!(rejected_probes, domain_guards) do
    Enum.each(rejected_probes, fn {pt, orig_err, orig_st} ->
      unless domain_guards_reject_point?(domain_guards, pt) do
        reraise orig_err, orig_st
      end
    end)
  end

  defp domain_guards_reject_point?(guards, dims_tuple) do
    Enum.any?(guards, fn guard -> not Exec.domain_guard_satisfied?(guard, dims_tuple) end)
  end

  defp build_distinct_point(k, start, step, used, false) do
    {vals_rev, _} =
      Enum.reduce(0..(k - 1)//1, {[], used}, fn i, {acc, used_set} ->
        parity = rem(i + 1, 2)
        v = next_candidate(start + i * step, parity, used_set)
        {[v | acc], MapSet.put(used_set, v)}
      end)

    vals_rev |> Enum.reverse() |> List.to_tuple()
  end

  defp build_distinct_point(k, start, step, used, true) do
    {vals_rev, _, _} =
      Enum.reduce(0..(k - 1)//1, {[], used, nil}, fn i, {acc, used_set, prev} ->
        parity = rem(i + 1, 2)
        target = if prev == nil, do: start, else: prev + step
        v = next_candidate(target, parity, used_set)
        {[v | acc], MapSet.put(used_set, v), v}
      end)

    vals_rev |> Enum.reverse() |> List.to_tuple()
  end

  defp next_candidate(n, parity, used) do
    cand = if rem(n, 2) == parity, do: n, else: n + 1

    if MapSet.member?(used, cand) do
      next_candidate(cand + 2, parity, used)
    else
      cand
    end
  end

  defp trace_one_point(fun, template_args, sym_names, pt, opts) do
    bindings =
      sym_names
      |> Enum.with_index()
      |> Map.new(fn {name, idx} -> {name, elem(pt, idx)} end)

    args = Schema.instantiate_template_args(template_args, bindings)
    expr = Nx.Defn.debug_expr_apply(fun, args)

    Graph.lower_dag(expr, opts)
  end
end
