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
  @escalated_var_primes {11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71}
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
    {unified_dag, rejected_probes, p_base, effective_opts} =
      trace_and_unify_dynamic(fun, template_args, schema, norm_opts, allow_straddle_throw?)

    unified_dag =
      verify_rejected_probes!(
        rejected_probes,
        unified_dag,
        p_base,
        fun,
        template_args,
        schema,
        effective_opts,
        allow_straddle_throw?
      )

    graph = Graph.optimize_and_fuse(unified_dag, effective_opts)
    {graph, schema}
  end

  defp trace_and_unify_dynamic(fun, template_args, schema, norm_opts, allow_straddle_throw?) do
    {points, dags, rejected_probes, rung_prior, used_start, escalated?} =
      trace_probe_dags(
        fun,
        template_args,
        schema,
        norm_opts,
        nil,
        false,
        allow_straddle_throw?
      )

    {all_points, all_dags} = append_prior_pairs(points, dags, rung_prior)

    try do
      {Unify.unify_dags(all_dags, all_points, schema), rejected_probes, hd(points), norm_opts}
    rescue
      e in ArgumentError ->
        orig_st = __STACKTRACE__

        cond do
          Keyword.get(norm_opts, :device) == :gpu and
            Keyword.get(norm_opts, :top_k_max_k, 64) > 16 and
              has_top_k_gt16?(all_dags) ->
            try do
              trace_and_unify_dynamic(
                fun,
                template_args,
                schema,
                Keyword.put(norm_opts, :top_k_max_k, 16),
                allow_straddle_throw?
              )
            rescue
              _retry_err in ArgumentError ->
                if allow_straddle_throw? and (escalated? or rung_prior != []) do
                  throw({:dfm_dynamic_fallback_static, e})
                else
                  reraise e, orig_st
                end
            end

          allow_straddle_throw? and (escalated? or rung_prior != []) ->
            throw({:dfm_dynamic_fallback_static, e})

          true ->
            reraise e, orig_st
        end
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
        trace_probe_dags(
          fun,
          template_args,
          schema,
          norm_opts,
          min_start,
          base_escalated?,
          allow_straddle_throw?
        )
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

      {unified_dag, prior_rejected ++ rejected_probes, hd(points), norm_opts}
    rescue
      e in ArgumentError ->
        orig_st = __STACKTRACE__

        cond do
          Keyword.get(norm_opts, :device) == :gpu and
            Keyword.get(norm_opts, :top_k_max_k, 64) > 16 and
              has_top_k_gt16?(cur_dags ++ Enum.map(prior_probes, &elem(&1, 1))) ->
            try do
              trace_and_unify_dynamic(
                fun,
                template_args,
                schema,
                Keyword.put(norm_opts, :top_k_max_k, 16),
                allow_straddle_throw?
              )
            rescue
              _retry_err in ArgumentError ->
                if allow_straddle_throw? do
                  throw({:dfm_linalg_aspect_straddle, op, m, n})
                else
                  reraise e, orig_st
                end
            end

          allow_straddle_throw? ->
            throw({:dfm_linalg_aspect_straddle, op, m, n})

          true ->
            reraise e, orig_st
        end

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
      Enum.filter(unified_dag.domain_guards, &Exec.linalg_aspect_guard?/1)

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

  defp trace_probe_dags(
         fun,
         template_args,
         schema,
         opts,
         monotone_start,
         base_escalated?,
         allow_fallback?
       ) do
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
        monotone?,
        base_escalated?
      )

    escalated? = base_escalated? or used_start > min_start

    max_probe_val =
      base_and_var_points
      |> Enum.flat_map(&Tuple.to_list/1)
      |> Enum.max(fn -> @probe_base_start end)

    [p_base | p_vars] = base_and_var_points

    axis_deltas =
      for i <- 0..(k - 1)//1 do
        b_i = elem(p_base, i)
        v_i = elem(Enum.at(p_vars, i), i)
        {b_i, v_i, abs(v_i - b_i)}
      end

    {p_check, dag_check, rejected_check} =
      trace_check_point(
        fun,
        template_args,
        sym_names,
        k,
        max_probe_val,
        escalated?,
        allow_fallback?,
        axis_deltas,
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
         monotone?,
         base_escalated?
       ) do
    starts = [min_start | Enum.filter(@probe_retry_starts, &(&1 > min_start))]

    do_trace_base_and_var_points(
      starts,
      min_start,
      base_escalated?,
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
         min_start,
         base_escalated?,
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
    rung_escalated? = base_escalated? or start > min_start

    {p_base, p_vars, used} =
      if monotone? do
        build_base_and_var_points_monotone(k, forbidden, start, rung_escalated?)
      else
        build_base_and_var_points(k, forbidden, start, rung_escalated?)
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
              min_start,
              base_escalated?,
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

  defp build_base_and_var_points_monotone(k, forbidden, start, false) do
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
        v = next_var_candidate(base_i + 7, opp_parity, used_set, base_i, false, [])
        pt = List.to_tuple(List.replace_at(base_list, i, v))
        {[pt | pts], MapSet.put(used_set, v)}
      end)

    {p_base, Enum.reverse(var_points_rev), used}
  end

  defp build_base_and_var_points_monotone(k, forbidden, start, true) do
    # Strictly monotone escalated coordinates with pairwise-coprime odd per-axis steps so
    # d_0 < d_1 < ... < d_{k-1} holds across every base and varied probe.
    {base_vals_rev, var_vals_rev, used, _, _, _} =
      Enum.reduce(0..(k - 1)//1, {[], [], forbidden, nil, nil, []}, fn i,
                                                                       {bases, vars, used_set,
                                                                        prev_base, prev_var,
                                                                        used_deltas} ->
        parity = rem(i, 2)

        target =
          if prev_base == nil do
            start
          else
            max(prev_base + 14, prev_var + 2)
          end

        base_i = next_candidate(target, parity, used_set)
        used1 = MapSet.put(used_set, base_i)
        opp_parity = 1 - rem(base_i, 2)
        step_i = escalated_var_step(i)
        var_i = next_var_candidate(base_i + step_i, opp_parity, used1, base_i, true, used_deltas)
        used2 = MapSet.put(used1, var_i)

        {[base_i | bases], [var_i | vars], used2, base_i, var_i,
         [abs(var_i - base_i) | used_deltas]}
      end)

    base_list = Enum.reverse(base_vals_rev)
    var_list = Enum.reverse(var_vals_rev)
    p_base = List.to_tuple(base_list)

    var_points =
      for {var_i, i} <- Enum.with_index(var_list) do
        List.to_tuple(List.replace_at(base_list, i, var_i))
      end

    {p_base, var_points, used}
  end

  defp build_base_and_var_points(k, forbidden, start, escalated?) do
    # Pairwise-distinct, mixed-parity Vandermonde probe coordinates avoiding all static dims.
    {base_vals_rev, used} =
      Enum.reduce(0..(k - 1)//1, {[], forbidden}, fn i, {vals, used_set} ->
        parity = rem(i, 2)
        v = next_candidate(start + i * @probe_base_step, parity, used_set)
        {[v | vals], MapSet.put(used_set, v)}
      end)

    base_list = Enum.reverse(base_vals_rev)
    p_base = List.to_tuple(base_list)

    {var_points_rev, used, _used_deltas} =
      Enum.reduce(0..(k - 1)//1, {[], used, []}, fn i, {pts, used_set, used_deltas} ->
        base_i = Enum.at(base_list, i)
        opp_parity = 1 - rem(base_i, 2)
        var_step = if escalated?, do: escalated_var_step(i), else: @probe_var_step

        v =
          next_var_candidate(
            base_i + var_step,
            opp_parity,
            used_set,
            base_i,
            escalated?,
            used_deltas
          )

        pt = List.to_tuple(List.replace_at(base_list, i, v))
        {[pt | pts], MapSet.put(used_set, v), [abs(v - base_i) | used_deltas]}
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
         allow_fallback?,
         axis_deltas,
         used,
         opts,
         monotone?
       ) do
    large_start =
      if escalated? and max_probe_val >= @probe_large_start do
        max_probe_val * 2 + 1
      else
        max(@probe_large_start, max_probe_val + 1)
      end

    step = if monotone?, do: 14, else: @probe_large_step

    p_large =
      if escalated? do
        build_distinct_point(k, large_start, step, used, monotone?, axis_deltas)
      else
        build_distinct_point_plain(k, large_start, step, used, monotone?)
      end

    try do
      dag = trace_one_point(fun, template_args, sym_names, p_large, opts)
      {p_large, dag, []}
    rescue
      e in ArgumentError ->
        orig_st = __STACKTRACE__

        # Escalated rungs (@probe_retry_starts) only support unbounded dynamic domains where
        # p_large succeeds; bounded escalated domains fall back cleanly to static compilation
        # in Dynamic.JIT (allow_fallback?: true) or reraise in Dynamic.build_graph/compile.
        if escalated? do
          if allow_fallback? do
            throw({:dfm_dynamic_fallback_static, e})
          else
            reraise e, orig_st
          end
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
          build_distinct_point_plain(k, mid_start, mid_step, used, monotone?),
          build_distinct_point_plain(k, near_start, near_step, used, monotone?)
        ]
      else
        [build_distinct_point_plain(k, near_start, near_step, used, monotone?)]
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

  # Only accept rejected probes if proven domain guards reject every failed probe AND, for
  # lower-rung rejections, the tightest lower-bound boundary allowed by the proven domain
  # guards traces to an equivalent DAG (preventing weaker guards from masking stronger
  # unmodeled host-Elixir checks or host value changes such as `div(32, n)`).
  defp verify_rejected_probes!(
         [],
         unified_dag,
         _p_base,
         _fun,
         _template_args,
         _schema,
         _opts,
         _fb
       ),
       do: unified_dag

  defp verify_rejected_probes!(
         rejected_probes,
         unified_dag,
         p_base,
         fun,
         template_args,
         schema,
         opts,
         allow_fallback?
       ) do
    all_guards = collect_all_domain_guards(unified_dag)
    {non_affine_axes, coupled_affine_axes, unknown_non_affine?} = classify_guard_axes(all_guards)
    k = tuple_size(p_base)

    extra_guards =
      Enum.flat_map(rejected_probes, fn {pt, orig_err, orig_st} ->
        unless domain_guards_reject_point?(all_guards, pt) do
          if allow_fallback? do
            throw({:dfm_dynamic_fallback_static, orig_err})
          else
            reraise orig_err, orig_st
          end
        end

        lower_axes = for i <- 0..(k - 1)//1, elem(pt, i) < elem(p_base, i), do: i

        if lower_axes != [] do
          verify_lower_boundary_probes!(
            pt,
            p_base,
            lower_axes,
            unified_dag,
            all_guards,
            non_affine_axes,
            coupled_affine_axes,
            unknown_non_affine?,
            fun,
            template_args,
            schema,
            opts,
            allow_fallback?,
            orig_err,
            orig_st
          )
        else
          []
        end
      end)

    if extra_guards == [] do
      unified_dag
    else
      %{unified_dag | domain_guards: Enum.uniq(unified_dag.domain_guards ++ extra_guards)}
    end
  end

  defp collect_all_domain_guards(dag) do
    sub_guards =
      dag.nodes
      |> Map.values()
      |> Enum.flat_map(fn
        %{op: :cond, output_index: 0, clauses: clauses, else_sub: else_sub} ->
          Enum.flat_map(clauses, fn c ->
            Map.get(c.pred_sub, :domain_guards, []) ++
              Map.get(c.branch_sub, :domain_guards, [])
          end) ++ Map.get(else_sub, :domain_guards, [])

        %{op: :while, output_index: 0, cond_sub: cond_sub, body_sub: body_sub} ->
          Map.get(cond_sub, :domain_guards, []) ++ Map.get(body_sub, :domain_guards, [])

        _ ->
          []
      end)

    Enum.uniq(dag.domain_guards ++ sub_guards)
  end

  defp verify_lower_boundary_probes!(
         rej_pt,
         p_base,
         lower_axes,
         unified_dag,
         guards,
         non_affine_axes,
         coupled_affine_axes,
         unknown_non_affine?,
         fun,
         template_args,
         schema,
         opts,
         allow_fallback?,
         orig_err,
         orig_st
       ) do
    boundary_opts =
      if Keyword.get(opts, :device) == :gpu do
        eff_max = min(Keyword.get(opts, :top_k_max_k, 64), max_top_k_k(unified_dag))
        Keyword.put(opts, :top_k_max_k, eff_max)
      else
        opts
      end

    # Axes participating in any non-affine guard are never bisected below p_base because
    # non-monotone guards can admit disconnected islands separated by rejected gaps.
    clamped_non_affine =
      if unknown_non_affine? do
        MapSet.new(lower_axes)
      else
        for i <- lower_axes, MapSet.member?(non_affine_axes, i), into: MapSet.new(), do: i
      end

    bisectable_axes = Enum.reject(lower_axes, &MapSet.member?(clamped_non_affine, &1))
    min_lo_by_axis = Map.new(bisectable_axes, fn i -> {i, 1} end)

    single_entries =
      for i <- bisectable_axes do
        lo = min_allowed_axis_val(1, elem(p_base, i), p_base, i, guards)
        {i, lo}
      end

    single_pts =
      for {i, lo} <- single_entries, lo < elem(p_base, i) do
        put_elem(p_base, i, lo)
      end

    multi_pts =
      if length(bisectable_axes) > 1 do
        fwd_pt = minimize_axes_sequentially(p_base, bisectable_axes, guards, min_lo_by_axis)

        rev_pt =
          minimize_axes_sequentially(
            p_base,
            Enum.reverse(bisectable_axes),
            guards,
            min_lo_by_axis
          )

        ray_pt =
          case joint_min_or_ray_boundary(rej_pt, p_base, bisectable_axes, guards, min_lo_by_axis) do
            nil -> []
            pt -> [pt]
          end

        Enum.filter([fwd_pt, rev_pt | ray_pt], fn pt ->
          pt != p_base and not domain_guards_reject_point?(guards, pt)
        end)
      else
        []
      end

    initial_pts = Enum.uniq(single_pts ++ multi_pts)

    min_verified_by_axis =
      Map.new(lower_axes, fn i ->
        min_v =
          Enum.reduce([p_base | initial_pts], elem(p_base, i), fn pt, acc ->
            min(acc, elem(pt, i))
          end)

        {i, min_v}
      end)

    k = tuple_size(p_base)

    min_corner =
      List.to_tuple(
        for i <- 0..(k - 1)//1 do
          Map.get(min_verified_by_axis, i, elem(p_base, i))
        end
      )

    # If the coordinate-wise minimum corner satisfies all guards (e.g. m >= 32, m <= n at
    # {32, 32}), trace and verify it; otherwise coupled affine guards exclude the corner so
    # clamp every coupled axis directly to p_base.
    {extra_corner_pts, final_floor_by_axis} =
      if not domain_guards_reject_point?(guards, min_corner) do
        corner_list = if min_corner != p_base, do: [min_corner], else: []
        {corner_list, min_verified_by_axis}
      else
        clamped_by_axis =
          Map.new(lower_axes, fn i ->
            if MapSet.member?(clamped_non_affine, i) or MapSet.member?(coupled_affine_axes, i) do
              {i, elem(p_base, i)}
            else
              {i, Map.fetch!(min_verified_by_axis, i)}
            end
          end)

        clamped_corner =
          List.to_tuple(
            for i <- 0..(k - 1)//1 do
              Map.get(clamped_by_axis, i, elem(p_base, i))
            end
          )

        if not domain_guards_reject_point?(guards, clamped_corner) do
          corner_list = if clamped_corner != p_base, do: [clamped_corner], else: []
          {corner_list, clamped_by_axis}
        else
          {[], Map.new(lower_axes, fn i -> {i, elem(p_base, i)} end)}
        end
      end

    verified_pts = Enum.uniq(initial_pts ++ extra_corner_pts)

    Enum.each(verified_pts, fn boundary_pt ->
      try do
        dag = trace_one_point(fun, template_args, schema.sym_names, boundary_pt, boundary_opts)
        expected_shapes = Enum.map(unified_dag.outputs, &SymDim.eval_shape(&1.shape, boundary_pt))
        actual_shapes = Enum.map(dag.outputs, & &1.shape)

        cond do
          actual_shapes != expected_shapes ->
            err =
              ArgumentError.exception(
                "dynamic compilation failed: lower boundary probe #{inspect(boundary_pt)} traced " <>
                  "output shapes #{inspect(actual_shapes)} instead of #{inspect(expected_shapes)}"
              )

            if allow_fallback? do
              throw({:dfm_dynamic_fallback_static, err})
            else
              raise err
            end

          canonical_dag_fingerprint(unified_dag, boundary_pt) !==
              canonical_dag_fingerprint(dag, nil) ->
            err =
              ArgumentError.exception(
                "dynamic compilation failed: lower boundary probe #{inspect(boundary_pt)} traced " <>
                  "a different graph or constant value than the unified symbolic DAG"
              )

            if allow_fallback? do
              throw({:dfm_dynamic_fallback_static, err})
            else
              raise err
            end

          true ->
            :ok
        end
      rescue
        ArgumentError ->
          if allow_fallback? do
            throw({:dfm_dynamic_fallback_static, orig_err})
          else
            reraise orig_err, orig_st
          end
      end
    end)

    Enum.flat_map(lower_axes, fn i ->
      bound =
        cond do
          MapSet.member?(clamped_non_affine, i) -> elem(p_base, i)
          MapSet.member?(coupled_affine_axes, i) -> Map.fetch!(final_floor_by_axis, i)
          length(lower_axes) > 1 -> Map.fetch!(final_floor_by_axis, i)
          true -> nil
        end

      if is_integer(bound) and bound > 1 do
        [
          {:shape_spec_stride,
           {:gte, SymDim.sym(i), bound, "dynamic specialization requires axis #{i} >= #{bound}"}}
        ]
      else
        []
      end
    end)
  end

  defp canonical_dag_fingerprint(dag, pt) do
    embedded_hashes =
      Map.new(dag.inputs, fn
        %{kind: :embedded, node_id: nid, binary: bin} -> {nid, :crypto.hash(:sha256, bin)}
        %{node_id: nid} -> {nid, nil}
      end)

    output_id_set = MapSet.new(dag.outputs, & &1.node_id)
    ctx = %{loop_state_slots: %{}, while_depth: 0, output_id_set: output_id_set}

    {out_hashes_rev, _memo} =
      Enum.reduce(dag.outputs, {[], %{}}, fn out, {acc, memo} ->
        {h, memo} = canonical_node_hash(out.node_id, dag.nodes, embedded_hashes, pt, ctx, memo)
        {[h | acc], memo}
      end)

    {strip_template_shapes(dag.output_template), Enum.reverse(out_hashes_rev)}
  end

  defp canonical_node_hash(nid, nodes, embedded_hashes, pt, ctx, memo) do
    case Map.fetch(memo, nid) do
      {:ok, h} ->
        {h, memo}

      :error ->
        node = Map.fetch!(nodes, nid)
        shape = eval_shape_opt(node.shape, pt)

        case trivial_noop_input(node, shape, nodes, pt) do
          {:noop, in_id} ->
            {h, memo} = canonical_node_hash(in_id, nodes, embedded_hashes, pt, ctx, memo)
            {h, Map.put(memo, nid, h)}

          :keep ->
            {child_hashes_rev, memo} =
              if node.op in [:cond, :while] do
                {[], memo}
              else
                Enum.reduce(node.args, {[], memo}, fn cid, {acc, m} ->
                  {ch, m} = canonical_node_hash(cid, nodes, embedded_hashes, pt, ctx, m)
                  {[ch | acc], m}
                end)
              end

            {attrs_sig, memo} =
              canonical_node_attrs(node, shape, nodes, embedded_hashes, pt, ctx, memo)

            norm_op = if node.op == :sym_constant, do: :constant, else: node.op

            norm_type =
              if norm_op == :constant and not MapSet.member?(ctx.output_id_set, nid) and
                   match?({k, _} when k in [:s, :u], node.type) do
                :int_const
              else
                node.type
              end

            payload = {norm_op, norm_type, shape, attrs_sig, Enum.reverse(child_hashes_rev)}
            h = :crypto.hash(:sha256, :erlang.term_to_binary(payload))
            {h, Map.put(memo, nid, h)}
        end
    end
  end

  defp trivial_noop_input(%{op: :slice, args: [in_id]} = node, shape, nodes, pt) do
    in_shape = eval_shape_opt(Map.fetch!(nodes, in_id).shape, pt)
    lengths = Enum.map(node.lengths, &eval_dim_opt(&1, pt))
    strides = Enum.map(node.strides, &eval_dim_opt(&1, pt))

    starts =
      node.starts
      |> Enum.with_index()
      |> Enum.map(fn {spec, ax} ->
        eval_slice_start(spec, elem(in_shape, ax), Enum.at(lengths, ax), pt)
      end)

    if Enum.all?(starts, &(&1 == {:static, 0})) and Enum.all?(strides, &(&1 == 1)) and
         lengths == Tuple.to_list(in_shape) and shape == in_shape do
      {:noop, in_id}
    else
      :keep
    end
  end

  defp trivial_noop_input(%{op: :pad, args: [in_id, _pad_val]} = node, shape, nodes, pt) do
    in_shape = eval_shape_opt(Map.fetch!(nodes, in_id).shape, pt)

    pad_cfg =
      Enum.map(node.padding_config, fn {lo, hi, inner} ->
        {eval_dim_opt(lo, pt), eval_dim_opt(hi, pt), eval_dim_opt(inner, pt)}
      end)

    if Enum.all?(pad_cfg, &(&1 == {0, 0, 0})) and shape == in_shape do
      {:noop, in_id}
    else
      :keep
    end
  end

  defp trivial_noop_input(%{op: :broadcast, args: [in_id]} = node, shape, nodes, pt) do
    in_shape = eval_shape_opt(Map.fetch!(nodes, in_id).shape, pt)

    if shape == in_shape and node.axes == Enum.to_list(0..(tuple_size(shape) - 1)//1) do
      {:noop, in_id}
    else
      :keep
    end
  end

  defp trivial_noop_input(%{op: :reshape, args: [in_id]}, shape, nodes, pt) do
    in_shape = eval_shape_opt(Map.fetch!(nodes, in_id).shape, pt)
    if shape == in_shape, do: {:noop, in_id}, else: :keep
  end

  defp trivial_noop_input(%{op: :add, args: [a, b], type: {tk, _}}, shape, nodes, pt)
       when tk in [:s, :u] do
    cond do
      const_scalar_int_eq?(a, 0, nodes, pt) and
          eval_shape_opt(Map.fetch!(nodes, b).shape, pt) == shape ->
        {:noop, b}

      const_scalar_int_eq?(b, 0, nodes, pt) and
          eval_shape_opt(Map.fetch!(nodes, a).shape, pt) == shape ->
        {:noop, a}

      true ->
        :keep
    end
  end

  defp trivial_noop_input(%{op: :subtract, args: [a, b], type: {tk, _}}, shape, nodes, pt)
       when tk in [:s, :u] do
    if const_scalar_int_eq?(b, 0, nodes, pt) and
         eval_shape_opt(Map.fetch!(nodes, a).shape, pt) == shape do
      {:noop, a}
    else
      :keep
    end
  end

  defp trivial_noop_input(%{op: :multiply, args: [a, b], type: {tk, _}}, shape, nodes, pt)
       when tk in [:s, :u] do
    cond do
      const_scalar_int_eq?(a, 1, nodes, pt) and
          eval_shape_opt(Map.fetch!(nodes, b).shape, pt) == shape ->
        {:noop, b}

      const_scalar_int_eq?(b, 1, nodes, pt) and
          eval_shape_opt(Map.fetch!(nodes, a).shape, pt) == shape ->
        {:noop, a}

      true ->
        :keep
    end
  end

  defp trivial_noop_input(_node, _shape, _nodes, _pt), do: :keep

  defp const_scalar_int_eq?(nid, target, nodes, pt) do
    case Map.fetch!(nodes, nid) do
      %{op: :constant, shape: {}, value: v} when is_integer(v) ->
        v == target

      %{op: :sym_constant, shape: {}, const_spec: {:poly, expr}} when not is_nil(pt) ->
        SymDim.eval(expr, pt) == target

      _ ->
        false
    end
  end

  defp canonical_node_attrs(%{op: :constant} = node, _shape, _nodes, _emb, _pt, _ctx, memo) do
    {canonical_const_value(node.value, node.type), memo}
  end

  defp canonical_node_attrs(%{op: :sym_constant} = node, _shape, _nodes, _emb, pt, _ctx, memo) do
    val =
      case node.const_spec do
        {:poly, expr} ->
          v = SymDim.eval(expr, pt)
          if match?({k, _} when k in [:f, :bf], node.type), do: v * 1.0, else: v

        {:inv, num, den_sym} ->
          den = SymDim.eval(den_sym, pt)
          if den == 0, do: :div_by_zero, else: num / den
      end

    {canonical_const_value(val, node.type), memo}
  end

  defp canonical_node_attrs(%{op: :parameter} = node, _shape, _nodes, _emb, _pt, _ctx, memo) do
    {node.param_idx, memo}
  end

  defp canonical_node_attrs(%{op: :embedded_tensor} = node, _shape, _nodes, emb, _pt, _ctx, memo) do
    {Map.get(emb, node.id), memo}
  end

  defp canonical_node_attrs(%{op: :loop_state} = node, _shape, _nodes, _emb, _pt, ctx, memo) do
    {Map.get(ctx.loop_state_slots, node.id, :unknown), memo}
  end

  defp canonical_node_attrs(
         %{op: :slice, args: [in_id | _]} = node,
         _shape,
         nodes,
         emb,
         pt,
         ctx,
         memo
       ) do
    in_shape = eval_shape_opt(Map.fetch!(nodes, in_id).shape, pt)
    lengths = Enum.map(node.lengths, &eval_dim_opt(&1, pt))
    strides = Enum.map(node.strides, &eval_dim_opt(&1, pt))

    {starts_rev, memo} =
      node.starts
      |> Enum.with_index()
      |> Enum.reduce({[], memo}, fn {spec, ax}, {acc, m} ->
        case spec do
          {:dynamic, sid} ->
            {sh, m} = canonical_node_hash(sid, nodes, emb, pt, ctx, m)
            {[{:dynamic, sh} | acc], m}

          _ ->
            {[eval_slice_start(spec, elem(in_shape, ax), Enum.at(lengths, ax), pt) | acc], m}
        end
      end)

    {{Enum.reverse(starts_rev), lengths, strides}, memo}
  end

  defp canonical_node_attrs(%{op: :put_slice} = node, _shape, nodes, emb, pt, ctx, memo) do
    {starts_rev, memo} =
      Enum.reduce(node.starts, {[], memo}, fn
        {:static, dim}, {acc, m} ->
          {[{:static, eval_dim_opt(dim, pt)} | acc], m}

        {:dynamic, sid}, {acc, m} ->
          {sh, m} = canonical_node_hash(sid, nodes, emb, pt, ctx, m)
          {[{:dynamic, sh} | acc], m}

        other, {acc, m} ->
          {[other | acc], m}
      end)

    {Enum.reverse(starts_rev), memo}
  end

  defp canonical_node_attrs(%{op: :pad} = node, _shape, _nodes, _emb, pt, _ctx, memo) do
    cfg =
      Enum.map(node.padding_config, fn {lo, hi, inner} ->
        {eval_dim_opt(lo, pt), eval_dim_opt(hi, pt), eval_dim_opt(inner, pt)}
      end)

    {cfg, memo}
  end

  defp canonical_node_attrs(%{op: :cond} = node, _shape, nodes, emb, pt, ctx, memo) do
    {clauses_rev, memo} =
      Enum.reduce(node.clauses, {[], memo}, fn c, {acc, m} ->
        {ph, m} = canonical_sub_hashes(c.pred_sub.output_ids, nodes, emb, pt, ctx, m)
        {bh, m} = canonical_sub_hashes(c.branch_sub.output_ids, nodes, emb, pt, ctx, m)
        {[{ph, bh} | acc], m}
      end)

    {eh, memo} = canonical_sub_hashes(node.else_sub.output_ids, nodes, emb, pt, ctx, memo)
    {{node.output_index, Enum.reverse(clauses_rev), eh}, memo}
  end

  defp canonical_node_attrs(%{op: :while} = node, _shape, nodes, emb, pt, ctx, memo) do
    {ih, memo} = canonical_sub_hashes(node.init_ids, nodes, emb, pt, ctx, memo)

    depth = ctx.while_depth

    inner_slots =
      node.state_ids
      |> Enum.with_index()
      |> Enum.reduce(ctx.loop_state_slots, fn {sid, slot_idx}, acc ->
        Map.put(acc, sid, {depth, slot_idx})
      end)

    inner_ctx = %{ctx | loop_state_slots: inner_slots, while_depth: depth + 1}

    {ch, memo} = canonical_sub_hashes(node.cond_sub.output_ids, nodes, emb, pt, inner_ctx, memo)
    {bh, memo} = canonical_sub_hashes(node.body_sub.output_ids, nodes, emb, pt, inner_ctx, memo)
    {{node.output_index, ih, ch, bh}, memo}
  end

  defp canonical_node_attrs(%{op: :io_call} = node, _shape, _nodes, _emb, _pt, _ctx, memo) do
    {{node.output_index, node.callback_spec, strip_template_shapes(node.in_template)}, memo}
  end

  defp canonical_node_attrs(%{op: :runtime_call} = node, _shape, _nodes, _emb, _pt, _ctx, memo) do
    {{node.output_index, node.callback, node.rc_opts, strip_template_shapes(node.in_template),
      strip_template_shapes(node.out_template)}, memo}
  end

  defp canonical_node_attrs(%{op: :custom_kernel} = node, _shape, _nodes, _emb, pt, _ctx, memo) do
    spec = node.spec

    builtin_sig =
      case spec.builtin do
        {kind, attrs} when is_map(attrs) ->
          norm_attrs =
            case Map.fetch(attrs, :pos_static) do
              {:ok, p} when not is_nil(p) -> Map.put(attrs, :pos_static, eval_dim_opt(p, pt))
              _ -> attrs
            end

          {kind, norm_attrs}

        other ->
          other
      end

    dyn_args = Enum.map(spec.dynamic_args, &eval_dim_opt(&1, pt))
    grid = eval_launch_dim_opt(spec.grid_dim, pt)
    block = eval_launch_dim_opt(spec.block_dim, pt)

    smem =
      if spec.shared_mem_bytes != nil,
        do: eval_dim_opt(spec.shared_mem_bytes, pt),
        else: nil

    {{node.output_index, builtin_sig, spec.gpu_symbol, spec.cpu_symbol, spec.gpu, spec.cpu,
      spec.gpu_launch, spec.imports, dyn_args, grid, block, smem, spec.scalar_count,
      spec.scalar_types, spec.in_place, spec.zero_outputs}, memo}
  end

  defp canonical_node_attrs(node, _shape, _nodes, _emb, pt, _ctx, memo) do
    attrs =
      node
      |> Map.drop([:id, :op, :args, :shape, :type, :group_id, :output_ids, :io_ref])
      |> Enum.map(fn
        {:padding, pads} when is_list(pads) ->
          {:padding,
           Enum.map(pads, fn {lo, hi} -> {eval_dim_opt(lo, pt), eval_dim_opt(hi, pt)} end)}

        {:target_shape, sh} when is_tuple(sh) ->
          {:target_shape, eval_shape_opt(sh, pt)}

        {k, v}
        when k in [:fft_length, :e, :n, :k, :m_lhs, :t_dim] and (is_integer(v) or is_struct(v)) ->
          {k, eval_dim_opt(v, pt)}

        kv ->
          kv
      end)
      |> Enum.sort()

    {attrs, memo}
  end

  defp canonical_sub_hashes(ids, nodes, emb, pt, ctx, memo) do
    {hashes_rev, memo} =
      Enum.reduce(ids, {[], memo}, fn id, {acc, m} ->
        {h, m} = canonical_node_hash(id, nodes, emb, pt, ctx, m)
        {[h | acc], m}
      end)

    {Enum.reverse(hashes_rev), memo}
  end

  defp strip_template_shapes(template) do
    {sig, _} =
      Nx.Defn.Composite.traverse(template, 0, fn %Nx.Tensor{type: t, shape: sh, names: ns}, idx ->
        {{:dfm_leaf, idx, t, tuple_size(sh), ns}, idx + 1}
      end)

    sig
  end

  defp canonical_const_value(:div_by_zero, _type), do: :div_by_zero
  defp canonical_const_value(v, {:f, 32}) when is_number(v), do: <<v * 1.0::float-32>>
  defp canonical_const_value(v, {:f, 64}) when is_number(v), do: <<v * 1.0::float-64>>

  defp canonical_const_value(v, type) when is_number(v) and type in [{:bf, 16}, {:f, 16}] do
    Nx.to_binary(Nx.tensor(v * 1.0, type: type, backend: Nx.BinaryBackend))
  end

  defp canonical_const_value(v, _type), do: v

  defp eval_slice_start({:static, dim}, _in_d, _len, pt), do: {:static, eval_dim_opt(dim, pt)}

  defp eval_slice_start({:clamped_static, dim}, in_d, len, pt) do
    v = eval_dim_opt(dim, pt)
    {:static, min(max(v, 0), max(0, in_d - len))}
  end

  defp eval_slice_start(other, _in_d, _len, _pt), do: other

  defp eval_launch_dim_opt(nil, _pt), do: nil

  defp eval_launch_dim_opt({:ceil_div, n, d}, pt) when is_integer(d) and d > 0 do
    Integer.floor_div(eval_dim_opt(n, pt) + d - 1, d)
  end

  defp eval_launch_dim_opt(t, pt) when is_tuple(t) do
    t |> Tuple.to_list() |> Enum.map(&eval_launch_dim_opt(&1, pt)) |> List.to_tuple()
  end

  defp eval_launch_dim_opt(dim, pt), do: eval_dim_opt(dim, pt)

  defp eval_shape_opt(shape, nil), do: shape
  defp eval_shape_opt(shape, pt), do: SymDim.eval_shape(shape, pt)

  defp eval_dim_opt(dim, nil), do: dim
  defp eval_dim_opt(dim, _pt) when is_integer(dim), do: dim
  defp eval_dim_opt(dim, pt), do: SymDim.eval(dim, pt)

  defp has_top_k_gt16?(dags) do
    Enum.any?(dags, fn dag ->
      dag.nodes
      |> Map.values()
      |> Enum.any?(fn
        %{op: :top_k, k: k} when is_integer(k) and k > 16 -> true
        _ -> false
      end)
    end)
  end

  defp max_top_k_k(dag) do
    dag.nodes
    |> Map.values()
    |> Enum.reduce(0, fn
      %{op: :top_k, k: k}, acc when is_integer(k) -> max(acc, k)
      _, acc -> acc
    end)
  end

  defp minimize_axes_sequentially(start_pt, axes, guards, min_lo_by_axis) do
    Enum.reduce(axes, start_pt, fn i, acc ->
      lo = min_allowed_axis_val(Map.get(min_lo_by_axis, i, 1), elem(acc, i), acc, i, guards)
      put_elem(acc, i, lo)
    end)
  end

  defp joint_min_or_ray_boundary(rej_pt, p_base, lower_axes, guards, min_lo_by_axis) do
    {nonzero_guards, ineq_guards} = Enum.split_with(guards, &nonzero_guard?/1)

    steps =
      lower_axes
      |> Enum.map(fn i -> elem(p_base, i) - elem(rej_pt, i) end)
      |> Enum.max(fn -> 0 end)

    if steps <= 0 do
      nil
    else
      ray_pt = fn t ->
        Enum.reduce(lower_axes, p_base, fn i, acc ->
          r = elem(rej_pt, i)
          b = elem(p_base, i)
          put_elem(acc, i, r + div(t * (b - r) + steps - 1, steps))
        end)
      end

      t_min = bisect_ray(0, steps, ray_pt, ineq_guards)

      t_valid =
        if nonzero_guards == [], do: t_min, else: first_allowed_ray(t_min, steps, ray_pt, guards)

      pt = ray_pt.(t_valid)

      if pt == p_base or domain_guards_reject_point?(guards, pt) do
        nil
      else
        minimize_axes_sequentially(pt, lower_axes, guards, min_lo_by_axis)
      end
    end
  end

  defp classify_guard_axes(guards) do
    Enum.reduce(guards, {MapSet.new(), MapSet.new(), false}, fn g, {non_aff, coupled, unk?} ->
      indices = guard_sym_indices(g)

      cond do
        non_affine_guard?(g) and MapSet.size(indices) == 0 ->
          {non_aff, coupled, true}

        non_affine_guard?(g) ->
          {MapSet.union(non_aff, indices), coupled, unk?}

        MapSet.size(indices) > 1 ->
          {non_aff, MapSet.union(coupled, indices), unk?}

        true ->
          {non_aff, coupled, unk?}
      end
    end)
  end

  defp non_affine_guard?({:shape_spec, inner}), do: non_affine_guard?(inner)
  defp non_affine_guard?({:shape_spec_stride, inner}), do: non_affine_guard?(inner)

  defp non_affine_guard?({:gte, expr, bound, _}),
    do: not (affine_dim?(expr) and is_integer(bound))

  defp non_affine_guard?({:lte, lhs, rhs, _}), do: not (affine_dim?(lhs) and affine_dim?(rhs))

  defp non_affine_guard?({:lte_sum, a, b, rhs, _}),
    do: not (affine_dim?(a) and affine_dim?(b) and affine_dim?(rhs))

  defp non_affine_guard?({:eq, lhs, rhs, _}), do: not (affine_dim?(lhs) and affine_dim?(rhs))
  defp non_affine_guard?({:nonzero, expr, _}), do: not strictly_same_sign_affine?(expr)
  defp non_affine_guard?(_), do: true

  defp strictly_same_sign_affine?(c) when is_integer(c), do: c != 0

  defp strictly_same_sign_affine?(%SymDim{terms: terms} = dim) when terms != [] do
    affine_dim?(dim) and
      (Enum.all?(terms, fn {c, _} -> c > 0 end) or Enum.all?(terms, fn {c, _} -> c < 0 end))
  end

  defp strictly_same_sign_affine?(_), do: false

  defp affine_dim?(x) when is_integer(x), do: true

  defp affine_dim?(%SymDim{terms: terms}) do
    Enum.all?(terms, fn
      {_c, []} -> true
      {_c, [{_idx, 1}]} -> true
      _ -> false
    end)
  end

  defp affine_dim?(_), do: false

  defp guard_sym_indices({:shape_spec, inner}), do: guard_sym_indices(inner)
  defp guard_sym_indices({:shape_spec_stride, inner}), do: guard_sym_indices(inner)
  defp guard_sym_indices({:gte, expr, _bound, _}), do: dim_sym_indices(expr)

  defp guard_sym_indices({:lte, lhs, rhs, _}),
    do: MapSet.union(dim_sym_indices(lhs), dim_sym_indices(rhs))

  defp guard_sym_indices({:lte_sum, a, b, rhs, _}) do
    a
    |> dim_sym_indices()
    |> MapSet.union(dim_sym_indices(b))
    |> MapSet.union(dim_sym_indices(rhs))
  end

  defp guard_sym_indices({:eq, lhs, rhs, _}),
    do: MapSet.union(dim_sym_indices(lhs), dim_sym_indices(rhs))

  defp guard_sym_indices({:nonzero, expr, _}), do: dim_sym_indices(expr)
  defp guard_sym_indices(_), do: MapSet.new()

  defp dim_sym_indices(x) when is_integer(x), do: MapSet.new()

  defp dim_sym_indices(%SymDim{terms: terms}) do
    for {_c, vars} <- terms, {idx, _pow} <- vars, into: MapSet.new(), do: idx
  end

  defp dim_sym_indices(%SymDim.Div{num: n}), do: dim_sym_indices(n)
  defp dim_sym_indices(%SymDim.Max1{expr: e}), do: dim_sym_indices(e)
  defp dim_sym_indices(%SymDim.Align{expr: e}), do: dim_sym_indices(e)

  defp dim_sym_indices(%SymDim.Sum{parts: ps}),
    do: Enum.reduce(ps, MapSet.new(), &MapSet.union(&2, dim_sym_indices(&1)))

  defp dim_sym_indices(%SymDim.Prod{factors: fs}),
    do: Enum.reduce(fs, MapSet.new(), &MapSet.union(&2, dim_sym_indices(&1)))

  defp dim_sym_indices(_), do: MapSet.new()

  defp bisect_ray(lo, hi, _ray_pt, _guards) when lo >= hi, do: hi

  defp bisect_ray(lo, hi, ray_pt, guards) do
    mid = div(lo + hi, 2)

    if domain_guards_reject_point?(guards, ray_pt.(mid)) do
      bisect_ray(mid + 1, hi, ray_pt, guards)
    else
      bisect_ray(lo, mid, ray_pt, guards)
    end
  end

  defp first_allowed_ray(t, hi, _ray_pt, _guards) when t >= hi, do: hi

  defp first_allowed_ray(t, hi, ray_pt, guards) do
    if domain_guards_reject_point?(guards, ray_pt.(t)) do
      first_allowed_ray(t + 1, hi, ray_pt, guards)
    else
      t
    end
  end

  defp min_allowed_axis_val(lo, hi, _p_base, _axis, _guards) when lo >= hi, do: hi

  defp min_allowed_axis_val(lo, hi, p_base, axis, guards) do
    {nonzero_guards, ineq_guards} = Enum.split_with(guards, &nonzero_guard?/1)
    ineq_min = bisect_min_allowed_axis(lo, hi, p_base, axis, ineq_guards)

    if nonzero_guards == [] do
      ineq_min
    else
      first_allowed_from(ineq_min, hi, p_base, axis, guards)
    end
  end

  defp nonzero_guard?({:nonzero, _, _}), do: true
  defp nonzero_guard?({:shape_spec, inner}), do: nonzero_guard?(inner)
  defp nonzero_guard?({:shape_spec_stride, inner}), do: nonzero_guard?(inner)
  defp nonzero_guard?(_), do: false

  defp bisect_min_allowed_axis(lo, hi, _p_base, _axis, _guards) when lo >= hi, do: hi

  defp bisect_min_allowed_axis(lo, hi, p_base, axis, guards) do
    mid = div(lo + hi, 2)

    if domain_guards_reject_point?(guards, put_elem(p_base, axis, mid)) do
      bisect_min_allowed_axis(mid + 1, hi, p_base, axis, guards)
    else
      bisect_min_allowed_axis(lo, mid, p_base, axis, guards)
    end
  end

  defp first_allowed_from(v, hi, _p_base, _axis, _guards) when v >= hi, do: hi

  defp first_allowed_from(v, hi, p_base, axis, guards) do
    if domain_guards_reject_point?(guards, put_elem(p_base, axis, v)) do
      first_allowed_from(v + 1, hi, p_base, axis, guards)
    else
      v
    end
  end

  defp domain_guards_reject_point?(guards, dims_tuple) do
    Enum.any?(guards, fn guard -> not Exec.domain_guard_satisfied?(guard, dims_tuple) end)
  end

  defp build_distinct_point_plain(k, start, step, used, false) do
    {vals_rev, _} =
      Enum.reduce(0..(k - 1)//1, {[], used}, fn i, {acc, used_set} ->
        parity = rem(i + 1, 2)
        v = next_candidate(start + i * step, parity, used_set)
        {[v | acc], MapSet.put(used_set, v)}
      end)

    vals_rev |> Enum.reverse() |> List.to_tuple()
  end

  defp build_distinct_point_plain(k, start, step, used, true) do
    {vals_rev, _, _} =
      Enum.reduce(0..(k - 1)//1, {[], used, nil}, fn i, {acc, used_set, prev} ->
        parity = rem(i + 1, 2)
        target = if prev == nil, do: start, else: prev + step
        v = next_candidate(target, parity, used_set)
        {[v | acc], MapSet.put(used_set, v), v}
      end)

    vals_rev |> Enum.reverse() |> List.to_tuple()
  end

  defp build_distinct_point(k, start, _step, used, _monotone?, axis_deltas) do
    {vals_rev, _, _, _} =
      Enum.reduce(0..(k - 1)//1, {[], used, nil, MapSet.new()}, fn i,
                                                                   {acc, used_set, prev,
                                                                    used_shifts} ->
        parity = rem(i + 1, 2)
        target = if prev == nil, do: start, else: prev + escalated_large_step(i)
        {base_i, var_i, delta_i} = Enum.at(axis_deltas, i)

        v =
          next_coprime_candidate(
            target,
            parity,
            used_set,
            base_i,
            var_i,
            delta_i,
            used_shifts
          )

        {[v | acc], MapSet.put(used_set, v), v, MapSet.put(used_shifts, v - base_i)}
      end)

    vals_rev |> Enum.reverse() |> List.to_tuple()
  end

  defp escalated_var_step(axis) when axis < tuple_size(@escalated_var_primes) do
    elem(@escalated_var_primes, axis)
  end

  defp escalated_var_step(axis) do
    last_idx = tuple_size(@escalated_var_primes) - 1
    nth_odd_prime_after(elem(@escalated_var_primes, last_idx), axis - last_idx)
  end

  defp escalated_large_step(axis), do: escalated_var_step(axis + 1)

  defp nth_odd_prime_after(p, 0), do: p
  defp nth_odd_prime_after(p, n), do: nth_odd_prime_after(next_odd_prime(p + 2), n - 1)

  defp next_odd_prime(c) do
    if odd_prime?(c, 3), do: c, else: next_odd_prime(c + 2)
  end

  defp odd_prime?(c, d) when d * d > c, do: true
  defp odd_prime?(c, d) when rem(c, d) == 0, do: false
  defp odd_prime?(c, d), do: odd_prime?(c, d + 2)

  defp next_var_candidate(n, parity, used, _base_i, false, _used_deltas),
    do: next_candidate(n, parity, used)

  defp next_var_candidate(n, parity, used, base_i, true, used_deltas) do
    cand = if rem(n, 2) == parity, do: n, else: n + 1
    delta = abs(cand - base_i)

    if MapSet.member?(used, cand) or rem(delta, 3) == 0 or
         Enum.any?(used_deltas, &(Integer.gcd(&1, delta) != 1)) do
      next_var_candidate(cand + 2, parity, used, base_i, true, used_deltas)
    else
      cand
    end
  end

  defp next_coprime_candidate(n, parity, used, base_i, var_i, delta_i, used_shifts) do
    cand = if rem(n, 2) == parity, do: n, else: n + 1

    mod3_mismatch? =
      if rem(delta_i, 3) != 0 do
        target_mod3 = rem(3 - rem(rem(base_i, 3) + rem(var_i, 3), 3), 3)
        rem(cand, 3) != target_mod3
      else
        false
      end

    shift = cand - base_i

    if MapSet.member?(used, cand) or MapSet.member?(used_shifts, shift) or mod3_mismatch? or
         (delta_i > 1 and Integer.gcd(delta_i, abs(shift)) != 1) do
      next_coprime_candidate(cand + 2, parity, used, base_i, var_i, delta_i, used_shifts)
    else
      cand
    end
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
    prev_probe = Process.put(:dfm_dynamic_probe_tracing, true)

    expr =
      try do
        Nx.Defn.debug_expr_apply(fun, args)
      after
        if prev_probe == nil do
          Process.delete(:dfm_dynamic_probe_tracing)
        else
          Process.put(:dfm_dynamic_probe_tracing, prev_probe)
        end
      end

    Graph.lower_dag(expr, opts)
  end
end
