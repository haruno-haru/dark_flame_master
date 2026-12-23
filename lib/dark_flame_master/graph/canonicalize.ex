defmodule DarkFlameMaster.Graph.Canonicalize do
  @moduledoc false

  alias DarkFlameMaster.Types

  @ieee_float_types [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}]
  @signed_int_types [{:s, 8}, {:s, 16}, {:s, 32}, {:s, 64}]
  @unsigned_int_types [{:u, 8}, {:u, 16}, {:u, 32}, {:u, 64}]
  @int_types @signed_int_types ++ @unsigned_int_types
  @bool_producing_ops [
    :equal,
    :not_equal,
    :greater,
    :less,
    :greater_equal,
    :less_equal,
    :logical_and,
    :logical_or,
    :logical_xor,
    :is_nan,
    :is_infinity
  ]

  @max_extra_sweeps 3

  @doc """
  Runs bit-safe algebraic/view canonicalization and DAG-level dead-code elimination
  on a lowered (static or symbolic) DAG map.

  Never allocates fresh node IDs: every rewrite either redirects a node to an existing
  ancestor with a strictly smaller ID or updates the node in-place using ancestors
  with strictly smaller IDs, preserving strictly ascending `order`.
  """
  @spec run(map()) :: map()
  def run(dag) when is_map(dag) do
    {dag1, changed?} = sweep_once(dag)

    if changed? do
      fixpoint(dag1, @max_extra_sweeps)
    else
      dag
    end
  end

  defp fixpoint(dag, 0), do: dag

  defp fixpoint(dag, remaining) do
    {next, changed?} = sweep_once(dag)

    if changed? do
      fixpoint(next, remaining - 1)
    else
      next
    end
  end

  defp sweep_once(dag) do
    orig_out_ids = Enum.map(dag.outputs, & &1.node_id)
    protected_pow_exps = collect_protected_pow_exps(dag.nodes)

    {new_order, new_nodes, subst, rw_changed?} =
      rewrite_scope(dag.order, orig_out_ids, dag.nodes, %{}, protected_pow_exps)

    {new_outputs, out_changed?} =
      Enum.map_reduce(dag.outputs, false, fn out, chg ->
        resolved = resolve(subst, out.node_id)

        if resolved == out.node_id do
          {out, chg}
        else
          {%{out | node_id: resolved}, true}
        end
      end)

    out_ids = Enum.map(new_outputs, & &1.node_id)
    input_ids = Enum.map(dag.inputs, & &1.node_id)

    {dce_order, dce_changed?} = dce_scope(new_order, out_ids, input_ids, new_nodes)

    live_node_ids =
      collect_all_reachable_nodes(
        dce_order,
        out_ids,
        input_ids,
        new_nodes
      )

    pruned_nodes =
      if map_size(new_nodes) == MapSet.size(live_node_ids) do
        new_nodes
      else
        Map.take(new_nodes, MapSet.to_list(live_node_ids))
      end

    nodes_pruned? = map_size(pruned_nodes) != map_size(dag.nodes)
    changed? = rw_changed? or out_changed? or dce_changed? or nodes_pruned?

    if changed? do
      updated = %{dag | nodes: pruned_nodes, order: dce_order, outputs: new_outputs}

      updated =
        if Map.has_key?(updated, :output_ids) do
          %{updated | output_ids: out_ids}
        else
          updated
        end

      {updated, true}
    else
      {dag, false}
    end
  end

  ## Scope Rewriting (Zero Fresh Node IDs)

  defp rewrite_scope(order, scope_out_ids, nodes, outer_subst, protected_pow_exps) do
    init_single_use = compute_single_use_ids(order, scope_out_ids, nodes)

    {new_order_rev, nodes, subst, _groups, _single_use, changed?} =
      Enum.reduce(order, {[], nodes, outer_subst, MapSet.new(), init_single_use, false}, fn nid,
                                                                                            {ord_rev,
                                                                                             nmap,
                                                                                             smap,
                                                                                             groups,
                                                                                             single_use,
                                                                                             chg} ->
        node = Map.fetch!(nmap, nid)

        case node.op do
          :cond ->
            group_key = node.output_ids

            if MapSet.member?(groups, group_key) do
              {[nid | ord_rev], nmap, smap, groups, single_use, chg}
            else
              {nmap, cond_chg} = rewrite_cond_group(node, nmap, smap, protected_pow_exps)

              {[nid | ord_rev], nmap, smap, MapSet.put(groups, group_key), single_use,
               chg or cond_chg}
            end

          :while ->
            group_key = node.output_ids

            if MapSet.member?(groups, group_key) do
              {[nid | ord_rev], nmap, smap, groups, single_use, chg}
            else
              {nmap, while_chg} = rewrite_while_group(node, nmap, smap, protected_pow_exps)

              {[nid | ord_rev], nmap, smap, MapSet.put(groups, group_key), single_use,
               chg or while_chg}
            end

          _ ->
            {remapped_node, remap_chg} = remap_node_refs(node, smap)

            case simplify_node(remapped_node, nmap, single_use) do
              {:redirect, target_id} when target_id < nid ->
                if MapSet.member?(protected_pow_exps, nid) and
                     float_pow_fast_const?(Map.fetch!(nmap, target_id)) do
                  nmap = if remap_chg, do: Map.put(nmap, nid, remapped_node), else: nmap
                  {[nid | ord_rev], nmap, smap, groups, single_use, chg or remap_chg}
                else
                  next_single_use =
                    if MapSet.member?(single_use, nid) do
                      single_use
                    else
                      MapSet.delete(single_use, target_id)
                    end

                  {ord_rev, nmap, Map.put(smap, nid, target_id), groups, next_single_use, true}
                end

              {:replace, updated_node} ->
                if MapSet.member?(protected_pow_exps, nid) and float_pow_fast_const?(updated_node) do
                  nmap = if remap_chg, do: Map.put(nmap, nid, remapped_node), else: nmap
                  {[nid | ord_rev], nmap, smap, groups, single_use, chg or remap_chg}
                else
                  {[nid | ord_rev], Map.put(nmap, nid, updated_node), smap, groups, single_use,
                   true}
                end

              _ ->
                nmap = if remap_chg, do: Map.put(nmap, nid, remapped_node), else: nmap
                {[nid | ord_rev], nmap, smap, groups, single_use, chg or remap_chg}
            end
        end
      end)

    {Enum.reverse(new_order_rev), nodes, subst, changed?}
  end

  defp collect_protected_pow_exps(nmap) do
    Enum.reduce(nmap, MapSet.new(), fn
      {_id, %{op: :pow, args: [_l, r], type: t}}, acc ->
        if Types.float_type?(t) do
          case Map.get(nmap, r) do
            nil -> acc
            r_node -> if float_pow_fast_const?(r_node), do: acc, else: MapSet.put(acc, r)
          end
        else
          acc
        end

      _, acc ->
        acc
    end)
  end

  defp float_pow_fast_const?(%{op: :constant, value: v}) when is_number(v),
    do: v == 2 or v == 3

  defp float_pow_fast_const?(_), do: false

  defp compute_single_use_ids(order, scope_out_ids, nmap) do
    out_set = MapSet.new(scope_out_ids)

    {counts, _seen_groups} =
      Enum.reduce(order, {%{}, MapSet.new()}, fn nid, {acc, groups} ->
        node = Map.fetch!(nmap, nid)

        case node.op do
          op when op in [:cond, :while] ->
            group_key = node.output_ids

            if MapSet.member?(groups, group_key) do
              {acc, groups}
            else
              deps =
                case op do
                  :while -> Enum.uniq(node.args ++ node.init_ids)
                  :cond -> Enum.uniq(node.args)
                end

              acc = Enum.reduce(deps, acc, fn dep, m -> Map.update(m, dep, 2, &(&1 + 2)) end)
              {acc, MapSet.put(groups, group_key)}
            end

          _ ->
            acc = Enum.reduce(node.args, acc, fn dep, m -> Map.update(m, dep, 1, &(&1 + 1)) end)
            {acc, groups}
        end
      end)

    Enum.reduce(counts, MapSet.new(), fn {nid, c}, set ->
      if c == 1 and not MapSet.member?(out_set, nid), do: MapSet.put(set, nid), else: set
    end)
  end

  defp rewrite_cond_group(node, nmap, outer_subst, protected_pow_exps) do
    {new_clauses, {nmap, chg}} =
      Enum.map_reduce(node.clauses, {nmap, false}, fn clause, {acc_nodes, acc_chg} ->
        {pred_sub, acc_nodes, pred_chg} =
          rewrite_subgraph(clause.pred_sub, acc_nodes, outer_subst, protected_pow_exps)

        {branch_sub, acc_nodes, branch_chg} =
          rewrite_subgraph(clause.branch_sub, acc_nodes, outer_subst, protected_pow_exps)

        {%{pred_sub: pred_sub, branch_sub: branch_sub},
         {acc_nodes, acc_chg or pred_chg or branch_chg}}
      end)

    {new_else_sub, nmap, else_chg} =
      rewrite_subgraph(node.else_sub, nmap, outer_subst, protected_pow_exps)

    captured_ids =
      (Enum.flat_map(new_clauses, fn c ->
         c.pred_sub.external_ids ++ c.branch_sub.external_ids
       end) ++ new_else_sub.external_ids)
      |> Enum.uniq()
      |> Enum.sort()

    changed? = chg or else_chg or captured_ids != node.args

    if changed? do
      nmap =
        Enum.reduce(node.output_ids, nmap, fn sid, acc ->
          sib = Map.fetch!(acc, sid)

          Map.put(acc, sid, %{
            sib
            | clauses: new_clauses,
              else_sub: new_else_sub,
              args: captured_ids
          })
        end)

      {nmap, true}
    else
      {nmap, false}
    end
  end

  defp rewrite_while_group(node, nmap, outer_subst, protected_pow_exps) do
    new_init_ids = Enum.map(node.init_ids, &resolve(outer_subst, &1))

    {new_cond_sub, nmap, cond_chg} =
      rewrite_subgraph(node.cond_sub, nmap, outer_subst, protected_pow_exps)

    {new_body_sub, nmap, body_chg} =
      rewrite_subgraph(node.body_sub, nmap, outer_subst, protected_pow_exps)

    state_id_set = MapSet.new(node.state_ids)

    extra_external =
      (new_cond_sub.external_ids ++ new_body_sub.external_ids)
      |> Enum.reject(&MapSet.member?(state_id_set, &1))
      |> Enum.uniq()
      |> Enum.sort()

    captured_ids = Enum.uniq(new_init_ids ++ extra_external)

    changed? =
      cond_chg or body_chg or new_init_ids != node.init_ids or captured_ids != node.args

    if changed? do
      nmap =
        Enum.reduce(node.output_ids, nmap, fn sid, acc ->
          sib = Map.fetch!(acc, sid)

          Map.put(acc, sid, %{
            sib
            | init_ids: new_init_ids,
              cond_sub: new_cond_sub,
              body_sub: new_body_sub,
              args: captured_ids
          })
        end)

      {nmap, true}
    else
      {nmap, false}
    end
  end

  defp rewrite_subgraph(sub, nmap, outer_subst, protected_pow_exps) do
    {new_order, nmap, local_subst, rw_chg} =
      rewrite_scope(sub.order, sub.output_ids, nmap, outer_subst, protected_pow_exps)

    new_out_ids = Enum.map(sub.output_ids, &resolve(local_subst, &1))
    {dce_order, dce_chg} = dce_scope(new_order, new_out_ids, [], nmap)
    new_ext_ids = compute_external_ids(dce_order, new_out_ids, nmap)

    changed? =
      rw_chg or dce_chg or new_out_ids != sub.output_ids or new_ext_ids != sub.external_ids

    if changed? do
      new_sub = %{sub | order: dce_order, output_ids: new_out_ids, external_ids: new_ext_ids}
      {new_sub, nmap, true}
    else
      {sub, nmap, false}
    end
  end

  defp compute_external_ids(sub_order, out_ids, nmap) do
    sub_order_set = MapSet.new(sub_order)

    (Enum.flat_map(sub_order, fn nid -> Map.fetch!(nmap, nid).args end) ++ out_ids)
    |> Enum.reject(&MapSet.member?(sub_order_set, &1))
    |> Enum.uniq()
    |> Enum.sort()
  end

  defp resolve(subst, nid) do
    case Map.fetch(subst, nid) do
      {:ok, target} -> resolve(subst, target)
      :error -> nid
    end
  end

  defp remap_node_refs(%{op: :slice, args: [cid | _], starts: starts} = node, subst) do
    new_cid = resolve(subst, cid)

    new_starts =
      Enum.map(starts, fn
        {:dynamic, sid} -> {:dynamic, resolve(subst, sid)}
        other -> other
      end)

    new_dyn_ids = for({:dynamic, sid} <- new_starts, do: sid) |> Enum.uniq()
    new_args = [new_cid | new_dyn_ids]

    if new_args == node.args and new_starts == starts do
      {node, false}
    else
      {%{node | args: new_args, starts: new_starts}, true}
    end
  end

  defp remap_node_refs(%{op: :put_slice, args: [tid, slid | _], starts: starts} = node, subst) do
    new_tid = resolve(subst, tid)
    new_slid = resolve(subst, slid)

    new_starts =
      Enum.map(starts, fn
        {:dynamic, sid} -> {:dynamic, resolve(subst, sid)}
        other -> other
      end)

    new_dyn_ids = for({:dynamic, sid} <- new_starts, do: sid) |> Enum.uniq()
    new_args = [new_tid, new_slid | new_dyn_ids]

    if new_args == node.args and new_starts == starts do
      {node, false}
    else
      {%{node | args: new_args, starts: new_starts}, true}
    end
  end

  defp remap_node_refs(%{args: args} = node, subst) when is_list(args) do
    new_args = Enum.map(args, &resolve(subst, &1))

    if new_args == args do
      {node, false}
    else
      {%{node | args: new_args}, true}
    end
  end

  ## Bit-Safe Simplification Rules

  defp simplify_node(%{op: op, args: [x], shape: sh, type: t} = node, nmap, single_use)
       when op in [:reshape, :squeeze] do
    x_node = Map.fetch!(nmap, x)

    cond do
      x_node.shape == sh and x_node.type == t ->
        {:redirect, x}

      x_node.op in [:reshape, :squeeze] and x_node.type == t and MapSet.member?(single_use, x) ->
        [g] = x_node.args
        g_node = Map.fetch!(nmap, g)

        cond do
          g_node.type != t ->
            :keep

          g_node.shape == sh ->
            {:redirect, g}

          true ->
            {:replace,
             %{id: node.id, op: :reshape, args: [g], shape: sh, type: t, composed_view?: true}}
        end

      true ->
        :keep
    end
  end

  defp simplify_node(
         %{op: :transpose, args: [x], axes: p2, shape: sh, type: t} = node,
         nmap,
         _single_use
       ) do
    x_node = Map.fetch!(nmap, x)
    id_perm = Enum.to_list(0..(length(p2) - 1)//1)

    cond do
      p2 == id_perm and x_node.shape == sh and x_node.type == t ->
        {:redirect, x}

      x_node.op == :transpose and x_node.type == t ->
        [g] = x_node.args
        g_node = Map.fetch!(nmap, g)
        p1 = x_node.axes

        if g_node.type == t and length(p1) == length(p2) do
          composed = Enum.map(p2, &Enum.at(p1, &1))

          if composed == id_perm and g_node.shape == sh do
            {:redirect, g}
          else
            {:replace, %{node | axes: composed, args: [g]}}
          end
        else
          :keep
        end

      true ->
        :keep
    end
  end

  defp simplify_node(
         %{op: :broadcast, args: [x], axes: b_axes, shape: sh, type: t} = node,
         nmap,
         _single_use
       ) do
    x_node = Map.fetch!(nmap, x)
    rank = tuple_size(sh)
    id_axes = Enum.to_list(0..(rank - 1)//1)

    cond do
      x_node.shape == sh and x_node.type == t and b_axes == id_axes ->
        {:redirect, x}

      x_node.op == :broadcast and x_node.type == t ->
        [g] = x_node.args
        g_node = Map.fetch!(nmap, g)

        if g_node.type == t do
          composed = Enum.map(x_node.axes, &Enum.at(b_axes, &1))

          if g_node.shape == sh and composed == id_axes do
            {:redirect, g}
          else
            {:replace, %{node | axes: composed, args: [g]}}
          end
        else
          :keep
        end

      x_node.op in [:reshape, :squeeze] and x_node.type == t ->
        simplify_1d_param_broadcast(node, x_node, b_axes, sh, t, nmap)

      true ->
        :keep
    end
  end

  defp simplify_node(%{op: op, args: [x], shape: sh, type: t}, nmap, _single_use)
       when op in [:as_type, :bitcast] do
    x_node = Map.fetch!(nmap, x)

    if x_node.type == t and x_node.shape == sh do
      {:redirect, x}
    else
      :keep
    end
  end

  defp simplify_node(
         %{op: op, args: [x], axes: axes, shape: sh, type: t} = node,
         nmap,
         _single_use
       )
       when op in [:reduce_max, :reduce_min, :product, :all, :any] do
    x_node = Map.fetch!(nmap, x)
    x_sh = x_node.shape

    # Only eliminate unit-extent reductions whose accumulator has zero widening cast
    # (f16/bf16 widen to f32 in reduction, which quiets signaling NaNs).
    type_ok? =
      case op do
        op when op in [:product, :reduce_max, :reduce_min] ->
          x_node.type == t and (t in @int_types or t in [{:f, 32}, {:f, 64}])

        _ ->
          x_node.type == t and x_node.op in @bool_producing_ops
      end

    preserve_softmax_max? =
      op == :reduce_max and Map.get(node, :keep_axes, false) and t in @ieee_float_types and
        axes == [tuple_size(x_sh) - 1]

    all_unit? =
      type_ok? and not preserve_softmax_max? and axes != [] and
        Enum.all?(axes, fn ax ->
          ax >= 0 and ax < tuple_size(x_sh) and elem(x_sh, ax) == 1
        end)

    cond do
      not all_unit? ->
        :keep

      x_sh == sh ->
        {:redirect, x}

      true ->
        {:replace, %{id: node.id, op: :reshape, args: [x], shape: sh, type: t}}
    end
  end

  defp simplify_node(%{op: :negate, args: [x], shape: sh, type: t}, nmap, _single_use) do
    x_node = Map.fetch!(nmap, x)

    if not Types.fp8_type?(t) and x_node.op == :negate and x_node.type == t and
         x_node.shape == sh do
      [g] = x_node.args
      g_node = Map.fetch!(nmap, g)

      if g_node.type == t and g_node.shape == sh do
        {:redirect, g}
      else
        :keep
      end
    else
      :keep
    end
  end

  defp simplify_node(%{op: :abs, args: [x], shape: sh, type: t}, nmap, _single_use) do
    x_node = Map.fetch!(nmap, x)

    if not Types.fp8_type?(t) and x_node.op == :abs and x_node.type == t and x_node.shape == sh do
      {:redirect, x}
    else
      :keep
    end
  end

  defp simplify_node(%{op: :select, args: [_c, a, a], shape: sh, type: t}, nmap, _single_use) do
    a_node = Map.fetch!(nmap, a)

    if not Types.fp8_type?(t) and a_node.type == t and a_node.shape == sh do
      {:redirect, a}
    else
      :keep
    end
  end

  defp simplify_node(%{op: op, args: [x, x], shape: sh, type: t}, nmap, _single_use)
       when op in [:max, :min] and t in @int_types do
    x_node = Map.fetch!(nmap, x)

    if x_node.type == t and x_node.shape == sh do
      {:redirect, x}
    else
      :keep
    end
  end

  defp simplify_node(%{op: op, args: [x, x], shape: sh, type: t}, nmap, _single_use)
       when op in [:bitwise_and, :bitwise_or] and t in @int_types do
    x_node = Map.fetch!(nmap, x)

    if x_node.type == t and x_node.shape == sh do
      {:redirect, x}
    else
      :keep
    end
  end

  defp simplify_node(%{op: :bitwise_xor, args: [x, x], shape: sh, type: t} = node, nmap, _su)
       when t in @int_types do
    x_node = Map.fetch!(nmap, x)

    if x_node.type == t and x_node.shape == sh do
      {:replace, %{id: node.id, op: :constant, value: 0, args: [], shape: sh, type: t}}
    else
      :keep
    end
  end

  defp simplify_node(%{op: op, args: [l, r], shape: sh, type: t} = node, nmap, _single_use)
       when op in [:add, :subtract, :multiply, :pow] and t in @int_types do
    l_node = Map.fetch!(nmap, l)
    r_node = Map.fetch!(nmap, r)

    if l_node.type == t and r_node.type == t do
      simplify_int_binop(node, op, l, r, l_node, r_node, sh, t, nmap)
    else
      :keep
    end
  end

  defp simplify_node(_node, _nmap, _single_use), do: :keep

  defp simplify_1d_param_broadcast(node, x_node, b_axes, sh, t, nmap) do
    [g] = x_node.args
    g_node = Map.fetch!(nmap, g)

    cond do
      g_node.type != t ->
        :keep

      g_node.shape == {} ->
        {:replace, %{node | axes: [], args: [g]}}

      tuple_size(g_node.shape) == 1 ->
        {c} = g_node.shape
        x_dims = Tuple.to_list(x_node.shape)

        case find_unique_1d_axis(x_dims, c) do
          {:ok, k} ->
            mapped_ax = Enum.at(b_axes, k)

            if g_node.shape == sh and [mapped_ax] == [0] do
              {:redirect, g}
            else
              {:replace, %{node | axes: [mapped_ax], args: [g]}}
            end

          :error ->
            :keep
        end

      true ->
        :keep
    end
  end

  defp find_unique_1d_axis(dims, 1) do
    if dims != [] and Enum.all?(dims, &(&1 == 1)) do
      {:ok, 0}
    else
      :error
    end
  end

  defp find_unique_1d_axis(dims, c) do
    non_one =
      dims
      |> Enum.with_index()
      |> Enum.reject(fn {d, _idx} -> d == 1 end)

    case non_one do
      [{^c, k}] -> {:ok, k}
      _ -> :error
    end
  end

  ## Exact Integer Identities (Wraparound-Safe)

  defp simplify_int_binop(node, op, l, r, l_node, r_node, sh, t, nmap) do
    lc = classify_int_const(l_node, t, nmap)
    rc = classify_int_const(r_node, t, nmap)
    l_ok? = l_node.shape == sh
    r_ok? = r_node.shape == sh

    case {op, lc, rc} do
      {:add, _, {:int, 0}} when l_ok? ->
        {:redirect, l}

      {:add, {:int, 0}, _} when r_ok? ->
        {:redirect, r}

      {:subtract, _, {:int, 0}} when l_ok? ->
        {:redirect, l}

      {:subtract, _, _} when l == r and l_ok? ->
        {:replace, %{id: node.id, op: :constant, value: 0, args: [], shape: sh, type: t}}

      {:multiply, _, {:int, 1}} when l_ok? ->
        {:redirect, l}

      {:multiply, {:int, 1}, _} when r_ok? ->
        {:redirect, r}

      {:multiply, _, {:int, 0}} ->
        {:replace, %{id: node.id, op: :constant, value: 0, args: [], shape: sh, type: t}}

      {:multiply, {:int, 0}, _} ->
        {:replace, %{id: node.id, op: :constant, value: 0, args: [], shape: sh, type: t}}

      {:multiply, _, {:int, -1}} when t in @signed_int_types and l_ok? ->
        {:replace, %{id: node.id, op: :negate, args: [l], shape: sh, type: t}}

      {:multiply, {:int, -1}, _} when t in @signed_int_types and r_ok? ->
        {:replace, %{id: node.id, op: :negate, args: [r], shape: sh, type: t}}

      {:pow, _, {:int, 0}} ->
        {:replace, %{id: node.id, op: :constant, value: 1, args: [], shape: sh, type: t}}

      {:pow, _, {:int, 1}} when l_ok? ->
        {:redirect, l}

      {:pow, _, {:int, 2}} when l_ok? ->
        {:replace, %{id: node.id, op: :multiply, args: [l, l], shape: sh, type: t}}

      _ ->
        :keep
    end
  end

  defp classify_int_const(%{op: :constant, value: v, type: t}, t, _nmap) when is_integer(v) do
    {:int, v}
  end

  defp classify_int_const(%{op: op, args: [c], type: t}, t, nmap)
       when op in [:broadcast, :reshape, :squeeze] do
    classify_int_const(Map.fetch!(nmap, c), t, nmap)
  end

  defp classify_int_const(_, _, _), do: :none

  @doc false
  @spec float_const_key(tuple(), term()) :: {tuple(), binary()} | :non_finite
  def float_const_key(type, v) when is_number(v) do
    {type, <<v * 1.0::float-64-big>>}
  end

  def float_const_key(_type, _v), do: :non_finite

  ## DAG-Level Dead-Code Elimination (Effectful & Multi-Output Sibling Safe)

  defp dce_scope(order, out_ids, extra_roots, nmap) do
    {effect_roots, _eff_memo} =
      Enum.reduce(order, {[], %{}}, fn nid, {roots, memo} ->
        node = Map.fetch!(nmap, nid)
        {eff?, memo} = effectful_node?(node, nmap, memo)
        {if(eff?, do: [nid | roots], else: roots), memo}
      end)

    seed =
      Enum.reduce(out_ids ++ extra_roots ++ effect_roots, MapSet.new(), fn nid, acc ->
        mark_live_with_siblings(acc, nid, nmap)
      end)

    live =
      order
      |> Enum.reverse()
      |> Enum.reduce(seed, fn nid, acc ->
        if MapSet.member?(acc, nid) do
          node = Map.fetch!(nmap, nid)
          acc = mark_live_with_siblings(acc, nid, nmap)

          deps =
            case node.op do
              :while -> node.args ++ node.init_ids
              _ -> node.args
            end

          Enum.reduce(deps, acc, fn dep, a -> mark_live_with_siblings(a, dep, nmap) end)
        else
          acc
        end
      end)

    kept_order = Enum.filter(order, &MapSet.member?(live, &1))
    {kept_order, kept_order != order}
  end

  defp mark_live_with_siblings(acc, nid, nmap) do
    case Map.get(nmap, nid) do
      %{output_ids: oids} when is_list(oids) ->
        Enum.reduce(oids, acc, &MapSet.put(&2, &1))

      _ ->
        MapSet.put(acc, nid)
    end
  end

  defp effectful_node?(%{op: op}, _nmap, memo)
       when op in [:io_call, :runtime_call, :custom_kernel],
       do: {true, memo}

  defp effectful_node?(
         %{op: :cond, output_ids: group_key, clauses: clauses, else_sub: else_sub},
         nmap,
         memo
       ) do
    case Map.fetch(memo, group_key) do
      {:ok, cached} ->
        {cached, memo}

      :error ->
        {eff?, memo} =
          Enum.reduce_while(clauses, {false, memo}, fn c, {_, m} ->
            case subgraph_effectful?(c.pred_sub, nmap, m) do
              {true, m1} ->
                {:halt, {true, m1}}

              {false, m1} ->
                case subgraph_effectful?(c.branch_sub, nmap, m1) do
                  {true, m2} -> {:halt, {true, m2}}
                  {false, m2} -> {:cont, {false, m2}}
                end
            end
          end)

        {eff?, memo} =
          if eff? do
            {true, memo}
          else
            subgraph_effectful?(else_sub, nmap, memo)
          end

        {eff?, Map.put(memo, group_key, eff?)}
    end
  end

  defp effectful_node?(
         %{op: :while, output_ids: group_key, cond_sub: cond_sub, body_sub: body_sub},
         nmap,
         memo
       ) do
    case Map.fetch(memo, group_key) do
      {:ok, cached} ->
        {cached, memo}

      :error ->
        {eff?, memo} =
          case subgraph_effectful?(cond_sub, nmap, memo) do
            {true, m1} -> {true, m1}
            {false, m1} -> subgraph_effectful?(body_sub, nmap, m1)
          end

        {eff?, Map.put(memo, group_key, eff?)}
    end
  end

  defp effectful_node?(_node, _nmap, memo), do: {false, memo}

  defp subgraph_effectful?(%{order: sub_order}, nmap, memo) do
    Enum.reduce_while(sub_order, {false, memo}, fn nid, {_, m} ->
      case effectful_node?(Map.fetch!(nmap, nid), nmap, m) do
        {true, m1} -> {:halt, {true, m1}}
        {false, m1} -> {:cont, {false, m1}}
      end
    end)
  end

  defp collect_all_reachable_nodes(order, out_ids, input_ids, nmap) do
    init = MapSet.new(order ++ out_ids ++ input_ids)
    {live, _visited} = collect_from_order(order, nmap, init, MapSet.new())
    live
  end

  defp collect_from_order(order, nmap, acc, visited) do
    Enum.reduce(order, {acc, visited}, fn nid, {a, vis} ->
      a = MapSet.put(a, nid)

      case Map.fetch!(nmap, nid) do
        %{op: :cond, clauses: clauses, else_sub: else_sub, output_ids: oids} ->
          if MapSet.member?(vis, oids) do
            {a, vis}
          else
            vis = MapSet.put(vis, oids)
            a = Enum.reduce(oids, a, &MapSet.put(&2, &1))

            {a, vis} =
              Enum.reduce(clauses, {a, vis}, fn c, {acc1, vis1} ->
                {acc1, vis1} = collect_from_subgraph(c.pred_sub, nmap, acc1, vis1)
                collect_from_subgraph(c.branch_sub, nmap, acc1, vis1)
              end)

            collect_from_subgraph(else_sub, nmap, a, vis)
          end

        %{
          op: :while,
          state_ids: sids,
          init_ids: iids,
          output_ids: oids,
          cond_sub: cond_sub,
          body_sub: body_sub
        } ->
          if MapSet.member?(vis, oids) do
            {a, vis}
          else
            vis = MapSet.put(vis, oids)
            a = Enum.reduce(oids ++ sids ++ iids, a, &MapSet.put(&2, &1))
            {a, vis} = collect_from_subgraph(cond_sub, nmap, a, vis)
            collect_from_subgraph(body_sub, nmap, a, vis)
          end

        _ ->
          {a, vis}
      end
    end)
  end

  defp collect_from_subgraph(sub, nmap, acc, visited) do
    acc = Enum.reduce(sub.output_ids ++ sub.external_ids, acc, &MapSet.put(&2, &1))
    collect_from_order(sub.order, nmap, acc, visited)
  end
end
