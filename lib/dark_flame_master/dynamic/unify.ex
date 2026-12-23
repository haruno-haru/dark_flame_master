defmodule DarkFlameMaster.Dynamic.Unify do
  @moduledoc false

  alias DarkFlameMaster.{CustomKernel, Graph, SymDim, Types}
  alias Nx.Defn.Composite

  @unary_ops Graph.Ops.unary_ops()
  @binary_ops Graph.Ops.binary_ops()
  @reduce_ops Graph.Ops.reduce_ops()

  ## Symbolic Shape Unification

  @doc false
  def unify_dags([dag_base | rest_dags] = dags, points, schema) do
    check_probe_linalg_aspect_straddle!(dags)
    verify_structural_equivalence!(dag_base, rest_dags)

    {sym_nodes, guards_rev} =
      unify_order_list(dag_base.order, dags, points, %{}, [], schema)

    arena_guards = build_builtin_arena_guards!(dags, sym_nodes)
    pos_guards = build_builtin_pos_guards!(dags, points, sym_nodes)

    inputs =
      Enum.map(dag_base.inputs, fn inp ->
        node = Map.fetch!(sym_nodes, inp.node_id)

        %{
          inp
          | shape: node.shape,
            size: Types.shape_size(node.shape),
            bytes: Types.byte_size(node.shape, node.type)
        }
      end)

    outputs =
      Enum.map(dag_base.outputs, fn out ->
        node = Map.fetch!(sym_nodes, out.node_id)

        %{
          out
          | shape: node.shape,
            size: Types.shape_size(node.shape),
            bytes: Types.byte_size(node.shape, node.type)
        }
      end)

    %{
      dag_base
      | nodes: sym_nodes,
        inputs: inputs,
        outputs: outputs,
        dynamic_dims: schema.sym_names,
        domain_guards: (Enum.reverse(guards_rev) ++ arena_guards ++ pos_guards) |> Enum.uniq()
    }
  end

  defp build_builtin_arena_guards!([dag_base | rest_dags], sym_nodes) do
    base_checks = Map.get(dag_base, :builtin_arena_checks, [])

    Enum.each(rest_dags, fn dag ->
      if Map.get(dag, :builtin_arena_checks, []) != base_checks do
        raise ArgumentError,
              "dynamic compilation failed: builtin arena checks changed across probe shapes"
      end
    end)

    Enum.flat_map(base_checks, fn {:quant_gather_w4_arenas, arena_ids, min_bytes} ->
      Enum.zip(arena_ids, min_bytes)
      |> Enum.with_index()
      |> Enum.flat_map(fn {{aid, need}, a_idx} ->
        {bytes_sym} = Map.fetch!(sym_nodes, aid).shape

        if is_integer(need) and need > 0 and not SymDim.static_int?(bytes_sym) do
          [
            {:gte, bytes_sym, need,
             "Quantization.gather_paired_tables/4 arena[#{a_idx}] size must be >= #{need} bytes"}
          ]
        else
          []
        end
      end)
    end)
  end

  defp build_builtin_pos_guards!(dags, points, sym_nodes) do
    checks_per_dag = Enum.map(dags, &Map.get(&1, :builtin_pos_checks, []))
    base_checks = hd(checks_per_dag)
    n_checks = length(base_checks)

    unless Enum.all?(checks_per_dag, &(length(&1) == n_checks)) do
      raise ArgumentError,
            "dynamic compilation failed: builtin :pos check count changed across probe shapes"
    end

    if n_checks == 0 do
      []
    else
      checks_per_dag
      |> Enum.zip()
      |> Enum.flat_map(fn entry_tuple ->
        entries = Tuple.to_list(entry_tuple)

        case entries do
          [{:qkv_post_ex, pos0, q_id, k_id, v_id, cache_id, kv_bshd?} | rest_entries] ->
            has_pos? = is_integer(pos0)

            unless Enum.all?(rest_entries, fn
                     {:qkv_post_ex, ep, ^q_id, ^k_id, ^v_id, ^cache_id, ^kv_bshd?} ->
                       is_integer(ep) == has_pos?

                     _ ->
                       false
                   end) do
              raise ArgumentError,
                    "dynamic compilation failed: builtin :pos check target changed across probe shapes"
            end

            q_t_sym = elem(Map.fetch!(sym_nodes, q_id).shape, 1)
            k_t_sym = elem(Map.fetch!(sym_nodes, k_id).shape, 1)
            v_t_sym = elem(Map.fetch!(sym_nodes, v_id).shape, 1)
            cache_shape = Map.fetch!(sym_nodes, cache_id).shape
            cap_sym = if kv_bshd?, do: elem(cache_shape, 1), else: elem(cache_shape, 2)

            t_pos_guards =
              cond do
                SymDim.static_int?(q_t_sym) and q_t_sym <= 0 ->
                  raise ArgumentError,
                        "Attention.qkv_post_ex/6 requires positive sequence length t >= 1, got #{q_t_sym}"

                SymDim.static_int?(q_t_sym) or SymDim.always_positive?(q_t_sym) or
                    SymDim.static_gte?(q_t_sym, 1) ->
                  []

                true ->
                  [{:gte, q_t_sym, 1, "Attention.qkv_post_ex seq length t must be >= 1"}]
              end

            eq_guards =
              if(q_t_sym != k_t_sym,
                do: [
                  {:eq, q_t_sym, k_t_sym,
                   "Attention.qkv_post_ex q_in and k_in seq length t must match"}
                ],
                else: []
              ) ++
                if q_t_sym != v_t_sym do
                  [
                    {:eq, q_t_sym, v_t_sym,
                     "Attention.qkv_post_ex q_in and v_in seq length t must match"}
                  ]
                else
                  []
                end

            pos_guards =
              if has_pos? do
                pos_vals = Enum.map(entries, &elem(&1, 1))

                pos_sym =
                  if Enum.all?(pos_vals, &(&1 == pos0)) do
                    pos0
                  else
                    solve_int_or_raise!(pos_vals, points, "Attention.qkv_post_ex :pos")
                  end

                nonneg_guards =
                  if is_integer(pos_sym) or SymDim.always_positive?(pos_sym) or
                       SymDim.static_gte?(pos_sym, 0) do
                    []
                  else
                    [{:gte, pos_sym, 0, "Attention.qkv_post_ex :pos must be >= 0"}]
                  end

                bound_guards =
                  if is_integer(pos_sym) and is_integer(q_t_sym) and is_integer(cap_sym) do
                    if pos_sym < 0 or pos_sym + q_t_sym > cap_sym do
                      raise ArgumentError,
                            "Attention.qkv_post_ex :pos must be an integer in 0..#{max(cap_sym - q_t_sym, 0)} or a scalar :s64/:s32 tensor, got #{pos_sym}"
                    end

                    []
                  else
                    [
                      {:lte_sum, pos_sym, q_t_sym, cap_sym,
                       "Attention.qkv_post_ex :pos + t must be <= cache capacity"}
                    ]
                  end

                nonneg_guards ++ bound_guards
              else
                cond do
                  is_integer(q_t_sym) and is_integer(cap_sym) ->
                    if q_t_sym > cap_sym do
                      raise ArgumentError,
                            "Attention.qkv_post_ex seq length t (#{q_t_sym}) must be <= cache capacity (#{cap_sym})"
                    end

                    []

                  q_t_sym == cap_sym ->
                    []

                  polynomial?(cap_sym) and polynomial?(q_t_sym) and
                      SymDim.static_gte?(SymDim.sub(cap_sym, q_t_sym), 0) ->
                    []

                  true ->
                    [
                      {:lte, q_t_sym, cap_sym,
                       "Attention.qkv_post_ex seq length t must be <= cache capacity"}
                    ]
                end
              end

            t_pos_guards ++ eq_guards ++ pos_guards

          [{kind, pos0, q_id, cache_id, kv_bshd?} | rest_entries] ->
            unless Enum.all?(rest_entries, fn
                     {^kind, _ep, ^q_id, ^cache_id, ^kv_bshd?} -> true
                     _ -> false
                   end) do
              raise ArgumentError,
                    "dynamic compilation failed: builtin :pos check target changed across probe shapes"
            end

            t_sym = elem(Map.fetch!(sym_nodes, q_id).shape, 1)
            cache_shape = Map.fetch!(sym_nodes, cache_id).shape
            cap_sym = if kv_bshd?, do: elem(cache_shape, 1), else: elem(cache_shape, 2)

            if pos0 == nil do
              unless Enum.all?(rest_entries, &(elem(&1, 1) == nil)) do
                raise ArgumentError,
                      "dynamic compilation failed: Attention.#{kind} :pos representation changed across probe shapes"
              end

              cond do
                is_integer(t_sym) and is_integer(cap_sym) ->
                  if t_sym > cap_sym do
                    raise ArgumentError,
                          "Attention.#{kind} seq length #{t_sym} exceeds cache capacity #{cap_sym}"
                  end

                  []

                t_sym == cap_sym ->
                  []

                polynomial?(cap_sym) and polynomial?(t_sym) and
                    SymDim.static_gte?(SymDim.sub(cap_sym, t_sym), 0) ->
                  []

                true ->
                  [
                    {:lte, t_sym, cap_sym,
                     "Attention.#{kind} seq length t must be <= cache capacity"}
                  ]
              end
            else
              unless Enum.all?(rest_entries, &is_integer(elem(&1, 1))) do
                raise ArgumentError,
                      "dynamic compilation failed: Attention.#{kind} :pos representation changed across probe shapes"
              end

              pos_vals = Enum.map(entries, &elem(&1, 1))

              pos_sym =
                if Enum.all?(pos_vals, &(&1 == pos0)) do
                  pos0
                else
                  solve_int_or_raise!(pos_vals, points, "Attention.#{kind} :pos")
                end

              nonneg_guards =
                if is_integer(pos_sym) or SymDim.always_positive?(pos_sym) or
                     SymDim.static_gte?(pos_sym, 0) do
                  []
                else
                  [{:gte, pos_sym, 0, "Attention.#{kind} :pos must be >= 0"}]
                end

              bound_guards =
                if is_integer(pos_sym) and is_integer(t_sym) and is_integer(cap_sym) do
                  if pos_sym < 0 or pos_sym + t_sym > cap_sym do
                    raise ArgumentError,
                          "Attention.#{kind} :pos must be an integer in 0..#{max(cap_sym - t_sym, 0)} or a scalar :s64/:s32 tensor, got #{pos_sym}"
                  end

                  []
                else
                  [
                    {:lte_sum, pos_sym, t_sym, cap_sym,
                     "Attention.#{kind} :pos + t must be <= cache capacity"}
                  ]
                end

              nonneg_guards ++ bound_guards
            end

          [{:flash_gqa, pos0, q_id, k_id, sel_id, q_bshd?, kv_bshd?} | rest_entries] ->
            has_pos? = is_integer(pos0)

            unless Enum.all?(rest_entries, fn
                     {:flash_gqa, ep, ^q_id, ^k_id, ^sel_id, ^q_bshd?, ^kv_bshd?} ->
                       is_integer(ep) == has_pos?

                     _ ->
                       false
                   end) do
              raise ArgumentError,
                    "dynamic compilation failed: builtin :pos check target changed across probe shapes"
            end

            q_shape = Map.fetch!(sym_nodes, q_id).shape
            k_shape = Map.fetch!(sym_nodes, k_id).shape
            b_sym = elem(q_shape, 0)
            s_q_sym = if q_bshd?, do: elem(q_shape, 1), else: elem(q_shape, 2)
            cap_sym = if kv_bshd?, do: elem(k_shape, 1), else: elem(k_shape, 2)

            sel_len_sym =
              if sel_id != nil, do: elem(Map.fetch!(sym_nodes, sel_id).shape, 2), else: nil

            dim_guards =
              [
                {b_sym, "Attention.flash_gqa batch size must be >= 1"},
                {s_q_sym, "Attention.flash_gqa query sequence length s_q must be >= 1"},
                {cap_sym, "Attention.flash_gqa cache capacity must be >= 1"}
              ]
              |> then(fn list ->
                if sel_len_sym != nil do
                  list ++ [{sel_len_sym, "Attention.flash_gqa sel_idx length must be >= 1"}]
                else
                  list
                end
              end)
              |> Enum.flat_map(fn {dim_sym, msg} ->
                cond do
                  SymDim.static_int?(dim_sym) and dim_sym <= 0 ->
                    raise ArgumentError, "#{msg}, got #{dim_sym}"

                  SymDim.static_int?(dim_sym) or SymDim.always_positive?(dim_sym) or
                      SymDim.static_gte?(dim_sym, 1) ->
                    []

                  true ->
                    [{:gte, dim_sym, 1, msg}]
                end
              end)

            pos_guards =
              if has_pos? do
                pos_vals = Enum.map(entries, &elem(&1, 1))

                pos_sym =
                  if Enum.all?(pos_vals, &(&1 == pos0)) do
                    pos0
                  else
                    solve_int_or_raise!(pos_vals, points, "Attention.flash_gqa :pos")
                  end

                cond do
                  is_integer(pos_sym) and pos_sym < 0 ->
                    raise ArgumentError, "Attention.flash_gqa :pos must be >= 0, got #{pos_sym}"

                  is_integer(pos_sym) or SymDim.always_positive?(pos_sym) or
                      SymDim.static_gte?(pos_sym, 0) ->
                    []

                  true ->
                    [{:gte, pos_sym, 0, "Attention.flash_gqa :pos must be >= 0"}]
                end
              else
                []
              end

            dim_guards ++ pos_guards

          [{:block_sparse_select, pos0, bc_id, r} | rest_entries] ->
            has_pos? = is_integer(pos0)

            unless Enum.all?(rest_entries, fn
                     {:block_sparse_select, ep, ^bc_id, ^r} -> is_integer(ep) == has_pos?
                     _ -> false
                   end) do
              raise ArgumentError,
                    "dynamic compilation failed: builtin :pos check target changed across probe shapes"
            end

            {_b, cap_sym, _d} = Map.fetch!(sym_nodes, bc_id).shape

            cap_guards =
              cond do
                SymDim.static_int?(cap_sym) and cap_sym < r ->
                  raise ArgumentError,
                        "Attention.block_sparse_select/5 cache capacity must be >= compress_ratio (#{r}), got #{cap_sym}"

                SymDim.static_int?(cap_sym) ->
                  []

                true ->
                  [
                    {:gte, cap_sym, r,
                     "Attention.block_sparse_select/5 cache capacity must be >= compress_ratio (#{r})"}
                  ]
              end

            pos_guards =
              if has_pos? do
                pos_vals = Enum.map(entries, &elem(&1, 1))

                pos_sym =
                  if Enum.all?(pos_vals, &(&1 == pos0)) do
                    pos0
                  else
                    solve_int_or_raise!(pos_vals, points, "Attention.block_sparse_select :pos")
                  end

                cond do
                  is_integer(pos_sym) and pos_sym < 0 ->
                    raise ArgumentError,
                          "Attention.block_sparse_select :pos must be >= 0, got #{pos_sym}"

                  is_integer(pos_sym) or SymDim.always_positive?(pos_sym) or
                      SymDim.static_gte?(pos_sym, 0) ->
                    []

                  true ->
                    [{:gte, pos_sym, 0, "Attention.block_sparse_select :pos must be >= 0"}]
                end
              else
                []
              end

            cap_guards ++ pos_guards
        end
      end)
    end
  end

  defp unify_order_list(order, dags, points, nodes_acc, guards_acc, schema) do
    Enum.reduce(order, {nodes_acc, guards_acc}, fn nid, {n_acc, g_acc} ->
      probe_nodes = Enum.map(dags, &Map.fetch!(&1.nodes, nid))
      base = hd(probe_nodes)

      case base.op do
        :cond ->
          {clauses_u, else_u, n_acc, g_acc} =
            if base.output_index == 0 do
              {clauses_rev, {na1, ga1}} =
                base.clauses
                |> Enum.with_index()
                |> Enum.reduce({[], {n_acc, g_acc}}, fn {c, ci}, {c_acc, {na, ga}} ->
                  pred_subs = Enum.map(probe_nodes, &Enum.at(&1.clauses, ci).pred_sub)
                  branch_subs = Enum.map(probe_nodes, &Enum.at(&1.clauses, ci).branch_sub)

                  {pred_u, na, ga} =
                    unify_subgraph(c.pred_sub, pred_subs, dags, points, na, ga, schema)

                  {branch_u, na, ga} =
                    unify_subgraph(c.branch_sub, branch_subs, dags, points, na, ga, schema)

                  {[%{c | pred_sub: pred_u, branch_sub: branch_u} | c_acc], {na, ga}}
                end)

              else_subs = Enum.map(probe_nodes, & &1.else_sub)

              {else_u, na2, ga2} =
                unify_subgraph(base.else_sub, else_subs, dags, points, na1, ga1, schema)

              {Enum.reverse(clauses_rev), else_u, na2, ga2}
            else
              first = Map.fetch!(n_acc, hd(base.output_ids))
              {first.clauses, first.else_sub, n_acc, g_acc}
            end

          out_shape =
            Map.fetch!(n_acc, Enum.at(else_u.output_ids, base.output_index)).shape

          sym_node = %{base | clauses: clauses_u, else_sub: else_u, shape: out_shape}
          verify_node_shape!(sym_node, probe_nodes, points)
          {Map.put(n_acc, nid, sym_node), g_acc}

        :while ->
          {cond_u, body_u, n_acc, g_acc} =
            if base.output_index == 0 do
              n_acc =
                Enum.zip(base.state_ids, base.init_ids)
                |> Enum.reduce(n_acc, fn {sid, init_id}, na ->
                  s_probe = Enum.map(dags, &Map.fetch!(&1.nodes, sid))
                  s_base = hd(s_probe)
                  init_shape = Map.fetch!(na, init_id).shape
                  sym_s = %{s_base | shape: init_shape}
                  verify_node_shape!(sym_s, s_probe, points)
                  Map.put(na, sid, sym_s)
                end)

              cond_subs = Enum.map(probe_nodes, & &1.cond_sub)
              body_subs = Enum.map(probe_nodes, & &1.body_sub)

              {cond_u, na1, ga1} =
                unify_subgraph(base.cond_sub, cond_subs, dags, points, n_acc, g_acc, schema)

              {body_u, na2, ga2} =
                unify_subgraph(base.body_sub, body_subs, dags, points, na1, ga1, schema)

              {cond_u, body_u, na2, ga2}
            else
              first = Map.fetch!(n_acc, hd(base.output_ids))
              {first.cond_sub, first.body_sub, n_acc, g_acc}
            end

          out_shape = Map.fetch!(n_acc, Enum.at(base.init_ids, base.output_index)).shape
          sym_node = %{base | cond_sub: cond_u, body_sub: body_u, shape: out_shape}
          verify_node_shape!(sym_node, probe_nodes, points)
          {Map.put(n_acc, nid, sym_node), g_acc}

        _ ->
          {sym_node, new_guards} = unify_node(probe_nodes, points, n_acc, schema)
          verify_node_shape!(sym_node, probe_nodes, points)
          {Map.put(n_acc, nid, sym_node), Enum.reverse(new_guards, g_acc)}
      end
    end)
  end

  defp unify_subgraph(base_sub, probe_subs, dags, points, n_acc, g_acc, schema) do
    {na, ga} = unify_order_list(base_sub.order, dags, points, n_acc, g_acc, schema)
    sub_arena = build_builtin_arena_guards!(probe_subs, na)
    sub_pos = build_builtin_pos_guards!(probe_subs, points, na)
    sub_guards = Enum.uniq(sub_arena ++ sub_pos)

    updated_sub =
      if sub_guards == [] do
        base_sub
      else
        Map.put(base_sub, :domain_guards, sub_guards)
      end

    {updated_sub, na, ga}
  end

  defp check_probe_linalg_aspect_straddle!(dags) do
    per_dag = Enum.map(dags, &collect_probe_linalg_aspects/1)

    case per_dag do
      [first | rest] when first != [] ->
        min_len = Enum.min(Enum.map(per_dag, &length/1))

        if min_len > 0 do
          Enum.each(0..(min_len - 1)//1, fn idx ->
            entries = Enum.map([first | rest], &Enum.at(&1, idx))
            {op, _, _} = hd(entries)

            if Enum.all?(entries, fn {e_op, _, _} -> e_op == op end) do
              diffs = Enum.map(entries, fn {_, m, n} -> m - n end)

              if Enum.any?(diffs, &(&1 > 0)) and Enum.any?(diffs, &(&1 < 0)) do
                {m_bound, n_bound} = infer_straddle_const_bounds(entries)
                throw({:dfm_linalg_aspect_straddle, op, m_bound, n_bound})
              end
            end
          end)
        end

      _ ->
        :ok
    end
  end

  defp infer_straddle_const_bounds(entries) do
    ms = Enum.map(entries, &elem(&1, 1))
    ns = Enum.map(entries, &elem(&1, 2))

    m_bound =
      case Enum.uniq(ms) do
        [c] -> c
        _ -> 0
      end

    n_bound =
      case Enum.uniq(ns) do
        [c] -> c
        _ -> 0
      end

    {m_bound, n_bound}
  end

  defp collect_probe_linalg_aspects(dag) do
    collect_order_linalg_aspects(dag.order, dag.nodes)
  end

  defp collect_order_linalg_aspects(order, nodes) do
    Enum.flat_map(order, fn nid ->
      node = Map.fetch!(nodes, nid)

      case node.op do
        op when op in [:qr, :svd] ->
          if Map.get(node, :output_index, 0) == 0 and
               (op == :svd or Map.get(node, :mode, :reduced) == :reduced) do
            [in_id] = node.args
            in_shape = Map.fetch!(nodes, in_id).shape
            rank = tuple_size(in_shape)

            if rank >= 2 do
              [{op, elem(in_shape, rank - 2), elem(in_shape, rank - 1)}]
            else
              []
            end
          else
            []
          end

        :cond when node.output_index == 0 ->
          subs =
            Enum.flat_map(node.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++
              [node.else_sub]

          Enum.flat_map(subs, &collect_order_linalg_aspects(&1.order, nodes))

        :while when node.output_index == 0 ->
          Enum.flat_map(
            [node.cond_sub, node.body_sub],
            &collect_order_linalg_aspects(&1.order, nodes)
          )

        _ ->
          []
      end
    end)
  end

  defp verify_structural_equivalence!(dag_base, rest_dags) do
    output_id_set = MapSet.new(dag_base.output_ids)
    base_output_sig = template_structure_signature(dag_base.output_template)

    Enum.each(rest_dags, fn dag ->
      if dag.order != dag_base.order or dag.output_ids != dag_base.output_ids or
           length(dag.inputs) != length(dag_base.inputs) or
           template_structure_signature(dag.output_template) !== base_output_sig do
        raise ArgumentError,
              "dynamic compilation failed: computation graph structure changed across probe shapes " <>
                "(host Elixir control flow such as if/case/cond cannot depend on dynamic dimensions)"
      end

      verify_order_equivalence!(dag_base.order, dag_base, dag, output_id_set)

      Enum.zip(dag_base.inputs, dag.inputs)
      |> Enum.each(fn {ib, io} ->
        if ib.kind != io.kind or ib.param_idx != io.param_idx or ib.type != io.type or
             Map.get(ib, :donatable?, false) != Map.get(io, :donatable?, false) do
          raise ArgumentError,
                "dynamic compilation failed: input slot signature changed across probe shapes"
        end

        if ib.kind == :embedded and (ib.shape != io.shape or ib.binary != io.binary) do
          raise ArgumentError,
                "dynamic compilation failed: closure-captured tensor changed across probe shapes; " <>
                  "pass dynamic tensors as explicit function arguments instead"
        end
      end)
    end)
  end

  defp verify_order_equivalence!(order, dag_base, dag, output_id_set) do
    Enum.each(order, fn nid ->
      nb = Map.fetch!(dag_base.nodes, nid)
      no = Map.fetch!(dag.nodes, nid)

      same_type? =
        nb.type == no.type or
          (nb.op == :constant and no.op == :constant and
             not MapSet.member?(output_id_set, nid) and
             integer_type?(nb.type) and integer_type?(no.type))

      if nb.op != no.op or not same_type? or nb.args != no.args or
           tuple_size(nb.shape) != tuple_size(no.shape) do
        raise ArgumentError,
              "dynamic compilation failed at node #{nid}: op/type/rank changed across probe shapes " <>
                "(#{inspect(nb.op)}/#{inspect(nb.type)} vs #{inspect(no.op)}/#{inspect(no.type)})"
      end

      verify_static_node_attrs!(nb, no)

      case nb.op do
        :cond when nb.output_index == 0 ->
          if length(nb.clauses) != length(no.clauses) do
            raise ArgumentError,
                  "dynamic compilation failed at cond node #{nid}: clause count changed across probe shapes"
          end

          sub_pairs =
            [
              {nb.else_sub, no.else_sub}
              | Enum.zip(nb.clauses, no.clauses)
                |> Enum.flat_map(fn {cb, co} ->
                  [{cb.pred_sub, co.pred_sub}, {cb.branch_sub, co.branch_sub}]
                end)
            ]

          Enum.each(sub_pairs, fn {sb, so} ->
            verify_subgraph_equivalence!(sb, so, dag_base, dag, output_id_set)
          end)

        :while when nb.output_index == 0 ->
          if nb.state_ids != no.state_ids or nb.init_ids != no.init_ids do
            raise ArgumentError,
                  "dynamic compilation failed at while node #{nid}: loop state structure changed across probe shapes"
          end

          verify_subgraph_equivalence!(nb.cond_sub, no.cond_sub, dag_base, dag, output_id_set)
          verify_subgraph_equivalence!(nb.body_sub, no.body_sub, dag_base, dag, output_id_set)

        _ ->
          :ok
      end
    end)
  end

  defp verify_subgraph_equivalence!(sb, so, dag_base, dag, output_id_set) do
    if sb.order != so.order or sb.output_ids != so.output_ids or
         sb.external_ids != so.external_ids do
      raise ArgumentError,
            "dynamic compilation failed: control-flow subgraph structure changed across probe shapes"
    end

    verify_order_equivalence!(sb.order, dag_base, dag, output_id_set)
  end

  defp verify_static_node_attrs!(%{op: :custom_kernel, spec: sb}, %{op: :custom_kernel, spec: so}) do
    if builtin_static_signature(sb.builtin) != builtin_static_signature(so.builtin) do
      raise ArgumentError,
            "dynamic compilation failed: builtin custom kernel kind or static attributes varied across dynamic probe shapes " <>
              "(#{inspect(sb.builtin)} vs #{inspect(so.builtin)})"
    end

    if sb.gpu != so.gpu or sb.gpu_launch != so.gpu_launch or sb.cpu != so.cpu or
         sb.gpu_symbol != so.gpu_symbol or sb.cpu_symbol != so.cpu_symbol or
         sb.imports != so.imports do
      raise ArgumentError,
            "dynamic compilation failed: custom Mojo kernel source varies across dynamic probe shapes; " <>
              "pass runtime dimensions via :dynamic_args instead of string interpolation"
    end

    if is_nil(sb.grid_dim) != is_nil(so.grid_dim) or
         is_nil(sb.block_dim) != is_nil(so.block_dim) or
         is_nil(sb.shared_mem_bytes) != is_nil(so.shared_mem_bytes) or
         sb.scalar_count != so.scalar_count or sb.scalar_types != so.scalar_types or
         sb.in_place != so.in_place or sb.zero_outputs != so.zero_outputs do
      raise ArgumentError,
            "dynamic compilation failed: custom Mojo kernel static attributes " <>
              "(:grid_dim/:block_dim/:shared_mem_bytes presence, :scalars, :in_place, or :zero_outputs) varied across probe shapes"
    end

    if length(sb.dynamic_args) != length(so.dynamic_args) do
      raise ArgumentError,
            "dynamic compilation failed: custom Mojo kernel :dynamic_args arity changed across probe shapes"
    end
  end

  defp verify_static_node_attrs!(%{op: :io_call} = nb, %{op: :io_call} = no) do
    if nb.callback_spec !== no.callback_spec or
         template_structure_signature(nb.in_template) !==
           template_structure_signature(no.in_template) do
      raise ArgumentError,
            "dynamic compilation failed: io_call callback or input container structure changed across probe shapes"
    end
  end

  defp verify_static_node_attrs!(%{op: :runtime_call} = nb, %{op: :runtime_call} = no) do
    if nb.callback !== no.callback or nb.rc_opts !== no.rc_opts or
         template_structure_signature(nb.in_template) !==
           template_structure_signature(no.in_template) or
         template_structure_signature(nb.out_template) !==
           template_structure_signature(no.out_template) do
      raise ArgumentError,
            "dynamic compilation failed: runtime_call callback, options, or container structure changed across probe shapes"
    end
  end

  defp verify_static_node_attrs!(%{op: :top_k, k: kb}, %{op: :top_k, k: ko}) do
    if kb !== ko do
      raise ArgumentError,
            "dynamic compilation failed: attribute :k changed across probe shapes " <>
              "(#{inspect(kb)} vs #{inspect(ko)})"
    end
  end

  defp verify_static_node_attrs!(nb, no) do
    for key <- [
          :axes,
          :keep_axes,
          :tie_break,
          :padding_config,
          :window_dims,
          :strides,
          :padding,
          :window_dilations,
          :input_dilation,
          :kernel_dilation,
          :feature_group_size,
          :batch_group_size,
          :input_permutation,
          :kernel_permutation,
          :output_permutation,
          :direction,
          :lower,
          :left_side,
          :transform_a,
          :c1,
          :b1,
          :c2,
          :b2,
          :axis,
          :eps,
          :max_iter,
          :full_matrices?,
          :param_idx,
          :bits,
          :group_size,
          :mode,
          :x_mode,
          :sorted_indices,
          :scan_op,
          :reverse
        ] do
      if Map.get(nb, key) !== Map.get(no, key) do
        raise ArgumentError,
              "dynamic compilation failed: attribute #{inspect(key)} changed across probe shapes " <>
                "(#{inspect(Map.get(nb, key))} vs #{inspect(Map.get(no, key))})"
      end
    end
  end

  defp template_structure_signature(template) do
    {sig, _} =
      Composite.traverse(template, 0, fn %Nx.Tensor{type: t, shape: sh, names: ns}, idx ->
        {{:dfm_leaf, idx, t, tuple_size(sh), ns}, idx + 1}
      end)

    sig
  end

  defp unify_node([base | _] = probe_nodes, points, sym_nodes, schema) do
    case base.op do
      :parameter ->
        sym_shape = Map.fetch!(schema.param_sym_shapes, base.param_idx)
        {%{base | shape: sym_shape}, []}

      :embedded_tensor ->
        {base, []}

      :constant ->
        sym_shape = solve_shape_axes!(probe_nodes, points, :constant)
        vals = Enum.map(probe_nodes, & &1.value)

        if Enum.all?(vals, &(&1 == base.value)) do
          {%{base | shape: sym_shape}, axis_nonneg_guards(sym_shape)}
        else
          unified_type =
            if Enum.all?(probe_nodes, &(&1.type == base.type)),
              do: base.type,
              else: {:s, 64}

          case SymDim.solve_constant(vals, points, unified_type) do
            {:ok, const_spec} ->
              guards =
                case const_spec do
                  {:inv, _num, den_sym} ->
                    if SymDim.always_positive?(den_sym) do
                      []
                    else
                      [{:nonzero, den_sym, "symbolic constant divisor must be non-zero"}]
                    end

                  _ ->
                    []
                end

              sym_node =
                base
                |> Map.delete(:value)
                |> Map.put(:op, :sym_constant)
                |> Map.put(:const_spec, const_spec)
                |> Map.put(:shape, sym_shape)
                |> Map.put(:type, unified_type)

              {sym_node, guards ++ axis_nonneg_guards(sym_shape)}

            :error ->
              raise ArgumentError,
                    "dynamic compilation failed: constant value #{inspect(vals)} varies non-rationally " <>
                      "across dynamic probe points #{inspect(points)}"
          end
        end

      op when op in @unary_ops or op in [:as_type, :bitcast] ->
        [cid] = base.args
        sym_shape = Map.fetch!(sym_nodes, cid).shape
        {%{base | shape: sym_shape}, []}

      op when op in @binary_ops or op in [:select, :clip] ->
        sym_shape = propagate_elementwise_shape(base.args, probe_nodes, points, sym_nodes)
        {%{base | shape: sym_shape}, []}

      :squeeze ->
        [cid] = base.args
        child_axes = Tuple.to_list(Map.fetch!(sym_nodes, cid).shape)
        drop = MapSet.new(base.axes)

        out_axes =
          child_axes
          |> Enum.with_index()
          |> Enum.reject(fn {_d, ax} -> MapSet.member?(drop, ax) end)
          |> Enum.map(&elem(&1, 0))

        {%{base | shape: List.to_tuple(out_axes)}, []}

      :transpose ->
        [cid] = base.args
        child_shape = Map.fetch!(sym_nodes, cid).shape
        out_shape = base.axes |> Enum.map(&elem(child_shape, &1)) |> List.to_tuple()
        {%{base | shape: out_shape}, []}

      op when op in @reduce_ops or op in [:argmax, :argmin, :custom_reduce] ->
        [cid | _] = base.args
        child_shape = Map.fetch!(sym_nodes, cid).shape
        red_set = MapSet.new(base.axes)

        out_axes =
          child_shape
          |> Tuple.to_list()
          |> Enum.with_index()
          |> Enum.flat_map(fn {d, ax} ->
            cond do
              MapSet.member?(red_set, ax) and base.keep_axes -> [1]
              MapSet.member?(red_set, ax) -> []
              true -> [d]
            end
          end)

        {%{base | shape: List.to_tuple(out_axes)}, []}

      op
      when op in [
             :window_sum,
             :window_product,
             :window_max,
             :window_min,
             :custom_window_reduce
           ] ->
        [cid | _] = base.args
        in_shape = Map.fetch!(sym_nodes, cid).shape
        out_shape = solve_shape_axes!(probe_nodes, points, op)
        stride_guards = window_stride_nonneg_guards(op, in_shape, out_shape, base)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape) ++ stride_guards}

      op
      when op in [:window_scatter_max, :window_scatter_min, :sort, :argsort, :cumulative_scan] ->
        [cid | _] = base.args
        sym_shape = Map.fetch!(sym_nodes, cid).shape
        {%{base | shape: sym_shape}, []}

      :conv ->
        [iid, kid] = base.args
        in_shape = Map.fetch!(sym_nodes, iid).shape
        ker_shape = Map.fetch!(sym_nodes, kid).shape
        out_shape = solve_shape_axes!(probe_nodes, points, :conv)
        stride_guards = conv_stride_nonneg_guards(in_shape, ker_shape, out_shape, base)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape) ++ stride_guards}

      :triangular_solve ->
        [_aid, bid] = base.args
        sym_shape = Map.fetch!(sym_nodes, bid).shape
        {%{base | shape: sym_shape}, []}

      op when op in [:fft, :ifft] ->
        out_shape = solve_shape_axes!(probe_nodes, points, op)
        fft_len = elem(out_shape, base.axis)
        {%{base | shape: out_shape, fft_length: fft_len}, axis_nonneg_guards(out_shape)}

      op when op in [:qr, :svd] ->
        [in_id] = base.args
        in_shape = Map.fetch!(sym_nodes, in_id).shape
        rank = tuple_size(in_shape)

        reduced_aspect? =
          rank >= 2 and (op == :svd or Map.get(base, :mode, :reduced) == :reduced)

        if reduced_aspect? do
          m = elem(in_shape, rank - 2)
          n = elem(in_shape, rank - 1)

          if linalg_aspect_straddles?(m, n, points) do
            throw({:dfm_linalg_aspect_straddle, op, m, n})
          end
        end

        out_shape = solve_shape_axes!(probe_nodes, points, op)

        aspect_guards =
          if reduced_aspect? and Map.get(base, :output_index, 0) == 0 do
            m = elem(in_shape, rank - 2)
            n = elem(in_shape, rank - 1)
            label = if op == :svd, do: "SVD", else: "QR reduced"
            linalg_aspect_guards(m, n, points, label)
          else
            []
          end

        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape) ++ aspect_guards}

      op
      when op in [
             :eigh,
             :cholesky,
             :lu,
             :solve,
             :determinant,
             :quant_quantize,
             :quant_dequantize
           ] ->
        out_shape = solve_shape_axes!(probe_nodes, points, op)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :top_k ->
        out_shape = solve_shape_axes!(probe_nodes, points, :top_k)

        topk_guards =
          if base.output_index == 0 do
            in_shape = Map.fetch!(sym_nodes, hd(base.args)).shape
            last_dim = elem(in_shape, tuple_size(in_shape) - 1)

            if SymDim.static_int?(last_dim) do
              []
            else
              [{:gte, last_dim, base.k, "top_k last axis size must be >= k (#{base.k})"}]
            end
          else
            []
          end

        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape) ++ topk_guards}

      :quant_matmul ->
        out_shape = solve_shape_axes!(probe_nodes, points, :quant_matmul)
        [x_id | _] = base.args
        x_shape = Map.fetch!(sym_nodes, x_id).shape
        k_dim = elem(x_shape, tuple_size(x_shape) - 1)
        n_dim = elem(out_shape, tuple_size(out_shape) - 1)
        {%{base | shape: out_shape, n: n_dim, k: k_dim}, axis_nonneg_guards(out_shape)}

      :gather_quant_matmul ->
        out_shape = solve_shape_axes!(probe_nodes, points, :gather_quant_matmul)
        [x_id, _packed_id, scales_id, rhs_id | _] = base.args
        x_shape = Map.fetch!(sym_nodes, x_id).shape
        scales_shape = Map.fetch!(sym_nodes, scales_id).shape
        rhs_shape = Map.fetch!(sym_nodes, rhs_id).shape
        e_dim = elem(scales_shape, 0)
        n_dim = elem(out_shape, tuple_size(out_shape) - 1)
        k_dim = elem(x_shape, tuple_size(x_shape) - 1)

        m_lhs =
          x_shape
          |> Tuple.to_list()
          |> Enum.drop(-1)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        t_dim =
          case base.x_mode do
            :broadcast_t -> elem(rhs_shape, tuple_size(rhs_shape) - 1)
            _ -> 1
          end

        {%{base | shape: out_shape, e: e_dim, n: n_dim, k: k_dim, m_lhs: m_lhs, t_dim: t_dim},
         axis_nonneg_guards(out_shape)}

      :reverse ->
        [cid] = base.args
        sym_shape = Map.fetch!(sym_nodes, cid).shape
        {%{base | shape: sym_shape}, []}

      :pad ->
        [cid, _pid] = base.args
        in_shape = Map.fetch!(sym_nodes, cid).shape

        out_axes =
          in_shape
          |> Tuple.to_list()
          |> Enum.zip(base.padding_config)
          |> Enum.map(fn {d, {low, high, interior}} ->
            if SymDim.static_eq?(d, 0) do
              max(0, low + high)
            else
              d
              |> SymDim.mul(interior + 1)
              |> SymDim.add(low + high - interior)
            end
          end)

        out_shape = List.to_tuple(out_axes)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :put_slice ->
        [tid, slid | _] = base.args
        sym_shape = Map.fetch!(sym_nodes, tid).shape
        slice_shape = Map.fetch!(sym_nodes, slid).shape
        rank = length(base.starts)

        unified_starts =
          Enum.map(0..(rank - 1)//1, fn ax ->
            case Enum.at(base.starts, ax) do
              {:static, _} ->
                start_vals =
                  Enum.map(probe_nodes, fn pn ->
                    case Enum.at(pn.starts, ax) do
                      {:static, v} ->
                        v

                      other ->
                        raise ArgumentError,
                              "dynamic compilation failed: put_slice start variant on axis #{ax} changed across probe shapes (expected {:static, _}, got #{inspect(other)})"
                    end
                  end)

                {:static,
                 solve_int_or_raise!(start_vals, points, "put_slice start on axis #{ax}")}

              {:dynamic, sid} ->
                Enum.each(probe_nodes, fn pn ->
                  case Enum.at(pn.starts, ax) do
                    {:dynamic, ^sid} ->
                      :ok

                    other ->
                      raise ArgumentError,
                            "dynamic compilation failed: put_slice start on axis #{ax} changed across probe shapes (expected {:dynamic, #{inspect(sid)}}, got #{inspect(other)})"
                  end
                end)

                {:dynamic, sid}
            end
          end)

        bounds_guards =
          Enum.flat_map(0..(rank - 1)//1, fn ax ->
            tgt_ax = elem(sym_shape, ax)
            sl_ax = elem(slice_shape, ax)

            cond do
              tgt_ax == sl_ax ->
                []

              polynomial?(tgt_ax) and polynomial?(sl_ax) ->
                diff = SymDim.sub(tgt_ax, sl_ax)

                if is_integer(diff) and diff >= 0 do
                  []
                else
                  [
                    {:lte, sl_ax, tgt_ax,
                     "put_slice slice axis #{ax} must be <= target axis #{ax}"}
                  ]
                end

              true ->
                [{:lte, sl_ax, tgt_ax, "put_slice slice axis #{ax} must be <= target axis #{ax}"}]
            end
          end)

        {%{base | shape: sym_shape, starts: unified_starts}, bounds_guards}

      :gather ->
        [cid, iid] = base.args
        in_dims = Tuple.to_list(Map.fetch!(sym_nodes, cid).shape)
        idx_dims = Tuple.to_list(Map.fetch!(sym_nodes, iid).shape)
        batch_dims = Enum.drop(idx_dims, -1)
        rem_axes = Enum.to_list(0..(length(in_dims) - 1)//1) -- base.axes
        rem_dims = Enum.map(rem_axes, &Enum.at(in_dims, &1))
        {%{base | shape: List.to_tuple(batch_dims ++ rem_dims)}, []}

      op when op in [:indexed_add, :indexed_put] ->
        [tid | _] = base.args
        sym_shape = Map.fetch!(sym_nodes, tid).shape
        {%{base | shape: sym_shape}, []}

      :dot ->
        [lid, rid] = base.args
        l_dims = Tuple.to_list(Map.fetch!(sym_nodes, lid).shape)
        r_dims = Tuple.to_list(Map.fetch!(sym_nodes, rid).shape)

        free1 = Enum.to_list(0..(length(l_dims) - 1)//1) -- (base.b1 ++ base.c1)
        free2 = Enum.to_list(0..(length(r_dims) - 1)//1) -- (base.b2 ++ base.c2)

        batch_dims = Enum.map(base.b1, &Enum.at(l_dims, &1))
        f1_dims = Enum.map(free1, &Enum.at(l_dims, &1))
        f2_dims = Enum.map(free2, &Enum.at(r_dims, &1))

        out_shape = List.to_tuple(batch_dims ++ f1_dims ++ f2_dims)

        eq_guards =
          (Enum.zip(base.b1, base.b2) ++ Enum.zip(base.c1, base.c2))
          |> Enum.flat_map(fn {a1, a2} ->
            d1 = Enum.at(l_dims, a1)
            d2 = Enum.at(r_dims, a2)
            if d1 == d2, do: [], else: [{:eq, d1, d2, "dot contracting/batch axes must match"}]
          end)

        {%{base | shape: out_shape}, eq_guards}

      :concatenate ->
        axis = base.axis
        child_shapes = Enum.map(base.args, &Map.fetch!(sym_nodes, &1).shape)
        [first_shape | _] = child_shapes

        summed_ax =
          Enum.reduce(child_shapes, 0, fn sh, acc ->
            SymDim.add(acc, elem(sh, axis))
          end)

        out_shape = put_elem(first_shape, axis, summed_ax)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :reshape ->
        [cid] = base.args
        in_shape = Map.fetch!(sym_nodes, cid).shape
        in_size = SymDim.shape_size(in_shape)
        {out_shape, size_guards} = unify_reshape_shape!(in_size, probe_nodes, points)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape) ++ size_guards}

      :broadcast ->
        [cid] = base.args
        child_shape = Map.fetch!(sym_nodes, cid).shape
        out_shape = unify_broadcast_shape!(child_shape, base.axes, probe_nodes, points)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      op when op in [:iota, :eye] ->
        out_shape = solve_shape_axes!(probe_nodes, points, op)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :slice ->
        [cid | _dyn_ids] = base.args
        in_shape = Map.fetch!(sym_nodes, cid).shape
        rank = tuple_size(in_shape)

        {starts, lengths, strides, out_axes, slice_guards} =
          Enum.reduce(0..(rank - 1)//1, {[], [], [], [], []}, fn ax,
                                                                 {st_a, len_a, str_a, out_a, g_a} ->
            base_start = Enum.at(base.starts, ax)
            len_vals = Enum.map(probe_nodes, &Enum.at(&1.lengths, ax))
            stride_vals = Enum.map(probe_nodes, &Enum.at(&1.strides, ax))

            len_sym = solve_int_or_raise!(len_vals, points, "slice length on axis #{ax}")
            stride_sym = solve_int_or_raise!(stride_vals, points, "slice stride on axis #{ax}")

            unless SymDim.static_int?(stride_sym) and stride_sym >= 1 do
              raise ArgumentError,
                    "dynamic compilation requires positive static integer slice strides, got #{inspect(stride_sym)}"
            end

            out_ax = SymDim.ceil_div(len_sym, stride_sym)
            in_ax = elem(in_shape, ax)

            {start_spec, guards} =
              case base_start do
                {:static, _} ->
                  start_vals =
                    Enum.map(probe_nodes, fn pn ->
                      case Enum.at(pn.starts, ax) do
                        {:static, v} ->
                          v

                        other ->
                          raise ArgumentError,
                                "dynamic compilation failed: slice start variant on axis #{ax} changed across probe shapes (expected {:static, _}, got #{inspect(other)})"
                      end
                    end)

                  start_sym = solve_int_or_raise!(start_vals, points, "slice start on axis #{ax}")

                  gs =
                    [
                      if(
                        not SymDim.always_positive?(start_sym) and
                          not SymDim.static_gte?(start_sym, 0),
                        do: {:gte, start_sym, 0, "slice start on axis #{ax} must be >= 0"}
                      ),
                      if(
                        not SymDim.always_positive?(len_sym) and
                          not SymDim.static_gte?(len_sym, 0),
                        do: {:gte, len_sym, 0, "slice length on axis #{ax} must be >= 0"}
                      ),
                      slice_upper_guard(start_sym, len_sym, in_ax, ax)
                    ]
                    |> Enum.reject(&is_nil/1)

                  {{:static, start_sym}, gs}

                {:clamped_static, _} ->
                  start_vals =
                    Enum.map(probe_nodes, fn pn ->
                      case Enum.at(pn.starts, ax) do
                        {:clamped_static, v} ->
                          v

                        other ->
                          raise ArgumentError,
                                "dynamic compilation failed: slice start variant on axis #{ax} changed across probe shapes (expected {:clamped_static, _}, got #{inspect(other)})"
                      end
                    end)

                  start_sym = solve_int_or_raise!(start_vals, points, "slice start on axis #{ax}")

                  gs =
                    [
                      if(
                        not SymDim.always_positive?(len_sym) and
                          not SymDim.static_gte?(len_sym, 0),
                        do: {:gte, len_sym, 0, "slice length on axis #{ax} must be >= 0"}
                      ),
                      slice_upper_guard(0, len_sym, in_ax, ax)
                    ]
                    |> Enum.reject(&is_nil/1)

                  {{:clamped_static, start_sym}, gs}

                {:dynamic, sid} ->
                  Enum.each(probe_nodes, fn pn ->
                    case Enum.at(pn.starts, ax) do
                      {:dynamic, ^sid} ->
                        :ok

                      other ->
                        raise ArgumentError,
                              "dynamic compilation failed: slice start on axis #{ax} changed across probe shapes (expected {:dynamic, #{inspect(sid)}}, got #{inspect(other)})"
                    end
                  end)

                  gs =
                    [
                      if(
                        not SymDim.always_positive?(len_sym) and
                          not SymDim.static_gte?(len_sym, 0),
                        do: {:gte, len_sym, 0, "slice length on axis #{ax} must be >= 0"}
                      ),
                      slice_upper_guard(0, len_sym, in_ax, ax)
                    ]
                    |> Enum.reject(&is_nil/1)

                  {{:dynamic, sid}, gs}
              end

            {[start_spec | st_a], [len_sym | len_a], [stride_sym | str_a], [out_ax | out_a],
             Enum.reverse(guards, g_a)}
          end)

        sym_node = %{
          base
          | starts: Enum.reverse(starts),
            lengths: Enum.reverse(lengths),
            strides: Enum.reverse(strides),
            shape: out_axes |> Enum.reverse() |> List.to_tuple()
        }

        {sym_node, Enum.reverse(slice_guards)}

      :custom_kernel ->
        out_shape = solve_shape_axes!(probe_nodes, points, :custom_kernel)

        sym_spec =
          if base.output_index == 0 do
            unify_custom_spec(base, probe_nodes, points, sym_nodes, out_shape)
          else
            primary_id = hd(base.output_ids)
            Map.fetch!(sym_nodes, primary_id).spec
          end

        smem_guards =
          if base.output_index == 0 and sym_spec.shared_mem_bytes != nil and
               not SymDim.static_int?(sym_spec.shared_mem_bytes) and
               not SymDim.always_positive?(sym_spec.shared_mem_bytes) do
            [{:gte, sym_spec.shared_mem_bytes, 0, "custom kernel :shared_mem_bytes must be >= 0"}]
          else
            []
          end

        {%{base | shape: out_shape, spec: sym_spec}, axis_nonneg_guards(out_shape) ++ smem_guards}

      :io_call ->
        in_id = Enum.at(base.args, base.output_index)
        sym_shape = Map.fetch!(sym_nodes, in_id).shape
        {%{base | shape: sym_shape}, []}

      :runtime_call ->
        out_shape = solve_shape_axes!(probe_nodes, points, :runtime_call)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}
    end
  end

  defp builtin_static_signature({kind, %{has_pos_buf?: false, pos_static: pos} = attrs})
       when kind in [:qkv_post_ex, :flash_gqa, :key_compress_append, :block_sparse_select] and
              is_integer(pos) do
    {kind, Map.delete(attrs, :pos_static)}
  end

  defp builtin_static_signature(builtin), do: builtin

  defp propagate_elementwise_shape(arg_ids, probe_nodes, points, sym_nodes) do
    non_const =
      Enum.find_value(arg_ids, fn aid ->
        node = Map.fetch!(sym_nodes, aid)
        if node.op not in [:constant, :sym_constant], do: node.shape, else: nil
      end)

    case non_const do
      nil -> solve_shape_axes!(probe_nodes, points, :elementwise)
      shape -> shape
    end
  end

  defp unify_reshape_shape!(in_size, probe_nodes, points) do
    rank = tuple_size(hd(probe_nodes).shape)

    axis_lists =
      for ax <- 0..(rank - 1)//1 do
        Enum.map(probe_nodes, &elem(&1.shape, ax))
      end

    varying =
      axis_lists
      |> Enum.with_index()
      |> Enum.filter(fn {[v0 | rest], _ax} -> Enum.any?(rest, &(&1 != v0)) end)

    case varying do
      [] ->
        out_shape = hd(probe_nodes).shape
        {out_shape, check_reshape_size!(out_shape, in_size, points)}

      [{_vals, dyn_ax}] ->
        static_prod =
          axis_lists
          |> Enum.with_index()
          |> Enum.reduce(1, fn
            {_vals, ^dyn_ax}, acc -> acc
            {[v0 | _], _ax}, acc -> acc * v0
          end)

        case SymDim.div_exact(in_size, static_prod) do
          {:ok, dyn_sym} ->
            out_shape =
              axis_lists
              |> Enum.with_index()
              |> Enum.map(fn
                {_vals, ^dyn_ax} -> dyn_sym
                {[v0 | _], _ax} -> v0
              end)
              |> List.to_tuple()

            {out_shape, []}

          :error ->
            solve_multi_dyn_reshape!(in_size, axis_lists, points)
        end

      _multiple ->
        solve_multi_dyn_reshape!(in_size, axis_lists, points)
    end
  end

  defp solve_multi_dyn_reshape!(in_size, axis_lists, points) do
    out_shape =
      axis_lists
      |> Enum.with_index()
      |> Enum.map(fn {vals, ax} ->
        solve_int_or_raise!(vals, points, "reshape axis #{ax}")
      end)
      |> List.to_tuple()

    {out_shape, check_reshape_size!(out_shape, in_size, points)}
  end

  defp check_reshape_size!(out_shape, in_size, points) do
    out_size = SymDim.shape_size(out_shape)

    cond do
      out_size == in_size ->
        []

      polynomial?(out_size) and polynomial?(in_size) ->
        raise ArgumentError,
              "dynamic compilation failed: reshape output element count #{inspect(out_size)} " <>
                "does not match input element count #{inspect(in_size)}"

      nonpoly_reshape_identity?(in_size, out_size, points) ->
        [{:eq, in_size, out_size, "reshape input element count must equal output element count"}]

      true ->
        raise ArgumentError,
              "dynamic compilation failed: reshape output element count #{inspect(out_size)} " <>
                "does not match input element count #{inspect(in_size)}"
    end
  end

  defp nonpoly_reshape_identity?(in_size, out_size, points) do
    Enum.all?(points, fn pt -> eval_size_eq?(in_size, out_size, pt) end) and
      nonpoly_extra_points(in_size, out_size, points)
      |> Enum.all?(fn pt -> eval_size_eq?(in_size, out_size, pt) end)
  end

  defp eval_size_eq?(a, b, pt) do
    try do
      SymDim.eval(a, pt) == SymDim.eval(b, pt)
    rescue
      ArithmeticError -> false
    end
  end

  defp nonpoly_extra_points(in_size, out_size, [base | _]) do
    k = tuple_size(base)
    dens = (collect_div_dens(in_size) ++ collect_div_dens(out_size)) |> Enum.uniq()

    for ax <- 0..(k - 1)//1,
        v <-
          Enum.flat_map(dens, fn d -> [elem(base, ax) + d, elem(base, ax) + d + 1] end) ++
            [1_000_003, 1_000_004] do
      put_elem(base, ax, v)
    end
  end

  defp collect_div_dens(%SymDim.Div{num: num, den: den}) when is_integer(den) and den > 0 do
    [den | collect_div_dens(num)]
  end

  defp collect_div_dens(%SymDim.Sum{parts: parts}), do: Enum.flat_map(parts, &collect_div_dens/1)
  defp collect_div_dens(%SymDim.Prod{factors: fs}), do: Enum.flat_map(fs, &collect_div_dens/1)
  defp collect_div_dens(%SymDim.Max1{expr: e}), do: collect_div_dens(e)
  defp collect_div_dens(%SymDim.Align{expr: e}), do: collect_div_dens(e)
  defp collect_div_dens(_), do: []

  defp unify_broadcast_shape!(child_shape, axes, probe_nodes, points) do
    rank = tuple_size(hd(probe_nodes).shape)

    out_to_src =
      axes
      |> Enum.with_index()
      |> Map.new(fn {out_ax, src_ax} -> {out_ax, src_ax} end)

    for ax <- 0..(rank - 1)//1 do
      vals = Enum.map(probe_nodes, &elem(&1.shape, ax))

      case Map.fetch(out_to_src, ax) do
        {:ok, src_ax} ->
          src_dim = elem(child_shape, src_ax)

          if SymDim.static_eq?(src_dim, 1) do
            solve_int_or_raise!(vals, points, "broadcast axis #{ax}")
          else
            src_dim
          end

        :error ->
          solve_int_or_raise!(vals, points, "broadcast axis #{ax}")
      end
    end
    |> List.to_tuple()
  end

  defp unify_custom_spec(base, probe_nodes, points, sym_nodes, out_shape) do
    %CustomKernel{} = spec = base.spec
    specs = Enum.map(probe_nodes, & &1.spec)

    sym_dyn_args =
      if spec.dynamic_args == [] do
        []
      else
        0..(length(spec.dynamic_args) - 1)//1
        |> Enum.map(fn i ->
          vals = Enum.map(specs, &Enum.at(&1.dynamic_args, i))
          solve_int_or_raise!(vals, points, "custom kernel :dynamic_args[#{i}]")
        end)
      end

    in_shapes = Enum.map(base.args, &Map.fetch!(sym_nodes, &1).shape)

    out_shapes =
      case CustomKernel.flatten_output_templates(spec.output_template) do
        [_single] ->
          [out_shape]

        _multi ->
          specs
          |> Enum.map(&CustomKernel.flatten_output_templates(&1.output_template))
          |> Enum.zip()
          |> Enum.map(fn tmpl_tuple ->
            tmpl_tuple
            |> Tuple.to_list()
            |> solve_shape_axes!(points, :custom_kernel)
          end)
      end

    ceil_candidates =
      (sym_dyn_args ++
         Enum.map(in_shapes ++ out_shapes, &SymDim.shape_size/1) ++
         Enum.flat_map(in_shapes ++ out_shapes, &Tuple.to_list/1))
      |> Enum.reject(&SymDim.static_int?/1)
      |> Enum.uniq()

    block_x =
      case spec.block_dim do
        n when is_integer(n) and n > 0 -> n
        {x, _} when is_integer(x) and x > 0 -> x
        {x, _, _} when is_integer(x) and x > 0 -> x
        _ -> nil
      end

    sym_grid =
      if Enum.any?(specs, &(&1.grid_dim != nil)) do
        unify_launch_dim!(
          Enum.map(specs, & &1.grid_dim),
          points,
          ceil_candidates,
          block_x,
          :grid_dim
        )
      else
        nil
      end

    sym_block =
      if Enum.any?(specs, &(&1.block_dim != nil)) do
        unify_launch_dim!(
          Enum.map(specs, & &1.block_dim),
          points,
          ceil_candidates,
          nil,
          :block_dim
        )
      else
        nil
      end

    sym_shared_mem =
      if spec.shared_mem_bytes != nil do
        vals = Enum.map(specs, & &1.shared_mem_bytes)

        if Enum.all?(vals, &(&1 == spec.shared_mem_bytes)) do
          spec.shared_mem_bytes
        else
          solve_int_or_raise!(vals, points, "custom kernel :shared_mem_bytes")
        end
      else
        nil
      end

    sym_builtin =
      case spec.builtin do
        {kind, %{has_pos_buf?: false, pos_static: pos0} = attrs}
        when kind in [:qkv_post_ex, :flash_gqa, :key_compress_append, :block_sparse_select] and
               is_integer(pos0) ->
          pos_vals =
            Enum.map(specs, fn s ->
              {^kind, %{pos_static: pv}} = s.builtin
              pv
            end)

          pos_sym =
            if Enum.all?(pos_vals, &(&1 == pos0)) do
              pos0
            else
              solve_int_or_raise!(pos_vals, points, "Attention.#{kind} :pos")
            end

          {kind, Map.put(attrs, :pos_static, pos_sym)}

        other ->
          other
      end

    %CustomKernel{
      spec
      | builtin: sym_builtin,
        dynamic_args: sym_dyn_args,
        grid_dim: sym_grid,
        block_dim: sym_block,
        shared_mem_bytes: sym_shared_mem
    }
  end

  defp unify_launch_dim!(dims, points, candidates, block_x, label) do
    case hd(dims) do
      {:ceil_div, _n, _d} ->
        unify_launch_dim_elem!(dims, points, candidates, block_x, label)

      t when is_tuple(t) ->
        rank = tuple_size(t)

        unless Enum.all?(dims, fn
                 {:ceil_div, _, _} -> false
                 d when is_tuple(d) -> tuple_size(d) == rank
                 _ -> false
               end) do
          raise ArgumentError,
                "custom kernel #{label} tuple rank changed across probe shapes (#{inspect(dims)})"
        end

        for ax <- 0..(rank - 1)//1 do
          vals = Enum.map(dims, &elem(&1, ax))
          unify_launch_dim_elem!(vals, points, candidates, block_x, "#{label}[#{ax}]")
        end
        |> List.to_tuple()

      _ ->
        unify_launch_dim_elem!(dims, points, candidates, block_x, label)
    end
  end

  defp unify_launch_dim_elem!(vals, points, candidates, block_x, label) do
    case hd(vals) do
      {:ceil_div, _n, d} when is_integer(d) and d > 0 ->
        unless Enum.all?(vals, &match?({:ceil_div, _, ^d}, &1)) do
          raise ArgumentError,
                "custom kernel #{label} :ceil_div divisor changed across probe shapes"
        end

        nums = Enum.map(vals, fn {:ceil_div, n, _} -> n end)
        sym_n = solve_int_or_raise!(nums, points, "custom kernel #{label} numerator")
        SymDim.ceil_div(sym_n, d)

      _ ->
        unless Enum.all?(vals, &is_integer/1) do
          raise ArgumentError,
                "custom kernel #{label} representation changed across probe shapes (#{inspect(vals)})"
        end

        case SymDim.solve_integer(vals, points) do
          {:ok, sym} ->
            sym

          :error ->
            found =
              if is_integer(block_x) and block_x > 0 do
                Enum.find_value(candidates, fn cand ->
                  expr = SymDim.ceil_div(cand, block_x)

                  if Enum.zip(vals, points)
                     |> Enum.all?(fn {v, pt} -> SymDim.eval(expr, pt) == v end) do
                    expr
                  end
                end)
              else
                nil
              end

            if found do
              found
            else
              raise ArgumentError,
                    "could not symbolically unify custom kernel #{label} from values #{inspect(vals)}; " <>
                      "pass {:ceil_div, count, block_dim} for dynamic grid dimensions"
            end
        end
    end
  end

  defp solve_shape_axes!(probe_nodes, points, op) do
    rank = tuple_size(hd(probe_nodes).shape)

    for ax <- 0..(rank - 1)//1 do
      vals = Enum.map(probe_nodes, &elem(&1.shape, ax))
      solve_int_or_raise!(vals, points, "#{inspect(op)} axis #{ax}")
    end
    |> List.to_tuple()
  end

  # Strided Nx window pooling uses truncated `div(eff_in - eff_win, stride) + 1`, which returns
  # 1 (not 0) when `-(stride - 1) <= eff_in - eff_win < 0`. Require `eff_in >= eff_win` whenever
  # a strided symbolic input produces a symbolic output axis so runtime never hits the mismatch.
  defp window_stride_nonneg_guards(op, in_shape, out_shape, node) do
    rank = tuple_size(out_shape)
    strides = Map.get(node, :strides, List.duplicate(1, rank))
    win_dims = Map.get(node, :window_dims, List.duplicate(1, rank))
    win_dils = Map.get(node, :window_dilations, List.duplicate(1, rank))
    padding = Map.get(node, :padding, List.duplicate({0, 0}, rank))

    Enum.flat_map(0..(rank - 1)//1, fn ax ->
      in_dim = elem(in_shape, ax)
      out_dim = elem(out_shape, ax)
      stride = Enum.at(strides, ax, 1)
      win_dim = Enum.at(win_dims, ax, 1)
      win_dil = Enum.at(win_dils, ax, 1)
      pad = Enum.at(padding, ax, {0, 0})

      case pad do
        {pad_lo, pad_hi}
        when not is_integer(in_dim) and not is_integer(out_dim) and is_integer(stride) and
               stride > 1 and is_integer(pad_lo) and is_integer(pad_hi) and
               is_integer(win_dim) and is_integer(win_dil) ->
          eff_win = (win_dim - 1) * win_dil + 1
          min_in = eff_win - pad_lo - pad_hi

          if min_in <= 0 do
            []
          else
            [
              {:shape_spec_stride,
               {:gte, in_dim, min_in,
                "#{inspect(op)} axis #{ax} requires padded input >= effective window (#{eff_win})"}}
            ]
          end

        _ ->
          []
      end
    end)
  end

  defp conv_stride_nonneg_guards(in_shape, ker_shape, out_shape, node) do
    rank = tuple_size(out_shape)
    spatial = rank - 2
    default_perm = Enum.to_list(0..(rank - 1)//1)
    [_in_n, _in_c | in_sp_axes] = Map.get(node, :input_permutation, default_perm)
    [_ker_o, _ker_i | ker_sp_axes] = Map.get(node, :kernel_permutation, default_perm)
    [_out_n, _out_c | out_sp_axes] = Map.get(node, :output_permutation, default_perm)
    strides = Map.get(node, :strides, List.duplicate(1, spatial))
    padding = Map.get(node, :padding, List.duplicate({0, 0}, spatial))
    in_dils = Map.get(node, :input_dilation, List.duplicate(1, spatial))
    ker_dils = Map.get(node, :kernel_dilation, List.duplicate(1, spatial))

    Enum.flat_map(0..(spatial - 1)//1, fn i ->
      in_dim = elem(in_shape, Enum.at(in_sp_axes, i))
      ker_dim = elem(ker_shape, Enum.at(ker_sp_axes, i))
      out_ax = Enum.at(out_sp_axes, i)
      out_dim = elem(out_shape, out_ax)
      stride = Enum.at(strides, i, 1)
      pad = Enum.at(padding, i, {0, 0})
      in_dil = Enum.at(in_dils, i, 1)
      ker_dil = Enum.at(ker_dils, i, 1)

      case pad do
        {pad_lo, pad_hi}
        when (not is_integer(in_dim) or not is_integer(ker_dim)) and not is_integer(out_dim) and
               is_integer(stride) and stride > 1 and is_integer(pad_lo) and is_integer(pad_hi) and
               is_integer(in_dil) and is_integer(ker_dil) ->
          eff_in_padded =
            SymDim.add(SymDim.mul(SymDim.add(in_dim, -1), in_dil), 1 + pad_lo + pad_hi)

          eff_ker = SymDim.add(SymDim.mul(SymDim.add(ker_dim, -1), ker_dil), 1)

          if polynomial?(eff_in_padded) and polynomial?(eff_ker) and
               SymDim.static_gte?(SymDim.sub(eff_in_padded, eff_ker), 0) do
            []
          else
            [
              {:shape_spec_stride,
               {:lte, eff_ker, eff_in_padded,
                ":conv axis #{out_ax} requires padded input >= effective kernel"}}
            ]
          end

        _ ->
          []
      end
    end)
  end

  defp solve_int_or_raise!(vals, points, desc) do
    case SymDim.solve_integer(vals, points) do
      {:ok, expr} ->
        expr

      :error ->
        raise ArgumentError,
              "dynamic compilation failed: could not unify #{desc} from probe values #{inspect(vals)} " <>
                "at points #{inspect(points)}"
    end
  end

  defp verify_node_shape!(sym_node, probe_nodes, points) do
    Enum.zip(probe_nodes, points)
    |> Enum.each(fn {pn, pt} ->
      expected = SymDim.eval_shape(sym_node.shape, pt)

      if expected != pn.shape do
        raise ArgumentError,
              "dynamic compilation failed at node #{sym_node.id} (#{inspect(sym_node.op)}): " <>
                "symbolic shape #{inspect(sym_node.shape)} evaluated to #{inspect(expected)} at #{inspect(pt)}, " <>
                "but Nx traced #{inspect(pn.shape)}"
      end
    end)
  end

  defp linalg_aspect_straddles?(m, n, points) do
    diffs = Enum.map(points, fn pt -> SymDim.eval(m, pt) - SymDim.eval(n, pt) end)
    Enum.any?(diffs, &(&1 > 0)) and Enum.any?(diffs, &(&1 < 0))
  end

  defp linalg_aspect_guards(m, n, points, label) do
    cond do
      m == n ->
        []

      SymDim.static_int?(m) and SymDim.static_int?(n) ->
        []

      Enum.all?(points, &(SymDim.eval(m, &1) >= SymDim.eval(n, &1))) ->
        if polynomial?(m) and polynomial?(n) and SymDim.static_gte?(SymDim.sub(m, n), 0) do
          []
        else
          [{:shape_spec, {:lte, n, m, "#{label} shape specialization requires rows >= cols"}}]
        end

      Enum.all?(points, &(SymDim.eval(m, &1) <= SymDim.eval(n, &1))) ->
        if polynomial?(m) and polynomial?(n) and SymDim.static_gte?(SymDim.sub(n, m), 0) do
          []
        else
          [{:shape_spec, {:lte, m, n, "#{label} shape specialization requires rows <= cols"}}]
        end

      true ->
        []
    end
  end

  defp axis_nonneg_guards(shape) do
    shape
    |> Tuple.to_list()
    |> Enum.flat_map(fn dim ->
      if SymDim.always_positive?(dim) or SymDim.static_gte?(dim, 0) do
        []
      else
        [{:gte, dim, 0, "derived tensor axis must be >= 0"}]
      end
    end)
  end

  defp slice_upper_guard(start_sym, len_sym, in_ax, ax) do
    msg = "slice [start, start + length) exceeds input axis #{ax} size"

    if polynomial?(start_sym) and polynomial?(len_sym) and polynomial?(in_ax) do
      end_sym = SymDim.add(start_sym, len_sym)
      slack = SymDim.sub(in_ax, end_sym)

      if SymDim.static_gte?(slack, 0) do
        nil
      else
        {:lte, end_sym, in_ax, msg}
      end
    else
      {:lte_sum, start_sym, len_sym, in_ax, msg}
    end
  end

  defp polynomial?(x) when is_integer(x), do: true
  defp polynomial?(%SymDim{}), do: true
  defp polynomial?(_), do: false

  defp integer_type?({kind, _bits}) when kind in [:s, :u], do: true
  defp integer_type?(_), do: false
end
