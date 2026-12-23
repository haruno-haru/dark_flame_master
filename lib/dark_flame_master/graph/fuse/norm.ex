defmodule DarkFlameMaster.Graph.Fuse.Norm do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  import DarkFlameMaster.Graph.Fuse.Match

  @fast_float_types GraphOps.fast_float_types()

  @doc false
  def fuse_rms_norm_stages(stages, nodes, output_ids, elim) do
    consumers = Stage.count_stage_consumers(stages)

    case find_rms_norm_match(stages, nodes, output_ids, consumers) do
      nil ->
        {stages, elim}

      %{indices: drop_indices, replace_idx: rep_idx, stage: fused, drop_temps: drop_temps} = match ->
        tail_stage = Map.get(match, :tail_stage)
        repl = if tail_stage, do: [fused, tail_stage], else: [fused]
        drop_set = MapSet.new(drop_indices)

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> repl
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_rms_norm_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp find_rms_norm_match(stages, nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    # Match 4-stage contiguous chain (or DAG-linked chain):
    #   A: sq = x * x  or  pow(x, 2)
    #   B: s = sum(sq, axes: [last], keep_axes: true)
    #   C: inv = rsqrt(s / denom + eps)  (or 1 / sqrt(...), or rsqrt(s + eps))
    #   D: out = [as_type](x * broadcast(inv)) [* broadcast(shift + gamma)]
    Enum.find_value(indexed, fn
      {{:reduce, %{op: :sum, type: t, input_type: t, keep_axes: true} = red}, red_idx}
      when t in @fast_float_types ->
        rank = tuple_size(red.input_shape)
        last_ax = rank - 1
        cols = elem(red.input_shape, last_ax)

        rows =
          red.input_shape
          |> Tuple.to_list()
          |> List.delete_at(last_ax)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        cols_ok? = SymDim.static_gte?(cols, 16) or not SymDim.static_int?(cols)

        if rank >= 1 and red.axes == [last_ax] and cols_ok? and
             not SymDim.static_eq?(rows, 0) and
             not MapSet.member?(output_ids, red.input) and
             not MapSet.member?(output_ids, red.out_node) and
             Map.get(consumers, red.input, 0) == 1 and
             Map.get(consumers, red.out_node, 0) == 1 do
          with {{:fused_elem, %{type: ^t} = sq_st} = _sq_stage, sq_idx} <-
                 find_stage_producing_any(indexed, red.input),
               {:ok, x_id, inline_in_cast} <-
                 match_square_stage(sq_st, red.input, t, output_ids, consumers, nodes),
               {{:fused_elem, %{type: ^t} = inv_st} = inv_stage, inv_idx} <-
                 find_sole_consumer_stage(indexed, red.out_node, red_idx),
               true <- single_output_stage?(inv_stage),
               true <- not MapSet.member?(output_ids, inv_st.out_node),
               true <- Map.get(consumers, inv_st.out_node, 0) == 1,
               {:ok, norm_mode, denom, eps} <- match_rsqrt_stage(inv_st, red.out_node),
               {{:fused_elem, out_st} = out_stage, out_idx} <-
                 find_sole_consumer_stage(indexed, inv_st.out_node, inv_idx),
               true <- single_output_stage?(out_stage) do
            smap = Map.new(out_st.nodes, &{&1.id, &1})

            Enum.find_value(Enum.reverse(out_st.nodes), fn cut_node ->
              out_t = cut_node.type

              if cut_node.shape == red.input_shape and
                   (out_t == t or (t == {:f, 32} and out_t in [{:f, 16}, {:bf, 16}])) do
                with {:ok, gamma_id, gamma_type, gamma_shift, gamma_shift_type,
                      cast_before_gamma?} <-
                       match_norm_apply_node(
                         smap,
                         cut_node.id,
                         cut_node.shape,
                         x_id,
                         inv_st.out_node,
                         norm_mode,
                         cols,
                         t,
                         out_t,
                         nodes
                       ),
                     inline_drop = if(inline_in_cast != nil, do: [x_id], else: []),
                     base_drop_temps = inline_drop ++ [red.input, red.out_node, inv_st.out_node],
                     {:ok, tail_stage} <-
                       split_fused_elem_stage(out_st, cut_node.id, base_drop_temps, nodes) do
                  tail_inputs = if tail_stage, do: elem(tail_stage, 1).inputs, else: []

                  {gamma_id, gamma_type, gamma_shift, gamma_shift_type, g_drop_idxs, g_drop_temps} =
                    maybe_fold_rms_gamma_shift(
                      indexed,
                      gamma_id,
                      gamma_type,
                      gamma_shift,
                      gamma_shift_type,
                      output_ids,
                      consumers,
                      nodes,
                      tail_inputs
                    )

                  keep_inputs =
                    if(gamma_id != nil, do: [gamma_id], else: []) ++ tail_inputs

                  {in_id, in_type, cast_drop_idxs, cast_drop_temps} =
                    case inline_in_cast do
                      {raw_x_id, raw_x_t} ->
                        {raw_x_id, raw_x_t, [], []}

                      nil ->
                        maybe_fold_ln_input_cast(
                          indexed,
                          x_id,
                          t,
                          [sq_idx, red_idx, inv_idx, out_idx],
                          output_ids,
                          consumers,
                          nodes,
                          keep_inputs
                        )
                    end

                  fused =
                    {:rms_norm,
                     %{
                       id: out_st.id,
                       out_node: cut_node.id,
                       input: in_id,
                       input_type: in_type,
                       gamma: gamma_id,
                       gamma_type: gamma_type,
                       gamma_shift: gamma_shift * 1.0,
                       gamma_shift_type: gamma_shift_type || out_t,
                       cast_before_gamma?: cast_before_gamma?,
                       denom: denom * 1.0,
                       eps: eps * 1.0,
                       rows: rows,
                       cols: cols,
                       out_shape: cut_node.shape,
                       type: out_t,
                       size: Types.shape_size(cut_node.shape)
                     }}

                  %{
                    indices:
                      Enum.uniq(cast_drop_idxs ++ g_drop_idxs ++ [sq_idx, red_idx, inv_idx]),
                    replace_idx: out_idx,
                    stage: fused,
                    tail_stage: tail_stage,
                    drop_temps: Enum.uniq(cast_drop_temps ++ g_drop_temps ++ base_drop_temps)
                  }
                else
                  _ -> nil
                end
              end
            end)
          else
            _ -> nil
          end
        end

      _ ->
        nil
    end)
  end

  defp match_square_stage(%{nodes: st_nodes} = sq_st, sq_id, work_t, output_ids, consumers, nodes) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    outs = Map.get(sq_st, :out_nodes, [sq_st.out_node])

    case match_square_expr(sq_id, smap) do
      {:ok, x_id} ->
        cond do
          outs == [sq_id] and not Map.has_key?(smap, x_id) ->
            {:ok, x_id, nil}

          length(outs) == 2 and x_id in outs and sq_id in outs and
            work_t == {:f, 32} and
            not MapSet.member?(output_ids, x_id) and
              Map.get(consumers, x_id, 0) == 1 ->
            case Map.get(smap, x_id) do
              %{op: :as_type, args: [raw_x_id], type: {:f, 32}} ->
                raw_node = Map.fetch!(nodes, raw_x_id)

                if not Map.has_key?(smap, raw_x_id) and
                     raw_node.type in [{:f, 16}, {:bf, 16}] do
                  {:ok, x_id, {raw_x_id, raw_node.type}}
                else
                  :error
                end

              _ ->
                :error
            end

          true ->
            :error
        end

      :error ->
        :error
    end
  end

  defp match_rsqrt_stage(%{nodes: st_nodes, out_node: out_id, type: inv_t}, sum_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    pow_wide_ok? = inv_t in [{:f, 32}, {:f, 64}]

    {mode, add_id, require_pos_eps?} =
      case Map.get(smap, out_id) do
        %{op: :rsqrt, args: [aid]} ->
          {:rsqrt, aid, false}

        %{op: :sqrt, args: [aid]} ->
          {:sqrt, aid, false}

        %{op: :divide, args: [one_id, inner_id]} ->
          with {:ok, v} when v == 1.0 <- eval_const_node(one_id, smap) do
            case Map.get(smap, inner_id) do
              %{op: :sqrt, args: [aid]} ->
                {:rsqrt, aid, false}

              %{op: :pow, args: [aid, exp_id]} when pow_wide_ok? ->
                case eval_const_node(exp_id, smap) do
                  {:ok, e} when e == 0.5 -> {:rsqrt, aid, true}
                  _ -> {nil, nil, false}
                end

              _ ->
                {nil, nil, false}
            end
          else
            _ -> {nil, nil, false}
          end

        %{op: :pow, args: [aid, exp_id]} when pow_wide_ok? ->
          case eval_const_node(exp_id, smap) do
            {:ok, e} when e == -0.5 -> {:rsqrt, aid, true}
            {:ok, e} when e == 0.5 -> {:sqrt, aid, true}
            _ -> {nil, nil, false}
          end

        _ ->
          {nil, nil, false}
      end

    with true <- is_integer(add_id),
         %{op: :add, args: [a1, a2]} <- Map.get(smap, add_id),
         {:ok, denom, eps} <-
           match_scaled_plus_eps(a1, a2, sum_id, smap) ||
             match_scaled_plus_eps(a2, a1, sum_id, smap),
         true <- not require_pos_eps? or eps > 0 do
      {:ok, mode, denom, eps}
    else
      _ -> :error
    end
  end

  defp match_scaled_plus_eps(eps_id, expr_id, sum_id, smap) do
    with {:ok, eps} when is_number(eps) <- eval_const_node(eps_id, smap) do
      cond do
        expr_id == sum_id ->
          {:ok, 1.0, eps}

        match?(%{op: :divide, args: [^sum_id, _]}, Map.get(smap, expr_id)) ->
          %{args: [^sum_id, d_id]} = Map.get(smap, expr_id)

          case eval_const_node(d_id, smap) do
            {:ok, d} when is_number(d) and d > 0 -> {:ok, d * 1.0, eps}
            _ -> nil
          end

        match?(%{op: :multiply, args: [_, _]}, Map.get(smap, expr_id)) ->
          %{args: [m1, m2]} = Map.get(smap, expr_id)

          cond do
            m1 == sum_id ->
              case eval_const_node(m2, smap) do
                {:ok, c} when is_number(c) and c > 0 -> {:ok, 1.0 / c, eps}
                _ -> nil
              end

            m2 == sum_id ->
              case eval_const_node(m1, smap) do
                {:ok, c} when is_number(c) and c > 0 -> {:ok, 1.0 / c, eps}
                _ -> nil
              end

            true ->
              nil
          end

        true ->
          nil
      end
    else
      _ -> nil
    end
  end

  defp match_norm_apply_node(
         smap,
         out_id,
         shape,
         x_id,
         inv_id,
         norm_mode,
         cols,
         work_t,
         out_t,
         all_nodes
       ) do
    rank = tuple_size(shape)
    last_ax = rank - 1

    is_inv_bcast = fn id ->
      identity_bcast?(Map.get(smap, id), inv_id, rank)
    end

    is_norm_pair = fn node ->
      case {norm_mode, node} do
        {:rsqrt, %{op: :multiply, args: [a, b]}} ->
          (a == x_id and is_inv_bcast.(b)) or (b == x_id and is_inv_bcast.(a))

        {:sqrt, %{op: :divide, args: [a, b]}} ->
          a == x_id and is_inv_bcast.(b)

        _ ->
          false
      end
    end

    base_norm_cast = fn id ->
      case Map.get(smap, id) do
        %{op: :as_type, args: [cid], type: ^out_t} when out_t != work_t ->
          if is_norm_pair.(Map.get(smap, cid)), do: {:ok, true}, else: :error

        _ ->
          if is_norm_pair.(Map.get(smap, id)), do: {:ok, false}, else: :error
      end
    end

    extract_gamma = fn id ->
      extract_rms_gamma_expr(id, smap, cols, [out_t, work_t], last_ax, all_nodes)
    end

    # Optional outer as_type(..., out_t) wrapping the full RMSNorm apply expression
    core_id =
      case Map.get(smap, out_id) do
        %{op: :as_type, args: [cid], type: ^out_t} when out_t != work_t -> cid
        _ -> out_id
      end

    case Map.get(smap, core_id) do
      node when is_map(node) ->
        cond do
          is_norm_pair.(node) ->
            {:ok, nil, out_t, 0.0, nil, false}

          match?(%{op: :multiply, args: [_, _]}, node) ->
            %{args: [a, b]} = node

            case base_norm_cast.(a) do
              {:ok, cbg} ->
                case extract_gamma.(b) do
                  {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t, cbg}
                  :error -> :error
                end

              :error ->
                case base_norm_cast.(b) do
                  {:ok, cbg} ->
                    case extract_gamma.(a) do
                      {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t, cbg}
                      :error -> :error
                    end

                  :error ->
                    if norm_mode == :rsqrt do
                      case match_triple_mul(a, b, x_id, is_inv_bcast, extract_gamma, smap) ||
                             match_triple_mul(b, a, x_id, is_inv_bcast, extract_gamma, smap) do
                        {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t, false}
                        _ -> :error
                      end
                    else
                      :error
                    end
                end
            end

          true ->
            :error
        end

      _ ->
        :error
    end
  end

  defp extract_rms_gamma_expr(
         id,
         smap,
         cols,
         allowed_types,
         last_ax,
         all_nodes,
         allow_shift? \\ true
       ) do
    case Map.get(smap, id) do
      %{op: :as_type, args: [cid], type: dst_t} ->
        src_node = Map.get(smap, cid) || Map.fetch!(all_nodes, cid)

        if lossless_float_widening_cast?(src_node.type, dst_t) do
          next_allow_shift? = allow_shift? and src_node.type == dst_t

          extract_rms_gamma_expr(
            cid,
            smap,
            cols,
            allowed_types,
            last_ax,
            all_nodes,
            next_allow_shift?
          )
        else
          :error
        end

      %{op: :add, args: [a, b], type: op_t} when allow_shift? ->
        with {:ok, c} when is_number(c) <- eval_const_node(a, smap),
             {:ok, gid, gt, s, st_t} <-
               extract_rms_gamma_expr(b, smap, cols, allowed_types, last_ax, all_nodes, true),
             true <- is_nil(st_t) or st_t == op_t do
          {:ok, gid, gt, s + c * 1.0, op_t}
        else
          _ ->
            with {:ok, c} when is_number(c) <- eval_const_node(b, smap),
                 {:ok, gid, gt, s, st_t} <-
                   extract_rms_gamma_expr(a, smap, cols, allowed_types, last_ax, all_nodes, true),
                 true <- is_nil(st_t) or st_t == op_t do
              {:ok, gid, gt, s + c * 1.0, op_t}
            else
              _ -> :error
            end
        end

      %{op: :subtract, args: [a, b], type: op_t} when allow_shift? ->
        with {:ok, c} when is_number(c) <- eval_const_node(b, smap),
             {:ok, gid, gt, s, st_t} <-
               extract_rms_gamma_expr(a, smap, cols, allowed_types, last_ax, all_nodes, true),
             true <- is_nil(st_t) or st_t == op_t do
          {:ok, gid, gt, s - c * 1.0, op_t}
        else
          _ -> :error
        end

      %{op: :broadcast, args: [gid], axes: axes} ->
        if Map.has_key?(smap, gid) do
          extract_rms_gamma_expr(
            gid,
            smap,
            cols,
            allowed_types,
            last_ax,
            all_nodes,
            allow_shift?
          )
        else
          gnode = Map.fetch!(all_nodes, gid)

          if gnode.op not in [:constant, :sym_constant] and
               gnode.type in allowed_types and
               ((gnode.shape == {cols} and axes == [last_ax]) or
                  (Types.shape_size(gnode.shape) == cols and
                     elem(gnode.shape, tuple_size(gnode.shape) - 1) == cols and
                     List.last(axes) == last_ax)) do
            {:ok, gid, gnode.type, 0.0, nil}
          else
            :error
          end
        end

      %{op: :reshape, args: [gid], shape: rshape} ->
        if Map.has_key?(smap, gid) do
          extract_rms_gamma_expr(
            gid,
            smap,
            cols,
            allowed_types,
            last_ax,
            all_nodes,
            allow_shift?
          )
        else
          gnode = Map.fetch!(all_nodes, gid)
          grank = tuple_size(gnode.shape)
          rrank = tuple_size(rshape)

          if gnode.op not in [:constant, :sym_constant] and
               gnode.type in allowed_types and
               grank >= 1 and rrank >= 1 and rrank - 1 == last_ax and
               Types.shape_size(gnode.shape) == cols and
               elem(gnode.shape, grank - 1) == cols and
               Types.shape_size(rshape) == cols and
               elem(rshape, rrank - 1) == cols do
            {:ok, gid, gnode.type, 0.0, nil}
          else
            :error
          end
        end

      nil ->
        gnode = Map.fetch!(all_nodes, id)

        if last_ax == 0 and gnode.op not in [:constant, :sym_constant] and
             gnode.type in allowed_types and gnode.shape == {cols} do
          {:ok, id, gnode.type, 0.0, nil}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp maybe_fold_rms_gamma_shift(
         _indexed,
         nil,
         gamma_type,
         shift,
         shift_type,
         _output_ids,
         _consumers,
         _all_nodes,
         _tail_inputs
       ),
       do: {nil, gamma_type, shift, shift_type, [], []}

  defp maybe_fold_rms_gamma_shift(
         indexed,
         gamma_id,
         gamma_type,
         shift,
         shift_type,
         output_ids,
         consumers,
         all_nodes,
         tail_inputs
       ) do
    if gamma_id in tail_inputs or not can_drop_node?(gamma_id, 1, output_ids, consumers) do
      {gamma_id, gamma_type, shift, shift_type, [], []}
    else
      case find_stage_producing_any(indexed, gamma_id) do
        {{:fused_elem, g_st} = g_stage, g_idx} ->
          if single_output_stage?(g_stage) do
            smap = Map.new(g_st.nodes, &{&1.id, &1})

            case extract_upstream_gamma_shift(g_st.out_node, smap, all_nodes) do
              {:ok, raw_id, raw_type, extra_shift, extra_shift_type} ->
                compatible_shift? =
                  extra_shift == 0.0 or shift == 0.0 or is_nil(shift_type) or
                    is_nil(extra_shift_type) or shift_type == extra_shift_type

                if compatible_shift? do
                  eff_shift_type = shift_type || extra_shift_type
                  {raw_id, raw_type, shift + extra_shift, eff_shift_type, [g_idx], [gamma_id]}
                else
                  {gamma_id, gamma_type, shift, shift_type, [], []}
                end

              :error ->
                {gamma_id, gamma_type, shift, shift_type, [], []}
            end
          else
            {gamma_id, gamma_type, shift, shift_type, [], []}
          end

        _ ->
          {gamma_id, gamma_type, shift, shift_type, [], []}
      end
    end
  end

  defp extract_upstream_gamma_shift(id, smap, all_nodes, allow_shift? \\ true) do
    case Map.get(smap, id) do
      %{op: :as_type, args: [cid], type: dst_t} ->
        src_node = Map.get(smap, cid) || Map.fetch!(all_nodes, cid)

        if lossless_float_widening_cast?(src_node.type, dst_t) do
          next_allow_shift? = allow_shift? and src_node.type == dst_t
          extract_upstream_gamma_shift(cid, smap, all_nodes, next_allow_shift?)
        else
          :error
        end

      %{op: :add, args: [a, b], type: op_t} when allow_shift? ->
        with {:ok, c} when is_number(c) <- eval_const_node(a, smap),
             {:ok, raw_id, raw_t, s, st_t} <-
               extract_upstream_gamma_shift(b, smap, all_nodes, true),
             true <- is_nil(st_t) or st_t == op_t do
          {:ok, raw_id, raw_t, s + c * 1.0, op_t}
        else
          _ ->
            with {:ok, c} when is_number(c) <- eval_const_node(b, smap),
                 {:ok, raw_id, raw_t, s, st_t} <-
                   extract_upstream_gamma_shift(a, smap, all_nodes, true),
                 true <- is_nil(st_t) or st_t == op_t do
              {:ok, raw_id, raw_t, s + c * 1.0, op_t}
            else
              _ -> :error
            end
        end

      %{op: :subtract, args: [a, b], type: op_t} when allow_shift? ->
        with {:ok, c} when is_number(c) <- eval_const_node(b, smap),
             {:ok, raw_id, raw_t, s, st_t} <-
               extract_upstream_gamma_shift(a, smap, all_nodes, true),
             true <- is_nil(st_t) or st_t == op_t do
          {:ok, raw_id, raw_t, s - c * 1.0, op_t}
        else
          _ -> :error
        end

      nil ->
        node = Map.fetch!(all_nodes, id)

        if node.op not in [:constant, :sym_constant] and node.type in @fast_float_types do
          {:ok, id, node.type, 0.0, nil}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp match_triple_mul(inner_id, outer_id, x_id, is_inv_bcast, extract_gamma, smap) do
    with %{op: :multiply, args: [m1, m2]} <- Map.get(smap, inner_id) do
      cond do
        # (x * bcast(inv)) * gamma_expr
        (m1 == x_id and is_inv_bcast.(m2)) or (m2 == x_id and is_inv_bcast.(m1)) ->
          case extract_gamma.(outer_id) do
            {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t}
            :error -> nil
          end

        # (bcast(inv) * gamma_expr) * x
        outer_id == x_id and is_inv_bcast.(m1) ->
          case extract_gamma.(m2) do
            {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t}
            :error -> nil
          end

        outer_id == x_id and is_inv_bcast.(m2) ->
          case extract_gamma.(m1) do
            {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t}
            :error -> nil
          end

        true ->
          nil
      end
    else
      _ -> nil
    end
  end

  @doc false
  def fuse_layer_norm_stages(stages, nodes, output_ids, elim) do
    consumers = Stage.count_stage_consumers(stages)

    case find_layer_norm_match(stages, nodes, output_ids, consumers) do
      nil ->
        {stages, elim}

      %{indices: drop_indices, replace_idx: rep_idx, stage: fused, drop_temps: drop_temps} = match ->
        tail_stage = Map.get(match, :tail_stage)
        repl = if tail_stage, do: [fused, tail_stage], else: [fused]
        drop_set = MapSet.new(drop_indices)

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> repl
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_layer_norm_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp find_layer_norm_match(stages, nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:reduce, %{op: :sum, type: t, input_type: t, keep_axes: true} = var_sum}, var_sum_idx}
      when t in @fast_float_types ->
        rank = tuple_size(var_sum.input_shape)
        last_ax = rank - 1
        cols = elem(var_sum.input_shape, last_ax)

        rows =
          var_sum.input_shape
          |> Tuple.to_list()
          |> List.delete_at(last_ax)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        cols_ok? = SymDim.static_gte?(cols, 16) or not SymDim.static_int?(cols)

        if rank >= 1 and var_sum.axes == [last_ax] and cols_ok? and
             not SymDim.static_eq?(rows, 0) and
             can_drop_node?(var_sum.input, 1, output_ids, consumers) and
             can_drop_node?(var_sum.out_node, 1, output_ids, consumers) do
          with {{:fused_elem, %{type: ^t} = sq_st} = sq_stage, sq_idx} <-
                 find_stage_producing_any(indexed, var_sum.input),
               true <- single_output_stage?(sq_stage),
               {:ok, sq_info} <- match_ln_sq_stage(sq_st),
               {{:fused_elem, %{type: ^t} = inv_st} = inv_stage, inv_idx} <-
                 find_sole_consumer_stage(indexed, var_sum.out_node, var_sum_idx),
               true <- single_output_stage?(inv_stage),
               true <- can_drop_node?(inv_st.out_node, 1, output_ids, consumers),
               {:ok, norm_op, denom_var, eps} <- match_ln_inv_stage(inv_st, var_sum.out_node),
               {{:fused_elem, out_st} = out_stage, out_idx} <-
                 find_sole_consumer_stage(indexed, inv_st.out_node, inv_idx),
               true <- single_output_stage?(out_stage) do
            smap = Map.new(out_st.nodes, &{&1.id, &1})

            Enum.find_value(Enum.reverse(out_st.nodes), fn cut_node ->
              out_t = cut_node.type

              if cut_node.shape == var_sum.input_shape and
                   (out_t == t or (t == {:f, 32} and out_t in [{:f, 16}, {:bf, 16}])) do
                with {:ok, ln_out} <-
                       match_ln_apply_node(
                         smap,
                         cut_node.id,
                         cut_node.shape,
                         sq_info,
                         inv_st.out_node,
                         norm_op,
                         cols,
                         t,
                         out_t != t,
                         nodes
                       ),
                     {:ok, x_id, denom_mean, mean_drop_idxs, mean_drop_temps} <-
                       resolve_ln_mean_stages(
                         indexed,
                         sq_info,
                         ln_out,
                         last_ax,
                         t,
                         output_ids,
                         consumers
                       ),
                     base_drop_temps =
                       Enum.uniq(
                         mean_drop_temps ++ [sq_st.out_node, var_sum.out_node, inv_st.out_node]
                       ),
                     {:ok, tail_stage} <-
                       split_fused_elem_stage(out_st, cut_node.id, base_drop_temps, nodes) do
                  tail_inputs = if tail_stage, do: elem(tail_stage, 1).inputs, else: []
                  keep_inputs = Enum.reject([ln_out.gamma, ln_out.beta], &is_nil/1) ++ tail_inputs

                  {in_id, in_type, cast_drop_idxs, cast_drop_temps} =
                    maybe_fold_ln_input_cast(
                      indexed,
                      x_id,
                      t,
                      mean_drop_idxs ++ [sq_idx, var_sum_idx, inv_idx, out_idx],
                      output_ids,
                      consumers,
                      nodes,
                      keep_inputs
                    )

                  drop_idxs =
                    Enum.uniq(cast_drop_idxs ++ mean_drop_idxs ++ [sq_idx, var_sum_idx, inv_idx])

                  drop_temps = Enum.uniq(cast_drop_temps ++ base_drop_temps)

                  fused =
                    {:layer_norm,
                     %{
                       id: out_st.id,
                       out_node: cut_node.id,
                       input: in_id,
                       input_type: in_type,
                       gamma: ln_out.gamma,
                       beta: ln_out.beta,
                       denom_mean: denom_mean,
                       denom_var: denom_var,
                       eps: eps,
                       rows: rows,
                       cols: cols,
                       out_shape: cut_node.shape,
                       type: out_t,
                       size: Types.shape_size(cut_node.shape)
                     }}

                  %{
                    indices: drop_idxs,
                    replace_idx: out_idx,
                    stage: fused,
                    tail_stage: tail_stage,
                    drop_temps: drop_temps
                  }
                else
                  _ -> nil
                end
              end
            end)
          else
            _ -> nil
          end
        end

      _ ->
        nil
    end)
  end

  defp match_ln_sq_stage(%{nodes: st_nodes, out_node: out_id, shape: shape}) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    rank = tuple_size(shape)

    with {:ok, inner_id} <- match_square_expr(out_id, smap) do
      case Map.get(smap, inner_id) do
        %{op: :subtract, args: [x_id, mb_id]} ->
          case identity_bcast_arg(Map.get(smap, mb_id), rank) do
            {:ok, mean_id} -> {:ok, {:fused_diff, x_id, mean_id}}
            :error -> :error
          end

        nil ->
          {:ok, {:ext_diff, inner_id}}

        _ ->
          :error
      end
    end
  end

  defp match_square_expr(id, smap) do
    case Map.get(smap, id) do
      %{op: :multiply, args: [a, a]} ->
        {:ok, a}

      %{op: :pow, args: [a, exp_id]} ->
        case eval_const_node(exp_id, smap) do
          {:ok, v} when v == 2.0 -> {:ok, a}
          _ -> :error
        end

      _ ->
        :error
    end
  end

  defp match_ln_inv_stage(%{nodes: st_nodes, out_node: out_id, type: inv_t}, sum_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    pow_wide_ok? = inv_t in [{:f, 32}, {:f, 64}]

    {mode, add_id, require_pos_eps?} =
      case Map.get(smap, out_id) do
        %{op: :rsqrt, args: [aid]} ->
          {:rsqrt, aid, false}

        %{op: :sqrt, args: [aid]} ->
          {:sqrt, aid, false}

        %{op: :divide, args: [one_id, inner_id]} ->
          with {:ok, v} when v == 1.0 <- eval_const_node(one_id, smap) do
            case Map.get(smap, inner_id) do
              %{op: :sqrt, args: [aid]} ->
                {:rsqrt, aid, false}

              %{op: :pow, args: [aid, exp_id]} when pow_wide_ok? ->
                case eval_const_node(exp_id, smap) do
                  {:ok, e} when e == 0.5 -> {:rsqrt, aid, true}
                  _ -> {nil, nil, false}
                end

              _ ->
                {nil, nil, false}
            end
          else
            _ -> {nil, nil, false}
          end

        %{op: :pow, args: [aid, exp_id]} when pow_wide_ok? ->
          case eval_const_node(exp_id, smap) do
            {:ok, e} when e == -0.5 -> {:rsqrt, aid, true}
            {:ok, e} when e == 0.5 -> {:sqrt, aid, true}
            _ -> {nil, nil, false}
          end

        _ ->
          {nil, nil, false}
      end

    with true <- is_integer(add_id),
         %{op: :add, args: [a1, a2]} <- Map.get(smap, add_id),
         {:ok, denom, eps} <-
           match_scaled_plus_eps_denom(a1, a2, sum_id, smap) ||
             match_scaled_plus_eps_denom(a2, a1, sum_id, smap),
         true <- not require_pos_eps? or eps > 0 do
      {:ok, mode, denom, eps}
    else
      _ -> :error
    end
  end

  defp match_ln_apply_node(
         smap,
         out_id,
         shape,
         sq_info,
         inv_id,
         norm_op,
         cols,
         dtype,
         has_cast?,
         all_nodes
       ) do
    rank = tuple_size(shape)
    last_ax = rank - 1

    core_id =
      if has_cast? do
        case Map.get(smap, out_id) do
          %{op: :as_type, args: [inner]} -> inner
          _ -> nil
        end
      else
        out_id
      end

    {norm_gamma_id, beta_id} =
      case core_id && Map.get(smap, core_id) do
        %{op: :add, args: [a, b]} ->
          case extract_1d_param_bcast(b, smap, cols, dtype, last_ax, all_nodes) do
            {:ok, bid} ->
              {a, bid}

            :error ->
              case extract_1d_param_bcast(a, smap, cols, dtype, last_ax, all_nodes) do
                {:ok, bid} -> {b, bid}
                :error -> {core_id, nil}
              end
          end

        _ ->
          {core_id, nil}
      end

    is_inv_bcast = fn id ->
      identity_bcast?(Map.get(smap, id), inv_id, rank)
    end

    match_diff_node = fn id ->
      case sq_info do
        {:ext_diff, diff_id} ->
          if id == diff_id, do: {:ok, {:ext_diff, diff_id}}, else: :error

        {:fused_diff, x_id, _mean2_id} ->
          with %{op: :subtract, args: [^x_id, mb_id]} <- Map.get(smap, id),
               {:ok, mean1_id} <- identity_bcast_arg(Map.get(smap, mb_id), rank) do
            {:ok, {:fused_diff, x_id, mean1_id}}
          else
            _ -> :error
          end
      end
    end

    match_core = fn expr_id ->
      case {norm_op, expr_id && Map.get(smap, expr_id)} do
        {:rsqrt, %{op: :multiply, args: [a, b]}} ->
          cond do
            is_inv_bcast.(b) ->
              case match_diff_node.(a) do
                {:ok, d} -> {:ok, d, nil}
                :error -> :error
              end

            is_inv_bcast.(a) ->
              case match_diff_node.(b) do
                {:ok, d} -> {:ok, d, nil}
                :error -> :error
              end

            true ->
              :error
          end

        {:sqrt, %{op: :divide, args: [a, b]}} ->
          if is_inv_bcast.(b) do
            case match_diff_node.(a) do
              {:ok, d} -> {:ok, d, nil}
              :error -> :error
            end
          else
            :error
          end

        _ ->
          :error
      end
    end

    case match_core.(norm_gamma_id) do
      {:ok, diff_ref, nil} ->
        {:ok, %{diff_ref: diff_ref, gamma: nil, beta: beta_id}}

      :error ->
        case norm_gamma_id && Map.get(smap, norm_gamma_id) do
          %{op: :multiply, args: [a, b]} ->
            with :error <-
                   (with {:ok, gid} <-
                           extract_1d_param_bcast(b, smap, cols, dtype, last_ax, all_nodes),
                         {:ok, d, nil} <- match_core.(a) do
                      {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
                    else
                      _ -> :error
                    end),
                 :error <-
                   (with {:ok, gid} <-
                           extract_1d_param_bcast(a, smap, cols, dtype, last_ax, all_nodes),
                         {:ok, d, nil} <- match_core.(b) do
                      {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
                    else
                      _ -> :error
                    end) do
              if norm_op == :rsqrt do
                match_ln_diff_times_inv_gamma(
                  a,
                  b,
                  match_diff_node,
                  is_inv_bcast,
                  smap,
                  cols,
                  dtype,
                  last_ax,
                  all_nodes,
                  beta_id
                ) ||
                  match_ln_diff_times_inv_gamma(
                    b,
                    a,
                    match_diff_node,
                    is_inv_bcast,
                    smap,
                    cols,
                    dtype,
                    last_ax,
                    all_nodes,
                    beta_id
                  ) ||
                  :error
              else
                :error
              end
            end

          %{op: :divide, args: [num_id, den_id]} when norm_op == :sqrt ->
            with true <- is_inv_bcast.(den_id),
                 %{op: :multiply, args: [m1, m2]} <- Map.get(smap, num_id) do
              with {:ok, gid} <-
                     extract_1d_param_bcast(m2, smap, cols, dtype, last_ax, all_nodes),
                   {:ok, d} <- match_diff_node.(m1) do
                {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
              else
                _ ->
                  with {:ok, gid} <-
                         extract_1d_param_bcast(m1, smap, cols, dtype, last_ax, all_nodes),
                       {:ok, d} <- match_diff_node.(m2) do
                    {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
                  else
                    _ -> :error
                  end
              end
            else
              _ -> :error
            end

          _ ->
            :error
        end
    end
  end

  defp match_ln_diff_times_inv_gamma(
         diff_cand,
         pair_cand,
         match_diff_node,
         is_inv_bcast,
         smap,
         cols,
         dtype,
         last_ax,
         all_nodes,
         beta_id
       ) do
    with {:ok, d} <- match_diff_node.(diff_cand),
         %{op: :multiply, args: [m1, m2]} <- Map.get(smap, pair_cand) do
      cond do
        is_inv_bcast.(m1) ->
          case extract_1d_param_bcast(m2, smap, cols, dtype, last_ax, all_nodes) do
            {:ok, gid} -> {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
            :error -> nil
          end

        is_inv_bcast.(m2) ->
          case extract_1d_param_bcast(m1, smap, cols, dtype, last_ax, all_nodes) do
            {:ok, gid} -> {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
            :error -> nil
          end

        true ->
          nil
      end
    else
      _ -> nil
    end
  end

  defp resolve_ln_mean_stages(
         indexed,
         {:ext_diff, diff_id},
         %{diff_ref: {:ext_diff, diff_id}},
         last_ax,
         dtype,
         output_ids,
         consumers
       ) do
    with true <- can_drop_node?(diff_id, 2, output_ids, consumers),
         {{:fused_elem, %{type: ^dtype} = diff_st} = diff_stage, diff_idx} <-
           find_stage_producing_any(indexed, diff_id),
         true <- single_output_stage?(diff_stage),
         smap = Map.new(diff_st.nodes, &{&1.id, &1}),
         %{op: :subtract, args: [x_id, mb_id]} <- Map.get(smap, diff_st.out_node),
         {:ok, mean_id} <- identity_bcast_arg(Map.get(smap, mb_id), tuple_size(diff_st.shape)),
         {:ok, denom_mean, m_idxs, m_temps} <-
           match_mean_stage(indexed, mean_id, x_id, last_ax, dtype, output_ids, consumers, 1) do
      {:ok, x_id, denom_mean, m_idxs ++ [diff_idx], m_temps ++ [diff_id]}
    else
      _ -> :error
    end
  end

  defp resolve_ln_mean_stages(
         indexed,
         {:fused_diff, x_id, mean2_id},
         %{diff_ref: {:fused_diff, x_id, mean1_id}},
         last_ax,
         dtype,
         output_ids,
         consumers
       ) do
    if mean1_id == mean2_id do
      with {:ok, denom_mean, m_idxs, m_temps} <-
             match_mean_stage(indexed, mean1_id, x_id, last_ax, dtype, output_ids, consumers, 2) do
        {:ok, x_id, denom_mean, m_idxs, m_temps}
      end
    else
      with {:ok, d1, m1_idxs, m1_temps} <-
             match_mean_stage(indexed, mean1_id, x_id, last_ax, dtype, output_ids, consumers, 1),
           {:ok, d2, m2_idxs, m2_temps} <-
             match_mean_stage(indexed, mean2_id, x_id, last_ax, dtype, output_ids, consumers, 1),
           true <- d1 == d2 do
        {:ok, x_id, d1, m1_idxs ++ m2_idxs, m1_temps ++ m2_temps}
      else
        _ -> :error
      end
    end
  end

  defp resolve_ln_mean_stages(_, _, _, _, _, _, _), do: :error
end
