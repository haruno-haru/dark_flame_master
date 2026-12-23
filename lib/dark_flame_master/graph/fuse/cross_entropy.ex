defmodule DarkFlameMaster.Graph.Fuse.CrossEntropy do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  import DarkFlameMaster.Graph.Fuse.Match

  @fast_float_types GraphOps.fast_float_types()

  @doc false
  def fuse_cross_entropy_stages(stages, nodes, output_ids, elim) do
    consumers = Stage.count_stage_consumers(stages)

    case find_cross_entropy_match(stages, nodes, output_ids, consumers) do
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
        fuse_cross_entropy_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp find_cross_entropy_match(stages, nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:reduce, %{op: :reduce_max, type: t, input_type: t, keep_axes: true} = rmax}, rmax_idx}
      when t in @fast_float_types ->
        rank = tuple_size(rmax.input_shape)
        last_ax = rank - 1
        cols = elem(rmax.input_shape, last_ax)

        rows =
          rmax.input_shape
          |> Tuple.to_list()
          |> List.delete_at(last_ax)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        cols_ok? = SymDim.static_gte?(cols, 16) or not SymDim.static_int?(cols)

        if rank >= 2 and rmax.axes == [last_ax] and cols_ok? and
             not SymDim.static_eq?(rows, 0) do
          match_ce_soft_log_softmax(
            indexed,
            rmax,
            rmax_idx,
            rows,
            cols,
            last_ax,
            t,
            nodes,
            output_ids,
            consumers
          ) ||
            match_ce_soft_log_prob(
              indexed,
              rmax,
              rmax_idx,
              rows,
              cols,
              last_ax,
              t,
              nodes,
              output_ids,
              consumers
            ) ||
            match_ce_idx_lse_minus_gather(
              indexed,
              rmax,
              rmax_idx,
              rows,
              cols,
              last_ax,
              t,
              nodes,
              output_ids,
              consumers
            ) ||
            match_ce_idx_log_softmax_gather(
              indexed,
              rmax,
              rmax_idx,
              rows,
              cols,
              last_ax,
              t,
              nodes,
              output_ids,
              consumers
            )
        end

      _ ->
        nil
    end)
  end

  defp match_ce_soft_log_softmax(
         indexed,
         rmax,
         rmax_idx,
         rows,
         cols,
         last_ax,
         t,
         nodes,
         output_ids,
         consumers
       ) do
    logits_id = rmax.input

    with true <- can_drop_node?(rmax.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = sh_st} = sh_stage, sh_idx} <-
           find_sole_consumer_stage(indexed, rmax.out_node, rmax_idx),
         true <- single_output_stage?(sh_stage),
         true <- match_sub_bcast_stage?(sh_st, logits_id, rmax.out_node),
         true <- can_drop_node?(sh_st.out_node, 2, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
           find_exp_consumer(indexed, sh_st.out_node, t, sh_idx),
         true <- single_output_stage?(exp_stage),
         true <- can_drop_node?(exp_st.out_node, 1, output_ids, consumers),
         {{:reduce, rsum}, rsum_idx} <-
           find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
         true <- can_drop_node?(rsum.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = log_st} = log_stage, log_idx} <-
           find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
         true <- single_output_stage?(log_stage),
         true <- match_unary_op_stage?(log_st, :log, rsum.out_node),
         true <- can_drop_node?(log_st.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = mul_st} = mul_stage, mul_idx} <-
           find_sole_consumer_stage(indexed, log_st.out_node, log_idx),
         true <- single_output_stage?(mul_stage),
         true <- can_drop_node?(mul_st.out_node, 1, output_ids, consumers),
         {:ok, targets_id, already_neg?} <-
           match_ce_soft_mul_log_softmax(
             mul_st,
             sh_st.out_node,
             log_st.out_node,
             rmax.input_shape,
             t,
             nodes
           ),
         {{:reduce, %{op: :sum, axes: [^last_ax], type: ^t, input_type: ^t} = ce_sum}, ce_sum_idx} <-
           find_sole_consumer_stage(indexed, mul_st.out_node, mul_idx) do
      {final_out_node, final_shape, final_size, rep_idx, extra_drop_idxs, extra_drop_temps,
       negate?, outer_negate?} =
        maybe_fold_ce_negate(indexed, ce_sum, ce_sum_idx, already_neg?, t, output_ids, consumers)

      base_idxs = [rmax_idx, sh_idx, exp_idx, rsum_idx, log_idx, mul_idx] ++ extra_drop_idxs

      base_temps =
        [
          rmax.out_node,
          sh_st.out_node,
          exp_st.out_node,
          rsum.out_node,
          log_st.out_node,
          mul_st.out_node
        ] ++ extra_drop_temps

      {in_logits, in_type, cast_idxs, cast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          logits_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      {in_targets, tgt_type, tcast_idxs, tcast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          targets_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      fused =
        {:cross_entropy_soft,
         %{
           id: ce_sum.id,
           out_node: final_out_node,
           logits: in_logits,
           targets: in_targets,
           input_type: in_type,
           target_type: tgt_type,
           negate?: negate?,
           outer_negate?: outer_negate?,
           rows: rows,
           cols: cols,
           out_shape: final_shape,
           type: t,
           size: final_size
         }}

      %{
        indices: Enum.uniq(cast_idxs ++ tcast_idxs ++ base_idxs),
        replace_idx: rep_idx,
        stage: fused,
        drop_temps: Enum.uniq(cast_temps ++ tcast_temps ++ base_temps)
      }
    else
      _ -> nil
    end
  end

  defp match_ce_soft_log_prob(
         indexed,
         rmax,
         rmax_idx,
         rows,
         cols,
         last_ax,
         t,
         nodes,
         output_ids,
         consumers
       ) do
    logits_id = rmax.input

    with true <- can_drop_node?(rmax.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
           find_sole_consumer_stage(indexed, rmax.out_node, rmax_idx),
         true <- single_output_stage?(exp_stage),
         true <- match_exp_sub_max_stage?(exp_st, logits_id, rmax.out_node),
         true <- can_drop_node?(exp_st.out_node, 2, output_ids, consumers),
         {{:reduce, rsum}, rsum_idx} <-
           find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
         true <- can_drop_node?(rsum.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = mul_st} = mul_stage, mul_idx} <-
           find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
         true <- single_output_stage?(mul_stage),
         true <- can_drop_node?(mul_st.out_node, 1, output_ids, consumers),
         {:ok, targets_id, already_neg?} <-
           match_ce_soft_mul_log_prob(
             mul_st,
             exp_st.out_node,
             rsum.out_node,
             rmax.input_shape,
             t,
             nodes
           ),
         {{:reduce, %{op: :sum, axes: [^last_ax], type: ^t, input_type: ^t} = ce_sum}, ce_sum_idx} <-
           find_sole_consumer_stage(indexed, mul_st.out_node, mul_idx) do
      {final_out_node, final_shape, final_size, rep_idx, extra_drop_idxs, extra_drop_temps,
       negate?, outer_negate?} =
        maybe_fold_ce_negate(indexed, ce_sum, ce_sum_idx, already_neg?, t, output_ids, consumers)

      base_idxs = [rmax_idx, exp_idx, rsum_idx, mul_idx] ++ extra_drop_idxs

      base_temps =
        [rmax.out_node, exp_st.out_node, rsum.out_node, mul_st.out_node] ++ extra_drop_temps

      {in_logits, in_type, cast_idxs, cast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          logits_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      {in_targets, tgt_type, tcast_idxs, tcast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          targets_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      fused =
        {:cross_entropy_soft,
         %{
           id: ce_sum.id,
           out_node: final_out_node,
           logits: in_logits,
           targets: in_targets,
           input_type: in_type,
           target_type: tgt_type,
           negate?: negate?,
           outer_negate?: outer_negate?,
           rows: rows,
           cols: cols,
           out_shape: final_shape,
           type: t,
           size: final_size
         }}

      %{
        indices: Enum.uniq(cast_idxs ++ tcast_idxs ++ base_idxs),
        replace_idx: rep_idx,
        stage: fused,
        drop_temps: Enum.uniq(cast_temps ++ tcast_temps ++ base_temps)
      }
    else
      _ -> nil
    end
  end

  defp match_ce_idx_lse_minus_gather(
         indexed,
         rmax,
         rmax_idx,
         rows,
         cols,
         last_ax,
         t,
         nodes,
         output_ids,
         consumers
       ) do
    logits_id = rmax.input

    with true <- can_drop_node?(rmax.out_node, 2, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
           find_exp_sub_max_consumer(indexed, logits_id, rmax.out_node, t, rmax_idx),
         true <- single_output_stage?(exp_stage),
         true <- can_drop_node?(exp_st.out_node, 1, output_ids, consumers),
         {{:reduce, rsum}, rsum_idx} <-
           find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
         true <- can_drop_node?(rsum.out_node, 1, output_ids, consumers),
         {{:fused_elem, final_st} = final_stage, final_idx} <-
           find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
         true <- single_output_stage?(final_stage) do
      smap = Map.new(final_st.nodes, &{&1.id, &1})

      Enum.find_value(Enum.reverse(final_st.nodes), fn cut_node ->
        if cut_node.type == t and Types.shape_size(cut_node.shape) == rows do
          with {:ok, gather_out_id, negate?} <-
                 match_lse_minus_gathered_node(smap, cut_node.id, rmax.out_node, rsum.out_node),
               true <- can_drop_node?(gather_out_id, 1, output_ids, consumers),
               {:ok, idx_id, idx_type, gather_idxs, gather_temps} <-
                 match_take_along_last_axis(
                   indexed,
                   gather_out_id,
                   logits_id,
                   rmax.input_shape,
                   rows,
                   nodes,
                   output_ids,
                   consumers
                 ),
               base_idxs = Enum.uniq([rmax_idx, exp_idx, rsum_idx] ++ gather_idxs),
               base_temps =
                 Enum.uniq(
                   [rmax.out_node, exp_st.out_node, rsum.out_node, gather_out_id] ++ gather_temps
                 ),
               {:ok, tail_stage} <-
                 split_fused_elem_stage(final_st, cut_node.id, base_temps, nodes) do
            tail_inputs = if tail_stage, do: elem(tail_stage, 1).inputs, else: []

            {in_logits, in_type, cast_idxs, cast_temps} =
              maybe_fold_ln_input_cast(
                indexed,
                logits_id,
                t,
                base_idxs ++ [final_idx],
                output_ids,
                consumers,
                nodes,
                tail_inputs
              )

            fused =
              {:cross_entropy_idx,
               %{
                 id: final_st.id,
                 out_node: cut_node.id,
                 logits: in_logits,
                 indices: idx_id,
                 input_type: in_type,
                 indices_type: idx_type,
                 negate?: negate?,
                 rows: rows,
                 cols: cols,
                 out_shape: cut_node.shape,
                 type: t,
                 size: Types.shape_size(cut_node.shape)
               }}

            %{
              indices: Enum.uniq(cast_idxs ++ base_idxs),
              replace_idx: final_idx,
              stage: fused,
              tail_stage: tail_stage,
              drop_temps: Enum.uniq(cast_temps ++ base_temps)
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

  defp match_ce_idx_log_softmax_gather(
         indexed,
         rmax,
         rmax_idx,
         rows,
         cols,
         last_ax,
         t,
         nodes,
         output_ids,
         consumers
       ) do
    logits_id = rmax.input

    with true <- can_drop_node?(rmax.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = sh_st} = sh_stage, sh_idx} <-
           find_sole_consumer_stage(indexed, rmax.out_node, rmax_idx),
         true <- single_output_stage?(sh_stage),
         true <- match_sub_bcast_stage?(sh_st, logits_id, rmax.out_node),
         true <- can_drop_node?(sh_st.out_node, 2, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
           find_exp_consumer(indexed, sh_st.out_node, t, sh_idx),
         true <- single_output_stage?(exp_stage),
         true <- can_drop_node?(exp_st.out_node, 1, output_ids, consumers),
         {{:reduce, rsum}, rsum_idx} <-
           find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
         true <- can_drop_node?(rsum.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = log_st} = log_stage, log_idx} <-
           find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
         true <- single_output_stage?(log_stage),
         true <- match_unary_op_stage?(log_st, :log, rsum.out_node),
         true <- can_drop_node?(log_st.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = lp_st} = lp_stage, lp_idx} <-
           find_sole_consumer_stage(indexed, log_st.out_node, log_idx),
         true <- single_output_stage?(lp_stage),
         true <- match_sub_bcast_stage?(lp_st, sh_st.out_node, log_st.out_node),
         true <- can_drop_node?(lp_st.out_node, 1, output_ids, consumers),
         {{:gather, g_st}, g_idx} <- find_sole_consumer_stage(indexed, lp_st.out_node, lp_idx),
         {:ok, idx_id, idx_type, gather_idxs, gather_temps} <-
           match_take_along_last_axis(
             indexed,
             g_st.out_node,
             lp_st.out_node,
             rmax.input_shape,
             rows,
             nodes,
             output_ids,
             consumers
           ) do
      {final_out_node, final_shape, final_size, rep_idx, extra_drop_idxs, extra_drop_temps,
       negate?} =
        maybe_fold_gather_squeeze_negate(indexed, g_st, g_idx, t, output_ids, consumers)

      base_idxs =
        Enum.uniq(
          [rmax_idx, sh_idx, exp_idx, rsum_idx, log_idx, lp_idx] ++
            Enum.reject(gather_idxs, &(&1 == rep_idx)) ++ extra_drop_idxs
        )

      base_temps =
        Enum.uniq(
          [
            rmax.out_node,
            sh_st.out_node,
            exp_st.out_node,
            rsum.out_node,
            log_st.out_node,
            lp_st.out_node
          ] ++ gather_temps ++ extra_drop_temps
        )

      {in_logits, in_type, cast_idxs, cast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          logits_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      fused =
        {:cross_entropy_idx,
         %{
           id: g_st.id,
           out_node: final_out_node,
           logits: in_logits,
           indices: idx_id,
           input_type: in_type,
           indices_type: idx_type,
           negate?: negate?,
           rows: rows,
           cols: cols,
           out_shape: final_shape,
           type: t,
           size: final_size
         }}

      %{
        indices: Enum.uniq(cast_idxs ++ base_idxs),
        replace_idx: rep_idx,
        stage: fused,
        drop_temps: Enum.uniq(cast_temps ++ base_temps)
      }
    else
      _ -> nil
    end
  end

  defp match_sub_bcast_stage?(%{nodes: st_nodes, out_node: out_id, shape: shape}, lhs_id, rhs_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    with %{op: :subtract, args: [^lhs_id, rb_id]} <- Map.get(smap, out_id),
         true <- identity_bcast?(Map.get(smap, rb_id), rhs_id, tuple_size(shape)) do
      true
    else
      _ -> false
    end
  end

  defp match_unary_op_stage?(%{nodes: [%{op: op, args: [arg_id]}]}, op, arg_id), do: true
  defp match_unary_op_stage?(_, _, _), do: false

  defp find_exp_consumer(indexed, src_id, dtype, after_idx) do
    Enum.find(indexed, fn
      {{:fused_elem, %{type: ^dtype, nodes: [%{op: :exp, args: [^src_id]}]}}, idx}
      when idx > after_idx ->
        true

      _ ->
        false
    end)
  end

  defp find_exp_sub_max_consumer(indexed, src_id, max_id, dtype, after_idx) do
    Enum.find(indexed, fn
      {{:fused_elem, %{type: ^dtype} = st}, idx} when idx > after_idx ->
        match_exp_sub_max_stage?(st, src_id, max_id)

      _ ->
        false
    end)
  end

  defp match_ce_soft_mul_log_softmax(
         %{nodes: st_nodes, out_node: out_id},
         sh_id,
         log_id,
         logits_shape,
         t,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    rank = tuple_size(logits_shape)
    {mul_id, outer_neg?} = peel_negate(out_id, smap)

    with %{op: :multiply, args: [a, b]} <- Map.get(smap, mul_id) do
      check_pair = fn lp_cand, tgt_cand ->
        {tgt_id, tgt_neg?} = peel_negate(tgt_cand, smap)
        tnode = Map.get(all_nodes, tgt_id)

        if tnode != nil and tnode.shape == logits_shape and tnode.type == t and
             not Map.has_key?(smap, tgt_id) do
          case Map.get(smap, lp_cand) do
            %{op: :subtract, args: [^sh_id, lb_id]} ->
              if identity_bcast?(Map.get(smap, lb_id), log_id, rank) do
                {:ok, tgt_id, outer_neg? != tgt_neg?}
              else
                :error
              end

            %{op: :subtract, args: [lb_id, ^sh_id]} ->
              if identity_bcast?(Map.get(smap, lb_id), log_id, rank) do
                {:ok, tgt_id, outer_neg? == tgt_neg?}
              else
                :error
              end

            _ ->
              :error
          end
        else
          :error
        end
      end

      case check_pair.(a, b) do
        {:ok, _, _} = ok -> ok
        :error -> check_pair.(b, a)
      end
    else
      _ -> :error
    end
  end

  defp match_ce_soft_mul_log_prob(
         %{nodes: st_nodes, out_node: out_id},
         exp_id,
         sum_id,
         logits_shape,
         t,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    rank = tuple_size(logits_shape)
    {mul_id, outer_neg?} = peel_negate(out_id, smap)

    with %{op: :multiply, args: [a, b]} <- Map.get(smap, mul_id) do
      check_pair = fn lp_cand, tgt_cand ->
        {tgt_id, tgt_neg?} = peel_negate(tgt_cand, smap)
        tnode = Map.get(all_nodes, tgt_id)

        with true <-
               tnode != nil and tnode.shape == logits_shape and tnode.type == t and
                 not Map.has_key?(smap, tgt_id),
             %{op: :log, args: [div_id]} <- Map.get(smap, lp_cand),
             %{op: :divide, args: [^exp_id, sb_id]} <- Map.get(smap, div_id),
             true <- identity_bcast?(Map.get(smap, sb_id), sum_id, rank) do
          {:ok, tgt_id, outer_neg? != tgt_neg?}
        else
          _ -> :error
        end
      end

      case check_pair.(a, b) do
        {:ok, _, _} = ok -> ok
        :error -> check_pair.(b, a)
      end
    else
      _ -> :error
    end
  end

  defp peel_negate(id, smap) do
    case Map.get(smap, id) do
      %{op: :negate, args: [inner]} -> {inner, true}
      _ -> {id, false}
    end
  end

  defp maybe_fold_ce_negate(indexed, ce_sum, ce_sum_idx, already_neg?, t, output_ids, consumers) do
    with true <- can_drop_node?(ce_sum.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t, nodes: [%{op: :negate, args: [arg]}]} = neg_st} = neg_stage,
          neg_idx}
         when arg == ce_sum.out_node <-
           find_sole_consumer_stage(indexed, ce_sum.out_node, ce_sum_idx),
         true <- single_output_stage?(neg_stage) do
      {neg_st.out_node, neg_st.shape, neg_st.size, neg_idx, [ce_sum_idx], [ce_sum.out_node],
       not already_neg?, true}
    else
      _ ->
        {ce_sum.out_node, ce_sum.out_shape, ce_sum.size, ce_sum_idx, [], [], already_neg?, false}
    end
  end

  defp match_lse_minus_gathered_node(smap, cut_id, max_id, sum_id) do
    {inner_id, flip?} =
      case Map.get(smap, cut_id) do
        %{op: :negate, args: [a]} ->
          case Map.get(smap, a) do
            %{op: :squeeze, args: [b]} -> {b, true}
            _ -> {a, true}
          end

        %{op: :squeeze, args: [a]} ->
          case Map.get(smap, a) do
            %{op: :negate, args: [b]} -> {b, true}
            _ -> {a, false}
          end

        _ ->
          {cut_id, false}
      end

    is_lse? = fn id ->
      with %{op: :add, args: [a, b]} <- Map.get(smap, id) do
        (a == max_id and match?(%{op: :log, args: [^sum_id]}, Map.get(smap, b))) or
          (b == max_id and match?(%{op: :log, args: [^sum_id]}, Map.get(smap, a)))
      else
        _ -> false
      end
    end

    case Map.get(smap, inner_id) do
      %{op: :subtract, args: [lhs, rhs]} ->
        cond do
          is_lse?.(lhs) and not Map.has_key?(smap, rhs) -> {:ok, rhs, not flip?}
          is_lse?.(rhs) and not Map.has_key?(smap, lhs) -> {:ok, lhs, flip?}
          true -> :error
        end

      _ ->
        :error
    end
  end

  defp maybe_fold_gather_squeeze_negate(indexed, g_st, g_idx, t, output_ids, consumers) do
    with true <- can_drop_node?(g_st.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = post_st} = post_stage, post_idx} <-
           find_sole_consumer_stage(indexed, g_st.out_node, g_idx),
         true <- single_output_stage?(post_stage),
         {:ok, negate?} <- match_squeeze_and_or_negate(post_st, g_st.out_node) do
      {post_st.out_node, post_st.shape, post_st.size, post_idx, [g_idx], [g_st.out_node], negate?}
    else
      _ ->
        {g_st.out_node, g_st.out_shape, g_st.size, g_idx, [], [], false}
    end
  end

  defp match_squeeze_and_or_negate(%{nodes: st_nodes, out_node: out_id}, src_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :negate, args: [^src_id]} ->
        {:ok, true}

      %{op: :negate, args: [sq_id]} ->
        if match?(%{op: :squeeze, args: [^src_id]}, Map.get(smap, sq_id)),
          do: {:ok, true},
          else: :error

      %{op: :squeeze, args: [^src_id]} ->
        {:ok, false}

      %{op: :squeeze, args: [neg_id]} ->
        if match?(%{op: :negate, args: [^src_id]}, Map.get(smap, neg_id)),
          do: {:ok, true},
          else: :error

      _ ->
        :error
    end
  end

  defp match_take_along_last_axis(
         indexed,
         gather_out_id,
         expected_src_id,
         src_shape,
         rows,
         all_nodes,
         output_ids,
         consumers
       ) do
    rank = tuple_size(src_shape)
    expected_axes = Enum.to_list(0..(rank - 1)//1)
    outer_dims = src_shape |> Tuple.to_list() |> Enum.take(rank - 1)
    expected_cat_in_shape = List.to_tuple(outer_dims ++ [1, 1])

    with {{:gather, %{input: ^expected_src_id, axes: ^expected_axes} = g_st}, g_idx} <-
           find_stage_producing_any(indexed, gather_out_id),
         {{:concatenate, %{axis: ^rank, inputs: cat_ins} = cat_st}, cat_idx} <-
           find_stage_producing_any(indexed, g_st.indices),
         true <- length(cat_ins) == rank,
         true <- Enum.all?(cat_ins, &(&1.shape == expected_cat_in_shape)),
         {iota_ins, [last_in]} = Enum.split(cat_ins, rank - 1),
         {idx_root_id, view_idxs, view_temps} <-
           unwrap_droppable_view_chain(indexed, last_in.id, output_ids, consumers),
         idx_node = Map.fetch!(all_nodes, idx_root_id),
         true <- Types.int_type?(idx_node.type),
         true <- compatible_gather_idx_type?(idx_node.type, cat_st.type),
         true <- Types.shape_size(idx_node.shape) == rows,
         protected_ids = MapSet.new([last_in.id, idx_root_id]),
         {:ok, iota_idxs, iota_temps} <-
           verify_take_along_iotas(indexed, iota_ins, protected_ids, output_ids, consumers) do
      cat_drop =
        if can_drop_node?(cat_st.out_node, 1, output_ids, consumers) do
          {[cat_idx | Enum.uniq(iota_idxs ++ view_idxs)],
           [cat_st.out_node | Enum.uniq(iota_temps ++ view_temps)]}
        else
          {[], []}
        end

      {extra_idxs, extra_temps} = cat_drop
      {:ok, idx_root_id, idx_node.type, [g_idx | extra_idxs], extra_temps}
    else
      _ -> :error
    end
  end

  defp compatible_gather_idx_type?(idx_type, cat_type) when idx_type == cat_type, do: true
  defp compatible_gather_idx_type?({:s, w1}, {:s, w2}) when w1 <= w2, do: true
  defp compatible_gather_idx_type?({:u, w1}, {:u, w2}) when w1 <= w2, do: true
  defp compatible_gather_idx_type?({:u, w1}, {:s, w2}) when w1 < w2, do: true
  defp compatible_gather_idx_type?(_, _), do: false

  defp verify_take_along_iotas(indexed, iota_ins, protected_ids, output_ids, consumers) do
    iota_ins
    |> Enum.with_index()
    |> Enum.reduce_while({:ok, [], []}, fn {%{id: iid}, ax}, {:ok, idxs, temps} ->
      case find_stage_producing_any(indexed, iid) do
        {{:fused_elem, %{nodes: [%{op: :iota, axis: ^ax}]} = st} = stage, idx} ->
          if single_output_stage?(stage) and
               st.type in [{:s, 32}, {:s, 64}, {:u, 32}, {:u, 64}] do
            if not MapSet.member?(protected_ids, iid) and
                 can_drop_node?(iid, 1, output_ids, consumers) do
              {:cont, {:ok, [idx | idxs], [st.out_node | temps]}}
            else
              {:cont, {:ok, idxs, temps}}
            end
          else
            {:halt, :error}
          end

        _ ->
          {:halt, :error}
      end
    end)
  end

  defp unwrap_droppable_view_chain(indexed, nid, output_ids, consumers) do
    case find_stage_producing_any(indexed, nid) do
      {{:view_alias, st}, idx} ->
        if zero_offset_view_alias?(st) and can_drop_node?(nid, 1, output_ids, consumers) do
          {root, idxs, temps} =
            unwrap_droppable_view_chain(indexed, st.src, output_ids, consumers)

          {root, [idx | idxs], [nid | temps]}
        else
          {nid, [], []}
        end

      _ ->
        {nid, [], []}
    end
  end
end
