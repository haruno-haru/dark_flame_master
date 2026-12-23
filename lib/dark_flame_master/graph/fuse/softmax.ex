defmodule DarkFlameMaster.Graph.Fuse.Softmax do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.SymDim

  import DarkFlameMaster.Graph.Fuse.Match

  @fast_float_types GraphOps.fast_float_types()

  @doc false
  def fuse_softmax_stages(stages, nodes, output_ids, elim) do
    consumers = Stage.count_stage_consumers(stages)

    case find_softmax_match(stages, nodes, output_ids, consumers) do
      nil ->
        {stages, elim}

      %{indices: drop_indices, replace_idx: rep_idx, stage: fused, drop_temps: drop_temps} ->
        drop_set = MapSet.new(drop_indices)

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> [fused]
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_softmax_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp find_softmax_match(stages, nodes, output_ids, consumers) do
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

        src_id = rmax.input
        cols_ok? = SymDim.static_gte?(cols, 1) or not SymDim.static_int?(cols)

        if rmax.axes == [last_ax] and cols_ok? and not SymDim.static_eq?(rows, 0) and
             not MapSet.member?(output_ids, rmax.out_node) and
             Map.get(consumers, rmax.out_node, 0) == 1 do
          with {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
                 find_sole_consumer_stage(indexed, rmax.out_node, rmax_idx),
               true <- single_output_stage?(exp_stage),
               true <- match_exp_sub_max_stage?(exp_st, src_id, rmax.out_node),
               true <- not MapSet.member?(output_ids, exp_st.out_node),
               true <- Map.get(consumers, exp_st.out_node, 0) == 2,
               {{:reduce, rsum}, rsum_idx} <-
                 find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
               true <- not MapSet.member?(output_ids, rsum.out_node),
               true <- Map.get(consumers, rsum.out_node, 0) == 1,
               {:ok, div_st, div_idx, out_t, inv_drop_idxs, inv_drop_temps} <-
                 match_softmax_norm_tail(
                   indexed,
                   rsum.out_node,
                   rsum_idx,
                   exp_st.out_node,
                   t,
                   output_ids,
                   consumers
                 ) do
            # Optionally fold an upstream sole-consumer scale + mask/bias stage right into softmax!
            {in_id, scale, mask_id, mask_type, mask_shape, mask_mode, mask_fill, mask_additive?,
             extra_drop_idx, extra_drop_temp} =
              maybe_match_pre_mask_stage(
                indexed,
                src_id,
                rmax.input_shape,
                t,
                output_ids,
                consumers,
                nodes
              )

            fused =
              {:softmax,
               %{
                 id: div_st.id,
                 out_node: div_st.out_node,
                 input: in_id,
                 input_type: t,
                 in_shape: rmax.input_shape,
                 scale: scale,
                 mask: mask_id,
                 mask_type: mask_type,
                 mask_shape: mask_shape,
                 mask_mode: mask_mode,
                 mask_fill: mask_fill,
                 mask_additive?: mask_additive?,
                 rows: rows,
                 cols: cols,
                 out_shape: div_st.shape,
                 type: out_t,
                 size: div_st.size
               }}

            %{
              indices: extra_drop_idx ++ [rmax_idx, exp_idx, rsum_idx | inv_drop_idxs],
              replace_idx: div_idx,
              stage: fused,
              drop_temps:
                extra_drop_temp ++
                  [rmax.out_node, exp_st.out_node, rsum.out_node | inv_drop_temps]
            }
          else
            _ -> nil
          end
        end

      _ ->
        nil
    end)
  end

  defp match_softmax_norm_tail(indexed, rsum_out, rsum_idx, exp_out, t, output_ids, consumers) do
    case find_sole_consumer_stage(indexed, rsum_out, rsum_idx) do
      {{:fused_elem, %{type: out_t} = div_st} = div_stage, div_idx} ->
        if single_output_stage?(div_stage) and
             (out_t == t or (t == {:f, 32} and out_t in [{:f, 16}, {:bf, 16}])) and
             match_div_sum_stage?(div_st, exp_out, rsum_out, out_t != t) do
          {:ok, div_st, div_idx, out_t, [], []}
        else
          # Try Axon 2-op reciprocal form: inv = 1.0 / sum -> out = exp * broadcast(inv)
          with true <- single_output_stage?(div_stage) and out_t == t,
               true <- not MapSet.member?(output_ids, div_st.out_node),
               true <- Map.get(consumers, div_st.out_node, 0) == 1,
               true <- match_reciprocal_sum_stage?(div_st, rsum_out),
               {{:fused_elem, %{type: mul_out_t} = mul_st} = mul_stage, mul_idx} <-
                 find_sole_consumer_stage(indexed, div_st.out_node, div_idx),
               true <- single_output_stage?(mul_stage),
               true <- mul_out_t == t or (t == {:f, 32} and mul_out_t in [{:f, 16}, {:bf, 16}]),
               true <- match_mul_inv_stage?(mul_st, exp_out, div_st.out_node, mul_out_t != t) do
            {:ok, mul_st, mul_idx, mul_out_t, [div_idx], [div_st.out_node]}
          else
            _ -> :error
          end
        end

      _ ->
        :error
    end
  end

  defp match_reciprocal_sum_stage?(%{nodes: st_nodes, out_node: out_id}, sum_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :divide, args: [one_id, ^sum_id]} ->
        match?({:ok, v} when v == 1.0, eval_const_node(one_id, smap))

      %{op: :pow, args: [^sum_id, neg1_id]} ->
        match?({:ok, v} when v == -1.0, eval_const_node(neg1_id, smap))

      _ ->
        false
    end
  end

  defp match_mul_inv_stage?(
         %{nodes: st_nodes, out_node: out_id, inputs: inputs, size: size},
         exp_id,
         inv_id,
         has_cast?
       ) do
    if Enum.sort(inputs) != Enum.sort([exp_id, inv_id]) do
      false
    else
      smap = Map.new(st_nodes, &{&1.id, &1})
      core_id = unwrap_trailing_reshapes(out_id, smap, size)

      mul_id =
        if has_cast? do
          case Map.get(smap, core_id) do
            %{op: :as_type, args: [inner_id]} -> unwrap_trailing_reshapes(inner_id, smap, size)
            _ -> nil
          end
        else
          core_id
        end

      case Map.get(smap, mul_id) do
        %{op: :multiply, args: [^exp_id, ib_id], shape: mul_shape} ->
          ib_id == inv_id or identity_bcast?(Map.get(smap, ib_id), inv_id, tuple_size(mul_shape))

        %{op: :multiply, args: [ib_id, ^exp_id], shape: mul_shape} ->
          ib_id == inv_id or identity_bcast?(Map.get(smap, ib_id), inv_id, tuple_size(mul_shape))

        _ ->
          false
      end
    end
  end

  defp maybe_match_pre_mask_stage(
         indexed,
         src_id,
         input_shape,
         dtype,
         output_ids,
         consumers,
         all_nodes
       ) do
    # src_id is consumed by rmax AND exp_st (exactly 2 consumers!)
    if not MapSet.member?(output_ids, src_id) and Map.get(consumers, src_id, 0) == 2 do
      case find_stage_producing(indexed, src_id) do
        {{:fused_elem, pre_st}, pre_idx} ->
          case match_scale_mask_stage(pre_st, input_shape, dtype, indexed, all_nodes) do
            {:ok, x_id, scale, mask_id, mask_type, mask_shape, mask_mode, fill_val,
             mask_additive?} ->
              {x_id, scale, mask_id, mask_type, mask_shape, mask_mode, fill_val, mask_additive?,
               [pre_idx], [src_id]}

            :error ->
              {src_id, nil, nil, nil, nil, nil, nil, false, [], []}
          end

        _ ->
          {src_id, nil, nil, nil, nil, nil, nil, false, [], []}
      end
    else
      {src_id, nil, nil, nil, nil, nil, nil, false, [], []}
    end
  end

  defp match_scale_mask_stage(
         %{nodes: st_nodes, out_node: out_id},
         out_shape,
         dtype,
         indexed,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :select, args: [mask_expr_id, true_id, false_id]} ->
        with {:ok, fill_val} <- eval_const_node(false_id, smap),
             {:ok, mask_id, mask_shape, mask_mode} <-
               extract_mask_input(mask_expr_id, out_shape, smap, all_nodes),
             {:ok, x_id, scale} <-
               extract_optional_scale(true_id, smap, all_nodes, out_shape, dtype) do
          norm_fill = if fill_val == :neg_infinity, do: :neg_infinity, else: fill_val * 1.0
          {:ok, x_id, scale, mask_id, {:u, 8}, mask_shape, mask_mode, norm_fill, false}
        else
          _ -> :error
        end

      %{op: :add, args: [a, b]} ->
        match_additive_scale_mask(a, b, out_shape, dtype, smap, indexed, all_nodes) ||
          match_additive_scale_mask(b, a, out_shape, dtype, smap, indexed, all_nodes) ||
          :error

      %{op: op} when op in [:multiply, :divide] ->
        case extract_optional_scale(out_id, smap, all_nodes, out_shape, dtype) do
          {:ok, x_id, scale} when is_number(scale) ->
            {:ok, x_id, scale, nil, nil, nil, nil, nil, false}

          _ ->
            :error
        end

      _ ->
        :error
    end
  end

  defp match_additive_scale_mask(
         scores_id,
         bias_id,
         out_shape,
         dtype,
         smap,
         indexed,
         all_nodes
       ) do
    with {:ok, x_id, scale} <-
           extract_optional_scale(scores_id, smap, all_nodes, out_shape, dtype),
         {:ok, mask_id, mask_type, mask_shape, mask_mode, fill_val, mask_additive?} <-
           extract_additive_bias_input(bias_id, out_shape, smap, indexed, all_nodes) do
      {:ok, x_id, scale, mask_id, mask_type, mask_shape, mask_mode, fill_val, mask_additive?}
    else
      _ -> nil
    end
  end

  @doc false
  def extract_additive_bias_input(expr_id, out_shape, smap, indexed, all_nodes) do
    case eval_const_node(expr_id, smap) do
      {:ok, v} when is_number(v) and v == 0.0 ->
        {:ok, nil, nil, nil, nil, nil, false}

      _ ->
        case extract_inline_select_bias(expr_id, out_shape, smap, all_nodes) do
          {:ok, mask_id, mask_shape, mask_mode, norm_fill} ->
            {:ok, mask_id, {:u, 8}, mask_shape, mask_mode, norm_fill, true}

          :error ->
            case extract_external_float_bias(expr_id, out_shape, smap, indexed, all_nodes) do
              {:ok, bid, btype, bshape, mode, kind} ->
                {:ok, bid, btype, bshape, mode, kind, false}

              :error ->
                :error
            end
        end
    end
  end

  defp extract_inline_select_bias(expr_id, out_shape, smap, all_nodes) do
    {sel_id, outer_axes} =
      case Map.get(smap, expr_id) do
        %{op: :broadcast, args: [cid], axes: ax} -> {cid, ax}
        _ -> {expr_id, nil}
      end

    case Map.get(smap, sel_id) do
      %{op: :select, args: [mask_expr_id, zero_id, fill_id]} ->
        with {:ok, z} when is_number(z) and z == 0.0 <- eval_const_node(zero_id, smap),
             {:ok, fill_val} <- eval_const_node(fill_id, smap),
             true <-
               fill_val == :neg_infinity or (is_number(fill_val) and fill_val <= -1.0e4),
             {:ok, mask_id, mask_shape, mask_mode} <-
               extract_mask_input_with_outer(
                 mask_expr_id,
                 outer_axes,
                 out_shape,
                 smap,
                 all_nodes
               ) do
          norm_fill = if fill_val == :neg_infinity, do: :neg_infinity, else: fill_val * 1.0
          {:ok, mask_id, mask_shape, mask_mode, norm_fill}
        else
          _ -> :error
        end

      _ ->
        :error
    end
  end

  defp extract_mask_input_with_outer(mask_expr_id, nil, out_shape, smap, all_nodes) do
    extract_mask_input(mask_expr_id, out_shape, smap, all_nodes)
  end

  defp extract_mask_input_with_outer(mask_expr_id, outer_axes, out_shape, smap, all_nodes) do
    {mid, inner_axes} =
      case Map.get(smap, mask_expr_id) do
        %{op: :broadcast, args: [cid], axes: ax} -> {cid, ax}
        nil -> {mask_expr_id, :direct}
        _ -> {nil, nil}
      end

    if is_integer(mid) and not Map.has_key?(smap, mid) do
      mnode = Map.fetch!(all_nodes, mid)

      composed_axes =
        case inner_axes do
          :direct -> outer_axes
          ax when is_list(ax) -> Enum.map(ax, &Enum.at(outer_axes, &1))
          _ -> nil
        end

      if mnode.type == {:u, 8} and is_list(composed_axes) do
        case classify_mask_broadcast(mnode.shape, composed_axes, out_shape) do
          {:ok, mode} -> {:ok, mid, mnode.shape, mode}
          :error -> :error
        end
      else
        :error
      end
    else
      :error
    end
  end

  defp extract_external_float_bias(expr_id, out_shape, smap, indexed, all_nodes) do
    {bid, axes} =
      case Map.get(smap, expr_id) do
        %{op: :broadcast, args: [cid], axes: ax} -> {cid, ax}
        nil -> {expr_id, :direct}
        _ -> {nil, nil}
      end

    if is_integer(bid) and not Map.has_key?(smap, bid) do
      bnode = Map.fetch!(all_nodes, bid)

      cond do
        bnode.type not in @fast_float_types ->
          :error

        upstream_zero_bias_stage?(indexed, bid) ->
          {:ok, nil, nil, nil, nil, nil}

        true ->
          case classify_mask_broadcast(bnode.shape, axes, out_shape) do
            {:ok, mode} ->
              kind =
                if upstream_binary_mask_bias_stage?(indexed, bid),
                  do: :bias_binary,
                  else: :bias_general

              {:ok, bid, bnode.type, bnode.shape, mode, kind}

            :error ->
              :error
          end
      end
    else
      :error
    end
  end

  defp upstream_zero_bias_stage?(indexed, bid) do
    raw_id = unwrap_readonly_view_alias(indexed, bid)

    case find_stage_producing(indexed, raw_id) do
      {{:fused_elem, %{nodes: st_nodes, out_node: out_id}}, _idx} ->
        smap = Map.new(st_nodes, &{&1.id, &1})
        match?({:ok, v} when is_number(v) and v == 0.0, eval_const_node(out_id, smap))

      _ ->
        false
    end
  end

  defp extreme_neg_mask_fill?(:neg_infinity), do: true
  defp extreme_neg_mask_fill?(fv) when is_number(fv) and fv <= -1.0e37, do: true
  defp extreme_neg_mask_fill?(_), do: false

  defp upstream_binary_mask_bias_stage?(indexed, bid) do
    raw_id = unwrap_readonly_view_alias(indexed, bid)

    case find_stage_producing(indexed, raw_id) do
      {{:fused_elem, %{nodes: st_nodes, out_node: out_id}}, _idx} ->
        smap = Map.new(st_nodes, &{&1.id, &1})

        case Map.get(smap, out_id) do
          %{op: :select, args: [_m, zero_id, fill_id]} ->
            with {:ok, z} when is_number(z) and z == 0.0 <- eval_const_node(zero_id, smap),
                 {:ok, fv} <- eval_const_node(fill_id, smap) do
              extreme_neg_mask_fill?(fv)
            else
              _ -> false
            end

          _ ->
            false
        end

      _ ->
        false
    end
  end

  defp unwrap_readonly_view_alias(indexed, nid) do
    case find_stage_producing(indexed, nid) do
      {{:view_alias, va}, _idx} ->
        if zero_offset_view_alias?(va),
          do: unwrap_readonly_view_alias(indexed, va.src),
          else: nid

      _ ->
        nid
    end
  end

  @doc false
  def extract_mask_input(expr_id, out_shape, smap, all_nodes) do
    {mid, axes} =
      case Map.get(smap, expr_id) do
        %{op: :broadcast, args: [cid], axes: ax} -> {cid, ax}
        nil -> {expr_id, :direct}
        _ -> {nil, nil}
      end

    if is_integer(mid) and not Map.has_key?(smap, mid) do
      mnode = Map.fetch!(all_nodes, mid)

      if mnode.type == {:u, 8} do
        case classify_mask_broadcast(mnode.shape, axes, out_shape) do
          {:ok, mode} -> {:ok, mid, mnode.shape, mode}
          :error -> :error
        end
      else
        :error
      end
    else
      :error
    end
  end

  defp classify_mask_broadcast(mshape, :direct, out_shape) when mshape == out_shape,
    do: {:ok, :full}

  defp classify_mask_broadcast(mshape, axes, out_shape)
       when mshape == out_shape and is_list(axes) do
    rank = tuple_size(out_shape)
    if axes == Enum.to_list(0..(rank - 1)//1), do: {:ok, :full}, else: :error
  end

  defp classify_mask_broadcast(mshape, axes, out_shape) when is_list(axes) do
    rank = tuple_size(out_shape)
    mdims = Tuple.to_list(mshape)

    if rank >= 2 and length(mdims) == length(axes) and axes == Enum.uniq(Enum.sort(axes)) do
      cols = elem(out_shape, rank - 1)
      seq_rows = elem(out_shape, rank - 2)
      batch = elem(out_shape, 0)

      # Map each target axis to the mask dim that lands on it (default 1 for broadcast-inserted axes)
      mapped = Map.new(Enum.zip(axes, mdims))
      c_dim = Map.get(mapped, rank - 1, 1)
      s_dim = Map.get(mapped, rank - 2, 1)
      b_dim = Map.get(mapped, 0, 1)

      non_unit_axes =
        mapped
        |> Enum.filter(fn {_ax, dim} -> not SymDim.static_eq?(dim, 1) end)
        |> Enum.map(&elem(&1, 0))
        |> Enum.sort()

      cond do
        c_dim != cols ->
          :error

        non_unit_axes == [rank - 1] ->
          {:ok, :col}

        non_unit_axes == [rank - 2, rank - 1] and s_dim == seq_rows ->
          {:ok, :seq_col}

        rank >= 3 and non_unit_axes == [0, rank - 1] and b_dim == batch ->
          {:ok, :batch_col}

        rank >= 4 and non_unit_axes == [0, rank - 2, rank - 1] and b_dim == batch and
            s_dim == seq_rows ->
          {:ok, :batch_seq_col}

        rank == 4 and non_unit_axes == [1, 2, 3] and Map.get(mapped, 1, 1) == elem(out_shape, 1) and
            s_dim == seq_rows ->
          {:ok, :head_seq_col}

        true ->
          :error
      end
    else
      :error
    end
  end

  defp classify_mask_broadcast(_, _, _), do: :error

  defp extract_optional_scale(expr_id, smap, all_nodes, out_shape, dtype) do
    case Map.get(smap, expr_id) do
      nil ->
        node = Map.fetch!(all_nodes, expr_id)

        if node.shape == out_shape and node.type == dtype,
          do: {:ok, expr_id, nil},
          else: :error

      %{op: :multiply, args: [a, b]} ->
        cond do
          is_nil(Map.get(smap, a)) ->
            with {:ok, s} when is_number(s) <- eval_const_node(b, smap),
                 %{shape: ^out_shape, type: ^dtype} <- Map.fetch!(all_nodes, a) do
              {:ok, a, s * 1.0}
            else
              _ -> :error
            end

          is_nil(Map.get(smap, b)) ->
            with {:ok, s} when is_number(s) <- eval_const_node(a, smap),
                 %{shape: ^out_shape, type: ^dtype} <- Map.fetch!(all_nodes, b) do
              {:ok, b, s * 1.0}
            else
              _ -> :error
            end

          true ->
            :error
        end

      %{op: :divide, args: [a, b]} ->
        if is_nil(Map.get(smap, a)) do
          with {:ok, denom} when is_number(denom) and denom != 0 <- eval_const_node(b, smap),
               %{shape: ^out_shape, type: ^dtype} <- Map.fetch!(all_nodes, a) do
            {:ok, a, 1.0 / denom}
          else
            _ -> :error
          end
        else
          :error
        end

      _ ->
        :error
    end
  end
end
