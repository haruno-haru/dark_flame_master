defmodule DarkFlameMaster.Graph.Fuse.FlashAttention do
  @moduledoc false

  alias DarkFlameMaster.Graph.Fuse.Softmax
  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  import DarkFlameMaster.Graph.Fuse.Match

  @fast_float_types GraphOps.fast_float_types()

  @doc false
  def fuse_flash_attention_stages(stages, nodes, inputs, output_ids, elim, target) do
    consumers = Stage.count_stage_consumers(stages)

    case find_flash_attention_match(stages, nodes, inputs, output_ids, consumers, target) do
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
        fuse_flash_attention_stages(new_stages, nodes, inputs, output_ids, new_elim, target)
    end
  end

  defp find_flash_attention_match(stages, nodes, inputs, output_ids, consumers, target) do
    indexed = Enum.with_index(stages)
    embedded_by_node = Map.new(Enum.filter(inputs, &(&1.kind == :embedded)), &{&1.node_id, &1})

    Enum.find_value(indexed, fn
      {{:softmax, %{type: sm_t} = sm}, sm_idx} when sm_t in @fast_float_types ->
        case parse_sdpa_softmax_shape(sm.out_shape) do
          {:ok, rank_kind, b, h_q, gqa5, s_q, s_kv} ->
            match_flash_attention_candidate(
              sm,
              sm_idx,
              rank_kind,
              b,
              h_q,
              gqa5,
              s_q,
              s_kv,
              indexed,
              nodes,
              embedded_by_node,
              output_ids,
              consumers,
              target
            )

          :error ->
            nil
        end

      _ ->
        nil
    end)
  end

  defp parse_sdpa_softmax_shape({h_q, s_q, s_kv}) do
    if SymDim.static_int?(h_q) and h_q >= 1 do
      {:ok, :d3, 1, h_q, nil, s_q, s_kv}
    else
      :error
    end
  end

  defp parse_sdpa_softmax_shape({b, h_q, s_q, s_kv}) do
    if SymDim.static_int?(h_q) and h_q >= 1 do
      {:ok, :d4, b, h_q, nil, s_q, s_kv}
    else
      :error
    end
  end

  defp parse_sdpa_softmax_shape({b, h_kv, g, s_q, s_kv}) do
    if SymDim.static_int?(h_kv) and h_kv >= 1 and SymDim.static_int?(g) and g >= 1 do
      {:ok, :d5, b, h_kv * g, {h_kv, g}, s_q, s_kv}
    else
      :error
    end
  end

  defp parse_sdpa_softmax_shape(_), do: :error

  defp match_flash_attention_candidate(
         sm,
         sm_idx,
         rank_kind,
         b,
         h_q,
         gqa5,
         s_q,
         s_kv,
         indexed,
         nodes,
         embedded_by_node,
         output_ids,
         consumers,
         target
       ) do
    s_kv_ok? = SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)
    s_q_ok? = SymDim.static_gte?(s_q, 1) or not SymDim.static_int?(s_q)

    with true <- s_kv_ok? and s_q_ok?,
         true <- not MapSet.member?(output_ids, sm.input),
         true <- not MapSet.member?(output_ids, sm.out_node),
         true <- Map.get(consumers, sm.input, 0) == 1,
         true <- Map.get(consumers, sm.out_node, 0) == 1,
         {:ok, qk_dot, qk_idx, fa_type, pre_scale, pre_mask, pre_mask_type, pre_mask_shape,
          pre_mask_mode, pre_mask_fill, pre_mask_additive?, pre_drop_idxs, pre_drop_temps} <-
           resolve_sdpa_qk_producer(sm, indexed, nodes, output_ids, consumers),
         {:ok, d, k_layout, h_kv_dot} <-
           match_sdpa_qk_bmm(qk_dot, rank_kind, b, h_q, gqa5, s_q, s_kv, fa_type),
         {:ok, pv_dot, pv_idx, post_drop_idxs, post_drop_temps} <-
           resolve_sdpa_pv_consumer(
             sm,
             sm_idx,
             fa_type,
             indexed,
             output_ids,
             consumers
           ),
         true <-
           sdpa_pv_bmm?(pv_dot, rank_kind, b, h_q, gqa5, s_q, s_kv, d, k_layout, fa_type),
         raw_mask_mode = pre_mask_mode || Map.get(sm, :mask_mode),
         eff_mask_mode =
           if(rank_kind == :d3 and raw_mask_mode == :batch_col,
             do: :head_col,
             else: raw_mask_mode
           ),
         mask_info = %{
           mask: pre_mask || sm.mask,
           mask_type: pre_mask_type || Map.get(sm, :mask_type),
           mask_shape: pre_mask_shape || sm.mask_shape,
           mask_mode: eff_mask_mode,
           mask_fill: pre_mask_fill || sm.mask_fill,
           mask_additive?:
             if(pre_mask != nil,
               do: pre_mask_additive?,
               else: Map.get(sm, :mask_additive?, false)
             )
         },
         {:ok, mask_kind, mask_node, mask_type, mask_shape, mask_mode_out, mask_batched?,
          mask_drop_idxs, mask_drop_temps} <-
           classify_attention_mask(
             mask_info,
             s_q,
             s_kv,
             d,
             target,
             indexed,
             embedded_by_node,
             output_ids,
             consumers
           ),
         true <- sdpa_dims_supported?(s_q, s_kv, d, mask_kind, target) do
      scale = (sm.scale || 1.0) * (pre_scale || 1.0)
      fa_size = SymDim.mul(SymDim.mul(SymDim.mul(b, h_q), s_q), d)

      # For 4D: optionally absorb repeat_kv (GQA/MQA) on K and V in BHSD layout,
      # verifying no dropped producer output is still referenced by Q, mask, outputs, or surviving stages.
      {k_id, v_id, h_kv, rep_drop_idxs, rep_drop_temps} =
        if rank_kind == :d4 and k_layout == :bhsd do
          {rk, rv, rh_kv, r_idxs, r_temps} =
            try_absorb_repeat_kv(
              indexed,
              nodes,
              qk_dot.rhs,
              pv_dot.rhs,
              b,
              h_q,
              s_kv,
              d,
              :bhsd,
              output_ids,
              consumers
            )

          if r_idxs != [] do
            bhsd_drop_idx_set =
              MapSet.new(
                pre_drop_idxs ++
                  post_drop_idxs ++ mask_drop_idxs ++ r_idxs ++ [qk_idx, sm_idx, pv_idx]
              )

            bhsd_kept_inputs =
              [qk_dot.lhs, rk, rv, mask_node]
              |> Enum.reject(&is_nil/1)
              |> MapSet.new()

            if safe_drop_repeat_kv?(
                 indexed,
                 r_idxs,
                 bhsd_drop_idx_set,
                 bhsd_kept_inputs,
                 output_ids
               ) do
              {rk, rv, rh_kv, r_idxs, r_temps}
            else
              {qk_dot.rhs, pv_dot.rhs, h_kv_dot, [], []}
            end
          else
            {qk_dot.rhs, pv_dot.rhs, h_kv_dot, [], []}
          end
        else
          {qk_dot.rhs, pv_dot.rhs, h_kv_dot, [], []}
        end

      # For 5D GQA: optionally unwrap leading Q reshape {B,Hq,Sq,D}->{B,Hkv,G,Sq,D}
      # and absorb trailing output reshape {B,Hkv,G,Sq,D}->{B,Hq,Sq,D}
      {q_id, out_node, out_shape, rep_idx, shape5_drop_idxs, shape5_drop_temps} =
        if rank_kind == :d5 do
          unwrap_gqa_5d_views(
            indexed,
            nodes,
            qk_dot.lhs,
            pv_dot.out_node,
            pv_dot.out_shape,
            pv_idx,
            b,
            h_q,
            s_q,
            d,
            output_ids,
            consumers
          )
        else
          {qk_dot.lhs, pv_dot.out_node, pv_dot.out_shape, pv_idx, [], []}
        end

      base_drop_idxs =
        Enum.uniq(
          pre_drop_idxs ++
            post_drop_idxs ++
            mask_drop_idxs ++
            rep_drop_idxs ++
            shape5_drop_idxs ++ [qk_idx, sm_idx]
        )

      base_drop_temps =
        Enum.uniq(
          pre_drop_temps ++
            post_drop_temps ++
            mask_drop_temps ++
            rep_drop_temps ++
            shape5_drop_temps ++ [qk_dot.out_node, sm.out_node]
        )

      {q_layout_out, k_layout_out, v_layout_out, o_layout_out, q_in, k_in, v_in, final_out,
       final_shape, final_rep_idx, tr_drop_idxs, tr_drop_temps} =
        try_absorb_layout_transposes(
          rank_kind,
          indexed,
          q_id,
          k_id,
          v_id,
          out_node,
          out_shape,
          rep_idx,
          b,
          h_q,
          h_kv,
          s_q,
          s_kv,
          d,
          k_layout,
          output_ids,
          consumers,
          base_drop_idxs,
          mask_node
        )

      # Also absorb Bumblebee-style BSHD repeat_kv performed BEFORE transpose([0, 2, 1, 3]).
      # Only safe when BOTH K and V transposes were actually dropped AND no surviving stage
      # references any temp dropped by repeat_kv absorption.
      tr_drop_set = MapSet.new(tr_drop_temps)

      {final_k, final_v, final_h_kv, bshd_rep_idxs, bshd_rep_temps} =
        if k_layout_out == :bshd and v_layout_out == :bshd and h_kv == h_q and
             MapSet.member?(tr_drop_set, k_id) and MapSet.member?(tr_drop_set, v_id) do
          {rk, rv, rh_kv, r_idxs, r_temps} =
            try_absorb_repeat_kv(
              indexed,
              nodes,
              k_in,
              v_in,
              b,
              h_q,
              s_kv,
              d,
              :bshd,
              output_ids,
              consumers
            )

          if r_idxs != [] do
            drop_idx_set =
              MapSet.new(base_drop_idxs ++ tr_drop_idxs ++ r_idxs ++ [rep_idx, final_rep_idx])

            kept_fa_inputs =
              [q_in, rk, rv, mask_node]
              |> Enum.reject(&is_nil/1)
              |> MapSet.new()

            if safe_drop_repeat_kv?(indexed, r_idxs, drop_idx_set, kept_fa_inputs, output_ids) do
              {rk, rv, rh_kv, r_idxs, r_temps}
            else
              {k_in, v_in, h_kv, [], []}
            end
          else
            {k_in, v_in, h_kv, [], []}
          end
        else
          {k_in, v_in, h_kv, [], []}
        end

      fused =
        {:flash_attention,
         %{
           id: final_rep_idx,
           out_node: final_out,
           q_layout: q_layout_out,
           k_layout: k_layout_out,
           v_layout: v_layout_out,
           o_layout: o_layout_out,
           q: q_in,
           k: final_k,
           v: final_v,
           batch: b,
           heads: h_q,
           kv_heads: final_h_kv,
           seq: s_q,
           kv_seq: s_kv,
           head_dim: d,
           scale: scale * 1.0,
           mask_kind: mask_kind,
           mask: mask_node,
           mask_type: mask_type,
           mask_shape: mask_shape,
           mask_mode: mask_mode_out,
           mask_batched?: mask_batched?,
           out_shape: final_shape,
           type: fa_type,
           size: fa_size
         }}

      o_absorbed? = final_rep_idx != rep_idx

      drop_idxs =
        (base_drop_idxs ++
           tr_drop_idxs ++ bshd_rep_idxs ++ if(o_absorbed?, do: [rep_idx], else: []))
        |> Enum.uniq()
        |> Enum.reject(&(&1 == final_rep_idx))

      drop_temps =
        (base_drop_temps ++
           tr_drop_temps ++ bshd_rep_temps ++ if(o_absorbed?, do: [out_node], else: []))
        |> Enum.uniq()
        |> Enum.reject(&(&1 == final_out))

      %{
        indices: drop_idxs,
        replace_idx: final_rep_idx,
        stage: fused,
        drop_temps: drop_temps
      }
    else
      _ -> nil
    end
  end

  defp decode_min_vec(d) when is_integer(d) do
    cond do
      d <= 32 -> 1
      d <= 64 -> 2
      d <= 128 -> 4
      true -> 8
    end
  end

  defp sdpa_decode_eligible?(s_q, s_kv, d) do
    SymDim.static_int?(s_q) and s_q >= 1 and s_q <= 8 and
      (SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)) and
      is_integer(d) and d >= 8 and d <= 256 and rem(d, decode_min_vec(d)) == 0
  end

  defp sdpa_dims_supported?(s_q, s_kv, d, :kv_mask, :cpu) do
    SymDim.static_int?(s_q) and s_q >= 1 and s_q <= 8 and
      (SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)) and
      is_integer(d) and d >= 8
  end

  defp sdpa_dims_supported?(s_q, s_kv, d, :kv_mask, _target) do
    sdpa_decode_eligible?(s_q, s_kv, d)
  end

  defp sdpa_dims_supported?(s_q, s_kv, d, mask_kind, target) do
    causal_order_ok? =
      mask_kind != :causal or s_q == s_kv or
        (SymDim.static_int?(s_q) and SymDim.static_int?(s_kv) and s_q <= s_kv)

    cond do
      not causal_order_ok? ->
        false

      target == :cpu and is_integer(d) and d >= 8 and
          (SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)) ->
        if s_q == s_kv,
          do: SymDim.static_gte?(s_q, 32) or not SymDim.static_int?(s_q),
          else: true

      sdpa_decode_eligible?(s_q, s_kv, d) ->
        true

      d in [32, 64, 128] and (SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)) ->
        # For square self-attention, require S >= 32 (or dynamic) to avoid tiny-tensor overhead
        if s_q == s_kv,
          do: SymDim.static_gte?(s_q, 32) or not SymDim.static_int?(s_q),
          else: true

      true ->
        false
    end
  end

  defp resolve_sdpa_qk_producer(sm, indexed, all_nodes, output_ids, consumers) do
    sm_in_t = Map.get(sm, :input_type, sm.type)

    case find_stage_producing(indexed, sm.input) do
      {{:dot, qk_dot}, qk_idx} when qk_dot.type == sm_in_t and qk_dot.type == sm.type ->
        {:ok, qk_dot, qk_idx, sm.type, nil, nil, nil, nil, nil, nil, false, [], []}

      # Mixed-precision f16/bf16 QK -> [scale] -> as_type(:f32) -> [scale] -> [select/add mask] -> softmax(:f32 [-> f16/bf16])
      {{:fused_elem, pre_st}, pre_idx} when sm_in_t == {:f, 32} ->
        with true <- not MapSet.member?(output_ids, pre_st.out_node),
             true <- Map.get(consumers, pre_st.out_node, 0) == 1,
             {:ok, src_id, src_t, pre_scale, mask_id, mask_type, mask_shape, mask_mode, mask_fill,
              mask_additive?} <-
               match_mixed_pre_softmax_stage(
                 pre_st,
                 sm.out_shape,
                 sm.mask != nil,
                 indexed,
                 all_nodes
               ),
             true <- sm.type in [{:f, 32}, src_t],
             true <- not MapSet.member?(output_ids, src_id),
             true <- Map.get(consumers, src_id, 0) == 1,
             {{:dot, qk_dot}, qk_idx} <- find_stage_producing(indexed, src_id),
             true <- qk_dot.type == src_t do
          {:ok, qk_dot, qk_idx, src_t, pre_scale, mask_id, mask_type, mask_shape, mask_mode,
           mask_fill, mask_additive?, [pre_idx], [pre_st.out_node]}
        else
          _ -> :error
        end

      _ ->
        :error
    end
  end

  defp match_mixed_pre_softmax_stage(
         %{nodes: st_nodes, out_node: out_id},
         out_shape,
         sm_has_mask?,
         indexed,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :select, args: [mask_expr_id, true_id, false_id]} when not sm_has_mask? ->
        with {:ok, fill_val} <- eval_const_node(false_id, smap),
             {:ok, mask_id, mask_shape, mask_mode} <-
               Softmax.extract_mask_input(mask_expr_id, out_shape, smap, all_nodes),
             {:ok, x_id, src_t, scale} <-
               extract_mixed_scale_and_cast(true_id, smap, all_nodes, out_shape) do
          norm_fill = if fill_val == :neg_infinity, do: :neg_infinity, else: fill_val * 1.0
          {:ok, x_id, src_t, scale, mask_id, {:u, 8}, mask_shape, mask_mode, norm_fill, false}
        else
          _ -> :error
        end

      %{op: :add, args: [a, b]} when not sm_has_mask? ->
        try_mixed_add_bias = fn scores_id, bias_id ->
          with {:ok, x_id, src_t, scale} <-
                 extract_mixed_scale_and_cast(scores_id, smap, all_nodes, out_shape),
               {:ok, mask_id, mask_type, mask_shape, mask_mode, fill_val, mask_additive?} <-
                 Softmax.extract_additive_bias_input(bias_id, out_shape, smap, indexed, all_nodes) do
            {:ok, x_id, src_t, scale, mask_id, mask_type, mask_shape, mask_mode, fill_val,
             mask_additive?}
          else
            _ -> nil
          end
        end

        try_mixed_add_bias.(a, b) || try_mixed_add_bias.(b, a) || :error

      _ ->
        case extract_mixed_scale_and_cast(out_id, smap, all_nodes, out_shape) do
          {:ok, x_id, src_t, scale} -> {:ok, x_id, src_t, scale, nil, nil, nil, nil, nil, false}
          _ -> :error
        end
    end
  end

  defp extract_mixed_scale_and_cast(expr_id, smap, all_nodes, out_shape) do
    # Unwrap optional outer scale in f32, then mandatory as_type(f16/bf16 -> f32), then optional inner scale
    {inner_id, s_outer} = unwrap_const_scale(expr_id, smap)

    case Map.get(smap, inner_id) do
      %{op: :as_type, args: [cast_src], type: {:f, 32}} ->
        {raw_id, s_inner} = unwrap_const_scale(cast_src, smap)

        if is_nil(Map.get(smap, raw_id)) do
          case Map.fetch!(all_nodes, raw_id) do
            %{shape: ^out_shape, type: src_t} when src_t in [{:f, 16}, {:bf, 16}] ->
              scale =
                cond do
                  is_number(s_outer) and is_number(s_inner) -> s_outer * s_inner
                  is_number(s_outer) -> s_outer
                  is_number(s_inner) -> s_inner
                  true -> nil
                end

              {:ok, raw_id, src_t, scale}

            _ ->
              :error
          end
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp unwrap_const_scale(expr_id, smap) do
    case Map.get(smap, expr_id) do
      %{op: :multiply, args: [a, b]} ->
        case eval_const_node(b, smap) do
          {:ok, s} when is_number(s) ->
            {a, s * 1.0}

          _ ->
            case eval_const_node(a, smap) do
              {:ok, s} when is_number(s) -> {b, s * 1.0}
              _ -> {expr_id, nil}
            end
        end

      %{op: :divide, args: [a, b]} ->
        case eval_const_node(b, smap) do
          {:ok, d} when is_number(d) and d != 0 -> {a, 1.0 / d}
          _ -> {expr_id, nil}
        end

      _ ->
        {expr_id, nil}
    end
  end

  defp resolve_sdpa_pv_consumer(sm, sm_idx, fa_type, indexed, output_ids, consumers) do
    if fa_type == sm.type do
      case find_sole_consumer_stage(indexed, sm.out_node, sm_idx) do
        {{:dot, pv_dot}, pv_idx} when pv_dot.lhs == sm.out_node ->
          {:ok, pv_dot, pv_idx, [], []}

        _ ->
          :error
      end
    else
      # Expect sole-consumer as_type(f32 -> fa_type) feeding pv_dot
      with {{:fused_elem, %{nodes: [%{op: :as_type, args: [src], type: ^fa_type}]} = cast_st},
            cast_idx} <- find_sole_consumer_stage(indexed, sm.out_node, sm_idx),
           true <- src == sm.out_node,
           true <- not MapSet.member?(output_ids, cast_st.out_node),
           true <- Map.get(consumers, cast_st.out_node, 0) == 1,
           {{:dot, pv_dot}, pv_idx} <-
             find_sole_consumer_stage(indexed, cast_st.out_node, cast_idx),
           true <- pv_dot.lhs == cast_st.out_node do
        {:ok, pv_dot, pv_idx, [cast_idx], [cast_st.out_node]}
      else
        _ -> :error
      end
    end
  end

  defp match_sdpa_qk_bmm(st, :d3, 1, h_q, nil, s_q, s_kv, t) do
    cond do
      match?({^h_q, ^s_q, _}, st.lhs_shape) and
        match?({^h_q, _, ^s_kv}, st.rhs_shape) and
        elem(st.lhs_shape, 2) == elem(st.rhs_shape, 1) and
        st.b1 == [0] and st.b2 == [0] and st.c1 == [2] and st.c2 == [1] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 2), :hds, h_q}

      match?({^h_q, ^s_q, _}, st.lhs_shape) and
        match?({^h_q, ^s_kv, _}, st.rhs_shape) and
        elem(st.lhs_shape, 2) == elem(st.rhs_shape, 2) and
        st.b1 == [0] and st.b2 == [0] and st.c1 == [2] and st.c2 == [2] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 2), :hsd, h_q}

      true ->
        :error
    end
  end

  defp match_sdpa_qk_bmm(st, :d4, b, h_q, nil, s_q, s_kv, t) do
    cond do
      match?({^b, ^h_q, ^s_q, _}, st.lhs_shape) and
        match?({^b, ^h_q, _, ^s_kv}, st.rhs_shape) and
        elem(st.lhs_shape, 3) == elem(st.rhs_shape, 2) and
        st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [3] and st.c2 == [2] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 3), :bhds, h_q}

      match?({^b, ^h_q, ^s_q, _}, st.lhs_shape) and
        match?({^b, ^h_q, ^s_kv, _}, st.rhs_shape) and
        elem(st.lhs_shape, 3) == elem(st.rhs_shape, 3) and
        st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [3] and st.c2 == [3] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 3), :bhsd, h_q}

      true ->
        :error
    end
  end

  defp match_sdpa_qk_bmm(st, :d5, b, _h_q, {h_kv, g}, s_q, s_kv, t) do
    cond do
      match?({^b, ^h_kv, ^g, ^s_q, _}, st.lhs_shape) and
        match?({^b, ^h_kv, _, ^s_kv}, st.rhs_shape) and
        elem(st.lhs_shape, 4) == elem(st.rhs_shape, 2) and
        st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [4] and st.c2 == [2] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 4), :bhds, h_kv}

      match?({^b, ^h_kv, ^g, ^s_q, _}, st.lhs_shape) and
        match?({^b, ^h_kv, ^s_kv, _}, st.rhs_shape) and
        elem(st.lhs_shape, 4) == elem(st.rhs_shape, 3) and
        st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [4] and st.c2 == [3] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 4), :bhsd, h_kv}

      true ->
        :error
    end
  end

  defp sdpa_pv_bmm?(st, :d3, 1, h_q, nil, s_q, s_kv, d, _k_layout, t) do
    st.lhs_shape == {h_q, s_q, s_kv} and
      st.rhs_shape == {h_q, s_kv, d} and
      st.out_shape == {h_q, s_q, d} and
      st.b1 == [0] and st.b2 == [0] and st.c1 == [2] and st.c2 == [1] and
      st.type == t and st.lhs_type == t and st.rhs_type == t
  end

  defp sdpa_pv_bmm?(st, :d4, b, h_q, nil, s_q, s_kv, d, _k_layout, t) do
    st.lhs_shape == {b, h_q, s_q, s_kv} and
      st.rhs_shape == {b, h_q, s_kv, d} and
      st.out_shape == {b, h_q, s_q, d} and
      st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [3] and st.c2 == [2] and
      st.type == t and st.lhs_type == t and st.rhs_type == t
  end

  defp sdpa_pv_bmm?(st, :d5, b, _h_q, {h_kv, g}, s_q, s_kv, d, _k_layout, t) do
    st.lhs_shape == {b, h_kv, g, s_q, s_kv} and
      st.rhs_shape == {b, h_kv, s_kv, d} and
      st.out_shape == {b, h_kv, g, s_q, d} and
      st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [4] and st.c2 == [2] and
      st.type == t and st.lhs_type == t and st.rhs_type == t
  end

  defp safe_drop_repeat_kv?(indexed, r_idxs, drop_idx_set, kept_fa_inputs, output_ids) do
    r_idx_set = MapSet.new(r_idxs)

    dropped_out_ids =
      Enum.reduce(indexed, MapSet.new(), fn {stage, idx}, acc ->
        if MapSet.member?(r_idx_set, idx) do
          Enum.reduce(Stage.stage_output_ids(stage), acc, &MapSet.put(&2, &1))
        else
          acc
        end
      end)

    Enum.all?(dropped_out_ids, fn tid ->
      not MapSet.member?(output_ids, tid) and
        not MapSet.member?(kept_fa_inputs, tid)
    end) and
      not Enum.any?(indexed, fn {stage, idx} ->
        not MapSet.member?(drop_idx_set, idx) and
          Enum.any?(Stage.stage_input_ids(stage), &MapSet.member?(dropped_out_ids, &1))
      end)
  end

  defp try_absorb_repeat_kv(
         indexed,
         nodes,
         k_id,
         v_id,
         b,
         h_q,
         s_kv,
         d,
         k_layout,
         output_ids,
         consumers
       ) do
    shared? = k_id == v_id
    req_c = if shared?, do: 2, else: 1

    with {:ok, raw_k, h_kv, k_idxs, k_temps} <-
           match_repeat_kv_chain(
             indexed,
             nodes,
             k_id,
             b,
             h_q,
             s_kv,
             d,
             k_layout,
             req_c,
             output_ids,
             consumers
           ),
         {:ok, raw_v, ^h_kv, v_idxs, v_temps} <-
           if(shared?,
             do: {:ok, raw_k, h_kv, [], []},
             else:
               match_repeat_kv_chain(
                 indexed,
                 nodes,
                 v_id,
                 b,
                 h_q,
                 s_kv,
                 d,
                 k_layout,
                 1,
                 output_ids,
                 consumers
               )
           ) do
      {raw_k, raw_v, h_kv, Enum.uniq(k_idxs ++ v_idxs), Enum.uniq(k_temps ++ v_temps)}
    else
      _ -> {k_id, v_id, h_q, [], []}
    end
  end

  defp repeat_kv_shapes(:bhsd, b, h_q, h_kv, g, s_kv, d) do
    {{b, h_q, s_kv, d}, {b, h_kv, s_kv, d}, {b, h_kv, 1, s_kv, d}, {b, h_kv, g, s_kv, d}}
  end

  defp repeat_kv_shapes(:bshd, b, h_q, h_kv, g, s_kv, d) do
    {{b, s_kv, h_q, d}, {b, s_kv, h_kv, d}, {b, s_kv, h_kv, 1, d}, {b, s_kv, h_kv, g, d}}
  end

  defp match_repeat_kv_chain(
         indexed,
         nodes,
         id,
         b,
         h_q,
         s_kv,
         d,
         k_layout,
         req_consumers,
         output_ids,
         consumers
       ) do
    {exp_shape, _mqa_raw_shape, _, _} = repeat_kv_shapes(k_layout, b, h_q, 1, h_q, s_kv, d)

    if not MapSet.member?(output_ids, id) and Map.get(consumers, id, 0) in 1..req_consumers do
      {bcast_stage_id, va_out_idxs} = unwrap_view_alias_chain(indexed, id, output_ids, consumers)

      case find_stage_producing(indexed, bcast_stage_id) do
        {{:fused_elem, fe} = fe_stage, fe_idx} ->
          if single_output_stage?(fe_stage) and
               (fe.shape == exp_shape or va_out_idxs != []) do
            with {:ok, mid_id, b_in_shape, bcast_shape, bcast_axes} <-
                   extract_pure_repeat_broadcast(fe, nodes),
                 {:ok, h_kv, raw_shape} <-
                   match_general_gqa_repeat(
                     k_layout,
                     b_in_shape,
                     bcast_shape,
                     bcast_axes,
                     b,
                     h_q,
                     s_kv,
                     d
                   ),
                 {:ok, raw_id, va_in_idxs} <-
                   resolve_repeat_kv_source(
                     indexed,
                     nodes,
                     mid_id,
                     raw_shape,
                     output_ids,
                     consumers
                   ) do
              {:ok, raw_id, h_kv, va_in_idxs ++ va_out_idxs ++ [fe_idx], [fe.out_node]}
            else
              _ -> :error
            end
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

  defp unwrap_view_alias_chain(indexed, id, output_ids, consumers) do
    case find_stage_producing(indexed, id) do
      {{:view_alias, %{src: src} = va}, va_idx} ->
        if zero_offset_view_alias?(va) and not MapSet.member?(output_ids, src) and
             Map.get(consumers, src, 0) == 1 do
          {root, idxs} = unwrap_view_alias_chain(indexed, src, output_ids, consumers)
          {root, [va_idx | idxs]}
        else
          {id, []}
        end

      _ ->
        {id, []}
    end
  end

  defp extract_pure_repeat_broadcast(%{nodes: st_nodes, out_node: out_id}, all_nodes) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    b_id = unwrap_pure_reshapes_in_smap(out_id, smap)

    case Map.get(smap, b_id) do
      %{op: :broadcast, args: [b_in], shape: bcast_shape, axes: bcast_axes} ->
        b_in_node = Map.fetch!(all_nodes, b_in)
        mid_id = unwrap_pure_reshapes_in_smap(b_in, smap)

        if not Map.has_key?(smap, mid_id) do
          {:ok, mid_id, b_in_node.shape, bcast_shape, bcast_axes}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp unwrap_pure_reshapes_in_smap(id, smap) do
    case Map.get(smap, id) do
      %{op: :reshape, args: [inner]} -> unwrap_pure_reshapes_in_smap(inner, smap)
      _ -> id
    end
  end

  # Generalized arbitrary-rank GQA/MQA repeat check (handles 4D MQA, 5D repeat_kv,
  # 10D Nx.tile repeat_interleave, and symbolic batch/seq dims):
  # A monotonic broadcast expanding exactly one singleton axis 1 -> G partitions
  # flat row-major memory as {before_size, 1, after_size} -> {before_size, G, after_size}.
  defp match_general_gqa_repeat(k_layout, in_shape, out_shape, axes, b, h_q, s_kv, d)
       when is_list(axes) do
    in_dims = Tuple.to_list(in_shape)
    out_dims = Tuple.to_list(out_shape)
    out_rank = length(out_dims)

    if length(in_dims) == length(axes) and axes == Enum.sort(axes) and
         length(axes) == length(Enum.uniq(axes)) do
      in_by_out_ax = Map.new(Enum.zip(axes, in_dims))

      expanded =
        Enum.reduce_while(0..(out_rank - 1)//1, [], fn ax, acc ->
          od = Enum.at(out_dims, ax)

          case Map.fetch(in_by_out_ax, ax) do
            {:ok, id} ->
              cond do
                id == od ->
                  {:cont, acc}

                SymDim.static_eq?(id, 1) and is_integer(od) and od > 1 ->
                  {:cont, [{ax, od} | acc]}

                true ->
                  {:halt, :invalid}
              end

            :error ->
              cond do
                SymDim.static_eq?(od, 1) -> {:cont, acc}
                is_integer(od) and od > 1 -> {:cont, [{ax, od} | acc]}
                true -> {:halt, :invalid}
              end
          end
        end)

      case expanded do
        [{rep_ax, g}] when is_integer(g) and g > 1 and is_integer(h_q) and rem(h_q, g) == 0 ->
          h_kv = div(h_q, g)
          before_size = out_dims |> Enum.take(rep_ax) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          after_size = out_dims |> Enum.drop(rep_ax + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

          case k_layout do
            :bhsd ->
              exp_before = SymDim.mul(b, h_kv)
              exp_after = SymDim.mul(s_kv, d)

              if before_size == exp_before and after_size == exp_after do
                {:ok, h_kv, {b, h_kv, s_kv, d}}
              else
                :error
              end

            :bshd ->
              exp_before = SymDim.mul(SymDim.mul(b, s_kv), h_kv)
              exp_after = d

              if before_size == exp_before and after_size == exp_after do
                {:ok, h_kv, {b, s_kv, h_kv, d}}
              else
                :error
              end

            _ ->
              :error
          end

        _ ->
          :error
      end
    else
      :error
    end
  end

  defp match_general_gqa_repeat(_, _, _, _, _, _, _, _), do: :error

  defp resolve_repeat_kv_source(
         indexed,
         nodes,
         mid_id,
         raw_shape,
         output_ids,
         consumers,
         can_drop? \\ true
       ) do
    mid_node = Map.fetch!(nodes, mid_id)

    cond do
      mid_node.shape == raw_shape ->
        {:ok, mid_id, []}

      true ->
        case find_stage_producing(indexed, mid_id) do
          {{:view_alias, %{src: src_id} = va}, va_idx} ->
            if zero_offset_view_alias?(va) do
              drop_this? =
                can_drop? and not MapSet.member?(output_ids, mid_id) and
                  Map.get(consumers, mid_id, 0) == 1

              drop_this = if drop_this?, do: [va_idx], else: []

              case resolve_repeat_kv_source(
                     indexed,
                     nodes,
                     src_id,
                     raw_shape,
                     output_ids,
                     consumers,
                     drop_this?
                   ) do
                {:ok, raw_id, rest_drops} -> {:ok, raw_id, drop_this ++ rest_drops}
                :error -> :error
              end
            else
              :error
            end

          _ ->
            # Any materialized tensor whose zero-offset row-major reshape yielded the
            # broadcast source (e.g. a 3D {B, S, Hkv*D} projection output) has identical
            # contiguous flat memory to {B, S, Hkv, D} / {B, Hkv, S, D}.
            if Types.shape_size(mid_node.shape) == Types.shape_size(raw_shape) do
              {:ok, mid_id, []}
            else
              :error
            end
        end
    end
  end

  defp unwrap_gqa_5d_views(
         indexed,
         nodes,
         q5_id,
         out5_id,
         out5_shape,
         pv_idx,
         b,
         h_q,
         s_q,
         d,
         output_ids,
         consumers
       ) do
    {q_id, q_drops} =
      case find_stage_producing(indexed, q5_id) do
        {{:view_alias, %{src: q4_id} = va}, va_idx} ->
          if zero_offset_view_alias?(va) do
            case Map.fetch!(nodes, q4_id) do
              %{shape: {^b, ^h_q, ^s_q, ^d}} ->
                if not MapSet.member?(output_ids, q5_id) and Map.get(consumers, q5_id, 0) == 1 do
                  {q4_id, [va_idx]}
                else
                  {q4_id, []}
                end

              _ ->
                {q5_id, []}
            end
          else
            {q5_id, []}
          end

        _ ->
          {q5_id, []}
      end

    # Check if pv_dot output is immediately reshaped to {b, h_q, s_q, d}
    {out_id, out_shape, rep_idx, out_drops, out_temps} =
      if not MapSet.member?(output_ids, out5_id) and Map.get(consumers, out5_id, 0) == 1 do
        case find_sole_consumer_stage(indexed, out5_id, pv_idx) do
          {{:view_alias, %{out_node: r_out, shape: {^b, ^h_q, ^s_q, ^d}} = r_va}, r_idx} ->
            if zero_offset_view_alias?(r_va) do
              {r_out, {b, h_q, s_q, d}, r_idx, [pv_idx], [out5_id]}
            else
              {out5_id, out5_shape, pv_idx, [], []}
            end

          {{:fused_elem,
            %{
              nodes: [%{op: :reshape, args: [^out5_id], shape: {^b, ^h_q, ^s_q, ^d}}],
              out_node: r_out
            }}, r_idx} ->
            {r_out, {b, h_q, s_q, d}, r_idx, [pv_idx], [out5_id]}

          _ ->
            {out5_id, out5_shape, pv_idx, [], []}
        end
      else
        {out5_id, out5_shape, pv_idx, [], []}
      end

    {q_id, out_id, out_shape, rep_idx, q_drops ++ out_drops, out_temps}
  end

  defp causal_mask_mode_ok?(:seq_col, _s_q), do: true
  defp causal_mask_mode_ok?(:full, _s_q), do: true
  defp causal_mask_mode_ok?(:col, s_q), do: SymDim.static_eq?(s_q, 1)
  defp causal_mask_mode_ok?(_, _), do: false

  defp classify_attention_mask(
         %{mask: nil},
         _s_q,
         _s_kv,
         _d,
         _target,
         _indexed,
         _embedded,
         _output_ids,
         _consumers
       ) do
    {:ok, :none, nil, nil, nil, nil, false, [], []}
  end

  defp classify_attention_mask(
         %{
           mask: mask_id,
           mask_type: mask_type,
           mask_shape: mask_shape,
           mask_mode: mask_mode,
           mask_fill: fill
         },
         s_q,
         s_kv,
         d,
         target,
         indexed,
         embedded,
         output_ids,
         consumers
       )
       when fill in [:bias_binary, :bias_general] do
    cond do
      # Binary additive bias from pure causal mask with true -Inf fill
      fill == :bias_binary and causal_mask_mode_ok?(mask_mode, s_q) and
          match?(
            {:ok, :causal, _, _},
            match_bias_causal_mask(mask_id, s_q, s_kv, indexed, embedded, output_ids, consumers)
          ) ->
        {:ok, :causal, drop_idxs, drop_temps} =
          match_bias_causal_mask(mask_id, s_q, s_kv, indexed, embedded, output_ids, consumers)

        {:ok, :causal, nil, nil, nil, nil, false, drop_idxs, drop_temps}

      # Binary additive bias (e.g. Llama/Qwen3/Gemma key_mask & causal_mask, BERT key_mask,
      # sliding window): exact on GPU MaterializedMask, GPU FlashDecode, and CPU FlashAttention
      fill == :bias_binary and
          mask_mode in [
            :full,
            :col,
            :head_col,
            :seq_col,
            :batch_col,
            :batch_seq_col,
            :head_seq_col
          ] ->
        {:ok, :bias_mask, mask_id, mask_type, mask_shape, mask_mode, false, [], []}

      # General non-binary float bias (e.g. T5 relative bias): exact on CPU & GPU FlashDecode
      fill == :bias_general and
        (target == :cpu or sdpa_decode_eligible?(s_q, s_kv, d)) and
          mask_mode in [
            :full,
            :col,
            :head_col,
            :seq_col,
            :batch_col,
            :batch_seq_col,
            :head_seq_col
          ] ->
        {:ok, :bias_mask, mask_id, mask_type, mask_shape, mask_mode, false, [], []}

      true ->
        :error
    end
  end

  defp classify_attention_mask(
         %{mask: mask_id, mask_shape: mask_shape, mask_mode: mask_mode, mask_fill: :neg_infinity},
         s_q,
         s_kv,
         d,
         _target,
         indexed,
         embedded,
         output_ids,
         consumers
       ) do
    cond do
      # Case 1: Compile-time embedded mask tensor; verify mode targets (Sq, Skv) and bytes are exact bottom-right causal
      Map.has_key?(embedded, mask_id) ->
        inp = Map.fetch!(embedded, mask_id)

        if causal_mask_mode_ok?(mask_mode, s_q) and inp.type == {:u, 8} and
             SymDim.static_int?(s_q) and SymDim.static_int?(s_kv) and
             s_q <= s_kv and causal_mask_binary?(inp.binary, s_q, s_kv) do
          {:ok, :causal, nil, nil, nil, nil, false, [], []}
        else
          # Embedded KV-cache valid mask for decode
          if mask_mode in [:col, :batch_col] and sdpa_decode_eligible?(s_q, s_kv, d) do
            {:ok, :kv_mask, mask_id, {:u, 8}, mask_shape, mask_mode, mask_mode == :batch_col, [],
             []}
          else
            :error
          end
        end

      # Case 2: Runtime KV-cache valid-length mask for FlashDecoding (Sq <= 8)
      mask_mode in [:col, :batch_col] and sdpa_decode_eligible?(s_q, s_kv, d) ->
        {:ok, :kv_mask, mask_id, {:u, 8}, mask_shape, mask_mode, mask_mode == :batch_col, [], []}

      # Case 3: Mask produced inline via Nx.iota(axis: c) <= Nx.iota(axis: r) [+ (s_kv - s_q)]
      causal_mask_mode_ok?(mask_mode, s_q) ->
        case match_iota_causal_mask(mask_id, s_q, s_kv, indexed, output_ids, consumers) do
          {:ok, :causal, drop_idxs, drop_temps} ->
            {:ok, :causal, nil, nil, nil, nil, false, drop_idxs, drop_temps}

          :error ->
            :error
        end

      true ->
        :error
    end
  end

  defp classify_attention_mask(_, _, _, _, _, _, _, _, _), do: :error

  defp unwrap_view_alias_for_mask(indexed, id, output_ids, consumers, can_drop? \\ true) do
    case find_stage_producing(indexed, id) do
      {{:view_alias, va}, va_idx} ->
        if zero_offset_view_alias?(va) do
          drop_this? =
            can_drop? and not MapSet.member?(output_ids, id) and Map.get(consumers, id, 0) == 1

          {root_id, rest_idxs, rest_can_drop?} =
            unwrap_view_alias_for_mask(indexed, va.src, output_ids, consumers, drop_this?)

          if drop_this? do
            {root_id, [va_idx | rest_idxs], rest_can_drop?}
          else
            {root_id, rest_idxs, false}
          end
        else
          {id, [], can_drop?}
        end

      _ ->
        {id, [], can_drop?}
    end
  end

  defp match_bias_causal_mask(bias_id, s_q, s_kv, indexed, embedded, output_ids, consumers) do
    {raw_id, alias_idxs, can_drop_raw?} =
      unwrap_view_alias_for_mask(indexed, bias_id, output_ids, consumers)

    case find_stage_producing(indexed, raw_id) do
      {{:fused_elem, %{nodes: st_nodes, out_node: out_id, shape: shape}}, mst_idx} ->
        smap = Map.new(st_nodes, &{&1.id, &1})

        with true <- valid_causal_2d_shape?(shape, s_q, s_kv),
             %{op: :select, args: [mask_expr, zero_id, fill_id]} <- Map.get(smap, out_id),
             {:ok, z} when is_number(z) and z == 0.0 <- eval_const_node(zero_id, smap),
             {:ok, :neg_infinity} <- eval_const_node(fill_id, smap) do
          is_causal? =
            cond do
              Map.has_key?(smap, mask_expr) ->
                iota_causal_expr?(mask_expr, shape, smap, s_q, s_kv, indexed)

              Map.has_key?(embedded, mask_expr) ->
                inp = Map.fetch!(embedded, mask_expr)

                inp.type == {:u, 8} and SymDim.static_int?(s_q) and SymDim.static_int?(s_kv) and
                  s_q <= s_kv and causal_mask_binary?(inp.binary, s_q, s_kv)

              true ->
                match?(
                  {:ok, :causal, _, _},
                  match_iota_causal_mask(mask_expr, s_q, s_kv, indexed, output_ids, consumers)
                )
            end

          if is_causal? do
            {drop_idxs, drop_temps} =
              if can_drop_raw? and not MapSet.member?(output_ids, raw_id) and
                   Map.get(consumers, raw_id, 0) == 1 do
                {alias_idxs ++ [mst_idx], [raw_id]}
              else
                {alias_idxs, []}
              end

            {:ok, :causal, drop_idxs, drop_temps}
          else
            :error
          end
        else
          _ -> :error
        end

      _ ->
        :error
    end
  end

  defp match_iota_causal_mask(mask_id, s_q, s_kv, indexed, output_ids, consumers) do
    # Follow optional view_alias ({Sq, Skv} -> {1, Sq, Skv} / {1, 1, Sq, Skv})
    {raw_id, alias_idxs, can_drop_raw?} =
      unwrap_view_alias_for_mask(indexed, mask_id, output_ids, consumers)

    case find_stage_producing(indexed, raw_id) do
      {{:fused_elem, mst}, mst_idx} ->
        if iota_causal_stage?(mst, s_q, s_kv, indexed) do
          {drop_idxs, drop_temps} =
            if can_drop_raw? and not MapSet.member?(output_ids, raw_id) and
                 Map.get(consumers, raw_id, 0) == 1 do
              {alias_idxs ++ [mst_idx], [raw_id]}
            else
              {alias_idxs, []}
            end

          {:ok, :causal, drop_idxs, drop_temps}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp iota_causal_stage?(%{nodes: st_nodes, out_node: out_id, shape: shape}, s_q, s_kv, indexed) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    iota_causal_expr?(out_id, shape, smap, s_q, s_kv, indexed)
  end

  defp valid_causal_2d_shape?(shape, s_q, s_kv) do
    shape in [
      {s_q, s_kv},
      {1, s_q, s_kv},
      {1, 1, s_q, s_kv},
      {1, 1, 1, s_q, s_kv}
    ]
  end

  defp iota_causal_expr?(expr_id, shape, smap, s_q, s_kv, indexed) do
    valid_shape? = valid_causal_2d_shape?(shape, s_q, s_kv)

    expected_off =
      cond do
        s_q == s_kv -> 0
        is_integer(s_q) and is_integer(s_kv) and s_q < s_kv -> s_kv - s_q
        true -> nil
      end

    if valid_shape? and tuple_size(shape) >= 2 and is_integer(expected_off) do
      match_causal_cmp_expr?(expr_id, shape, s_q, s_kv, smap, expected_off, indexed)
    else
      false
    end
  end

  defp match_causal_cmp_expr?(expr_id, shape, s_q, s_kv, smap, expected_off, indexed) do
    case Map.get(smap, expr_id) do
      %{op: :logical_and, args: [a, b]} ->
        (match?({:ok, v} when is_number(v) and v != 0.0, eval_const_node(a, smap)) and
           match_causal_cmp_expr?(b, shape, s_q, s_kv, smap, expected_off, indexed)) or
          (match?({:ok, v} when is_number(v) and v != 0.0, eval_const_node(b, smap)) and
             match_causal_cmp_expr?(a, shape, s_q, s_kv, smap, expected_off, indexed))

      %{op: :reshape, args: [inner]} ->
        case Map.get(smap, inner) do
          %{shape: inner_shape} ->
            if valid_causal_2d_shape?(inner_shape, s_q, s_kv) do
              match_causal_cmp_expr?(inner, inner_shape, s_q, s_kv, smap, expected_off, indexed)
            else
              false
            end

          _ ->
            false
        end

      %{op: :broadcast, args: [inner], axes: axes} when is_list(axes) ->
        case Map.get(smap, inner) do
          %{shape: inner_shape} ->
            in_rank = tuple_size(inner_shape)
            out_rank = tuple_size(shape)

            if valid_causal_2d_shape?(inner_shape, s_q, s_kv) and length(axes) == in_rank and
                 Enum.at(axes, in_rank - 2) == out_rank - 2 and
                 Enum.at(axes, in_rank - 1) == out_rank - 1 do
              match_causal_cmp_expr?(inner, inner_shape, s_q, s_kv, smap, expected_off, indexed)
            else
              false
            end

          _ ->
            false
        end

      %{op: :less_equal, args: [l, r]} ->
        rank = tuple_size(shape)
        match_shifted_iota_le?(l, r, rank - 1, s_kv, rank - 2, s_q, expected_off, smap, indexed)

      %{op: :greater_equal, args: [l, r]} ->
        rank = tuple_size(shape)
        match_shifted_iota_le?(r, l, rank - 1, s_kv, rank - 2, s_q, expected_off, smap, indexed)

      _ ->
        false
    end
  end

  defp match_shifted_iota_le?(col_id, row_id, c_ax, c_ext, r_ax, r_ext, 0, smap, indexed) do
    match_iota_axis?(col_id, c_ax, c_ext, smap, indexed) and
      (match_iota_axis?(row_id, r_ax, r_ext, smap, indexed) or
         match_iota_plus_const?(row_id, r_ax, r_ext, 0, smap, indexed))
  end

  defp match_shifted_iota_le?(col_id, row_id, c_ax, c_ext, r_ax, r_ext, off, smap, indexed)
       when off > 0 do
    # Either col <= row + off, or col - off <= row
    (match_iota_axis?(col_id, c_ax, c_ext, smap, indexed) and
       match_iota_plus_const?(row_id, r_ax, r_ext, off, smap, indexed)) or
      (match_iota_axis?(row_id, r_ax, r_ext, smap, indexed) and
         match_iota_minus_const?(col_id, c_ax, c_ext, off, smap, indexed))
  end

  defp all_other_axes_unit?(shape, target_ax) do
    rank = tuple_size(shape)

    Enum.all?(0..(rank - 1)//1, fn ax ->
      ax == target_ax or SymDim.static_eq?(elem(shape, ax), 1)
    end)
  end

  defp iota_range_exact?({:s, bits}, lo, :symbolic),
    do: bits >= 32 and lo >= -Bitwise.bsl(1, bits - 1)

  defp iota_range_exact?({:s, bits}, lo, hi) when is_integer(lo) and is_integer(hi) do
    min_v = -Bitwise.bsl(1, bits - 1)
    max_v = Bitwise.bsl(1, bits - 1) - 1
    lo >= min_v and hi <= max_v
  end

  defp iota_range_exact?({:u, bits}, lo, :symbolic), do: bits >= 32 and lo >= 0

  defp iota_range_exact?({:u, bits}, lo, hi) when is_integer(lo) and is_integer(hi) do
    max_v = Bitwise.bsl(1, bits) - 1
    lo >= 0 and hi <= max_v
  end

  defp iota_range_exact?({:f, 64}, _lo, :symbolic), do: true

  defp iota_range_exact?({:f, 64}, lo, hi) when is_integer(lo) and is_integer(hi),
    do: abs(lo) <= 9_007_199_254_740_992 and abs(hi) <= 9_007_199_254_740_992

  defp iota_range_exact?({:f, 32}, lo, hi) when is_integer(lo) and is_integer(hi),
    do: abs(lo) <= 16_777_216 and abs(hi) <= 16_777_216

  defp iota_range_exact?({:f, 16}, lo, hi) when is_integer(lo) and is_integer(hi),
    do: abs(lo) <= 2048 and abs(hi) <= 2048

  defp iota_range_exact?({:bf, 16}, lo, hi) when is_integer(lo) and is_integer(hi),
    do: abs(lo) <= 256 and abs(hi) <= 256

  defp iota_range_exact?(_, _, _), do: false

  defp map_reshape_iota_axis(rshape, ishape, target_ax, expected_extent) do
    rd = tuple_size(rshape)
    id_r = tuple_size(ishape)
    off = rd - id_r

    cond do
      # Case A: prepending leading unit dims only (e.g. {Sq, 1} -> {1, 1, Sq, 1})
      off >= 0 and target_ax >= off and target_ax < rd and
        elem(rshape, target_ax) == expected_extent and
        elem(ishape, target_ax - off) == expected_extent and
        Enum.all?(0..(off - 1)//1, &SymDim.static_eq?(elem(rshape, &1), 1)) and
          Enum.all?(0..(id_r - 1)//1, &(elem(ishape, &1) == elem(rshape, &1 + off))) ->
        {:ok, target_ax - off}

      # Case B: pure 1D-with-unit-dims reshape (e.g. {Sq} -> {Sq, 1})
      target_ax >= 0 and target_ax < rd and
        elem(rshape, target_ax) == expected_extent and
          all_other_axes_unit?(rshape, target_ax) ->
        case Enum.filter(0..(id_r - 1)//1, &(elem(ishape, &1) == expected_extent)) do
          [inner_ax] ->
            if all_other_axes_unit?(ishape, inner_ax), do: {:ok, inner_ax}, else: :error

          _ ->
            if SymDim.static_eq?(expected_extent, 1) and id_r >= 1 and
                 all_other_axes_unit?(ishape, 0) do
              {:ok, 0}
            else
              :error
            end
        end

      true ->
        :error
    end
  end

  defp find_iota_stage_shape(indexed, nid) do
    case find_stage_producing(indexed, nid) do
      {{:fused_elem, %{out_node: ^nid, shape: shape}}, _} -> {:ok, shape}
      {{:view_alias, %{out_node: ^nid, shape: shape}}, _} -> {:ok, shape}
      _ -> :error
    end
  end

  defp unwrap_iota_view_alias(indexed, id, target_ax, expected_extent) do
    case find_stage_producing(indexed, id) do
      {{:view_alias, va}, _idx} ->
        if zero_offset_view_alias?(va) do
          with {:ok, src_shape} <- find_iota_stage_shape(indexed, va.src),
               {:ok, src_ax} <-
                 map_reshape_iota_axis(va.shape, src_shape, target_ax, expected_extent) do
            unwrap_iota_view_alias(indexed, va.src, src_ax, expected_extent)
          else
            _ -> :error
          end
        else
          :error
        end

      _ ->
        {:ok, id, target_ax}
    end
  end

  defp match_iota_axis?(id, target_ax, expected_extent, smap, indexed) do
    hi = if is_integer(expected_extent), do: max(0, expected_extent - 1), else: :symbolic

    case Map.get(smap, id) do
      %{op: :iota, axis: ^target_ax, shape: ishape, type: itype} ->
        target_ax >= 0 and target_ax < tuple_size(ishape) and
          elem(ishape, target_ax) == expected_extent and
          iota_range_exact?(itype, 0, hi)

      %{op: :iota, axis: nil, shape: ishape, type: itype} ->
        rank = tuple_size(ishape)

        target_ax >= 0 and target_ax < rank and
          elem(ishape, target_ax) == expected_extent and
          all_other_axes_unit?(ishape, target_ax) and
          iota_range_exact?(itype, 0, hi)

      %{op: :broadcast, args: [inner], axes: axes} when is_list(axes) ->
        case Enum.find_index(axes, &(&1 == target_ax)) do
          nil -> false
          inner_ax -> match_iota_axis?(inner, inner_ax, expected_extent, smap, indexed)
        end

      %{op: :reshape, args: [inner], shape: rshape} ->
        case Map.get(smap, inner) do
          %{shape: ishape} ->
            case map_reshape_iota_axis(rshape, ishape, target_ax, expected_extent) do
              {:ok, inner_ax} ->
                match_iota_axis?(inner, inner_ax, expected_extent, smap, indexed)

              :error ->
                false
            end

          _ ->
            false
        end

      nil ->
        with {:ok, raw_id, raw_ax} <-
               unwrap_iota_view_alias(indexed, id, target_ax, expected_extent),
             {{:fused_elem, %{nodes: up_nodes, out_node: ^raw_id}}, _} <-
               find_stage_producing(indexed, raw_id) do
          up_smap = Map.new(up_nodes, &{&1.id, &1})
          match_iota_axis?(raw_id, raw_ax, expected_extent, up_smap, indexed)
        else
          _ -> false
        end

      _ ->
        false
    end
  end

  defp match_iota_plus_const?(id, ax, ext, off, smap, indexed) do
    case Map.get(smap, id) do
      %{op: :broadcast, args: [inner], axes: axes} when is_list(axes) ->
        case Enum.find_index(axes, &(&1 == ax)) do
          nil -> false
          inner_ax -> match_iota_plus_const?(inner, inner_ax, ext, off, smap, indexed)
        end

      %{op: :add, args: [a, b], type: add_type} ->
        hi = if is_integer(ext), do: max(0, ext - 1) + off, else: :symbolic

        iota_range_exact?(add_type, off, hi) and
          ((match_iota_axis?(a, ax, ext, smap, indexed) and
              match?({:ok, v} when v == off * 1.0, eval_const_node(b, smap))) or
             (match_iota_axis?(b, ax, ext, smap, indexed) and
                match?({:ok, v} when v == off * 1.0, eval_const_node(a, smap))))

      nil ->
        with {:ok, raw_id, raw_ax} <- unwrap_iota_view_alias(indexed, id, ax, ext),
             {{:fused_elem, %{nodes: up_nodes, out_node: ^raw_id}}, _} <-
               find_stage_producing(indexed, raw_id) do
          up_smap = Map.new(up_nodes, &{&1.id, &1})
          match_iota_plus_const?(raw_id, raw_ax, ext, off, up_smap, indexed)
        else
          _ -> false
        end

      _ ->
        false
    end
  end

  defp match_iota_minus_const?(id, ax, ext, off, smap, indexed) do
    case Map.get(smap, id) do
      %{op: :broadcast, args: [inner], axes: axes} when is_list(axes) ->
        case Enum.find_index(axes, &(&1 == ax)) do
          nil -> false
          inner_ax -> match_iota_minus_const?(inner, inner_ax, ext, off, smap, indexed)
        end

      %{op: :subtract, args: [a, b], type: sub_type} ->
        hi = if is_integer(ext), do: max(0, ext - 1) - off, else: :symbolic

        iota_range_exact?(sub_type, -off, hi) and
          match_iota_axis?(a, ax, ext, smap, indexed) and
          match?({:ok, v} when v == off * 1.0, eval_const_node(b, smap))

      nil ->
        with {:ok, raw_id, raw_ax} <- unwrap_iota_view_alias(indexed, id, ax, ext),
             {{:fused_elem, %{nodes: up_nodes, out_node: ^raw_id}}, _} <-
               find_stage_producing(indexed, raw_id) do
          up_smap = Map.new(up_nodes, &{&1.id, &1})
          match_iota_minus_const?(raw_id, raw_ax, ext, off, up_smap, indexed)
        else
          _ -> false
        end

      _ ->
        false
    end
  end

  defp causal_mask_binary?(bin, s_q, s_kv)
       when is_integer(s_q) and is_integer(s_kv) and s_q <= s_kv and byte_size(bin) == s_q * s_kv do
    off = s_kv - s_q

    Enum.all?(0..(s_q - 1), fn r ->
      row_off = r * s_kv
      ones = r + 1 + off
      zeros = s_kv - ones

      :binary.part(bin, row_off, ones) == :binary.copy(<<1>>, ones) and
        (zeros == 0 or :binary.part(bin, row_off + ones, zeros) == :binary.copy(<<0>>, zeros))
    end)
  end

  defp causal_mask_binary?(_, _, _), do: false

  defp try_absorb_layout_transposes(
         :d3,
         indexed,
         q_id,
         k_id,
         v_id,
         out_node,
         out_shape,
         rep_idx,
         1,
         h,
         h,
         s_q,
         s_kv,
         d,
         k_layout,
         output_ids,
         consumers,
         base_drop_idxs,
         mask_node
       ) do
    k_axes = if k_layout == :hsd, do: [1, 0, 2], else: [1, 2, 0]

    absorb_per_tensor_transposes(
      indexed,
      :hsd,
      :shd,
      k_layout,
      q_id,
      {s_q, h, d},
      [1, 0, 2],
      k_id,
      {s_kv, h, d},
      k_axes,
      v_id,
      {s_kv, h, d},
      [1, 0, 2],
      out_node,
      out_shape,
      {h, s_q, d},
      [1, 0, 2],
      rep_idx,
      output_ids,
      consumers,
      base_drop_idxs,
      mask_node
    )
  end

  defp try_absorb_layout_transposes(
         rank_kind,
         indexed,
         q_id,
         k_id,
         v_id,
         out_node,
         out_shape,
         rep_idx,
         b,
         h_q,
         h_kv,
         s_q,
         s_kv,
         d,
         k_layout,
         output_ids,
         consumers,
         base_drop_idxs,
         mask_node
       )
       when rank_kind in [:d4, :d5] do
    if out_shape == {b, h_q, s_q, d} do
      k_axes = if k_layout == :bhsd, do: [0, 2, 1, 3], else: [0, 2, 3, 1]

      absorb_per_tensor_transposes(
        indexed,
        :bhsd,
        :bshd,
        k_layout,
        q_id,
        {b, s_q, h_q, d},
        [0, 2, 1, 3],
        k_id,
        {b, s_kv, h_kv, d},
        k_axes,
        v_id,
        {b, s_kv, h_kv, d},
        [0, 2, 1, 3],
        out_node,
        out_shape,
        {b, h_q, s_q, d},
        [0, 2, 1, 3],
        rep_idx,
        output_ids,
        consumers,
        base_drop_idxs,
        mask_node
      )
    else
      {:bhsd, k_layout, :bhsd, :bhsd, q_id, k_id, v_id, out_node, out_shape, rep_idx, [], []}
    end
  end

  defp absorb_per_tensor_transposes(
         indexed,
         base_layout,
         abs_layout,
         k_base_layout,
         q_id,
         q_in_shape,
         q_axes,
         k_id,
         k_in_shape,
         k_axes,
         v_id,
         v_in_shape,
         v_axes,
         out_node,
         out_shape,
         o_in_shape,
         o_axes,
         rep_idx,
         output_ids,
         consumers,
         base_drop_idxs,
         mask_node
       ) do
    {q_layout, q_in, q_abs} =
      match_input_layout_transpose(indexed, q_id, q_in_shape, q_axes, base_layout, abs_layout)

    {k_layout, k_in, k_abs} =
      match_input_layout_transpose(indexed, k_id, k_in_shape, k_axes, k_base_layout, abs_layout)

    {v_layout, v_in, v_abs} =
      match_input_layout_transpose(indexed, v_id, v_in_shape, v_axes, base_layout, abs_layout)

    {o_layout, final_out, final_shape, final_rep_idx} =
      if not MapSet.member?(output_ids, out_node) and Map.get(consumers, out_node, 0) == 1 do
        case find_sole_consumer_stage(indexed, out_node, rep_idx) do
          {{:transpose, %{input_shape: ^o_in_shape, axes: ^o_axes} = o_tr}, o_idx} ->
            {abs_layout, o_tr.out_node, o_tr.out_shape, o_idx}

          _ ->
            {base_layout, out_node, out_shape, rep_idx}
        end
      else
        {base_layout, out_node, out_shape, rep_idx}
      end

    abs_refs = Enum.reject([q_abs, k_abs, v_abs], &is_nil/1)
    replaced_idxs = MapSet.new([rep_idx, final_rep_idx | base_drop_idxs])

    fa_kept_inputs =
      [q_in, k_in, v_in, mask_node]
      |> Enum.reject(&is_nil/1)
      |> MapSet.new()

    surviving_reads =
      Enum.reduce(indexed, MapSet.new(), fn {stage, idx}, acc ->
        if MapSet.member?(replaced_idxs, idx) do
          acc
        else
          stage
          |> Stage.stage_input_ids()
          |> Enum.reduce(acc, &MapSet.put(&2, &1))
        end
      end)

    {drop_idxs, drop_temps} =
      abs_refs
      |> Enum.uniq_by(&elem(&1, 0))
      |> Enum.reduce({[], []}, fn {tid, tidx}, {idxs, tmps} ->
        if not MapSet.member?(output_ids, tid) and
             not MapSet.member?(fa_kept_inputs, tid) and
             not MapSet.member?(surviving_reads, tid) do
          {[tidx | idxs], [tid | tmps]}
        else
          {idxs, tmps}
        end
      end)

    {q_layout, k_layout, v_layout, o_layout, q_in, k_in, v_in, final_out, final_shape,
     final_rep_idx, Enum.uniq(drop_idxs), Enum.uniq(drop_temps)}
  end

  defp match_input_layout_transpose(indexed, tid, in_shape, axes, base_layout, abs_layout) do
    case find_stage_producing(indexed, tid) do
      {{:transpose, %{input_shape: ^in_shape, axes: ^axes} = tr}, idx} ->
        {abs_layout, tr.input, {tid, idx}}

      _ ->
        {base_layout, tid, nil}
    end
  end
end
