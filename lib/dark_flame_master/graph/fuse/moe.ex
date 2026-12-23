defmodule DarkFlameMaster.Graph.Fuse.MoE do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  import DarkFlameMaster.Graph.Fuse.Match

  @fast_float_types GraphOps.fast_float_types()

  @doc false
  def fuse_topk_norm_stages(stages, _nodes, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  def fuse_topk_norm_stages(stages, nodes, output_ids, elim, :gpu) do
    consumers = Stage.count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:top_k, %{norm: :none} = tk}, tk_idx} when tk.input_type in @fast_float_types ->
          if not MapSet.member?(output_ids, tk.val_node) do
            match_topk_norm_from(indexed, tk, tk_idx, nodes, output_ids, consumers)
          end

        _ ->
          nil
      end)

    case match do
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
        fuse_topk_norm_stages(new_stages, nodes, output_ids, new_elim, :gpu)
    end
  end

  defp match_topk_norm_from(indexed, tk, tk_idx, nodes, output_ids, consumers) do
    # Check optional sole-consumer as_type(val_node, :f32) before softmax / sum-normalize.
    candidates =
      case Map.get(consumers, tk.val_node, 0) do
        1 ->
          direct = [{tk.val_node, tk.val_type, tk_idx, [], [tk.val_node]}]

          cast_cand =
            case find_sole_consumer_stage(indexed, tk.val_node, tk_idx) do
              {{:fused_elem, %{nodes: [%{op: :as_type, args: [v_in]}], type: {:f, 32}} = cast_st},
               cast_idx}
              when v_in == tk.val_node ->
                if length(Map.get(cast_st, :out_nodes, [cast_st.out_node])) == 1 and
                     cast_st.inputs == [tk.val_node] and
                     not MapSet.member?(output_ids, cast_st.out_node) do
                  [
                    {cast_st.out_node, {:f, 32}, cast_idx, [cast_idx],
                     [tk.val_node, cast_st.out_node]}
                  ]
                else
                  []
                end

              _ ->
                []
            end

          cast_cand ++ direct

        2 ->
          [{tk.val_node, tk.val_type, tk_idx, [], [tk.val_node]}]

        _ ->
          []
      end

    Enum.find_value(candidates, fn {src_id, src_t, src_idx, extra_drops, extra_temps} ->
      case Map.get(consumers, src_id, 0) do
        1 ->
          case find_sole_consumer_stage(indexed, src_id, src_idx) do
            {{:softmax, sm}, sm_idx}
            when sm.input == src_id and sm.mask == nil and sm.scale == nil and
                   sm.input_type == src_t and sm.type in @fast_float_types ->
              if sm.rows == tk.rows and sm.cols == tk.k do
                fused =
                  {:top_k,
                   %{
                     tk
                     | norm: :softmax,
                       out_node: sm.out_node,
                       val_node: sm.out_node,
                       val_type: sm.type,
                       val_shape: sm.out_shape,
                       type: sm.type,
                       outputs: [sm.out_node, tk.idx_node]
                   }}

                %{
                  indices: extra_drops ++ [sm_idx],
                  replace_idx: tk_idx,
                  stage: fused,
                  drop_temps: extra_temps
                }
              end

            _ ->
              nil
          end

        2 ->
          src_node = Map.fetch!(nodes, src_id)
          last_ax = tuple_size(src_node.shape) - 1

          with true <- src_t == {:f, 32},
               {{:reduce, rsum}, rsum_idx} <-
                 find_reduce_consumer(indexed, src_id, :sum, last_ax, src_t, src_idx),
               true <- not MapSet.member?(output_ids, rsum.out_node),
               true <- Map.get(consumers, rsum.out_node, 0) == 1,
               {{:fused_elem, %{type: out_t} = div_st}, div_idx} <-
                 find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
               true <- length(Map.get(div_st, :out_nodes, [div_st.out_node])) == 1,
               true <- out_t == src_t or (src_t == {:f, 32} and out_t in [{:f, 16}, {:bf, 16}]),
               true <- match_div_sum_stage?(div_st, src_id, rsum.out_node, out_t != src_t) do
            fused =
              {:top_k,
               %{
                 tk
                 | norm: :sum,
                   out_node: div_st.out_node,
                   val_node: div_st.out_node,
                   val_type: out_t,
                   val_shape: div_st.shape,
                   type: out_t,
                   outputs: [div_st.out_node, tk.idx_node]
               }}

            %{
              indices: extra_drops ++ [rsum_idx, div_idx],
              replace_idx: tk_idx,
              stage: fused,
              drop_temps: extra_temps ++ [rsum.out_node]
            }
          else
            _ -> nil
          end

        _ ->
          nil
      end
    end)
  end

  @doc false
  def fuse_weighted_combine_stages(stages, _nodes, _output_ids, elim, target)
      when target != :gpu do
    {stages, elim}
  end

  def fuse_weighted_combine_stages(stages, nodes, output_ids, elim, :gpu) do
    consumers = Stage.count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:reduce, %{op: :sum, input_type: {:f, 32}, type: {:f, 32}} = red}, red_idx} ->
          acc_t = {:f, 32}
          rank = tuple_size(red.input_shape)

          if rank >= 2 and red.axes == [rank - 2] and
               not MapSet.member?(output_ids, red.input) and
               Map.get(consumers, red.input, 0) == 1 do
            dims = Tuple.to_list(red.input_shape)
            m_outer = dims |> Enum.take(rank - 2) |> Enum.reduce(1, &SymDim.mul(&2, &1))
            k_dim = Enum.at(dims, rank - 2)
            d_dim = Enum.at(dims, rank - 1)

            if not SymDim.static_eq?(m_outer, 0) and not SymDim.static_eq?(d_dim, 0) do
              with {{:fused_elem, mul_st}, mul_idx} <- find_stage_producing(indexed, red.input),
                   true <- length(Map.get(mul_st, :out_nodes, [mul_st.out_node])) == 1,
                   {:ok, x_id, x_type, w_id, w_type} <-
                     match_weighted_mul_stage(mul_st, red.input_shape, m_outer, k_dim, nodes) do
                post_match =
                  if not MapSet.member?(output_ids, red.out_node) and
                       Map.get(consumers, red.out_node, 0) == 1 do
                    case find_sole_consumer_stage(indexed, red.out_node, red_idx) do
                      {{:fused_elem, post_st}, post_idx} ->
                        if length(Map.get(post_st, :out_nodes, [post_st.out_node])) == 1 do
                          case match_combine_post_stage(
                                 post_st,
                                 red.out_node,
                                 red.out_shape,
                                 m_outer,
                                 acc_t,
                                 nodes
                               ) do
                            {:ok, post_info} ->
                              maybe_absorb_res_gate_sigmoid(
                                post_info,
                                post_idx,
                                post_st.id,
                                indexed,
                                output_ids,
                                consumers,
                                nodes
                              )

                            :error ->
                              nil
                          end
                        end

                      _ ->
                        nil
                    end
                  end

                case post_match do
                  %{
                    post_idx: post_idx,
                    stage_id: stage_id,
                    extra_drops: extra_drops,
                    extra_temps: extra_temps,
                    res_id: res_id,
                    res_t: res_t,
                    res_gate: res_gate,
                    res_gate_type: res_gate_type,
                    res_gate_mode: res_gate_mode,
                    res_gate_bcast?: res_gate_bcast?,
                    res_gate_round?: res_gate_round?,
                    res_round_acc?: res_round_acc?,
                    out_id: out_id,
                    out_t: out_t,
                    out_shape: out_shape
                  } ->
                    fused =
                      {:weighted_combine,
                       %{
                         id: stage_id,
                         out_node: out_id,
                         x: x_id,
                         x_type: x_type,
                         weights: w_id,
                         weights_type: w_type,
                         residual: res_id,
                         res_type: res_t,
                         res_gate: res_gate,
                         res_gate_type: res_gate_type,
                         res_gate_mode: res_gate_mode,
                         res_gate_bcast?: res_gate_bcast?,
                         res_gate_round?: res_gate_round?,
                         res_round_acc?: res_round_acc?,
                         m_outer: m_outer,
                         k: k_dim,
                         d: d_dim,
                         out_shape: out_shape,
                         type: out_t,
                         size: Types.shape_size(out_shape)
                       }}

                    %{
                      indices: extra_drops ++ [mul_idx, red_idx],
                      replace_idx: post_idx,
                      stage: fused,
                      drop_temps: extra_temps ++ [red.input, red.out_node]
                    }

                  nil ->
                    fused =
                      {:weighted_combine,
                       %{
                         id: red.id,
                         out_node: red.out_node,
                         x: x_id,
                         x_type: x_type,
                         weights: w_id,
                         weights_type: w_type,
                         residual: nil,
                         res_type: nil,
                         res_gate: nil,
                         res_gate_type: nil,
                         res_gate_mode: :none,
                         res_gate_bcast?: false,
                         res_gate_round?: false,
                         res_round_acc?: false,
                         m_outer: m_outer,
                         k: k_dim,
                         d: d_dim,
                         out_shape: red.out_shape,
                         type: red.type,
                         size: Types.shape_size(red.out_shape)
                       }}

                    %{
                      indices: [mul_idx],
                      replace_idx: red_idx,
                      stage: fused,
                      drop_temps: [red.input]
                    }
                end
              else
                _ -> nil
              end
            end
          end

        _ ->
          nil
      end)

    case match do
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
        fuse_weighted_combine_stages(new_stages, nodes, output_ids, new_elim, :gpu)
    end
  end

  defp match_weighted_mul_stage(
         %{nodes: st_nodes, out_node: out_id, inputs: inputs},
         in_shape,
         m_outer,
         k_dim,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :multiply, args: [a, b]} ->
        match_weighted_mul_pair(a, b, smap, inputs, in_shape, m_outer, k_dim, all_nodes) ||
          match_weighted_mul_pair(b, a, smap, inputs, in_shape, m_outer, k_dim, all_nodes) ||
          :error

      _ ->
        :error
    end
  end

  defp match_weighted_mul_pair(
         x_expr,
         w_expr,
         smap,
         inputs,
         in_shape,
         m_outer,
         k_dim,
         all_nodes
       ) do
    with {:ok, x_id, x_type} <- extract_combine_x(x_expr, smap, in_shape, all_nodes),
         {:ok, w_id, w_type} <-
           extract_combine_w(w_expr, smap, in_shape, m_outer, k_dim, all_nodes),
         true <- Enum.sort(inputs) == Enum.sort(Enum.uniq([x_id, w_id])) do
      {:ok, x_id, x_type, w_id, w_type}
    else
      _ -> nil
    end
  end

  defp extract_combine_x(expr_id, smap, in_shape, all_nodes) do
    x_id =
      case Map.get(smap, expr_id) do
        nil ->
          expr_id

        %{op: :as_type, args: [inner], type: dst_t} ->
          if Map.has_key?(smap, inner) do
            nil
          else
            src_node = Map.fetch!(all_nodes, inner)
            if lossless_float_widening_cast?(src_node.type, dst_t), do: inner, else: nil
          end

        _ ->
          nil
      end

    if x_id != nil do
      x_node = Map.fetch!(all_nodes, x_id)

      if x_node.shape == in_shape and x_node.type in @fast_float_types do
        {:ok, x_id, x_node.type}
      else
        :error
      end
    else
      :error
    end
  end

  defp extract_combine_w(expr_id, smap, in_shape, m_outer, k_dim, all_nodes) do
    rank = tuple_size(in_shape)

    bcast_node =
      case Map.get(smap, expr_id) do
        %{op: :as_type, args: [inner], type: dst_t} ->
          src_node = Map.get(smap, inner) || Map.fetch!(all_nodes, inner)

          if lossless_float_widening_cast?(src_node.type, dst_t),
            do: Map.get(smap, inner),
            else: nil

        node ->
          node
      end

    case bcast_node do
      %{op: :broadcast, args: [b_src], axes: b_axes} ->
        b_src_node = Map.get(smap, b_src) || Map.fetch!(all_nodes, b_src)

        axes_ok? =
          (b_src_node.shape == put_elem(in_shape, rank - 1, 1) and
             b_axes == Enum.to_list(0..(rank - 1)//1)) or
            (b_src_node.shape == Tuple.delete_at(in_shape, rank - 1) and
               b_axes == Enum.to_list(0..(rank - 2)//1))

        if axes_ok? do
          w_id = unwrap_combine_w_leaf(b_src, smap, all_nodes)

          if w_id != nil do
            w_node = Map.fetch!(all_nodes, w_id)

            if w_node.type in @fast_float_types and
                 Types.shape_size(w_node.shape) == SymDim.mul(m_outer, k_dim) do
              {:ok, w_id, w_node.type}
            else
              :error
            end
          else
            :error
          end
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp unwrap_combine_w_leaf(id, smap, all_nodes) do
    case Map.get(smap, id) do
      nil ->
        id

      %{op: :reshape, args: [inner]} ->
        unwrap_combine_w_leaf(inner, smap, all_nodes)

      %{op: :as_type, args: [inner], type: dst_t} ->
        src_node = Map.get(smap, inner) || Map.fetch!(all_nodes, inner)

        if lossless_float_widening_cast?(src_node.type, dst_t),
          do: unwrap_combine_w_leaf(inner, smap, all_nodes),
          else: nil

      _ ->
        nil
    end
  end

  defp match_combine_post_stage(
         %{nodes: st_nodes, out_node: out_id, inputs: inputs, type: out_t, shape: out_shape},
         red_out_id,
         red_out_shape,
         m_outer,
         acc_t,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    if acc_t != {:f, 32} or out_t not in @fast_float_types or
         Types.shape_size(out_shape) != Types.shape_size(red_out_shape) do
      :error
    else
      case unwrap_trailing_post_views(Map.get(smap, out_id), red_out_shape, smap) do
        {:ok, %{op: :as_type, args: [^red_out_id]}}
        when inputs == [red_out_id] ->
          {:ok,
           %{
             res_id: nil,
             res_t: nil,
             res_gate: nil,
             res_gate_type: nil,
             res_gate_mode: :none,
             res_gate_bcast?: false,
             res_gate_round?: false,
             res_round_acc?: false,
             out_id: out_id,
             out_t: out_t,
             out_shape: out_shape
           }}

        {:ok, node} ->
          {add_node, has_trailing_cast?} =
            case node do
              %{op: :as_type, args: [inner]} -> {Map.get(smap, inner), true}
              %{op: :add} = a -> {a, false}
              _ -> {nil, false}
            end

          case add_node do
            %{op: :add, args: [u, v], type: add_t}
            when add_t == {:f, 32} or
                   (not has_trailing_cast? and add_t == out_t and add_t in [{:bf, 16}, {:f, 16}]) ->
              match_combine_add_pair(
                u,
                v,
                red_out_id,
                red_out_shape,
                m_outer,
                add_t,
                smap,
                inputs,
                all_nodes
              ) ||
                match_combine_add_pair(
                  v,
                  u,
                  red_out_id,
                  red_out_shape,
                  m_outer,
                  add_t,
                  smap,
                  inputs,
                  all_nodes
                ) ||
                :error

            _ ->
              :error
          end
          |> case do
            {:ok, info} ->
              {:ok, Map.merge(info, %{out_id: out_id, out_t: out_t, out_shape: out_shape})}

            _ ->
              :error
          end

        :error ->
          :error
      end
    end
  end

  defp unwrap_trailing_post_views(nil, _target_shape, _smap), do: :error

  defp unwrap_trailing_post_views(%{shape: shape} = node, target_shape, _smap)
       when shape == target_shape do
    {:ok, node}
  end

  defp unwrap_trailing_post_views(%{op: op, args: [inner]}, target_shape, smap)
       when op in [:reshape, :squeeze, :new_axis] do
    unwrap_trailing_post_views(Map.get(smap, inner), target_shape, smap)
  end

  defp unwrap_trailing_post_views(_, _target_shape, _smap), do: :error

  defp match_combine_add_pair(
         red_expr,
         res_expr,
         red_out_id,
         red_out_shape,
         m_outer,
         add_t,
         smap,
         inputs,
         all_nodes
       ) do
    red_round_mode =
      case {add_t, Map.get(smap, red_expr)} do
        {{:f, 32}, nil} when red_expr == red_out_id ->
          {:ok, false}

        {half_t, %{op: :as_type, args: [^red_out_id], type: half_t}}
        when half_t in [{:bf, 16}, {:f, 16}] ->
          {:ok, true}

        _ ->
          :error
      end

    case red_round_mode do
      {:ok, round_acc?} ->
        case match_plain_residual(res_expr, red_out_id, red_out_shape, smap, inputs, all_nodes) ||
               match_gated_residual(
                 res_expr,
                 red_out_id,
                 red_out_shape,
                 m_outer,
                 smap,
                 inputs,
                 all_nodes
               ) do
          {:ok, info} -> {:ok, Map.put(info, :res_round_acc?, round_acc?)}
          _ -> nil
        end

      :error ->
        nil
    end
  end

  defp match_plain_residual(res_expr, red_out_id, red_out_shape, smap, inputs, all_nodes) do
    res_id =
      case Map.get(smap, res_expr) do
        nil ->
          res_expr

        %{op: :as_type, args: [inner], type: dst_t} ->
          if Map.has_key?(smap, inner) do
            nil
          else
            src_node = Map.fetch!(all_nodes, inner)
            if lossless_float_widening_cast?(src_node.type, dst_t), do: inner, else: nil
          end

        _ ->
          nil
      end

    if res_id != nil and res_id != red_out_id and
         Enum.sort(inputs) == Enum.sort([red_out_id, res_id]) do
      res_node = Map.fetch!(all_nodes, res_id)

      if res_node.shape == red_out_shape and res_node.type in @fast_float_types do
        {:ok,
         %{
           res_id: res_id,
           res_t: res_node.type,
           res_gate: nil,
           res_gate_type: nil,
           res_gate_mode: :none,
           res_gate_bcast?: false,
           res_gate_round?: false
         }}
      end
    end
  end

  defp match_gated_residual(
         res_expr,
         red_out_id,
         red_out_shape,
         m_outer,
         smap,
         inputs,
         all_nodes
       ) do
    mul_node =
      case Map.get(smap, res_expr) do
        %{op: :multiply} = m ->
          m

        %{op: :as_type, args: [inner], type: dst_t} ->
          case Map.get(smap, inner) do
            %{op: :multiply, type: src_t} = m ->
              if lossless_float_widening_cast?(src_t, dst_t), do: m, else: nil

            _ ->
              nil
          end

        _ ->
          nil
      end

    case mul_node do
      %{op: :multiply, args: [m_a, m_b], type: mul_t} when mul_t in @fast_float_types ->
        match_gated_mul_pair(
          m_a,
          m_b,
          mul_t,
          red_out_id,
          red_out_shape,
          m_outer,
          smap,
          inputs,
          all_nodes
        ) ||
          match_gated_mul_pair(
            m_b,
            m_a,
            mul_t,
            red_out_id,
            red_out_shape,
            m_outer,
            smap,
            inputs,
            all_nodes
          )

      _ ->
        nil
    end
  end

  defp match_gated_mul_pair(
         res_side,
         gate_side,
         mul_t,
         red_out_id,
         red_out_shape,
         m_outer,
         smap,
         inputs,
         all_nodes
       ) do
    with {:ok, res_id, res_t} <- extract_combine_x(res_side, smap, red_out_shape, all_nodes),
         {:ok, g_id, g_t, g_mode, g_bcast?, sig_t} <-
           extract_res_gate(gate_side, smap, red_out_shape, m_outer, all_nodes),
         true <- res_id != red_out_id and g_id != red_out_id,
         true <- view_root_in_nodes(res_id, all_nodes) != view_root_in_nodes(g_id, all_nodes),
         true <- Enum.sort(inputs) == Enum.sort(Enum.uniq([red_out_id, res_id, g_id])),
         {:ok, round?} <- resolve_res_gate_rounding(mul_t, res_t, g_mode, sig_t, g_t) do
      {:ok,
       %{
         res_id: res_id,
         res_t: res_t,
         res_gate: g_id,
         res_gate_type: g_t,
         res_gate_mode: g_mode,
         res_gate_bcast?: g_bcast?,
         res_gate_round?: round?
       }}
    else
      _ -> nil
    end
  end

  defp resolve_res_gate_rounding(mul_t, res_t, g_mode, sig_t, g_t) do
    cond do
      mul_t == res_t and res_t in [{:bf, 16}, {:f, 16}] and
          (g_mode == :mul or sig_t == g_t) ->
        {:ok, true}

      mul_t == {:f, 32} and (g_mode == :mul or sig_t == {:f, 32}) ->
        {:ok, false}

      mul_t == {:f, 32} and g_mode == :sigmoid_mul and sig_t == g_t and res_t == {:f, 32} ->
        {:ok, true}

      true ->
        :error
    end
  end

  defp extract_res_gate(expr_id, smap, red_out_shape, m_outer, all_nodes) do
    rank = tuple_size(red_out_shape)

    unwrapped =
      case Map.get(smap, expr_id) do
        %{op: :as_type, args: [inner], type: dst_t} ->
          src_node = Map.get(smap, inner) || Map.fetch!(all_nodes, inner)
          if lossless_float_widening_cast?(src_node.type, dst_t), do: inner, else: nil

        _ ->
          expr_id
      end

    if unwrapped == nil do
      :error
    else
      case Map.get(smap, unwrapped) do
        %{op: :broadcast, args: [b_src], axes: b_axes} ->
          b_src_node = Map.get(smap, b_src) || Map.fetch!(all_nodes, b_src)

          axes_ok? =
            (b_src_node.shape == put_elem(red_out_shape, rank - 1, 1) and
               b_axes == Enum.to_list(0..(rank - 1)//1)) or
              (b_src_node.shape == Tuple.delete_at(red_out_shape, rank - 1) and
                 b_axes == Enum.to_list(0..(rank - 2)//1))

          if axes_ok? do
            case unwrap_res_gate_leaf(b_src, smap, all_nodes) do
              {:ok, g_id, g_mode, sig_t} ->
                g_node = Map.fetch!(all_nodes, g_id)

                if g_node.type in @fast_float_types and
                     Types.shape_size(g_node.shape) == m_outer do
                  {:ok, g_id, g_node.type, g_mode, true, sig_t}
                else
                  :error
                end

              :error ->
                :error
            end
          else
            :error
          end

        _ ->
          case unwrap_res_gate_leaf(unwrapped, smap, all_nodes) do
            {:ok, g_id, g_mode, sig_t} ->
              g_node = Map.fetch!(all_nodes, g_id)

              if g_node.type in @fast_float_types and g_node.shape == red_out_shape do
                {:ok, g_id, g_node.type, g_mode, false, sig_t}
              else
                :error
              end

            :error ->
              :error
          end
      end
    end
  end

  defp unwrap_res_gate_leaf(id, smap, all_nodes) do
    case Map.get(smap, id) do
      nil ->
        {:ok, id, :mul, nil}

      %{op: op, args: [inner]} when op in [:reshape, :squeeze, :new_axis] ->
        unwrap_res_gate_leaf(inner, smap, all_nodes)

      %{op: :as_type, args: [inner], type: dst_t} ->
        src_node = Map.get(smap, inner) || Map.fetch!(all_nodes, inner)

        if lossless_float_widening_cast?(src_node.type, dst_t),
          do: unwrap_res_gate_leaf(inner, smap, all_nodes),
          else: :error

      %{op: :sigmoid, args: [inner], type: sig_t} ->
        case unwrap_combine_w_leaf(inner, smap, all_nodes) do
          nil -> :error
          g_id -> {:ok, g_id, :sigmoid_mul, sig_t}
        end

      _ ->
        :error
    end
  end

  defp maybe_absorb_res_gate_sigmoid(
         %{res_gate_mode: :mul, res_gate: g_id, res_gate_type: g_t, res_id: res_id} = info,
         post_idx,
         stage_id,
         indexed,
         output_ids,
         consumers,
         all_nodes
       ) do
    absorbed =
      if not MapSet.member?(output_ids, g_id) and Map.get(consumers, g_id, 0) == 1 do
        case find_stage_producing(indexed, g_id) do
          {{:fused_elem,
            %{nodes: [%{op: :sigmoid, args: [raw_g], type: sig_t}], inputs: [raw_g]} = sig_st},
           sig_idx}
          when sig_idx < post_idx and sig_t == g_t ->
            raw_node = Map.fetch!(all_nodes, raw_g)

            if length(Map.get(sig_st, :out_nodes, [sig_st.out_node])) == 1 and
                 raw_node.type == g_t and
                 view_root_in_nodes(raw_g, all_nodes) != view_root_in_nodes(res_id, all_nodes) and
                 (info.res_gate_round? or sig_t == {:f, 32}) do
              %{
                info
                | res_gate: raw_g,
                  res_gate_mode: :sigmoid_mul
              }
              |> Map.merge(%{
                post_idx: post_idx,
                stage_id: stage_id,
                extra_drops: [sig_idx],
                extra_temps: [g_id]
              })
            end

          _ ->
            nil
        end
      end

    absorbed ||
      Map.merge(info, %{post_idx: post_idx, stage_id: stage_id, extra_drops: [], extra_temps: []})
  end

  defp maybe_absorb_res_gate_sigmoid(
         info,
         post_idx,
         stage_id,
         _indexed,
         _output_ids,
         _consumers,
         _all_nodes
       ) do
    Map.merge(info, %{post_idx: post_idx, stage_id: stage_id, extra_drops: [], extra_temps: []})
  end

  defp view_root_in_nodes(id, all_nodes) do
    case Map.get(all_nodes, id) do
      %{op: op, args: [src | _]} when op in [:reshape, :squeeze, :new_axis, :slice, :bitcast] ->
        view_root_in_nodes(src, all_nodes)

      _ ->
        id
    end
  end
end
