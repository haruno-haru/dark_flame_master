defmodule DarkFlameMaster.Graph.Fuse.MatMul do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  import DarkFlameMaster.Graph.Fuse.Match

  @fast_float_types GraphOps.fast_float_types()

  @doc false
  def absorb_dot_rhs_transposes(stages, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {rewritten, eliminated} =
      do_absorb_dot_rhs_transposes(stages, output_ids, MapSet.new())

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {rewritten, remaining_temps}
  end

  defp do_absorb_dot_rhs_transposes(stages, output_ids, eliminated) do
    consumer_counts = Stage.count_stage_consumers(stages)

    case find_dot_rhs_transpose_pair(stages, output_ids, consumer_counts) do
      nil ->
        {stages, eliminated}

      {tr_idx, dot_idx, new_c2} ->
        {:transpose, tr_st} = Enum.at(stages, tr_idx)
        {:dot, dot_st} = Enum.at(stages, dot_idx)

        updated_dot =
          {:dot, %{dot_st | rhs: tr_st.input, rhs_shape: tr_st.input_shape, c2: new_c2}}

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == tr_idx -> []
              idx == dot_idx -> [updated_dot]
              true -> [stage]
            end
          end)

        do_absorb_dot_rhs_transposes(
          new_stages,
          output_ids,
          MapSet.put(eliminated, tr_st.out_node)
        )
    end
  end

  defp find_dot_rhs_transpose_pair(stages, output_ids, consumer_counts) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:transpose, tr_st}, tr_idx} ->
        tr_out = tr_st.out_node

        if not MapSet.member?(output_ids, tr_out) and
             Map.get(consumer_counts, tr_out, 0) == 1 and
             last_two_swap_axes?(tr_st.axes) do
          Enum.find_value(indexed, fn
            {{:dot, dot_st}, dot_idx}
            when dot_idx > tr_idx and dot_st.rhs == tr_out and dot_st.lhs != tr_out ->
              case dot_rhs_transpose_flip(dot_st) do
                {:ok, new_c2} -> {tr_idx, dot_idx, new_c2}
                :error -> nil
              end

            _ ->
              nil
          end)
        end

      _ ->
        nil
    end)
  end

  defp last_two_swap_axes?(axes) do
    r = length(axes)
    r >= 2 and axes == Enum.to_list(0..(r - 3)//1) ++ [r - 1, r - 2]
  end

  defp dot_rhs_transpose_flip(st) do
    r1 = tuple_size(st.lhs_shape)
    r2 = tuple_size(st.rhs_shape)
    nb = length(st.b1)

    supported_types? =
      st.lhs_type == st.rhs_type and
        (st.type in [{:f, 32}, {:f, 64}, {:f, 16}, {:bf, 16}] or
           st.lhs_type in [{:f8_e4m3fn, 8}, {:f, 8}])

    cond do
      not supported_types? or r1 != r2 ->
        :error

      r1 == 2 and st.b1 == [] and st.b2 == [] and st.c1 == [1] and st.c2 == [0] ->
        {:ok, [1]}

      r1 == 2 and st.b1 == [] and st.b2 == [] and st.c1 == [1] and st.c2 == [1] ->
        {:ok, [0]}

      r1 >= 3 and nb == r1 - 2 and st.b1 == Enum.to_list(0..(nb - 1)//1) and
        st.b2 == st.b1 and st.c1 == [r1 - 1] and st.c2 == [r2 - 2] ->
        {:ok, [r2 - 1]}

      r1 >= 3 and nb == r1 - 2 and st.b1 == Enum.to_list(0..(nb - 1)//1) and
        st.b2 == st.b1 and st.c1 == [r1 - 1] and st.c2 == [r2 - 1] ->
        {:ok, [r2 - 2]}

      true ->
        :error
    end
  end

  ## Fuse `dequantize(qw) |> Nx.dot` into `:quant_matmul`

  @doc false
  def fuse_quant_matmul_stages(stages, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {rewritten, eliminated} =
      do_fuse_quant_matmul_stages(stages, output_ids, MapSet.new())

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {rewritten, remaining_temps}
  end

  defp do_fuse_quant_matmul_stages(stages, output_ids, eliminated) do
    consumer_counts = Stage.count_stage_consumers(stages)

    case find_quant_dequant_dot_pair(stages, output_ids, consumer_counts) do
      nil ->
        {stages, eliminated}

      {dq_idx, tr_idx, dot_idx, dq_st, dot_st, drop_ids} ->
        {n, k} = dq_st.out_shape
        lhs_dims = Tuple.to_list(dot_st.lhs_shape)
        m = Enum.drop(lhs_dims, -1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        qmm_stage =
          {:quant_matmul,
           %{
             id: dot_st.id,
             out_node: dot_st.out_node,
             x: dot_st.lhs,
             packed: dq_st.packed,
             scales: dq_st.scales,
             biases: dq_st.biases,
             residual: nil,
             x_shape: dot_st.lhs_shape,
             x_type: dot_st.lhs_type,
             scale_type: if(dq_st.mode == :mxfp4, do: {:u, 8}, else: dq_st.type),
             out_shape: dot_st.out_shape,
             type: dot_st.type,
             m: m,
             n: n,
             k: k,
             bits: dq_st.bits,
             group_size: dq_st.group_size,
             mode: dq_st.mode,
             size: dot_st.size
           }}

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == dq_idx -> []
              idx == tr_idx -> []
              idx == dot_idx -> [qmm_stage]
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_ids, eliminated, &MapSet.put(&2, &1))
        do_fuse_quant_matmul_stages(new_stages, output_ids, new_elim)
    end
  end

  defp find_quant_dequant_dot_pair(stages, output_ids, consumer_counts) do
    indexed = Enum.with_index(stages)
    valid_types = [{:f, 16}, {:bf, 16}, {:f, 32}]

    Enum.find_value(indexed, fn
      {{:quant_dequantize, dq_st}, dq_idx} ->
        w_id = dq_st.out_node

        if tuple_size(dq_st.out_shape) == 2 and
             dq_st.type in valid_types and
             not MapSet.member?(output_ids, w_id) and
             Map.get(consumer_counts, w_id, 0) == 1 do
          # Case 1: direct dequantize(qw) -> Nx.dot(x, [-1], w, [1])
          direct =
            Enum.find_value(indexed, fn
              {{:dot, dot_st}, dot_idx}
              when dot_idx > dq_idx and dot_st.rhs == w_id and dot_st.lhs != w_id ->
                r1 = tuple_size(dot_st.lhs_shape)

                if r1 >= 1 and dot_st.b1 == [] and dot_st.b2 == [] and
                     dot_st.c1 == [r1 - 1] and dot_st.c2 == [1] and
                     dot_st.lhs_type in valid_types and dot_st.type in valid_types do
                  {dq_idx, nil, dot_idx, dq_st, dot_st, [w_id]}
                end

              _ ->
                nil
            end)

          # Case 2: dequantize(qw) -> transpose([1, 0]) -> Nx.dot(x, [-1], wt, [0])
          direct ||
            Enum.find_value(indexed, fn
              {{:transpose, tr_st}, tr_idx}
              when tr_idx > dq_idx and tr_st.input == w_id and tr_st.axes == [1, 0] ->
                tr_id = tr_st.out_node

                if not MapSet.member?(output_ids, tr_id) and
                     Map.get(consumer_counts, tr_id, 0) == 1 do
                  Enum.find_value(indexed, fn
                    {{:dot, dot_st}, dot_idx}
                    when dot_idx > tr_idx and dot_st.rhs == tr_id and dot_st.lhs != tr_id ->
                      r1 = tuple_size(dot_st.lhs_shape)

                      if r1 >= 1 and dot_st.b1 == [] and dot_st.b2 == [] and
                           dot_st.c1 == [r1 - 1] and dot_st.c2 == [0] and
                           dot_st.lhs_type in valid_types and dot_st.type in valid_types do
                        {dq_idx, tr_idx, dot_idx, dq_st, dot_st, [w_id, tr_id]}
                      end

                    _ ->
                      nil
                  end)
                end

              _ ->
                nil
            end)
        end

      _ ->
        nil
    end)
  end

  ## Fuse `:quant_matmul` followed by single-consumer same-shape/same-type residual `add`

  @doc false
  def fuse_quant_matmul_residuals(stages, nodes, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {rewritten, eliminated} =
      do_fuse_quant_matmul_residuals(stages, nodes, output_ids, MapSet.new())

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {rewritten, remaining_temps}
  end

  defp do_fuse_quant_matmul_residuals(stages, nodes, output_ids, eliminated) do
    consumer_counts = Stage.count_stage_consumers(stages)

    case find_quant_matmul_residual_pair(stages, nodes, output_ids, consumer_counts) do
      nil ->
        {stages, eliminated}

      {qm_idx, elem_idx, res_id} ->
        {:quant_matmul, qm_st} = Enum.at(stages, qm_idx)
        {:fused_elem, elem_st} = Enum.at(stages, elem_idx)

        fused_stage =
          {:quant_matmul, %{qm_st | id: elem_st.id, out_node: elem_st.out_node, residual: res_id}}

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == qm_idx -> []
              idx == elem_idx -> [fused_stage]
              true -> [stage]
            end
          end)

        do_fuse_quant_matmul_residuals(
          new_stages,
          nodes,
          output_ids,
          MapSet.put(eliminated, qm_st.out_node)
        )
    end
  end

  defp find_quant_matmul_residual_pair(stages, nodes, output_ids, consumer_counts) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:quant_matmul, qm_st}, qm_idx} ->
        qm_out = qm_st.out_node

        if Map.get(qm_st, :residual) == nil and
             not SymDim.static_eq?(qm_st.size, 0) and
             not MapSet.member?(output_ids, qm_out) and
             Map.get(consumer_counts, qm_out, 0) == 1 do
          Enum.find_value(indexed, fn
            {{:fused_elem, elem_st}, elem_idx} when elem_idx > qm_idx ->
              match_quant_matmul_residual_elem(qm_idx, elem_idx, qm_st, elem_st, nodes)

            _ ->
              nil
          end)
        end

      _ ->
        nil
    end)
  end

  defp match_quant_matmul_residual_elem(qm_idx, elem_idx, qm_st, elem_st, nodes) do
    qm_out = qm_st.out_node

    with [out_id] <- Map.get(elem_st, :out_nodes, [elem_st.out_node]),
         [%{id: ^out_id, op: :add, args: [a, b], shape: out_shape, type: out_type}] <-
           elem_st.nodes,
         true <- out_shape == qm_st.out_shape and out_type == qm_st.type,
         res_id when is_integer(res_id) and res_id != qm_out <-
           other_add_operand(a, b, qm_out),
         true <- res_id in elem_st.inputs,
         %{shape: ^out_shape, type: ^out_type} <- Map.get(nodes, res_id) do
      {qm_idx, elem_idx, res_id}
    else
      _ -> nil
    end
  end

  defp other_add_operand(a, b, target) when a == target and b != target, do: b
  defp other_add_operand(a, b, target) when b == target and a != target, do: a
  defp other_add_operand(_a, _b, _target), do: nil

  ## MatMul + Epilogue Fusion

  @doc false
  def fuse_matmul_epilogues(stages, nodes, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {fused_stages, eliminated_ids} =
      do_fuse_matmul_epilogues(stages, nodes, output_ids, MapSet.new())

    renumbered =
      fused_stages
      |> Enum.with_index()
      |> Enum.map(fn {{kind, st}, idx} -> {kind, Map.put(st, :id, idx)} end)

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated_ids, tmp.node_id) end)

    {renumbered, remaining_temps}
  end

  defp do_fuse_matmul_epilogues(stages, nodes, output_ids, eliminated) do
    consumer_counts = Stage.count_stage_consumers(stages)

    case find_fusable_matmul_pair(stages, nodes, output_ids, consumer_counts) do
      nil ->
        {stages, eliminated}

      {dot_idx, elem_idx} ->
        {:dot, dot_st} = Enum.at(stages, dot_idx)
        {:fused_elem, elem_st} = Enum.at(stages, elem_idx)

        fused_stage =
          {:dot_fused,
           %{
             id: elem_st.id,
             out_node: elem_st.out_node,
             dot: dot_st,
             epilogue: elem_st,
             out_shape: elem_st.shape,
             type: elem_st.type,
             size: elem_st.size
           }}

        # Because elem_st is the sole consumer of dot_st.out_node (and SSA nodes are immutable),
        # removing dot_st and replacing elem_st with fused_stage preserves topological ordering.
        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == dot_idx -> []
              idx == elem_idx -> [fused_stage]
              true -> [stage]
            end
          end)

        do_fuse_matmul_epilogues(
          new_stages,
          nodes,
          output_ids,
          MapSet.put(eliminated, dot_st.out_node)
        )
    end
  end

  defp find_fusable_matmul_pair(stages, nodes, output_ids, consumer_counts) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:dot, dot_st}, dot_idx} ->
        dot_out = dot_st.out_node

        if simple_float_gemm?(dot_st) and not SymDim.static_eq?(dot_st.size, 0) and
             not MapSet.member?(output_ids, dot_out) and
             Map.get(consumer_counts, dot_out, 0) == 1 do
          Enum.find_value(indexed, fn
            {{:fused_elem, elem_st}, elem_idx} when elem_idx > dot_idx ->
              if dot_out in elem_st.inputs and
                   epilogue_compatible?(dot_st, elem_st, nodes) do
                {dot_idx, elem_idx}
              end

            _ ->
              nil
          end)
        end

      _ ->
        nil
    end)
  end

  defp simple_float_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 in [[0], [1]] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      st.type in @fast_float_types
  end

  defp epilogue_compatible?(dot_st, elem_st, nodes) do
    {m, n} = dot_st.out_shape
    dot_out = dot_st.out_node
    scope_ids = MapSet.new(elem_st.nodes, & &1.id)

    elem_st.shape == dot_st.out_shape and
      elem_st.type == dot_st.type and
      Enum.all?(elem_st.nodes, fn node ->
        case node.op do
          op when op in [:iota, :eye] ->
            false

          :broadcast ->
            [cid] = node.args
            child = Map.fetch!(nodes, cid)
            epilogue_broadcast_compatible?(child, node.axes, m, n, dot_out, scope_ids)

          _ ->
            Enum.all?(node.args, fn arg_id ->
              cond do
                MapSet.member?(scope_ids, arg_id) ->
                  true

                arg_id == dot_out ->
                  true

                true ->
                  ext = Map.fetch!(nodes, arg_id)
                  sz = Types.shape_size(ext.shape)
                  SymDim.static_eq?(sz, 1) or sz == SymDim.mul(m, n)
              end
            end)
        end
      end)
  end

  defp epilogue_broadcast_compatible?(child, axes, m, n, dot_out, scope_ids) do
    cond do
      child.op in [:constant, :sym_constant] -> true
      child.id == dot_out -> child.shape == {m, n} and axes == [0, 1]
      MapSet.member?(scope_ids, child.id) -> child.shape == {m, n} and axes == [0, 1]
      SymDim.static_eq?(Types.shape_size(child.shape), 1) -> true
      child.shape == {m, n} and axes == [0, 1] -> true
      # 1D column bias {N} broadcast along axis 1, or {1, N} along [0, 1]
      child.shape == {n} and axes == [1] -> true
      child.shape == {1, n} and axes == [0, 1] -> true
      # 1D row vector {M} broadcast along axis 0, or {M, 1} along [0, 1]
      child.shape == {m} and axes == [0] -> true
      child.shape == {m, 1} and axes == [0, 1] -> true
      true -> false
    end
  end

  @doc false
  def fuse_small_n_dot_casts(stages, _nodes, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  def fuse_small_n_dot_casts(stages, nodes, output_ids, elim, :gpu) do
    consumers = Stage.count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:dot, %{type: {:f, 32}, c1: [1], b1: [], c2: c2, b2: []} = dot}, dot_idx}
        when c2 in [[0], [1]] ->
          if tuple_size(dot.lhs_shape) == 2 and tuple_size(dot.rhs_shape) == 2 do
            n = if c2 == [1], do: elem(dot.rhs_shape, 0), else: elem(dot.rhs_shape, 1)

            if SymDim.static_int?(n) and n <= 512 do
              lhs_cast =
                if dot.lhs_type == {:f, 32} do
                  match_half_to_f32_cast_producer(
                    indexed,
                    dot.lhs,
                    dot_idx,
                    output_ids,
                    consumers,
                    nodes
                  )
                else
                  nil
                end

              rhs_cast =
                if dot.rhs_type == {:f, 32} do
                  if dot.rhs == dot.lhs do
                    lhs_cast
                  else
                    match_half_to_f32_cast_producer(
                      indexed,
                      dot.rhs,
                      dot_idx,
                      output_ids,
                      consumers,
                      nodes
                    )
                  end
                else
                  nil
                end

              if lhs_cast != nil or rhs_cast != nil do
                {new_lhs, new_lhs_t, drop_l, temp_l} =
                  case lhs_cast do
                    {orig_id, orig_t, c_idx} -> {orig_id, orig_t, [c_idx], [dot.lhs]}
                    nil -> {dot.lhs, dot.lhs_type, [], []}
                  end

                {new_rhs, new_rhs_t, drop_r, temp_r} =
                  case rhs_cast do
                    {orig_id, orig_t, c_idx} ->
                      if dot.rhs == dot.lhs do
                        {orig_id, orig_t, [], []}
                      else
                        {orig_id, orig_t, [c_idx], [dot.rhs]}
                      end

                    nil ->
                      {dot.rhs, dot.rhs_type, [], []}
                  end

                fused =
                  {:dot,
                   %{
                     dot
                     | lhs: new_lhs,
                       lhs_type: new_lhs_t,
                       rhs: new_rhs,
                       rhs_type: new_rhs_t
                   }}

                %{
                  indices: Enum.uniq(drop_l ++ drop_r),
                  replace_idx: dot_idx,
                  stage: fused,
                  drop_temps: Enum.uniq(temp_l ++ temp_r)
                }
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
        fuse_small_n_dot_casts(new_stages, nodes, output_ids, new_elim, :gpu)
    end
  end

  defp match_half_to_f32_cast_producer(indexed, node_id, before_idx, output_ids, consumers, nodes) do
    if not MapSet.member?(output_ids, node_id) and Map.get(consumers, node_id, 0) == 1 do
      case find_stage_producing(indexed, node_id) do
        {{:fused_elem, %{nodes: [%{op: :as_type, args: [orig_id]}], type: {:f, 32}} = st}, c_idx}
        when c_idx < before_idx ->
          if length(Map.get(st, :out_nodes, [st.out_node])) == 1 and st.inputs == [orig_id] do
            orig_node = Map.fetch!(nodes, orig_id)

            if orig_node.type in [{:bf, 16}, {:f, 16}] do
              {orig_id, orig_node.type, c_idx}
            end
          end

        _ ->
          nil
      end
    end
  end
end
