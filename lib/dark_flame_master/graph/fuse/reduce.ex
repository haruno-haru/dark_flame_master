defmodule DarkFlameMaster.Graph.Fuse.Reduce do
  @moduledoc false

  alias DarkFlameMaster.Codegen.Ops
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  import DarkFlameMaster.Graph.Fuse.Match

  @doc false
  def fuse_reduce_unary_stages(stages, nodes, temp_buffers, outputs, target) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {rewritten, eliminated} =
      do_fuse_reduce_unary_stages(stages, nodes, output_ids, target, MapSet.new())

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {rewritten, remaining_temps}
  end

  defp do_fuse_reduce_unary_stages(stages, nodes, output_ids, target, eliminated) do
    consumers = Stage.count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    case find_reduce_unary_fusion(indexed, nodes, output_ids, consumers, target) do
      nil ->
        {stages, eliminated}

      {:prologue, p_idx, red_idx, new_reduce, drop_temp} ->
        new_stages =
          indexed
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == p_idx -> []
              idx == red_idx -> [new_reduce]
              true -> [stage]
            end
          end)

        do_fuse_reduce_unary_stages(
          new_stages,
          nodes,
          output_ids,
          target,
          MapSet.put(eliminated, drop_temp)
        )

      {:epilogue, red_idx, e_idx, new_reduce, drop_temp} ->
        new_stages =
          indexed
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == e_idx -> []
              idx == red_idx -> [new_reduce]
              true -> [stage]
            end
          end)

        do_fuse_reduce_unary_stages(
          new_stages,
          nodes,
          output_ids,
          target,
          MapSet.put(eliminated, drop_temp)
        )
    end
  end

  defp find_reduce_unary_fusion(indexed, nodes, output_ids, consumers, target) do
    Enum.find_value(indexed, fn
      {{:reduce, st}, red_idx} ->
        try_reduce_prologue(st, red_idx, indexed, nodes, output_ids, consumers, target) ||
          try_reduce_epilogue(st, red_idx, indexed, nodes, output_ids, consumers, target)

      _ ->
        nil
    end)
  end

  defp cpu_reduce_prologue_allowed?(st, pe) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    red_axes = Enum.sort(st.axes)
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))
    total = Types.shape_size(st.input_shape)
    red_type = Map.get(st, :reduce_type, st.type)

    contiguous_suffix? =
      red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    non_complex? =
      not Types.complex_type?(st.input_type) and not Types.complex_type?(red_type)

    parallel_shape? =
      not SymDim.static_eq?(red_size, 0) and
        SymDim.static_int?(total) and total >= 32_768 and
        SymDim.static_int?(st.size) and
        (st.size >= 2 or (st.size == 1 and contiguous_suffix?))

    simd_vsum_path? =
      Map.get(pe, :simd?, false) and st.op == :sum and contiguous_suffix? and
        st.input_type in [{:f, 32}, {:f, 64}] and red_type == st.input_type

    non_simd_parallel_path? =
      not Map.get(pe, :simd?, false) and st.op in [:product, :reduce_max, :reduce_min]

    non_complex? and parallel_shape? and (simd_vsum_path? or non_simd_parallel_path?)
  end

  defp try_reduce_prologue(st, red_idx, indexed, nodes, output_ids, consumers, target) do
    if Map.get(st, :prologue) != nil or MapSet.member?(output_ids, st.input) or
         Map.get(consumers, st.input, 0) != 1 do
      nil
    else
      case find_stage_producing(indexed, st.input) do
        {{:fused_elem, pe}, p_idx} when p_idx < red_idx ->
          # On CPU, fuse unary prologues only when the fused reduce preserves parallel dispatch
          # and SIMD vectorization (or the producer itself was non-SIMD into a parallel reduce).
          cpu_allowed? = target != :cpu or cpu_reduce_prologue_allowed?(st, pe)

          case pe.inputs do
            [src_id] when cpu_allowed? ->
              if pure_unary_elem_chain?(pe, src_id, st.input_shape, nodes) do
                src_node = Map.fetch!(nodes, src_id)

                prologue = %{
                  in_node: src_id,
                  in_type: src_node.type,
                  out_node: st.input,
                  out_type: st.input_type,
                  simd?: Map.get(pe, :simd?, false),
                  nodes: pe.nodes
                }

                updated =
                  {:reduce,
                   st
                   |> Map.put(:input, src_id)
                   |> Map.put(:input_type, src_node.type)
                   |> Map.put(:prologue, prologue)}

                {:prologue, p_idx, red_idx, updated, st.input}
              end

            _ ->
              nil
          end

        _ ->
          nil
      end
    end
  end

  defp try_reduce_epilogue(st, red_idx, indexed, nodes, output_ids, consumers, target) do
    red_type = Map.get(st, :reduce_type, st.type)

    if Map.get(st, :epilogue) != nil or MapSet.member?(output_ids, st.out_node) or
         Map.get(consumers, st.out_node, 0) != 1 or
         (target == :cpu and Types.complex_type?(red_type)) do
      nil
    else
      case find_sole_consumer_stage(indexed, st.out_node, red_idx) do
        {{:fused_elem, ep}, e_idx} when e_idx > red_idx ->
          if ep.inputs == [st.out_node] and
               pure_unary_elem_chain?(ep, st.out_node, st.out_shape, nodes) do
            epilogue = %{
              in_node: st.out_node,
              in_type: red_type,
              out_node: ep.out_node,
              out_type: ep.type,
              nodes: ep.nodes
            }

            updated =
              {:reduce,
               st
               |> Map.put(:out_node, ep.out_node)
               |> Map.put(:type, ep.type)
               |> Map.put(:reduce_type, red_type)
               |> Map.put(:epilogue, epilogue)}

            {:epilogue, red_idx, e_idx, updated, st.out_node}
          end

        _ ->
          nil
      end
    end
  end

  defp pure_unary_elem_chain?(fe, in_id, expected_shape, nodes) do
    scope_ids = MapSet.new(fe.nodes, & &1.id)
    in_node = Map.fetch!(nodes, in_id)

    fe.inputs == [in_id] and
      Map.get(fe, :out_nodes, [fe.out_node]) == [fe.out_node] and
      fe.shape == expected_shape and
      in_node.shape == expected_shape and
      length(fe.nodes) <= 32 and
      Enum.all?(fe.nodes, fn node ->
        cond do
          node.op in [:iota, :eye, :sym_constant] ->
            false

          node.op == :broadcast ->
            case node.args do
              [cid] ->
                child = Map.fetch!(nodes, cid)

                child.op == :constant or
                  (cid == in_id and
                     Ops.contiguous_identity_broadcast?(child.shape, node.shape, node.axes)) or
                  (MapSet.member?(scope_ids, cid) and
                     ((child.shape == {} and node.axes == []) or
                        Ops.contiguous_identity_broadcast?(child.shape, node.shape, node.axes)))

              _ ->
                false
            end

          true ->
            Enum.all?(node.args, fn arg ->
              arg == in_id or MapSet.member?(scope_ids, arg)
            end)
        end
      end)
  end
end
