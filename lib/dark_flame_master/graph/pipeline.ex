defmodule DarkFlameMaster.Graph.Pipeline do
  @moduledoc false

  alias DarkFlameMaster.Graph.Fuse.{
    CrossEntropy,
    Elem,
    FlashAttention,
    MatMul,
    MoE,
    Norm,
    Reduce,
    Rope,
    Softmax,
    View
  }

  alias DarkFlameMaster.Graph.{Stage, StageSpec, Verify}
  alias DarkFlameMaster.Types

  @doc false
  def optimize_subgraph(stages, nodes, sub_inputs, temp_buffers, sub_outputs, target, opts) do
    if Stage.has_host_callbacks?(stages) do
      optimize_segmented_stages(stages, nodes, sub_inputs, sub_outputs, target, opts)
    else
      run_pure_subgraph_optimization_pipeline(
        stages,
        nodes,
        sub_inputs,
        temp_buffers,
        sub_outputs,
        target,
        opts
      )
    end
  end

  defp fuse_high_level_patterns(stages, nodes, inputs, temp_buffers, outputs, target, verify?) do
    vctx = %{nodes: nodes, inputs: inputs, outputs: outputs, target: target, verify?: verify?}
    output_ids = MapSet.new(outputs, & &1.node_id)

    {stages, elim1} =
      Norm.fuse_layer_norm_stages(stages, nodes, output_ids, MapSet.new())
      |> checked(vctx, :fuse_layer_norm)

    {stages, elim2} =
      Norm.fuse_rms_norm_stages(stages, nodes, output_ids, elim1)
      |> checked(vctx, :fuse_rms_norm)

    {stages, elim3} =
      CrossEntropy.fuse_cross_entropy_stages(stages, nodes, output_ids, elim2)
      |> checked(vctx, :fuse_cross_entropy)

    {stages, elim4} =
      Softmax.fuse_softmax_stages(stages, nodes, output_ids, elim3)
      |> checked(vctx, :fuse_softmax)

    {stages, elim5} =
      Rope.fuse_rope_stages(stages, nodes, output_ids, elim4)
      |> checked(vctx, :fuse_rope)

    {stages, elim5b} =
      Rope.fuse_rms_norm_rope_stages(stages, output_ids, elim5, target)
      |> checked(vctx, :fuse_rms_norm_rope)

    {stages, elim5c} =
      Rope.fuse_rope_put_slice_stages(stages, output_ids, elim5b, target)
      |> checked(vctx, :fuse_rope_put_slice)

    {stages, elim6} =
      Elem.fuse_split_elem_stages(stages, nodes, output_ids, elim5c)
      |> checked(vctx, :fuse_split_elem)

    {stages, elim7} =
      FlashAttention.fuse_flash_attention_stages(stages, nodes, inputs, output_ids, elim6, target)
      |> checked(vctx, :fuse_flash_attention)

    {stages, elim8} =
      Rope.fuse_qkv_post_stages(stages, output_ids, elim7, target)
      |> checked(vctx, :fuse_qkv_post)

    {stages, elim9} =
      MatMul.fuse_small_n_dot_casts(stages, nodes, output_ids, elim8, target)
      |> checked(vctx, :fuse_small_n_dot_casts)

    {stages, elim10} =
      MoE.fuse_topk_norm_stages(stages, nodes, output_ids, elim9, target)
      |> checked(vctx, :fuse_topk_norm)

    {stages, elim11} =
      MoE.fuse_weighted_combine_stages(stages, nodes, output_ids, elim10, target)
      |> checked(vctx, :fuse_weighted_combine)

    renumbered =
      stages
      |> Enum.with_index()
      |> Enum.map(fn {{kind, st}, idx} -> {kind, Map.put(st, :id, idx)} end)

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(elim11, tmp.node_id) end)

    existing_temp_ids = MapSet.new(remaining_temps, & &1.node_id)
    input_ids = MapSet.new(inputs, & &1.node_id)

    promoted_temps =
      renumbered
      |> Enum.flat_map(&StageSpec.writes/1)
      |> Enum.uniq()
      |> Enum.reject(fn oid ->
        MapSet.member?(output_ids, oid) or
          MapSet.member?(existing_temp_ids, oid) or
          MapSet.member?(input_ids, oid)
      end)
      |> Enum.map(fn oid ->
        node = Map.fetch!(nodes, oid)

        %{
          node_id: oid,
          shape: node.shape,
          type: node.type,
          size: Types.shape_size(node.shape),
          bytes: Types.byte_size(node.shape, node.type)
        }
      end)

    {renumbered, remaining_temps ++ promoted_temps}
  end

  @doc false
  def checked({stages, _} = res, %{verify?: true} = ctx, pass) do
    Verify.stages!(stages, ctx, pass, shallow_subgraphs?: true)
    res
  end

  def checked(res, _ctx, _pass), do: res

  @doc false
  def run_pure_optimization_pipeline(stages, nodes, inputs, temp_buffers, outputs, target, opts) do
    verify? = Keyword.get(opts, :__verify_graph__, false)
    vctx = %{nodes: nodes, inputs: inputs, outputs: outputs, target: target, verify?: verify?}

    {stages, temp_buffers} =
      View.elide_view_stages(stages, nodes, temp_buffers, outputs)
      |> checked(vctx, :elide_view_stages)

    {stages, temp_buffers} =
      MatMul.absorb_dot_rhs_transposes(stages, temp_buffers, outputs)
      |> checked(vctx, :absorb_dot_rhs_transposes)

    {stages, temp_buffers} =
      MatMul.fuse_quant_matmul_stages(stages, temp_buffers, outputs)
      |> checked(vctx, :fuse_quant_matmul_stages)

    {stages, temp_buffers} =
      MatMul.fuse_quant_matmul_residuals(stages, nodes, temp_buffers, outputs)
      |> checked(vctx, :fuse_quant_matmul_residuals)

    fuse_matmul? = Keyword.get(opts, :fuse_matmul_epilogue, target == :gpu)

    {stages, temp_buffers} =
      if fuse_matmul? do
        MatMul.fuse_matmul_epilogues(stages, nodes, temp_buffers, outputs)
        |> checked(vctx, :fuse_matmul_epilogues)
      else
        {stages, temp_buffers}
      end

    {stages, temp_buffers} =
      fuse_high_level_patterns(stages, nodes, inputs, temp_buffers, outputs, target, verify?)

    {stages, temp_buffers} =
      Reduce.fuse_reduce_unary_stages(stages, nodes, temp_buffers, outputs, target)
      |> checked(vctx, :fuse_reduce_unary_stages)

    {stages, temp_buffers} =
      Elem.fuse_multi_output_elem_stages(stages, nodes, temp_buffers, outputs)
      |> checked(vctx, :fuse_multi_output_elem_stages)

    View.elide_contiguous_slice_views(stages, nodes, temp_buffers, outputs, target)
    |> checked(vctx, :elide_contiguous_slice_views)
  end

  @doc false
  def run_pure_subgraph_optimization_pipeline(
        stages,
        nodes,
        inputs,
        temp_buffers,
        outputs,
        target,
        opts
      ) do
    verify? = Keyword.get(opts, :__verify_graph__, false)
    vctx = %{nodes: nodes, inputs: inputs, outputs: outputs, target: target, verify?: verify?}

    {stages, temp_buffers} =
      View.elide_view_stages(stages, nodes, temp_buffers, outputs)
      |> checked(vctx, :subgraph_elide_view_stages)

    {stages, temp_buffers} =
      MatMul.absorb_dot_rhs_transposes(stages, temp_buffers, outputs)
      |> checked(vctx, :subgraph_absorb_dot_rhs_transposes)

    {stages, temp_buffers} =
      MatMul.fuse_quant_matmul_stages(stages, temp_buffers, outputs)
      |> checked(vctx, :subgraph_fuse_quant_matmul_stages)

    {stages, temp_buffers} =
      MatMul.fuse_quant_matmul_residuals(stages, nodes, temp_buffers, outputs)
      |> checked(vctx, :subgraph_fuse_quant_matmul_residuals)

    fuse_matmul? = Keyword.get(opts, :fuse_matmul_epilogue, target == :gpu)

    {stages, temp_buffers} =
      if fuse_matmul? do
        MatMul.fuse_matmul_epilogues(stages, nodes, temp_buffers, outputs)
        |> checked(vctx, :subgraph_fuse_matmul_epilogues)
      else
        {stages, temp_buffers}
      end

    # Apply zero-scratch high-level fusions inside :cond/:while subgraphs as well
    # (e.g. autoregressive decode loops in text generation).
    {stages, temp_buffers} =
      fuse_subgraph_high_level_patterns(
        stages,
        nodes,
        inputs,
        temp_buffers,
        outputs,
        target,
        verify?
      )

    {stages, temp_buffers} =
      Reduce.fuse_reduce_unary_stages(stages, nodes, temp_buffers, outputs, target)
      |> checked(vctx, :subgraph_fuse_reduce_unary_stages)

    {stages, temp_buffers} =
      Elem.fuse_multi_output_elem_stages(stages, nodes, temp_buffers, outputs)
      |> checked(vctx, :subgraph_fuse_multi_output_elem_stages)

    View.elide_contiguous_slice_views(stages, nodes, temp_buffers, outputs, target)
    |> checked(vctx, :subgraph_elide_contiguous_slice_views)
  end

  defp fuse_subgraph_high_level_patterns(
         stages,
         nodes,
         inputs,
         temp_buffers,
         outputs,
         target,
         verify?
       ) do
    vctx = %{nodes: nodes, inputs: inputs, outputs: outputs, target: target, verify?: verify?}
    output_ids = MapSet.new(outputs, & &1.node_id)

    {stages, elim1} =
      Norm.fuse_layer_norm_stages(stages, nodes, output_ids, MapSet.new())
      |> checked(vctx, :subgraph_fuse_layer_norm)

    {stages, elim2} =
      Norm.fuse_rms_norm_stages(stages, nodes, output_ids, elim1)
      |> checked(vctx, :subgraph_fuse_rms_norm)

    {stages, elim3} =
      Softmax.fuse_softmax_stages(stages, nodes, output_ids, elim2)
      |> checked(vctx, :subgraph_fuse_softmax)

    {stages, elim4} =
      Rope.fuse_rope_stages(stages, nodes, output_ids, elim3)
      |> checked(vctx, :subgraph_fuse_rope)

    {stages, elim5} =
      Rope.fuse_rms_norm_rope_stages(stages, output_ids, elim4, target)
      |> checked(vctx, :subgraph_fuse_rms_norm_rope)

    {stages, elim6} =
      Elem.fuse_split_elem_stages(stages, nodes, output_ids, elim5)
      |> checked(vctx, :subgraph_fuse_split_elem)

    renumbered =
      stages
      |> Enum.with_index()
      |> Enum.map(fn {{kind, st}, idx} -> {kind, Map.put(st, :id, idx)} end)

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(elim6, tmp.node_id) end)

    existing_temp_ids = MapSet.new(remaining_temps, & &1.node_id)
    input_ids = MapSet.new(inputs, & &1.node_id)

    promoted_temps =
      renumbered
      |> Enum.flat_map(&StageSpec.writes/1)
      |> Enum.uniq()
      |> Enum.reject(fn oid ->
        MapSet.member?(output_ids, oid) or
          MapSet.member?(existing_temp_ids, oid) or
          MapSet.member?(input_ids, oid)
      end)
      |> Enum.map(fn oid ->
        node = Map.fetch!(nodes, oid)

        %{
          node_id: oid,
          shape: node.shape,
          type: node.type,
          size: Types.shape_size(node.shape),
          bytes: Types.byte_size(node.shape, node.type)
        }
      end)

    {renumbered, remaining_temps ++ promoted_temps}
  end

  # When a scope contains host callbacks (:io_call / :runtime_call / host :cond / host :while),
  # schedule stages respecting both data dependencies and monotonic io_call definition order,
  # then optimize each contiguous pure-Mojo segment independently with its exact live-out set
  # so fusion/view-elision never reorder or alias across a host callback boundary.
  @doc false
  def optimize_segmented_stages(stages, nodes, inputs, outputs, target, opts) do
    ordered = order_stages_for_io_calls(stages)
    runs = split_into_runs(ordered)
    scope_out_set = MapSet.new(outputs, & &1.node_id)
    inputs_by_node = Map.new(inputs, &{&1.node_id, &1})

    {annotated_runs, _needed} =
      runs
      |> Enum.reverse()
      |> Enum.map_reduce(scope_out_set, fn
        {:host, stage}, needed ->
          reads = MapSet.new(Stage.stage_input_ids(stage))
          writes = MapSet.new(Stage.stage_output_ids(stage))
          {{:host, stage}, MapSet.union(MapSet.difference(needed, writes), reads)}

        {:pure, pure_stages}, needed ->
          produced =
            Enum.reduce(pure_stages, MapSet.new(), fn s, acc ->
              Enum.reduce(Stage.stage_output_ids(s), acc, &MapSet.put(&2, &1))
            end)

          live_outs = MapSet.intersection(produced, needed)

          reads =
            Enum.reduce(pure_stages, MapSet.new(), fn s, acc ->
              Enum.reduce(Stage.stage_input_ids(s), acc, &MapSet.put(&2, &1))
            end)

          next_needed = MapSet.union(MapSet.difference(needed, produced), reads)
          {{:pure, pure_stages, live_outs, MapSet.difference(reads, produced)}, next_needed}
      end)

    {opt_stages_rev, temps_rev} =
      annotated_runs
      |> Enum.reverse()
      |> Enum.reduce({[], []}, fn
        {:host, stage}, {st_acc, tmp_acc} ->
          host_temps =
            stage
            |> StageSpec.writes()
            |> Enum.reject(
              &(MapSet.member?(scope_out_set, &1) or Map.has_key?(inputs_by_node, &1))
            )
            |> Enum.map(fn nid ->
              n = Map.fetch!(nodes, nid)

              %{
                node_id: nid,
                shape: n.shape,
                type: n.type,
                size: Types.shape_size(n.shape),
                bytes: safe_byte_size(n.shape, n.type)
              }
            end)

          {[stage | st_acc], Enum.reverse(host_temps, tmp_acc)}

        {:pure, pure_stages, live_out_set, ext_in_set}, {st_acc, tmp_acc} ->
          seg_inputs =
            ext_in_set
            |> MapSet.to_list()
            |> Enum.sort()
            |> Enum.map(fn nid ->
              case Map.fetch(inputs_by_node, nid) do
                {:ok, inp} ->
                  Map.put_new(inp, :kind, :param)

                :error ->
                  n = Map.fetch!(nodes, nid)
                  %{node_id: nid, kind: :param, shape: n.shape, type: n.type}
              end
            end)

          seg_outputs =
            live_out_set
            |> MapSet.to_list()
            |> Enum.sort()
            |> Enum.with_index()
            |> Enum.map(fn {nid, slot} ->
              n = Map.fetch!(nodes, nid)

              %{
                slot: slot,
                node_id: nid,
                shape: n.shape,
                type: n.type,
                size: Types.shape_size(n.shape),
                bytes: Types.byte_size(n.shape, n.type)
              }
            end)

          produced_ids =
            pure_stages
            |> Enum.flat_map(&Stage.stage_output_ids/1)
            |> Enum.uniq()

          seg_temps =
            produced_ids
            |> Enum.reject(&MapSet.member?(live_out_set, &1))
            |> Enum.map(fn nid ->
              n = Map.fetch!(nodes, nid)

              %{
                node_id: nid,
                shape: n.shape,
                type: n.type,
                size: Types.shape_size(n.shape),
                bytes: safe_byte_size(n.shape, n.type)
              }
            end)

          {opt_seg, opt_temps} =
            run_pure_optimization_pipeline(
              pure_stages,
              nodes,
              seg_inputs,
              seg_temps,
              seg_outputs,
              target,
              opts
            )

          non_scope_outs =
            seg_outputs
            |> Enum.reject(&MapSet.member?(scope_out_set, &1.node_id))
            |> Enum.map(fn o ->
              %{node_id: o.node_id, shape: o.shape, type: o.type, size: o.size, bytes: o.bytes}
            end)

          {Enum.reverse(opt_seg, st_acc), Enum.reverse(opt_temps ++ non_scope_outs, tmp_acc)}
      end)

    final_stages = Enum.reverse(opt_stages_rev)
    final_temps = temps_rev |> Enum.reverse() |> Enum.uniq_by(& &1.node_id)
    {final_stages, final_temps}
  end

  defp safe_byte_size(shape, {_kind, bits} = type)
       when is_integer(bits) and bits >= 8 and rem(bits, 8) == 0 do
    Types.byte_size(shape, type)
  end

  defp safe_byte_size(_shape, _type), do: nil

  defp split_into_runs(stages) do
    stages
    |> Enum.reduce([], fn stage, acc ->
      if Stage.stage_has_host_callbacks?(stage) do
        [{:host, stage} | acc]
      else
        case acc do
          [{:pure, prev} | rest] -> [{:pure, [stage | prev]} | rest]
          _ -> [{:pure, [stage]} | acc]
        end
      end
    end)
    |> Enum.reverse()
    |> Enum.map(fn
      {:pure, rev} -> {:pure, Enum.reverse(rev)}
      other -> other
    end)
  end

  defp order_stages_for_io_calls(stages) do
    n = length(stages)

    if n <= 1 do
      stages
    else
      stage_tuple = List.to_tuple(stages)

      producer_of =
        stages
        |> Enum.with_index()
        |> Enum.reduce(%{}, fn {stage, idx}, acc ->
          Enum.reduce(Stage.stage_output_ids(stage), acc, fn oid, m -> Map.put(m, oid, idx) end)
        end)

      {succs, in_deg} =
        stages
        |> Enum.with_index()
        |> Enum.reduce({%{}, %{}}, fn {stage, idx}, {s_acc, deg_acc} ->
          preds =
            stage
            |> Stage.stage_input_ids()
            |> Enum.flat_map(fn nid ->
              case Map.fetch(producer_of, nid) do
                {:ok, p_idx} when p_idx != idx -> [p_idx]
                _ -> []
              end
            end)
            |> Enum.uniq()

          s_acc =
            Enum.reduce(preds, s_acc, fn p_idx, m ->
              Map.update(m, p_idx, [idx], &[idx | &1])
            end)

          {s_acc, Map.put(deg_acc, idx, length(preds))}
        end)

      # Add cycle-safe ordering edges between stages carrying monotonic io_ref values
      # so io_call ordering is always respected without ever reordering independent
      # runtime_call stages behind later io_calls.
      io_chain =
        for idx <- 0..(n - 1)//1,
            ref = stage_min_io_ref(elem(stage_tuple, idx)),
            is_integer(ref) do
          {ref, idx}
        end
        |> Enum.sort()
        |> Enum.map(&elem(&1, 1))

      {succs, in_deg} =
        io_chain
        |> Enum.chunk_every(2, 1, :discard)
        |> Enum.reduce({succs, in_deg}, fn [prev_idx, next_idx], {s_acc, d_acc} ->
          already_edge? = next_idx in Map.get(s_acc, prev_idx, [])

          if already_edge? or dag_reachable?(s_acc, next_idx, prev_idx) do
            {s_acc, d_acc}
          else
            {
              Map.update(s_acc, prev_idx, [next_idx], &[next_idx | &1]),
              Map.update!(d_acc, next_idx, &(&1 + 1))
            }
          end
        end)

      ready =
        for idx <- 0..(n - 1)//1, Map.get(in_deg, idx, 0) == 0 do
          idx
        end

      ordered_indices = kahn_io_schedule(ready, in_deg, succs, [])
      Enum.map(ordered_indices, &elem(stage_tuple, &1))
    end
  end

  defp dag_reachable?(succs, src, target) do
    dag_reachable_bfs([src], target, succs, MapSet.new([src]))
  end

  defp dag_reachable_bfs([], _target, _succs, _visited), do: false

  defp dag_reachable_bfs([cur | rest], target, succs, visited) do
    if cur == target do
      true
    else
      {next_q, next_v} =
        succs
        |> Map.get(cur, [])
        |> Enum.reduce({rest, visited}, fn nxt, {q, v} ->
          if MapSet.member?(v, nxt), do: {q, v}, else: {[nxt | q], MapSet.put(v, nxt)}
        end)

      dag_reachable_bfs(next_q, target, succs, next_v)
    end
  end

  defp kahn_io_schedule([], _in_deg, _succs, acc), do: Enum.reverse(acc)

  defp kahn_io_schedule(ready, in_deg, succs, acc) do
    next = Enum.min(ready)
    rest_ready = List.delete(ready, next)

    {next_ready, next_in_deg} =
      succs
      |> Map.get(next, [])
      |> Enum.reduce({rest_ready, in_deg}, fn succ_idx, {r_acc, d_acc} ->
        new_d = Map.fetch!(d_acc, succ_idx) - 1
        d_acc = Map.put(d_acc, succ_idx, new_d)
        r_acc = if new_d == 0, do: [succ_idx | r_acc], else: r_acc
        {r_acc, d_acc}
      end)

    kahn_io_schedule(next_ready, next_in_deg, succs, [next | acc])
  end

  defp stage_min_io_ref({:io_call, st}), do: st.io_ref

  defp stage_min_io_ref({:cond, st}) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    Enum.reduce(subs, :infinity, fn sub, acc ->
      Enum.reduce(sub.stages, acc, fn s, a -> min_io_ref(a, stage_min_io_ref(s)) end)
    end)
  end

  defp stage_min_io_ref({:while, st}) do
    Enum.reduce(st.cond_sub.stages ++ st.body_sub.stages, :infinity, fn s, a ->
      min_io_ref(a, stage_min_io_ref(s))
    end)
  end

  defp stage_min_io_ref(_stage), do: :infinity

  defp min_io_ref(:infinity, b), do: b
  defp min_io_ref(a, :infinity), do: a
  defp min_io_ref(a, b), do: min(a, b)
end
