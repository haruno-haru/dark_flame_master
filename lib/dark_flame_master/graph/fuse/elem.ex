defmodule DarkFlameMaster.Graph.Fuse.Elem do
  @moduledoc false

  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  import DarkFlameMaster.Graph.Fuse.Match

  @doc false
  def fuse_split_elem_stages(stages, nodes, output_ids, elim) do
    consumers = Stage.count_stage_consumers(stages)

    case find_split_elem_match(stages, nodes, output_ids, consumers) do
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
        fuse_split_elem_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp find_split_elem_match(stages, _nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:fused_elem, elem_st} = stage, elem_idx} ->
        rank = tuple_size(elem_st.shape)

        if single_output_stage?(stage) and rank >= 1 and not SymDim.static_eq?(elem_st.size, 0) do
          last_ax = rank - 1
          dst_last = elem(elem_st.shape, last_ax)

          bcast_src_ids =
            elem_st.nodes
            |> Enum.filter(&(&1.op == :broadcast))
            |> Enum.flat_map(& &1.args)
            |> MapSet.new()

          slice_cands =
            elem_st.inputs
            |> Enum.flat_map(fn in_id ->
              if not MapSet.member?(bcast_src_ids, in_id) and
                   can_drop_node?(in_id, 1, output_ids, consumers) do
                case find_stage_producing_any(indexed, in_id) do
                  {{:slice, sl}, sl_idx} ->
                    with true <- sl.dyn_start_ids == [],
                         true <- Enum.all?(sl.strides, &(&1 == 1)),
                         true <- tuple_size(sl.input_shape) == rank,
                         true <- sl.out_shape == elem_st.shape,
                         src_last = elem(sl.input_shape, last_ax),
                         true <- src_last != dst_last,
                         true <-
                           Enum.all?(0..(last_ax - 1)//1, fn ax ->
                             Enum.at(sl.starts, ax) == {:static, 0} and
                               Enum.at(sl.lengths, ax) == elem(sl.input_shape, ax)
                           end),
                         {:ok, off} <-
                           resolve_slice_start(Enum.at(sl.starts, last_ax), src_last, dst_last) do
                      [%{in_id: in_id, src: sl.input, src_last: src_last, off: off, idx: sl_idx}]
                    else
                      _ -> []
                    end

                  _ ->
                    []
                end
              else
                []
              end
            end)

          case slice_cands
               |> Enum.group_by(& &1.src)
               |> Enum.find(fn {src_id, group} ->
                 length(group) >= 2 and src_id not in elem_st.inputs
               end) do
            {src_id, group} ->
              src_last = hd(group).src_last
              slice_ids = MapSet.new(group, & &1.in_id)
              slice_inputs = Map.new(group, &{&1.in_id, &1.off})
              extra_inputs = Enum.reject(elem_st.inputs, &MapSet.member?(slice_ids, &1))

              fused =
                {:split_elem,
                 %{
                   id: elem_st.id,
                   out_node: elem_st.out_node,
                   out_nodes: [elem_st.out_node],
                   src: src_id,
                   src_last: src_last,
                   dst_last: dst_last,
                   slice_inputs: slice_inputs,
                   extra_inputs: extra_inputs,
                   nodes: elem_st.nodes,
                   shape: elem_st.shape,
                   type: elem_st.type,
                   size: elem_st.size,
                   simd?: elem_st.simd?
                 }}

              %{
                indices: Enum.map(group, & &1.idx),
                replace_idx: elem_idx,
                stage: fused,
                drop_temps: Enum.map(group, & &1.in_id)
              }

            nil ->
              nil
          end
        end

      _ ->
        nil
    end)
  end

  @max_fused_elem_buffers 20
  @max_fused_elem_nodes 250

  @doc false
  def fuse_multi_output_elem_stages(stages, nodes, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)
    {fused_stages, dropped_temps} = fuse_elem_fixpoint(stages, nodes, output_ids, MapSet.new())

    temp_buffers =
      Enum.reject(temp_buffers, fn tb -> MapSet.member?(dropped_temps, tb.node_id) end)

    {fused_stages, temp_buffers}
  end

  defp fuse_elem_fixpoint(stages, nodes, output_ids, dropped) do
    {next_stages, next_dropped} = do_fuse_elem_stages(stages, nodes, output_ids, dropped)

    if length(next_stages) < length(stages) do
      fuse_elem_fixpoint(next_stages, nodes, output_ids, next_dropped)
    else
      {next_stages, next_dropped}
    end
  end

  defp do_fuse_elem_stages([], _nodes, _output_ids, dropped), do: {[], dropped}

  defp do_fuse_elem_stages([{:fused_elem, st1} = head | rest], nodes, output_ids, dropped) do
    if SymDim.static_eq?(st1.size, 0) do
      {tail_stages, dropped} = do_fuse_elem_stages(rest, nodes, output_ids, dropped)
      {[head | tail_stages], dropped}
    else
      st1_outs = Map.get(st1, :out_nodes, [st1.out_node])
      st1_out_set = MapSet.new(st1_outs)

      case find_and_merge_elem_partner(
             st1,
             st1_outs,
             st1_out_set,
             rest,
             nodes,
             output_ids,
             [],
             [],
             st1_out_set
           ) do
        {:merged, before_mids, merged_st, after_mids, tail, new_dropped} ->
          dropped = MapSet.union(dropped, new_dropped)

          {rest_stages, dropped} =
            do_fuse_elem_stages(
              [{:fused_elem, merged_st} | after_mids ++ tail],
              nodes,
              output_ids,
              dropped
            )

          {before_mids ++ rest_stages, dropped}

        :none ->
          {tail_stages, dropped} = do_fuse_elem_stages(rest, nodes, output_ids, dropped)
          {[head | tail_stages], dropped}
      end
    end
  end

  defp do_fuse_elem_stages([head | rest], nodes, output_ids, dropped) do
    {tail_stages, dropped} = do_fuse_elem_stages(rest, nodes, output_ids, dropped)
    {[head | tail_stages], dropped}
  end

  defp find_and_merge_elem_partner(
         _st1,
         _st1_outs,
         _st1_out_set,
         [],
         _nodes,
         _output_ids,
         _before_rev,
         _after_rev,
         _blocked_writes
       ),
       do: :none

  defp find_and_merge_elem_partner(
         st1,
         st1_outs,
         st1_out_set,
         [stage | tail],
         nodes,
         output_ids,
         before_rev,
         after_rev,
         blocked_writes
       ) do
    kind = elem(stage, 0)

    cond do
      kind in [:cond, :while, :custom_kernel, :io_call, :runtime_call] ->
        :none

      kind == :fused_elem ->
        {:fused_elem, st2} = stage
        after_writes = MapSet.difference(blocked_writes, st1_out_set)
        st2_in_set = MapSet.new(st2.inputs)

        if MapSet.disjoint?(st2_in_set, after_writes) and
             elem_stages_mergeable?(st1, st1_out_set, st2) do
          after_mids = Enum.reverse(after_rev)

          case try_build_merged_elem_stage(
                 st1,
                 st1_outs,
                 st2,
                 after_mids ++ tail,
                 nodes,
                 output_ids
               ) do
            {:ok, merged_st, new_dropped} ->
              {:merged, Enum.reverse(before_rev), merged_st, after_mids, tail, new_dropped}

            :too_large ->
              advance_elem_scan(
                st1,
                st1_outs,
                st1_out_set,
                stage,
                tail,
                nodes,
                output_ids,
                before_rev,
                after_rev,
                blocked_writes
              )
          end
        else
          advance_elem_scan(
            st1,
            st1_outs,
            st1_out_set,
            stage,
            tail,
            nodes,
            output_ids,
            before_rev,
            after_rev,
            blocked_writes
          )
        end

      true ->
        advance_elem_scan(
          st1,
          st1_outs,
          st1_out_set,
          stage,
          tail,
          nodes,
          output_ids,
          before_rev,
          after_rev,
          blocked_writes
        )
    end
  end

  defp advance_elem_scan(
         st1,
         st1_outs,
         st1_out_set,
         stage,
         tail,
         nodes,
         output_ids,
         before_rev,
         after_rev,
         blocked_writes
       ) do
    reads = MapSet.new(Stage.stage_input_ids(stage))

    if MapSet.disjoint?(reads, blocked_writes) do
      find_and_merge_elem_partner(
        st1,
        st1_outs,
        st1_out_set,
        tail,
        nodes,
        output_ids,
        [stage | before_rev],
        after_rev,
        blocked_writes
      )
    else
      writes = MapSet.new(Stage.stage_output_ids(stage))

      find_and_merge_elem_partner(
        st1,
        st1_outs,
        st1_out_set,
        tail,
        nodes,
        output_ids,
        before_rev,
        [stage | after_rev],
        MapSet.union(blocked_writes, writes)
      )
    end
  end

  defp elem_stages_mergeable?(st1, st1_out_set, st2) do
    st1.size == st2.size and
      st1.simd? == st2.simd? and
      not SymDim.static_eq?(st2.size, 0) and
      (Enum.any?(st2.inputs, &MapSet.member?(st1_out_set, &1)) or
         not MapSet.disjoint?(MapSet.new(st1.inputs), MapSet.new(st2.inputs))) and
      not Enum.any?(st2.nodes, fn
        %{op: :broadcast, args: [cid]} -> MapSet.member?(st1_out_set, cid)
        _ -> false
      end)
  end

  defp try_build_merged_elem_stage(st1, st1_outs, st2, remaining_stages, nodes, output_ids) do
    merged_nodes =
      (st1.nodes ++ st2.nodes)
      |> Enum.uniq_by(& &1.id)
      |> Enum.sort_by(& &1.id)

    if length(merged_nodes) > @max_fused_elem_nodes do
      :too_large
    else
      scope_ids = MapSet.new(merged_nodes, & &1.id)

      merged_inputs =
        MapSet.new(st1.inputs ++ st2.inputs)
        |> MapSet.difference(scope_ids)
        |> MapSet.to_list()
        |> Enum.sort()

      st2_outs = Map.get(st2, :out_nodes, [st2.out_node])
      all_outs = Enum.uniq(st1_outs ++ st2_outs)

      future_reads =
        Enum.reduce(remaining_stages, MapSet.new(), fn s, acc ->
          Enum.reduce(Stage.stage_input_ids(s), acc, &MapSet.put(&2, &1))
        end)

      live_outs =
        case Enum.filter(all_outs, fn oid ->
               MapSet.member?(output_ids, oid) or MapSet.member?(future_reads, oid)
             end) do
          [] -> [st2.out_node]
          non_empty -> non_empty
        end

      if length(merged_inputs) + length(live_outs) > @max_fused_elem_buffers do
        :too_large
      else
        dead_outs = MapSet.difference(MapSet.new(all_outs), MapSet.new(live_outs))

        widest_type =
          live_outs
          |> Enum.map(&Map.fetch!(nodes, &1).type)
          |> Enum.max_by(&Types.byte_width/1)

        merged_st =
          st1
          |> Map.put(:out_node, List.last(live_outs))
          |> Map.put(:out_nodes, live_outs)
          |> Map.put(:type, widest_type)
          |> Map.put(:nodes, merged_nodes)
          |> Map.put(:inputs, merged_inputs)

        {:ok, merged_st, dead_outs}
      end
    end
  end
end
