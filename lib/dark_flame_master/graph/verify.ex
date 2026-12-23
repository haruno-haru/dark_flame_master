defmodule DarkFlameMaster.Graph.Verify do
  @moduledoc false

  alias DarkFlameMaster.{Graph, SymDim, Types}
  alias DarkFlameMaster.Graph.StageSpec
  alias Nx.Defn.Composite

  @compile_default Application.compile_env(:dark_flame_master, :verify_graph, false)

  @spec enabled?() :: boolean()
  def enabled? do
    case System.get_env("DFM_VERIFY_GRAPH") do
      v when v in ["1", "true"] -> true
      v when v in ["0", "false"] -> false
      _ -> @compile_default
    end
  end

  @spec dag!(map(), atom()) :: :ok
  def dag!(dag, pass) when is_map(dag) and is_atom(pass) do
    nodes = Map.fetch!(dag, :nodes)
    order = Map.fetch!(dag, :order)
    inputs = Map.fetch!(dag, :inputs)
    outputs = Map.fetch!(dag, :outputs)

    init_scope =
      Enum.reduce(inputs, MapSet.new(), fn inp, acc ->
        nid = inp.node_id

        case Map.fetch(nodes, nid) do
          {:ok, node} ->
            if node.id != nid do
              fail!(pass, {:dag_input_id_mismatch, nid, node.id})
            end

            if Map.get(node, :args, []) != [] do
              fail!(pass, {:dag_input_has_args, nid, Map.get(node, :args)})
            end

            MapSet.put(acc, nid)

          :error ->
            fail!(pass, {:dag_missing_input_node, nid})
        end
      end)

    {defined, _done_groups} =
      verify_dag_order!(order, init_scope, nodes, MapSet.new(), %{}, pass)

    for out <- outputs do
      nid = out.node_id

      if not MapSet.member?(defined, nid) do
        fail!(pass, {:dag_undefined_output, nid})
      end

      if not Map.has_key?(nodes, nid) do
        fail!(pass, {:dag_missing_output_node, nid})
      end
    end

    :ok
  end

  @spec stages!([StageSpec.stage()], map(), atom(), keyword()) :: :ok
  def stages!(stages, ctx, pass, opts \\ [])
      when is_list(stages) and is_map(ctx) and is_atom(pass) and is_list(opts) do
    nodes = Map.fetch!(ctx, :nodes)
    inputs = Map.fetch!(ctx, :inputs)
    outputs = Map.fetch!(ctx, :outputs)
    target = Map.fetch!(ctx, :target)
    shallow? = Keyword.get(opts, :shallow_subgraphs?, false)

    scope = MapSet.new(inputs, & &1.node_id)
    output_ids = MapSet.new(outputs, & &1.node_id)

    {defined, alias_map} =
      verify_stage_list!(stages, scope, output_ids, nodes, target, shallow?, %{}, pass)

    verify_alias_acyclic!(alias_map, pass)

    for out <- outputs do
      if not MapSet.member?(defined, out.node_id) do
        fail!(pass, {:undefined_output, out.node_id})
      end
    end

    :ok
  end

  @spec graph!(Graph.t()) :: Graph.t()
  def graph!(%Graph{} = graph) do
    ctx = %{
      nodes: graph.nodes,
      inputs: graph.inputs,
      outputs: graph.outputs,
      target: graph.target
    }

    stages!(graph.stages, ctx, :final)
    verify_unique_stage_ids!(graph.stages, :final)
    verify_inputs!(graph, :final)
    verify_outputs!(graph, :final)
    verify_temp_buffers!(graph, :final)
    graph
  end

  ## Level D: DAG Order & Subgraph Verification (O(V+E))

  defp verify_dag_order!(order, init_scope, nodes, active_groups, done_groups, pass) do
    {defined, _seen_order, done_groups} =
      Enum.reduce(order, {init_scope, MapSet.new(), done_groups}, fn nid,
                                                                     {def_acc, seen_ord, done_acc} ->
        if MapSet.member?(seen_ord, nid) do
          fail!(pass, {:dag_duplicate_order_id, nid})
        end

        node =
          case Map.fetch(nodes, nid) do
            {:ok, n} -> n
            :error -> fail!(pass, {:dag_missing_node, nid})
          end

        if node.id != nid do
          fail!(pass, {:dag_node_id_mismatch, nid, node.id})
        end

        args =
          case Map.fetch(node, :args) do
            {:ok, list} when is_list(list) -> list
            _ -> fail!(pass, {:dag_invalid_node_args, nid, Map.get(node, :args)})
          end

        for aid <- args do
          if not MapSet.member?(def_acc, aid) do
            fail!(pass, {:dag_use_before_def, nid, node.op, aid})
          end
        end

        done_acc =
          verify_dag_node_subgraphs!(node, def_acc, nodes, active_groups, done_acc, pass)

        {MapSet.put(def_acc, nid), MapSet.put(seen_ord, nid), done_acc}
      end)

    {defined, done_groups}
  end

  defp verify_dag_node_subgraphs!(
         %{op: :cond, id: nid, output_ids: oids, clauses: clauses, else_sub: else_sub},
         parent_def,
         nodes,
         active_groups,
         done_groups,
         pass
       )
       when is_list(oids) and oids != [] and is_list(clauses) and is_map(else_sub) do
    if not Enum.member?(oids, nid) do
      fail!(pass, {:dag_node_not_in_output_ids, :cond, nid, oids})
    end

    if not Enum.all?(
         clauses,
         &(is_map(&1) and is_map(Map.get(&1, :pred_sub)) and is_map(Map.get(&1, :branch_sub)))
       ) do
      fail!(pass, {:dag_malformed_cond_node, nid})
    end

    group_key = {:cond, oids}
    node_key = {:node, nid}
    sig = {clauses, else_sub}

    cond do
      MapSet.member?(active_groups, group_key) or MapSet.member?(active_groups, node_key) ->
        fail!(pass, {:dag_cyclic_subgraph, :cond, {nid, oids}})

      Map.has_key?(done_groups, group_key) ->
        if Map.fetch!(done_groups, group_key) != sig do
          fail!(pass, {:dag_inconsistent_sibling_subgraphs, :cond, nid, oids})
        end

        done_groups

      true ->
        active2 = active_groups |> MapSet.put(group_key) |> MapSet.put(node_key)
        subs = Enum.flat_map(clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [else_sub]

        done2 =
          Enum.reduce(subs, done_groups, fn sub, acc ->
            verify_dag_subgraph!(sub, parent_def, nodes, active2, acc, pass)
          end)

        Map.put(done2, group_key, sig)
    end
  end

  defp verify_dag_node_subgraphs!(%{op: :cond} = node, _parent_def, _nodes, _active, _done, pass) do
    fail!(pass, {:dag_malformed_cond_node, Map.get(node, :id)})
  end

  defp verify_dag_node_subgraphs!(
         %{
           op: :while,
           id: nid,
           output_ids: oids,
           init_ids: init_ids,
           state_ids: state_ids,
           cond_sub: cond_sub,
           body_sub: body_sub
         },
         parent_def,
         nodes,
         active_groups,
         done_groups,
         pass
       )
       when is_list(oids) and oids != [] and is_list(init_ids) and is_list(state_ids) and
              is_map(cond_sub) and is_map(body_sub) do
    if not Enum.member?(oids, nid) do
      fail!(pass, {:dag_node_not_in_output_ids, :while, nid, oids})
    end

    group_key = {:while, oids}
    node_key = {:node, nid}
    sig = {init_ids, state_ids, cond_sub, body_sub}

    cond do
      MapSet.member?(active_groups, group_key) or MapSet.member?(active_groups, node_key) ->
        fail!(pass, {:dag_cyclic_subgraph, :while, {nid, oids}})

      Map.has_key?(done_groups, group_key) ->
        if Map.fetch!(done_groups, group_key) != sig do
          fail!(pass, {:dag_inconsistent_sibling_subgraphs, :while, nid, oids})
        end

        done_groups

      true ->
        for iid <- init_ids do
          if not MapSet.member?(parent_def, iid) do
            fail!(pass, {:dag_while_undefined_init, iid})
          end
        end

        for sid <- state_ids do
          if MapSet.member?(parent_def, sid) do
            fail!(pass, {:dag_while_state_collides_with_parent, nid, sid})
          end

          case Map.fetch(nodes, sid) do
            {:ok, %{op: :loop_state}} -> :ok
            _ -> fail!(pass, {:dag_while_invalid_state_node, sid})
          end
        end

        active2 = active_groups |> MapSet.put(group_key) |> MapSet.put(node_key)
        loop_scope = MapSet.union(parent_def, MapSet.new(state_ids))
        done1 = verify_dag_subgraph!(cond_sub, loop_scope, nodes, active2, done_groups, pass)
        done2 = verify_dag_subgraph!(body_sub, loop_scope, nodes, active2, done1, pass)
        Map.put(done2, group_key, sig)
    end
  end

  defp verify_dag_node_subgraphs!(%{op: :while} = node, _parent_def, _nodes, _active, _done, pass) do
    fail!(pass, {:dag_malformed_while_node, Map.get(node, :id)})
  end

  defp verify_dag_node_subgraphs!(_node, _parent_def, _nodes, _active, done_groups, _pass),
    do: done_groups

  defp verify_dag_subgraph!(sub, outer_scope, nodes, active_groups, done_groups, pass) do
    if not (is_map(sub) and is_list(Map.get(sub, :external_ids)) and is_list(Map.get(sub, :order)) and
              is_list(Map.get(sub, :output_ids))) do
      fail!(pass, {:dag_malformed_subgraph, sub})
    end

    for eid <- sub.external_ids do
      if not MapSet.member?(outer_scope, eid) do
        fail!(pass, {:dag_subgraph_undefined_external, eid})
      end
    end

    sub_init = MapSet.new(sub.external_ids)

    {sub_def, done2} =
      verify_dag_order!(sub.order, sub_init, nodes, active_groups, done_groups, pass)

    for oid <- sub.output_ids do
      if not MapSet.member?(sub_def, oid) do
        fail!(pass, {:dag_subgraph_undefined_output, oid})
      end
    end

    done2
  end

  ## Level S: Stage List Verification (O(V+E))

  defp verify_stage_list!(
         stages,
         init_scope,
         output_ids,
         nodes,
         target,
         shallow?,
         alias_acc,
         pass
       ) do
    Enum.reduce(stages, {init_scope, alias_acc}, fn stage, {def_acc, alias_acc} ->
      case StageSpec.check(stage, nodes) do
        :ok -> :ok
        {:error, reason} -> fail!(pass, {:stage_spec, reason})
      end

      {tag, st} = stage

      for rid <- StageSpec.reads(stage) do
        if not MapSet.member?(def_acc, rid) do
          fail!(pass, {:use_before_def, tag, Map.get(st, :id), rid})
        end
      end

      alias_acc =
        case StageSpec.alias(stage) do
          %{out: out_id, src: src_id, elem_offset: elem_off} ->
            verify_view_alias!(out_id, src_id, elem_off, st, output_ids, target, pass)
            put_alias_checked!(alias_acc, out_id, src_id, pass)

          nil ->
            alias_acc
        end

      alias_acc =
        verify_control_flow_stage!(stage, def_acc, nodes, target, alias_acc, shallow?, pass)

      def_acc =
        Enum.reduce(StageSpec.defs(stage), def_acc, fn did, acc ->
          if MapSet.member?(acc, did) do
            fail!(pass, {:duplicate_def, tag, Map.get(st, :id), did})
          end

          MapSet.put(acc, did)
        end)

      {def_acc, alias_acc}
    end)
  end

  defp verify_view_alias!(out_id, _src_id, elem_off, st, output_ids, target, pass) do
    if MapSet.member?(output_ids, out_id) do
      fail!(pass, {:view_alias_targets_output, out_id})
    end

    if target == :gpu do
      aligned? =
        SymDim.static_eq?(elem_off, 0) or
          (is_integer(elem_off) and rem(elem_off * Types.byte_width(st.type), 32) == 0)

      if not aligned? do
        fail!(pass, {:view_alias_gpu_unaligned, out_id, elem_off, st.type})
      end
    end
  end

  defp verify_control_flow_stage!(
         {:cond, st} = stage,
         parent_def,
         nodes,
         target,
         alias_acc,
         shallow?,
         pass
       ) do
    subs = StageSpec.subgraphs(stage)

    all_externals =
      Enum.reduce(subs, MapSet.new(), fn %{role: role, sub: sub}, acc ->
        ext_ids = fetch_external_ids!(sub, :cond, role, pass)
        Enum.reduce(ext_ids, acc, &MapSet.put(&2, &1))
      end)

    actual_inputs = MapSet.new(st.inputs)

    if not MapSet.equal?(actual_inputs, all_externals) do
      fail!(
        pass,
        {:cond_inputs_mismatch, st.inputs, Enum.sort(MapSet.to_list(all_externals))}
      )
    end

    if shallow? do
      for eid <- all_externals do
        if not MapSet.member?(parent_def, eid) do
          fail!(pass, {:subgraph_undefined_external, eid})
        end
      end

      alias_acc
    else
      Enum.reduce(subs, alias_acc, fn %{role: role, sub: sub}, acc ->
        verify_stage_subgraph!(sub, :cond, role, parent_def, nodes, target, acc, pass)
      end)
    end
  end

  defp verify_control_flow_stage!(
         {:while, st} = stage,
         parent_def,
         nodes,
         target,
         alias_acc,
         shallow?,
         pass
       ) do
    for iid <- st.init_ids do
      if not MapSet.member?(parent_def, iid) do
        fail!(pass, {:while_undefined_init, iid})
      end
    end

    for sid <- st.state_ids do
      if MapSet.member?(parent_def, sid) do
        fail!(pass, {:while_state_collides_with_parent, Map.get(st, :id), sid})
      end

      case Map.fetch(nodes, sid) do
        {:ok, %{op: :loop_state}} -> :ok
        _ -> fail!(pass, {:while_invalid_state_node, Map.get(st, :id), sid})
      end
    end

    state_set = MapSet.new(st.state_ids)
    loop_scope = MapSet.union(parent_def, state_set)
    subs = StageSpec.subgraphs(stage)

    cond_ext = fetch_external_ids!(st.cond_sub, :while, :cond, pass)
    body_ext = fetch_external_ids!(st.body_sub, :while, :body, pass)

    expected_inputs =
      Enum.reduce(cond_ext ++ body_ext, MapSet.new(st.init_ids), fn eid, acc ->
        if MapSet.member?(state_set, eid), do: acc, else: MapSet.put(acc, eid)
      end)

    actual_inputs = MapSet.new(st.inputs)

    if not MapSet.equal?(actual_inputs, expected_inputs) do
      fail!(
        pass,
        {:while_inputs_mismatch, Enum.sort(MapSet.to_list(actual_inputs)),
         Enum.sort(MapSet.to_list(expected_inputs))}
      )
    end

    if shallow? do
      for eid <- cond_ext ++ body_ext do
        if not MapSet.member?(loop_scope, eid) do
          fail!(pass, {:subgraph_undefined_external, eid})
        end
      end

      alias_acc
    else
      Enum.reduce(subs, alias_acc, fn %{role: role, sub: sub}, acc ->
        verify_stage_subgraph!(sub, :while, role, loop_scope, nodes, target, acc, pass)
      end)
    end
  end

  defp verify_control_flow_stage!(
         _stage,
         _parent_def,
         _nodes,
         _target,
         alias_acc,
         _shallow?,
         _pass
       ) do
    alias_acc
  end

  defp fetch_external_ids!(sub, tag, role, pass) do
    case Map.fetch(sub, :external_ids) do
      {:ok, ext_ids} when is_list(ext_ids) -> ext_ids
      _ -> fail!(pass, {:subgraph_missing_external_ids, tag, role})
    end
  end

  defp verify_stage_subgraph!(sub, tag, role, outer_scope, nodes, target, alias_acc, pass) do
    ext_ids = fetch_external_ids!(sub, tag, role, pass)

    for eid <- ext_ids do
      if not MapSet.member?(outer_scope, eid) do
        fail!(pass, {:subgraph_undefined_external, eid})
      end
    end

    sub_scope = MapSet.new(ext_ids)
    sub_out_set = MapSet.new(sub.output_ids)

    {sub_def, alias_acc} =
      verify_stage_list!(
        sub.stages,
        sub_scope,
        sub_out_set,
        nodes,
        target,
        false,
        alias_acc,
        pass
      )

    for oid <- sub.output_ids do
      if not MapSet.member?(sub_def, oid) do
        fail!(pass, {:subgraph_undefined_output, oid})
      end
    end

    alias_acc
  end

  defp put_alias_checked!(alias_acc, out_id, src_id, pass) do
    case Map.fetch(alias_acc, out_id) do
      :error -> Map.put(alias_acc, out_id, src_id)
      {:ok, ^src_id} -> alias_acc
      {:ok, prev} -> fail!(pass, {:conflicting_alias, out_id, prev, src_id})
    end
  end

  ## O(V) Memoized Alias Acyclicity Check

  defp verify_alias_acyclic!(alias_map, _pass) when map_size(alias_map) == 0, do: :ok

  defp verify_alias_acyclic!(alias_map, pass) do
    Enum.reduce(Map.keys(alias_map), %{}, fn start, state ->
      check_alias_node!(start, alias_map, state, pass)
    end)

    :ok
  end

  defp check_alias_node!(nid, alias_map, state, pass) do
    case Map.get(state, nid) do
      :done ->
        state

      :visiting ->
        fail!(pass, {:view_alias_cycle, nid})

      nil ->
        case Map.fetch(alias_map, nid) do
          :error ->
            Map.put(state, nid, :done)

          {:ok, next} ->
            state = Map.put(state, nid, :visiting)
            state = check_alias_node!(next, alias_map, state, pass)
            Map.put(state, nid, :done)
        end
    end
  end

  ## Level G: Final Graph Checks (O(V+E))

  defp verify_unique_stage_ids!(stages, pass) do
    walk_stage_ids!(stages, MapSet.new(), pass)
    :ok
  end

  defp walk_stage_ids!(stages, seen, pass) do
    Enum.reduce(stages, seen, fn {tag, st} = stage, acc ->
      sid = Map.get(st, :id)

      if not (is_integer(sid) and sid >= 0) do
        fail!(pass, {:invalid_stage_id, tag, sid})
      end

      if MapSet.member?(acc, sid) do
        fail!(pass, {:duplicate_stage_id, sid, tag})
      end

      acc = MapSet.put(acc, sid)

      Enum.reduce(StageSpec.subgraphs(stage), acc, fn %{sub: sub}, inner ->
        walk_stage_ids!(sub.stages, inner, pass)
      end)
    end)
  end

  defp verify_inputs!(%Graph{inputs: inputs, nodes: nodes}, pass) do
    n = length(inputs)

    Enum.reduce(inputs, {MapSet.new(), MapSet.new()}, fn inp, {seen_slots, seen_ids} ->
      verify_buffer_descriptor!(inp, nodes, :input, pass)

      slot = Map.get(inp, :slot)

      if not (is_integer(slot) and slot >= 0 and slot < n) do
        fail!(pass, {:invalid_input_slot, inp.node_id, slot, n})
      end

      if MapSet.member?(seen_slots, slot) do
        fail!(pass, {:duplicate_input_slot, slot})
      end

      if MapSet.member?(seen_ids, inp.node_id) do
        fail!(pass, {:duplicate_input_node_id, inp.node_id})
      end

      if Map.get(inp, :kind) == :embedded do
        bin = Map.get(inp, :binary)
        expected_bytes = Map.get(inp, :bytes)

        cond do
          not is_binary(bin) ->
            fail!(pass, {:invalid_embedded_input_binary, inp.node_id})

          is_integer(expected_bytes) and byte_size(bin) != expected_bytes ->
            fail!(
              pass,
              {:embedded_input_bytes_mismatch, inp.node_id, byte_size(bin), expected_bytes}
            )

          true ->
            :ok
        end
      end

      {MapSet.put(seen_slots, slot), MapSet.put(seen_ids, inp.node_id)}
    end)

    :ok
  end

  defp verify_outputs!(%Graph{outputs: outputs, output_template: template, nodes: nodes}, pass) do
    template_leaves = extract_template_leaves(template)
    n = length(outputs)

    if length(template_leaves) != n do
      fail!(pass, {:output_template_count_mismatch, length(template_leaves), n})
    end

    Enum.reduce(outputs, MapSet.new(), fn out, seen_slots ->
      verify_output_descriptor!(out, nodes, pass)

      slot = Map.get(out, :slot)

      if not (is_integer(slot) and slot >= 0 and slot < n) do
        fail!(pass, {:invalid_output_slot, out.node_id, slot, n})
      end

      if MapSet.member?(seen_slots, slot) do
        fail!(pass, {:duplicate_output_slot, slot})
      end

      MapSet.put(seen_slots, slot)
    end)

    outputs_by_slot = Enum.sort_by(outputs, & &1.slot)

    for {leaf, out} <- Enum.zip(template_leaves, outputs_by_slot) do
      verify_output_template_leaf!(leaf, out, pass)
    end

    :ok
  end

  defp verify_output_descriptor!(out, nodes, pass) do
    node = Map.fetch!(nodes, out.node_id)
    expected_size = Types.shape_size(node.shape)

    cond do
      out.type != node.type ->
        fail!(pass, {:output_type_mismatch, out.node_id, out.type, node.type})

      out.shape != node.shape ->
        fail!(pass, {:output_shape_mismatch, out.node_id, out.shape, node.shape})

      not Map.has_key?(out, :size) or not size_compatible?(out.size, expected_size) ->
        fail!(pass, {:output_size_mismatch, out.node_id, Map.get(out, :size), expected_size})

      byte_aligned_type?(node.type) and
          (not Map.has_key?(out, :bytes) or is_nil(out.bytes) or
             not bytes_compatible?(out.bytes, node.shape, node.type)) ->
        fail!(
          pass,
          {:output_bytes_mismatch, out.node_id, Map.get(out, :bytes),
           Types.byte_size(node.shape, node.type)}
        )

      true ->
        :ok
    end
  end

  defp verify_output_template_leaf!(leaf, out, pass) do
    if not (is_map(leaf) and Map.has_key?(leaf, :type) and Map.has_key?(leaf, :shape)) do
      fail!(pass, {:invalid_output_template_leaf, out.slot, out.node_id, leaf})
    end

    if leaf.type != out.type do
      fail!(pass, {:output_template_type_mismatch, out.slot, out.node_id, leaf.type, out.type})
    end

    static_out? =
      is_tuple(out.shape) and Enum.all?(Tuple.to_list(out.shape), &is_integer/1)

    shape_ok? =
      is_tuple(leaf.shape) and is_tuple(out.shape) and
        tuple_size(leaf.shape) == tuple_size(out.shape) and
        (not static_out? or leaf.shape == out.shape)

    if not shape_ok? do
      fail!(
        pass,
        {:output_template_shape_mismatch, out.slot, out.node_id, leaf.shape, out.shape}
      )
    end
  end

  defp verify_temp_buffers!(
         %Graph{
           inputs: inputs,
           outputs: outputs,
           stages: stages,
           temp_buffers: temps,
           nodes: nodes
         },
         pass
       ) do
    temp_ids = Enum.map(temps, & &1.node_id)
    temp_set = MapSet.new(temp_ids)

    if length(temp_ids) != MapSet.size(temp_set) do
      dups = temp_ids -- Enum.uniq(temp_ids)
      fail!(pass, {:duplicate_temp_buffers, dups})
    end

    for t <- temps do
      verify_buffer_descriptor!(t, nodes, :temp_buffer, pass)
    end

    input_set = MapSet.new(inputs, & &1.node_id)
    output_set = MapSet.new(outputs, & &1.node_id)

    written_set =
      stages
      |> Enum.flat_map(&StageSpec.writes/1)
      |> MapSet.new()

    expected_temps = MapSet.difference(written_set, MapSet.union(input_set, output_set))

    extra = MapSet.difference(temp_set, expected_temps)
    missing = MapSet.difference(expected_temps, temp_set)

    if MapSet.size(extra) > 0 do
      fail!(pass, {:unexpected_temp_buffers, Enum.sort(MapSet.to_list(extra))})
    end

    if MapSet.size(missing) > 0 do
      fail!(pass, {:missing_temp_buffers, Enum.sort(MapSet.to_list(missing))})
    end

    verify_nested_buffers!(stages, nodes, pass)
  end

  defp verify_nested_buffers!(stages, nodes, pass) do
    Enum.each(stages, fn
      {:cond, _st} = stage ->
        for %{sub: sub} <- StageSpec.subgraphs(stage) do
          verify_subgraph_buffers!(sub, MapSet.new(), nodes, pass)
        end

      {:while, st} ->
        state_bufs =
          case Map.get(st, :state_buffers) do
            list when is_list(list) -> list
            _ -> fail!(pass, {:missing_while_state_buffers, Map.get(st, :id)})
          end

        state_buf_ids = Enum.map(state_bufs, & &1.node_id)
        state_buf_set = MapSet.new(state_buf_ids)

        if length(state_buf_ids) != MapSet.size(state_buf_set) do
          fail!(pass, {:duplicate_while_state_buffers, state_buf_ids -- Enum.uniq(state_buf_ids)})
        end

        expected_state_set = MapSet.new(st.state_ids)

        if not MapSet.equal?(state_buf_set, expected_state_set) do
          fail!(
            pass,
            {:while_state_buffers_mismatch, Enum.sort(MapSet.to_list(state_buf_set)),
             Enum.sort(MapSet.to_list(expected_state_set))}
          )
        end

        for sb <- state_bufs do
          verify_buffer_descriptor!(sb, nodes, :state_buffer, pass)
        end

        verify_subgraph_buffers!(st.cond_sub, expected_state_set, nodes, pass)
        verify_subgraph_buffers!(st.body_sub, expected_state_set, nodes, pass)

      _ ->
        :ok
    end)
  end

  defp verify_subgraph_buffers!(sub, state_ids, nodes, pass) do
    local_bufs = sub.local_buffers
    local_ids = Enum.map(local_bufs, & &1.node_id)
    local_set = MapSet.new(local_ids)

    if length(local_ids) != MapSet.size(local_set) do
      fail!(pass, {:duplicate_local_buffers, local_ids -- Enum.uniq(local_ids)})
    end

    for lb <- local_bufs do
      verify_buffer_descriptor!(lb, nodes, :local_buffer, pass)
    end

    sub_writes =
      sub.stages
      |> Enum.flat_map(&StageSpec.writes/1)
      |> MapSet.new()

    ext_set = MapSet.new(Map.get(sub, :external_ids, [])) |> MapSet.union(state_ids)
    shadowed = MapSet.intersection(local_set, ext_set)

    if MapSet.size(shadowed) > 0 do
      fail!(pass, {:local_buffer_shadows_external, Enum.sort(MapSet.to_list(shadowed))})
    end

    required_locals = MapSet.difference(sub_writes, ext_set)
    missing = MapSet.difference(required_locals, local_set)

    if MapSet.size(missing) > 0 do
      fail!(pass, {:missing_local_buffers, Enum.sort(MapSet.to_list(missing))})
    end

    extra = MapSet.difference(local_set, required_locals)

    if MapSet.size(extra) > 0 do
      fail!(pass, {:unexpected_local_buffers, Enum.sort(MapSet.to_list(extra))})
    end

    verify_nested_buffers!(sub.stages, nodes, pass)
  end

  defp verify_buffer_descriptor!(buf, nodes, role, pass) do
    if not (is_map(buf) and Map.has_key?(buf, :node_id)) do
      fail!(pass, {:invalid_buffer_descriptor, role, buf})
    end

    node =
      case Map.fetch(nodes, buf.node_id) do
        {:ok, n} -> n
        :error -> fail!(pass, {:missing_buffer_node, role, buf.node_id})
      end

    expected_size = Types.shape_size(node.shape)

    cond do
      Map.get(buf, :type) != node.type ->
        fail!(pass, {:buffer_type_mismatch, role, buf.node_id, Map.get(buf, :type), node.type})

      Map.get(buf, :shape) != node.shape ->
        fail!(pass, {:buffer_shape_mismatch, role, buf.node_id, Map.get(buf, :shape), node.shape})

      not Map.has_key?(buf, :size) or not size_compatible?(buf.size, expected_size) ->
        fail!(
          pass,
          {:buffer_size_mismatch, role, buf.node_id, Map.get(buf, :size), expected_size}
        )

      byte_aligned_type?(node.type) and
          (not Map.has_key?(buf, :bytes) or is_nil(buf.bytes) or
             not bytes_compatible?(buf.bytes, node.shape, node.type)) ->
        fail!(
          pass,
          {:buffer_bytes_mismatch, role, buf.node_id, Map.get(buf, :bytes),
           Types.byte_size(node.shape, node.type)}
        )

      true ->
        :ok
    end
  end

  defp byte_aligned_type?({_kind, bits})
       when is_integer(bits) and bits >= 8 and rem(bits, 8) == 0,
       do: true

  defp byte_aligned_type?(_), do: false

  defp bytes_compatible?(actual_bytes, shape, {_kind, bits} = type)
       when is_integer(bits) and bits >= 8 and rem(bits, 8) == 0 do
    size_compatible?(actual_bytes, Types.byte_size(shape, type))
  end

  defp bytes_compatible?(_actual_bytes, _shape, _type), do: true

  defp extract_template_leaves(template) do
    template
    |> Composite.reduce([], fn leaf, acc -> [leaf | acc] end)
    |> Enum.reverse()
  end

  defp valid_dim?(n) when is_integer(n), do: true
  defp valid_dim?(%SymDim{}), do: true
  defp valid_dim?(%SymDim.Div{}), do: true
  defp valid_dim?(%SymDim.Max1{}), do: true
  defp valid_dim?(%SymDim.Align{}), do: true
  defp valid_dim?(%SymDim.Sum{}), do: true
  defp valid_dim?(%SymDim.Prod{}), do: true
  defp valid_dim?(_), do: false

  defp size_compatible?(nil, _b), do: false
  defp size_compatible?(_a, nil), do: false
  defp size_compatible?(a, b) when a == b, do: valid_dim?(a)
  defp size_compatible?(a, b) when is_integer(a) and is_integer(b), do: false

  defp size_compatible?(a, b) do
    if valid_dim?(a) and valid_dim?(b) do
      case SymDim.sub(a, b) do
        0 -> true
        n when is_integer(n) -> false
        _ -> true
      end
    else
      false
    end
  end

  @spec fail!(atom(), term()) :: no_return()
  defp fail!(pass, reason) do
    raise ArgumentError, "Graph.Verify failed at #{inspect(pass)}: #{inspect(reason)}"
  end
end
