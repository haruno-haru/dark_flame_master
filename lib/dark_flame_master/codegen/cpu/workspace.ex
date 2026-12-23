defmodule DarkFlameMaster.Codegen.CPU.Workspace do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, Graph, Types}
  alias DarkFlameMaster.Codegen.Ops
  alias DarkFlameMaster.Graph.StageSpec

  @doc false
  @spec workspace_layout(Graph.t(), String.t()) :: map()
  def workspace_layout(%Graph{} = graph, chk_prefix \\ "_dfm_ws_chk_") do
    alias_map = BufferPlan.collect_alias_map(graph.stages)

    plan_cpu_scope(
      graph.stages,
      graph.temp_buffers,
      Enum.map(graph.outputs, & &1.node_id),
      graph.nodes,
      alias_map,
      "",
      chk_prefix
    )
  end

  defp plan_cpu_scope(stages, buffers, output_ids, all_nodes, alias_map, tag, chk_prefix) do
    {spec_stages, cond_sub_plans} =
      extract_lazy_symbolic_conds(stages, all_nodes, alias_map, chk_prefix)

    extra_while_fn = fn st, _idx ->
      st
      |> BufferPlan.while_war_conflicts(alias_map)
      |> Enum.map(fn src_id ->
        node = Map.fetch!(all_nodes, src_id)
        raw_bytes = BufferPlan.factored_raw_bytes(node.shape, node.type)
        bytes = BufferPlan.size_align(raw_bytes, 64)
        {{:wswap, st.id, src_id}, 0, 0, bytes}
      end)
    end

    spec =
      BufferPlan.build_region_spec(
        spec_stages,
        buffers,
        output_ids,
        64,
        alias_map: alias_map,
        extra_while_state_fn: extra_while_fn
      )

    {offsets, total_bytes} = BufferPlan.plan_hierarchical(spec, 64)

    temp_offsets =
      for {{:temp, nid}, off} <- offsets, into: %{} do
        {nid, off}
      end

    wswap_offsets =
      for {{:wswap, sid, src_id}, off} <- offsets, into: %{} do
        {{sid, src_id}, off}
      end

    off_prefix = if tag == "", do: "_dfm_ws_off_", else: "_dfm_ws_off_#{tag}_"
    buf_var = if tag == "", do: "_dfm_ws_buf", else: "_dfm_ws_buf_#{tag}"
    bytes_var = if tag == "", do: "_dfm_ws_bytes", else: "_dfm_ws_bytes_#{tag}"

    hoisted_offsets =
      (Map.values(temp_offsets) ++ Map.values(wswap_offsets))
      |> Enum.reject(&is_integer/1)
      |> Enum.uniq()
      |> Enum.sort_by(&BufferPlan.to_mojo_checked_i64(&1, chk_prefix))
      |> Enum.with_index()
      |> Enum.map(fn {expr, idx} -> {expr, "#{off_prefix}#{idx}"} end)

    offset_vars = Map.new(hoisted_offsets)

    %{
      temp_offsets: temp_offsets,
      wswap_offsets: wswap_offsets,
      hoisted_offsets: hoisted_offsets,
      offset_vars: offset_vars,
      alias_map: alias_map,
      total_bytes: total_bytes,
      cond_sub_plans: cond_sub_plans,
      buf_var: buf_var,
      bytes_var: bytes_var,
      chk_prefix: chk_prefix
    }
  end

  defp extract_lazy_symbolic_conds(stages, all_nodes, alias_map, chk_prefix) do
    {rev_stages, sub_plans} =
      Enum.reduce(stages, {[], %{}}, fn stage, {st_acc, plan_acc} ->
        case stage do
          {:cond, st} ->
            clause_plans =
              st.clauses
              |> Enum.with_index()
              |> Enum.map(fn {c, ci} ->
                p_plan =
                  plan_cpu_scope(
                    c.pred_sub.stages,
                    c.pred_sub.local_buffers,
                    c.pred_sub.output_ids,
                    all_nodes,
                    alias_map,
                    "c#{st.id}_p#{ci}",
                    chk_prefix
                  )

                b_plan =
                  plan_cpu_scope(
                    c.branch_sub.stages,
                    c.branch_sub.local_buffers,
                    c.branch_sub.output_ids,
                    all_nodes,
                    alias_map,
                    "c#{st.id}_b#{ci}",
                    chk_prefix
                  )

                {ci, p_plan, b_plan}
              end)

            else_plan =
              plan_cpu_scope(
                st.else_sub.stages,
                st.else_sub.local_buffers,
                st.else_sub.output_ids,
                all_nodes,
                alias_map,
                "c#{st.id}_e",
                chk_prefix
              )

            all_branch_plans =
              Enum.flat_map(clause_plans, fn {_ci, p, b} -> [p, b] end) ++ [else_plan]

            lazy? =
              Enum.any?(all_branch_plans, fn p ->
                not is_integer(p.total_bytes) or map_size(p.cond_sub_plans) > 0
              end)

            if lazy? do
              orig_reads = stage |> StageSpec.deep_reads() |> Enum.uniq()
              empty_sub = %{stages: [], local_buffers: [], output_ids: []}

              stub =
                {:cond,
                 st
                 |> Map.put(:clauses, [])
                 |> Map.put(:else_sub, empty_sub)
                 |> Map.put(:lazy_reads, orig_reads)}

              new_plans =
                clause_plans
                |> Enum.reduce(plan_acc, fn {ci, p, b}, acc ->
                  acc
                  |> Map.put({:pred, st.id, ci}, p)
                  |> Map.put({:branch, st.id, ci}, b)
                end)
                |> Map.put({:else, st.id}, else_plan)

              {[stub | st_acc], new_plans}
            else
              {[stage | st_acc], plan_acc}
            end

          {:while, wst} ->
            {cond_stages, cond_plans} =
              extract_lazy_symbolic_conds(wst.cond_sub.stages, all_nodes, alias_map, chk_prefix)

            {body_stages, body_plans} =
              extract_lazy_symbolic_conds(wst.body_sub.stages, all_nodes, alias_map, chk_prefix)

            if map_size(cond_plans) == 0 and map_size(body_plans) == 0 do
              {[stage | st_acc], plan_acc}
            else
              updated =
                {:while,
                 %{
                   wst
                   | cond_sub: %{wst.cond_sub | stages: cond_stages},
                     body_sub: %{wst.body_sub | stages: body_stages}
                 }}

              new_plans = plan_acc |> Map.merge(cond_plans) |> Map.merge(body_plans)
              {[updated | st_acc], new_plans}
            end

          other ->
            {[other | st_acc], plan_acc}
        end
      end)

    {Enum.reverse(rev_stages), sub_plans}
  end

  @doc false
  def emit_cpu_workspace_alloc(_ws_plan, _top_buffers, false, _poison_ws?), do: ""

  def emit_cpu_workspace_alloc(ws_plan, top_buffers, true, poison_ws?) do
    total = ws_plan.total_bytes
    buf_var = ws_plan.buf_var
    bytes_var = ws_plan.bytes_var
    chk_prefix = ws_plan.chk_prefix

    alloc_header =
      if is_integer(total) do
        sz_lit = BufferPlan.to_mojo_checked_i64(total, chk_prefix)

        poison_line =
          if poison_ws? do
            psz = max(total, 1)

            [
              "    _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](#{buf_var}.ptr(), c_int(255), #{psz})"
            ]
          else
            []
          end

        [
          "    var #{buf_var} = _DfmCpuBuf[UInt8](#{sz_lit}, False)",
          "    if #{buf_var}.addr == 0:",
          "        return -1"
        ] ++ poison_line
      else
        sz_expr = BufferPlan.to_mojo_checked_i64(total, chk_prefix)
        hoisted_exprs = Enum.map(ws_plan.hoisted_offsets, &elem(&1, 0))

        ws_dim_idxs =
          [sz_expr | Enum.map(hoisted_exprs, &BufferPlan.to_mojo_checked_i64(&1, chk_prefix))]
          |> Enum.flat_map(&Ops.used_dim_indices/1)
          |> Enum.uniq()
          |> Enum.sort()

        dim_guard_lines =
          if ws_dim_idxs == [] do
            []
          else
            cond_expr = Enum.map_join(ws_dim_idxs, " or ", &"_dim_#{&1} < 0")
            ["    if #{cond_expr}:", "        return -1"]
          end

        hoisted_lines =
          Enum.flat_map(ws_plan.hoisted_offsets, fn {expr, var_name} ->
            off_expr = BufferPlan.to_mojo_checked_i64(expr, chk_prefix)

            [
              "    var #{var_name} = #{off_expr}",
              "    if #{var_name} < 0 or #{var_name} > #{bytes_var}:",
              "        return -1"
            ]
          end)

        poison_line =
          if poison_ws? do
            [
              "    _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](#{buf_var}.ptr(), c_int(255), #{bytes_var} if #{bytes_var} > 0 else 1)"
            ]
          else
            []
          end

        dim_guard_lines ++
          [
            "    var #{bytes_var} = #{sz_expr}",
            "    if #{bytes_var} < 0:",
            "        return -1",
            "    var #{buf_var} = _DfmCpuBuf[UInt8](#{bytes_var}, False)",
            "    if #{buf_var}.addr == 0:",
            "        return -1"
          ] ++ poison_line ++ hoisted_lines
      end

    slices = emit_cpu_workspace_slices(top_buffers, ws_plan)

    (alloc_header ++ if(slices == "", do: [], else: [slices]))
    |> Enum.join("\n")
  end

  @doc false
  def emit_cpu_workspace_slices([], _ws_plan), do: ""

  def emit_cpu_workspace_slices(buffers, ws_plan) do
    Enum.map_join(buffers, "\n", fn tmp ->
      sc = Types.mojo_scalar(tmp.type)
      off = Map.fetch!(ws_plan.temp_offsets, tmp.node_id)
      emit_cpu_ws_ptr_binding("b_#{tmp.node_id}", sc, off, ws_plan)
    end)
  end

  @doc false
  def emit_cpu_ws_ptr_binding(var_name, sc, 0, ws_plan) do
    "    var #{var_name} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=#{ws_plan.buf_var}.addr)"
  end

  def emit_cpu_ws_ptr_binding(var_name, sc, off, ws_plan) when is_integer(off) do
    "    var #{var_name} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=#{ws_plan.buf_var}.addr + #{off})"
  end

  def emit_cpu_ws_ptr_binding(var_name, sc, off, ws_plan) do
    off_var = Map.fetch!(ws_plan.offset_vars, off)

    "    var #{var_name} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=#{ws_plan.buf_var}.addr + #{off_var})"
  end
end
