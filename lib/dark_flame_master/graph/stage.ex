defmodule DarkFlameMaster.Graph.Stage do
  @moduledoc false

  alias DarkFlameMaster.Codegen.Ops
  alias DarkFlameMaster.Graph.StageSpec
  alias DarkFlameMaster.{SymDim, Types}

  @doc false
  def flatten_stages(stages) do
    Enum.flat_map(stages, fn stage ->
      nested =
        Enum.flat_map(StageSpec.subgraphs(stage), fn %{sub: sub} ->
          flatten_stages(sub.stages)
        end)

      [stage | nested]
    end)
  end

  @doc false
  def renumber_all_stages(stages, next_id) do
    Enum.map_reduce(stages, next_id, fn
      {:cond, st}, id ->
        my_id = id

        {clauses, id} =
          Enum.map_reduce(st.clauses, id + 1, fn c, acc_id ->
            {p_stages, acc_id} = renumber_all_stages(c.pred_sub.stages, acc_id)
            {b_stages, acc_id} = renumber_all_stages(c.branch_sub.stages, acc_id)

            {%{
               c
               | pred_sub: %{c.pred_sub | stages: p_stages},
                 branch_sub: %{c.branch_sub | stages: b_stages}
             }, acc_id}
          end)

        {e_stages, id} = renumber_all_stages(st.else_sub.stages, id)

        {{:cond,
          %{st | id: my_id, clauses: clauses, else_sub: %{st.else_sub | stages: e_stages}}}, id}

      {:while, st}, id ->
        my_id = id
        {c_stages, id} = renumber_all_stages(st.cond_sub.stages, id + 1)
        {b_stages, id} = renumber_all_stages(st.body_sub.stages, id)

        {{:while,
          %{
            st
            | id: my_id,
              cond_sub: %{st.cond_sub | stages: c_stages},
              body_sub: %{st.body_sub | stages: b_stages}
          }}, id}

      {kind, st}, id ->
        {{kind, Map.put(st, :id, id)}, id + 1}
    end)
  end

  @doc false
  def simd_compatible?(_scope_nodes, _nodes, 0), do: false

  def simd_compatible?(scope_nodes, nodes, stage_size) do
    Enum.all?(scope_nodes, fn node ->
      not Types.complex_type?(node.type) and
        Enum.all?(node.args, fn aid ->
          not Types.complex_type?(Map.fetch!(nodes, aid).type)
        end) and
        case node.op do
          op when op in [:iota, :eye] ->
            false

          :broadcast ->
            [cid] = node.args
            child = Map.fetch!(nodes, cid)

            child.op in [:constant, :sym_constant] or
              SymDim.static_eq?(Types.shape_size(child.shape), 1) or
              (Ops.contiguous_identity_broadcast?(child.shape, node.shape, node.axes) and
                 Types.shape_size(node.shape) == stage_size)

          op when op in [:constant, :sym_constant] ->
            true

          _ ->
            true
        end
    end)
  end

  @doc false
  def count_stage_consumers(stages) do
    Enum.reduce(stages, %{}, fn stage, acc ->
      stage
      |> stage_input_ids()
      |> Enum.uniq()
      |> Enum.reduce(acc, fn nid, m -> Map.update(m, nid, 1, &(&1 + 1)) end)
    end)
  end

  @doc false
  def stage_input_ids(stage), do: StageSpec.reads(stage)

  @doc false
  def stage_output_ids(stage), do: StageSpec.defs(stage)

  @doc false
  def has_host_callbacks?(stages) when is_list(stages) do
    Enum.any?(stages, &stage_has_host_callbacks?/1)
  end

  @doc false
  def stage_has_host_callbacks?({tag, _} = stage) do
    tag in StageSpec.host_only_tags() or
      Enum.any?(StageSpec.subgraphs(stage), fn %{sub: sub} ->
        Map.get(sub, :domain_guards, []) != [] or has_host_callbacks?(sub.stages)
      end)
  end
end
