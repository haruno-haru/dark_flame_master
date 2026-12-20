defmodule DarkFlameMaster.Donation do
  @moduledoc false

  alias DarkFlameMaster.{Graph, SymDim, Types}

  @doc """
  Computes an output-indexed buffer donation plan for `graph`.

  Returns a list of integers with one entry per graph output:
    * `slot >= 0` - output `j` may reuse the device buffer of input `slot`
    * `-1` - output `j` must allocate a fresh output buffer

  Every returned donation is guaranteed to be:
    1. Explicitly marked `donatable?: true` on a `:param` input (never `:embedded`).
    2. Byte-exact and positive (`in.bytes == out.bytes` and `out.bytes > 0`).
    3. Injective (no input slot is donated to more than one output).
    4. Free of write-after-read and aliasing hazards across all stages (including
       transitive `:view_alias` chains and nested `:cond` / `:while` subgraphs).

  Cross-output assignment runs in global priority order (pass-through first, then direct
  in-place `put_slice`/`indexed_scatter` targets, then general dead buffers), breaking ties
  by smallest candidate count first so constrained outputs are never starved.
  """
  @spec plan(Graph.t()) :: [integer()]
  def plan(%Graph{inputs: inputs, outputs: outputs, stages: stages, nodes: nodes}) do
    inputs_by_bytes =
      Enum.reduce(inputs, %{}, fn inp, acc ->
        if inp.kind == :param and Map.get(inp, :donatable?, false) and positive_bytes?(inp.bytes) do
          Map.update(acc, inp.bytes, [inp], &[inp | &1])
        else
          acc
        end
      end)

    if map_size(inputs_by_bytes) == 0 do
      List.duplicate(-1, length(outputs))
    else
      inputs_by_bytes = Map.new(inputs_by_bytes, fn {b, list} -> {b, Enum.reverse(list)} end)
      alias_map = collect_alias_map(stages, %{})
      alias_fuel = Map.keys(alias_map)
      root_of = fn id -> resolve_alias_root_fuel(id, alias_map, alias_fuel) end

      {producer_map, last_read_map} =
        stages
        |> Enum.with_index()
        |> Enum.reduce({%{}, %{}}, fn {stage, idx}, {p_acc, r_acc} ->
          p_acc =
            Enum.reduce(stage_writes(stage), p_acc, fn nid, acc ->
              Map.put(acc, nid, {idx, stage})
            end)

          r_acc =
            Enum.reduce(stage_all_reads(stage), r_acc, fn nid, acc ->
              root = root_of.(nid)
              Map.update(acc, root, idx, &max(&1, idx))
            end)

          {p_acc, r_acc}
        end)

      output_node_counts =
        Enum.reduce(outputs, %{}, fn out, acc ->
          Map.update(acc, out.node_id, 1, &(&1 + 1))
        end)

      output_root_counts =
        Enum.reduce(outputs, %{}, fn out, acc ->
          root = root_of.(out.node_id)
          Map.update(acc, root, 1, &(&1 + 1))
        end)

      prioritized_outputs =
        outputs
        |> Enum.with_index()
        |> Enum.map(fn {out, out_idx} ->
          pairs =
            if Map.get(output_node_counts, out.node_id, 0) != 1 do
              []
            else
              prod = Map.get(producer_map, out.node_id)
              matching_inputs = Map.get(inputs_by_bytes, out.bytes, [])

              matching_inputs
              |> Enum.flat_map(fn inp ->
                case candidate_priority(
                       inp,
                       out,
                       prod,
                       last_read_map,
                       output_root_counts,
                       root_of,
                       nodes
                     ) do
                  {:ok, prio} -> [{prio, inp.slot}]
                  :reject -> []
                end
              end)
              |> Enum.sort()
            end

          case pairs do
            [] ->
              {{3, 0, out_idx}, out_idx, []}

            [{best_prio, _} | _] ->
              slots = Enum.map(pairs, &elem(&1, 1))
              {{best_prio, length(slots), out_idx}, out_idx, slots}
          end
        end)

      ordered = Enum.sort_by(prioritized_outputs, &elem(&1, 0))
      ordered_cands = Enum.map(ordered, &elem(&1, 2))
      assigned = assign_donations(ordered_cands)

      assigned_by_out =
        ordered
        |> Enum.zip(assigned)
        |> Map.new(fn {{_key, out_idx, _cands}, slot} -> {out_idx, slot} end)

      outputs
      |> Enum.with_index()
      |> Enum.map(fn {_out, out_idx} -> Map.fetch!(assigned_by_out, out_idx) end)
    end
  end

  @doc false
  @spec eligible_input?(atom(), boolean(), SymDim.t(), SymDim.t()) :: boolean()
  def eligible_input?(:param, true, in_bytes, out_bytes) do
    in_bytes == out_bytes and positive_bytes?(out_bytes)
  end

  def eligible_input?(_kind, _donatable?, _in_bytes, _out_bytes), do: false

  defp positive_bytes?(b) when is_integer(b), do: b > 0
  defp positive_bytes?(s) when is_struct(s), do: SymDim.always_positive?(s)
  defp positive_bytes?(_), do: false

  @doc false
  @spec liveness_safe?(integer(), integer(), boolean()) :: boolean()
  def liveness_safe?(last_read_idx, prod_idx, inplace_safe?)
      when is_integer(last_read_idx) and is_integer(prod_idx) and is_boolean(inplace_safe?) do
    last_read_idx < prod_idx or (last_read_idx == prod_idx and inplace_safe?)
  end

  @doc false
  @spec assign_donations([[integer()]]) :: [integer()]
  def assign_donations(candidate_lists) when is_list(candidate_lists) do
    assign_loop(candidate_lists, %{})
  end

  @doc false
  @spec injective_plan?([integer()]) :: boolean()
  def injective_plan?(slots) when is_list(slots) do
    injective_slots?(slots, %{})
  end

  @doc false
  @spec resolve_alias_root(integer(), %{optional(integer()) => integer()}) :: integer()
  def resolve_alias_root(id, alias_map) when is_map(alias_map) do
    resolve_alias_root_fuel(id, alias_map, Map.keys(alias_map))
  end

  @doc false
  @spec in_place_safe?(tuple(), integer(), integer(), %{optional(integer()) => integer()}, map()) ::
          boolean()
  def in_place_safe?(stage, p_id, out_id, alias_map, nodes)
      when is_map(alias_map) and is_map(nodes) do
    alias_fuel = Map.keys(alias_map)
    root_of = fn id -> resolve_alias_root_fuel(id, alias_map, alias_fuel) end
    in_place_safe_stage?(stage, p_id, out_id, root_of, nodes)
  end

  @doc false
  @spec segment_input_donatable?(
          integer(),
          integer(),
          %{optional(integer()) => integer()},
          %{optional(integer()) => true},
          %{optional(integer()) => true},
          %{optional(integer()) => true},
          %{optional(integer()) => true}
        ) :: boolean()
  def segment_input_donatable?(
        nid,
        step_idx,
        last_use_map,
        scope_out_map,
        exposed_map,
        init_donatable_map,
        loop_outer_map
      )
      when is_integer(nid) and is_integer(step_idx) and is_map(last_use_map) and
             is_map(scope_out_map) and is_map(exposed_map) and is_map(init_donatable_map) and
             is_map(loop_outer_map) do
    Map.has_key?(init_donatable_map, nid) and
      not Map.has_key?(exposed_map, nid) and
      not Map.has_key?(scope_out_map, nid) and
      not Map.has_key?(loop_outer_map, nid) and
      case Map.get(last_use_map, nid) do
        last_idx when is_integer(last_idx) -> last_idx <= step_idx
        _ -> true
      end
  end

  defp resolve_alias_root_fuel(id, _alias_map, []), do: id

  defp resolve_alias_root_fuel(id, alias_map, [_ | rest]) do
    case Map.get(alias_map, id) do
      nil -> id
      src -> resolve_alias_root_fuel(src, alias_map, rest)
    end
  end

  defp assign_loop([], _used), do: []

  defp assign_loop([cands | rest], used) do
    case pick_unused(cands, used) do
      {:ok, slot} -> [slot | assign_loop(rest, Map.put(used, slot, true))]
      :none -> [-1 | assign_loop(rest, used)]
    end
  end

  defp pick_unused([], _used), do: :none

  defp pick_unused([slot | rest], used) when is_integer(slot) and slot >= 0 do
    if Map.has_key?(used, slot) do
      pick_unused(rest, used)
    else
      {:ok, slot}
    end
  end

  defp pick_unused([_ | rest], used), do: pick_unused(rest, used)

  defp injective_slots?([], _seen), do: true

  defp injective_slots?([slot | rest], seen) when is_integer(slot) and slot < 0 do
    injective_slots?(rest, seen)
  end

  defp injective_slots?([slot | rest], seen) when is_integer(slot) and slot >= 0 do
    if Map.has_key?(seen, slot) do
      false
    else
      injective_slots?(rest, Map.put(seen, slot, true))
    end
  end

  defp injective_slots?(_other, _seen), do: false

  defp candidate_priority(inp, out, prod, last_read_map, output_root_counts, root_of, nodes) do
    if not eligible_input?(inp.kind, Map.get(inp, :donatable?, false), inp.bytes, out.bytes) do
      :reject
    else
      p_id = inp.node_id
      out_root_cnt = Map.get(output_root_counts, p_id, 0)

      cond do
        # Direct pass-through of a donated input: safe when no other output returns p_id.
        out.node_id == p_id and prod == nil and out_root_cnt == 1 ->
          {:ok, 0}

        # Mutating output: p_id must not be returned by any output, and its last read must
        # precede (or be in-place compatible with) the stage producing out.node_id.
        out.node_id != p_id and out_root_cnt == 0 and prod != nil ->
          {prod_idx, prod_stage} = prod
          last_read = Map.get(last_read_map, p_id, -1)

          inplace_safe? =
            last_read == prod_idx and
              in_place_safe_stage?(prod_stage, p_id, out.node_id, root_of, nodes)

          if liveness_safe?(last_read, prod_idx, inplace_safe?) do
            prio =
              if last_read == prod_idx and direct_inplace_target?(prod_stage, p_id, root_of),
                do: 1,
                else: 2

            {:ok, prio}
          else
            :reject
          end

        true ->
          :reject
      end
    end
  end

  defp direct_inplace_target?({:put_slice, st}, p_id, root_of),
    do: root_of.(st.target) == p_id

  defp direct_inplace_target?({:indexed_scatter, st}, p_id, root_of),
    do: root_of.(st.target) == p_id

  defp direct_inplace_target?({:rope, %{scatter_target: tgt}}, p_id, root_of)
       when tgt != nil,
       do: root_of.(tgt) == p_id

  defp direct_inplace_target?({:qkv_post, st}, p_id, root_of),
    do: root_of.(st.k_target) == p_id or root_of.(st.v_target) == p_id

  defp direct_inplace_target?({:quant_matmul, %{residual: res_id}}, p_id, root_of)
       when res_id != nil,
       do: root_of.(res_id) == p_id

  defp direct_inplace_target?(
         {:custom_kernel, %{spec: %{in_place: [_ | _] = in_place}} = st},
         p_id,
         root_of
       ) do
    custom_in_place_targets_p?(in_place, st.inputs, p_id, root_of)
  end

  defp direct_inplace_target?({:weighted_combine, %{residual: res_id}}, p_id, root_of)
       when res_id != nil,
       do: root_of.(res_id) == p_id

  defp direct_inplace_target?(_stage, _p_id, _root_of), do: false

  defp in_place_safe_stage?({:put_slice, st}, p_id, out_id, root_of, nodes) do
    p_node = Map.fetch!(nodes, p_id)

    st.out_node == out_id and
      p_node.type == st.type and
      root_of.(st.target) == p_id and
      root_of.(st.slice) != p_id and
      Enum.all?(st.dyn_start_ids, fn sid -> root_of.(sid) != p_id end)
  end

  defp in_place_safe_stage?({:indexed_scatter, st}, p_id, out_id, root_of, nodes) do
    p_node = Map.fetch!(nodes, p_id)

    st.out_node == out_id and
      p_node.type == st.type and
      root_of.(st.target) == p_id and
      root_of.(st.indices) != p_id and
      root_of.(st.updates) != p_id
  end

  defp in_place_safe_stage?({:fused_elem, st}, p_id, out_id, root_of, nodes) do
    out_nodes = Map.get(st, :out_nodes, [st.out_node])
    p_node = Map.fetch!(nodes, p_id)
    out_node = Map.fetch!(nodes, out_id)

    out_id in out_nodes and
      Types.shape_size(p_node.shape) == st.size and
      Types.shape_size(out_node.shape) == st.size and
      Types.byte_width(p_node.type) == Types.byte_width(out_node.type) and
      Enum.all?(st.inputs, fn eid ->
        root_of.(eid) != p_id or
          Types.shape_size(Map.fetch!(nodes, eid).shape) == st.size
      end) and
      not Enum.any?(st.nodes, fn node ->
        node.op == :broadcast and Enum.any?(node.args, fn cid -> root_of.(cid) == p_id end)
      end)
  end

  defp in_place_safe_stage?({:rms_norm, st}, p_id, out_id, root_of, _nodes) do
    out_id == st.out_node and
      root_of.(st.input) == p_id and
      (st.gamma == nil or root_of.(st.gamma) != p_id) and
      Map.get(st, :input_type, Map.get(st, :type)) == Map.get(st, :type)
  end

  defp in_place_safe_stage?({:layer_norm, st}, p_id, out_id, root_of, _nodes) do
    out_id == st.out_node and
      root_of.(st.input) == p_id and
      st.input_type == st.type and
      (st.gamma == nil or root_of.(st.gamma) != p_id) and
      (st.beta == nil or root_of.(st.beta) != p_id)
  end

  defp in_place_safe_stage?(
         {:rope, %{scatter_target: tgt, norm_gamma: g} = st},
         p_id,
         out_id,
         root_of,
         nodes
       )
       when tgt != nil and g != nil do
    p_node = Map.fetch!(nodes, p_id)

    out_id == st.out_node and
      p_node.type == st.type and
      root_of.(tgt) == p_id and
      root_of.(st.input) != p_id and
      root_of.(st.cos) != p_id and
      root_of.(st.sin) != p_id and
      root_of.(g) != p_id and
      Enum.all?(st.scatter_dyn_start_ids, fn sid -> root_of.(sid) != p_id end)
  end

  defp in_place_safe_stage?({:rope, %{scatter_target: tgt} = st}, p_id, out_id, root_of, nodes)
       when tgt != nil do
    p_node = Map.fetch!(nodes, p_id)

    out_id == st.out_node and
      p_node.type == st.type and
      root_of.(tgt) == p_id and
      root_of.(st.input) != p_id and
      root_of.(st.cos) != p_id and
      root_of.(st.sin) != p_id and
      Enum.all?(st.scatter_dyn_start_ids, fn sid -> root_of.(sid) != p_id end)
  end

  defp in_place_safe_stage?({:rope, %{norm_gamma: g} = st}, p_id, out_id, root_of, _nodes)
       when g != nil do
    out_id == st.out_node and
      root_of.(st.input) == p_id and
      root_of.(st.cos) != p_id and
      root_of.(st.sin) != p_id and
      root_of.(g) != p_id
  end

  defp in_place_safe_stage?({:rope, st}, p_id, out_id, root_of, _nodes) do
    out_id == st.out_node and
      root_of.(st.input) == p_id and
      root_of.(st.cos) != p_id and
      root_of.(st.sin) != p_id
  end

  defp in_place_safe_stage?({:qkv_post, st}, p_id, out_id, root_of, nodes) do
    p_node = Map.fetch!(nodes, p_id)

    shared_safe? =
      p_node.type == st.type and
        root_of.(st.q_input) != p_id and
        root_of.(st.k_input) != p_id and
        root_of.(st.v_input) != p_id and
        root_of.(st.cos) != p_id and
        root_of.(st.sin) != p_id and
        (st.q_norm_gamma == nil or root_of.(st.q_norm_gamma) != p_id) and
        (st.k_norm_gamma == nil or root_of.(st.k_norm_gamma) != p_id) and
        Enum.all?(st.scatter_dyn_start_ids, fn sid -> root_of.(sid) != p_id end)

    cond do
      out_id == st.k_out ->
        shared_safe? and root_of.(st.k_target) == p_id and root_of.(st.v_target) != p_id

      out_id == st.v_out ->
        shared_safe? and root_of.(st.v_target) == p_id and root_of.(st.k_target) != p_id

      true ->
        false
    end
  end

  defp in_place_safe_stage?(
         {:quant_matmul, %{residual: res_id} = st},
         p_id,
         out_id,
         root_of,
         _nodes
       )
       when res_id != nil do
    out_id == st.out_node and
      root_of.(res_id) == p_id and
      root_of.(st.x) != p_id and
      root_of.(st.packed) != p_id and
      root_of.(st.scales) != p_id and
      (st.biases == nil or root_of.(st.biases) != p_id)
  end

  defp in_place_safe_stage?(
         {:custom_kernel, %{spec: %{in_place: [_ | _] = in_place}} = st},
         p_id,
         out_id,
         root_of,
         nodes
       ) do
    case find_custom_in_place_pair(in_place, st.outputs, out_id) do
      {:ok, in_idx, mode} ->
        case fetch_list_at(st.inputs, in_idx) do
          {:ok, in_id} ->
            p_node = Map.fetch!(nodes, p_id)
            out_node = Map.fetch!(nodes, out_id)

            root_of.(in_id) == p_id and
              no_other_input_aliases?(st.inputs, 0, in_idx, p_id, root_of) and
              no_node_aliases?(Map.get(st, :scalar_inputs, []), p_id, root_of) and
              SymDim.mul(Types.shape_size(p_node.shape), Types.byte_width(p_node.type)) ==
                SymDim.mul(Types.shape_size(out_node.shape), Types.byte_width(out_node.type)) and
              (mode == :bitcast or
                 (p_node.shape == out_node.shape and p_node.type == out_node.type))

          :error ->
            false
        end

      :none ->
        false
    end
  end

  defp in_place_safe_stage?(
         {:weighted_combine, %{residual: res_id} = st},
         p_id,
         out_id,
         root_of,
         _nodes
       )
       when res_id != nil do
    out_id == st.out_node and
      st.res_type == st.type and
      root_of.(res_id) == p_id and
      root_of.(st.x) != p_id and
      root_of.(st.weights) != p_id
  end

  defp in_place_safe_stage?(_stage, _p_id, _out_id, _root_of, _nodes), do: false

  defp custom_in_place_targets_p?([], _inputs, _p_id, _root_of), do: false

  defp custom_in_place_targets_p?([{_out_idx, in_idx, _mode} | rest], inputs, p_id, root_of) do
    case fetch_list_at(inputs, in_idx) do
      {:ok, in_id} ->
        if root_of.(in_id) == p_id,
          do: true,
          else: custom_in_place_targets_p?(rest, inputs, p_id, root_of)

      :error ->
        custom_in_place_targets_p?(rest, inputs, p_id, root_of)
    end
  end

  defp custom_in_place_targets_p?([{_out_idx, in_idx} | rest], inputs, p_id, root_of) do
    custom_in_place_targets_p?([{0, in_idx, :strict} | rest], inputs, p_id, root_of)
  end

  defp custom_in_place_targets_p?([_ | rest], inputs, p_id, root_of) do
    custom_in_place_targets_p?(rest, inputs, p_id, root_of)
  end

  defp find_custom_in_place_pair([], _outputs, _out_id), do: :none

  defp find_custom_in_place_pair([{out_idx, in_idx, mode} | rest], outputs, out_id) do
    case fetch_list_at(outputs, out_idx) do
      {:ok, ^out_id} -> {:ok, in_idx, mode}
      _ -> find_custom_in_place_pair(rest, outputs, out_id)
    end
  end

  defp find_custom_in_place_pair([{out_idx, in_idx} | rest], outputs, out_id) do
    case fetch_list_at(outputs, out_idx) do
      {:ok, ^out_id} -> {:ok, in_idx, :strict}
      _ -> find_custom_in_place_pair(rest, outputs, out_id)
    end
  end

  defp find_custom_in_place_pair([_ | rest], outputs, out_id) do
    find_custom_in_place_pair(rest, outputs, out_id)
  end

  defp fetch_list_at([head | _rest], 0), do: {:ok, head}

  defp fetch_list_at([_head | rest], idx) when is_integer(idx) and idx > 0 do
    fetch_list_at(rest, idx - 1)
  end

  defp fetch_list_at(_, _), do: :error

  defp no_other_input_aliases?([], _idx, _target_idx, _p_id, _root_of), do: true

  defp no_other_input_aliases?([_nid | rest], idx, idx, p_id, root_of) do
    no_other_input_aliases?(rest, idx + 1, idx, p_id, root_of)
  end

  defp no_other_input_aliases?([nid | rest], idx, target_idx, p_id, root_of) do
    root_of.(nid) != p_id and no_other_input_aliases?(rest, idx + 1, target_idx, p_id, root_of)
  end

  defp no_node_aliases?([], _p_id, _root_of), do: true

  defp no_node_aliases?([nid | rest], p_id, root_of) do
    root_of.(nid) != p_id and no_node_aliases?(rest, p_id, root_of)
  end

  defp collect_alias_map(stages, acc) do
    Enum.reduce(stages, acc, fn
      {:view_alias, st}, m ->
        Map.put(m, st.out_node, st.src)

      {:cond, st}, m ->
        m =
          Enum.reduce(st.clauses, m, fn c, inner ->
            inner = collect_alias_map(c.pred_sub.stages, inner)
            collect_alias_map(c.branch_sub.stages, inner)
          end)

        collect_alias_map(st.else_sub.stages, m)

      {:while, st}, m ->
        m = collect_alias_map(st.cond_sub.stages, m)
        collect_alias_map(st.body_sub.stages, m)

      _stage, m ->
        m
    end)
  end

  defp stage_writes({:fused_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  defp stage_writes({:view_alias, _st}), do: []
  defp stage_writes({:rms_norm, st}), do: [st.out_node]
  defp stage_writes({:layer_norm, st}), do: [st.out_node]
  defp stage_writes({:cross_entropy_soft, st}), do: [st.out_node]
  defp stage_writes({:cross_entropy_idx, st}), do: [st.out_node]
  defp stage_writes({:rope, st}), do: [st.out_node]
  defp stage_writes({:qkv_post, st}), do: st.outputs
  defp stage_writes({:split_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  defp stage_writes({:softmax, st}), do: [st.out_node]
  defp stage_writes({:flash_attention, st}), do: [st.out_node]
  defp stage_writes({:reduce, st}), do: [st.out_node]
  defp stage_writes({:arg_reduce, st}), do: [st.out_node]
  defp stage_writes({:custom_reduce, st}), do: [st.out_node]
  defp stage_writes({:window_reduce, st}), do: [st.out_node]
  defp stage_writes({:custom_window_reduce, st}), do: [st.out_node]
  defp stage_writes({:window_scatter, st}), do: [st.out_node]
  defp stage_writes({:sort, st}), do: [st.out_node]
  defp stage_writes({:cumulative_scan, st}), do: [st.out_node]
  defp stage_writes({:conv, st}), do: [st.out_node]
  defp stage_writes({:triangular_solve, st}), do: [st.out_node]
  defp stage_writes({:fft, st}), do: [st.out_node]
  defp stage_writes({:eigh, st}), do: st.outputs
  defp stage_writes({:svd, st}), do: st.outputs
  defp stage_writes({:quant_quantize, st}), do: st.outputs
  defp stage_writes({:quant_dequantize, st}), do: [st.out_node]
  defp stage_writes({:quant_matmul, st}), do: [st.out_node]
  defp stage_writes({:gather_quant_matmul, st}), do: [st.out_node]
  defp stage_writes({:dot, st}), do: [st.out_node]
  defp stage_writes({:dot_fused, st}), do: [st.out_node]
  defp stage_writes({:transpose, st}), do: [st.out_node]
  defp stage_writes({:slice, st}), do: [st.out_node]
  defp stage_writes({:put_slice, st}), do: [st.out_node]
  defp stage_writes({:reverse, st}), do: [st.out_node]
  defp stage_writes({:pad, st}), do: [st.out_node]
  defp stage_writes({:gather, st}), do: [st.out_node]
  defp stage_writes({:indexed_scatter, st}), do: [st.out_node]
  defp stage_writes({:concatenate, st}), do: [st.out_node]
  defp stage_writes({:cond, st}), do: st.outputs
  defp stage_writes({:while, st}), do: st.outputs
  defp stage_writes({:custom_kernel, st}), do: st.outputs
  defp stage_writes({:io_call, st}), do: st.outputs
  defp stage_writes({:runtime_call, st}), do: st.outputs
  defp stage_writes({:top_k, st}), do: st.outputs
  defp stage_writes({:weighted_combine, st}), do: [st.out_node]
  defp stage_writes({:cholesky, st}), do: [st.out_node]
  defp stage_writes({:lu, st}), do: st.outputs
  defp stage_writes({:solve, st}), do: [st.out_node]
  defp stage_writes({:determinant, st}), do: [st.out_node]
  defp stage_writes({:qr, st}), do: st.outputs

  defp stage_all_reads({:cond, st}) do
    nested =
      Enum.flat_map(st.clauses, fn c ->
        subgraph_reads(c.pred_sub) ++ subgraph_reads(c.branch_sub)
      end) ++ subgraph_reads(st.else_sub)

    st.inputs ++ nested
  end

  defp stage_all_reads({:while, st}) do
    st.inputs ++ st.init_ids ++ subgraph_reads(st.cond_sub) ++ subgraph_reads(st.body_sub)
  end

  defp stage_all_reads(stage), do: stage_reads(stage)

  defp subgraph_reads(sub) do
    sub.output_ids ++ Enum.flat_map(sub.stages, &stage_all_reads/1)
  end

  defp stage_reads({:fused_elem, st}), do: st.inputs
  defp stage_reads({:view_alias, st}), do: [st.src]
  defp stage_reads({:rms_norm, st}), do: [st.input | if(st.gamma, do: [st.gamma], else: [])]

  defp stage_reads({:layer_norm, st}) do
    [st.input] ++
      if(st.gamma, do: [st.gamma], else: []) ++
      if(st.beta, do: [st.beta], else: [])
  end

  defp stage_reads({:cross_entropy_soft, st}), do: [st.logits, st.targets]
  defp stage_reads({:cross_entropy_idx, st}), do: [st.logits, st.indices]

  defp stage_reads({:rope, st}) do
    [st.input, st.cos, st.sin] ++
      if(Map.get(st, :norm_gamma), do: [st.norm_gamma], else: []) ++
      if(Map.get(st, :scatter_target), do: [st.scatter_target], else: []) ++
      Map.get(st, :scatter_dyn_start_ids, [])
  end

  defp stage_reads({:qkv_post, st}) do
    [st.q_input, st.k_input, st.v_input, st.cos, st.sin, st.k_target, st.v_target] ++
      if(st.q_norm_gamma, do: [st.q_norm_gamma], else: []) ++
      if(st.k_norm_gamma, do: [st.k_norm_gamma], else: []) ++
      st.scatter_dyn_start_ids
  end

  defp stage_reads({:split_elem, st}), do: [st.src | st.extra_inputs]
  defp stage_reads({:softmax, st}), do: [st.input | if(st.mask, do: [st.mask], else: [])]

  defp stage_reads({:flash_attention, st}),
    do: if(Map.get(st, :mask), do: [st.q, st.k, st.v, st.mask], else: [st.q, st.k, st.v])

  defp stage_reads({:reduce, st}), do: [st.input]
  defp stage_reads({:arg_reduce, st}), do: [st.input]
  defp stage_reads({:custom_reduce, st}), do: [st.input, st.acc]
  defp stage_reads({:window_reduce, st}), do: [st.input]
  defp stage_reads({:custom_window_reduce, st}), do: [st.input, st.acc]
  defp stage_reads({:window_scatter, st}), do: [st.input, st.source, st.init_value]
  defp stage_reads({:sort, st}), do: [st.input]
  defp stage_reads({:cumulative_scan, st}), do: [st.input]
  defp stage_reads({:conv, st}), do: [st.input, st.kernel]
  defp stage_reads({:triangular_solve, st}), do: [st.a, st.b]
  defp stage_reads({:fft, st}), do: [st.input]
  defp stage_reads({:eigh, st}), do: [st.input]
  defp stage_reads({:svd, st}), do: [st.input]
  defp stage_reads({:quant_quantize, st}), do: [st.input]

  defp stage_reads({:quant_dequantize, st}),
    do: if(st.biases, do: [st.packed, st.scales, st.biases], else: [st.packed, st.scales])

  defp stage_reads({:quant_matmul, st}) do
    [st.x, st.packed, st.scales] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(Map.get(st, :residual), do: [st.residual], else: [])
  end

  defp stage_reads({:gather_quant_matmul, st}) do
    [st.x, st.packed, st.scales, st.rhs_indices] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(st.lhs_indices, do: [st.lhs_indices], else: [])
  end

  defp stage_reads({:dot, st}), do: [st.lhs, st.rhs]

  defp stage_reads({:dot_fused, st}) do
    extra = Enum.reject(st.epilogue.inputs, &(&1 == st.dot.out_node))
    [st.dot.lhs, st.dot.rhs | extra]
  end

  defp stage_reads({:transpose, st}), do: [st.input]
  defp stage_reads({:slice, st}), do: [st.input | st.dyn_start_ids]
  defp stage_reads({:put_slice, st}), do: [st.target, st.slice | st.dyn_start_ids]
  defp stage_reads({:reverse, st}), do: [st.input]
  defp stage_reads({:pad, st}), do: [st.input, st.pad_value]
  defp stage_reads({:gather, st}), do: [st.input, st.indices]
  defp stage_reads({:indexed_scatter, st}), do: [st.target, st.indices, st.updates]
  defp stage_reads({:concatenate, st}), do: Enum.map(st.inputs, & &1.id)

  defp stage_reads({:custom_kernel, st}),
    do: st.inputs ++ Map.get(st, :scalar_inputs, [])

  defp stage_reads({:io_call, st}), do: st.inputs
  defp stage_reads({:runtime_call, st}), do: st.inputs
  defp stage_reads({:top_k, st}), do: [st.input]

  defp stage_reads({:weighted_combine, st}) do
    [st.x, st.weights] ++ if(st.residual, do: [st.residual], else: [])
  end

  defp stage_reads({:cholesky, st}), do: [st.input]
  defp stage_reads({:lu, st}), do: [st.input]
  defp stage_reads({:solve, st}), do: [st.a, st.b]
  defp stage_reads({:determinant, st}), do: [st.input]
  defp stage_reads({:qr, st}), do: [st.input]
end
