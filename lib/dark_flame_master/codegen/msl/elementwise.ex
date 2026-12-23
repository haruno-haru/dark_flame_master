defmodule DarkFlameMaster.Codegen.MSL.Elementwise do
  @moduledoc false

  alias DarkFlameMaster.Codegen.MSL.{Ops, Prelude}
  alias DarkFlameMaster.GPU.JIT.{IR, KernelSig}
  alias DarkFlameMaster.GPU.JIT.KernelSig.Arg
  alias DarkFlameMaster.{SymDim, Types}

  @max_args 14
  @max_param_words 32
  @tg_size 256

  @doc """
  Partitions a `:fused_elem` or `:split_elem` IR into one or more sub-IRs that each fit
  within `MAX_ARGS` (14) buffers and at most 1 active in-place donation pair, preserving
  donation read-before-write ordering. Returns `{:ok, []}` for statically empty stages.
  """
  @spec partition_ir(IR.t()) :: {:ok, [IR.t()]} | {:unsupported, term()}
  def partition_ir(%IR{kind: kind, size: size} = ir) when kind in [:fused_elem, :split_elem] do
    if SymDim.static_eq?(size, 0) do
      {:ok, []}
    else
      case kind do
        :fused_elem -> partition_fused_elem(ir)
        :split_elem -> partition_split_elem(ir)
      end
    end
  end

  def partition_ir(%IR{kind: kind}), do: {:unsupported, {:not_elementwise, kind}}

  @doc """
  Emits a Metal kernel specification map (`%{source, entry, entry_inplace, sig, ...}`)
  for a single partitioned `:fused_elem` or `:split_elem` IR.
  """
  @spec emit(IR.t()) :: {:ok, map()} | {:unsupported, term()}
  def emit(%IR{kind: :fused_elem} = ir), do: emit_fused_elem(ir)
  def emit(%IR{kind: :split_elem} = ir), do: emit_split_elem(ir)
  def emit(%IR{kind: kind}), do: {:unsupported, {:not_elementwise, kind}}

  ## Partitioning (Multi-Output > 14 Args, Multi-Donation Split, Single-Output Internal Cut)

  defp partition_split_elem(%IR{} = ir) do
    live_extra =
      Enum.reject(ir.attrs.extra_inputs, fn cid ->
        Map.fetch!(ir.all_nodes, cid).op in [:constant, :sym_constant]
      end)

    ir = %{
      ir
      | inputs: [ir.attrs.src | live_extra],
        attrs: Map.put(ir.attrs, :extra_inputs, live_extra)
    }

    if length(ir.inputs) + length(ir.outputs) > @max_args do
      {:unsupported, :split_elem_too_many_args}
    else
      with {:ok, _alias} <- resolve_stage_alias(ir) do
        {:ok, [ir]}
      end
    end
  end

  defp partition_fused_elem(%IR{} = ir) do
    local_map = Map.new(ir.nodes, fn n -> {n.id, n} end)
    live_inputs = collect_referenced_inputs(ir.nodes, ir.outputs, local_map, ir.all_nodes)

    if length(live_inputs) + length(ir.outputs) <= @max_args do
      case resolve_active_donations(ir, live_inputs, ir.outputs) do
        {:ok, pairs} when length(pairs) <= 1 ->
          {:ok, [%{ir | inputs: live_inputs}]}

        {:ok, _many_pairs} when length(ir.outputs) > 1 ->
          partition_multi_output(ir, local_map)

        {:ok, _many_pairs} ->
          {:unsupported, :multiple_active_donations}

        {:unsupported, reason} ->
          {:unsupported, reason}
      end
    else
      if length(ir.outputs) > 1 do
        partition_multi_output(ir, local_map)
      else
        with {:ok, cut_irs, _next_seq} <- cut_single_output(ir, local_map, 0) do
          {:ok, cut_irs}
        end
      end
    end
  end

  defp partition_multi_output(%IR{} = ir, local_map) do
    # Compute per-output dependency sets and active donation pairs
    per_out =
      Enum.map(ir.outputs, fn oid ->
        {sub_nodes, sub_inputs} = extract_subgraph([oid], local_map, ir.all_nodes)
        %{oid: oid, nodes: sub_nodes, inputs: sub_inputs}
      end)

    # Greedily pack outputs into groups that each fit <= MAX_ARGS and <= 1 active donation pair
    groups = greedy_pack_outputs(per_out, ir)

    # Topologically order groups so no earlier group overwrites a donated input read by a later group
    with {:ok, ordered_groups} <- topo_order_groups(groups, ir) do
      # Convert each group into a sub-IR (cutting single outputs that still exceed MAX_ARGS)
      ordered_groups
      |> Enum.reduce_while({:ok, [], 0}, fn grp, {:ok, acc, cut_seq} ->
        sub_outs = Enum.map(grp, & &1.oid)
        {sub_nodes, sub_inputs} = extract_subgraph(sub_outs, local_map, ir.all_nodes)
        sub_out_set = MapSet.new(sub_outs)

        sub_donations =
          Enum.filter(ir.donations, fn {_in_root, out_id} ->
            MapSet.member?(sub_out_set, out_id)
          end)

        sub_ir = %{
          ir
          | inputs: sub_inputs,
            outputs: sub_outs,
            nodes: sub_nodes,
            donations: sub_donations
        }

        if length(sub_inputs) + length(sub_outs) <= @max_args do
          {:cont, {:ok, acc ++ [sub_ir], cut_seq}}
        else
          if length(sub_outs) == 1 do
            sub_local = Map.new(sub_nodes, &{&1.id, &1})

            case cut_single_output(sub_ir, sub_local, cut_seq) do
              {:ok, cut_irs, next_seq} -> {:cont, {:ok, acc ++ cut_irs, next_seq}}
              {:unsupported, reason} -> {:halt, {:unsupported, reason}}
            end
          else
            {:halt, {:unsupported, :group_exceeds_max_args}}
          end
        end
      end)
      |> case do
        {:ok, irs, _seq} -> {:ok, irs}
        err -> err
      end
    end
  end

  defp greedy_pack_outputs(per_out, %IR{} = ir) do
    Enum.reduce(per_out, [], fn item, groups ->
      case try_add_to_existing_group(groups, item, ir, []) do
        {:ok, updated} -> updated
        :new_group -> groups ++ [[item]]
      end
    end)
  end

  defp try_add_to_existing_group([], _item, _ir, _acc), do: :new_group

  defp try_add_to_existing_group([grp | rest], item, ir, acc) do
    cand = grp ++ [item]
    cand_outs = Enum.map(cand, & &1.oid)
    cand_inputs = cand |> Enum.flat_map(& &1.inputs) |> Enum.uniq()

    fits_args? = length(cand_inputs) + length(cand_outs) <= @max_args

    fits_don? =
      case resolve_active_donations(ir, cand_inputs, cand_outs) do
        {:ok, pairs} -> length(pairs) <= 1
        _ -> false
      end

    if fits_args? and fits_don? do
      {:ok, Enum.reverse(acc, [cand | rest])}
    else
      try_add_to_existing_group(rest, item, ir, [grp | acc])
    end
  end

  defp topo_order_groups(groups, %IR{} = ir) do
    n = length(groups)

    if n <= 1 do
      {:ok, groups}
    else
      indexed = Enum.with_index(groups)

      group_info =
        Map.new(indexed, fn {grp, idx} ->
          outs = Enum.map(grp, & &1.oid)
          ins = grp |> Enum.flat_map(& &1.inputs) |> Enum.uniq()
          in_roots = MapSet.new(ins, &alias_root(&1, ir.aliases))

          don_roots =
            ir.donations
            |> Enum.filter(fn {_root, oid} -> oid in outs end)
            |> Enum.map(&elem(&1, 0))
            |> MapSet.new()

          {idx, %{grp: grp, in_roots: in_roots, don_roots: don_roots}}
        end)

      # If group j donates root R and group i reads root R (i != j), then i MUST run before j (edge i -> j).
      {adj, indeg} =
        Enum.reduce(0..(n - 1), {%{}, Map.new(0..(n - 1), &{&1, 0})}, fn i, {a_acc, d_acc} ->
          ri = Map.fetch!(group_info, i).in_roots

          Enum.reduce(0..(n - 1), {a_acc, d_acc}, fn j, {aa, dd} ->
            if i != j and not MapSet.disjoint?(ri, Map.fetch!(group_info, j).don_roots) do
              {Map.update(aa, i, [j], &[j | &1]), Map.update!(dd, j, &(&1 + 1))}
            else
              {aa, dd}
            end
          end)
        end)

      ready =
        0..(n - 1)
        |> Enum.filter(&(Map.fetch!(indeg, &1) == 0))

      case kahn_sort(ready, adj, indeg, []) do
        {:ok, order} when length(order) == n ->
          {:ok, Enum.map(order, &Map.fetch!(group_info, &1).grp)}

        _ ->
          {:unsupported, :cyclic_donation_groups}
      end
    end
  end

  defp kahn_sort([], _adj, _indeg, acc), do: {:ok, Enum.reverse(acc)}

  defp kahn_sort([u | rest], adj, indeg, acc) do
    neighbors = Map.get(adj, u, [])

    {next_ready, next_indeg} =
      Enum.reduce(neighbors, {rest, indeg}, fn v, {q, dmap} ->
        nv = Map.fetch!(dmap, v) - 1
        dmap = Map.put(dmap, v, nv)
        if nv == 0, do: {q ++ [v], dmap}, else: {q, dmap}
      end)

    kahn_sort(next_ready, adj, next_indeg, [u | acc])
  end

  defp cut_single_output(%IR{outputs: [oid]} = ir, local_map, cut_seq) do
    # Find an internal node `cut_id` (same element count & supported type) whose extraction
    # into a fresh synthetic scratch tensor produces a valid <= MAX_ARGS first stage and
    # strictly reduces the remaining input count for `oid` without touching any graph output.
    {sub_nodes, sub_inputs} = extract_subgraph([oid], local_map, ir.all_nodes)
    cur_count = length(sub_inputs)

    candidates =
      sub_nodes
      |> Enum.reject(fn n ->
        n.id == oid or
          n.op in [:constant, :sym_constant, :broadcast, :reshape, :squeeze, :new_axis] or
          not Ops.supported_type?(n.type) or
          Types.shape_size(n.shape) != ir.size
      end)
      |> Enum.flat_map(fn cand ->
        {c_nodes, c_inputs} = extract_subgraph([cand.id], local_map, ir.all_nodes)

        if length(c_inputs) + 1 <= @max_args and length(c_inputs) >= 2 do
          # Treat cand.id as materialized (remove from local_map for second half)
          rem_local = Map.delete(local_map, cand.id)
          {r_nodes, r_inputs} = extract_subgraph([oid], rem_local, ir.all_nodes)

          if length(r_inputs) < cur_count do
            [{length(r_inputs), cand, c_nodes, c_inputs, r_nodes, r_inputs}]
          else
            []
          end
        else
          []
        end
      end)
      |> Enum.sort_by(&elem(&1, 0))

    case candidates do
      [{_rem_cnt, cand, c_nodes, c_inputs, r_nodes, r_inputs} | _] ->
        cut_id = cand.id
        syn_id = {:elem_cut, ir.stage_id || oid, cut_seq}
        syn_node = %{cand | id: syn_id}
        all_nodes2 = Map.put(ir.all_nodes, syn_id, syn_node)
        syn_bytes = SymDim.mul(Types.shape_size(cand.shape), Types.byte_width(cand.type))

        c_nodes_rewritten =
          Enum.map(c_nodes, fn n ->
            if n.id == cut_id, do: syn_node, else: n
          end)

        r_nodes_rewritten =
          Enum.map(r_nodes, fn n ->
            %{n | args: Enum.map(n.args, fn a -> if a == cut_id, do: syn_id, else: a end)}
          end)

        r_inputs_rewritten =
          r_inputs
          |> Enum.map(fn a -> if a == cut_id, do: syn_id, else: a end)
          |> Enum.uniq()

        # First sub-IR writes synthetic scratch syn_id (never aliases or overwrites any graph output).
        ir1 = %{
          ir
          | inputs: c_inputs,
            outputs: [syn_id],
            nodes: c_nodes_rewritten,
            donations: [],
            all_nodes: all_nodes2,
            attrs: Map.put(ir.attrs, :extra_node_bytes, %{syn_id => syn_bytes})
        }

        ir2 = %{
          ir
          | inputs: r_inputs_rewritten,
            outputs: [oid],
            nodes: r_nodes_rewritten,
            all_nodes: all_nodes2,
            attrs: Map.delete(ir.attrs, :extra_node_bytes)
        }

        if length(r_inputs_rewritten) + 1 <= @max_args do
          {:ok, [ir1, ir2], cut_seq + 1}
        else
          rem_local = Map.new(r_nodes_rewritten, &{&1.id, &1})

          with {:ok, rest_irs, next_seq} <- cut_single_output(ir2, rem_local, cut_seq + 1) do
            {:ok, [ir1 | rest_irs], next_seq}
          end
        end

      [] ->
        {:unsupported, :single_output_exceeds_max_args}
    end
  end

  defp extract_subgraph(out_ids, local_map, all_nodes) do
    visited =
      Enum.reduce(out_ids, MapSet.new(), fn oid, acc ->
        walk_deps(oid, local_map, acc)
      end)

    nodes =
      visited
      |> MapSet.to_list()
      |> Enum.sort()
      |> Enum.map(&Map.fetch!(local_map, &1))

    inputs = collect_referenced_inputs(nodes, out_ids, local_map, all_nodes)
    {nodes, inputs}
  end

  defp walk_deps(nid, local_map, visited) do
    if MapSet.member?(visited, nid) or not Map.has_key?(local_map, nid) do
      visited
    else
      node = Map.fetch!(local_map, nid)
      visited = MapSet.put(visited, nid)

      Enum.reduce(node.args, visited, fn cid, acc ->
        walk_deps(cid, local_map, acc)
      end)
    end
  end

  defp collect_referenced_inputs(nodes, out_ids, local_map, all_nodes) do
    scope_ids = MapSet.new(nodes, & &1.id)

    ext_from_nodes =
      Enum.flat_map(nodes, fn node ->
        Enum.flat_map(node.args, fn cid ->
          cond do
            MapSet.member?(scope_ids, cid) ->
              []

            Map.has_key?(local_map, cid) ->
              []

            Map.fetch!(all_nodes, cid).op in [:constant, :sym_constant] ->
              []

            true ->
              [cid]
          end
        end)
      end)

    ext_from_outs =
      Enum.reject(out_ids, fn oid ->
        MapSet.member?(scope_ids, oid) or
          Map.fetch!(all_nodes, oid).op in [:constant, :sym_constant]
      end)

    (ext_from_nodes ++ ext_from_outs)
    |> Enum.uniq()
  end

  defp inline_external_constants(nodes, out_ids, all_nodes, exclude_ids \\ MapSet.new()) do
    scope_ids = MapSet.new(nodes, & &1.id)

    ext_const_from_nodes =
      nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)

    ext_const_from_outs = Enum.reject(out_ids, &MapSet.member?(scope_ids, &1))

    const_nodes =
      (ext_const_from_nodes ++ ext_const_from_outs)
      |> Enum.uniq()
      |> Enum.flat_map(fn cid ->
        if not MapSet.member?(scope_ids, cid) and not MapSet.member?(exclude_ids, cid) do
          node = Map.fetch!(all_nodes, cid)
          if node.op in [:constant, :sym_constant], do: [node], else: []
        else
          []
        end
      end)

    const_nodes ++ nodes
  end

  ## Active Donation Verification

  defp resolve_stage_alias(%IR{} = ir) do
    with {:ok, pairs} <- resolve_active_donations(ir, ir.inputs, ir.outputs) do
      case pairs do
        [] -> {:ok, nil}
        [pair] -> {:ok, pair}
        _ -> {:unsupported, :multiple_active_donations}
      end
    end
  end

  defp resolve_active_donations(%IR{} = ir, inputs, outputs) do
    out_set = MapSet.new(outputs)
    scope_ids = MapSet.new(ir.nodes, & &1.id)
    split_src = if ir.kind == :split_elem, do: ir.attrs.src, else: nil

    relevant =
      Enum.filter(ir.donations, fn {_in_root, oid} -> MapSet.member?(out_set, oid) end)

    Enum.reduce_while(relevant, {:ok, []}, fn {don_root, oid}, {:ok, acc} ->
      matching_inputs =
        Enum.filter(inputs, fn eid -> alias_root(eid, ir.aliases) == don_root end)

      case matching_inputs do
        [] ->
          # Donated input is not read by this kernel (dead from an earlier stage).
          {:cont, {:ok, acc}}

        [eid] ->
          if valid_inplace_pair?(ir, eid, oid, scope_ids, split_src) do
            {:cont, {:ok, [{eid, oid} | acc]}}
          else
            {:halt, {:unsupported, :unsatisfiable_donation}}
          end

        _multiple ->
          {:halt, {:unsupported, :multi_input_donation_alias}}
      end
    end)
    |> case do
      {:ok, list} -> {:ok, Enum.reverse(list)}
      err -> err
    end
  end

  defp valid_inplace_pair?(%IR{} = ir, eid, oid, _scope_ids, split_src) do
    {_root, alias_off} = Map.get(ir.aliases, eid, {eid, 0})
    in_node = Map.fetch!(ir.all_nodes, eid)
    out_node = Map.fetch!(ir.all_nodes, oid)

    non_identity_bcast? =
      Enum.any?(ir.nodes, fn
        %{op: :broadcast, args: [^eid]} = bn ->
          not (contiguous_identity_broadcast?(in_node.shape, bn.shape, bn.axes) and
                 Types.shape_size(bn.shape) == ir.size)

        _ ->
          false
      end)

    eid != split_src and
      SymDim.static_eq?(alias_off, 0) and
      in_node.type == out_node.type and
      Types.shape_size(in_node.shape) == ir.size and
      Types.shape_size(out_node.shape) == ir.size and
      not non_identity_bcast?
  end

  defp alias_root(nid, aliases) do
    case Map.fetch(aliases, nid) do
      {:ok, {root, _off}} -> root
      :error -> nid
    end
  end

  ## `:fused_elem` MSL Emission

  defp emit_fused_elem(%IR{} = ir) do
    all_nodes = ir.all_nodes
    out_ids = ir.outputs
    nodes = inline_external_constants(ir.nodes, out_ids, all_nodes)
    scope_ids = MapSet.new(nodes, & &1.id)

    # Identify direct external loads vs external broadcast loads
    {direct_ext_ids, bcast_ext_nodes} =
      collect_external_loads(nodes, out_ids, scope_ids, all_nodes, ir.size)

    # Reject any direct external buffer whose size is neither scalar (1) nor ir.size
    Enum.each(direct_ext_ids, fn eid ->
      node = Map.fetch!(all_nodes, eid)
      nsz = Types.shape_size(node.shape)

      unless SymDim.static_eq?(nsz, 1) or nsz == ir.size do
        throw({:msl_unsupported, {:direct_ext_size_mismatch, node.shape, ir.size}})
      end
    end)

    Enum.each(out_ids, fn oid ->
      node = Map.fetch!(all_nodes, oid)

      unless Types.shape_size(node.shape) == ir.size do
        throw({:msl_unsupported, {:output_size_mismatch, node.shape, ir.size}})
      end
    end)

    used_in_ids =
      (direct_ext_ids ++ Enum.map(bcast_ext_nodes, fn %{args: [cid]} -> cid end))
      |> Enum.uniq()

    in_ids = order_inputs_by_appearance(nodes, used_in_ids)

    with :ok <- check_arg_budget(in_ids, out_ids),
         :ok <- check_supported_types(in_ids ++ out_ids, nodes, all_nodes),
         {:ok, alias_pair} <- resolve_stage_alias(%{ir | inputs: in_ids, nodes: nodes}) do
      is_scalar_stage? = SymDim.static_eq?(ir.size, 1)
      has_nd_ops? = has_nd_index_ops?(nodes, all_nodes, scope_ids, ir.size)

      param_state = new_param_state()

      # Scalar stages hardcode n = 1ul so crafted params can never widen loop bounds.
      # Non-scalar 1D-equivalent stages allocate total word w0 validated by every output/non-scalar arg.
      {n_expr, total_word_idx, param_state} =
        cond do
          is_scalar_stage? ->
            {"1ul", nil, param_state}

          not has_nd_ops? ->
            {:ok, w0, st} = alloc_dim_word(ir.size, param_state)
            {"ulong(p.w#{w0})", w0, st}

          true ->
            case dim_u64_expr(ir.size, param_state) do
              {:ok, e, st} -> {e, nil, st}
              {:unsupported, reason} -> throw({:msl_unsupported, reason})
            end
        end

      # Map input IDs to canonical argument indices 0..(nin-1)
      in_idx_map = in_ids |> Enum.with_index() |> Map.new()
      nin = length(in_ids)
      out_idx_map = out_ids |> Enum.with_index(nin) |> Map.new()

      # Precompute external broadcast load index expressions
      {bcast_load_specs, param_state} =
        Enum.map_reduce(bcast_ext_nodes, param_state, fn bnode, pst ->
          [cid] = bnode.args
          child = Map.fetch!(all_nodes, cid)
          in_i = Map.fetch!(in_idx_map, cid)
          ctype = child.type

          {idx_expr, kind, pst} =
            cond do
              SymDim.static_eq?(Types.shape_size(child.shape), 1) ->
                {"0ul", :scalar, pst}

              contiguous_identity_broadcast?(child.shape, bnode.shape, bnode.axes) and
                  Types.shape_size(bnode.shape) == ir.size ->
                {"i", :identity, pst}

              true ->
                emit_ctx = %{
                  dim_u64: &dim_u64_expr/2,
                  div_dim_u64: &div_dim_u64_expr/2
                }

                case Ops.emit_broadcast_index_u64(
                       "i",
                       bnode.shape,
                       child.shape,
                       bnode.axes,
                       emit_ctx,
                       pst
                     ) do
                  {:ok, ie, pst2} -> {ie, :nd, pst2}
                  {:unsupported, reason} -> throw({:msl_unsupported, reason})
                end
            end

          {%{
             node_id: bnode.id,
             src_id: cid,
             in_idx: in_i,
             type: ctype,
             idx_expr: idx_expr,
             kind: kind
           }, pst}
        end)

      # Build canonical local variable names (never leaking graph node IDs into MSL source!)
      direct_var_map =
        direct_ext_ids
        |> Enum.with_index()
        |> Map.new(fn {eid, idx} -> {eid, "lv#{idx}"} end)

      bcast_var_map =
        bcast_load_specs
        |> Enum.with_index()
        |> Map.new(fn {spec, idx} -> {spec.node_id, "bv#{idx}"} end)

      node_var_map =
        nodes
        |> Enum.with_index()
        |> Map.new(fn {n, idx} -> {n.id, "v#{idx}"} end)

      ref_fn = fn id ->
        cond do
          Map.has_key?(node_var_map, id) -> Map.fetch!(node_var_map, id)
          Map.has_key?(direct_var_map, id) -> Map.fetch!(direct_var_map, id)
          true -> throw({:msl_unsupported, {:unresolved_ref, id}})
        end
      end

      bcast_ref_fn = fn bnode_id -> Map.fetch!(bcast_var_map, bnode_id) end

      ops_ctx = %{
        scope_ids: scope_ids,
        idx_var: "i",
        ref_fn: ref_fn,
        bcast_ref_fn: bcast_ref_fn,
        dim_u64: &dim_u64_expr/2,
        div_dim_u64: &div_dim_u64_expr/2,
        alloc_sym_i64: &alloc_sym_i64_expr/2
      }

      ops_state = %{helpers: MapSet.new(), params: param_state}

      {node_stmts, ops_state} =
        Enum.map_reduce(nodes, ops_state, fn node, st ->
          t_msl = Ops.msl_type!(node.type)
          vname = Map.fetch!(node_var_map, node.id)

          emit_ctx = %{
            ops_ctx
            | dim_u64: fn expr, ost ->
                case dim_u64_expr(expr, ost.params) do
                  {:ok, e, pst} -> {:ok, e, %{ost | params: pst}}
                  err -> err
                end
              end,
              div_dim_u64: fn expr, ost ->
                case div_dim_u64_expr(expr, ost.params) do
                  {:ok, e, pst} -> {:ok, e, %{ost | params: pst}}
                  err -> err
                end
              end,
              alloc_sym_i64: fn expr, ost ->
                case alloc_sym_i64_expr(expr, ost.params) do
                  {:ok, e, pst} -> {:ok, e, %{ost | params: pst}}
                  err -> err
                end
              end
          }

          case Ops.emit_node_expr(node, all_nodes, emit_ctx, st) do
            {:ok, expr, st2} ->
              {"        #{t_msl} #{vname} = #{expr};", st2}

            {:unsupported, reason} ->
              throw({:msl_unsupported, reason})
          end
        end)

      param_state = ops_state.params

      # Build KernelSig args with exact overflow-checked footprints
      {in_args, param_state} =
        Enum.map_reduce(in_ids, param_state, fn eid, pst ->
          node = Map.fetch!(all_nodes, eid)
          build_arg_spec(node, :read, false, total_word_idx, ir.size, pst)
        end)

      {out_args, param_state} =
        Enum.map_reduce(out_ids, param_state, fn oid, pst ->
          node = Map.fetch!(all_nodes, oid)
          build_arg_spec(node, :write, true, total_word_idx, ir.size, pst)
        end)

      all_args = in_args ++ out_args

      # Ensure alias pair (if active) has identical footprint fields
      {all_args, alias_a, alias_b, param_state} =
        case alias_pair do
          nil ->
            {all_args, nil, nil, param_state}

          {aid, oid} ->
            a_idx = Map.fetch!(in_idx_map, aid)
            b_idx = Map.fetch!(out_idx_map, oid)
            unify_alias_footprints(all_args, a_idx, b_idx, ir.size, param_state)
        end

      # Guarantee params_len >= 4 (at least 1 u32 word in JitParams)
      param_state = ensure_nonempty_params(param_state)

      if length(param_state.words) > @max_param_words do
        {:unsupported, :params_overflow}
      else
        sig = %KernelSig{
          args: all_args,
          params_len: length(param_state.words) * 4,
          alias_a: alias_a,
          alias_b: alias_b,
          tg_multiple: 32,
          tg_max: @tg_size,
          grid_stride: true,
          idx32: not has_nd_ops?
        }

        can_vec4? =
          not is_scalar_stage? and
            not has_nd_ops? and
            not Enum.any?(nodes, &(&1.op in [:iota, :eye])) and
            Enum.all?(bcast_load_specs, &(&1.kind in [:scalar, :identity])) and
            Enum.all?(in_ids, fn eid ->
              n = Map.fetch!(all_nodes, eid)

              SymDim.static_eq?(Types.shape_size(n.shape), 1) or
                Types.byte_width(n.type) in [1, 2, 4]
            end) and
            Enum.all?(out_ids, fn oid ->
              Types.byte_width(Map.fetch!(all_nodes, oid).type) in [1, 2, 4]
            end)

        # For ND stages, clamp `n` to the minimum validator-certified capacity across all
        # outputs and full-size inputs, and attach certified capacities to ND broadcast loads.
        n_cap_exprs =
          if has_nd_ops? and not is_scalar_stage? do
            full_in_indices =
              Enum.flat_map(direct_ext_ids, fn eid ->
                if SymDim.static_eq?(Types.shape_size(Map.fetch!(all_nodes, eid).shape), 1) do
                  []
                else
                  [Map.fetch!(in_idx_map, eid)]
                end
              end) ++
                Enum.flat_map(bcast_load_specs, fn spec ->
                  if spec.kind == :identity, do: [spec.in_idx], else: []
                end)

            out_indices = Enum.to_list(nin..(nin + length(out_ids) - 1))

            (out_indices ++ full_in_indices)
            |> Enum.uniq()
            |> Enum.map(&arg_elems_expr(Enum.at(all_args, &1)))
            |> Enum.uniq()
          else
            []
          end

        bcast_load_specs =
          Enum.map(bcast_load_specs, fn spec ->
            if spec.kind == :nd do
              Map.put(spec, :lim_expr, arg_elems_expr(Enum.at(all_args, spec.in_idx)))
            else
              spec
            end
          end)

        nonzero_words = param_state.nonzero_words |> MapSet.to_list() |> Enum.sort()

        source =
          assemble_fused_elem_source(
            ops_state.helpers,
            param_state.words,
            in_ids,
            out_ids,
            all_nodes,
            direct_ext_ids,
            direct_var_map,
            bcast_load_specs,
            bcast_var_map,
            node_stmts,
            node_var_map,
            in_idx_map,
            n_expr,
            n_cap_exprs,
            nonzero_words,
            alias_a,
            alias_b,
            can_vec4?
          )

        entry = "dfm_jit_fused_elem"
        entry_inplace = if alias_a != nil, do: "dfm_jit_fused_elem_inplace", else: nil

        {:ok,
         %{
           source: source,
           entry: entry,
           entry_inplace: entry_inplace,
           sig: sig,
           params_layout: param_state.words,
           grid_spec: {:grid_1d, ir.size},
           tg: {@tg_size, 1, 1},
           meta: %{
             kind: :fused_elem,
             in_ids: in_ids,
             out_ids: out_ids,
             alias_a: alias_a,
             alias_b: alias_b,
             extra_node_bytes: Map.get(ir.attrs, :extra_node_bytes, %{})
           }
         }}
      end
    end
  catch
    :throw, {:msl_unsupported, reason} -> {:unsupported, reason}
  end

  ## `:split_elem` MSL Emission

  defp emit_split_elem(%IR{} = ir) do
    all_nodes = ir.all_nodes
    out_ids = ir.outputs
    src_id = ir.attrs.src
    slice_inputs = ir.attrs.slice_inputs
    slice_key_set = slice_inputs |> Map.keys() |> MapSet.new()
    nodes = inline_external_constants(ir.nodes, out_ids, all_nodes, slice_key_set)
    scope_ids = MapSet.new(nodes, & &1.id)

    # Direct external loads (slice inputs come from arg0; extra inputs come from arg1..)
    slice_ids_ordered =
      nodes
      |> Enum.flat_map(fn n -> if n.op == :broadcast, do: [], else: n.args end)
      |> Enum.filter(&Map.has_key?(slice_inputs, &1))
      |> Enum.uniq()

    direct_extra_ids =
      nodes
      |> Enum.flat_map(fn n -> if n.op == :broadcast, do: [], else: n.args end)
      |> Enum.filter(fn cid ->
        not MapSet.member?(scope_ids, cid) and not Map.has_key?(slice_inputs, cid)
      end)
      |> Enum.uniq()

    Enum.each(direct_extra_ids, fn eid ->
      node = Map.fetch!(all_nodes, eid)
      nsz = Types.shape_size(node.shape)

      unless SymDim.static_eq?(nsz, 1) or nsz == ir.size do
        throw({:msl_unsupported, {:direct_ext_size_mismatch, node.shape, ir.size}})
      end
    end)

    bcast_ext_nodes =
      nodes
      |> Enum.filter(fn
        %{op: :broadcast, args: [cid]} ->
          not MapSet.member?(scope_ids, cid) and
            Map.fetch!(all_nodes, cid).op not in [:constant, :sym_constant]

        _ ->
          false
      end)

    used_extra_ids =
      (direct_extra_ids ++ Enum.map(bcast_ext_nodes, fn %{args: [cid]} -> cid end))
      |> Enum.uniq()

    extra_inputs = order_inputs_by_appearance(nodes, used_extra_ids)
    in_ids = [src_id | extra_inputs]

    with :ok <- check_arg_budget(in_ids, out_ids),
         :ok <- check_supported_types(in_ids ++ out_ids, nodes, all_nodes),
         {:ok, alias_pair} <- resolve_stage_alias(%{ir | inputs: in_ids, nodes: nodes}) do
      dims = Tuple.to_list(ir.shape)
      rows_expr = dims |> Enum.drop(-1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
      src_last = ir.attrs.src_last
      dst_last = ir.attrs.dst_last

      param_state = new_param_state()

      {:ok, rows_u64, param_state} =
        case dim_u64_expr(rows_expr, param_state) do
          {:ok, e, pst} -> {:ok, e, pst}
          {:unsupported, reason} -> throw({:msl_unsupported, reason})
        end

      {:ok, src_last_u64, param_state} =
        case dim_u64_expr(src_last, param_state) do
          {:ok, e, pst} -> {:ok, e, pst}
          {:unsupported, reason} -> throw({:msl_unsupported, reason})
        end

      {:ok, dst_last_u64, param_state} =
        case dim_u64_expr(dst_last, param_state) do
          {:ok, e, pst} -> {:ok, e, pst}
          {:unsupported, reason} -> throw({:msl_unsupported, reason})
        end

      in_idx_map = in_ids |> Enum.with_index() |> Map.new()
      nin = length(in_ids)
      out_idx_map = out_ids |> Enum.with_index(nin) |> Map.new()

      # Precompute slice offset expressions
      {slice_specs, param_state} =
        Enum.map_reduce(slice_ids_ordered, param_state, fn sid, pst ->
          off = Map.fetch!(slice_inputs, sid)

          case dim_u64_expr(off, pst) do
            {:ok, off_e, pst2} -> {%{slice_id: sid, off_expr: off_e}, pst2}
            {:unsupported, reason} -> throw({:msl_unsupported, reason})
          end
        end)

      # Precompute extra broadcast load expressions
      {bcast_load_specs, param_state} =
        Enum.map_reduce(bcast_ext_nodes, param_state, fn bnode, pst ->
          [cid] = bnode.args

          if Map.has_key?(slice_inputs, cid) do
            throw({:msl_unsupported, :broadcast_over_slice_input})
          end

          child = Map.fetch!(all_nodes, cid)
          in_i = Map.fetch!(in_idx_map, cid)

          {idx_expr, kind, pst} =
            cond do
              SymDim.static_eq?(Types.shape_size(child.shape), 1) ->
                {"0ul", :scalar, pst}

              contiguous_identity_broadcast?(child.shape, bnode.shape, bnode.axes) and
                  Types.shape_size(bnode.shape) == ir.size ->
                {"i", :identity, pst}

              true ->
                emit_ctx = %{dim_u64: &dim_u64_expr/2, div_dim_u64: &div_dim_u64_expr/2}

                case Ops.emit_broadcast_index_u64(
                       "i",
                       bnode.shape,
                       child.shape,
                       bnode.axes,
                       emit_ctx,
                       pst
                     ) do
                  {:ok, ie, pst2} -> {ie, :nd, pst2}
                  {:unsupported, reason} -> throw({:msl_unsupported, reason})
                end
            end

          {%{
             node_id: bnode.id,
             src_id: cid,
             in_idx: in_i,
             type: child.type,
             idx_expr: idx_expr,
             kind: kind
           }, pst}
        end)

      slice_var_map =
        slice_specs
        |> Enum.with_index()
        |> Map.new(fn {spec, idx} -> {spec.slice_id, "sv#{idx}"} end)

      direct_var_map =
        direct_extra_ids
        |> Enum.with_index()
        |> Map.new(fn {eid, idx} -> {eid, "lv#{idx}"} end)

      bcast_var_map =
        bcast_load_specs
        |> Enum.with_index()
        |> Map.new(fn {spec, idx} -> {spec.node_id, "bv#{idx}"} end)

      node_var_map =
        nodes
        |> Enum.with_index()
        |> Map.new(fn {n, idx} -> {n.id, "v#{idx}"} end)

      ref_fn = fn id ->
        cond do
          Map.has_key?(node_var_map, id) -> Map.fetch!(node_var_map, id)
          Map.has_key?(slice_var_map, id) -> Map.fetch!(slice_var_map, id)
          Map.has_key?(direct_var_map, id) -> Map.fetch!(direct_var_map, id)
          true -> throw({:msl_unsupported, {:unresolved_split_ref, id}})
        end
      end

      bcast_ref_fn = fn bnode_id -> Map.fetch!(bcast_var_map, bnode_id) end

      ops_ctx = %{
        scope_ids: scope_ids,
        idx_var: "i",
        ref_fn: ref_fn,
        bcast_ref_fn: bcast_ref_fn,
        dim_u64: &dim_u64_expr/2,
        div_dim_u64: &div_dim_u64_expr/2,
        alloc_sym_i64: &alloc_sym_i64_expr/2
      }

      ops_state = %{helpers: MapSet.new(), params: param_state}

      {node_stmts, ops_state} =
        Enum.map_reduce(nodes, ops_state, fn node, st ->
          t_msl = Ops.msl_type!(node.type)
          vname = Map.fetch!(node_var_map, node.id)

          emit_ctx = %{
            ops_ctx
            | dim_u64: fn expr, ost ->
                case dim_u64_expr(expr, ost.params) do
                  {:ok, e, pst} -> {:ok, e, %{ost | params: pst}}
                  err -> err
                end
              end,
              div_dim_u64: fn expr, ost ->
                case div_dim_u64_expr(expr, ost.params) do
                  {:ok, e, pst} -> {:ok, e, %{ost | params: pst}}
                  err -> err
                end
              end,
              alloc_sym_i64: fn expr, ost ->
                case alloc_sym_i64_expr(expr, ost.params) do
                  {:ok, e, pst} -> {:ok, e, %{ost | params: pst}}
                  err -> err
                end
              end
          }

          case Ops.emit_node_expr(node, all_nodes, emit_ctx, st) do
            {:ok, expr, st2} -> {"        #{t_msl} #{vname} = #{expr};", st2}
            {:unsupported, reason} -> throw({:msl_unsupported, reason})
          end
        end)

      param_state = ops_state.params

      # Footprints: src is {rows, src_last}, extras are factored, outputs are {rows, dst_last}
      src_node = Map.fetch!(all_nodes, src_id)

      {src_arg, param_state} =
        build_shape_arg_spec({rows_expr, src_last}, src_node.type, :read, false, param_state)

      {extra_args, param_state} =
        Enum.map_reduce(extra_inputs, param_state, fn eid, pst ->
          node = Map.fetch!(all_nodes, eid)
          build_shape_arg_spec(node.shape, node.type, :read, false, pst)
        end)

      {out_args, param_state} =
        Enum.map_reduce(out_ids, param_state, fn oid, pst ->
          node = Map.fetch!(all_nodes, oid)
          build_shape_arg_spec({rows_expr, dst_last}, node.type, :write, true, pst)
        end)

      all_args = [src_arg | extra_args] ++ out_args

      {all_args, alias_a, alias_b, param_state} =
        case alias_pair do
          nil ->
            {all_args, nil, nil, param_state}

          {aid, oid} ->
            a_idx = Map.fetch!(in_idx_map, aid)
            b_idx = Map.fetch!(out_idx_map, oid)
            unify_alias_footprints(all_args, a_idx, b_idx, ir.size, param_state)
        end

      param_state = ensure_nonempty_params(param_state)

      if length(param_state.words) > @max_param_words do
        {:unsupported, :params_overflow}
      else
        # Use 64-bit indexing (idx32: false) since split_elem indexes `src` (larger than dst) in ulong.
        sig = %KernelSig{
          args: all_args,
          params_len: length(param_state.words) * 4,
          alias_a: alias_a,
          alias_b: alias_b,
          tg_multiple: 32,
          tg_max: @tg_size,
          grid_stride: true,
          idx32: false
        }

        src_cap_expr = arg_elems_expr(Enum.at(all_args, 0))

        full_extra_indices =
          Enum.flat_map(direct_extra_ids, fn eid ->
            if SymDim.static_eq?(Types.shape_size(Map.fetch!(all_nodes, eid).shape), 1) do
              []
            else
              [Map.fetch!(in_idx_map, eid)]
            end
          end) ++
            Enum.flat_map(bcast_load_specs, fn spec ->
              if spec.kind == :identity, do: [spec.in_idx], else: []
            end)

        out_indices = Enum.to_list(nin..(nin + length(out_ids) - 1))

        dst_cap_exprs =
          (out_indices ++ full_extra_indices)
          |> Enum.uniq()
          |> Enum.map(&arg_elems_expr(Enum.at(all_args, &1)))
          |> Enum.uniq()

        bcast_load_specs =
          Enum.map(bcast_load_specs, fn spec ->
            if spec.kind == :nd do
              Map.put(spec, :lim_expr, arg_elems_expr(Enum.at(all_args, spec.in_idx)))
            else
              spec
            end
          end)

        nonzero_words = param_state.nonzero_words |> MapSet.to_list() |> Enum.sort()

        source =
          assemble_split_elem_source(
            ops_state.helpers,
            param_state.words,
            in_ids,
            out_ids,
            all_nodes,
            slice_specs,
            slice_var_map,
            direct_extra_ids,
            direct_var_map,
            bcast_load_specs,
            bcast_var_map,
            node_stmts,
            node_var_map,
            in_idx_map,
            rows_u64,
            src_last_u64,
            dst_last_u64,
            src_cap_expr,
            dst_cap_exprs,
            nonzero_words,
            alias_a,
            alias_b
          )

        entry = "dfm_jit_split_elem"
        entry_inplace = if alias_a != nil, do: "dfm_jit_split_elem_inplace", else: nil

        {:ok,
         %{
           source: source,
           entry: entry,
           entry_inplace: entry_inplace,
           sig: sig,
           params_layout: param_state.words,
           grid_spec: {:grid_1d, ir.size},
           tg: {@tg_size, 1, 1},
           meta: %{
             kind: :split_elem,
             in_ids: in_ids,
             out_ids: out_ids,
             alias_a: alias_a,
             alias_b: alias_b
           }
         }}
      end
    end
  catch
    :throw, {:msl_unsupported, reason} -> {:unsupported, reason}
  end

  ## MSL Source Assembly

  defp assemble_fused_elem_source(
         helpers,
         param_words,
         in_ids,
         out_ids,
         all_nodes,
         direct_ext_ids,
         direct_var_map,
         bcast_load_specs,
         bcast_var_map,
         node_stmts,
         node_var_map,
         in_idx_map,
         n_expr,
         n_cap_exprs,
         nonzero_words,
         alias_a,
         alias_b,
         can_vec4?
       ) do
    prelude = Prelude.emit(helpers)
    params_struct = emit_params_struct(param_words)

    nin = length(in_ids)
    out_alias_slot = if alias_b != nil, do: alias_b - nin, else: nil

    eval_fn =
      if can_vec4? do
        emit_vec4_lane_helper(
          direct_ext_ids,
          direct_var_map,
          bcast_load_specs,
          bcast_var_map,
          out_ids,
          all_nodes,
          node_stmts,
          node_var_map
        )
      else
        ""
      end

    oop_kernel =
      emit_fused_elem_kernel(
        "dfm_jit_fused_elem",
        false,
        in_ids,
        out_ids,
        all_nodes,
        direct_ext_ids,
        direct_var_map,
        bcast_load_specs,
        bcast_var_map,
        node_stmts,
        node_var_map,
        in_idx_map,
        n_expr,
        n_cap_exprs,
        nonzero_words,
        nil,
        nil,
        can_vec4?
      )

    ip_kernel =
      if alias_a != nil do
        "\n" <>
          emit_fused_elem_kernel(
            "dfm_jit_fused_elem_inplace",
            true,
            in_ids,
            out_ids,
            all_nodes,
            direct_ext_ids,
            direct_var_map,
            bcast_load_specs,
            bcast_var_map,
            node_stmts,
            node_var_map,
            in_idx_map,
            n_expr,
            n_cap_exprs,
            nonzero_words,
            alias_a,
            out_alias_slot,
            can_vec4?
          )
      else
        ""
      end

    IO.iodata_to_binary([prelude, "\n", params_struct, "\n", eval_fn, oop_kernel, ip_kernel])
  end

  defp emit_vec4_lane_helper(
         direct_ext_ids,
         direct_var_map,
         bcast_load_specs,
         bcast_var_map,
         out_ids,
         all_nodes,
         node_stmts,
         node_var_map
       ) do
    in_params =
      Enum.map(direct_ext_ids, fn eid ->
        "    #{Ops.msl_type!(Map.fetch!(all_nodes, eid).type)} #{Map.fetch!(direct_var_map, eid)}"
      end) ++
        Enum.map(bcast_load_specs, fn spec ->
          "    #{Ops.msl_type!(spec.type)} #{Map.fetch!(bcast_var_map, spec.node_id)}"
        end)

    out_params =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {oid, j} ->
        "    thread #{Ops.msl_type!(Map.fetch!(all_nodes, oid).type)} &r#{j}"
      end)

    all_params =
      (in_params ++ out_params ++ ["    constant JitParams &p"])
      |> Enum.join(",\n")

    body_stmts =
      Enum.map(node_stmts, fn line ->
        # Re-indent from 8 spaces to 4 spaces
        String.replace_prefix(line, "    ", "")
      end)

    assign_stmts =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {oid, j} ->
        vname =
          if Map.has_key?(node_var_map, oid),
            do: Map.fetch!(node_var_map, oid),
            else: Map.fetch!(direct_var_map, oid)

        "    r#{j} = #{vname};"
      end)

    """
    static inline void dfm_eval_lane(
    #{all_params}
    ) {
        (void)p;
    #{Enum.join(body_stmts ++ assign_stmts, "\n")}
    }

    """
  end

  defp emit_fused_elem_kernel(
         name,
         inplace?,
         in_ids,
         out_ids,
         all_nodes,
         direct_ext_ids,
         direct_var_map,
         bcast_load_specs,
         bcast_var_map,
         node_stmts,
         node_var_map,
         in_idx_map,
         n_expr,
         n_cap_exprs,
         nonzero_words,
         alias_a,
         out_alias_slot,
         can_vec4?
       ) do
    sig_params = emit_kernel_buffer_params(in_ids, out_ids, all_nodes)

    buf_ptr = fn in_i ->
      if inplace? and in_i == alias_a do
        "out#{out_alias_slot}"
      else
        "arg#{in_i}"
      end
    end

    unused_stmt =
      if inplace? do
        "    (void)arg#{alias_a};\n"
      else
        ""
      end

    nonzero_stmt = emit_nonzero_guard(nonzero_words)

    n_decl_block =
      case n_cap_exprs do
        [] ->
          "    const ulong n = #{n_expr};\n"

        caps ->
          clamps = Enum.map(caps, &"    n = min(n, #{&1});\n")
          IO.iodata_to_binary(["    ulong n = #{n_expr};\n" | clamps])
      end

    bcast_lim_decls =
      bcast_load_specs
      |> Enum.with_index()
      |> Enum.flat_map(fn {spec, k} ->
        if spec.kind == :nd do
          ["    const ulong b_lim#{k} = #{spec.lim_expr};\n"]
        else
          []
        end
      end)
      |> IO.iodata_to_binary()

    vec4_block =
      if can_vec4? do
        emit_fused_elem_vec4_fastpath(
          in_ids,
          out_ids,
          all_nodes,
          direct_ext_ids,
          bcast_load_specs,
          in_idx_map,
          buf_ptr,
          inplace?,
          alias_a
        )
      else
        ""
      end

    # Scalar loop: ALWAYS load ALL sources before ANY store!
    direct_loads =
      Enum.map(direct_ext_ids, fn eid ->
        node = Map.fetch!(all_nodes, eid)
        in_i = Map.fetch!(in_idx_map, eid)
        t_msl = Ops.msl_type!(node.type)
        vname = Map.fetch!(direct_var_map, eid)
        ptr = buf_ptr.(in_i)

        if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
          "        #{t_msl} #{vname} = #{ptr}[0ul];"
        else
          "        #{t_msl} #{vname} = #{ptr}[i];"
        end
      end)

    bcast_loads =
      bcast_load_specs
      |> Enum.with_index()
      |> Enum.flat_map(fn {spec, k} ->
        t_msl = Ops.msl_type!(spec.type)
        vname = Map.fetch!(bcast_var_map, spec.node_id)
        ptr = buf_ptr.(spec.in_idx)

        if spec.kind == :nd do
          [
            "        ulong bi#{k} = #{spec.idx_expr};",
            "        if (bi#{k} >= b_lim#{k}) return;",
            "        #{t_msl} #{vname} = #{ptr}[bi#{k}];"
          ]
        else
          ["        #{t_msl} #{vname} = #{ptr}[#{spec.idx_expr}];"]
        end
      end)

    scalar_compute_and_stores =
      if can_vec4? do
        out_decls =
          out_ids
          |> Enum.with_index()
          |> Enum.map(fn {oid, j} ->
            "        #{Ops.msl_type!(Map.fetch!(all_nodes, oid).type)} r#{j};"
          end)

        call_args =
          (Enum.map(direct_ext_ids, &Map.fetch!(direct_var_map, &1)) ++
             Enum.map(bcast_load_specs, &Map.fetch!(bcast_var_map, &1.node_id)) ++
             Enum.map(0..(length(out_ids) - 1), &"r#{&1}") ++
             ["p"])
          |> Enum.join(", ")

        stores =
          out_ids
          |> Enum.with_index()
          |> Enum.map(fn {_oid, j} -> "        out#{j}[i] = r#{j};" end)

        out_decls ++ ["        dfm_eval_lane(#{call_args});"] ++ stores
      else
        stores =
          out_ids
          |> Enum.with_index()
          |> Enum.map(fn {oid, j} ->
            vname =
              if Map.has_key?(node_var_map, oid),
                do: Map.fetch!(node_var_map, oid),
                else: Map.fetch!(direct_var_map, oid)

            "        out#{j}[i] = #{vname};"
          end)

        node_stmts ++ stores
      end

    """
    kernel void #{name}(
    #{sig_params}
    ) {
        (void)p;
    #{unused_stmt}#{nonzero_stmt}#{n_decl_block}#{bcast_lim_decls}#{vec4_block}    for (ulong i = ulong(gid); i < n; i += ulong(gsz)) {
    #{Enum.join(direct_loads ++ bcast_loads ++ scalar_compute_and_stores, "\n")}
        }
    }
    """
  end

  defp emit_fused_elem_vec4_fastpath(
         in_ids,
         out_ids,
         all_nodes,
         direct_ext_ids,
         bcast_load_specs,
         in_idx_map,
         buf_ptr,
         inplace?,
         alias_a
       ) do
    # Uniform alignment checks on every active non-scalar buffer
    in_checks =
      in_ids
      |> Enum.with_index()
      |> Enum.flat_map(fn {eid, idx} ->
        node = Map.fetch!(all_nodes, eid)

        if (inplace? and idx == alias_a) or SymDim.static_eq?(Types.shape_size(node.shape), 1) do
          []
        else
          mask = Types.byte_width(node.type) * 4 - 1
          ["((ulong(arg#{idx}) & #{mask}ul) == 0ul)"]
        end
      end)

    out_checks =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {oid, j} ->
        mask = Types.byte_width(Map.fetch!(all_nodes, oid).type) * 4 - 1
        "((ulong(out#{j}) & #{mask}ul) == 0ul)"
      end)

    cond_str = Enum.join(["((n & 3ul) == 0ul)" | in_checks ++ out_checks], " && ")

    # Pre-cast non-scalar buffer pointers to vec<T, 4>*
    in_ptrs =
      in_ids
      |> Enum.with_index()
      |> Enum.flat_map(fn {eid, idx} ->
        node = Map.fetch!(all_nodes, eid)

        if (inplace? and idx == alias_a) or SymDim.static_eq?(Types.shape_size(node.shape), 1) do
          []
        else
          t = Ops.msl_type!(node.type)

          [
            "        const device vec<#{t}, 4> *arg#{idx}_v = reinterpret_cast<const device vec<#{t}, 4> *>(arg#{idx});"
          ]
        end
      end)

    out_ptrs =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {oid, j} ->
        t = Ops.msl_type!(Map.fetch!(all_nodes, oid).type)

        "        device vec<#{t}, 4> *out#{j}_v = reinterpret_cast<device vec<#{t}, 4> *>(out#{j});"
      end)

    vec_ptr = fn in_i ->
      "#{buf_ptr.(in_i)}_v"
    end

    # Load all external inputs (vec<T, 4> or scalar) BEFORE any output store
    direct_vloads =
      direct_ext_ids
      |> Enum.with_index()
      |> Enum.map(fn {eid, k} ->
        node = Map.fetch!(all_nodes, eid)
        in_i = Map.fetch!(in_idx_map, eid)
        t = Ops.msl_type!(node.type)

        if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
          {"            #{t} dv#{k} = #{buf_ptr.(in_i)}[0ul];", "dv#{k}"}
        else
          {"            vec<#{t}, 4> dv#{k} = #{vec_ptr.(in_i)}[i4];", "dv#{k}[lane]"}
        end
      end)

    bcast_vloads =
      bcast_load_specs
      |> Enum.with_index()
      |> Enum.map(fn {spec, k} ->
        t = Ops.msl_type!(spec.type)

        if spec.kind == :scalar do
          {"            #{t} bv#{k} = #{buf_ptr.(spec.in_idx)}[0ul];", "bv#{k}"}
        else
          {"            vec<#{t}, 4> bv#{k} = #{vec_ptr.(spec.in_idx)}[i4];", "bv#{k}[lane]"}
        end
      end)

    out_vdecls =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {oid, j} ->
        t = Ops.msl_type!(Map.fetch!(all_nodes, oid).type)
        "            vec<#{t}, 4> ov#{j};"
      end)

    lane_out_decls =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {oid, j} ->
        t = Ops.msl_type!(Map.fetch!(all_nodes, oid).type)
        "                #{t} r#{j};"
      end)

    lane_args =
      (Enum.map(direct_vloads, &elem(&1, 1)) ++
         Enum.map(bcast_vloads, &elem(&1, 1)) ++
         Enum.map(0..(length(out_ids) - 1), &"r#{&1}") ++
         ["p"])
      |> Enum.join(", ")

    lane_assigns =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {_oid, j} -> "                ov#{j}[lane] = r#{j};" end)

    out_vstores =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {_oid, j} -> "            out#{j}_v[i4] = ov#{j};" end)

    """
        if (#{cond_str}) {
            const ulong n4 = n >> 2u;
    #{Enum.join(in_ptrs ++ out_ptrs, "\n")}
            for (ulong i4 = ulong(gid); i4 < n4; i4 += ulong(gsz)) {
    #{Enum.join(Enum.map(direct_vloads, &elem(&1, 0)) ++ Enum.map(bcast_vloads, &elem(&1, 0)) ++ out_vdecls, "\n")}
                for (uint lane = 0u; lane < 4u; lane++) {
    #{Enum.join(lane_out_decls, "\n")}
                    dfm_eval_lane(#{lane_args});
    #{Enum.join(lane_assigns, "\n")}
                }
    #{Enum.join(out_vstores, "\n")}
            }
            return;
        }
    """
  end

  defp assemble_split_elem_source(
         helpers,
         param_words,
         in_ids,
         out_ids,
         all_nodes,
         slice_specs,
         slice_var_map,
         direct_extra_ids,
         direct_var_map,
         bcast_load_specs,
         bcast_var_map,
         node_stmts,
         node_var_map,
         in_idx_map,
         rows_u64,
         src_last_u64,
         dst_last_u64,
         src_cap_expr,
         dst_cap_exprs,
         nonzero_words,
         alias_a,
         alias_b
       ) do
    prelude = Prelude.emit(helpers)
    params_struct = emit_params_struct(param_words)
    nin = length(in_ids)
    out_alias_slot = if alias_b != nil, do: alias_b - nin, else: nil

    oop_kernel =
      emit_split_elem_kernel(
        "dfm_jit_split_elem",
        false,
        in_ids,
        out_ids,
        all_nodes,
        slice_specs,
        slice_var_map,
        direct_extra_ids,
        direct_var_map,
        bcast_load_specs,
        bcast_var_map,
        node_stmts,
        node_var_map,
        in_idx_map,
        rows_u64,
        src_last_u64,
        dst_last_u64,
        src_cap_expr,
        dst_cap_exprs,
        nonzero_words,
        nil,
        nil
      )

    ip_kernel =
      if alias_a != nil do
        "\n" <>
          emit_split_elem_kernel(
            "dfm_jit_split_elem_inplace",
            true,
            in_ids,
            out_ids,
            all_nodes,
            slice_specs,
            slice_var_map,
            direct_extra_ids,
            direct_var_map,
            bcast_load_specs,
            bcast_var_map,
            node_stmts,
            node_var_map,
            in_idx_map,
            rows_u64,
            src_last_u64,
            dst_last_u64,
            src_cap_expr,
            dst_cap_exprs,
            nonzero_words,
            alias_a,
            out_alias_slot
          )
      else
        ""
      end

    IO.iodata_to_binary([prelude, "\n", params_struct, "\n", oop_kernel, ip_kernel])
  end

  defp emit_split_elem_kernel(
         name,
         inplace?,
         in_ids,
         out_ids,
         all_nodes,
         slice_specs,
         slice_var_map,
         direct_extra_ids,
         direct_var_map,
         bcast_load_specs,
         bcast_var_map,
         node_stmts,
         node_var_map,
         in_idx_map,
         rows_u64,
         src_last_u64,
         dst_last_u64,
         src_cap_expr,
         dst_cap_exprs,
         nonzero_words,
         alias_a,
         out_alias_slot
       ) do
    sig_params = emit_kernel_buffer_params(in_ids, out_ids, all_nodes)
    src_t = Ops.msl_type!(Map.fetch!(all_nodes, hd(in_ids)).type)

    buf_ptr = fn in_i ->
      if inplace? and in_i == alias_a, do: "out#{out_alias_slot}", else: "arg#{in_i}"
    end

    unused_stmt = if inplace?, do: "    (void)arg#{alias_a};\n", else: ""
    nonzero_stmt = emit_nonzero_guard(nonzero_words)

    [first_dst_cap | rest_dst_caps] = dst_cap_exprs

    dst_lim_block =
      IO.iodata_to_binary([
        "    ulong dst_lim = #{first_dst_cap};\n"
        | Enum.map(rest_dst_caps, &"    dst_lim = min(dst_lim, #{&1});\n")
      ])

    slice_guard_block =
      slice_specs
      |> Enum.with_index()
      |> Enum.map(fn {spec, k} ->
        "    const ulong soff#{k} = #{spec.off_expr};\n" <>
          "    if (soff#{k} > src_last || dst_last > src_last - soff#{k}) return;\n"
      end)
      |> IO.iodata_to_binary()

    bcast_lim_decls =
      bcast_load_specs
      |> Enum.with_index()
      |> Enum.flat_map(fn {spec, k} ->
        if spec.kind == :nd do
          ["    const ulong b_lim#{k} = #{spec.lim_expr};\n"]
        else
          []
        end
      end)
      |> IO.iodata_to_binary()

    slice_loads =
      slice_specs
      |> Enum.with_index()
      |> Enum.map(fn {spec, k} ->
        vname = Map.fetch!(slice_var_map, spec.slice_id)
        "        #{src_t} #{vname} = arg0[sbase + soff#{k}];"
      end)

    extra_loads =
      Enum.map(direct_extra_ids, fn eid ->
        node = Map.fetch!(all_nodes, eid)
        in_i = Map.fetch!(in_idx_map, eid)
        t_msl = Ops.msl_type!(node.type)
        vname = Map.fetch!(direct_var_map, eid)
        ptr = buf_ptr.(in_i)

        if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
          "        #{t_msl} #{vname} = #{ptr}[0ul];"
        else
          "        #{t_msl} #{vname} = #{ptr}[i];"
        end
      end)

    bcast_loads =
      bcast_load_specs
      |> Enum.with_index()
      |> Enum.flat_map(fn {spec, k} ->
        t_msl = Ops.msl_type!(spec.type)
        vname = Map.fetch!(bcast_var_map, spec.node_id)
        ptr = buf_ptr.(spec.in_idx)

        if spec.kind == :nd do
          [
            "        ulong bi#{k} = #{spec.idx_expr};",
            "        if (bi#{k} >= b_lim#{k}) return;",
            "        #{t_msl} #{vname} = #{ptr}[bi#{k}];"
          ]
        else
          ["        #{t_msl} #{vname} = #{ptr}[#{spec.idx_expr}];"]
        end
      end)

    stores =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {oid, j} ->
        vname = Map.fetch!(node_var_map, oid)
        "        out#{j}[i] = #{vname};"
      end)

    """
    kernel void #{name}(
    #{sig_params}
    ) {
        (void)p;
    #{unused_stmt}#{nonzero_stmt}    const ulong rows = #{rows_u64};
        const ulong src_last = #{src_last_u64};
        const ulong dst_last = #{dst_last_u64};
        if (rows == 0ul || src_last == 0ul || dst_last == 0ul) return;
        const ulong src_lim = #{src_cap_expr};
    #{dst_lim_block}    if (rows > src_lim / src_last || rows > dst_lim / dst_last) return;
    #{slice_guard_block}#{bcast_lim_decls}    const ulong n = rows * dst_last;
        for (ulong i = ulong(gid); i < n; i += ulong(gsz)) {
            ulong row = i / dst_last;
            ulong col = i - row * dst_last;
            ulong sbase = row * src_last + col;
    #{Enum.join(slice_loads ++ extra_loads ++ bcast_loads ++ node_stmts ++ stores, "\n")}
        }
    }
    """
  end

  defp emit_params_struct(param_words) do
    fields =
      param_words
      |> Enum.with_index()
      |> Enum.map(fn {_w, idx} -> "    uint w#{idx};" end)

    """
    struct JitParams {
    #{Enum.join(fields, "\n")}
    };
    """
  end

  defp emit_kernel_buffer_params(in_ids, out_ids, all_nodes) do
    nin = length(in_ids)
    nout = length(out_ids)

    in_params =
      in_ids
      |> Enum.with_index()
      |> Enum.map(fn {eid, idx} ->
        t = Ops.msl_type!(Map.fetch!(all_nodes, eid).type)
        "    const device #{t} *arg#{idx} [[buffer(#{idx})]]"
      end)

    out_params =
      out_ids
      |> Enum.with_index()
      |> Enum.map(fn {oid, j} ->
        t = Ops.msl_type!(Map.fetch!(all_nodes, oid).type)
        "    device #{t} *out#{j} [[buffer(#{nin + j})]]"
      end)

    tail = [
      "    constant JitParams &p [[buffer(#{nin + nout})]]",
      "    uint gid [[thread_position_in_grid]]",
      "    uint gsz [[threads_per_grid]]"
    ]

    Enum.join(in_params ++ out_params ++ tail, ",\n")
  end

  ## Param Word & Footprint Management

  defp new_param_state, do: %{words: [], index: %{}, nonzero_words: MapSet.new()}

  defp ensure_nonempty_params(%{words: []} = pst) do
    %{pst | words: [{:const_u32, 0}], index: %{{:const_u32, 0} => 0}}
  end

  defp ensure_nonempty_params(pst), do: pst

  defp alloc_word(spec, %{words: words, index: index} = pst) do
    case Map.fetch(index, spec) do
      {:ok, idx} ->
        {:ok, idx, pst}

      :error ->
        idx = length(words)

        if idx >= @max_param_words do
          {:unsupported, :params_overflow}
        else
          {:ok, idx, %{pst | words: words ++ [spec], index: Map.put(index, spec, idx)}}
        end
    end
  end

  defp alloc_dim_word(expr, pst), do: alloc_word({:dim, expr}, pst)

  defp dim_u64_expr(expr, pst) do
    if SymDim.static_int?(expr) do
      if expr >= 0 do
        {:ok, "#{expr}ul", pst}
      else
        {:unsupported, {:negative_static_dim, expr}}
      end
    else
      with {:ok, idx, pst} <- alloc_dim_word(expr, pst) do
        {:ok, "ulong(p.w#{idx})", pst}
      end
    end
  end

  defp div_dim_u64_expr(expr, pst) do
    if SymDim.static_int?(expr) do
      if expr > 0 do
        {:ok, "#{expr}ul", pst}
      else
        {:unsupported, {:non_positive_static_divisor, expr}}
      end
    else
      with {:ok, idx, pst} <- alloc_dim_word(expr, pst) do
        pst = %{pst | nonzero_words: MapSet.put(pst.nonzero_words, idx)}
        {:ok, "ulong(p.w#{idx})", pst}
      end
    end
  end

  defp emit_nonzero_guard([]), do: ""

  defp emit_nonzero_guard(word_idxs) do
    cond_str = Enum.map_join(word_idxs, " || ", &"p.w#{&1} == 0u")
    "    if (#{cond_str}) return;\n"
  end

  defp arg_elems_expr(%Arg{const_elems: c, dyn_words: []}), do: "#{c}ul"

  defp arg_elems_expr(%Arg{const_elems: 1, dyn_words: ws}) do
    Enum.map_join(ws, " * ", &"ulong(p.w#{&1})")
  end

  defp arg_elems_expr(%Arg{const_elems: c, dyn_words: ws}) do
    ["#{c}ul" | Enum.map(ws, &"ulong(p.w#{&1})")] |> Enum.join(" * ")
  end

  defp alloc_sym_i64_expr(expr, pst) do
    with {:ok, lo_idx, pst} <- alloc_word({:sym_i64_lo, expr}, pst),
         {:ok, hi_idx, pst} <- alloc_word({:sym_i64_hi, expr}, pst) do
      msl =
        "as_type<int64_t>((uint64_t(p.w#{hi_idx}) << 32u) | uint64_t(p.w#{lo_idx}))"

      {:ok, msl, pst}
    end
  end

  defp build_arg_spec(node, access, full_write?, total_word_idx, stage_size, pst) do
    eb = Types.byte_width(node.type)
    node_size = Types.shape_size(node.shape)

    cond do
      SymDim.static_eq?(node_size, 1) ->
        {%Arg{
           access: access,
           full_write: full_write?,
           elem_bytes: eb,
           const_elems: 1,
           align: eb,
           dyn_words: []
         }, pst}

      total_word_idx != nil and node_size == stage_size ->
        {%Arg{
           access: access,
           full_write: full_write?,
           elem_bytes: eb,
           const_elems: 1,
           align: eb,
           dyn_words: [total_word_idx]
         }, pst}

      true ->
        build_shape_arg_spec(node.shape, node.type, access, full_write?, pst)
    end
  end

  defp build_shape_arg_spec(shape, type, access, full_write?, pst) do
    eb = Types.byte_width(type)
    dims = Tuple.to_list(shape)
    total = Types.shape_size(shape)

    cond do
      SymDim.static_eq?(total, 0) ->
        throw({:msl_unsupported, :zero_size_arg})

      SymDim.static_int?(total) ->
        {%Arg{
           access: access,
           full_write: full_write?,
           elem_bytes: eb,
           const_elems: total,
           align: eb,
           dyn_words: []
         }, pst}

      true ->
        {static_prod, sym_axes} =
          Enum.reduce(dims, {1, []}, fn d, {sp, sa} ->
            if SymDim.static_int?(d), do: {sp * d, sa}, else: {sp, [d | sa]}
          end)

        sym_axes = Enum.reverse(sym_axes)

        if length(sym_axes) <= 4 and static_prod >= 1 do
          {w_idxs, pst} =
            Enum.map_reduce(sym_axes, pst, fn d, acc ->
              case alloc_dim_word(d, acc) do
                {:ok, idx, acc2} -> {idx, acc2}
                {:unsupported, reason} -> throw({:msl_unsupported, reason})
              end
            end)

          {%Arg{
             access: access,
             full_write: full_write?,
             elem_bytes: eb,
             const_elems: static_prod,
             align: eb,
             dyn_words: Enum.sort(w_idxs)
           }, pst}
        else
          case alloc_dim_word(total, pst) do
            {:ok, w_tot, pst2} ->
              {%Arg{
                 access: access,
                 full_write: full_write?,
                 elem_bytes: eb,
                 const_elems: 1,
                 align: eb,
                 dyn_words: [w_tot]
               }, pst2}

            {:unsupported, reason} ->
              throw({:msl_unsupported, reason})
          end
        end
    end
  end

  defp unify_alias_footprints(all_args, a_idx, b_idx, stage_size, pst) do
    aa = Enum.at(all_args, a_idx)
    ab = Enum.at(all_args, b_idx)

    if aa.const_elems == ab.const_elems and aa.dyn_words == ab.dyn_words do
      {all_args, a_idx, b_idx, pst}
    else
      case alloc_dim_word(stage_size, pst) do
        {:ok, w_tot, pst2} ->
          updated =
            all_args
            |> List.update_at(a_idx, &%{&1 | const_elems: 1, dyn_words: [w_tot]})
            |> List.update_at(b_idx, &%{&1 | const_elems: 1, dyn_words: [w_tot]})

          {updated, a_idx, b_idx, pst2}

        {:unsupported, reason} ->
          throw({:msl_unsupported, reason})
      end
    end
  end

  ## Graph Analysis Helpers

  defp check_arg_budget(in_ids, out_ids) do
    if length(in_ids) + length(out_ids) <= @max_args and out_ids != [] do
      :ok
    else
      {:unsupported, :arg_budget_exceeded}
    end
  end

  defp check_supported_types(ext_ids, nodes, all_nodes) do
    ext_ok? = Enum.all?(ext_ids, &Ops.supported_type?(Map.fetch!(all_nodes, &1).type))
    nodes_ok? = Enum.all?(nodes, &Ops.supported_type?(&1.type))

    if ext_ok? and nodes_ok? do
      :ok
    else
      {:unsupported, :unsupported_dtype}
    end
  end

  defp has_nd_index_ops?(nodes, all_nodes, scope_ids, stage_size) do
    Enum.any?(nodes, fn node ->
      case node.op do
        :eye ->
          true

        :iota ->
          node.axis != nil

        :broadcast ->
          [cid] = node.args
          child = Map.fetch!(all_nodes, cid)

          not MapSet.member?(scope_ids, cid) and
            child.op not in [:constant, :sym_constant] and
            not SymDim.static_eq?(Types.shape_size(child.shape), 1) and
            not (contiguous_identity_broadcast?(child.shape, node.shape, node.axes) and
                   Types.shape_size(node.shape) == stage_size)

        _ ->
          false
      end
    end)
  end

  defp collect_external_loads(nodes, out_ids, scope_ids, all_nodes, _stage_size) do
    direct_from_nodes =
      nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))

    direct_from_outs = Enum.reject(out_ids, &MapSet.member?(scope_ids, &1))

    direct_ext = Enum.uniq(direct_from_nodes ++ direct_from_outs)

    bcast_ext =
      Enum.filter(nodes, fn
        %{op: :broadcast, args: [cid]} ->
          not MapSet.member?(scope_ids, cid) and
            Map.fetch!(all_nodes, cid).op not in [:constant, :sym_constant]

        _ ->
          false
      end)

    {direct_ext, bcast_ext}
  end

  defp order_inputs_by_appearance(nodes, inputs) do
    in_set = MapSet.new(inputs)

    seen =
      nodes
      |> Enum.flat_map(& &1.args)
      |> Enum.filter(&MapSet.member?(in_set, &1))
      |> Enum.uniq()

    seen ++ (inputs -- seen)
  end

  defp contiguous_identity_broadcast?(src_shape, out_shape, axes) do
    if Types.shape_size(src_shape) == Types.shape_size(out_shape) do
      src_dims = Tuple.to_list(src_shape)
      out_dims = Tuple.to_list(out_shape)

      non_unit_axes =
        src_dims
        |> Enum.zip(axes)
        |> Enum.flat_map(fn {d, ax} ->
          if SymDim.static_eq?(d, 1), do: [], else: [{d, ax}]
        end)

      {ok?, _prev} =
        Enum.reduce(non_unit_axes, {true, -1}, fn {d, ax}, {acc, prev} ->
          out_d = Enum.at(out_dims, ax)
          {acc and ax > prev and out_d == d, ax}
        end)

      ok?
    else
      false
    end
  end
end
