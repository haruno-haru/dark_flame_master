defmodule DarkFlameMaster.Graph.Partition do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  @barrier_ops GraphOps.barrier_ops()
  @reduce_ops GraphOps.reduce_ops()
  @arg_reduce_ops GraphOps.arg_reduce_ops()
  @window_reduce_ops GraphOps.window_reduce_ops()
  @window_scatter_ops GraphOps.window_scatter_ops()
  @sort_ops GraphOps.sort_ops()

  @doc false
  def build_fused_stages(nodes, order, inputs, outputs, target, opts, optimize_sub_fn) do
    input_ids = MapSet.new(inputs, & &1.node_id)
    output_ids = MapSet.new(outputs, & &1.node_id)

    # Seed materialized nodes: inputs, outputs, barrier ops, children of barrier ops,
    # and non-constant children of non-trivial broadcasts.
    materialized =
      Enum.reduce(order, MapSet.union(input_ids, output_ids), fn nid, acc ->
        node = Map.fetch!(nodes, nid)

        cond do
          node.op in @barrier_ops ->
            acc = MapSet.put(acc, nid)
            Enum.reduce(node.args, acc, &MapSet.put(&2, &1))

          node.op == :broadcast ->
            [cid] = node.args
            child = Map.fetch!(nodes, cid)

            if child.op in [:constant, :sym_constant] do
              acc
            else
              MapSet.put(acc, cid)
            end

          true ->
            acc
        end
      end)

    # Fixpoint: materialize any non-trivial fusable node shared across two distinct fused roots
    materialized = materialize_shared_fusable(nodes, order, input_ids, materialized)

    # Emit stages in topological order for every non-input materialized node
    {stages_rev, _stage_idx} =
      Enum.reduce(order, {[], 0}, fn nid, {acc, idx} ->
        node = Map.fetch!(nodes, nid)

        cond do
          not MapSet.member?(materialized, nid) or MapSet.member?(input_ids, nid) ->
            {acc, idx}

          node.op in [
            :custom_kernel,
            :eigh,
            :svd,
            :lu,
            :qr,
            :top_k,
            :quant_quantize,
            :cond,
            :while,
            :io_call,
            :runtime_call
          ] and
              node.output_index != 0 ->
            # Secondary outputs of a multi-output op are produced by output_index 0's stage.
            {acc, idx}

          true ->
            stage = build_stage(idx, nid, nodes, materialized, target, opts, optimize_sub_fn)
            {[stage | acc], idx + 1}
        end
      end)

    stages = Enum.reverse(stages_rev)

    temp_buffers =
      order
      |> Enum.filter(fn nid ->
        MapSet.member?(materialized, nid) and
          not MapSet.member?(input_ids, nid) and
          not MapSet.member?(output_ids, nid)
      end)
      |> Enum.map(fn nid ->
        node = Map.fetch!(nodes, nid)

        %{
          node_id: nid,
          shape: node.shape,
          type: node.type,
          size: Types.shape_size(node.shape),
          bytes: Types.byte_size(node.shape, node.type)
        }
      end)

    {stages, temp_buffers}
  end

  defp build_subgraph_ir(sub, nodes, target, opts, optimize_sub_fn) do
    sub_inputs =
      Enum.map(sub.external_ids, fn nid ->
        node = Map.fetch!(nodes, nid)
        %{node_id: nid, shape: node.shape, type: node.type}
      end)

    sub_outputs =
      sub.output_ids
      |> Enum.with_index()
      |> Enum.map(fn {nid, slot} ->
        node = Map.fetch!(nodes, nid)

        %{
          slot: slot,
          node_id: nid,
          shape: node.shape,
          type: node.type,
          size: Types.shape_size(node.shape),
          bytes: Types.byte_size(node.shape, node.type)
        }
      end)

    {stages, temp_buffers} =
      build_fused_stages(nodes, sub.order, sub_inputs, sub_outputs, target, opts, optimize_sub_fn)

    {stages, temp_buffers} =
      optimize_sub_fn.(stages, nodes, sub_inputs, temp_buffers, sub_outputs, target, opts)

    sub_order_set = MapSet.new(sub.order)

    owned_out_buffers =
      for o <- Enum.uniq_by(sub_outputs, & &1.node_id),
          MapSet.member?(sub_order_set, o.node_id) do
        %{node_id: o.node_id, shape: o.shape, type: o.type, size: o.size, bytes: o.bytes}
      end

    local_buffers =
      (temp_buffers ++ owned_out_buffers)
      |> Enum.uniq_by(& &1.node_id)

    sub_ir = %{
      stages: stages,
      local_buffers: local_buffers,
      output_ids: sub.output_ids,
      external_ids: sub.external_ids
    }

    case Map.get(sub, :domain_guards, []) do
      [] -> sub_ir
      guards -> Map.put(sub_ir, :domain_guards, guards)
    end
  end

  defp materialize_shared_fusable(nodes, order, input_ids, materialized) do
    fusable_roots =
      Enum.filter(order, fn nid ->
        MapSet.member?(materialized, nid) and
          not MapSet.member?(input_ids, nid) and
          Map.fetch!(nodes, nid).op not in @barrier_ops
      end)

    usage_counts =
      Enum.reduce(fusable_roots, %{}, fn root_id, counts ->
        scope = collect_fused_scope(root_id, nodes, materialized, MapSet.new())

        Enum.reduce(scope, counts, fn nid, c ->
          if nid == root_id do
            c
          else
            node = Map.fetch!(nodes, nid)

            if node.op in [:constant, :sym_constant, :iota, :eye] do
              c
            else
              Map.update(c, nid, 1, &(&1 + 1))
            end
          end
        end)
      end)

    newly_materialized =
      for {nid, count} <- usage_counts, count > 1, into: MapSet.new(), do: nid

    if MapSet.size(newly_materialized) == 0 do
      materialized
    else
      # Materialize ONLY the highest topological-ID shared frontier node per step so that
      # unshared linear chains feeding into a single shared node stay fused instead of splitting.
      frontier = Enum.max(newly_materialized)

      materialize_shared_fusable(
        nodes,
        order,
        input_ids,
        MapSet.put(materialized, frontier)
      )
    end
  end

  defp collect_fused_scope(nid, nodes, materialized, visited) do
    node = Map.fetch!(nodes, nid)

    Enum.reduce(node.args, MapSet.put(visited, nid), fn cid, acc ->
      cond do
        MapSet.member?(acc, cid) -> acc
        MapSet.member?(materialized, cid) -> acc
        true -> collect_fused_scope(cid, nodes, materialized, acc)
      end
    end)
  end

  defp build_stage(stage_id, nid, nodes, materialized, target, opts, optimize_sub_fn) do
    node = Map.fetch!(nodes, nid)

    case node.op do
      :cond ->
        clauses =
          Enum.map(node.clauses, fn c ->
            %{
              pred_sub: build_subgraph_ir(c.pred_sub, nodes, target, opts, optimize_sub_fn),
              branch_sub: build_subgraph_ir(c.branch_sub, nodes, target, opts, optimize_sub_fn)
            }
          end)

        else_sub = build_subgraph_ir(node.else_sub, nodes, target, opts, optimize_sub_fn)

        {:cond,
         %{
           id: stage_id,
           out_node: nid,
           outputs: node.output_ids,
           inputs: node.args,
           clauses: clauses,
           else_sub: else_sub
         }}

      :while ->
        cond_sub = build_subgraph_ir(node.cond_sub, nodes, target, opts, optimize_sub_fn)
        body_sub = build_subgraph_ir(node.body_sub, nodes, target, opts, optimize_sub_fn)

        state_buffers =
          Enum.map(node.state_ids, fn sid ->
            sn = Map.fetch!(nodes, sid)

            %{
              node_id: sid,
              shape: sn.shape,
              type: sn.type,
              size: Types.shape_size(sn.shape),
              bytes: Types.byte_size(sn.shape, sn.type)
            }
          end)

        {:while,
         %{
           id: stage_id,
           out_node: nid,
           outputs: node.output_ids,
           inputs: node.args,
           init_ids: node.init_ids,
           state_ids: node.state_ids,
           state_buffers: state_buffers,
           cond_sub: cond_sub,
           body_sub: body_sub
         }}

      op when op in @reduce_ops ->
        [src_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:reduce,
         %{
           id: stage_id,
           out_node: nid,
           op: op,
           input: src_id,
           input_shape: src.shape,
           input_type: src.type,
           axes: node.axes,
           keep_axes: node.keep_axes,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      op when op in @arg_reduce_ops ->
        [src_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:arg_reduce,
         %{
           id: stage_id,
           out_node: nid,
           op: op,
           input: src_id,
           input_shape: src.shape,
           input_type: src.type,
           axes: node.axes,
           keep_axes: node.keep_axes,
           tie_break: node.tie_break,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :custom_reduce ->
        [src_id, acc_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:custom_reduce,
         %{
           id: stage_id,
           out_node: nid,
           input: src_id,
           acc: acc_id,
           input_shape: src.shape,
           axes: node.axes,
           keep_axes: node.keep_axes,
           reducer: node.reducer,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      op when op in @window_reduce_ops ->
        [src_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:window_reduce,
         %{
           id: stage_id,
           out_node: nid,
           op: op,
           input: src_id,
           input_shape: src.shape,
           input_type: src.type,
           window_dims: node.window_dims,
           strides: node.strides,
           padding: node.padding,
           window_dilations: node.window_dilations,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :custom_window_reduce ->
        [src_id, acc_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:custom_window_reduce,
         %{
           id: stage_id,
           out_node: nid,
           input: src_id,
           acc: acc_id,
           input_shape: src.shape,
           window_dims: node.window_dims,
           strides: node.strides,
           padding: node.padding,
           window_dilations: node.window_dilations,
           reducer: node.reducer,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      op when op in @window_scatter_ops ->
        [src_id, grad_id, init_id] = node.args
        src = Map.fetch!(nodes, src_id)
        grad = Map.fetch!(nodes, grad_id)

        {:window_scatter,
         %{
           id: stage_id,
           out_node: nid,
           op: op,
           input: src_id,
           source: grad_id,
           init_value: init_id,
           input_shape: src.shape,
           input_type: src.type,
           source_shape: grad.shape,
           window_dims: node.window_dims,
           strides: node.strides,
           padding: node.padding,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      op when op in @sort_ops ->
        [src_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:sort,
         %{
           id: stage_id,
           out_node: nid,
           op: op,
           input: src_id,
           input_shape: src.shape,
           input_type: src.type,
           axis: node.axis,
           direction: node.direction,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :cumulative_scan ->
        [src_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:cumulative_scan,
         %{
           id: stage_id,
           out_node: nid,
           scan_op: node.scan_op,
           input: src_id,
           input_shape: src.shape,
           input_type: src.type,
           axis: node.axis,
           reverse: node.reverse,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :conv ->
        [iid, kid] = node.args
        inp = Map.fetch!(nodes, iid)
        ker = Map.fetch!(nodes, kid)

        {:conv,
         %{
           id: stage_id,
           out_node: nid,
           input: iid,
           kernel: kid,
           input_shape: inp.shape,
           kernel_shape: ker.shape,
           input_type: inp.type,
           kernel_type: ker.type,
           strides: node.strides,
           padding: node.padding,
           input_dilation: node.input_dilation,
           kernel_dilation: node.kernel_dilation,
           feature_group_size: node.feature_group_size,
           batch_group_size: node.batch_group_size,
           input_permutation: node.input_permutation,
           kernel_permutation: node.kernel_permutation,
           output_permutation: node.output_permutation,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :triangular_solve ->
        [aid, bid] = node.args
        a_node = Map.fetch!(nodes, aid)
        b_node = Map.fetch!(nodes, bid)

        {:triangular_solve,
         %{
           id: stage_id,
           out_node: nid,
           a: aid,
           b: bid,
           a_shape: a_node.shape,
           b_shape: b_node.shape,
           lower: node.lower,
           left_side: node.left_side,
           transform_a: node.transform_a,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      op when op in [:fft, :ifft] ->
        [cid] = node.args
        child = Map.fetch!(nodes, cid)

        {:fft,
         %{
           id: stage_id,
           op: op,
           out_node: nid,
           input: cid,
           input_shape: child.shape,
           input_type: child.type,
           out_shape: node.shape,
           type: node.type,
           axis: node.axis,
           fft_length: node.fft_length,
           eps: node.eps,
           size: Types.shape_size(node.shape)
         }}

      :eigh ->
        [in_id] = node.args
        in_node = Map.fetch!(nodes, in_id)
        [w_id, v_id] = node.output_ids
        w_node = Map.fetch!(nodes, w_id)
        v_node = Map.fetch!(nodes, v_id)

        {:eigh,
         %{
           id: stage_id,
           out_node: w_id,
           outputs: [w_id, v_id],
           evals_node: w_id,
           evecs_node: v_id,
           input: in_id,
           input_shape: in_node.shape,
           input_type: in_node.type,
           evals_type: w_node.type,
           evecs_type: v_node.type,
           max_iter: node.max_iter,
           eps: node.eps,
           size: Types.shape_size(v_node.shape)
         }}

      :svd ->
        [in_id] = node.args
        in_node = Map.fetch!(nodes, in_id)
        [u_id, s_id, vt_id] = node.output_ids
        u_node = Map.fetch!(nodes, u_id)
        s_node = Map.fetch!(nodes, s_id)
        vt_node = Map.fetch!(nodes, vt_id)

        {:svd,
         %{
           id: stage_id,
           out_node: u_id,
           outputs: [u_id, s_id, vt_id],
           u_node: u_id,
           s_node: s_id,
           vt_node: vt_id,
           input: in_id,
           input_shape: in_node.shape,
           input_type: in_node.type,
           u_shape: u_node.shape,
           s_shape: s_node.shape,
           vt_shape: vt_node.shape,
           type: u_node.type,
           max_iter: node.max_iter,
           full_matrices?: node.full_matrices?,
           eps: Map.get(node, :eps),
           size:
             SymDim.add(
               SymDim.add(Types.shape_size(u_node.shape), Types.shape_size(s_node.shape)),
               Types.shape_size(vt_node.shape)
             )
         }}

      :cholesky ->
        [in_id] = node.args
        in_node = Map.fetch!(nodes, in_id)

        {:cholesky,
         %{
           id: stage_id,
           out_node: nid,
           input: in_id,
           input_shape: in_node.shape,
           input_type: in_node.type,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :lu ->
        [in_id] = node.args
        in_node = Map.fetch!(nodes, in_id)
        [p_id, l_id, u_id] = node.output_ids
        p_node = Map.fetch!(nodes, p_id)
        l_node = Map.fetch!(nodes, l_id)

        {:lu,
         %{
           id: stage_id,
           out_node: p_id,
           outputs: [p_id, l_id, u_id],
           p_node: p_id,
           l_node: l_id,
           u_node: u_id,
           input: in_id,
           input_shape: in_node.shape,
           input_type: in_node.type,
           p_type: p_node.type,
           type: l_node.type,
           size: Types.shape_size(in_node.shape)
         }}

      :solve ->
        [a_id, b_id] = node.args
        a_node = Map.fetch!(nodes, a_id)
        b_node = Map.fetch!(nodes, b_id)

        {:solve,
         %{
           id: stage_id,
           out_node: nid,
           a: a_id,
           b: b_id,
           a_shape: a_node.shape,
           b_shape: b_node.shape,
           a_type: a_node.type,
           b_type: b_node.type,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :determinant ->
        [in_id] = node.args
        in_node = Map.fetch!(nodes, in_id)

        {:determinant,
         %{
           id: stage_id,
           out_node: nid,
           input: in_id,
           input_shape: in_node.shape,
           input_type: in_node.type,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :qr ->
        [in_id] = node.args
        in_node = Map.fetch!(nodes, in_id)
        [q_id, r_id] = node.output_ids
        q_node = Map.fetch!(nodes, q_id)
        r_node = Map.fetch!(nodes, r_id)

        {:qr,
         %{
           id: stage_id,
           out_node: q_id,
           outputs: [q_id, r_id],
           q_node: q_id,
           r_node: r_id,
           input: in_id,
           input_shape: in_node.shape,
           input_type: in_node.type,
           q_shape: q_node.shape,
           r_shape: r_node.shape,
           type: q_node.type,
           mode: node.mode,
           eps: node.eps,
           size: SymDim.add(Types.shape_size(q_node.shape), Types.shape_size(r_node.shape))
         }}

      :top_k ->
        [in_id] = node.args
        in_node = Map.fetch!(nodes, in_id)
        [val_id, idx_id] = node.output_ids
        val_node = Map.fetch!(nodes, val_id)
        idx_node = Map.fetch!(nodes, idx_id)
        in_dims = Tuple.to_list(in_node.shape)
        cols = List.last(in_dims)
        rows = Enum.drop(in_dims, -1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        {:top_k,
         %{
           id: stage_id,
           out_node: val_id,
           outputs: [val_id, idx_id],
           val_node: val_id,
           idx_node: idx_id,
           input: in_id,
           input_shape: in_node.shape,
           input_type: in_node.type,
           rows: rows,
           cols: cols,
           k: node.k,
           norm: :none,
           val_shape: val_node.shape,
           val_type: val_node.type,
           idx_shape: idx_node.shape,
           idx_type: idx_node.type,
           type: val_node.type,
           size: Types.shape_size(val_node.shape)
         }}

      :quant_quantize ->
        [in_id] = node.args
        in_node = Map.fetch!(nodes, in_id)
        in_dims = Tuple.to_list(in_node.shape)
        k = List.last(in_dims)
        rows = Enum.drop(in_dims, -1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        {packed_id, scales_id, biases_id} =
          case node.output_ids do
            [p_id, s_id, b_id] -> {p_id, s_id, b_id}
            [p_id, s_id] -> {p_id, s_id, nil}
          end

        {:quant_quantize,
         %{
           id: stage_id,
           out_node: packed_id,
           outputs: node.output_ids,
           packed_node: packed_id,
           scales_node: scales_id,
           biases_node: biases_id,
           input: in_id,
           input_shape: in_node.shape,
           input_type: in_node.type,
           type: in_node.type,
           rows: rows,
           k: k,
           bits: node.bits,
           group_size: node.group_size,
           mode: node.mode,
           size: Types.shape_size(in_node.shape)
         }}

      :quant_dequantize ->
        {packed_id, scales_id, biases_id} =
          case node.args do
            [p_id, s_id, b_id] -> {p_id, s_id, b_id}
            [p_id, s_id] -> {p_id, s_id, nil}
          end

        out_dims = Tuple.to_list(node.shape)
        k = List.last(out_dims)
        rows = Enum.drop(out_dims, -1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        {:quant_dequantize,
         %{
           id: stage_id,
           out_node: nid,
           packed: packed_id,
           scales: scales_id,
           biases: biases_id,
           out_shape: node.shape,
           rows: rows,
           k: k,
           bits: node.bits,
           group_size: node.group_size,
           mode: node.mode,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :quant_matmul ->
        {x_id, packed_id, scales_id, biases_id} =
          case node.args do
            [xi, p_id, s_id, b_id] -> {xi, p_id, s_id, b_id}
            [xi, p_id, s_id] -> {xi, p_id, s_id, nil}
          end

        x_node = Map.fetch!(nodes, x_id)
        scales_node = Map.fetch!(nodes, scales_id)
        x_dims = Tuple.to_list(x_node.shape)
        m = Enum.drop(x_dims, -1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        {:quant_matmul,
         %{
           id: stage_id,
           out_node: nid,
           x: x_id,
           packed: packed_id,
           scales: scales_id,
           biases: biases_id,
           residual: nil,
           x_shape: x_node.shape,
           x_type: x_node.type,
           scale_type: scales_node.type,
           out_shape: node.shape,
           type: node.type,
           m: m,
           n: node.n,
           k: node.k,
           bits: node.bits,
           group_size: node.group_size,
           mode: node.mode,
           size: Types.shape_size(node.shape)
         }}

      :gather_quant_matmul ->
        {x_id, packed_id, scales_id, rhs_id, biases_id, lhs_id} =
          case {node.mode, node.x_mode, node.args} do
            {:affine, :lhs_indexed, [xi, pi, si, ri, bi, li]} ->
              {xi, pi, si, ri, bi, li}

            {mode, :lhs_indexed, [xi, pi, si, ri, li]} when mode in [:symmetric, :mxfp4] ->
              {xi, pi, si, ri, nil, li}

            {:affine, _, [xi, pi, si, ri, bi]} ->
              {xi, pi, si, ri, bi, nil}

            {mode, _, [xi, pi, si, ri]} when mode in [:symmetric, :mxfp4] ->
              {xi, pi, si, ri, nil, nil}
          end

        x_node = Map.fetch!(nodes, x_id)
        scales_node = Map.fetch!(nodes, scales_id)
        rhs_node = Map.fetch!(nodes, rhs_id)
        lhs_node = if lhs_id, do: Map.fetch!(nodes, lhs_id), else: nil
        pairs = Types.shape_size(rhs_node.shape)

        {:gather_quant_matmul,
         %{
           id: stage_id,
           out_node: nid,
           x: x_id,
           packed: packed_id,
           scales: scales_id,
           biases: biases_id,
           rhs_indices: rhs_id,
           lhs_indices: lhs_id,
           x_shape: x_node.shape,
           x_type: x_node.type,
           scale_type: scales_node.type,
           rhs_idx_type: rhs_node.type,
           lhs_idx_type: if(lhs_node, do: lhs_node.type, else: nil),
           out_shape: node.shape,
           type: node.type,
           e: node.e,
           n: node.n,
           k: node.k,
           pairs: pairs,
           m_lhs: node.m_lhs,
           x_mode: node.x_mode,
           t_dim: node.t_dim,
           sorted_indices: node.sorted_indices,
           bits: node.bits,
           group_size: node.group_size,
           mode: node.mode,
           size: Types.shape_size(node.shape)
         }}

      :dot ->
        [lid, rid] = node.args
        lhs = Map.fetch!(nodes, lid)
        rhs = Map.fetch!(nodes, rid)

        {:dot,
         %{
           id: stage_id,
           out_node: nid,
           lhs: lid,
           rhs: rid,
           lhs_shape: lhs.shape,
           rhs_shape: rhs.shape,
           lhs_type: lhs.type,
           rhs_type: rhs.type,
           c1: node.c1,
           b1: node.b1,
           c2: node.c2,
           b2: node.b2,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :transpose ->
        [src_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:transpose,
         %{
           id: stage_id,
           out_node: nid,
           input: src_id,
           input_shape: src.shape,
           axes: node.axes,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :slice ->
        [src_id | dyn_start_ids] = node.args
        src = Map.fetch!(nodes, src_id)

        dyn_start_types =
          Map.new(dyn_start_ids, fn sid -> {sid, Map.fetch!(nodes, sid).type} end)

        {:slice,
         %{
           id: stage_id,
           out_node: nid,
           input: src_id,
           input_shape: src.shape,
           starts: node.starts,
           dyn_start_ids: dyn_start_ids,
           dyn_start_types: dyn_start_types,
           lengths: node.lengths,
           strides: node.strides,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :put_slice ->
        [target_id, slice_id | dyn_start_ids] = node.args
        target = Map.fetch!(nodes, target_id)
        sl = Map.fetch!(nodes, slice_id)

        dyn_start_types =
          Map.new(dyn_start_ids, fn sid -> {sid, Map.fetch!(nodes, sid).type} end)

        {:put_slice,
         %{
           id: stage_id,
           out_node: nid,
           target: target_id,
           slice: slice_id,
           target_shape: target.shape,
           slice_shape: sl.shape,
           starts: node.starts,
           dyn_start_ids: dyn_start_ids,
           dyn_start_types: dyn_start_types,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :reverse ->
        [src_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:reverse,
         %{
           id: stage_id,
           out_node: nid,
           input: src_id,
           input_shape: src.shape,
           axes: node.axes,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :pad ->
        [src_id, pad_id] = node.args
        src = Map.fetch!(nodes, src_id)

        {:pad,
         %{
           id: stage_id,
           out_node: nid,
           input: src_id,
           pad_value: pad_id,
           input_shape: src.shape,
           padding_config: node.padding_config,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :gather ->
        [src_id, idx_id] = node.args
        src = Map.fetch!(nodes, src_id)
        idx = Map.fetch!(nodes, idx_id)

        {:gather,
         %{
           id: stage_id,
           out_node: nid,
           input: src_id,
           indices: idx_id,
           input_shape: src.shape,
           indices_shape: idx.shape,
           indices_type: idx.type,
           axes: node.axes,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      op when op in [:indexed_add, :indexed_put] ->
        [target_id, idx_id, upd_id] = node.args
        idx = Map.fetch!(nodes, idx_id)
        upd = Map.fetch!(nodes, upd_id)

        {:indexed_scatter,
         %{
           id: stage_id,
           out_node: nid,
           op: op,
           target: target_id,
           indices: idx_id,
           updates: upd_id,
           indices_shape: idx.shape,
           indices_type: idx.type,
           updates_shape: upd.shape,
           axes: node.axes,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :concatenate ->
        inputs_info =
          Enum.map(node.args, fn cid ->
            c = Map.fetch!(nodes, cid)
            %{id: cid, shape: c.shape, type: c.type}
          end)

        {:concatenate,
         %{
           id: stage_id,
           out_node: nid,
           inputs: inputs_info,
           axis: node.axis,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :custom_kernel ->
        n_scalars = Map.get(node.spec, :scalar_count, 0)
        n_main = length(node.args) - n_scalars
        {main_inputs, scalar_inputs} = Enum.split(node.args, n_main)

        {:custom_kernel,
         %{
           id: stage_id,
           out_node: nid,
           outputs: node.output_ids,
           inputs: main_inputs,
           scalar_inputs: scalar_inputs,
           spec: node.spec,
           out_shape: node.shape,
           type: node.type,
           size: Types.shape_size(node.shape)
         }}

      :io_call ->
        out_shapes = Enum.map(node.output_ids, &Map.fetch!(nodes, &1).shape)
        out_types = Enum.map(node.output_ids, &Map.fetch!(nodes, &1).type)

        {:io_call,
         %{
           id: stage_id,
           out_node: nid,
           outputs: node.output_ids,
           inputs: node.args,
           in_template: node.in_template,
           callback_spec: node.callback_spec,
           io_ref: node.io_ref,
           out_shapes: out_shapes,
           out_types: out_types
         }}

      :runtime_call ->
        out_shapes = Enum.map(node.output_ids, &Map.fetch!(nodes, &1).shape)
        out_types = Enum.map(node.output_ids, &Map.fetch!(nodes, &1).type)

        {:runtime_call,
         %{
           id: stage_id,
           out_node: nid,
           outputs: node.output_ids,
           inputs: node.args,
           in_template: node.in_template,
           out_template: node.out_template,
           callback: node.callback,
           rc_opts: node.rc_opts,
           out_shapes: out_shapes,
           out_types: out_types
         }}

      _fusable ->
        scope_set = collect_fused_scope(nid, nodes, materialized, MapSet.new())

        scope_nodes =
          scope_set |> MapSet.to_list() |> Enum.sort() |> Enum.map(&Map.fetch!(nodes, &1))

        external_inputs =
          scope_nodes
          |> Enum.flat_map(& &1.args)
          |> Enum.filter(&MapSet.member?(materialized, &1))
          |> Enum.uniq()
          |> Enum.sort()

        size = Types.shape_size(node.shape)
        simd? = Stage.simd_compatible?(scope_nodes, nodes, size)

        {:fused_elem,
         %{
           id: stage_id,
           out_node: nid,
           shape: node.shape,
           type: node.type,
           size: size,
           simd?: simd?,
           nodes: scope_nodes,
           inputs: external_inputs
         }}
    end
  end
end
