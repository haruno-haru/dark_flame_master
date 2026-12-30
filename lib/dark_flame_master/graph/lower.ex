defmodule DarkFlameMaster.Graph.Lower do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Verify
  alias DarkFlameMaster.{Coordinator, CustomKernel, GPU, Quantization, Types}
  alias Nx.Defn.{Composite, Expr}

  @unary_ops GraphOps.unary_ops()
  @binary_ops GraphOps.binary_ops()
  @reduce_ops GraphOps.reduce_ops()
  @arg_reduce_ops GraphOps.arg_reduce_ops()
  @window_reduce_ops GraphOps.window_reduce_ops()
  @window_scatter_ops GraphOps.window_scatter_ops()
  @sort_ops GraphOps.sort_ops()
  @topk_gpu_types GraphOps.topk_gpu_types()
  @native_top_k_max_k 64

  @doc false
  def lower_dag(composite_expr, opts \\ []) do
    target = Keyword.get(opts, :device, :cpu)
    hooks = Keyword.get(opts, :hooks, %{})
    inline_builtins? = Keyword.get(opts, :inline_builtins, false) == true

    default_top_k_max =
      if not inline_builtins? and target == :gpu and
           Keyword.get(opts, :metal4_native, :auto) != false and
           DarkFlameMaster.Metal4Plan.bridge_enabled?() do
        @native_top_k_max_k
      else
        32
      end

    top_k_max_k =
      case Keyword.get(opts, :top_k_max_k, default_top_k_max) do
        k when is_integer(k) and k >= 0 -> min(k, default_top_k_max)
        _ -> default_top_k_max
      end

    {expr_leaves, output_template} = extract_outputs(composite_expr)

    state = %{
      target: target,
      hooks: if(is_map(hooks), do: hooks, else: %{}),
      inline_builtins?: inline_builtins?,
      top_k_max_k: top_k_max_k,
      next_id: 0,
      expr_to_id: %{},
      nodes: %{},
      order: [],
      param_slot: %{},
      param_override: nil,
      block_tuple_outputs: %{},
      embedded_slot: %{},
      inputs: [],
      builtin_arena_checks: [],
      builtin_pos_checks: []
    }

    {output_ids, state} =
      Enum.map_reduce(expr_leaves, state, fn leaf, acc ->
        lower_expr(leaf, acc)
      end)

    inputs = Enum.reverse(state.inputs)
    order = Enum.reverse(state.order)

    outputs =
      output_ids
      |> Enum.with_index()
      |> Enum.map(fn {nid, slot} ->
        node = Map.fetch!(state.nodes, nid)

        %{
          slot: slot,
          node_id: nid,
          shape: node.shape,
          type: node.type,
          size: Types.shape_size(node.shape),
          bytes: Types.byte_size(node.shape, node.type)
        }
      end)

    dag = %{
      target: target,
      inputs: inputs,
      outputs: outputs,
      output_ids: output_ids,
      output_template: output_template,
      nodes: state.nodes,
      order: order,
      dynamic_dims: [],
      domain_guards: [],
      builtin_arena_checks: Enum.reverse(state.builtin_arena_checks),
      builtin_pos_checks: Enum.reverse(state.builtin_pos_checks)
    }

    if Verify.enabled?(), do: Verify.dag!(dag, :lower_dag)
    dag
  end

  defp extract_outputs(composite_expr) do
    {template, leaves_rev} =
      Composite.traverse(composite_expr, [], fn leaf, acc ->
        devect = Nx.devectorize(leaf)
        {Nx.to_template(devect), [devect | acc]}
      end)

    {Enum.reverse(leaves_rev), template}
  end

  ## DAG Lowering

  defp lower_expr(%Nx.Tensor{data: %Expr{op: :metadata, args: [inner, _meta]}}, state) do
    lower_expr(inner, state)
  end

  defp lower_expr(
         %Nx.Tensor{
           data: %Expr{
             op: :elem,
             args: [%Nx.Tensor{data: %Expr{op: :metadata, args: [inner, _meta]}}, idx]
           }
         },
         state
       ) do
    leaf =
      if is_tuple(inner) do
        elem(inner, idx)
      else
        inner |> List.wrap() |> Composite.flatten_list() |> Enum.fetch!(idx)
      end

    lower_expr(leaf, state)
  end

  defp lower_expr(%Nx.Tensor{data: %Expr{id: eid}} = tensor, state) do
    case Map.fetch(state.expr_to_id, eid) do
      {:ok, nid} ->
        {nid, state}

      :error ->
        Types.validate_target_type!(tensor.type, state.target)
        lower_node(tensor, state)
    end
  end

  # Concrete non-Expr tensors can appear inside :metadata (e.g. custom_grad wrapping a constant)
  # or :io_call / :runtime_call containers. Lift them cleanly to :constant or :embedded_tensor.
  defp lower_expr(%Nx.Tensor{} = concrete, state) do
    devect = Nx.devectorize(concrete)
    Types.validate_target_type!(devect.type, state.target)

    if devect.shape == {} do
      val = Nx.to_number(devect)
      eid = {:concrete_scalar, val, devect.type}
      add_node(eid, %{op: :constant, value: val, args: [], shape: {}, type: devect.type}, state)
    else
      bin = Nx.to_binary(devect)
      eid = {:concrete_tensor, devect.shape, devect.type, :erlang.phash2(bin), make_ref()}
      slot = length(state.inputs)
      nid = state.next_id

      input = %{
        slot: slot,
        node_id: nid,
        kind: :embedded,
        param_idx: nil,
        donatable?: false,
        binary: bin,
        shape: devect.shape,
        type: devect.type,
        size: Types.shape_size(devect.shape),
        bytes: Types.byte_size(devect.shape, devect.type)
      }

      node = %{
        id: nid,
        op: :embedded_tensor,
        slot: slot,
        args: [],
        shape: devect.shape,
        type: devect.type
      }

      state = %{
        state
        | next_id: nid + 1,
          expr_to_id: Map.put(state.expr_to_id, eid, nid),
          nodes: Map.put(state.nodes, nid, node),
          order: [nid | state.order],
          inputs: [input | state.inputs]
      }

      {nid, state}
    end
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: :parameter, args: [param_idx]}} = t, state) do
    case state.param_override do
      %{^param_idx => mapped_id} ->
        {mapped_id, put_in(state.expr_to_id[eid], mapped_id)}

      _ ->
        case Map.fetch(state.param_slot, param_idx) do
          {:ok, nid} ->
            {nid, put_in(state.expr_to_id[eid], nid)}

          :error ->
            slot = length(state.inputs)
            nid = state.next_id

            input = %{
              slot: slot,
              node_id: nid,
              kind: :param,
              param_idx: param_idx,
              donatable?: Map.get(t, :donatable?, false),
              binary: nil,
              shape: t.shape,
              type: t.type,
              size: Types.shape_size(t.shape),
              bytes: Types.byte_size(t.shape, t.type)
            }

            node = %{
              id: nid,
              op: :parameter,
              slot: slot,
              param_idx: param_idx,
              args: [],
              shape: t.shape,
              type: t.type
            }

            state = %{
              state
              | next_id: nid + 1,
                expr_to_id: Map.put(state.expr_to_id, eid, nid),
                nodes: Map.put(state.nodes, nid, node),
                order: [nid | state.order],
                param_slot: Map.put(state.param_slot, param_idx, nid),
                inputs: [input | state.inputs]
            }

            {nid, state}
        end
    end
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: :tensor, args: [eager]}} = t, state) do
    eager = Nx.devectorize(eager)
    bin = Nx.to_binary(eager)
    slot = length(state.inputs)
    nid = state.next_id

    input = %{
      slot: slot,
      node_id: nid,
      kind: :embedded,
      param_idx: nil,
      donatable?: false,
      binary: bin,
      shape: t.shape,
      type: t.type,
      size: Types.shape_size(t.shape),
      bytes: Types.byte_size(t.shape, t.type)
    }

    node = %{
      id: nid,
      op: :embedded_tensor,
      slot: slot,
      args: [],
      shape: t.shape,
      type: t.type
    }

    state = %{
      state
      | next_id: nid + 1,
        expr_to_id: Map.put(state.expr_to_id, eid, nid),
        nodes: Map.put(state.nodes, nid, node),
        order: [nid | state.order],
        inputs: [input | state.inputs]
    }

    {nid, state}
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: :constant, args: [val]}} = t, state) do
    add_node(eid, %{op: :constant, value: val, args: [], shape: t.shape, type: t.type}, state)
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: :iota, args: [axis]}} = t, state) do
    add_node(eid, %{op: :iota, axis: axis, args: [], shape: t.shape, type: t.type}, state)
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: :eye, args: []}} = t, state) do
    add_node(eid, %{op: :eye, args: [], shape: t.shape, type: t.type}, state)
  end

  @compare_ops [:equal, :not_equal, :greater, :less, :greater_equal, :less_equal]
  @logical_ops [:logical_and, :logical_or, :logical_xor]

  @unary_preserve_input_type_ops [:is_nan, :is_infinity, :real, :imag]

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: op, args: [child]}} = t, state)
       when op in @unary_ops do
    {cid, state} = lower_expr(child, state)
    child_type = Map.fetch!(state.nodes, cid).type

    {cid, state} =
      if op in @unary_preserve_input_type_ops or (op == :abs and Types.complex_type?(child_type)) do
        {cid, state}
      else
        ensure_type(cid, t.type, state)
      end

    add_node(eid, %{op: op, args: [cid], shape: t.shape, type: t.type}, state)
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: op, args: [child]}} = t, state)
       when op in [:as_type, :bitcast, :reshape] do
    {cid, state} = lower_expr(child, state)
    cnode = Map.fetch!(state.nodes, cid)

    cond do
      op == :reshape and cnode.op == :constant and Types.shape_size(t.shape) == 1 ->
        add_node(
          eid,
          %{op: :constant, value: cnode.value, args: [], shape: t.shape, type: t.type},
          state
        )

      op == :as_type and cnode.op == :constant and is_integer(cnode.value) and
        Types.shape_size(t.shape) == 1 and GraphOps.int_fits_type?(cnode.value, t.type) ->
        add_node(
          eid,
          %{op: :constant, value: cnode.value, args: [], shape: t.shape, type: t.type},
          state
        )

      true ->
        add_node(eid, %{op: op, args: [cid], shape: t.shape, type: t.type}, state)
    end
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: :squeeze, args: [child, axes]}} = t, state) do
    {cid, state} = lower_expr(child, state)
    cnode = Map.fetch!(state.nodes, cid)

    if cnode.op == :constant and Types.shape_size(t.shape) == 1 do
      add_node(
        eid,
        %{op: :constant, value: cnode.value, args: [], shape: t.shape, type: t.type},
        state
      )
    else
      add_node(eid, %{op: :squeeze, axes: axes, args: [cid], shape: t.shape, type: t.type}, state)
    end
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :broadcast, args: [child, _shape, axes]}} = t,
         state
       ) do
    {cid, state} = lower_expr(child, state)
    cnode = Map.fetch!(state.nodes, cid)

    if cnode.op == :constant and Types.shape_size(t.shape) == 1 do
      add_node(
        eid,
        %{op: :constant, value: cnode.value, args: [], shape: t.shape, type: t.type},
        state
      )
    else
      add_node(
        eid,
        %{op: :broadcast, axes: axes, args: [cid], shape: t.shape, type: t.type},
        state
      )
    end
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :transpose, args: [child, axes]}} = t,
         state
       ) do
    {cid, state} = lower_expr(child, state)
    add_node(eid, %{op: :transpose, axes: axes, args: [cid], shape: t.shape, type: t.type}, state)
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: op, args: [lhs, rhs]}} = t, state)
       when op in @binary_ops do
    {lid, state} = lower_expr(lhs, state)
    {rid, state} = lower_expr(rhs, state)
    {lid, state} = ensure_broadcast(lid, t.shape, state)
    {rid, state} = ensure_broadcast(rid, t.shape, state)

    {lid, rid, state} =
      cond do
        op in @logical_ops ->
          {lid, rid, state}

        op in @compare_ops ->
          lt = Map.fetch!(state.nodes, lid).type
          rt = Map.fetch!(state.nodes, rid).type
          common = Nx.Type.merge(lt, rt)
          {lid, state} = ensure_type(lid, common, state)
          {rid, state} = ensure_type(rid, common, state)
          {lid, rid, state}

        true ->
          {lid, state} = ensure_type(lid, t.type, state)
          {rid, state} = ensure_type(rid, t.type, state)
          {lid, rid, state}
      end

    lnode = Map.fetch!(state.nodes, lid)
    rnode = Map.fetch!(state.nodes, rid)

    case try_fold_const_int_binop(op, lnode, rnode, t.shape, t.type) do
      {:ok, val} ->
        add_node(eid, %{op: :constant, value: val, args: [], shape: t.shape, type: t.type}, state)

      :no ->
        add_node(eid, %{op: op, args: [lid, rid], shape: t.shape, type: t.type}, state)
    end
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: :select, args: [a, b, c]}} = t, state) do
    {aid, state} = lower_expr(a, state)
    {bid, state} = lower_expr(b, state)
    {cid, state} = lower_expr(c, state)
    {aid, state} = ensure_broadcast(aid, t.shape, state)
    {bid, state} = ensure_broadcast(bid, t.shape, state)
    {cid, state} = ensure_broadcast(cid, t.shape, state)
    {bid, state} = ensure_type(bid, t.type, state)
    {cid, state} = ensure_type(cid, t.type, state)
    add_node(eid, %{op: :select, args: [aid, bid, cid], shape: t.shape, type: t.type}, state)
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: :clip, args: [a, b, c]}} = t, state) do
    {aid, state} = lower_expr(a, state)
    {bid, state} = lower_expr(b, state)
    {cid, state} = lower_expr(c, state)
    {aid, state} = ensure_broadcast(aid, t.shape, state)
    {bid, state} = ensure_broadcast(bid, t.shape, state)
    {cid, state} = ensure_broadcast(cid, t.shape, state)
    {aid, state} = ensure_type(aid, t.type, state)
    {bid, state} = ensure_type(bid, t.type, state)
    {cid, state} = ensure_type(cid, t.type, state)
    add_node(eid, %{op: :clip, args: [aid, bid, cid], shape: t.shape, type: t.type}, state)
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: op, args: [child, opts]}} = t, state)
       when op in @reduce_ops do
    {cid, state} = lower_expr(child, state)
    child_node = Map.fetch!(state.nodes, cid)
    rank = tuple_size(child_node.shape)

    axes =
      case Keyword.get(opts, :axes) do
        nil -> Enum.to_list(0..(rank - 1)//1)
        list -> Enum.map(list, &normalize_axis(&1, rank)) |> Enum.uniq() |> Enum.sort()
      end

    keep_axes = Keyword.get(opts, :keep_axes, false)

    add_node(
      eid,
      %{op: op, axes: axes, keep_axes: keep_axes, args: [cid], shape: t.shape, type: t.type},
      state
    )
  end

  defp lower_node(%Nx.Tensor{data: %Expr{id: eid, op: op, args: [child, opts]}} = t, state)
       when op in @arg_reduce_ops do
    {cid, state} = lower_expr(child, state)
    child_node = Map.fetch!(state.nodes, cid)
    rank = tuple_size(child_node.shape)

    axes =
      case Keyword.get(opts, :axis) do
        nil -> Enum.to_list(0..(rank - 1)//1)
        ax -> [normalize_axis(ax, rank)]
      end

    keep_axes = Keyword.get(opts, :keep_axis, false)
    tie_break = Keyword.get(opts, :tie_break, :low)

    add_node(
      eid,
      %{
        op: op,
        axes: axes,
        keep_axes: keep_axes,
        tie_break: tie_break,
        args: [cid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :reduce, args: [child, acc, opts, fun_expr]}} = t,
         state
       ) do
    {cid, state} = lower_expr(child, state)
    {cid, state} = ensure_type(cid, t.type, state)
    {aid, state} = lower_expr(acc, state)
    {aid, state} = ensure_type(aid, t.type, state)
    child_node = Map.fetch!(state.nodes, cid)
    rank = tuple_size(child_node.shape)

    axes =
      case Keyword.get(opts, :axes) do
        nil -> Enum.to_list(0..(rank - 1)//1)
        list -> Enum.map(list, &normalize_axis(&1, rank)) |> Enum.uniq() |> Enum.sort()
      end

    keep_axes = Keyword.get(opts, :keep_axes, false)
    reducer = lower_scalar_fun(fun_expr, t.type, state.target)

    add_node(
      eid,
      %{
        op: :custom_reduce,
        axes: axes,
        keep_axes: keep_axes,
        reducer: reducer,
        args: [cid, aid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{id: eid, op: op, args: [child, window_dims, opts]}
         } = t,
         state
       )
       when op in @window_reduce_ops do
    {cid, state} = lower_expr(child, state)
    rank = tuple_size(t.shape)
    strides = Keyword.get(opts, :strides, List.duplicate(1, rank))
    padding = Keyword.get(opts, :padding, List.duplicate({0, 0}, rank))
    dilations = Keyword.get(opts, :window_dilations, List.duplicate(1, rank))

    add_node(
      eid,
      %{
        op: op,
        window_dims: Tuple.to_list(window_dims),
        strides: strides,
        padding: padding,
        window_dilations: dilations,
        args: [cid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{
             id: eid,
             op: :window_reduce,
             args: [child, acc, window_dims, opts, fun_expr]
           }
         } = t,
         state
       ) do
    {cid, state} = lower_expr(child, state)
    {cid, state} = ensure_type(cid, t.type, state)
    {aid, state} = lower_expr(acc, state)
    {aid, state} = ensure_type(aid, t.type, state)
    rank = tuple_size(t.shape)
    strides = Keyword.get(opts, :strides, List.duplicate(1, rank))
    padding = Keyword.get(opts, :padding, List.duplicate({0, 0}, rank))
    dilations = Keyword.get(opts, :window_dilations, List.duplicate(1, rank))
    reducer = lower_scalar_fun(fun_expr, t.type, state.target)

    add_node(
      eid,
      %{
        op: :custom_window_reduce,
        window_dims: Tuple.to_list(window_dims),
        strides: strides,
        padding: padding,
        window_dilations: dilations,
        reducer: reducer,
        args: [cid, aid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{
             id: eid,
             op: op,
             args: [child, source, init_val, window_dims, opts]
           }
         } = t,
         state
       )
       when op in @window_scatter_ops do
    {cid, state} = lower_expr(child, state)
    {sid, state} = lower_expr(source, state)
    {sid, state} = ensure_type(sid, t.type, state)
    {iid, state} = lower_expr(init_val, state)
    {iid, state} = ensure_type(iid, t.type, state)
    rank = tuple_size(t.shape)
    strides = Keyword.get(opts, :strides, List.duplicate(1, rank))
    padding = Keyword.get(opts, :padding, List.duplicate({0, 0}, rank))

    add_node(
      eid,
      %{
        op: op,
        window_dims: Tuple.to_list(window_dims),
        strides: strides,
        padding: padding,
        args: [cid, sid, iid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: op, args: [child, opts]}} = t,
         state
       )
       when op in @sort_ops do
    {cid, state} = lower_expr(child, state)
    rank = tuple_size(t.shape)
    axis = normalize_axis(Keyword.get(opts, :axis, rank - 1), rank)
    direction = Keyword.get(opts, :direction, :asc)

    add_node(
      eid,
      %{
        op: op,
        axis: axis,
        direction: direction,
        args: [cid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :conv, args: [inp, kernel, opts]}} = t,
         state
       ) do
    {iid, state} = lower_expr(inp, state)
    {kid, state} = lower_expr(kernel, state)
    rank = tuple_size(t.shape)
    spatial = rank - 2
    default_perm = Enum.to_list(0..(rank - 1)//1)

    add_node(
      eid,
      %{
        op: :conv,
        strides: Keyword.get(opts, :strides, List.duplicate(1, spatial)),
        padding: Keyword.get(opts, :padding, List.duplicate({0, 0}, spatial)),
        input_dilation: Keyword.get(opts, :input_dilation, List.duplicate(1, spatial)),
        kernel_dilation: Keyword.get(opts, :kernel_dilation, List.duplicate(1, spatial)),
        feature_group_size: Keyword.get(opts, :feature_group_size, 1),
        batch_group_size: Keyword.get(opts, :batch_group_size, 1),
        input_permutation: Keyword.get(opts, :input_permutation, default_perm),
        kernel_permutation: Keyword.get(opts, :kernel_permutation, default_perm),
        output_permutation: Keyword.get(opts, :output_permutation, default_perm),
        args: [iid, kid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :triangular_solve, args: [a, b, opts]}} = t,
         state
       ) do
    {aid, state} = lower_expr(a, state)
    {aid, state} = ensure_type(aid, t.type, state)
    {bid, state} = lower_expr(b, state)
    {bid, state} = ensure_type(bid, t.type, state)

    add_node(
      eid,
      %{
        op: :triangular_solve,
        lower: !!Keyword.get(opts, :lower, true),
        left_side: !!Keyword.get(opts, :left_side, true),
        transform_a: Keyword.get(opts, :transform_a, :none),
        args: [aid, bid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: op, args: [tensor, opts]}} = t,
         state
       )
       when op in [:fft, :ifft] do
    {cid, state} = lower_expr(tensor, state)
    rank = tuple_size(t.shape)
    axis = normalize_axis(Keyword.fetch!(opts, :axis), rank)
    fft_length = Keyword.fetch!(opts, :length)
    eps = Keyword.get(opts, :eps, 1.0e-10) * 1.0

    add_node(
      eid,
      %{
        op: op,
        axis: axis,
        fft_length: fft_length,
        eps: eps,
        args: [cid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :dot, args: [t1, c1, b1, t2, c2, b2]}} = t,
         state
       ) do
    {id1, state} = lower_expr(t1, state)
    {id2, state} = lower_expr(t2, state)
    r1 = tuple_size(Map.fetch!(state.nodes, id1).shape)
    r2 = tuple_size(Map.fetch!(state.nodes, id2).shape)

    add_node(
      eid,
      %{
        op: :dot,
        c1: Enum.map(c1, &normalize_axis(&1, r1)),
        b1: Enum.map(b1, &normalize_axis(&1, r1)),
        c2: Enum.map(c2, &normalize_axis(&1, r2)),
        b2: Enum.map(b2, &normalize_axis(&1, r2)),
        args: [id1, id2],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :slice, args: [child, starts, lengths, strides]}} = t,
         state
       ) do
    case try_fold_const_scalar_slice(child, starts, lengths, strides, t.shape, t.type) do
      {:ok, val} ->
        add_node(eid, %{op: :constant, value: val, args: [], shape: t.shape, type: t.type}, state)

      :no ->
        {cid, state} = lower_expr(child, state)

        {start_specs, dyn_ids_rev, state} =
          Enum.reduce(starts, {[], [], state}, fn s, {specs, d_ids, st} ->
            cond do
              s == 0 ->
                {[{:static, 0} | specs], d_ids, st}

              is_integer(s) ->
                {[{:clamped_static, s} | specs], d_ids, st}

              match?(%Nx.Tensor{data: %Expr{op: :constant, args: [v]}} when is_integer(v), s) ->
                %Nx.Tensor{data: %Expr{args: [v]}} = s
                {[{:clamped_static, v} | specs], d_ids, st}

              match?(%Nx.Tensor{}, s) ->
                {sid, st} = lower_expr(s, st)
                {[{:dynamic, sid} | specs], [sid | d_ids], st}

              true ->
                raise ArgumentError, "unsupported slice start index: #{inspect(s)}"
            end
          end)

        start_specs = Enum.reverse(start_specs)
        dyn_ids = dyn_ids_rev |> Enum.reverse() |> Enum.uniq()

        add_node(
          eid,
          %{
            op: :slice,
            starts: start_specs,
            lengths: lengths,
            strides: strides,
            args: [cid | dyn_ids],
            shape: t.shape,
            type: t.type
          },
          state
        )
    end
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :put_slice, args: [target, starts, slice]}} = t,
         state
       ) do
    {tid, state} = lower_expr(target, state)
    {tid, state} = ensure_type(tid, t.type, state)
    {slid, state} = lower_expr(slice, state)
    {slid, state} = ensure_type(slid, t.type, state)

    {start_specs, dyn_ids_rev, state} =
      Enum.reduce(starts, {[], [], state}, fn s, {specs, d_ids, st} ->
        cond do
          is_integer(s) ->
            {[{:static, s} | specs], d_ids, st}

          match?(%Nx.Tensor{data: %Expr{op: :constant, args: [v]}} when is_integer(v), s) ->
            %Nx.Tensor{data: %Expr{args: [v]}} = s
            {[{:static, v} | specs], d_ids, st}

          match?(%Nx.Tensor{}, s) ->
            {sid, st} = lower_expr(s, st)
            {[{:dynamic, sid} | specs], [sid | d_ids], st}

          true ->
            raise ArgumentError, "unsupported put_slice start index: #{inspect(s)}"
        end
      end)

    start_specs = Enum.reverse(start_specs)
    dyn_ids = dyn_ids_rev |> Enum.reverse() |> Enum.uniq()

    add_node(
      eid,
      %{
        op: :put_slice,
        starts: start_specs,
        args: [tid, slid | dyn_ids],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :concatenate, args: [tensors, axis]}} = t,
         state
       ) do
    {cids, state} =
      Enum.map_reduce(tensors, state, fn child, st ->
        {cid, st} = lower_expr(child, st)
        ensure_type(cid, t.type, st)
      end)

    rank = tuple_size(t.shape)

    add_node(
      eid,
      %{
        op: :concatenate,
        axis: normalize_axis(axis, rank),
        args: cids,
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :stack, args: [tensors, axis]}} = t,
         state
       ) do
    rank = tuple_size(t.shape)
    norm_axis = normalize_axis(axis, rank)

    {cids, state} =
      Enum.map_reduce(tensors, state, fn child, st ->
        {cid, st} = lower_expr(child, st)
        {cid, st} = ensure_type(cid, t.type, st)
        cnode = Map.fetch!(st.nodes, cid)
        expanded_shape = Tuple.insert_at(cnode.shape, norm_axis, 1)
        nid = st.next_id

        rnode = %{
          id: nid,
          op: :reshape,
          args: [cid],
          shape: expanded_shape,
          type: t.type
        }

        st = %{
          st
          | next_id: nid + 1,
            nodes: Map.put(st.nodes, nid, rnode),
            order: [nid | st.order]
        }

        {nid, st}
      end)

    add_node(
      eid,
      %{
        op: :concatenate,
        axis: norm_axis,
        args: cids,
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :reverse, args: [child, axes]}} = t,
         state
       ) do
    {cid, state} = lower_expr(child, state)
    rank = tuple_size(t.shape)
    norm_axes = axes |> Enum.map(&normalize_axis(&1, rank)) |> Enum.uniq() |> Enum.sort()

    add_node(
      eid,
      %{op: :reverse, axes: norm_axes, args: [cid], shape: t.shape, type: t.type},
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :pad, args: [child, pad_value, padding_config]}} = t,
         state
       ) do
    {cid, state} = lower_expr(child, state)
    {cid, state} = ensure_type(cid, t.type, state)
    {pid, state} = lower_expr(pad_value, state)
    {pid, state} = ensure_type(pid, t.type, state)

    add_node(
      eid,
      %{
        op: :pad,
        padding_config: padding_config,
        args: [cid, pid],
        shape: t.shape,
        type: t.type
      },
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :gather, args: [child, indices, opts]}} = t,
         state
       ) do
    {cid, state} = lower_expr(child, state)
    {iid, state} = lower_expr(indices, state)
    rank = tuple_size(Map.fetch!(state.nodes, cid).shape)
    axes = opts |> Keyword.fetch!(:axes) |> Enum.map(&normalize_axis(&1, rank))

    add_node(
      eid,
      %{op: :gather, axes: axes, args: [cid, iid], shape: t.shape, type: t.type},
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: op, args: [target, indices, updates, opts]}} = t,
         state
       )
       when op in [:indexed_add, :indexed_put] do
    {tid, state} = lower_expr(target, state)
    {tid, state} = ensure_type(tid, t.type, state)
    {iid, state} = lower_expr(indices, state)
    {uid, state} = lower_expr(updates, state)
    {uid, state} = ensure_type(uid, t.type, state)
    rank = tuple_size(t.shape)
    axes = opts |> Keyword.fetch!(:axes) |> Enum.map(&normalize_axis(&1, rank))

    add_node(
      eid,
      %{op: op, axes: axes, args: [tid, iid, uid], shape: t.shape, type: t.type},
      state
    )
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :block, args: [struct, in_args, traced_res, _fun]}} =
           t,
         state
       ) do
    {arg_ids, state} = lower_block_in_args(in_args, state)

    case struct do
      %CustomKernel{} = spec ->
        state = maybe_record_builtin_arena_check(state, spec, arg_ids)
        state = maybe_record_builtin_pos_check(state, spec, arg_ids)

        use_custom? =
          CustomKernel.supports_target?(spec, state.target) and
            not (state.inline_builtins? and CustomKernel.builtin?(spec))

        cond do
          use_custom? ->
            nid = state.next_id

            add_node(
              eid,
              %{
                op: :custom_kernel,
                spec: spec,
                group_id: eid,
                output_index: 0,
                output_ids: [nid],
                args: arg_ids,
                shape: t.shape,
                type: t.type
              },
              state
            )

          spec.has_fallback? ->
            lower_inlined_block_body(traced_res, arg_ids, eid, state)

          true ->
            label = spec.name || spec.gpu_symbol || spec.cpu_symbol || "anonymous"

            raise ArgumentError,
                  "DarkFlameMaster custom Mojo kernel #{inspect(label)} has no #{inspect(state.target)} implementation and no :fallback"
        end

      %Quantization.Dequantize{} = spec ->
        if spec.bits in [3, 6] and state.target != :gpu do
          lower_inlined_block_body(traced_res, arg_ids, eid, state)
        else
          Types.validate_target_type!(t.type, state.target)

          add_node(
            eid,
            %{
              op: :quant_dequantize,
              bits: spec.bits,
              group_size: spec.group_size,
              mode: spec.mode,
              args: arg_ids,
              shape: t.shape,
              type: t.type
            },
            state
          )
        end

      %Quantization.MatMul{} = spec ->
        if spec.bits in [3, 6] and
             (state.target != :gpu or spec.x_type != spec.scale_type or
                spec.out_type != spec.scale_type) do
          lower_inlined_block_body(traced_res, arg_ids, eid, state)
        else
          Types.validate_target_type!(t.type, state.target)

          add_node(
            eid,
            %{
              op: :quant_matmul,
              bits: spec.bits,
              group_size: spec.group_size,
              mode: spec.mode,
              n: spec.n,
              k: spec.k,
              args: arg_ids,
              shape: t.shape,
              type: t.type
            },
            state
          )
        end

      %Quantization.GatherMatMul{} = spec ->
        if spec.bits in [3, 6] and
             (state.target != :gpu or spec.out_type not in [{:bf, 16}, {:f, 16}] or
                spec.x_type != spec.out_type or spec.scale_type != spec.out_type or
                spec.rhs_idx_type not in [{:s, 32}, {:s, 64}] or
                spec.lhs_idx_type not in [nil, {:s, 32}, {:s, 64}]) do
          lower_inlined_block_body(traced_res, arg_ids, eid, state)
        else
          Types.validate_target_type!(t.type, state.target)

          add_node(
            eid,
            %{
              op: :gather_quant_matmul,
              bits: spec.bits,
              group_size: spec.group_size,
              mode: spec.mode,
              e: spec.e,
              n: spec.n,
              k: spec.k,
              x_mode: spec.x_mode,
              t_dim: spec.t_dim,
              m_lhs: spec.m_lhs,
              sorted_indices: spec.sorted_indices,
              args: arg_ids,
              shape: t.shape,
              type: t.type
            },
            state
          )
        end

      %Nx.Block.CumulativeSum{axis: axis, reverse: reverse} ->
        lower_cumulative_scan_block(:sum, axis, reverse, arg_ids, traced_res, eid, t, state)

      %Nx.Block.CumulativeProduct{axis: axis, reverse: reverse} ->
        lower_cumulative_scan_block(:product, axis, reverse, arg_ids, traced_res, eid, t, state)

      %Nx.Block.CumulativeMin{axis: axis, reverse: reverse} ->
        lower_cumulative_scan_block(:min, axis, reverse, arg_ids, traced_res, eid, t, state)

      %Nx.Block.CumulativeMax{axis: axis, reverse: reverse} ->
        lower_cumulative_scan_block(:max, axis, reverse, arg_ids, traced_res, eid, t, state)

      %Nx.Block.LinAlg.Cholesky{} ->
        if not Types.complex_type?(t.type) and length(arg_ids) == 1 and tuple_size(t.shape) >= 2 do
          Types.validate_target_type!(t.type, state.target)

          add_node(
            eid,
            %{
              op: :cholesky,
              args: arg_ids,
              shape: t.shape,
              type: t.type
            },
            state
          )
        else
          lower_inlined_block_body(traced_res, arg_ids, eid, state)
        end

      %Nx.Block.LinAlg.Solve{} ->
        if not Types.complex_type?(t.type) and length(arg_ids) == 2 do
          Types.validate_target_type!(t.type, state.target)

          add_node(
            eid,
            %{
              op: :solve,
              args: arg_ids,
              shape: t.shape,
              type: t.type
            },
            state
          )
        else
          lower_inlined_block_body(traced_res, arg_ids, eid, state)
        end

      %Nx.Block.LinAlg.Determinant{} ->
        if not Types.complex_type?(t.type) and length(arg_ids) == 1 do
          Types.validate_target_type!(t.type, state.target)

          add_node(
            eid,
            %{
              op: :determinant,
              args: arg_ids,
              shape: t.shape,
              type: t.type
            },
            state
          )
        else
          lower_inlined_block_body(traced_res, arg_ids, eid, state)
        end

      %Nx.Block.AllClose{} = spec ->
        case in_args do
          [a_in, b_in] ->
            if state.target == :gpu and Types.int_type?(a_in.type) and
                 Types.int_type?(b_in.type) and is_number(spec.atol) and is_number(spec.rtol) and
                 metal_gpu?() do
              alt_res = build_metal_int_all_close_expr(a_in, b_in, t.shape, spec)
              lower_inlined_block_body(alt_res, arg_ids, eid, state)
            else
              lower_inlined_block_body(traced_res, arg_ids, eid, state)
            end

          _ ->
            lower_inlined_block_body(traced_res, arg_ids, eid, state)
        end

      _other_nx_block ->
        lower_inlined_block_body(traced_res, arg_ids, eid, state)
    end
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{
             id: eid,
             op: :elem,
             args: [
               %Nx.Tensor{
                 data: %Expr{
                   id: block_eid,
                   op: :block,
                   args: [struct, in_args, traced_tuple, _fun]
                 }
               },
               elem_idx
             ]
           }
         },
         state
       )
       when is_tuple(traced_tuple) do
    {out_ids, state} =
      case Map.fetch(state.block_tuple_outputs, block_eid) do
        {:ok, cached_ids} ->
          {cached_ids, state}

        :error ->
          {arg_ids, state} = lower_block_in_args(in_args, state)
          tuple_list = Tuple.to_list(traced_tuple)

          case struct do
            %CustomKernel{} = spec ->
              state = maybe_record_builtin_pos_check(state, spec, arg_ids)

              use_custom? =
                CustomKernel.supports_target?(spec, state.target) and
                  not (state.inline_builtins? and CustomKernel.builtin?(spec))

              cond do
                use_custom? ->
                  Enum.each(tuple_list, &Types.validate_target_type!(&1.type, state.target))
                  k = length(tuple_list)
                  base_id = state.next_id
                  all_out_ids = Enum.to_list(base_id..(base_id + k - 1))

                  state =
                    tuple_list
                    |> Enum.with_index()
                    |> Enum.reduce(state, fn {leaf, idx}, acc ->
                      nid = base_id + idx

                      node = %{
                        id: nid,
                        op: :custom_kernel,
                        spec: spec,
                        group_id: block_eid,
                        output_index: idx,
                        output_ids: all_out_ids,
                        args: arg_ids,
                        shape: leaf.shape,
                        type: leaf.type
                      }

                      %{
                        acc
                        | next_id: nid + 1,
                          nodes: Map.put(acc.nodes, nid, node),
                          order: [nid | acc.order]
                      }
                    end)

                  state = put_in(state.block_tuple_outputs[block_eid], all_out_ids)
                  {all_out_ids, state}

                spec.has_fallback? ->
                  {ids, state} = lower_inlined_block_tuple(tuple_list, arg_ids, state)
                  state = put_in(state.block_tuple_outputs[block_eid], ids)
                  {ids, state}

                true ->
                  label = spec.name || spec.gpu_symbol || spec.cpu_symbol || "anonymous"

                  raise ArgumentError,
                        "DarkFlameMaster custom Mojo kernel #{inspect(label)} has no #{inspect(state.target)} implementation and no :fallback"
              end

            %Nx.Block.LinAlg.Eigh{} = spec ->
              Enum.each(tuple_list, &Types.validate_target_type!(&1.type, state.target))
              [w_leaf, v_leaf] = tuple_list
              eigh_eps = resolve_linalg_eps(spec.eps, w_leaf.type)
              base_id = state.next_id
              all_out_ids = [base_id, base_id + 1]

              state =
                [w_leaf, v_leaf]
                |> Enum.with_index()
                |> Enum.reduce(state, fn {leaf, idx}, acc ->
                  nid = base_id + idx

                  node = %{
                    id: nid,
                    op: :eigh,
                    max_iter: spec.max_iter,
                    eps: eigh_eps,
                    group_id: block_eid,
                    output_index: idx,
                    output_ids: all_out_ids,
                    args: arg_ids,
                    shape: leaf.shape,
                    type: leaf.type
                  }

                  %{
                    acc
                    | next_id: nid + 1,
                      nodes: Map.put(acc.nodes, nid, node),
                      order: [nid | acc.order]
                  }
                end)

              state = put_in(state.block_tuple_outputs[block_eid], all_out_ids)
              {all_out_ids, state}

            %Nx.Block.LinAlg.SVD{} = spec ->
              Enum.each(tuple_list, &Types.validate_target_type!(&1.type, state.target))
              [u_leaf, s_leaf, vt_leaf] = tuple_list
              svd_eps = resolve_linalg_eps(optional_struct_field(spec, :eps), s_leaf.type)
              base_id = state.next_id
              all_out_ids = [base_id, base_id + 1, base_id + 2]

              state =
                [u_leaf, s_leaf, vt_leaf]
                |> Enum.with_index()
                |> Enum.reduce(state, fn {leaf, idx}, acc ->
                  nid = base_id + idx

                  node = %{
                    id: nid,
                    op: :svd,
                    max_iter: spec.max_iter,
                    full_matrices?: !!spec.full_matrices?,
                    eps: svd_eps,
                    group_id: block_eid,
                    output_index: idx,
                    output_ids: all_out_ids,
                    args: arg_ids,
                    shape: leaf.shape,
                    type: leaf.type
                  }

                  %{
                    acc
                    | next_id: nid + 1,
                      nodes: Map.put(acc.nodes, nid, node),
                      order: [nid | acc.order]
                  }
                end)

              state = put_in(state.block_tuple_outputs[block_eid], all_out_ids)
              {all_out_ids, state}

            %Nx.Block.LinAlg.LU{} ->
              [p_leaf, l_leaf, u_leaf] = tuple_list

              if not Types.complex_type?(l_leaf.type) and not Types.complex_type?(p_leaf.type) and
                   length(arg_ids) == 1 do
                Enum.each(tuple_list, &Types.validate_target_type!(&1.type, state.target))
                base_id = state.next_id
                all_out_ids = [base_id, base_id + 1, base_id + 2]

                state =
                  [p_leaf, l_leaf, u_leaf]
                  |> Enum.with_index()
                  |> Enum.reduce(state, fn {leaf, idx}, acc ->
                    nid = base_id + idx

                    node = %{
                      id: nid,
                      op: :lu,
                      group_id: block_eid,
                      output_index: idx,
                      output_ids: all_out_ids,
                      args: arg_ids,
                      shape: leaf.shape,
                      type: leaf.type
                    }

                    %{
                      acc
                      | next_id: nid + 1,
                        nodes: Map.put(acc.nodes, nid, node),
                        order: [nid | acc.order]
                    }
                  end)

                state = put_in(state.block_tuple_outputs[block_eid], all_out_ids)
                {all_out_ids, state}
              else
                {ids, state} = lower_inlined_block_tuple(tuple_list, arg_ids, state)
                state = put_in(state.block_tuple_outputs[block_eid], ids)
                {ids, state}
              end

            %Nx.Block.LinAlg.QR{} = spec ->
              [q_leaf, r_leaf] = tuple_list

              if not Types.complex_type?(q_leaf.type) and length(arg_ids) == 1 do
                Enum.each(tuple_list, &Types.validate_target_type!(&1.type, state.target))
                qr_eps = if is_nil(spec.eps), do: 1.0e-10, else: spec.eps * 1.0
                base_id = state.next_id
                all_out_ids = [base_id, base_id + 1]

                state =
                  [q_leaf, r_leaf]
                  |> Enum.with_index()
                  |> Enum.reduce(state, fn {leaf, idx}, acc ->
                    nid = base_id + idx

                    node = %{
                      id: nid,
                      op: :qr,
                      mode: spec.mode,
                      eps: qr_eps,
                      group_id: block_eid,
                      output_index: idx,
                      output_ids: all_out_ids,
                      args: arg_ids,
                      shape: leaf.shape,
                      type: leaf.type
                    }

                    %{
                      acc
                      | next_id: nid + 1,
                        nodes: Map.put(acc.nodes, nid, node),
                        order: [nid | acc.order]
                    }
                  end)

                state = put_in(state.block_tuple_outputs[block_eid], all_out_ids)
                {all_out_ids, state}
              else
                {ids, state} = lower_inlined_block_tuple(tuple_list, arg_ids, state)
                state = put_in(state.block_tuple_outputs[block_eid], ids)
                {ids, state}
              end

            %Quantization.Quantize{} = spec ->
              if spec.bits in [3, 6] do
                {ids, state} = lower_inlined_block_tuple(tuple_list, arg_ids, state)
                state = put_in(state.block_tuple_outputs[block_eid], ids)
                {ids, state}
              else
                Enum.each(tuple_list, &Types.validate_target_type!(&1.type, state.target))
                k_outs = length(tuple_list)
                base_id = state.next_id
                all_out_ids = Enum.to_list(base_id..(base_id + k_outs - 1))

                state =
                  tuple_list
                  |> Enum.with_index()
                  |> Enum.reduce(state, fn {leaf, idx}, acc ->
                    nid = base_id + idx

                    node = %{
                      id: nid,
                      op: :quant_quantize,
                      bits: spec.bits,
                      group_size: spec.group_size,
                      mode: spec.mode,
                      group_id: block_eid,
                      output_index: idx,
                      output_ids: all_out_ids,
                      args: arg_ids,
                      shape: leaf.shape,
                      type: leaf.type
                    }

                    %{
                      acc
                      | next_id: nid + 1,
                        nodes: Map.put(acc.nodes, nid, node),
                        order: [nid | acc.order]
                    }
                  end)

                state = put_in(state.block_tuple_outputs[block_eid], all_out_ids)
                {all_out_ids, state}
              end

            %Nx.Block.TopK{k: k}
            when state.target == :gpu and is_integer(k) and k >= 1 and k <= state.top_k_max_k and
                   k <= @native_top_k_max_k ->
              [val_leaf, idx_leaf] = tuple_list

              if val_leaf.type in @topk_gpu_types and idx_leaf.type == {:s, 32} and
                   tuple_size(val_leaf.shape) >= 1 do
                Enum.each(tuple_list, &Types.validate_target_type!(&1.type, state.target))
                base_id = state.next_id
                all_out_ids = [base_id, base_id + 1]

                state =
                  [val_leaf, idx_leaf]
                  |> Enum.with_index()
                  |> Enum.reduce(state, fn {leaf, idx}, acc ->
                    nid = base_id + idx

                    node = %{
                      id: nid,
                      op: :top_k,
                      k: k,
                      group_id: block_eid,
                      output_index: idx,
                      output_ids: all_out_ids,
                      args: arg_ids,
                      shape: leaf.shape,
                      type: leaf.type
                    }

                    %{
                      acc
                      | next_id: nid + 1,
                        nodes: Map.put(acc.nodes, nid, node),
                        order: [nid | acc.order]
                    }
                  end)

                state = put_in(state.block_tuple_outputs[block_eid], all_out_ids)
                {all_out_ids, state}
              else
                {ids, state} = lower_inlined_block_tuple(tuple_list, arg_ids, state)
                state = put_in(state.block_tuple_outputs[block_eid], ids)
                {ids, state}
              end

            _other_nx_block ->
              {ids, state} = lower_inlined_block_tuple(tuple_list, arg_ids, state)
              state = put_in(state.block_tuple_outputs[block_eid], ids)
              {ids, state}
          end
      end

    out_id = Enum.fetch!(out_ids, elem_idx)
    {out_id, put_in(state.expr_to_id[eid], out_id)}
  end

  defp lower_node(
         %Nx.Tensor{data: %Expr{id: eid, op: :cond, args: [clauses, last]}} = t,
         state
       ) do
    {[out_id], state} = lower_cond_group(eid, clauses, last, [t], state)
    {out_id, put_in(state.expr_to_id[eid], out_id)}
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{
             id: eid,
             op: :elem,
             args: [
               %Nx.Tensor{
                 data: %Expr{id: cond_eid, op: :cond, args: [clauses, last]}
               },
               elem_idx
             ]
           }
         },
         state
       ) do
    {out_ids, state} =
      case Map.fetch(state.block_tuple_outputs, cond_eid) do
        {:ok, cached_ids} ->
          {cached_ids, state}

        :error ->
          last_leaves = expr_to_leaf_list(last)
          {ids, state} = lower_cond_group(cond_eid, clauses, last, last_leaves, state)
          {ids, put_in(state.block_tuple_outputs[cond_eid], ids)}
      end

    out_id = Enum.fetch!(out_ids, elem_idx)
    {out_id, put_in(state.expr_to_id[eid], out_id)}
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{id: eid, op: :while, args: [initial, arg, condition, body]}
         } = t,
         state
       ) do
    {[out_id], state} = lower_while_group(eid, initial, arg, condition, body, [t], state)
    {out_id, put_in(state.expr_to_id[eid], out_id)}
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{
             id: eid,
             op: :elem,
             args: [
               %Nx.Tensor{
                 data: %Expr{id: while_eid, op: :while, args: [initial, arg, condition, body]}
               },
               elem_idx
             ]
           }
         },
         state
       ) do
    {out_ids, state} =
      case Map.fetch(state.block_tuple_outputs, while_eid) do
        {:ok, cached_ids} ->
          {cached_ids, state}

        :error ->
          init_leaves = expr_to_leaf_list(initial)

          {ids, state} =
            lower_while_group(while_eid, initial, arg, condition, body, init_leaves, state)

          {ids, put_in(state.block_tuple_outputs[while_eid], ids)}
      end

    out_id = Enum.fetch!(out_ids, elem_idx)
    {out_id, put_in(state.expr_to_id[eid], out_id)}
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{
             id: eid,
             op: :io_call,
             args: [tensor_expr, callback_spec, _user_template, io_ref]
           }
         },
         state
       ) do
    {[out_id], state} = lower_io_call_group(eid, tensor_expr, callback_spec, io_ref, state)
    {out_id, put_in(state.expr_to_id[eid], out_id)}
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{
             id: eid,
             op: :elem,
             args: [
               %Nx.Tensor{
                 data: %Expr{
                   id: io_eid,
                   op: :io_call,
                   args: [tensor_expr, callback_spec, _user_template, io_ref]
                 }
               },
               elem_idx
             ]
           }
         },
         state
       ) do
    {out_ids, state} =
      case Map.fetch(state.block_tuple_outputs, io_eid) do
        {:ok, cached_ids} ->
          {cached_ids, state}

        :error ->
          {ids, state} = lower_io_call_group(io_eid, tensor_expr, callback_spec, io_ref, state)
          {ids, put_in(state.block_tuple_outputs[io_eid], ids)}
      end

    out_id = Enum.fetch!(out_ids, elem_idx)
    {out_id, put_in(state.expr_to_id[eid], out_id)}
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{
             id: eid,
             op: :runtime_call,
             args: [tensor_expr, fun, out_template, rc_opts]
           }
         },
         state
       ) do
    {[out_id], state} =
      lower_runtime_call_group(eid, tensor_expr, fun, out_template, rc_opts, state)

    {out_id, put_in(state.expr_to_id[eid], out_id)}
  end

  defp lower_node(
         %Nx.Tensor{
           data: %Expr{
             id: eid,
             op: :elem,
             args: [
               %Nx.Tensor{
                 data: %Expr{
                   id: rc_eid,
                   op: :runtime_call,
                   args: [tensor_expr, fun, out_template, rc_opts]
                 }
               },
               elem_idx
             ]
           }
         },
         state
       ) do
    {out_ids, state} =
      case Map.fetch(state.block_tuple_outputs, rc_eid) do
        {:ok, cached_ids} ->
          {cached_ids, state}

        :error ->
          {ids, state} =
            lower_runtime_call_group(rc_eid, tensor_expr, fun, out_template, rc_opts, state)

          {ids, put_in(state.block_tuple_outputs[rc_eid], ids)}
      end

    out_id = Enum.fetch!(out_ids, elem_idx)
    {out_id, put_in(state.expr_to_id[eid], out_id)}
  end

  defp lower_node(%Nx.Tensor{data: %Expr{op: op}} = t, _state) do
    raise ArgumentError,
          "unsupported Nx.Defn.Expr operation #{inspect(op)} for shape #{inspect(t.shape)} type #{inspect(t.type)}"
  end

  defp lower_cumulative_scan_block(scan_op, axis, reverse, arg_ids, traced_res, eid, t, state) do
    if tuple_size(t.shape) >= 1 and length(arg_ids) == 1 and
         not Types.complex_type?(t.type) and not Types.fp8_type?(t.type) do
      Types.validate_target_type!(t.type, state.target)
      [in_id] = arg_ids
      {in_id, state} = ensure_type(in_id, t.type, state)
      norm_axis = normalize_axis(axis, tuple_size(t.shape))

      add_node(
        eid,
        %{
          op: :cumulative_scan,
          scan_op: scan_op,
          axis: norm_axis,
          reverse: !!reverse,
          args: [in_id],
          shape: t.shape,
          type: t.type
        },
        state
      )
    else
      lower_inlined_block_body(traced_res, arg_ids, eid, state)
    end
  end

  defp lower_io_call_group(group_eid, tensor_expr, callback_spec, io_ref, state) do
    {in_template, in_leaves_rev} =
      Composite.traverse(tensor_expr, [], fn leaf, acc ->
        devect = Nx.devectorize(leaf)
        {Nx.to_template(devect), [devect | acc]}
      end)

    in_leaves = Enum.reverse(in_leaves_rev)
    {in_ids, state} = Enum.map_reduce(in_leaves, state, &lower_expr/2)

    if not active_io_call?(callback_spec, state.hooks) do
      # Inactive named io_call with no default callback or runtime hook: elide completely
      # so zero host boundary is introduced and full fusion/donation are preserved.
      {in_ids, state}
    else
      k = length(in_ids)
      base_id = state.next_id
      all_out_ids = Enum.to_list(base_id..(base_id + k - 1)//1)

      state =
        in_ids
        |> Enum.with_index()
        |> Enum.reduce(state, fn {in_id, idx}, acc ->
          in_node = Map.fetch!(acc.nodes, in_id)
          nid = base_id + idx

          node = %{
            id: nid,
            op: :io_call,
            group_id: group_eid,
            output_index: idx,
            output_ids: all_out_ids,
            args: in_ids,
            in_template: in_template,
            callback_spec: callback_spec,
            io_ref: io_ref,
            shape: in_node.shape,
            type: in_node.type
          }

          %{
            acc
            | next_id: nid + 1,
              nodes: Map.put(acc.nodes, nid, node),
              order: [nid | acc.order]
          }
        end)

      {all_out_ids, state}
    end
  end

  defp active_io_call?({:fn, fun}, _hooks) when is_function(fun, 1), do: true

  defp active_io_call?({:named, name, default_cb}, hooks) when is_atom(name) do
    not is_nil(default_cb) or not is_nil(Map.get(hooks, name))
  end

  defp lower_runtime_call_group(group_eid, tensor_expr, fun, out_template, rc_opts, state) do
    {in_template, in_leaves_rev} =
      Composite.traverse(tensor_expr, [], fn leaf, acc ->
        devect = Nx.devectorize(leaf)
        {Nx.to_template(devect), [devect | acc]}
      end)

    in_leaves = Enum.reverse(in_leaves_rev)
    {in_ids, state} = Enum.map_reduce(in_leaves, state, &lower_expr/2)

    {norm_out_template, out_leaves_rev} =
      Composite.traverse(out_template, [], fn leaf, acc ->
        devect = Nx.devectorize(leaf)
        Types.validate_target_type!(devect.type, state.target)
        tmpl = Nx.to_template(devect)
        {tmpl, [tmpl | acc]}
      end)

    out_leaves = Enum.reverse(out_leaves_rev)
    k = length(out_leaves)
    base_id = state.next_id
    all_out_ids = Enum.to_list(base_id..(base_id + k - 1)//1)

    state =
      out_leaves
      |> Enum.with_index()
      |> Enum.reduce(state, fn {out_leaf, idx}, acc ->
        nid = base_id + idx

        node = %{
          id: nid,
          op: :runtime_call,
          group_id: group_eid,
          output_index: idx,
          output_ids: all_out_ids,
          args: in_ids,
          in_template: in_template,
          out_template: norm_out_template,
          callback: fun,
          rc_opts: rc_opts,
          shape: out_leaf.shape,
          type: out_leaf.type
        }

        %{
          acc
          | next_id: nid + 1,
            nodes: Map.put(acc.nodes, nid, node),
            order: [nid | acc.order]
        }
      end)

    {all_out_ids, state}
  end

  defp lower_block_in_args(in_args, state) do
    {tensor_args, _opts} = Enum.split_while(in_args, &(not is_list(&1)))
    flat_tensors = Composite.flatten_list(tensor_args)
    Enum.map_reduce(flat_tensors, state, &lower_expr/2)
  end

  defp lower_inlined_block_body(traced_res, arg_ids, eid, state) do
    prev_override = state.param_override
    override = arg_ids |> Enum.with_index() |> Map.new(fn {id, pos} -> {pos, id} end)
    {res_id, state} = lower_expr(traced_res, %{state | param_override: override})

    state = %{
      state
      | param_override: prev_override,
        expr_to_id: Map.put(state.expr_to_id, eid, res_id)
    }

    {res_id, state}
  end

  defp lower_inlined_block_tuple(tuple_list, arg_ids, state) do
    prev_override = state.param_override
    override = arg_ids |> Enum.with_index() |> Map.new(fn {id, pos} -> {pos, id} end)
    {ids, state} = Enum.map_reduce(tuple_list, %{state | param_override: override}, &lower_expr/2)
    {ids, %{state | param_override: prev_override}}
  end

  defp maybe_record_builtin_arena_check(
         state,
         %CustomKernel{
           builtin: {:quant_gather_w4_arenas, %{arena_min_bytes: min_bytes}}
         },
         [_ids_id | arena_ids]
       )
       when is_list(min_bytes) do
    entry = {:quant_gather_w4_arenas, arena_ids, min_bytes}
    Map.update(state, :builtin_arena_checks, [entry], &[entry | &1])
  end

  defp maybe_record_builtin_arena_check(state, _spec, _arg_ids), do: state

  defp maybe_record_builtin_pos_check(
         state,
         %CustomKernel{
           builtin:
             {:qkv_post_ex,
              %{has_pos_buf?: has_pos_buf?, pos_static: pos_static, kv_bshd?: kv_bshd?}}
         },
         [q_id, k_id, v_id, kc_id | _]
       ) do
    pos_val = if not has_pos_buf? and is_integer(pos_static), do: pos_static, else: nil
    entry = {:qkv_post_ex, pos_val, q_id, k_id, v_id, kc_id, kv_bshd?}
    Map.update(state, :builtin_pos_checks, [entry], &[entry | &1])
  end

  defp maybe_record_builtin_pos_check(
         state,
         %CustomKernel{
           builtin: {:key_compress_append, %{has_pos_buf?: has_pos_buf?, pos_static: pos_static}}
         },
         [raw_k_id, raw_cache_id | _]
       ) do
    pos_val = if not has_pos_buf? and is_integer(pos_static), do: pos_static, else: nil
    entry = {:key_compress_append, pos_val, raw_k_id, raw_cache_id, true}
    Map.update(state, :builtin_pos_checks, [entry], &[entry | &1])
  end

  defp maybe_record_builtin_pos_check(
         state,
         %CustomKernel{
           builtin:
             {:flash_gqa,
              %{
                has_pos_buf?: has_pos_buf?,
                pos_static: pos_static,
                q_bshd?: q_bshd?,
                kv_bshd?: kv_bshd?,
                sparse?: sparse?
              }}
         },
         [q_id, k_id, _v_id | rest_ids]
       ) do
    pos_val = if not has_pos_buf? and is_integer(pos_static), do: pos_static, else: nil
    rest_after_pos = if has_pos_buf?, do: tl(rest_ids), else: rest_ids
    sel_id = if sparse?, do: hd(rest_after_pos), else: nil
    entry = {:flash_gqa, pos_val, q_id, k_id, sel_id, q_bshd?, kv_bshd?}
    Map.update(state, :builtin_pos_checks, [entry], &[entry | &1])
  end

  defp maybe_record_builtin_pos_check(
         state,
         %CustomKernel{
           builtin:
             {:block_sparse_select,
              %{compress_ratio: r, has_pos_buf?: has_pos_buf?, pos_static: pos_static}}
         },
         [_q_id, bc_id | _]
       )
       when is_integer(r) and r > 0 do
    pos_val = if not has_pos_buf? and is_integer(pos_static), do: pos_static, else: nil
    entry = {:block_sparse_select, pos_val, bc_id, r}
    Map.update(state, :builtin_pos_checks, [entry], &[entry | &1])
  end

  defp maybe_record_builtin_pos_check(state, _spec, _arg_ids), do: state

  defp lower_scalar_fun(
         %Nx.Tensor{data: %Expr{op: :fun, args: [[p0, p1], body, _mfa]}},
         out_type,
         target
       ) do
    sub_state = %{
      target: target,
      inline_builtins?: true,
      top_k_max_k: @native_top_k_max_k,
      next_id: 2,
      expr_to_id: %{p0.data.id => 0, p1.data.id => 1},
      nodes: %{
        0 => %{id: 0, op: :fun_arg, slot: 0, args: [], shape: {}, type: p0.type},
        1 => %{id: 1, op: :fun_arg, slot: 1, args: [], shape: {}, type: p1.type}
      },
      order: [],
      param_slot: %{},
      param_override: %{0 => 0, 1 => 1},
      block_tuple_outputs: %{},
      embedded_slot: %{},
      inputs: [],
      builtin_arena_checks: [],
      builtin_pos_checks: []
    }

    {res_id, sub_state} = lower_expr(body, sub_state)
    {res_id, sub_state} = ensure_type(res_id, out_type, sub_state)

    if sub_state.inputs != [] do
      raise ArgumentError,
            "DarkFlameMaster custom reduce/window_reduce functions must only depend on scalar arguments and constants"
    end

    ordered_nodes =
      sub_state.order
      |> Enum.reverse()
      |> Enum.map(&Map.fetch!(sub_state.nodes, &1))

    %{nodes: ordered_nodes, all_nodes: sub_state.nodes, out_node: res_id}
  end

  defp expr_to_leaf_list(expr) when is_tuple(expr), do: Tuple.to_list(expr)
  defp expr_to_leaf_list(%Nx.Tensor{} = t), do: [t]

  defp lower_cond_group(group_eid, clauses, last, out_templates, state) do
    Enum.each(out_templates, &Types.validate_target_type!(&1.type, state.target))
    out_types = Enum.map(out_templates, & &1.type)

    {lowered_clauses, state} =
      Enum.map_reduce(clauses, state, fn {pred_expr, branch_expr}, st ->
        {pred_sub, st} = lower_subgraph([pred_expr], nil, st)
        branch_leaves = expr_to_leaf_list(branch_expr)
        {branch_sub, st} = lower_subgraph(branch_leaves, out_types, st)
        {%{pred_sub: pred_sub, branch_sub: branch_sub}, st}
      end)

    last_leaves = expr_to_leaf_list(last)
    {else_sub, state} = lower_subgraph(last_leaves, out_types, state)

    captured_ids =
      (Enum.flat_map(lowered_clauses, fn c ->
         c.pred_sub.external_ids ++ c.branch_sub.external_ids
       end) ++ else_sub.external_ids)
      |> Enum.uniq()
      |> Enum.sort()

    k = length(out_templates)
    base_id = state.next_id
    all_out_ids = Enum.to_list(base_id..(base_id + k - 1))

    state =
      out_templates
      |> Enum.with_index()
      |> Enum.reduce(state, fn {leaf, idx}, acc ->
        nid = base_id + idx

        node = %{
          id: nid,
          op: :cond,
          group_id: group_eid,
          output_index: idx,
          output_ids: all_out_ids,
          clauses: lowered_clauses,
          else_sub: else_sub,
          args: captured_ids,
          shape: leaf.shape,
          type: leaf.type
        }

        %{
          acc
          | next_id: nid + 1,
            nodes: Map.put(acc.nodes, nid, node),
            order: [nid | acc.order]
        }
      end)

    {all_out_ids, state}
  end

  defp lower_while_group(group_eid, initial, _arg, condition, body, out_templates, state) do
    Enum.each(out_templates, &Types.validate_target_type!(&1.type, state.target))
    init_leaves = expr_to_leaf_list(initial)
    body_leaves = expr_to_leaf_list(body)
    out_types = Enum.map(out_templates, & &1.type)

    {init_ids, state} =
      Enum.zip(init_leaves, out_types)
      |> Enum.map_reduce(state, fn {leaf, typ}, st ->
        {id, st} = lower_expr(leaf, st)
        ensure_type(id, typ, st)
      end)

    k = length(out_templates)
    state_base = state.next_id
    state_ids = Enum.to_list(state_base..(state_base + k - 1))

    state =
      out_templates
      |> Enum.with_index()
      |> Enum.reduce(state, fn {leaf, idx}, acc ->
        sid = state_base + idx

        snode = %{
          id: sid,
          op: :loop_state,
          args: [],
          shape: leaf.shape,
          type: leaf.type
        }

        %{acc | next_id: sid + 1, nodes: Map.put(acc.nodes, sid, snode)}
      end)

    prev_override = state.param_override
    prev_expr_to_id = state.expr_to_id
    loop_override = state_ids |> Enum.with_index() |> Map.new(fn {sid, idx} -> {idx, sid} end)
    loop_state = %{state | param_override: loop_override, expr_to_id: %{}}

    {cond_sub, loop_state} = lower_subgraph([condition], nil, loop_state)
    {body_sub, loop_state} = lower_subgraph(body_leaves, out_types, loop_state)

    state = %{loop_state | param_override: prev_override, expr_to_id: prev_expr_to_id}
    state_id_set = MapSet.new(state_ids)

    extra_external =
      (cond_sub.external_ids ++ body_sub.external_ids)
      |> Enum.reject(&MapSet.member?(state_id_set, &1))
      |> Enum.uniq()
      |> Enum.sort()

    captured_ids = Enum.uniq(init_ids ++ extra_external)

    out_base = state.next_id
    all_out_ids = Enum.to_list(out_base..(out_base + k - 1))

    state =
      out_templates
      |> Enum.with_index()
      |> Enum.reduce(state, fn {leaf, idx}, acc ->
        nid = out_base + idx

        node = %{
          id: nid,
          op: :while,
          group_id: group_eid,
          output_index: idx,
          output_ids: all_out_ids,
          init_ids: init_ids,
          state_ids: state_ids,
          cond_sub: cond_sub,
          body_sub: body_sub,
          args: captured_ids,
          shape: leaf.shape,
          type: leaf.type
        }

        %{
          acc
          | next_id: nid + 1,
            nodes: Map.put(acc.nodes, nid, node),
            order: [nid | acc.order]
        }
      end)

    {all_out_ids, state}
  end

  defp lower_subgraph(leaves, target_types, parent_state) do
    sub_init = %{
      parent_state
      | order: [],
        block_tuple_outputs: %{},
        builtin_arena_checks: [],
        builtin_pos_checks: []
    }

    {out_ids, sub_done} =
      case target_types do
        nil ->
          Enum.map_reduce(leaves, sub_init, &lower_expr/2)

        types ->
          Enum.zip(leaves, types)
          |> Enum.map_reduce(sub_init, fn {leaf, typ}, st ->
            {id, st} = lower_expr(leaf, st)
            ensure_type(id, typ, st)
          end)
      end

    raw_order = Enum.reverse(sub_done.order)

    # Separate newly created root inputs (:parameter / :embedded_tensor) from subgraph-local nodes
    {new_root_inputs, sub_order} =
      Enum.split_with(raw_order, fn nid ->
        Map.fetch!(sub_done.nodes, nid).op in [:parameter, :embedded_tensor]
      end)

    sub_order_set = MapSet.new(sub_order)

    external_ids =
      (Enum.flat_map(sub_order, fn nid -> Map.fetch!(sub_done.nodes, nid).args end) ++ out_ids)
      |> Enum.reject(&MapSet.member?(sub_order_set, &1))
      |> Enum.uniq()
      |> Enum.sort()

    sub =
      %{
        order: sub_order,
        output_ids: out_ids,
        external_ids: external_ids
      }
      |> then(fn s ->
        if sub_done.builtin_arena_checks == [] do
          s
        else
          Map.put(s, :builtin_arena_checks, Enum.reverse(sub_done.builtin_arena_checks))
        end
      end)
      |> then(fn s ->
        if sub_done.builtin_pos_checks == [] do
          s
        else
          Map.put(s, :builtin_pos_checks, Enum.reverse(sub_done.builtin_pos_checks))
        end
      end)

    updated_parent = %{
      parent_state
      | next_id: sub_done.next_id,
        nodes: sub_done.nodes,
        param_slot: sub_done.param_slot,
        embedded_slot: sub_done.embedded_slot,
        inputs: sub_done.inputs,
        order: Enum.reverse(new_root_inputs) ++ parent_state.order
    }

    {sub, updated_parent}
  end

  defp add_node(eid, attrs, state) do
    nid = state.next_id
    node = Map.put(attrs, :id, nid)

    state = %{
      state
      | next_id: nid + 1,
        expr_to_id: Map.put(state.expr_to_id, eid, nid),
        nodes: Map.put(state.nodes, nid, node),
        order: [nid | state.order]
    }

    {nid, state}
  end

  defp ensure_type(cid, target_type, state) do
    child = Map.fetch!(state.nodes, cid)

    cond do
      child.type == target_type ->
        {cid, state}

      child.op == :constant ->
        nid = state.next_id

        cnode = %{
          id: nid,
          op: :constant,
          value: child.value,
          args: [],
          shape: child.shape,
          type: target_type
        }

        state = %{
          state
          | next_id: nid + 1,
            nodes: Map.put(state.nodes, nid, cnode),
            order: [nid | state.order]
        }

        {nid, state}

      true ->
        nid = state.next_id

        cast_node = %{
          id: nid,
          op: :as_type,
          args: [cid],
          shape: child.shape,
          type: target_type
        }

        state = %{
          state
          | next_id: nid + 1,
            nodes: Map.put(state.nodes, nid, cast_node),
            order: [nid | state.order]
        }

        {nid, state}
    end
  end

  defp ensure_broadcast(cid, target_shape, state) do
    child = Map.fetch!(state.nodes, cid)

    cond do
      child.shape == target_shape ->
        {cid, state}

      child.op == :constant ->
        {cid, state}

      true ->
        in_rank = tuple_size(child.shape)
        out_rank = tuple_size(target_shape)

        axes =
          if in_rank == 0, do: [], else: Enum.to_list((out_rank - in_rank)..(out_rank - 1)//1)

        nid = state.next_id

        bnode = %{
          id: nid,
          op: :broadcast,
          axes: axes,
          args: [cid],
          shape: target_shape,
          type: child.type
        }

        state = %{
          state
          | next_id: nid + 1,
            nodes: Map.put(state.nodes, nid, bnode),
            order: [nid | state.order]
        }

        {nid, state}
    end
  end

  defp normalize_axis(axis, rank) when axis < 0, do: rank + axis
  defp normalize_axis(axis, _rank), do: axis

  defp try_fold_const_int_binop(
         op,
         %{op: :constant, value: a},
         %{op: :constant, value: b},
         shape,
         type
       )
       when op in [:add, :subtract, :multiply] and is_integer(a) and is_integer(b) do
    if Types.shape_size(shape) == 1 do
      res =
        case op do
          :add -> a + b
          :subtract -> a - b
          :multiply -> a * b
        end

      if GraphOps.int_fits_type?(res, type), do: {:ok, res}, else: :no
    else
      :no
    end
  end

  defp try_fold_const_int_binop(_, _, _, _, _), do: :no

  defp try_fold_const_scalar_slice(
         %Nx.Tensor{data: %Expr{op: :tensor, args: [eager]}},
         starts,
         lengths,
         strides,
         out_shape,
         out_type
       ) do
    if Types.shape_size(out_shape) == 1 and
         not Types.complex_type?(out_type) and
         out_type not in [{:f, 8}, {:f8_e4m3fn, 8}] do
      eager = Nx.devectorize(eager)

      if Nx.size(eager) <= 65_536 do
        static_starts =
          Enum.reduce_while(Enum.with_index(starts), [], fn {s, ax}, acc ->
            raw =
              cond do
                is_integer(s) ->
                  s

                match?(%Nx.Tensor{data: %Expr{op: :constant, args: [v]}} when is_integer(v), s) ->
                  %Nx.Tensor{data: %Expr{args: [v]}} = s
                  v

                true ->
                  nil
              end

            if is_integer(raw) do
              dim = elem(eager.shape, ax)
              len = Enum.at(lengths, ax)
              clamped = raw |> max(0) |> min(max(dim - len, 0))
              {:cont, [clamped | acc]}
            else
              {:halt, :dynamic}
            end
          end)

        case static_starts do
          :dynamic ->
            :no

          rev ->
            val =
              eager
              |> Nx.slice(Enum.reverse(rev), lengths, strides: strides)
              |> Nx.reshape({})
              |> Nx.to_number()

            if is_integer(val) or is_float(val), do: {:ok, val}, else: :no
        end
      else
        :no
      end
    else
      :no
    end
  end

  defp try_fold_const_scalar_slice(_, _, _, _, _, _), do: :no

  defp optional_struct_field(struct, key) do
    struct |> Map.from_struct() |> Map.to_list() |> Keyword.get(key)
  end

  defp resolve_linalg_eps(nil, type) do
    type
    |> Nx.Type.to_floating()
    |> Nx.Type.to_real()
    |> Nx.Constants.epsilon(backend: Nx.BinaryBackend)
    |> Nx.to_number()
  end

  defp resolve_linalg_eps(eps, _type), do: eps * 1.0

  defp metal_gpu? do
    case Coordinator.runtime_get({GPU, :device_api, 0}) do
      {:ok, api} -> api == "metal"
      :miss -> match?({:unix, :darwin}, :os.type())
    end
  end

  defp build_metal_int_all_close_expr(a_in, b_in, out_shape, spec) do
    pa = Expr.parameter(nil, a_in.type, a_in.shape, 0)
    pb = Expr.parameter(nil, b_in.type, b_in.shape, 1)

    {dist_u64, abs_b_u64} =
      case {a_in.type, b_in.type} do
        {{:u, _}, {:u, _}} ->
          au = Nx.as_type(pa, :u64)
          bu = Nx.as_type(pb, :u64)
          {Nx.subtract(Nx.max(au, bu), Nx.min(au, bu)), bu}

        _ ->
          as = Nx.as_type(pa, :s64)
          bs = Nx.as_type(pb, :s64)
          hi = Nx.max(as, bs)
          lo = Nx.min(as, bs)
          dist = Nx.subtract(Nx.bitcast(hi, :u64), Nx.bitcast(lo, :u64))
          zero_s64 = Nx.tensor(0, type: :s64, backend: Expr)
          zero_u64 = Nx.tensor(0, type: :u64, backend: Expr)
          bs_u64 = Nx.bitcast(bs, :u64)
          abs_b = Nx.select(Nx.less(bs, zero_s64), Nx.subtract(zero_u64, bs_u64), bs_u64)
          {dist, abs_b}
      end

    atol = spec.atol * 1.0
    rtol = spec.rtol * 1.0

    finite_entries =
      if rtol == 0.0 do
        cond do
          atol < 0.0 ->
            Nx.broadcast(Nx.tensor(0, type: :u8, backend: Expr), dist_u64.shape)

          atol >= 18_446_744_073_709_551_615.0 ->
            Nx.broadcast(Nx.tensor(1, type: :u8, backend: Expr), dist_u64.shape)

          true ->
            max_d = Nx.tensor(trunc(Float.floor(atol)), type: :u64, backend: Expr)
            Nx.less_equal(dist_u64, max_d)
        end
      else
        tol =
          Nx.add(
            Nx.tensor(atol, type: :f32, backend: Expr),
            Nx.multiply(Nx.tensor(rtol, type: :f32, backend: Expr), Nx.as_type(abs_b_u64, :f32))
          )

        Nx.less_equal(Nx.as_type(dist_u64, :f32), tol)
      end

    kept_rank = tuple_size(out_shape)
    entry_rank = tuple_size(finite_entries.shape)

    if kept_rank < entry_rank do
      axes = Enum.to_list(kept_rank..(entry_rank - 1)//1)
      Nx.all(finite_entries, axes: axes)
    else
      finite_entries
    end
  end
end
