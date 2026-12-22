defmodule DarkFlameMaster.Graph do
  @moduledoc false

  alias DarkFlameMaster.Codegen.Ops
  alias DarkFlameMaster.{CustomKernel, Quantization, SymDim, Types}
  alias Nx.Defn.{Composite, Expr}

  @unary_ops [
    :negate,
    :abs,
    :exp,
    :expm1,
    :log,
    :log1p,
    :sqrt,
    :rsqrt,
    :cbrt,
    :sin,
    :cos,
    :tan,
    :asin,
    :acos,
    :atan,
    :sinh,
    :cosh,
    :tanh,
    :asinh,
    :acosh,
    :atanh,
    :sigmoid,
    :erf,
    :erfc,
    :erf_inv,
    :ceil,
    :floor,
    :round,
    :sign,
    :is_nan,
    :is_infinity,
    :conjugate,
    :real,
    :imag,
    :bitwise_not,
    :count_leading_zeros,
    :population_count
  ]

  @binary_ops [
    :add,
    :subtract,
    :multiply,
    :divide,
    :pow,
    :atan2,
    :max,
    :min,
    :remainder,
    :quotient,
    :bitwise_and,
    :bitwise_or,
    :bitwise_xor,
    :left_shift,
    :right_shift,
    :equal,
    :not_equal,
    :greater,
    :less,
    :greater_equal,
    :less_equal,
    :logical_and,
    :logical_or,
    :logical_xor
  ]

  @reduce_ops [:sum, :product, :reduce_max, :reduce_min, :all, :any]
  @arg_reduce_ops [:argmax, :argmin]
  @window_reduce_ops [:window_sum, :window_product, :window_max, :window_min]
  @window_scatter_ops [:window_scatter_max, :window_scatter_min]
  @sort_ops [:sort, :argsort]

  @topk_gpu_types [
    {:f, 32},
    {:f, 16},
    {:bf, 16},
    {:f, 64},
    {:s, 8},
    {:s, 16},
    {:s, 32},
    {:s, 64},
    {:u, 8},
    {:u, 16},
    {:u, 32},
    {:u, 64}
  ]

  @barrier_ops [
    :dot,
    :conv,
    :triangular_solve,
    :fft,
    :ifft,
    :eigh,
    :svd,
    :cholesky,
    :lu,
    :solve,
    :determinant,
    :qr,
    :top_k,
    :quant_quantize,
    :quant_dequantize,
    :quant_matmul,
    :gather_quant_matmul,
    :transpose,
    :slice,
    :put_slice,
    :concatenate,
    :reverse,
    :pad,
    :gather,
    :indexed_add,
    :indexed_put,
    :custom_reduce,
    :custom_window_reduce,
    :cond,
    :while,
    :custom_kernel,
    :io_call,
    :runtime_call,
    :cumulative_scan
    | @reduce_ops ++ @arg_reduce_ops ++ @window_reduce_ops ++ @window_scatter_ops ++ @sort_ops
  ]

  defstruct [
    :target,
    :inputs,
    :outputs,
    :output_template,
    :nodes,
    :stages,
    :temp_buffers,
    dynamic_dims: [],
    domain_guards: [],
    parallel_range_eligible?: false
  ]

  @type t :: %__MODULE__{}

  def unary_ops, do: @unary_ops
  def binary_ops, do: @binary_ops
  def reduce_ops, do: @reduce_ops

  @doc """
  Recursively yields all stages in `graph` (including stages nested inside `:cond` and `:while`
  subgraphs).
  """
  @spec all_stages(t()) :: [tuple()]
  def all_stages(%__MODULE__{stages: stages}) do
    flatten_stages(stages)
  end

  defp flatten_stages(stages) do
    Enum.flat_map(stages, fn
      {:cond, st} = stage ->
        nested =
          Enum.flat_map(st.clauses, fn c ->
            flatten_stages(c.pred_sub.stages) ++ flatten_stages(c.branch_sub.stages)
          end) ++ flatten_stages(st.else_sub.stages)

        [stage | nested]

      {:while, st} = stage ->
        [stage | flatten_stages(st.cond_sub.stages) ++ flatten_stages(st.body_sub.stages)]

      stage ->
        [stage]
    end)
  end

  @doc """
  Returns true if `graph` (or any stage list) contains an active `:io_call` or `:runtime_call`
  stage (including inside nested `:cond` or `:while` subgraphs).
  """
  @spec has_host_callbacks?(t() | [tuple()]) :: boolean()
  def has_host_callbacks?(%__MODULE__{stages: stages}), do: has_host_callbacks?(stages)

  def has_host_callbacks?(stages) when is_list(stages) do
    Enum.any?(stages, &stage_has_host_callbacks?/1)
  end

  @doc false
  @spec stage_has_host_callbacks?(tuple()) :: boolean()
  def stage_has_host_callbacks?({:io_call, _}), do: true
  def stage_has_host_callbacks?({:runtime_call, _}), do: true

  def stage_has_host_callbacks?({:cond, st}) do
    Enum.any?(st.clauses, fn c ->
      has_host_callbacks?(c.pred_sub.stages) or has_host_callbacks?(c.branch_sub.stages)
    end) or has_host_callbacks?(st.else_sub.stages)
  end

  def stage_has_host_callbacks?({:while, st}) do
    has_host_callbacks?(st.cond_sub.stages) or has_host_callbacks?(st.body_sub.stages)
  end

  def stage_has_host_callbacks?(_stage), do: false

  @doc """
  Lowers an `Nx.Defn.Expr` composite output into a fused `%DarkFlameMaster.Graph{}`.
  """
  @spec from_expr(Nx.Container.t(), keyword()) :: t()
  def from_expr(composite_expr, opts \\ []) do
    composite_expr
    |> lower_dag(opts)
    |> optimize_and_fuse(opts)
  end

  @doc """
  Lowers an `Nx.Defn.Expr` composite output into a raw pre-fusion DAG map suitable for
  symbolic shape unification before fusion and code generation.
  """
  @spec lower_dag(Nx.Container.t(), keyword()) :: map()
  def lower_dag(composite_expr, opts \\ []) do
    target = Keyword.get(opts, :device, :cpu)
    hooks = Keyword.get(opts, :hooks, %{})

    {expr_leaves, output_template} = extract_outputs(composite_expr)

    state = %{
      target: target,
      hooks: if(is_map(hooks), do: hooks, else: %{}),
      next_id: 0,
      expr_to_id: %{},
      nodes: %{},
      order: [],
      param_slot: %{},
      param_override: nil,
      block_tuple_outputs: %{},
      embedded_slot: %{},
      inputs: []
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

    %{
      target: target,
      inputs: inputs,
      outputs: outputs,
      output_ids: output_ids,
      output_template: output_template,
      nodes: state.nodes,
      order: order,
      dynamic_dims: [],
      domain_guards: []
    }
  end

  @fast_float_types [{:f, 32}, {:f, 16}, {:bf, 16}]

  @doc """
  Runs stage partitioning, view-alias elision, matmul-epilogue fusion, and high-level
  pattern fusion on a lowered (static or symbolic) DAG map.
  """
  @spec optimize_and_fuse(map(), keyword()) :: t()
  def optimize_and_fuse(dag, opts \\ []) do
    dag = DarkFlameMaster.Graph.Canonicalize.run(dag)
    target = dag.target
    nodes = dag.nodes
    order = dag.order
    inputs = dag.inputs
    outputs = dag.outputs
    output_template = dag.output_template
    dynamic_dims = Map.get(dag, :dynamic_dims, [])
    domain_guards = Map.get(dag, :domain_guards, [])

    {stages, temp_buffers} = build_fused_stages(nodes, order, inputs, outputs, target, opts)

    {stages, temp_buffers} =
      if has_host_callbacks?(stages) do
        optimize_segmented_stages(stages, nodes, inputs, outputs, target, opts)
      else
        run_pure_optimization_pipeline(stages, nodes, inputs, temp_buffers, outputs, target, opts)
      end

    {stages, _next_stage_id} = renumber_all_stages(stages, 0)

    stage_guards = collect_stage_guards(stages, target)

    parallel_range_eligible? =
      case {target, stages, outputs} do
        {:cpu, [{:fused_elem, st}], [out]} ->
          Map.get(st, :out_nodes, [st.out_node]) == [out.node_id] and
            not SymDim.static_eq?(st.size, 0)

        _ ->
          false
      end

    %__MODULE__{
      target: target,
      inputs: inputs,
      outputs: outputs,
      output_template: output_template,
      nodes: nodes,
      stages: stages,
      temp_buffers: temp_buffers,
      dynamic_dims: dynamic_dims,
      domain_guards: Enum.uniq(domain_guards ++ stage_guards),
      parallel_range_eligible?: parallel_range_eligible?
    }
  end

  defp collect_stage_guards(stages, target) do
    stages
    |> flatten_stages()
    |> Enum.flat_map(fn
      {:flash_attention, st} ->
        [
          if(not SymDim.always_positive?(st.seq),
            do: {:gte, st.seq, 1, "FlashAttention sequence length must be >= 1"}
          ),
          if(not SymDim.always_positive?(st.kv_seq),
            do: {:gte, st.kv_seq, 1, "FlashAttention KV sequence length must be >= 1"}
          ),
          if(not SymDim.always_positive?(st.batch),
            do: {:gte, st.batch, 1, "FlashAttention batch size must be >= 1"}
          )
        ]
        |> Enum.reject(&is_nil/1)

      {:softmax, st} ->
        if not SymDim.always_positive?(st.cols),
          do: [{:gte, st.cols, 1, "Softmax reduction axis must be >= 1"}],
          else: []

      {:top_k, st} ->
        if not SymDim.static_gte?(st.cols, st.k),
          do: [{:gte, st.cols, st.k, "top_k reduction axis must be >= k"}],
          else: []

      {:weighted_combine, _st} ->
        []

      {:rms_norm, st} ->
        if not SymDim.always_positive?(st.cols),
          do: [{:gte, st.cols, 1, "RMSNorm axis must be >= 1"}],
          else: []

      {:layer_norm, st} ->
        [
          if(not SymDim.always_positive?(st.cols),
            do: {:gte, st.cols, 1, "LayerNorm axis must be >= 1"}
          ),
          case st.denom_mean do
            {:sym, expr} ->
              if not SymDim.always_positive?(expr),
                do: {:gte, expr, 1, "LayerNorm mean denominator must be >= 1"}

            _ ->
              nil
          end,
          case st.denom_var do
            {:sym, expr} ->
              if not SymDim.always_positive?(expr),
                do: {:gte, expr, 1, "LayerNorm variance denominator must be >= 1"}

            _ ->
              nil
          end
        ]
        |> Enum.reject(&is_nil/1)

      {:cross_entropy_soft, st} ->
        min_cols = if target == :cpu, do: 0, else: 1

        if not SymDim.always_positive?(st.cols) and
             not (min_cols == 0 and SymDim.static_gte?(st.cols, 0)),
           do: [{:gte, st.cols, min_cols, "Cross-entropy class axis must be >= #{min_cols}"}],
           else: []

      {:cross_entropy_idx, st} ->
        if not SymDim.always_positive?(st.cols),
          do: [{:gte, st.cols, 1, "Cross-entropy class axis must be >= 1"}],
          else: []

      {:rope, %{scatter_target: tgt} = st} when tgt != nil ->
        half_g =
          if not SymDim.always_positive?(st.half),
            do: [{:gte, st.half, 1, "RoPE half head dimension must be >= 1"}],
            else: []

        half_g ++ put_slice_bounds_guards(st.out_shape, st.scatter_slice_shape)

      {:rope, st} ->
        if not SymDim.always_positive?(st.half),
          do: [{:gte, st.half, 1, "RoPE half head dimension must be >= 1"}],
          else: []

      {:qkv_post, st} ->
        half_g =
          if not SymDim.always_positive?(st.half),
            do: [{:gte, st.half, 1, "RoPE half head dimension must be >= 1"}],
            else: []

        half_g ++ put_slice_bounds_guards(st.kv_out_shape, st.scatter_slice_shape)

      {:split_elem, st} ->
        if not SymDim.always_positive?(st.dst_last),
          do: [{:gte, st.dst_last, 1, "Split elementwise axis must be >= 1"}],
          else: []

      {:reduce, st} ->
        in_dims = Tuple.to_list(st.input_shape)

        red_size =
          st.axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        if not SymDim.static_int?(red_size) and not SymDim.always_positive?(red_size),
          do: [{:gte, red_size, 0, "Reduction axis size must be >= 0"}],
          else: []

      {:fft, st} ->
        if not SymDim.always_positive?(st.fft_length),
          do: [{:gte, st.fft_length, 1, "FFT length must be >= 1"}],
          else: []

      {:put_slice, st} ->
        put_slice_bounds_guards(st.target_shape, st.slice_shape)

      _ ->
        []
    end)
  end

  defp put_slice_bounds_guards(target_shape, slice_shape) do
    rank = tuple_size(target_shape)

    Enum.flat_map(0..(rank - 1)//1, fn ax ->
      tgt_ax = elem(target_shape, ax)
      sl_ax = elem(slice_shape, ax)

      cond do
        tgt_ax == sl_ax ->
          []

        (is_integer(tgt_ax) or match?(%SymDim{}, tgt_ax)) and
            (is_integer(sl_ax) or match?(%SymDim{}, sl_ax)) ->
          diff = SymDim.sub(tgt_ax, sl_ax)

          if is_integer(diff) and diff >= 0 do
            []
          else
            [{:lte, sl_ax, tgt_ax, "put_slice slice axis #{ax} must be <= target axis #{ax}"}]
          end

        true ->
          [{:lte, sl_ax, tgt_ax, "put_slice slice axis #{ax} must be <= target axis #{ax}"}]
      end
    end)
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
        Types.shape_size(t.shape) == 1 and int_fits_type?(cnode.value, t.type) ->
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
        cond do
          CustomKernel.supports_target?(spec, state.target) ->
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

      %Quantization.MatMul{} = spec ->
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

      %Quantization.GatherMatMul{} = spec ->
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
              cond do
                CustomKernel.supports_target?(spec, state.target) ->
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
                    eps: spec.eps * 1.0,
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
                      eps: spec.eps * 1.0,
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

            %Nx.Block.TopK{k: k}
            when state.target == :gpu and is_integer(k) and k >= 1 and k <= 16 ->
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

  defp lower_scalar_fun(
         %Nx.Tensor{data: %Expr{op: :fun, args: [[p0, p1], body, _mfa]}},
         out_type,
         target
       ) do
    sub_state = %{
      target: target,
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
      inputs: []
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
        block_tuple_outputs: %{}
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

    sub = %{
      order: sub_order,
      output_ids: out_ids,
      external_ids: external_ids
    }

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

  ## Fusion & Stage Partitioning

  defp build_fused_stages(nodes, order, inputs, outputs, target, opts) do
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
            stage = build_stage(idx, nid, nodes, materialized, target, opts)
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

  defp build_subgraph_ir(sub, nodes, target, opts) do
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
      build_fused_stages(nodes, sub.order, sub_inputs, sub_outputs, target, opts)

    {stages, temp_buffers} =
      if has_host_callbacks?(stages) do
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

    sub_order_set = MapSet.new(sub.order)

    owned_out_buffers =
      for o <- Enum.uniq_by(sub_outputs, & &1.node_id),
          MapSet.member?(sub_order_set, o.node_id) do
        %{node_id: o.node_id, shape: o.shape, type: o.type, size: o.size, bytes: o.bytes}
      end

    local_buffers =
      (temp_buffers ++ owned_out_buffers)
      |> Enum.uniq_by(& &1.node_id)

    %{
      stages: stages,
      local_buffers: local_buffers,
      output_ids: sub.output_ids,
      external_ids: sub.external_ids
    }
  end

  defp renumber_all_stages(stages, next_id) do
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

  defp build_stage(stage_id, nid, nodes, materialized, target, opts) do
    node = Map.fetch!(nodes, nid)

    case node.op do
      :cond ->
        clauses =
          Enum.map(node.clauses, fn c ->
            %{
              pred_sub: build_subgraph_ir(c.pred_sub, nodes, target, opts),
              branch_sub: build_subgraph_ir(c.branch_sub, nodes, target, opts)
            }
          end)

        else_sub = build_subgraph_ir(node.else_sub, nodes, target, opts)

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
        cond_sub = build_subgraph_ir(node.cond_sub, nodes, target, opts)
        body_sub = build_subgraph_ir(node.body_sub, nodes, target, opts)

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
            {:affine, :lhs_indexed, [xi, pi, si, ri, bi, li]} -> {xi, pi, si, ri, bi, li}
            {:symmetric, :lhs_indexed, [xi, pi, si, ri, li]} -> {xi, pi, si, ri, nil, li}
            {:affine, _, [xi, pi, si, ri, bi]} -> {xi, pi, si, ri, bi, nil}
            {:symmetric, _, [xi, pi, si, ri]} -> {xi, pi, si, ri, nil, nil}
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
        simd? = simd_compatible?(scope_nodes, nodes, size)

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

  defp simd_compatible?(_scope_nodes, _nodes, 0), do: false

  defp simd_compatible?(scope_nodes, nodes, stage_size) do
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

  ## Absorb RHS Transpose into Dot (`transpose_b`)

  defp absorb_dot_rhs_transposes(stages, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {rewritten, eliminated} =
      do_absorb_dot_rhs_transposes(stages, output_ids, MapSet.new())

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {rewritten, remaining_temps}
  end

  defp do_absorb_dot_rhs_transposes(stages, output_ids, eliminated) do
    consumer_counts = count_stage_consumers(stages)

    case find_dot_rhs_transpose_pair(stages, output_ids, consumer_counts) do
      nil ->
        {stages, eliminated}

      {tr_idx, dot_idx, new_c2} ->
        {:transpose, tr_st} = Enum.at(stages, tr_idx)
        {:dot, dot_st} = Enum.at(stages, dot_idx)

        updated_dot =
          {:dot, %{dot_st | rhs: tr_st.input, rhs_shape: tr_st.input_shape, c2: new_c2}}

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == tr_idx -> []
              idx == dot_idx -> [updated_dot]
              true -> [stage]
            end
          end)

        do_absorb_dot_rhs_transposes(
          new_stages,
          output_ids,
          MapSet.put(eliminated, tr_st.out_node)
        )
    end
  end

  defp find_dot_rhs_transpose_pair(stages, output_ids, consumer_counts) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:transpose, tr_st}, tr_idx} ->
        tr_out = tr_st.out_node

        if not MapSet.member?(output_ids, tr_out) and
             Map.get(consumer_counts, tr_out, 0) == 1 and
             last_two_swap_axes?(tr_st.axes) do
          Enum.find_value(indexed, fn
            {{:dot, dot_st}, dot_idx}
            when dot_idx > tr_idx and dot_st.rhs == tr_out and dot_st.lhs != tr_out ->
              case dot_rhs_transpose_flip(dot_st) do
                {:ok, new_c2} -> {tr_idx, dot_idx, new_c2}
                :error -> nil
              end

            _ ->
              nil
          end)
        end

      _ ->
        nil
    end)
  end

  defp last_two_swap_axes?(axes) do
    r = length(axes)
    r >= 2 and axes == Enum.to_list(0..(r - 3)//1) ++ [r - 1, r - 2]
  end

  defp dot_rhs_transpose_flip(st) do
    r1 = tuple_size(st.lhs_shape)
    r2 = tuple_size(st.rhs_shape)
    nb = length(st.b1)

    supported_types? =
      st.lhs_type == st.rhs_type and
        (st.type in [{:f, 32}, {:f, 64}, {:f, 16}, {:bf, 16}] or
           st.lhs_type in [{:f8_e4m3fn, 8}, {:f, 8}])

    cond do
      not supported_types? or r1 != r2 ->
        :error

      r1 == 2 and st.b1 == [] and st.b2 == [] and st.c1 == [1] and st.c2 == [0] ->
        {:ok, [1]}

      r1 == 2 and st.b1 == [] and st.b2 == [] and st.c1 == [1] and st.c2 == [1] ->
        {:ok, [0]}

      r1 >= 3 and nb == r1 - 2 and st.b1 == Enum.to_list(0..(nb - 1)//1) and
        st.b2 == st.b1 and st.c1 == [r1 - 1] and st.c2 == [r2 - 2] ->
        {:ok, [r2 - 1]}

      r1 >= 3 and nb == r1 - 2 and st.b1 == Enum.to_list(0..(nb - 1)//1) and
        st.b2 == st.b1 and st.c1 == [r1 - 1] and st.c2 == [r2 - 1] ->
        {:ok, [r2 - 2]}

      true ->
        :error
    end
  end

  ## Fuse `dequantize(qw) |> Nx.dot` into `:quant_matmul`

  defp fuse_quant_matmul_stages(stages, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {rewritten, eliminated} =
      do_fuse_quant_matmul_stages(stages, output_ids, MapSet.new())

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {rewritten, remaining_temps}
  end

  defp do_fuse_quant_matmul_stages(stages, output_ids, eliminated) do
    consumer_counts = count_stage_consumers(stages)

    case find_quant_dequant_dot_pair(stages, output_ids, consumer_counts) do
      nil ->
        {stages, eliminated}

      {dq_idx, tr_idx, dot_idx, dq_st, dot_st, drop_ids} ->
        {n, k} = dq_st.out_shape
        lhs_dims = Tuple.to_list(dot_st.lhs_shape)
        m = Enum.drop(lhs_dims, -1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        qmm_stage =
          {:quant_matmul,
           %{
             id: dot_st.id,
             out_node: dot_st.out_node,
             x: dot_st.lhs,
             packed: dq_st.packed,
             scales: dq_st.scales,
             biases: dq_st.biases,
             residual: nil,
             x_shape: dot_st.lhs_shape,
             x_type: dot_st.lhs_type,
             scale_type: dq_st.type,
             out_shape: dot_st.out_shape,
             type: dot_st.type,
             m: m,
             n: n,
             k: k,
             bits: dq_st.bits,
             group_size: dq_st.group_size,
             mode: dq_st.mode,
             size: dot_st.size
           }}

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == dq_idx -> []
              idx == tr_idx -> []
              idx == dot_idx -> [qmm_stage]
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_ids, eliminated, &MapSet.put(&2, &1))
        do_fuse_quant_matmul_stages(new_stages, output_ids, new_elim)
    end
  end

  defp find_quant_dequant_dot_pair(stages, output_ids, consumer_counts) do
    indexed = Enum.with_index(stages)
    valid_types = [{:f, 16}, {:bf, 16}, {:f, 32}]

    Enum.find_value(indexed, fn
      {{:quant_dequantize, dq_st}, dq_idx} ->
        w_id = dq_st.out_node

        if tuple_size(dq_st.out_shape) == 2 and
             dq_st.type in valid_types and
             not MapSet.member?(output_ids, w_id) and
             Map.get(consumer_counts, w_id, 0) == 1 do
          # Case 1: direct dequantize(qw) -> Nx.dot(x, [-1], w, [1])
          direct =
            Enum.find_value(indexed, fn
              {{:dot, dot_st}, dot_idx}
              when dot_idx > dq_idx and dot_st.rhs == w_id and dot_st.lhs != w_id ->
                r1 = tuple_size(dot_st.lhs_shape)

                if r1 >= 1 and dot_st.b1 == [] and dot_st.b2 == [] and
                     dot_st.c1 == [r1 - 1] and dot_st.c2 == [1] and
                     dot_st.lhs_type in valid_types and dot_st.type in valid_types do
                  {dq_idx, nil, dot_idx, dq_st, dot_st, [w_id]}
                end

              _ ->
                nil
            end)

          # Case 2: dequantize(qw) -> transpose([1, 0]) -> Nx.dot(x, [-1], wt, [0])
          direct ||
            Enum.find_value(indexed, fn
              {{:transpose, tr_st}, tr_idx}
              when tr_idx > dq_idx and tr_st.input == w_id and tr_st.axes == [1, 0] ->
                tr_id = tr_st.out_node

                if not MapSet.member?(output_ids, tr_id) and
                     Map.get(consumer_counts, tr_id, 0) == 1 do
                  Enum.find_value(indexed, fn
                    {{:dot, dot_st}, dot_idx}
                    when dot_idx > tr_idx and dot_st.rhs == tr_id and dot_st.lhs != tr_id ->
                      r1 = tuple_size(dot_st.lhs_shape)

                      if r1 >= 1 and dot_st.b1 == [] and dot_st.b2 == [] and
                           dot_st.c1 == [r1 - 1] and dot_st.c2 == [0] and
                           dot_st.lhs_type in valid_types and dot_st.type in valid_types do
                        {dq_idx, tr_idx, dot_idx, dq_st, dot_st, [w_id, tr_id]}
                      end

                    _ ->
                      nil
                  end)
                end

              _ ->
                nil
            end)
        end

      _ ->
        nil
    end)
  end

  ## Fuse `:quant_matmul` followed by single-consumer same-shape/same-type residual `add`

  defp fuse_quant_matmul_residuals(stages, nodes, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {rewritten, eliminated} =
      do_fuse_quant_matmul_residuals(stages, nodes, output_ids, MapSet.new())

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {rewritten, remaining_temps}
  end

  defp do_fuse_quant_matmul_residuals(stages, nodes, output_ids, eliminated) do
    consumer_counts = count_stage_consumers(stages)

    case find_quant_matmul_residual_pair(stages, nodes, output_ids, consumer_counts) do
      nil ->
        {stages, eliminated}

      {qm_idx, elem_idx, res_id} ->
        {:quant_matmul, qm_st} = Enum.at(stages, qm_idx)
        {:fused_elem, elem_st} = Enum.at(stages, elem_idx)

        fused_stage =
          {:quant_matmul, %{qm_st | id: elem_st.id, out_node: elem_st.out_node, residual: res_id}}

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == qm_idx -> []
              idx == elem_idx -> [fused_stage]
              true -> [stage]
            end
          end)

        do_fuse_quant_matmul_residuals(
          new_stages,
          nodes,
          output_ids,
          MapSet.put(eliminated, qm_st.out_node)
        )
    end
  end

  defp find_quant_matmul_residual_pair(stages, nodes, output_ids, consumer_counts) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:quant_matmul, qm_st}, qm_idx} ->
        qm_out = qm_st.out_node

        if Map.get(qm_st, :residual) == nil and
             not SymDim.static_eq?(qm_st.size, 0) and
             not MapSet.member?(output_ids, qm_out) and
             Map.get(consumer_counts, qm_out, 0) == 1 do
          Enum.find_value(indexed, fn
            {{:fused_elem, elem_st}, elem_idx} when elem_idx > qm_idx ->
              match_quant_matmul_residual_elem(qm_idx, elem_idx, qm_st, elem_st, nodes)

            _ ->
              nil
          end)
        end

      _ ->
        nil
    end)
  end

  defp match_quant_matmul_residual_elem(qm_idx, elem_idx, qm_st, elem_st, nodes) do
    qm_out = qm_st.out_node

    with [out_id] <- Map.get(elem_st, :out_nodes, [elem_st.out_node]),
         [%{id: ^out_id, op: :add, args: [a, b], shape: out_shape, type: out_type}] <-
           elem_st.nodes,
         true <- out_shape == qm_st.out_shape and out_type == qm_st.type,
         res_id when is_integer(res_id) and res_id != qm_out <-
           other_add_operand(a, b, qm_out),
         true <- res_id in elem_st.inputs,
         %{shape: ^out_shape, type: ^out_type} <- Map.get(nodes, res_id) do
      {qm_idx, elem_idx, res_id}
    else
      _ -> nil
    end
  end

  defp other_add_operand(a, b, target) when a == target and b != target, do: b
  defp other_add_operand(a, b, target) when b == target and a != target, do: a
  defp other_add_operand(_a, _b, _target), do: nil

  ## MatMul + Epilogue Fusion

  defp fuse_matmul_epilogues(stages, nodes, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {fused_stages, eliminated_ids} =
      do_fuse_matmul_epilogues(stages, nodes, output_ids, MapSet.new())

    renumbered =
      fused_stages
      |> Enum.with_index()
      |> Enum.map(fn {{kind, st}, idx} -> {kind, Map.put(st, :id, idx)} end)

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated_ids, tmp.node_id) end)

    {renumbered, remaining_temps}
  end

  defp do_fuse_matmul_epilogues(stages, nodes, output_ids, eliminated) do
    consumer_counts = count_stage_consumers(stages)

    case find_fusable_matmul_pair(stages, nodes, output_ids, consumer_counts) do
      nil ->
        {stages, eliminated}

      {dot_idx, elem_idx} ->
        {:dot, dot_st} = Enum.at(stages, dot_idx)
        {:fused_elem, elem_st} = Enum.at(stages, elem_idx)

        fused_stage =
          {:dot_fused,
           %{
             id: elem_st.id,
             out_node: elem_st.out_node,
             dot: dot_st,
             epilogue: elem_st,
             out_shape: elem_st.shape,
             type: elem_st.type,
             size: elem_st.size
           }}

        # Because elem_st is the sole consumer of dot_st.out_node (and SSA nodes are immutable),
        # removing dot_st and replacing elem_st with fused_stage preserves topological ordering.
        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == dot_idx -> []
              idx == elem_idx -> [fused_stage]
              true -> [stage]
            end
          end)

        do_fuse_matmul_epilogues(
          new_stages,
          nodes,
          output_ids,
          MapSet.put(eliminated, dot_st.out_node)
        )
    end
  end

  defp find_fusable_matmul_pair(stages, nodes, output_ids, consumer_counts) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:dot, dot_st}, dot_idx} ->
        dot_out = dot_st.out_node

        if simple_float_gemm?(dot_st) and not SymDim.static_eq?(dot_st.size, 0) and
             not MapSet.member?(output_ids, dot_out) and
             Map.get(consumer_counts, dot_out, 0) == 1 do
          Enum.find_value(indexed, fn
            {{:fused_elem, elem_st}, elem_idx} when elem_idx > dot_idx ->
              if dot_out in elem_st.inputs and
                   epilogue_compatible?(dot_st, elem_st, nodes) do
                {dot_idx, elem_idx}
              end

            _ ->
              nil
          end)
        end

      _ ->
        nil
    end)
  end

  defp count_stage_consumers(stages) do
    Enum.reduce(stages, %{}, fn stage, acc ->
      stage
      |> stage_input_ids()
      |> Enum.uniq()
      |> Enum.reduce(acc, fn nid, m -> Map.update(m, nid, 1, &(&1 + 1)) end)
    end)
  end

  defp stage_input_ids({:fused_elem, st}), do: st.inputs
  defp stage_input_ids({:view_alias, st}), do: [st.src]
  defp stage_input_ids({:reduce, st}), do: [st.input]
  defp stage_input_ids({:arg_reduce, st}), do: [st.input]
  defp stage_input_ids({:custom_reduce, st}), do: [st.input, st.acc]
  defp stage_input_ids({:window_reduce, st}), do: [st.input]
  defp stage_input_ids({:custom_window_reduce, st}), do: [st.input, st.acc]
  defp stage_input_ids({:window_scatter, st}), do: [st.input, st.source, st.init_value]
  defp stage_input_ids({:sort, st}), do: [st.input]
  defp stage_input_ids({:cumulative_scan, st}), do: [st.input]
  defp stage_input_ids({:conv, st}), do: [st.input, st.kernel]
  defp stage_input_ids({:triangular_solve, st}), do: [st.a, st.b]
  defp stage_input_ids({:fft, st}), do: [st.input]
  defp stage_input_ids({:eigh, st}), do: [st.input]
  defp stage_input_ids({:svd, st}), do: [st.input]
  defp stage_input_ids({:cholesky, st}), do: [st.input]
  defp stage_input_ids({:lu, st}), do: [st.input]
  defp stage_input_ids({:solve, st}), do: [st.a, st.b]
  defp stage_input_ids({:determinant, st}), do: [st.input]
  defp stage_input_ids({:qr, st}), do: [st.input]
  defp stage_input_ids({:top_k, st}), do: [st.input]

  defp stage_input_ids({:weighted_combine, st}) do
    [st.x, st.weights] ++ if(st.residual, do: [st.residual], else: [])
  end

  defp stage_input_ids({:quant_quantize, st}), do: [st.input]

  defp stage_input_ids({:quant_dequantize, st}),
    do: if(st.biases, do: [st.packed, st.scales, st.biases], else: [st.packed, st.scales])

  defp stage_input_ids({:quant_matmul, st}) do
    [st.x, st.packed, st.scales] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(Map.get(st, :residual), do: [st.residual], else: [])
  end

  defp stage_input_ids({:gather_quant_matmul, st}) do
    [st.x, st.packed, st.scales, st.rhs_indices] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(st.lhs_indices, do: [st.lhs_indices], else: [])
  end

  defp stage_input_ids({:dot, st}), do: [st.lhs, st.rhs]

  defp stage_input_ids({:dot_fused, st}),
    do: [st.dot.lhs, st.dot.rhs | Enum.reject(st.epilogue.inputs, &(&1 == st.dot.out_node))]

  defp stage_input_ids({:rms_norm, st}),
    do: if(st.gamma, do: [st.input, st.gamma], else: [st.input])

  defp stage_input_ids({:layer_norm, st}) do
    [st.input] ++
      if(st.gamma, do: [st.gamma], else: []) ++
      if(st.beta, do: [st.beta], else: [])
  end

  defp stage_input_ids({:cross_entropy_soft, st}), do: [st.logits, st.targets]
  defp stage_input_ids({:cross_entropy_idx, st}), do: [st.logits, st.indices]

  defp stage_input_ids({:rope, st}) do
    [st.input, st.cos, st.sin] ++
      if(Map.get(st, :norm_gamma), do: [st.norm_gamma], else: []) ++
      if(Map.get(st, :scatter_target), do: [st.scatter_target], else: []) ++
      Map.get(st, :scatter_dyn_start_ids, [])
  end

  defp stage_input_ids({:qkv_post, st}) do
    [st.q_input, st.k_input, st.v_input, st.cos, st.sin, st.k_target, st.v_target] ++
      if(st.q_norm_gamma, do: [st.q_norm_gamma], else: []) ++
      if(st.k_norm_gamma, do: [st.k_norm_gamma], else: []) ++
      st.scatter_dyn_start_ids
  end

  defp stage_input_ids({:split_elem, st}), do: [st.src | st.extra_inputs]

  defp stage_input_ids({:softmax, st}), do: if(st.mask, do: [st.input, st.mask], else: [st.input])

  defp stage_input_ids({:flash_attention, st}),
    do: if(st.mask, do: [st.q, st.k, st.v, st.mask], else: [st.q, st.k, st.v])

  defp stage_input_ids({:transpose, st}), do: [st.input]
  defp stage_input_ids({:slice, st}), do: [st.input | st.dyn_start_ids]
  defp stage_input_ids({:put_slice, st}), do: [st.target, st.slice | st.dyn_start_ids]
  defp stage_input_ids({:reverse, st}), do: [st.input]
  defp stage_input_ids({:pad, st}), do: [st.input, st.pad_value]
  defp stage_input_ids({:gather, st}), do: [st.input, st.indices]
  defp stage_input_ids({:indexed_scatter, st}), do: [st.target, st.indices, st.updates]
  defp stage_input_ids({:concatenate, st}), do: Enum.map(st.inputs, & &1.id)
  defp stage_input_ids({:cond, st}), do: st.inputs
  defp stage_input_ids({:while, st}), do: st.inputs

  defp stage_input_ids({:custom_kernel, st}),
    do: st.inputs ++ Map.get(st, :scalar_inputs, [])

  defp stage_input_ids({:io_call, st}), do: st.inputs
  defp stage_input_ids({:runtime_call, st}), do: st.inputs

  defp simple_float_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 in [[0], [1]] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      st.type in @fast_float_types
  end

  defp epilogue_compatible?(dot_st, elem_st, nodes) do
    {m, n} = dot_st.out_shape
    dot_out = dot_st.out_node
    scope_ids = MapSet.new(elem_st.nodes, & &1.id)

    elem_st.shape == dot_st.out_shape and
      elem_st.type == dot_st.type and
      Enum.all?(elem_st.nodes, fn node ->
        case node.op do
          op when op in [:iota, :eye] ->
            false

          :broadcast ->
            [cid] = node.args
            child = Map.fetch!(nodes, cid)
            epilogue_broadcast_compatible?(child, node.axes, m, n, dot_out, scope_ids)

          _ ->
            Enum.all?(node.args, fn arg_id ->
              cond do
                MapSet.member?(scope_ids, arg_id) ->
                  true

                arg_id == dot_out ->
                  true

                true ->
                  ext = Map.fetch!(nodes, arg_id)
                  sz = Types.shape_size(ext.shape)
                  SymDim.static_eq?(sz, 1) or sz == SymDim.mul(m, n)
              end
            end)
        end
      end)
  end

  defp epilogue_broadcast_compatible?(child, axes, m, n, dot_out, scope_ids) do
    cond do
      child.op in [:constant, :sym_constant] -> true
      child.id == dot_out -> child.shape == {m, n} and axes == [0, 1]
      MapSet.member?(scope_ids, child.id) -> child.shape == {m, n} and axes == [0, 1]
      SymDim.static_eq?(Types.shape_size(child.shape), 1) -> true
      child.shape == {m, n} and axes == [0, 1] -> true
      # 1D column bias {N} broadcast along axis 1, or {1, N} along [0, 1]
      child.shape == {n} and axes == [1] -> true
      child.shape == {1, n} and axes == [0, 1] -> true
      # 1D row vector {M} broadcast along axis 0, or {M, 1} along [0, 1]
      child.shape == {m} and axes == [0] -> true
      child.shape == {m, 1} and axes == [0, 1] -> true
      true -> false
    end
  end

  ## Zero-Copy View Alias Elision (reshape / squeeze temps)

  defp elide_view_stages(stages, nodes, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {new_stages, eliminated} =
      Enum.map_reduce(stages, MapSet.new(), fn
        {:fused_elem, st} = stage, elim ->
          case pure_view_source(st, nodes, output_ids) do
            {:ok, src_id} ->
              alias_stage =
                {:view_alias,
                 %{
                   id: st.id,
                   out_node: st.out_node,
                   src: src_id,
                   shape: st.shape,
                   type: st.type,
                   size: st.size
                 }}

              {alias_stage, MapSet.put(elim, st.out_node)}

            :error ->
              {stage, elim}
          end

        stage, elim ->
          {stage, elim}
      end)

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {new_stages, remaining_temps}
  end

  defp pure_view_source(st, nodes, output_ids) do
    if MapSet.member?(output_ids, st.out_node) or st.nodes == [] do
      :error
    else
      if Enum.all?(st.nodes, &(&1.op in [:reshape, :squeeze])) do
        case st.inputs do
          [src_id] ->
            src = Map.fetch!(nodes, src_id)

            if src.type == st.type and Types.shape_size(src.shape) == st.size do
              {:ok, src_id}
            else
              :error
            end

          _ ->
            :error
        end
      else
        :error
      end
    end
  end

  defp elide_contiguous_slice_views(stages, _nodes, temp_buffers, outputs, target) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {new_stages, eliminated} =
      Enum.map_reduce(stages, MapSet.new(), fn
        {:slice, st} = stage, elim ->
          case contiguous_slice_offset(st, output_ids, target) do
            {:ok, elem_offset} ->
              alias_stage =
                {:view_alias,
                 %{
                   id: st.id,
                   out_node: st.out_node,
                   src: st.input,
                   elem_offset: elem_offset,
                   shape: st.out_shape,
                   type: st.type,
                   size: st.size
                 }}

              {alias_stage, MapSet.put(elim, st.out_node)}

            :error ->
              {stage, elim}
          end

        stage, elim ->
          {stage, elim}
      end)

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {new_stages, remaining_temps}
  end

  defp contiguous_slice_offset(st, output_ids, target) do
    cond do
      MapSet.member?(output_ids, st.out_node) ->
        :error

      st.dyn_start_ids != [] ->
        :error

      not Enum.all?(st.strides, &(&1 == 1)) ->
        :error

      SymDim.static_eq?(st.size, 0) ->
        :error

      true ->
        in_dims = Tuple.to_list(st.input_shape)

        with {:ok, starts} <- normalize_static_slice_starts(st.starts, in_dims, st.lengths),
             {:ok, elem_offset} <-
               check_contiguous_slice_axes(in_dims, starts, st.lengths, :prefix, nil),
             true <- gpu_view_offset_aligned?(target, elem_offset, st.type) do
          {:ok, elem_offset}
        else
          _ -> :error
        end
    end
  end

  defp gpu_view_offset_aligned?(:gpu, elem_offset, type) do
    SymDim.static_eq?(elem_offset, 0) or
      (is_integer(elem_offset) and rem(elem_offset * Types.byte_width(type), 32) == 0)
  end

  defp gpu_view_offset_aligned?(_target, _elem_offset, _type), do: true

  defp normalize_static_slice_starts(starts, in_dims, lengths) do
    Enum.zip([starts, in_dims, lengths])
    |> Enum.reduce_while([], fn
      {{:static, 0}, _d, _l}, acc ->
        {:cont, [0 | acc]}

      {0, _d, _l}, acc ->
        {:cont, [0 | acc]}

      {{tag, v}, d, l}, acc when tag in [:static, :clamped_static] and is_integer(v) ->
        if is_integer(d) and is_integer(l) do
          {:cont, [min(max(v, 0), max(0, d - l)) | acc]}
        else
          {:halt, :error}
        end

      {v, d, l}, acc when is_integer(v) ->
        if is_integer(d) and is_integer(l) do
          {:cont, [min(max(v, 0), max(0, d - l)) | acc]}
        else
          {:halt, :error}
        end

      _, _acc ->
        {:halt, :error}
    end)
    |> case do
      :error -> :error
      rev -> {:ok, Enum.reverse(rev)}
    end
  end

  defp check_contiguous_slice_axes([], [], [], _state, nil), do: {:ok, 0}

  defp check_contiguous_slice_axes([], [], [], _state, {split_start, suffix_stride}),
    do: {:ok, SymDim.mul(split_start, suffix_stride)}

  defp check_contiguous_slice_axes([d | ds], [s | ss], [l | ls], :prefix, nil) do
    full? = s == 0 and SymDim.static_eq?(l, d)

    cond do
      full? and SymDim.static_eq?(d, 1) ->
        check_contiguous_slice_axes(ds, ss, ls, :prefix, nil)

      full? ->
        check_contiguous_slice_axes(ds, ss, ls, :suffix, nil)

      true ->
        suffix_stride = Enum.reduce(ds, 1, &SymDim.mul(&2, &1))
        check_contiguous_slice_axes(ds, ss, ls, :suffix, {s, suffix_stride})
    end
  end

  defp check_contiguous_slice_axes([d | ds], [s | ss], [l | ls], :suffix, split_info) do
    if s == 0 and SymDim.static_eq?(l, d) do
      check_contiguous_slice_axes(ds, ss, ls, :suffix, split_info)
    else
      :error
    end
  end

  ## High-Level Pattern Fusion (RMSNorm / L2Norm, Masked Softmax, FlashAttention)

  defp fuse_high_level_patterns(stages, nodes, inputs, temp_buffers, outputs, target) do
    output_ids = MapSet.new(outputs, & &1.node_id)
    {stages, elim1} = fuse_layer_norm_stages(stages, nodes, output_ids, MapSet.new())
    {stages, elim2} = fuse_rms_norm_stages(stages, nodes, output_ids, elim1)
    {stages, elim3} = fuse_cross_entropy_stages(stages, nodes, output_ids, elim2)
    {stages, elim4} = fuse_softmax_stages(stages, nodes, output_ids, elim3)
    {stages, elim5} = fuse_rope_stages(stages, nodes, output_ids, elim4)
    {stages, elim5b} = fuse_rms_norm_rope_stages(stages, output_ids, elim5, target)
    {stages, elim5c} = fuse_rope_put_slice_stages(stages, output_ids, elim5b, target)
    {stages, elim6} = fuse_split_elem_stages(stages, nodes, output_ids, elim5c)

    {stages, elim7} =
      fuse_flash_attention_stages(stages, nodes, inputs, output_ids, elim6, target)

    {stages, elim8} = fuse_qkv_post_stages(stages, output_ids, elim7, target)
    {stages, elim9} = fuse_small_n_dot_casts(stages, nodes, output_ids, elim8, target)
    {stages, elim10} = fuse_topk_norm_stages(stages, nodes, output_ids, elim9, target)
    {stages, elim11} = fuse_weighted_combine_stages(stages, nodes, output_ids, elim10, target)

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
      |> Enum.flat_map(fn
        {:view_alias, _} -> []
        stage -> stage_output_ids(stage)
      end)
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

  defp fuse_rms_norm_stages(stages, nodes, output_ids, elim) do
    consumers = count_stage_consumers(stages)

    case find_rms_norm_match(stages, nodes, output_ids, consumers) do
      nil ->
        {stages, elim}

      %{indices: drop_indices, replace_idx: rep_idx, stage: fused, drop_temps: drop_temps} = match ->
        tail_stage = Map.get(match, :tail_stage)
        repl = if tail_stage, do: [fused, tail_stage], else: [fused]
        drop_set = MapSet.new(drop_indices)

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> repl
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_rms_norm_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp find_rms_norm_match(stages, nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    # Match 4-stage contiguous chain (or DAG-linked chain):
    #   A: sq = x * x  or  pow(x, 2)
    #   B: s = sum(sq, axes: [last], keep_axes: true)
    #   C: inv = rsqrt(s / denom + eps)  (or 1 / sqrt(...), or rsqrt(s + eps))
    #   D: out = [as_type](x * broadcast(inv)) [* broadcast(shift + gamma)]
    Enum.find_value(indexed, fn
      {{:reduce, %{op: :sum, type: t, input_type: t, keep_axes: true} = red}, red_idx}
      when t in @fast_float_types ->
        rank = tuple_size(red.input_shape)
        last_ax = rank - 1
        cols = elem(red.input_shape, last_ax)

        rows =
          red.input_shape
          |> Tuple.to_list()
          |> List.delete_at(last_ax)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        cols_ok? = SymDim.static_gte?(cols, 16) or not SymDim.static_int?(cols)

        if rank >= 1 and red.axes == [last_ax] and cols_ok? and
             not SymDim.static_eq?(rows, 0) and
             not MapSet.member?(output_ids, red.input) and
             not MapSet.member?(output_ids, red.out_node) and
             Map.get(consumers, red.input, 0) == 1 and
             Map.get(consumers, red.out_node, 0) == 1 do
          with {{:fused_elem, %{type: ^t} = sq_st} = _sq_stage, sq_idx} <-
                 find_stage_producing_any(indexed, red.input),
               {:ok, x_id, inline_in_cast} <-
                 match_square_stage(sq_st, red.input, t, output_ids, consumers, nodes),
               {{:fused_elem, %{type: ^t} = inv_st} = inv_stage, inv_idx} <-
                 find_sole_consumer_stage(indexed, red.out_node, red_idx),
               true <- single_output_stage?(inv_stage),
               true <- not MapSet.member?(output_ids, inv_st.out_node),
               true <- Map.get(consumers, inv_st.out_node, 0) == 1,
               {:ok, norm_mode, denom, eps} <- match_rsqrt_stage(inv_st, red.out_node),
               {{:fused_elem, out_st} = out_stage, out_idx} <-
                 find_sole_consumer_stage(indexed, inv_st.out_node, inv_idx),
               true <- single_output_stage?(out_stage) do
            smap = Map.new(out_st.nodes, &{&1.id, &1})

            Enum.find_value(Enum.reverse(out_st.nodes), fn cut_node ->
              out_t = cut_node.type

              if cut_node.shape == red.input_shape and
                   (out_t == t or (t == {:f, 32} and out_t in [{:f, 16}, {:bf, 16}])) do
                with {:ok, gamma_id, gamma_type, gamma_shift, gamma_shift_type,
                      cast_before_gamma?} <-
                       match_norm_apply_node(
                         smap,
                         cut_node.id,
                         cut_node.shape,
                         x_id,
                         inv_st.out_node,
                         norm_mode,
                         cols,
                         t,
                         out_t,
                         nodes
                       ),
                     inline_drop = if(inline_in_cast != nil, do: [x_id], else: []),
                     base_drop_temps = inline_drop ++ [red.input, red.out_node, inv_st.out_node],
                     {:ok, tail_stage} <-
                       split_fused_elem_stage(out_st, cut_node.id, base_drop_temps, nodes) do
                  tail_inputs = if tail_stage, do: elem(tail_stage, 1).inputs, else: []

                  {gamma_id, gamma_type, gamma_shift, gamma_shift_type, g_drop_idxs, g_drop_temps} =
                    maybe_fold_rms_gamma_shift(
                      indexed,
                      gamma_id,
                      gamma_type,
                      gamma_shift,
                      gamma_shift_type,
                      output_ids,
                      consumers,
                      nodes,
                      tail_inputs
                    )

                  keep_inputs =
                    if(gamma_id != nil, do: [gamma_id], else: []) ++ tail_inputs

                  {in_id, in_type, cast_drop_idxs, cast_drop_temps} =
                    case inline_in_cast do
                      {raw_x_id, raw_x_t} ->
                        {raw_x_id, raw_x_t, [], []}

                      nil ->
                        maybe_fold_ln_input_cast(
                          indexed,
                          x_id,
                          t,
                          [sq_idx, red_idx, inv_idx, out_idx],
                          output_ids,
                          consumers,
                          nodes,
                          keep_inputs
                        )
                    end

                  fused =
                    {:rms_norm,
                     %{
                       id: out_st.id,
                       out_node: cut_node.id,
                       input: in_id,
                       input_type: in_type,
                       gamma: gamma_id,
                       gamma_type: gamma_type,
                       gamma_shift: gamma_shift * 1.0,
                       gamma_shift_type: gamma_shift_type || out_t,
                       cast_before_gamma?: cast_before_gamma?,
                       denom: denom * 1.0,
                       eps: eps * 1.0,
                       rows: rows,
                       cols: cols,
                       out_shape: cut_node.shape,
                       type: out_t,
                       size: Types.shape_size(cut_node.shape)
                     }}

                  %{
                    indices:
                      Enum.uniq(cast_drop_idxs ++ g_drop_idxs ++ [sq_idx, red_idx, inv_idx]),
                    replace_idx: out_idx,
                    stage: fused,
                    tail_stage: tail_stage,
                    drop_temps: Enum.uniq(cast_drop_temps ++ g_drop_temps ++ base_drop_temps)
                  }
                else
                  _ -> nil
                end
              end
            end)
          else
            _ -> nil
          end
        end

      _ ->
        nil
    end)
  end

  defp match_square_stage(%{nodes: st_nodes} = sq_st, sq_id, work_t, output_ids, consumers, nodes) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    outs = Map.get(sq_st, :out_nodes, [sq_st.out_node])

    case match_square_expr(sq_id, smap) do
      {:ok, x_id} ->
        cond do
          outs == [sq_id] and not Map.has_key?(smap, x_id) ->
            {:ok, x_id, nil}

          length(outs) == 2 and x_id in outs and sq_id in outs and
            work_t == {:f, 32} and
            not MapSet.member?(output_ids, x_id) and
              Map.get(consumers, x_id, 0) == 1 ->
            case Map.get(smap, x_id) do
              %{op: :as_type, args: [raw_x_id], type: {:f, 32}} ->
                raw_node = Map.fetch!(nodes, raw_x_id)

                if not Map.has_key?(smap, raw_x_id) and
                     raw_node.type in [{:f, 16}, {:bf, 16}] do
                  {:ok, x_id, {raw_x_id, raw_node.type}}
                else
                  :error
                end

              _ ->
                :error
            end

          true ->
            :error
        end

      :error ->
        :error
    end
  end

  defp match_rsqrt_stage(%{nodes: st_nodes, out_node: out_id, type: inv_t}, sum_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    pow_wide_ok? = inv_t in [{:f, 32}, {:f, 64}]

    {mode, add_id, require_pos_eps?} =
      case Map.get(smap, out_id) do
        %{op: :rsqrt, args: [aid]} ->
          {:rsqrt, aid, false}

        %{op: :sqrt, args: [aid]} ->
          {:sqrt, aid, false}

        %{op: :divide, args: [one_id, inner_id]} ->
          with {:ok, v} when v == 1.0 <- eval_const_node(one_id, smap) do
            case Map.get(smap, inner_id) do
              %{op: :sqrt, args: [aid]} ->
                {:rsqrt, aid, false}

              %{op: :pow, args: [aid, exp_id]} when pow_wide_ok? ->
                case eval_const_node(exp_id, smap) do
                  {:ok, e} when e == 0.5 -> {:rsqrt, aid, true}
                  _ -> {nil, nil, false}
                end

              _ ->
                {nil, nil, false}
            end
          else
            _ -> {nil, nil, false}
          end

        %{op: :pow, args: [aid, exp_id]} when pow_wide_ok? ->
          case eval_const_node(exp_id, smap) do
            {:ok, e} when e == -0.5 -> {:rsqrt, aid, true}
            {:ok, e} when e == 0.5 -> {:sqrt, aid, true}
            _ -> {nil, nil, false}
          end

        _ ->
          {nil, nil, false}
      end

    with true <- is_integer(add_id),
         %{op: :add, args: [a1, a2]} <- Map.get(smap, add_id),
         {:ok, denom, eps} <-
           match_scaled_plus_eps(a1, a2, sum_id, smap) ||
             match_scaled_plus_eps(a2, a1, sum_id, smap),
         true <- not require_pos_eps? or eps > 0 do
      {:ok, mode, denom, eps}
    else
      _ -> :error
    end
  end

  defp match_scaled_plus_eps(eps_id, expr_id, sum_id, smap) do
    with {:ok, eps} when is_number(eps) <- eval_const_node(eps_id, smap) do
      cond do
        expr_id == sum_id ->
          {:ok, 1.0, eps}

        match?(%{op: :divide, args: [^sum_id, _]}, Map.get(smap, expr_id)) ->
          %{args: [^sum_id, d_id]} = Map.get(smap, expr_id)

          case eval_const_node(d_id, smap) do
            {:ok, d} when is_number(d) and d > 0 -> {:ok, d * 1.0, eps}
            _ -> nil
          end

        match?(%{op: :multiply, args: [_, _]}, Map.get(smap, expr_id)) ->
          %{args: [m1, m2]} = Map.get(smap, expr_id)

          cond do
            m1 == sum_id ->
              case eval_const_node(m2, smap) do
                {:ok, c} when is_number(c) and c > 0 -> {:ok, 1.0 / c, eps}
                _ -> nil
              end

            m2 == sum_id ->
              case eval_const_node(m1, smap) do
                {:ok, c} when is_number(c) and c > 0 -> {:ok, 1.0 / c, eps}
                _ -> nil
              end

            true ->
              nil
          end

        true ->
          nil
      end
    else
      _ -> nil
    end
  end

  defp match_norm_apply_node(
         smap,
         out_id,
         shape,
         x_id,
         inv_id,
         norm_mode,
         cols,
         work_t,
         out_t,
         all_nodes
       ) do
    rank = tuple_size(shape)
    last_ax = rank - 1

    is_inv_bcast = fn id ->
      identity_bcast?(Map.get(smap, id), inv_id, rank)
    end

    is_norm_pair = fn node ->
      case {norm_mode, node} do
        {:rsqrt, %{op: :multiply, args: [a, b]}} ->
          (a == x_id and is_inv_bcast.(b)) or (b == x_id and is_inv_bcast.(a))

        {:sqrt, %{op: :divide, args: [a, b]}} ->
          a == x_id and is_inv_bcast.(b)

        _ ->
          false
      end
    end

    base_norm_cast = fn id ->
      case Map.get(smap, id) do
        %{op: :as_type, args: [cid], type: ^out_t} when out_t != work_t ->
          if is_norm_pair.(Map.get(smap, cid)), do: {:ok, true}, else: :error

        _ ->
          if is_norm_pair.(Map.get(smap, id)), do: {:ok, false}, else: :error
      end
    end

    extract_gamma = fn id ->
      extract_rms_gamma_expr(id, smap, cols, [out_t, work_t], last_ax, all_nodes)
    end

    # Optional outer as_type(..., out_t) wrapping the full RMSNorm apply expression
    core_id =
      case Map.get(smap, out_id) do
        %{op: :as_type, args: [cid], type: ^out_t} when out_t != work_t -> cid
        _ -> out_id
      end

    case Map.get(smap, core_id) do
      node when is_map(node) ->
        cond do
          is_norm_pair.(node) ->
            {:ok, nil, out_t, 0.0, nil, false}

          match?(%{op: :multiply, args: [_, _]}, node) ->
            %{args: [a, b]} = node

            case base_norm_cast.(a) do
              {:ok, cbg} ->
                case extract_gamma.(b) do
                  {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t, cbg}
                  :error -> :error
                end

              :error ->
                case base_norm_cast.(b) do
                  {:ok, cbg} ->
                    case extract_gamma.(a) do
                      {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t, cbg}
                      :error -> :error
                    end

                  :error ->
                    if norm_mode == :rsqrt do
                      case match_triple_mul(a, b, x_id, is_inv_bcast, extract_gamma, smap) ||
                             match_triple_mul(b, a, x_id, is_inv_bcast, extract_gamma, smap) do
                        {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t, false}
                        _ -> :error
                      end
                    else
                      :error
                    end
                end
            end

          true ->
            :error
        end

      _ ->
        :error
    end
  end

  defp lossless_float_widening_cast?(src_t, dst_t) do
    src_t == dst_t or
      (src_t in [{:f, 16}, {:bf, 16}] and dst_t in [{:f, 32}, {:f, 64}]) or
      (src_t == {:f, 32} and dst_t == {:f, 64})
  end

  defp extract_rms_gamma_expr(
         id,
         smap,
         cols,
         allowed_types,
         last_ax,
         all_nodes,
         allow_shift? \\ true
       ) do
    case Map.get(smap, id) do
      %{op: :as_type, args: [cid], type: dst_t} ->
        src_node = Map.get(smap, cid) || Map.fetch!(all_nodes, cid)

        if lossless_float_widening_cast?(src_node.type, dst_t) do
          next_allow_shift? = allow_shift? and src_node.type == dst_t

          extract_rms_gamma_expr(
            cid,
            smap,
            cols,
            allowed_types,
            last_ax,
            all_nodes,
            next_allow_shift?
          )
        else
          :error
        end

      %{op: :add, args: [a, b], type: op_t} when allow_shift? ->
        with {:ok, c} when is_number(c) <- eval_const_node(a, smap),
             {:ok, gid, gt, s, st_t} <-
               extract_rms_gamma_expr(b, smap, cols, allowed_types, last_ax, all_nodes, true),
             true <- is_nil(st_t) or st_t == op_t do
          {:ok, gid, gt, s + c * 1.0, op_t}
        else
          _ ->
            with {:ok, c} when is_number(c) <- eval_const_node(b, smap),
                 {:ok, gid, gt, s, st_t} <-
                   extract_rms_gamma_expr(a, smap, cols, allowed_types, last_ax, all_nodes, true),
                 true <- is_nil(st_t) or st_t == op_t do
              {:ok, gid, gt, s + c * 1.0, op_t}
            else
              _ -> :error
            end
        end

      %{op: :subtract, args: [a, b], type: op_t} when allow_shift? ->
        with {:ok, c} when is_number(c) <- eval_const_node(b, smap),
             {:ok, gid, gt, s, st_t} <-
               extract_rms_gamma_expr(a, smap, cols, allowed_types, last_ax, all_nodes, true),
             true <- is_nil(st_t) or st_t == op_t do
          {:ok, gid, gt, s - c * 1.0, op_t}
        else
          _ -> :error
        end

      %{op: :broadcast, args: [gid], axes: axes} ->
        if Map.has_key?(smap, gid) do
          extract_rms_gamma_expr(
            gid,
            smap,
            cols,
            allowed_types,
            last_ax,
            all_nodes,
            allow_shift?
          )
        else
          gnode = Map.fetch!(all_nodes, gid)

          if gnode.op not in [:constant, :sym_constant] and
               gnode.type in allowed_types and
               ((gnode.shape == {cols} and axes == [last_ax]) or
                  (Types.shape_size(gnode.shape) == cols and
                     elem(gnode.shape, tuple_size(gnode.shape) - 1) == cols and
                     List.last(axes) == last_ax)) do
            {:ok, gid, gnode.type, 0.0, nil}
          else
            :error
          end
        end

      %{op: :reshape, args: [gid], shape: rshape} ->
        if Map.has_key?(smap, gid) do
          extract_rms_gamma_expr(
            gid,
            smap,
            cols,
            allowed_types,
            last_ax,
            all_nodes,
            allow_shift?
          )
        else
          gnode = Map.fetch!(all_nodes, gid)
          grank = tuple_size(gnode.shape)
          rrank = tuple_size(rshape)

          if gnode.op not in [:constant, :sym_constant] and
               gnode.type in allowed_types and
               grank >= 1 and rrank >= 1 and rrank - 1 == last_ax and
               Types.shape_size(gnode.shape) == cols and
               elem(gnode.shape, grank - 1) == cols and
               Types.shape_size(rshape) == cols and
               elem(rshape, rrank - 1) == cols do
            {:ok, gid, gnode.type, 0.0, nil}
          else
            :error
          end
        end

      nil ->
        gnode = Map.fetch!(all_nodes, id)

        if last_ax == 0 and gnode.op not in [:constant, :sym_constant] and
             gnode.type in allowed_types and gnode.shape == {cols} do
          {:ok, id, gnode.type, 0.0, nil}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp maybe_fold_rms_gamma_shift(
         _indexed,
         nil,
         gamma_type,
         shift,
         shift_type,
         _output_ids,
         _consumers,
         _all_nodes,
         _tail_inputs
       ),
       do: {nil, gamma_type, shift, shift_type, [], []}

  defp maybe_fold_rms_gamma_shift(
         indexed,
         gamma_id,
         gamma_type,
         shift,
         shift_type,
         output_ids,
         consumers,
         all_nodes,
         tail_inputs
       ) do
    if gamma_id in tail_inputs or not can_drop_node?(gamma_id, 1, output_ids, consumers) do
      {gamma_id, gamma_type, shift, shift_type, [], []}
    else
      case find_stage_producing_any(indexed, gamma_id) do
        {{:fused_elem, g_st} = g_stage, g_idx} ->
          if single_output_stage?(g_stage) do
            smap = Map.new(g_st.nodes, &{&1.id, &1})

            case extract_upstream_gamma_shift(g_st.out_node, smap, all_nodes) do
              {:ok, raw_id, raw_type, extra_shift, extra_shift_type} ->
                compatible_shift? =
                  extra_shift == 0.0 or shift == 0.0 or is_nil(shift_type) or
                    is_nil(extra_shift_type) or shift_type == extra_shift_type

                if compatible_shift? do
                  eff_shift_type = shift_type || extra_shift_type
                  {raw_id, raw_type, shift + extra_shift, eff_shift_type, [g_idx], [gamma_id]}
                else
                  {gamma_id, gamma_type, shift, shift_type, [], []}
                end

              :error ->
                {gamma_id, gamma_type, shift, shift_type, [], []}
            end
          else
            {gamma_id, gamma_type, shift, shift_type, [], []}
          end

        _ ->
          {gamma_id, gamma_type, shift, shift_type, [], []}
      end
    end
  end

  defp extract_upstream_gamma_shift(id, smap, all_nodes, allow_shift? \\ true) do
    case Map.get(smap, id) do
      %{op: :as_type, args: [cid], type: dst_t} ->
        src_node = Map.get(smap, cid) || Map.fetch!(all_nodes, cid)

        if lossless_float_widening_cast?(src_node.type, dst_t) do
          next_allow_shift? = allow_shift? and src_node.type == dst_t
          extract_upstream_gamma_shift(cid, smap, all_nodes, next_allow_shift?)
        else
          :error
        end

      %{op: :add, args: [a, b], type: op_t} when allow_shift? ->
        with {:ok, c} when is_number(c) <- eval_const_node(a, smap),
             {:ok, raw_id, raw_t, s, st_t} <-
               extract_upstream_gamma_shift(b, smap, all_nodes, true),
             true <- is_nil(st_t) or st_t == op_t do
          {:ok, raw_id, raw_t, s + c * 1.0, op_t}
        else
          _ ->
            with {:ok, c} when is_number(c) <- eval_const_node(b, smap),
                 {:ok, raw_id, raw_t, s, st_t} <-
                   extract_upstream_gamma_shift(a, smap, all_nodes, true),
                 true <- is_nil(st_t) or st_t == op_t do
              {:ok, raw_id, raw_t, s + c * 1.0, op_t}
            else
              _ -> :error
            end
        end

      %{op: :subtract, args: [a, b], type: op_t} when allow_shift? ->
        with {:ok, c} when is_number(c) <- eval_const_node(b, smap),
             {:ok, raw_id, raw_t, s, st_t} <-
               extract_upstream_gamma_shift(a, smap, all_nodes, true),
             true <- is_nil(st_t) or st_t == op_t do
          {:ok, raw_id, raw_t, s - c * 1.0, op_t}
        else
          _ -> :error
        end

      nil ->
        node = Map.fetch!(all_nodes, id)

        if node.op not in [:constant, :sym_constant] and node.type in @fast_float_types do
          {:ok, id, node.type, 0.0, nil}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp match_triple_mul(inner_id, outer_id, x_id, is_inv_bcast, extract_gamma, smap) do
    with %{op: :multiply, args: [m1, m2]} <- Map.get(smap, inner_id) do
      cond do
        # (x * bcast(inv)) * gamma_expr
        (m1 == x_id and is_inv_bcast.(m2)) or (m2 == x_id and is_inv_bcast.(m1)) ->
          case extract_gamma.(outer_id) do
            {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t}
            :error -> nil
          end

        # (bcast(inv) * gamma_expr) * x
        outer_id == x_id and is_inv_bcast.(m1) ->
          case extract_gamma.(m2) do
            {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t}
            :error -> nil
          end

        outer_id == x_id and is_inv_bcast.(m2) ->
          case extract_gamma.(m1) do
            {:ok, gid, gt, shift, st_t} -> {:ok, gid, gt, shift, st_t}
            :error -> nil
          end

        true ->
          nil
      end
    else
      _ -> nil
    end
  end

  defp fuse_softmax_stages(stages, nodes, output_ids, elim) do
    consumers = count_stage_consumers(stages)

    case find_softmax_match(stages, nodes, output_ids, consumers) do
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
        fuse_softmax_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp find_softmax_match(stages, nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:reduce, %{op: :reduce_max, type: t, input_type: t, keep_axes: true} = rmax}, rmax_idx}
      when t in @fast_float_types ->
        rank = tuple_size(rmax.input_shape)
        last_ax = rank - 1
        cols = elem(rmax.input_shape, last_ax)

        rows =
          rmax.input_shape
          |> Tuple.to_list()
          |> List.delete_at(last_ax)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        src_id = rmax.input
        cols_ok? = SymDim.static_gte?(cols, 1) or not SymDim.static_int?(cols)

        if rmax.axes == [last_ax] and cols_ok? and not SymDim.static_eq?(rows, 0) and
             not MapSet.member?(output_ids, rmax.out_node) and
             Map.get(consumers, rmax.out_node, 0) == 1 do
          with {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
                 find_sole_consumer_stage(indexed, rmax.out_node, rmax_idx),
               true <- single_output_stage?(exp_stage),
               true <- match_exp_sub_max_stage?(exp_st, src_id, rmax.out_node),
               true <- not MapSet.member?(output_ids, exp_st.out_node),
               true <- Map.get(consumers, exp_st.out_node, 0) == 2,
               {{:reduce, rsum}, rsum_idx} <-
                 find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
               true <- not MapSet.member?(output_ids, rsum.out_node),
               true <- Map.get(consumers, rsum.out_node, 0) == 1,
               {:ok, div_st, div_idx, out_t, inv_drop_idxs, inv_drop_temps} <-
                 match_softmax_norm_tail(
                   indexed,
                   rsum.out_node,
                   rsum_idx,
                   exp_st.out_node,
                   t,
                   output_ids,
                   consumers
                 ) do
            # Optionally fold an upstream sole-consumer scale + mask/bias stage right into softmax!
            {in_id, scale, mask_id, mask_type, mask_shape, mask_mode, mask_fill, mask_additive?,
             extra_drop_idx, extra_drop_temp} =
              maybe_match_pre_mask_stage(
                indexed,
                src_id,
                rmax.input_shape,
                t,
                output_ids,
                consumers,
                nodes
              )

            fused =
              {:softmax,
               %{
                 id: div_st.id,
                 out_node: div_st.out_node,
                 input: in_id,
                 input_type: t,
                 in_shape: rmax.input_shape,
                 scale: scale,
                 mask: mask_id,
                 mask_type: mask_type,
                 mask_shape: mask_shape,
                 mask_mode: mask_mode,
                 mask_fill: mask_fill,
                 mask_additive?: mask_additive?,
                 rows: rows,
                 cols: cols,
                 out_shape: div_st.shape,
                 type: out_t,
                 size: div_st.size
               }}

            %{
              indices: extra_drop_idx ++ [rmax_idx, exp_idx, rsum_idx | inv_drop_idxs],
              replace_idx: div_idx,
              stage: fused,
              drop_temps:
                extra_drop_temp ++
                  [rmax.out_node, exp_st.out_node, rsum.out_node | inv_drop_temps]
            }
          else
            _ -> nil
          end
        end

      _ ->
        nil
    end)
  end

  defp match_softmax_norm_tail(indexed, rsum_out, rsum_idx, exp_out, t, output_ids, consumers) do
    case find_sole_consumer_stage(indexed, rsum_out, rsum_idx) do
      {{:fused_elem, %{type: out_t} = div_st} = div_stage, div_idx} ->
        if single_output_stage?(div_stage) and
             (out_t == t or (t == {:f, 32} and out_t in [{:f, 16}, {:bf, 16}])) and
             match_div_sum_stage?(div_st, exp_out, rsum_out, out_t != t) do
          {:ok, div_st, div_idx, out_t, [], []}
        else
          # Try Axon 2-op reciprocal form: inv = 1.0 / sum -> out = exp * broadcast(inv)
          with true <- single_output_stage?(div_stage) and out_t == t,
               true <- not MapSet.member?(output_ids, div_st.out_node),
               true <- Map.get(consumers, div_st.out_node, 0) == 1,
               true <- match_reciprocal_sum_stage?(div_st, rsum_out),
               {{:fused_elem, %{type: mul_out_t} = mul_st} = mul_stage, mul_idx} <-
                 find_sole_consumer_stage(indexed, div_st.out_node, div_idx),
               true <- single_output_stage?(mul_stage),
               true <- mul_out_t == t or (t == {:f, 32} and mul_out_t in [{:f, 16}, {:bf, 16}]),
               true <- match_mul_inv_stage?(mul_st, exp_out, div_st.out_node, mul_out_t != t) do
            {:ok, mul_st, mul_idx, mul_out_t, [div_idx], [div_st.out_node]}
          else
            _ -> :error
          end
        end

      _ ->
        :error
    end
  end

  defp unwrap_trailing_reshapes(id, smap, expected_size) do
    case Map.get(smap, id) do
      %{op: :reshape, args: [inner_id], shape: sh} ->
        if Types.shape_size(sh) == expected_size do
          unwrap_trailing_reshapes(inner_id, smap, expected_size)
        else
          id
        end

      _ ->
        id
    end
  end

  defp match_reciprocal_sum_stage?(%{nodes: st_nodes, out_node: out_id}, sum_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :divide, args: [one_id, ^sum_id]} ->
        match?({:ok, v} when v == 1.0, eval_const_node(one_id, smap))

      %{op: :pow, args: [^sum_id, neg1_id]} ->
        match?({:ok, v} when v == -1.0, eval_const_node(neg1_id, smap))

      _ ->
        false
    end
  end

  defp match_mul_inv_stage?(
         %{nodes: st_nodes, out_node: out_id, inputs: inputs, size: size},
         exp_id,
         inv_id,
         has_cast?
       ) do
    if Enum.sort(inputs) != Enum.sort([exp_id, inv_id]) do
      false
    else
      smap = Map.new(st_nodes, &{&1.id, &1})
      core_id = unwrap_trailing_reshapes(out_id, smap, size)

      mul_id =
        if has_cast? do
          case Map.get(smap, core_id) do
            %{op: :as_type, args: [inner_id]} -> unwrap_trailing_reshapes(inner_id, smap, size)
            _ -> nil
          end
        else
          core_id
        end

      case Map.get(smap, mul_id) do
        %{op: :multiply, args: [^exp_id, ib_id], shape: mul_shape} ->
          ib_id == inv_id or identity_bcast?(Map.get(smap, ib_id), inv_id, tuple_size(mul_shape))

        %{op: :multiply, args: [ib_id, ^exp_id], shape: mul_shape} ->
          ib_id == inv_id or identity_bcast?(Map.get(smap, ib_id), inv_id, tuple_size(mul_shape))

        _ ->
          false
      end
    end
  end

  defp match_exp_sub_max_stage?(
         %{nodes: st_nodes, out_node: out_id, shape: shape},
         src_id,
         max_id
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    with %{op: :exp, args: [sub_id]} <- Map.get(smap, out_id),
         %{op: :subtract, args: [^src_id, mb_id]} <- Map.get(smap, sub_id),
         true <-
           mb_id == max_id or identity_bcast?(Map.get(smap, mb_id), max_id, tuple_size(shape)) do
      true
    else
      _ -> false
    end
  end

  defp match_div_sum_stage?(
         %{nodes: st_nodes, out_node: out_id, inputs: inputs, size: size},
         exp_id,
         sum_id,
         has_cast?
       ) do
    if Enum.sort(inputs) != Enum.sort([exp_id, sum_id]) do
      false
    else
      smap = Map.new(st_nodes, &{&1.id, &1})
      core_id = unwrap_trailing_reshapes(out_id, smap, size)

      div_id =
        if has_cast? do
          case Map.get(smap, core_id) do
            %{op: :as_type, args: [inner_id]} -> unwrap_trailing_reshapes(inner_id, smap, size)
            _ -> nil
          end
        else
          core_id
        end

      with %{op: :divide, args: [^exp_id, sb_id], shape: div_shape} <- Map.get(smap, div_id),
           true <-
             sb_id == sum_id or
               identity_bcast?(Map.get(smap, sb_id), sum_id, tuple_size(div_shape)) do
        true
      else
        _ -> false
      end
    end
  end

  defp maybe_match_pre_mask_stage(
         indexed,
         src_id,
         input_shape,
         dtype,
         output_ids,
         consumers,
         all_nodes
       ) do
    # src_id is consumed by rmax AND exp_st (exactly 2 consumers!)
    if not MapSet.member?(output_ids, src_id) and Map.get(consumers, src_id, 0) == 2 do
      case find_stage_producing(indexed, src_id) do
        {{:fused_elem, pre_st}, pre_idx} ->
          case match_scale_mask_stage(pre_st, input_shape, dtype, indexed, all_nodes) do
            {:ok, x_id, scale, mask_id, mask_type, mask_shape, mask_mode, fill_val,
             mask_additive?} ->
              {x_id, scale, mask_id, mask_type, mask_shape, mask_mode, fill_val, mask_additive?,
               [pre_idx], [src_id]}

            :error ->
              {src_id, nil, nil, nil, nil, nil, nil, false, [], []}
          end

        _ ->
          {src_id, nil, nil, nil, nil, nil, nil, false, [], []}
      end
    else
      {src_id, nil, nil, nil, nil, nil, nil, false, [], []}
    end
  end

  defp match_scale_mask_stage(
         %{nodes: st_nodes, out_node: out_id},
         out_shape,
         dtype,
         indexed,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :select, args: [mask_expr_id, true_id, false_id]} ->
        with {:ok, fill_val} <- eval_const_node(false_id, smap),
             {:ok, mask_id, mask_shape, mask_mode} <-
               extract_mask_input(mask_expr_id, out_shape, smap, all_nodes),
             {:ok, x_id, scale} <-
               extract_optional_scale(true_id, smap, all_nodes, out_shape, dtype) do
          norm_fill = if fill_val == :neg_infinity, do: :neg_infinity, else: fill_val * 1.0
          {:ok, x_id, scale, mask_id, {:u, 8}, mask_shape, mask_mode, norm_fill, false}
        else
          _ -> :error
        end

      %{op: :add, args: [a, b]} ->
        match_additive_scale_mask(a, b, out_shape, dtype, smap, indexed, all_nodes) ||
          match_additive_scale_mask(b, a, out_shape, dtype, smap, indexed, all_nodes) ||
          :error

      %{op: op} when op in [:multiply, :divide] ->
        case extract_optional_scale(out_id, smap, all_nodes, out_shape, dtype) do
          {:ok, x_id, scale} when is_number(scale) ->
            {:ok, x_id, scale, nil, nil, nil, nil, nil, false}

          _ ->
            :error
        end

      _ ->
        :error
    end
  end

  defp match_additive_scale_mask(
         scores_id,
         bias_id,
         out_shape,
         dtype,
         smap,
         indexed,
         all_nodes
       ) do
    with {:ok, x_id, scale} <-
           extract_optional_scale(scores_id, smap, all_nodes, out_shape, dtype),
         {:ok, mask_id, mask_type, mask_shape, mask_mode, fill_val, mask_additive?} <-
           extract_additive_bias_input(bias_id, out_shape, smap, indexed, all_nodes) do
      {:ok, x_id, scale, mask_id, mask_type, mask_shape, mask_mode, fill_val, mask_additive?}
    else
      _ -> nil
    end
  end

  defp extract_additive_bias_input(expr_id, out_shape, smap, indexed, all_nodes) do
    case eval_const_node(expr_id, smap) do
      {:ok, v} when is_number(v) and v == 0.0 ->
        {:ok, nil, nil, nil, nil, nil, false}

      _ ->
        case extract_inline_select_bias(expr_id, out_shape, smap, all_nodes) do
          {:ok, mask_id, mask_shape, mask_mode, norm_fill} ->
            {:ok, mask_id, {:u, 8}, mask_shape, mask_mode, norm_fill, true}

          :error ->
            case extract_external_float_bias(expr_id, out_shape, smap, indexed, all_nodes) do
              {:ok, bid, btype, bshape, mode, kind} ->
                {:ok, bid, btype, bshape, mode, kind, false}

              :error ->
                :error
            end
        end
    end
  end

  defp extract_inline_select_bias(expr_id, out_shape, smap, all_nodes) do
    {sel_id, outer_axes} =
      case Map.get(smap, expr_id) do
        %{op: :broadcast, args: [cid], axes: ax} -> {cid, ax}
        _ -> {expr_id, nil}
      end

    case Map.get(smap, sel_id) do
      %{op: :select, args: [mask_expr_id, zero_id, fill_id]} ->
        with {:ok, z} when is_number(z) and z == 0.0 <- eval_const_node(zero_id, smap),
             {:ok, fill_val} <- eval_const_node(fill_id, smap),
             true <-
               fill_val == :neg_infinity or (is_number(fill_val) and fill_val <= -1.0e4),
             {:ok, mask_id, mask_shape, mask_mode} <-
               extract_mask_input_with_outer(
                 mask_expr_id,
                 outer_axes,
                 out_shape,
                 smap,
                 all_nodes
               ) do
          norm_fill = if fill_val == :neg_infinity, do: :neg_infinity, else: fill_val * 1.0
          {:ok, mask_id, mask_shape, mask_mode, norm_fill}
        else
          _ -> :error
        end

      _ ->
        :error
    end
  end

  defp extract_mask_input_with_outer(mask_expr_id, nil, out_shape, smap, all_nodes) do
    extract_mask_input(mask_expr_id, out_shape, smap, all_nodes)
  end

  defp extract_mask_input_with_outer(mask_expr_id, outer_axes, out_shape, smap, all_nodes) do
    {mid, inner_axes} =
      case Map.get(smap, mask_expr_id) do
        %{op: :broadcast, args: [cid], axes: ax} -> {cid, ax}
        nil -> {mask_expr_id, :direct}
        _ -> {nil, nil}
      end

    if is_integer(mid) and not Map.has_key?(smap, mid) do
      mnode = Map.fetch!(all_nodes, mid)

      composed_axes =
        case inner_axes do
          :direct -> outer_axes
          ax when is_list(ax) -> Enum.map(ax, &Enum.at(outer_axes, &1))
          _ -> nil
        end

      if mnode.type == {:u, 8} and is_list(composed_axes) do
        case classify_mask_broadcast(mnode.shape, composed_axes, out_shape) do
          {:ok, mode} -> {:ok, mid, mnode.shape, mode}
          :error -> :error
        end
      else
        :error
      end
    else
      :error
    end
  end

  defp extract_external_float_bias(expr_id, out_shape, smap, indexed, all_nodes) do
    {bid, axes} =
      case Map.get(smap, expr_id) do
        %{op: :broadcast, args: [cid], axes: ax} -> {cid, ax}
        nil -> {expr_id, :direct}
        _ -> {nil, nil}
      end

    if is_integer(bid) and not Map.has_key?(smap, bid) do
      bnode = Map.fetch!(all_nodes, bid)

      cond do
        bnode.type not in @fast_float_types ->
          :error

        upstream_zero_bias_stage?(indexed, bid) ->
          {:ok, nil, nil, nil, nil, nil}

        true ->
          case classify_mask_broadcast(bnode.shape, axes, out_shape) do
            {:ok, mode} ->
              kind =
                if upstream_binary_mask_bias_stage?(indexed, bid),
                  do: :bias_binary,
                  else: :bias_general

              {:ok, bid, bnode.type, bnode.shape, mode, kind}

            :error ->
              :error
          end
      end
    else
      :error
    end
  end

  defp upstream_zero_bias_stage?(indexed, bid) do
    raw_id = unwrap_readonly_view_alias(indexed, bid)

    case find_stage_producing(indexed, raw_id) do
      {{:fused_elem, %{nodes: st_nodes, out_node: out_id}}, _idx} ->
        smap = Map.new(st_nodes, &{&1.id, &1})
        match?({:ok, v} when is_number(v) and v == 0.0, eval_const_node(out_id, smap))

      _ ->
        false
    end
  end

  defp extreme_neg_mask_fill?(:neg_infinity), do: true
  defp extreme_neg_mask_fill?(fv) when is_number(fv) and fv <= -1.0e37, do: true
  defp extreme_neg_mask_fill?(_), do: false

  defp upstream_binary_mask_bias_stage?(indexed, bid) do
    raw_id = unwrap_readonly_view_alias(indexed, bid)

    case find_stage_producing(indexed, raw_id) do
      {{:fused_elem, %{nodes: st_nodes, out_node: out_id}}, _idx} ->
        smap = Map.new(st_nodes, &{&1.id, &1})

        case Map.get(smap, out_id) do
          %{op: :select, args: [_m, zero_id, fill_id]} ->
            with {:ok, z} when is_number(z) and z == 0.0 <- eval_const_node(zero_id, smap),
                 {:ok, fv} <- eval_const_node(fill_id, smap) do
              extreme_neg_mask_fill?(fv)
            else
              _ -> false
            end

          _ ->
            false
        end

      _ ->
        false
    end
  end

  defp unwrap_readonly_view_alias(indexed, nid) do
    case find_stage_producing(indexed, nid) do
      {{:view_alias, va}, _idx} ->
        if zero_offset_view_alias?(va),
          do: unwrap_readonly_view_alias(indexed, va.src),
          else: nid

      _ ->
        nid
    end
  end

  defp extract_mask_input(expr_id, out_shape, smap, all_nodes) do
    {mid, axes} =
      case Map.get(smap, expr_id) do
        %{op: :broadcast, args: [cid], axes: ax} -> {cid, ax}
        nil -> {expr_id, :direct}
        _ -> {nil, nil}
      end

    if is_integer(mid) and not Map.has_key?(smap, mid) do
      mnode = Map.fetch!(all_nodes, mid)

      if mnode.type == {:u, 8} do
        case classify_mask_broadcast(mnode.shape, axes, out_shape) do
          {:ok, mode} -> {:ok, mid, mnode.shape, mode}
          :error -> :error
        end
      else
        :error
      end
    else
      :error
    end
  end

  defp classify_mask_broadcast(mshape, :direct, out_shape) when mshape == out_shape,
    do: {:ok, :full}

  defp classify_mask_broadcast(mshape, axes, out_shape)
       when mshape == out_shape and is_list(axes) do
    rank = tuple_size(out_shape)
    if axes == Enum.to_list(0..(rank - 1)//1), do: {:ok, :full}, else: :error
  end

  defp classify_mask_broadcast(mshape, axes, out_shape) when is_list(axes) do
    rank = tuple_size(out_shape)
    mdims = Tuple.to_list(mshape)

    if rank >= 2 and length(mdims) == length(axes) and axes == Enum.uniq(Enum.sort(axes)) do
      cols = elem(out_shape, rank - 1)
      seq_rows = elem(out_shape, rank - 2)
      batch = elem(out_shape, 0)

      # Map each target axis to the mask dim that lands on it (default 1 for broadcast-inserted axes)
      mapped = Map.new(Enum.zip(axes, mdims))
      c_dim = Map.get(mapped, rank - 1, 1)
      s_dim = Map.get(mapped, rank - 2, 1)
      b_dim = Map.get(mapped, 0, 1)

      non_unit_axes =
        mapped
        |> Enum.filter(fn {_ax, dim} -> not SymDim.static_eq?(dim, 1) end)
        |> Enum.map(&elem(&1, 0))
        |> Enum.sort()

      cond do
        c_dim != cols ->
          :error

        non_unit_axes == [rank - 1] ->
          {:ok, :col}

        non_unit_axes == [rank - 2, rank - 1] and s_dim == seq_rows ->
          {:ok, :seq_col}

        rank >= 3 and non_unit_axes == [0, rank - 1] and b_dim == batch ->
          {:ok, :batch_col}

        rank >= 4 and non_unit_axes == [0, rank - 2, rank - 1] and b_dim == batch and
            s_dim == seq_rows ->
          {:ok, :batch_seq_col}

        rank == 4 and non_unit_axes == [1, 2, 3] and Map.get(mapped, 1, 1) == elem(out_shape, 1) and
            s_dim == seq_rows ->
          {:ok, :head_seq_col}

        true ->
          :error
      end
    else
      :error
    end
  end

  defp classify_mask_broadcast(_, _, _), do: :error

  defp extract_optional_scale(expr_id, smap, all_nodes, out_shape, dtype) do
    case Map.get(smap, expr_id) do
      nil ->
        node = Map.fetch!(all_nodes, expr_id)

        if node.shape == out_shape and node.type == dtype,
          do: {:ok, expr_id, nil},
          else: :error

      %{op: :multiply, args: [a, b]} ->
        cond do
          is_nil(Map.get(smap, a)) ->
            with {:ok, s} when is_number(s) <- eval_const_node(b, smap),
                 %{shape: ^out_shape, type: ^dtype} <- Map.fetch!(all_nodes, a) do
              {:ok, a, s * 1.0}
            else
              _ -> :error
            end

          is_nil(Map.get(smap, b)) ->
            with {:ok, s} when is_number(s) <- eval_const_node(a, smap),
                 %{shape: ^out_shape, type: ^dtype} <- Map.fetch!(all_nodes, b) do
              {:ok, b, s * 1.0}
            else
              _ -> :error
            end

          true ->
            :error
        end

      %{op: :divide, args: [a, b]} ->
        if is_nil(Map.get(smap, a)) do
          with {:ok, denom} when is_number(denom) and denom != 0 <- eval_const_node(b, smap),
               %{shape: ^out_shape, type: ^dtype} <- Map.fetch!(all_nodes, a) do
            {:ok, a, 1.0 / denom}
          else
            _ -> :error
          end
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp find_stage_producing(indexed, node_id) do
    Enum.find(indexed, fn {{_k, st}, _idx} -> Map.get(st, :out_node) == node_id end)
  end

  defp find_sole_consumer_stage(indexed, node_id, after_idx) do
    Enum.find(indexed, fn {stage, idx} ->
      idx > after_idx and node_id in stage_input_ids(stage)
    end)
  end

  defp find_reduce_consumer(indexed, node_id, op, axis, dtype, after_idx) do
    Enum.find(indexed, fn
      {{:reduce, %{op: ^op, input: ^node_id, axes: [^axis], keep_axes: true, type: ^dtype}}, idx}
      when idx > after_idx ->
        true

      _ ->
        false
    end)
  end

  @max_exact_f64_int 9_007_199_254_740_992

  defp eval_const_node(id, smap) do
    case eval_const_node_memo(id, smap, %{}) do
      {{:ok, v}, _memo} when is_integer(v) ->
        if abs(v) <= @max_exact_f64_int, do: {:ok, v * 1.0}, else: :error

      {res, _memo} ->
        res
    end
  end

  defp eval_const_node_memo(id, smap, memo) do
    case Map.fetch(memo, id) do
      {:ok, cached} ->
        {cached, memo}

      :error ->
        {res, memo1} = do_eval_const_node(id, smap, memo)
        {res, Map.put(memo1, id, res)}
    end
  end

  defp do_eval_const_node(id, smap, memo) do
    case Map.get(smap, id) do
      %{op: :constant, value: v, type: t} when is_number(v) ->
        res =
          cond do
            Types.complex_type?(t) or Types.fp8_type?(t) ->
              :error

            match?({sign, _} when sign in [:s, :u], t) ->
              if is_integer(v) and int_fits_type?(v, t), do: {:ok, v}, else: :error

            t in [{:f, 16}, {:bf, 16}, {:f, 32}] ->
              case check_eval_op_result(v, t) do
                {:ok, r} when r == 0.0 -> {:ok, 0.0}
                {:ok, _rounded} -> {:ok, v * 1.0}
                :error -> :error
              end

            true ->
              check_eval_op_result(v, t)
          end

        {res, memo}

      %{op: :constant, value: :neg_infinity, type: t} ->
        res =
          if t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}],
            do: {:ok, :neg_infinity},
            else: :error

        {res, memo}

      %{op: :as_type, args: [c], type: dst_t} ->
        case eval_const_node_memo(c, smap, memo) do
          {{:ok, v}, m1} ->
            src_t =
              case Map.get(smap, c) do
                %{type: st} -> st
                _ -> nil
              end

            {cast_eval_const(v, src_t, dst_t), m1}

          {:error, m1} ->
            {:error, m1}
        end

      %{op: :broadcast, args: [c]} ->
        eval_const_node_memo(c, smap, memo)

      %{op: :reshape, args: [c]} ->
        eval_const_node_memo(c, smap, memo)

      %{op: :logical_and, args: [a, b]} ->
        eval_const_binop(a, b, smap, memo, fn va, vb ->
          {:ok, if(va != 0 and vb != 0, do: 1, else: 0)}
        end)

      %{op: :logical_or, args: [a, b]} ->
        eval_const_binop(a, b, smap, memo, fn va, vb ->
          {:ok, if(va != 0 or vb != 0, do: 1, else: 0)}
        end)

      %{op: :select, args: [p, t_id, f_id]} ->
        case eval_const_node_memo(p, smap, memo) do
          {{:ok, vp}, m1} when is_number(vp) ->
            if vp != 0,
              do: eval_const_node_memo(t_id, smap, m1),
              else: eval_const_node_memo(f_id, smap, m1)

          {_, m1} ->
            {:error, m1}
        end

      %{op: :negate, args: [c], type: t} ->
        case eval_const_node_memo(c, smap, memo) do
          {{:ok, v}, m1} when is_number(v) ->
            {eval_unary_typed(:negate, v, t), m1}

          {_, m1} ->
            {:error, m1}
        end

      %{op: :sqrt, args: [c], type: t} when t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] ->
        case eval_const_node_memo(c, smap, memo) do
          {{:ok, v}, m1} when is_number(v) ->
            {eval_unary_typed(:sqrt, v, t), m1}

          {_, m1} ->
            {:error, m1}
        end

      %{op: :rsqrt, args: [c], type: t} when t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] ->
        case eval_const_node_memo(c, smap, memo) do
          {{:ok, v}, m1} when is_number(v) ->
            {eval_unary_typed(:rsqrt, v, t), m1}

          {_, m1} ->
            {:error, m1}
        end

      %{op: op, args: [a, b], type: t} when op in [:add, :subtract, :multiply] ->
        eval_const_binop(a, b, smap, memo, fn va, vb -> eval_binary_typed(op, va, vb, t) end)

      %{op: :divide, args: [a, b], type: t}
      when t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] ->
        eval_const_binop(a, b, smap, memo, fn va, vb -> eval_binary_typed(:divide, va, vb, t) end)

      _ ->
        {:error, memo}
    end
  end

  defp eval_const_binop(a, b, smap, memo, fun) do
    case eval_const_node_memo(a, smap, memo) do
      {{:ok, va}, m1} when is_number(va) ->
        case eval_const_node_memo(b, smap, m1) do
          {{:ok, vb}, m2} when is_number(vb) -> {fun.(va, vb), m2}
          {_, m2} -> {:error, m2}
        end

      {_, m1} ->
        {:error, m1}
    end
  end

  defp eval_unary_typed(:negate, v, {sign, _} = t) when sign in [:s, :u] do
    if is_integer(v) and int_fits_type?(-v, t), do: {:ok, -v}, else: :error
  end

  defp eval_unary_typed(:negate, v, t) do
    with {:ok, rv} <- round_float_val(v, t), do: check_eval_op_result(-rv, t)
  end

  defp eval_unary_typed(:sqrt, v, t) do
    with {:ok, rv} <- round_float_val(v, t),
         true <- rv >= 0.0 do
      check_eval_op_result(:math.sqrt(rv), t)
    else
      _ -> :error
    end
  end

  defp eval_unary_typed(:rsqrt, v, t) do
    with {:ok, rv} <- round_float_val(v, t),
         true <- rv > 0.0 do
      try do
        check_eval_op_result(1.0 / :math.sqrt(rv), t)
      rescue
        ArithmeticError -> :error
      end
    else
      _ -> :error
    end
  end

  defp eval_binary_typed(op, va, vb, {sign, _} = t)
       when sign in [:s, :u] and op in [:add, :subtract, :multiply] do
    if is_integer(va) and is_integer(vb) do
      res =
        case op do
          :add -> va + vb
          :subtract -> va - vb
          :multiply -> va * vb
        end

      if int_fits_type?(res, t), do: {:ok, res}, else: :error
    else
      :error
    end
  end

  defp eval_binary_typed(op, va, vb, t) when t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] do
    with {:ok, rva} <- round_float_val(va, t),
         {:ok, rvb} <- round_float_val(vb, t) do
      try do
        case op do
          :add -> check_eval_op_result(rva + rvb, t)
          :subtract -> check_eval_op_result(rva - rvb, t)
          :multiply -> check_eval_op_result(rva * rvb, t)
          :divide when rvb != 0.0 -> check_eval_op_result(rva / rvb, t)
          _ -> :error
        end
      rescue
        ArithmeticError -> :error
      end
    end
  end

  defp eval_binary_typed(_, _, _, _), do: :error

  defp round_float_val(v, t) when is_integer(v) do
    if abs(v) <= @max_exact_f64_int, do: check_eval_op_result(v * 1.0, t), else: :error
  end

  defp round_float_val(v, t) when is_float(v), do: check_eval_op_result(v, t)
  defp round_float_val(_, _), do: :error

  defp cast_eval_const(v, t, t), do: {:ok, v}

  defp cast_eval_const(:neg_infinity, _src_t, dst_t)
       when dst_t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}],
       do: {:ok, :neg_infinity}

  defp cast_eval_const(v, src_t, dst_t) when is_number(v) do
    with {:ok, norm_v} <-
           (if src_t in [{:f, 16}, {:bf, 16}, {:f, 32}] do
              round_float_val(v, src_t)
            else
              {:ok, v}
            end) do
      case dst_t do
        {:s, _bits} ->
          iv = if is_integer(norm_v), do: norm_v, else: trunc(norm_v)
          if int_fits_type?(iv, dst_t), do: {:ok, iv}, else: :error

        {:u, _bits} when norm_v >= 0 ->
          iv = if is_integer(norm_v), do: norm_v, else: trunc(norm_v)
          if int_fits_type?(iv, dst_t), do: {:ok, iv}, else: :error

        dt when dt in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] ->
          round_float_val(norm_v, dt)

        _ ->
          :error
      end
    end
  end

  defp cast_eval_const(_, _, _), do: :error

  defp check_eval_op_result(v, {:f, 64}) when is_number(v) do
    if is_integer(v) and abs(v) > @max_exact_f64_int do
      :error
    else
      try do
        <<_::float-64-big>> = <<v * 1.0::float-64-big>>
        {:ok, v * 1.0}
      rescue
        _ -> :error
      end
    end
  end

  defp check_eval_op_result(v, {:f, 32}) when is_number(v) do
    if is_integer(v) and abs(v) > @max_exact_f64_int do
      :error
    else
      fv = v * 1.0

      if abs(fv) > 3.4028234663852886e38 do
        :error
      else
        <<u::unsigned-32-big>> = <<fv::float-32-big>>

        if Bitwise.band(u, 0x7F800000) == 0x7F800000 do
          :error
        else
          <<r::float-32-big>> = <<u::unsigned-32-big>>
          {:ok, r}
        end
      end
    end
  end

  defp check_eval_op_result(v, {:f, 16}) when is_number(v) do
    if is_integer(v) and abs(v) > @max_exact_f64_int do
      :error
    else
      fv = v * 1.0

      if abs(fv) <= 65_504.0 do
        <<u::unsigned-16-big>> = <<fv::float-16-big>>

        if Bitwise.band(u, 0x7C00) == 0x7C00 do
          :error
        else
          <<r::float-16-big>> = <<u::unsigned-16-big>>
          {:ok, r}
        end
      else
        :error
      end
    end
  end

  defp check_eval_op_result(v, {:bf, 16}) when is_number(v) do
    if is_integer(v) and abs(v) > @max_exact_f64_int do
      :error
    else
      fv = v * 1.0

      if abs(fv) <= 3.3895313892515355e38 do
        <<u::unsigned-32-big>> = <<fv::float-32-big>>
        round_bias = 0x7FFF + Bitwise.band(Bitwise.bsr(u, 16), 1)
        u_bf = Bitwise.band(u + round_bias, 0xFFFF0000)

        if Bitwise.band(u_bf, 0x7F800000) == 0x7F800000 do
          :error
        else
          <<r::float-32-big>> = <<u_bf::unsigned-32-big>>
          {:ok, r}
        end
      else
        :error
      end
    end
  end

  defp check_eval_op_result(v, {sign, _} = t) when sign in [:s, :u] and is_integer(v) do
    if int_fits_type?(v, t), do: {:ok, v}, else: :error
  end

  defp check_eval_op_result(_, _), do: :error

  defp single_output_stage?({:fused_elem, st}) do
    length(Map.get(st, :out_nodes, [st.out_node])) == 1
  end

  defp find_stage_producing_any(indexed, node_id) do
    Enum.find(indexed, fn {stage, _idx} -> node_id in stage_output_ids(stage) end)
  end

  defp can_drop_node?(nid, inside_uses, output_ids, consumers) do
    not MapSet.member?(output_ids, nid) and Map.get(consumers, nid, 0) == inside_uses
  end

  defp eval_denom_node(id, smap) do
    case Map.get(smap, id) do
      %{op: :constant, value: v} when is_number(v) and v > 0 ->
        {:ok, {:static, v * 1.0}}

      %{op: :sym_constant, const_spec: {:poly, expr}} ->
        {:ok, {:sym, expr}}

      _ ->
        :error
    end
  end

  defp match_div_or_inv_mul_denom(expr_id, src_id, smap) do
    case Map.get(smap, expr_id) do
      %{op: :divide, args: [^src_id, d_id]} ->
        eval_denom_node(d_id, smap)

      %{op: :multiply, args: [m1, m2]} ->
        other =
          cond do
            m1 == src_id -> m2
            m2 == src_id -> m1
            true -> nil
          end

        case other && Map.get(smap, other) do
          %{op: :constant, value: c} when is_number(c) and c > 0 ->
            {:ok, {:static, 1.0 / c}}

          %{op: :sym_constant, const_spec: {:inv, num, den}} when is_number(num) and num == 1.0 ->
            {:ok, {:sym, den}}

          _ ->
            :error
        end

      _ ->
        :error
    end
  end

  defp match_scaled_plus_eps_denom(eps_id, expr_id, sum_id, smap) do
    with {:ok, eps} when is_number(eps) and eps >= 0 <- eval_const_node(eps_id, smap) do
      cond do
        expr_id == sum_id ->
          {:ok, {:static, 1.0}, eps * 1.0}

        true ->
          case match_div_or_inv_mul_denom(expr_id, sum_id, smap) do
            {:ok, denom} -> {:ok, denom, eps * 1.0}
            :error -> nil
          end
      end
    else
      _ -> nil
    end
  end

  defp match_mean_stage(
         indexed,
         mean_id,
         x_id,
         last_ax,
         dtype,
         output_ids,
         consumers,
         inside_uses
       ) do
    with {{:fused_elem, %{type: ^dtype} = mean_st} = mean_stage, mean_idx} <-
           find_stage_producing_any(indexed, mean_id),
         true <- single_output_stage?(mean_stage),
         true <- can_drop_node?(mean_id, inside_uses, output_ids, consumers),
         smap = Map.new(mean_st.nodes, &{&1.id, &1}),
         [sum_id] <- mean_st.inputs,
         {:ok, denom} <- match_div_or_inv_mul_denom(mean_st.out_node, sum_id, smap),
         {{:reduce,
           %{
             op: :sum,
             input: ^x_id,
             axes: [^last_ax],
             keep_axes: true,
             type: ^dtype,
             input_type: ^dtype
           }}, sum_idx} <- find_stage_producing_any(indexed, sum_id),
         true <- can_drop_node?(sum_id, 1, output_ids, consumers) do
      {:ok, denom, [sum_idx, mean_idx], [sum_id, mean_id]}
    else
      _ -> :error
    end
  end

  defp identity_bcast?(%{op: :broadcast, args: [arg], axes: axes}, expected_arg, rank) do
    arg == expected_arg and axes == Enum.to_list(0..(rank - 1)//1)
  end

  defp identity_bcast?(_, _, _), do: false

  defp identity_bcast_arg(%{op: :broadcast, args: [arg], axes: axes}, rank) do
    if axes == Enum.to_list(0..(rank - 1)//1), do: {:ok, arg}, else: :error
  end

  defp identity_bcast_arg(_, _), do: :error

  defp split_fused_elem_stage(elem_st, cut_id, drop_temps, all_nodes) do
    orig_out_id = elem_st.out_node

    if cut_id == orig_out_id do
      {:ok, nil}
    else
      cut_node = Map.fetch!(all_nodes, cut_id)

      if Types.shape_size(cut_node.shape) != elem_st.size do
        :error
      else
        scope_map = Map.new(elem_st.nodes, &{&1.id, &1})
        tail_ids = collect_tail_scope(orig_out_id, cut_id, scope_map, MapSet.new())

        tail_nodes =
          tail_ids
          |> MapSet.to_list()
          |> Enum.sort()
          |> Enum.map(&Map.fetch!(all_nodes, &1))

        tail_inputs =
          tail_nodes
          |> Enum.flat_map(& &1.args)
          |> Enum.reject(&MapSet.member?(tail_ids, &1))
          |> Enum.uniq()
          |> Enum.sort()

        drop_set = MapSet.new(drop_temps)

        if cut_id in tail_inputs and
             Enum.all?(tail_inputs, &(not MapSet.member?(drop_set, &1))) do
          tail_st = %{
            id: elem_st.id,
            out_node: orig_out_id,
            shape: elem_st.shape,
            type: elem_st.type,
            size: elem_st.size,
            simd?: simd_compatible?(tail_nodes, all_nodes, elem_st.size),
            nodes: tail_nodes,
            inputs: tail_inputs
          }

          {:ok, {:fused_elem, tail_st}}
        else
          :error
        end
      end
    end
  end

  defp collect_tail_scope(nid, cut_id, scope_map, acc) do
    cond do
      nid == cut_id ->
        acc

      MapSet.member?(acc, nid) ->
        acc

      true ->
        case Map.get(scope_map, nid) do
          nil ->
            acc

          node ->
            acc = MapSet.put(acc, nid)
            Enum.reduce(node.args, acc, &collect_tail_scope(&1, cut_id, scope_map, &2))
        end
    end
  end

  defp extract_1d_param_bcast(id, smap, cols, dtype, last_ax, all_nodes) do
    case Map.get(smap, id) do
      %{op: :broadcast, args: [pid], axes: axes} when is_list(axes) and axes != [] ->
        pnode = Map.fetch!(all_nodes, pid)
        prank = tuple_size(pnode.shape)

        if not Map.has_key?(smap, pid) and
             pnode.op not in [:constant, :sym_constant] and
             pnode.type == dtype and
             prank >= 1 and
             length(axes) == prank and
             List.last(axes) == last_ax and
             Types.shape_size(pnode.shape) == cols and
             elem(pnode.shape, prank - 1) == cols do
          {:ok, pid}
        else
          :error
        end

      %{op: :reshape, args: [pid], shape: rshape} ->
        pnode = Map.fetch!(all_nodes, pid)
        prank = tuple_size(pnode.shape)
        rrank = tuple_size(rshape)

        if not Map.has_key?(smap, pid) and
             pnode.op not in [:constant, :sym_constant] and
             pnode.type == dtype and
             prank >= 1 and rrank >= 1 and
             rrank - 1 == last_ax and
             Types.shape_size(pnode.shape) == cols and
             elem(pnode.shape, prank - 1) == cols and
             Types.shape_size(rshape) == cols and
             elem(rshape, rrank - 1) == cols do
          {:ok, pid}
        else
          :error
        end

      nil ->
        pnode = Map.fetch!(all_nodes, id)

        if last_ax == 0 and
             pnode.op not in [:constant, :sym_constant] and
             pnode.type == dtype and
             pnode.shape == {cols} do
          {:ok, id}
        else
          :error
        end

      _ ->
        :error
    end
  end

  ## Automatic LayerNorm Fusion

  defp fuse_layer_norm_stages(stages, nodes, output_ids, elim) do
    consumers = count_stage_consumers(stages)

    case find_layer_norm_match(stages, nodes, output_ids, consumers) do
      nil ->
        {stages, elim}

      %{indices: drop_indices, replace_idx: rep_idx, stage: fused, drop_temps: drop_temps} = match ->
        tail_stage = Map.get(match, :tail_stage)
        repl = if tail_stage, do: [fused, tail_stage], else: [fused]
        drop_set = MapSet.new(drop_indices)

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> repl
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_layer_norm_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp find_layer_norm_match(stages, nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:reduce, %{op: :sum, type: t, input_type: t, keep_axes: true} = var_sum}, var_sum_idx}
      when t in @fast_float_types ->
        rank = tuple_size(var_sum.input_shape)
        last_ax = rank - 1
        cols = elem(var_sum.input_shape, last_ax)

        rows =
          var_sum.input_shape
          |> Tuple.to_list()
          |> List.delete_at(last_ax)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        cols_ok? = SymDim.static_gte?(cols, 16) or not SymDim.static_int?(cols)

        if rank >= 1 and var_sum.axes == [last_ax] and cols_ok? and
             not SymDim.static_eq?(rows, 0) and
             can_drop_node?(var_sum.input, 1, output_ids, consumers) and
             can_drop_node?(var_sum.out_node, 1, output_ids, consumers) do
          with {{:fused_elem, %{type: ^t} = sq_st} = sq_stage, sq_idx} <-
                 find_stage_producing_any(indexed, var_sum.input),
               true <- single_output_stage?(sq_stage),
               {:ok, sq_info} <- match_ln_sq_stage(sq_st),
               {{:fused_elem, %{type: ^t} = inv_st} = inv_stage, inv_idx} <-
                 find_sole_consumer_stage(indexed, var_sum.out_node, var_sum_idx),
               true <- single_output_stage?(inv_stage),
               true <- can_drop_node?(inv_st.out_node, 1, output_ids, consumers),
               {:ok, norm_op, denom_var, eps} <- match_ln_inv_stage(inv_st, var_sum.out_node),
               {{:fused_elem, out_st} = out_stage, out_idx} <-
                 find_sole_consumer_stage(indexed, inv_st.out_node, inv_idx),
               true <- single_output_stage?(out_stage) do
            smap = Map.new(out_st.nodes, &{&1.id, &1})

            Enum.find_value(Enum.reverse(out_st.nodes), fn cut_node ->
              out_t = cut_node.type

              if cut_node.shape == var_sum.input_shape and
                   (out_t == t or (t == {:f, 32} and out_t in [{:f, 16}, {:bf, 16}])) do
                with {:ok, ln_out} <-
                       match_ln_apply_node(
                         smap,
                         cut_node.id,
                         cut_node.shape,
                         sq_info,
                         inv_st.out_node,
                         norm_op,
                         cols,
                         t,
                         out_t != t,
                         nodes
                       ),
                     {:ok, x_id, denom_mean, mean_drop_idxs, mean_drop_temps} <-
                       resolve_ln_mean_stages(
                         indexed,
                         sq_info,
                         ln_out,
                         last_ax,
                         t,
                         output_ids,
                         consumers
                       ),
                     base_drop_temps =
                       Enum.uniq(
                         mean_drop_temps ++ [sq_st.out_node, var_sum.out_node, inv_st.out_node]
                       ),
                     {:ok, tail_stage} <-
                       split_fused_elem_stage(out_st, cut_node.id, base_drop_temps, nodes) do
                  tail_inputs = if tail_stage, do: elem(tail_stage, 1).inputs, else: []
                  keep_inputs = Enum.reject([ln_out.gamma, ln_out.beta], &is_nil/1) ++ tail_inputs

                  {in_id, in_type, cast_drop_idxs, cast_drop_temps} =
                    maybe_fold_ln_input_cast(
                      indexed,
                      x_id,
                      t,
                      mean_drop_idxs ++ [sq_idx, var_sum_idx, inv_idx, out_idx],
                      output_ids,
                      consumers,
                      nodes,
                      keep_inputs
                    )

                  drop_idxs =
                    Enum.uniq(cast_drop_idxs ++ mean_drop_idxs ++ [sq_idx, var_sum_idx, inv_idx])

                  drop_temps = Enum.uniq(cast_drop_temps ++ base_drop_temps)

                  fused =
                    {:layer_norm,
                     %{
                       id: out_st.id,
                       out_node: cut_node.id,
                       input: in_id,
                       input_type: in_type,
                       gamma: ln_out.gamma,
                       beta: ln_out.beta,
                       denom_mean: denom_mean,
                       denom_var: denom_var,
                       eps: eps,
                       rows: rows,
                       cols: cols,
                       out_shape: cut_node.shape,
                       type: out_t,
                       size: Types.shape_size(cut_node.shape)
                     }}

                  %{
                    indices: drop_idxs,
                    replace_idx: out_idx,
                    stage: fused,
                    tail_stage: tail_stage,
                    drop_temps: drop_temps
                  }
                else
                  _ -> nil
                end
              end
            end)
          else
            _ -> nil
          end
        end

      _ ->
        nil
    end)
  end

  defp match_ln_sq_stage(%{nodes: st_nodes, out_node: out_id, shape: shape}) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    rank = tuple_size(shape)

    with {:ok, inner_id} <- match_square_expr(out_id, smap) do
      case Map.get(smap, inner_id) do
        %{op: :subtract, args: [x_id, mb_id]} ->
          case identity_bcast_arg(Map.get(smap, mb_id), rank) do
            {:ok, mean_id} -> {:ok, {:fused_diff, x_id, mean_id}}
            :error -> :error
          end

        nil ->
          {:ok, {:ext_diff, inner_id}}

        _ ->
          :error
      end
    end
  end

  defp match_square_expr(id, smap) do
    case Map.get(smap, id) do
      %{op: :multiply, args: [a, a]} ->
        {:ok, a}

      %{op: :pow, args: [a, exp_id]} ->
        case eval_const_node(exp_id, smap) do
          {:ok, v} when v == 2.0 -> {:ok, a}
          _ -> :error
        end

      _ ->
        :error
    end
  end

  defp match_ln_inv_stage(%{nodes: st_nodes, out_node: out_id, type: inv_t}, sum_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    pow_wide_ok? = inv_t in [{:f, 32}, {:f, 64}]

    {mode, add_id, require_pos_eps?} =
      case Map.get(smap, out_id) do
        %{op: :rsqrt, args: [aid]} ->
          {:rsqrt, aid, false}

        %{op: :sqrt, args: [aid]} ->
          {:sqrt, aid, false}

        %{op: :divide, args: [one_id, inner_id]} ->
          with {:ok, v} when v == 1.0 <- eval_const_node(one_id, smap) do
            case Map.get(smap, inner_id) do
              %{op: :sqrt, args: [aid]} ->
                {:rsqrt, aid, false}

              %{op: :pow, args: [aid, exp_id]} when pow_wide_ok? ->
                case eval_const_node(exp_id, smap) do
                  {:ok, e} when e == 0.5 -> {:rsqrt, aid, true}
                  _ -> {nil, nil, false}
                end

              _ ->
                {nil, nil, false}
            end
          else
            _ -> {nil, nil, false}
          end

        %{op: :pow, args: [aid, exp_id]} when pow_wide_ok? ->
          case eval_const_node(exp_id, smap) do
            {:ok, e} when e == -0.5 -> {:rsqrt, aid, true}
            {:ok, e} when e == 0.5 -> {:sqrt, aid, true}
            _ -> {nil, nil, false}
          end

        _ ->
          {nil, nil, false}
      end

    with true <- is_integer(add_id),
         %{op: :add, args: [a1, a2]} <- Map.get(smap, add_id),
         {:ok, denom, eps} <-
           match_scaled_plus_eps_denom(a1, a2, sum_id, smap) ||
             match_scaled_plus_eps_denom(a2, a1, sum_id, smap),
         true <- not require_pos_eps? or eps > 0 do
      {:ok, mode, denom, eps}
    else
      _ -> :error
    end
  end

  defp match_ln_apply_node(
         smap,
         out_id,
         shape,
         sq_info,
         inv_id,
         norm_op,
         cols,
         dtype,
         has_cast?,
         all_nodes
       ) do
    rank = tuple_size(shape)
    last_ax = rank - 1

    core_id =
      if has_cast? do
        case Map.get(smap, out_id) do
          %{op: :as_type, args: [inner]} -> inner
          _ -> nil
        end
      else
        out_id
      end

    {norm_gamma_id, beta_id} =
      case core_id && Map.get(smap, core_id) do
        %{op: :add, args: [a, b]} ->
          case extract_1d_param_bcast(b, smap, cols, dtype, last_ax, all_nodes) do
            {:ok, bid} ->
              {a, bid}

            :error ->
              case extract_1d_param_bcast(a, smap, cols, dtype, last_ax, all_nodes) do
                {:ok, bid} -> {b, bid}
                :error -> {core_id, nil}
              end
          end

        _ ->
          {core_id, nil}
      end

    is_inv_bcast = fn id ->
      identity_bcast?(Map.get(smap, id), inv_id, rank)
    end

    match_diff_node = fn id ->
      case sq_info do
        {:ext_diff, diff_id} ->
          if id == diff_id, do: {:ok, {:ext_diff, diff_id}}, else: :error

        {:fused_diff, x_id, _mean2_id} ->
          with %{op: :subtract, args: [^x_id, mb_id]} <- Map.get(smap, id),
               {:ok, mean1_id} <- identity_bcast_arg(Map.get(smap, mb_id), rank) do
            {:ok, {:fused_diff, x_id, mean1_id}}
          else
            _ -> :error
          end
      end
    end

    match_core = fn expr_id ->
      case {norm_op, expr_id && Map.get(smap, expr_id)} do
        {:rsqrt, %{op: :multiply, args: [a, b]}} ->
          cond do
            is_inv_bcast.(b) ->
              case match_diff_node.(a) do
                {:ok, d} -> {:ok, d, nil}
                :error -> :error
              end

            is_inv_bcast.(a) ->
              case match_diff_node.(b) do
                {:ok, d} -> {:ok, d, nil}
                :error -> :error
              end

            true ->
              :error
          end

        {:sqrt, %{op: :divide, args: [a, b]}} ->
          if is_inv_bcast.(b) do
            case match_diff_node.(a) do
              {:ok, d} -> {:ok, d, nil}
              :error -> :error
            end
          else
            :error
          end

        _ ->
          :error
      end
    end

    case match_core.(norm_gamma_id) do
      {:ok, diff_ref, nil} ->
        {:ok, %{diff_ref: diff_ref, gamma: nil, beta: beta_id}}

      :error ->
        case norm_gamma_id && Map.get(smap, norm_gamma_id) do
          %{op: :multiply, args: [a, b]} ->
            with :error <-
                   (with {:ok, gid} <-
                           extract_1d_param_bcast(b, smap, cols, dtype, last_ax, all_nodes),
                         {:ok, d, nil} <- match_core.(a) do
                      {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
                    else
                      _ -> :error
                    end),
                 :error <-
                   (with {:ok, gid} <-
                           extract_1d_param_bcast(a, smap, cols, dtype, last_ax, all_nodes),
                         {:ok, d, nil} <- match_core.(b) do
                      {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
                    else
                      _ -> :error
                    end) do
              if norm_op == :rsqrt do
                match_ln_diff_times_inv_gamma(
                  a,
                  b,
                  match_diff_node,
                  is_inv_bcast,
                  smap,
                  cols,
                  dtype,
                  last_ax,
                  all_nodes,
                  beta_id
                ) ||
                  match_ln_diff_times_inv_gamma(
                    b,
                    a,
                    match_diff_node,
                    is_inv_bcast,
                    smap,
                    cols,
                    dtype,
                    last_ax,
                    all_nodes,
                    beta_id
                  ) ||
                  :error
              else
                :error
              end
            end

          %{op: :divide, args: [num_id, den_id]} when norm_op == :sqrt ->
            with true <- is_inv_bcast.(den_id),
                 %{op: :multiply, args: [m1, m2]} <- Map.get(smap, num_id) do
              with {:ok, gid} <-
                     extract_1d_param_bcast(m2, smap, cols, dtype, last_ax, all_nodes),
                   {:ok, d} <- match_diff_node.(m1) do
                {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
              else
                _ ->
                  with {:ok, gid} <-
                         extract_1d_param_bcast(m1, smap, cols, dtype, last_ax, all_nodes),
                       {:ok, d} <- match_diff_node.(m2) do
                    {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
                  else
                    _ -> :error
                  end
              end
            else
              _ -> :error
            end

          _ ->
            :error
        end
    end
  end

  defp match_ln_diff_times_inv_gamma(
         diff_cand,
         pair_cand,
         match_diff_node,
         is_inv_bcast,
         smap,
         cols,
         dtype,
         last_ax,
         all_nodes,
         beta_id
       ) do
    with {:ok, d} <- match_diff_node.(diff_cand),
         %{op: :multiply, args: [m1, m2]} <- Map.get(smap, pair_cand) do
      cond do
        is_inv_bcast.(m1) ->
          case extract_1d_param_bcast(m2, smap, cols, dtype, last_ax, all_nodes) do
            {:ok, gid} -> {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
            :error -> nil
          end

        is_inv_bcast.(m2) ->
          case extract_1d_param_bcast(m1, smap, cols, dtype, last_ax, all_nodes) do
            {:ok, gid} -> {:ok, %{diff_ref: d, gamma: gid, beta: beta_id}}
            :error -> nil
          end

        true ->
          nil
      end
    else
      _ -> nil
    end
  end

  defp resolve_ln_mean_stages(
         indexed,
         {:ext_diff, diff_id},
         %{diff_ref: {:ext_diff, diff_id}},
         last_ax,
         dtype,
         output_ids,
         consumers
       ) do
    with true <- can_drop_node?(diff_id, 2, output_ids, consumers),
         {{:fused_elem, %{type: ^dtype} = diff_st} = diff_stage, diff_idx} <-
           find_stage_producing_any(indexed, diff_id),
         true <- single_output_stage?(diff_stage),
         smap = Map.new(diff_st.nodes, &{&1.id, &1}),
         %{op: :subtract, args: [x_id, mb_id]} <- Map.get(smap, diff_st.out_node),
         {:ok, mean_id} <- identity_bcast_arg(Map.get(smap, mb_id), tuple_size(diff_st.shape)),
         {:ok, denom_mean, m_idxs, m_temps} <-
           match_mean_stage(indexed, mean_id, x_id, last_ax, dtype, output_ids, consumers, 1) do
      {:ok, x_id, denom_mean, m_idxs ++ [diff_idx], m_temps ++ [diff_id]}
    else
      _ -> :error
    end
  end

  defp resolve_ln_mean_stages(
         indexed,
         {:fused_diff, x_id, mean2_id},
         %{diff_ref: {:fused_diff, x_id, mean1_id}},
         last_ax,
         dtype,
         output_ids,
         consumers
       ) do
    if mean1_id == mean2_id do
      with {:ok, denom_mean, m_idxs, m_temps} <-
             match_mean_stage(indexed, mean1_id, x_id, last_ax, dtype, output_ids, consumers, 2) do
        {:ok, x_id, denom_mean, m_idxs, m_temps}
      end
    else
      with {:ok, d1, m1_idxs, m1_temps} <-
             match_mean_stage(indexed, mean1_id, x_id, last_ax, dtype, output_ids, consumers, 1),
           {:ok, d2, m2_idxs, m2_temps} <-
             match_mean_stage(indexed, mean2_id, x_id, last_ax, dtype, output_ids, consumers, 1),
           true <- d1 == d2 do
        {:ok, x_id, d1, m1_idxs ++ m2_idxs, m1_temps ++ m2_temps}
      else
        _ -> :error
      end
    end
  end

  defp resolve_ln_mean_stages(_, _, _, _, _, _, _), do: :error

  defp maybe_fold_ln_input_cast(
         indexed,
         x_id,
         dtype,
         matched_idxs,
         output_ids,
         consumers,
         all_nodes,
         tail_inputs \\ []
       )

  defp maybe_fold_ln_input_cast(
         indexed,
         x_id,
         {:f, 32},
         matched_idxs,
         output_ids,
         consumers,
         all_nodes,
         tail_inputs
       ) do
    if x_id in tail_inputs do
      {x_id, {:f, 32}, [], []}
    else
      matched_set = MapSet.new(matched_idxs)

      inside_uses =
        Enum.count(indexed, fn {stage, idx} ->
          MapSet.member?(matched_set, idx) and x_id in stage_input_ids(stage)
        end)

      with true <- can_drop_node?(x_id, inside_uses, output_ids, consumers),
           {{:fused_elem, %{nodes: [%{op: :as_type, args: [orig_id]}]} = cast_st} = cast_stage,
            cast_idx} <- find_stage_producing_any(indexed, x_id),
           true <- single_output_stage?(cast_stage),
           orig_node = Map.fetch!(all_nodes, orig_id),
           true <- orig_node.type in [{:f, 16}, {:bf, 16}] do
        {orig_id, orig_node.type, [cast_idx], [cast_st.out_node]}
      else
        _ -> {x_id, {:f, 32}, [], []}
      end
    end
  end

  defp maybe_fold_ln_input_cast(
         _indexed,
         x_id,
         dtype,
         _matched_idxs,
         _output_ids,
         _consumers,
         _all_nodes,
         _tail_inputs
       ) do
    {x_id, dtype, [], []}
  end

  ## Automatic Cross-Entropy Loss Fusion (Soft/One-Hot + Integer Class Indices)

  defp fuse_cross_entropy_stages(stages, nodes, output_ids, elim) do
    consumers = count_stage_consumers(stages)

    case find_cross_entropy_match(stages, nodes, output_ids, consumers) do
      nil ->
        {stages, elim}

      %{indices: drop_indices, replace_idx: rep_idx, stage: fused, drop_temps: drop_temps} = match ->
        tail_stage = Map.get(match, :tail_stage)
        repl = if tail_stage, do: [fused, tail_stage], else: [fused]
        drop_set = MapSet.new(drop_indices)

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> repl
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_cross_entropy_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp find_cross_entropy_match(stages, nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn
      {{:reduce, %{op: :reduce_max, type: t, input_type: t, keep_axes: true} = rmax}, rmax_idx}
      when t in @fast_float_types ->
        rank = tuple_size(rmax.input_shape)
        last_ax = rank - 1
        cols = elem(rmax.input_shape, last_ax)

        rows =
          rmax.input_shape
          |> Tuple.to_list()
          |> List.delete_at(last_ax)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        cols_ok? = SymDim.static_gte?(cols, 16) or not SymDim.static_int?(cols)

        if rank >= 2 and rmax.axes == [last_ax] and cols_ok? and
             not SymDim.static_eq?(rows, 0) do
          match_ce_soft_log_softmax(
            indexed,
            rmax,
            rmax_idx,
            rows,
            cols,
            last_ax,
            t,
            nodes,
            output_ids,
            consumers
          ) ||
            match_ce_soft_log_prob(
              indexed,
              rmax,
              rmax_idx,
              rows,
              cols,
              last_ax,
              t,
              nodes,
              output_ids,
              consumers
            ) ||
            match_ce_idx_lse_minus_gather(
              indexed,
              rmax,
              rmax_idx,
              rows,
              cols,
              last_ax,
              t,
              nodes,
              output_ids,
              consumers
            ) ||
            match_ce_idx_log_softmax_gather(
              indexed,
              rmax,
              rmax_idx,
              rows,
              cols,
              last_ax,
              t,
              nodes,
              output_ids,
              consumers
            )
        end

      _ ->
        nil
    end)
  end

  defp match_ce_soft_log_softmax(
         indexed,
         rmax,
         rmax_idx,
         rows,
         cols,
         last_ax,
         t,
         nodes,
         output_ids,
         consumers
       ) do
    logits_id = rmax.input

    with true <- can_drop_node?(rmax.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = sh_st} = sh_stage, sh_idx} <-
           find_sole_consumer_stage(indexed, rmax.out_node, rmax_idx),
         true <- single_output_stage?(sh_stage),
         true <- match_sub_bcast_stage?(sh_st, logits_id, rmax.out_node),
         true <- can_drop_node?(sh_st.out_node, 2, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
           find_exp_consumer(indexed, sh_st.out_node, t, sh_idx),
         true <- single_output_stage?(exp_stage),
         true <- can_drop_node?(exp_st.out_node, 1, output_ids, consumers),
         {{:reduce, rsum}, rsum_idx} <-
           find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
         true <- can_drop_node?(rsum.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = log_st} = log_stage, log_idx} <-
           find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
         true <- single_output_stage?(log_stage),
         true <- match_unary_op_stage?(log_st, :log, rsum.out_node),
         true <- can_drop_node?(log_st.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = mul_st} = mul_stage, mul_idx} <-
           find_sole_consumer_stage(indexed, log_st.out_node, log_idx),
         true <- single_output_stage?(mul_stage),
         true <- can_drop_node?(mul_st.out_node, 1, output_ids, consumers),
         {:ok, targets_id, already_neg?} <-
           match_ce_soft_mul_log_softmax(
             mul_st,
             sh_st.out_node,
             log_st.out_node,
             rmax.input_shape,
             t,
             nodes
           ),
         {{:reduce, %{op: :sum, axes: [^last_ax], type: ^t, input_type: ^t} = ce_sum}, ce_sum_idx} <-
           find_sole_consumer_stage(indexed, mul_st.out_node, mul_idx) do
      {final_out_node, final_shape, final_size, rep_idx, extra_drop_idxs, extra_drop_temps,
       negate?, outer_negate?} =
        maybe_fold_ce_negate(indexed, ce_sum, ce_sum_idx, already_neg?, t, output_ids, consumers)

      base_idxs = [rmax_idx, sh_idx, exp_idx, rsum_idx, log_idx, mul_idx] ++ extra_drop_idxs

      base_temps =
        [
          rmax.out_node,
          sh_st.out_node,
          exp_st.out_node,
          rsum.out_node,
          log_st.out_node,
          mul_st.out_node
        ] ++ extra_drop_temps

      {in_logits, in_type, cast_idxs, cast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          logits_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      {in_targets, tgt_type, tcast_idxs, tcast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          targets_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      fused =
        {:cross_entropy_soft,
         %{
           id: ce_sum.id,
           out_node: final_out_node,
           logits: in_logits,
           targets: in_targets,
           input_type: in_type,
           target_type: tgt_type,
           negate?: negate?,
           outer_negate?: outer_negate?,
           rows: rows,
           cols: cols,
           out_shape: final_shape,
           type: t,
           size: final_size
         }}

      %{
        indices: Enum.uniq(cast_idxs ++ tcast_idxs ++ base_idxs),
        replace_idx: rep_idx,
        stage: fused,
        drop_temps: Enum.uniq(cast_temps ++ tcast_temps ++ base_temps)
      }
    else
      _ -> nil
    end
  end

  defp match_ce_soft_log_prob(
         indexed,
         rmax,
         rmax_idx,
         rows,
         cols,
         last_ax,
         t,
         nodes,
         output_ids,
         consumers
       ) do
    logits_id = rmax.input

    with true <- can_drop_node?(rmax.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
           find_sole_consumer_stage(indexed, rmax.out_node, rmax_idx),
         true <- single_output_stage?(exp_stage),
         true <- match_exp_sub_max_stage?(exp_st, logits_id, rmax.out_node),
         true <- can_drop_node?(exp_st.out_node, 2, output_ids, consumers),
         {{:reduce, rsum}, rsum_idx} <-
           find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
         true <- can_drop_node?(rsum.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = mul_st} = mul_stage, mul_idx} <-
           find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
         true <- single_output_stage?(mul_stage),
         true <- can_drop_node?(mul_st.out_node, 1, output_ids, consumers),
         {:ok, targets_id, already_neg?} <-
           match_ce_soft_mul_log_prob(
             mul_st,
             exp_st.out_node,
             rsum.out_node,
             rmax.input_shape,
             t,
             nodes
           ),
         {{:reduce, %{op: :sum, axes: [^last_ax], type: ^t, input_type: ^t} = ce_sum}, ce_sum_idx} <-
           find_sole_consumer_stage(indexed, mul_st.out_node, mul_idx) do
      {final_out_node, final_shape, final_size, rep_idx, extra_drop_idxs, extra_drop_temps,
       negate?, outer_negate?} =
        maybe_fold_ce_negate(indexed, ce_sum, ce_sum_idx, already_neg?, t, output_ids, consumers)

      base_idxs = [rmax_idx, exp_idx, rsum_idx, mul_idx] ++ extra_drop_idxs

      base_temps =
        [rmax.out_node, exp_st.out_node, rsum.out_node, mul_st.out_node] ++ extra_drop_temps

      {in_logits, in_type, cast_idxs, cast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          logits_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      {in_targets, tgt_type, tcast_idxs, tcast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          targets_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      fused =
        {:cross_entropy_soft,
         %{
           id: ce_sum.id,
           out_node: final_out_node,
           logits: in_logits,
           targets: in_targets,
           input_type: in_type,
           target_type: tgt_type,
           negate?: negate?,
           outer_negate?: outer_negate?,
           rows: rows,
           cols: cols,
           out_shape: final_shape,
           type: t,
           size: final_size
         }}

      %{
        indices: Enum.uniq(cast_idxs ++ tcast_idxs ++ base_idxs),
        replace_idx: rep_idx,
        stage: fused,
        drop_temps: Enum.uniq(cast_temps ++ tcast_temps ++ base_temps)
      }
    else
      _ -> nil
    end
  end

  defp match_ce_idx_lse_minus_gather(
         indexed,
         rmax,
         rmax_idx,
         rows,
         cols,
         last_ax,
         t,
         nodes,
         output_ids,
         consumers
       ) do
    logits_id = rmax.input

    with true <- can_drop_node?(rmax.out_node, 2, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
           find_exp_sub_max_consumer(indexed, logits_id, rmax.out_node, t, rmax_idx),
         true <- single_output_stage?(exp_stage),
         true <- can_drop_node?(exp_st.out_node, 1, output_ids, consumers),
         {{:reduce, rsum}, rsum_idx} <-
           find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
         true <- can_drop_node?(rsum.out_node, 1, output_ids, consumers),
         {{:fused_elem, final_st} = final_stage, final_idx} <-
           find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
         true <- single_output_stage?(final_stage) do
      smap = Map.new(final_st.nodes, &{&1.id, &1})

      Enum.find_value(Enum.reverse(final_st.nodes), fn cut_node ->
        if cut_node.type == t and Types.shape_size(cut_node.shape) == rows do
          with {:ok, gather_out_id, negate?} <-
                 match_lse_minus_gathered_node(smap, cut_node.id, rmax.out_node, rsum.out_node),
               true <- can_drop_node?(gather_out_id, 1, output_ids, consumers),
               {:ok, idx_id, idx_type, gather_idxs, gather_temps} <-
                 match_take_along_last_axis(
                   indexed,
                   gather_out_id,
                   logits_id,
                   rmax.input_shape,
                   rows,
                   nodes,
                   output_ids,
                   consumers
                 ),
               base_idxs = Enum.uniq([rmax_idx, exp_idx, rsum_idx] ++ gather_idxs),
               base_temps =
                 Enum.uniq(
                   [rmax.out_node, exp_st.out_node, rsum.out_node, gather_out_id] ++ gather_temps
                 ),
               {:ok, tail_stage} <-
                 split_fused_elem_stage(final_st, cut_node.id, base_temps, nodes) do
            tail_inputs = if tail_stage, do: elem(tail_stage, 1).inputs, else: []

            {in_logits, in_type, cast_idxs, cast_temps} =
              maybe_fold_ln_input_cast(
                indexed,
                logits_id,
                t,
                base_idxs ++ [final_idx],
                output_ids,
                consumers,
                nodes,
                tail_inputs
              )

            fused =
              {:cross_entropy_idx,
               %{
                 id: final_st.id,
                 out_node: cut_node.id,
                 logits: in_logits,
                 indices: idx_id,
                 input_type: in_type,
                 indices_type: idx_type,
                 negate?: negate?,
                 rows: rows,
                 cols: cols,
                 out_shape: cut_node.shape,
                 type: t,
                 size: Types.shape_size(cut_node.shape)
               }}

            %{
              indices: Enum.uniq(cast_idxs ++ base_idxs),
              replace_idx: final_idx,
              stage: fused,
              tail_stage: tail_stage,
              drop_temps: Enum.uniq(cast_temps ++ base_temps)
            }
          else
            _ -> nil
          end
        end
      end)
    else
      _ -> nil
    end
  end

  defp match_ce_idx_log_softmax_gather(
         indexed,
         rmax,
         rmax_idx,
         rows,
         cols,
         last_ax,
         t,
         nodes,
         output_ids,
         consumers
       ) do
    logits_id = rmax.input

    with true <- can_drop_node?(rmax.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = sh_st} = sh_stage, sh_idx} <-
           find_sole_consumer_stage(indexed, rmax.out_node, rmax_idx),
         true <- single_output_stage?(sh_stage),
         true <- match_sub_bcast_stage?(sh_st, logits_id, rmax.out_node),
         true <- can_drop_node?(sh_st.out_node, 2, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = exp_st} = exp_stage, exp_idx} <-
           find_exp_consumer(indexed, sh_st.out_node, t, sh_idx),
         true <- single_output_stage?(exp_stage),
         true <- can_drop_node?(exp_st.out_node, 1, output_ids, consumers),
         {{:reduce, rsum}, rsum_idx} <-
           find_reduce_consumer(indexed, exp_st.out_node, :sum, last_ax, t, exp_idx),
         true <- can_drop_node?(rsum.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = log_st} = log_stage, log_idx} <-
           find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
         true <- single_output_stage?(log_stage),
         true <- match_unary_op_stage?(log_st, :log, rsum.out_node),
         true <- can_drop_node?(log_st.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = lp_st} = lp_stage, lp_idx} <-
           find_sole_consumer_stage(indexed, log_st.out_node, log_idx),
         true <- single_output_stage?(lp_stage),
         true <- match_sub_bcast_stage?(lp_st, sh_st.out_node, log_st.out_node),
         true <- can_drop_node?(lp_st.out_node, 1, output_ids, consumers),
         {{:gather, g_st}, g_idx} <- find_sole_consumer_stage(indexed, lp_st.out_node, lp_idx),
         {:ok, idx_id, idx_type, gather_idxs, gather_temps} <-
           match_take_along_last_axis(
             indexed,
             g_st.out_node,
             lp_st.out_node,
             rmax.input_shape,
             rows,
             nodes,
             output_ids,
             consumers
           ) do
      {final_out_node, final_shape, final_size, rep_idx, extra_drop_idxs, extra_drop_temps,
       negate?} =
        maybe_fold_gather_squeeze_negate(indexed, g_st, g_idx, t, output_ids, consumers)

      base_idxs =
        Enum.uniq(
          [rmax_idx, sh_idx, exp_idx, rsum_idx, log_idx, lp_idx] ++
            Enum.reject(gather_idxs, &(&1 == rep_idx)) ++ extra_drop_idxs
        )

      base_temps =
        Enum.uniq(
          [
            rmax.out_node,
            sh_st.out_node,
            exp_st.out_node,
            rsum.out_node,
            log_st.out_node,
            lp_st.out_node
          ] ++ gather_temps ++ extra_drop_temps
        )

      {in_logits, in_type, cast_idxs, cast_temps} =
        maybe_fold_ln_input_cast(
          indexed,
          logits_id,
          t,
          base_idxs ++ [rep_idx],
          output_ids,
          consumers,
          nodes
        )

      fused =
        {:cross_entropy_idx,
         %{
           id: g_st.id,
           out_node: final_out_node,
           logits: in_logits,
           indices: idx_id,
           input_type: in_type,
           indices_type: idx_type,
           negate?: negate?,
           rows: rows,
           cols: cols,
           out_shape: final_shape,
           type: t,
           size: final_size
         }}

      %{
        indices: Enum.uniq(cast_idxs ++ base_idxs),
        replace_idx: rep_idx,
        stage: fused,
        drop_temps: Enum.uniq(cast_temps ++ base_temps)
      }
    else
      _ -> nil
    end
  end

  defp match_sub_bcast_stage?(%{nodes: st_nodes, out_node: out_id, shape: shape}, lhs_id, rhs_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    with %{op: :subtract, args: [^lhs_id, rb_id]} <- Map.get(smap, out_id),
         true <- identity_bcast?(Map.get(smap, rb_id), rhs_id, tuple_size(shape)) do
      true
    else
      _ -> false
    end
  end

  defp match_unary_op_stage?(%{nodes: [%{op: op, args: [arg_id]}]}, op, arg_id), do: true
  defp match_unary_op_stage?(_, _, _), do: false

  defp find_exp_consumer(indexed, src_id, dtype, after_idx) do
    Enum.find(indexed, fn
      {{:fused_elem, %{type: ^dtype, nodes: [%{op: :exp, args: [^src_id]}]}}, idx}
      when idx > after_idx ->
        true

      _ ->
        false
    end)
  end

  defp find_exp_sub_max_consumer(indexed, src_id, max_id, dtype, after_idx) do
    Enum.find(indexed, fn
      {{:fused_elem, %{type: ^dtype} = st}, idx} when idx > after_idx ->
        match_exp_sub_max_stage?(st, src_id, max_id)

      _ ->
        false
    end)
  end

  defp match_ce_soft_mul_log_softmax(
         %{nodes: st_nodes, out_node: out_id},
         sh_id,
         log_id,
         logits_shape,
         t,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    rank = tuple_size(logits_shape)
    {mul_id, outer_neg?} = peel_negate(out_id, smap)

    with %{op: :multiply, args: [a, b]} <- Map.get(smap, mul_id) do
      check_pair = fn lp_cand, tgt_cand ->
        {tgt_id, tgt_neg?} = peel_negate(tgt_cand, smap)
        tnode = Map.get(all_nodes, tgt_id)

        if tnode != nil and tnode.shape == logits_shape and tnode.type == t and
             not Map.has_key?(smap, tgt_id) do
          case Map.get(smap, lp_cand) do
            %{op: :subtract, args: [^sh_id, lb_id]} ->
              if identity_bcast?(Map.get(smap, lb_id), log_id, rank) do
                {:ok, tgt_id, outer_neg? != tgt_neg?}
              else
                :error
              end

            %{op: :subtract, args: [lb_id, ^sh_id]} ->
              if identity_bcast?(Map.get(smap, lb_id), log_id, rank) do
                {:ok, tgt_id, outer_neg? == tgt_neg?}
              else
                :error
              end

            _ ->
              :error
          end
        else
          :error
        end
      end

      case check_pair.(a, b) do
        {:ok, _, _} = ok -> ok
        :error -> check_pair.(b, a)
      end
    else
      _ -> :error
    end
  end

  defp match_ce_soft_mul_log_prob(
         %{nodes: st_nodes, out_node: out_id},
         exp_id,
         sum_id,
         logits_shape,
         t,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    rank = tuple_size(logits_shape)
    {mul_id, outer_neg?} = peel_negate(out_id, smap)

    with %{op: :multiply, args: [a, b]} <- Map.get(smap, mul_id) do
      check_pair = fn lp_cand, tgt_cand ->
        {tgt_id, tgt_neg?} = peel_negate(tgt_cand, smap)
        tnode = Map.get(all_nodes, tgt_id)

        with true <-
               tnode != nil and tnode.shape == logits_shape and tnode.type == t and
                 not Map.has_key?(smap, tgt_id),
             %{op: :log, args: [div_id]} <- Map.get(smap, lp_cand),
             %{op: :divide, args: [^exp_id, sb_id]} <- Map.get(smap, div_id),
             true <- identity_bcast?(Map.get(smap, sb_id), sum_id, rank) do
          {:ok, tgt_id, outer_neg? != tgt_neg?}
        else
          _ -> :error
        end
      end

      case check_pair.(a, b) do
        {:ok, _, _} = ok -> ok
        :error -> check_pair.(b, a)
      end
    else
      _ -> :error
    end
  end

  defp peel_negate(id, smap) do
    case Map.get(smap, id) do
      %{op: :negate, args: [inner]} -> {inner, true}
      _ -> {id, false}
    end
  end

  defp maybe_fold_ce_negate(indexed, ce_sum, ce_sum_idx, already_neg?, t, output_ids, consumers) do
    with true <- can_drop_node?(ce_sum.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t, nodes: [%{op: :negate, args: [arg]}]} = neg_st} = neg_stage,
          neg_idx}
         when arg == ce_sum.out_node <-
           find_sole_consumer_stage(indexed, ce_sum.out_node, ce_sum_idx),
         true <- single_output_stage?(neg_stage) do
      {neg_st.out_node, neg_st.shape, neg_st.size, neg_idx, [ce_sum_idx], [ce_sum.out_node],
       not already_neg?, true}
    else
      _ ->
        {ce_sum.out_node, ce_sum.out_shape, ce_sum.size, ce_sum_idx, [], [], already_neg?, false}
    end
  end

  defp match_lse_minus_gathered_node(smap, cut_id, max_id, sum_id) do
    {inner_id, flip?} =
      case Map.get(smap, cut_id) do
        %{op: :negate, args: [a]} ->
          case Map.get(smap, a) do
            %{op: :squeeze, args: [b]} -> {b, true}
            _ -> {a, true}
          end

        %{op: :squeeze, args: [a]} ->
          case Map.get(smap, a) do
            %{op: :negate, args: [b]} -> {b, true}
            _ -> {a, false}
          end

        _ ->
          {cut_id, false}
      end

    is_lse? = fn id ->
      with %{op: :add, args: [a, b]} <- Map.get(smap, id) do
        (a == max_id and match?(%{op: :log, args: [^sum_id]}, Map.get(smap, b))) or
          (b == max_id and match?(%{op: :log, args: [^sum_id]}, Map.get(smap, a)))
      else
        _ -> false
      end
    end

    case Map.get(smap, inner_id) do
      %{op: :subtract, args: [lhs, rhs]} ->
        cond do
          is_lse?.(lhs) and not Map.has_key?(smap, rhs) -> {:ok, rhs, not flip?}
          is_lse?.(rhs) and not Map.has_key?(smap, lhs) -> {:ok, lhs, flip?}
          true -> :error
        end

      _ ->
        :error
    end
  end

  defp maybe_fold_gather_squeeze_negate(indexed, g_st, g_idx, t, output_ids, consumers) do
    with true <- can_drop_node?(g_st.out_node, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = post_st} = post_stage, post_idx} <-
           find_sole_consumer_stage(indexed, g_st.out_node, g_idx),
         true <- single_output_stage?(post_stage),
         {:ok, negate?} <- match_squeeze_and_or_negate(post_st, g_st.out_node) do
      {post_st.out_node, post_st.shape, post_st.size, post_idx, [g_idx], [g_st.out_node], negate?}
    else
      _ ->
        {g_st.out_node, g_st.out_shape, g_st.size, g_idx, [], [], false}
    end
  end

  defp match_squeeze_and_or_negate(%{nodes: st_nodes, out_node: out_id}, src_id) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :negate, args: [^src_id]} ->
        {:ok, true}

      %{op: :negate, args: [sq_id]} ->
        if match?(%{op: :squeeze, args: [^src_id]}, Map.get(smap, sq_id)),
          do: {:ok, true},
          else: :error

      %{op: :squeeze, args: [^src_id]} ->
        {:ok, false}

      %{op: :squeeze, args: [neg_id]} ->
        if match?(%{op: :negate, args: [^src_id]}, Map.get(smap, neg_id)),
          do: {:ok, true},
          else: :error

      _ ->
        :error
    end
  end

  defp match_take_along_last_axis(
         indexed,
         gather_out_id,
         expected_src_id,
         src_shape,
         rows,
         all_nodes,
         output_ids,
         consumers
       ) do
    rank = tuple_size(src_shape)
    expected_axes = Enum.to_list(0..(rank - 1)//1)
    outer_dims = src_shape |> Tuple.to_list() |> Enum.take(rank - 1)
    expected_cat_in_shape = List.to_tuple(outer_dims ++ [1, 1])

    with {{:gather, %{input: ^expected_src_id, axes: ^expected_axes} = g_st}, g_idx} <-
           find_stage_producing_any(indexed, gather_out_id),
         {{:concatenate, %{axis: ^rank, inputs: cat_ins} = cat_st}, cat_idx} <-
           find_stage_producing_any(indexed, g_st.indices),
         true <- length(cat_ins) == rank,
         true <- Enum.all?(cat_ins, &(&1.shape == expected_cat_in_shape)),
         {iota_ins, [last_in]} = Enum.split(cat_ins, rank - 1),
         {idx_root_id, view_idxs, view_temps} <-
           unwrap_droppable_view_chain(indexed, last_in.id, output_ids, consumers),
         idx_node = Map.fetch!(all_nodes, idx_root_id),
         true <- Types.int_type?(idx_node.type),
         true <- compatible_gather_idx_type?(idx_node.type, cat_st.type),
         true <- Types.shape_size(idx_node.shape) == rows,
         protected_ids = MapSet.new([last_in.id, idx_root_id]),
         {:ok, iota_idxs, iota_temps} <-
           verify_take_along_iotas(indexed, iota_ins, protected_ids, output_ids, consumers) do
      cat_drop =
        if can_drop_node?(cat_st.out_node, 1, output_ids, consumers) do
          {[cat_idx | Enum.uniq(iota_idxs ++ view_idxs)],
           [cat_st.out_node | Enum.uniq(iota_temps ++ view_temps)]}
        else
          {[], []}
        end

      {extra_idxs, extra_temps} = cat_drop
      {:ok, idx_root_id, idx_node.type, [g_idx | extra_idxs], extra_temps}
    else
      _ -> :error
    end
  end

  defp compatible_gather_idx_type?(idx_type, cat_type) when idx_type == cat_type, do: true
  defp compatible_gather_idx_type?({:s, w1}, {:s, w2}) when w1 <= w2, do: true
  defp compatible_gather_idx_type?({:u, w1}, {:u, w2}) when w1 <= w2, do: true
  defp compatible_gather_idx_type?({:u, w1}, {:s, w2}) when w1 < w2, do: true
  defp compatible_gather_idx_type?(_, _), do: false

  defp verify_take_along_iotas(indexed, iota_ins, protected_ids, output_ids, consumers) do
    iota_ins
    |> Enum.with_index()
    |> Enum.reduce_while({:ok, [], []}, fn {%{id: iid}, ax}, {:ok, idxs, temps} ->
      case find_stage_producing_any(indexed, iid) do
        {{:fused_elem, %{nodes: [%{op: :iota, axis: ^ax}]} = st} = stage, idx} ->
          if single_output_stage?(stage) and
               st.type in [{:s, 32}, {:s, 64}, {:u, 32}, {:u, 64}] do
            if not MapSet.member?(protected_ids, iid) and
                 can_drop_node?(iid, 1, output_ids, consumers) do
              {:cont, {:ok, [idx | idxs], [st.out_node | temps]}}
            else
              {:cont, {:ok, idxs, temps}}
            end
          else
            {:halt, :error}
          end

        _ ->
          {:halt, :error}
      end
    end)
  end

  defp zero_offset_view_alias?(st), do: SymDim.static_eq?(Map.get(st, :elem_offset, 0), 0)

  defp unwrap_droppable_view_chain(indexed, nid, output_ids, consumers) do
    case find_stage_producing_any(indexed, nid) do
      {{:view_alias, st}, idx} ->
        if zero_offset_view_alias?(st) and can_drop_node?(nid, 1, output_ids, consumers) do
          {root, idxs, temps} =
            unwrap_droppable_view_chain(indexed, st.src, output_ids, consumers)

          {root, [idx | idxs], [nid | temps]}
        else
          {nid, [], []}
        end

      _ ->
        {nid, [], []}
    end
  end

  ## Automatic RoPE Fusion (Half-Split Forms A & B + Interleaved Form C)

  defp fuse_rope_stages(stages, nodes, output_ids, elim) do
    consumers = count_stage_consumers(stages)

    case find_rope_match(stages, nodes, output_ids, consumers) do
      nil ->
        {stages, elim}

      %{indices: drop_indices, replace_idx: rep_idx, stage: fused, drop_temps: drop_temps} = match ->
        tail_stage = Map.get(match, :tail_stage)
        repl = if tail_stage, do: [fused, tail_stage], else: [fused]
        drop_set = MapSet.new(drop_indices)

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> repl
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_rope_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  defp fuse_rms_norm_rope_stages(stages, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  defp fuse_rms_norm_rope_stages(stages, output_ids, elim, :gpu) do
    consumers = count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:rope, %{mode: :half_split} = rp}, rp_idx} ->
          if Map.get(rp, :norm_denom) == nil and
               rp.input != rp.cos and rp.input != rp.sin and
               rp.input != Map.get(rp, :scatter_target) and
               rp.input not in Map.get(rp, :scatter_dyn_start_ids, []) and
               SymDim.static_int?(rp.half) and rp.half >= 8 and rp.half <= 128 and
               not MapSet.member?(output_ids, rp.input) and
               Map.get(consumers, rp.input, 0) == 1 do
            case find_stage_producing_any(indexed, rp.input) do
              {{:rms_norm, rn}, rn_idx}
              when rn_idx < rp_idx and rn.out_node == rp.input and rn.type == rp.type ->
                if Map.get(rn, :input_type, rn.type) == rn.type and
                     Map.get(rn, :gamma_type, rn.type) == rn.type and
                     Map.get(rn, :gamma_shift, 0.0) == 0.0 and
                     SymDim.static_eq?(rn.cols, 2 * rp.half) and
                     (rn.rows == rp.rows or SymDim.static_eq?(rn.rows, rp.rows)) do
                  fused_map =
                    rp
                    |> Map.put(:input, rn.input)
                    |> Map.put(:norm_denom, rn.denom)
                    |> Map.put(:norm_eps, rn.eps)
                    |> Map.put(:norm_cast_before_gamma?, Map.get(rn, :cast_before_gamma?, false))
                    |> then(fn m ->
                      if rn.gamma != nil, do: Map.put(m, :norm_gamma, rn.gamma), else: m
                    end)

                  %{
                    drop_idx: rn_idx,
                    replace_idx: rp_idx,
                    stage: {:rope, fused_map},
                    drop_temp: rn.out_node
                  }
                end

              _ ->
                nil
            end
          end

        _ ->
          nil
      end)

    case match do
      nil ->
        {stages, elim}

      %{drop_idx: drop_idx, replace_idx: rep_idx, stage: fused, drop_temp: drop_temp} ->
        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> [fused]
              idx == drop_idx -> []
              true -> [stage]
            end
          end)

        fuse_rms_norm_rope_stages(new_stages, output_ids, MapSet.put(elim, drop_temp), :gpu)
    end
  end

  defp fuse_rope_put_slice_stages(stages, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  defp fuse_rope_put_slice_stages(stages, output_ids, elim, :gpu) do
    consumers = count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:put_slice, ps}, ps_idx} ->
          if not MapSet.member?(output_ids, ps.slice) and
               Map.get(consumers, ps.slice, 0) == 1 and
               contiguous_inner_put_slice?(ps) do
            case find_stage_producing_any(indexed, ps.slice) do
              {{:rope, %{mode: :half_split, norm_denom: nd} = rp}, rp_idx}
              when nd != nil and rp_idx < ps_idx and rp.out_node == ps.slice and
                     rp.type == ps.type and rp.out_shape == ps.slice_shape ->
                if Map.get(rp, :scatter_target) == nil do
                  fused_map =
                    rp
                    |> Map.put(:id, ps.id)
                    |> Map.put(:out_node, ps.out_node)
                    |> Map.put(:out_shape, ps.out_shape)
                    |> Map.put(:size, ps.size)
                    |> Map.put(:scatter_target, ps.target)
                    |> Map.put(:scatter_starts, ps.starts)
                    |> Map.put(:scatter_dyn_start_ids, ps.dyn_start_ids)
                    |> Map.put(:scatter_dyn_start_types, ps.dyn_start_types)
                    |> Map.put(:scatter_slice_shape, ps.slice_shape)

                  %{
                    drop_idx: rp_idx,
                    replace_idx: ps_idx,
                    stage: {:rope, fused_map},
                    drop_temp: rp.out_node
                  }
                end

              _ ->
                nil
            end
          end

        _ ->
          nil
      end)

    case match do
      nil ->
        {stages, elim}

      %{drop_idx: drop_idx, replace_idx: rep_idx, stage: fused, drop_temp: drop_temp} ->
        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> [fused]
              idx == drop_idx -> []
              true -> [stage]
            end
          end)

        fuse_rope_put_slice_stages(new_stages, output_ids, MapSet.put(elim, drop_temp), :gpu)
    end
  end

  defp fuse_qkv_post_stages(stages, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  defp fuse_qkv_post_stages(stages, output_ids, elim, :gpu) do
    indexed = Enum.with_index(stages)
    consumers = count_stage_consumers(stages)

    match =
      Enum.find_value(indexed, fn
        {{:rope, %{mode: :half_split, scatter_target: kt} = kr}, k_idx} when kt != nil ->
          match_qkv_post_candidate(
            indexed,
            consumers,
            output_ids,
            %{
              kr: kr,
              k_indices: [k_idx],
              k_out: kr.out_node,
              k_target: kt,
              k_slice_id: nil,
              kv_out_shape: kr.out_shape,
              kv_size: kr.size,
              scatter_starts: kr.scatter_starts,
              scatter_dyn_start_ids: kr.scatter_dyn_start_ids,
              scatter_dyn_start_types: kr.scatter_dyn_start_types,
              scatter_slice_shape: kr.scatter_slice_shape
            }
          )

        {{:put_slice, kp}, kp_idx} ->
          if contiguous_inner_put_slice?(kp) do
            case find_stage_producing_any(indexed, kp.slice) do
              {{:rope, %{mode: :half_split} = kr}, kr_idx}
              when kr_idx < kp_idx and kr.out_node == kp.slice and kr.type == kp.type and
                     kr.out_shape == kp.slice_shape ->
                if Map.get(kr, :scatter_target) == nil and
                     SymDim.static_int?(kr.half) and kr.half >= 8 and kr.half <= 128 do
                  match_qkv_post_candidate(
                    indexed,
                    consumers,
                    output_ids,
                    %{
                      kr: kr,
                      k_indices: [kr_idx, kp_idx],
                      k_out: kp.out_node,
                      k_target: kp.target,
                      k_slice_id: kp.slice,
                      kv_out_shape: kp.out_shape,
                      kv_size: kp.size,
                      scatter_starts: kp.starts,
                      scatter_dyn_start_ids: kp.dyn_start_ids,
                      scatter_dyn_start_types: kp.dyn_start_types,
                      scatter_slice_shape: kp.slice_shape
                    }
                  )
                end

              _ ->
                nil
            end
          end

        _ ->
          nil
      end)

    case match do
      nil ->
        {stages, elim}

      %{
        replace_idx: rep_idx,
        drop_set: drop_set,
        replacement: replacement,
        drop_temps: drop_temps
      } ->
        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> replacement
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_qkv_post_stages(new_stages, output_ids, new_elim, :gpu)
    end
  end

  defp match_qkv_post_candidate(indexed, consumers, output_ids, k_info) do
    %{
      kr: kr,
      k_indices: k_indices,
      k_out: k_out,
      k_target: kt,
      k_slice_id: k_slice_id,
      kv_out_shape: kv_out_shape,
      kv_size: kv_size,
      scatter_starts: scatter_starts,
      scatter_dyn_start_ids: scatter_dyn_start_ids,
      scatter_dyn_start_types: scatter_dyn_start_types,
      scatter_slice_shape: scatter_slice_shape
    } = k_info

    v_match =
      Enum.find(indexed, fn
        {{:put_slice, vp}, v_idx} ->
          v_idx not in k_indices and
            contiguous_inner_put_slice?(vp) and
            vp.type == kr.type and
            vp.out_shape == kv_out_shape and
            vp.slice_shape == scatter_slice_shape and
            vp.starts == scatter_starts and
            vp.dyn_start_ids == scatter_dyn_start_ids and
            vp.dyn_start_types == scatter_dyn_start_types and
            vp.target != kt

        _ ->
          false
      end)

    with {{:put_slice, vp}, v_idx} <- v_match,
         {{:rope, qr}, q_idx} <-
           Enum.find(indexed, fn
             {{:rope, %{mode: :half_split} = qr}, q_idx} ->
               q_idx not in k_indices and q_idx != v_idx and
                 Map.get(qr, :scatter_target) == nil and
                 qr.type == kr.type and
                 qr.half == kr.half and
                 length(qr.outer_dims) == length(kr.outer_dims) and
                 qr.cos == kr.cos and
                 qr.sin == kr.sin and
                 qr.cs_full? == kr.cs_full? and
                 qr.cos_shape == kr.cos_shape and
                 qr.cos_axes == kr.cos_axes and
                 qr.sin_shape == kr.sin_shape and
                 qr.sin_axes == kr.sin_axes

             _ ->
               false
           end) do
      core_indices = [q_idx, v_idx | k_indices]
      row_dim = 2 * qr.half

      all_zero_starts? =
        scatter_dyn_start_ids == [] and Enum.all?(scatter_starts, &(&1 == {:static, 0}))

      slice_elem_size = Types.shape_size(scatter_slice_shape)

      k_extra? =
        k_slice_id != nil and
          (Map.get(consumers, k_slice_id, 0) > 1 or MapSet.member?(output_ids, k_slice_id))

      {k_slice_out, k_post_aliases, k_drop_temps} =
        cond do
          k_slice_id == nil ->
            {nil, [], []}

          not k_extra? ->
            {nil, [], [k_slice_id]}

          all_zero_starts? and not MapSet.member?(output_ids, k_slice_id) ->
            va =
              {:view_alias,
               %{
                 id: 0,
                 out_node: k_slice_id,
                 src: k_out,
                 shape: scatter_slice_shape,
                 type: kr.type,
                 size: slice_elem_size,
                 elem_offset: 0
               }}

            {nil, [va], [k_slice_id]}

          true ->
            {k_slice_id, [], []}
        end

      v_extra? =
        Map.get(consumers, vp.slice, 0) > 1 or MapSet.member?(output_ids, vp.slice)

      q_sl =
        trace_qkv_last_axis_slice(
          indexed,
          consumers,
          output_ids,
          qr.input,
          row_dim,
          qr.rows,
          false
        )

      k_sl =
        trace_qkv_last_axis_slice(
          indexed,
          consumers,
          output_ids,
          kr.input,
          row_dim,
          kr.rows,
          false
        )

      v_sl =
        trace_qkv_last_axis_slice(
          indexed,
          consumers,
          output_ids,
          vp.slice,
          row_dim,
          kr.rows,
          v_extra?
        )

      {v_input, v_stride, v_off, v_heads, v_sl_indices, v_slice_out, v_post_aliases, v_drop_temps} =
        case v_sl do
          {:ok, vs} ->
            cond do
              not v_extra? ->
                {vs.input, vs.stride, vs.off, vs.heads, vs.drop_indices, nil, [], vs.drop_temps}

              all_zero_starts? and not MapSet.member?(output_ids, vp.slice) ->
                va =
                  {:view_alias,
                   %{
                     id: 0,
                     out_node: vp.slice,
                     src: vp.out_node,
                     shape: scatter_slice_shape,
                     type: vp.type,
                     size: slice_elem_size,
                     elem_offset: 0
                   }}

                {vs.input, vs.stride, vs.off, vs.heads, vs.drop_indices, nil, [va], vs.drop_temps}

              true ->
                dt = Enum.reject(vs.drop_temps, &(&1 == vp.slice))
                {vs.input, vs.stride, vs.off, vs.heads, vs.drop_indices, vp.slice, [], dt}
            end

          :none ->
            {vp.slice, nil, nil, nil, [], nil, [], []}
        end

      {q_input, q_stride, q_off, q_heads, q_sl_indices, q_drop_temps} =
        case q_sl do
          {:ok, qs} -> {qs.input, qs.stride, qs.off, qs.heads, qs.drop_indices, qs.drop_temps}
          :none -> {qr.input, nil, nil, nil, [], []}
        end

      {k_input, k_stride, k_off, k_heads, k_sl_indices, k_sl_drop_temps} =
        case k_sl do
          {:ok, ks} -> {ks.input, ks.stride, ks.off, ks.heads, ks.drop_indices, ks.drop_temps}
          :none -> {kr.input, nil, nil, nil, [], []}
        end

      all_indices = core_indices ++ q_sl_indices ++ k_sl_indices ++ v_sl_indices
      unique_indices? = length(all_indices) == length(Enum.uniq(all_indices))

      if unique_indices? do
        all_idx_set = MapSet.new(all_indices)

        outputs =
          [qr.out_node, k_out, vp.out_node] ++
            if(k_slice_out != nil, do: [k_slice_out], else: []) ++
            if(v_slice_out != nil, do: [v_slice_out], else: [])

        fused =
          {:qkv_post,
           %{
             id: vp.id,
             type: qr.type,
             half: qr.half,
             cos: qr.cos,
             sin: qr.sin,
             cs_full?: qr.cs_full?,
             cos_shape: qr.cos_shape,
             cos_axes: qr.cos_axes,
             sin_shape: qr.sin_shape,
             sin_axes: qr.sin_axes,
             q_input: q_input,
             q_out: qr.out_node,
             q_rows: qr.rows,
             q_outer_dims: qr.outer_dims,
             q_norm_denom: Map.get(qr, :norm_denom),
             q_norm_eps: Map.get(qr, :norm_eps),
             q_norm_gamma: Map.get(qr, :norm_gamma),
             q_norm_cast_before_gamma?: Map.get(qr, :norm_cast_before_gamma?, false),
             q_slice_stride: q_stride,
             q_slice_off: q_off,
             q_slice_heads: q_heads,
             k_input: k_input,
             k_out: k_out,
             k_rows: kr.rows,
             k_outer_dims: kr.outer_dims,
             k_norm_denom: Map.get(kr, :norm_denom),
             k_norm_eps: Map.get(kr, :norm_eps),
             k_norm_gamma: Map.get(kr, :norm_gamma),
             k_norm_cast_before_gamma?: Map.get(kr, :norm_cast_before_gamma?, false),
             k_target: kt,
             k_slice_stride: k_stride,
             k_slice_off: k_off,
             k_slice_heads: k_heads,
             k_slice_out: k_slice_out,
             v_input: v_input,
             v_out: vp.out_node,
             v_target: vp.target,
             v_slice_stride: v_stride,
             v_slice_off: v_off,
             v_slice_heads: v_heads,
             v_slice_out: v_slice_out,
             kv_out_shape: kv_out_shape,
             kv_size: kv_size,
             scatter_starts: scatter_starts,
             scatter_dyn_start_ids: scatter_dyn_start_ids,
             scatter_dyn_start_types: scatter_dyn_start_types,
             scatter_slice_shape: scatter_slice_shape,
             outputs: outputs
           }}

        produced_outs =
          indexed
          |> Enum.filter(fn {_st, idx} -> MapSet.member?(all_idx_set, idx) end)
          |> Enum.flat_map(fn {st, _idx} -> stage_output_ids(st) end)
          |> MapSet.new()

        fused_inputs = stage_input_ids(fused) |> MapSet.new()
        self_dep? = not MapSet.disjoint?(fused_inputs, produced_outs)

        latest_in_prod =
          indexed
          |> Enum.reduce(-1, fn {st, idx}, acc ->
            if not MapSet.member?(all_idx_set, idx) and
                 Enum.any?(stage_output_ids(st), &MapSet.member?(fused_inputs, &1)) do
              max(acc, idx)
            else
              acc
            end
          end)

        first_ext_cons =
          indexed
          |> Enum.reduce(:infinity, fn {st, idx}, acc ->
            if not MapSet.member?(all_idx_set, idx) and
                 Enum.any?(stage_input_ids(st), &MapSet.member?(produced_outs, &1)) do
              min(acc, idx)
            else
              acc
            end
          end)

        max_idx = Enum.max(all_indices)

        place_idx =
          cond do
            first_ext_cons == :infinity or max_idx < first_ext_cons ->
              if latest_in_prod < max_idx, do: max_idx, else: nil

            true ->
              cand =
                all_indices
                |> Enum.filter(&(&1 > latest_in_prod and &1 < first_ext_cons))
                |> Enum.max(fn -> nil end)

              if cand != nil do
                kv_tgts = MapSet.new([kt, vp.target])

                reads_kv_between? =
                  Enum.any?(indexed, fn {st, idx} ->
                    idx > cand and idx < max_idx and not MapSet.member?(all_idx_set, idx) and
                      Enum.any?(stage_input_ids(st), &MapSet.member?(kv_tgts, &1))
                  end)

                if reads_kv_between?, do: nil, else: cand
              else
                nil
              end
          end

        if not self_dep? and place_idx != nil do
          drop_set = MapSet.delete(all_idx_set, place_idx)
          replacement = [fused | k_post_aliases ++ v_post_aliases]
          drop_temps = k_drop_temps ++ q_drop_temps ++ k_sl_drop_temps ++ v_drop_temps

          %{
            replace_idx: place_idx,
            drop_set: drop_set,
            replacement: replacement,
            drop_temps: drop_temps
          }
        end
      end
    else
      _ -> nil
    end
  end

  defp trace_qkv_last_axis_slice(
         indexed,
         consumers,
         output_ids,
         id,
         row_dim,
         branch_rows,
         allow_root_extra?
       ) do
    do_trace_qkv_slice(
      indexed,
      consumers,
      output_ids,
      id,
      row_dim,
      branch_rows,
      allow_root_extra?,
      []
    )
  end

  defp do_trace_qkv_slice(
         indexed,
         consumers,
         output_ids,
         id,
         row_dim,
         branch_rows,
         allow_extra?,
         va_indices
       ) do
    root_ok? =
      allow_extra? or (not MapSet.member?(output_ids, id) and Map.get(consumers, id, 0) == 1)

    if root_ok? do
      case find_stage_producing_any(indexed, id) do
        {{:view_alias, va}, va_idx} ->
          if zero_offset_view_alias?(va) do
            do_trace_qkv_slice(
              indexed,
              consumers,
              output_ids,
              va.src,
              row_dim,
              branch_rows,
              false,
              [va_idx | va_indices]
            )
          else
            :none
          end

        {{:slice, sl}, sl_idx} ->
          with true <- sl.dyn_start_ids == [],
               true <- Enum.all?(sl.strides, &SymDim.static_eq?(&1, 1)),
               rank = tuple_size(sl.input_shape),
               true <- rank >= 2,
               last_ax = rank - 1,
               true <-
                 Enum.all?(0..(last_ax - 1)//1, fn ax ->
                   Enum.at(sl.starts, ax) == {:static, 0} and
                     Enum.at(sl.lengths, ax) == elem(sl.input_shape, ax)
                 end),
               src_last = elem(sl.input_shape, last_ax),
               slice_width = elem(sl.out_shape, last_ax),
               true <-
                 SymDim.static_int?(slice_width) and slice_width > 0 and
                   rem(slice_width, row_dim) == 0,
               {:ok, off} <-
                 resolve_slice_start(Enum.at(sl.starts, last_ax), src_last, slice_width),
               true <- Types.shape_size(sl.out_shape) == SymDim.mul(branch_rows, row_dim) do
            {:ok,
             %{
               input: sl.input,
               stride: src_last,
               off: off,
               heads: div(slice_width, row_dim),
               drop_indices: [sl_idx | va_indices],
               drop_temps: [sl.out_node]
             }}
          else
            _ -> :none
          end

        _ ->
          :none
      end
    else
      :none
    end
  end

  defp contiguous_inner_put_slice?(ps) do
    out_dims = Tuple.to_list(ps.out_shape)
    slice_dims = Tuple.to_list(ps.slice_shape)
    starts = ps.starts

    if length(out_dims) >= 2 and length(out_dims) == length(slice_dims) do
      check_put_slice_inner_contig(out_dims, slice_dims, starts, :prefix)
    else
      false
    end
  end

  defp check_put_slice_inner_contig([], [], [], state), do: state == :suffix

  defp check_put_slice_inner_contig([_od | ods], [sd | sds], [_st | sts], :prefix) do
    if SymDim.static_eq?(sd, 1) do
      check_put_slice_inner_contig(ods, sds, sts, :prefix)
    else
      check_put_slice_inner_contig(ods, sds, sts, :suffix)
    end
  end

  defp check_put_slice_inner_contig([od | ods], [sd | sds], [st | sts], :suffix) do
    if sd == od and st == {:static, 0} do
      check_put_slice_inner_contig(ods, sds, sts, :suffix)
    else
      false
    end
  end

  defp fuse_small_n_dot_casts(stages, _nodes, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  defp fuse_small_n_dot_casts(stages, nodes, output_ids, elim, :gpu) do
    consumers = count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:dot, %{type: {:f, 32}, c1: [1], b1: [], c2: c2, b2: []} = dot}, dot_idx}
        when c2 in [[0], [1]] ->
          if tuple_size(dot.lhs_shape) == 2 and tuple_size(dot.rhs_shape) == 2 do
            n = if c2 == [1], do: elem(dot.rhs_shape, 0), else: elem(dot.rhs_shape, 1)

            if SymDim.static_int?(n) and n <= 512 do
              lhs_cast =
                if dot.lhs_type == {:f, 32} do
                  match_half_to_f32_cast_producer(
                    indexed,
                    dot.lhs,
                    dot_idx,
                    output_ids,
                    consumers,
                    nodes
                  )
                else
                  nil
                end

              rhs_cast =
                if dot.rhs_type == {:f, 32} do
                  if dot.rhs == dot.lhs do
                    lhs_cast
                  else
                    match_half_to_f32_cast_producer(
                      indexed,
                      dot.rhs,
                      dot_idx,
                      output_ids,
                      consumers,
                      nodes
                    )
                  end
                else
                  nil
                end

              if lhs_cast != nil or rhs_cast != nil do
                {new_lhs, new_lhs_t, drop_l, temp_l} =
                  case lhs_cast do
                    {orig_id, orig_t, c_idx} -> {orig_id, orig_t, [c_idx], [dot.lhs]}
                    nil -> {dot.lhs, dot.lhs_type, [], []}
                  end

                {new_rhs, new_rhs_t, drop_r, temp_r} =
                  case rhs_cast do
                    {orig_id, orig_t, c_idx} ->
                      if dot.rhs == dot.lhs do
                        {orig_id, orig_t, [], []}
                      else
                        {orig_id, orig_t, [c_idx], [dot.rhs]}
                      end

                    nil ->
                      {dot.rhs, dot.rhs_type, [], []}
                  end

                fused =
                  {:dot,
                   %{
                     dot
                     | lhs: new_lhs,
                       lhs_type: new_lhs_t,
                       rhs: new_rhs,
                       rhs_type: new_rhs_t
                   }}

                %{
                  indices: Enum.uniq(drop_l ++ drop_r),
                  replace_idx: dot_idx,
                  stage: fused,
                  drop_temps: Enum.uniq(temp_l ++ temp_r)
                }
              end
            end
          end

        _ ->
          nil
      end)

    case match do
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
        fuse_small_n_dot_casts(new_stages, nodes, output_ids, new_elim, :gpu)
    end
  end

  defp match_half_to_f32_cast_producer(indexed, node_id, before_idx, output_ids, consumers, nodes) do
    if not MapSet.member?(output_ids, node_id) and Map.get(consumers, node_id, 0) == 1 do
      case find_stage_producing(indexed, node_id) do
        {{:fused_elem, %{nodes: [%{op: :as_type, args: [orig_id]}], type: {:f, 32}} = st}, c_idx}
        when c_idx < before_idx ->
          if length(Map.get(st, :out_nodes, [st.out_node])) == 1 and st.inputs == [orig_id] do
            orig_node = Map.fetch!(nodes, orig_id)

            if orig_node.type in [{:bf, 16}, {:f, 16}] do
              {orig_id, orig_node.type, c_idx}
            end
          end

        _ ->
          nil
      end
    end
  end

  defp fuse_topk_norm_stages(stages, _nodes, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  defp fuse_topk_norm_stages(stages, nodes, output_ids, elim, :gpu) do
    consumers = count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:top_k, %{norm: :none} = tk}, tk_idx} when tk.input_type in @fast_float_types ->
          if not MapSet.member?(output_ids, tk.val_node) do
            match_topk_norm_from(indexed, tk, tk_idx, nodes, output_ids, consumers)
          end

        _ ->
          nil
      end)

    case match do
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
        fuse_topk_norm_stages(new_stages, nodes, output_ids, new_elim, :gpu)
    end
  end

  defp match_topk_norm_from(indexed, tk, tk_idx, nodes, output_ids, consumers) do
    # Check optional sole-consumer as_type(val_node, :f32) before softmax / sum-normalize.
    candidates =
      case Map.get(consumers, tk.val_node, 0) do
        1 ->
          direct = [{tk.val_node, tk.val_type, tk_idx, [], [tk.val_node]}]

          cast_cand =
            case find_sole_consumer_stage(indexed, tk.val_node, tk_idx) do
              {{:fused_elem, %{nodes: [%{op: :as_type, args: [v_in]}], type: {:f, 32}} = cast_st},
               cast_idx}
              when v_in == tk.val_node ->
                if length(Map.get(cast_st, :out_nodes, [cast_st.out_node])) == 1 and
                     cast_st.inputs == [tk.val_node] and
                     not MapSet.member?(output_ids, cast_st.out_node) do
                  [
                    {cast_st.out_node, {:f, 32}, cast_idx, [cast_idx],
                     [tk.val_node, cast_st.out_node]}
                  ]
                else
                  []
                end

              _ ->
                []
            end

          cast_cand ++ direct

        2 ->
          [{tk.val_node, tk.val_type, tk_idx, [], [tk.val_node]}]

        _ ->
          []
      end

    Enum.find_value(candidates, fn {src_id, src_t, src_idx, extra_drops, extra_temps} ->
      case Map.get(consumers, src_id, 0) do
        1 ->
          case find_sole_consumer_stage(indexed, src_id, src_idx) do
            {{:softmax, sm}, sm_idx}
            when sm.input == src_id and sm.mask == nil and sm.scale == nil and
                   sm.input_type == src_t and sm.type in @fast_float_types ->
              if sm.rows == tk.rows and sm.cols == tk.k do
                fused =
                  {:top_k,
                   %{
                     tk
                     | norm: :softmax,
                       out_node: sm.out_node,
                       val_node: sm.out_node,
                       val_type: sm.type,
                       val_shape: sm.out_shape,
                       type: sm.type,
                       outputs: [sm.out_node, tk.idx_node]
                   }}

                %{
                  indices: extra_drops ++ [sm_idx],
                  replace_idx: tk_idx,
                  stage: fused,
                  drop_temps: extra_temps
                }
              end

            _ ->
              nil
          end

        2 ->
          src_node = Map.fetch!(nodes, src_id)
          last_ax = tuple_size(src_node.shape) - 1

          with {{:reduce, rsum}, rsum_idx} <-
                 find_reduce_consumer(indexed, src_id, :sum, last_ax, src_t, src_idx),
               true <- not MapSet.member?(output_ids, rsum.out_node),
               true <- Map.get(consumers, rsum.out_node, 0) == 1,
               {{:fused_elem, %{type: out_t} = div_st}, div_idx} <-
                 find_sole_consumer_stage(indexed, rsum.out_node, rsum_idx),
               true <- length(Map.get(div_st, :out_nodes, [div_st.out_node])) == 1,
               true <- out_t == src_t or (src_t == {:f, 32} and out_t in [{:f, 16}, {:bf, 16}]),
               true <- match_div_sum_stage?(div_st, src_id, rsum.out_node, out_t != src_t) do
            fused =
              {:top_k,
               %{
                 tk
                 | norm: :sum,
                   out_node: div_st.out_node,
                   val_node: div_st.out_node,
                   val_type: out_t,
                   val_shape: div_st.shape,
                   type: out_t,
                   outputs: [div_st.out_node, tk.idx_node]
               }}

            %{
              indices: extra_drops ++ [rsum_idx, div_idx],
              replace_idx: tk_idx,
              stage: fused,
              drop_temps: extra_temps ++ [rsum.out_node]
            }
          else
            _ -> nil
          end

        _ ->
          nil
      end
    end)
  end

  defp fuse_weighted_combine_stages(stages, _nodes, _output_ids, elim, target)
       when target != :gpu do
    {stages, elim}
  end

  defp fuse_weighted_combine_stages(stages, nodes, output_ids, elim, :gpu) do
    consumers = count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:reduce, %{op: :sum, input_type: acc_t, type: acc_t} = red}, red_idx}
        when acc_t in @fast_float_types ->
          rank = tuple_size(red.input_shape)

          if rank >= 2 and red.axes == [rank - 2] and
               not MapSet.member?(output_ids, red.input) and
               Map.get(consumers, red.input, 0) == 1 do
            dims = Tuple.to_list(red.input_shape)
            m_outer = dims |> Enum.take(rank - 2) |> Enum.reduce(1, &SymDim.mul(&2, &1))
            k_dim = Enum.at(dims, rank - 2)
            d_dim = Enum.at(dims, rank - 1)

            if not SymDim.static_eq?(m_outer, 0) and not SymDim.static_eq?(d_dim, 0) do
              with {{:fused_elem, mul_st}, mul_idx} <- find_stage_producing(indexed, red.input),
                   true <- length(Map.get(mul_st, :out_nodes, [mul_st.out_node])) == 1,
                   {:ok, x_id, x_type, w_id, w_type} <-
                     match_weighted_mul_stage(mul_st, red.input_shape, m_outer, k_dim, nodes) do
                post_match =
                  if not MapSet.member?(output_ids, red.out_node) and
                       Map.get(consumers, red.out_node, 0) == 1 do
                    case find_sole_consumer_stage(indexed, red.out_node, red_idx) do
                      {{:fused_elem, post_st}, post_idx} ->
                        if length(Map.get(post_st, :out_nodes, [post_st.out_node])) == 1 do
                          case match_combine_post_stage(
                                 post_st,
                                 red.out_node,
                                 red.out_shape,
                                 acc_t,
                                 nodes
                               ) do
                            {:ok, res_id, res_t, out_id, out_t, out_shape} ->
                              {post_idx, res_id, res_t, out_id, out_t, out_shape, post_st.id}

                            :error ->
                              nil
                          end
                        end

                      _ ->
                        nil
                    end
                  end

                case post_match do
                  {post_idx, res_id, res_t, out_id, out_t, out_shape, stage_id} ->
                    fused =
                      {:weighted_combine,
                       %{
                         id: stage_id,
                         out_node: out_id,
                         x: x_id,
                         x_type: x_type,
                         weights: w_id,
                         weights_type: w_type,
                         residual: res_id,
                         res_type: res_t,
                         m_outer: m_outer,
                         k: k_dim,
                         d: d_dim,
                         out_shape: out_shape,
                         type: out_t,
                         size: Types.shape_size(out_shape)
                       }}

                    %{
                      indices: [mul_idx, red_idx],
                      replace_idx: post_idx,
                      stage: fused,
                      drop_temps: [red.input, red.out_node]
                    }

                  nil ->
                    fused =
                      {:weighted_combine,
                       %{
                         id: red.id,
                         out_node: red.out_node,
                         x: x_id,
                         x_type: x_type,
                         weights: w_id,
                         weights_type: w_type,
                         residual: nil,
                         res_type: nil,
                         m_outer: m_outer,
                         k: k_dim,
                         d: d_dim,
                         out_shape: red.out_shape,
                         type: red.type,
                         size: Types.shape_size(red.out_shape)
                       }}

                    %{
                      indices: [mul_idx],
                      replace_idx: red_idx,
                      stage: fused,
                      drop_temps: [red.input]
                    }
                end
              else
                _ -> nil
              end
            end
          end

        _ ->
          nil
      end)

    case match do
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
        fuse_weighted_combine_stages(new_stages, nodes, output_ids, new_elim, :gpu)
    end
  end

  defp match_weighted_mul_stage(
         %{nodes: st_nodes, out_node: out_id, inputs: inputs},
         in_shape,
         m_outer,
         k_dim,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :multiply, args: [a, b]} ->
        match_weighted_mul_pair(a, b, smap, inputs, in_shape, m_outer, k_dim, all_nodes) ||
          match_weighted_mul_pair(b, a, smap, inputs, in_shape, m_outer, k_dim, all_nodes) ||
          :error

      _ ->
        :error
    end
  end

  defp match_weighted_mul_pair(
         x_expr,
         w_expr,
         smap,
         inputs,
         in_shape,
         m_outer,
         k_dim,
         all_nodes
       ) do
    with {:ok, x_id, x_type} <- extract_combine_x(x_expr, smap, in_shape, all_nodes),
         {:ok, w_id, w_type} <-
           extract_combine_w(w_expr, smap, in_shape, m_outer, k_dim, all_nodes),
         true <- Enum.sort(inputs) == Enum.sort(Enum.uniq([x_id, w_id])) do
      {:ok, x_id, x_type, w_id, w_type}
    else
      _ -> nil
    end
  end

  defp extract_combine_x(expr_id, smap, in_shape, all_nodes) do
    x_id =
      case Map.get(smap, expr_id) do
        nil ->
          expr_id

        %{op: :as_type, args: [inner], type: dst_t} ->
          if Map.has_key?(smap, inner) do
            nil
          else
            src_node = Map.fetch!(all_nodes, inner)
            if lossless_float_widening_cast?(src_node.type, dst_t), do: inner, else: nil
          end

        _ ->
          nil
      end

    if x_id != nil do
      x_node = Map.fetch!(all_nodes, x_id)

      if x_node.shape == in_shape and x_node.type in @fast_float_types do
        {:ok, x_id, x_node.type}
      else
        :error
      end
    else
      :error
    end
  end

  defp extract_combine_w(expr_id, smap, in_shape, m_outer, k_dim, all_nodes) do
    rank = tuple_size(in_shape)

    bcast_node =
      case Map.get(smap, expr_id) do
        %{op: :as_type, args: [inner], type: dst_t} ->
          src_node = Map.get(smap, inner) || Map.fetch!(all_nodes, inner)

          if lossless_float_widening_cast?(src_node.type, dst_t),
            do: Map.get(smap, inner),
            else: nil

        node ->
          node
      end

    case bcast_node do
      %{op: :broadcast, args: [b_src], axes: b_axes} ->
        b_src_node = Map.get(smap, b_src) || Map.fetch!(all_nodes, b_src)

        axes_ok? =
          (b_src_node.shape == put_elem(in_shape, rank - 1, 1) and
             b_axes == Enum.to_list(0..(rank - 1)//1)) or
            (b_src_node.shape == Tuple.delete_at(in_shape, rank - 1) and
               b_axes == Enum.to_list(0..(rank - 2)//1))

        if axes_ok? do
          w_id = unwrap_combine_w_leaf(b_src, smap, all_nodes)

          if w_id != nil do
            w_node = Map.fetch!(all_nodes, w_id)

            if w_node.type in @fast_float_types and
                 Types.shape_size(w_node.shape) == SymDim.mul(m_outer, k_dim) do
              {:ok, w_id, w_node.type}
            else
              :error
            end
          else
            :error
          end
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp unwrap_combine_w_leaf(id, smap, all_nodes) do
    case Map.get(smap, id) do
      nil ->
        id

      %{op: :reshape, args: [inner]} ->
        unwrap_combine_w_leaf(inner, smap, all_nodes)

      %{op: :as_type, args: [inner], type: dst_t} ->
        src_node = Map.get(smap, inner) || Map.fetch!(all_nodes, inner)

        if lossless_float_widening_cast?(src_node.type, dst_t),
          do: unwrap_combine_w_leaf(inner, smap, all_nodes),
          else: nil

      _ ->
        nil
    end
  end

  defp match_combine_post_stage(
         %{nodes: st_nodes, out_node: out_id, inputs: inputs, type: out_t, shape: out_shape},
         red_out_id,
         red_out_shape,
         acc_t,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    if out_t not in @fast_float_types or out_shape != red_out_shape do
      :error
    else
      case Map.get(smap, out_id) do
        %{op: :as_type, args: [^red_out_id]} when inputs == [red_out_id] ->
          {:ok, nil, nil, out_id, out_t, out_shape}

        node ->
          add_node =
            case node do
              %{op: :as_type, args: [inner]} -> Map.get(smap, inner)
              %{op: :add} = a -> a
              _ -> nil
            end

          case add_node do
            %{op: :add, args: [u, v], type: add_t}
            when add_t == {:f, 32} or (add_t == acc_t and add_t == out_t) ->
              match_combine_add_pair(u, v, red_out_id, red_out_shape, smap, inputs, all_nodes) ||
                match_combine_add_pair(v, u, red_out_id, red_out_shape, smap, inputs, all_nodes) ||
                :error

            _ ->
              :error
          end
          |> case do
            {:ok, res_id, res_t} -> {:ok, res_id, res_t, out_id, out_t, out_shape}
            _ -> :error
          end
      end
    end
  end

  defp match_combine_add_pair(
         red_expr,
         res_expr,
         red_out_id,
         red_out_shape,
         smap,
         inputs,
         all_nodes
       ) do
    red_ok? =
      case Map.get(smap, red_expr) do
        nil -> red_expr == red_out_id
        %{op: :as_type, args: [^red_out_id]} -> true
        _ -> false
      end

    res_id =
      case Map.get(smap, res_expr) do
        nil ->
          res_expr

        %{op: :as_type, args: [inner], type: dst_t} ->
          if Map.has_key?(smap, inner) do
            nil
          else
            src_node = Map.fetch!(all_nodes, inner)
            if lossless_float_widening_cast?(src_node.type, dst_t), do: inner, else: nil
          end

        _ ->
          nil
      end

    if red_ok? and res_id != nil and res_id != red_out_id and
         Enum.sort(inputs) == Enum.sort([red_out_id, res_id]) do
      res_node = Map.fetch!(all_nodes, res_id)

      if res_node.shape == red_out_shape and res_node.type in @fast_float_types do
        {:ok, res_id, res_node.type}
      end
    end
  end

  defp find_rope_match(stages, nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn {stage, idx} ->
      case stage do
        {:concatenate, cat_st} ->
          match_rope_half_split_a(indexed, cat_st, idx, nodes, output_ids, consumers)

        {:fused_elem, out_st} ->
          match_rope_half_split_b(indexed, out_st, idx, nodes, output_ids, consumers) ||
            match_rope_interleaved(indexed, out_st, idx, nodes, output_ids, consumers)

        {:view_alias, va_st} ->
          match_rope_interleaved_view(indexed, va_st, idx, nodes, output_ids, consumers)

        _ ->
          nil
      end
    end)
  end

  defp match_half_slice(
         indexed,
         nid,
         expected_half,
         part,
         output_ids,
         consumers,
         inside_uses \\ 1
       ) do
    with true <- can_drop_node?(nid, inside_uses, output_ids, consumers),
         {{:slice, sl}, sl_idx} <- find_stage_producing_any(indexed, nid),
         true <- sl.dyn_start_ids == [],
         true <- Enum.all?(sl.strides, &(&1 == 1)),
         rank = tuple_size(sl.input_shape),
         true <- rank >= 1,
         last_ax = rank - 1,
         src_last = elem(sl.input_shape, last_ax),
         true <- src_last == SymDim.mul(2, expected_half),
         true <- elem(sl.out_shape, last_ax) == expected_half,
         true <-
           Enum.all?(0..(last_ax - 1)//1, fn ax ->
             Enum.at(sl.starts, ax) == {:static, 0} and
               Enum.at(sl.lengths, ax) == elem(sl.input_shape, ax)
           end),
         {:ok, off} <- resolve_slice_start(Enum.at(sl.starts, last_ax), src_last, expected_half),
         true <- (part == :first and off == 0) or (part == :second and off == expected_half) do
      {:ok, sl.input, sl_idx}
    else
      _ -> :error
    end
  end

  defp resolve_slice_start({:static, 0}, _in_d, _len), do: {:ok, 0}

  defp resolve_slice_start({:static, v}, in_d, len)
       when is_integer(v) and is_integer(in_d) and is_integer(len) and v >= 0 and v + len <= in_d do
    {:ok, v}
  end

  defp resolve_slice_start({:clamped_static, v}, in_d, len) do
    cond do
      is_integer(v) and is_integer(in_d) and is_integer(len) ->
        {:ok, min(max(v, 0), max(0, in_d - len))}

      v == len and in_d == SymDim.mul(2, len) ->
        {:ok, len}

      true ->
        :error
    end
  end

  defp resolve_slice_start(_, _, _), do: :error

  defp rope_cs_last_axis_contiguous?(cs_shape, cs_axes, last_ax) do
    case Enum.find_index(cs_axes, &(&1 == last_ax)) do
      nil ->
        true

      src_ax ->
        dim = elem(cs_shape, src_ax)
        stride = Enum.at(Types.row_major_strides(cs_shape), src_ax)
        SymDim.static_eq?(dim, 1) or SymDim.static_eq?(stride, 1)
    end
  end

  defp match_rope_bcast_arg(id, smap, dtype, last_ax, all_nodes) do
    case Map.get(smap, id) do
      %{op: :broadcast, args: [cid], axes: axes} ->
        cnode = Map.fetch!(all_nodes, cid)

        if not Map.has_key?(smap, cid) and
             cnode.op not in [:constant, :sym_constant] and
             cnode.type == dtype and
             rope_cs_last_axis_contiguous?(cnode.shape, axes, last_ax) do
          {:ok, cid, cnode.shape, axes}
        else
          :error
        end

      nil ->
        cnode = Map.fetch!(all_nodes, id)

        if cnode.op not in [:constant, :sym_constant] and cnode.type == dtype do
          {:ok, id, cnode.shape, Enum.to_list(0..(tuple_size(cnode.shape) - 1)//1)}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp match_rope_mul_pair(mul_id, smap, dtype, last_ax, all_nodes) do
    case Map.get(smap, mul_id) do
      %{op: :multiply, args: [a, b]} ->
        cond do
          not Map.has_key?(smap, a) ->
            case match_rope_bcast_arg(b, smap, dtype, last_ax, all_nodes) do
              {:ok, cid, csh, cax} -> {:ok, a, cid, csh, cax}
              :error -> :error
            end

          not Map.has_key?(smap, b) ->
            case match_rope_bcast_arg(a, smap, dtype, last_ax, all_nodes) do
              {:ok, cid, csh, cax} -> {:ok, b, cid, csh, cax}
              :error -> :error
            end

          true ->
            :error
        end

      _ ->
        :error
    end
  end

  defp match_rope_half_split_a(indexed, cat_st, cat_idx, all_nodes, output_ids, consumers) do
    rank = tuple_size(cat_st.out_shape)
    last_ax = rank - 1
    t = cat_st.type
    outer_dims = cat_st.out_shape |> Tuple.to_list() |> Enum.take(last_ax)
    rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1))

    with true <- rank >= 1 and t in @fast_float_types and cat_st.axis == last_ax,
         true <- not SymDim.static_eq?(rows, 0),
         [%{id: o1_id, shape: sh1}, %{id: o2_id, shape: sh2}] <- cat_st.inputs,
         true <- sh1 == sh2 and o1_id != o2_id,
         half = elem(sh1, last_ax),
         true <- not SymDim.static_eq?(half, 0),
         true <- can_drop_node?(o1_id, 1, output_ids, consumers),
         true <- can_drop_node?(o2_id, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = fe1}, fe1_idx} <- find_stage_producing_any(indexed, o1_id),
         {{:fused_elem, %{type: ^t} = fe2}, fe2_idx} <- find_stage_producing_any(indexed, o2_id),
         true <-
           (fe1_idx == fe2_idx and
              Enum.sort(stage_output_ids({:fused_elem, fe1})) == Enum.sort([o1_id, o2_id])) or
             (fe1_idx != fe2_idx and
                single_output_stage?({:fused_elem, fe1}) and
                single_output_stage?({:fused_elem, fe2})),
         smap1 = Map.new(fe1.nodes, &{&1.id, &1}),
         smap2 = Map.new(fe2.nodes, &{&1.id, &1}),
         %{op: :subtract, args: [m11, m12]} <- Map.get(smap1, o1_id),
         {:ok, x1_id, cos_id, cos_shape, cos_axes} <-
           match_rope_mul_pair(m11, smap1, t, last_ax, all_nodes),
         {:ok, x2_id, sin_id, sin_shape, sin_axes} <-
           match_rope_mul_pair(m12, smap1, t, last_ax, all_nodes),
         %{op: :add, args: [m21, m22]} <- Map.get(smap2, o2_id),
         true <-
           match_rope_o2_add?(
             m21,
             m22,
             smap2,
             x1_id,
             x2_id,
             cos_id,
             cos_shape,
             cos_axes,
             sin_id,
             sin_shape,
             sin_axes,
             t,
             last_ax,
             all_nodes
           ),
         slice_uses = if(fe1_idx == fe2_idx, do: 1, else: 2),
         {:ok, x_id, sl1_idx} <-
           match_half_slice(indexed, x1_id, half, :first, output_ids, consumers, slice_uses),
         {:ok, ^x_id, sl2_idx} <-
           match_half_slice(indexed, x2_id, half, :second, output_ids, consumers, slice_uses),
         drop_temps = Enum.uniq([x1_id, x2_id, o1_id, o2_id]),
         true <- x_id not in drop_temps and cos_id not in drop_temps and sin_id not in drop_temps do
      fused =
        {:rope,
         %{
           id: cat_st.id,
           out_node: cat_st.out_node,
           input: x_id,
           cos: cos_id,
           sin: sin_id,
           mode: :half_split,
           cs_full?: false,
           cos_shape: cos_shape,
           cos_axes: cos_axes,
           sin_shape: sin_shape,
           sin_axes: sin_axes,
           outer_dims: outer_dims,
           rows: rows,
           half: half,
           out_shape: cat_st.out_shape,
           type: t,
           size: cat_st.size
         }}

      %{
        indices: Enum.uniq([sl1_idx, sl2_idx, fe1_idx, fe2_idx]),
        replace_idx: cat_idx,
        stage: fused,
        drop_temps: drop_temps
      }
    else
      _ -> nil
    end
  end

  defp match_rope_o2_add?(
         m21,
         m22,
         smap,
         x1_id,
         x2_id,
         cos_id,
         cos_shape,
         cos_axes,
         sin_id,
         sin_shape,
         sin_axes,
         t,
         last_ax,
         all_nodes
       ) do
    check = fn a, b ->
      with {:ok, ^x2_id, ^cos_id, ^cos_shape, ^cos_axes} <-
             match_rope_mul_pair(a, smap, t, last_ax, all_nodes),
           {:ok, ^x1_id, ^sin_id, ^sin_shape, ^sin_axes} <-
             match_rope_mul_pair(b, smap, t, last_ax, all_nodes) do
        true
      else
        _ -> false
      end
    end

    check.(m21, m22) or check.(m22, m21)
  end

  defp match_rope_half_split_b(indexed, out_st, out_idx, all_nodes, output_ids, consumers) do
    t = out_st.type

    with true <- t in @fast_float_types and single_output_stage?({:fused_elem, out_st}),
         smap = Map.new(out_st.nodes, &{&1.id, &1}),
         add_id = unwrap_trailing_reshapes(out_st.out_node, smap, out_st.size),
         %{op: :add, args: [a, b], shape: add_shape, type: ^t} <- Map.get(smap, add_id),
         rank = tuple_size(add_shape),
         true <- rank >= 1,
         last_ax = rank - 1,
         outer_dims = add_shape |> Tuple.to_list() |> Enum.take(last_ax),
         rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1)),
         true <- not SymDim.static_eq?(rows, 0),
         {:ok, p1_x, p1_c, p1_csh, p1_cax} <-
           match_rope_mul_pair(a, smap, t, last_ax, all_nodes),
         {:ok, p2_x, p2_c, p2_csh, p2_cax} <-
           match_rope_mul_pair(b, smap, t, last_ax, all_nodes),
         {:ok, x_id, cos_id, cos_shape, cos_axes, sin_id, sin_shape, sin_axes, half, drop_idxs,
          drop_temps} <-
           try_rope_b_order(
             indexed,
             p1_x,
             p1_c,
             p1_csh,
             p1_cax,
             p2_x,
             p2_c,
             p2_csh,
             p2_cax,
             last_ax,
             t,
             output_ids,
             consumers
           ) ||
             try_rope_b_order(
               indexed,
               p2_x,
               p2_c,
               p2_csh,
               p2_cax,
               p1_x,
               p1_c,
               p1_csh,
               p1_cax,
               last_ax,
               t,
               output_ids,
               consumers
             ) do
      emit_alias? = add_id != out_st.out_node and not MapSet.member?(output_ids, out_st.out_node)
      rope_out_node = if emit_alias?, do: add_id, else: out_st.out_node
      rope_out_shape = if emit_alias?, do: add_shape, else: out_st.shape

      fused =
        {:rope,
         %{
           id: out_st.id,
           out_node: rope_out_node,
           input: x_id,
           cos: cos_id,
           sin: sin_id,
           mode: :half_split,
           cs_full?: true,
           cos_shape: cos_shape,
           cos_axes: cos_axes,
           sin_shape: sin_shape,
           sin_axes: sin_axes,
           outer_dims: outer_dims,
           rows: rows,
           half: half,
           out_shape: rope_out_shape,
           type: t,
           size: out_st.size
         }}

      tail_stage =
        if emit_alias? do
          {:view_alias,
           %{
             id: out_st.id,
             out_node: out_st.out_node,
             src: add_id,
             shape: out_st.shape,
             type: t,
             size: out_st.size
           }}
        else
          nil
        end

      extra_drops = if emit_alias?, do: [out_st.out_node], else: []

      %{
        indices: Enum.uniq(drop_idxs),
        replace_idx: out_idx,
        stage: fused,
        tail_stage: tail_stage,
        drop_temps: Enum.uniq(extra_drops ++ drop_temps)
      }
    else
      _ -> nil
    end
  end

  defp try_rope_b_order(
         indexed,
         x_id,
         cos_id,
         cos_shape,
         cos_axes,
         rot_id,
         sin_id,
         sin_shape,
         sin_axes,
         last_ax,
         t,
         output_ids,
         consumers
       ) do
    with true <- can_drop_node?(rot_id, 1, output_ids, consumers),
         {{:concatenate,
           %{
             axis: ^last_ax,
             type: ^t,
             inputs: [%{id: neg_x2_id, shape: sh1}, %{id: x1_id, shape: sh2}]
           }}, cat_idx} <- find_stage_producing_any(indexed, rot_id),
         true <- sh1 == sh2,
         half = elem(sh1, last_ax),
         true <- not SymDim.static_eq?(half, 0),
         true <- can_drop_node?(neg_x2_id, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t, nodes: [%{op: :negate, args: [x2_id]}]} = neg_st} = neg_stage,
          neg_idx} <- find_stage_producing_any(indexed, neg_x2_id),
         true <- single_output_stage?(neg_stage),
         {:ok, ^x_id, sl1_idx} <-
           match_half_slice(indexed, x1_id, half, :first, output_ids, consumers),
         {:ok, ^x_id, sl2_idx} <-
           match_half_slice(indexed, x2_id, half, :second, output_ids, consumers),
         drop_temps = [x1_id, x2_id, neg_st.out_node, rot_id],
         true <- x_id not in drop_temps and cos_id not in drop_temps and sin_id not in drop_temps do
      {:ok, x_id, cos_id, cos_shape, cos_axes, sin_id, sin_shape, sin_axes, half,
       [sl1_idx, sl2_idx, neg_idx, cat_idx], drop_temps}
    else
      _ -> nil
    end
  end

  defp match_rope_interleaved_view(indexed, va_st, out_idx, all_nodes, output_ids, consumers) do
    if zero_offset_view_alias?(va_st) do
      match_rope_interleaved_core(
        indexed,
        va_st.id,
        va_st.out_node,
        va_st.src,
        va_st.shape,
        va_st.type,
        va_st.size,
        out_idx,
        all_nodes,
        output_ids,
        consumers,
        true
      )
    else
      nil
    end
  end

  defp match_rope_interleaved(indexed, out_st, out_idx, all_nodes, output_ids, consumers) do
    if not single_output_stage?({:fused_elem, out_st}) do
      nil
    else
      cond do
        Enum.all?(out_st.nodes, &(&1.op in [:reshape, :squeeze])) and
            match?([_], out_st.inputs) ->
          [cat_id] = out_st.inputs

          expanded? =
            case out_st.nodes do
              [%{op: :reshape, args: [^cat_id]} = rn] -> Map.get(rn, :composed_view?, false)
              _ -> true
            end

          match_rope_interleaved_core(
            indexed,
            out_st.id,
            out_st.out_node,
            cat_id,
            out_st.shape,
            out_st.type,
            out_st.size,
            out_idx,
            all_nodes,
            output_ids,
            consumers,
            expanded?
          )

        true ->
          smap = Map.new(out_st.nodes, &{&1.id, &1})

          Enum.find_value(out_st.nodes, fn
            %{op: op, id: cut_id, args: [cat_id], shape: cut_shape, type: cut_type}
            when op in [:reshape, :squeeze] ->
              if not Map.has_key?(smap, cat_id) do
                with %{} = m <-
                       match_rope_interleaved_core(
                         indexed,
                         out_st.id,
                         cut_id,
                         cat_id,
                         cut_shape,
                         cut_type,
                         Types.shape_size(cut_shape),
                         out_idx,
                         all_nodes,
                         output_ids,
                         consumers,
                         true
                       ),
                     {:ok, tail_stage} <-
                       split_fused_elem_stage(out_st, cut_id, m.drop_temps, all_nodes) do
                  if tail_stage, do: Map.put(m, :tail_stage, tail_stage), else: m
                else
                  _ -> nil
                end
              else
                nil
              end

            _ ->
              nil
          end)
      end
    end
  end

  defp match_rope_interleaved_core(
         indexed,
         stage_id,
         out_node,
         cat_id,
         out_shape,
         t,
         out_size,
         out_idx,
         all_nodes,
         output_ids,
         consumers,
         expanded?
       ) do
    with true <- t in @fast_float_types,
         true <- not expanded? or t == {:f, 32},
         true <- can_drop_node?(cat_id, 1, output_ids, consumers),
         {{:concatenate,
           %{
             axis: cat_axis,
             type: ^t,
             inputs: [%{id: oe_r, shape: sh1}, %{id: oo_r, shape: sh2}]
           }}, cat_idx} <- find_stage_producing_any(indexed, cat_id),
         rope_rank = tuple_size(sh1) - 1,
         true <- rope_rank >= 1 and cat_axis == rope_rank,
         true <- sh1 == sh2 and oe_r != oo_r,
         true <- elem(sh1, rope_rank) == 1,
         last_ax = rope_rank - 1,
         outer_dims = sh1 |> Tuple.to_list() |> Enum.take(last_ax),
         rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1)),
         true <- not SymDim.static_eq?(rows, 0),
         half = elem(sh1, last_ax),
         true <- not SymDim.static_eq?(half, 0),
         rope_shape = List.to_tuple(outer_dims ++ [SymDim.mul(2, half)]),
         true <- Types.shape_size(rope_shape) == out_size,
         true <- out_shape == rope_shape or t == {:f, 32},
         expected_half_shape = List.to_tuple(outer_dims ++ [half]),
         expected_stack_in_shape = List.to_tuple(outer_dims ++ [half, 1]),
         expected_pair_shape = List.to_tuple(outer_dims ++ [half, 2]),
         true <- sh1 == expected_stack_in_shape,
         true <- can_drop_node?(oe_r, 1, output_ids, consumers),
         true <- can_drop_node?(oo_r, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = fe1}, fe1_idx} <- find_stage_producing_any(indexed, oe_r),
         {{:fused_elem, %{type: ^t} = fe2}, fe2_idx} <- find_stage_producing_any(indexed, oo_r),
         true <-
           (fe1_idx == fe2_idx and
              Enum.sort(stage_output_ids({:fused_elem, fe1})) == Enum.sort([oe_r, oo_r])) or
             (fe1_idx != fe2_idx and
                single_output_stage?({:fused_elem, fe1}) and
                single_output_stage?({:fused_elem, fe2})),
         smap1 = Map.new(fe1.nodes, &{&1.id, &1}),
         smap2 = Map.new(fe2.nodes, &{&1.id, &1}),
         %{op: :reshape, args: [oe_id]} <- Map.get(smap1, oe_r),
         %{op: :reshape, args: [oo_id]} <- Map.get(smap2, oo_r),
         true <- Map.fetch!(all_nodes, oe_id).shape == expected_half_shape,
         true <- Map.fetch!(all_nodes, oo_id).shape == expected_half_shape,
         %{op: :subtract, args: [m11, m12]} <- Map.get(smap1, oe_id),
         {:ok, xe_id, cos_id, cos_shape, cos_axes} <-
           match_rope_mul_pair(m11, smap1, t, last_ax, all_nodes),
         {:ok, xo_id, sin_id, sin_shape, sin_axes} <-
           match_rope_mul_pair(m12, smap1, t, last_ax, all_nodes),
         true <- Map.fetch!(all_nodes, xe_id).shape == expected_half_shape,
         true <- Map.fetch!(all_nodes, xo_id).shape == expected_half_shape,
         %{op: :add, args: [m21, m22]} <- Map.get(smap2, oo_id),
         true <-
           match_rope_o2_add?(
             m21,
             m22,
             smap2,
             xe_id,
             xo_id,
             cos_id,
             cos_shape,
             cos_axes,
             sin_id,
             sin_shape,
             sin_axes,
             t,
             last_ax,
             all_nodes
           ),
         slice_uses = if(fe1_idx == fe2_idx, do: 1, else: 2),
         {:ok, xr_id, xe_idxs, xe_temps} <-
           match_interleaved_pair_slice(
             indexed,
             xe_id,
             rope_rank,
             0,
             expected_pair_shape,
             expected_stack_in_shape,
             output_ids,
             consumers,
             slice_uses
           ),
         {:ok, ^xr_id, xo_idxs, xo_temps} <-
           match_interleaved_pair_slice(
             indexed,
             xo_id,
             rope_rank,
             1,
             expected_pair_shape,
             expected_stack_in_shape,
             output_ids,
             consumers,
             slice_uses
           ),
         true <- can_drop_node?(xr_id, 2, output_ids, consumers),
         {{:view_alias, %{src: x_id} = xr_va}, xr_idx} <- find_stage_producing_any(indexed, xr_id),
         true <- zero_offset_view_alias?(xr_va),
         x_node = Map.fetch!(all_nodes, x_id),
         true <- x_node.shape == rope_shape,
         drop_temps = Enum.uniq([xr_id | xe_temps ++ xo_temps ++ [oe_r, oo_r, cat_id]]),
         true <- x_id not in drop_temps and cos_id not in drop_temps and sin_id not in drop_temps do
      fused =
        {:rope,
         %{
           id: stage_id,
           out_node: out_node,
           input: x_id,
           cos: cos_id,
           sin: sin_id,
           mode: :interleaved,
           cs_full?: false,
           cos_shape: cos_shape,
           cos_axes: cos_axes,
           sin_shape: sin_shape,
           sin_axes: sin_axes,
           outer_dims: outer_dims,
           rows: rows,
           half: half,
           out_shape: out_shape,
           type: t,
           size: out_size
         }}

      %{
        indices: Enum.uniq([xr_idx | xe_idxs ++ xo_idxs ++ [fe1_idx, fe2_idx, cat_idx]]),
        replace_idx: out_idx,
        stage: fused,
        drop_temps: drop_temps
      }
    else
      _ -> nil
    end
  end

  defp match_interleaved_pair_slice(
         indexed,
         nid,
         rank,
         which,
         expected_pair_shape,
         expected_out_shape,
         output_ids,
         consumers,
         inside_uses
       ) do
    with true <- can_drop_node?(nid, inside_uses, output_ids, consumers),
         {{:view_alias, %{src: sl_out} = va}, va_idx} <- find_stage_producing_any(indexed, nid),
         true <- zero_offset_view_alias?(va),
         true <- can_drop_node?(sl_out, 1, output_ids, consumers),
         {{:slice, sl}, sl_idx} <- find_stage_producing_any(indexed, sl_out),
         true <- sl.dyn_start_ids == [],
         true <- Enum.all?(sl.strides, &(&1 == 1)),
         true <- sl.input_shape == expected_pair_shape,
         true <- sl.out_shape == expected_out_shape,
         true <-
           Enum.all?(0..(rank - 1)//1, fn ax ->
             Enum.at(sl.starts, ax) == {:static, 0} and
               Enum.at(sl.lengths, ax) == elem(sl.input_shape, ax)
           end),
         {:ok, ^which} <- resolve_slice_start(Enum.at(sl.starts, rank), 2, 1) do
      {:ok, sl.input, [sl_idx, va_idx], [sl_out, nid]}
    else
      _ -> :error
    end
  end

  ## Automatic Split-Slice Elementwise Fusion (Fused Split-SwiGLU / Split-GeGLU / ReGLU)

  defp fuse_split_elem_stages(stages, nodes, output_ids, elim) do
    consumers = count_stage_consumers(stages)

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

  ## Automatic FlashAttention Fusion (Q @ K^T -> scale -> [provable causal mask] -> softmax -> @ V)

  defp fuse_flash_attention_stages(stages, nodes, inputs, output_ids, elim, target) do
    consumers = count_stage_consumers(stages)

    case find_flash_attention_match(stages, nodes, inputs, output_ids, consumers, target) do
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
        fuse_flash_attention_stages(new_stages, nodes, inputs, output_ids, new_elim, target)
    end
  end

  defp find_flash_attention_match(stages, nodes, inputs, output_ids, consumers, target) do
    indexed = Enum.with_index(stages)
    embedded_by_node = Map.new(Enum.filter(inputs, &(&1.kind == :embedded)), &{&1.node_id, &1})

    Enum.find_value(indexed, fn
      {{:softmax, %{type: sm_t} = sm}, sm_idx} when sm_t in @fast_float_types ->
        case parse_sdpa_softmax_shape(sm.out_shape) do
          {:ok, rank_kind, b, h_q, gqa5, s_q, s_kv} ->
            match_flash_attention_candidate(
              sm,
              sm_idx,
              rank_kind,
              b,
              h_q,
              gqa5,
              s_q,
              s_kv,
              indexed,
              nodes,
              embedded_by_node,
              output_ids,
              consumers,
              target
            )

          :error ->
            nil
        end

      _ ->
        nil
    end)
  end

  defp parse_sdpa_softmax_shape({h_q, s_q, s_kv}) do
    if SymDim.static_int?(h_q) and h_q >= 1 do
      {:ok, :d3, 1, h_q, nil, s_q, s_kv}
    else
      :error
    end
  end

  defp parse_sdpa_softmax_shape({b, h_q, s_q, s_kv}) do
    if SymDim.static_int?(h_q) and h_q >= 1 do
      {:ok, :d4, b, h_q, nil, s_q, s_kv}
    else
      :error
    end
  end

  defp parse_sdpa_softmax_shape({b, h_kv, g, s_q, s_kv}) do
    if SymDim.static_int?(h_kv) and h_kv >= 1 and SymDim.static_int?(g) and g >= 1 do
      {:ok, :d5, b, h_kv * g, {h_kv, g}, s_q, s_kv}
    else
      :error
    end
  end

  defp parse_sdpa_softmax_shape(_), do: :error

  defp match_flash_attention_candidate(
         sm,
         sm_idx,
         rank_kind,
         b,
         h_q,
         gqa5,
         s_q,
         s_kv,
         indexed,
         nodes,
         embedded_by_node,
         output_ids,
         consumers,
         target
       ) do
    s_kv_ok? = SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)
    s_q_ok? = SymDim.static_gte?(s_q, 1) or not SymDim.static_int?(s_q)

    with true <- s_kv_ok? and s_q_ok?,
         true <- not MapSet.member?(output_ids, sm.input),
         true <- not MapSet.member?(output_ids, sm.out_node),
         true <- Map.get(consumers, sm.input, 0) == 1,
         true <- Map.get(consumers, sm.out_node, 0) == 1,
         {:ok, qk_dot, qk_idx, fa_type, pre_scale, pre_mask, pre_mask_type, pre_mask_shape,
          pre_mask_mode, pre_mask_fill, pre_mask_additive?, pre_drop_idxs, pre_drop_temps} <-
           resolve_sdpa_qk_producer(sm, indexed, nodes, output_ids, consumers),
         {:ok, d, k_layout, h_kv_dot} <-
           match_sdpa_qk_bmm(qk_dot, rank_kind, b, h_q, gqa5, s_q, s_kv, fa_type),
         {:ok, pv_dot, pv_idx, post_drop_idxs, post_drop_temps} <-
           resolve_sdpa_pv_consumer(
             sm,
             sm_idx,
             fa_type,
             indexed,
             output_ids,
             consumers
           ),
         true <-
           sdpa_pv_bmm?(pv_dot, rank_kind, b, h_q, gqa5, s_q, s_kv, d, k_layout, fa_type),
         raw_mask_mode = pre_mask_mode || Map.get(sm, :mask_mode),
         eff_mask_mode =
           if(rank_kind == :d3 and raw_mask_mode == :batch_col,
             do: :head_col,
             else: raw_mask_mode
           ),
         mask_info = %{
           mask: pre_mask || sm.mask,
           mask_type: pre_mask_type || Map.get(sm, :mask_type),
           mask_shape: pre_mask_shape || sm.mask_shape,
           mask_mode: eff_mask_mode,
           mask_fill: pre_mask_fill || sm.mask_fill,
           mask_additive?:
             if(pre_mask != nil,
               do: pre_mask_additive?,
               else: Map.get(sm, :mask_additive?, false)
             )
         },
         {:ok, mask_kind, mask_node, mask_type, mask_shape, mask_mode_out, mask_batched?,
          mask_drop_idxs, mask_drop_temps} <-
           classify_attention_mask(
             mask_info,
             s_q,
             s_kv,
             d,
             target,
             indexed,
             embedded_by_node,
             output_ids,
             consumers
           ),
         true <- sdpa_dims_supported?(s_q, s_kv, d, mask_kind, target) do
      scale = (sm.scale || 1.0) * (pre_scale || 1.0)
      fa_size = SymDim.mul(SymDim.mul(SymDim.mul(b, h_q), s_q), d)

      # For 4D: optionally absorb repeat_kv (GQA/MQA) on K and V in BHSD layout,
      # verifying no dropped producer output is still referenced by Q, mask, outputs, or surviving stages.
      {k_id, v_id, h_kv, rep_drop_idxs, rep_drop_temps} =
        if rank_kind == :d4 and k_layout == :bhsd do
          {rk, rv, rh_kv, r_idxs, r_temps} =
            try_absorb_repeat_kv(
              indexed,
              nodes,
              qk_dot.rhs,
              pv_dot.rhs,
              b,
              h_q,
              s_kv,
              d,
              :bhsd,
              output_ids,
              consumers
            )

          if r_idxs != [] do
            bhsd_drop_idx_set =
              MapSet.new(
                pre_drop_idxs ++
                  post_drop_idxs ++ mask_drop_idxs ++ r_idxs ++ [qk_idx, sm_idx, pv_idx]
              )

            bhsd_kept_inputs =
              [qk_dot.lhs, rk, rv, mask_node]
              |> Enum.reject(&is_nil/1)
              |> MapSet.new()

            if safe_drop_repeat_kv?(
                 indexed,
                 r_idxs,
                 bhsd_drop_idx_set,
                 bhsd_kept_inputs,
                 output_ids
               ) do
              {rk, rv, rh_kv, r_idxs, r_temps}
            else
              {qk_dot.rhs, pv_dot.rhs, h_kv_dot, [], []}
            end
          else
            {qk_dot.rhs, pv_dot.rhs, h_kv_dot, [], []}
          end
        else
          {qk_dot.rhs, pv_dot.rhs, h_kv_dot, [], []}
        end

      # For 5D GQA: optionally unwrap leading Q reshape {B,Hq,Sq,D}->{B,Hkv,G,Sq,D}
      # and absorb trailing output reshape {B,Hkv,G,Sq,D}->{B,Hq,Sq,D}
      {q_id, out_node, out_shape, rep_idx, shape5_drop_idxs, shape5_drop_temps} =
        if rank_kind == :d5 do
          unwrap_gqa_5d_views(
            indexed,
            nodes,
            qk_dot.lhs,
            pv_dot.out_node,
            pv_dot.out_shape,
            pv_idx,
            b,
            h_q,
            s_q,
            d,
            output_ids,
            consumers
          )
        else
          {qk_dot.lhs, pv_dot.out_node, pv_dot.out_shape, pv_idx, [], []}
        end

      base_drop_idxs =
        Enum.uniq(
          pre_drop_idxs ++
            post_drop_idxs ++
            mask_drop_idxs ++
            rep_drop_idxs ++
            shape5_drop_idxs ++ [qk_idx, sm_idx]
        )

      base_drop_temps =
        Enum.uniq(
          pre_drop_temps ++
            post_drop_temps ++
            mask_drop_temps ++
            rep_drop_temps ++
            shape5_drop_temps ++ [qk_dot.out_node, sm.out_node]
        )

      {q_layout_out, k_layout_out, v_layout_out, o_layout_out, q_in, k_in, v_in, final_out,
       final_shape, final_rep_idx, tr_drop_idxs, tr_drop_temps} =
        try_absorb_layout_transposes(
          rank_kind,
          indexed,
          q_id,
          k_id,
          v_id,
          out_node,
          out_shape,
          rep_idx,
          b,
          h_q,
          h_kv,
          s_q,
          s_kv,
          d,
          k_layout,
          output_ids,
          consumers,
          base_drop_idxs,
          mask_node
        )

      # Also absorb Bumblebee-style BSHD repeat_kv performed BEFORE transpose([0, 2, 1, 3]).
      # Only safe when BOTH K and V transposes were actually dropped AND no surviving stage
      # references any temp dropped by repeat_kv absorption.
      tr_drop_set = MapSet.new(tr_drop_temps)

      {final_k, final_v, final_h_kv, bshd_rep_idxs, bshd_rep_temps} =
        if k_layout_out == :bshd and v_layout_out == :bshd and h_kv == h_q and
             MapSet.member?(tr_drop_set, k_id) and MapSet.member?(tr_drop_set, v_id) do
          {rk, rv, rh_kv, r_idxs, r_temps} =
            try_absorb_repeat_kv(
              indexed,
              nodes,
              k_in,
              v_in,
              b,
              h_q,
              s_kv,
              d,
              :bshd,
              output_ids,
              consumers
            )

          if r_idxs != [] do
            drop_idx_set =
              MapSet.new(base_drop_idxs ++ tr_drop_idxs ++ r_idxs ++ [rep_idx, final_rep_idx])

            kept_fa_inputs =
              [q_in, rk, rv, mask_node]
              |> Enum.reject(&is_nil/1)
              |> MapSet.new()

            if safe_drop_repeat_kv?(indexed, r_idxs, drop_idx_set, kept_fa_inputs, output_ids) do
              {rk, rv, rh_kv, r_idxs, r_temps}
            else
              {k_in, v_in, h_kv, [], []}
            end
          else
            {k_in, v_in, h_kv, [], []}
          end
        else
          {k_in, v_in, h_kv, [], []}
        end

      fused =
        {:flash_attention,
         %{
           id: final_rep_idx,
           out_node: final_out,
           q_layout: q_layout_out,
           k_layout: k_layout_out,
           v_layout: v_layout_out,
           o_layout: o_layout_out,
           q: q_in,
           k: final_k,
           v: final_v,
           batch: b,
           heads: h_q,
           kv_heads: final_h_kv,
           seq: s_q,
           kv_seq: s_kv,
           head_dim: d,
           scale: scale * 1.0,
           mask_kind: mask_kind,
           mask: mask_node,
           mask_type: mask_type,
           mask_shape: mask_shape,
           mask_mode: mask_mode_out,
           mask_batched?: mask_batched?,
           out_shape: final_shape,
           type: fa_type,
           size: fa_size
         }}

      o_absorbed? = final_rep_idx != rep_idx

      drop_idxs =
        (base_drop_idxs ++
           tr_drop_idxs ++ bshd_rep_idxs ++ if(o_absorbed?, do: [rep_idx], else: []))
        |> Enum.uniq()
        |> Enum.reject(&(&1 == final_rep_idx))

      drop_temps =
        (base_drop_temps ++
           tr_drop_temps ++ bshd_rep_temps ++ if(o_absorbed?, do: [out_node], else: []))
        |> Enum.uniq()
        |> Enum.reject(&(&1 == final_out))

      %{
        indices: drop_idxs,
        replace_idx: final_rep_idx,
        stage: fused,
        drop_temps: drop_temps
      }
    else
      _ -> nil
    end
  end

  defp decode_min_vec(d) when is_integer(d) do
    cond do
      d <= 32 -> 1
      d <= 64 -> 2
      d <= 128 -> 4
      true -> 8
    end
  end

  defp sdpa_decode_eligible?(s_q, s_kv, d) do
    SymDim.static_int?(s_q) and s_q >= 1 and s_q <= 8 and
      (SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)) and
      is_integer(d) and d >= 8 and d <= 256 and rem(d, decode_min_vec(d)) == 0
  end

  defp sdpa_dims_supported?(s_q, s_kv, d, :kv_mask, :cpu) do
    SymDim.static_int?(s_q) and s_q >= 1 and s_q <= 8 and
      (SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)) and
      is_integer(d) and d >= 8
  end

  defp sdpa_dims_supported?(s_q, s_kv, d, :kv_mask, _target) do
    sdpa_decode_eligible?(s_q, s_kv, d)
  end

  defp sdpa_dims_supported?(s_q, s_kv, d, mask_kind, target) do
    causal_order_ok? =
      mask_kind != :causal or s_q == s_kv or
        (SymDim.static_int?(s_q) and SymDim.static_int?(s_kv) and s_q <= s_kv)

    cond do
      not causal_order_ok? ->
        false

      target == :cpu and is_integer(d) and d >= 8 and
          (SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)) ->
        if s_q == s_kv,
          do: SymDim.static_gte?(s_q, 32) or not SymDim.static_int?(s_q),
          else: true

      sdpa_decode_eligible?(s_q, s_kv, d) ->
        true

      d in [32, 64, 128] and (SymDim.static_gte?(s_kv, 32) or not SymDim.static_int?(s_kv)) ->
        # For square self-attention, require S >= 32 (or dynamic) to avoid tiny-tensor overhead
        if s_q == s_kv,
          do: SymDim.static_gte?(s_q, 32) or not SymDim.static_int?(s_q),
          else: true

      true ->
        false
    end
  end

  defp resolve_sdpa_qk_producer(sm, indexed, all_nodes, output_ids, consumers) do
    sm_in_t = Map.get(sm, :input_type, sm.type)

    case find_stage_producing(indexed, sm.input) do
      {{:dot, qk_dot}, qk_idx} when qk_dot.type == sm_in_t and qk_dot.type == sm.type ->
        {:ok, qk_dot, qk_idx, sm.type, nil, nil, nil, nil, nil, nil, false, [], []}

      # Mixed-precision f16/bf16 QK -> [scale] -> as_type(:f32) -> [scale] -> [select/add mask] -> softmax(:f32 [-> f16/bf16])
      {{:fused_elem, pre_st}, pre_idx} when sm_in_t == {:f, 32} ->
        with true <- not MapSet.member?(output_ids, pre_st.out_node),
             true <- Map.get(consumers, pre_st.out_node, 0) == 1,
             {:ok, src_id, src_t, pre_scale, mask_id, mask_type, mask_shape, mask_mode, mask_fill,
              mask_additive?} <-
               match_mixed_pre_softmax_stage(
                 pre_st,
                 sm.out_shape,
                 sm.mask != nil,
                 indexed,
                 all_nodes
               ),
             true <- sm.type in [{:f, 32}, src_t],
             true <- not MapSet.member?(output_ids, src_id),
             true <- Map.get(consumers, src_id, 0) == 1,
             {{:dot, qk_dot}, qk_idx} <- find_stage_producing(indexed, src_id),
             true <- qk_dot.type == src_t do
          {:ok, qk_dot, qk_idx, src_t, pre_scale, mask_id, mask_type, mask_shape, mask_mode,
           mask_fill, mask_additive?, [pre_idx], [pre_st.out_node]}
        else
          _ -> :error
        end

      _ ->
        :error
    end
  end

  defp match_mixed_pre_softmax_stage(
         %{nodes: st_nodes, out_node: out_id},
         out_shape,
         sm_has_mask?,
         indexed,
         all_nodes
       ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    case Map.get(smap, out_id) do
      %{op: :select, args: [mask_expr_id, true_id, false_id]} when not sm_has_mask? ->
        with {:ok, fill_val} <- eval_const_node(false_id, smap),
             {:ok, mask_id, mask_shape, mask_mode} <-
               extract_mask_input(mask_expr_id, out_shape, smap, all_nodes),
             {:ok, x_id, src_t, scale} <-
               extract_mixed_scale_and_cast(true_id, smap, all_nodes, out_shape) do
          norm_fill = if fill_val == :neg_infinity, do: :neg_infinity, else: fill_val * 1.0
          {:ok, x_id, src_t, scale, mask_id, {:u, 8}, mask_shape, mask_mode, norm_fill, false}
        else
          _ -> :error
        end

      %{op: :add, args: [a, b]} when not sm_has_mask? ->
        try_mixed_add_bias = fn scores_id, bias_id ->
          with {:ok, x_id, src_t, scale} <-
                 extract_mixed_scale_and_cast(scores_id, smap, all_nodes, out_shape),
               {:ok, mask_id, mask_type, mask_shape, mask_mode, fill_val, mask_additive?} <-
                 extract_additive_bias_input(bias_id, out_shape, smap, indexed, all_nodes) do
            {:ok, x_id, src_t, scale, mask_id, mask_type, mask_shape, mask_mode, fill_val,
             mask_additive?}
          else
            _ -> nil
          end
        end

        try_mixed_add_bias.(a, b) || try_mixed_add_bias.(b, a) || :error

      _ ->
        case extract_mixed_scale_and_cast(out_id, smap, all_nodes, out_shape) do
          {:ok, x_id, src_t, scale} -> {:ok, x_id, src_t, scale, nil, nil, nil, nil, nil, false}
          _ -> :error
        end
    end
  end

  defp extract_mixed_scale_and_cast(expr_id, smap, all_nodes, out_shape) do
    # Unwrap optional outer scale in f32, then mandatory as_type(f16/bf16 -> f32), then optional inner scale
    {inner_id, s_outer} = unwrap_const_scale(expr_id, smap)

    case Map.get(smap, inner_id) do
      %{op: :as_type, args: [cast_src], type: {:f, 32}} ->
        {raw_id, s_inner} = unwrap_const_scale(cast_src, smap)

        if is_nil(Map.get(smap, raw_id)) do
          case Map.fetch!(all_nodes, raw_id) do
            %{shape: ^out_shape, type: src_t} when src_t in [{:f, 16}, {:bf, 16}] ->
              scale =
                cond do
                  is_number(s_outer) and is_number(s_inner) -> s_outer * s_inner
                  is_number(s_outer) -> s_outer
                  is_number(s_inner) -> s_inner
                  true -> nil
                end

              {:ok, raw_id, src_t, scale}

            _ ->
              :error
          end
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp unwrap_const_scale(expr_id, smap) do
    case Map.get(smap, expr_id) do
      %{op: :multiply, args: [a, b]} ->
        case eval_const_node(b, smap) do
          {:ok, s} when is_number(s) ->
            {a, s * 1.0}

          _ ->
            case eval_const_node(a, smap) do
              {:ok, s} when is_number(s) -> {b, s * 1.0}
              _ -> {expr_id, nil}
            end
        end

      %{op: :divide, args: [a, b]} ->
        case eval_const_node(b, smap) do
          {:ok, d} when is_number(d) and d != 0 -> {a, 1.0 / d}
          _ -> {expr_id, nil}
        end

      _ ->
        {expr_id, nil}
    end
  end

  defp resolve_sdpa_pv_consumer(sm, sm_idx, fa_type, indexed, output_ids, consumers) do
    if fa_type == sm.type do
      case find_sole_consumer_stage(indexed, sm.out_node, sm_idx) do
        {{:dot, pv_dot}, pv_idx} when pv_dot.lhs == sm.out_node ->
          {:ok, pv_dot, pv_idx, [], []}

        _ ->
          :error
      end
    else
      # Expect sole-consumer as_type(f32 -> fa_type) feeding pv_dot
      with {{:fused_elem, %{nodes: [%{op: :as_type, args: [src], type: ^fa_type}]} = cast_st},
            cast_idx} <- find_sole_consumer_stage(indexed, sm.out_node, sm_idx),
           true <- src == sm.out_node,
           true <- not MapSet.member?(output_ids, cast_st.out_node),
           true <- Map.get(consumers, cast_st.out_node, 0) == 1,
           {{:dot, pv_dot}, pv_idx} <-
             find_sole_consumer_stage(indexed, cast_st.out_node, cast_idx),
           true <- pv_dot.lhs == cast_st.out_node do
        {:ok, pv_dot, pv_idx, [cast_idx], [cast_st.out_node]}
      else
        _ -> :error
      end
    end
  end

  defp match_sdpa_qk_bmm(st, :d3, 1, h_q, nil, s_q, s_kv, t) do
    cond do
      match?({^h_q, ^s_q, _}, st.lhs_shape) and
        match?({^h_q, _, ^s_kv}, st.rhs_shape) and
        elem(st.lhs_shape, 2) == elem(st.rhs_shape, 1) and
        st.b1 == [0] and st.b2 == [0] and st.c1 == [2] and st.c2 == [1] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 2), :hds, h_q}

      match?({^h_q, ^s_q, _}, st.lhs_shape) and
        match?({^h_q, ^s_kv, _}, st.rhs_shape) and
        elem(st.lhs_shape, 2) == elem(st.rhs_shape, 2) and
        st.b1 == [0] and st.b2 == [0] and st.c1 == [2] and st.c2 == [2] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 2), :hsd, h_q}

      true ->
        :error
    end
  end

  defp match_sdpa_qk_bmm(st, :d4, b, h_q, nil, s_q, s_kv, t) do
    cond do
      match?({^b, ^h_q, ^s_q, _}, st.lhs_shape) and
        match?({^b, ^h_q, _, ^s_kv}, st.rhs_shape) and
        elem(st.lhs_shape, 3) == elem(st.rhs_shape, 2) and
        st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [3] and st.c2 == [2] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 3), :bhds, h_q}

      match?({^b, ^h_q, ^s_q, _}, st.lhs_shape) and
        match?({^b, ^h_q, ^s_kv, _}, st.rhs_shape) and
        elem(st.lhs_shape, 3) == elem(st.rhs_shape, 3) and
        st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [3] and st.c2 == [3] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 3), :bhsd, h_q}

      true ->
        :error
    end
  end

  defp match_sdpa_qk_bmm(st, :d5, b, _h_q, {h_kv, g}, s_q, s_kv, t) do
    cond do
      match?({^b, ^h_kv, ^g, ^s_q, _}, st.lhs_shape) and
        match?({^b, ^h_kv, _, ^s_kv}, st.rhs_shape) and
        elem(st.lhs_shape, 4) == elem(st.rhs_shape, 2) and
        st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [4] and st.c2 == [2] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 4), :bhds, h_kv}

      match?({^b, ^h_kv, ^g, ^s_q, _}, st.lhs_shape) and
        match?({^b, ^h_kv, ^s_kv, _}, st.rhs_shape) and
        elem(st.lhs_shape, 4) == elem(st.rhs_shape, 3) and
        st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [4] and st.c2 == [3] and
        st.type == t and st.lhs_type == t and st.rhs_type == t ->
        {:ok, elem(st.lhs_shape, 4), :bhsd, h_kv}

      true ->
        :error
    end
  end

  defp sdpa_pv_bmm?(st, :d3, 1, h_q, nil, s_q, s_kv, d, _k_layout, t) do
    st.lhs_shape == {h_q, s_q, s_kv} and
      st.rhs_shape == {h_q, s_kv, d} and
      st.out_shape == {h_q, s_q, d} and
      st.b1 == [0] and st.b2 == [0] and st.c1 == [2] and st.c2 == [1] and
      st.type == t and st.lhs_type == t and st.rhs_type == t
  end

  defp sdpa_pv_bmm?(st, :d4, b, h_q, nil, s_q, s_kv, d, _k_layout, t) do
    st.lhs_shape == {b, h_q, s_q, s_kv} and
      st.rhs_shape == {b, h_q, s_kv, d} and
      st.out_shape == {b, h_q, s_q, d} and
      st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [3] and st.c2 == [2] and
      st.type == t and st.lhs_type == t and st.rhs_type == t
  end

  defp sdpa_pv_bmm?(st, :d5, b, _h_q, {h_kv, g}, s_q, s_kv, d, _k_layout, t) do
    st.lhs_shape == {b, h_kv, g, s_q, s_kv} and
      st.rhs_shape == {b, h_kv, s_kv, d} and
      st.out_shape == {b, h_kv, g, s_q, d} and
      st.b1 == [0, 1] and st.b2 == [0, 1] and st.c1 == [4] and st.c2 == [2] and
      st.type == t and st.lhs_type == t and st.rhs_type == t
  end

  defp safe_drop_repeat_kv?(indexed, r_idxs, drop_idx_set, kept_fa_inputs, output_ids) do
    r_idx_set = MapSet.new(r_idxs)

    dropped_out_ids =
      Enum.reduce(indexed, MapSet.new(), fn {stage, idx}, acc ->
        if MapSet.member?(r_idx_set, idx) do
          Enum.reduce(stage_output_ids(stage), acc, &MapSet.put(&2, &1))
        else
          acc
        end
      end)

    Enum.all?(dropped_out_ids, fn tid ->
      not MapSet.member?(output_ids, tid) and
        not MapSet.member?(kept_fa_inputs, tid)
    end) and
      not Enum.any?(indexed, fn {stage, idx} ->
        not MapSet.member?(drop_idx_set, idx) and
          Enum.any?(stage_input_ids(stage), &MapSet.member?(dropped_out_ids, &1))
      end)
  end

  defp try_absorb_repeat_kv(
         indexed,
         nodes,
         k_id,
         v_id,
         b,
         h_q,
         s_kv,
         d,
         k_layout,
         output_ids,
         consumers
       ) do
    shared? = k_id == v_id
    req_c = if shared?, do: 2, else: 1

    with {:ok, raw_k, h_kv, k_idxs, k_temps} <-
           match_repeat_kv_chain(
             indexed,
             nodes,
             k_id,
             b,
             h_q,
             s_kv,
             d,
             k_layout,
             req_c,
             output_ids,
             consumers
           ),
         {:ok, raw_v, ^h_kv, v_idxs, v_temps} <-
           if(shared?,
             do: {:ok, raw_k, h_kv, [], []},
             else:
               match_repeat_kv_chain(
                 indexed,
                 nodes,
                 v_id,
                 b,
                 h_q,
                 s_kv,
                 d,
                 k_layout,
                 1,
                 output_ids,
                 consumers
               )
           ) do
      {raw_k, raw_v, h_kv, Enum.uniq(k_idxs ++ v_idxs), Enum.uniq(k_temps ++ v_temps)}
    else
      _ -> {k_id, v_id, h_q, [], []}
    end
  end

  defp repeat_kv_shapes(:bhsd, b, h_q, h_kv, g, s_kv, d) do
    {{b, h_q, s_kv, d}, {b, h_kv, s_kv, d}, {b, h_kv, 1, s_kv, d}, {b, h_kv, g, s_kv, d}}
  end

  defp repeat_kv_shapes(:bshd, b, h_q, h_kv, g, s_kv, d) do
    {{b, s_kv, h_q, d}, {b, s_kv, h_kv, d}, {b, s_kv, h_kv, 1, d}, {b, s_kv, h_kv, g, d}}
  end

  defp match_repeat_kv_chain(
         indexed,
         nodes,
         id,
         b,
         h_q,
         s_kv,
         d,
         k_layout,
         req_consumers,
         output_ids,
         consumers
       ) do
    {exp_shape, _mqa_raw_shape, _, _} = repeat_kv_shapes(k_layout, b, h_q, 1, h_q, s_kv, d)

    if not MapSet.member?(output_ids, id) and Map.get(consumers, id, 0) in 1..req_consumers do
      {bcast_stage_id, va_out_idxs} = unwrap_view_alias_chain(indexed, id, output_ids, consumers)

      case find_stage_producing(indexed, bcast_stage_id) do
        {{:fused_elem, fe} = fe_stage, fe_idx} ->
          if single_output_stage?(fe_stage) and
               (fe.shape == exp_shape or va_out_idxs != []) do
            with {:ok, mid_id, b_in_shape, bcast_shape, bcast_axes} <-
                   extract_pure_repeat_broadcast(fe, nodes),
                 {:ok, h_kv, raw_shape} <-
                   match_general_gqa_repeat(
                     k_layout,
                     b_in_shape,
                     bcast_shape,
                     bcast_axes,
                     b,
                     h_q,
                     s_kv,
                     d
                   ),
                 {:ok, raw_id, va_in_idxs} <-
                   resolve_repeat_kv_source(
                     indexed,
                     nodes,
                     mid_id,
                     raw_shape,
                     output_ids,
                     consumers
                   ) do
              {:ok, raw_id, h_kv, va_in_idxs ++ va_out_idxs ++ [fe_idx], [fe.out_node]}
            else
              _ -> :error
            end
          else
            :error
          end

        _ ->
          :error
      end
    else
      :error
    end
  end

  defp unwrap_view_alias_chain(indexed, id, output_ids, consumers) do
    case find_stage_producing(indexed, id) do
      {{:view_alias, %{src: src} = va}, va_idx} ->
        if zero_offset_view_alias?(va) and not MapSet.member?(output_ids, src) and
             Map.get(consumers, src, 0) == 1 do
          {root, idxs} = unwrap_view_alias_chain(indexed, src, output_ids, consumers)
          {root, [va_idx | idxs]}
        else
          {id, []}
        end

      _ ->
        {id, []}
    end
  end

  defp extract_pure_repeat_broadcast(%{nodes: st_nodes, out_node: out_id}, all_nodes) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    b_id = unwrap_pure_reshapes_in_smap(out_id, smap)

    case Map.get(smap, b_id) do
      %{op: :broadcast, args: [b_in], shape: bcast_shape, axes: bcast_axes} ->
        b_in_node = Map.fetch!(all_nodes, b_in)
        mid_id = unwrap_pure_reshapes_in_smap(b_in, smap)

        if not Map.has_key?(smap, mid_id) do
          {:ok, mid_id, b_in_node.shape, bcast_shape, bcast_axes}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp unwrap_pure_reshapes_in_smap(id, smap) do
    case Map.get(smap, id) do
      %{op: :reshape, args: [inner]} -> unwrap_pure_reshapes_in_smap(inner, smap)
      _ -> id
    end
  end

  # Generalized arbitrary-rank GQA/MQA repeat check (handles 4D MQA, 5D repeat_kv,
  # 10D Nx.tile repeat_interleave, and symbolic batch/seq dims):
  # A monotonic broadcast expanding exactly one singleton axis 1 -> G partitions
  # flat row-major memory as {before_size, 1, after_size} -> {before_size, G, after_size}.
  defp match_general_gqa_repeat(k_layout, in_shape, out_shape, axes, b, h_q, s_kv, d)
       when is_list(axes) do
    in_dims = Tuple.to_list(in_shape)
    out_dims = Tuple.to_list(out_shape)
    out_rank = length(out_dims)

    if length(in_dims) == length(axes) and axes == Enum.sort(axes) and
         length(axes) == length(Enum.uniq(axes)) do
      in_by_out_ax = Map.new(Enum.zip(axes, in_dims))

      expanded =
        Enum.reduce_while(0..(out_rank - 1)//1, [], fn ax, acc ->
          od = Enum.at(out_dims, ax)

          case Map.fetch(in_by_out_ax, ax) do
            {:ok, id} ->
              cond do
                id == od ->
                  {:cont, acc}

                SymDim.static_eq?(id, 1) and is_integer(od) and od > 1 ->
                  {:cont, [{ax, od} | acc]}

                true ->
                  {:halt, :invalid}
              end

            :error ->
              cond do
                SymDim.static_eq?(od, 1) -> {:cont, acc}
                is_integer(od) and od > 1 -> {:cont, [{ax, od} | acc]}
                true -> {:halt, :invalid}
              end
          end
        end)

      case expanded do
        [{rep_ax, g}] when is_integer(g) and g > 1 and is_integer(h_q) and rem(h_q, g) == 0 ->
          h_kv = div(h_q, g)
          before_size = out_dims |> Enum.take(rep_ax) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          after_size = out_dims |> Enum.drop(rep_ax + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

          case k_layout do
            :bhsd ->
              exp_before = SymDim.mul(b, h_kv)
              exp_after = SymDim.mul(s_kv, d)

              if before_size == exp_before and after_size == exp_after do
                {:ok, h_kv, {b, h_kv, s_kv, d}}
              else
                :error
              end

            :bshd ->
              exp_before = SymDim.mul(SymDim.mul(b, s_kv), h_kv)
              exp_after = d

              if before_size == exp_before and after_size == exp_after do
                {:ok, h_kv, {b, s_kv, h_kv, d}}
              else
                :error
              end

            _ ->
              :error
          end

        _ ->
          :error
      end
    else
      :error
    end
  end

  defp match_general_gqa_repeat(_, _, _, _, _, _, _, _), do: :error

  defp resolve_repeat_kv_source(
         indexed,
         nodes,
         mid_id,
         raw_shape,
         output_ids,
         consumers,
         can_drop? \\ true
       ) do
    mid_node = Map.fetch!(nodes, mid_id)

    cond do
      mid_node.shape == raw_shape ->
        {:ok, mid_id, []}

      true ->
        case find_stage_producing(indexed, mid_id) do
          {{:view_alias, %{src: src_id} = va}, va_idx} ->
            if zero_offset_view_alias?(va) do
              drop_this? =
                can_drop? and not MapSet.member?(output_ids, mid_id) and
                  Map.get(consumers, mid_id, 0) == 1

              drop_this = if drop_this?, do: [va_idx], else: []

              case resolve_repeat_kv_source(
                     indexed,
                     nodes,
                     src_id,
                     raw_shape,
                     output_ids,
                     consumers,
                     drop_this?
                   ) do
                {:ok, raw_id, rest_drops} -> {:ok, raw_id, drop_this ++ rest_drops}
                :error -> :error
              end
            else
              :error
            end

          _ ->
            # Any materialized tensor whose zero-offset row-major reshape yielded the
            # broadcast source (e.g. a 3D {B, S, Hkv*D} projection output) has identical
            # contiguous flat memory to {B, S, Hkv, D} / {B, Hkv, S, D}.
            if Types.shape_size(mid_node.shape) == Types.shape_size(raw_shape) do
              {:ok, mid_id, []}
            else
              :error
            end
        end
    end
  end

  defp unwrap_gqa_5d_views(
         indexed,
         nodes,
         q5_id,
         out5_id,
         out5_shape,
         pv_idx,
         b,
         h_q,
         s_q,
         d,
         output_ids,
         consumers
       ) do
    {q_id, q_drops} =
      case find_stage_producing(indexed, q5_id) do
        {{:view_alias, %{src: q4_id} = va}, va_idx} ->
          if zero_offset_view_alias?(va) do
            case Map.fetch!(nodes, q4_id) do
              %{shape: {^b, ^h_q, ^s_q, ^d}} ->
                if not MapSet.member?(output_ids, q5_id) and Map.get(consumers, q5_id, 0) == 1 do
                  {q4_id, [va_idx]}
                else
                  {q4_id, []}
                end

              _ ->
                {q5_id, []}
            end
          else
            {q5_id, []}
          end

        _ ->
          {q5_id, []}
      end

    # Check if pv_dot output is immediately reshaped to {b, h_q, s_q, d}
    {out_id, out_shape, rep_idx, out_drops, out_temps} =
      if not MapSet.member?(output_ids, out5_id) and Map.get(consumers, out5_id, 0) == 1 do
        case find_sole_consumer_stage(indexed, out5_id, pv_idx) do
          {{:view_alias, %{out_node: r_out, shape: {^b, ^h_q, ^s_q, ^d}} = r_va}, r_idx} ->
            if zero_offset_view_alias?(r_va) do
              {r_out, {b, h_q, s_q, d}, r_idx, [pv_idx], [out5_id]}
            else
              {out5_id, out5_shape, pv_idx, [], []}
            end

          {{:fused_elem,
            %{
              nodes: [%{op: :reshape, args: [^out5_id], shape: {^b, ^h_q, ^s_q, ^d}}],
              out_node: r_out
            }}, r_idx} ->
            {r_out, {b, h_q, s_q, d}, r_idx, [pv_idx], [out5_id]}

          _ ->
            {out5_id, out5_shape, pv_idx, [], []}
        end
      else
        {out5_id, out5_shape, pv_idx, [], []}
      end

    {q_id, out_id, out_shape, rep_idx, q_drops ++ out_drops, out_temps}
  end

  defp causal_mask_mode_ok?(:seq_col, _s_q), do: true
  defp causal_mask_mode_ok?(:full, _s_q), do: true
  defp causal_mask_mode_ok?(:col, s_q), do: SymDim.static_eq?(s_q, 1)
  defp causal_mask_mode_ok?(_, _), do: false

  defp classify_attention_mask(
         %{mask: nil},
         _s_q,
         _s_kv,
         _d,
         _target,
         _indexed,
         _embedded,
         _output_ids,
         _consumers
       ) do
    {:ok, :none, nil, nil, nil, nil, false, [], []}
  end

  defp classify_attention_mask(
         %{
           mask: mask_id,
           mask_type: mask_type,
           mask_shape: mask_shape,
           mask_mode: mask_mode,
           mask_fill: fill
         },
         s_q,
         s_kv,
         d,
         target,
         indexed,
         embedded,
         output_ids,
         consumers
       )
       when fill in [:bias_binary, :bias_general] do
    cond do
      # Binary additive bias from pure causal mask with true -Inf fill
      fill == :bias_binary and causal_mask_mode_ok?(mask_mode, s_q) and
          match?(
            {:ok, :causal, _, _},
            match_bias_causal_mask(mask_id, s_q, s_kv, indexed, embedded, output_ids, consumers)
          ) ->
        {:ok, :causal, drop_idxs, drop_temps} =
          match_bias_causal_mask(mask_id, s_q, s_kv, indexed, embedded, output_ids, consumers)

        {:ok, :causal, nil, nil, nil, nil, false, drop_idxs, drop_temps}

      # Binary additive bias (e.g. Llama/Qwen3/Gemma key_mask & causal_mask, BERT key_mask,
      # sliding window): exact on GPU MaterializedMask, GPU FlashDecode, and CPU FlashAttention
      fill == :bias_binary and
          mask_mode in [
            :full,
            :col,
            :head_col,
            :seq_col,
            :batch_col,
            :batch_seq_col,
            :head_seq_col
          ] ->
        {:ok, :bias_mask, mask_id, mask_type, mask_shape, mask_mode, false, [], []}

      # General non-binary float bias (e.g. T5 relative bias): exact on CPU & GPU FlashDecode
      fill == :bias_general and
        (target == :cpu or sdpa_decode_eligible?(s_q, s_kv, d)) and
          mask_mode in [
            :full,
            :col,
            :head_col,
            :seq_col,
            :batch_col,
            :batch_seq_col,
            :head_seq_col
          ] ->
        {:ok, :bias_mask, mask_id, mask_type, mask_shape, mask_mode, false, [], []}

      true ->
        :error
    end
  end

  defp classify_attention_mask(
         %{mask: mask_id, mask_shape: mask_shape, mask_mode: mask_mode, mask_fill: :neg_infinity},
         s_q,
         s_kv,
         d,
         _target,
         indexed,
         embedded,
         output_ids,
         consumers
       ) do
    cond do
      # Case 1: Compile-time embedded mask tensor; verify mode targets (Sq, Skv) and bytes are exact bottom-right causal
      Map.has_key?(embedded, mask_id) ->
        inp = Map.fetch!(embedded, mask_id)

        if causal_mask_mode_ok?(mask_mode, s_q) and inp.type == {:u, 8} and
             SymDim.static_int?(s_q) and SymDim.static_int?(s_kv) and
             s_q <= s_kv and causal_mask_binary?(inp.binary, s_q, s_kv) do
          {:ok, :causal, nil, nil, nil, nil, false, [], []}
        else
          # Embedded KV-cache valid mask for decode
          if mask_mode in [:col, :batch_col] and sdpa_decode_eligible?(s_q, s_kv, d) do
            {:ok, :kv_mask, mask_id, {:u, 8}, mask_shape, mask_mode, mask_mode == :batch_col, [],
             []}
          else
            :error
          end
        end

      # Case 2: Runtime KV-cache valid-length mask for FlashDecoding (Sq <= 8)
      mask_mode in [:col, :batch_col] and sdpa_decode_eligible?(s_q, s_kv, d) ->
        {:ok, :kv_mask, mask_id, {:u, 8}, mask_shape, mask_mode, mask_mode == :batch_col, [], []}

      # Case 3: Mask produced inline via Nx.iota(axis: c) <= Nx.iota(axis: r) [+ (s_kv - s_q)]
      causal_mask_mode_ok?(mask_mode, s_q) ->
        case match_iota_causal_mask(mask_id, s_q, s_kv, indexed, output_ids, consumers) do
          {:ok, :causal, drop_idxs, drop_temps} ->
            {:ok, :causal, nil, nil, nil, nil, false, drop_idxs, drop_temps}

          :error ->
            :error
        end

      true ->
        :error
    end
  end

  defp classify_attention_mask(_, _, _, _, _, _, _, _, _), do: :error

  defp unwrap_view_alias_for_mask(indexed, id, output_ids, consumers, can_drop? \\ true) do
    case find_stage_producing(indexed, id) do
      {{:view_alias, va}, va_idx} ->
        if zero_offset_view_alias?(va) do
          drop_this? =
            can_drop? and not MapSet.member?(output_ids, id) and Map.get(consumers, id, 0) == 1

          {root_id, rest_idxs, rest_can_drop?} =
            unwrap_view_alias_for_mask(indexed, va.src, output_ids, consumers, drop_this?)

          if drop_this? do
            {root_id, [va_idx | rest_idxs], rest_can_drop?}
          else
            {root_id, rest_idxs, false}
          end
        else
          {id, [], can_drop?}
        end

      _ ->
        {id, [], can_drop?}
    end
  end

  defp match_bias_causal_mask(bias_id, s_q, s_kv, indexed, embedded, output_ids, consumers) do
    {raw_id, alias_idxs, can_drop_raw?} =
      unwrap_view_alias_for_mask(indexed, bias_id, output_ids, consumers)

    case find_stage_producing(indexed, raw_id) do
      {{:fused_elem, %{nodes: st_nodes, out_node: out_id, shape: shape}}, mst_idx} ->
        smap = Map.new(st_nodes, &{&1.id, &1})

        with true <- valid_causal_2d_shape?(shape, s_q, s_kv),
             %{op: :select, args: [mask_expr, zero_id, fill_id]} <- Map.get(smap, out_id),
             {:ok, z} when is_number(z) and z == 0.0 <- eval_const_node(zero_id, smap),
             {:ok, :neg_infinity} <- eval_const_node(fill_id, smap) do
          is_causal? =
            cond do
              Map.has_key?(smap, mask_expr) ->
                iota_causal_expr?(mask_expr, shape, smap, s_q, s_kv, indexed)

              Map.has_key?(embedded, mask_expr) ->
                inp = Map.fetch!(embedded, mask_expr)

                inp.type == {:u, 8} and SymDim.static_int?(s_q) and SymDim.static_int?(s_kv) and
                  s_q <= s_kv and causal_mask_binary?(inp.binary, s_q, s_kv)

              true ->
                match?(
                  {:ok, :causal, _, _},
                  match_iota_causal_mask(mask_expr, s_q, s_kv, indexed, output_ids, consumers)
                )
            end

          if is_causal? do
            {drop_idxs, drop_temps} =
              if can_drop_raw? and not MapSet.member?(output_ids, raw_id) and
                   Map.get(consumers, raw_id, 0) == 1 do
                {alias_idxs ++ [mst_idx], [raw_id]}
              else
                {alias_idxs, []}
              end

            {:ok, :causal, drop_idxs, drop_temps}
          else
            :error
          end
        else
          _ -> :error
        end

      _ ->
        :error
    end
  end

  defp match_iota_causal_mask(mask_id, s_q, s_kv, indexed, output_ids, consumers) do
    # Follow optional view_alias ({Sq, Skv} -> {1, Sq, Skv} / {1, 1, Sq, Skv})
    {raw_id, alias_idxs, can_drop_raw?} =
      unwrap_view_alias_for_mask(indexed, mask_id, output_ids, consumers)

    case find_stage_producing(indexed, raw_id) do
      {{:fused_elem, mst}, mst_idx} ->
        if iota_causal_stage?(mst, s_q, s_kv, indexed) do
          {drop_idxs, drop_temps} =
            if can_drop_raw? and not MapSet.member?(output_ids, raw_id) and
                 Map.get(consumers, raw_id, 0) == 1 do
              {alias_idxs ++ [mst_idx], [raw_id]}
            else
              {alias_idxs, []}
            end

          {:ok, :causal, drop_idxs, drop_temps}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp iota_causal_stage?(%{nodes: st_nodes, out_node: out_id, shape: shape}, s_q, s_kv, indexed) do
    smap = Map.new(st_nodes, &{&1.id, &1})
    iota_causal_expr?(out_id, shape, smap, s_q, s_kv, indexed)
  end

  defp valid_causal_2d_shape?(shape, s_q, s_kv) do
    shape in [
      {s_q, s_kv},
      {1, s_q, s_kv},
      {1, 1, s_q, s_kv},
      {1, 1, 1, s_q, s_kv}
    ]
  end

  defp iota_causal_expr?(expr_id, shape, smap, s_q, s_kv, indexed) do
    valid_shape? = valid_causal_2d_shape?(shape, s_q, s_kv)

    expected_off =
      cond do
        s_q == s_kv -> 0
        is_integer(s_q) and is_integer(s_kv) and s_q < s_kv -> s_kv - s_q
        true -> nil
      end

    if valid_shape? and tuple_size(shape) >= 2 and is_integer(expected_off) do
      match_causal_cmp_expr?(expr_id, shape, s_q, s_kv, smap, expected_off, indexed)
    else
      false
    end
  end

  defp match_causal_cmp_expr?(expr_id, shape, s_q, s_kv, smap, expected_off, indexed) do
    case Map.get(smap, expr_id) do
      %{op: :logical_and, args: [a, b]} ->
        (match?({:ok, v} when is_number(v) and v != 0.0, eval_const_node(a, smap)) and
           match_causal_cmp_expr?(b, shape, s_q, s_kv, smap, expected_off, indexed)) or
          (match?({:ok, v} when is_number(v) and v != 0.0, eval_const_node(b, smap)) and
             match_causal_cmp_expr?(a, shape, s_q, s_kv, smap, expected_off, indexed))

      %{op: :reshape, args: [inner]} ->
        case Map.get(smap, inner) do
          %{shape: inner_shape} ->
            if valid_causal_2d_shape?(inner_shape, s_q, s_kv) do
              match_causal_cmp_expr?(inner, inner_shape, s_q, s_kv, smap, expected_off, indexed)
            else
              false
            end

          _ ->
            false
        end

      %{op: :broadcast, args: [inner], axes: axes} when is_list(axes) ->
        case Map.get(smap, inner) do
          %{shape: inner_shape} ->
            in_rank = tuple_size(inner_shape)
            out_rank = tuple_size(shape)

            if valid_causal_2d_shape?(inner_shape, s_q, s_kv) and length(axes) == in_rank and
                 Enum.at(axes, in_rank - 2) == out_rank - 2 and
                 Enum.at(axes, in_rank - 1) == out_rank - 1 do
              match_causal_cmp_expr?(inner, inner_shape, s_q, s_kv, smap, expected_off, indexed)
            else
              false
            end

          _ ->
            false
        end

      %{op: :less_equal, args: [l, r]} ->
        rank = tuple_size(shape)
        match_shifted_iota_le?(l, r, rank - 1, s_kv, rank - 2, s_q, expected_off, smap, indexed)

      %{op: :greater_equal, args: [l, r]} ->
        rank = tuple_size(shape)
        match_shifted_iota_le?(r, l, rank - 1, s_kv, rank - 2, s_q, expected_off, smap, indexed)

      _ ->
        false
    end
  end

  defp match_shifted_iota_le?(col_id, row_id, c_ax, c_ext, r_ax, r_ext, 0, smap, indexed) do
    match_iota_axis?(col_id, c_ax, c_ext, smap, indexed) and
      (match_iota_axis?(row_id, r_ax, r_ext, smap, indexed) or
         match_iota_plus_const?(row_id, r_ax, r_ext, 0, smap, indexed))
  end

  defp match_shifted_iota_le?(col_id, row_id, c_ax, c_ext, r_ax, r_ext, off, smap, indexed)
       when off > 0 do
    # Either col <= row + off, or col - off <= row
    (match_iota_axis?(col_id, c_ax, c_ext, smap, indexed) and
       match_iota_plus_const?(row_id, r_ax, r_ext, off, smap, indexed)) or
      (match_iota_axis?(row_id, r_ax, r_ext, smap, indexed) and
         match_iota_minus_const?(col_id, c_ax, c_ext, off, smap, indexed))
  end

  defp all_other_axes_unit?(shape, target_ax) do
    rank = tuple_size(shape)

    Enum.all?(0..(rank - 1)//1, fn ax ->
      ax == target_ax or SymDim.static_eq?(elem(shape, ax), 1)
    end)
  end

  defp iota_range_exact?({:s, bits}, lo, :symbolic),
    do: bits >= 32 and lo >= -Bitwise.bsl(1, bits - 1)

  defp iota_range_exact?({:s, bits}, lo, hi) when is_integer(lo) and is_integer(hi) do
    min_v = -Bitwise.bsl(1, bits - 1)
    max_v = Bitwise.bsl(1, bits - 1) - 1
    lo >= min_v and hi <= max_v
  end

  defp iota_range_exact?({:u, bits}, lo, :symbolic), do: bits >= 32 and lo >= 0

  defp iota_range_exact?({:u, bits}, lo, hi) when is_integer(lo) and is_integer(hi) do
    max_v = Bitwise.bsl(1, bits) - 1
    lo >= 0 and hi <= max_v
  end

  defp iota_range_exact?({:f, 64}, _lo, :symbolic), do: true

  defp iota_range_exact?({:f, 64}, lo, hi) when is_integer(lo) and is_integer(hi),
    do: abs(lo) <= 9_007_199_254_740_992 and abs(hi) <= 9_007_199_254_740_992

  defp iota_range_exact?({:f, 32}, lo, hi) when is_integer(lo) and is_integer(hi),
    do: abs(lo) <= 16_777_216 and abs(hi) <= 16_777_216

  defp iota_range_exact?({:f, 16}, lo, hi) when is_integer(lo) and is_integer(hi),
    do: abs(lo) <= 2048 and abs(hi) <= 2048

  defp iota_range_exact?({:bf, 16}, lo, hi) when is_integer(lo) and is_integer(hi),
    do: abs(lo) <= 256 and abs(hi) <= 256

  defp iota_range_exact?(_, _, _), do: false

  defp map_reshape_iota_axis(rshape, ishape, target_ax, expected_extent) do
    rd = tuple_size(rshape)
    id_r = tuple_size(ishape)
    off = rd - id_r

    cond do
      # Case A: prepending leading unit dims only (e.g. {Sq, 1} -> {1, 1, Sq, 1})
      off >= 0 and target_ax >= off and target_ax < rd and
        elem(rshape, target_ax) == expected_extent and
        elem(ishape, target_ax - off) == expected_extent and
        Enum.all?(0..(off - 1)//1, &SymDim.static_eq?(elem(rshape, &1), 1)) and
          Enum.all?(0..(id_r - 1)//1, &(elem(ishape, &1) == elem(rshape, &1 + off))) ->
        {:ok, target_ax - off}

      # Case B: pure 1D-with-unit-dims reshape (e.g. {Sq} -> {Sq, 1})
      target_ax >= 0 and target_ax < rd and
        elem(rshape, target_ax) == expected_extent and
          all_other_axes_unit?(rshape, target_ax) ->
        case Enum.filter(0..(id_r - 1)//1, &(elem(ishape, &1) == expected_extent)) do
          [inner_ax] ->
            if all_other_axes_unit?(ishape, inner_ax), do: {:ok, inner_ax}, else: :error

          _ ->
            if SymDim.static_eq?(expected_extent, 1) and id_r >= 1 and
                 all_other_axes_unit?(ishape, 0) do
              {:ok, 0}
            else
              :error
            end
        end

      true ->
        :error
    end
  end

  defp find_iota_stage_shape(indexed, nid) do
    case find_stage_producing(indexed, nid) do
      {{:fused_elem, %{out_node: ^nid, shape: shape}}, _} -> {:ok, shape}
      {{:view_alias, %{out_node: ^nid, shape: shape}}, _} -> {:ok, shape}
      _ -> :error
    end
  end

  defp unwrap_iota_view_alias(indexed, id, target_ax, expected_extent) do
    case find_stage_producing(indexed, id) do
      {{:view_alias, va}, _idx} ->
        if zero_offset_view_alias?(va) do
          with {:ok, src_shape} <- find_iota_stage_shape(indexed, va.src),
               {:ok, src_ax} <-
                 map_reshape_iota_axis(va.shape, src_shape, target_ax, expected_extent) do
            unwrap_iota_view_alias(indexed, va.src, src_ax, expected_extent)
          else
            _ -> :error
          end
        else
          :error
        end

      _ ->
        {:ok, id, target_ax}
    end
  end

  defp match_iota_axis?(id, target_ax, expected_extent, smap, indexed) do
    hi = if is_integer(expected_extent), do: max(0, expected_extent - 1), else: :symbolic

    case Map.get(smap, id) do
      %{op: :iota, axis: ^target_ax, shape: ishape, type: itype} ->
        target_ax >= 0 and target_ax < tuple_size(ishape) and
          elem(ishape, target_ax) == expected_extent and
          iota_range_exact?(itype, 0, hi)

      %{op: :iota, axis: nil, shape: ishape, type: itype} ->
        rank = tuple_size(ishape)

        target_ax >= 0 and target_ax < rank and
          elem(ishape, target_ax) == expected_extent and
          all_other_axes_unit?(ishape, target_ax) and
          iota_range_exact?(itype, 0, hi)

      %{op: :broadcast, args: [inner], axes: axes} when is_list(axes) ->
        case Enum.find_index(axes, &(&1 == target_ax)) do
          nil -> false
          inner_ax -> match_iota_axis?(inner, inner_ax, expected_extent, smap, indexed)
        end

      %{op: :reshape, args: [inner], shape: rshape} ->
        case Map.get(smap, inner) do
          %{shape: ishape} ->
            case map_reshape_iota_axis(rshape, ishape, target_ax, expected_extent) do
              {:ok, inner_ax} ->
                match_iota_axis?(inner, inner_ax, expected_extent, smap, indexed)

              :error ->
                false
            end

          _ ->
            false
        end

      nil ->
        with {:ok, raw_id, raw_ax} <-
               unwrap_iota_view_alias(indexed, id, target_ax, expected_extent),
             {{:fused_elem, %{nodes: up_nodes, out_node: ^raw_id}}, _} <-
               find_stage_producing(indexed, raw_id) do
          up_smap = Map.new(up_nodes, &{&1.id, &1})
          match_iota_axis?(raw_id, raw_ax, expected_extent, up_smap, indexed)
        else
          _ -> false
        end

      _ ->
        false
    end
  end

  defp match_iota_plus_const?(id, ax, ext, off, smap, indexed) do
    case Map.get(smap, id) do
      %{op: :broadcast, args: [inner], axes: axes} when is_list(axes) ->
        case Enum.find_index(axes, &(&1 == ax)) do
          nil -> false
          inner_ax -> match_iota_plus_const?(inner, inner_ax, ext, off, smap, indexed)
        end

      %{op: :add, args: [a, b], type: add_type} ->
        hi = if is_integer(ext), do: max(0, ext - 1) + off, else: :symbolic

        iota_range_exact?(add_type, off, hi) and
          ((match_iota_axis?(a, ax, ext, smap, indexed) and
              match?({:ok, v} when v == off * 1.0, eval_const_node(b, smap))) or
             (match_iota_axis?(b, ax, ext, smap, indexed) and
                match?({:ok, v} when v == off * 1.0, eval_const_node(a, smap))))

      nil ->
        with {:ok, raw_id, raw_ax} <- unwrap_iota_view_alias(indexed, id, ax, ext),
             {{:fused_elem, %{nodes: up_nodes, out_node: ^raw_id}}, _} <-
               find_stage_producing(indexed, raw_id) do
          up_smap = Map.new(up_nodes, &{&1.id, &1})
          match_iota_plus_const?(raw_id, raw_ax, ext, off, up_smap, indexed)
        else
          _ -> false
        end

      _ ->
        false
    end
  end

  defp match_iota_minus_const?(id, ax, ext, off, smap, indexed) do
    case Map.get(smap, id) do
      %{op: :broadcast, args: [inner], axes: axes} when is_list(axes) ->
        case Enum.find_index(axes, &(&1 == ax)) do
          nil -> false
          inner_ax -> match_iota_minus_const?(inner, inner_ax, ext, off, smap, indexed)
        end

      %{op: :subtract, args: [a, b], type: sub_type} ->
        hi = if is_integer(ext), do: max(0, ext - 1) - off, else: :symbolic

        iota_range_exact?(sub_type, -off, hi) and
          match_iota_axis?(a, ax, ext, smap, indexed) and
          match?({:ok, v} when v == off * 1.0, eval_const_node(b, smap))

      nil ->
        with {:ok, raw_id, raw_ax} <- unwrap_iota_view_alias(indexed, id, ax, ext),
             {{:fused_elem, %{nodes: up_nodes, out_node: ^raw_id}}, _} <-
               find_stage_producing(indexed, raw_id) do
          up_smap = Map.new(up_nodes, &{&1.id, &1})
          match_iota_minus_const?(raw_id, raw_ax, ext, off, up_smap, indexed)
        else
          _ -> false
        end

      _ ->
        false
    end
  end

  defp causal_mask_binary?(bin, s_q, s_kv)
       when is_integer(s_q) and is_integer(s_kv) and s_q <= s_kv and byte_size(bin) == s_q * s_kv do
    off = s_kv - s_q

    Enum.all?(0..(s_q - 1), fn r ->
      row_off = r * s_kv
      ones = r + 1 + off
      zeros = s_kv - ones

      :binary.part(bin, row_off, ones) == :binary.copy(<<1>>, ones) and
        (zeros == 0 or :binary.part(bin, row_off + ones, zeros) == :binary.copy(<<0>>, zeros))
    end)
  end

  defp causal_mask_binary?(_, _, _), do: false

  defp try_absorb_layout_transposes(
         :d3,
         indexed,
         q_id,
         k_id,
         v_id,
         out_node,
         out_shape,
         rep_idx,
         1,
         h,
         h,
         s_q,
         s_kv,
         d,
         k_layout,
         output_ids,
         consumers,
         base_drop_idxs,
         mask_node
       ) do
    k_axes = if k_layout == :hsd, do: [1, 0, 2], else: [1, 2, 0]

    absorb_per_tensor_transposes(
      indexed,
      :hsd,
      :shd,
      k_layout,
      q_id,
      {s_q, h, d},
      [1, 0, 2],
      k_id,
      {s_kv, h, d},
      k_axes,
      v_id,
      {s_kv, h, d},
      [1, 0, 2],
      out_node,
      out_shape,
      {h, s_q, d},
      [1, 0, 2],
      rep_idx,
      output_ids,
      consumers,
      base_drop_idxs,
      mask_node
    )
  end

  defp try_absorb_layout_transposes(
         rank_kind,
         indexed,
         q_id,
         k_id,
         v_id,
         out_node,
         out_shape,
         rep_idx,
         b,
         h_q,
         h_kv,
         s_q,
         s_kv,
         d,
         k_layout,
         output_ids,
         consumers,
         base_drop_idxs,
         mask_node
       )
       when rank_kind in [:d4, :d5] do
    if out_shape == {b, h_q, s_q, d} do
      k_axes = if k_layout == :bhsd, do: [0, 2, 1, 3], else: [0, 2, 3, 1]

      absorb_per_tensor_transposes(
        indexed,
        :bhsd,
        :bshd,
        k_layout,
        q_id,
        {b, s_q, h_q, d},
        [0, 2, 1, 3],
        k_id,
        {b, s_kv, h_kv, d},
        k_axes,
        v_id,
        {b, s_kv, h_kv, d},
        [0, 2, 1, 3],
        out_node,
        out_shape,
        {b, h_q, s_q, d},
        [0, 2, 1, 3],
        rep_idx,
        output_ids,
        consumers,
        base_drop_idxs,
        mask_node
      )
    else
      {:bhsd, k_layout, :bhsd, :bhsd, q_id, k_id, v_id, out_node, out_shape, rep_idx, [], []}
    end
  end

  defp absorb_per_tensor_transposes(
         indexed,
         base_layout,
         abs_layout,
         k_base_layout,
         q_id,
         q_in_shape,
         q_axes,
         k_id,
         k_in_shape,
         k_axes,
         v_id,
         v_in_shape,
         v_axes,
         out_node,
         out_shape,
         o_in_shape,
         o_axes,
         rep_idx,
         output_ids,
         consumers,
         base_drop_idxs,
         mask_node
       ) do
    {q_layout, q_in, q_abs} =
      match_input_layout_transpose(indexed, q_id, q_in_shape, q_axes, base_layout, abs_layout)

    {k_layout, k_in, k_abs} =
      match_input_layout_transpose(indexed, k_id, k_in_shape, k_axes, k_base_layout, abs_layout)

    {v_layout, v_in, v_abs} =
      match_input_layout_transpose(indexed, v_id, v_in_shape, v_axes, base_layout, abs_layout)

    {o_layout, final_out, final_shape, final_rep_idx} =
      if not MapSet.member?(output_ids, out_node) and Map.get(consumers, out_node, 0) == 1 do
        case find_sole_consumer_stage(indexed, out_node, rep_idx) do
          {{:transpose, %{input_shape: ^o_in_shape, axes: ^o_axes} = o_tr}, o_idx} ->
            {abs_layout, o_tr.out_node, o_tr.out_shape, o_idx}

          _ ->
            {base_layout, out_node, out_shape, rep_idx}
        end
      else
        {base_layout, out_node, out_shape, rep_idx}
      end

    abs_refs = Enum.reject([q_abs, k_abs, v_abs], &is_nil/1)
    replaced_idxs = MapSet.new([rep_idx, final_rep_idx | base_drop_idxs])

    fa_kept_inputs =
      [q_in, k_in, v_in, mask_node]
      |> Enum.reject(&is_nil/1)
      |> MapSet.new()

    surviving_reads =
      Enum.reduce(indexed, MapSet.new(), fn {stage, idx}, acc ->
        if MapSet.member?(replaced_idxs, idx) do
          acc
        else
          stage
          |> stage_input_ids()
          |> Enum.reduce(acc, &MapSet.put(&2, &1))
        end
      end)

    {drop_idxs, drop_temps} =
      abs_refs
      |> Enum.uniq_by(&elem(&1, 0))
      |> Enum.reduce({[], []}, fn {tid, tidx}, {idxs, tmps} ->
        if not MapSet.member?(output_ids, tid) and
             not MapSet.member?(fa_kept_inputs, tid) and
             not MapSet.member?(surviving_reads, tid) do
          {[tidx | idxs], [tid | tmps]}
        else
          {idxs, tmps}
        end
      end)

    {q_layout, k_layout, v_layout, o_layout, q_in, k_in, v_in, final_out, final_shape,
     final_rep_idx, Enum.uniq(drop_idxs), Enum.uniq(drop_temps)}
  end

  defp match_input_layout_transpose(indexed, tid, in_shape, axes, base_layout, abs_layout) do
    case find_stage_producing(indexed, tid) do
      {{:transpose, %{input_shape: ^in_shape, axes: ^axes} = tr}, idx} ->
        {abs_layout, tr.input, {tid, idx}}

      _ ->
        {base_layout, tid, nil}
    end
  end

  ## Scalar Constant Folding Helpers

  defp int_fits_type?(val, {:u, bits}) when is_integer(val),
    do: val >= 0 and val < Bitwise.bsl(1, bits)

  defp int_fits_type?(val, {:s, bits}) when is_integer(val) do
    half = Bitwise.bsl(1, bits - 1)
    val >= -half and val < half
  end

  defp int_fits_type?(_, _), do: false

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

      if int_fits_type?(res, type), do: {:ok, res}, else: :no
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

  ## Multi-Output Elementwise Stage Fusion

  @max_fused_elem_buffers 20
  @max_fused_elem_nodes 250

  defp fuse_multi_output_elem_stages(stages, nodes, temp_buffers, outputs) do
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
    reads = MapSet.new(stage_input_ids(stage))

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
      writes = MapSet.new(stage_output_ids(stage))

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
          Enum.reduce(stage_input_ids(s), acc, &MapSet.put(&2, &1))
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

  defp stage_output_ids({:fused_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  defp stage_output_ids({:qkv_post, st}), do: st.outputs
  defp stage_output_ids({:eigh, st}), do: st.outputs
  defp stage_output_ids({:svd, st}), do: st.outputs
  defp stage_output_ids({:lu, st}), do: st.outputs
  defp stage_output_ids({:qr, st}), do: st.outputs
  defp stage_output_ids({:top_k, st}), do: st.outputs
  defp stage_output_ids({:quant_quantize, st}), do: st.outputs
  defp stage_output_ids({:cond, st}), do: st.outputs
  defp stage_output_ids({:while, st}), do: st.outputs
  defp stage_output_ids({:custom_kernel, st}), do: st.outputs
  defp stage_output_ids({:io_call, st}), do: st.outputs
  defp stage_output_ids({:runtime_call, st}), do: st.outputs
  defp stage_output_ids({_kind, %{out_node: oid}}), do: [oid]

  ## Pure & Segmented Optimization Pipelines + Monotonic io_call Ordering

  defp run_pure_optimization_pipeline(stages, nodes, inputs, temp_buffers, outputs, target, opts) do
    {stages, temp_buffers} = elide_view_stages(stages, nodes, temp_buffers, outputs)
    {stages, temp_buffers} = absorb_dot_rhs_transposes(stages, temp_buffers, outputs)
    {stages, temp_buffers} = fuse_quant_matmul_stages(stages, temp_buffers, outputs)

    {stages, temp_buffers} =
      fuse_quant_matmul_residuals(stages, nodes, temp_buffers, outputs)

    fuse_matmul? = Keyword.get(opts, :fuse_matmul_epilogue, target == :gpu)

    {stages, temp_buffers} =
      if fuse_matmul? do
        fuse_matmul_epilogues(stages, nodes, temp_buffers, outputs)
      else
        {stages, temp_buffers}
      end

    {stages, temp_buffers} =
      fuse_high_level_patterns(stages, nodes, inputs, temp_buffers, outputs, target)

    {stages, temp_buffers} =
      fuse_reduce_unary_stages(stages, nodes, temp_buffers, outputs, target)

    {stages, temp_buffers} =
      fuse_multi_output_elem_stages(stages, nodes, temp_buffers, outputs)

    elide_contiguous_slice_views(stages, nodes, temp_buffers, outputs, target)
  end

  defp run_pure_subgraph_optimization_pipeline(
         stages,
         nodes,
         inputs,
         temp_buffers,
         outputs,
         target,
         opts
       ) do
    {stages, temp_buffers} = elide_view_stages(stages, nodes, temp_buffers, outputs)
    {stages, temp_buffers} = absorb_dot_rhs_transposes(stages, temp_buffers, outputs)
    {stages, temp_buffers} = fuse_quant_matmul_stages(stages, temp_buffers, outputs)

    {stages, temp_buffers} =
      fuse_quant_matmul_residuals(stages, nodes, temp_buffers, outputs)

    fuse_matmul? = Keyword.get(opts, :fuse_matmul_epilogue, target == :gpu)

    {stages, temp_buffers} =
      if fuse_matmul? do
        fuse_matmul_epilogues(stages, nodes, temp_buffers, outputs)
      else
        {stages, temp_buffers}
      end

    # Apply zero-scratch high-level fusions inside :cond/:while subgraphs as well
    # (e.g. autoregressive decode loops in text generation).
    {stages, temp_buffers} =
      fuse_subgraph_high_level_patterns(stages, nodes, inputs, temp_buffers, outputs, target)

    {stages, temp_buffers} =
      fuse_reduce_unary_stages(stages, nodes, temp_buffers, outputs, target)

    {stages, temp_buffers} =
      fuse_multi_output_elem_stages(stages, nodes, temp_buffers, outputs)

    elide_contiguous_slice_views(stages, nodes, temp_buffers, outputs, target)
  end

  ## Post-Matcher Single-Input Unary Prologue / Epilogue Fusion on `{:reduce, st}`

  defp fuse_reduce_unary_stages(stages, nodes, temp_buffers, outputs, target) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {rewritten, eliminated} =
      do_fuse_reduce_unary_stages(stages, nodes, output_ids, target, MapSet.new())

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {rewritten, remaining_temps}
  end

  defp do_fuse_reduce_unary_stages(stages, nodes, output_ids, target, eliminated) do
    consumers = count_stage_consumers(stages)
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

  defp fuse_subgraph_high_level_patterns(stages, nodes, inputs, temp_buffers, outputs, target) do
    output_ids = MapSet.new(outputs, & &1.node_id)
    {stages, elim1} = fuse_layer_norm_stages(stages, nodes, output_ids, MapSet.new())
    {stages, elim2} = fuse_rms_norm_stages(stages, nodes, output_ids, elim1)
    {stages, elim3} = fuse_softmax_stages(stages, nodes, output_ids, elim2)
    {stages, elim4} = fuse_rope_stages(stages, nodes, output_ids, elim3)
    {stages, elim5} = fuse_rms_norm_rope_stages(stages, output_ids, elim4, target)
    {stages, elim6} = fuse_split_elem_stages(stages, nodes, output_ids, elim5)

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
      |> Enum.flat_map(fn
        {:view_alias, _} -> []
        stage -> stage_output_ids(stage)
      end)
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
  defp optimize_segmented_stages(stages, nodes, inputs, outputs, target, opts) do
    ordered = order_stages_for_io_calls(stages)
    runs = split_into_runs(ordered)
    scope_out_set = MapSet.new(outputs, & &1.node_id)
    inputs_by_node = Map.new(inputs, &{&1.node_id, &1})

    {annotated_runs, _needed} =
      runs
      |> Enum.reverse()
      |> Enum.map_reduce(scope_out_set, fn
        {:host, stage}, needed ->
          reads = MapSet.new(stage_input_ids(stage))
          writes = MapSet.new(stage_output_ids(stage))
          {{:host, stage}, MapSet.union(MapSet.difference(needed, writes), reads)}

        {:pure, pure_stages}, needed ->
          produced =
            Enum.reduce(pure_stages, MapSet.new(), fn s, acc ->
              Enum.reduce(stage_output_ids(s), acc, &MapSet.put(&2, &1))
            end)

          live_outs = MapSet.intersection(produced, needed)

          reads =
            Enum.reduce(pure_stages, MapSet.new(), fn s, acc ->
              Enum.reduce(stage_input_ids(s), acc, &MapSet.put(&2, &1))
            end)

          next_needed = MapSet.union(MapSet.difference(needed, produced), reads)
          {{:pure, pure_stages, live_outs, MapSet.difference(reads, produced)}, next_needed}
      end)

    {opt_stages_rev, temps_rev} =
      annotated_runs
      |> Enum.reverse()
      |> Enum.reduce({[], []}, fn
        {:host, stage}, {st_acc, tmp_acc} ->
          {[stage | st_acc], tmp_acc}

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
            |> Enum.flat_map(&stage_output_ids/1)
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
                bytes: Types.byte_size(n.shape, n.type)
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

  defp split_into_runs(stages) do
    stages
    |> Enum.reduce([], fn stage, acc ->
      if stage_has_host_callbacks?(stage) do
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
          Enum.reduce(stage_output_ids(stage), acc, fn oid, m -> Map.put(m, oid, idx) end)
        end)

      {succs, in_deg} =
        stages
        |> Enum.with_index()
        |> Enum.reduce({%{}, %{}}, fn {stage, idx}, {s_acc, deg_acc} ->
          preds =
            stage
            |> stage_input_ids()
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

  @doc false
  @spec build_segment_graph(
          [tuple()],
          map(),
          [{integer(), boolean()}],
          [integer()],
          :cpu | :gpu,
          [atom()]
        ) :: t()
  def build_segment_graph(pure_stages, nodes, in_specs, out_ids, target, dynamic_dims) do
    {stages, _next_id} = renumber_all_stages(pure_stages, 0)

    inputs =
      in_specs
      |> Enum.with_index()
      |> Enum.map(fn {{nid, donatable?}, slot} ->
        n = Map.fetch!(nodes, nid)

        %{
          slot: slot,
          node_id: nid,
          kind: :param,
          param_idx: slot,
          donatable?: donatable?,
          binary: nil,
          shape: n.shape,
          type: n.type,
          size: Types.shape_size(n.shape),
          bytes: Types.byte_size(n.shape, n.type)
        }
      end)

    outputs =
      out_ids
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

    out_templates =
      Enum.map(outputs, fn out ->
        shape =
          if Enum.all?(Tuple.to_list(out.shape), &is_integer/1) do
            out.shape
          else
            Tuple.duplicate(1, tuple_size(out.shape))
          end

        Nx.template(shape, out.type)
      end)

    output_template = List.to_tuple(out_templates)

    out_set = MapSet.new(out_ids)
    in_set = MapSet.new(in_specs, &elem(&1, 0))

    temp_buffers =
      stages
      |> Enum.flat_map(fn
        {:view_alias, _} -> []
        stage -> stage_output_ids(stage)
      end)
      |> Enum.uniq()
      |> Enum.reject(&(MapSet.member?(out_set, &1) or MapSet.member?(in_set, &1)))
      |> Enum.map(fn nid ->
        n = Map.fetch!(nodes, nid)

        %{
          node_id: nid,
          shape: n.shape,
          type: n.type,
          size: Types.shape_size(n.shape),
          bytes: Types.byte_size(n.shape, n.type)
        }
      end)

    parallel_range_eligible? =
      case {target, stages, outputs} do
        {:cpu, [{:fused_elem, st}], [out]} ->
          Map.get(st, :out_nodes, [st.out_node]) == [out.node_id] and
            not SymDim.static_eq?(st.size, 0)

        _ ->
          false
      end

    %__MODULE__{
      target: target,
      inputs: inputs,
      outputs: outputs,
      output_template: output_template,
      nodes: nodes,
      stages: stages,
      temp_buffers: temp_buffers,
      dynamic_dims: dynamic_dims,
      domain_guards: [],
      parallel_range_eligible?: parallel_range_eligible?
    }
  end

  @doc false
  def stage_reads_list(stage), do: stage_input_ids(stage)

  @doc false
  def stage_writes_list(stage), do: stage_output_ids(stage)
end
