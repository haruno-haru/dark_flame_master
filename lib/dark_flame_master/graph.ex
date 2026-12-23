defmodule DarkFlameMaster.Graph do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.{Lower, Partition, Pipeline, Stage, StageSpec, Verify}
  alias DarkFlameMaster.{SymDim, Types}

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

  def unary_ops, do: GraphOps.unary_ops()
  def binary_ops, do: GraphOps.binary_ops()
  def reduce_ops, do: GraphOps.reduce_ops()

  @doc """
  Recursively yields all stages in `graph` (including stages nested inside `:cond` and `:while`
  subgraphs).
  """
  @spec all_stages(t()) :: [tuple()]
  def all_stages(%__MODULE__{stages: stages}) do
    Stage.flatten_stages(stages)
  end

  @doc """
  Returns true if `graph` (or any stage list) contains an active `:io_call` or `:runtime_call`
  stage (including inside nested `:cond` or `:while` subgraphs).
  """
  @spec has_host_callbacks?(t() | [tuple()]) :: boolean()
  def has_host_callbacks?(%__MODULE__{stages: stages}), do: has_host_callbacks?(stages)

  def has_host_callbacks?(stages) when is_list(stages), do: Stage.has_host_callbacks?(stages)

  @doc false
  @spec stage_has_host_callbacks?(tuple()) :: boolean()
  def stage_has_host_callbacks?(stage), do: Stage.stage_has_host_callbacks?(stage)

  @doc false
  @spec has_builtin_custom_kernels?(t() | [tuple()]) :: boolean()
  def has_builtin_custom_kernels?(%__MODULE__{stages: stages}),
    do: has_builtin_custom_kernels?(stages)

  def has_builtin_custom_kernels?(stages) when is_list(stages) do
    stages
    |> Stage.flatten_stages()
    |> Enum.any?(fn
      {:custom_kernel, %{spec: %{builtin: {kind, attrs}}}}
      when is_atom(kind) and is_map(attrs) ->
        true

      _ ->
        false
    end)
  end

  @doc """
  Verifies all structural, SSA, typing, aliasing, and buffer invariants of `graph` in O(V+E).
  Raises `ArgumentError` on any violation and returns `graph` unchanged when valid.
  """
  @spec verify!(t()) :: t()
  def verify!(%__MODULE__{} = graph), do: Verify.graph!(graph)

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
  def lower_dag(composite_expr, opts \\ []), do: Lower.lower_dag(composite_expr, opts)

  @doc """
  Runs stage partitioning, view-alias elision, matmul-epilogue fusion, and high-level
  pattern fusion on a lowered (static or symbolic) DAG map.
  """
  @spec optimize_and_fuse(map(), keyword()) :: t()
  def optimize_and_fuse(dag, opts \\ []) do
    verify? = Verify.enabled?()
    dag = DarkFlameMaster.Graph.Canonicalize.run(dag)
    if verify?, do: Verify.dag!(dag, :canonicalize)
    target = dag.target
    nodes = dag.nodes
    order = dag.order
    inputs = dag.inputs
    outputs = dag.outputs
    output_template = dag.output_template
    dynamic_dims = Map.get(dag, :dynamic_dims, [])
    domain_guards = Map.get(dag, :domain_guards, [])
    pass_opts = Keyword.put(opts, :__verify_graph__, verify?)
    vctx = %{nodes: nodes, inputs: inputs, outputs: outputs, target: target, verify?: verify?}

    {stages, temp_buffers} =
      Partition.build_fused_stages(
        nodes,
        order,
        inputs,
        outputs,
        target,
        pass_opts,
        &Pipeline.optimize_subgraph/7
      )
      |> Pipeline.checked(vctx, :build_fused_stages)

    {stages, temp_buffers} =
      if has_host_callbacks?(stages) do
        Pipeline.optimize_segmented_stages(stages, nodes, inputs, outputs, target, pass_opts)
        |> Pipeline.checked(vctx, :optimize_segmented_stages)
      else
        Pipeline.run_pure_optimization_pipeline(
          stages,
          nodes,
          inputs,
          temp_buffers,
          outputs,
          target,
          pass_opts
        )
      end

    {stages, _next_stage_id} = Stage.renumber_all_stages(stages, 0)

    stage_guards = collect_stage_guards(stages, target)

    parallel_range_eligible? =
      case {target, stages, outputs} do
        {:cpu, [{:fused_elem, st}], [out]} ->
          Map.get(st, :out_nodes, [st.out_node]) == [out.node_id] and
            not SymDim.static_eq?(st.size, 0)

        _ ->
          false
      end

    graph = %__MODULE__{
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

    if verify?, do: Verify.graph!(graph), else: graph
  end

  defp collect_stage_guards(stages, target) do
    stages
    |> Stage.flatten_stages()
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
    {stages, _next_id} = Stage.renumber_all_stages(pure_stages, 0)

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
      |> Enum.flat_map(&StageSpec.writes/1)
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

    graph = %__MODULE__{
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

    if Verify.enabled?(), do: Verify.graph!(graph), else: graph
  end

  @doc false
  def stage_reads_list(stage), do: StageSpec.reads(stage)

  @doc false
  def stage_writes_list(stage), do: StageSpec.defs(stage)
end
