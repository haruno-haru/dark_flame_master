defmodule DarkFlameMaster.Graph.StageSpec do
  @moduledoc false

  alias DarkFlameMaster.{SymDim, Types}

  @type stage :: {atom(), map()}
  @type id :: non_neg_integer()

  @tags [
    :fused_elem,
    :view_alias,
    :rms_norm,
    :layer_norm,
    :cross_entropy_soft,
    :cross_entropy_idx,
    :rope,
    :qkv_post,
    :split_elem,
    :softmax,
    :flash_attention,
    :reduce,
    :arg_reduce,
    :custom_reduce,
    :window_reduce,
    :custom_window_reduce,
    :window_scatter,
    :sort,
    :cumulative_scan,
    :conv,
    :triangular_solve,
    :fft,
    :eigh,
    :svd,
    :cholesky,
    :lu,
    :solve,
    :determinant,
    :qr,
    :top_k,
    :weighted_combine,
    :quant_quantize,
    :quant_dequantize,
    :quant_matmul,
    :gather_quant_matmul,
    :dot,
    :dot_fused,
    :transpose,
    :slice,
    :put_slice,
    :reverse,
    :pad,
    :gather,
    :indexed_scatter,
    :concatenate,
    :cond,
    :while,
    :custom_kernel,
    :io_call,
    :runtime_call
  ]

  @host_only_tags [:io_call, :runtime_call]
  @control_flow_tags [:cond, :while]
  @tag_set MapSet.new(@tags)

  @required_keys %{
    fused_elem: [:inputs, :out_node, :nodes, :size, :type],
    view_alias: [:src, :out_node, :size, :type],
    rms_norm: [:input, :gamma, :out_node, :size, :type],
    layer_norm: [:input, :gamma, :beta, :out_node, :size, :type],
    cross_entropy_soft: [:logits, :targets, :out_node, :size, :type],
    cross_entropy_idx: [:logits, :indices, :out_node, :size, :type],
    rope: [:input, :cos, :sin, :out_node, :size, :type],
    qkv_post: [
      :q_input,
      :k_input,
      :v_input,
      :q_out,
      :k_out,
      :v_out,
      :cos,
      :sin,
      :k_target,
      :v_target,
      :q_norm_gamma,
      :k_norm_gamma,
      :scatter_dyn_start_ids,
      :outputs,
      :type
    ],
    split_elem: [:src, :extra_inputs, :out_node, :nodes, :size, :type],
    softmax: [:input, :mask, :out_node, :size, :type],
    flash_attention: [:q, :k, :v, :out_node, :size, :type],
    reduce: [:input, :out_node, :op, :size, :type],
    arg_reduce: [:input, :out_node, :op, :size, :type],
    custom_reduce: [:input, :acc, :out_node, :size, :type],
    window_reduce: [:input, :out_node, :op, :size, :type],
    custom_window_reduce: [:input, :acc, :out_node, :size, :type],
    window_scatter: [:input, :source, :init_value, :out_node, :size, :type],
    sort: [:input, :out_node, :size, :type],
    cumulative_scan: [:input, :out_node, :size, :type],
    conv: [:input, :kernel, :out_node, :size, :type],
    triangular_solve: [:a, :b, :out_node, :size, :type],
    fft: [:input, :out_node, :size, :type],
    eigh: [:input, :outputs, :evals_node, :evecs_node, :evals_type, :evecs_type],
    svd: [:input, :outputs, :u_node, :s_node, :vt_node],
    cholesky: [:input, :out_node, :size, :type],
    lu: [:input, :outputs, :p_node, :l_node, :u_node, :p_type, :type],
    solve: [:a, :b, :out_node, :size, :type],
    determinant: [:input, :out_node, :size, :type],
    qr: [:input, :outputs, :q_node, :r_node, :type],
    top_k: [:input, :outputs, :val_node, :idx_node, :val_type, :idx_type],
    weighted_combine: [:x, :weights, :residual, :out_node, :size, :type],
    quant_quantize: [:input, :outputs, :packed_node, :scales_node],
    quant_dequantize: [:packed, :scales, :biases, :out_node, :size, :type],
    quant_matmul: [:x, :packed, :scales, :biases, :out_node, :size, :type],
    gather_quant_matmul: [
      :x,
      :packed,
      :scales,
      :biases,
      :rhs_indices,
      :lhs_indices,
      :out_node,
      :size,
      :type
    ],
    dot: [:lhs, :rhs, :out_node, :size, :type],
    dot_fused: [:dot, :epilogue, :out_node, :size, :type],
    transpose: [:input, :out_node, :axes, :size, :type],
    slice: [:input, :dyn_start_ids, :out_node, :size, :type],
    put_slice: [:target, :slice, :dyn_start_ids, :out_node, :size, :type],
    reverse: [:input, :out_node, :axes, :size, :type],
    pad: [:input, :pad_value, :out_node, :size, :type],
    gather: [:input, :indices, :out_node, :size, :type],
    indexed_scatter: [:target, :indices, :updates, :out_node, :size, :type],
    concatenate: [:inputs, :axis, :out_node, :size, :type],
    cond: [:inputs, :outputs, :clauses, :else_sub],
    while: [:inputs, :init_ids, :state_ids, :outputs, :cond_sub, :body_sub],
    custom_kernel: [:inputs, :outputs, :spec],
    io_call: [:inputs, :outputs, :callback_spec],
    runtime_call: [:inputs, :outputs, :callback]
  }

  @spec tags() :: [atom()]
  def tags, do: @tags

  @spec host_only_tags() :: [atom()]
  def host_only_tags, do: @host_only_tags

  @spec control_flow_tags() :: [atom()]
  def control_flow_tags, do: @control_flow_tags

  @spec reads(stage()) :: [id()]
  def reads({:fused_elem, st}), do: st.inputs
  def reads({:view_alias, st}), do: [st.src]
  def reads({:rms_norm, st}), do: [st.input | if(st.gamma, do: [st.gamma], else: [])]

  def reads({:layer_norm, st}) do
    [st.input] ++
      if(st.gamma, do: [st.gamma], else: []) ++
      if(st.beta, do: [st.beta], else: [])
  end

  def reads({:cross_entropy_soft, st}), do: [st.logits, st.targets]
  def reads({:cross_entropy_idx, st}), do: [st.logits, st.indices]

  def reads({:rope, st}) do
    [st.input, st.cos, st.sin] ++
      if(Map.get(st, :norm_gamma), do: [st.norm_gamma], else: []) ++
      if(Map.get(st, :scatter_target), do: [st.scatter_target], else: []) ++
      Map.get(st, :scatter_dyn_start_ids, [])
  end

  def reads({:qkv_post, st}) do
    [st.q_input, st.k_input, st.v_input, st.cos, st.sin, st.k_target, st.v_target] ++
      if(st.q_norm_gamma, do: [st.q_norm_gamma], else: []) ++
      if(st.k_norm_gamma, do: [st.k_norm_gamma], else: []) ++
      st.scatter_dyn_start_ids
  end

  def reads({:split_elem, st}), do: [st.src | st.extra_inputs]
  def reads({:softmax, st}), do: [st.input | if(st.mask, do: [st.mask], else: [])]

  def reads({:flash_attention, st}),
    do: if(Map.get(st, :mask), do: [st.q, st.k, st.v, st.mask], else: [st.q, st.k, st.v])

  def reads({:reduce, st}), do: [st.input]
  def reads({:arg_reduce, st}), do: [st.input]
  def reads({:custom_reduce, st}), do: [st.input, st.acc]
  def reads({:window_reduce, st}), do: [st.input]
  def reads({:custom_window_reduce, st}), do: [st.input, st.acc]
  def reads({:window_scatter, st}), do: [st.input, st.source, st.init_value]
  def reads({:sort, st}), do: [st.input]
  def reads({:cumulative_scan, st}), do: [st.input]
  def reads({:conv, st}), do: [st.input, st.kernel]
  def reads({:triangular_solve, st}), do: [st.a, st.b]
  def reads({:fft, st}), do: [st.input]
  def reads({:eigh, st}), do: [st.input]
  def reads({:svd, st}), do: [st.input]
  def reads({:cholesky, st}), do: [st.input]
  def reads({:lu, st}), do: [st.input]
  def reads({:solve, st}), do: [st.a, st.b]
  def reads({:determinant, st}), do: [st.input]
  def reads({:qr, st}), do: [st.input]
  def reads({:top_k, st}), do: [st.input]

  def reads({:weighted_combine, st}) do
    [st.x, st.weights] ++
      if(st.residual, do: [st.residual], else: []) ++
      if(Map.get(st, :res_gate), do: [st.res_gate], else: [])
  end

  def reads({:quant_quantize, st}), do: [st.input]

  def reads({:quant_dequantize, st}),
    do: if(st.biases, do: [st.packed, st.scales, st.biases], else: [st.packed, st.scales])

  def reads({:quant_matmul, st}) do
    [st.x, st.packed, st.scales] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(Map.get(st, :residual), do: [st.residual], else: [])
  end

  def reads({:gather_quant_matmul, st}) do
    [st.x, st.packed, st.scales, st.rhs_indices] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(st.lhs_indices, do: [st.lhs_indices], else: [])
  end

  def reads({:dot, st}), do: [st.lhs, st.rhs]

  def reads({:dot_fused, st}) do
    extra = Enum.reject(st.epilogue.inputs, &(&1 == st.dot.out_node))
    [st.dot.lhs, st.dot.rhs | extra]
  end

  def reads({:transpose, st}), do: [st.input]
  def reads({:slice, st}), do: [st.input | st.dyn_start_ids]
  def reads({:put_slice, st}), do: [st.target, st.slice | st.dyn_start_ids]
  def reads({:reverse, st}), do: [st.input]
  def reads({:pad, st}), do: [st.input, st.pad_value]
  def reads({:gather, st}), do: [st.input, st.indices]
  def reads({:indexed_scatter, st}), do: [st.target, st.indices, st.updates]
  def reads({:concatenate, st}), do: Enum.map(st.inputs, & &1.id)
  def reads({:cond, st}), do: st.inputs
  def reads({:while, st}), do: st.inputs

  def reads({:custom_kernel, st}),
    do: st.inputs ++ Map.get(st, :scalar_inputs, [])

  def reads({:io_call, st}), do: st.inputs
  def reads({:runtime_call, st}), do: st.inputs

  @spec deep_reads(stage()) :: [id()]
  def deep_reads({:cond, st}) do
    nested =
      Enum.flat_map(st.clauses, fn c ->
        subgraph_reads(c.pred_sub) ++ subgraph_reads(c.branch_sub)
      end) ++ subgraph_reads(st.else_sub)

    st.inputs ++ Map.get(st, :lazy_reads, []) ++ nested
  end

  def deep_reads({:while, st}) do
    st.inputs ++ st.init_ids ++ subgraph_reads(st.cond_sub) ++ subgraph_reads(st.body_sub)
  end

  def deep_reads(stage), do: reads(stage)

  defp subgraph_reads(sub) do
    sub.output_ids ++ Enum.flat_map(sub.stages, &deep_reads/1)
  end

  @spec writes(stage()) :: [id()]
  def writes({:fused_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  def writes({:view_alias, _st}), do: []
  def writes({:rms_norm, st}), do: [st.out_node]
  def writes({:layer_norm, st}), do: [st.out_node]
  def writes({:cross_entropy_soft, st}), do: [st.out_node]
  def writes({:cross_entropy_idx, st}), do: [st.out_node]
  def writes({:rope, st}), do: [st.out_node]
  def writes({:qkv_post, st}), do: st.outputs
  def writes({:split_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  def writes({:softmax, st}), do: [st.out_node]
  def writes({:flash_attention, st}), do: [st.out_node]
  def writes({:reduce, st}), do: [st.out_node]
  def writes({:arg_reduce, st}), do: [st.out_node]
  def writes({:custom_reduce, st}), do: [st.out_node]
  def writes({:window_reduce, st}), do: [st.out_node]
  def writes({:custom_window_reduce, st}), do: [st.out_node]
  def writes({:window_scatter, st}), do: [st.out_node]
  def writes({:sort, st}), do: [st.out_node]
  def writes({:cumulative_scan, st}), do: [st.out_node]
  def writes({:conv, st}), do: [st.out_node]
  def writes({:triangular_solve, st}), do: [st.out_node]
  def writes({:fft, st}), do: [st.out_node]
  def writes({:eigh, st}), do: st.outputs
  def writes({:svd, st}), do: st.outputs
  def writes({:cholesky, st}), do: [st.out_node]
  def writes({:lu, st}), do: st.outputs
  def writes({:solve, st}), do: [st.out_node]
  def writes({:determinant, st}), do: [st.out_node]
  def writes({:qr, st}), do: st.outputs
  def writes({:top_k, st}), do: st.outputs
  def writes({:weighted_combine, st}), do: [st.out_node]
  def writes({:quant_quantize, st}), do: st.outputs
  def writes({:quant_dequantize, st}), do: [st.out_node]
  def writes({:quant_matmul, st}), do: [st.out_node]
  def writes({:gather_quant_matmul, st}), do: [st.out_node]
  def writes({:dot, st}), do: [st.out_node]
  def writes({:dot_fused, st}), do: [st.out_node]
  def writes({:transpose, st}), do: [st.out_node]
  def writes({:slice, st}), do: [st.out_node]
  def writes({:put_slice, st}), do: [st.out_node]
  def writes({:reverse, st}), do: [st.out_node]
  def writes({:pad, st}), do: [st.out_node]
  def writes({:gather, st}), do: [st.out_node]
  def writes({:indexed_scatter, st}), do: [st.out_node]
  def writes({:concatenate, st}), do: [st.out_node]
  def writes({:cond, st}), do: st.outputs
  def writes({:while, st}), do: st.outputs
  def writes({:custom_kernel, st}), do: st.outputs
  def writes({:io_call, st}), do: st.outputs
  def writes({:runtime_call, st}), do: st.outputs

  @spec defs(stage()) :: [id()]
  def defs({:fused_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  def defs({:view_alias, st}), do: [st.out_node]
  def defs({:rms_norm, st}), do: [st.out_node]
  def defs({:layer_norm, st}), do: [st.out_node]
  def defs({:cross_entropy_soft, st}), do: [st.out_node]
  def defs({:cross_entropy_idx, st}), do: [st.out_node]
  def defs({:rope, st}), do: [st.out_node]
  def defs({:qkv_post, st}), do: st.outputs
  def defs({:split_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  def defs({:softmax, st}), do: [st.out_node]
  def defs({:flash_attention, st}), do: [st.out_node]
  def defs({:reduce, st}), do: [st.out_node]
  def defs({:arg_reduce, st}), do: [st.out_node]
  def defs({:custom_reduce, st}), do: [st.out_node]
  def defs({:window_reduce, st}), do: [st.out_node]
  def defs({:custom_window_reduce, st}), do: [st.out_node]
  def defs({:window_scatter, st}), do: [st.out_node]
  def defs({:sort, st}), do: [st.out_node]
  def defs({:cumulative_scan, st}), do: [st.out_node]
  def defs({:conv, st}), do: [st.out_node]
  def defs({:triangular_solve, st}), do: [st.out_node]
  def defs({:fft, st}), do: [st.out_node]
  def defs({:eigh, st}), do: st.outputs
  def defs({:svd, st}), do: st.outputs
  def defs({:cholesky, st}), do: [st.out_node]
  def defs({:lu, st}), do: st.outputs
  def defs({:solve, st}), do: [st.out_node]
  def defs({:determinant, st}), do: [st.out_node]
  def defs({:qr, st}), do: st.outputs
  def defs({:top_k, st}), do: st.outputs
  def defs({:weighted_combine, st}), do: [st.out_node]
  def defs({:quant_quantize, st}), do: st.outputs
  def defs({:quant_dequantize, st}), do: [st.out_node]
  def defs({:quant_matmul, st}), do: [st.out_node]
  def defs({:gather_quant_matmul, st}), do: [st.out_node]
  def defs({:dot, st}), do: [st.out_node]
  def defs({:dot_fused, st}), do: [st.out_node]
  def defs({:transpose, st}), do: [st.out_node]
  def defs({:slice, st}), do: [st.out_node]
  def defs({:put_slice, st}), do: [st.out_node]
  def defs({:reverse, st}), do: [st.out_node]
  def defs({:pad, st}), do: [st.out_node]
  def defs({:gather, st}), do: [st.out_node]
  def defs({:indexed_scatter, st}), do: [st.out_node]
  def defs({:concatenate, st}), do: [st.out_node]
  def defs({:cond, st}), do: st.outputs
  def defs({:while, st}), do: st.outputs
  def defs({:custom_kernel, st}), do: st.outputs
  def defs({:io_call, st}), do: st.outputs
  def defs({:runtime_call, st}), do: st.outputs

  @spec alias(stage()) :: nil | %{out: id(), src: id(), elem_offset: SymDim.t()}
  def alias(stage), do: stage_alias(stage)

  defp stage_alias({:view_alias, st}) do
    %{out: st.out_node, src: st.src, elem_offset: Map.get(st, :elem_offset, 0)}
  end

  defp stage_alias(_stage), do: nil

  @spec subgraphs(stage()) :: [%{role: atom(), sub: map()}]
  def subgraphs({:cond, st}) do
    Enum.flat_map(st.clauses, fn c ->
      [%{role: :pred, sub: c.pred_sub}, %{role: :branch, sub: c.branch_sub}]
    end) ++ [%{role: :else, sub: st.else_sub}]
  end

  def subgraphs({:while, st}) do
    [%{role: :cond, sub: st.cond_sub}, %{role: :body, sub: st.body_sub}]
  end

  def subgraphs(_stage), do: []

  @spec collect_alias_map([stage()], %{optional(id()) => id()}) :: %{optional(id()) => id()}
  def collect_alias_map(stages, acc \\ %{}) when is_list(stages) and is_map(acc) do
    Enum.reduce(stages, acc, fn stage, m ->
      case stage_alias(stage) do
        %{out: out_id, src: src_id} ->
          Map.put(m, out_id, src_id)

        nil ->
          Enum.reduce(subgraphs(stage), m, fn %{sub: sub}, inner ->
            collect_alias_map(sub.stages, inner)
          end)
      end
    end)
  end

  @spec check(stage(), map()) :: :ok | {:error, {atom(), term()}}
  def check({tag, st} = stage, nodes) when is_atom(tag) and is_map(st) and is_map(nodes) do
    if not MapSet.member?(@tag_set, tag) do
      {:error, {:unknown_stage, tag}}
    else
      with :ok <- check_required_keys(tag, st),
           :ok <- check_structure(tag, st),
           r_ids = reads(stage),
           d_ids = defs(stage),
           :ok <- check_node_ids(tag, :read, r_ids, nodes),
           :ok <- check_node_ids(tag, :def, d_ids, nodes) do
        check_semantics(tag, st, d_ids, nodes)
      end
    end
  end

  def check(stage, _nodes), do: {:error, {:invalid_stage, stage}}

  defp check_required_keys(tag, st) do
    req = Map.fetch!(@required_keys, tag)

    case Enum.find(req, &(not Map.has_key?(st, &1))) do
      nil -> :ok
      missing -> {:error, {:missing_key, {tag, missing}}}
    end
  end

  defp check_structure(:dot_fused, st) do
    cond do
      not (is_map(st.dot) and Map.has_key?(st.dot, :lhs) and Map.has_key?(st.dot, :rhs) and
               Map.has_key?(st.dot, :out_node)) ->
        {:error, {:invalid_dot_fused, :dot}}

      not (is_map(st.epilogue) and is_list(Map.get(st.epilogue, :inputs))) ->
        {:error, {:invalid_dot_fused, :epilogue}}

      true ->
        :ok
    end
  end

  defp check_structure(:concatenate, st) do
    if is_list(st.inputs) and st.inputs != [] and
         Enum.all?(st.inputs, &(is_map(&1) and Map.has_key?(&1, :id))) do
      :ok
    else
      {:error, {:invalid_concatenate_inputs, st.inputs}}
    end
  end

  defp check_structure(:cond, st) do
    cond do
      not is_list(st.inputs) ->
        {:error, {:invalid_cond, :inputs}}

      not (is_list(st.outputs) and st.outputs != []) ->
        {:error, {:invalid_cond, :outputs}}

      not is_list(st.clauses) ->
        {:error, {:invalid_cond, :clauses}}

      not valid_subgraph_map?(st.else_sub) ->
        {:error, {:invalid_cond, :else_sub}}

      not Enum.all?(st.clauses, fn c ->
        is_map(c) and valid_subgraph_map?(Map.get(c, :pred_sub)) and
            valid_subgraph_map?(Map.get(c, :branch_sub))
      end) ->
        {:error, {:invalid_cond, :clause_sub}}

      true ->
        :ok
    end
  end

  defp check_structure(:while, st) do
    cond do
      not is_list(st.inputs) ->
        {:error, {:invalid_while, :inputs}}

      not is_list(st.init_ids) ->
        {:error, {:invalid_while, :init_ids}}

      not is_list(st.state_ids) ->
        {:error, {:invalid_while, :state_ids}}

      not is_list(st.outputs) ->
        {:error, {:invalid_while, :outputs}}

      not valid_subgraph_map?(st.cond_sub) ->
        {:error, {:invalid_while, :cond_sub}}

      not valid_subgraph_map?(st.body_sub) ->
        {:error, {:invalid_while, :body_sub}}

      true ->
        :ok
    end
  end

  defp check_structure(tag, st) when tag in [:fused_elem, :split_elem] do
    out_nodes = Map.get(st, :out_nodes, [st.out_node])

    cond do
      not (is_list(out_nodes) and out_nodes != []) ->
        {:error, {:invalid_out_nodes, {tag, out_nodes}}}

      not (is_list(st.nodes) and st.nodes != []) ->
        {:error, {:invalid_elem_nodes, {tag, st.nodes}}}

      tag == :fused_elem and not is_list(st.inputs) ->
        {:error, {:invalid_inputs, {tag, st.inputs}}}

      tag == :split_elem and not is_list(st.extra_inputs) ->
        {:error, {:invalid_extra_inputs, {tag, st.extra_inputs}}}

      true ->
        :ok
    end
  end

  defp check_structure(tag, st)
       when tag in [
              :qkv_post,
              :eigh,
              :svd,
              :lu,
              :qr,
              :top_k,
              :quant_quantize,
              :custom_kernel,
              :io_call,
              :runtime_call
            ] do
    cond do
      not is_list(st.outputs) ->
        {:error, {:invalid_outputs, {tag, st.outputs}}}

      tag in [:custom_kernel, :io_call, :runtime_call] and not is_list(st.inputs) ->
        {:error, {:invalid_inputs, {tag, st.inputs}}}

      tag == :qkv_post and not is_list(st.scatter_dyn_start_ids) ->
        {:error, {:invalid_dyn_starts, {tag, st.scatter_dyn_start_ids}}}

      true ->
        :ok
    end
  end

  defp check_structure(:rope, st) do
    dyn_starts = Map.get(st, :scatter_dyn_start_ids, [])

    if is_list(dyn_starts),
      do: :ok,
      else: {:error, {:invalid_dyn_starts, {:rope, dyn_starts}}}
  end

  defp check_structure(tag, st) when tag in [:transpose, :reverse] do
    if is_list(st.axes) and Enum.all?(st.axes, &(is_integer(&1) and &1 >= 0)) and
         length(st.axes) == length(Enum.uniq(st.axes)) do
      :ok
    else
      {:error, {:invalid_axes, {tag, st.axes}}}
    end
  end

  defp check_structure(tag, st) when tag in [:slice, :put_slice] do
    if is_list(st.dyn_start_ids), do: :ok, else: {:error, {:invalid_dyn_starts, tag}}
  end

  defp check_structure(_tag, _st), do: :ok

  defp valid_subgraph_map?(sub) do
    is_map(sub) and is_list(Map.get(sub, :stages)) and is_list(Map.get(sub, :output_ids)) and
      is_list(Map.get(sub, :local_buffers))
  end

  defp check_node_ids(tag, role, ids, nodes) do
    Enum.reduce_while(ids, :ok, fn id, :ok ->
      cond do
        not (is_integer(id) and id >= 0) ->
          {:halt, {:error, {:invalid_node_id, {tag, role, id}}}}

        not Map.has_key?(nodes, id) ->
          {:halt, {:error, {:missing_node, {tag, role, id}}}}

        true ->
          {:cont, :ok}
      end
    end)
  end

  defp check_semantics(:view_alias, st, [out_id], nodes) do
    src = Map.fetch!(nodes, st.src)
    out = Map.fetch!(nodes, out_id)
    elem_off = Map.get(st, :elem_offset, 0)
    out_size = Types.shape_size(out.shape)
    src_size = Types.shape_size(src.shape)

    cond do
      not valid_offset?(elem_off) ->
        {:error, {:view_alias_invalid_offset, {out_id, elem_off}}}

      src.type != out.type ->
        {:error, {:view_alias_type_mismatch, {out_id, out.type, st.src, src.type}}}

      out.type != st.type ->
        {:error, {:stage_type_mismatch, {:view_alias, out_id, st.type, out.type}}}

      not size_compatible?(st.size, out_size) ->
        {:error, {:stage_size_mismatch, {:view_alias, out_id, st.size, out_size}}}

      is_integer(elem_off) and elem_off < 0 ->
        {:error, {:view_alias_negative_offset, {out_id, elem_off}}}

      is_integer(elem_off) and is_integer(out_size) and is_integer(src_size) and
          elem_off + out_size > src_size ->
        {:error, {:view_alias_out_of_bounds, {out_id, elem_off, out_size, src_size}}}

      true ->
        :ok
    end
  end

  defp check_semantics(tag, st, out_ids, nodes) when tag in [:fused_elem, :split_elem] do
    allowed_ext =
      if tag == :fused_elem do
        MapSet.new(st.inputs)
      else
        slice_keys =
          case Map.get(st, :slice_inputs) do
            m when is_map(m) -> Map.keys(m)
            _ -> []
          end

        MapSet.new(st.extra_inputs ++ slice_keys)
      end

    with :ok <- check_all_sizes(tag, out_ids, st.size, nodes),
         :ok <- check_elem_nodes(tag, st.nodes, allowed_ext, out_ids) do
      case out_ids do
        [single] ->
          out = Map.fetch!(nodes, single)

          if out.type == st.type,
            do: :ok,
            else: {:error, {:stage_type_mismatch, {tag, single, st.type, out.type}}}

        many ->
          types = Enum.map(many, &Map.fetch!(nodes, &1).type)

          if st.type in types,
            do: :ok,
            else: {:error, {:stage_type_mismatch, {tag, many, st.type, types}}}
      end
    end
  end

  defp check_semantics(:dot_fused, st, [out_id], nodes) do
    with :ok <- check_single_out_type_and_size(:dot_fused, st, out_id, nodes) do
      case st.epilogue do
        %{nodes: epi_nodes, inputs: epi_inputs}
        when is_list(epi_nodes) and epi_nodes != [] and is_list(epi_inputs) ->
          check_elem_nodes(:dot_fused, epi_nodes, MapSet.new(epi_inputs), [out_id])

        other ->
          {:error, {:invalid_dot_fused_epilogue, other}}
      end
    end
  end

  defp check_semantics(:reduce, st, [out_id], nodes) do
    with :ok <- check_single_out_type_and_size(:reduce, st, out_id, nodes),
         :ok <- check_reduce_prologue(st, nodes) do
      check_reduce_epilogue(st, nodes)
    end
  end

  defp check_semantics(:eigh, st, _out_ids, nodes) do
    expected = [st.evals_node, st.evecs_node]

    with :ok <- check_named_outputs(:eigh, st.outputs, expected),
         {:ok, evals} <- fetch_named_node(:eigh, :evals_node, st.evals_node, nodes),
         {:ok, evecs} <- fetch_named_node(:eigh, :evecs_node, st.evecs_node, nodes) do
      cond do
        evals.type != st.evals_type ->
          {:error, {:stage_type_mismatch, {:eigh, st.evals_node, st.evals_type, evals.type}}}

        evecs.type != st.evecs_type ->
          {:error, {:stage_type_mismatch, {:eigh, st.evecs_node, st.evecs_type, evecs.type}}}

        true ->
          :ok
      end
    end
  end

  defp check_semantics(:svd, st, _out_ids, nodes) do
    expected = [st.u_node, st.s_node, st.vt_node]

    with :ok <- check_named_outputs(:svd, st.outputs, expected),
         {:ok, _} <- fetch_named_node(:svd, :u_node, st.u_node, nodes),
         {:ok, _} <- fetch_named_node(:svd, :s_node, st.s_node, nodes),
         {:ok, _} <- fetch_named_node(:svd, :vt_node, st.vt_node, nodes) do
      :ok
    end
  end

  defp check_semantics(:top_k, st, _out_ids, nodes) do
    expected = [st.val_node, st.idx_node]

    with :ok <- check_named_outputs(:top_k, st.outputs, expected),
         {:ok, val_node} <- fetch_named_node(:top_k, :val_node, st.val_node, nodes),
         {:ok, idx_node} <- fetch_named_node(:top_k, :idx_node, st.idx_node, nodes) do
      cond do
        val_node.type != st.val_type ->
          {:error, {:stage_type_mismatch, {:top_k, st.val_node, st.val_type, val_node.type}}}

        idx_node.type != st.idx_type ->
          {:error, {:stage_type_mismatch, {:top_k, st.idx_node, st.idx_type, idx_node.type}}}

        true ->
          :ok
      end
    end
  end

  defp check_semantics(:lu, st, _out_ids, nodes) do
    expected = [st.p_node, st.l_node, st.u_node]

    with :ok <- check_named_outputs(:lu, st.outputs, expected),
         {:ok, p_node} <- fetch_named_node(:lu, :p_node, st.p_node, nodes),
         {:ok, l_node} <- fetch_named_node(:lu, :l_node, st.l_node, nodes),
         {:ok, u_node} <- fetch_named_node(:lu, :u_node, st.u_node, nodes) do
      cond do
        p_node.type != st.p_type ->
          {:error, {:stage_type_mismatch, {:lu, st.p_node, st.p_type, p_node.type}}}

        l_node.type != st.type ->
          {:error, {:stage_type_mismatch, {:lu, st.l_node, st.type, l_node.type}}}

        u_node.type != st.type ->
          {:error, {:stage_type_mismatch, {:lu, st.u_node, st.type, u_node.type}}}

        true ->
          :ok
      end
    end
  end

  defp check_semantics(:qr, st, _out_ids, nodes) do
    expected = [st.q_node, st.r_node]

    with :ok <- check_named_outputs(:qr, st.outputs, expected),
         {:ok, q_node} <- fetch_named_node(:qr, :q_node, st.q_node, nodes),
         {:ok, r_node} <- fetch_named_node(:qr, :r_node, st.r_node, nodes) do
      cond do
        q_node.type != st.type ->
          {:error, {:stage_type_mismatch, {:qr, st.q_node, st.type, q_node.type}}}

        r_node.type != st.type ->
          {:error, {:stage_type_mismatch, {:qr, st.r_node, st.type, r_node.type}}}

        true ->
          :ok
      end
    end
  end

  defp check_semantics(:quant_quantize, st, _out_ids, nodes) do
    mode = Map.get(st, :mode)
    biases_node = Map.get(st, :biases_node)

    with :ok <- check_quant_mode_biases(:quant_quantize, mode, biases_node) do
      expected =
        case biases_node do
          nil -> [st.packed_node, st.scales_node]
          b_id -> [st.packed_node, st.scales_node, b_id]
        end

      with :ok <- check_named_outputs(:quant_quantize, st.outputs, expected),
           {:ok, _} <- fetch_named_node(:quant_quantize, :packed_node, st.packed_node, nodes),
           {:ok, _} <- fetch_named_node(:quant_quantize, :scales_node, st.scales_node, nodes),
           :ok <- check_optional_named_node(:quant_quantize, :biases_node, biases_node, nodes) do
        :ok
      end
    end
  end

  defp check_semantics(tag, st, [out_id], nodes)
       when tag in [:quant_dequantize, :quant_matmul, :gather_quant_matmul] do
    with :ok <- check_quant_mode_biases(tag, Map.get(st, :mode), Map.get(st, :biases)) do
      check_single_out_type_and_size(tag, st, out_id, nodes)
    end
  end

  defp check_semantics(:qkv_post, st, _out_ids, nodes) do
    k_slice_out = Map.get(st, :k_slice_out)
    v_slice_out = Map.get(st, :v_slice_out)

    expected =
      [st.q_out, st.k_out, st.v_out] ++
        if(k_slice_out != nil, do: [k_slice_out], else: []) ++
        if(v_slice_out != nil, do: [v_slice_out], else: [])

    with :ok <- check_named_outputs(:qkv_post, st.outputs, expected),
         {:ok, _} <- fetch_named_node(:qkv_post, :q_out, st.q_out, nodes),
         {:ok, _} <- fetch_named_node(:qkv_post, :k_out, st.k_out, nodes),
         {:ok, _} <- fetch_named_node(:qkv_post, :v_out, st.v_out, nodes),
         :ok <- check_optional_named_node(:qkv_post, :k_slice_out, k_slice_out, nodes),
         :ok <- check_optional_named_node(:qkv_post, :v_slice_out, v_slice_out, nodes) do
      :ok
    end
  end

  defp check_semantics(:cond, st, _out_ids, nodes) do
    n_out = length(st.outputs)

    cond do
      length(st.else_sub.output_ids) != n_out ->
        {:error, {:cond_output_arity_mismatch, {:else, length(st.else_sub.output_ids), n_out}}}

      Enum.any?(st.clauses, &(length(&1.pred_sub.output_ids) != 1)) ->
        {:error, {:cond_pred_arity_mismatch, st.clauses}}

      Enum.any?(st.clauses, &(length(&1.branch_sub.output_ids) != n_out)) ->
        {:error, {:cond_output_arity_mismatch, {:branch, n_out}}}

      true ->
        with :ok <- check_cond_predicates(st.clauses, nodes),
             :ok <- check_cond_branch_outputs(:else, st.else_sub.output_ids, st.outputs, nodes) do
          Enum.reduce_while(st.clauses, :ok, fn c, :ok ->
            case check_cond_branch_outputs(:branch, c.branch_sub.output_ids, st.outputs, nodes) do
              :ok -> {:cont, :ok}
              err -> {:halt, err}
            end
          end)
        end
    end
  end

  defp check_semantics(:while, st, _out_ids, nodes) do
    n = length(st.init_ids)

    cond do
      length(st.state_ids) != n or length(st.outputs) != n or
          length(st.body_sub.output_ids) != n ->
        {:error,
         {:while_state_arity_mismatch,
          {n, length(st.state_ids), length(st.outputs), length(st.body_sub.output_ids)}}}

      length(st.state_ids) != MapSet.size(MapSet.new(st.state_ids)) ->
        {:error, {:while_duplicate_state_ids, st.state_ids}}

      length(st.cond_sub.output_ids) != 1 ->
        {:error, {:while_cond_arity_mismatch, length(st.cond_sub.output_ids)}}

      true ->
        with :ok <- check_scalar_predicate(:while, hd(st.cond_sub.output_ids), nodes) do
          check_while_state_types(st, nodes)
        end
    end
  end

  defp check_semantics(tag, _st, _out_ids, _nodes)
       when tag in [:custom_kernel, :io_call, :runtime_call] do
    :ok
  end

  defp check_semantics(tag, st, [out_id], nodes) do
    check_single_out_type_and_size(tag, st, out_id, nodes)
  end

  defp check_semantics(tag, _st, out_ids, _nodes) do
    {:error, {:unexpected_output_count, {tag, out_ids}}}
  end

  defp check_single_out_type_and_size(tag, st, out_id, nodes) do
    out = Map.fetch!(nodes, out_id)
    out_size = Types.shape_size(out.shape)

    cond do
      Map.has_key?(st, :type) and out.type != st.type ->
        {:error, {:stage_type_mismatch, {tag, out_id, st.type, out.type}}}

      Map.has_key?(st, :size) and not size_compatible?(st.size, out_size) ->
        {:error, {:stage_size_mismatch, {tag, out_id, st.size, out_size}}}

      true ->
        :ok
    end
  end

  defp check_all_sizes(tag, out_ids, expected_size, nodes) do
    Enum.reduce_while(out_ids, :ok, fn oid, :ok ->
      out_size = Types.shape_size(Map.fetch!(nodes, oid).shape)

      if size_compatible?(expected_size, out_size),
        do: {:cont, :ok},
        else: {:halt, {:error, {:stage_size_mismatch, {tag, oid, expected_size, out_size}}}}
    end)
  end

  defp check_reduce_prologue(st, nodes) do
    case Map.get(st, :prologue) do
      nil ->
        :ok

      pro when is_map(pro) ->
        req = [:in_node, :in_type, :out_node, :out_type, :nodes]

        with :ok <- check_submap_keys(:reduce_prologue, pro, req),
             true <- is_list(pro.nodes) and pro.nodes != [] do
          in_node = Map.get(nodes, pro.in_node)
          out_node = Map.get(nodes, pro.out_node)

          cond do
            pro.in_node != st.input ->
              {:error, {:reduce_prologue_input_mismatch, {pro.in_node, st.input}}}

            in_node == nil ->
              {:error, {:missing_node, {:reduce_prologue, :in_node, pro.in_node}}}

            out_node == nil ->
              {:error, {:missing_node, {:reduce_prologue, :out_node, pro.out_node}}}

            in_node.type != pro.in_type ->
              {:error, {:reduce_prologue_type_mismatch, {:in, in_node.type, pro.in_type}}}

            out_node.type != pro.out_type ->
              {:error, {:reduce_prologue_type_mismatch, {:out, out_node.type, pro.out_type}}}

            Map.has_key?(st, :input_type) and st.input_type != pro.in_type ->
              {:error, {:reduce_prologue_type_mismatch, {:stage_in, st.input_type, pro.in_type}}}

            true ->
              :ok
          end
        else
          false -> {:error, {:invalid_reduce_prologue, pro}}
          err -> err
        end

      other ->
        {:error, {:invalid_reduce_prologue, other}}
    end
  end

  defp check_reduce_epilogue(st, nodes) do
    case Map.get(st, :epilogue) do
      nil ->
        :ok

      epi when is_map(epi) ->
        req = [:in_node, :in_type, :out_node, :out_type, :nodes]

        with :ok <- check_submap_keys(:reduce_epilogue, epi, req),
             true <- is_list(epi.nodes) and epi.nodes != [] do
          in_node = Map.get(nodes, epi.in_node)
          out_node = Map.get(nodes, epi.out_node)
          red_type = Map.get(st, :reduce_type)

          cond do
            epi.out_node != st.out_node ->
              {:error, {:reduce_epilogue_output_mismatch, {epi.out_node, st.out_node}}}

            in_node == nil ->
              {:error, {:missing_node, {:reduce_epilogue, :in_node, epi.in_node}}}

            out_node == nil ->
              {:error, {:missing_node, {:reduce_epilogue, :out_node, epi.out_node}}}

            in_node.type != epi.in_type ->
              {:error, {:reduce_epilogue_type_mismatch, {:in, in_node.type, epi.in_type}}}

            out_node.type != epi.out_type ->
              {:error, {:reduce_epilogue_type_mismatch, {:out, out_node.type, epi.out_type}}}

            st.type != epi.out_type ->
              {:error, {:reduce_epilogue_type_mismatch, {:stage_out, st.type, epi.out_type}}}

            red_type != nil and red_type != epi.in_type ->
              {:error, {:reduce_epilogue_type_mismatch, {:reduce_type, red_type, epi.in_type}}}

            true ->
              :ok
          end
        else
          false -> {:error, {:invalid_reduce_epilogue, epi}}
          err -> err
        end

      other ->
        {:error, {:invalid_reduce_epilogue, other}}
    end
  end

  defp check_while_state_types(st, nodes) do
    triples =
      Enum.zip([st.init_ids, st.state_ids, st.body_sub.output_ids, st.outputs])

    Enum.reduce_while(triples, :ok, fn {init_id, state_id, body_out_id, out_id}, :ok ->
      case {Map.get(nodes, init_id), Map.get(nodes, state_id), Map.get(nodes, body_out_id),
            Map.get(nodes, out_id)} do
        {nil, _, _, _} ->
          {:halt, {:error, {:missing_node, {:while, :init, init_id}}}}

        {_, nil, _, _} ->
          {:halt, {:error, {:missing_node, {:while, :state, state_id}}}}

        {_, _, nil, _} ->
          {:halt, {:error, {:missing_node, {:while, :body_out, body_out_id}}}}

        {_, _, _, nil} ->
          {:halt, {:error, {:missing_node, {:while, :out, out_id}}}}

        {init_n, state_n, body_n, out_n} ->
          cond do
            init_n.type != state_n.type or body_n.type != state_n.type or
                out_n.type != state_n.type ->
              {:halt,
               {:error,
                {:while_state_type_mismatch, {init_n.type, state_n.type, body_n.type, out_n.type}}}}

            not shapes_compatible?(init_n.shape, state_n.shape) or
              not shapes_compatible?(body_n.shape, state_n.shape) or
                not shapes_compatible?(out_n.shape, state_n.shape) ->
              {:halt,
               {:error,
                {:while_state_shape_mismatch,
                 {init_n.shape, state_n.shape, body_n.shape, out_n.shape}}}}

            true ->
              {:cont, :ok}
          end
      end
    end)
  end

  defp check_submap_keys(label, map, keys) do
    case Enum.find(keys, &(not Map.has_key?(map, &1))) do
      nil -> :ok
      missing -> {:error, {:missing_key, {label, missing}}}
    end
  end

  defp check_elem_nodes(tag, [], _allowed_ext, _out_ids),
    do: {:error, {:empty_elem_nodes, tag}}

  defp check_elem_nodes(tag, expr_nodes, allowed_ext, out_ids) do
    res =
      Enum.reduce_while(expr_nodes, {:ok, MapSet.new()}, fn expr_node, {:ok, local_def} ->
        cond do
          not (is_map(expr_node) and is_integer(Map.get(expr_node, :id)) and
                   Map.get(expr_node, :id) >= 0) ->
            {:halt, {:error, {:invalid_elem_node, {tag, expr_node}}}}

          MapSet.member?(local_def, expr_node.id) ->
            {:halt, {:error, {:duplicate_elem_node, {tag, expr_node.id}}}}

          MapSet.member?(allowed_ext, expr_node.id) ->
            {:halt, {:error, {:elem_node_shadows_input, {tag, expr_node.id}}}}

          not is_list(Map.get(expr_node, :args, [])) ->
            {:halt, {:error, {:invalid_elem_node_args, {tag, expr_node.id}}}}

          true ->
            case Enum.reduce_while(Map.get(expr_node, :args, []), :ok, fn aid, :ok ->
                   if is_integer(aid) and
                        (MapSet.member?(local_def, aid) or MapSet.member?(allowed_ext, aid)) do
                     {:cont, :ok}
                   else
                     {:halt,
                      {:error, {:elem_undeclared_or_out_of_order_arg, {tag, expr_node.id, aid}}}}
                   end
                 end) do
              :ok ->
                {:cont, {:ok, MapSet.put(local_def, expr_node.id)}}

              err ->
                {:halt, err}
            end
        end
      end)

    case res do
      {:ok, local_def} ->
        case Enum.find(out_ids, &(not MapSet.member?(local_def, &1))) do
          nil -> :ok
          missing_out -> {:error, {:elem_missing_output_node, {tag, missing_out}}}
        end

      err ->
        err
    end
  end

  defp check_quant_mode_biases(_tag, nil, _biases), do: :ok

  defp check_quant_mode_biases(tag, :affine, nil),
    do: {:error, {:quant_missing_biases, {tag, :affine}}}

  defp check_quant_mode_biases(_tag, :affine, _biases), do: :ok
  defp check_quant_mode_biases(_tag, :symmetric, nil), do: :ok

  defp check_quant_mode_biases(tag, :symmetric, biases),
    do: {:error, {:quant_unexpected_biases, {tag, :symmetric, biases}}}

  defp check_quant_mode_biases(_tag, :mxfp4, nil), do: :ok

  defp check_quant_mode_biases(tag, :mxfp4, biases),
    do: {:error, {:quant_unexpected_biases, {tag, :mxfp4, biases}}}

  defp check_quant_mode_biases(tag, mode, _biases),
    do: {:error, {:invalid_quant_mode, {tag, mode}}}

  defp check_optional_named_node(_tag, _field, nil, _nodes), do: :ok

  defp check_optional_named_node(tag, field, id, nodes) do
    with {:ok, _} <- fetch_named_node(tag, field, id, nodes), do: :ok
  end

  defp check_named_outputs(tag, outputs, expected) do
    if outputs == expected,
      do: :ok,
      else: {:error, {:named_outputs_mismatch, {tag, outputs, expected}}}
  end

  defp fetch_named_node(tag, field, id, nodes) do
    case Map.fetch(nodes, id) do
      {:ok, node} -> {:ok, node}
      :error -> {:error, {:missing_node, {tag, field, id}}}
    end
  end

  defp check_cond_predicates(clauses, nodes) do
    Enum.reduce_while(clauses, :ok, fn c, :ok ->
      case check_scalar_predicate(:cond, hd(c.pred_sub.output_ids), nodes) do
        :ok -> {:cont, :ok}
        err -> {:halt, err}
      end
    end)
  end

  defp check_scalar_predicate(tag, pred_id, nodes) do
    case Map.fetch(nodes, pred_id) do
      :error ->
        {:error, {:missing_node, {tag, :predicate, pred_id}}}

      {:ok, pred_node} ->
        if pred_node.shape == {} or size_compatible?(Types.shape_size(pred_node.shape), 1) do
          :ok
        else
          {:error, {:non_scalar_predicate, {tag, pred_id, pred_node.shape}}}
        end
    end
  end

  defp check_cond_branch_outputs(role, sub_out_ids, decl_out_ids, nodes) do
    Enum.zip(sub_out_ids, decl_out_ids)
    |> Enum.reduce_while(:ok, fn {sub_id, decl_id}, :ok ->
      case {Map.get(nodes, sub_id), Map.get(nodes, decl_id)} do
        {nil, _} ->
          {:halt, {:error, {:missing_node, {:cond, role, sub_id}}}}

        {_, nil} ->
          {:halt, {:error, {:missing_node, {:cond, :out, decl_id}}}}

        {sub_n, decl_n} ->
          cond do
            sub_n.type != decl_n.type ->
              {:halt,
               {:error, {:cond_output_type_mismatch, {role, sub_id, sub_n.type, decl_n.type}}}}

            not shapes_compatible?(sub_n.shape, decl_n.shape) ->
              {:halt,
               {:error, {:cond_output_shape_mismatch, {role, sub_id, sub_n.shape, decl_n.shape}}}}

            true ->
              {:cont, :ok}
          end
      end
    end)
  end

  defp valid_offset?(n) when is_integer(n), do: true
  defp valid_offset?(%SymDim{}), do: true
  defp valid_offset?(%SymDim.Div{}), do: true
  defp valid_offset?(%SymDim.Max1{}), do: true
  defp valid_offset?(%SymDim.Align{}), do: true
  defp valid_offset?(%SymDim.Sum{}), do: true
  defp valid_offset?(%SymDim.Prod{}), do: true
  defp valid_offset?(_), do: false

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

  defp shapes_compatible?(s1, s2) when s1 == s2, do: true

  defp shapes_compatible?(s1, s2) when is_tuple(s1) and is_tuple(s2) do
    tuple_size(s1) == tuple_size(s2) and
      Enum.zip(Tuple.to_list(s1), Tuple.to_list(s2))
      |> Enum.all?(fn {d1, d2} -> size_compatible?(d1, d2) end)
  end

  defp shapes_compatible?(_s1, _s2), do: false
end
