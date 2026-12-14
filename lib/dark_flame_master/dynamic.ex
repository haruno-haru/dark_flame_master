defmodule DarkFlameMaster.Dynamic do
  @moduledoc """
  Semi-dynamic symbolic dimension compiler and runtime executor for `DarkFlameMaster`.

  Traces an `Nx.defn` function at a minimal set of pairwise-distinct, mixed-parity probe points
  (`P_base`, `k` single-axis perturbations `P_var_0..k-1`, and verification point `P_check`),
  propagates canonical `SymDim` polynomials forward across all deterministic DAG ops, resolves
  the 5 provenance-erasing ops (`:iota`/`:eye`, standalone `:broadcast`, multi-dynamic
  `:reshape`, `:slice`, and varying `:constant`s) plus opt-in `CustomKernel` `:dynamic_args` /
  `:grid_dim`, extracts runtime domain guards, compiles a single Mojo 1.2 shared library, and
  returns a zero-retracing direct-NIF closure.
  """

  alias DarkFlameMaster.{
    Backend,
    Codegen,
    Coordinator,
    CustomKernel,
    DynamicTemplate,
    GPU,
    Graph,
    Kernel,
    SymDim,
    Types
  }

  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Defn.Composite

  @unary_ops Graph.unary_ops()
  @binary_ops Graph.binary_ops()
  @reduce_ops Graph.reduce_ops()

  @doc """
  Returns true if `args` contains at least one `%DarkFlameMaster.DynamicTemplate{}`.
  """
  @spec has_dynamic_templates?(term()) :: boolean()
  def has_dynamic_templates?(args) when is_list(args) do
    Enum.any?(args, &contains_dyn?/1)
  end

  defp contains_dyn?(%DynamicTemplate{}), do: true
  defp contains_dyn?(%Nx.Tensor{}), do: false

  defp contains_dyn?(x) when is_number(x) or is_atom(x) or is_binary(x) or is_function(x),
    do: false

  defp contains_dyn?(list) when is_list(list), do: Enum.any?(list, &contains_dyn?/1)

  defp contains_dyn?(tuple) when is_tuple(tuple) do
    if tuple_size(tuple) > 0 and is_function(elem(tuple, 0)) do
      false
    else
      tuple |> Tuple.to_list() |> Enum.any?(&contains_dyn?/1)
    end
  end

  defp contains_dyn?(container) do
    case Nx.Container.impl_for(container) do
      nil ->
        false

      _impl ->
        Nx.Container.reduce(container, false, fn elem, acc ->
          acc or contains_dyn?(elem)
        end)
    end
  end

  @doc """
  Traces and symbolically unifies `fun` against `template_args`, returning `{graph, schema}`.
  """
  @spec build_graph(function(), list(), keyword()) :: {Graph.t(), map()}
  def build_graph(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    {:arity, arity} = Function.info(fun, :arity)

    if length(template_args) != arity do
      raise ArgumentError,
            "expected #{arity} template argument(s) matching function arity, got #{length(template_args)}"
    end

    schema = analyze_template_args(template_args)

    if schema.sym_names == [] do
      concrete_args = instantiate_template_args(template_args, %{})
      expr = Nx.Defn.debug_expr_apply(fun, concrete_args)
      graph = Graph.from_expr(expr, opts)
      {graph, schema}
    else
      {points, dags} = trace_probe_dags(fun, template_args, schema, opts)
      unified_dag = unify_dags(dags, points, schema)
      graph = Graph.optimize_and_fuse(unified_dag, opts)
      {graph, schema}
    end
  end

  @doc """
  Compiles `fun` once for the static/dynamic shapes specified in `template_args` and returns a
  closure with the same arity as `fun` that validates shapes, checks domain guards, and executes
  the compiled Mojo 1.2 kernel directly without re-tracing `Nx.Defn`.
  """
  @spec compile(function(), list(), keyword()) :: function()
  def compile(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    target = Keyword.get(opts, :target, :cpu)
    opts = Keyword.put(opts, :target, target)
    {graph, schema} = build_graph(fun, template_args, opts)
    source = Codegen.generate(graph, opts)

    executor =
      case target do
        :cpu ->
          build_cpu_executor(graph, schema, source, opts)

        :gpu ->
          build_gpu_executor(graph, schema, source, opts)

        other ->
          raise ArgumentError, "unsupported target #{inspect(other)}, expected :cpu or :gpu"
      end

    {:arity, arity} = Function.info(fun, :arity)
    wrap_arity(arity, executor)
  end

  @doc """
  Returns a cached, zero-macro JIT wrapper around `fun` backed by `DarkFlameMaster.compile/3`.

  Caches compiled closures in ETS keyed strictly by static argument shapes/types (never storing
  weight tensor buffers), erasing any axes declared in `:dynamic` into symbolic dimensions so
  varying dynamic sizes reuse the exact same compiled Mojo kernel with zero recompilation.

  Each entry in `:dynamic` may be:
    * `{arg_idx, axis, sym_name}` - marks `axis` (0-based or negative) of argument `arg_idx` as `{:dyn, sym_name}`
    * `{arg_idx, path, axis, sym_name}` - marks `axis` of a tensor nested under `path` (list of map keys / tuple indices) inside argument `arg_idx`
  """
  @spec jit(function(), keyword()) :: function()
  def jit(fun, opts \\ []) when is_function(fun) and is_list(opts) do
    {:arity, arity} = Function.info(fun, :arity)
    dyn_specs = Keyword.get(opts, :dynamic, [])
    dyn_map = parse_dynamic_specs!(dyn_specs, arity)
    compile_opts = Keyword.delete(opts, :dynamic)
    cache_opts = normalize_jit_cache_opts(compile_opts)
    force? = Keyword.get(compile_opts, :force, false)

    executor = fn runtime_args ->
      compiled =
        fetch_or_compile_jit(fun, runtime_args, dyn_map, compile_opts, cache_opts, force?)

      apply(compiled, runtime_args)
    end

    wrap_arity(arity, executor)
  end

  @doc """
  Compiles (or retrieves from the static-shape ETS cache) `fun` for `args` and invokes it
  immediately. See `jit/2` for `:dynamic` and compiler options.
  """
  @spec jit_apply(function(), list(), keyword()) :: Nx.Container.t()
  def jit_apply(fun, args, opts \\ [])
      when is_function(fun) and is_list(args) and is_list(opts) do
    apply(jit(fun, opts), args)
  end

  ## Zero-Macro JIT Caching Helpers

  defp parse_dynamic_specs!(specs, arity) when is_list(specs) do
    Enum.reduce(specs, %{}, fn spec, acc ->
      {arg_idx, path, axis, sym_name} =
        case spec do
          {a, ax, name} when is_integer(a) and is_integer(ax) and is_atom(name) ->
            {a, [], ax, name}

          {a, p, ax, name}
          when is_integer(a) and is_list(p) and is_integer(ax) and is_atom(name) ->
            {a, p, ax, name}

          other ->
            raise ArgumentError,
                  "invalid :dynamic entry #{inspect(other)}; expected {arg_idx, axis, sym_name} or {arg_idx, path, axis, sym_name}"
        end

      if arg_idx < 0 or arg_idx >= arity do
        raise ArgumentError,
              "invalid :dynamic arg_idx #{arg_idx} for function of arity #{arity}"
      end

      Map.update(acc, {arg_idx, path}, [{axis, sym_name}], &[{axis, sym_name} | &1])
    end)
    |> Map.new(fn {k, list} -> {k, Enum.reverse(list)} end)
  end

  defp parse_dynamic_specs!(other, _arity) do
    raise ArgumentError, "expected :dynamic to be a list, got: #{inspect(other)}"
  end

  defp normalize_jit_cache_opts(opts) do
    {
      Keyword.get(opts, :target, :cpu),
      Keyword.get(opts, :device_id, 0),
      Keyword.get(opts, :sync, true),
      Keyword.get(opts, :output_backend, :auto),
      Keyword.get(opts, :threads, 0),
      Keyword.get(opts, :fuse_matmul_epilogue, Keyword.get(opts, :target, :cpu) == :gpu),
      Keyword.get(opts, :allow_tf32, true)
    }
  end

  defp fetch_or_compile_jit(fun, runtime_args, dyn_map, compile_opts, cache_opts, force?) do
    shape_key = build_jit_shape_key(runtime_args, dyn_map)
    cache_key = {:dfm_jit, fun, shape_key, cache_opts}

    if force? do
      Coordinator.single_flight(cache_key, fn ->
        template_args = build_jit_template_args(runtime_args, dyn_map)
        compiled = compile(fun, template_args, compile_opts)
        Coordinator.cache_put(cache_key, compiled)
        compiled
      end)
    else
      Coordinator.cache_fetch_or_store(cache_key, fn ->
        template_args = build_jit_template_args(runtime_args, dyn_map)
        {:store, compile(fun, template_args, compile_opts)}
      end)
    end
  end

  defp build_jit_shape_key(runtime_args, dyn_map) do
    {keys_rev, matched} =
      runtime_args
      |> Enum.with_index()
      |> Enum.reduce({[], MapSet.new()}, fn {arg, idx}, {acc, seen} ->
        if non_container_arg?(arg) do
          {[{:static_arg, arg} | acc], seen}
        else
          {node_key, seen} = extract_key_node(arg, idx, [], dyn_map, seen)
          {[node_key | acc], seen}
        end
      end)

    if map_size(dyn_map) != MapSet.size(matched) do
      unmatched =
        dyn_map
        |> Map.keys()
        |> Enum.reject(&MapSet.member?(matched, &1))

      raise ArgumentError,
            "unmatched :dynamic target(s) #{inspect(unmatched)} for given runtime arguments"
    end

    Enum.reverse(keys_rev)
  end

  defp extract_key_node(%Nx.Tensor{} = t, arg_idx, path, dyn_map, seen) do
    devect = Nx.devectorize(t)
    loc = {arg_idx, path}

    case Map.get(dyn_map, loc) do
      nil ->
        {{:t, devect.shape, devect.type}, seen}

      axis_specs ->
        {{:d, apply_dyn_axes!(devect.shape, axis_specs, arg_idx, path), devect.type},
         MapSet.put(seen, loc)}
    end
  end

  defp extract_key_node(num, arg_idx, path, dyn_map, seen)
       when is_number(num) or is_struct(num, Complex) do
    if Map.has_key?(dyn_map, {arg_idx, path}) do
      raise ArgumentError, "cannot mark scalar argument #{arg_idx} at #{inspect(path)} as dynamic"
    end

    t = Nx.to_tensor(num)
    {{:t, t.shape, t.type}, seen}
  end

  defp extract_key_node(tuple, arg_idx, path, dyn_map, seen) when is_tuple(tuple) do
    {list_rev, seen} =
      tuple
      |> Tuple.to_list()
      |> Enum.with_index()
      |> Enum.reduce({[], seen}, fn {el, i}, {acc, s} ->
        {k, s} = extract_key_node(el, arg_idx, path ++ [i], dyn_map, s)
        {[k | acc], s}
      end)

    {list_rev |> Enum.reverse() |> List.to_tuple(), seen}
  end

  defp extract_key_node(map, arg_idx, path, dyn_map, seen)
       when is_map(map) and not is_struct(map) do
    {list_rev, seen} =
      map
      |> Map.keys()
      |> Enum.sort()
      |> Enum.reduce({[], seen}, fn k, {acc, s} ->
        {nk, s} = extract_key_node(Map.fetch!(map, k), arg_idx, path ++ [k], dyn_map, s)
        {[{k, nk} | acc], s}
      end)

    {Enum.reverse(list_rev), seen}
  end

  defp extract_key_node(%DarkFlameMaster.QuantizedWeight{} = qw, arg_idx, path, dyn_map, seen) do
    {_, {_, leaves_rev, seen}} =
      Nx.Container.traverse(qw, {0, [], seen}, fn el, {i, acc, s} ->
        {k, s} = extract_key_node(el, arg_idx, path ++ [i], dyn_map, s)
        {el, {i + 1, [k | acc], s}}
      end)

    meta = {qw.bits, qw.group_size, qw.mode, qw.shape, qw.type}
    {{:struct, DarkFlameMaster.QuantizedWeight, meta, Enum.reverse(leaves_rev)}, seen}
  end

  defp extract_key_node(%mod{} = struct, arg_idx, path, dyn_map, seen) do
    {_, {_, leaves_rev, seen}} =
      Nx.Container.traverse(struct, {0, [], seen}, fn el, {i, acc, s} ->
        {k, s} = extract_key_node(el, arg_idx, path ++ [i], dyn_map, s)
        {el, {i + 1, [k | acc], s}}
      end)

    {{:struct, mod, Enum.reverse(leaves_rev)}, seen}
  end

  defp build_jit_template_args(runtime_args, dyn_map) do
    runtime_args
    |> Enum.with_index()
    |> Enum.map(fn {arg, idx} ->
      if non_container_arg?(arg) do
        arg
      else
        build_template_node(arg, idx, [], dyn_map)
      end
    end)
  end

  defp build_template_node(%Nx.Tensor{} = t, arg_idx, path, dyn_map) do
    devect = Nx.devectorize(t)

    case Map.get(dyn_map, {arg_idx, path}) do
      nil ->
        Nx.to_template(devect)

      axis_specs ->
        sym_shape = apply_dyn_axes!(devect.shape, axis_specs, arg_idx, path)
        opts = if Enum.any?(devect.names, &(&1 != nil)), do: [names: devect.names], else: []
        DynamicTemplate.new(sym_shape, devect.type, opts)
    end
  end

  defp build_template_node(num, _arg_idx, _path, _dyn_map)
       when is_number(num) or is_struct(num, Complex) do
    num |> Nx.to_tensor() |> Nx.to_template()
  end

  defp build_template_node(tuple, arg_idx, path, dyn_map) when is_tuple(tuple) do
    tuple
    |> Tuple.to_list()
    |> Enum.with_index()
    |> Enum.map(fn {el, i} -> build_template_node(el, arg_idx, path ++ [i], dyn_map) end)
    |> List.to_tuple()
  end

  defp build_template_node(map, arg_idx, path, dyn_map) when is_map(map) and not is_struct(map) do
    Map.new(map, fn {k, v} -> {k, build_template_node(v, arg_idx, path ++ [k], dyn_map)} end)
  end

  defp build_template_node(%_mod{} = struct, arg_idx, path, dyn_map) do
    {res, _} =
      Nx.Container.traverse(struct, 0, fn el, i ->
        {build_template_node(el, arg_idx, path ++ [i], dyn_map), i + 1}
      end)

    res
  end

  defp apply_dyn_axes!(shape, axis_specs, arg_idx, path) do
    rank = tuple_size(shape)

    Enum.reduce(axis_specs, shape, fn {raw_ax, sym_name}, acc ->
      ax = if raw_ax < 0, do: rank + raw_ax, else: raw_ax

      if ax < 0 or ax >= rank do
        raise ArgumentError,
              "invalid :dynamic axis #{raw_ax} for rank-#{rank} tensor at arg #{arg_idx} path #{inspect(path)}"
      end

      put_elem(acc, ax, {:dyn, sym_name})
    end)
  end

  ## Schema Analysis & Runtime Argument Extraction

  defp analyze_template_args(template_args) do
    init = %{
      sym_names_rev: [],
      sym_index: %{},
      static_dims: MapSet.new(),
      param_specs_rev: [],
      next_param_idx: 0
    }

    state =
      Enum.reduce(template_args, init, fn arg, acc ->
        if non_container_arg?(arg) do
          acc
        else
          traverse_template_leaf(arg, acc, fn leaf, st ->
            record_leaf_spec(leaf, st)
          end)
        end
      end)

    sym_names = Enum.reverse(state.sym_names_rev)
    param_specs = Enum.reverse(state.param_specs_rev)

    param_sym_shapes =
      Map.new(param_specs, fn spec ->
        sym_shape =
          spec.axes
          |> Enum.map(fn
            {:dyn, name} -> SymDim.sym(Map.fetch!(state.sym_index, name))
            d when is_integer(d) -> d
          end)
          |> List.to_tuple()

        {spec.param_idx, sym_shape}
      end)

    %{
      template_args: template_args,
      sym_names: sym_names,
      sym_index: state.sym_index,
      static_dims: state.static_dims,
      param_specs: param_specs,
      param_sym_shapes: param_sym_shapes
    }
  end

  defp non_container_arg?(arg) do
    is_list(arg) or is_function(arg) or
      (is_tuple(arg) and tuple_size(arg) > 0 and is_function(elem(arg, 0)))
  end

  defp traverse_template_leaf(%DynamicTemplate{} = dt, acc, fun), do: fun.(dt, acc)
  defp traverse_template_leaf(%Nx.Tensor{} = t, acc, fun), do: fun.(t, acc)
  defp traverse_template_leaf(num, acc, fun) when is_number(num), do: fun.(num, acc)

  defp traverse_template_leaf(%Complex{} = c, acc, fun), do: fun.(c, acc)

  defp traverse_template_leaf(container, acc, fun) do
    Nx.Container.reduce(container, acc, fn elem, a ->
      traverse_template_leaf(elem, a, fun)
    end)
  end

  defp record_leaf_spec(%DynamicTemplate{shape: shape, type: type}, st) do
    axes = Tuple.to_list(shape)

    {sym_names_rev, sym_index, static_dims} =
      Enum.reduce(axes, {st.sym_names_rev, st.sym_index, st.static_dims}, fn
        {:dyn, name}, {names, idx_map, sdims} ->
          if Map.has_key?(idx_map, name) do
            {names, idx_map, sdims}
          else
            idx = map_size(idx_map)
            {[name | names], Map.put(idx_map, name, idx), sdims}
          end

        d, {names, idx_map, sdims} when is_integer(d) ->
          {names, idx_map, MapSet.put(sdims, d)}
      end)

    spec = %{
      param_idx: st.next_param_idx,
      axes: axes,
      type: type
    }

    %{
      st
      | sym_names_rev: sym_names_rev,
        sym_index: sym_index,
        static_dims: static_dims,
        param_specs_rev: [spec | st.param_specs_rev],
        next_param_idx: st.next_param_idx + 1
    }
  end

  defp record_leaf_spec(%Nx.Tensor{} = t, st) do
    devect = Nx.devectorize(t)
    axes = Tuple.to_list(devect.shape)
    static_dims = Enum.reduce(axes, st.static_dims, &MapSet.put(&2, &1))

    spec = %{
      param_idx: st.next_param_idx,
      axes: axes,
      type: devect.type
    }

    %{
      st
      | static_dims: static_dims,
        param_specs_rev: [spec | st.param_specs_rev],
        next_param_idx: st.next_param_idx + 1
    }
  end

  defp record_leaf_spec(num, st) when is_number(num) or is_struct(num, Complex) do
    t = Nx.to_tensor(num)
    record_leaf_spec(t, st)
  end

  defp instantiate_template_args(template_args, bindings) do
    Enum.map(template_args, fn arg ->
      if non_container_arg?(arg) do
        arg
      else
        instantiate_container(arg, bindings)
      end
    end)
  end

  defp instantiate_container(%DynamicTemplate{} = dt, bindings) do
    DynamicTemplate.instantiate(dt, bindings)
  end

  defp instantiate_container(%Nx.Tensor{} = t, _bindings) do
    t |> Nx.devectorize() |> Nx.to_template()
  end

  defp instantiate_container(num, _bindings) when is_number(num) or is_struct(num, Complex) do
    num |> Nx.to_tensor() |> Nx.to_template()
  end

  defp instantiate_container(container, bindings) do
    {inst, :ok} =
      Nx.Container.traverse(container, :ok, fn elem, :ok ->
        {instantiate_container(elem, bindings), :ok}
      end)

    inst
  end

  ## Probe Point Generation & Tracing

  defp trace_probe_dags(fun, template_args, schema, opts) do
    sym_names = schema.sym_names
    k = length(sym_names)
    forbidden = schema.static_dims

    {p_base, p_vars, used} = build_base_and_var_points(k, forbidden)

    base_and_var_points = [p_base | p_vars]

    base_and_var_dags =
      Enum.map(base_and_var_points, fn pt ->
        trace_one_point(fun, template_args, sym_names, pt, opts)
      end)

    # Prefer a widely separated large verification point (257+) to catch threshold branches,
    # falling back to medium points (43+) ONLY if a small static lookup table rejects 257+.
    {p_check, dag_check} =
      trace_check_point(fun, template_args, sym_names, k, forbidden, used, opts)

    {base_and_var_points ++ [p_check], base_and_var_dags ++ [dag_check]}
  end

  defp build_base_and_var_points(k, forbidden) do
    # Pick pairwise-distinct, mixed-parity base values >= 18 avoiding all static dims
    {base_vals_rev, used} =
      Enum.reduce(0..(k - 1)//1, {[], forbidden}, fn i, {vals, used_set} ->
        parity = rem(i, 2)
        v = next_candidate(18 + i * 7, parity, used_set)
        {[v | vals], MapSet.put(used_set, v)}
      end)

    base_list = Enum.reverse(base_vals_rev)
    p_base = List.to_tuple(base_list)

    # For each axis i, perturb ONLY axis i to an opposite-parity distinct value
    {var_points_rev, used} =
      Enum.reduce(0..(k - 1)//1, {[], used}, fn i, {pts, used_set} ->
        base_i = Enum.at(base_list, i)
        opp_parity = 1 - rem(base_i, 2)
        v = next_candidate(base_i + 9, opp_parity, used_set)
        pt = List.to_tuple(List.replace_at(base_list, i, v))
        {[pt | pts], MapSet.put(used_set, v)}
      end)

    {p_base, Enum.reverse(var_points_rev), used}
  end

  defp trace_check_point(fun, template_args, sym_names, k, _forbidden, used, opts) do
    p_large = build_distinct_point(k, 257, 11, used)

    try do
      dag = trace_one_point(fun, template_args, sym_names, p_large, opts)
      {p_large, dag}
    rescue
      ArgumentError ->
        p_med = build_distinct_point(k, 43, 9, used)
        dag = trace_one_point(fun, template_args, sym_names, p_med, opts)
        {p_med, dag}
    end
  end

  defp build_distinct_point(k, start, step, used) do
    {vals_rev, _} =
      Enum.reduce(0..(k - 1)//1, {[], used}, fn i, {acc, used_set} ->
        parity = rem(i + 1, 2)
        v = next_candidate(start + i * step, parity, used_set)
        {[v | acc], MapSet.put(used_set, v)}
      end)

    vals_rev |> Enum.reverse() |> List.to_tuple()
  end

  defp next_candidate(n, parity, used) do
    cand = if rem(n, 2) == parity, do: n, else: n + 1

    if MapSet.member?(used, cand) do
      next_candidate(cand + 2, parity, used)
    else
      cand
    end
  end

  defp trace_one_point(fun, template_args, sym_names, pt, opts) do
    bindings =
      sym_names
      |> Enum.with_index()
      |> Map.new(fn {name, idx} -> {name, elem(pt, idx)} end)

    args = instantiate_template_args(template_args, bindings)
    expr = Nx.Defn.debug_expr_apply(fun, args)
    Graph.lower_dag(expr, opts)
  end

  ## Hybrid Forward Symbolic Propagation + Targeted Provenance Disambiguation

  defp unify_dags([dag_base | rest_dags] = dags, points, schema) do
    verify_structural_equivalence!(dag_base, rest_dags)

    {sym_nodes, guards_rev} =
      unify_order_list(dag_base.order, dags, points, %{}, [], schema)

    inputs =
      Enum.map(dag_base.inputs, fn inp ->
        node = Map.fetch!(sym_nodes, inp.node_id)

        %{
          inp
          | shape: node.shape,
            size: Types.shape_size(node.shape),
            bytes: Types.byte_size(node.shape, node.type)
        }
      end)

    outputs =
      Enum.map(dag_base.outputs, fn out ->
        node = Map.fetch!(sym_nodes, out.node_id)

        %{
          out
          | shape: node.shape,
            size: Types.shape_size(node.shape),
            bytes: Types.byte_size(node.shape, node.type)
        }
      end)

    %{
      dag_base
      | nodes: sym_nodes,
        inputs: inputs,
        outputs: outputs,
        dynamic_dims: schema.sym_names,
        domain_guards: guards_rev |> Enum.reverse() |> Enum.uniq()
    }
  end

  defp unify_order_list(order, dags, points, nodes_acc, guards_acc, schema) do
    Enum.reduce(order, {nodes_acc, guards_acc}, fn nid, {n_acc, g_acc} ->
      probe_nodes = Enum.map(dags, &Map.fetch!(&1.nodes, nid))
      base = hd(probe_nodes)

      case base.op do
        :cond ->
          {n_acc, g_acc} =
            if base.output_index == 0 do
              subs =
                Enum.flat_map(base.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++
                  [base.else_sub]

              Enum.reduce(subs, {n_acc, g_acc}, fn sub, {na, ga} ->
                unify_order_list(sub.order, dags, points, na, ga, schema)
              end)
            else
              {n_acc, g_acc}
            end

          out_shape =
            Map.fetch!(n_acc, Enum.at(base.else_sub.output_ids, base.output_index)).shape

          sym_node = %{base | shape: out_shape}
          verify_node_shape!(sym_node, probe_nodes, points)
          {Map.put(n_acc, nid, sym_node), g_acc}

        :while ->
          {n_acc, g_acc} =
            if base.output_index == 0 do
              n_acc =
                Enum.zip(base.state_ids, base.init_ids)
                |> Enum.reduce(n_acc, fn {sid, init_id}, na ->
                  s_probe = Enum.map(dags, &Map.fetch!(&1.nodes, sid))
                  s_base = hd(s_probe)
                  init_shape = Map.fetch!(na, init_id).shape
                  sym_s = %{s_base | shape: init_shape}
                  verify_node_shape!(sym_s, s_probe, points)
                  Map.put(na, sid, sym_s)
                end)

              Enum.reduce([base.cond_sub, base.body_sub], {n_acc, g_acc}, fn sub, {na, ga} ->
                unify_order_list(sub.order, dags, points, na, ga, schema)
              end)
            else
              {n_acc, g_acc}
            end

          out_shape = Map.fetch!(n_acc, Enum.at(base.init_ids, base.output_index)).shape
          sym_node = %{base | shape: out_shape}
          verify_node_shape!(sym_node, probe_nodes, points)
          {Map.put(n_acc, nid, sym_node), g_acc}

        _ ->
          {sym_node, new_guards} = unify_node(probe_nodes, points, n_acc, schema)
          verify_node_shape!(sym_node, probe_nodes, points)
          {Map.put(n_acc, nid, sym_node), Enum.reverse(new_guards, g_acc)}
      end
    end)
  end

  defp verify_structural_equivalence!(dag_base, rest_dags) do
    output_id_set = MapSet.new(dag_base.output_ids)

    Enum.each(rest_dags, fn dag ->
      if dag.order != dag_base.order or dag.output_ids != dag_base.output_ids or
           length(dag.inputs) != length(dag_base.inputs) do
        raise ArgumentError,
              "dynamic compilation failed: computation graph structure changed across probe shapes " <>
                "(host Elixir control flow such as if/case/cond cannot depend on dynamic dimensions)"
      end

      verify_order_equivalence!(dag_base.order, dag_base, dag, output_id_set)

      Enum.zip(dag_base.inputs, dag.inputs)
      |> Enum.each(fn {ib, io} ->
        if ib.kind != io.kind or ib.param_idx != io.param_idx or ib.type != io.type do
          raise ArgumentError,
                "dynamic compilation failed: input slot signature changed across probe shapes"
        end

        if ib.kind == :embedded and (ib.shape != io.shape or ib.binary != io.binary) do
          raise ArgumentError,
                "dynamic compilation failed: closure-captured tensor changed across probe shapes; " <>
                  "pass dynamic tensors as explicit function arguments instead"
        end
      end)
    end)
  end

  defp verify_order_equivalence!(order, dag_base, dag, output_id_set) do
    Enum.each(order, fn nid ->
      nb = Map.fetch!(dag_base.nodes, nid)
      no = Map.fetch!(dag.nodes, nid)

      same_type? =
        nb.type == no.type or
          (nb.op == :constant and no.op == :constant and
             not MapSet.member?(output_id_set, nid) and
             integer_type?(nb.type) and integer_type?(no.type))

      if nb.op != no.op or not same_type? or nb.args != no.args or
           tuple_size(nb.shape) != tuple_size(no.shape) do
        raise ArgumentError,
              "dynamic compilation failed at node #{nid}: op/type/rank changed across probe shapes " <>
                "(#{inspect(nb.op)}/#{inspect(nb.type)} vs #{inspect(no.op)}/#{inspect(no.type)})"
      end

      verify_static_node_attrs!(nb, no)

      case nb.op do
        :cond when nb.output_index == 0 ->
          if length(nb.clauses) != length(no.clauses) do
            raise ArgumentError,
                  "dynamic compilation failed at cond node #{nid}: clause count changed across probe shapes"
          end

          sub_pairs =
            [
              {nb.else_sub, no.else_sub}
              | Enum.zip(nb.clauses, no.clauses)
                |> Enum.flat_map(fn {cb, co} ->
                  [{cb.pred_sub, co.pred_sub}, {cb.branch_sub, co.branch_sub}]
                end)
            ]

          Enum.each(sub_pairs, fn {sb, so} ->
            verify_subgraph_equivalence!(sb, so, dag_base, dag, output_id_set)
          end)

        :while when nb.output_index == 0 ->
          if nb.state_ids != no.state_ids or nb.init_ids != no.init_ids do
            raise ArgumentError,
                  "dynamic compilation failed at while node #{nid}: loop state structure changed across probe shapes"
          end

          verify_subgraph_equivalence!(nb.cond_sub, no.cond_sub, dag_base, dag, output_id_set)
          verify_subgraph_equivalence!(nb.body_sub, no.body_sub, dag_base, dag, output_id_set)

        _ ->
          :ok
      end
    end)
  end

  defp verify_subgraph_equivalence!(sb, so, dag_base, dag, output_id_set) do
    if sb.order != so.order or sb.output_ids != so.output_ids or
         sb.external_ids != so.external_ids do
      raise ArgumentError,
            "dynamic compilation failed: control-flow subgraph structure changed across probe shapes"
    end

    verify_order_equivalence!(sb.order, dag_base, dag, output_id_set)
  end

  defp verify_static_node_attrs!(%{op: :custom_kernel, spec: sb}, %{op: :custom_kernel, spec: so}) do
    if sb.gpu != so.gpu or sb.gpu_launch != so.gpu_launch or sb.cpu != so.cpu or
         sb.gpu_symbol != so.gpu_symbol or sb.cpu_symbol != so.cpu_symbol or
         sb.imports != so.imports or sb.shared_mem_bytes != so.shared_mem_bytes do
      raise ArgumentError,
            "dynamic compilation failed: custom Mojo kernel source varies across dynamic probe shapes; " <>
              "pass runtime dimensions via :dynamic_args instead of string interpolation"
    end

    if length(sb.dynamic_args) != length(so.dynamic_args) do
      raise ArgumentError,
            "dynamic compilation failed: custom Mojo kernel :dynamic_args arity changed across probe shapes"
    end
  end

  defp verify_static_node_attrs!(nb, no) do
    for key <- [
          :axes,
          :keep_axes,
          :tie_break,
          :padding_config,
          :window_dims,
          :strides,
          :padding,
          :window_dilations,
          :input_dilation,
          :kernel_dilation,
          :feature_group_size,
          :batch_group_size,
          :input_permutation,
          :kernel_permutation,
          :output_permutation,
          :direction,
          :lower,
          :left_side,
          :transform_a,
          :c1,
          :b1,
          :c2,
          :b2,
          :axis,
          :eps,
          :max_iter,
          :full_matrices?,
          :param_idx
        ] do
      if Map.get(nb, key) != Map.get(no, key) do
        raise ArgumentError,
              "dynamic compilation failed: attribute #{inspect(key)} changed across probe shapes " <>
                "(#{inspect(Map.get(nb, key))} vs #{inspect(Map.get(no, key))})"
      end
    end
  end

  defp unify_node([base | _] = probe_nodes, points, sym_nodes, schema) do
    case base.op do
      :parameter ->
        sym_shape = Map.fetch!(schema.param_sym_shapes, base.param_idx)
        {%{base | shape: sym_shape}, []}

      :embedded_tensor ->
        {base, []}

      :constant ->
        sym_shape = solve_shape_axes!(probe_nodes, points, :constant)
        vals = Enum.map(probe_nodes, & &1.value)

        if Enum.all?(vals, &(&1 == base.value)) do
          {%{base | shape: sym_shape}, axis_nonneg_guards(sym_shape)}
        else
          unified_type =
            if Enum.all?(probe_nodes, &(&1.type == base.type)),
              do: base.type,
              else: {:s, 64}

          case SymDim.solve_constant(vals, points, unified_type) do
            {:ok, const_spec} ->
              guards =
                case const_spec do
                  {:inv, _num, den_sym} ->
                    if SymDim.always_positive?(den_sym) do
                      []
                    else
                      [{:nonzero, den_sym, "symbolic constant divisor must be non-zero"}]
                    end

                  _ ->
                    []
                end

              sym_node =
                base
                |> Map.delete(:value)
                |> Map.put(:op, :sym_constant)
                |> Map.put(:const_spec, const_spec)
                |> Map.put(:shape, sym_shape)
                |> Map.put(:type, unified_type)

              {sym_node, guards ++ axis_nonneg_guards(sym_shape)}

            :error ->
              raise ArgumentError,
                    "dynamic compilation failed: constant value #{inspect(vals)} varies non-rationally " <>
                      "across dynamic probe points #{inspect(points)}"
          end
        end

      op when op in @unary_ops or op in [:as_type, :bitcast] ->
        [cid] = base.args
        sym_shape = Map.fetch!(sym_nodes, cid).shape
        {%{base | shape: sym_shape}, []}

      op when op in @binary_ops or op in [:select, :clip] ->
        sym_shape = propagate_elementwise_shape(base.args, probe_nodes, points, sym_nodes)
        {%{base | shape: sym_shape}, []}

      :squeeze ->
        [cid] = base.args
        child_axes = Tuple.to_list(Map.fetch!(sym_nodes, cid).shape)
        drop = MapSet.new(base.axes)

        out_axes =
          child_axes
          |> Enum.with_index()
          |> Enum.reject(fn {_d, ax} -> MapSet.member?(drop, ax) end)
          |> Enum.map(&elem(&1, 0))

        {%{base | shape: List.to_tuple(out_axes)}, []}

      :transpose ->
        [cid] = base.args
        child_shape = Map.fetch!(sym_nodes, cid).shape
        out_shape = base.axes |> Enum.map(&elem(child_shape, &1)) |> List.to_tuple()
        {%{base | shape: out_shape}, []}

      op when op in @reduce_ops or op in [:argmax, :argmin, :custom_reduce] ->
        [cid | _] = base.args
        child_shape = Map.fetch!(sym_nodes, cid).shape
        red_set = MapSet.new(base.axes)

        out_axes =
          child_shape
          |> Tuple.to_list()
          |> Enum.with_index()
          |> Enum.flat_map(fn {d, ax} ->
            cond do
              MapSet.member?(red_set, ax) and base.keep_axes -> [1]
              MapSet.member?(red_set, ax) -> []
              true -> [d]
            end
          end)

        {%{base | shape: List.to_tuple(out_axes)}, []}

      op
      when op in [
             :window_sum,
             :window_product,
             :window_max,
             :window_min,
             :custom_window_reduce
           ] ->
        out_shape = solve_shape_axes!(probe_nodes, points, op)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      op when op in [:window_scatter_max, :window_scatter_min, :sort, :argsort] ->
        [cid | _] = base.args
        sym_shape = Map.fetch!(sym_nodes, cid).shape
        {%{base | shape: sym_shape}, []}

      :conv ->
        out_shape = solve_shape_axes!(probe_nodes, points, :conv)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :triangular_solve ->
        [_aid, bid] = base.args
        sym_shape = Map.fetch!(sym_nodes, bid).shape
        {%{base | shape: sym_shape}, []}

      op when op in [:fft, :ifft] ->
        out_shape = solve_shape_axes!(probe_nodes, points, op)
        fft_len = elem(out_shape, base.axis)
        {%{base | shape: out_shape, fft_length: fft_len}, axis_nonneg_guards(out_shape)}

      op when op in [:eigh, :svd, :quant_quantize, :quant_dequantize] ->
        out_shape = solve_shape_axes!(probe_nodes, points, op)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :quant_matmul ->
        out_shape = solve_shape_axes!(probe_nodes, points, :quant_matmul)
        [x_id | _] = base.args
        x_shape = Map.fetch!(sym_nodes, x_id).shape
        k_dim = elem(x_shape, tuple_size(x_shape) - 1)
        n_dim = elem(out_shape, tuple_size(out_shape) - 1)
        {%{base | shape: out_shape, n: n_dim, k: k_dim}, axis_nonneg_guards(out_shape)}

      :reverse ->
        [cid] = base.args
        sym_shape = Map.fetch!(sym_nodes, cid).shape
        {%{base | shape: sym_shape}, []}

      :pad ->
        [cid, _pid] = base.args
        in_shape = Map.fetch!(sym_nodes, cid).shape

        out_axes =
          in_shape
          |> Tuple.to_list()
          |> Enum.zip(base.padding_config)
          |> Enum.map(fn {d, {low, high, interior}} ->
            if SymDim.static_eq?(d, 0) do
              max(0, low + high)
            else
              d
              |> SymDim.mul(interior + 1)
              |> SymDim.add(low + high - interior)
            end
          end)

        out_shape = List.to_tuple(out_axes)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :put_slice ->
        [tid | _] = base.args
        sym_shape = Map.fetch!(sym_nodes, tid).shape
        {%{base | shape: sym_shape}, []}

      :gather ->
        [cid, iid] = base.args
        in_dims = Tuple.to_list(Map.fetch!(sym_nodes, cid).shape)
        idx_dims = Tuple.to_list(Map.fetch!(sym_nodes, iid).shape)
        batch_dims = Enum.drop(idx_dims, -1)
        rem_axes = Enum.to_list(0..(length(in_dims) - 1)//1) -- base.axes
        rem_dims = Enum.map(rem_axes, &Enum.at(in_dims, &1))
        {%{base | shape: List.to_tuple(batch_dims ++ rem_dims)}, []}

      op when op in [:indexed_add, :indexed_put] ->
        [tid | _] = base.args
        sym_shape = Map.fetch!(sym_nodes, tid).shape
        {%{base | shape: sym_shape}, []}

      :dot ->
        [lid, rid] = base.args
        l_dims = Tuple.to_list(Map.fetch!(sym_nodes, lid).shape)
        r_dims = Tuple.to_list(Map.fetch!(sym_nodes, rid).shape)

        free1 = Enum.to_list(0..(length(l_dims) - 1)//1) -- (base.b1 ++ base.c1)
        free2 = Enum.to_list(0..(length(r_dims) - 1)//1) -- (base.b2 ++ base.c2)

        batch_dims = Enum.map(base.b1, &Enum.at(l_dims, &1))
        f1_dims = Enum.map(free1, &Enum.at(l_dims, &1))
        f2_dims = Enum.map(free2, &Enum.at(r_dims, &1))

        out_shape = List.to_tuple(batch_dims ++ f1_dims ++ f2_dims)

        eq_guards =
          (Enum.zip(base.b1, base.b2) ++ Enum.zip(base.c1, base.c2))
          |> Enum.flat_map(fn {a1, a2} ->
            d1 = Enum.at(l_dims, a1)
            d2 = Enum.at(r_dims, a2)
            if d1 == d2, do: [], else: [{:eq, d1, d2, "dot contracting/batch axes must match"}]
          end)

        {%{base | shape: out_shape}, eq_guards}

      :concatenate ->
        axis = base.axis
        child_shapes = Enum.map(base.args, &Map.fetch!(sym_nodes, &1).shape)
        [first_shape | _] = child_shapes

        summed_ax =
          Enum.reduce(child_shapes, 0, fn sh, acc ->
            SymDim.add(acc, elem(sh, axis))
          end)

        out_shape = put_elem(first_shape, axis, summed_ax)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :reshape ->
        [cid] = base.args
        in_shape = Map.fetch!(sym_nodes, cid).shape
        in_size = SymDim.shape_size(in_shape)
        out_shape = unify_reshape_shape!(in_size, probe_nodes, points)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :broadcast ->
        [cid] = base.args
        child_shape = Map.fetch!(sym_nodes, cid).shape
        out_shape = unify_broadcast_shape!(child_shape, base.axes, probe_nodes, points)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      op when op in [:iota, :eye] ->
        out_shape = solve_shape_axes!(probe_nodes, points, op)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :slice ->
        [cid | _dyn_ids] = base.args
        in_shape = Map.fetch!(sym_nodes, cid).shape
        rank = tuple_size(in_shape)

        {starts, lengths, strides, out_axes, slice_guards} =
          Enum.reduce(0..(rank - 1)//1, {[], [], [], [], []}, fn ax,
                                                                 {st_a, len_a, str_a, out_a, g_a} ->
            base_start = Enum.at(base.starts, ax)
            len_vals = Enum.map(probe_nodes, &Enum.at(&1.lengths, ax))
            stride_vals = Enum.map(probe_nodes, &Enum.at(&1.strides, ax))

            len_sym = solve_int_or_raise!(len_vals, points, "slice length on axis #{ax}")
            stride_sym = solve_int_or_raise!(stride_vals, points, "slice stride on axis #{ax}")

            unless SymDim.static_int?(stride_sym) and stride_sym >= 1 do
              raise ArgumentError,
                    "dynamic compilation requires positive static integer slice strides, got #{inspect(stride_sym)}"
            end

            out_ax = SymDim.ceil_div(len_sym, stride_sym)
            in_ax = elem(in_shape, ax)

            {start_spec, guards} =
              case base_start do
                {:static, _} ->
                  start_vals =
                    Enum.map(probe_nodes, fn pn ->
                      {:static, v} = Enum.at(pn.starts, ax)
                      v
                    end)

                  start_sym = solve_int_or_raise!(start_vals, points, "slice start on axis #{ax}")

                  gs =
                    [
                      if(
                        not SymDim.always_positive?(start_sym) and
                          not SymDim.static_gte?(start_sym, 0),
                        do: {:gte, start_sym, 0, "slice start on axis #{ax} must be >= 0"}
                      ),
                      if(
                        not SymDim.always_positive?(len_sym) and
                          not SymDim.static_gte?(len_sym, 0),
                        do: {:gte, len_sym, 0, "slice length on axis #{ax} must be >= 0"}
                      ),
                      slice_upper_guard(start_sym, len_sym, in_ax, ax)
                    ]
                    |> Enum.reject(&is_nil/1)

                  {{:static, start_sym}, gs}

                other ->
                  gs =
                    [
                      if(
                        not SymDim.always_positive?(len_sym) and
                          not SymDim.static_gte?(len_sym, 0),
                        do: {:gte, len_sym, 0, "slice length on axis #{ax} must be >= 0"}
                      )
                    ]
                    |> Enum.reject(&is_nil/1)

                  {other, gs}
              end

            {[start_spec | st_a], [len_sym | len_a], [stride_sym | str_a], [out_ax | out_a],
             Enum.reverse(guards, g_a)}
          end)

        sym_node = %{
          base
          | starts: Enum.reverse(starts),
            lengths: Enum.reverse(lengths),
            strides: Enum.reverse(strides),
            shape: out_axes |> Enum.reverse() |> List.to_tuple()
        }

        {sym_node, Enum.reverse(slice_guards)}

      :custom_kernel ->
        out_shape = solve_shape_axes!(probe_nodes, points, :custom_kernel)

        sym_spec =
          if base.output_index == 0 do
            unify_custom_spec(base, probe_nodes, points, sym_nodes, out_shape)
          else
            # Reuse spec already unified on output_index 0
            primary_id = hd(base.output_ids)
            Map.fetch!(sym_nodes, primary_id).spec
          end

        {%{base | shape: out_shape, spec: sym_spec}, axis_nonneg_guards(out_shape)}
    end
  end

  defp propagate_elementwise_shape(arg_ids, probe_nodes, points, sym_nodes) do
    non_const =
      Enum.find_value(arg_ids, fn aid ->
        node = Map.fetch!(sym_nodes, aid)
        if node.op not in [:constant, :sym_constant], do: node.shape, else: nil
      end)

    case non_const do
      nil -> solve_shape_axes!(probe_nodes, points, :elementwise)
      shape -> shape
    end
  end

  defp unify_reshape_shape!(in_size, probe_nodes, points) do
    rank = tuple_size(hd(probe_nodes).shape)

    axis_lists =
      for ax <- 0..(rank - 1)//1 do
        Enum.map(probe_nodes, &elem(&1.shape, ax))
      end

    varying =
      axis_lists
      |> Enum.with_index()
      |> Enum.filter(fn {[v0 | rest], _ax} -> Enum.any?(rest, &(&1 != v0)) end)

    case varying do
      [] ->
        hd(probe_nodes).shape

      [{_vals, dyn_ax}] ->
        # Exact forward symbolic division for single-dynamic-axis reshape!
        static_prod =
          axis_lists
          |> Enum.with_index()
          |> Enum.reduce(1, fn
            {_vals, ^dyn_ax}, acc -> acc
            {[v0 | _], _ax}, acc -> acc * v0
          end)

        case SymDim.div_exact(in_size, static_prod) do
          {:ok, dyn_sym} ->
            axis_lists
            |> Enum.with_index()
            |> Enum.map(fn
              {_vals, ^dyn_ax} -> dyn_sym
              {[v0 | _], _ax} -> v0
            end)
            |> List.to_tuple()

          :error ->
            solve_multi_dyn_reshape!(in_size, axis_lists, points)
        end

      _multiple ->
        solve_multi_dyn_reshape!(in_size, axis_lists, points)
    end
  end

  defp solve_multi_dyn_reshape!(in_size, axis_lists, points) do
    out_shape =
      axis_lists
      |> Enum.with_index()
      |> Enum.map(fn {vals, ax} ->
        solve_int_or_raise!(vals, points, "reshape axis #{ax}")
      end)
      |> List.to_tuple()

    if SymDim.shape_size(out_shape) != in_size do
      raise ArgumentError,
            "dynamic compilation failed: reshape output element count #{inspect(SymDim.shape_size(out_shape))} " <>
              "does not match input element count #{inspect(in_size)}"
    end

    out_shape
  end

  defp unify_broadcast_shape!(child_shape, axes, probe_nodes, points) do
    rank = tuple_size(hd(probe_nodes).shape)

    out_to_src =
      axes
      |> Enum.with_index()
      |> Map.new(fn {out_ax, src_ax} -> {out_ax, src_ax} end)

    for ax <- 0..(rank - 1)//1 do
      vals = Enum.map(probe_nodes, &elem(&1.shape, ax))

      case Map.fetch(out_to_src, ax) do
        {:ok, src_ax} ->
          src_dim = elem(child_shape, src_ax)

          if SymDim.static_eq?(src_dim, 1) do
            solve_int_or_raise!(vals, points, "broadcast axis #{ax}")
          else
            src_dim
          end

        :error ->
          solve_int_or_raise!(vals, points, "broadcast axis #{ax}")
      end
    end
    |> List.to_tuple()
  end

  defp unify_custom_spec(base, probe_nodes, points, sym_nodes, out_shape) do
    %CustomKernel{} = spec = base.spec
    specs = Enum.map(probe_nodes, & &1.spec)

    sym_dyn_args =
      if spec.dynamic_args == [] do
        []
      else
        0..(length(spec.dynamic_args) - 1)//1
        |> Enum.map(fn i ->
          vals = Enum.map(specs, &Enum.at(&1.dynamic_args, i))
          solve_int_or_raise!(vals, points, "custom kernel :dynamic_args[#{i}]")
        end)
      end

    # Collect known symbolic quantities to recognize ceil_div(total, block_dim) if user wrote div(n + b - 1, b)
    in_shapes = Enum.map(base.args, &Map.fetch!(sym_nodes, &1).shape)
    out_shapes = [out_shape]

    ceil_candidates =
      (sym_dyn_args ++
         Enum.map(in_shapes ++ out_shapes, &SymDim.shape_size/1) ++
         Enum.flat_map(in_shapes ++ out_shapes, &Tuple.to_list/1))
      |> Enum.reject(&SymDim.static_int?/1)
      |> Enum.uniq()

    block_x =
      case spec.block_dim do
        n when is_integer(n) -> n
        {x, _} when is_integer(x) -> x
        {x, _, _} when is_integer(x) -> x
        _ -> nil
      end

    sym_grid =
      if spec.grid_dim != nil do
        unify_launch_dim!(
          Enum.map(specs, & &1.grid_dim),
          points,
          ceil_candidates,
          block_x,
          :grid_dim
        )
      else
        nil
      end

    sym_block =
      if spec.block_dim != nil do
        unify_launch_dim!(
          Enum.map(specs, & &1.block_dim),
          points,
          ceil_candidates,
          nil,
          :block_dim
        )
      else
        nil
      end

    %CustomKernel{spec | dynamic_args: sym_dyn_args, grid_dim: sym_grid, block_dim: sym_block}
  end

  defp unify_launch_dim!(dims, points, candidates, block_x, label) do
    case hd(dims) do
      {:ceil_div, _n, _d} ->
        unify_launch_dim_elem!(dims, points, candidates, block_x, label)

      t when is_tuple(t) ->
        rank = tuple_size(t)

        for ax <- 0..(rank - 1)//1 do
          vals = Enum.map(dims, &elem(&1, ax))
          unify_launch_dim_elem!(vals, points, candidates, block_x, "#{label}[#{ax}]")
        end
        |> List.to_tuple()

      _ ->
        unify_launch_dim_elem!(dims, points, candidates, block_x, label)
    end
  end

  defp unify_launch_dim_elem!(vals, points, candidates, block_x, label) do
    case hd(vals) do
      {:ceil_div, _n, d} when is_integer(d) and d > 0 ->
        unless Enum.all?(vals, &match?({:ceil_div, _, ^d}, &1)) do
          raise ArgumentError,
                "custom kernel #{label} :ceil_div divisor changed across probe shapes"
        end

        nums = Enum.map(vals, fn {:ceil_div, n, _} -> n end)
        sym_n = solve_int_or_raise!(nums, points, "custom kernel #{label} numerator")
        SymDim.ceil_div(sym_n, d)

      _ ->
        case SymDim.solve_integer(vals, points) do
          {:ok, sym} ->
            sym

          :error ->
            dens =
              [block_x, 32, 64, 128, 256, 512, 1024]
              |> Enum.filter(&(is_integer(&1) and &1 > 0))
              |> Enum.uniq()

            found =
              Enum.find_value(candidates, fn cand ->
                Enum.find_value(dens, fn den ->
                  expr = SymDim.ceil_div(cand, den)

                  if Enum.zip(vals, points)
                     |> Enum.all?(fn {v, pt} -> SymDim.eval(expr, pt) == v end) do
                    expr
                  end
                end)
              end)

            if found do
              found
            else
              raise ArgumentError,
                    "could not symbolically unify custom kernel #{label} from values #{inspect(vals)}; " <>
                      "pass {:ceil_div, count, block_dim} for dynamic grid dimensions"
            end
        end
    end
  end

  defp solve_shape_axes!(probe_nodes, points, op) do
    rank = tuple_size(hd(probe_nodes).shape)

    for ax <- 0..(rank - 1)//1 do
      vals = Enum.map(probe_nodes, &elem(&1.shape, ax))
      solve_int_or_raise!(vals, points, "#{inspect(op)} axis #{ax}")
    end
    |> List.to_tuple()
  end

  defp solve_int_or_raise!(vals, points, desc) do
    case SymDim.solve_integer(vals, points) do
      {:ok, expr} ->
        expr

      :error ->
        raise ArgumentError,
              "dynamic compilation failed: could not unify #{desc} from probe values #{inspect(vals)} " <>
                "at points #{inspect(points)}"
    end
  end

  defp verify_node_shape!(sym_node, probe_nodes, points) do
    Enum.zip(probe_nodes, points)
    |> Enum.each(fn {pn, pt} ->
      expected = SymDim.eval_shape(sym_node.shape, pt)

      if expected != pn.shape do
        raise ArgumentError,
              "dynamic compilation failed at node #{sym_node.id} (#{inspect(sym_node.op)}): " <>
                "symbolic shape #{inspect(sym_node.shape)} evaluated to #{inspect(expected)} at #{inspect(pt)}, " <>
                "but Nx traced #{inspect(pn.shape)}"
      end
    end)
  end

  defp axis_nonneg_guards(shape) do
    shape
    |> Tuple.to_list()
    |> Enum.flat_map(fn dim ->
      if SymDim.always_positive?(dim) or SymDim.static_gte?(dim, 0) do
        []
      else
        [{:gte, dim, 0, "derived tensor axis must be >= 0"}]
      end
    end)
  end

  defp slice_upper_guard(start_sym, len_sym, in_ax, ax) do
    msg = "slice [start, start + length) exceeds input axis #{ax} size"

    if polynomial?(start_sym) and polynomial?(len_sym) and polynomial?(in_ax) do
      end_sym = SymDim.add(start_sym, len_sym)
      slack = SymDim.sub(in_ax, end_sym)

      if SymDim.static_gte?(slack, 0) do
        nil
      else
        {:lte, end_sym, in_ax, msg}
      end
    else
      {:lte_sum, start_sym, len_sym, in_ax, msg}
    end
  end

  defp polynomial?(x) when is_integer(x), do: true
  defp polynomial?(%SymDim{}), do: true
  defp polynomial?(_), do: false

  defp integer_type?({kind, _bits}) when kind in [:s, :u], do: true
  defp integer_type?(_), do: false

  ## Compiled Runtime Executors (Zero Nx.Defn Re-Tracing)

  defp build_cpu_executor(graph, schema, source, opts) do
    threads = Keyword.get(opts, :threads, 0)
    output_backend = Keyword.get(opts, :output_backend, :auto)
    symbol = if graph.parallel_range_eligible?, do: "dfm_entry_range", else: "dfm_entry"
    needs_cpu_ctx? = Codegen.CPU.needs_cpu_ctx?(graph)

    source_origins = CustomKernel.source_origins(graph)

    compile_opts =
      opts
      |> Keyword.put(:target, :cpu)
      |> Keyword.put(:symbol, symbol)
      |> Keyword.put(:abi, if(graph.parallel_range_eligible?, do: :range, else: :entry))
      |> Keyword.put(:parallel_range?, graph.parallel_range_eligible?)
      |> Keyword.put(:needs_cpu_ctx?, needs_cpu_ctx?)
      |> maybe_put_source_origins(source_origins)

    kernel =
      case Kernel.compile(source, compile_opts) do
        {:ok, k} -> k
        {:error, reason} -> raise RuntimeError, reason
      end

    fn runtime_args ->
      {param_tensors, dims_tuple} = extract_and_validate_runtime_args!(schema, runtime_args)
      check_domain_guards!(graph.domain_guards, dims_tuple)

      output_shapes = Enum.map(graph.outputs, &SymDim.eval_shape(&1.shape, dims_tuple))
      output_sizes = Enum.map(graph.outputs, &SymDim.eval(&1.bytes, dims_tuple))

      any_cpu_backend_input? =
        Enum.any?(graph.inputs, fn
          %{kind: :param, param_idx: idx} ->
            match?(%Nx.Tensor{data: %Backend{device: :cpu}}, elem(param_tensors, idx))

          _ ->
            false
        end)

      return_dfm_cpu? =
        case output_backend do
          Backend -> true
          Nx.BinaryBackend -> false
          :auto -> any_cpu_backend_input?
        end

      input_bins =
        Enum.map(graph.inputs, fn
          %{kind: :embedded, binary: bin} ->
            bin

          %{kind: :param, param_idx: idx} ->
            param_tensors |> elem(idx) |> tensor_to_binary()
        end)

      result =
        if kernel.parallel_range? do
          [out] = graph.outputs
          total_elems = SymDim.eval(out.size, dims_tuple)

          Kernel.invoke_parallel(
            kernel,
            input_bins,
            output_sizes,
            total_elems,
            threads,
            dims_tuple
          )
        else
          Kernel.invoke(kernel, input_bins, output_sizes, dims_tuple)
        end

      case result do
        {:ok, out_bins} ->
          if return_dfm_cpu? do
            wrap_cpu_backend_outputs(graph.output_template, output_shapes, out_bins)
          else
            wrap_binary_outputs(graph.output_template, output_shapes, out_bins)
          end

        {:error, code} ->
          raise RuntimeError, "Mojo CPU kernel execution failed with error: #{inspect(code)}"
      end
    end
  end

  defp build_gpu_executor(graph, schema, source, opts) do
    sync? = Keyword.get(opts, :sync, true)
    do_sync = if sync?, do: 1, else: 0
    output_backend = Keyword.get(opts, :output_backend, :auto)
    scratch_bytes_expr = Codegen.GPU.scratch_bytes(graph, opts)
    gpu_compile_opts = maybe_put_source_origins(opts, CustomKernel.source_origins(graph))

    gpu_kernel =
      case GPU.compile_kernel(source, gpu_compile_opts) do
        {:ok, entry} ->
          entry

        {:error, reason} when is_binary(reason) ->
          raise RuntimeError, "Mojo GPU compilation failed:\n#{reason}"

        {:error, reason} ->
          raise RuntimeError, "Mojo GPU compilation failed: #{inspect(reason)}"
      end

    embedded_gpu_bufs =
      graph.inputs
      |> Enum.filter(&(&1.kind == :embedded))
      |> Map.new(fn inp ->
        case GPU.from_binary(inp.binary, opts) do
          {:ok, handle} -> {inp.slot, handle}
          {:error, %OutOfMemoryError{} = err} -> raise err
          {:error, reason} -> raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
        end
      end)

    fn runtime_args ->
      {param_tensors, dims_tuple} = extract_and_validate_runtime_args!(schema, runtime_args)
      check_domain_guards!(graph.domain_guards, dims_tuple)

      output_shapes = Enum.map(graph.outputs, &SymDim.eval_shape(&1.shape, dims_tuple))
      output_sizes = Enum.map(graph.outputs, &SymDim.eval(&1.bytes, dims_tuple))
      scratch_bytes = SymDim.eval(scratch_bytes_expr, dims_tuple)

      any_device_input? =
        Enum.any?(graph.inputs, fn
          %{kind: :param, param_idx: idx} ->
            match?(%Nx.Tensor{data: %Backend{device: :gpu}}, elem(param_tensors, idx))

          _ ->
            false
        end)

      return_device? =
        case output_backend do
          Backend -> true
          Nx.BinaryBackend -> false
          :auto -> any_device_input?
        end

      if return_device? do
        device_id = gpu_kernel.device_id

        dev_inputs =
          Enum.map(graph.inputs, fn
            %{kind: :embedded, slot: slot} ->
              Map.fetch!(embedded_gpu_bufs, slot)

            %{kind: :param, param_idx: idx} ->
              case elem(param_tensors, idx) do
                %Nx.Tensor{
                  vectorized_axes: [],
                  data: %Backend{device: :gpu, device_id: ^device_id, ref: ref}
                } ->
                  ref

                %Nx.Tensor{data: %Backend{device: :gpu, device_id: other_id}} ->
                  raise ArgumentError,
                        "GPU tensor on device #{other_id} cannot be passed to a kernel compiled for device #{device_id}"

                other ->
                  tensor_to_binary(other)
              end
          end)

        case GPU.invoke_device(
               gpu_kernel.ctx,
               gpu_kernel.ref,
               dev_inputs,
               output_sizes,
               scratch_bytes,
               dims_tuple,
               do_sync
             ) do
          {:ok, out_handles} ->
            wrap_device_outputs(graph.output_template, output_shapes, out_handles, device_id)

          {:error, %OutOfMemoryError{} = err} ->
            raise err

          {:error, :buffer_deallocated} ->
            raise ArgumentError, "cannot execute GPU kernel with a deallocated input tensor"

          {:error, :device_mismatch} ->
            raise ArgumentError,
                  "GPU tensor device mismatch when executing kernel compiled for device #{device_id}"

          {:error, reason} ->
            raise RuntimeError, "Mojo GPU kernel execution failed: #{inspect(reason)}"
        end
      else
        in_bins =
          Enum.map(graph.inputs, fn
            %{kind: :embedded, binary: bin} -> bin
            %{kind: :param, param_idx: idx} -> param_tensors |> elem(idx) |> tensor_to_binary()
          end)

        case GPU.invoke_host(
               gpu_kernel.ctx,
               gpu_kernel.ref,
               in_bins,
               output_sizes,
               scratch_bytes,
               dims_tuple
             ) do
          {:ok, out_bins} ->
            wrap_binary_outputs(graph.output_template, output_shapes, out_bins)

          {:error, %OutOfMemoryError{} = err} ->
            raise err

          {:error, reason} ->
            raise RuntimeError, "Mojo GPU host-bridged execution failed: #{inspect(reason)}"
        end
      end
    end
  end

  defp extract_and_validate_runtime_args!(schema, runtime_args) do
    flat_tensors = flatten_runtime_args(schema.template_args, runtime_args)

    if length(flat_tensors) != length(schema.param_specs) do
      raise ArgumentError,
            "argument container structure mismatch: expected #{length(schema.param_specs)} tensor leaf(s), " <>
              "got #{length(flat_tensors)}"
    end

    bindings =
      Enum.zip(schema.param_specs, flat_tensors)
      |> Enum.reduce(%{}, fn {spec, %Nx.Tensor{} = t}, acc ->
        t = Nx.devectorize(t)

        if t.type != spec.type do
          raise ArgumentError,
                "argument tensor type mismatch at leaf #{spec.param_idx}: " <>
                  "expected #{inspect(spec.type)}, got #{inspect(t.type)}"
        end

        expected_rank = length(spec.axes)

        if tuple_size(t.shape) != expected_rank do
          raise ArgumentError,
                "argument tensor rank mismatch at leaf #{spec.param_idx}: " <>
                  "expected rank #{expected_rank}, got shape #{inspect(t.shape)}"
        end

        spec.axes
        |> Enum.with_index()
        |> Enum.reduce(acc, fn
          {{:dyn, name}, ax}, b_acc ->
            actual = elem(t.shape, ax)

            if actual < 1 do
              raise ArgumentError,
                    "dynamic dimension #{inspect(name)} must be >= 1, got #{actual}"
            end

            case Map.fetch(b_acc, name) do
              :error ->
                Map.put(b_acc, name, actual)

              {:ok, ^actual} ->
                b_acc

              {:ok, prev} ->
                raise ArgumentError,
                      "shared dynamic dimension #{inspect(name)} mismatch: got #{prev} and #{actual}"
            end

          {expected_dim, ax}, b_acc ->
            actual = elem(t.shape, ax)

            if actual != expected_dim do
              raise ArgumentError,
                    "static axis #{ax} mismatch at leaf #{spec.param_idx}: " <>
                      "expected #{expected_dim}, got #{actual} (shape #{inspect(t.shape)})"
            end

            b_acc
        end)
      end)

    dims_tuple =
      schema.sym_names
      |> Enum.map(&Map.fetch!(bindings, &1))
      |> List.to_tuple()

    {List.to_tuple(flat_tensors), dims_tuple}
  end

  defp flatten_runtime_args(template_args, runtime_args) do
    Enum.zip(template_args, runtime_args)
    |> Enum.reduce([], fn {tmpl, arg}, acc ->
      if non_container_arg?(tmpl) do
        if arg != tmpl do
          raise ArgumentError,
                "static compile-time argument mismatch: compiled with #{inspect(tmpl)}, got #{inspect(arg)}"
        end

        acc
      else
        extract_container_leaves(tmpl, arg, acc)
      end
    end)
    |> Enum.reverse()
  end

  defp extract_container_leaves(%DynamicTemplate{}, %Nx.Tensor{} = t, acc), do: [t | acc]

  defp extract_container_leaves(%DynamicTemplate{}, other, _acc) do
    raise ArgumentError,
          "expected %Nx.Tensor{} for dynamic template argument, got #{inspect(other)}"
  end

  defp extract_container_leaves(%Nx.Tensor{}, %Nx.Tensor{} = t, acc), do: [t | acc]

  defp extract_container_leaves(%Nx.Tensor{}, num, acc)
       when is_number(num) or is_struct(num, Complex) do
    [Nx.to_tensor(num) | acc]
  end

  defp extract_container_leaves(num, %Nx.Tensor{} = t, acc)
       when is_number(num) or is_struct(num, Complex) do
    [t | acc]
  end

  defp extract_container_leaves(num, val, acc)
       when (is_number(num) or is_struct(num, Complex)) and
              (is_number(val) or is_struct(val, Complex)) do
    [Nx.to_tensor(val) | acc]
  end

  defp extract_container_leaves(t_tuple, a_tuple, acc)
       when is_tuple(t_tuple) and is_tuple(a_tuple) do
    if tuple_size(t_tuple) != tuple_size(a_tuple) do
      raise ArgumentError,
            "tuple arity mismatch: expected #{tuple_size(t_tuple)}, got #{tuple_size(a_tuple)}"
    end

    Enum.zip(Tuple.to_list(t_tuple), Tuple.to_list(a_tuple))
    |> Enum.reduce(acc, fn {te, ae}, a -> extract_container_leaves(te, ae, a) end)
  end

  defp extract_container_leaves(t_map, a_map, acc)
       when is_map(t_map) and not is_struct(t_map) and is_map(a_map) and not is_struct(a_map) do
    t_keys = t_map |> Map.keys() |> Enum.sort()
    a_keys = a_map |> Map.keys() |> Enum.sort()

    if t_keys != a_keys do
      raise ArgumentError,
            "map container keys mismatch: expected #{inspect(t_keys)}, got #{inspect(a_keys)}"
    end

    Enum.reduce(t_keys, acc, fn k, a ->
      extract_container_leaves(Map.fetch!(t_map, k), Map.fetch!(a_map, k), a)
    end)
  end

  defp extract_container_leaves(%mod{} = _t_struct, %mod{} = a_struct, acc) do
    {_res, leaves} =
      Nx.LazyContainer.traverse(a_struct, acc, fn _tmpl, fun, a ->
        {nil, [fun.() | a]}
      end)

    leaves
  end

  defp extract_container_leaves(tmpl, arg, _acc) do
    raise ArgumentError,
          "argument container mismatch: expected structure compatible with #{inspect(tmpl)}, got #{inspect(arg)}"
  end

  defp check_domain_guards!(guards, dims_tuple) do
    Enum.each(guards, fn
      {:gte, expr, bound, msg} ->
        v = SymDim.eval(expr, dims_tuple)

        if v < bound do
          raise ArgumentError, "domain guard failed (#{msg}): got #{v} < #{bound}"
        end

      {:lte, lhs, rhs, msg} ->
        lv = SymDim.eval(lhs, dims_tuple)
        rv = SymDim.eval(rhs, dims_tuple)

        if lv > rv do
          raise ArgumentError, "domain guard failed (#{msg}): got #{lv} > #{rv}"
        end

      {:lte_sum, a, b, rhs, msg} ->
        lv = SymDim.eval(a, dims_tuple) + SymDim.eval(b, dims_tuple)
        rv = SymDim.eval(rhs, dims_tuple)

        if lv > rv do
          raise ArgumentError, "domain guard failed (#{msg}): got #{lv} > #{rv}"
        end

      {:eq, lhs, rhs, msg} ->
        lv = SymDim.eval(lhs, dims_tuple)
        rv = SymDim.eval(rhs, dims_tuple)

        if lv != rv do
          raise ArgumentError, "domain guard failed (#{msg}): got #{lv} != #{rv}"
        end

      {:nonzero, expr, msg} ->
        v = SymDim.eval(expr, dims_tuple)

        if v == 0 do
          raise ArgumentError, "domain guard failed (#{msg}): divisor evaluated to 0"
        end
    end)
  end

  defp wrap_binary_outputs(template, shapes, out_bins) do
    {container, []} =
      Composite.traverse(template, Enum.zip(shapes, out_bins), fn tmpl, [{shape, bin} | rest] ->
        tensor = %{
          tmpl
          | shape: shape,
            data: %Nx.BinaryBackend{state: bin},
            donatable?: false
        }

        {tensor, rest}
      end)

    container
  end

  defp wrap_cpu_backend_outputs(template, shapes, out_bins) do
    {container, []} =
      Composite.traverse(template, Enum.zip(shapes, out_bins), fn tmpl, [{shape, bin} | rest] ->
        tensor = %{
          tmpl
          | shape: shape,
            data: %Backend{ref: bin, device: :cpu, device_id: nil},
            donatable?: false
        }

        {tensor, rest}
      end)

    container
  end

  defp wrap_device_outputs(template, shapes, out_refs, device_id) do
    {container, []} =
      Composite.traverse(template, Enum.zip(shapes, out_refs), fn tmpl, [{shape, ref} | rest] ->
        tensor = %{
          tmpl
          | shape: shape,
            data: %Backend{ref: ref, device: :gpu, device_id: device_id},
            donatable?: false
        }

        {tensor, rest}
      end)

    container
  end

  defp tensor_to_binary(%Nx.Tensor{vectorized_axes: [], data: %Nx.BinaryBackend{state: bin}}) do
    bin
  end

  defp tensor_to_binary(%Nx.Tensor{vectorized_axes: [], data: %Backend{device: :cpu, ref: bin}}) do
    bin
  end

  defp tensor_to_binary(%Nx.Tensor{} = tensor) do
    tensor |> Nx.devectorize() |> Nx.to_binary()
  end

  defp maybe_put_source_origins(opts, []), do: opts

  defp maybe_put_source_origins(opts, origins) do
    Keyword.update(opts, :source_origins, origins, &(origins ++ &1))
  end

  defp wrap_arity(0, f), do: fn -> f.([]) end
  defp wrap_arity(1, f), do: fn a -> f.([a]) end
  defp wrap_arity(2, f), do: fn a, b -> f.([a, b]) end
  defp wrap_arity(3, f), do: fn a, b, c -> f.([a, b, c]) end
  defp wrap_arity(4, f), do: fn a, b, c, d -> f.([a, b, c, d]) end
  defp wrap_arity(5, f), do: fn a, b, c, d, e -> f.([a, b, c, d, e]) end
  defp wrap_arity(6, f), do: fn a, b, c, d, e, g -> f.([a, b, c, d, e, g]) end
  defp wrap_arity(7, f), do: fn a, b, c, d, e, g, h -> f.([a, b, c, d, e, g, h]) end
  defp wrap_arity(8, f), do: fn a, b, c, d, e, g, h, i -> f.([a, b, c, d, e, g, h, i]) end
  defp wrap_arity(9, f), do: fn a, b, c, d, e, g, h, i, j -> f.([a, b, c, d, e, g, h, i, j]) end

  defp wrap_arity(10, f),
    do: fn a, b, c, d, e, g, h, i, j, k -> f.([a, b, c, d, e, g, h, i, j, k]) end

  defp wrap_arity(11, f),
    do: fn a, b, c, d, e, g, h, i, j, k, l -> f.([a, b, c, d, e, g, h, i, j, k, l]) end

  defp wrap_arity(12, f),
    do: fn a, b, c, d, e, g, h, i, j, k, l, m -> f.([a, b, c, d, e, g, h, i, j, k, l, m]) end

  defp wrap_arity(n, _f) do
    raise ArgumentError, "DarkFlameMaster.compile/3 supports up to 12 arguments, got #{n}"
  end
end
