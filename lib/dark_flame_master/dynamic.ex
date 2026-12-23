defmodule DarkFlameMaster.Dynamic do
  @moduledoc false

  alias DarkFlameMaster.{
    Backend,
    BufferPlan,
    Codegen,
    Coordinator,
    CustomKernel,
    Donation,
    DynamicTemplate,
    GPU,
    Graph,
    Kernel,
    Metal4Plan,
    QuantizedWeight,
    Segmented,
    SymDim,
    Toolchain,
    Types
  }

  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Defn.Composite

  @unary_ops Graph.Ops.unary_ops()
  @binary_ops Graph.Ops.binary_ops()
  @reduce_ops Graph.Ops.reduce_ops()

  @compile_opt_keys [
    :device,
    :device_id,
    :sync,
    :output_backend,
    :threads,
    :fuse_matmul_epilogue,
    :allow_tf32,
    :apple_metal4_mma,
    :metal4_native,
    :cuda_w4_mma,
    :cuda_graph,
    :force,
    :hooks,
    # Forwarded toolchain / GPU policy options
    :mojo_path,
    :cache_dir,
    :precompiled_dir,
    :target_triple,
    :target_cpu,
    :target_features,
    :target_abi,
    :target_accelerator,
    :cross_cc,
    :standalone_gemm,
    :allow_native_precompiled,
    :gpu_memory_mode,
    :gpu_memory_limit,
    :gpu_cache_limit
  ]

  @internal_opt_keys [
    :aot_build,
    :source_origins,
    :__poison_cpu_workspace__,
    :hardware_policy,
    :device_geometry_facts,
    :apple_fallback_gpu
  ]

  @max_cache_term_depth 64

  # Probe coordinate parameters for multi-point symbolic shape inference.
  @probe_base_start 18
  @probe_base_step 7
  @probe_var_step 9
  @probe_large_start 65_537
  @probe_large_step 11
  @probe_mid_start 257
  @probe_near_offset 3
  @probe_near_step 7

  ## Shared Option Validation & Normalization

  @spec normalize_opts!(keyword(), keyword()) :: keyword()
  def normalize_opts!(opts, cfg \\ []) when is_list(opts) and is_list(cfg) do
    unless Keyword.keyword?(opts) do
      raise ArgumentError, "expected keyword list options, got: #{inspect(opts)}"
    end

    if Keyword.has_key?(opts, :target) do
      raise ArgumentError,
            "unknown option :target; use :device (:cpu or :gpu) instead"
    end

    allow_nx_opts? = Keyword.get(cfg, :allow_nx_opts?, false)
    allow_internal? = Keyword.get(cfg, :allow_internal?, false)

    if allow_nx_opts? do
      if Keyword.has_key?(opts, :dynamic) do
        raise ArgumentError,
              "option :dynamic is not supported on Nx.Defn callbacks; use DarkFlameMaster.jit/2 or DarkFlameMaster.compile/3 with DarkFlameMaster.dyn/3"
      end

      unless allow_internal? do
        for k <- @internal_opt_keys do
          if Keyword.has_key?(opts, k) do
            raise ArgumentError, "unknown DarkFlameMaster option(s): #{inspect([k])}"
          end
        end
      end
    else
      allowed =
        @compile_opt_keys ++
          if(Keyword.get(cfg, :allow_dynamic?, false), do: [:dynamic], else: []) ++
          if(allow_internal?, do: @internal_opt_keys, else: [])

      case Keyword.keys(opts) -- allowed do
        [] ->
          :ok

        unknown ->
          raise ArgumentError, "unknown DarkFlameMaster option(s): #{inspect(Enum.uniq(unknown))}"
      end
    end

    device = Keyword.get(opts, :device, :cpu)

    unless device in [:cpu, :gpu] do
      raise ArgumentError,
            "invalid :device option #{inspect(device)}; expected :cpu or :gpu"
    end

    device_id = Keyword.get(opts, :device_id, 0)

    unless is_integer(device_id) and device_id >= 0 do
      raise ArgumentError,
            "invalid :device_id option #{inspect(device_id)}; expected a non-negative integer"
    end

    sync? = Keyword.get(opts, :sync, true)

    unless is_boolean(sync?) do
      raise ArgumentError, "invalid :sync option #{inspect(sync?)}; expected a boolean"
    end

    output_backend = Keyword.get(opts, :output_backend, :auto)

    unless output_backend in [:auto, Backend, Nx.BinaryBackend] do
      raise ArgumentError,
            "invalid :output_backend option #{inspect(output_backend)}; expected :auto, DarkFlameMaster.Backend, or Nx.BinaryBackend"
    end

    threads = Keyword.get(opts, :threads, 0)

    unless is_integer(threads) and threads >= 0 do
      raise ArgumentError,
            "invalid :threads option #{inspect(threads)}; expected a non-negative integer"
    end

    fuse_matmul? = Keyword.get(opts, :fuse_matmul_epilogue, device == :gpu)

    unless is_boolean(fuse_matmul?) do
      raise ArgumentError,
            "invalid :fuse_matmul_epilogue option #{inspect(fuse_matmul?)}; expected a boolean"
    end

    allow_tf32? = Keyword.get(opts, :allow_tf32, true)

    unless is_boolean(allow_tf32?) do
      raise ArgumentError,
            "invalid :allow_tf32 option #{inspect(allow_tf32?)}; expected a boolean"
    end

    if Keyword.has_key?(opts, :apple_metal4_mma) and
         not is_boolean(Keyword.get(opts, :apple_metal4_mma)) do
      raise ArgumentError,
            "invalid :apple_metal4_mma option #{inspect(Keyword.get(opts, :apple_metal4_mma))}; expected a boolean"
    end

    metal4_native = Keyword.get(opts, :metal4_native, :auto)

    unless metal4_native in [:auto, true, false] do
      raise ArgumentError,
            "invalid :metal4_native option #{inspect(metal4_native)}; expected :auto, true, or false"
    end

    if metal4_native == true and device != :gpu do
      raise ArgumentError,
            "metal4_native: true requires device: :gpu, got device: #{inspect(device)}"
    end

    if Keyword.has_key?(opts, :cuda_w4_mma) and
         not is_boolean(Keyword.get(opts, :cuda_w4_mma)) do
      raise ArgumentError,
            "invalid :cuda_w4_mma option #{inspect(Keyword.get(opts, :cuda_w4_mma))}; expected a boolean"
    end

    if Keyword.has_key?(opts, :cuda_graph) and
         not is_boolean(Keyword.get(opts, :cuda_graph)) do
      raise ArgumentError,
            "invalid :cuda_graph option #{inspect(Keyword.get(opts, :cuda_graph))}; expected a boolean"
    end

    if Keyword.has_key?(opts, :standalone_gemm) and
         not is_boolean(Keyword.get(opts, :standalone_gemm)) do
      raise ArgumentError,
            "invalid :standalone_gemm option #{inspect(Keyword.get(opts, :standalone_gemm))}; expected a boolean"
    end

    if Keyword.has_key?(opts, :__poison_cpu_workspace__) and
         not is_boolean(Keyword.get(opts, :__poison_cpu_workspace__)) do
      raise ArgumentError,
            "invalid :__poison_cpu_workspace__ option #{inspect(Keyword.get(opts, :__poison_cpu_workspace__))}; expected a boolean"
    end

    norm_triple = Toolchain.validate_target_triple!(Keyword.get(opts, :target_triple))
    spec_cpu_class = Toolchain.classify_target_cpu_strict!(Keyword.get(opts, :target_cpu))
    _ = Toolchain.validate_target_features!(Keyword.get(opts, :target_features))

    effective_triple =
      case Keyword.fetch(cfg, :default_target_triple) do
        {:ok, fallback_triple} -> norm_triple || fallback_triple
        :error -> norm_triple || Toolchain.target_triple([])
      end

    _ = Toolchain.validate_target_abi!(Keyword.get(opts, :target_abi), effective_triple)
    _ = Toolchain.validate_optional_string!(Keyword.get(opts, :cross_cc), :cross_cc)

    if spec_cpu_class == :native and Toolchain.cross_target?(target_triple: effective_triple) do
      raise ArgumentError,
            ":target_cpu \"native\" cannot be used when cross-compiling for #{effective_triple}"
    end

    force? = Keyword.get(opts, :force, false)

    unless is_boolean(force?) do
      raise ArgumentError, "invalid :force option #{inspect(force?)}; expected a boolean"
    end

    hooks = Keyword.get(opts, :hooks, %{})

    unless is_map(hooks) do
      raise ArgumentError, ":hooks option must be a map, got: #{inspect(hooks)}"
    end

    Enum.each(hooks, fn {k, v} ->
      unless is_atom(k) and (is_nil(v) or is_function(v, 1)) do
        raise ArgumentError,
              "invalid :hooks entry #{inspect({k, v})}; expected atom keys and 1-arity functions (or nil)"
      end
    end)

    norm =
      opts
      |> Keyword.put(:device, device)
      |> Keyword.put(:device_id, device_id)
      |> Keyword.put(:sync, sync?)
      |> Keyword.put(:output_backend, output_backend)
      |> Keyword.put(:threads, threads)
      |> Keyword.put(:fuse_matmul_epilogue, fuse_matmul?)
      |> Keyword.put(:allow_tf32, allow_tf32?)
      |> Keyword.put(:metal4_native, metal4_native)
      |> Keyword.put(:force, force?)
      |> Keyword.put(:hooks, hooks)

    if device == :gpu and Keyword.get(cfg, :freeze_cuda_w4_mma?, true) do
      resolved_cuda_w4_mma =
        Toolchain.cuda_sm80_mma_gpu?(norm) and not Toolchain.apple_metal4_mma_gpu?(norm)

      Keyword.put(norm, :cuda_w4_mma, resolved_cuda_w4_mma)
    else
      norm
    end
  end

  defp active_hook_names(hooks) when is_map(hooks) do
    for({name, fun} <- hooks, is_function(fun, 1) or fun == true, do: name)
    |> Enum.sort()
  end

  defp active_hook_markers(hooks) when is_map(hooks) do
    Map.new(active_hook_names(hooks), &{&1, true})
  end

  defp cache_opts_key(norm_opts) do
    {
      Keyword.fetch!(norm_opts, :device),
      Keyword.fetch!(norm_opts, :device_id),
      Keyword.fetch!(norm_opts, :sync),
      Keyword.fetch!(norm_opts, :output_backend),
      Keyword.fetch!(norm_opts, :threads),
      Keyword.fetch!(norm_opts, :fuse_matmul_epilogue),
      Keyword.fetch!(norm_opts, :allow_tf32),
      Keyword.get(norm_opts, :metal4_native, :auto),
      Keyword.get(norm_opts, :cuda_graph, true),
      Keyword.get(norm_opts, :__poison_cpu_workspace__, false),
      active_hook_names(Keyword.get(norm_opts, :hooks, %{})),
      Toolchain.compile_opts_key(norm_opts)
    }
  end

  ## Public Internal Compilation & Execution Entrypoints

  @spec build_graph(function(), list(), keyword()) :: {Graph.t(), map()}
  def build_graph(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    norm_opts = normalize_opts!(opts)
    build_graph_normalized(fun, template_args, norm_opts)
  end

  defp build_graph_normalized(fun, template_args, norm_opts) do
    {:arity, arity} = Function.info(fun, :arity)

    if length(template_args) != arity do
      raise ArgumentError,
            "expected #{arity} template argument(s) matching function arity, got #{length(template_args)}"
    end

    schema = analyze_template_args(template_args)

    if schema.sym_names == [] do
      concrete_args = instantiate_template_args(template_args, %{})
      expr = Nx.Defn.debug_expr_apply(fun, concrete_args)
      graph = Graph.from_expr(expr, norm_opts)
      {graph, schema}
    else
      build_dynamic_graph_normalized(fun, template_args, schema, norm_opts, false)
    end
  end

  defp build_dynamic_graph_normalized(
         fun,
         template_args,
         schema,
         norm_opts,
         allow_straddle_throw?
       ) do
    {unified_dag, rejected_probes} =
      trace_and_unify_dynamic(fun, template_args, schema, norm_opts, allow_straddle_throw?)

    verify_rejected_probes!(rejected_probes, unified_dag.domain_guards)
    graph = Graph.optimize_and_fuse(unified_dag, norm_opts)
    {graph, schema}
  end

  defp trace_and_unify_dynamic(fun, template_args, schema, norm_opts, allow_straddle_throw?) do
    {points, dags, rejected_probes} =
      trace_probe_dags(fun, template_args, schema, norm_opts, nil)

    try do
      {unify_dags(dags, points, schema), rejected_probes}
    catch
      :throw, {:dfm_linalg_aspect_straddle, op, m, n} ->
        retry_dynamic_monotone(
          fun,
          template_args,
          schema,
          norm_opts,
          allow_straddle_throw?,
          op,
          m,
          n,
          nil,
          2,
          Enum.zip(points, dags),
          rejected_probes
        )
    end
  end

  defp retry_dynamic_monotone(
         _fun,
         _template_args,
         _schema,
         _norm_opts,
         true,
         op,
         m,
         n,
         _prev_start,
         0,
         _prior_probes,
         _prior_rejected
       ) do
    throw({:dfm_linalg_aspect_straddle, op, m, n})
  end

  defp retry_dynamic_monotone(
         _fun,
         _template_args,
         _schema,
         _norm_opts,
         false,
         op,
         m,
         n,
         _prev_start,
         0,
         _prior_probes,
         _prior_rejected
       ) do
    raise ArgumentError,
          "dynamic compilation failed: #{inspect(op)} shape specialization straddled rows == cols " <>
            "across probe shapes (#{inspect(m)} vs #{inspect(n)})"
  end

  defp retry_dynamic_monotone(
         fun,
         template_args,
         schema,
         norm_opts,
         allow_straddle_throw?,
         op,
         m,
         n,
         prev_start,
         retries_left,
         prior_probes,
         prior_rejected
       ) do
    bound = straddle_dim_bound(m, n)
    base_start = max(@probe_base_start, bound + 2)

    min_start =
      if is_integer(prev_start), do: max(base_start, prev_start * 2 + 2), else: base_start

    {points, dags, rejected_probes} =
      try do
        trace_probe_dags(fun, template_args, schema, norm_opts, min_start)
      rescue
        e ->
          if allow_straddle_throw? do
            throw({:dfm_linalg_aspect_straddle, op, m, n})
          else
            reraise e, __STACKTRACE__
          end
      end

    try do
      unified_dag = unify_dags(dags, points, schema)
      unified_dag = verify_prior_probes!(unified_dag, dags, points, prior_probes, schema)
      {unified_dag, prior_rejected ++ rejected_probes}
    rescue
      e ->
        if allow_straddle_throw? do
          throw({:dfm_linalg_aspect_straddle, op, m, n})
        else
          reraise e, __STACKTRACE__
        end
    catch
      :throw, {:dfm_linalg_aspect_straddle, next_op, next_m, next_n} ->
        retry_dynamic_monotone(
          fun,
          template_args,
          schema,
          norm_opts,
          allow_straddle_throw?,
          next_op,
          next_m,
          next_n,
          min_start,
          retries_left - 1,
          prior_probes ++ Enum.zip(points, dags),
          prior_rejected ++ rejected_probes
        )
    end
  end

  defp verify_prior_probes!(unified_dag, dags, points, prior_probes, schema) do
    matching_prior =
      Enum.filter(prior_probes, fn {pt, _dag} ->
        not domain_guards_reject_point?(unified_dag.domain_guards, pt)
      end)

    if matching_prior != [] do
      matching_points = Enum.map(matching_prior, &elem(&1, 0))
      matching_dags = Enum.map(matching_prior, &elem(&1, 1))
      unify_dags(dags ++ matching_dags, points ++ matching_points, schema)
    else
      unified_dag
    end
  end

  defp straddle_dim_bound(m, n) do
    max(dim_const_bound(m), dim_const_bound(n))
  end

  defp dim_const_bound(c) when is_integer(c), do: abs(c)

  defp dim_const_bound(%SymDim{terms: terms}) do
    Enum.reduce(terms, 0, fn
      {c, []}, acc -> max(acc, abs(c))
      _, acc -> acc
    end)
  end

  defp dim_const_bound(_), do: 0

  @spec compile_plan(function(), list(), keyword()) :: map()
  def compile_plan(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    norm_opts = normalize_opts!(opts)
    reject_cross_target_for_host_exec!(norm_opts)
    compile_plan_normalized(fun, template_args, norm_opts)
  end

  defp reject_cross_target_for_host_exec!(opts) do
    if Toolchain.cross_target?(opts) do
      triple = Toolchain.target_triple(opts)

      raise ArgumentError,
            "cross-compilation target #{triple} cannot be executed on host #{Toolchain.host_os_arch_abi()}; " <>
              "use DarkFlameMaster.AOT.precompile/2 or `mix dfm.compile --target-triple #{triple}`"
    end

    :ok
  end

  defp compile_plan_normalized(
         fun,
         template_args,
         norm_opts,
         allow_straddle_throw? \\ false,
         cache_fallback_spec? \\ false
       ) do
    plan_opts =
      Keyword.put(norm_opts, :hooks, active_hook_markers(Keyword.get(norm_opts, :hooks, %{})))

    {graph, schema} =
      if allow_straddle_throw? do
        {:arity, arity} = Function.info(fun, :arity)

        if length(template_args) != arity do
          raise ArgumentError,
                "expected #{arity} template argument(s) matching function arity, got #{length(template_args)}"
        end

        schema = analyze_template_args(template_args)

        if schema.sym_names == [] do
          build_graph_normalized(fun, template_args, plan_opts)
        else
          build_dynamic_graph_normalized(fun, template_args, schema, plan_opts, true)
        end
      else
        build_graph_normalized(fun, template_args, plan_opts)
      end

    build_plan_from_graph(graph, schema, plan_opts, nil, cache_fallback_spec?)
  end

  @doc false
  @spec fetch_or_compile_defn_plan(term(), list(), function(), keyword()) :: map()
  def fetch_or_compile_defn_plan(key_fun, vars, runtime_fun, opts) do
    norm_opts = normalize_opts!(opts, allow_nx_opts?: true)
    reject_cross_target_for_host_exec!(norm_opts)
    reject_vectorized_in_vars!(vars)
    force? = Keyword.fetch!(norm_opts, :force)
    hooks = Keyword.get(norm_opts, :hooks, %{})
    plan_opts = Keyword.put(norm_opts, :hooks, active_hook_markers(hooks))

    compile_now = fn call_opts ->
      composite_expr = runtime_fun.(vars)
      graph = Graph.from_expr(composite_expr, call_opts)
      build_plan_from_graph(graph, nil, call_opts, nil, true)
    end

    compile_uncached = fn ->
      composite_expr = runtime_fun.(vars)
      graph = Graph.from_expr(composite_expr, plan_opts)

      cond do
        Graph.has_host_callbacks?(graph) ->
          build_plan_from_graph(graph, nil, plan_opts)

        Keyword.fetch!(plan_opts, :device) == :gpu ->
          resolved_cuda_w4_mma =
            Toolchain.cuda_sm80_mma_gpu?(plan_opts) and
              not Toolchain.apple_metal4_mma_gpu?(plan_opts)

          gpu_opts = Keyword.put(plan_opts, :cuda_w4_mma, resolved_cuda_w4_mma)

          case maybe_build_metal4_plan(graph, nil, gpu_opts, nil, false) do
            {:ok, plan} ->
              plan

            :fallback ->
              build_uncached_defn_mojo_plan(graph, gpu_opts, force?)
          end

        true ->
          build_uncached_defn_mojo_plan(graph, plan_opts, force?)
      end
    end

    with {:ok, fun_key} <- jit_fun_key(key_fun),
         {:ok, vars_key} <- build_vars_cache_key(vars) do
      cache_key = {:dfm_defn_plan, fun_key, vars_key, cache_opts_key(plan_opts)}
      forced_marker = {:dfm_defn_forced, cache_key}

      if force? and Coordinator.cache_get(forced_marker) == :miss do
        Coordinator.cache_force_refresh(cache_key, fn ->
          plan = compile_now.(plan_opts)
          Coordinator.cache_put(forced_marker, true)
          {:store, plan}
        end)
      else
        normal_opts = Keyword.put(plan_opts, :force, false)

        Coordinator.cache_fetch_or_store(cache_key, fn ->
          {:store, compile_now.(normal_opts)}
        end)
      end
    else
      _ -> compile_uncached.()
    end
  end

  @spec execute_plan(map(), list(), map()) :: Nx.Container.t()
  def execute_plan(%{schema: schema} = plan, runtime_args, runtime_hooks \\ %{})
      when is_list(runtime_args) do
    {param_tensors, dims_tuple} = extract_and_validate_runtime_args!(schema, runtime_args)
    run_plan_with_params(plan, param_tensors, dims_tuple, runtime_hooks)
  end

  @doc false
  @spec execute_plan_with_dims(map(), tuple(), tuple(), map()) :: Nx.Container.t()
  def execute_plan_with_dims(plan, param_tensors, dims_tuple, runtime_hooks \\ %{})
      when is_tuple(param_tensors) and is_tuple(dims_tuple) do
    run_plan_with_params(plan, param_tensors, dims_tuple, runtime_hooks)
  end

  @doc false
  @spec execute_lazy_params(map(), [(-> Nx.Tensor.t())], map()) :: Nx.Container.t()
  def execute_lazy_params(plan, lazy_params, runtime_hooks \\ %{}) when is_list(lazy_params) do
    param_tensors =
      lazy_params
      |> Enum.map(&eval_lazy_param!/1)
      |> List.to_tuple()

    run_plan_with_params(plan, param_tensors, {}, runtime_hooks)
  end

  @spec compile(function(), list(), keyword()) :: function()
  def compile(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    do_compile(fun, template_args, normalize_opts!(opts))
  end

  @doc false
  @spec compile_internal(function(), list(), keyword()) :: function()
  def compile_internal(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    do_compile(fun, template_args, normalize_opts!(opts, allow_internal?: true))
  end

  @doc false
  @spec to_mojo_internal(function(), list(), keyword()) :: String.t()
  def to_mojo_internal(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    norm_opts = normalize_opts!(opts, allow_internal?: true)
    {graph, _schema} = build_graph_normalized(fun, template_args, norm_opts)
    Codegen.generate(graph, norm_opts)
  end

  defp do_compile(fun, template_args, norm_opts) do
    reject_cross_target_for_host_exec!(norm_opts)
    runtime_hooks = Keyword.get(norm_opts, :hooks, %{})
    {:arity, arity} = Function.info(fun, :arity)
    validate_closure_arity!(arity)
    plan = compile_plan_normalized(fun, template_args, norm_opts)
    wrap_arity(arity, &execute_plan(plan, &1, runtime_hooks))
  end

  @spec jit(function(), keyword()) :: function()
  def jit(fun, opts \\ []) when is_function(fun) and is_list(opts) do
    norm_opts = normalize_opts!(opts, allow_dynamic?: true)
    reject_cross_target_for_host_exec!(norm_opts)
    {:arity, arity} = Function.info(fun, :arity)
    validate_closure_arity!(arity)
    {dyn_specs, compile_opts} = Keyword.pop(norm_opts, :dynamic, [])
    runtime_hooks = Keyword.get(compile_opts, :hooks, %{})
    dyn_map = parse_dynamic_specs!(dyn_specs, arity)
    cache_opts = cache_opts_key(compile_opts)
    fun_key = jit_fun_key(fun)
    force? = Keyword.fetch!(compile_opts, :force)

    force_ref =
      if force? do
        ref = :atomics.new(1, signed: false)
        :atomics.put(ref, 1, 1)
        ref
      else
        nil
      end

    executor = fn runtime_args ->
      # Validate runtime arguments and shape key before consuming the one-shot :force flag.
      shape_key = build_jit_shape_key(runtime_args, dyn_map)
      do_force? = force_ref != nil and :atomics.exchange(force_ref, 1, 0) == 1

      call_opts =
        if do_force?, do: compile_opts, else: Keyword.put(compile_opts, :force, false)

      plan =
        try do
          fetch_or_compile_jit_plan(
            fun,
            fun_key,
            shape_key,
            runtime_args,
            dyn_map,
            call_opts,
            cache_opts,
            do_force?
          )
        rescue
          e ->
            if do_force?, do: :atomics.put(force_ref, 1, 1)
            reraise e, __STACKTRACE__
        catch
          kind, reason ->
            if do_force?, do: :atomics.put(force_ref, 1, 1)
            :erlang.raise(kind, reason, __STACKTRACE__)
        end

      execute_jit_plan(
        plan,
        fun,
        fun_key,
        runtime_args,
        dyn_map,
        call_opts,
        cache_opts,
        do_force?,
        runtime_hooks
      )
    end

    wrap_arity(arity, executor)
  end

  @spec jit_apply(function(), list(), keyword()) :: Nx.Container.t()
  def jit_apply(fun, args, opts \\ [])
      when is_function(fun) and is_list(args) and is_list(opts) do
    do_jit_apply(fun, args, normalize_opts!(opts, allow_dynamic?: true))
  end

  @doc false
  @spec jit_apply_internal(function(), list(), keyword()) :: Nx.Container.t()
  def jit_apply_internal(fun, args, opts \\ [])
      when is_function(fun) and is_list(args) and is_list(opts) do
    do_jit_apply(fun, args, normalize_opts!(opts, allow_dynamic?: true, allow_internal?: true))
  end

  defp do_jit_apply(fun, args, norm_opts) do
    reject_cross_target_for_host_exec!(norm_opts)
    {:arity, arity} = Function.info(fun, :arity)

    if length(args) != arity do
      raise ArgumentError,
            "expected #{arity} argument(s) matching function arity, got #{length(args)}"
    end

    {dyn_specs, compile_opts} = Keyword.pop(norm_opts, :dynamic, [])
    runtime_hooks = Keyword.get(compile_opts, :hooks, %{})
    dyn_map = parse_dynamic_specs!(dyn_specs, arity)
    cache_opts = cache_opts_key(compile_opts)
    fun_key = jit_fun_key(fun)
    force? = Keyword.fetch!(compile_opts, :force)
    shape_key = build_jit_shape_key(args, dyn_map)

    plan =
      fetch_or_compile_jit_plan(
        fun,
        fun_key,
        shape_key,
        args,
        dyn_map,
        compile_opts,
        cache_opts,
        force?
      )

    execute_jit_plan(
      plan,
      fun,
      fun_key,
      args,
      dyn_map,
      compile_opts,
      cache_opts,
      force?,
      runtime_hooks
    )
  end

  defp execute_jit_plan(
         plan,
         fun,
         fun_key,
         runtime_args,
         dyn_map,
         call_opts,
         cache_opts,
         do_force?,
         runtime_hooks
       ) do
    if dyn_map != %{} and Map.get(plan, :domain_guards, []) != [] do
      {param_tensors, dims_tuple} = extract_and_validate_runtime_args!(plan.schema, runtime_args)

      violated =
        Enum.reject(plan.domain_guards, &domain_guard_satisfied?(&1, dims_tuple))

      cond do
        violated == [] ->
          run_plan_with_params(plan, param_tensors, dims_tuple, runtime_hooks)

        Enum.any?(violated, &shape_specialization_guard?/1) ->
          static_key = build_jit_shape_key(runtime_args, %{})

          static_plan =
            fetch_or_compile_jit_plan(
              fun,
              fun_key,
              static_key,
              runtime_args,
              %{},
              call_opts,
              cache_opts,
              do_force?
            )

          execute_plan(static_plan, runtime_args, runtime_hooks)

        true ->
          check_domain_guards!(plan.domain_guards, dims_tuple)
      end
    else
      execute_plan(plan, runtime_args, runtime_hooks)
    end
  end

  ## JIT Caching Helpers

  defp parse_dynamic_specs!(specs, arity) when is_list(specs) do
    Enum.reduce(specs, %{}, fn spec, acc ->
      {arg_idx, path, axis, sym_name} =
        case spec do
          {a, ax, name}
          when is_integer(a) and is_integer(ax) and is_atom(name) and
                 name not in [nil, true, false] ->
            {a, [], ax, name}

          {a, p, ax, name}
          when is_integer(a) and is_list(p) and is_integer(ax) and is_atom(name) and
                 name not in [nil, true, false] ->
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

  defp fetch_or_compile_jit_plan(
         fun,
         fun_key,
         shape_key,
         runtime_args,
         dyn_map,
         compile_opts,
         cache_opts,
         force?
       ) do
    hooks = Keyword.get(compile_opts, :hooks, %{})
    plan_opts = Keyword.put(compile_opts, :hooks, active_hook_markers(hooks))

    allow_fallback? = dyn_map != %{}

    compile_entry = fn template_args, cache_spec? ->
      if allow_fallback? do
        try do
          {:store, compile_plan_normalized(fun, template_args, plan_opts, true, cache_spec?)}
        catch
          :throw, {:dfm_linalg_aspect_straddle, _op, _m, _n} ->
            {:skip, :dfm_linalg_aspect_straddle}
        end
      else
        {:store, compile_plan_normalized(fun, template_args, plan_opts, false, cache_spec?)}
      end
    end

    result =
      with {:ok, fkey} <- fun_key,
           {:ok, norm_shape_key} <- normalize_cache_term(shape_key) do
        cache_key = {:dfm_jit, fkey, norm_shape_key, cache_opts}

        if force? do
          template_args = build_jit_template_args(runtime_args, dyn_map)

          Coordinator.cache_force_refresh(cache_key, fn ->
            compile_entry.(template_args, true)
          end)
        else
          case Coordinator.cache_get(cache_key) do
            {:ok, plan} ->
              plan

            :miss ->
              template_args = build_jit_template_args(runtime_args, dyn_map)

              Coordinator.cache_fetch_or_store(cache_key, fn ->
                compile_entry.(template_args, true)
              end)
          end
        end
      else
        _ ->
          template_args = build_jit_template_args(runtime_args, dyn_map)

          case compile_entry.(template_args, false) do
            {:store, plan} -> plan
            {:skip, reason} -> reason
          end
      end

    case result do
      :dfm_linalg_aspect_straddle when allow_fallback? ->
        static_key = build_jit_shape_key(runtime_args, %{})

        fetch_or_compile_jit_plan(
          fun,
          fun_key,
          static_key,
          runtime_args,
          %{},
          compile_opts,
          cache_opts,
          force?
        )

      plan ->
        plan
    end
  end

  defp jit_fun_key(term), do: jit_fun_key(term, 0)

  defp jit_fun_key(_term, depth) when depth > @max_cache_term_depth, do: :uncacheable

  defp jit_fun_key(fun, depth) when is_function(fun) do
    info = Function.info(fun)

    case info[:type] do
      :external ->
        mod = info[:module]
        {:ok, {:ext, mod, info[:name], info[:arity], module_md5(mod)}}

      :local ->
        env = info[:env] || []

        case normalize_cache_term(env, depth + 1) do
          {:ok, norm_env} ->
            mod = info[:module]
            env_hash = :crypto.hash(:sha256, :erlang.term_to_binary(norm_env))

            {:ok,
             {:loc, mod, info[:name], info[:arity], info[:uniq], info[:index], module_md5(mod),
              env_hash}}

          :uncacheable ->
            :uncacheable
        end
    end
  end

  defp jit_fun_key(other, depth) do
    case normalize_cache_term(other, depth + 1) do
      {:ok, norm} -> {:ok, {:key, norm}}
      :uncacheable -> :uncacheable
    end
  end

  defp module_md5(mod) when is_atom(mod) do
    try do
      mod.module_info(:md5)
    rescue
      UndefinedFunctionError -> nil
    end
  end

  # Normalizes cache key terms without size caps (large binaries and host tensors are hashed;
  # template tensors are keyed by shape/type/names; pids, ports, and refs remain uncacheable).
  defp normalize_cache_term(term), do: normalize_cache_term(term, 0)

  defp normalize_cache_term(_term, depth) when depth > @max_cache_term_depth, do: :uncacheable

  # Encode IEEE-754 floats as 64-bit bit-patterns so 0.0 and -0.0 never collide on OTP 25/26.
  defp normalize_cache_term(term, _depth) when is_float(term) do
    {:ok, {:__dfm_f64__, <<term::float-64>>}}
  end

  defp normalize_cache_term(term, _depth) when is_integer(term) or is_atom(term), do: {:ok, term}

  defp normalize_cache_term(bin, _depth) when is_binary(bin) do
    if byte_size(bin) <= 64 do
      {:ok, bin}
    else
      {:ok, {:__dfm_bin_sha__, byte_size(bin), :crypto.hash(:sha256, bin)}}
    end
  end

  defp normalize_cache_term(list, depth) when is_list(list) do
    normalize_cache_list(list, depth + 1, [])
  end

  defp normalize_cache_term(tuple, depth) when is_tuple(tuple) do
    case normalize_cache_list(Tuple.to_list(tuple), depth + 1, []) do
      {:ok, list} -> {:ok, List.to_tuple(list)}
      :uncacheable -> :uncacheable
    end
  end

  defp normalize_cache_term(%Nx.Tensor{data: %Nx.TemplateBackend{}} = t, _depth) do
    {:ok, {:__dfm_template__, t.shape, t.type, t.names, t.vectorized_axes, t.donatable?}}
  end

  defp normalize_cache_term(%Nx.Tensor{data: %Nx.BinaryBackend{state: bin}} = t, _depth)
       when is_binary(bin) do
    {:ok,
     {:__dfm_host_tensor__, t.shape, t.type, t.names, t.vectorized_axes,
      :crypto.hash(:sha256, bin)}}
  end

  defp normalize_cache_term(%Nx.Tensor{data: %Backend{device: :cpu, ref: bin}} = t, _depth)
       when is_binary(bin) do
    {:ok,
     {:__dfm_host_tensor__, t.shape, t.type, t.names, t.vectorized_axes,
      :crypto.hash(:sha256, bin)}}
  end

  defp normalize_cache_term(%Nx.Tensor{}, _depth), do: :uncacheable

  defp normalize_cache_term(fun, depth) when is_function(fun) do
    case jit_fun_key(fun, depth + 1) do
      {:ok, fk} -> {:ok, {:__dfm_fun__, fk}}
      :uncacheable -> :uncacheable
    end
  end

  defp normalize_cache_term(%mod{} = struct, depth) do
    case normalize_cache_term(Map.from_struct(struct), depth + 1) do
      {:ok, fields} -> {:ok, {:__dfm_struct__, mod, fields}}
      :uncacheable -> :uncacheable
    end
  end

  defp normalize_cache_term(map, depth) when is_map(map) do
    map
    |> Enum.sort_by(&elem(&1, 0))
    |> Enum.reduce_while({:ok, []}, fn {k, v}, {:ok, acc} ->
      with {:ok, nk} <- normalize_cache_term(k, depth + 1),
           {:ok, nv} <- normalize_cache_term(v, depth + 1) do
        {:cont, {:ok, [{nk, nv} | acc]}}
      else
        :uncacheable -> {:halt, :uncacheable}
      end
    end)
    |> case do
      {:ok, rev} -> {:ok, {:__dfm_map__, Enum.reverse(rev)}}
      :uncacheable -> :uncacheable
    end
  end

  defp normalize_cache_term(_other, _depth), do: :uncacheable

  defp normalize_cache_list([], _depth, acc), do: {:ok, Enum.reverse(acc)}

  defp normalize_cache_list([head | tail], depth, acc) do
    case normalize_cache_term(head, depth) do
      {:ok, norm} -> normalize_cache_list(tail, depth, [norm | acc])
      :uncacheable -> :uncacheable
    end
  end

  defp normalize_cache_list(_improper_tail, _depth, _acc), do: :uncacheable

  defp build_vars_cache_key(vars) do
    vars
    |> Enum.map(&extract_var_key/1)
    |> normalize_cache_term()
  end

  defp extract_var_key(%Nx.Tensor{} = t) do
    {:t, t.shape, t.type, t.names, t.vectorized_axes, t.donatable?}
  end

  defp extract_var_key(num) when is_number(num) or is_struct(num, Complex) do
    t = Nx.to_tensor(num)
    {:t, t.shape, t.type, t.names, t.vectorized_axes, false}
  end

  defp extract_var_key(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.map(&extract_var_key/1) |> List.to_tuple()
  end

  defp extract_var_key(map) when is_map(map) and not is_struct(map) do
    entries =
      map
      |> Map.keys()
      |> Enum.sort()
      |> Enum.map(fn k -> {k, extract_var_key(Map.fetch!(map, k))} end)

    {:__dfm_map__, entries}
  end

  defp extract_var_key(%_mod{} = struct) do
    case Nx.Container.impl_for(struct) do
      nil ->
        {:static_arg, struct}

      _impl ->
        {skeleton, {_, leaves_rev}} =
          Nx.Container.traverse(struct, {0, []}, fn el, {i, acc} ->
            {{:__dfm_leaf__, i}, {i + 1, [extract_var_key(el) | acc]}}
          end)

        {:container_struct, skeleton, Enum.reverse(leaves_rev)}
    end
  end

  defp extract_var_key(other), do: {:static_arg, other}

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
    reject_vectorized!(t)
    loc = {arg_idx, path}

    case Map.get(dyn_map, loc) do
      nil ->
        {{:t, t.shape, t.type, t.names, t.vectorized_axes, t.donatable?}, seen}

      axis_specs ->
        {{:d, apply_dyn_axes!(t.shape, axis_specs, arg_idx, path), t.type, t.names,
          t.vectorized_axes, t.donatable?}, MapSet.put(seen, loc)}
    end
  end

  defp extract_key_node(num, arg_idx, path, dyn_map, seen)
       when is_number(num) or is_struct(num, Complex) do
    if Map.has_key?(dyn_map, {arg_idx, path}) do
      raise ArgumentError, "cannot mark scalar argument #{arg_idx} at #{inspect(path)} as dynamic"
    end

    t = Nx.to_tensor(num)
    {{:t, t.shape, t.type, t.names, t.vectorized_axes, false}, seen}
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

    {{:__dfm_map__, Enum.reverse(list_rev)}, seen}
  end

  # Generic struct cache key: replacing container leaves with positional sentinels automatically
  # preserves all non-container struct config fields while stripping tensor payloads.
  defp extract_key_node(%_mod{} = struct, arg_idx, path, dyn_map, seen) do
    reject_lazy_only_container!(struct)

    case Nx.Container.impl_for(struct) do
      nil ->
        if Map.has_key?(dyn_map, {arg_idx, path}) do
          raise ArgumentError,
                "cannot mark non-container struct at argument #{arg_idx} path #{inspect(path)} as dynamic"
        end

        {{:static_arg, struct}, seen}

      _impl ->
        {skeleton, {_, leaves_rev, seen}} =
          Nx.Container.traverse(struct, {0, [], seen}, fn el, {i, acc, s} ->
            {k, s} = extract_key_node(el, arg_idx, path ++ [i], dyn_map, s)
            {{:__dfm_leaf__, i}, {i + 1, [k | acc], s}}
          end)

        {{:container_struct, skeleton, Enum.reverse(leaves_rev)}, seen}
    end
  end

  defp extract_key_node(other, arg_idx, path, dyn_map, seen) do
    if Map.has_key?(dyn_map, {arg_idx, path}) do
      raise ArgumentError,
            "cannot mark non-tensor argument #{arg_idx} at #{inspect(path)} as dynamic"
    end

    {{:static_arg, other}, seen}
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
    reject_vectorized!(t)

    case Map.get(dyn_map, {arg_idx, path}) do
      nil ->
        Nx.to_template(t)

      axis_specs ->
        sym_shape = apply_dyn_axes!(t.shape, axis_specs, arg_idx, path)

        opts =
          if(Enum.any?(t.names, &(&1 != nil)), do: [names: t.names], else: []) ++
            if(t.donatable?, do: [donatable?: true], else: [])

        DynamicTemplate.new(sym_shape, t.type, opts)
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
    reject_lazy_only_container!(struct)

    case Nx.Container.impl_for(struct) do
      nil ->
        struct

      _impl ->
        {res, _} =
          Nx.Container.traverse(struct, 0, fn el, i ->
            {build_template_node(el, arg_idx, path ++ [i], dyn_map), i + 1}
          end)

        res
    end
  end

  defp build_template_node(other, _arg_idx, _path, _dyn_map), do: other

  defp apply_dyn_axes!(shape, axis_specs, arg_idx, path) do
    rank = tuple_size(shape)

    Enum.reduce(axis_specs, shape, fn {raw_ax, sym_name}, acc ->
      ax = if raw_ax < 0, do: rank + raw_ax, else: raw_ax

      if ax < 0 or ax >= rank do
        raise ArgumentError,
              "invalid :dynamic axis #{raw_ax} for rank-#{rank} tensor at arg #{arg_idx} path #{inspect(path)}"
      end

      put_elem(acc, ax, sym_name)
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
          traverse_template_leaf(arg, acc, &record_leaf_spec/2)
        end
      end)

    sym_names = Enum.reverse(state.sym_names_rev)
    param_specs = Enum.reverse(state.param_specs_rev)

    param_sym_shapes =
      Map.new(param_specs, fn spec ->
        sym_shape =
          spec.axes
          |> Enum.map(fn
            name when is_atom(name) -> SymDim.sym(Map.fetch!(state.sym_index, name))
            d when is_integer(d) -> d
          end)
          |> List.to_tuple()

        {spec.param_idx, sym_shape}
      end)

    stripped_template_args = Enum.map(template_args, &strip_template_payloads/1)

    %{
      template_args: stripped_template_args,
      input_skeleton: Enum.map(stripped_template_args, &compile_arg_skeleton/1),
      sym_names: sym_names,
      sym_index: state.sym_index,
      static_dims: state.static_dims,
      param_specs: param_specs,
      param_count: length(param_specs),
      param_sym_shapes: param_sym_shapes
    }
  end

  defp compile_arg_skeleton(tmpl) do
    if non_container_arg?(tmpl) do
      {:static_arg, tmpl}
    else
      compile_container_skeleton(tmpl)
    end
  end

  defp compile_container_skeleton(%DynamicTemplate{} = dt), do: {:dyn_leaf, dt}
  defp compile_container_skeleton(%Nx.Tensor{} = t), do: {:tensor_leaf, t}

  defp compile_container_skeleton(t_tuple) when is_tuple(t_tuple) do
    child_skels = t_tuple |> Tuple.to_list() |> Enum.map(&compile_container_skeleton/1)
    {:tuple, tuple_size(t_tuple), child_skels, t_tuple}
  end

  defp compile_container_skeleton(t_map) when is_map(t_map) and not is_struct(t_map) do
    entries =
      t_map
      |> Map.keys()
      |> Enum.sort()
      |> Enum.map(fn k -> {k, compile_container_skeleton(Map.fetch!(t_map, k))} end)

    {:map, map_size(t_map), entries, t_map}
  end

  defp compile_container_skeleton(
         %QuantizedWeight{
           packed: p,
           scales: s,
           biases: nil,
           shape: sh,
           bits: bits,
           group_size: gs,
           mode: mode,
           type: type
         } = t_qw
       ) do
    t_skel = %{t_qw | packed: {:__dfm_leaf__, 0}, scales: {:__dfm_leaf__, 1}}

    {:quantized_weight_sym, sh, bits, gs, mode, type, compile_container_skeleton(p),
     compile_container_skeleton(s), t_skel, t_qw}
  end

  defp compile_container_skeleton(
         %QuantizedWeight{
           packed: p,
           scales: s,
           biases: b,
           shape: sh,
           bits: bits,
           group_size: gs,
           mode: mode,
           type: type
         } = t_qw
       ) do
    t_skel = %{
      t_qw
      | packed: {:__dfm_leaf__, 0},
        scales: {:__dfm_leaf__, 1},
        biases: {:__dfm_leaf__, 2}
    }

    {:quantized_weight_aff, sh, bits, gs, mode, type, compile_container_skeleton(p),
     compile_container_skeleton(s), compile_container_skeleton(b), t_skel, t_qw}
  end

  defp compile_container_skeleton(%mod{} = t_struct) do
    reject_lazy_only_container!(t_struct)

    case Nx.Container.impl_for(t_struct) do
      nil ->
        {:static_struct, mod, t_struct}

      _impl ->
        {t_skel, {_, t_leaves_rev}} =
          Nx.Container.traverse(t_struct, {0, []}, fn el, {i, list} ->
            {{:__dfm_leaf__, i}, {i + 1, [el | list]}}
          end)

        child_skels =
          t_leaves_rev
          |> Enum.reverse()
          |> Enum.map(&compile_container_skeleton/1)

        {:container_struct, mod, t_skel, child_skels, t_struct}
    end
  end

  defp compile_container_skeleton(tmpl) when is_atom(tmpl) or is_binary(tmpl),
    do: {:static_literal, tmpl}

  defp compile_container_skeleton(other), do: {:other, other}

  defp strip_template_payloads(%DynamicTemplate{} = dt), do: dt

  defp strip_template_payloads(%Nx.Tensor{} = t) do
    t |> reject_vectorized!() |> Nx.to_template()
  end

  defp strip_template_payloads(num) when is_number(num) or is_struct(num, Complex) do
    num |> Nx.to_tensor() |> Nx.to_template()
  end

  defp strip_template_payloads(arg) when is_list(arg) or is_function(arg), do: arg

  defp strip_template_payloads(tuple) when is_tuple(tuple) do
    if tuple_size(tuple) > 0 and is_function(elem(tuple, 0)) do
      tuple
    else
      tuple |> Tuple.to_list() |> Enum.map(&strip_template_payloads/1) |> List.to_tuple()
    end
  end

  defp strip_template_payloads(map) when is_map(map) and not is_struct(map) do
    Map.new(map, fn {k, v} -> {k, strip_template_payloads(v)} end)
  end

  defp strip_template_payloads(%_mod{} = struct) do
    reject_lazy_only_container!(struct)

    case Nx.Container.impl_for(struct) do
      nil ->
        struct

      _impl ->
        {stripped, :ok} =
          Nx.Container.traverse(struct, :ok, fn el, :ok ->
            {strip_template_payloads(el), :ok}
          end)

        stripped
    end
  end

  defp strip_template_payloads(other), do: other

  defp reject_vectorized!(%Nx.Tensor{vectorized_axes: []} = t), do: t

  defp reject_vectorized!(%Nx.Tensor{vectorized_axes: axes}) do
    raise ArgumentError,
          "DarkFlameMaster does not support vectorized tensors (got vectorized_axes: #{inspect(axes)}); " <>
            "call Nx.devectorize/1 first"
  end

  defp reject_vectorized_in_vars!(vars) when is_list(vars) do
    Enum.each(vars, &reject_vectorized_node!/1)
  end

  defp reject_vectorized_node!(%Nx.Tensor{} = t), do: reject_vectorized!(t)

  defp reject_vectorized_node!(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.each(&reject_vectorized_node!/1)
  end

  defp reject_vectorized_node!(map) when is_map(map) and not is_struct(map) do
    Enum.each(map, fn {_k, v} -> reject_vectorized_node!(v) end)
  end

  defp reject_vectorized_node!(%_mod{} = struct) do
    case Nx.Container.impl_for(struct) do
      nil ->
        :ok

      _impl ->
        Nx.Container.reduce(struct, :ok, fn el, :ok ->
          reject_vectorized_node!(el)
          :ok
        end)
    end
  end

  defp reject_vectorized_node!(_other), do: :ok

  defp reject_lazy_only_container!(%mod{} = struct) do
    if Nx.Container.impl_for(struct) == nil do
      case Nx.LazyContainer.impl_for(struct) do
        Nx.LazyContainer.Any ->
          :ok

        _custom_lazy_impl ->
          raise ArgumentError,
                "struct #{inspect(mod)} implements Nx.LazyContainer without Nx.Container; " <>
                  "materialize it before passing to DarkFlameMaster.compile/3 or DarkFlameMaster.jit/2"
      end
    end

    :ok
  end

  defp validate_closure_arity!(arity) when is_integer(arity) and arity >= 0 and arity <= 254,
    do: :ok

  defp validate_closure_arity!(arity) do
    raise ArgumentError,
          "DarkFlameMaster supports functions up to arity 254 (BEAM closure limit), got arity #{arity}"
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
    if is_struct(container), do: reject_lazy_only_container!(container)

    case Nx.Container.impl_for(container) do
      nil ->
        acc

      _impl ->
        Nx.Container.reduce(container, acc, fn elem, a ->
          traverse_template_leaf(elem, a, fun)
        end)
    end
  end

  defp record_leaf_spec(
         %DynamicTemplate{shape: shape, type: type, names: names, donatable?: donatable?},
         st
       ) do
    axes = Tuple.to_list(shape)
    expected_names = names || List.duplicate(nil, tuple_size(shape))

    {sym_names_rev, sym_index, static_dims} =
      Enum.reduce(axes, {st.sym_names_rev, st.sym_index, st.static_dims}, fn
        name, {names_acc, idx_map, sdims} when is_atom(name) ->
          if Map.has_key?(idx_map, name) do
            {names_acc, idx_map, sdims}
          else
            idx = map_size(idx_map)
            {[name | names_acc], Map.put(idx_map, name, idx), sdims}
          end

        d, {names_acc, idx_map, sdims} when is_integer(d) ->
          {names_acc, idx_map, MapSet.put(sdims, d)}
      end)

    spec = %{
      param_idx: st.next_param_idx,
      axes: axes,
      rank: tuple_size(shape),
      static_shape: if(Enum.all?(axes, &is_integer/1), do: shape, else: nil),
      type: type,
      names: expected_names,
      donatable?: donatable?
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
    reject_vectorized!(t)
    axes = Tuple.to_list(t.shape)
    static_dims = Enum.reduce(axes, st.static_dims, &MapSet.put(&2, &1))

    spec = %{
      param_idx: st.next_param_idx,
      axes: axes,
      rank: tuple_size(t.shape),
      static_shape: t.shape,
      type: t.type,
      names: t.names,
      donatable?: Map.get(t, :donatable?, false)
    }

    %{
      st
      | static_dims: static_dims,
        param_specs_rev: [spec | st.param_specs_rev],
        next_param_idx: st.next_param_idx + 1
    }
  end

  defp record_leaf_spec(num, st) when is_number(num) or is_struct(num, Complex) do
    record_leaf_spec(Nx.to_tensor(num), st)
  end

  defp instantiate_template_args(template_args, bindings) do
    Enum.map(template_args, fn arg ->
      if non_container_arg?(arg), do: arg, else: instantiate_container(arg, bindings)
    end)
  end

  defp instantiate_container(%DynamicTemplate{} = dt, bindings),
    do: DynamicTemplate.instantiate(dt, bindings)

  defp instantiate_container(%Nx.Tensor{} = t, _bindings),
    do: t |> reject_vectorized!() |> Nx.to_template()

  defp instantiate_container(num, _bindings) when is_number(num) or is_struct(num, Complex),
    do: num |> Nx.to_tensor() |> Nx.to_template()

  defp instantiate_container(container, bindings) do
    if is_struct(container), do: reject_lazy_only_container!(container)

    case Nx.Container.impl_for(container) do
      nil ->
        container

      _impl ->
        {inst, :ok} =
          Nx.Container.traverse(container, :ok, fn elem, :ok ->
            {instantiate_container(elem, bindings), :ok}
          end)

        inst
    end
  end

  ## Probe Point Generation & Tracing

  defp trace_probe_dags(fun, template_args, schema, opts, monotone_start) do
    sym_names = schema.sym_names
    k = length(sym_names)
    forbidden = schema.static_dims
    monotone? = is_integer(monotone_start)

    {p_base, p_vars, used} =
      if monotone? do
        build_base_and_var_points_monotone(k, forbidden, monotone_start)
      else
        build_base_and_var_points(k, forbidden)
      end

    base_and_var_points = [p_base | p_vars]

    base_and_var_dags =
      Enum.map(base_and_var_points, fn pt ->
        trace_one_point(fun, template_args, sym_names, pt, opts)
      end)

    max_probe_val =
      base_and_var_points
      |> Enum.flat_map(&Tuple.to_list/1)
      |> Enum.max(fn -> @probe_base_start end)

    {p_check, dag_check, rejected_probes} =
      trace_check_point(
        fun,
        template_args,
        sym_names,
        k,
        max_probe_val,
        used,
        opts,
        monotone?
      )

    {base_and_var_points ++ [p_check], base_and_var_dags ++ [dag_check], rejected_probes}
  end

  defp build_base_and_var_points_monotone(k, forbidden, start) do
    # Strictly monotone coordinates above `start` so d_0 < d_1 < ... < d_{k-1} across all probes
    # and all probes stay strictly above the straddle bound `start`.
    {base_vals_rev, used, _prev} =
      Enum.reduce(0..(k - 1)//1, {[], forbidden, nil}, fn i, {vals, used_set, prev} ->
        parity = rem(i, 2)
        target = if prev == nil, do: start, else: prev + 14
        v = next_candidate(target, parity, used_set)
        {[v | vals], MapSet.put(used_set, v), v}
      end)

    base_list = Enum.reverse(base_vals_rev)
    p_base = List.to_tuple(base_list)

    {var_points_rev, used} =
      Enum.reduce(0..(k - 1)//1, {[], used}, fn i, {pts, used_set} ->
        base_i = Enum.at(base_list, i)
        opp_parity = 1 - rem(base_i, 2)
        v = next_candidate(base_i + 7, opp_parity, used_set)
        pt = List.to_tuple(List.replace_at(base_list, i, v))
        {[pt | pts], MapSet.put(used_set, v)}
      end)

    {p_base, Enum.reverse(var_points_rev), used}
  end

  defp build_base_and_var_points(k, forbidden) do
    # Pairwise-distinct, mixed-parity Vandermonde probe coordinates avoiding all static dims.
    {base_vals_rev, used} =
      Enum.reduce(0..(k - 1)//1, {[], forbidden}, fn i, {vals, used_set} ->
        parity = rem(i, 2)
        v = next_candidate(@probe_base_start + i * @probe_base_step, parity, used_set)
        {[v | vals], MapSet.put(used_set, v)}
      end)

    base_list = Enum.reverse(base_vals_rev)
    p_base = List.to_tuple(base_list)

    {var_points_rev, used} =
      Enum.reduce(0..(k - 1)//1, {[], used}, fn i, {pts, used_set} ->
        base_i = Enum.at(base_list, i)
        opp_parity = 1 - rem(base_i, 2)
        v = next_candidate(base_i + @probe_var_step, opp_parity, used_set)
        pt = List.to_tuple(List.replace_at(base_list, i, v))
        {[pt | pts], MapSet.put(used_set, v)}
      end)

    {p_base, Enum.reverse(var_points_rev), used}
  end

  defp trace_check_point(
         fun,
         template_args,
         sym_names,
         k,
         max_probe_val,
         used,
         opts,
         monotone?
       ) do
    large_start = max(@probe_large_start, max_probe_val + 1)
    step = if monotone?, do: 14, else: @probe_large_step
    p_large = build_distinct_point(k, large_start, step, used, monotone?)

    try do
      dag = trace_one_point(fun, template_args, sym_names, p_large, opts)
      {p_large, dag, []}
    rescue
      e in ArgumentError ->
        orig_st = __STACKTRACE__

        retry_smaller_check_probes(
          fun,
          template_args,
          sym_names,
          k,
          max_probe_val,
          used,
          opts,
          monotone?,
          p_large,
          e,
          orig_st
        )
    end
  end

  defp retry_smaller_check_probes(
         fun,
         template_args,
         sym_names,
         k,
         max_probe_val,
         used,
         opts,
         monotone?,
         p_large,
         orig_err,
         orig_st
       ) do
    mid_start = max(@probe_mid_start, max_probe_val + 1)
    near_start = max_probe_val + @probe_near_offset
    mid_step = if monotone?, do: 14, else: @probe_large_step
    near_step = if monotone?, do: 14, else: @probe_near_step

    candidates =
      if mid_start < elem(p_large, 0) do
        [
          build_distinct_point(k, mid_start, mid_step, used, monotone?),
          build_distinct_point(k, near_start, near_step, used, monotone?)
        ]
      else
        [build_distinct_point(k, near_start, near_step, used, monotone?)]
      end

    Enum.reduce_while(candidates, {[{p_large, orig_err, orig_st}], nil}, fn pt, {rejected, _} ->
      try do
        dag = trace_one_point(fun, template_args, sym_names, pt, opts)
        {:halt, {:ok, pt, dag, Enum.reverse(rejected)}}
      rescue
        e in ArgumentError ->
          {:cont, {[{pt, e, __STACKTRACE__} | rejected], nil}}
      end
    end)
    |> case do
      {:ok, pt, dag, rejected} -> {pt, dag, rejected}
      _ -> reraise orig_err, orig_st
    end
  end

  # Only accept a smaller fallback check probe if the symbolic DAG's proven domain guards
  # actually reject every larger probe that failed; otherwise reraise the original error so
  # unmodeled host-Elixir size checks are never silently skipped.
  defp verify_rejected_probes!([], _domain_guards), do: :ok

  defp verify_rejected_probes!(rejected_probes, domain_guards) do
    Enum.each(rejected_probes, fn {pt, orig_err, orig_st} ->
      unless domain_guards_reject_point?(domain_guards, pt) do
        reraise orig_err, orig_st
      end
    end)
  end

  defp domain_guards_reject_point?(guards, dims_tuple) do
    Enum.any?(guards, fn guard -> not domain_guard_satisfied?(guard, dims_tuple) end)
  end

  defp build_distinct_point(k, start, step, used, false) do
    {vals_rev, _} =
      Enum.reduce(0..(k - 1)//1, {[], used}, fn i, {acc, used_set} ->
        parity = rem(i + 1, 2)
        v = next_candidate(start + i * step, parity, used_set)
        {[v | acc], MapSet.put(used_set, v)}
      end)

    vals_rev |> Enum.reverse() |> List.to_tuple()
  end

  defp build_distinct_point(k, start, step, used, true) do
    {vals_rev, _, _} =
      Enum.reduce(0..(k - 1)//1, {[], used, nil}, fn i, {acc, used_set, prev} ->
        parity = rem(i + 1, 2)
        target = if prev == nil, do: start, else: prev + step
        v = next_candidate(target, parity, used_set)
        {[v | acc], MapSet.put(used_set, v), v}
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

  ## Symbolic Shape Unification

  defp unify_dags([dag_base | rest_dags] = dags, points, schema) do
    check_probe_linalg_aspect_straddle!(dags)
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

  defp check_probe_linalg_aspect_straddle!(dags) do
    per_dag = Enum.map(dags, &collect_probe_linalg_aspects/1)

    case per_dag do
      [first | rest] when first != [] ->
        min_len = Enum.min(Enum.map(per_dag, &length/1))

        if min_len > 0 do
          Enum.each(0..(min_len - 1)//1, fn idx ->
            entries = Enum.map([first | rest], &Enum.at(&1, idx))
            {op, _, _} = hd(entries)

            if Enum.all?(entries, fn {e_op, _, _} -> e_op == op end) do
              diffs = Enum.map(entries, fn {_, m, n} -> m - n end)

              if Enum.any?(diffs, &(&1 > 0)) and Enum.any?(diffs, &(&1 < 0)) do
                {m_bound, n_bound} = infer_straddle_const_bounds(entries)
                throw({:dfm_linalg_aspect_straddle, op, m_bound, n_bound})
              end
            end
          end)
        end

      _ ->
        :ok
    end
  end

  defp infer_straddle_const_bounds(entries) do
    ms = Enum.map(entries, &elem(&1, 1))
    ns = Enum.map(entries, &elem(&1, 2))

    m_bound =
      case Enum.uniq(ms) do
        [c] -> c
        _ -> 0
      end

    n_bound =
      case Enum.uniq(ns) do
        [c] -> c
        _ -> 0
      end

    {m_bound, n_bound}
  end

  defp collect_probe_linalg_aspects(dag) do
    collect_order_linalg_aspects(dag.order, dag.nodes)
  end

  defp collect_order_linalg_aspects(order, nodes) do
    Enum.flat_map(order, fn nid ->
      node = Map.fetch!(nodes, nid)

      case node.op do
        op when op in [:qr, :svd] ->
          if Map.get(node, :output_index, 0) == 0 and
               (op == :svd or Map.get(node, :mode, :reduced) == :reduced) do
            [in_id] = node.args
            in_shape = Map.fetch!(nodes, in_id).shape
            rank = tuple_size(in_shape)

            if rank >= 2 do
              [{op, elem(in_shape, rank - 2), elem(in_shape, rank - 1)}]
            else
              []
            end
          else
            []
          end

        :cond when node.output_index == 0 ->
          subs =
            Enum.flat_map(node.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++
              [node.else_sub]

          Enum.flat_map(subs, &collect_order_linalg_aspects(&1.order, nodes))

        :while when node.output_index == 0 ->
          Enum.flat_map(
            [node.cond_sub, node.body_sub],
            &collect_order_linalg_aspects(&1.order, nodes)
          )

        _ ->
          []
      end
    end)
  end

  defp verify_structural_equivalence!(dag_base, rest_dags) do
    output_id_set = MapSet.new(dag_base.output_ids)
    base_output_sig = template_structure_signature(dag_base.output_template)

    Enum.each(rest_dags, fn dag ->
      if dag.order != dag_base.order or dag.output_ids != dag_base.output_ids or
           length(dag.inputs) != length(dag_base.inputs) or
           template_structure_signature(dag.output_template) !== base_output_sig do
        raise ArgumentError,
              "dynamic compilation failed: computation graph structure changed across probe shapes " <>
                "(host Elixir control flow such as if/case/cond cannot depend on dynamic dimensions)"
      end

      verify_order_equivalence!(dag_base.order, dag_base, dag, output_id_set)

      Enum.zip(dag_base.inputs, dag.inputs)
      |> Enum.each(fn {ib, io} ->
        if ib.kind != io.kind or ib.param_idx != io.param_idx or ib.type != io.type or
             Map.get(ib, :donatable?, false) != Map.get(io, :donatable?, false) do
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
         sb.imports != so.imports do
      raise ArgumentError,
            "dynamic compilation failed: custom Mojo kernel source varies across dynamic probe shapes; " <>
              "pass runtime dimensions via :dynamic_args instead of string interpolation"
    end

    if is_nil(sb.grid_dim) != is_nil(so.grid_dim) or
         is_nil(sb.block_dim) != is_nil(so.block_dim) or
         is_nil(sb.shared_mem_bytes) != is_nil(so.shared_mem_bytes) or
         sb.scalar_count != so.scalar_count or sb.scalar_types != so.scalar_types or
         sb.in_place != so.in_place or sb.zero_outputs != so.zero_outputs do
      raise ArgumentError,
            "dynamic compilation failed: custom Mojo kernel static attributes " <>
              "(:grid_dim/:block_dim/:shared_mem_bytes presence, :scalars, :in_place, or :zero_outputs) varied across probe shapes"
    end

    if length(sb.dynamic_args) != length(so.dynamic_args) do
      raise ArgumentError,
            "dynamic compilation failed: custom Mojo kernel :dynamic_args arity changed across probe shapes"
    end
  end

  defp verify_static_node_attrs!(%{op: :io_call} = nb, %{op: :io_call} = no) do
    if nb.callback_spec !== no.callback_spec or
         template_structure_signature(nb.in_template) !==
           template_structure_signature(no.in_template) do
      raise ArgumentError,
            "dynamic compilation failed: io_call callback or input container structure changed across probe shapes"
    end
  end

  defp verify_static_node_attrs!(%{op: :runtime_call} = nb, %{op: :runtime_call} = no) do
    if nb.callback !== no.callback or nb.rc_opts !== no.rc_opts or
         template_structure_signature(nb.in_template) !==
           template_structure_signature(no.in_template) or
         template_structure_signature(nb.out_template) !==
           template_structure_signature(no.out_template) do
      raise ArgumentError,
            "dynamic compilation failed: runtime_call callback, options, or container structure changed across probe shapes"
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
          :param_idx,
          :bits,
          :group_size,
          :mode,
          :x_mode,
          :sorted_indices,
          :scan_op,
          :reverse
        ] do
      if Map.get(nb, key) !== Map.get(no, key) do
        raise ArgumentError,
              "dynamic compilation failed: attribute #{inspect(key)} changed across probe shapes " <>
                "(#{inspect(Map.get(nb, key))} vs #{inspect(Map.get(no, key))})"
      end
    end
  end

  defp template_structure_signature(template) do
    {sig, _} =
      Composite.traverse(template, 0, fn %Nx.Tensor{type: t, shape: sh, names: ns}, idx ->
        {{:dfm_leaf, idx, t, tuple_size(sh), ns}, idx + 1}
      end)

    sig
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

      op
      when op in [:window_scatter_max, :window_scatter_min, :sort, :argsort, :cumulative_scan] ->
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

      op when op in [:qr, :svd] ->
        [in_id] = base.args
        in_shape = Map.fetch!(sym_nodes, in_id).shape
        rank = tuple_size(in_shape)

        reduced_aspect? =
          rank >= 2 and (op == :svd or Map.get(base, :mode, :reduced) == :reduced)

        if reduced_aspect? do
          m = elem(in_shape, rank - 2)
          n = elem(in_shape, rank - 1)

          if linalg_aspect_straddles?(m, n, points) do
            throw({:dfm_linalg_aspect_straddle, op, m, n})
          end
        end

        out_shape = solve_shape_axes!(probe_nodes, points, op)

        aspect_guards =
          if reduced_aspect? and Map.get(base, :output_index, 0) == 0 do
            m = elem(in_shape, rank - 2)
            n = elem(in_shape, rank - 1)
            label = if op == :svd, do: "SVD", else: "QR reduced"
            linalg_aspect_guards(m, n, points, label)
          else
            []
          end

        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape) ++ aspect_guards}

      op
      when op in [
             :eigh,
             :cholesky,
             :lu,
             :solve,
             :determinant,
             :top_k,
             :quant_quantize,
             :quant_dequantize
           ] ->
        out_shape = solve_shape_axes!(probe_nodes, points, op)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}

      :quant_matmul ->
        out_shape = solve_shape_axes!(probe_nodes, points, :quant_matmul)
        [x_id | _] = base.args
        x_shape = Map.fetch!(sym_nodes, x_id).shape
        k_dim = elem(x_shape, tuple_size(x_shape) - 1)
        n_dim = elem(out_shape, tuple_size(out_shape) - 1)
        {%{base | shape: out_shape, n: n_dim, k: k_dim}, axis_nonneg_guards(out_shape)}

      :gather_quant_matmul ->
        out_shape = solve_shape_axes!(probe_nodes, points, :gather_quant_matmul)
        [x_id, _packed_id, scales_id, rhs_id | _] = base.args
        x_shape = Map.fetch!(sym_nodes, x_id).shape
        scales_shape = Map.fetch!(sym_nodes, scales_id).shape
        rhs_shape = Map.fetch!(sym_nodes, rhs_id).shape
        e_dim = elem(scales_shape, 0)
        n_dim = elem(out_shape, tuple_size(out_shape) - 1)
        k_dim = elem(x_shape, tuple_size(x_shape) - 1)

        m_lhs =
          x_shape
          |> Tuple.to_list()
          |> Enum.drop(-1)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        t_dim =
          case base.x_mode do
            :broadcast_t -> elem(rhs_shape, tuple_size(rhs_shape) - 1)
            _ -> 1
          end

        {%{base | shape: out_shape, e: e_dim, n: n_dim, k: k_dim, m_lhs: m_lhs, t_dim: t_dim},
         axis_nonneg_guards(out_shape)}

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
        [tid, slid | _] = base.args
        sym_shape = Map.fetch!(sym_nodes, tid).shape
        slice_shape = Map.fetch!(sym_nodes, slid).shape
        rank = length(base.starts)

        unified_starts =
          Enum.map(0..(rank - 1)//1, fn ax ->
            case Enum.at(base.starts, ax) do
              {:static, _} ->
                start_vals =
                  Enum.map(probe_nodes, fn pn ->
                    case Enum.at(pn.starts, ax) do
                      {:static, v} ->
                        v

                      other ->
                        raise ArgumentError,
                              "dynamic compilation failed: put_slice start variant on axis #{ax} changed across probe shapes (expected {:static, _}, got #{inspect(other)})"
                    end
                  end)

                {:static,
                 solve_int_or_raise!(start_vals, points, "put_slice start on axis #{ax}")}

              {:dynamic, sid} ->
                Enum.each(probe_nodes, fn pn ->
                  case Enum.at(pn.starts, ax) do
                    {:dynamic, ^sid} ->
                      :ok

                    other ->
                      raise ArgumentError,
                            "dynamic compilation failed: put_slice start on axis #{ax} changed across probe shapes (expected {:dynamic, #{inspect(sid)}}, got #{inspect(other)})"
                  end
                end)

                {:dynamic, sid}
            end
          end)

        bounds_guards =
          Enum.flat_map(0..(rank - 1)//1, fn ax ->
            tgt_ax = elem(sym_shape, ax)
            sl_ax = elem(slice_shape, ax)

            cond do
              tgt_ax == sl_ax ->
                []

              polynomial?(tgt_ax) and polynomial?(sl_ax) ->
                diff = SymDim.sub(tgt_ax, sl_ax)

                if is_integer(diff) and diff >= 0 do
                  []
                else
                  [
                    {:lte, sl_ax, tgt_ax,
                     "put_slice slice axis #{ax} must be <= target axis #{ax}"}
                  ]
                end

              true ->
                [{:lte, sl_ax, tgt_ax, "put_slice slice axis #{ax} must be <= target axis #{ax}"}]
            end
          end)

        {%{base | shape: sym_shape, starts: unified_starts}, bounds_guards}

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
                      case Enum.at(pn.starts, ax) do
                        {:static, v} ->
                          v

                        other ->
                          raise ArgumentError,
                                "dynamic compilation failed: slice start variant on axis #{ax} changed across probe shapes (expected {:static, _}, got #{inspect(other)})"
                      end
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

                {:clamped_static, _} ->
                  start_vals =
                    Enum.map(probe_nodes, fn pn ->
                      case Enum.at(pn.starts, ax) do
                        {:clamped_static, v} ->
                          v

                        other ->
                          raise ArgumentError,
                                "dynamic compilation failed: slice start variant on axis #{ax} changed across probe shapes (expected {:clamped_static, _}, got #{inspect(other)})"
                      end
                    end)

                  start_sym = solve_int_or_raise!(start_vals, points, "slice start on axis #{ax}")

                  gs =
                    [
                      if(
                        not SymDim.always_positive?(len_sym) and
                          not SymDim.static_gte?(len_sym, 0),
                        do: {:gte, len_sym, 0, "slice length on axis #{ax} must be >= 0"}
                      ),
                      slice_upper_guard(0, len_sym, in_ax, ax)
                    ]
                    |> Enum.reject(&is_nil/1)

                  {{:clamped_static, start_sym}, gs}

                {:dynamic, sid} ->
                  Enum.each(probe_nodes, fn pn ->
                    case Enum.at(pn.starts, ax) do
                      {:dynamic, ^sid} ->
                        :ok

                      other ->
                        raise ArgumentError,
                              "dynamic compilation failed: slice start on axis #{ax} changed across probe shapes (expected {:dynamic, #{inspect(sid)}}, got #{inspect(other)})"
                    end
                  end)

                  gs =
                    [
                      if(
                        not SymDim.always_positive?(len_sym) and
                          not SymDim.static_gte?(len_sym, 0),
                        do: {:gte, len_sym, 0, "slice length on axis #{ax} must be >= 0"}
                      ),
                      slice_upper_guard(0, len_sym, in_ax, ax)
                    ]
                    |> Enum.reject(&is_nil/1)

                  {{:dynamic, sid}, gs}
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
            primary_id = hd(base.output_ids)
            Map.fetch!(sym_nodes, primary_id).spec
          end

        smem_guards =
          if base.output_index == 0 and sym_spec.shared_mem_bytes != nil and
               not SymDim.static_int?(sym_spec.shared_mem_bytes) and
               not SymDim.always_positive?(sym_spec.shared_mem_bytes) do
            [{:gte, sym_spec.shared_mem_bytes, 0, "custom kernel :shared_mem_bytes must be >= 0"}]
          else
            []
          end

        {%{base | shape: out_shape, spec: sym_spec}, axis_nonneg_guards(out_shape) ++ smem_guards}

      :io_call ->
        in_id = Enum.at(base.args, base.output_index)
        sym_shape = Map.fetch!(sym_nodes, in_id).shape
        {%{base | shape: sym_shape}, []}

      :runtime_call ->
        out_shape = solve_shape_axes!(probe_nodes, points, :runtime_call)
        {%{base | shape: out_shape}, axis_nonneg_guards(out_shape)}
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

    in_shapes = Enum.map(base.args, &Map.fetch!(sym_nodes, &1).shape)

    out_shapes =
      case CustomKernel.flatten_output_templates(spec.output_template) do
        [_single] ->
          [out_shape]

        _multi ->
          specs
          |> Enum.map(&CustomKernel.flatten_output_templates(&1.output_template))
          |> Enum.zip()
          |> Enum.map(fn tmpl_tuple ->
            tmpl_tuple
            |> Tuple.to_list()
            |> solve_shape_axes!(points, :custom_kernel)
          end)
      end

    ceil_candidates =
      (sym_dyn_args ++
         Enum.map(in_shapes ++ out_shapes, &SymDim.shape_size/1) ++
         Enum.flat_map(in_shapes ++ out_shapes, &Tuple.to_list/1))
      |> Enum.reject(&SymDim.static_int?/1)
      |> Enum.uniq()

    block_x =
      case spec.block_dim do
        n when is_integer(n) and n > 0 -> n
        {x, _} when is_integer(x) and x > 0 -> x
        {x, _, _} when is_integer(x) and x > 0 -> x
        _ -> nil
      end

    sym_grid =
      if Enum.any?(specs, &(&1.grid_dim != nil)) do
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
      if Enum.any?(specs, &(&1.block_dim != nil)) do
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

    sym_shared_mem =
      if spec.shared_mem_bytes != nil do
        vals = Enum.map(specs, & &1.shared_mem_bytes)

        if Enum.all?(vals, &(&1 == spec.shared_mem_bytes)) do
          spec.shared_mem_bytes
        else
          solve_int_or_raise!(vals, points, "custom kernel :shared_mem_bytes")
        end
      else
        nil
      end

    %CustomKernel{
      spec
      | dynamic_args: sym_dyn_args,
        grid_dim: sym_grid,
        block_dim: sym_block,
        shared_mem_bytes: sym_shared_mem
    }
  end

  defp unify_launch_dim!(dims, points, candidates, block_x, label) do
    case hd(dims) do
      {:ceil_div, _n, _d} ->
        unify_launch_dim_elem!(dims, points, candidates, block_x, label)

      t when is_tuple(t) ->
        rank = tuple_size(t)

        unless Enum.all?(dims, fn
                 {:ceil_div, _, _} -> false
                 d when is_tuple(d) -> tuple_size(d) == rank
                 _ -> false
               end) do
          raise ArgumentError,
                "custom kernel #{label} tuple rank changed across probe shapes (#{inspect(dims)})"
        end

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
        unless Enum.all?(vals, &is_integer/1) do
          raise ArgumentError,
                "custom kernel #{label} representation changed across probe shapes (#{inspect(vals)})"
        end

        case SymDim.solve_integer(vals, points) do
          {:ok, sym} ->
            sym

          :error ->
            found =
              if is_integer(block_x) and block_x > 0 do
                Enum.find_value(candidates, fn cand ->
                  expr = SymDim.ceil_div(cand, block_x)

                  if Enum.zip(vals, points)
                     |> Enum.all?(fn {v, pt} -> SymDim.eval(expr, pt) == v end) do
                    expr
                  end
                end)
              else
                nil
              end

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

  defp linalg_aspect_straddles?(m, n, points) do
    diffs = Enum.map(points, fn pt -> SymDim.eval(m, pt) - SymDim.eval(n, pt) end)
    Enum.any?(diffs, &(&1 > 0)) and Enum.any?(diffs, &(&1 < 0))
  end

  defp linalg_aspect_guards(m, n, points, label) do
    cond do
      m == n ->
        []

      SymDim.static_int?(m) and SymDim.static_int?(n) ->
        []

      Enum.all?(points, &(SymDim.eval(m, &1) >= SymDim.eval(n, &1))) ->
        if polynomial?(m) and polynomial?(n) and SymDim.static_gte?(SymDim.sub(m, n), 0) do
          []
        else
          [{:shape_spec, {:lte, n, m, "#{label} shape specialization requires rows >= cols"}}]
        end

      Enum.all?(points, &(SymDim.eval(m, &1) <= SymDim.eval(n, &1))) ->
        if polynomial?(m) and polynomial?(n) and SymDim.static_gte?(SymDim.sub(n, m), 0) do
          []
        else
          [{:shape_spec, {:lte, m, n, "#{label} shape specialization requires rows <= cols"}}]
        end

      true ->
        []
    end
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

  ## Runtime Plan Construction & Execution

  defp build_uncached_defn_mojo_plan(graph, plan_opts, force?) do
    source = Codegen.generate(graph, plan_opts)

    effective_opts =
      if force? do
        device = Keyword.fetch!(plan_opts, :device)
        src_hash = :crypto.hash(:sha256, source)
        marker = {:dfm_defn_forced_src, device, src_hash, cache_opts_key(plan_opts)}

        if Coordinator.cache_get(marker) == :miss do
          Coordinator.cache_put(marker, true)
          plan_opts
        else
          Keyword.put(plan_opts, :force, false)
        end
      else
        plan_opts
      end

    build_plan_from_graph(graph, nil, effective_opts, source)
  end

  defp build_plan_from_graph(
         graph,
         schema,
         norm_opts,
         precomputed_source \\ nil,
         cache_fallback_spec? \\ false
       ) do
    if Graph.has_host_callbacks?(graph) do
      validate_strict_metal4_native!(norm_opts, precomputed_source)
      Segmented.compile_plan(graph, schema, norm_opts)
    else
      build_single_plan(graph, schema, norm_opts, precomputed_source, cache_fallback_spec?)
    end
  end

  defp validate_strict_metal4_native!(gpu_opts, precomputed_source) do
    if Keyword.get(gpu_opts, :device) == :gpu and Keyword.get(gpu_opts, :metal4_native) == true do
      device_id = Keyword.get(gpu_opts, :device_id, 0)
      aot_build = Keyword.get(gpu_opts, :aot_build)

      unless is_nil(precomputed_source) and is_nil(aot_build) and device_id == 0 do
        raise ArgumentError,
              "metal4_native: true requires device_id: 0 without AOT or precomputed source"
      end

      unless Metal4Plan.bridge_enabled?() do
        reason = Map.get(Metal4Plan.bridge_info(), :reason, "unavailable")

        raise ArgumentError,
              "metal4_native: true requested but Metal 4 bridge is not enabled (#{reason})"
      end

      case GPU.context(gpu_opts) do
        {:ok, _ctx} ->
          info = Metal4Plan.bridge_info()

          unless Map.get(info, :enabled, false) == true and
                   Map.get(info, :context_ready, false) == true do
            reason = Map.get(info, :reason, "context unavailable")

            raise ArgumentError,
                  "metal4_native: true requested but Metal 4 device context is not ready (#{reason})"
          end

          :ok

        {:error, reason} ->
          raise RuntimeError,
                "metal4_native: true requested but GPU context initialization failed: #{inspect(reason)}"
      end
    else
      :ok
    end
  end

  @doc false
  def build_single_plan(
        graph,
        schema,
        norm_opts,
        precomputed_source \\ nil,
        cache_fallback_spec? \\ false
      ) do
    case Keyword.fetch!(norm_opts, :device) do
      :cpu ->
        source = precomputed_source || Codegen.generate(graph, norm_opts)
        build_cpu_plan(graph, schema, source, norm_opts)

      :gpu ->
        resolved_cuda_w4_mma =
          Toolchain.cuda_sm80_mma_gpu?(norm_opts) and
            not Toolchain.apple_metal4_mma_gpu?(norm_opts)

        gpu_opts = Keyword.put(norm_opts, :cuda_w4_mma, resolved_cuda_w4_mma)

        case maybe_build_metal4_plan(
               graph,
               schema,
               gpu_opts,
               precomputed_source,
               cache_fallback_spec?
             ) do
          {:ok, plan} ->
            plan

          :fallback ->
            source = precomputed_source || Codegen.generate(graph, gpu_opts)
            build_gpu_plan(graph, schema, source, gpu_opts)
        end
    end
  end

  defp build_cpu_plan(graph, schema, source, opts) do
    {source, opts} = maybe_use_precompiled_standalone_gemm(graph, source, opts)
    threads = Keyword.fetch!(opts, :threads)
    output_backend = Keyword.fetch!(opts, :output_backend)
    symbol = if graph.parallel_range_eligible?, do: "dfm_entry_range", else: "dfm_entry"
    needs_cpu_ctx? = Codegen.CPU.needs_cpu_ctx?(graph, opts)
    source_origins = CustomKernel.source_origins(graph)

    compile_opts =
      opts
      |> Keyword.put(:device, :cpu)
      |> Keyword.put(:symbol, symbol)
      |> Keyword.put(:abi, if(graph.parallel_range_eligible?, do: :range, else: :entry))
      |> Keyword.put(:parallel_range?, graph.parallel_range_eligible?)
      |> Keyword.put(:needs_cpu_ctx?, needs_cpu_ctx?)
      |> maybe_put_source_origins(source_origins)

    kernel =
      case Kernel.compile(source, compile_opts) do
        {:ok, k} -> %{k | source: ""}
        {:error, reason} -> raise RuntimeError, reason
      end

    static? = graph.dynamic_dims == []

    slim_inputs =
      Enum.map(graph.inputs, fn
        %{kind: :embedded, binary: bin} -> {:embedded, bin}
        %{kind: :param, param_idx: idx} -> {:param, idx}
      end)

    slim_outputs =
      Enum.map(graph.outputs, fn out ->
        %{shape: out.shape, bytes: out.bytes, size: out.size}
      end)

    static_outputs =
      if static? do
        shapes = Enum.map(graph.outputs, & &1.shape)
        sizes = Enum.map(graph.outputs, & &1.bytes)
        total = if kernel.parallel_range?, do: hd(graph.outputs).size, else: 0
        {shapes, sizes, total}
      else
        nil
      end

    %{
      device: :cpu,
      kernel: kernel,
      threads: threads,
      inputs: slim_inputs,
      outputs: slim_outputs,
      static_outputs: static_outputs,
      output_template: graph.output_template,
      domain_guards: graph.domain_guards,
      output_backend: output_backend,
      schema: schema
    }
  end

  defp maybe_build_metal4_plan(
         graph,
         schema,
         gpu_opts,
         precomputed_source,
         cache_fallback_spec?
       ) do
    metal4_native = Keyword.get(gpu_opts, :metal4_native, :auto)
    device_id = Keyword.get(gpu_opts, :device_id, 0)
    aot_build = Keyword.get(gpu_opts, :aot_build)

    eligible? =
      metal4_native != false and is_nil(precomputed_source) and is_nil(aot_build) and
        device_id == 0

    cond do
      not eligible? ->
        if metal4_native == true do
          raise ArgumentError,
                "metal4_native: true requires device_id: 0 without AOT or precomputed source"
        end

        :fallback

      not Metal4Plan.bridge_enabled?() ->
        if metal4_native == true do
          reason = Map.get(Metal4Plan.bridge_info(), :reason, "unavailable")

          raise ArgumentError,
                "metal4_native: true requested but Metal 4 bridge is not enabled (#{reason})"
        end

        :fallback

      true ->
        # Initialize GPU context first so Metal4Plan sees true per-context readiness & self-test state.
        case GPU.context(gpu_opts) do
          {:ok, ctx} ->
            info = Metal4Plan.bridge_info()

            if Map.get(info, :enabled, false) == true and
                 Map.get(info, :context_ready, false) == true do
              compile_opts =
                gpu_opts
                |> Keyword.put(
                  :staged_w4_ok,
                  Map.get(info, :staged_w4_ok, Map.get(info, :fast_nax_ok, false)) == true
                )
                |> Keyword.put(
                  :prefill_nax_ok,
                  Map.get(info, :prefill_nax_ok, Map.get(info, :fast_nax_ok, false)) == true
                )

              case Metal4Plan.compile(graph, compile_opts) do
                {:ok, m4_plan} ->
                  {:ok,
                   build_metal4_gpu_plan(
                     graph,
                     schema,
                     m4_plan,
                     ctx,
                     gpu_opts,
                     cache_fallback_spec?
                   )}

                :unsupported ->
                  if metal4_native == true do
                    raise ArgumentError,
                          "metal4_native: true requested but graph contains operations unsupported by Metal4Plan"
                  end

                  :fallback
              end
            else
              if metal4_native == true do
                reason = Map.get(info, :reason, "context unavailable")

                raise ArgumentError,
                      "metal4_native: true requested but Metal 4 device context is not ready (#{reason})"
              end

              :fallback
            end

          {:error, reason} ->
            if metal4_native == true do
              raise RuntimeError,
                    "metal4_native: true requested but GPU context initialization failed: #{inspect(reason)}"
            end

            :fallback
        end
    end
  end

  defp strip_embedded_binaries(%Graph{} = graph) do
    %{
      graph
      | inputs:
          Enum.map(graph.inputs, fn
            %{kind: :embedded} = inp -> %{inp | binary: <<>>}
            inp -> inp
          end)
    }
  end

  defp build_metal4_gpu_plan(graph, schema, m4_plan, ctx, opts, cache_fallback_spec?) do
    sync? = Keyword.fetch!(opts, :sync)
    device_mode = if sync?, do: :device, else: :device_async
    output_backend = Keyword.fetch!(opts, :output_backend)
    device_id = Keyword.get(opts, :device_id, 0)

    slim_inputs =
      Enum.map(graph.inputs, fn
        %{kind: :embedded, binary: bin} ->
          case GPU.from_binary(bin, opts) do
            {:ok, handle} -> {:embedded, handle}
            {:error, %OutOfMemoryError{} = err} -> raise err
            {:error, reason} -> raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
          end

        %{kind: :param, param_idx: idx} ->
          {:param, idx}
      end)

    static? = graph.dynamic_dims == []

    slim_outputs =
      Enum.map(graph.outputs, fn out ->
        %{shape: out.shape, bytes: out.bytes}
      end)

    static_outputs =
      if static? do
        shapes = Enum.map(graph.outputs, & &1.shape)
        sizes = Enum.map(graph.outputs, & &1.bytes)
        {shapes, sizes, 0}
      else
        nil
      end

    donations = Donation.plan(graph)

    donation_specs =
      if Enum.any?(donations, &(&1 >= 0)) do
        input_param_by_slot =
          Map.new(graph.inputs, fn
            %{slot: slot, kind: :param, param_idx: pidx} -> {slot, pidx}
            %{slot: slot} -> {slot, nil}
          end)

        Enum.map(donations, fn
          slot when slot >= 0 ->
            case Map.fetch!(input_param_by_slot, slot) do
              nil -> nil
              pidx -> {slot, pidx}
            end

          -1 ->
            nil
        end)
      else
        []
      end

    strict_native? = Keyword.get(opts, :metal4_native, :auto) == true

    fallback_ref =
      if strict_native? do
        nil
      else
        slim_blob = :erlang.term_to_binary(strip_embedded_binaries(graph))
        fallback_opts = opts |> Keyword.put(:metal4_native, false) |> Keyword.put(:force, false)

        if cache_fallback_spec? do
          fb_hash = :crypto.hash(:sha256, slim_blob)
          fb_opts_key = cache_opts_key(fallback_opts)
          compiled_key = {:m4_fallback_compiled, device_id, fb_hash, fb_opts_key}
          {:cached_compile, slim_blob, fallback_opts, compiled_key}
        else
          {:uncached_compile, slim_blob, fallback_opts, :erlang.make_ref()}
        end
      end

    %{
      device: :gpu,
      metal4_plan: m4_plan,
      strict_native?: strict_native?,
      gpu_ctx: ctx,
      device_id: device_id,
      device_mode: device_mode,
      inputs: slim_inputs,
      outputs: slim_outputs,
      static_outputs: static_outputs,
      donation_specs: donation_specs,
      output_template: graph.output_template,
      domain_guards: graph.domain_guards,
      output_backend: output_backend,
      schema: schema,
      fallback_ref: fallback_ref
    }
  end

  defp build_gpu_plan(graph, schema, source, opts) do
    sync? = Keyword.fetch!(opts, :sync)
    device_mode = if sync?, do: :device, else: :device_async
    output_backend = Keyword.fetch!(opts, :output_backend)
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

    scalar_only_ids = Codegen.GPU.scalar_only_input_ids(graph)

    # Pre-upload embedded closure tensors once at compile time for both device and host output modes.
    # Pure scalar inputs for custom kernels skip GPU allocation and pass raw 64-bit bits directly.
    slim_inputs =
      Enum.map(graph.inputs, fn
        %{kind: :embedded, node_id: nid, binary: bin} ->
          if MapSet.member?(scalar_only_ids, nid) do
            {:embedded_scalar, extract_scalar_u64(bin)}
          else
            case GPU.from_binary(bin, opts) do
              {:ok, handle} -> {:embedded, handle}
              {:error, %OutOfMemoryError{} = err} -> raise err
              {:error, reason} -> raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
            end
          end

        %{kind: :param, node_id: nid, param_idx: idx} ->
          if MapSet.member?(scalar_only_ids, nid) do
            {:param_scalar, idx}
          else
            {:param, idx}
          end
      end)

    static? = graph.dynamic_dims == []

    slim_outputs =
      Enum.map(graph.outputs, fn out ->
        %{shape: out.shape, bytes: out.bytes}
      end)

    static_outputs =
      if static? do
        shapes = Enum.map(graph.outputs, & &1.shape)
        sizes = Enum.map(graph.outputs, & &1.bytes)
        {shapes, sizes, BufferPlan.eval_size(scratch_bytes_expr, {})}
      else
        nil
      end

    donations = Donation.plan(graph)

    donation_specs =
      if Enum.any?(donations, &(&1 >= 0)) do
        input_param_by_slot =
          Map.new(graph.inputs, fn
            %{slot: slot, kind: :param, node_id: nid, param_idx: pidx} ->
              if MapSet.member?(scalar_only_ids, nid), do: {slot, nil}, else: {slot, pidx}

            %{slot: slot} ->
              {slot, nil}
          end)

        Enum.map(donations, fn
          slot when slot >= 0 ->
            case Map.fetch!(input_param_by_slot, slot) do
              nil -> nil
              pidx -> {slot, pidx}
            end

          -1 ->
            nil
        end)
      else
        []
      end

    %{
      device: :gpu,
      gpu_kernel: gpu_kernel,
      scratch_bytes_expr: scratch_bytes_expr,
      device_mode: device_mode,
      inputs: slim_inputs,
      outputs: slim_outputs,
      static_outputs: static_outputs,
      donation_specs: donation_specs,
      output_template: graph.output_template,
      domain_guards: graph.domain_guards,
      output_backend: output_backend,
      schema: schema
    }
  end

  defp run_plan_with_params(%{segmented?: true} = plan, param_tensors, dims_tuple, runtime_hooks) do
    Segmented.execute(plan, param_tensors, dims_tuple, runtime_hooks)
  end

  defp run_plan_with_params(%{device: :cpu} = plan, param_tensors, dims_tuple, _runtime_hooks) do
    if plan.domain_guards != [] do
      check_domain_guards!(plan.domain_guards, dims_tuple)
    end

    {output_shapes, output_sizes, total_elems} =
      case plan.static_outputs do
        {shapes, sizes, total} ->
          {shapes, sizes, total}

        nil ->
          shapes = Enum.map(plan.outputs, &SymDim.eval_shape(&1.shape, dims_tuple))
          sizes = Enum.map(plan.outputs, &SymDim.eval(&1.bytes, dims_tuple))

          total =
            if plan.kernel.parallel_range?,
              do: SymDim.eval(hd(plan.outputs).size, dims_tuple),
              else: 0

          {shapes, sizes, total}
      end

    return_dfm_cpu? =
      case plan.output_backend do
        Backend ->
          true

        Nx.BinaryBackend ->
          false

        :auto ->
          param_tensors
          |> Tuple.to_list()
          |> Enum.any?(&match?(%Nx.Tensor{data: %Backend{device: :cpu}}, &1))
      end

    input_bins =
      Enum.map(plan.inputs, fn
        {:embedded, bin} -> bin
        {:param, idx} -> param_tensors |> elem(idx) |> tensor_to_binary()
      end)

    result =
      if plan.kernel.parallel_range? do
        Kernel.invoke_parallel(
          plan.kernel,
          input_bins,
          output_sizes,
          total_elems,
          plan.threads,
          dims_tuple
        )
      else
        Kernel.invoke(plan.kernel, input_bins, output_sizes, dims_tuple)
      end

    case result do
      {:ok, out_bins} ->
        if return_dfm_cpu? do
          wrap_cpu_backend_outputs(plan.output_template, output_shapes, out_bins)
        else
          wrap_binary_outputs(plan.output_template, output_shapes, out_bins)
        end

      {:error, code} ->
        raise RuntimeError, "Mojo CPU kernel execution failed with error: #{inspect(code)}"
    end
  end

  defp run_plan_with_params(
         %{device: :gpu, metal4_plan: %Metal4Plan{} = m4_plan} = plan,
         param_tensors,
         dims_tuple,
         runtime_hooks
       ) do
    if plan.domain_guards != [] do
      check_domain_guards!(plan.domain_guards, dims_tuple)
    end

    {output_shapes, output_sizes} =
      case plan.static_outputs do
        {shapes, sizes, _} ->
          {shapes, sizes}

        nil ->
          shapes = Enum.map(plan.outputs, &SymDim.eval_shape(&1.shape, dims_tuple))
          sizes = Enum.map(plan.outputs, &SymDim.eval(&1.bytes, dims_tuple))
          {shapes, sizes}
      end

    return_device? =
      case plan.output_backend do
        Backend ->
          true

        Nx.BinaryBackend ->
          false

        :auto ->
          param_tensors
          |> Tuple.to_list()
          |> Enum.any?(&match?(%Nx.Tensor{data: %Backend{device: :gpu}}, &1))
      end

    device_id = plan.device_id
    mode = if return_device?, do: plan.device_mode, else: :host

    invoke_inputs =
      Enum.map(plan.inputs, fn
        {:embedded, handle} ->
          handle

        {:param, idx} ->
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

    runtime_donations =
      case Map.get(plan, :donation_specs, []) do
        [] ->
          []

        specs ->
          resolved =
            Enum.map(specs, fn
              {slot, pidx} when is_integer(pidx) ->
                if Map.get(elem(param_tensors, pidx), :donatable?, false), do: slot, else: -1

              _ ->
                -1
            end)

          if Enum.any?(resolved, &(&1 >= 0)), do: resolved, else: []
      end

    case Metal4Plan.encode(m4_plan, dims_tuple) do
      {:ok, plan_bin, scratch_bytes} ->
        case GPU.exec_metal4(
               plan.gpu_ctx,
               plan_bin,
               invoke_inputs,
               output_sizes,
               scratch_bytes,
               mode,
               runtime_donations
             ) do
          {:ok, outputs} ->
            if return_device? do
              wrap_device_outputs(plan.output_template, output_shapes, outputs, device_id)
            else
              wrap_binary_outputs(plan.output_template, output_shapes, outputs)
            end

          {:error, :metal4_unsupported} ->
            if Map.get(plan, :strict_native?, false) do
              raise ArgumentError,
                    "metal4_native: true requested but runtime inputs or execution state are unsupported by Metal 4 native bridge"
            end

            execute_metal4_fallback(plan, param_tensors, dims_tuple, runtime_hooks)

          {:error, :metal4_bounds_error} ->
            if Map.get(plan, :strict_native?, false) do
              raise RuntimeError,
                    "metal4_native: true requested but Metal 4 plan validation rejected runtime bounds"
            end

            execute_metal4_fallback(plan, param_tensors, dims_tuple, runtime_hooks)

          {:error, %OutOfMemoryError{} = err} ->
            raise err

          {:error, :buffer_deallocated} ->
            raise ArgumentError, "cannot execute GPU kernel with a deallocated input tensor"

          {:error, :device_mismatch} ->
            raise ArgumentError,
                  "GPU tensor device mismatch when executing kernel compiled for device #{device_id}"

          {:error, {:kernel_error, -5} = reason} ->
            raise RuntimeError,
                  "Metal 4 GPU execution failed (#{inspect(reason)}); call DarkFlameMaster.GPU.reset_metal4_stream/1 to recover a faulted stream"

          {:error, reason} ->
            raise RuntimeError, "Metal 4 GPU execution failed: #{inspect(reason)}"
        end

      :unsupported ->
        if Map.get(plan, :strict_native?, false) do
          raise ArgumentError,
                "metal4_native: true requested but runtime shapes cannot be encoded for Metal 4"
        end

        execute_metal4_fallback(plan, param_tensors, dims_tuple, runtime_hooks)
    end
  end

  defp run_plan_with_params(%{device: :gpu} = plan, param_tensors, dims_tuple, _runtime_hooks) do
    if plan.domain_guards != [] do
      check_domain_guards!(plan.domain_guards, dims_tuple)
    end

    {output_shapes, output_sizes, scratch_bytes} =
      case plan.static_outputs do
        {shapes, sizes, scr} ->
          {shapes, sizes, scr}

        nil ->
          shapes = Enum.map(plan.outputs, &SymDim.eval_shape(&1.shape, dims_tuple))
          sizes = Enum.map(plan.outputs, &SymDim.eval(&1.bytes, dims_tuple))
          scr = BufferPlan.eval_size(plan.scratch_bytes_expr, dims_tuple)
          {shapes, sizes, scr}
      end

    return_device? =
      case plan.output_backend do
        Backend ->
          true

        Nx.BinaryBackend ->
          false

        :auto ->
          param_tensors
          |> Tuple.to_list()
          |> Enum.any?(&match?(%Nx.Tensor{data: %Backend{device: :gpu}}, &1))
      end

    gpu_kernel = plan.gpu_kernel
    device_id = gpu_kernel.device_id
    mode = if return_device?, do: plan.device_mode, else: :host

    # Pass pre-uploaded embedded tensors and matching GPU inputs directly as device buffers;
    # pure custom-kernel host scalars pass raw 64-bit bits with zero GPU alloc or H2D upload.
    invoke_inputs =
      Enum.map(plan.inputs, fn
        {:embedded, handle} ->
          handle

        {:embedded_scalar, bits} ->
          {:scalar, bits}

        {:param_scalar, idx} ->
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
              {:scalar, extract_scalar_u64(tensor_to_binary(other))}
          end

        {:param, idx} ->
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

    runtime_donations =
      case Map.get(plan, :donation_specs, []) do
        [] ->
          []

        specs ->
          resolved =
            Enum.map(specs, fn
              {slot, pidx} when is_integer(pidx) ->
                if Map.get(elem(param_tensors, pidx), :donatable?, false), do: slot, else: -1

              _ ->
                -1
            end)

          if Enum.any?(resolved, &(&1 >= 0)), do: resolved, else: []
      end

    case GPU.invoke(
           gpu_kernel.ctx,
           gpu_kernel.ref,
           invoke_inputs,
           output_sizes,
           scratch_bytes,
           dims_tuple,
           mode,
           runtime_donations
         ) do
      {:ok, outputs} ->
        if return_device? do
          wrap_device_outputs(plan.output_template, output_shapes, outputs, device_id)
        else
          wrap_binary_outputs(plan.output_template, output_shapes, outputs)
        end

      {:error, %OutOfMemoryError{} = err} ->
        raise err

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot execute GPU kernel with a deallocated input tensor"

      {:error, :device_mismatch} ->
        raise ArgumentError,
              "GPU tensor device mismatch when executing kernel compiled for device #{device_id}"

      {:error, {:kernel_error, -5} = reason} ->
        raise RuntimeError,
              "Mojo GPU kernel execution failed (#{inspect(reason)}); call DarkFlameMaster.GPU.reset_metal4_stream/1 to recover a faulted stream"

      {:error, reason} ->
        raise RuntimeError, "Mojo GPU kernel execution failed: #{inspect(reason)}"
    end
  end

  @m4_uncached_fb_key {__MODULE__, :m4_uncached_fallback_cache}
  @m4_uncached_fb_max 16

  defp execute_metal4_fallback(plan, param_tensors, dims_tuple, runtime_hooks) do
    compile_fallback = fn slim_blob, fallback_opts, cache_in_ets? ->
      slim_graph = :erlang.binary_to_term(slim_blob)
      source = Codegen.generate(slim_graph, fallback_opts)
      scr_expr = Codegen.GPU.scratch_bytes(slim_graph, fallback_opts)

      gpu_compile_opts =
        fallback_opts
        |> Keyword.put(:force, false)
        |> maybe_put_source_origins(CustomKernel.source_origins(slim_graph))
        |> Keyword.put(:cache_in_ets, cache_in_ets?)

      kernel =
        case GPU.compile_kernel(source, gpu_compile_opts) do
          {:ok, entry} ->
            entry

          {:error, reason} when is_binary(reason) ->
            raise RuntimeError, "Mojo GPU compilation failed:\n#{reason}"

          {:error, reason} ->
            raise RuntimeError, "Mojo GPU compilation failed: #{inspect(reason)}"
        end

      {kernel, scr_expr}
    end

    {gpu_kernel, scratch_bytes_expr} =
      case plan.fallback_ref do
        {:cached_compile, slim_blob, fallback_opts, compiled_key} ->
          Coordinator.cache_fetch_or_store(compiled_key, fn ->
            {:store, compile_fallback.(slim_blob, fallback_opts, true)}
          end)

        {:uncached_compile, slim_blob, fallback_opts, plan_ref} ->
          cached_list = Process.get(@m4_uncached_fb_key, [])

          case List.keyfind(cached_list, plan_ref, 0) do
            {^plan_ref, compiled} ->
              compiled

            nil ->
              compiled = compile_fallback.(slim_blob, fallback_opts, false)
              updated = [{plan_ref, compiled} | Enum.take(cached_list, @m4_uncached_fb_max - 1)]
              Process.put(@m4_uncached_fb_key, updated)
              compiled
          end
      end

    static_outputs =
      case plan.static_outputs do
        {shapes, sizes, _} -> {shapes, sizes, BufferPlan.eval_size(scratch_bytes_expr, {})}
        nil -> nil
      end

    mojo_plan = %{
      device: :gpu,
      gpu_kernel: gpu_kernel,
      scratch_bytes_expr: scratch_bytes_expr,
      device_mode: plan.device_mode,
      inputs: plan.inputs,
      outputs: plan.outputs,
      static_outputs: static_outputs,
      donation_specs: plan.donation_specs,
      output_template: plan.output_template,
      domain_guards: plan.domain_guards,
      output_backend: plan.output_backend,
      schema: plan.schema
    }

    run_plan_with_params(mojo_plan, param_tensors, dims_tuple, runtime_hooks)
  end

  defp eval_lazy_param!(thunk) do
    case thunk.() do
      %Nx.Tensor{data: %Nx.Defn.Expr{}} = tensor ->
        raise ArgumentError,
              "cannot pass a tensor expression as argument to defn, got: #{inspect(tensor)}"

      %Nx.Tensor{} = tensor ->
        reject_vectorized!(tensor)
    end
  end

  defp extract_scalar_u64(bin) when is_binary(bin) do
    case byte_size(bin) do
      1 ->
        <<v::unsigned-native-8>> = bin
        v

      2 ->
        <<v::unsigned-native-16>> = bin
        v

      4 ->
        <<v::unsigned-native-32>> = bin
        v

      8 ->
        <<v::unsigned-native-64>> = bin
        v
    end
  end

  defp extract_and_validate_runtime_args!(schema, runtime_args) do
    flat_tensors = flatten_runtime_args_skeleton(schema.input_skeleton, runtime_args)

    expected_count = schema.param_count

    if length(flat_tensors) != expected_count do
      raise ArgumentError,
            "argument container structure mismatch: expected #{expected_count} tensor leaf(s), " <>
              "got #{length(flat_tensors)}"
    end

    bindings = validate_and_bind_leaves(schema.param_specs, flat_tensors, %{})

    dims_tuple =
      case schema.sym_names do
        [] ->
          {}

        sym_names ->
          sym_names
          |> Enum.map(&Map.fetch!(bindings, &1))
          |> List.to_tuple()
      end

    {List.to_tuple(flat_tensors), dims_tuple}
  end

  defp validate_and_bind_leaves([], [], bindings), do: bindings

  defp validate_and_bind_leaves([spec | rest_specs], [%Nx.Tensor{} = t | rest_tensors], bindings) do
    reject_vectorized!(t)

    if t.type != spec.type do
      raise ArgumentError,
            "argument tensor type mismatch at leaf #{spec.param_idx}: " <>
              "expected #{inspect(spec.type)}, got #{inspect(t.type)}"
    end

    if t.names != spec.names do
      if tuple_size(t.shape) != Map.get(spec, :rank, length(spec.axes)) do
        raise ArgumentError,
              "argument tensor rank mismatch at leaf #{spec.param_idx}: " <>
                "expected rank #{Map.get(spec, :rank, length(spec.axes))}, got shape #{inspect(t.shape)}"
      end

      raise ArgumentError,
            "argument tensor names mismatch at leaf #{spec.param_idx}: " <>
              "expected #{inspect(spec.names)}, got #{inspect(t.names)}"
    end

    expected_donatable? = Map.get(spec, :donatable?, false)
    actual_donatable? = Map.get(t, :donatable?, false)

    if actual_donatable? != expected_donatable? do
      if tuple_size(t.shape) != Map.get(spec, :rank, length(spec.axes)) do
        raise ArgumentError,
              "argument tensor rank mismatch at leaf #{spec.param_idx}: " <>
                "expected rank #{Map.get(spec, :rank, length(spec.axes))}, got shape #{inspect(t.shape)}"
      end

      raise ArgumentError,
            "argument tensor donatable? mismatch at leaf #{spec.param_idx}: " <>
              "compiled with donatable?: #{expected_donatable?}, got #{actual_donatable?}"
    end

    next_bindings =
      case Map.get(spec, :static_shape) do
        static_shape when not is_nil(static_shape) and t.shape == static_shape ->
          bindings

        _ ->
          expected_rank = Map.get(spec, :rank, length(spec.axes))

          if tuple_size(t.shape) != expected_rank do
            raise ArgumentError,
                  "argument tensor rank mismatch at leaf #{spec.param_idx}: " <>
                    "expected rank #{expected_rank}, got shape #{inspect(t.shape)}"
          end

          bind_spec_axes(spec.axes, 0, t.shape, spec.param_idx, bindings)
      end

    validate_and_bind_leaves(rest_specs, rest_tensors, next_bindings)
  end

  defp bind_spec_axes([], _ax, _shape, _param_idx, bindings), do: bindings

  defp bind_spec_axes([name | rest], ax, shape, param_idx, bindings) when is_atom(name) do
    actual = elem(shape, ax)

    if actual < 1 do
      raise ArgumentError,
            "dynamic dimension #{inspect(name)} must be >= 1, got #{actual}"
    end

    next_bindings =
      case Map.fetch(bindings, name) do
        :error ->
          Map.put(bindings, name, actual)

        {:ok, ^actual} ->
          bindings

        {:ok, prev} ->
          raise ArgumentError,
                "shared dynamic dimension #{inspect(name)} mismatch: got #{prev} and #{actual}"
      end

    bind_spec_axes(rest, ax + 1, shape, param_idx, next_bindings)
  end

  defp bind_spec_axes([expected_dim | rest], ax, shape, param_idx, bindings) do
    actual = elem(shape, ax)

    if actual != expected_dim do
      raise ArgumentError,
            "static axis #{ax} mismatch at leaf #{param_idx}: " <>
              "expected #{expected_dim}, got #{actual} (shape #{inspect(shape)})"
    end

    bind_spec_axes(rest, ax + 1, shape, param_idx, bindings)
  end

  defp flatten_runtime_args_skeleton(skeleton, runtime_args) do
    flatten_skeleton_list(skeleton, runtime_args, []) |> Enum.reverse()
  end

  defp flatten_skeleton_list([], [], acc), do: acc
  defp flatten_skeleton_list([], _args, acc), do: acc
  defp flatten_skeleton_list(_skels, [], acc), do: acc

  defp flatten_skeleton_list([{:static_arg, tmpl} | s_rest], [arg | a_rest], acc) do
    if arg !== tmpl do
      raise ArgumentError,
            "static compile-time argument mismatch: compiled with #{inspect(tmpl)}, got #{inspect(arg)}"
    end

    flatten_skeleton_list(s_rest, a_rest, acc)
  end

  defp flatten_skeleton_list([sk | s_rest], [arg | a_rest], acc) do
    flatten_skeleton_list(s_rest, a_rest, extract_skeleton_leaves(sk, arg, acc))
  end

  defp extract_skeleton_leaves({:dyn_leaf, _}, %Nx.Tensor{} = t, acc), do: [t | acc]

  defp extract_skeleton_leaves({:dyn_leaf, _}, other, _acc) do
    raise ArgumentError,
          "expected %Nx.Tensor{} for dynamic template argument, got #{inspect(other)}"
  end

  defp extract_skeleton_leaves({:tensor_leaf, _}, %Nx.Tensor{} = t, acc), do: [t | acc]

  defp extract_skeleton_leaves({:tensor_leaf, _}, num, acc)
       when is_number(num) or is_struct(num, Complex) do
    [Nx.to_tensor(num) | acc]
  end

  defp extract_skeleton_leaves({:tuple, size, child_skels, _tmpl}, a_tuple, acc)
       when is_tuple(a_tuple) do
    if tuple_size(a_tuple) != size do
      raise ArgumentError,
            "tuple arity mismatch: expected #{size}, got #{tuple_size(a_tuple)}"
    end

    extract_tuple_skeleton(child_skels, a_tuple, 0, acc)
  end

  defp extract_skeleton_leaves({:map, size, entries, _tmpl}, a_map, acc)
       when is_map(a_map) and not is_struct(a_map) do
    if map_size(a_map) != size or not all_map_keys_present?(entries, a_map) do
      raise_map_keys_mismatch!(entries, a_map)
    end

    extract_map_skeleton(entries, a_map, acc)
  end

  defp extract_skeleton_leaves(
         {:quantized_weight_aff, sh, bits, gs, mode, type, p_sk, s_sk, b_sk, _t_skel, _tmpl},
         %QuantizedWeight{
           packed: ap,
           scales: as,
           biases: ab,
           shape: sh,
           bits: bits,
           group_size: gs,
           mode: mode,
           type: type
         },
         acc
       )
       when not is_nil(ab) do
    acc = extract_skeleton_leaves(p_sk, ap, acc)
    acc = extract_skeleton_leaves(s_sk, as, acc)
    extract_skeleton_leaves(b_sk, ab, acc)
  end

  defp extract_skeleton_leaves(
         {:quantized_weight_sym, sh, bits, gs, mode, type, p_sk, s_sk, _t_skel, _tmpl},
         %QuantizedWeight{
           packed: ap,
           scales: as,
           biases: nil,
           shape: sh,
           bits: bits,
           group_size: gs,
           mode: mode,
           type: type
         },
         acc
       ) do
    acc = extract_skeleton_leaves(p_sk, ap, acc)
    extract_skeleton_leaves(s_sk, as, acc)
  end

  defp extract_skeleton_leaves(
         {kind, _sh, _bits, _gs, _mode, _type, _p_sk, _s_sk, t_skel, _tmpl},
         %QuantizedWeight{} = a_qw,
         _acc
       )
       when kind == :quantized_weight_sym do
    raise_struct_metadata_mismatch!(QuantizedWeight, t_skel, a_qw)
  end

  defp extract_skeleton_leaves(
         {kind, _sh, _bits, _gs, _mode, _type, _p_sk, _s_sk, _b_sk, t_skel, _tmpl},
         %QuantizedWeight{} = a_qw,
         _acc
       )
       when kind == :quantized_weight_aff do
    raise_struct_metadata_mismatch!(QuantizedWeight, t_skel, a_qw)
  end

  defp extract_skeleton_leaves({:static_struct, mod, t_struct}, %mod{} = a_struct, acc) do
    if t_struct !== a_struct do
      raise ArgumentError,
            "static struct argument mismatch for #{inspect(mod)}: " <>
              "compiled with #{inspect(t_struct)}, got #{inspect(a_struct)}"
    end

    acc
  end

  defp extract_skeleton_leaves(
         {:container_struct, mod, t_skel, child_skels, _tmpl},
         %mod{} = a_struct,
         acc
       ) do
    {a_skel, {_, a_leaves_rev}} =
      Nx.Container.traverse(a_struct, {0, []}, fn el, {i, list} ->
        {{:__dfm_leaf__, i}, {i + 1, [el | list]}}
      end)

    if t_skel !== a_skel do
      raise ArgumentError,
            "struct container metadata mismatch for #{inspect(mod)}: " <>
              "compiled with #{inspect(t_skel)}, got #{inspect(a_skel)}"
    end

    extract_list_skeleton(child_skels, Enum.reverse(a_leaves_rev), acc)
  end

  defp extract_skeleton_leaves({:static_literal, tmpl}, arg, acc) do
    if arg !== tmpl do
      raise ArgumentError,
            "static compile-time argument mismatch: compiled with #{inspect(tmpl)}, got #{inspect(arg)}"
    end

    acc
  end

  defp extract_skeleton_leaves(skel, arg, _acc) do
    raise ArgumentError,
          "argument container mismatch: expected structure compatible with #{inspect(skeleton_template(skel))}, got #{inspect(arg)}"
  end

  defp extract_tuple_skeleton([], _a_tuple, _idx, acc), do: acc

  defp extract_tuple_skeleton([sk | rest], a_tuple, idx, acc) do
    extract_tuple_skeleton(
      rest,
      a_tuple,
      idx + 1,
      extract_skeleton_leaves(sk, elem(a_tuple, idx), acc)
    )
  end

  defp all_map_keys_present?([], _a_map), do: true

  defp all_map_keys_present?([{k, _sk} | rest], a_map) do
    if is_map_key(a_map, k) do
      all_map_keys_present?(rest, a_map)
    else
      false
    end
  end

  defp extract_map_skeleton([], _a_map, acc), do: acc

  defp extract_map_skeleton([{k, sk} | rest], a_map, acc) do
    extract_map_skeleton(rest, a_map, extract_skeleton_leaves(sk, Map.fetch!(a_map, k), acc))
  end

  defp extract_list_skeleton([], [], acc), do: acc

  defp extract_list_skeleton([sk | s_rest], [a | a_rest], acc) do
    extract_list_skeleton(s_rest, a_rest, extract_skeleton_leaves(sk, a, acc))
  end

  defp extract_list_skeleton(_skels, _args, acc), do: acc

  defp raise_map_keys_mismatch!(entries, a_map) do
    t_keys = Enum.map(entries, &elem(&1, 0))
    a_keys = a_map |> Map.keys() |> Enum.sort()

    raise ArgumentError,
          "map container keys mismatch: expected #{inspect(t_keys)}, got #{inspect(a_keys)}"
  end

  defp raise_struct_metadata_mismatch!(mod, t_skel, a_struct) do
    {a_skel, _} =
      Nx.Container.traverse(a_struct, {0, []}, fn el, {i, list} ->
        {{:__dfm_leaf__, i}, {i + 1, [el | list]}}
      end)

    raise ArgumentError,
          "struct container metadata mismatch for #{inspect(mod)}: " <>
            "compiled with #{inspect(t_skel)}, got #{inspect(a_skel)}"
  end

  defp skeleton_template({:tensor_leaf, t}), do: t
  defp skeleton_template({:tuple, _sz, _cs, t}), do: t
  defp skeleton_template({:map, _sz, _es, t}), do: t
  defp skeleton_template({:quantized_weight_sym, _, _, _, _, _, _, _, _, t}), do: t
  defp skeleton_template({:quantized_weight_aff, _, _, _, _, _, _, _, _, _, t}), do: t
  defp skeleton_template({:static_struct, _mod, t}), do: t
  defp skeleton_template({:container_struct, _mod, _sk, _cs, t}), do: t
  defp skeleton_template({:other, t}), do: t

  defp domain_guard_satisfied?({:shape_spec, inner}, dims_tuple) do
    domain_guard_satisfied?(inner, dims_tuple)
  end

  defp domain_guard_satisfied?({:gte, expr, bound, _msg}, dims_tuple) do
    SymDim.eval(expr, dims_tuple) >= bound
  end

  defp domain_guard_satisfied?({:lte, lhs, rhs, _msg}, dims_tuple) do
    SymDim.eval(lhs, dims_tuple) <= SymDim.eval(rhs, dims_tuple)
  end

  defp domain_guard_satisfied?({:lte_sum, a, b, rhs, _msg}, dims_tuple) do
    SymDim.eval(a, dims_tuple) + SymDim.eval(b, dims_tuple) <= SymDim.eval(rhs, dims_tuple)
  end

  defp domain_guard_satisfied?({:eq, lhs, rhs, _msg}, dims_tuple) do
    SymDim.eval(lhs, dims_tuple) == SymDim.eval(rhs, dims_tuple)
  end

  defp domain_guard_satisfied?({:nonzero, expr, _msg}, dims_tuple) do
    SymDim.eval(expr, dims_tuple) != 0
  end

  defp shape_specialization_guard?({:shape_spec, _inner}), do: true
  defp shape_specialization_guard?(_), do: false

  @doc false
  def check_domain_guards!(guards, dims_tuple) do
    Enum.each(guards, fn guard ->
      unless domain_guard_satisfied?(guard, dims_tuple) do
        raise ArgumentError, format_domain_guard_error(guard, dims_tuple)
      end
    end)
  end

  defp format_domain_guard_error({:shape_spec, inner}, dims_tuple) do
    format_domain_guard_error(inner, dims_tuple)
  end

  defp format_domain_guard_error({:gte, expr, bound, msg}, dims_tuple) do
    "domain guard failed (#{msg}): got #{SymDim.eval(expr, dims_tuple)} < #{bound}"
  end

  defp format_domain_guard_error({:lte, lhs, rhs, msg}, dims_tuple) do
    "domain guard failed (#{msg}): got #{SymDim.eval(lhs, dims_tuple)} > #{SymDim.eval(rhs, dims_tuple)}"
  end

  defp format_domain_guard_error({:lte_sum, a, b, rhs, msg}, dims_tuple) do
    lv = SymDim.eval(a, dims_tuple) + SymDim.eval(b, dims_tuple)
    "domain guard failed (#{msg}): got #{lv} > #{SymDim.eval(rhs, dims_tuple)}"
  end

  defp format_domain_guard_error({:eq, lhs, rhs, msg}, dims_tuple) do
    "domain guard failed (#{msg}): got #{SymDim.eval(lhs, dims_tuple)} != #{SymDim.eval(rhs, dims_tuple)}"
  end

  defp format_domain_guard_error({:nonzero, _expr, msg}, _dims_tuple) do
    "domain guard failed (#{msg}): divisor evaluated to 0"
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

  @doc false
  def tensor_to_binary(%Nx.Tensor{vectorized_axes: [], data: %Nx.BinaryBackend{state: bin}}),
    do: bin

  def tensor_to_binary(%Nx.Tensor{vectorized_axes: [], data: %Backend{device: :cpu, ref: bin}}),
    do: bin

  def tensor_to_binary(%Nx.Tensor{} = tensor),
    do: tensor |> Nx.devectorize() |> Nx.to_binary()

  defp maybe_use_precompiled_standalone_gemm(graph, source, opts) do
    force? = Keyword.get(opts, :force, false)

    if not force? and
         not Keyword.has_key?(opts, :standalone_gemm) and
         not Codegen.CPU.standalone_gemm?(opts) and
         Codegen.CPU.needs_cpu_ctx?(graph, opts) and
         not is_nil(Toolchain.precompiled_dir(opts)) and
         not Toolchain.has_precompiled_key?(:cpu, source, opts) do
      sa_opts = Keyword.put(opts, :standalone_gemm, true)
      sa_source = Codegen.generate(graph, sa_opts)

      if Toolchain.has_precompiled_key?(:cpu, sa_source, sa_opts) do
        {sa_source, sa_opts}
      else
        {source, opts}
      end
    else
      {source, opts}
    end
  end

  defp maybe_put_source_origins(opts, []), do: opts

  defp maybe_put_source_origins(opts, origins) do
    Keyword.update(opts, :source_origins, origins, &(origins ++ &1))
  end

  # BEAM's hard arity limit is 255; a closure capturing `fun` has max arity 254.
  for arity <- 0..254 do
    args = Macro.generate_arguments(arity, __MODULE__)

    defp wrap_arity(unquote(arity), fun) do
      fn unquote_splicing(args) -> fun.([unquote_splicing(args)]) end
    end
  end
end
