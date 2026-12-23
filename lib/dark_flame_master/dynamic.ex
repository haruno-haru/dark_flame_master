defmodule DarkFlameMaster.Dynamic do
  @moduledoc false

  alias DarkFlameMaster.{Codegen, Graph, Toolchain}
  alias DarkFlameMaster.Dynamic.{Exec, Opts, Plan, PlanCache, Probe, Schema}

  @spec normalize_opts!(keyword(), keyword()) :: keyword()
  defdelegate normalize_opts!(opts, cfg \\ []), to: Opts

  @doc false
  @spec fetch_or_compile_defn_plan(term(), list(), function(), keyword()) :: map()
  defdelegate fetch_or_compile_defn_plan(key_fun, vars, runtime_fun, opts), to: PlanCache

  @doc false
  defdelegate build_single_plan(
                graph,
                schema,
                norm_opts,
                precomputed_source \\ nil,
                cache_fallback_spec? \\ false,
                relower_fn \\ nil
              ),
              to: Plan

  @doc false
  defdelegate check_domain_guards!(guards, dims_tuple), to: Exec

  @doc false
  defdelegate tensor_to_binary(tensor), to: Exec

  ## Public Internal Compilation & Execution Entrypoints

  @spec build_graph(function(), list(), keyword()) :: {Graph.t(), map()}
  def build_graph(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    norm_opts = Opts.normalize_opts!(opts)
    build_graph_normalized(fun, template_args, norm_opts)
  end

  @doc false
  def build_graph_normalized(fun, template_args, norm_opts) do
    {:arity, arity} = Function.info(fun, :arity)

    if length(template_args) != arity do
      raise ArgumentError,
            "expected #{arity} template argument(s) matching function arity, got #{length(template_args)}"
    end

    schema = Schema.analyze_template_args(template_args)

    if schema.sym_names == [] do
      concrete_args = Schema.instantiate_template_args(template_args, %{})
      expr = Nx.Defn.debug_expr_apply(fun, concrete_args)
      graph = Graph.from_expr(expr, norm_opts)
      {graph, schema}
    else
      Probe.build_dynamic_graph_normalized(fun, template_args, schema, norm_opts, false)
    end
  end

  @spec compile_plan(function(), list(), keyword()) :: map()
  def compile_plan(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    norm_opts = Opts.normalize_opts!(opts)
    reject_cross_target_for_host_exec!(norm_opts)
    compile_plan_normalized(fun, template_args, norm_opts)
  end

  @doc false
  def reject_cross_target_for_host_exec!(opts) do
    if Toolchain.cross_target?(opts) do
      triple = Toolchain.target_triple(opts)

      raise ArgumentError,
            "cross-compilation target #{triple} cannot be executed on host #{Toolchain.host_os_arch_abi()}; " <>
              "use DarkFlameMaster.AOT.precompile/2 or `mix dfm.compile --target-triple #{triple}`"
    end

    :ok
  end

  @doc false
  def compile_plan_normalized(
        fun,
        template_args,
        norm_opts,
        allow_straddle_throw? \\ false,
        cache_fallback_spec? \\ false
      ) do
    plan_opts =
      Keyword.put(
        norm_opts,
        :hooks,
        Opts.active_hook_markers(Keyword.get(norm_opts, :hooks, %{}))
      )

    {graph, schema} =
      if allow_straddle_throw? do
        {:arity, arity} = Function.info(fun, :arity)

        if length(template_args) != arity do
          raise ArgumentError,
                "expected #{arity} template argument(s) matching function arity, got #{length(template_args)}"
        end

        schema = Schema.analyze_template_args(template_args)

        if schema.sym_names == [] do
          build_graph_normalized(fun, template_args, plan_opts)
        else
          Probe.build_dynamic_graph_normalized(fun, template_args, schema, plan_opts, true)
        end
      else
        build_graph_normalized(fun, template_args, plan_opts)
      end

    relower_fn = fn ->
      inlined_opts = Keyword.put(plan_opts, :inline_builtins, true)

      {inlined_graph, _schema} =
        if allow_straddle_throw? and schema.sym_names != [] do
          Probe.build_dynamic_graph_normalized(fun, template_args, schema, inlined_opts, true)
        else
          build_graph_normalized(fun, template_args, inlined_opts)
        end

      inlined_graph
    end

    Plan.build_plan_from_graph(graph, schema, plan_opts, nil, cache_fallback_spec?, relower_fn)
  end

  @spec execute_plan(map(), list(), map()) :: Nx.Container.t()
  def execute_plan(%{schema: schema} = plan, runtime_args, runtime_hooks \\ %{})
      when is_list(runtime_args) do
    {param_tensors, dims_tuple} = Schema.extract_and_validate_runtime_args!(schema, runtime_args)
    Exec.run_plan_with_params(plan, param_tensors, dims_tuple, runtime_hooks)
  end

  @doc false
  @spec execute_plan_with_dims(map(), tuple(), tuple(), map()) :: Nx.Container.t()
  def execute_plan_with_dims(plan, param_tensors, dims_tuple, runtime_hooks \\ %{})
      when is_tuple(param_tensors) and is_tuple(dims_tuple) do
    Exec.run_plan_with_params(plan, param_tensors, dims_tuple, runtime_hooks)
  end

  @doc false
  @spec execute_lazy_params(map(), [(-> Nx.Tensor.t())], map()) :: Nx.Container.t()
  def execute_lazy_params(plan, lazy_params, runtime_hooks \\ %{}) when is_list(lazy_params) do
    param_tensors =
      lazy_params
      |> Enum.map(&Exec.eval_lazy_param!/1)
      |> List.to_tuple()

    Exec.run_plan_with_params(plan, param_tensors, {}, runtime_hooks)
  end

  @spec compile(function(), list(), keyword()) :: function()
  def compile(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    do_compile(fun, template_args, Opts.normalize_opts!(opts))
  end

  @doc false
  @spec compile_internal(function(), list(), keyword()) :: function()
  def compile_internal(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    do_compile(fun, template_args, Opts.normalize_opts!(opts, allow_internal?: true))
  end

  @doc false
  @spec to_mojo_internal(function(), list(), keyword()) :: String.t()
  def to_mojo_internal(fun, template_args, opts \\ [])
      when is_function(fun) and is_list(template_args) and is_list(opts) do
    norm_opts =
      opts
      |> Opts.normalize_opts!(allow_internal?: true)
      |> Keyword.put_new(:inline_builtins, true)

    {graph, _schema} = build_graph_normalized(fun, template_args, norm_opts)
    Codegen.generate(graph, norm_opts)
  end

  defp do_compile(fun, template_args, norm_opts) do
    reject_cross_target_for_host_exec!(norm_opts)
    runtime_hooks = Keyword.get(norm_opts, :hooks, %{})
    {:arity, arity} = Function.info(fun, :arity)
    Schema.validate_closure_arity!(arity)
    plan = compile_plan_normalized(fun, template_args, norm_opts)
    wrap_arity(arity, &execute_plan(plan, &1, runtime_hooks))
  end

  @spec jit(function(), keyword()) :: function()
  def jit(fun, opts \\ []) when is_function(fun) and is_list(opts) do
    norm_opts = Opts.normalize_opts!(opts, allow_dynamic?: true)
    reject_cross_target_for_host_exec!(norm_opts)
    {:arity, arity} = Function.info(fun, :arity)
    Schema.validate_closure_arity!(arity)
    {dyn_specs, compile_opts} = Keyword.pop(norm_opts, :dynamic, [])
    runtime_hooks = Keyword.get(compile_opts, :hooks, %{})
    dyn_map = PlanCache.parse_dynamic_specs!(dyn_specs, arity)
    cache_opts = Opts.cache_opts_key(compile_opts)
    fun_key = PlanCache.jit_fun_key(fun)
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
      shape_key = PlanCache.build_jit_shape_key(runtime_args, dyn_map)
      do_force? = force_ref != nil and :atomics.exchange(force_ref, 1, 0) == 1

      call_opts =
        if do_force?, do: compile_opts, else: Keyword.put(compile_opts, :force, false)

      plan =
        try do
          PlanCache.fetch_or_compile_jit_plan(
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

      PlanCache.execute_jit_plan(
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
    do_jit_apply(fun, args, Opts.normalize_opts!(opts, allow_dynamic?: true))
  end

  @doc false
  @spec jit_apply_internal(function(), list(), keyword()) :: Nx.Container.t()
  def jit_apply_internal(fun, args, opts \\ [])
      when is_function(fun) and is_list(args) and is_list(opts) do
    do_jit_apply(
      fun,
      args,
      Opts.normalize_opts!(opts, allow_dynamic?: true, allow_internal?: true)
    )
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
    dyn_map = PlanCache.parse_dynamic_specs!(dyn_specs, arity)
    cache_opts = Opts.cache_opts_key(compile_opts)
    fun_key = PlanCache.jit_fun_key(fun)
    force? = Keyword.fetch!(compile_opts, :force)
    shape_key = PlanCache.build_jit_shape_key(args, dyn_map)

    plan =
      PlanCache.fetch_or_compile_jit_plan(
        fun,
        fun_key,
        shape_key,
        args,
        dyn_map,
        compile_opts,
        cache_opts,
        force?
      )

    PlanCache.execute_jit_plan(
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

  # BEAM's hard arity limit is 255; a closure capturing `fun` has max arity 254.
  for arity <- 0..254 do
    args = Macro.generate_arguments(arity, __MODULE__)

    defp wrap_arity(unquote(arity), fun) do
      fn unquote_splicing(args) -> fun.([unquote_splicing(args)]) end
    end
  end
end
