defmodule DarkFlameMaster.Dynamic.PlanCache do
  @moduledoc false

  alias DarkFlameMaster.{
    Backend,
    Coordinator,
    Dynamic,
    Graph,
    Toolchain
  }

  alias DarkFlameMaster.Dynamic.{Exec, Metal4, Opts, Plan, Schema}

  @max_cache_term_depth 64

  @doc false
  @spec fetch_or_compile_defn_plan(term(), list(), function(), keyword()) :: map()
  def fetch_or_compile_defn_plan(key_fun, vars, runtime_fun, opts) do
    norm_opts = Opts.normalize_opts!(opts, allow_nx_opts?: true)
    Dynamic.reject_cross_target_for_host_exec!(norm_opts)
    Schema.reject_vectorized_in_vars!(vars)
    force? = Keyword.fetch!(norm_opts, :force)
    hooks = Keyword.get(norm_opts, :hooks, %{})
    plan_opts = Keyword.put(norm_opts, :hooks, Opts.active_hook_markers(hooks))

    compile_now = fn call_opts ->
      composite_expr = runtime_fun.(vars)
      graph = Graph.from_expr(composite_expr, call_opts)

      relower_fn = fn ->
        Graph.from_expr(composite_expr, Keyword.put(call_opts, :inline_builtins, true))
      end

      Plan.build_plan_from_graph(graph, nil, call_opts, nil, true, relower_fn)
    end

    compile_uncached = fn ->
      composite_expr = runtime_fun.(vars)
      graph = Graph.from_expr(composite_expr, plan_opts)

      relower_fn = fn ->
        Graph.from_expr(composite_expr, Keyword.put(plan_opts, :inline_builtins, true))
      end

      cond do
        Graph.has_host_callbacks?(graph) ->
          Plan.build_plan_from_graph(graph, nil, plan_opts, nil, false, relower_fn)

        Keyword.fetch!(plan_opts, :device) == :gpu ->
          resolved_cuda_w4_mma =
            Toolchain.cuda_sm80_mma_gpu?(plan_opts) and
              not Toolchain.apple_metal4_mma_gpu?(plan_opts)

          gpu_opts = Keyword.put(plan_opts, :cuda_w4_mma, resolved_cuda_w4_mma)

          case Metal4.maybe_build_metal4_plan(graph, nil, gpu_opts, nil, false, relower_fn) do
            {:ok, plan} ->
              plan

            fallback when fallback in [:fallback, :fallback_uncached] ->
              needs_relower? =
                Graph.has_builtin_custom_kernels?(graph) or
                  Enum.any?(
                    graph.stages,
                    &match?({:top_k, %{k: k}} when is_integer(k) and k > 32, &1)
                  )

              fb_graph = if needs_relower?, do: relower_fn.(), else: graph

              if Graph.has_host_callbacks?(fb_graph) do
                Plan.build_plan_from_graph(fb_graph, nil, gpu_opts)
              else
                Plan.build_uncached_defn_mojo_plan(fb_graph, gpu_opts, force?)
              end
          end

        true ->
          Plan.build_uncached_defn_mojo_plan(graph, plan_opts, force?)
      end
    end

    plan =
      with {:ok, fun_key} <- jit_fun_key(key_fun),
           {:ok, vars_key} <- build_vars_cache_key(vars) do
        cache_key = {:dfm_defn_plan, fun_key, vars_key, Opts.cache_opts_key(plan_opts)}
        forced_marker = {:dfm_defn_forced, cache_key}

        if force? and Coordinator.cache_get(forced_marker) == :miss do
          Coordinator.cache_force_refresh(cache_key, fn ->
            plan = compile_now.(plan_opts)

            if Map.get(plan, :cache_plan?, true) do
              Coordinator.cache_put(forced_marker, true)
              {:store, strip_unkeyed_gpu_upload_opts(plan)}
            else
              {:skip, plan}
            end
          end)
          |> maybe_gc_coordinator_if_uncacheable()
        else
          normal_opts = Keyword.put(plan_opts, :force, false)

          Coordinator.cache_fetch_or_store(cache_key, fn ->
            plan = compile_now.(normal_opts)

            if Map.get(plan, :cache_plan?, true) do
              {:store, strip_unkeyed_gpu_upload_opts(plan)}
            else
              {:skip, plan}
            end
          end)
          |> maybe_gc_coordinator_if_uncacheable()
        end
      else
        _ -> compile_uncached.()
      end

    maybe_apply_call_gpu_upload_opts(plan, norm_opts)
  end

  @doc false
  def execute_jit_plan(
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
    plan = maybe_apply_call_gpu_upload_opts(plan, call_opts)

    if dyn_map != %{} and Map.get(plan, :domain_guards, []) != [] do
      {param_tensors, dims_tuple} =
        Schema.extract_and_validate_runtime_args!(plan.schema, runtime_args)

      violated =
        Enum.reject(plan.domain_guards, &Exec.domain_guard_satisfied?(&1, dims_tuple))

      cond do
        violated == [] ->
          Exec.run_plan_with_params(plan, param_tensors, dims_tuple, runtime_hooks)

        Enum.any?(violated, &Exec.shape_specialization_guard?/1) ->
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
            |> maybe_apply_call_gpu_upload_opts(call_opts)

          Dynamic.execute_plan(static_plan, runtime_args, runtime_hooks)

        true ->
          Exec.check_domain_guards!(plan.domain_guards, dims_tuple)
      end
    else
      Dynamic.execute_plan(plan, runtime_args, runtime_hooks)
    end
  end

  @unkeyed_gpu_memory_opt_keys [
    :gpu_memory_limit,
    :gpu_cache_limit,
    :pinned_staging_threshold,
    :pinned_staging_chunk_bytes
  ]

  @doc false
  def maybe_apply_call_gpu_upload_opts(%{segmented?: true, device: :gpu} = plan, call_opts)
      when is_list(call_opts) do
    upload_opts = build_call_gpu_upload_opts(plan.device_id, call_opts)

    plan
    |> Map.put(:gpu_upload_opts, upload_opts)
    |> Map.update(
      :root_scope,
      nil,
      &map_scope_plans(&1, fn sub -> maybe_apply_call_gpu_upload_opts(sub, call_opts) end)
    )
  end

  def maybe_apply_call_gpu_upload_opts(%{device: :gpu, metal4_plan: _} = plan, call_opts)
      when is_list(call_opts) do
    upload_opts = build_call_gpu_upload_opts(plan.device_id, call_opts)
    Map.put(plan, :gpu_upload_opts, upload_opts)
  end

  def maybe_apply_call_gpu_upload_opts(plan, _call_opts), do: plan

  @doc false
  def strip_unkeyed_gpu_upload_opts(%{segmented?: true, device: :gpu} = plan) do
    base = Map.get(plan, :gpu_upload_opts, device_id: plan.device_id)
    cleaned = Keyword.take(base, [:device_id, :gpu_memory_mode])

    plan
    |> Map.put(:gpu_upload_opts, cleaned)
    |> Map.update(:root_scope, nil, fn scope ->
      map_scope_plans(scope, &strip_unkeyed_gpu_upload_opts/1)
    end)
  end

  def strip_unkeyed_gpu_upload_opts(%{device: :gpu, metal4_plan: _} = plan) do
    base = Map.get(plan, :gpu_upload_opts, device_id: plan.device_id)
    cleaned = Keyword.take(base, [:device_id, :gpu_memory_mode])

    plan
    |> Map.put(:gpu_upload_opts, cleaned)
    |> Map.update(:fallback_ref, nil, &strip_fallback_ref_unkeyed_opts/1)
  end

  def strip_unkeyed_gpu_upload_opts(plan), do: plan

  defp build_call_gpu_upload_opts(device_id, call_opts) do
    [device_id: device_id] ++
      Keyword.take(call_opts, [:gpu_memory_mode | @unkeyed_gpu_memory_opt_keys])
  end

  defp strip_fallback_ref_unkeyed_opts({tag, a, fb_opts}) when is_list(fb_opts) do
    {tag, a, Keyword.drop(fb_opts, @unkeyed_gpu_memory_opt_keys)}
  end

  defp strip_fallback_ref_unkeyed_opts({tag, a, fb_opts, b}) when is_list(fb_opts) do
    {tag, a, Keyword.drop(fb_opts, @unkeyed_gpu_memory_opt_keys), b}
  end

  defp strip_fallback_ref_unkeyed_opts(other), do: other

  defp map_scope_plans(%{steps: steps} = scope, fun) when is_list(steps) do
    %{scope | steps: Enum.map(steps, &map_step_plans(&1, fun))}
  end

  defp map_scope_plans(other, _fun), do: other

  defp map_step_plans({:mojo_segment, %{plan: sub_plan} = seg}, fun) do
    {:mojo_segment, %{seg | plan: fun.(sub_plan)}}
  end

  defp map_step_plans({:cond_host, %{clauses: clauses, else_plan: else_plan} = st}, fun) do
    mapped_clauses =
      Enum.map(clauses, fn c ->
        %{
          c
          | pred_plan: map_scope_plans(c.pred_plan, fun),
            branch_plan: map_scope_plans(c.branch_plan, fun)
        }
      end)

    {:cond_host, %{st | clauses: mapped_clauses, else_plan: map_scope_plans(else_plan, fun)}}
  end

  defp map_step_plans({:while_host, %{cond_plan: cond_plan, body_plan: body_plan} = st}, fun) do
    {:while_host,
     %{
       st
       | cond_plan: map_scope_plans(cond_plan, fun),
         body_plan: map_scope_plans(body_plan, fun)
     }}
  end

  defp map_step_plans(other, _fun), do: other

  ## JIT Caching Helpers

  @doc false
  def parse_dynamic_specs!(specs, arity) when is_list(specs) do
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

  def parse_dynamic_specs!(other, _arity) do
    raise ArgumentError, "expected :dynamic to be a list, got: #{inspect(other)}"
  end

  @doc false
  def fetch_or_compile_jit_plan(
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
    plan_opts = Keyword.put(compile_opts, :hooks, Opts.active_hook_markers(hooks))

    allow_fallback? = dyn_map != %{}

    compile_entry = fn template_args, cache_spec? ->
      if allow_fallback? do
        try do
          plan =
            Dynamic.compile_plan_normalized(fun, template_args, plan_opts, true, cache_spec?)

          if Map.get(plan, :cache_plan?, true) do
            {:store, strip_unkeyed_gpu_upload_opts(plan)}
          else
            {:skip, plan}
          end
        catch
          :throw, {:dfm_linalg_aspect_straddle, _op, _m, _n} ->
            {:skip, :dfm_linalg_aspect_straddle}

          :throw, {:dfm_dynamic_fallback_static, _reason} ->
            {:skip, :dfm_dynamic_fallback_static}
        end
      else
        plan =
          Dynamic.compile_plan_normalized(fun, template_args, plan_opts, false, cache_spec?)

        if Map.get(plan, :cache_plan?, true) do
          {:store, strip_unkeyed_gpu_upload_opts(plan)}
        else
          {:skip, plan}
        end
      end
    end

    result =
      with {:ok, fkey} <- fun_key,
           {:ok, norm_shape_key} <- normalize_cache_term(shape_key) do
        cache_key = {:dfm_jit, fkey, norm_shape_key, cache_opts}

        if force? do
          template_args = Schema.build_jit_template_args(runtime_args, dyn_map)

          Coordinator.cache_force_refresh(cache_key, fn ->
            compile_entry.(template_args, true)
          end)
          |> maybe_gc_coordinator_if_uncacheable()
        else
          case Coordinator.cache_get(cache_key) do
            {:ok, plan} ->
              plan

            :miss ->
              template_args = Schema.build_jit_template_args(runtime_args, dyn_map)

              Coordinator.cache_fetch_or_store(cache_key, fn ->
                compile_entry.(template_args, true)
              end)
              |> maybe_gc_coordinator_if_uncacheable()
          end
        end
      else
        _ ->
          template_args = Schema.build_jit_template_args(runtime_args, dyn_map)

          case compile_entry.(template_args, false) do
            {:store, plan} -> plan
            {:skip, reason} -> reason
          end
      end

    case result do
      fallback
      when fallback in [:dfm_linalg_aspect_straddle, :dfm_dynamic_fallback_static] and
             allow_fallback? ->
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

  defp maybe_gc_coordinator_if_uncacheable(%{cache_plan?: false} = plan) do
    case Process.whereis(Coordinator) do
      pid when is_pid(pid) -> :erlang.garbage_collect(pid)
      _ -> :ok
    end

    plan
  end

  defp maybe_gc_coordinator_if_uncacheable(other), do: other

  @doc false
  def jit_fun_key(term), do: jit_fun_key(term, 0)

  def jit_fun_key(_term, depth) when depth > @max_cache_term_depth, do: :uncacheable

  def jit_fun_key(fun, depth) when is_function(fun) do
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

  def jit_fun_key(other, depth) do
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

  @doc false
  def build_jit_shape_key(runtime_args, dyn_map) do
    {keys_rev, matched} =
      runtime_args
      |> Enum.with_index()
      |> Enum.reduce({[], MapSet.new()}, fn {arg, idx}, {acc, seen} ->
        if Schema.non_container_arg?(arg) do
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
    Schema.reject_vectorized!(t)
    loc = {arg_idx, path}

    case Map.get(dyn_map, loc) do
      nil ->
        {{:t, t.shape, t.type, t.names, t.vectorized_axes, t.donatable?}, seen}

      axis_specs ->
        {{:d, Schema.apply_dyn_axes!(t.shape, axis_specs, arg_idx, path), t.type, t.names,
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
    Schema.reject_lazy_only_container!(struct)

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
end
