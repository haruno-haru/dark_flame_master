defmodule DarkFlameMaster.Segmented do
  @moduledoc false

  alias DarkFlameMaster.{Backend, Donation, Dynamic, GPU, Graph, SymDim}
  alias DarkFlameMaster.Dynamic.{Metal4, PlanCache}
  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Defn.Composite

  @doc false
  @spec compile_plan(Graph.t(), map() | nil, keyword(), map(), boolean()) :: map()
  def compile_plan(
        %Graph{} = graph,
        schema,
        norm_opts,
        reused_handles \\ %{},
        ephemeral_uploads? \\ false
      ) do
    device = Keyword.fetch!(norm_opts, :device)
    device_id = Keyword.fetch!(norm_opts, :device_id)

    {embedded_tensors, uploaded_rev} =
      Enum.reduce(graph.inputs, {%{}, []}, fn
        %{kind: :embedded, node_id: nid, binary: bin, shape: shape, type: type}, {acc, up_acc} ->
          try do
            case device do
              :gpu ->
                case Map.fetch(reused_handles, nid) do
                  {:ok, handle} ->
                    {Map.put(acc, nid, wrap_gpu_embedded_tensor(handle, shape, type, device_id)),
                     up_acc}

                  :error ->
                    tensor = upload_gpu_embedded_tensor!(bin, shape, type, device_id, norm_opts)
                    {Map.put(acc, nid, tensor), [tensor.data.ref | up_acc]}
                end

              :cpu ->
                tensor = %Nx.Tensor{
                  shape: shape,
                  type: type,
                  names: List.duplicate(nil, tuple_size(shape)),
                  data: %Backend{ref: bin, device: :cpu, device_id: nil},
                  donatable?: false
                }

                {Map.put(acc, nid, tensor), up_acc}
            end
          rescue
            e ->
              Enum.each(up_acc, &GPU.deallocate/1)
              reraise e, __STACKTRACE__
          catch
            kind, reason ->
              Enum.each(up_acc, &GPU.deallocate/1)
              :erlang.raise(kind, reason, __STACKTRACE__)
          end

        _, pair ->
          pair
      end)

    plan =
      try do
        build_segmented_plan(graph, schema, norm_opts, embedded_tensors, nil)
      rescue
        e ->
          Enum.each(uploaded_rev, &GPU.deallocate/1)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          Enum.each(uploaded_rev, &GPU.deallocate/1)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end

    if ephemeral_uploads? and uploaded_rev != [] do
      Map.put(plan, :ephemeral_embedded_handles, uploaded_rev)
    else
      plan
    end
  end

  @doc false
  @spec compile_plan_template(Graph.t(), map() | nil, keyword(), MapSet.t()) :: map()
  def compile_plan_template(%Graph{} = graph, schema, norm_opts, reused_ids) do
    embedded_specs =
      Enum.reduce(graph.inputs, %{}, fn
        %{kind: :embedded, node_id: nid, shape: shape, type: type}, acc ->
          kind = if MapSet.member?(reused_ids, nid), do: :reused, else: :from_blob
          Map.put(acc, nid, {kind, shape, type})

        _, acc ->
          acc
      end)

    build_segmented_plan(graph, schema, norm_opts, %{}, embedded_specs)
  end

  @doc false
  @spec materialize_gpu_fallback_plan(map(), map() | nil, Graph.t() | binary(), map(), keyword()) ::
          map()
  def materialize_gpu_fallback_plan(template, schema, fb_graph_or_blob, reused_handles, opts) do
    embedded_specs = Map.get(template, :embedded_specs, %{})
    device_id = template.device_id

    blob_bins =
      if Enum.any?(embedded_specs, fn {_nid, {kind, _, _}} -> kind == :from_blob end) do
        fb_graph =
          case fb_graph_or_blob do
            %Graph{} = g -> g
            bin when is_binary(bin) -> :erlang.binary_to_term(bin)
          end

        Map.new(fb_graph.inputs, fn
          %{kind: :embedded, node_id: nid, binary: bin} -> {nid, bin}
          %{node_id: nid} -> {nid, nil}
        end)
      else
        %{}
      end

    {embedded_tensors, uploaded_rev} =
      Enum.reduce(embedded_specs, {%{}, []}, fn {nid, spec}, {acc, up_acc} ->
        try do
          case spec do
            {:reused, shape, type} ->
              handle = Map.fetch!(reused_handles, nid)

              {Map.put(acc, nid, wrap_gpu_embedded_tensor(handle, shape, type, device_id)),
               up_acc}

            {:from_blob, shape, type} ->
              bin = Map.fetch!(blob_bins, nid)
              tensor = upload_gpu_embedded_tensor!(bin, shape, type, device_id, opts)
              {Map.put(acc, nid, tensor), [tensor.data.ref | up_acc]}
          end
        rescue
          e ->
            Enum.each(up_acc, &GPU.deallocate/1)
            reraise e, __STACKTRACE__
        catch
          kind, reason ->
            Enum.each(up_acc, &GPU.deallocate/1)
            :erlang.raise(kind, reason, __STACKTRACE__)
        end
      end)

    template
    |> Map.delete(:embedded_specs)
    |> Map.put(:embedded_tensors, embedded_tensors)
    |> Map.put(:ephemeral_embedded_handles, uploaded_rev)
    |> Map.put(:schema, schema)
    |> PlanCache.maybe_apply_call_gpu_upload_opts(opts)
  end

  defp wrap_gpu_embedded_tensor(handle, shape, type, device_id) do
    %Nx.Tensor{
      shape: shape,
      type: type,
      names: List.duplicate(nil, tuple_size(shape)),
      data: %Backend{ref: handle, device: :gpu, device_id: device_id},
      donatable?: false
    }
  end

  defp upload_gpu_embedded_tensor!(bin, shape, type, device_id, norm_opts) do
    case GPU.from_binary(bin, norm_opts) do
      {:ok, handle} ->
        wrap_gpu_embedded_tensor(handle, shape, type, device_id)

      {:error, %OutOfMemoryError{} = err} ->
        raise err

      {:error, reason} ->
        raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
    end
  end

  defp build_segmented_plan(graph, schema, norm_opts, embedded_tensors, embedded_specs) do
    device = Keyword.fetch!(norm_opts, :device)
    device_id = Keyword.fetch!(norm_opts, :device_id)
    output_backend = Keyword.fetch!(norm_opts, :output_backend)

    param_inputs =
      for %{kind: :param} = inp <- graph.inputs do
        %{node_id: inp.node_id, param_idx: inp.param_idx, donatable?: inp.donatable?}
      end

    init_donatable =
      for %{node_id: nid, donatable?: true} <- param_inputs, into: %{}, do: {nid, true}

    scope_out_ids = Enum.map(graph.outputs, & &1.node_id)

    root_scope =
      compile_scope(
        graph.stages,
        graph.nodes,
        scope_out_ids,
        init_donatable,
        %{},
        graph.target,
        graph.dynamic_dims,
        norm_opts
      )

    gpu_upload_opts =
      if device == :gpu do
        Keyword.take(norm_opts, [
          :device_id,
          :gpu_memory_mode,
          :gpu_memory_limit,
          :gpu_cache_limit,
          :pinned_staging_threshold,
          :pinned_staging_chunk_bytes
        ])
      else
        []
      end

    output_template = Metal4.detach_binaries(graph.output_template)

    plan = %{
      segmented?: true,
      device: device,
      device_id: device_id,
      gpu_upload_opts: gpu_upload_opts,
      output_backend: output_backend,
      embedded_tensors: embedded_tensors,
      param_inputs: param_inputs,
      root_scope: root_scope,
      outputs: Enum.map(graph.outputs, &%{node_id: &1.node_id, shape: &1.shape, type: &1.type}),
      output_template: output_template,
      domain_guards: graph.domain_guards,
      schema: schema
    }

    plan =
      if embedded_specs != nil do
        Map.put(plan, :embedded_specs, embedded_specs)
      else
        plan
      end

    check_binary_pins? = device == :gpu

    if scope_cacheable?(root_scope, check_binary_pins?) and
         not Metal4.term_has_embedded_gpu_handle?(output_template, check_binary_pins?) do
      plan
    else
      Map.put(plan, :cache_plan?, false)
    end
  end

  defp scope_cacheable?(%{steps: steps}, check_binary_pins?) do
    Enum.all?(steps, fn
      {:mojo_segment, %{plan: seg_plan}} ->
        Map.get(seg_plan, :cache_plan?, true)

      {:io_call, st} ->
        not Metal4.term_has_embedded_gpu_handle?(st.callback_spec, check_binary_pins?) and
          not Metal4.term_has_embedded_gpu_handle?(st.in_template, check_binary_pins?)

      {:runtime_call, st} ->
        not Metal4.term_has_embedded_gpu_handle?(st.callback, check_binary_pins?) and
          not Metal4.term_has_embedded_gpu_handle?(st.rc_opts, check_binary_pins?) and
          not Metal4.term_has_embedded_gpu_handle?(st.in_template, check_binary_pins?) and
          not Metal4.term_has_embedded_gpu_handle?(st.out_template, check_binary_pins?)

      {:cond_host, %{clauses: clauses, else_plan: else_plan}} ->
        Enum.all?(clauses, fn c ->
          scope_cacheable?(c.pred_plan, check_binary_pins?) and
            scope_cacheable?(c.branch_plan, check_binary_pins?)
        end) and scope_cacheable?(else_plan, check_binary_pins?)

      {:while_host, %{cond_plan: cond_plan, body_plan: body_plan}} ->
        scope_cacheable?(cond_plan, check_binary_pins?) and
          scope_cacheable?(body_plan, check_binary_pins?)

      _ ->
        true
    end)
  end

  @doc false
  @spec execute(map(), tuple(), tuple(), map()) :: Nx.Container.t()
  def execute(%{segmented?: true} = plan, param_tensors, dims_tuple, runtime_hooks \\ %{}) do
    exec_plan = Map.put(plan, :runtime_hooks, runtime_hooks || %{})
    owner_key = {:dfm_seg_owned, make_ref()}
    kept_key = {:dfm_seg_kept, make_ref()}

    init_owned =
      plan
      |> Map.get(:ephemeral_embedded_handles, [])
      |> Map.new(&{&1, true})

    Process.put(owner_key, init_owned)
    Process.put(kept_key, %{})

    try do
      if plan.domain_guards != [] do
        Dynamic.check_domain_guards!(plan.domain_guards, dims_tuple)
      end

      upload_opts = Map.get(exec_plan, :gpu_upload_opts, device_id: exec_plan.device_id)

      env =
        Enum.reduce(exec_plan.param_inputs, exec_plan.embedded_tensors, fn %{
                                                                             node_id: nid,
                                                                             param_idx: pidx
                                                                           },
                                                                           acc ->
          raw = elem(param_tensors, pidx)

          dev_t =
            ensure_param_on_device!(
              raw,
              exec_plan.device,
              exec_plan.device_id,
              upload_opts,
              owner_key
            )

          Map.put(acc, nid, dev_t)
        end)

      final_env = execute_scope(exec_plan.root_scope, env, dims_tuple, exec_plan, owner_key)
      out_tensors = Enum.map(exec_plan.outputs, &Map.fetch!(final_env, &1.node_id))
      out_shapes = Enum.map(exec_plan.outputs, &SymDim.eval_shape(&1.shape, dims_tuple))

      finalize_outputs(
        exec_plan,
        param_tensors,
        out_tensors,
        out_shapes,
        owner_key,
        kept_key
      )
    after
      owned = Process.delete(owner_key) || %{}
      kept = Process.delete(kept_key) || %{}

      if plan.device == :gpu do
        Enum.each(owned, fn {ref, _} ->
          unless Map.has_key?(kept, ref) do
            GPU.deallocate(ref)
          end
        end)
      end
    end
  end

  ## Scope Compilation

  defp compile_scope(
         stages,
         nodes,
         scope_out_ids,
         init_donatable_map,
         loop_outer_map,
         target,
         dynamic_dims,
         norm_opts,
         domain_guards \\ []
       ) do
    runs = split_runs(stages)
    exposed_map = collect_exposed_ids(stages, %{})
    scope_out_map = Map.new(scope_out_ids, &{&1, true})

    # Compute last step index that reads each node ID across this scope.
    last_use_map =
      runs
      |> Enum.with_index()
      |> Enum.reduce(%{}, fn {run, step_idx}, acc ->
        reads = run_external_reads(run)
        Enum.reduce(reads, acc, fn nid, m -> Map.put(m, nid, step_idx) end)
      end)

    seg_opts = Keyword.put(norm_opts, :output_backend, Backend)

    {steps_rev, _known_donatable} =
      runs
      |> Enum.with_index()
      |> Enum.reduce({[], init_donatable_map}, fn {run, step_idx}, {steps_acc, donatable_acc} ->
        case run do
          {:pure, pure_stages} ->
            produced =
              Enum.reduce(pure_stages, MapSet.new(), fn s, acc ->
                Enum.reduce(Graph.stage_writes_list(s), acc, &MapSet.put(&2, &1))
              end)

            live_out_ids =
              produced
              |> MapSet.to_list()
              |> Enum.filter(fn nid ->
                Map.get(last_use_map, nid, -1) > step_idx or Map.has_key?(scope_out_map, nid)
              end)
              |> Enum.sort()

            if live_out_ids == [] do
              {steps_acc, donatable_acc}
            else
              ext_in_ids =
                pure_stages
                |> Enum.flat_map(&Graph.stage_reads_list/1)
                |> Enum.uniq()
                |> Enum.reject(&MapSet.member?(produced, &1))
                |> Enum.sort()

              in_specs =
                Enum.map(ext_in_ids, fn nid ->
                  can_donate? =
                    Donation.segment_input_donatable?(
                      nid,
                      step_idx,
                      last_use_map,
                      scope_out_map,
                      exposed_map,
                      donatable_acc,
                      loop_outer_map
                    )

                  {nid, can_donate?}
                end)

              seg_graph =
                Graph.build_segment_graph(
                  pure_stages,
                  nodes,
                  in_specs,
                  live_out_ids,
                  target,
                  dynamic_dims
                )

              seg_plan = Dynamic.build_single_plan(seg_graph, nil, seg_opts)

              dead_after_ids =
                Enum.filter(ext_in_ids, fn nid ->
                  Map.get(last_use_map, nid, step_idx) <= step_idx and
                    not Map.has_key?(scope_out_map, nid) and
                    not Map.has_key?(loop_outer_map, nid)
                end)

              live_after_ids =
                (Map.keys(scope_out_map) ++
                   Map.keys(loop_outer_map) ++
                   for({nid, last_idx} <- last_use_map, last_idx > step_idx, do: nid))
                |> Enum.uniq()
                |> Enum.sort()

              step =
                {:mojo_segment,
                 %{
                   plan: seg_plan,
                   in_ids: ext_in_ids,
                   out_ids: live_out_ids,
                   donatable_in_flags: Enum.map(in_specs, &elem(&1, 1)),
                   dead_after_ids: dead_after_ids,
                   live_after_ids: live_after_ids
                 }}

              # Fresh outputs produced by a pure Mojo segment are owned intermediates eligible
              # for downstream donation unless exposed to a callback or live at scope exit.
              next_donatable =
                Enum.reduce(live_out_ids, donatable_acc, fn oid, m ->
                  if Map.has_key?(exposed_map, oid), do: m, else: Map.put(m, oid, true)
                end)

              {[step | steps_acc], next_donatable}
            end

          {:host, {:io_call, st}} ->
            {[{:io_call, Metal4.detach_binaries(st)} | steps_acc], donatable_acc}

          {:host, {:runtime_call, st}} ->
            {[{:runtime_call, Metal4.detach_binaries(st)} | steps_acc], donatable_acc}

          {:host, {:cond, st}} ->
            cond_outer =
              Enum.reduce(st.inputs, loop_outer_map, fn nid, m -> Map.put(m, nid, true) end)

            compiled_clauses =
              Enum.map(st.clauses, fn c ->
                pred_plan =
                  compile_scope(
                    c.pred_sub.stages,
                    nodes,
                    c.pred_sub.output_ids,
                    %{},
                    cond_outer,
                    target,
                    dynamic_dims,
                    norm_opts,
                    Map.get(c.pred_sub, :domain_guards, [])
                  )

                branch_plan =
                  compile_scope(
                    c.branch_sub.stages,
                    nodes,
                    c.branch_sub.output_ids,
                    %{},
                    cond_outer,
                    target,
                    dynamic_dims,
                    norm_opts,
                    Map.get(c.branch_sub, :domain_guards, [])
                  )

                %{pred_plan: pred_plan, branch_plan: branch_plan}
              end)

            else_plan =
              compile_scope(
                st.else_sub.stages,
                nodes,
                st.else_sub.output_ids,
                %{},
                cond_outer,
                target,
                dynamic_dims,
                norm_opts,
                Map.get(st.else_sub, :domain_guards, [])
              )

            step =
              {:cond_host,
               %{
                 clauses: compiled_clauses,
                 else_plan: else_plan,
                 out_ids: st.outputs
               }}

            {[step | steps_acc], donatable_acc}

          {:host, {:while, st}} ->
            inner_outer =
              Enum.reduce(st.inputs ++ st.state_ids, loop_outer_map, fn nid, m ->
                Map.put(m, nid, true)
              end)

            cond_plan =
              compile_scope(
                st.cond_sub.stages,
                nodes,
                st.cond_sub.output_ids,
                %{},
                inner_outer,
                target,
                dynamic_dims,
                norm_opts,
                Map.get(st.cond_sub, :domain_guards, [])
              )

            body_plan =
              compile_scope(
                st.body_sub.stages,
                nodes,
                st.body_sub.output_ids,
                %{},
                inner_outer,
                target,
                dynamic_dims,
                norm_opts,
                Map.get(st.body_sub, :domain_guards, [])
              )

            step =
              {:while_host,
               %{
                 init_ids: st.init_ids,
                 state_ids: st.state_ids,
                 cond_plan: cond_plan,
                 body_plan: body_plan,
                 out_ids: st.outputs
               }}

            {[step | steps_acc], donatable_acc}
        end
      end)

    scope = %{steps: Enum.reverse(steps_rev), output_ids: scope_out_ids}
    if domain_guards == [], do: scope, else: Map.put(scope, :domain_guards, domain_guards)
  end

  defp split_runs(stages) do
    stages
    |> Enum.reduce([], fn stage, acc ->
      if Graph.stage_has_host_callbacks?(stage) do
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

  defp run_external_reads({:host, stage}), do: Graph.stage_reads_list(stage)

  defp run_external_reads({:pure, pure_stages}) do
    produced =
      Enum.reduce(pure_stages, MapSet.new(), fn s, acc ->
        Enum.reduce(Graph.stage_writes_list(s), acc, &MapSet.put(&2, &1))
      end)

    pure_stages
    |> Enum.flat_map(&Graph.stage_reads_list/1)
    |> Enum.uniq()
    |> Enum.reject(&MapSet.member?(produced, &1))
  end

  defp collect_exposed_ids(stages, acc) do
    Enum.reduce(stages, acc, fn
      {:io_call, st}, m ->
        Enum.reduce(st.inputs ++ st.outputs, m, &Map.put(&2, &1, true))

      {:runtime_call, st}, m ->
        Enum.reduce(st.inputs ++ st.outputs, m, &Map.put(&2, &1, true))

      {:cond, st}, m ->
        m =
          Enum.reduce(st.clauses, m, fn c, inner ->
            inner = collect_exposed_ids(c.pred_sub.stages, inner)
            collect_exposed_ids(c.branch_sub.stages, inner)
          end)

        collect_exposed_ids(st.else_sub.stages, m)

      {:while, st}, m ->
        m = collect_exposed_ids(st.cond_sub.stages, m)
        collect_exposed_ids(st.body_sub.stages, m)

      _stage, m ->
        m
    end)
  end

  ## Scope Execution

  defp execute_scope(%{steps: steps} = scope, env, dims_tuple, plan, owner_key) do
    case Map.get(scope, :domain_guards, []) do
      [] -> :ok
      guards -> Dynamic.check_domain_guards!(guards, dims_tuple)
    end

    Enum.reduce(steps, env, fn step, cur_env ->
      execute_step(step, cur_env, dims_tuple, plan, owner_key)
    end)
  end

  defp execute_step({:mojo_segment, seg}, env, dims_tuple, plan, owner_key) do
    owned = Process.get(owner_key) || %{}

    live_before_refs =
      if plan.device == :gpu do
        Enum.reduce(seg.live_after_ids, MapSet.new(), fn lid, acc ->
          case Map.get(env, lid) do
            %Nx.Tensor{data: %Backend{device: :gpu, ref: r}} -> MapSet.put(acc, r)
            _ -> acc
          end
        end)
      else
        MapSet.new()
      end

    seg_params =
      Enum.zip(seg.in_ids, seg.donatable_in_flags)
      |> Enum.map(fn {nid, can_donate?} ->
        t = Map.fetch!(env, nid)

        allow_runtime_donate? =
          can_donate? and
            (plan.device != :gpu or not MapSet.member?(live_before_refs, t.data.ref)) and
            (t.donatable? or (plan.device == :gpu and Map.has_key?(owned, t.data.ref)))

        %{t | donatable?: allow_runtime_donate?}
      end)
      |> List.to_tuple()

    out_tuple = Dynamic.execute_plan_with_dims(seg.plan, seg_params, dims_tuple)
    out_list = Tuple.to_list(out_tuple)

    if plan.device == :gpu do
      Enum.each(out_list, fn %Nx.Tensor{data: %Backend{ref: ref}} ->
        track_owned(owner_key, ref)
      end)
    end

    new_env =
      Enum.zip(seg.out_ids, out_list)
      |> Enum.reduce(env, fn {oid, t}, acc ->
        Map.put(acc, oid, %{t | donatable?: false})
      end)

    # Eagerly release dead internal GPU buffers no longer needed in this scope.
    if plan.device == :gpu and seg.dead_after_ids != [] do
      out_refs = MapSet.new(out_list, & &1.data.ref)

      live_refs =
        Enum.reduce(seg.live_after_ids, out_refs, fn lid, acc ->
          case Map.get(new_env, lid) do
            %Nx.Tensor{data: %Backend{device: :gpu, ref: r}} -> MapSet.put(acc, r)
            _ -> acc
          end
        end)

      cur_owned = Process.get(owner_key) || %{}

      updated_owned =
        Enum.reduce(seg.dead_after_ids, cur_owned, fn nid, own ->
          case Map.get(env, nid) do
            %Nx.Tensor{data: %Backend{device: :gpu, ref: ref}} ->
              if Map.has_key?(own, ref) and not MapSet.member?(live_refs, ref) do
                GPU.deallocate(ref)
                Map.delete(own, ref)
              else
                own
              end

            _ ->
              own
          end
        end)

      Process.put(owner_key, updated_owned)
    end

    new_env
  end

  defp execute_step({:io_call, st}, env, _dims_tuple, plan, _owner_key) do
    callback =
      case st.callback_spec do
        {:fn, fun} -> fun
        {:named, name, default_cb} -> Map.get(plan.runtime_hooks, name) || default_cb
      end

    if is_function(callback, 1) do
      delivered = reconstruct_callback_input(st.in_template, st.inputs, env, plan.device)
      _ = callback.(delivered)
    end

    Enum.zip(st.outputs, st.inputs)
    |> Enum.reduce(env, fn {oid, iid}, acc ->
      t = Map.fetch!(acc, iid)
      Map.put(acc, oid, %{t | donatable?: false})
    end)
  end

  defp execute_step({:runtime_call, st}, env, dims_tuple, plan, owner_key) do
    delivered = reconstruct_callback_input(st.in_template, st.inputs, env, plan.device)
    result = st.callback.(delivered, st.rc_opts)

    expected_shapes = Enum.map(st.out_shapes, &SymDim.eval_shape(&1, dims_tuple))

    {expected_template, []} =
      Composite.traverse(st.out_template, expected_shapes, fn tmpl, [sh | rest] ->
        {%{tmpl | shape: sh}, rest}
      end)

    compatible? =
      Nx.with_default_backend(Nx.BinaryBackend, fn ->
        Nx.compatible?(expected_template, result)
      end)

    unless compatible? do
      raise ArgumentError,
            "expected the runtime_call function to match the given output template #{inspect(expected_template)}, got: #{inspect(result)}"
    end

    res_leaves = Composite.flatten_list([result])
    upload_opts = Map.get(plan, :gpu_upload_opts, device_id: plan.device_id)

    Enum.zip(st.outputs, res_leaves)
    |> Enum.reduce(env, fn {oid, leaf}, acc ->
      tensor_leaf =
        if is_struct(leaf, Nx.Tensor) do
          leaf
        else
          Nx.with_default_backend(Nx.BinaryBackend, fn -> Nx.to_tensor(leaf) end)
        end

      dev_leaf =
        ensure_runtime_call_output_on_device!(
          tensor_leaf,
          plan.device,
          plan.device_id,
          upload_opts,
          owner_key
        )

      Map.put(acc, oid, %{dev_leaf | donatable?: false})
    end)
  end

  defp execute_step({:cond_host, cond_st}, env, dims_tuple, plan, owner_key) do
    chosen_vals =
      eval_cond_clauses(cond_st.clauses, cond_st.else_plan, env, dims_tuple, plan, owner_key)

    Enum.zip(cond_st.out_ids, chosen_vals)
    |> Enum.reduce(env, fn {oid, t}, acc ->
      Map.put(acc, oid, %{t | donatable?: false})
    end)
  end

  defp execute_step({:while_host, w}, env, dims_tuple, plan, owner_key) do
    init_vals = Enum.map(w.init_ids, fn iid -> %{Map.fetch!(env, iid) | donatable?: false} end)

    outer_refs =
      if plan.device == :gpu do
        Enum.reduce(env, MapSet.new(), fn
          {_nid, %Nx.Tensor{data: %Backend{device: :gpu, ref: ref}}}, acc ->
            MapSet.put(acc, ref)

          _, acc ->
            acc
        end)
      else
        MapSet.new()
      end

    final_vals =
      eval_while_loop(
        init_vals,
        w.state_ids,
        w.cond_plan,
        w.body_plan,
        env,
        outer_refs,
        dims_tuple,
        plan,
        owner_key
      )

    Enum.zip(w.out_ids, final_vals)
    |> Enum.reduce(env, fn {oid, t}, acc ->
      Map.put(acc, oid, %{t | donatable?: false})
    end)
  end

  defp eval_cond_clauses([], else_plan, env, dims_tuple, plan, owner_key) do
    branch_env = execute_scope(else_plan, env, dims_tuple, plan, owner_key)
    Enum.map(else_plan.output_ids, &Map.fetch!(branch_env, &1))
  end

  defp eval_cond_clauses([clause | rest], else_plan, env, dims_tuple, plan, owner_key) do
    pred_env = execute_scope(clause.pred_plan, env, dims_tuple, plan, owner_key)
    [pred_id] = clause.pred_plan.output_ids
    pred_t = Map.fetch!(pred_env, pred_id)

    if Nx.to_number(pred_t) != 0 do
      branch_env = execute_scope(clause.branch_plan, pred_env, dims_tuple, plan, owner_key)
      Enum.map(clause.branch_plan.output_ids, &Map.fetch!(branch_env, &1))
    else
      eval_cond_clauses(rest, else_plan, pred_env, dims_tuple, plan, owner_key)
    end
  end

  defp eval_while_loop(
         state_vals,
         state_ids,
         cond_plan,
         body_plan,
         outer_env,
         outer_refs,
         dims_tuple,
         plan,
         owner_key
       ) do
    loop_env =
      Enum.zip(state_ids, state_vals)
      |> Enum.reduce(outer_env, fn {sid, t}, acc ->
        Map.put(acc, sid, %{t | donatable?: false})
      end)

    cond_env = execute_scope(cond_plan, loop_env, dims_tuple, plan, owner_key)
    [pred_id] = cond_plan.output_ids
    pred_t = Map.fetch!(cond_env, pred_id)

    if Nx.to_number(pred_t) != 0 do
      body_env = execute_scope(body_plan, loop_env, dims_tuple, plan, owner_key)
      next_vals = Enum.map(body_plan.output_ids, &Map.fetch!(body_env, &1))

      # Release owned GPU buffers from the completed iteration that are neither
      # outer captures nor part of next_vals so long loops stay O(1) VRAM.
      if plan.device == :gpu do
        keep_refs =
          Enum.reduce(next_vals, outer_refs, fn
            %Nx.Tensor{data: %Backend{device: :gpu, ref: ref}}, acc -> MapSet.put(acc, ref)
            _, acc -> acc
          end)

        cur_owned = Process.get(owner_key) || %{}

        updated_owned =
          Enum.reduce(cur_owned, %{}, fn {ref, true}, acc ->
            if MapSet.member?(keep_refs, ref) do
              Map.put(acc, ref, true)
            else
              GPU.deallocate(ref)
              acc
            end
          end)

        Process.put(owner_key, updated_owned)
      end

      eval_while_loop(
        next_vals,
        state_ids,
        cond_plan,
        body_plan,
        outer_env,
        outer_refs,
        dims_tuple,
        plan,
        owner_key
      )
    else
      if plan.device == :gpu do
        keep_refs =
          Enum.reduce(state_vals, outer_refs, fn
            %Nx.Tensor{data: %Backend{device: :gpu, ref: ref}}, acc -> MapSet.put(acc, ref)
            _, acc -> acc
          end)

        cur_owned = Process.get(owner_key) || %{}

        updated_owned =
          Enum.reduce(cur_owned, %{}, fn {ref, true}, acc ->
            if MapSet.member?(keep_refs, ref) do
              Map.put(acc, ref, true)
            else
              GPU.deallocate(ref)
              acc
            end
          end)

        Process.put(owner_key, updated_owned)
      end

      state_vals
    end
  end

  ## Device Placement, Callback Delivery & Output Finalization

  defp reconstruct_callback_input(in_template, in_ids, env, device) do
    {container, []} =
      Composite.traverse(in_template, in_ids, fn tmpl, [nid | rest] ->
        t = Map.fetch!(env, nid)
        {deliver_callback_tensor(t, tmpl, device), rest}
      end)

    container
  end

  # Deliver device-resident DarkFlameMaster.Backend tensors with ZERO implicit GPU->CPU copy.
  # On GPU, alias the handle via GPU.alias/1 so even if user callback calls
  # Nx.backend_deallocate/1 or Nx.backend_transfer/2, the downstream graph buffer stays live.
  defp deliver_callback_tensor(
         %Nx.Tensor{data: %Backend{device: :gpu, ref: ref} = data} = t,
         tmpl,
         :gpu
       ) do
    aliased_ref = alias_gpu_ref!(ref)
    %{t | names: tmpl.names, data: %{data | ref: aliased_ref}, donatable?: false}
  end

  defp deliver_callback_tensor(%Nx.Tensor{} = t, tmpl, :cpu) do
    %{t | names: tmpl.names, donatable?: false}
  end

  defp ensure_param_on_device!(
         %Nx.Tensor{vectorized_axes: [], data: %Backend{device: :gpu, device_id: did}} = t,
         :gpu,
         did,
         _upload_opts,
         _owner_key
       ) do
    t
  end

  defp ensure_param_on_device!(
         %Nx.Tensor{data: %Backend{device: :gpu, device_id: other_id}},
         :gpu,
         did,
         _upload_opts,
         _owner_key
       ) do
    raise ArgumentError,
          "GPU tensor on device #{other_id} cannot be passed to a kernel compiled for device #{did}"
  end

  defp ensure_param_on_device!(%Nx.Tensor{} = t, :gpu, did, upload_opts, owner_key) do
    bin = Dynamic.tensor_to_binary(t)

    case GPU.from_binary(bin, upload_opts) do
      {:ok, ref} ->
        track_owned(owner_key, ref)
        %{t | data: %Backend{ref: ref, device: :gpu, device_id: did}, donatable?: false}

      {:error, %OutOfMemoryError{} = err} ->
        raise err

      {:error, reason} ->
        raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
    end
  end

  defp ensure_param_on_device!(
         %Nx.Tensor{vectorized_axes: [], data: %Backend{device: :cpu}} = t,
         :cpu,
         _did,
         _upload_opts,
         _owner_key
       ) do
    t
  end

  defp ensure_param_on_device!(%Nx.Tensor{} = t, :cpu, _did, _upload_opts, _owner_key) do
    bin = Dynamic.tensor_to_binary(t)
    %{t | data: %Backend{ref: bin, device: :cpu, device_id: nil}, donatable?: false}
  end

  defp ensure_runtime_call_output_on_device!(
         %Nx.Tensor{vectorized_axes: [], data: %Backend{device: :gpu, device_id: did, ref: ref}} =
           t,
         :gpu,
         did,
         _upload_opts,
         owner_key
       ) do
    # Alias the callback-returned GPU buffer so we hold an independent refcounted handle
    # without stealing ownership if the user callback retained a copy of the returned tensor.
    aliased_ref = alias_gpu_ref!(ref)
    track_owned(owner_key, aliased_ref)
    %{t | data: %Backend{ref: aliased_ref, device: :gpu, device_id: did}, donatable?: false}
  end

  defp ensure_runtime_call_output_on_device!(%Nx.Tensor{} = t, :gpu, did, upload_opts, owner_key) do
    bin = Dynamic.tensor_to_binary(t)

    case GPU.from_binary(bin, upload_opts) do
      {:ok, ref} ->
        track_owned(owner_key, ref)
        %{t | data: %Backend{ref: ref, device: :gpu, device_id: did}, donatable?: false}

      {:error, %OutOfMemoryError{} = err} ->
        raise err

      {:error, reason} ->
        raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
    end
  end

  defp ensure_runtime_call_output_on_device!(
         %Nx.Tensor{vectorized_axes: [], data: %Backend{device: :cpu}} = t,
         :cpu,
         _did,
         _upload_opts,
         _owner_key
       ) do
    %{t | donatable?: false}
  end

  defp ensure_runtime_call_output_on_device!(
         %Nx.Tensor{} = t,
         :cpu,
         _did,
         _upload_opts,
         _owner_key
       ) do
    bin = Dynamic.tensor_to_binary(t)
    %{t | data: %Backend{ref: bin, device: :cpu, device_id: nil}, donatable?: false}
  end

  defp finalize_outputs(
         %{device: :gpu} = plan,
         param_tensors,
         out_tensors,
         out_shapes,
         owner_key,
         kept_key
       ) do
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

    owned = Process.get(owner_key) || %{}

    {container, {[], kept}} =
      Composite.traverse(
        plan.output_template,
        {Enum.zip(out_tensors, out_shapes), %{}},
        fn tmpl, {[{t, shape} | rest], kept_acc} ->
          if return_device? do
            ref = t.data.ref

            {final_ref, next_kept} =
              if Map.has_key?(owned, ref) and not Map.has_key?(kept_acc, ref) do
                {ref, Map.put(kept_acc, ref, true)}
              else
                # Pass-through of caller/embedded buffer or duplicate output leaf:
                # alias so the returned tensor owns an independent refcounted handle.
                {alias_gpu_ref!(ref), kept_acc}
              end

            tensor = %{
              tmpl
              | shape: shape,
                data: %Backend{ref: final_ref, device: :gpu, device_id: plan.device_id},
                donatable?: false
            }

            {tensor, {rest, next_kept}}
          else
            bin = Dynamic.tensor_to_binary(t)

            tensor = %{
              tmpl
              | shape: shape,
                data: %Nx.BinaryBackend{state: bin},
                donatable?: false
            }

            {tensor, {rest, kept_acc}}
          end
        end
      )

    Process.put(kept_key, kept)
    container
  end

  defp finalize_outputs(
         %{device: :cpu} = plan,
         param_tensors,
         out_tensors,
         out_shapes,
         _owner_key,
         _kept_key
       ) do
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

    {container, []} =
      Composite.traverse(
        plan.output_template,
        Enum.zip(out_tensors, out_shapes),
        fn tmpl, [{t, shape} | rest] ->
          bin = Dynamic.tensor_to_binary(t)

          data =
            if return_dfm_cpu? do
              %Backend{ref: bin, device: :cpu, device_id: nil}
            else
              %Nx.BinaryBackend{state: bin}
            end

          {%{tmpl | shape: shape, data: data, donatable?: false}, rest}
        end
      )

    container
  end

  defp track_owned(owner_key, ref) when is_reference(ref) do
    owned = Process.get(owner_key) || %{}
    Process.put(owner_key, Map.put(owned, ref, true))
  end

  defp alias_gpu_ref!(ref) do
    case GPU.alias(ref) do
      {:ok, aliased} ->
        aliased

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot reference a deallocated DarkFlameMaster.Backend tensor"

      {:error, reason} ->
        raise RuntimeError, "GPU buffer alias failed: #{inspect(reason)}"
    end
  end
end
