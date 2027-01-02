defmodule DarkFlameMaster.Dynamic.Metal4 do
  @moduledoc false

  alias DarkFlameMaster.{
    Backend,
    BufferPlan,
    Codegen,
    Coordinator,
    CustomKernel,
    Donation,
    GPU,
    Graph,
    Metal4Plan,
    Segmented,
    SymDim
  }

  alias DarkFlameMaster.Dynamic.{Exec, Opts, Plan, PlanCache}
  alias DarkFlameMaster.GPU.OutOfMemoryError

  @cache_table :dark_flame_master_kernel_cache
  @m4_uncached_fb_full_key {:m4_uncached_fallback_cache, :full}
  @m4_uncached_fb_slim_key {:m4_uncached_fallback_cache, :slim}
  @unkeyed_gpu_memory_opt_keys [
    :gpu_memory_limit,
    :gpu_cache_limit,
    :pinned_staging_threshold,
    :pinned_staging_chunk_bytes
  ]

  @doc false
  def maybe_build_metal4_plan(
        graph,
        schema,
        gpu_opts,
        precomputed_source,
        cache_fallback_spec?,
        relower_fn \\ nil
      ) do
    metal4_native = Keyword.get(gpu_opts, :metal4_native, :auto)
    gpu_jit = Keyword.get(gpu_opts, :gpu_jit, :auto)
    strict_m4? = metal4_native == true or gpu_jit == true
    strict_label = if metal4_native == true, do: "metal4_native: true", else: "gpu_jit: true"
    device_id = Keyword.get(gpu_opts, :device_id, 0)
    aot_build = Keyword.get(gpu_opts, :aot_build)

    eligible? =
      metal4_native != false and is_nil(precomputed_source) and is_nil(aot_build) and
        device_id == 0

    cond do
      not eligible? ->
        if strict_m4? do
          raise ArgumentError,
                "#{strict_label} requires device_id: 0 without AOT or precomputed source"
        end

        :fallback

      not Metal4Plan.bridge_enabled?() ->
        if strict_m4? do
          reason = Map.get(Metal4Plan.bridge_info(), :reason, "unavailable")

          raise ArgumentError,
                "#{strict_label} requested but Metal 4 bridge is not enabled (#{reason})"
        end

        :fallback

      true ->
        # Initialize GPU context first so Metal4Plan sees true per-context readiness & self-test state.
        case GPU.context(gpu_opts) do
          {:ok, ctx} ->
            info = Metal4Plan.bridge_info()
            jit_ready? = gpu_jit != true or Map.get(info, :jit_ok, false) == true

            if Map.get(info, :enabled, false) == true and
                 Map.get(info, :context_ready, false) == true and jit_ready? do
              compile_opts =
                gpu_opts
                |> Keyword.put(:compile_jit, true)
                |> Keyword.put(:gpu_ctx, ctx)
                |> Keyword.put(:device_info, info)
                |> Keyword.put(
                  :staged_w4_ok,
                  Map.get(info, :staged_w4_ok, Map.get(info, :fast_nax_ok, false)) == true
                )
                |> Keyword.put(
                  :prefill_nax_ok,
                  Map.get(info, :prefill_nax_ok, Map.get(info, :fast_nax_ok, false)) == true
                )
                |> Keyword.put(:apple11, Map.get(info, :apple11, false) == true)
                |> Keyword.put(:metal41_ok, Map.get(info, :metal41_ok, false) == true)
                |> Keyword.put(:persistent_tg_128, Map.get(info, :persistent_tg_128, 0))
                |> Keyword.put(:gpu_core_count, Map.get(info, :gpu_core_count, 0))

              case Metal4Plan.compile(graph, compile_opts) do
                {:ok, m4_plan} ->
                  if length(m4_plan.jit_refs) != length(m4_plan.jit_kernels) do
                    raise RuntimeError,
                          "Metal4Plan produced #{length(m4_plan.jit_kernels)} JIT kernel(s) but only #{length(m4_plan.jit_refs)} compiled reference(s)"
                  end

                  {:ok,
                   build_metal4_gpu_plan(
                     graph,
                     schema,
                     m4_plan,
                     ctx,
                     gpu_opts,
                     cache_fallback_spec?,
                     relower_fn
                   )}

                {:transient_error, reason} ->
                  if strict_m4? do
                    raise RuntimeError,
                          "#{strict_label} requested but Metal 4 JIT compilation failed: #{inspect(reason)}"
                  end

                  :fallback_uncached

                :unsupported ->
                  if strict_m4? do
                    raise ArgumentError,
                          "#{strict_label} requested but graph contains operations unsupported by Metal4Plan"
                  end

                  :fallback
              end
            else
              if strict_m4? do
                reason = Map.get(info, :reason, "context unavailable")

                msg =
                  if gpu_jit == true and not jit_ready? do
                    "gpu_jit: true requested but Metal 4 runtime JIT is not available (#{reason})"
                  else
                    "#{strict_label} requested but Metal 4 device context is not ready (#{reason})"
                  end

                raise ArgumentError, msg
              end

              :fallback
            end

          {:error, reason} ->
            if strict_m4? do
              raise RuntimeError,
                    "#{strict_label} requested but GPU context initialization failed: #{inspect(reason)}"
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

  defp strip_reused_embedded_binaries(
         %Graph{} = inlined_graph,
         orig_inputs,
         slim_inputs,
         include_scalars? \\ false
       ) do
    scalar_only_ids =
      if include_scalars? do
        MapSet.new()
      else
        Codegen.GPU.scalar_only_input_ids(inlined_graph)
      end

    uploaded_by_key =
      Enum.zip(orig_inputs, slim_inputs)
      |> Enum.reduce(%{}, fn
        {%{kind: :embedded, binary: bin}, {:embedded, handle}}, acc when byte_size(bin) > 0 ->
          Map.put_new(acc, {:crypto.hash(:sha256, bin), byte_size(bin)}, handle)

        _, acc ->
          acc
      end)

    {stripped_inputs_rev, reused_handles, reused_hashes_rev} =
      Enum.reduce(inlined_graph.inputs, {[], %{}, []}, fn
        %{kind: :embedded, node_id: nid, binary: bin} = inp, {acc_in, acc_h, acc_k}
        when byte_size(bin) > 0 ->
          if MapSet.member?(scalar_only_ids, nid) do
            {[inp | acc_in], acc_h, acc_k}
          else
            key = {:crypto.hash(:sha256, bin), byte_size(bin)}

            case Map.fetch(uploaded_by_key, key) do
              {:ok, handle} ->
                {[%{inp | binary: <<>>} | acc_in], Map.put(acc_h, nid, handle),
                 [{nid, key} | acc_k]}

              :error ->
                {[inp | acc_in], acc_h, acc_k}
            end
          end

        inp, {acc_in, acc_h, acc_k} ->
          {[inp | acc_in], acc_h, acc_k}
      end)

    {%{inlined_graph | inputs: Enum.reverse(stripped_inputs_rev)}, reused_handles,
     Enum.reverse(reused_hashes_rev)}
  end

  defp build_metal4_gpu_plan(
         graph,
         schema,
         m4_plan,
         ctx,
         opts,
         cache_fallback_spec?,
         relower_fn
       ) do
    sync? = Keyword.fetch!(opts, :sync)
    device_mode = if sync?, do: :device, else: :device_async
    output_backend = Keyword.fetch!(opts, :output_backend)
    device_id = Keyword.get(opts, :device_id, 0)

    if length(m4_plan.jit_refs) != length(m4_plan.jit_kernels) do
      raise ArgumentError,
            "Metal4Plan is missing compiled JIT references (#{length(m4_plan.jit_refs)}/#{length(m4_plan.jit_kernels)})"
    end

    metal4_native = Keyword.get(opts, :metal4_native, :auto)
    gpu_jit = Keyword.get(opts, :gpu_jit, :auto)
    strict_native? = metal4_native == true or gpu_jit == true

    strict_label =
      cond do
        metal4_native == true -> "metal4_native: true"
        gpu_jit == true -> "gpu_jit: true"
        true -> nil
      end

    inlined_graph =
      if not strict_native? and Graph.has_builtin_custom_kernels?(graph) and
           is_function(relower_fn, 0) do
        relower_fn.()
      else
        nil
      end

    slim_inputs = upload_metal4_inputs!(graph.inputs, opts)

    try do
      do_build_metal4_gpu_plan(
        graph,
        schema,
        m4_plan,
        ctx,
        opts,
        device_id,
        device_mode,
        output_backend,
        strict_native?,
        strict_label,
        cache_fallback_spec?,
        inlined_graph,
        slim_inputs
      )
    rescue
      e ->
        deallocate_slim_inputs(slim_inputs)
        reraise e, __STACKTRACE__
    catch
      kind, reason ->
        deallocate_slim_inputs(slim_inputs)
        :erlang.raise(kind, reason, __STACKTRACE__)
    end
  end

  defp upload_metal4_inputs!(inputs, opts) do
    {rev_inputs, _uploaded} =
      Enum.reduce(inputs, {[], []}, fn
        %{kind: :embedded, binary: bin}, {acc, uploaded} ->
          case GPU.from_binary(bin, opts) do
            {:ok, handle} ->
              {[{:embedded, handle} | acc], [handle | uploaded]}

            {:error, %OutOfMemoryError{} = err} ->
              Enum.each(uploaded, &GPU.deallocate/1)
              raise err

            {:error, reason} ->
              Enum.each(uploaded, &GPU.deallocate/1)
              raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
          end

        %{kind: :param, param_idx: idx}, {acc, uploaded} ->
          {[{:param, idx} | acc], uploaded}
      end)

    Enum.reverse(rev_inputs)
  end

  defp deallocate_slim_inputs(slim_inputs) do
    Enum.each(slim_inputs, fn
      {:embedded, handle} -> GPU.deallocate(handle)
      _ -> :ok
    end)
  end

  defp do_build_metal4_gpu_plan(
         graph,
         schema,
         m4_plan,
         ctx,
         opts,
         device_id,
         device_mode,
         output_backend,
         strict_native?,
         strict_label,
         cache_fallback_spec?,
         inlined_graph,
         slim_inputs
       ) do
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

    {fallback_ref, reused_fallback_handles, fallback_shape_spec_guards, cache_plan?} =
      cond do
        strict_native? ->
          {nil, %{}, [], true}

        Graph.has_builtin_custom_kernels?(graph) ->
          if inlined_graph != nil do
            has_callbacks? = Graph.has_host_callbacks?(inlined_graph)
            has_live_handles? = graph_has_embedded_gpu_handles?(inlined_graph)

            fb_shape_spec_guards =
              Enum.filter(inlined_graph.domain_guards, &Exec.shape_specialization_guard?/1)

            fallback_opts =
              opts
              |> Keyword.put(:metal4_native, false)
              |> Keyword.put(:force, false)
              |> Keyword.drop(@unkeyed_gpu_memory_opt_keys)

            cond do
              has_callbacks? and has_live_handles? ->
                # Never round-trip closures or NIF refs through term_to_binary (OTP drops NIF refcounts)
                # and never cache ref/handle-bearing graphs in global ETS.
                {fb_graph, reused_handles, _reused_hashes} =
                  strip_reused_embedded_binaries(inlined_graph, graph.inputs, slim_inputs, true)

                {{:direct_live_plan, fb_graph, fallback_opts}, reused_handles,
                 fb_shape_spec_guards, false}

              has_callbacks? ->
                {fb_graph, reused_handles, reused_hashes} =
                  strip_reused_embedded_binaries(inlined_graph, graph.inputs, slim_inputs, true)

                detached_graph = detach_binaries(fb_graph)

                ref =
                  if cache_fallback_spec? do
                    fb_hash =
                      :crypto.hash(
                        :sha256,
                        :erlang.term_to_binary(
                          {canonicalize_graph_for_hash(detached_graph), reused_hashes},
                          [:deterministic]
                        )
                      )

                    fb_opts_key = Opts.cache_opts_key(fallback_opts)
                    compiled_key = {:m4_builtin_fallback_plan, device_id, fb_hash, fb_opts_key}
                    {:cached_live_plan, detached_graph, fallback_opts, compiled_key}
                  else
                    {:uncached_live_plan, detached_graph, fallback_opts, :erlang.make_ref()}
                  end

                {ref, reused_handles, fb_shape_spec_guards, true}

              has_live_handles? ->
                {fb_graph, reused_handles, _reused_hashes} =
                  strip_reused_embedded_binaries(inlined_graph, graph.inputs, slim_inputs)

                {{:direct_live_plan, fb_graph, fallback_opts}, reused_handles,
                 fb_shape_spec_guards, false}

              true ->
                {fb_graph, reused_handles, reused_hashes} =
                  strip_reused_embedded_binaries(inlined_graph, graph.inputs, slim_inputs)

                fb_blob = :erlang.term_to_binary(fb_graph)

                ref =
                  if cache_fallback_spec? do
                    fb_hash =
                      :crypto.hash(
                        :sha256,
                        :erlang.term_to_binary(
                          {canonicalize_graph_for_hash(fb_graph), reused_hashes},
                          [:deterministic]
                        )
                      )

                    fb_opts_key = Opts.cache_opts_key(fallback_opts)
                    compiled_key = {:m4_builtin_fallback_plan, device_id, fb_hash, fb_opts_key}
                    {:cached_full_plan, fb_blob, fallback_opts, compiled_key}
                  else
                    {:uncached_full_plan, fb_blob, fallback_opts, :erlang.make_ref()}
                  end

                {ref, reused_handles, fb_shape_spec_guards, true}
            end
          else
            {:no_builtin_fallback, %{}, [], true}
          end

        true ->
          stripped_graph = strip_embedded_binaries(graph)

          fallback_opts =
            opts
            |> Keyword.put(:metal4_native, false)
            |> Keyword.put(:force, false)
            |> Keyword.drop(@unkeyed_gpu_memory_opt_keys)

          if graph_has_embedded_gpu_handles?(stripped_graph) do
            {{:direct_slim_compile, stripped_graph, fallback_opts}, %{}, [], false}
          else
            slim_blob = :erlang.term_to_binary(stripped_graph)

            ref =
              if cache_fallback_spec? do
                fb_hash = hash_canonical_graph(stripped_graph)
                fb_opts_key = Opts.cache_opts_key(fallback_opts)
                compiled_key = {:m4_fallback_compiled, device_id, fb_hash, fb_opts_key}
                {:cached_compile, slim_blob, fallback_opts, compiled_key}
              else
                {:uncached_compile, slim_blob, fallback_opts, :erlang.make_ref()}
              end

            {ref, %{}, [], true}
          end
      end

    gpu_upload_opts =
      [device_id: device_id] ++
        Keyword.take(opts, [:gpu_memory_mode | @unkeyed_gpu_memory_opt_keys])

    merged_domain_guards =
      if fallback_shape_spec_guards == [] do
        graph.domain_guards
      else
        Enum.uniq(graph.domain_guards ++ fallback_shape_spec_guards)
      end

    plan = %{
      device: :gpu,
      metal4_plan: m4_plan,
      strict_native?: strict_native?,
      strict_label: strict_label,
      gpu_ctx: ctx,
      device_id: device_id,
      device_mode: device_mode,
      gpu_upload_opts: gpu_upload_opts,
      inputs: slim_inputs,
      outputs: slim_outputs,
      static_outputs: static_outputs,
      donation_specs: donation_specs,
      output_template: graph.output_template,
      domain_guards: merged_domain_guards,
      output_backend: output_backend,
      schema: schema,
      fallback_ref: fallback_ref,
      reused_fallback_handles: reused_fallback_handles
    }

    if cache_plan?, do: plan, else: Map.put(plan, :cache_plan?, false)
  end

  @doc false
  def run(
        %{device: :gpu, metal4_plan: %Metal4Plan{} = m4_plan} = plan,
        param_tensors,
        dims_tuple,
        runtime_hooks
      ) do
    if length(m4_plan.jit_refs) != length(m4_plan.jit_kernels) do
      raise ArgumentError,
            "Metal4Plan is missing compiled JIT references (#{length(m4_plan.jit_refs)}/#{length(m4_plan.jit_kernels)})"
    end

    if plan.domain_guards != [] do
      Exec.check_domain_guards!(plan.domain_guards, dims_tuple)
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
              Exec.tensor_to_binary(other)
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
               runtime_donations,
               0,
               m4_plan.jit_refs
             ) do
          {:ok, outputs} ->
            if return_device? do
              Exec.wrap_device_outputs(plan.output_template, output_shapes, outputs, device_id)
            else
              Exec.wrap_binary_outputs(plan.output_template, output_shapes, outputs)
            end

          {:error, :metal4_unsupported} ->
            if Map.get(plan, :strict_native?, false) do
              strict_label = Map.get(plan, :strict_label) || "metal4_native: true"

              raise ArgumentError,
                    "#{strict_label} requested but runtime inputs or execution state are unsupported by Metal 4 native bridge"
            end

            execute_metal4_fallback(plan, param_tensors, dims_tuple, runtime_hooks)

          {:error, :metal4_bounds_error} ->
            if Map.get(plan, :strict_native?, false) do
              strict_label = Map.get(plan, :strict_label) || "metal4_native: true"

              raise RuntimeError,
                    "#{strict_label} requested but Metal 4 plan validation rejected runtime bounds"
            end

            execute_metal4_fallback(plan, param_tensors, dims_tuple, runtime_hooks)

          {:error, %OutOfMemoryError{} = err} ->
            raise err

          {:error, :buffer_deallocated} ->
            raise ArgumentError, "cannot execute GPU kernel with a deallocated input tensor"

          {:error, :device_mismatch} ->
            raise ArgumentError,
                  "GPU tensor device mismatch when executing kernel compiled for device #{device_id}"

          {:error, :readonly_input_mutated} ->
            raise RuntimeError,
                  "Metal 4 read-only input verification failed: a GPU kernel mutated a read-only input buffer (DFM_M4_VERIFY_READONLY=1)"

          {:error, {:kernel_error, -5} = reason} ->
            raise RuntimeError,
                  "Metal 4 GPU execution failed (#{inspect(reason)}); call DarkFlameMaster.GPU.reset_metal4_stream/1 to recover a faulted stream"

          {:error, reason} ->
            raise RuntimeError, "Metal 4 GPU execution failed: #{inspect(reason)}"
        end

      :unsupported ->
        if Map.get(plan, :strict_native?, false) do
          strict_label = Map.get(plan, :strict_label) || "metal4_native: true"

          raise ArgumentError,
                "#{strict_label} requested but runtime shapes cannot be encoded for Metal 4"
        end

        execute_metal4_fallback(plan, param_tensors, dims_tuple, runtime_hooks)
    end
  end

  @m4_uncached_fb_max 16

  defp execute_metal4_fallback(plan, param_tensors, dims_tuple, runtime_hooks) do
    case plan.fallback_ref do
      :no_builtin_fallback ->
        raise RuntimeError,
              "Metal 4 runtime fallback is unavailable for a builtin custom kernel graph without an inlined fallback graph"

      {:direct_live_plan, fb_graph, fallback_opts} ->
        reused_handles = Map.get(plan, :reused_fallback_handles, %{})
        effective_opts = merge_call_gpu_upload_opts(fallback_opts, plan)

        mojo_plan =
          Plan.build_gpu_plan_for_fallback(
            fb_graph,
            plan.schema,
            effective_opts,
            false,
            reused_handles
          )

        run_ephemeral_fallback_plan(mojo_plan, param_tensors, dims_tuple, runtime_hooks)

      {:cached_live_plan, fb_graph, fallback_opts, compiled_key} ->
        reused_handles = Map.get(plan, :reused_fallback_handles, %{})
        reused_ids = reused_handles |> Map.keys() |> MapSet.new()
        effective_opts = merge_call_gpu_upload_opts(fallback_opts, plan)

        entry =
          if graph_has_embedded_gpu_handles?(fb_graph) do
            extract_fallback_entry(
              build_full_fallback_entry_from_graph(
                fb_graph,
                effective_opts,
                false,
                reused_ids
              )
            )
          else
            Coordinator.cache_fetch_or_store(compiled_key, fn ->
              wrap_coordinator_fallback_result(
                build_full_fallback_entry_from_graph(
                  fb_graph,
                  effective_opts,
                  true,
                  reused_ids
                )
              )
            end)
            |> unwrap_coordinator_fallback_result()
          end

        run_materialized_fallback(
          entry,
          plan,
          fb_graph,
          reused_handles,
          effective_opts,
          param_tensors,
          dims_tuple,
          runtime_hooks
        )

      {:uncached_live_plan, fb_graph, fallback_opts, plan_ref} ->
        reused_handles = Map.get(plan, :reused_fallback_handles, %{})
        reused_ids = reused_handles |> Map.keys() |> MapSet.new()
        effective_opts = merge_call_gpu_upload_opts(fallback_opts, plan)

        entry =
          if graph_has_embedded_gpu_handles?(fb_graph) do
            extract_fallback_entry(
              build_full_fallback_entry_from_graph(
                fb_graph,
                effective_opts,
                false,
                reused_ids
              )
            )
          else
            fetch_or_store_uncached_fallback_if_handle_free(
              @m4_uncached_fb_full_key,
              plan_ref,
              fn ->
                build_full_fallback_entry_from_graph(
                  fb_graph,
                  effective_opts,
                  false,
                  reused_ids
                )
              end
            )
          end

        run_materialized_fallback(
          entry,
          plan,
          fb_graph,
          reused_handles,
          effective_opts,
          param_tensors,
          dims_tuple,
          runtime_hooks
        )

      {:cached_full_plan, fb_blob, fallback_opts, compiled_key} ->
        reused_handles = Map.get(plan, :reused_fallback_handles, %{})
        reused_ids = reused_handles |> Map.keys() |> MapSet.new()
        effective_opts = merge_call_gpu_upload_opts(fallback_opts, plan)

        entry =
          Coordinator.cache_fetch_or_store(compiled_key, fn ->
            wrap_coordinator_fallback_result(
              build_full_fallback_entry(
                fb_blob,
                effective_opts,
                true,
                reused_ids
              )
            )
          end)
          |> unwrap_coordinator_fallback_result()

        run_materialized_fallback(
          entry,
          plan,
          fb_blob,
          reused_handles,
          effective_opts,
          param_tensors,
          dims_tuple,
          runtime_hooks
        )

      {:uncached_full_plan, fb_blob, fallback_opts, plan_ref} ->
        reused_handles = Map.get(plan, :reused_fallback_handles, %{})
        reused_ids = reused_handles |> Map.keys() |> MapSet.new()
        effective_opts = merge_call_gpu_upload_opts(fallback_opts, plan)

        entry =
          fetch_or_store_uncached_fallback_if_handle_free(
            @m4_uncached_fb_full_key,
            plan_ref,
            fn ->
              build_full_fallback_entry(
                fb_blob,
                effective_opts,
                false,
                reused_ids
              )
            end
          )

        run_materialized_fallback(
          entry,
          plan,
          fb_blob,
          reused_handles,
          effective_opts,
          param_tensors,
          dims_tuple,
          runtime_hooks
        )

      _ ->
        execute_metal4_slim_fallback(plan, param_tensors, dims_tuple, runtime_hooks)
    end
  end

  defp build_full_fallback_entry(
         fb_blob,
         fallback_opts,
         cache_in_ets?,
         reused_ids
       ) do
    fb_graph = :erlang.binary_to_term(fb_blob)

    build_full_fallback_entry_from_graph(
      fb_graph,
      fallback_opts,
      cache_in_ets?,
      reused_ids
    )
  end

  defp extract_fallback_entry({:store, entry}), do: entry
  defp extract_fallback_entry({:skip, entry}), do: entry

  defp wrap_coordinator_fallback_result({:store, entry}), do: {:store, entry}
  defp wrap_coordinator_fallback_result({:skip, entry}), do: {:skip, {:uncached_fallback, entry}}

  defp unwrap_coordinator_fallback_result({:uncached_fallback, entry}) do
    gc_coordinator()
    entry
  end

  defp unwrap_coordinator_fallback_result(entry), do: entry

  defp gc_coordinator do
    case Process.whereis(Coordinator) do
      pid when is_pid(pid) -> :erlang.garbage_collect(pid)
      _ -> :ok
    end
  end

  defp build_full_fallback_entry_from_graph(
         fb_graph,
         fallback_opts,
         cache_in_ets?,
         reused_ids
       ) do
    if Graph.has_host_callbacks?(fb_graph) do
      opts =
        fallback_opts
        |> Keyword.put(:force, false)
        |> Keyword.put(:cache_in_ets, cache_in_ets?)

      template = Segmented.compile_plan_template(fb_graph, nil, opts, reused_ids)

      if not Map.get(template, :cache_plan?, true) or plan_has_embedded_gpu_handles?(template) do
        {:skip, {:segmented_template, template}}
      else
        cached_template =
          template
          |> PlanCache.strip_unkeyed_gpu_upload_opts()
          |> detach_binaries()

        {:store, {:segmented_template, cached_template}}
      end
    else
      template =
        Plan.build_gpu_fallback_template(
          fb_graph,
          nil,
          fallback_opts,
          cache_in_ets?,
          reused_ids
        )

      if plan_has_embedded_gpu_handles?(template) do
        {:skip, {:template, template}}
      else
        {:store, {:template, detach_binaries(template)}}
      end
    end
  end

  defp run_materialized_fallback(
         entry,
         plan,
         fb_graph_or_blob,
         reused_handles,
         effective_opts,
         param_tensors,
         dims_tuple,
         runtime_hooks
       ) do
    mojo_plan =
      materialize_full_fallback_entry(
        entry,
        plan.schema,
        fb_graph_or_blob,
        reused_handles,
        effective_opts
      )

    run_ephemeral_fallback_plan(mojo_plan, param_tensors, dims_tuple, runtime_hooks)
  end

  defp run_ephemeral_fallback_plan(mojo_plan, param_tensors, dims_tuple, runtime_hooks) do
    case mojo_plan do
      %{segmented?: true} ->
        Exec.run_plan_with_params(mojo_plan, param_tensors, dims_tuple, runtime_hooks)

      _ ->
        ephemeral = Map.get(mojo_plan, :ephemeral_embedded_handles, [])

        try do
          Exec.run_plan_with_params(mojo_plan, param_tensors, dims_tuple, runtime_hooks)
        after
          Enum.each(ephemeral, &GPU.deallocate/1)
        end
    end
  end

  defp materialize_full_fallback_entry(
         {:template, template},
         schema,
         fb_graph_or_blob,
         reused_handles,
         fallback_opts
       ) do
    Plan.materialize_gpu_fallback_plan(
      template,
      schema,
      fb_graph_or_blob,
      reused_handles,
      fallback_opts
    )
  end

  defp materialize_full_fallback_entry(
         {:segmented_template, template},
         schema,
         fb_graph_or_blob,
         reused_handles,
         fallback_opts
       ) do
    Segmented.materialize_gpu_fallback_plan(
      template,
      schema,
      fb_graph_or_blob,
      reused_handles,
      fallback_opts
    )
  end

  @doc false
  def fetch_or_store_uncached_fallback(cache_key, plan_ref, build_fn) do
    fetch_or_store_uncached_fallback_entry(cache_key, plan_ref, fn ->
      {:store, build_fn.()}
    end)
  end

  defp fetch_or_store_uncached_fallback_if_handle_free(cache_key, plan_ref, build_fn) do
    fetch_or_store_uncached_fallback_entry(cache_key, plan_ref, build_fn)
  end

  defp uncached_fallback_epoch_key({tag, kind}), do: {tag, {:epoch, kind}}

  defp fetch_or_store_uncached_fallback_entry(cache_key, plan_ref, build_fn) do
    case lookup_uncached_fallback(cache_key, plan_ref) do
      {:ok, entry} ->
        entry

      :miss ->
        work_fn = fn ->
          case lookup_uncached_fallback(cache_key, plan_ref) do
            {:ok, entry} ->
              entry

            :miss ->
              {prev_state, epoch_key, epoch_token, created_epoch?} =
                capture_uncached_fallback_epoch(cache_key)

              res =
                try do
                  build_fn.()
                rescue
                  e ->
                    cleanup_unused_epoch(epoch_key, epoch_token, created_epoch?, cache_key)
                    reraise e, __STACKTRACE__
                catch
                  kind, reason ->
                    cleanup_unused_epoch(epoch_key, epoch_token, created_epoch?, cache_key)
                    :erlang.raise(kind, reason, __STACKTRACE__)
                end

              case res do
                {:store, entry} ->
                  commit_uncached_fallback_entry(
                    cache_key,
                    epoch_key,
                    epoch_token,
                    prev_state,
                    plan_ref,
                    entry
                  )

                  entry

                {:skip, entry} ->
                  cleanup_unused_epoch(epoch_key, epoch_token, created_epoch?, cache_key)
                  {:uncached_fallback, entry}
              end
          end
        end

        try do
          Coordinator.serialized(cache_key, work_fn)
        catch
          :exit, {_reason, {GenServer, :call, _}} ->
            case build_fn.() do
              {:store, entry} -> entry
              {:skip, entry} -> {:uncached_fallback, entry}
            end
        end
        |> unwrap_coordinator_fallback_result()
    end
  end

  defp safe_ets_lookup(key) do
    :ets.lookup(@cache_table, key)
  rescue
    ArgumentError -> []
  end

  defp capture_uncached_fallback_epoch(cache_key) do
    epoch_key = uncached_fallback_epoch_key(cache_key)

    try do
      if :ets.whereis(@cache_table) == :undefined do
        {:no_table, epoch_key, nil, false}
      else
        {epoch_token, created_epoch?} =
          case :ets.lookup(@cache_table, epoch_key) do
            [{^epoch_key, existing}] ->
              {existing, false}

            [] ->
              tok = :erlang.make_ref()

              if :ets.insert_new(@cache_table, {epoch_key, tok}) do
                {tok, true}
              else
                case :ets.lookup(@cache_table, epoch_key) do
                  [{^epoch_key, existing}] -> {existing, false}
                  [] -> {nil, false}
                end
              end
          end

        prev_state =
          case :ets.lookup(@cache_table, cache_key) do
            [{^cache_key, {^epoch_token, list} = row}] when is_list(list) ->
              {:existing, row}

            [{^cache_key, stale_row}] ->
              :ets.select_delete(@cache_table, [
                {{cache_key, :"$1"}, [{:"=:=", :"$1", {:const, stale_row}}], [true]}
              ])

              :absent

            _ ->
              :absent
          end

        if epoch_token != nil and
             :ets.lookup(@cache_table, epoch_key) == [{epoch_key, epoch_token}] do
          {prev_state, epoch_key, epoch_token, created_epoch?}
        else
          {:cleared, epoch_key, nil, false}
        end
      end
    rescue
      ArgumentError -> {:no_table, epoch_key, nil, false}
    end
  end

  defp cleanup_unused_epoch(_epoch_key, nil, _created?, _cache_key), do: :ok
  defp cleanup_unused_epoch(_epoch_key, _tok, false, _cache_key), do: :ok

  defp cleanup_unused_epoch(epoch_key, epoch_token, true, cache_key) do
    try do
      if :ets.whereis(@cache_table) != :undefined and :ets.lookup(@cache_table, cache_key) == [] do
        :ets.select_delete(@cache_table, [
          {{epoch_key, :"$1"}, [{:"=:=", :"$1", {:const, epoch_token}}], [true]}
        ])
      end
    rescue
      ArgumentError -> :ok
    end

    :ok
  end

  defp commit_uncached_fallback_entry(
         _cache_key,
         _epoch_key,
         nil,
         _prev_state,
         _plan_ref,
         _entry
       ),
       do: :ok

  defp commit_uncached_fallback_entry(
         cache_key,
         epoch_key,
         epoch_token,
         prev_state,
         plan_ref,
         entry
       ) do
    try do
      if :ets.whereis(@cache_table) != :undefined and
           :ets.lookup(@cache_table, epoch_key) == [{epoch_key, epoch_token}] do
        case prev_state do
          {:existing, {^epoch_token, prev_list} = prev_row} ->
            updated_row =
              {epoch_token, [{plan_ref, entry} | Enum.take(prev_list, @m4_uncached_fb_max - 1)]}

            replaced =
              :ets.select_replace(@cache_table, [
                {{cache_key, :"$1"}, [{:"=:=", :"$1", {:const, prev_row}}],
                 [{{{:const, cache_key}, {:const, updated_row}}}]}
              ])

            if replaced == 1 and
                 :ets.lookup(@cache_table, epoch_key) != [{epoch_key, epoch_token}] do
              :ets.select_delete(@cache_table, [
                {{cache_key, :"$1"}, [{:"=:=", :"$1", {:const, updated_row}}], [true]}
              ])
            end

          :absent ->
            updated_row = {epoch_token, [{plan_ref, entry}]}

            if :ets.insert_new(@cache_table, {cache_key, updated_row}) and
                 :ets.lookup(@cache_table, epoch_key) != [{epoch_key, epoch_token}] do
              :ets.select_delete(@cache_table, [
                {{cache_key, :"$1"}, [{:"=:=", :"$1", {:const, updated_row}}], [true]}
              ])
            end

          _ ->
            :ok
        end
      end
    rescue
      ArgumentError -> :ok
    end

    :ok
  end

  defp graph_has_embedded_gpu_handles?(%Graph{} = graph) do
    nodes_have_handle? =
      Enum.any?(Map.to_list(graph.nodes), fn
        {_nid, %{id: _, op: _} = node} ->
          node
          |> Map.delete(:group_id)
          |> term_has_embedded_gpu_handle?()

        {k, v} ->
          term_has_embedded_gpu_handle?(k) or term_has_embedded_gpu_handle?(v)
      end)

    nodes_have_handle? or
      graph
      |> Map.from_struct()
      |> Map.delete(:nodes)
      |> term_has_embedded_gpu_handle?()
  end

  defp plan_has_embedded_gpu_handles?(%{device: :gpu, inputs: inputs} = plan)
       when is_list(inputs) do
    Enum.any?(inputs, &match?({:embedded, _}, &1)) or
      plan_rest_has_embedded_gpu_handle?(plan)
  end

  defp plan_has_embedded_gpu_handles?(%{device: :gpu, input_specs: _} = template) do
    plan_rest_has_embedded_gpu_handle?(template)
  end

  defp plan_has_embedded_gpu_handles?(%{segmented?: true} = seg_plan) do
    embedded = Map.get(seg_plan, :embedded_tensors, %{})

    map_size(embedded) > 0 or
      scope_has_embedded_gpu_handles?(Map.get(seg_plan, :root_scope)) or
      seg_plan
      |> Map.drop([:embedded_tensors, :root_scope])
      |> term_has_embedded_gpu_handle?()
  end

  defp plan_has_embedded_gpu_handles?(other), do: term_has_embedded_gpu_handle?(other)

  defp plan_rest_has_embedded_gpu_handle?(plan) do
    gk_rest =
      case Map.get(plan, :gpu_kernel) do
        %{ctx: ctx, ref: kref} = gk when is_reference(ctx) and is_reference(kref) ->
          Map.drop(gk, [:ctx, :ref])

        other ->
          other
      end

    term_has_embedded_gpu_handle?(gk_rest) or
      plan
      |> Map.delete(:gpu_kernel)
      |> term_has_embedded_gpu_handle?()
  end

  defp scope_has_embedded_gpu_handles?(%{steps: steps} = scope) when is_list(steps) do
    Enum.any?(steps, &step_has_embedded_gpu_handles?/1) or
      scope
      |> Map.delete(:steps)
      |> term_has_embedded_gpu_handle?()
  end

  defp scope_has_embedded_gpu_handles?(other), do: term_has_embedded_gpu_handle?(other)

  defp step_has_embedded_gpu_handles?({:mojo_segment, %{plan: seg_plan} = seg}) do
    plan_has_embedded_gpu_handles?(seg_plan) or
      seg
      |> Map.delete(:plan)
      |> term_has_embedded_gpu_handle?()
  end

  defp step_has_embedded_gpu_handles?(
         {:cond_host, %{clauses: clauses, else_plan: else_plan} = st}
       ) do
    Enum.any?(clauses, fn c ->
      scope_has_embedded_gpu_handles?(c.pred_plan) or
        scope_has_embedded_gpu_handles?(c.branch_plan) or
        c |> Map.drop([:pred_plan, :branch_plan]) |> term_has_embedded_gpu_handle?()
    end) or
      scope_has_embedded_gpu_handles?(else_plan) or
      st |> Map.drop([:clauses, :else_plan]) |> term_has_embedded_gpu_handle?()
  end

  defp step_has_embedded_gpu_handles?(
         {:while_host, %{cond_plan: cond_plan, body_plan: body_plan} = st}
       ) do
    scope_has_embedded_gpu_handles?(cond_plan) or
      scope_has_embedded_gpu_handles?(body_plan) or
      st |> Map.drop([:cond_plan, :body_plan]) |> term_has_embedded_gpu_handle?()
  end

  defp step_has_embedded_gpu_handles?(other), do: term_has_embedded_gpu_handle?(other)

  @doc false
  def term_has_embedded_gpu_handle?(term, check_binary_pins? \\ true)

  def term_has_embedded_gpu_handle?({:embedded, ref}, _check_binary_pins?)
      when is_reference(ref),
      do: true

  def term_has_embedded_gpu_handle?({:embedded, %Backend{device: :gpu}}, _check_binary_pins?),
    do: true

  def term_has_embedded_gpu_handle?(
        {:embedded, %Nx.Tensor{data: %Backend{device: :gpu}}},
        _check_binary_pins?
      ),
      do: true

  def term_has_embedded_gpu_handle?(%Backend{device: :gpu}, _check_binary_pins?), do: true
  def term_has_embedded_gpu_handle?(ref, _check_binary_pins?) when is_reference(ref), do: true

  def term_has_embedded_gpu_handle?(fun, check_binary_pins?) when is_function(fun) do
    case :erlang.fun_info(fun, :env) do
      {:env, env} when is_list(env) -> closure_env_has_pinned_resource?(env, check_binary_pins?)
      _ -> false
    end
  end

  def term_has_embedded_gpu_handle?(t, check_binary_pins?) when is_tuple(t) do
    t |> Tuple.to_list() |> term_has_embedded_gpu_handle?(check_binary_pins?)
  end

  def term_has_embedded_gpu_handle?([h | t], check_binary_pins?) do
    term_has_embedded_gpu_handle?(h, check_binary_pins?) or
      term_has_embedded_gpu_handle?(t, check_binary_pins?)
  end

  def term_has_embedded_gpu_handle?([], _check_binary_pins?), do: false

  def term_has_embedded_gpu_handle?(m, check_binary_pins?) when is_map(m) do
    Enum.any?(Map.to_list(m), fn {k, v} ->
      term_has_embedded_gpu_handle?(k, check_binary_pins?) or
        term_has_embedded_gpu_handle?(v, check_binary_pins?)
    end)
  end

  def term_has_embedded_gpu_handle?(_, _check_binary_pins?), do: false

  # Opaque closure environments cannot be rewritten via :binary.copy/1, so refc binaries
  # (> 64 bytes referenced, which may pin unified GPU backing via NIF resource binaries) or
  # non-byte-aligned sub-bitstrings captured inside a GPU callback closure disable global ETS
  # caching while ordinary heap/literal strings like print_value(x, label: "loss") remain cached.
  defp closure_env_has_pinned_resource?({:embedded, ref}, _check_binary_pins?)
       when is_reference(ref),
       do: true

  defp closure_env_has_pinned_resource?({:embedded, %Backend{device: :gpu}}, _check_binary_pins?),
    do: true

  defp closure_env_has_pinned_resource?(
         {:embedded, %Nx.Tensor{data: %Backend{device: :gpu}}},
         _check_binary_pins?
       ),
       do: true

  defp closure_env_has_pinned_resource?(%Backend{device: :gpu}, _check_binary_pins?), do: true
  defp closure_env_has_pinned_resource?(ref, _check_binary_pins?) when is_reference(ref), do: true

  defp closure_env_has_pinned_resource?(bin, check_binary_pins?) when is_binary(bin) do
    check_binary_pins? and :binary.referenced_byte_size(bin) > 64
  end

  defp closure_env_has_pinned_resource?(bs, check_binary_pins?)
       when is_bitstring(bs) and bit_size(bs) > 0 do
    check_binary_pins?
  end

  defp closure_env_has_pinned_resource?(fun, check_binary_pins?) when is_function(fun) do
    case :erlang.fun_info(fun, :env) do
      {:env, env} when is_list(env) -> closure_env_has_pinned_resource?(env, check_binary_pins?)
      _ -> false
    end
  end

  defp closure_env_has_pinned_resource?(t, check_binary_pins?) when is_tuple(t) do
    t |> Tuple.to_list() |> closure_env_has_pinned_resource?(check_binary_pins?)
  end

  defp closure_env_has_pinned_resource?([h | t], check_binary_pins?) do
    closure_env_has_pinned_resource?(h, check_binary_pins?) or
      closure_env_has_pinned_resource?(t, check_binary_pins?)
  end

  defp closure_env_has_pinned_resource?([], _check_binary_pins?), do: false

  defp closure_env_has_pinned_resource?(m, check_binary_pins?) when is_map(m) do
    Enum.any?(Map.to_list(m), fn {k, v} ->
      closure_env_has_pinned_resource?(k, check_binary_pins?) or
        closure_env_has_pinned_resource?(v, check_binary_pins?)
    end)
  end

  defp closure_env_has_pinned_resource?(_, _check_binary_pins?), do: false

  @doc false
  def detach_binaries(bin) when is_binary(bin) and byte_size(bin) > 0, do: :binary.copy(bin)
  def detach_binaries(bin) when is_binary(bin), do: <<>>

  def detach_binaries(bs) when is_bitstring(bs) and bit_size(bs) > 0 do
    n_bytes = div(bit_size(bs), 8)
    rem_bits = rem(bit_size(bs), 8)
    <<bytes::binary-size(^n_bytes), tail_val::unsigned-integer-size(^rem_bits)>> = bs
    copied = if n_bytes > 0, do: :binary.copy(bytes), else: <<>>
    <<copied::binary, tail_val::unsigned-integer-size(rem_bits)>>
  end

  def detach_binaries([h | t]), do: [detach_binaries(h) | detach_binaries(t)]
  def detach_binaries([]), do: []

  def detach_binaries(t) when is_tuple(t) do
    t |> Tuple.to_list() |> Enum.map(&detach_binaries/1) |> List.to_tuple()
  end

  def detach_binaries(m) when is_map(m) do
    m
    |> Map.to_list()
    |> Map.new(fn {k, v} -> {detach_binaries(k), detach_binaries(v)} end)
  end

  def detach_binaries(other), do: other

  @doc false
  def hash_canonical_graph(%Graph{} = graph) do
    :crypto.hash(
      :sha256,
      :erlang.term_to_binary(canonicalize_graph_for_hash(graph), [:deterministic])
    )
  end

  @doc false
  def canonicalize_graph_for_hash(%Graph{} = graph) do
    io_ref_map =
      graph
      |> collect_graph_io_refs([])
      |> Enum.uniq()
      |> Enum.sort()
      |> Enum.with_index()
      |> Map.new(fn {ref_val, idx} -> {ref_val, {:io_ref, idx}} end)

    {canon, _gid_map} = canonicalize_graph_struct(graph, io_ref_map, %{})
    canon
  end

  defp collect_graph_io_refs(%Graph{nodes: nodes, stages: stages}, acc) do
    acc = collect_nodes_io_refs(nodes, acc)
    collect_stages_io_refs(stages, acc)
  end

  defp collect_graph_io_refs(%{nodes: nodes, stages: stages}, acc) do
    acc = collect_nodes_io_refs(nodes, acc)
    collect_stages_io_refs(stages, acc)
  end

  defp collect_graph_io_refs(%{stages: stages}, acc) do
    collect_stages_io_refs(stages, acc)
  end

  defp collect_graph_io_refs(%{nodes: nodes}, acc) do
    collect_nodes_io_refs(nodes, acc)
  end

  defp collect_graph_io_refs(_other, acc), do: acc

  defp collect_nodes_io_refs(nodes, acc) when is_map(nodes) do
    Enum.reduce(Map.to_list(nodes), acc, fn
      {_nid, %{op: :io_call, io_ref: v}}, a when is_integer(v) or is_reference(v) ->
        [v | a]

      {_nid, %{op: :cond, clauses: clauses, else_sub: else_sub}}, a ->
        a =
          Enum.reduce(clauses, a, fn c, inner ->
            inner = collect_graph_io_refs(Map.get(c, :pred_sub), inner)
            collect_graph_io_refs(Map.get(c, :branch_sub), inner)
          end)

        collect_graph_io_refs(else_sub, a)

      {_nid, %{op: :while, cond_sub: cond_sub, body_sub: body_sub}}, a ->
        a = collect_graph_io_refs(cond_sub, a)
        collect_graph_io_refs(body_sub, a)

      _, a ->
        a
    end)
  end

  defp collect_nodes_io_refs(_other, acc), do: acc

  defp collect_stages_io_refs(stages, acc) when is_list(stages) do
    Enum.reduce(stages, acc, fn
      {:io_call, %{io_ref: v}}, a when is_integer(v) or is_reference(v) ->
        [v | a]

      {:cond, %{clauses: clauses, else_sub: else_sub}}, a ->
        a =
          Enum.reduce(clauses, a, fn c, inner ->
            inner = collect_graph_io_refs(Map.get(c, :pred_sub), inner)
            collect_graph_io_refs(Map.get(c, :branch_sub), inner)
          end)

        collect_graph_io_refs(else_sub, a)

      {:while, %{cond_sub: cond_sub, body_sub: body_sub}}, a ->
        a = collect_graph_io_refs(cond_sub, a)
        collect_graph_io_refs(body_sub, a)

      _, a ->
        a
    end)
  end

  defp collect_stages_io_refs(_other, acc), do: acc

  defp canonicalize_graph_struct(
         %Graph{nodes: nodes, stages: stages} = graph,
         io_ref_map,
         gid_map
       ) do
    {canon_nodes, gid_map} = canonicalize_nodes(nodes, io_ref_map, gid_map)
    {canon_stages, gid_map} = canonicalize_stages(stages, io_ref_map, gid_map)
    {%{graph | nodes: canon_nodes, stages: canon_stages}, gid_map}
  end

  defp canonicalize_graph_struct(%{nodes: nodes, stages: stages} = sub, io_ref_map, gid_map) do
    {canon_nodes, gid_map} = canonicalize_nodes(nodes, io_ref_map, gid_map)
    {canon_stages, gid_map} = canonicalize_stages(stages, io_ref_map, gid_map)
    {%{sub | nodes: canon_nodes, stages: canon_stages}, gid_map}
  end

  defp canonicalize_graph_struct(%{stages: stages} = sub, io_ref_map, gid_map) do
    {canon_stages, gid_map} = canonicalize_stages(stages, io_ref_map, gid_map)
    {%{sub | stages: canon_stages}, gid_map}
  end

  defp canonicalize_graph_struct(%{nodes: nodes} = sub, io_ref_map, gid_map) do
    {canon_nodes, gid_map} = canonicalize_nodes(nodes, io_ref_map, gid_map)
    {%{sub | nodes: canon_nodes}, gid_map}
  end

  defp canonicalize_graph_struct(other, _io_ref_map, gid_map), do: {other, gid_map}

  defp canonicalize_nodes(nodes, io_ref_map, gid_map) when is_map(nodes) do
    sorted_nodes =
      nodes
      |> Map.to_list()
      |> Enum.sort_by(&elem(&1, 0))

    {rev_pairs, gid_map} =
      Enum.reduce(sorted_nodes, {[], gid_map}, fn {nid, node}, {acc, gmap} ->
        {node_c, gmap} = canonicalize_node(node, io_ref_map, gmap)
        {[{nid, node_c} | acc], gmap}
      end)

    {Map.new(rev_pairs), gid_map}
  end

  defp canonicalize_nodes(other, _io_ref_map, gid_map), do: {other, gid_map}

  defp canonicalize_node(%{id: _, op: op} = node, io_ref_map, gid_map) do
    {node, gid_map} =
      case Map.fetch(node, :group_id) do
        {:ok, gid} when is_reference(gid) ->
          case Map.fetch(gid_map, gid) do
            {:ok, idx} ->
              {Map.put(node, :group_id, {:group_id, idx}), gid_map}

            :error ->
              idx = map_size(gid_map)
              {Map.put(node, :group_id, {:group_id, idx}), Map.put(gid_map, gid, idx)}
          end

        _ ->
          {node, gid_map}
      end

    node =
      case {op, Map.fetch(node, :io_ref)} do
        {:io_call, {:ok, ref_val}} when is_integer(ref_val) or is_reference(ref_val) ->
          Map.put(node, :io_ref, Map.get(io_ref_map, ref_val, ref_val))

        _ ->
          node
      end

    case node do
      %{op: :cond, clauses: clauses, else_sub: else_sub} ->
        {clauses_c, gid_map} =
          Enum.map_reduce(clauses, gid_map, fn c, gmap ->
            {p_c, gmap} = canonicalize_graph_struct(c.pred_sub, io_ref_map, gmap)
            {b_c, gmap} = canonicalize_graph_struct(c.branch_sub, io_ref_map, gmap)
            {%{c | pred_sub: p_c, branch_sub: b_c}, gmap}
          end)

        {else_c, gid_map} = canonicalize_graph_struct(else_sub, io_ref_map, gid_map)
        {%{node | clauses: clauses_c, else_sub: else_c}, gid_map}

      %{op: :while, cond_sub: cond_sub, body_sub: body_sub} ->
        {cond_c, gid_map} = canonicalize_graph_struct(cond_sub, io_ref_map, gid_map)
        {body_c, gid_map} = canonicalize_graph_struct(body_sub, io_ref_map, gid_map)
        {%{node | cond_sub: cond_c, body_sub: body_c}, gid_map}

      _ ->
        {node, gid_map}
    end
  end

  defp canonicalize_node(other, _io_ref_map, gid_map), do: {other, gid_map}

  defp canonicalize_stages(stages, io_ref_map, gid_map) when is_list(stages) do
    Enum.map_reduce(stages, gid_map, fn
      {:io_call, %{io_ref: ref_val} = st}, gmap
      when is_integer(ref_val) or is_reference(ref_val) ->
        {{:io_call, Map.put(st, :io_ref, Map.get(io_ref_map, ref_val, ref_val))}, gmap}

      {:cond, %{clauses: clauses, else_sub: else_sub} = st}, gmap ->
        {clauses_c, gmap} =
          Enum.map_reduce(clauses, gmap, fn c, inner ->
            {p_c, inner} = canonicalize_graph_struct(c.pred_sub, io_ref_map, inner)
            {b_c, inner} = canonicalize_graph_struct(c.branch_sub, io_ref_map, inner)
            {%{c | pred_sub: p_c, branch_sub: b_c}, inner}
          end)

        {else_c, gmap} = canonicalize_graph_struct(else_sub, io_ref_map, gmap)
        {{:cond, %{st | clauses: clauses_c, else_sub: else_c}}, gmap}

      {:while, %{cond_sub: cond_sub, body_sub: body_sub} = st}, gmap ->
        {cond_c, gmap} = canonicalize_graph_struct(cond_sub, io_ref_map, gmap)
        {body_c, gmap} = canonicalize_graph_struct(body_sub, io_ref_map, gmap)
        {{:while, %{st | cond_sub: cond_c, body_sub: body_c}}, gmap}

      stage, gmap ->
        {stage, gmap}
    end)
  end

  defp canonicalize_stages(other, _io_ref_map, gid_map), do: {other, gid_map}

  defp merge_call_gpu_upload_opts(fallback_opts, plan) do
    base = Keyword.drop(fallback_opts, @unkeyed_gpu_memory_opt_keys)
    upload_opts = Map.get(plan, :gpu_upload_opts, [])

    Keyword.merge(
      base,
      Keyword.take(upload_opts, [:gpu_memory_mode | @unkeyed_gpu_memory_opt_keys])
    )
  end

  @doc false
  def lookup_uncached_fallback(cache_key, plan_ref) do
    epoch_key = uncached_fallback_epoch_key(cache_key)

    case {safe_ets_lookup(epoch_key), safe_ets_lookup(cache_key)} do
      {[{^epoch_key, live_epoch}], [{^cache_key, {row_epoch, cached_list}}]}
      when row_epoch == live_epoch and is_list(cached_list) ->
        case List.keyfind(cached_list, plan_ref, 0) do
          {^plan_ref, entry} ->
            if safe_ets_lookup(epoch_key) == [{epoch_key, live_epoch}] do
              {:ok, entry}
            else
              :miss
            end

          nil ->
            :miss
        end

      _ ->
        :miss
    end
  end

  defp execute_metal4_slim_fallback(plan, param_tensors, dims_tuple, runtime_hooks) do
    compile_fallback_graph = fn slim_graph, fallback_opts, cache_in_ets? ->
      source = Codegen.generate(slim_graph, fallback_opts)
      scr_expr = Codegen.GPU.scratch_bytes(slim_graph, fallback_opts)

      gpu_compile_opts =
        fallback_opts
        |> Keyword.put(:force, false)
        |> Plan.maybe_put_source_origins(CustomKernel.source_origins(slim_graph))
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

    compile_fallback = fn slim_blob, fallback_opts, cache_in_ets? ->
      compile_fallback_graph.(:erlang.binary_to_term(slim_blob), fallback_opts, cache_in_ets?)
    end

    {gpu_kernel, scratch_bytes_expr} =
      case plan.fallback_ref do
        {:direct_slim_compile, slim_graph, fallback_opts} ->
          effective_opts = merge_call_gpu_upload_opts(fallback_opts, plan)
          compile_fallback_graph.(slim_graph, effective_opts, false)

        {:cached_compile, slim_blob, fallback_opts, compiled_key} ->
          effective_opts = merge_call_gpu_upload_opts(fallback_opts, plan)

          Coordinator.cache_fetch_or_store(compiled_key, fn ->
            {:store, compile_fallback.(slim_blob, effective_opts, true)}
          end)

        {:uncached_compile, slim_blob, fallback_opts, plan_ref} ->
          effective_opts = merge_call_gpu_upload_opts(fallback_opts, plan)

          fetch_or_store_uncached_fallback(@m4_uncached_fb_slim_key, plan_ref, fn ->
            compile_fallback.(slim_blob, effective_opts, false)
          end)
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

    Exec.run_plan_with_params(mojo_plan, param_tensors, dims_tuple, runtime_hooks)
  end
end
