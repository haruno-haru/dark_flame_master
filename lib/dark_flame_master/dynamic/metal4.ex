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
    SymDim
  }

  alias DarkFlameMaster.Dynamic.{Exec, Opts, Plan}
  alias DarkFlameMaster.GPU.OutOfMemoryError

  @ns DarkFlameMaster.Dynamic

  @doc false
  def maybe_build_metal4_plan(
        graph,
        schema,
        gpu_opts,
        precomputed_source,
        cache_fallback_spec?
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
                     cache_fallback_spec?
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

    fallback_ref =
      if strict_native? do
        nil
      else
        slim_blob = :erlang.term_to_binary(strip_embedded_binaries(graph))
        fallback_opts = opts |> Keyword.put(:metal4_native, false) |> Keyword.put(:force, false)

        if cache_fallback_spec? do
          fb_hash = :crypto.hash(:sha256, slim_blob)
          fb_opts_key = Opts.cache_opts_key(fallback_opts)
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
      strict_label: strict_label,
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
    compile_fallback = fn slim_blob, fallback_opts, cache_in_ets? ->
      slim_graph = :erlang.binary_to_term(slim_blob)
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

    {gpu_kernel, scratch_bytes_expr} =
      case plan.fallback_ref do
        {:cached_compile, slim_blob, fallback_opts, compiled_key} ->
          Coordinator.cache_fetch_or_store(compiled_key, fn ->
            {:store, compile_fallback.(slim_blob, fallback_opts, true)}
          end)

        {:uncached_compile, slim_blob, fallback_opts, plan_ref} ->
          fb_key = {@ns, :m4_uncached_fallback_cache}
          cached_list = Process.get(fb_key, [])

          case List.keyfind(cached_list, plan_ref, 0) do
            {^plan_ref, compiled} ->
              compiled

            nil ->
              compiled = compile_fallback.(slim_blob, fallback_opts, false)
              updated = [{plan_ref, compiled} | Enum.take(cached_list, @m4_uncached_fb_max - 1)]
              Process.put(fb_key, updated)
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

    Exec.run_plan_with_params(mojo_plan, param_tensors, dims_tuple, runtime_hooks)
  end
end
