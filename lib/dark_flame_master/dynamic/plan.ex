defmodule DarkFlameMaster.Dynamic.Plan do
  @moduledoc false

  alias DarkFlameMaster.{
    BufferPlan,
    Codegen,
    Coordinator,
    CustomKernel,
    Donation,
    GPU,
    Graph,
    Kernel,
    Metal4Plan,
    Segmented,
    Toolchain
  }

  alias DarkFlameMaster.Dynamic.{Exec, Metal4, Opts}
  alias DarkFlameMaster.GPU.OutOfMemoryError

  ## Runtime Plan Construction & Execution

  @doc false
  def build_uncached_defn_mojo_plan(graph, plan_opts, force?) do
    source = Codegen.generate(graph, plan_opts)

    effective_opts =
      if force? do
        device = Keyword.fetch!(plan_opts, :device)
        src_hash = :crypto.hash(:sha256, source)
        marker = {:dfm_defn_forced_src, device, src_hash, Opts.cache_opts_key(plan_opts)}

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

  @doc false
  def build_plan_from_graph(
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

        case Metal4.maybe_build_metal4_plan(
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

          :fallback_uncached ->
            source = precomputed_source || Codegen.generate(graph, gpu_opts)
            build_gpu_plan(graph, schema, source, gpu_opts) |> Map.put(:cache_plan?, false)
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
            {:embedded_scalar, Exec.extract_scalar_u64(bin)}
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

  @doc false
  def maybe_put_source_origins(opts, []), do: opts

  def maybe_put_source_origins(opts, origins) do
    Keyword.update(opts, :source_origins, origins, &(origins ++ &1))
  end
end
