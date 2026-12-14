defmodule DarkFlameMaster.Compiler do
  @moduledoc """
  `Nx.Defn.Compiler` implementation that lowers `Nx.Defn.Expr` computation graphs into fused
  Mojo 1.2 kernels, compiles them AOT into native shared libraries, and executes them zero-copy
  via `DarkFlameMaster.NIF` on CPU (SIMD + multi-core pthreads + persistent CPU DeviceContext)
  or GPU (persistent `DeviceContext` + shared scratch arena + device-resident
  `DarkFlameMaster.Backend` buffers).
  """

  @behaviour Nx.Defn.Compiler

  alias DarkFlameMaster.{Backend, Codegen, CustomKernel, GPU, Graph, Kernel}
  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Defn.Composite

  @impl true
  def __partitions_options__(opts) do
    List.duplicate(opts, Keyword.get(opts, :max_concurrency, 1))
  end

  @impl true
  def __to_backend__(opts) do
    case Keyword.get(opts, :target, :cpu) do
      :gpu -> {Backend, [device: :gpu, device_id: Keyword.get(opts, :device_id, 0)]}
      _ -> {Nx.BinaryBackend, []}
    end
  end

  @impl true
  def __jit__(key, vars, fun, args_list, opts) do
    __compile__(key, vars, fun, opts).(args_list)
  end

  @impl true
  def __compile__(_key, vars, fun, opts) do
    target = Keyword.get(opts, :target, :cpu)
    composite_expr = fun.(vars)
    graph = Graph.from_expr(composite_expr, Keyword.put(opts, :target, target))
    source = Codegen.generate(graph, opts)

    case target do
      :cpu -> compile_cpu(graph, source, opts)
      :gpu -> compile_gpu(graph, source, opts)
    end
  end

  ## CPU Execution Path

  defp compile_cpu(graph, source, opts) do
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

    output_sizes = Enum.map(graph.outputs, & &1.bytes)

    fn args_list ->
      Enum.map(args_list, fn params ->
        execute_cpu(graph, kernel, params, output_sizes, threads, output_backend)
      end)
    end
  end

  defp execute_cpu(graph, kernel, params, output_sizes, threads, output_backend) do
    param_tensors =
      for inp <- graph.inputs, inp.kind == :param, into: %{} do
        {inp.slot, fetch_param_tensor!(params, inp.param_idx)}
      end

    any_cpu_backend_input? =
      Enum.any?(param_tensors, fn {_slot, %Nx.Tensor{data: data}} ->
        match?(%Backend{device: :cpu}, data)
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

        %{kind: :param, slot: slot} ->
          param_tensors |> Map.fetch!(slot) |> tensor_to_binary()
      end)

    result =
      if kernel.parallel_range? do
        [out] = graph.outputs
        Kernel.invoke_parallel(kernel, input_bins, output_sizes, out.size, threads)
      else
        Kernel.invoke(kernel, input_bins, output_sizes)
      end

    case result do
      {:ok, out_bins} ->
        if return_dfm_cpu? do
          wrap_cpu_backend_outputs(graph.output_template, out_bins)
        else
          wrap_binary_outputs(graph.output_template, out_bins)
        end

      {:error, code} ->
        raise RuntimeError, "Mojo CPU kernel execution failed with error: #{inspect(code)}"
    end
  end

  ## Persistent GPU Execution Path

  defp compile_gpu(graph, source, opts) do
    sync? = Keyword.get(opts, :sync, true)
    do_sync = if sync?, do: 1, else: 0
    output_backend = Keyword.get(opts, :output_backend, :auto)
    scratch_bytes = Codegen.GPU.scratch_bytes(graph, opts)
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

    # Pre-upload any embedded closure tensors (e.g. weights) to GPU memory ONCE at compile time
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

    output_sizes = Enum.map(graph.outputs, & &1.bytes)

    fn args_list ->
      Enum.map(args_list, fn params ->
        execute_gpu(
          graph,
          gpu_kernel,
          embedded_gpu_bufs,
          params,
          output_sizes,
          scratch_bytes,
          do_sync,
          output_backend
        )
      end)
    end
  end

  defp execute_gpu(
         graph,
         gpu_kernel,
         embedded_gpu_bufs,
         params,
         output_sizes,
         scratch_bytes,
         do_sync,
         output_backend
       ) do
    param_tensors =
      for inp <- graph.inputs, inp.kind == :param, into: %{} do
        {inp.slot, fetch_param_tensor!(params, inp.param_idx)}
      end

    any_device_input? =
      Enum.any?(param_tensors, fn {_slot, %Nx.Tensor{data: data}} ->
        match?(%Backend{device: :gpu}, data)
      end)

    return_device? =
      case output_backend do
        Backend -> true
        Nx.BinaryBackend -> false
        :auto -> any_device_input?
      end

    if return_device? do
      device_id = gpu_kernel.device_id

      # Zero-copy device-resident hot path: inputs on DarkFlameMaster.Backend pass straight through,
      # embedded weights reuse compile-time GPU buffers, and any mixed host binaries upload into
      # pooled transient GPU buffers inside the NIF with zero throwaway BEAM resources.
      dev_inputs =
        Enum.map(graph.inputs, fn
          %{kind: :embedded, slot: slot} ->
            Map.fetch!(embedded_gpu_bufs, slot)

          %{kind: :param, slot: slot} ->
            case Map.fetch!(param_tensors, slot) do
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
             {},
             do_sync
           ) do
        {:ok, out_refs} ->
          {container, []} =
            Composite.traverse(graph.output_template, out_refs, fn template, [ref | rest] ->
              tensor = %{
                template
                | data: %Backend{ref: ref, device: :gpu, device_id: device_id},
                  donatable?: false
              }

              {tensor, rest}
            end)

          container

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
          %{kind: :param, slot: slot} -> param_tensors |> Map.fetch!(slot) |> tensor_to_binary()
        end)

      case GPU.invoke_host(
             gpu_kernel.ctx,
             gpu_kernel.ref,
             in_bins,
             output_sizes,
             scratch_bytes,
             {}
           ) do
        {:ok, out_bins} ->
          wrap_binary_outputs(graph.output_template, out_bins)

        {:error, %OutOfMemoryError{} = err} ->
          raise err

        {:error, reason} ->
          raise RuntimeError, "Mojo GPU host-bridged execution failed: #{inspect(reason)}"
      end
    end
  end

  defp fetch_param_tensor!(params, idx) do
    case Enum.fetch!(params, idx).() do
      %Nx.Tensor{data: %Nx.Defn.Expr{}} = tensor ->
        raise ArgumentError,
              "cannot pass a tensor expression as argument to defn, got: #{inspect(tensor)}"

      %Nx.Tensor{} = tensor ->
        tensor
    end
  end

  defp wrap_binary_outputs(template, out_bins) do
    {container, []} =
      Composite.traverse(template, out_bins, fn tmpl, [bin | rest] ->
        tensor = %{tmpl | data: %Nx.BinaryBackend{state: bin}, donatable?: false}
        {tensor, rest}
      end)

    container
  end

  defp wrap_cpu_backend_outputs(template, out_bins) do
    {container, []} =
      Composite.traverse(template, out_bins, fn tmpl, [bin | rest] ->
        tensor = %{
          tmpl
          | data: %Backend{ref: bin, device: :cpu, device_id: nil},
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
end
