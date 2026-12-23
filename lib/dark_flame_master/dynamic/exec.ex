defmodule DarkFlameMaster.Dynamic.Exec do
  @moduledoc false

  alias DarkFlameMaster.{
    Backend,
    BufferPlan,
    GPU,
    Kernel,
    Metal4Plan,
    Segmented,
    SymDim
  }

  alias DarkFlameMaster.Dynamic.{Metal4, Schema}
  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Defn.Composite

  @doc false
  def run_plan_with_params(%{segmented?: true} = plan, param_tensors, dims_tuple, runtime_hooks) do
    Segmented.execute(plan, param_tensors, dims_tuple, runtime_hooks)
  end

  def run_plan_with_params(%{device: :cpu} = plan, param_tensors, dims_tuple, _runtime_hooks) do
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

  def run_plan_with_params(
        %{device: :gpu, metal4_plan: %Metal4Plan{}} = plan,
        param_tensors,
        dims_tuple,
        runtime_hooks
      ) do
    Metal4.run(plan, param_tensors, dims_tuple, runtime_hooks)
  end

  @doc false
  def run_plan_with_params(%{device: :gpu} = plan, param_tensors, dims_tuple, _runtime_hooks) do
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

  @doc false
  def eval_lazy_param!(thunk) do
    case thunk.() do
      %Nx.Tensor{data: %Nx.Defn.Expr{}} = tensor ->
        raise ArgumentError,
              "cannot pass a tensor expression as argument to defn, got: #{inspect(tensor)}"

      %Nx.Tensor{} = tensor ->
        Schema.reject_vectorized!(tensor)
    end
  end

  @doc false
  def extract_scalar_u64(bin) when is_binary(bin) do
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

  @doc false
  def domain_guard_satisfied?({:shape_spec, inner}, dims_tuple) do
    domain_guard_satisfied?(inner, dims_tuple)
  end

  def domain_guard_satisfied?({:shape_spec_stride, inner}, dims_tuple) do
    domain_guard_satisfied?(inner, dims_tuple)
  end

  def domain_guard_satisfied?({:gte, expr, bound, _msg}, dims_tuple) do
    SymDim.eval(expr, dims_tuple) >= bound
  end

  def domain_guard_satisfied?({:lte, lhs, rhs, _msg}, dims_tuple) do
    SymDim.eval(lhs, dims_tuple) <= SymDim.eval(rhs, dims_tuple)
  end

  def domain_guard_satisfied?({:lte_sum, a, b, rhs, _msg}, dims_tuple) do
    SymDim.eval(a, dims_tuple) + SymDim.eval(b, dims_tuple) <= SymDim.eval(rhs, dims_tuple)
  end

  def domain_guard_satisfied?({:eq, lhs, rhs, _msg}, dims_tuple) do
    SymDim.eval(lhs, dims_tuple) == SymDim.eval(rhs, dims_tuple)
  end

  def domain_guard_satisfied?({:nonzero, expr, _msg}, dims_tuple) do
    SymDim.eval(expr, dims_tuple) != 0
  end

  @doc false
  def shape_specialization_guard?({:shape_spec, _inner}), do: true
  def shape_specialization_guard?({:shape_spec_stride, _inner}), do: true
  def shape_specialization_guard?(_), do: false

  @doc false
  def linalg_aspect_guard?({:shape_spec, _inner}), do: true
  def linalg_aspect_guard?(_), do: false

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

  defp format_domain_guard_error({:shape_spec_stride, inner}, dims_tuple) do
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

  @doc false
  def wrap_binary_outputs(template, shapes, out_bins) do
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

  @doc false
  def wrap_device_outputs(template, shapes, out_refs, device_id) do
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
end
