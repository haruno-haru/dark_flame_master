defmodule DarkFlameMaster.Backend do
  @moduledoc """
  `Nx.Backend` backed by AOT-compiled Mojo 1.2 kernels on either GPU (`device: :gpu`, default,
  using persistent refcounted `DeviceBuffer` NIF resources) or CPU (`device: :cpu`).

  Every supported `Nx.Backend` operation executes through Mojo via `DarkFlameMaster` with zero
  silent fallback to `Nx.BinaryBackend`.
  """

  @behaviour Nx.Backend

  alias DarkFlameMaster.{Coordinator, CustomKernel, Dynamic, GPU, Types}
  alias DarkFlameMaster.Application, as: DfmApp
  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Tensor, as: T

  @enforce_keys [:ref]
  defstruct [:ref, device: :gpu]

  @type t :: %__MODULE__{ref: reference() | binary(), device: :gpu | :cpu}

  @unary_ops [
    :exp,
    :expm1,
    :log,
    :log1p,
    :sigmoid,
    :cos,
    :sin,
    :tan,
    :cosh,
    :sinh,
    :tanh,
    :acosh,
    :asinh,
    :atanh,
    :sqrt,
    :rsqrt,
    :cbrt,
    :negate,
    :sign,
    :abs,
    :bitwise_not,
    :is_nan,
    :is_infinity,
    :population_count,
    :count_leading_zeros,
    :floor,
    :ceil,
    :round,
    :erf,
    :erfc,
    :erf_inv,
    :acos,
    :asin,
    :atan
  ]

  @binary_ops [
    :add,
    :subtract,
    :multiply,
    :pow,
    :remainder,
    :divide,
    :atan2,
    :min,
    :max,
    :quotient,
    :bitwise_and,
    :bitwise_or,
    :bitwise_xor,
    :left_shift,
    :right_shift,
    :equal,
    :not_equal,
    :greater,
    :less,
    :greater_equal,
    :less_equal,
    :logical_and,
    :logical_or,
    :logical_xor
  ]

  @unsupported_complex_ops [
    conjugate: 2,
    real: 2,
    imag: 2,
    fft: 3,
    ifft: 3
  ]

  @impl true
  def init(opts) do
    opts = Keyword.validate!(opts, device: :gpu)
    device = Keyword.fetch!(opts, :device)

    unless device in [:cpu, :gpu] do
      raise ArgumentError,
            "invalid :device option for DarkFlameMaster.Backend: #{inspect(device)}, expected :cpu or :gpu"
    end

    opts
  end

  @impl true
  def from_binary(%T{type: type} = out, binary, backend_options) when is_binary(binary) do
    device = device_from_opts(backend_options)
    Types.validate_target_type!(type, device)

    case device do
      :cpu ->
        %{out | data: %__MODULE__{ref: binary, device: :cpu}}

      :gpu ->
        case GPU.from_binary(binary) do
          {:ok, ref} ->
            %{out | data: %__MODULE__{ref: ref, device: :gpu}}

          {:error, %OutOfMemoryError{} = err} ->
            raise err

          {:error, reason} ->
            raise RuntimeError, "GPU upload failed: #{inspect(reason)}"
        end
    end
  end

  @impl true
  def to_binary(%T{type: type, data: %__MODULE__{ref: bin, device: :cpu}}, limit)
      when is_binary(bin) do
    byte_limit = limit * Types.byte_width(type)
    if byte_limit < byte_size(bin), do: binary_part(bin, 0, byte_limit), else: bin
  end

  def to_binary(%T{type: type, data: %__MODULE__{ref: ref, device: :gpu}}, limit) do
    byte_limit = limit * Types.byte_width(type)

    case GPU.to_binary(ref) do
      {:ok, bin} ->
        if byte_limit < byte_size(bin), do: binary_part(bin, 0, byte_limit), else: bin

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot read from a deallocated DarkFlameMaster.Backend tensor"

      {:error, reason} ->
        raise RuntimeError, "GPU download failed: #{inspect(reason)}"
    end
  end

  @impl true
  def backend_copy(%T{} = tensor, Nx.BinaryBackend, backend_options) do
    Nx.BinaryBackend.from_binary(tensor, full_binary(tensor), backend_options)
  end

  def backend_copy(%T{data: %__MODULE__{}} = tensor, __MODULE__, backend_options) do
    from_binary(tensor, full_binary(tensor), backend_options)
  end

  def backend_copy(%T{} = tensor, backend, backend_options) do
    backend.from_binary(tensor, full_binary(tensor), backend_options)
  end

  @impl true
  def backend_transfer(%T{data: %__MODULE__{device: dev}} = tensor, __MODULE__, backend_options) do
    if device_from_opts(backend_options) == dev do
      tensor
    else
      transferred = backend_copy(tensor, __MODULE__, backend_options)
      backend_deallocate(tensor)
      transferred
    end
  end

  def backend_transfer(%T{} = tensor, backend, backend_options) do
    transferred = backend_copy(tensor, backend, backend_options)
    backend_deallocate(tensor)
    transferred
  end

  @impl true
  def backend_deallocate(%T{data: %__MODULE__{device: :cpu}}), do: :ok

  def backend_deallocate(%T{data: %__MODULE__{ref: ref, device: :gpu}}) do
    GPU.deallocate(ref)
  end

  @impl true
  def constant(%T{} = out, scalar, backend_options) do
    device = device_from_opts(backend_options)
    Types.validate_target_type!(out.type, device)
    bin_tensor = Nx.BinaryBackend.constant(out, scalar, [])
    from_binary(out, Nx.to_binary(bin_tensor), backend_options)
  end

  @impl true
  def eye(%T{} = out, backend_options) do
    device = device_from_opts(backend_options)
    Types.validate_target_type!(out.type, device)

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, backend_options)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(device, fn -> Nx.Defn.Expr.eye(out_tmpl, []) end, [])
    end
  end

  @impl true
  def iota(%T{} = out, axis, backend_options) do
    device = device_from_opts(backend_options)
    Types.validate_target_type!(out.type, device)

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, backend_options)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(device, fn -> Nx.Defn.Expr.iota(out_tmpl, axis, []) end, [])
    end
  end

  @impl true
  def to_batched(%T{} = out, %T{data: %__MODULE__{device: dev}} = tensor, opts) do
    leftover = opts[:leftover]
    batch_size = elem(out.shape, 0)
    axis_size = elem(tensor.shape, 0)
    remainder = rem(axis_size, batch_size)
    num_full = div(axis_size, batch_size)

    range =
      if remainder != 0 and leftover == :repeat do
        0..num_full
      else
        0..(num_full - 1)//1
      end

    Stream.map(range, fn
      ^num_full ->
        jit_op(
          dev,
          fn t ->
            Nx.concatenate([
              Nx.slice_along_axis(t, num_full * batch_size, remainder),
              Nx.slice_along_axis(t, 0, batch_size - remainder)
            ])
          end,
          [tensor]
        )

      i ->
        start = i * batch_size
        jit_op(dev, fn t -> Nx.slice_along_axis(t, start, batch_size) end, [tensor])
    end)
  end

  @impl true
  def inspect(%T{} = tensor, inspect_opts) do
    limit = if inspect_opts.limit == :infinity, do: :infinity, else: inspect_opts.limit + 1

    tensor
    |> to_binary(min_elements(tensor, limit))
    |> then(&Nx.Backend.inspect(tensor, &1, inspect_opts))
    |> maybe_add_signature(tensor)
  end

  @impl true
  def from_pointer(_out, _pointer, _mode, _backend_options, _pointer_options) do
    raise ArgumentError, "from_pointer/5 is not supported on DarkFlameMaster.Backend"
  end

  @impl true
  def to_pointer(_tensor, _mode) do
    raise ArgumentError, "to_pointer/2 is not supported on DarkFlameMaster.Backend"
  end

  @impl true
  def block(%CustomKernel{} = spec, output, args, fun) do
    {tensor_args, _opts} = Enum.split_while(args, &(not is_list(&1)))
    device = infer_device(Nx.Defn.Composite.flatten_list(tensor_args))

    if CustomKernel.supports_target?(spec, device) do
      jit_op(
        device,
        fn arg_tuple -> Nx.block(spec, Tuple.to_list(arg_tuple), output, fun) end,
        [List.to_tuple(args)]
      )
    else
      apply(fun, [spec | args])
    end
  end

  def block(struct, _output, args, fun) do
    apply(fun, [struct | args])
  end

  ## Fast-Path Views (reshape / squeeze)

  @impl true
  def reshape(%T{} = out, %T{data: %__MODULE__{ref: bin, device: :cpu}}) do
    %{out | data: %__MODULE__{ref: bin, device: :cpu}}
  end

  def reshape(%T{} = out, %T{} = tensor) do
    device = infer_device([tensor])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(device, fn t -> Nx.Defn.Expr.reshape(out_tmpl, t) end, [tensor])
    end
  end

  @impl true
  def squeeze(%T{} = out, %T{data: %__MODULE__{ref: bin, device: :cpu}}, _axes) do
    %{out | data: %__MODULE__{ref: bin, device: :cpu}}
  end

  def squeeze(%T{} = out, %T{} = tensor, axes) do
    device = infer_device([tensor])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(device, fn t -> Nx.Defn.Expr.squeeze(out_tmpl, t, axes) end, [tensor])
    end
  end

  ## Dynamic-1D Cached Eager Unary Ops (+ as_type, bitcast)

  for op <- @unary_ops ++ [:as_type, :bitcast] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor) do
      run_eager_unary(unquote(op), out, tensor)
    end
  end

  ## Dynamic-1D Cached Eager Equal-Shape Binary Ops (+ general Mojo broadcast fallback)

  for op <- @binary_ops do
    @impl true
    def unquote(op)(%T{} = out, %T{} = t1, %T{} = t2) do
      run_eager_binary(unquote(op), out, t1, t2)
    end
  end

  ## General Mojo-Compiled Eager Callbacks

  @impl true
  def broadcast(%T{} = out, %T{} = tensor, shape, axes) do
    device = infer_device([tensor])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(device, fn t -> Nx.Defn.Expr.broadcast(out_tmpl, t, shape, axes) end, [tensor])
    end
  end

  @impl true
  def transpose(%T{} = out, %T{} = tensor, axes) do
    device = infer_device([tensor])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(device, fn t -> Nx.Defn.Expr.transpose(out_tmpl, t, axes) end, [tensor])
    end
  end

  @impl true
  def pad(%T{} = out, %T{} = tensor, %T{} = pad_value, padding_config) do
    device = infer_device([tensor, pad_value])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        device,
        fn t, pv -> Nx.Defn.Expr.pad(out_tmpl, t, pv, padding_config) end,
        [tensor, pad_value]
      )
    end
  end

  @impl true
  def reverse(%T{} = out, %T{} = tensor, axes) do
    device = infer_device([tensor])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(device, fn t -> Nx.Defn.Expr.reverse(out_tmpl, t, axes) end, [tensor])
    end
  end

  @impl true
  def dot(%T{} = out, %T{} = left, c1, b1, %T{} = right, c2, b2) do
    device = infer_device([left, right])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(device, fn l, r -> Nx.Defn.Expr.dot(out_tmpl, l, c1, b1, r, c2, b2) end, [
        left,
        right
      ])
    end
  end

  @impl true
  def clip(%T{} = out, %T{} = tensor, %T{} = min_t, %T{} = max_t) do
    device = infer_device([tensor, min_t, max_t])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(device, fn x, lo, hi -> Nx.Defn.Expr.clip(out_tmpl, x, lo, hi) end, [
        tensor,
        min_t,
        max_t
      ])
    end
  end

  @impl true
  def select(%T{} = out, %T{} = pred, %T{} = on_true, %T{} = on_false) do
    device = infer_device([pred, on_true, on_false])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        device,
        fn p, t, f -> Nx.Defn.Expr.select(out_tmpl, p, t, f) end,
        [pred, on_true, on_false]
      )
    end
  end

  @impl true
  def slice(%T{} = out, %T{} = tensor, start_indices, lengths, strides) do
    tensor_starts = Enum.filter(start_indices, &match?(%T{}, &1))
    device = infer_device([tensor | tensor_starts])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      if tensor_starts == [] do
        jit_op(
          device,
          fn t -> Nx.Defn.Expr.slice(out_tmpl, t, start_indices, lengths, strides) end,
          [tensor]
        )
      else
        jit_op(
          device,
          fn t, s_tuple ->
            {resolved, []} =
              Enum.map_reduce(start_indices, Tuple.to_list(s_tuple), fn
                %T{}, [h | rest] -> {h, rest}
                int, acc -> {int, acc}
              end)

            Nx.Defn.Expr.slice(out_tmpl, t, resolved, lengths, strides)
          end,
          [tensor, List.to_tuple(tensor_starts)]
        )
      end
    end
  end

  @impl true
  def put_slice(%T{} = out, %T{} = tensor, start_indices, %T{} = slice) do
    tensor_starts = Enum.filter(start_indices, &match?(%T{}, &1))
    device = infer_device([tensor, slice | tensor_starts])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      if tensor_starts == [] do
        jit_op(
          device,
          fn t, sl -> Nx.Defn.Expr.put_slice(out_tmpl, t, start_indices, sl) end,
          [tensor, slice]
        )
      else
        jit_op(
          device,
          fn t, s_tuple, sl ->
            {resolved, []} =
              Enum.map_reduce(start_indices, Tuple.to_list(s_tuple), fn
                %T{}, [h | rest] -> {h, rest}
                int, acc -> {int, acc}
              end)

            Nx.Defn.Expr.put_slice(out_tmpl, t, resolved, sl)
          end,
          [tensor, List.to_tuple(tensor_starts), slice]
        )
      end
    end
  end

  @impl true
  def gather(%T{} = out, %T{} = input, %T{} = indices, opts) do
    device = infer_device([input, indices])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(device, fn inp, idx -> Nx.Defn.Expr.gather(out_tmpl, inp, idx, opts) end, [
        input,
        indices
      ])
    end
  end

  @impl true
  def concatenate(%T{} = out, tensors, axis) do
    device = infer_device(tensors)

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        device,
        fn tuple -> Nx.Defn.Expr.concatenate(out_tmpl, Tuple.to_list(tuple), axis) end,
        [List.to_tuple(tensors)]
      )
    end
  end

  @impl true
  def stack(%T{} = out, tensors, axis) do
    device = infer_device(tensors)

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        device,
        fn tuple -> Nx.Defn.Expr.stack(out_tmpl, Tuple.to_list(tuple), axis) end,
        [List.to_tuple(tensors)]
      )
    end
  end

  @impl true
  def conv(%T{} = out, %T{} = tensor, %T{} = kernel, opts) do
    device = infer_device([tensor, kernel])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(device, fn t, k -> Nx.Defn.Expr.conv(out_tmpl, t, k, opts) end, [tensor, kernel])
    end
  end

  for op <- [
        :all,
        :any,
        :sum,
        :product,
        :reduce_max,
        :reduce_min,
        :argmax,
        :argmin,
        :sort,
        :argsort
      ] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, opts) do
      device = infer_device([tensor])

      if Types.shape_size(out.shape) == 0 do
        from_binary(out, <<>>, device: device)
      else
        out_tmpl = Nx.to_template(out)

        jit_op(device, fn t -> apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, opts]) end, [tensor])
      end
    end
  end

  @impl true
  def reduce(%T{} = out, %T{} = tensor, %T{} = acc, opts, fun) do
    device = infer_device([tensor, acc])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(device, fn t, a -> Nx.Defn.Expr.reduce(out_tmpl, t, a, opts, fun) end, [tensor, acc])
    end
  end

  @impl true
  def window_reduce(%T{} = out, %T{} = tensor, %T{} = acc, window_dims, opts, fun) do
    device = infer_device([tensor, acc])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        device,
        fn t, a -> Nx.Defn.Expr.window_reduce(out_tmpl, t, a, window_dims, opts, fun) end,
        [tensor, acc]
      )
    end
  end

  for op <- [:window_sum, :window_product, :window_max, :window_min] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, window_dims, opts) do
      device = infer_device([tensor])

      if Types.shape_size(out.shape) == 0 do
        from_binary(out, <<>>, device: device)
      else
        out_tmpl = Nx.to_template(out)

        jit_op(
          device,
          fn t -> apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, window_dims, opts]) end,
          [tensor]
        )
      end
    end
  end

  for op <- [:window_scatter_max, :window_scatter_min] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, %T{} = source, %T{} = init_val, window_dims, opts) do
      device = infer_device([tensor, source, init_val])

      if Types.shape_size(out.shape) == 0 do
        from_binary(out, <<>>, device: device)
      else
        out_tmpl = Nx.to_template(out)

        jit_op(
          device,
          fn t, s, iv ->
            apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, s, iv, window_dims, opts])
          end,
          [tensor, source, init_val]
        )
      end
    end
  end

  for op <- [:indexed_add, :indexed_put] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = target, %T{} = indices, %T{} = updates, opts) do
      device = infer_device([target, indices, updates])

      if Types.shape_size(out.shape) == 0 do
        from_binary(out, <<>>, device: device)
      else
        out_tmpl = Nx.to_template(out)

        jit_op(
          device,
          fn tgt, idx, upd ->
            apply(Nx.Defn.Expr, unquote(op), [out_tmpl, tgt, idx, upd, opts])
          end,
          [target, indices, updates]
        )
      end
    end
  end

  @impl true
  def triangular_solve(%T{} = out, %T{} = a, %T{} = b, opts) do
    device = infer_device([a, b])

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, device: device)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(device, fn ta, tb -> Nx.Defn.Expr.triangular_solve(out_tmpl, ta, tb, opts) end, [
        a,
        b
      ])
    end
  end

  for {op, arity} <- @unsupported_complex_ops do
    args = Macro.generate_arguments(arity, __MODULE__)

    @impl true
    def unquote(op)(unquote_splicing(args)) do
      _ = [unquote_splicing(args)]

      raise ArgumentError,
            "#{unquote(op)}/#{unquote(arity)} (complex numbers / FFT) is not yet supported on DarkFlameMaster.Backend"
    end
  end

  ## Eager Execution Helpers

  defp run_eager_unary(op, %T{} = out, %T{} = tensor) do
    device = infer_device([tensor])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    size = Types.shape_size(out.shape)

    if size == 0 do
      from_binary(out, <<>>, device: device)
    else
      compiled = fetch_or_compile_unary(op, tensor.type, out.type, device)
      flat_in = flatten_tensor_view(tensor, size)
      res = compiled.(flat_in)
      %{out | data: res.data}
    end
  end

  defp run_eager_binary(op, %T{} = out, %T{} = t1, %T{} = t2) do
    device = infer_device([t1, t2])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(t1.type, device)
    Types.validate_target_type!(t2.type, device)
    size = Types.shape_size(out.shape)

    cond do
      size == 0 ->
        from_binary(out, <<>>, device: device)

      t1.shape == t2.shape and t1.shape == out.shape ->
        compiled = fetch_or_compile_binary(op, t1.type, t2.type, out.type, device)
        flat1 = flatten_tensor_view(t1, size)
        flat2 = flatten_tensor_view(t2, size)
        res = compiled.(flat1, flat2)
        %{out | data: res.data}

      true ->
        out_tmpl = Nx.to_template(out)
        jit_op(device, fn a, b -> apply(Nx.Defn.Expr, op, [out_tmpl, a, b]) end, [t1, t2])
    end
  end

  defp fetch_or_compile_unary(op, in_type, out_type, device) do
    key = {:dfm_eager_unary, op, in_type, out_type, device}
    table = DfmApp.cache_table()

    case :ets.lookup(table, key) do
      [{^key, compiled}] ->
        compiled

      [] ->
        Coordinator.single_flight(key, fn ->
          case :ets.lookup(table, key) do
            [{^key, compiled}] ->
              compiled

            [] ->
              fun = fn x ->
                out_tmpl = %T{type: out_type, shape: x.shape, names: [nil]}
                apply(Nx.Defn.Expr, op, [out_tmpl, x])
              end

              tmpl = DarkFlameMaster.dyn({{:dyn, :n}}, in_type)

              compiled =
                Dynamic.compile(fun, [tmpl],
                  target: device,
                  output_backend: __MODULE__
                )

              :ets.insert(table, {key, compiled})
              compiled
          end
        end)
    end
  end

  defp fetch_or_compile_binary(op, t1_type, t2_type, out_type, device) do
    key = {:dfm_eager_binary, op, t1_type, t2_type, out_type, device}
    table = DfmApp.cache_table()

    case :ets.lookup(table, key) do
      [{^key, compiled}] ->
        compiled

      [] ->
        Coordinator.single_flight(key, fn ->
          case :ets.lookup(table, key) do
            [{^key, compiled}] ->
              compiled

            [] ->
              fun = fn a, b ->
                out_tmpl = %T{type: out_type, shape: a.shape, names: [nil]}
                apply(Nx.Defn.Expr, op, [out_tmpl, a, b])
              end

              tmpl1 = DarkFlameMaster.dyn({{:dyn, :n}}, t1_type)
              tmpl2 = DarkFlameMaster.dyn({{:dyn, :n}}, t2_type)

              compiled =
                Dynamic.compile(fun, [tmpl1, tmpl2],
                  target: device,
                  output_backend: __MODULE__
                )

              :ets.insert(table, {key, compiled})
              compiled
          end
        end)
    end
  end

  defp flatten_tensor_view(%T{} = t, size) do
    %{t | shape: {size}, names: [nil], vectorized_axes: []}
  end

  defp jit_op(device, fun, args) do
    Nx.Defn.jit_apply(fun, args,
      compiler: DarkFlameMaster,
      target: device,
      output_backend: __MODULE__
    )
  end

  defp device_from_opts(opts) when is_list(opts), do: Keyword.get(opts, :device, :gpu)
  defp device_from_opts(_), do: :gpu

  defp infer_device(tensors) do
    Enum.find_value(tensors, :gpu, fn
      %T{data: %__MODULE__{device: dev}} -> dev
      _ -> nil
    end)
  end

  defp full_binary(%T{data: %__MODULE__{ref: bin, device: :cpu}}) when is_binary(bin), do: bin

  defp full_binary(%T{data: %__MODULE__{ref: ref, device: :gpu}}) do
    case GPU.to_binary(ref) do
      {:ok, bin} ->
        bin

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot read from a deallocated DarkFlameMaster.Backend tensor"

      {:error, reason} ->
        raise RuntimeError, "GPU download failed: #{inspect(reason)}"
    end
  end

  defp min_elements(%T{shape: shape}, :infinity), do: Types.shape_size(shape)
  defp min_elements(%T{shape: shape}, limit), do: min(Types.shape_size(shape), limit)

  if Application.compile_env(:dark_flame_master, :add_backend_on_inspect, true) do
    defp maybe_add_signature(result, %T{data: %__MODULE__{device: dev}}) do
      Inspect.Algebra.concat(["DarkFlameMaster.Backend<#{dev}>", Inspect.Algebra.line(), result])
    end
  else
    defp maybe_add_signature(result, _tensor), do: result
  end
end
