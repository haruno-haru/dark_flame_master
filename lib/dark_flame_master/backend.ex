defmodule DarkFlameMaster.Backend do
  @moduledoc """
  `Nx.Backend` backed by AOT-compiled Mojo 1.2 kernels on either GPU (`device: :gpu`, default,
  using persistent refcounted `DeviceBuffer` NIF resources) or CPU (`device: :cpu`).

  Every supported `Nx.Backend` operation executes through Mojo via `DarkFlameMaster` with zero
  silent fallback to `Nx.BinaryBackend`.
  """

  @behaviour Nx.Backend

  alias DarkFlameMaster.{Coordinator, CustomKernel, Dynamic, GPU, Types}
  alias DarkFlameMaster.GPU.OutOfMemoryError
  alias Nx.Tensor, as: T

  @enforce_keys [:ref]
  defstruct [:ref, device: :gpu, device_id: 0]

  @type t :: %__MODULE__{
          ref: reference() | binary(),
          device: :gpu | :cpu,
          device_id: non_neg_integer() | nil
        }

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
    :atan,
    :conjugate,
    :real,
    :imag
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

  @impl true
  def init(opts) do
    opts = Keyword.validate!(opts, device: :gpu, device_id: 0)
    device = Keyword.fetch!(opts, :device)
    device_id = Keyword.fetch!(opts, :device_id)

    unless device in [:cpu, :gpu] do
      raise ArgumentError,
            "invalid :device option for DarkFlameMaster.Backend: #{inspect(device)}, expected :cpu or :gpu"
    end

    unless is_integer(device_id) and device_id >= 0 do
      raise ArgumentError,
            "invalid :device_id option for DarkFlameMaster.Backend: #{inspect(device_id)}, expected a non-negative integer"
    end

    opts
  end

  @impl true
  def from_binary(%T{type: type} = out, binary, backend_options) when is_binary(binary) do
    {device, device_id} = target_from_opts(backend_options)
    Types.validate_target_type!(type, device)

    case device do
      :cpu ->
        %{out | data: %__MODULE__{ref: binary, device: :cpu, device_id: nil}}

      :gpu ->
        case GPU.from_binary(binary, device_id: device_id) do
          {:ok, ref} ->
            %{out | data: %__MODULE__{ref: ref, device: :gpu, device_id: device_id}}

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

  def to_binary(
        %T{type: type, data: %__MODULE__{ref: ref, device: :gpu, device_id: device_id}},
        limit
      ) do
    byte_limit = limit * Types.byte_width(type)

    case GPU.to_binary(ref, device_id: device_id) do
      {:ok, bin} ->
        if byte_limit < byte_size(bin), do: binary_part(bin, 0, byte_limit), else: bin

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot read from a deallocated DarkFlameMaster.Backend tensor"

      {:error, :device_mismatch} ->
        raise ArgumentError,
              "GPU buffer does not belong to DarkFlameMaster.Backend device #{device_id}"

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
  def backend_transfer(
        %T{data: %__MODULE__{device: dev, device_id: did}} = tensor,
        __MODULE__,
        backend_options
      ) do
    same_target? =
      case {dev, target_from_opts(backend_options)} do
        {:cpu, {:cpu, _}} -> true
        {:gpu, {:gpu, target_id}} -> did == target_id
        _ -> false
      end

    if same_target? do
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
    {device, _device_id} = target_from_opts(backend_options)
    Types.validate_target_type!(out.type, device)
    bin_tensor = Nx.BinaryBackend.constant(out, scalar, [])
    from_binary(out, Nx.to_binary(bin_tensor), backend_options)
  end

  @impl true
  def eye(%T{} = out, backend_options) do
    {device, _device_id} = target = target_from_opts(backend_options)
    Types.validate_target_type!(out.type, device)

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, backend_options)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(target, fn -> Nx.Defn.Expr.eye(out_tmpl, []) end, [])
    end
  end

  @impl true
  def iota(%T{} = out, axis, backend_options) do
    {device, _device_id} = target = target_from_opts(backend_options)
    Types.validate_target_type!(out.type, device)

    if Types.shape_size(out.shape) == 0 do
      from_binary(out, <<>>, backend_options)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(target, fn -> Nx.Defn.Expr.iota(out_tmpl, axis, []) end, [])
    end
  end

  @impl true
  def to_batched(
        %T{} = out,
        %T{data: %__MODULE__{device: dev, device_id: did}} = tensor,
        opts
      ) do
    target = {dev, did}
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
          target,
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
        jit_op(target, fn t -> Nx.slice_along_axis(t, start, batch_size) end, [tensor])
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
    {device, _device_id} = target = infer_target(Nx.Defn.Composite.flatten_list(tensor_args))

    if CustomKernel.supports_target?(spec, device) do
      jit_op(
        target,
        fn arg_tuple -> Nx.block(spec, Tuple.to_list(arg_tuple), output, fun) end,
        [List.to_tuple(args)]
      )
    else
      apply(fun, [spec | args])
    end
  end

  def block(%Nx.Block.LinAlg.Eigh{} = spec, output, [tensor], fun) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(tensor.type, device)
    jit_op(target, fn t -> Nx.block(spec, [t], output, fun) end, [tensor])
  end

  def block(%Nx.Block.LinAlg.SVD{} = spec, output, [tensor], fun) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(tensor.type, device)
    jit_op(target, fn t -> Nx.block(spec, [t], output, fun) end, [tensor])
  end

  def block(struct, _output, args, fun) do
    apply(fun, [struct | args])
  end

  ## Fast-Path Views (reshape / squeeze)

  @impl true
  def reshape(%T{} = out, %T{data: %__MODULE__{ref: bin, device: :cpu}}) do
    %{out | data: %__MODULE__{ref: bin, device: :cpu, device_id: nil}}
  end

  def reshape(%T{} = out, %T{} = tensor) do
    target = infer_target([tensor])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(target, fn t -> Nx.Defn.Expr.reshape(out_tmpl, t) end, [tensor])
    end
  end

  @impl true
  def squeeze(%T{} = out, %T{data: %__MODULE__{ref: bin, device: :cpu}}, _axes) do
    %{out | data: %__MODULE__{ref: bin, device: :cpu, device_id: nil}}
  end

  def squeeze(%T{} = out, %T{} = tensor, axes) do
    target = infer_target([tensor])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(target, fn t -> Nx.Defn.Expr.squeeze(out_tmpl, t, axes) end, [tensor])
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
    target = infer_target([tensor])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(target, fn t -> Nx.Defn.Expr.broadcast(out_tmpl, t, shape, axes) end, [tensor])
    end
  end

  @impl true
  def transpose(%T{} = out, %T{} = tensor, axes) do
    target = infer_target([tensor])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(target, fn t -> Nx.Defn.Expr.transpose(out_tmpl, t, axes) end, [tensor])
    end
  end

  @impl true
  def pad(%T{} = out, %T{} = tensor, %T{} = pad_value, padding_config) do
    target = infer_target([tensor, pad_value])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        target,
        fn t, pv -> Nx.Defn.Expr.pad(out_tmpl, t, pv, padding_config) end,
        [tensor, pad_value]
      )
    end
  end

  @impl true
  def reverse(%T{} = out, %T{} = tensor, axes) do
    target = infer_target([tensor])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(target, fn t -> Nx.Defn.Expr.reverse(out_tmpl, t, axes) end, [tensor])
    end
  end

  @impl true
  def dot(%T{} = out, %T{} = left, c1, b1, %T{} = right, c2, b2) do
    target = infer_target([left, right])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(target, fn l, r -> Nx.Defn.Expr.dot(out_tmpl, l, c1, b1, r, c2, b2) end, [
        left,
        right
      ])
    end
  end

  @impl true
  def clip(%T{} = out, %T{} = tensor, %T{} = min_t, %T{} = max_t) do
    target = infer_target([tensor, min_t, max_t])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(target, fn x, lo, hi -> Nx.Defn.Expr.clip(out_tmpl, x, lo, hi) end, [
        tensor,
        min_t,
        max_t
      ])
    end
  end

  @impl true
  def select(%T{} = out, %T{} = pred, %T{} = on_true, %T{} = on_false) do
    target = infer_target([pred, on_true, on_false])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        target,
        fn p, t, f -> Nx.Defn.Expr.select(out_tmpl, p, t, f) end,
        [pred, on_true, on_false]
      )
    end
  end

  @impl true
  def slice(%T{} = out, %T{} = tensor, start_indices, lengths, strides) do
    tensor_starts = Enum.filter(start_indices, &match?(%T{}, &1))
    target = infer_target([tensor | tensor_starts])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      if tensor_starts == [] do
        jit_op(
          target,
          fn t -> Nx.Defn.Expr.slice(out_tmpl, t, start_indices, lengths, strides) end,
          [tensor]
        )
      else
        jit_op(
          target,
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
    target = infer_target([tensor, slice | tensor_starts])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      if tensor_starts == [] do
        jit_op(
          target,
          fn t, sl -> Nx.Defn.Expr.put_slice(out_tmpl, t, start_indices, sl) end,
          [tensor, slice]
        )
      else
        jit_op(
          target,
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
    target = infer_target([input, indices])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(target, fn inp, idx -> Nx.Defn.Expr.gather(out_tmpl, inp, idx, opts) end, [
        input,
        indices
      ])
    end
  end

  @impl true
  def concatenate(%T{} = out, tensors, axis) do
    target = infer_target(tensors)

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        target,
        fn tuple -> Nx.Defn.Expr.concatenate(out_tmpl, Tuple.to_list(tuple), axis) end,
        [List.to_tuple(tensors)]
      )
    end
  end

  @impl true
  def stack(%T{} = out, tensors, axis) do
    target = infer_target(tensors)

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        target,
        fn tuple -> Nx.Defn.Expr.stack(out_tmpl, Tuple.to_list(tuple), axis) end,
        [List.to_tuple(tensors)]
      )
    end
  end

  @impl true
  def conv(%T{} = out, %T{} = tensor, %T{} = kernel, opts) do
    target = infer_target([tensor, kernel])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(target, fn t, k -> Nx.Defn.Expr.conv(out_tmpl, t, k, opts) end, [tensor, kernel])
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
      target = infer_target([tensor])

      if Types.shape_size(out.shape) == 0 do
        empty_tensor(out, target)
      else
        out_tmpl = Nx.to_template(out)

        jit_op(target, fn t -> apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, opts]) end, [tensor])
      end
    end
  end

  @impl true
  def reduce(%T{} = out, %T{} = tensor, %T{} = acc, opts, fun) do
    target = infer_target([tensor, acc])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)
      jit_op(target, fn t, a -> Nx.Defn.Expr.reduce(out_tmpl, t, a, opts, fun) end, [tensor, acc])
    end
  end

  @impl true
  def window_reduce(%T{} = out, %T{} = tensor, %T{} = acc, window_dims, opts, fun) do
    target = infer_target([tensor, acc])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(
        target,
        fn t, a -> Nx.Defn.Expr.window_reduce(out_tmpl, t, a, window_dims, opts, fun) end,
        [tensor, acc]
      )
    end
  end

  for op <- [:window_sum, :window_product, :window_max, :window_min] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, window_dims, opts) do
      target = infer_target([tensor])

      if Types.shape_size(out.shape) == 0 do
        empty_tensor(out, target)
      else
        out_tmpl = Nx.to_template(out)

        jit_op(
          target,
          fn t -> apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, window_dims, opts]) end,
          [tensor]
        )
      end
    end
  end

  for op <- [:window_scatter_max, :window_scatter_min] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, %T{} = source, %T{} = init_val, window_dims, opts) do
      target = infer_target([tensor, source, init_val])

      if Types.shape_size(out.shape) == 0 do
        empty_tensor(out, target)
      else
        out_tmpl = Nx.to_template(out)

        jit_op(
          target,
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
    def unquote(op)(%T{} = out, %T{} = target_t, %T{} = indices, %T{} = updates, opts) do
      target = infer_target([target_t, indices, updates])

      if Types.shape_size(out.shape) == 0 do
        empty_tensor(out, target)
      else
        out_tmpl = Nx.to_template(out)

        jit_op(
          target,
          fn tgt, idx, upd ->
            apply(Nx.Defn.Expr, unquote(op), [out_tmpl, tgt, idx, upd, opts])
          end,
          [target_t, indices, updates]
        )
      end
    end
  end

  @impl true
  def triangular_solve(%T{} = out, %T{} = a, %T{} = b, opts) do
    target = infer_target([a, b])

    if Types.shape_size(out.shape) == 0 do
      empty_tensor(out, target)
    else
      out_tmpl = Nx.to_template(out)

      jit_op(target, fn ta, tb -> Nx.Defn.Expr.triangular_solve(out_tmpl, ta, tb, opts) end, [
        a,
        b
      ])
    end
  end

  for op <- [:fft, :ifft] do
    @impl true
    def unquote(op)(%T{} = out, %T{} = tensor, opts) do
      {device, _device_id} = target = infer_target([tensor])
      Types.validate_target_type!(out.type, device)
      Types.validate_target_type!(tensor.type, device)

      if Types.shape_size(out.shape) == 0 do
        empty_tensor(out, target)
      else
        out_tmpl = Nx.to_template(out)

        jit_op(
          target,
          fn t -> apply(Nx.Defn.Expr, unquote(op), [out_tmpl, t, opts]) end,
          [tensor]
        )
      end
    end
  end

  ## Eager Execution Helpers

  defp run_eager_unary(op, %T{} = out, %T{} = tensor) do
    {device, _device_id} = target = infer_target([tensor])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(tensor.type, device)
    size = Types.shape_size(out.shape)

    if size == 0 do
      empty_tensor(out, target)
    else
      compiled = fetch_or_compile_unary(op, tensor.type, out.type, target)
      flat_in = flatten_tensor_view(tensor, size)
      res = compiled.(flat_in)
      %{out | data: res.data}
    end
  end

  defp run_eager_binary(op, %T{} = out, %T{} = t1, %T{} = t2) do
    {device, _device_id} = target = infer_target([t1, t2])
    Types.validate_target_type!(out.type, device)
    Types.validate_target_type!(t1.type, device)
    Types.validate_target_type!(t2.type, device)
    size = Types.shape_size(out.shape)

    cond do
      size == 0 ->
        empty_tensor(out, target)

      t1.shape == t2.shape and t1.shape == out.shape ->
        compiled = fetch_or_compile_binary(op, t1.type, t2.type, out.type, target)
        flat1 = flatten_tensor_view(t1, size)
        flat2 = flatten_tensor_view(t2, size)
        res = compiled.(flat1, flat2)
        %{out | data: res.data}

      true ->
        out_tmpl = Nx.to_template(out)
        jit_op(target, fn a, b -> apply(Nx.Defn.Expr, op, [out_tmpl, a, b]) end, [t1, t2])
    end
  end

  defp fetch_or_compile_unary(op, in_type, out_type, {device, device_id} = target) do
    key = {:dfm_eager_unary, op, in_type, out_type, target}

    Coordinator.cache_fetch_or_store(key, fn ->
      fun = fn x ->
        out_tmpl = %T{type: out_type, shape: x.shape, names: [nil]}
        apply(Nx.Defn.Expr, op, [out_tmpl, x])
      end

      tmpl = DarkFlameMaster.dyn({{:dyn, :n}}, in_type)
      compile_opts = compile_opts_for_target(device, device_id)

      {:store, Dynamic.compile(fun, [tmpl], compile_opts)}
    end)
  end

  defp fetch_or_compile_binary(op, t1_type, t2_type, out_type, {device, device_id} = target) do
    key = {:dfm_eager_binary, op, t1_type, t2_type, out_type, target}

    Coordinator.cache_fetch_or_store(key, fn ->
      fun = fn a, b ->
        out_tmpl = %T{type: out_type, shape: a.shape, names: [nil]}
        apply(Nx.Defn.Expr, op, [out_tmpl, a, b])
      end

      tmpl1 = DarkFlameMaster.dyn({{:dyn, :n}}, t1_type)
      tmpl2 = DarkFlameMaster.dyn({{:dyn, :n}}, t2_type)
      compile_opts = compile_opts_for_target(device, device_id)

      {:store, Dynamic.compile(fun, [tmpl1, tmpl2], compile_opts)}
    end)
  end

  defp compile_opts_for_target(:gpu, device_id) do
    [target: :gpu, device_id: device_id, output_backend: __MODULE__]
  end

  defp compile_opts_for_target(:cpu, _device_id) do
    [target: :cpu, output_backend: __MODULE__]
  end

  defp empty_tensor(out, {:cpu, _}), do: from_binary(out, <<>>, device: :cpu)

  defp empty_tensor(out, {:gpu, device_id}),
    do: from_binary(out, <<>>, device: :gpu, device_id: device_id)

  defp flatten_tensor_view(%T{} = t, size) do
    %{t | shape: {size}, names: [nil], vectorized_axes: []}
  end

  defp jit_op({:gpu, device_id}, fun, args) do
    Nx.Defn.jit_apply(fun, args,
      compiler: DarkFlameMaster,
      target: :gpu,
      device_id: device_id,
      output_backend: __MODULE__
    )
  end

  defp jit_op({:cpu, _}, fun, args) do
    Nx.Defn.jit_apply(fun, args,
      compiler: DarkFlameMaster,
      target: :cpu,
      output_backend: __MODULE__
    )
  end

  defp target_from_opts(opts) when is_list(opts) do
    device = Keyword.get(opts, :device, :gpu)

    case device do
      :cpu ->
        {:cpu, nil}

      :gpu ->
        device_id = Keyword.get(opts, :device_id, 0)

        unless is_integer(device_id) and device_id >= 0 do
          raise ArgumentError,
                "invalid :device_id option for DarkFlameMaster.Backend: #{inspect(device_id)}, expected a non-negative integer"
        end

        {:gpu, device_id}

      other ->
        raise ArgumentError,
              "invalid :device option for DarkFlameMaster.Backend: #{inspect(other)}, expected :cpu or :gpu"
    end
  end

  defp target_from_opts(_), do: {:gpu, 0}

  defp infer_target(tensors) do
    gpu_ids =
      tensors
      |> Enum.flat_map(fn
        %T{data: %__MODULE__{device: :gpu, device_id: did}} -> [did]
        _ -> []
      end)
      |> Enum.uniq()

    case gpu_ids do
      [did] ->
        {:gpu, did}

      [d1, d2 | _] ->
        raise ArgumentError,
              "cannot combine DarkFlameMaster.Backend GPU tensors on different devices: device #{d1} and device #{d2}"

      [] ->
        if Enum.any?(tensors, &match?(%T{data: %__MODULE__{device: :cpu}}, &1)) do
          {:cpu, nil}
        else
          {:gpu, 0}
        end
    end
  end

  defp full_binary(%T{data: %__MODULE__{ref: bin, device: :cpu}}) when is_binary(bin), do: bin

  defp full_binary(%T{data: %__MODULE__{ref: ref, device: :gpu, device_id: device_id}}) do
    case GPU.to_binary(ref, device_id: device_id) do
      {:ok, bin} ->
        bin

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "cannot read from a deallocated DarkFlameMaster.Backend tensor"

      {:error, :device_mismatch} ->
        raise ArgumentError,
              "GPU buffer does not belong to DarkFlameMaster.Backend device #{device_id}"

      {:error, reason} ->
        raise RuntimeError, "GPU download failed: #{inspect(reason)}"
    end
  end

  defp min_elements(%T{shape: shape}, :infinity), do: Types.shape_size(shape)
  defp min_elements(%T{shape: shape}, limit), do: min(Types.shape_size(shape), limit)

  if Application.compile_env(:dark_flame_master, :add_backend_on_inspect, true) do
    defp maybe_add_signature(result, %T{data: %__MODULE__{device: :cpu}}) do
      Inspect.Algebra.concat(["DarkFlameMaster.Backend<cpu>", Inspect.Algebra.line(), result])
    end

    defp maybe_add_signature(result, %T{data: %__MODULE__{device: :gpu, device_id: did}}) do
      Inspect.Algebra.concat([
        "DarkFlameMaster.Backend<gpu:#{did}>",
        Inspect.Algebra.line(),
        result
      ])
    end
  else
    defp maybe_add_signature(result, _tensor), do: result
  end
end
