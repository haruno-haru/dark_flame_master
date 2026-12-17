defmodule DarkFlameMaster.Quantization do
  @moduledoc """
  Group-wise `W4A16` (4-bit) and `W8A16` (8-bit) weight quantization and fused
  dequantize-matmul operations for CPU SIMD and GPU accelerators (Apple Silicon Metal,
  NVIDIA CUDA, AMD ROCm).

  ## Modes and Packing

  Weights are quantized along the last (`in_features`) axis in groups of `32`, `64` (default),
  or `128`, packed LSB-first into `:u32` words (8x 4-bit nibbles or 4x 8-bit bytes per word):

    * `:affine` (default) - `w = q * scale + bias` with unsigned `q` in `0..15` (4-bit) or
      `0..255` (8-bit). Bit-compatible with MLX / EMLX affine quantization checkpoints.
    * `:symmetric` - `w = (q - half) * scale` with `half = 8` (4-bit) or `128` (8-bit) and
      no `biases` tensor.

  ## Usage

      # Quantize a dense weight matrix (outside or inside Nx.defn)
      qw = DarkFlameMaster.Quantization.quantize(w, bits: 4, group_size: 64)

      # Fused on-the-fly dequantize matmul inside Nx.defn
      defn linear(x, qw) do
        DarkFlameMaster.Quantization.matmul(x, qw)
      end

  Calling `dequantize/1` immediately followed by `Nx.dot(x, [-1], w, [-1])` inside `Nx.defn`
  is also automatically fused into the same zero-materialization quantized matmul kernel.
  """

  import Nx.Defn, only: [deftransform: 2]

  alias DarkFlameMaster.{Backend, Dynamic, QuantizedWeight, Toolchain}

  @valid_bits [4, 8]
  @valid_group_sizes [32, 64, 128]
  @valid_modes [:affine, :symmetric]
  @valid_float_types [{:f, 16}, {:bf, 16}, {:f, 32}]

  defmodule Quantize do
    @moduledoc false
    @enforce_keys [:bits, :group_size, :mode, :out_type]
    defstruct [:bits, :group_size, :mode, :out_type]
  end

  defmodule Dequantize do
    @moduledoc false
    @enforce_keys [:bits, :group_size, :mode, :out_type, :out_shape]
    defstruct [:bits, :group_size, :mode, :out_type, :out_shape]
  end

  defmodule MatMul do
    @moduledoc false
    @enforce_keys [:bits, :group_size, :mode, :n, :k, :x_type, :scale_type, :out_type]
    defstruct [:bits, :group_size, :mode, :n, :k, :x_type, :scale_type, :out_type]
  end

  @doc """
  Constructs a `DarkFlameMaster.QuantizedWeight` from pre-packed `:u32` weights, `scales`,
  and optional `biases` (such as weights loaded from MLX / safetensors checkpoints).

  ## Options

    * `:bits` - `4` (default) or `8`
    * `:group_size` - `32`, `64` (default), or `128`
    * `:mode` - `:affine` (default when `biases` is present) or `:symmetric` (default when `biases` is `nil`)
  """
  @spec new(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t() | nil, keyword()) :: QuantizedWeight.t()
  def new(%Nx.Tensor{} = packed, %Nx.Tensor{} = scales, biases \\ nil, opts \\ [])
      when is_list(opts) do
    default_mode = if is_nil(biases), do: :symmetric, else: :affine
    opts = Keyword.validate!(opts, bits: 4, group_size: 64, mode: default_mode)
    bits = Keyword.fetch!(opts, :bits)
    group_size = Keyword.fetch!(opts, :group_size)
    mode = Keyword.fetch!(opts, :mode)

    validate_config!(bits, group_size, mode)

    if packed.type != {:u, 32} do
      raise ArgumentError,
            "Quantization.new/4 requires packed tensor of type {:u, 32}, got #{inspect(packed.type)}"
    end

    if scales.type not in @valid_float_types do
      raise ArgumentError,
            "Quantization.new/4 requires scales of type :f16, :bf16, or :f32, got #{inspect(scales.type)}"
    end

    packed_rank = tuple_size(packed.shape)

    if packed_rank < 2 do
      raise ArgumentError,
            "Quantization.new/4 requires packed tensor of rank >= 2, got shape #{inspect(packed.shape)}"
    end

    pack_factor = div(32, bits)
    packed_dims = Tuple.to_list(packed.shape)
    leading = Enum.drop(packed_dims, -1)
    k_words = List.last(packed_dims)
    k = k_words * pack_factor

    if rem(k, group_size) != 0 do
      raise ArgumentError,
            "Quantization.new/4 reconstructed in_features (#{k}) is not divisible by group_size (#{group_size})"
    end

    expected_group_shape = List.to_tuple(leading ++ [div(k, group_size)])

    if scales.shape != expected_group_shape do
      raise ArgumentError,
            "Quantization.new/4 expected scales shape #{inspect(expected_group_shape)}, got #{inspect(scales.shape)}"
    end

    case {mode, biases} do
      {:affine, %Nx.Tensor{} = b} ->
        if b.shape != expected_group_shape or b.type != scales.type do
          raise ArgumentError,
                "Quantization.new/4 biases must match scales shape #{inspect(expected_group_shape)} and type #{inspect(scales.type)}, got #{inspect(b.shape)} #{inspect(b.type)}"
        end

      {:affine, nil} ->
        raise ArgumentError, "Quantization.new/4 :affine mode requires a biases tensor"

      {:symmetric, nil} ->
        :ok

      {:symmetric, _} ->
        raise ArgumentError, "Quantization.new/4 :symmetric mode must not provide biases"
    end

    %QuantizedWeight{
      packed: packed,
      scales: scales,
      biases: biases,
      shape: List.to_tuple(leading ++ [k]),
      bits: bits,
      group_size: group_size,
      mode: mode,
      type: scales.type
    }
  end

  @doc """
  Quantizes a floating-point tensor (`:f16`, `:bf16`, or `:f32`, rank >= 2) along its last
  dimension into a `DarkFlameMaster.QuantizedWeight`.

  Works both eagerly outside `Nx.defn` and symbolically inside `Nx.defn`.

  ## Options

    * `:bits` - `4` (default) or `8`
    * `:group_size` - `32`, `64` (default), or `128`
    * `:mode` - `:affine` (default) or `:symmetric`
  """
  deftransform quantize(weight, opts \\ []) do
    do_quantize(weight, opts)
  end

  @doc false
  def do_quantize(%Nx.Tensor{} = weight, opts) when is_list(opts) do
    opts = Keyword.validate!(opts, bits: 4, group_size: 64, mode: :affine)
    bits = Keyword.fetch!(opts, :bits)
    group_size = Keyword.fetch!(opts, :group_size)
    mode = Keyword.fetch!(opts, :mode)
    validate_config!(bits, group_size, mode)
    validate_weight_tensor!(weight, group_size)

    if match?(%Nx.Defn.Expr{}, weight.data) do
      quantize_traced(weight, bits, group_size, mode)
    else
      quantize_eager(weight, bits, group_size, mode)
    end
  end

  @doc """
  Dequantizes a `DarkFlameMaster.QuantizedWeight` back into a dense floating-point tensor.

  Works both eagerly outside `Nx.defn` and symbolically inside `Nx.defn`.
  """
  deftransform dequantize(qw) do
    do_dequantize(qw)
  end

  @doc false
  def do_dequantize(%QuantizedWeight{} = qw) do
    validate_quantized_weight!(qw)

    if match?(%Nx.Defn.Expr{}, qw.packed.data) or match?(%Nx.Defn.Expr{}, qw.scales.data) or
         (not is_nil(qw.biases) and match?(%Nx.Defn.Expr{}, qw.biases.data)) do
      dequantize_traced(qw)
    else
      dequantize_eager(qw)
    end
  end

  @doc """
  Computes `x @ transpose(dequantize(qw))` using fused on-the-fly dequantization.

  `x` may have any rank >= 1 (`{..., K}`) with type `:f16`, `:bf16`, or `:f32`, and `qw` must
  be a rank-2 `DarkFlameMaster.QuantizedWeight` of logical shape `{N, K}`. Returns a tensor of
  shape `{..., N}` and merged float dtype (`Nx.Type.merge(Nx.type(x), qw.type)`).

  Works both eagerly outside `Nx.defn` and symbolically inside `Nx.defn` (including with
  symbolic dynamic leading dimensions via `DarkFlameMaster.dyn/3`).
  """
  deftransform matmul(x, qw) do
    do_matmul(x, qw)
  end

  @doc false
  def do_matmul(%Nx.Tensor{} = x, %QuantizedWeight{} = qw) do
    validate_quantized_weight!(qw)

    if x.type not in @valid_float_types do
      raise ArgumentError,
            "Quantization.matmul/2 requires activation of type :f16, :bf16, or :f32, got #{inspect(x.type)}"
    end

    if tuple_size(x.shape) < 1 do
      raise ArgumentError,
            "Quantization.matmul/2 requires activation of rank >= 1, got shape #{inspect(x.shape)}"
    end

    if tuple_size(qw.shape) != 2 do
      raise ArgumentError,
            "Quantization.matmul/2 requires a rank-2 QuantizedWeight {N, K}, got shape #{inspect(qw.shape)}"
    end

    {n, k} = qw.shape
    x_k = elem(x.shape, tuple_size(x.shape) - 1)

    if x_k != k do
      raise ArgumentError,
            "Quantization.matmul/2 inner dimension mismatch: activation has K=#{x_k}, weight has K=#{k}"
    end

    traced? =
      match?(%Nx.Defn.Expr{}, x.data) or match?(%Nx.Defn.Expr{}, qw.packed.data) or
        match?(%Nx.Defn.Expr{}, qw.scales.data) or
        (not is_nil(qw.biases) and match?(%Nx.Defn.Expr{}, qw.biases.data))

    if traced? do
      matmul_traced(x, qw, n, k)
    else
      matmul_eager(x, qw, n, k)
    end
  end

  ## Traced Nx.block Builders

  defp quantize_traced(weight, bits, group_size, mode) do
    shape = weight.shape
    dims = Tuple.to_list(shape)
    leading = Enum.drop(dims, -1)
    k = List.last(dims)
    pack_factor = div(32, bits)
    packed_shape = List.to_tuple(leading ++ [div(k, pack_factor)])
    group_shape = List.to_tuple(leading ++ [div(k, group_size)])
    out_type = weight.type

    spec = %Quantize{bits: bits, group_size: group_size, mode: mode, out_type: out_type}
    packed_tmpl = Nx.template(packed_shape, {:u, 32})
    scales_tmpl = Nx.template(group_shape, out_type)

    case mode do
      :affine ->
        biases_tmpl = Nx.template(group_shape, out_type)

        {packed, scales, biases} =
          Nx.block(spec, [weight], {packed_tmpl, scales_tmpl, biases_tmpl}, fn s, w ->
            quantize_fallback_tuple(w, s.bits, s.group_size, s.mode, s.out_type)
          end)

        %QuantizedWeight{
          packed: packed,
          scales: scales,
          biases: biases,
          shape: shape,
          bits: bits,
          group_size: group_size,
          mode: :affine,
          type: out_type
        }

      :symmetric ->
        {packed, scales} =
          Nx.block(spec, [weight], {packed_tmpl, scales_tmpl}, fn s, w ->
            quantize_fallback_tuple(w, s.bits, s.group_size, s.mode, s.out_type)
          end)

        %QuantizedWeight{
          packed: packed,
          scales: scales,
          biases: nil,
          shape: shape,
          bits: bits,
          group_size: group_size,
          mode: :symmetric,
          type: out_type
        }
    end
  end

  defp dequantize_traced(%QuantizedWeight{} = qw) do
    spec = %Dequantize{
      bits: qw.bits,
      group_size: qw.group_size,
      mode: qw.mode,
      out_type: qw.type,
      out_shape: qw.shape
    }

    out_tmpl = Nx.template(qw.shape, qw.type)

    case qw.mode do
      :affine ->
        Nx.block(spec, [qw.packed, qw.scales, qw.biases], out_tmpl, fn s, p, sc, bi ->
          dequantize_fallback(p, sc, bi, s.bits, s.group_size, s.mode, s.out_type, s.out_shape)
        end)

      :symmetric ->
        Nx.block(spec, [qw.packed, qw.scales], out_tmpl, fn s, p, sc ->
          dequantize_fallback(p, sc, nil, s.bits, s.group_size, s.mode, s.out_type, s.out_shape)
        end)
    end
  end

  defp matmul_traced(x, %QuantizedWeight{} = qw, n, k) do
    x_dims = Tuple.to_list(x.shape)
    out_shape = List.to_tuple(Enum.drop(x_dims, -1) ++ [n])
    out_type = Nx.Type.merge(x.type, qw.type)
    out_tmpl = Nx.template(out_shape, out_type)

    spec = %MatMul{
      bits: qw.bits,
      group_size: qw.group_size,
      mode: qw.mode,
      n: n,
      k: k,
      x_type: x.type,
      scale_type: qw.type,
      out_type: out_type
    }

    case qw.mode do
      :affine ->
        Nx.block(spec, [x, qw.packed, qw.scales, qw.biases], out_tmpl, fn s, xv, p, sc, bi ->
          matmul_fallback(xv, p, sc, bi, s)
        end)

      :symmetric ->
        Nx.block(spec, [x, qw.packed, qw.scales], out_tmpl, fn s, xv, p, sc ->
          matmul_fallback(xv, p, sc, nil, s)
        end)
    end
  end

  ## Eager Execution Helpers

  defp quantize_eager(weight, bits, group_size, mode) do
    q_opts = [bits: bits, group_size: group_size, mode: mode]

    case weight.data do
      %Backend{device: dev, device_id: dev_id} ->
        Dynamic.jit_apply(&__MODULE__.__eager_quantize__/2, [weight, q_opts],
          device: dev,
          device_id: dev_id || 0
        )

      %Nx.BinaryBackend{} ->
        if Nx.size(weight) >= 65_536 and match?({:ok, _}, Toolchain.find_mojo()) do
          Dynamic.jit_apply(&__MODULE__.__eager_quantize__/2, [weight, q_opts],
            device: :cpu,
            output_backend: Nx.BinaryBackend
          )
        else
          quantize_fallback_struct(weight, bits, group_size, mode)
        end

      _other ->
        quantize_fallback_struct(weight, bits, group_size, mode)
    end
  end

  defp dequantize_eager(%QuantizedWeight{} = qw) do
    case qw.packed.data do
      %Backend{device: dev, device_id: dev_id} ->
        Dynamic.jit_apply(&__MODULE__.__eager_dequantize__/1, [qw],
          device: dev,
          device_id: dev_id || 0
        )

      %Nx.BinaryBackend{} ->
        total = Tuple.product(qw.shape)

        if total >= 65_536 and match?({:ok, _}, Toolchain.find_mojo()) do
          Dynamic.jit_apply(&__MODULE__.__eager_dequantize__/1, [qw],
            device: :cpu,
            output_backend: Nx.BinaryBackend
          )
        else
          dequantize_fallback(
            qw.packed,
            qw.scales,
            qw.biases,
            qw.bits,
            qw.group_size,
            qw.mode,
            qw.type,
            qw.shape
          )
        end

      _other ->
        dequantize_fallback(
          qw.packed,
          qw.scales,
          qw.biases,
          qw.bits,
          qw.group_size,
          qw.mode,
          qw.type,
          qw.shape
        )
    end
  end

  defp matmul_eager(x, %QuantizedWeight{} = qw, n, k) do
    operands = [x, qw.packed, qw.scales] ++ if(is_nil(qw.biases), do: [], else: [qw.biases])

    gpu_ids =
      operands
      |> Enum.flat_map(fn
        %Nx.Tensor{data: %Backend{device: :gpu, device_id: did}} -> [did || 0]
        _ -> []
      end)
      |> Enum.uniq()

    dfm_target =
      case gpu_ids do
        [did] ->
          {:dfm, :gpu, did}

        [d1, d2 | _] ->
          raise ArgumentError,
                "cannot combine DarkFlameMaster.Backend GPU tensors on different devices: device #{d1} and device #{d2}"

        [] ->
          if Enum.any?(operands, &match?(%Nx.Tensor{data: %Backend{device: :cpu}}, &1)) do
            {:dfm, :cpu, 0}
          else
            :fallback
          end
      end

    case dfm_target do
      {:dfm, dev, did} ->
        Dynamic.jit_apply(&__MODULE__.__eager_matmul__/2, [x, qw], device: dev, device_id: did)

      :fallback ->
        spec = %MatMul{
          bits: qw.bits,
          group_size: qw.group_size,
          mode: qw.mode,
          n: n,
          k: k,
          x_type: x.type,
          scale_type: qw.type,
          out_type: Nx.Type.merge(x.type, qw.type)
        }

        matmul_fallback(x, qw.packed, qw.scales, qw.biases, spec)
    end
  end

  @doc false
  def __eager_quantize__(w, opts) do
    quantize_traced(
      w,
      Keyword.fetch!(opts, :bits),
      Keyword.fetch!(opts, :group_size),
      Keyword.fetch!(opts, :mode)
    )
  end

  @doc false
  def __eager_dequantize__(qw), do: dequantize_traced(qw)

  @doc false
  def __eager_matmul__(x, qw) do
    {n, k} = qw.shape
    matmul_traced(x, qw, n, k)
  end

  ## Portable Pure-Nx Fallbacks (Exact Mathematical Reference)

  defp quantize_fallback_struct(weight, bits, group_size, mode) do
    case quantize_fallback_tuple(weight, bits, group_size, mode, weight.type) do
      {packed, scales, biases} ->
        %QuantizedWeight{
          packed: packed,
          scales: scales,
          biases: biases,
          shape: weight.shape,
          bits: bits,
          group_size: group_size,
          mode: :affine,
          type: weight.type
        }

      {packed, scales} ->
        %QuantizedWeight{
          packed: packed,
          scales: scales,
          biases: nil,
          shape: weight.shape,
          bits: bits,
          group_size: group_size,
          mode: :symmetric,
          type: weight.type
        }
    end
  end

  defp quantize_fallback_tuple(weight, bits, group_size, mode, out_type) do
    dims = Tuple.to_list(weight.shape)
    leading = Enum.drop(dims, -1)
    k = List.last(dims)
    num_groups = div(k, group_size)
    pack_factor = div(32, bits)
    q_max = Bitwise.bsl(1, bits) - 1

    wg =
      weight
      |> Nx.as_type(:f32)
      |> Nx.reshape(List.to_tuple(leading ++ [num_groups, group_size]))

    {q_u32, scales_t, biases_t} =
      case mode do
        :affine ->
          w_min = Nx.reduce_min(wg, axes: [-1], keep_axes: true)
          w_max = Nx.reduce_max(wg, axes: [-1], keep_axes: true)
          raw_scale = Nx.divide(Nx.subtract(w_max, w_min), q_max * 1.0)
          scale_safe = Nx.select(Nx.equal(raw_scale, 0.0), 1.0, raw_scale)
          scales_t = Nx.as_type(scale_safe, out_type)
          biases_t = Nx.as_type(w_min, out_type)
          scales_eff_raw = Nx.as_type(scales_t, :f32)
          scales_eff = Nx.select(Nx.equal(scales_eff_raw, 0.0), 1.0, scales_eff_raw)
          biases_eff = Nx.as_type(biases_t, :f32)

          q =
            wg
            |> Nx.subtract(biases_eff)
            |> Nx.divide(scales_eff)
            |> Nx.round()
            |> Nx.clip(0.0, q_max * 1.0)
            |> Nx.as_type({:u, 32})

          {q, Nx.squeeze(scales_t, axes: [-1]), Nx.squeeze(biases_t, axes: [-1])}

        :symmetric ->
          half = Bitwise.bsl(1, bits - 1)
          q_pos_max = half - 1
          max_abs = Nx.reduce_max(Nx.abs(wg), axes: [-1], keep_axes: true)
          raw_scale = Nx.divide(max_abs, q_pos_max * 1.0)
          scale_safe = Nx.select(Nx.equal(raw_scale, 0.0), 1.0, raw_scale)
          scales_t = Nx.as_type(scale_safe, out_type)
          scales_eff_raw = Nx.as_type(scales_t, :f32)
          scales_eff = Nx.select(Nx.equal(scales_eff_raw, 0.0), 1.0, scales_eff_raw)

          q =
            wg
            |> Nx.divide(scales_eff)
            |> Nx.round()
            |> Nx.add(half * 1.0)
            |> Nx.clip(0.0, q_max * 1.0)
            |> Nx.as_type({:u, 32})

          {q, Nx.squeeze(scales_t, axes: [-1]), nil}
      end

    shifts = Nx.multiply(Nx.iota({pack_factor}, type: {:u, 32}), bits)
    q_words = Nx.reshape(q_u32, List.to_tuple(leading ++ [div(k, pack_factor), pack_factor]))
    packed = q_words |> Nx.left_shift(shifts) |> Nx.sum(axes: [-1])

    case mode do
      :affine -> {packed, scales_t, biases_t}
      :symmetric -> {packed, scales_t}
    end
  end

  defp dequantize_fallback(packed, scales, biases, bits, group_size, mode, out_type, out_shape) do
    dims = Tuple.to_list(out_shape)
    leading = Enum.drop(dims, -1)
    k = List.last(dims)
    num_groups = div(k, group_size)
    pack_factor = div(32, bits)
    mask = Bitwise.bsl(1, bits) - 1

    shifts = Nx.multiply(Nx.iota({pack_factor}, type: {:u, 32}), bits)

    unpacked =
      packed
      |> Nx.new_axis(-1)
      |> Nx.right_shift(shifts)
      |> Nx.bitwise_and(mask)
      |> Nx.reshape(List.to_tuple(leading ++ [num_groups, group_size]))
      |> Nx.as_type(:f32)

    sc = scales |> Nx.as_type(:f32) |> Nx.new_axis(-1)

    deq_f32 =
      case mode do
        :affine ->
          bi = biases |> Nx.as_type(:f32) |> Nx.new_axis(-1)
          Nx.add(Nx.multiply(unpacked, sc), bi)

        :symmetric ->
          half = Bitwise.bsl(1, bits - 1) * 1.0
          Nx.multiply(Nx.subtract(unpacked, half), sc)
      end

    deq_f32 |> Nx.reshape(out_shape) |> Nx.as_type(out_type)
  end

  defp matmul_fallback(x, packed, scales, biases, %MatMul{} = spec) do
    w_deq =
      dequantize_fallback(
        packed,
        scales,
        biases,
        spec.bits,
        spec.group_size,
        spec.mode,
        :f32,
        {spec.n, spec.k}
      )

    x_rank = tuple_size(x.shape)

    Nx.dot(Nx.as_type(x, :f32), [x_rank - 1], w_deq, [1])
    |> Nx.as_type(spec.out_type)
  end

  ## Validation Helpers

  defp validate_config!(bits, group_size, mode) do
    unless bits in @valid_bits do
      raise ArgumentError, "Quantization :bits must be 4 or 8, got #{inspect(bits)}"
    end

    unless group_size in @valid_group_sizes do
      raise ArgumentError,
            "Quantization :group_size must be 32, 64, or 128, got #{inspect(group_size)}"
    end

    unless mode in @valid_modes do
      raise ArgumentError,
            "Quantization :mode must be :affine or :symmetric, got #{inspect(mode)}"
    end
  end

  defp validate_weight_tensor!(%Nx.Tensor{} = weight, group_size) do
    if weight.type not in @valid_float_types do
      raise ArgumentError,
            "Quantization.quantize/2 requires tensor of type :f16, :bf16, or :f32, got #{inspect(weight.type)}"
    end

    rank = tuple_size(weight.shape)

    if rank < 2 do
      raise ArgumentError,
            "Quantization.quantize/2 requires tensor of rank >= 2, got shape #{inspect(weight.shape)}"
    end

    k = elem(weight.shape, rank - 1)

    if rem(k, group_size) != 0 do
      raise ArgumentError,
            "Quantization.quantize/2 requires last axis (#{k}) to be divisible by group_size (#{group_size})"
    end
  end

  defp validate_quantized_weight!(%QuantizedWeight{} = qw) do
    validate_config!(qw.bits, qw.group_size, qw.mode)

    unless is_struct(qw.packed, Nx.Tensor) and qw.packed.type == {:u, 32} do
      raise ArgumentError, "QuantizedWeight :packed must be a {:u, 32} tensor"
    end

    unless is_struct(qw.scales, Nx.Tensor) and qw.scales.type in @valid_float_types do
      raise ArgumentError, "QuantizedWeight :scales must be an :f16, :bf16, or :f32 tensor"
    end

    unless is_tuple(qw.shape) and tuple_size(qw.shape) >= 2 do
      raise ArgumentError,
            "QuantizedWeight :shape must be a tuple of rank >= 2, got #{inspect(qw.shape)}"
    end

    dims = Tuple.to_list(qw.shape)
    leading = Enum.drop(dims, -1)
    k = List.last(dims)
    pack_factor = div(32, qw.bits)

    if rem(k, qw.group_size) != 0 do
      raise ArgumentError,
            "QuantizedWeight last axis (#{k}) must be divisible by group_size (#{qw.group_size})"
    end

    expected_packed_shape = List.to_tuple(leading ++ [div(k, pack_factor)])
    expected_group_shape = List.to_tuple(leading ++ [div(k, qw.group_size)])

    if qw.packed.shape != expected_packed_shape do
      raise ArgumentError,
            "QuantizedWeight :packed shape #{inspect(qw.packed.shape)} does not match expected #{inspect(expected_packed_shape)}"
    end

    if qw.scales.shape != expected_group_shape do
      raise ArgumentError,
            "QuantizedWeight :scales shape #{inspect(qw.scales.shape)} does not match expected #{inspect(expected_group_shape)}"
    end

    if qw.type != qw.scales.type do
      raise ArgumentError,
            "QuantizedWeight :type #{inspect(qw.type)} does not match :scales type #{inspect(qw.scales.type)}"
    end

    case {qw.mode, qw.biases} do
      {:affine, %Nx.Tensor{} = b} ->
        if b.shape != expected_group_shape or b.type != qw.scales.type do
          raise ArgumentError,
                "affine QuantizedWeight :biases must match :scales shape #{inspect(expected_group_shape)} and type #{inspect(qw.scales.type)}"
        end

      {:affine, _} ->
        raise ArgumentError, "affine QuantizedWeight is missing biases tensor"

      {:symmetric, nil} ->
        :ok

      {:symmetric, _} ->
        raise ArgumentError, "symmetric QuantizedWeight must not carry biases"
    end
  end
end
