defmodule DarkFlameMaster.Quantization do
  @moduledoc """
  Group-wise `W3`, `W4`, `W6`, and `W8` weight quantization and fused dequantize-matmul
  operations for CPU SIMD and GPU accelerators (Apple Silicon Metal, NVIDIA CUDA, AMD ROCm).

  ## Modes and Packing

  Weights are quantized along the last (`in_features`) axis in groups of `32`, `64` (default),
  or `128`, packed LSB-first into `:u32` words (matching MLX bit-packing: 3-bit packs 8 weights
  per 3 bytes / 3 words per 32 weights; 4-bit packs 8 nibbles per word; 6-bit packs 4 weights
  per 3 bytes / 6 words per 32 weights; 8-bit packs 4 bytes per word):

    * `:affine` (default) - `w = q * scale + bias` with unsigned `q` in `0..(2^bits - 1)`.
      Bit-compatible with MLX / EMLX affine quantization checkpoints.
    * `:symmetric` - `w = (q - half) * scale` with `half = 2^(bits - 1)` (`4` for 3-bit,
      `8` for 4-bit, `32` for 6-bit, `128` for 8-bit) and no `biases` tensor.
    * `:mxfp4` - OCP MX v1.0 `fp4_e2m1` nibbles with 8-bit `UE8M0` shared power-of-two
      exponents (`bits: 4`, `group_size: 32`, `:u8` `scales`, no `biases`).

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

  require DarkFlameMaster.Metal4Plan.ABI, as: ABI

  alias DarkFlameMaster.{
    Backend,
    CustomKernel.Builtin,
    Dynamic,
    GPU,
    QuantizedWeight,
    Toolchain
  }

  alias DarkFlameMaster.Quantization.Q2Shortlist

  @valid_bits [3, 4, 6, 8]
  @valid_group_sizes [32, 64, 128]
  @valid_modes [:affine, :symmetric, :mxfp4]
  @valid_rotations [:none, :hadamard32]
  @valid_float_types [{:f, 16}, {:bf, 16}, {:f, 32}]

  @hadamard32_f32_bin (
                        inv_sqrt32 = 1.0 / :math.sqrt(32.0)

                        for i <- 0..31, j <- 0..31, into: <<>> do
                          bits = Bitwise.band(i, j)

                          parity =
                            Bitwise.band(bits, 1) +
                              Bitwise.band(Bitwise.bsr(bits, 1), 1) +
                              Bitwise.band(Bitwise.bsr(bits, 2), 1) +
                              Bitwise.band(Bitwise.bsr(bits, 3), 1) +
                              Bitwise.band(Bitwise.bsr(bits, 4), 1)

                          v = if rem(parity, 2) == 0, do: inv_sqrt32, else: -inv_sqrt32
                          <<v::float-little-32>>
                        end
                      )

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

  defmodule GatherMatMul do
    @moduledoc false
    @enforce_keys [
      :bits,
      :group_size,
      :mode,
      :e,
      :n,
      :k,
      :x_mode,
      :t_dim,
      :m_lhs,
      :sorted_indices,
      :x_type,
      :scale_type,
      :rhs_idx_type,
      :lhs_idx_type,
      :out_type
    ]
    defstruct [
      :bits,
      :group_size,
      :mode,
      :e,
      :n,
      :k,
      :x_mode,
      :t_dim,
      :m_lhs,
      :sorted_indices,
      :x_type,
      :scale_type,
      :rhs_idx_type,
      :lhs_idx_type,
      :out_type
    ]
  end

  @doc """
  Constructs a `DarkFlameMaster.QuantizedWeight` from pre-packed `:u32` weights, `scales`,
  and optional `biases` (such as weights loaded from MLX / safetensors checkpoints).

  ## Options

    * `:bits` - `3`, `4` (default), `6`, or `8`
    * `:group_size` - `32`, `64` (default; `32` for `:mxfp4`), or `128`
    * `:mode` - `:affine` (default when `biases` is present), `:mxfp4` (default when
      `scales` is `{:u, 8}` and `biases` is `nil`), or `:symmetric` (default when `biases` is `nil`)
    * `:type` - logical floating-point type (`:f16`, `:bf16`, or `:f32`); defaults to
      `{:bf, 16}` for `:mxfp4` and `scales.type` for `:affine` / `:symmetric`
    * `:rotation` - optional block-wise orthogonal transform applied to weights before
      quantization (`:none` default, or `:hadamard32` for `:mxfp4` block-32 `H_32 / sqrt(32)`)
  """
  @spec new(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t() | nil, keyword()) :: QuantizedWeight.t()
  def new(%Nx.Tensor{} = packed, %Nx.Tensor{} = scales, biases \\ nil, opts \\ [])
      when is_list(opts) do
    default_mode =
      cond do
        is_nil(biases) and scales.type == {:u, 8} -> :mxfp4
        is_nil(biases) -> :symmetric
        true -> :affine
      end

    inferred_mode = Keyword.get(opts, :mode, default_mode)
    default_group_size = if inferred_mode == :mxfp4, do: 32, else: 64

    opts =
      Keyword.validate!(opts,
        bits: 4,
        group_size: default_group_size,
        mode: default_mode,
        type: nil,
        rotation: :none
      )

    bits = Keyword.fetch!(opts, :bits)
    group_size = Keyword.fetch!(opts, :group_size)
    mode = Keyword.fetch!(opts, :mode)
    opt_type = Keyword.fetch!(opts, :type)
    rotation = Keyword.fetch!(opts, :rotation)

    validate_config!(bits, group_size, mode)
    validate_rotation!(rotation, mode)

    if packed.type != {:u, 32} do
      raise ArgumentError,
            "Quantization.new/4 requires packed tensor of type {:u, 32}, got #{inspect(packed.type)}"
    end

    qw_type =
      case mode do
        :mxfp4 ->
          if scales.type != {:u, 8} do
            raise ArgumentError,
                  "Quantization.new/4 :mxfp4 mode requires scales of type {:u, 8}, got #{inspect(scales.type)}"
          end

          case opt_type do
            nil ->
              {:bf, 16}

            t ->
              norm = Nx.Type.normalize!(t)

              unless norm in @valid_float_types do
                raise ArgumentError,
                      "Quantization.new/4 :type must be :f16, :bf16, or :f32, got #{inspect(t)}"
              end

              norm
          end

        _ ->
          if scales.type not in @valid_float_types do
            raise ArgumentError,
                  "Quantization.new/4 requires scales of type :f16, :bf16, or :f32, got #{inspect(scales.type)}"
          end

          case opt_type do
            nil ->
              scales.type

            t ->
              norm = Nx.Type.normalize!(t)

              if norm != scales.type do
                raise ArgumentError,
                      "Quantization.new/4 :type #{inspect(norm)} must match scales type #{inspect(scales.type)}"
              end

              norm
          end
      end

    packed_rank = tuple_size(packed.shape)

    if packed_rank < 2 do
      raise ArgumentError,
            "Quantization.new/4 requires packed tensor of rank >= 2, got shape #{inspect(packed.shape)}"
    end

    packed_dims = Tuple.to_list(packed.shape)
    leading = Enum.drop(packed_dims, -1)
    k_words = List.last(packed_dims)
    k = k_from_packed_words!(k_words, bits)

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

      {:mxfp4, nil} ->
        :ok

      {:mxfp4, _} ->
        raise ArgumentError, "Quantization.new/4 :mxfp4 mode must not provide biases"
    end

    %QuantizedWeight{
      packed: packed,
      scales: scales,
      biases: biases,
      shape: List.to_tuple(leading ++ [k]),
      bits: bits,
      group_size: group_size,
      mode: mode,
      type: qw_type,
      rotation: rotation
    }
  end

  @doc """
  Applies the orthogonal block-32 normalized Walsh-Hadamard transform (`H_32 / sqrt(32)`)
  along the last dimension of a floating-point tensor (`:f16`, `:bf16`, or `:f32`,
  rank >= 1, last dimension divisible by `32`).

  Since `H_32` is symmetric and self-inverse (`H_32 * H_32 = I_32`), calling `hadamard32/1`
  twice is the identity transform up to floating-point rounding.

  Works both eagerly outside `Nx.defn` and symbolically inside `Nx.defn` (including with
  dynamic leading dimensions).
  """
  deftransform hadamard32(x) do
    do_hadamard32(x)
  end

  @doc false
  def do_hadamard32(%Nx.Tensor{} = x) do
    if x.type not in @valid_float_types do
      raise ArgumentError,
            "Quantization.hadamard32/1 requires tensor of type :f16, :bf16, or :f32, got #{inspect(x.type)}"
    end

    rank = tuple_size(x.shape)

    if rank < 1 do
      raise ArgumentError,
            "Quantization.hadamard32/1 requires tensor of rank >= 1, got shape #{inspect(x.shape)}"
    end

    k = elem(x.shape, rank - 1)

    if rem(k, 32) != 0 do
      raise ArgumentError,
            "Quantization.hadamard32/1 requires last axis (#{k}) to be divisible by 32"
    end

    if match?(%Nx.Defn.Expr{}, x.data) do
      hadamard32_traced(x)
    else
      hadamard32_eager(x)
    end
  end

  @doc """
  Quantizes a floating-point tensor (`:f16`, `:bf16`, or `:f32`, rank >= 2) along its last
  dimension into a `DarkFlameMaster.QuantizedWeight`.

  Works both eagerly outside `Nx.defn` and symbolically inside `Nx.defn`.

  ## Options

    * `:bits` - `3`, `4` (default), `6`, or `8`
    * `:group_size` - `32`, `64` (default; `32` for `:mxfp4`), or `128`
    * `:mode` - `:affine` (default), `:symmetric`, or `:mxfp4`
    * `:rotation` - `:none` (default) or `:hadamard32` (for `:mxfp4`, applies block-32
      orthogonal `H_32 / sqrt(32)` rotation before quantization to suppress intra-block outliers)
  """
  deftransform quantize(weight, opts \\ []) do
    do_quantize(weight, opts)
  end

  @doc false
  def do_quantize(%Nx.Tensor{} = weight, opts) when is_list(opts) do
    inferred_mode = Keyword.get(opts, :mode, :affine)
    default_group_size = if inferred_mode == :mxfp4, do: 32, else: 64

    opts =
      Keyword.validate!(opts,
        bits: 4,
        group_size: default_group_size,
        mode: :affine,
        rotation: :none
      )

    bits = Keyword.fetch!(opts, :bits)
    group_size = Keyword.fetch!(opts, :group_size)
    mode = Keyword.fetch!(opts, :mode)
    rotation = Keyword.fetch!(opts, :rotation)
    validate_config!(bits, group_size, mode)
    validate_rotation!(rotation, mode)
    validate_weight_tensor!(weight, group_size)

    if match?(%Nx.Defn.Expr{}, weight.data) do
      quantize_traced(weight, bits, group_size, mode, rotation)
    else
      quantize_eager(weight, bits, group_size, mode, rotation)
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

  @doc """
  Computes grouped quantized matrix multiplication over a 3D stacked
  `DarkFlameMaster.QuantizedWeight` of logical shape `{E, N, K}` (e.g. Mixture-of-Experts
  expert weights) selected by `rhs_indices`.

  ## Shapes

  When `:lhs_indices` is `nil` (default):

    * Broadcast `x`: `x` has shape `{..., K}` or `{..., 1, K}` and `rhs_indices` has shape
      `{..., T}` -> output shape `{..., T, N}` (e.g. MoE `gate_proj` / `up_proj`).
    * Per-expert `x`: `x` has shape `{..., T, K}` and `rhs_indices` has shape `{..., T}`
      -> output shape `{..., T, N}` (e.g. MoE `down_proj`).

  When `:lhs_indices` is provided:

    * `x` has shape `{M_lhs, K}` (or rank >= 2 flattened to `{M_lhs, K}`).
    * `lhs_indices` and `rhs_indices` are broadcast together using standard right-aligned
      broadcasting to `idx_shape` -> output shape `{idx_shape..., N}`.

  ## Out-of-Bounds Index Semantics

  Any entry with `rhs_indices < 0` or `rhs_indices >= E` (such as `-1` padding/routing
  sentinels) or `lhs_indices < 0` or `lhs_indices >= M_lhs` safely skips computation and
  writes `0.0` to the corresponding output row.

  ## Options

    * `:lhs_indices` - optional integer tensor selecting rows of `x` (default `nil`).
    * `:sorted_indices` - boolean hint indicating `rhs_indices` is pre-sorted in
      non-decreasing expert order (default `false`). Out-of-bounds and unsorted inputs
      remain bounds-checked and memory-safe even when `true`.
  """
  deftransform gather_matmul(x, qw, rhs_indices, opts \\ []) do
    do_gather_matmul(x, qw, rhs_indices, opts)
  end

  @doc false
  def do_gather_matmul(x, qw, rhs_indices, opts \\ [])

  def do_gather_matmul(
        %Nx.Tensor{} = x,
        %QuantizedWeight{} = qw,
        %Nx.Tensor{} = rhs_indices,
        opts
      )
      when is_list(opts) do
    opts = Keyword.validate!(opts, lhs_indices: nil, sorted_indices: false)
    lhs_indices = Keyword.fetch!(opts, :lhs_indices)
    sorted_indices = Keyword.fetch!(opts, :sorted_indices)

    unless is_boolean(sorted_indices) do
      raise ArgumentError,
            "Quantization.gather_matmul/4 :sorted_indices must be a boolean, got #{inspect(sorted_indices)}"
    end

    unless is_nil(lhs_indices) or match?(%Nx.Tensor{}, lhs_indices) do
      raise ArgumentError,
            "Quantization.gather_matmul/4 :lhs_indices must be nil or an Nx.Tensor, got #{inspect(lhs_indices)}"
    end

    validate_quantized_weight!(qw)

    if x.type not in @valid_float_types do
      raise ArgumentError,
            "Quantization.gather_matmul/4 requires activation of type :f16, :bf16, or :f32, got #{inspect(x.type)}"
    end

    if tuple_size(qw.shape) != 3 do
      raise ArgumentError,
            "Quantization.gather_matmul/4 requires a rank-3 QuantizedWeight {E, N, K}, got shape #{inspect(qw.shape)}"
    end

    unless integer_tensor_type?(rhs_indices.type) do
      raise ArgumentError,
            "Quantization.gather_matmul/4 requires integer rhs_indices, got type #{inspect(rhs_indices.type)}"
    end

    if lhs_indices != nil and not integer_tensor_type?(lhs_indices.type) do
      raise ArgumentError,
            "Quantization.gather_matmul/4 requires integer lhs_indices, got type #{inspect(lhs_indices.type)}"
    end

    min_x_rank = if is_nil(lhs_indices), do: 1, else: 2

    if tuple_size(x.shape) < min_x_rank do
      raise ArgumentError,
            "Quantization.gather_matmul/4 requires activation of rank >= #{min_x_rank}, got shape #{inspect(x.shape)}"
    end

    {e, n, k} = qw.shape
    x_k = elem(x.shape, tuple_size(x.shape) - 1)

    if x_k != k do
      raise ArgumentError,
            "Quantization.gather_matmul/4 inner dimension mismatch: activation has K=#{x_k}, weight has K=#{k}"
    end

    x_dims = Tuple.to_list(x.shape)
    x_lead = Enum.drop(x_dims, -1)
    m_lhs = Enum.reduce(x_lead, 1, &(&1 * &2))

    {x_mode, idx_shape, t_dim} =
      resolve_gather_shapes!(x.shape, x_lead, rhs_indices.shape, lhs_indices)

    traced? =
      match?(%Nx.Defn.Expr{}, x.data) or match?(%Nx.Defn.Expr{}, qw.packed.data) or
        match?(%Nx.Defn.Expr{}, qw.scales.data) or match?(%Nx.Defn.Expr{}, rhs_indices.data) or
        (not is_nil(qw.biases) and match?(%Nx.Defn.Expr{}, qw.biases.data)) or
        (not is_nil(lhs_indices) and match?(%Nx.Defn.Expr{}, lhs_indices.data))

    if traced? do
      gather_matmul_traced(
        x,
        qw,
        rhs_indices,
        lhs_indices,
        e,
        n,
        k,
        x_mode,
        idx_shape,
        t_dim,
        m_lhs,
        sorted_indices
      )
    else
      gather_matmul_eager(
        x,
        qw,
        rhs_indices,
        lhs_indices,
        e,
        n,
        k,
        x_mode,
        idx_shape,
        t_dim,
        m_lhs,
        sorted_indices
      )
    end
  end

  def do_gather_matmul(x, qw, rhs_indices, opts) do
    cond do
      not is_list(opts) ->
        raise ArgumentError,
              "Quantization.gather_matmul/4 expects keyword options, got #{inspect(opts)}"

      not match?(%Nx.Tensor{}, x) ->
        raise ArgumentError,
              "Quantization.gather_matmul/4 expects an Nx.Tensor activation, got #{inspect(x)}"

      not match?(%QuantizedWeight{}, qw) ->
        raise ArgumentError,
              "Quantization.gather_matmul/4 expects a DarkFlameMaster.QuantizedWeight, got #{inspect(qw)}"

      not match?(%Nx.Tensor{}, rhs_indices) ->
        raise ArgumentError,
              "Quantization.gather_matmul/4 expects an Nx.Tensor rhs_indices, got #{inspect(rhs_indices)}"
    end
  end

  ## Traced Nx.block Builders

  defp hadamard32_traced(x) do
    dims = Tuple.to_list(x.shape)

    if Enum.any?(dims, &(&1 == 0)) do
      x
    else
      out_tmpl = Nx.template(x.shape, x.type)
      Builtin.invoke(:hadamard32, [x], out_tmpl, %{}, fallback: &hadamard32_fallback/1)
    end
  end

  defp quantize_traced(weight, bits, group_size, mode, rotation) do
    w_eff = if rotation == :hadamard32, do: hadamard32_traced(weight), else: weight
    shape = w_eff.shape
    dims = Tuple.to_list(shape)
    leading = Enum.drop(dims, -1)
    k = List.last(dims)
    packed_shape = List.to_tuple(leading ++ [packed_words!(k, bits)])
    group_shape = List.to_tuple(leading ++ [div(k, group_size)])
    out_type = w_eff.type

    spec = %Quantize{bits: bits, group_size: group_size, mode: mode, out_type: out_type}
    packed_tmpl = Nx.template(packed_shape, {:u, 32})
    scale_type = if mode == :mxfp4, do: {:u, 8}, else: out_type
    scales_tmpl = Nx.template(group_shape, scale_type)

    case mode do
      :affine ->
        biases_tmpl = Nx.template(group_shape, out_type)

        {packed, scales, biases} =
          Nx.block(spec, [w_eff], {packed_tmpl, scales_tmpl, biases_tmpl}, fn s, w ->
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
          type: out_type,
          rotation: rotation
        }

      mode when mode in [:symmetric, :mxfp4] ->
        {packed, scales} =
          Nx.block(spec, [w_eff], {packed_tmpl, scales_tmpl}, fn s, w ->
            quantize_fallback_tuple(w, s.bits, s.group_size, s.mode, s.out_type)
          end)

        %QuantizedWeight{
          packed: packed,
          scales: scales,
          biases: nil,
          shape: shape,
          bits: bits,
          group_size: group_size,
          mode: mode,
          type: out_type,
          rotation: rotation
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

    deq =
      case qw.mode do
        :affine ->
          Nx.block(spec, [qw.packed, qw.scales, qw.biases], out_tmpl, fn s, p, sc, bi ->
            dequantize_fallback(p, sc, bi, s.bits, s.group_size, s.mode, s.out_type, s.out_shape)
          end)

        mode when mode in [:symmetric, :mxfp4] ->
          Nx.block(spec, [qw.packed, qw.scales], out_tmpl, fn s, p, sc ->
            dequantize_fallback(p, sc, nil, s.bits, s.group_size, s.mode, s.out_type, s.out_shape)
          end)
      end

    if qw.rotation == :hadamard32, do: hadamard32_traced(deq), else: deq
  end

  defp matmul_traced(x, %QuantizedWeight{} = qw, n, k) do
    x_eff = if qw.rotation == :hadamard32, do: hadamard32_traced(x), else: x
    x_dims = Tuple.to_list(x_eff.shape)
    out_shape = List.to_tuple(Enum.drop(x_dims, -1) ++ [n])
    out_type = Nx.Type.merge(x_eff.type, qw.type)
    out_tmpl = Nx.template(out_shape, out_type)

    spec = %MatMul{
      bits: qw.bits,
      group_size: qw.group_size,
      mode: qw.mode,
      n: n,
      k: k,
      x_type: x_eff.type,
      scale_type: qw.scales.type,
      out_type: out_type
    }

    case qw.mode do
      :affine ->
        Nx.block(spec, [x_eff, qw.packed, qw.scales, qw.biases], out_tmpl, fn s, xv, p, sc, bi ->
          matmul_fallback(xv, p, sc, bi, s)
        end)

      mode when mode in [:symmetric, :mxfp4] ->
        Nx.block(spec, [x_eff, qw.packed, qw.scales], out_tmpl, fn s, xv, p, sc ->
          matmul_fallback(xv, p, sc, nil, s)
        end)
    end
  end

  defp gather_matmul_traced(
         x,
         %QuantizedWeight{} = qw,
         rhs_indices,
         lhs_indices,
         e,
         n,
         k,
         x_mode,
         idx_shape,
         t_dim,
         m_lhs,
         sorted_indices
       ) do
    x_eff = if qw.rotation == :hadamard32, do: hadamard32_traced(x), else: x

    rhs_eff =
      if rhs_indices.shape == idx_shape,
        do: rhs_indices,
        else: Nx.broadcast(rhs_indices, idx_shape)

    lhs_eff =
      case lhs_indices do
        nil -> nil
        %Nx.Tensor{shape: ^idx_shape} -> lhs_indices
        %Nx.Tensor{} -> Nx.broadcast(lhs_indices, idx_shape)
      end

    out_shape = List.to_tuple(Tuple.to_list(idx_shape) ++ [n])
    out_type = Nx.Type.merge(x_eff.type, qw.type)
    out_tmpl = Nx.template(out_shape, out_type)

    spec = %GatherMatMul{
      bits: qw.bits,
      group_size: qw.group_size,
      mode: qw.mode,
      e: e,
      n: n,
      k: k,
      x_mode: x_mode,
      t_dim: t_dim,
      m_lhs: m_lhs,
      sorted_indices: sorted_indices,
      x_type: x_eff.type,
      scale_type: qw.scales.type,
      rhs_idx_type: rhs_eff.type,
      lhs_idx_type: if(lhs_eff, do: lhs_eff.type, else: nil),
      out_type: out_type
    }

    case {qw.mode, lhs_eff} do
      {:affine, nil} ->
        Nx.block(
          spec,
          [x_eff, qw.packed, qw.scales, rhs_eff, qw.biases],
          out_tmpl,
          fn s, xv, p, sc, ri, bi ->
            gather_matmul_fallback(xv, p, sc, bi, ri, nil, s)
          end
        )

      {mode, nil} when mode in [:symmetric, :mxfp4] ->
        Nx.block(
          spec,
          [x_eff, qw.packed, qw.scales, rhs_eff],
          out_tmpl,
          fn s, xv, p, sc, ri ->
            gather_matmul_fallback(xv, p, sc, nil, ri, nil, s)
          end
        )

      {:affine, %Nx.Tensor{} = li_t} ->
        Nx.block(
          spec,
          [x_eff, qw.packed, qw.scales, rhs_eff, qw.biases, li_t],
          out_tmpl,
          fn s, xv, p, sc, ri, bi, li ->
            gather_matmul_fallback(xv, p, sc, bi, ri, li, s)
          end
        )

      {mode, %Nx.Tensor{} = li_t} when mode in [:symmetric, :mxfp4] ->
        Nx.block(
          spec,
          [x_eff, qw.packed, qw.scales, rhs_eff, li_t],
          out_tmpl,
          fn s, xv, p, sc, ri, li ->
            gather_matmul_fallback(xv, p, sc, nil, ri, li, s)
          end
        )
    end
  end

  ## Eager Execution Helpers

  defp hadamard32_eager(x) do
    case x.data do
      %Backend{device: dev, device_id: dev_id} ->
        Dynamic.jit_apply(&__MODULE__.__eager_hadamard32__/1, [x],
          device: dev,
          device_id: dev_id || 0
        )

      _other ->
        hadamard32_fallback(x)
    end
  end

  @doc false
  def __eager_hadamard32__(x), do: hadamard32_traced(x)

  defp quantize_eager(weight, bits, group_size, mode, rotation) do
    q_opts = [bits: bits, group_size: group_size, mode: mode, rotation: rotation]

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
          quantize_fallback_struct(weight, bits, group_size, mode, rotation)
        end

      _other ->
        quantize_fallback_struct(weight, bits, group_size, mode, rotation)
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
          deq =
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

          if qw.rotation == :hadamard32, do: hadamard32_fallback(deq), else: deq
        end

      _other ->
        deq =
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

        if qw.rotation == :hadamard32, do: hadamard32_fallback(deq), else: deq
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
        x_eff = if qw.rotation == :hadamard32, do: hadamard32_fallback(x), else: x

        spec = %MatMul{
          bits: qw.bits,
          group_size: qw.group_size,
          mode: qw.mode,
          n: n,
          k: k,
          x_type: x_eff.type,
          scale_type: qw.scales.type,
          out_type: Nx.Type.merge(x_eff.type, qw.type)
        }

        matmul_fallback(x_eff, qw.packed, qw.scales, qw.biases, spec)
    end
  end

  @doc false
  def __eager_quantize__(w, opts) do
    quantize_traced(
      w,
      Keyword.fetch!(opts, :bits),
      Keyword.fetch!(opts, :group_size),
      Keyword.fetch!(opts, :mode),
      Keyword.get(opts, :rotation, :none)
    )
  end

  @doc false
  def __eager_dequantize__(qw), do: dequantize_traced(qw)

  @doc false
  def __eager_matmul__(x, qw) do
    {n, k} = qw.shape
    matmul_traced(x, qw, n, k)
  end

  defp gather_matmul_eager(
         x,
         %QuantizedWeight{} = qw,
         rhs_indices,
         lhs_indices,
         e,
         n,
         k,
         x_mode,
         idx_shape,
         t_dim,
         m_lhs,
         sorted_indices
       ) do
    operands =
      [x, qw.packed, qw.scales, rhs_indices] ++
        if(is_nil(qw.biases), do: [], else: [qw.biases]) ++
        if(is_nil(lhs_indices), do: [], else: [lhs_indices])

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
        if is_nil(lhs_indices) do
          Dynamic.jit_apply(
            &__MODULE__.__eager_gather_matmul__/4,
            [x, qw, rhs_indices, [sorted_indices: sorted_indices]],
            device: dev,
            device_id: did
          )
        else
          Dynamic.jit_apply(
            &__MODULE__.__eager_gather_matmul_lhs__/5,
            [x, qw, rhs_indices, lhs_indices, [sorted_indices: sorted_indices]],
            device: dev,
            device_id: did
          )
        end

      :fallback ->
        x_eff = if qw.rotation == :hadamard32, do: hadamard32_fallback(x), else: x

        rhs_eff =
          if rhs_indices.shape == idx_shape,
            do: rhs_indices,
            else: Nx.broadcast(rhs_indices, idx_shape)

        lhs_eff =
          case lhs_indices do
            nil -> nil
            %Nx.Tensor{shape: ^idx_shape} -> lhs_indices
            %Nx.Tensor{} -> Nx.broadcast(lhs_indices, idx_shape)
          end

        spec = %GatherMatMul{
          bits: qw.bits,
          group_size: qw.group_size,
          mode: qw.mode,
          e: e,
          n: n,
          k: k,
          x_mode: x_mode,
          t_dim: t_dim,
          m_lhs: m_lhs,
          sorted_indices: sorted_indices,
          x_type: x_eff.type,
          scale_type: qw.scales.type,
          rhs_idx_type: rhs_eff.type,
          lhs_idx_type: if(lhs_eff, do: lhs_eff.type, else: nil),
          out_type: Nx.Type.merge(x_eff.type, qw.type)
        }

        gather_matmul_fallback(x_eff, qw.packed, qw.scales, qw.biases, rhs_eff, lhs_eff, spec)
    end
  end

  @doc false
  def __eager_gather_matmul__(x, qw, rhs_indices, opts) do
    do_gather_matmul(x, qw, rhs_indices, opts)
  end

  @doc false
  def __eager_gather_matmul_lhs__(x, qw, rhs_indices, lhs_indices, opts) do
    do_gather_matmul(x, qw, rhs_indices, Keyword.put(opts, :lhs_indices, lhs_indices))
  end

  ## Portable Pure-Nx Fallbacks (Exact Mathematical Reference)

  defp hadamard32_fallback(x) do
    dims = Tuple.to_list(x.shape)
    k = List.last(dims)
    leading = Enum.drop(dims, -1)

    if k == 0 or Enum.any?(leading, &(&1 == 0)) do
      x
    else
      num_groups = div(k, 32)
      h32 = Nx.from_binary(@hadamard32_f32_bin, :f32) |> Nx.reshape({32, 32})

      x
      |> Nx.as_type(:f32)
      |> Nx.reshape(List.to_tuple(leading ++ [num_groups, 32]))
      |> Nx.dot([-1], h32, [1])
      |> Nx.reshape(x.shape)
      |> Nx.as_type(x.type)
    end
  end

  defp quantize_fallback_struct(weight, bits, group_size, mode, rotation) do
    w_eff = if rotation == :hadamard32, do: hadamard32_fallback(weight), else: weight

    case quantize_fallback_tuple(w_eff, bits, group_size, mode, w_eff.type) do
      {packed, scales, biases} ->
        %QuantizedWeight{
          packed: packed,
          scales: scales,
          biases: biases,
          shape: weight.shape,
          bits: bits,
          group_size: group_size,
          mode: :affine,
          type: weight.type,
          rotation: rotation
        }

      {packed, scales} ->
        %QuantizedWeight{
          packed: packed,
          scales: scales,
          biases: nil,
          shape: weight.shape,
          bits: bits,
          group_size: group_size,
          mode: mode,
          type: weight.type,
          rotation: rotation
        }
    end
  end

  defp quantize_fallback_tuple(weight, bits, group_size, mode, out_type) do
    dims = Tuple.to_list(weight.shape)
    leading = Enum.drop(dims, -1)
    k = List.last(dims)
    num_groups = div(k, group_size)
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

        :mxfp4 ->
          # OCP MX v1.0: shared UE8M0 exponent = floor(log2(max_abs)) - emax_elem (emax=2 for E2M1)
          # with branch-free split inverse scaling and tie-to-even FP4 E2M1 rounding.
          is_nan_w = Nx.is_nan(wg)
          has_nan = Nx.any(is_nan_w, axes: [-1], keep_axes: true)
          abs_wg = Nx.abs(wg)
          abs_clean = Nx.select(is_nan_w, 0.0, abs_wg)
          max_abs = Nx.reduce_max(abs_clean, axes: [-1], keep_axes: true)
          max_bits = Nx.bitcast(max_abs, {:u, 32})
          bexp = Nx.bitwise_and(Nx.right_shift(max_bits, 23), 0xFF)

          raw_sc =
            Nx.select(
              Nx.equal(bexp, 255),
              Nx.tensor(254, type: {:u, 32}),
              Nx.select(
                Nx.less_equal(bexp, 2),
                Nx.tensor(0, type: {:u, 32}),
                Nx.subtract(bexp, 2)
              )
            )

          sc_u32 = Nx.select(has_nan, Nx.tensor(255, type: {:u, 32}), raw_sc)
          scales_t = sc_u32 |> Nx.as_type({:u, 8}) |> Nx.squeeze(axes: [-1])

          u_fin = Nx.min(sc_u32, Nx.tensor(254, type: {:u, 32}))
          sum_e = Nx.subtract(Nx.tensor(381, type: {:u, 32}), u_fin)
          ie1 = Nx.right_shift(sum_e, 1)
          ie2 = Nx.subtract(sum_e, ie1)
          inv_s1 = Nx.bitcast(Nx.left_shift(ie1, 23), :f32)
          inv_s2 = Nx.bitcast(Nx.left_shift(ie2, 23), :f32)
          scaled_abs = abs_wg |> Nx.multiply(inv_s1) |> Nx.multiply(inv_s2)

          mag =
            Nx.as_type(Nx.greater(scaled_abs, 0.25), {:u, 32})
            |> Nx.add(Nx.as_type(Nx.greater_equal(scaled_abs, 0.75), {:u, 32}))
            |> Nx.add(Nx.as_type(Nx.greater(scaled_abs, 1.25), {:u, 32}))
            |> Nx.add(Nx.as_type(Nx.greater_equal(scaled_abs, 1.75), {:u, 32}))
            |> Nx.add(Nx.as_type(Nx.greater(scaled_abs, 2.5), {:u, 32}))
            |> Nx.add(Nx.as_type(Nx.greater_equal(scaled_abs, 3.5), {:u, 32}))
            |> Nx.add(Nx.as_type(Nx.greater(scaled_abs, 5.0), {:u, 32}))

          sign = Nx.left_shift(Nx.right_shift(Nx.bitcast(wg, {:u, 32}), 31), 3)
          q = Nx.bitwise_or(sign, mag)
          {q, scales_t, nil}
      end

    packed = pack_quantized_u32(q_u32, leading, k, bits)

    case mode do
      :affine -> {packed, scales_t, biases_t}
      _ -> {packed, scales_t}
    end
  end

  defp dequantize_fallback(packed, scales, biases, bits, group_size, mode, out_type, out_shape) do
    dims = Tuple.to_list(out_shape)
    leading = Enum.drop(dims, -1)
    k = List.last(dims)
    num_groups = div(k, group_size)

    unpacked_u32 = unpack_quantized_u32(packed, leading, k, num_groups, group_size, bits)

    deq_f32 =
      case mode do
        :affine ->
          unpacked = Nx.as_type(unpacked_u32, :f32)
          sc = scales |> Nx.as_type(:f32) |> Nx.new_axis(-1)
          bi = biases |> Nx.as_type(:f32) |> Nx.new_axis(-1)
          Nx.add(Nx.multiply(unpacked, sc), bi)

        :symmetric ->
          unpacked = Nx.as_type(unpacked_u32, :f32)
          sc = scales |> Nx.as_type(:f32) |> Nx.new_axis(-1)
          half = Bitwise.bsl(1, bits - 1) * 1.0
          Nx.multiply(Nx.subtract(unpacked, half), sc)

        :mxfp4 ->
          # Exact safe split-scale decode across all 4,096 (fp4_e2m1, UE8M0) pairs.
          # Build FP4 E2M1 LUT from exact IEEE-754 f32 words so code 8 preserves -0.0.
          fp4_lut =
            <<0x00000000::unsigned-little-32, 0x3F000000::unsigned-little-32,
              0x3F800000::unsigned-little-32, 0x3FC00000::unsigned-little-32,
              0x40000000::unsigned-little-32, 0x40400000::unsigned-little-32,
              0x40800000::unsigned-little-32, 0x40C00000::unsigned-little-32,
              0x80000000::unsigned-little-32, 0xBF000000::unsigned-little-32,
              0xBF800000::unsigned-little-32, 0xBFC00000::unsigned-little-32,
              0xC0000000::unsigned-little-32, 0xC0400000::unsigned-little-32,
              0xC0800000::unsigned-little-32, 0xC0C00000::unsigned-little-32>>
            |> Nx.from_binary(:f32)

          vals = Nx.take(fp4_lut, Nx.as_type(unpacked_u32, :s32))
          u = Nx.as_type(scales, {:u, 32})
          half_u = Nx.right_shift(u, 1)
          e1 = Nx.add(half_u, 64)
          e2 = Nx.add(Nx.subtract(u, half_u), 63)

          s1_bits =
            Nx.select(
              Nx.equal(u, 255),
              Nx.tensor(0x7FC00000, type: {:u, 32}),
              Nx.left_shift(e1, 23)
            )

          s2_bits = Nx.left_shift(e2, 23)
          s1 = s1_bits |> Nx.bitcast(:f32) |> Nx.new_axis(-1)
          s2 = s2_bits |> Nx.bitcast(:f32) |> Nx.new_axis(-1)
          vals |> Nx.multiply(s1) |> Nx.multiply(s2)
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

  defp gather_matmul_fallback(
         x,
         packed,
         scales,
         biases,
         rhs_indices,
         lhs_indices,
         %GatherMatMul{} = spec
       ) do
    idx_dims = Tuple.to_list(rhs_indices.shape)
    pairs = Enum.reduce(idx_dims, 1, &(&1 * &2))
    out_shape = List.to_tuple(idx_dims ++ [spec.n])

    cond do
      pairs == 0 or spec.n == 0 ->
        Nx.broadcast(Nx.tensor(0.0, type: spec.out_type), out_shape)

      spec.e == 0 or spec.k == 0 or spec.m_lhs == 0 ->
        Nx.broadcast(Nx.tensor(0.0, type: spec.out_type), out_shape)

      true ->
        rhs_flat = Nx.reshape(rhs_indices, {pairs})
        rhs_valid = index_in_bounds(rhs_flat, spec.e)
        rhs_safe = Nx.select(rhs_valid, Nx.as_type(rhs_flat, :s64), 0)

        {x_pairs, valid} =
          case spec.x_mode do
            :lhs_indexed ->
              x_flat = x |> Nx.as_type(:f32) |> Nx.reshape({spec.m_lhs, spec.k})
              lhs_flat = Nx.reshape(lhs_indices, {pairs})
              lhs_valid = index_in_bounds(lhs_flat, spec.m_lhs)
              lhs_safe = Nx.select(lhs_valid, Nx.as_type(lhs_flat, :s64), 0)
              {Nx.take(x_flat, lhs_safe, axis: 0), Nx.logical_and(rhs_valid, lhs_valid)}

            :broadcast_t ->
              m_tokens = div(pairs, spec.t_dim)

              xp =
                x
                |> Nx.as_type(:f32)
                |> Nx.reshape({m_tokens, 1, spec.k})
                |> Nx.broadcast({m_tokens, spec.t_dim, spec.k})
                |> Nx.reshape({pairs, spec.k})

              {xp, rhs_valid}

            :per_pair ->
              {x |> Nx.as_type(:f32) |> Nx.reshape({pairs, spec.k}), rhs_valid}
          end

        p_sel = Nx.take(packed, rhs_safe, axis: 0)
        s_sel = Nx.take(scales, rhs_safe, axis: 0)
        b_sel = if is_nil(biases), do: nil, else: Nx.take(biases, rhs_safe, axis: 0)

        w_sel =
          dequantize_fallback(
            p_sel,
            s_sel,
            b_sel,
            spec.bits,
            spec.group_size,
            spec.mode,
            :f32,
            {pairs, spec.n, spec.k}
          )

        raw_out = Nx.dot(x_pairs, [1], [0], w_sel, [2], [0])
        masked = Nx.select(Nx.new_axis(valid, -1), raw_out, 0.0)
        masked |> Nx.reshape(out_shape) |> Nx.as_type(spec.out_type)
    end
  end

  defp index_in_bounds(idx_t, limit) do
    case idx_t.type do
      {:u, 64} ->
        Nx.less(idx_t, Nx.tensor(limit, type: {:u, 64}))

      {:u, _} ->
        Nx.less(Nx.as_type(idx_t, :s64), limit)

      {:s, _} ->
        idx64 = Nx.as_type(idx_t, :s64)
        Nx.logical_and(Nx.greater_equal(idx64, 0), Nx.less(idx64, limit))
    end
  end

  defp integer_tensor_type?({:s, _}), do: true
  defp integer_tensor_type?({:u, _}), do: true
  defp integer_tensor_type?(_), do: false

  @doc """
  Computes the canonical 16-byte-aligned byte layout for packing 1 or 2 rank-2 4-bit
  quantized tables into a single contiguous `:u8` arena buffer.

  ## Options

    * `:type` - `{:bf, 16}` (default) or `{:f, 16}`
    * `:group_size` - `32`, `64` (default), or `128`
    * `:mode` - `:affine` (default) or `:symmetric`
  """
  @spec arena_layout([non_neg_integer()], pos_integer(), keyword()) :: %{
          total_bytes: non_neg_integer(),
          tables: [map()]
        }
  def arena_layout(table_rows, dim, opts \\ [])
      when is_list(table_rows) and is_integer(dim) and is_list(opts) do
    opts = Keyword.validate!(opts, type: {:bf, 16}, group_size: 64, mode: :affine)
    type = opts |> Keyword.fetch!(:type) |> Nx.Type.normalize!()
    group_size = Keyword.fetch!(opts, :group_size)
    mode = Keyword.fetch!(opts, :mode)

    unless length(table_rows) in [1, 2] and
             Enum.all?(table_rows, &(is_integer(&1) and &1 >= 0)) do
      raise ArgumentError,
            "Quantization.arena_layout/3 requires 1 or 2 non-negative row counts, got #{inspect(table_rows)}"
    end

    unless mode in [:affine, :symmetric] do
      raise ArgumentError,
            "Quantization.arena_layout/3 requires :affine or :symmetric mode, got #{inspect(mode)}"
    end

    validate_config!(4, group_size, mode)

    unless type in [{:bf, 16}, {:f, 16}] do
      raise ArgumentError,
            "Quantization.arena_layout/3 requires :bf16 or :f16 type, got #{inspect(type)}"
    end

    if dim <= 0 or rem(dim, group_size) != 0 or rem(dim, 32) != 0 do
      raise ArgumentError,
            "Quantization.arena_layout/3 requires dim > 0 divisible by 32 and group_size (#{group_size}), got #{dim}"
    end

    w_row_bytes = div(dim, 8) * 4
    sb_row_bytes = div(dim, group_size) * 2
    has_bias? = mode == :affine

    {tables_rev, total_bytes} =
      Enum.reduce(table_rows, {[], 0}, fn rows, {acc, off} ->
        w_off = align16(off)
        w_len = rows * w_row_bytes
        s_off = align16(w_off + w_len)
        s_len = rows * sb_row_bytes

        {b_off, b_len, end_off} =
          if has_bias? do
            bo = align16(s_off + s_len)
            {bo, s_len, bo + s_len}
          else
            {s_off, 0, s_off + s_len}
          end

        entry = %{
          rows: rows,
          w_off: w_off,
          w_len: w_len,
          s_off: s_off,
          s_len: s_len,
          b_off: b_off,
          b_len: b_len
        }

        {[entry | acc], end_off}
      end)

    %{total_bytes: total_bytes, tables: Enum.reverse(tables_rev)}
  end

  @doc """
  Packs 1 or 2 compatible rank-2 4-bit `DarkFlameMaster.QuantizedWeight` tables into a
  single contiguous 16-byte-aligned `:u8` arena tensor suitable for `gather_paired_tables/4`.
  """
  @spec pack_table_arena([QuantizedWeight.t()]) :: Nx.Tensor.t()
  def pack_table_arena([first | _] = qws) when length(qws) in [1, 2] do
    Enum.each(qws, &validate_quantized_weight!/1)

    if first.bits != 4 or first.mode not in [:affine, :symmetric] or
         first.type not in [{:bf, 16}, {:f, 16}] or tuple_size(first.shape) != 2 do
      raise ArgumentError,
            "Quantization.pack_table_arena/1 requires rank-2 4-bit :bf16/:f16 QuantizedWeights"
    end

    {_rows0, dim} = first.shape

    Enum.each(qws, fn qw ->
      unless tuple_size(qw.shape) == 2 and elem(qw.shape, 1) == dim and qw.bits == 4 and
               qw.group_size == first.group_size and qw.mode == first.mode and
               qw.type == first.type do
        raise ArgumentError,
              "Quantization.pack_table_arena/1 requires all tables to share dim, group_size, mode, and type"
      end
    end)

    rows_list = Enum.map(qws, &elem(&1.shape, 0))

    layout =
      arena_layout(rows_list, dim,
        type: first.type,
        group_size: first.group_size,
        mode: first.mode
      )

    {iodata_rev, cur_off} =
      Enum.zip(qws, layout.tables)
      |> Enum.reduce({[], 0}, fn {qw, seg}, {acc, pos} ->
        {acc, pos} = append_padded_bin(acc, pos, seg.w_off, Nx.to_binary(qw.packed))
        {acc, pos} = append_padded_bin(acc, pos, seg.s_off, Nx.to_binary(qw.scales))

        if qw.mode == :affine do
          append_padded_bin(acc, pos, seg.b_off, Nx.to_binary(qw.biases))
        else
          {acc, pos}
        end
      end)

    bin =
      cond do
        cur_off > layout.total_bytes ->
          raise ArgumentError,
                "Quantization.pack_table_arena/1 payload size #{cur_off} exceeded layout size #{layout.total_bytes}"

        cur_off < layout.total_bytes ->
          IO.iodata_to_binary(
            Enum.reverse([<<0::unit(8)-size(layout.total_bytes - cur_off)>> | iodata_rev])
          )

        true ->
          IO.iodata_to_binary(Enum.reverse(iodata_rev))
      end

    backend =
      case first.packed.data do
        %Backend{device: :gpu, device_id: did} -> {Backend, device: :gpu, device_id: did}
        %Backend{device: dev} -> {Backend, device: dev}
        _ -> Nx.BinaryBackend
      end

    Nx.from_binary(bin, {:u, 8}) |> Nx.backend_transfer(backend)
  end

  @doc """
  Gathers and dequantizes rows from a rank-2 quantized embedding table `qw` of logical shape
  `{V, K}` using integer `indices` (`:s32`, `:u32`, or `:s64`).

  Returns a tensor of shape `Tuple.append(indices.shape, K)` and type `qw.type`.
  Matches `dequantize` arithmetic (`T(fma(float(q), float(s), float(b)))` for affine mode).

  ## Options

    * `:zero_oob` - when `false` (default), out-of-bounds indices clamp to `[0, V - 1]`
      (or zero-fill when `V == 0`); when `true`, out-of-bounds indices write `0.0` without
      reading out-of-bounds memory.
  """
  deftransform gather_rows(qw, indices, opts \\ []) do
    do_gather_rows(qw, indices, opts)
  end

  @doc false
  def do_gather_rows(%QuantizedWeight{} = qw, %Nx.Tensor{} = indices, opts \\ [])
      when is_list(opts) do
    opts = Keyword.validate!(opts, zero_oob: false)
    zero_oob? = Keyword.fetch!(opts, :zero_oob)

    unless is_boolean(zero_oob?) do
      raise ArgumentError,
            "Quantization.gather_rows/3 :zero_oob must be a boolean, got #{inspect(zero_oob?)}"
    end

    validate_quantized_weight!(qw)

    if tuple_size(qw.shape) != 2 do
      raise ArgumentError,
            "Quantization.gather_rows/3 requires a rank-2 QuantizedWeight {V, K}, got #{inspect(qw.shape)}"
    end

    unless indices.type in [{:s, 32}, {:u, 32}, {:s, 64}] do
      raise ArgumentError,
            "Quantization.gather_rows/3 requires :s32, :u32, or :s64 indices, got #{inspect(indices.type)}"
    end

    {v_rows, k} = qw.shape
    out_shape = Tuple.insert_at(indices.shape, tuple_size(indices.shape), k)

    if qw.bits == 4 and qw.mode in [:affine, :symmetric] and qw.type in [{:bf, 16}, {:f, 16}] and
         rem(k, 32) == 0 do
      args =
        [indices, qw.packed, qw.scales] ++
          if(qw.mode == :affine, do: [qw.biases], else: [])

      attrs = %{
        group_size: qw.group_size,
        mode: qw.mode,
        zero_oob?: zero_oob?
      }

      out_tmpl = Nx.template(out_shape, qw.type)
      fallback = build_gather_rows_fallback(v_rows, k, qw.group_size, qw.mode, qw.type, zero_oob?)
      Builtin.invoke(:quant_gather_w4, args, out_tmpl, attrs, fallback: fallback)
    else
      gather_rows_fallback(
        indices,
        qw.packed,
        qw.scales,
        qw.biases,
        v_rows,
        k,
        qw.bits,
        qw.group_size,
        qw.mode,
        qw.type,
        zero_oob?
      )
    end
  end

  @doc """
  Gathers and dequantizes rows across `1..16` independent 4-bit quantized tables packed into
  `1..8` contiguous 16-byte-aligned `:u8` arenas (`pack_table_arena/1` or streaming loader)
  in a single dispatch.

  `indices` must have type `:s32`, `:u32`, or `:s64` and shape `{..., n_tables}` where
  `n_tables == length(table_rows)`. Returns a tensor of shape `{..., n_tables, dim}` and
  type `:bf16` or `:f16`.

  ## Options

    * `:dim` (required) - output dimension per table (`dim > 0`, divisible by `32` and `group_size`)
    * `:type` - `{:bf, 16}` (default) or `{:f, 16}`
    * `:group_size` - `32`, `64` (default), or `128`
    * `:mode` - `:affine` (default) or `:symmetric`
    * `:zero_oob` - clamp OOB indices to `[0, rows - 1]` when `false` (default) or zero-fill when `true`
  """
  deftransform gather_paired_tables(arenas, table_rows, indices, opts \\ []) do
    do_gather_paired_tables(arenas, table_rows, indices, opts)
  end

  @doc false
  def do_gather_paired_tables(arenas, table_rows, %Nx.Tensor{} = indices, opts \\ [])
      when is_list(arenas) and is_list(table_rows) and is_list(opts) do
    opts =
      Keyword.validate!(opts,
        dim: nil,
        type: {:bf, 16},
        group_size: 64,
        mode: :affine,
        zero_oob: false
      )

    dim = Keyword.fetch!(opts, :dim)
    type = opts |> Keyword.fetch!(:type) |> Nx.Type.normalize!()
    group_size = Keyword.fetch!(opts, :group_size)
    mode = Keyword.fetch!(opts, :mode)
    zero_oob? = Keyword.fetch!(opts, :zero_oob)

    n_tables = length(table_rows)
    n_arenas = length(arenas)

    unless n_tables >= 1 and n_tables <= 16 and
             Enum.all?(table_rows, &(is_integer(&1) and &1 >= 0)) do
      raise ArgumentError,
            "Quantization.gather_paired_tables/4 requires 1..16 non-negative table_rows, got #{inspect(table_rows)}"
    end

    expected_arenas = div(n_tables + 1, 2)

    unless n_arenas == expected_arenas and
             Enum.all?(arenas, &match?(%Nx.Tensor{type: {:u, 8}, shape: {_}}, &1)) do
      raise ArgumentError,
            "Quantization.gather_paired_tables/4 requires #{expected_arenas} rank-1 :u8 arena tensor(s)"
    end

    unless mode in [:affine, :symmetric] do
      raise ArgumentError,
            "Quantization.gather_paired_tables/4 requires :affine or :symmetric mode, got #{inspect(mode)}"
    end

    validate_config!(4, group_size, mode)

    unless is_integer(dim) and dim > 0 and rem(dim, group_size) == 0 and rem(dim, 32) == 0 do
      raise ArgumentError,
            "Quantization.gather_paired_tables/4 requires dim > 0 divisible by 32 and group_size (#{group_size}), got #{inspect(dim)}"
    end

    unless type in [{:bf, 16}, {:f, 16}] do
      raise ArgumentError,
            "Quantization.gather_paired_tables/4 requires :bf16 or :f16 type, got #{inspect(type)}"
    end

    unless is_boolean(zero_oob?) do
      raise ArgumentError,
            "Quantization.gather_paired_tables/4 :zero_oob must be a boolean, got #{inspect(zero_oob?)}"
    end

    unless indices.type in [{:s, 32}, {:u, 32}, {:s, 64}] do
      raise ArgumentError,
            "Quantization.gather_paired_tables/4 requires :s32, :u32, or :s64 indices, got #{inspect(indices.type)}"
    end

    if tuple_size(indices.shape) < 1 or
         elem(indices.shape, tuple_size(indices.shape) - 1) != n_tables do
      raise ArgumentError,
            "Quantization.gather_paired_tables/4 requires indices shape {..., #{n_tables}}, got #{inspect(indices.shape)}"
    end

    arena_min_bytes =
      arenas
      |> Enum.with_index()
      |> Enum.map(fn {arena, a_idx} ->
        pair_rows = Enum.slice(table_rows, a_idx * 2, 2)

        %{total_bytes: need} =
          arena_layout(pair_rows, dim, type: type, group_size: group_size, mode: mode)

        {have} = arena.shape

        if have < need do
          raise ArgumentError,
                "Quantization.gather_paired_tables/4 arena[#{a_idx}] has #{have} bytes, need at least #{need}"
        end

        need
      end)

    out_shape = Tuple.insert_at(indices.shape, tuple_size(indices.shape), dim)
    out_tmpl = Nx.template(out_shape, type)

    attrs = %{
      dim: dim,
      group_size: group_size,
      mode: mode,
      zero_oob?: zero_oob?,
      table_rows: table_rows,
      arena_min_bytes: arena_min_bytes
    }

    fallback = build_gather_arenas_fallback(table_rows, dim, group_size, mode, type, zero_oob?)

    Builtin.invoke(:quant_gather_w4_arenas, [indices | arenas], out_tmpl, attrs,
      fallback: fallback
    )
  end

  defp align16(n), do: Bitwise.band(n + 15, Bitwise.bnot(15))

  defp append_padded_bin(acc, pos, target_off, bin) do
    pad = target_off - pos

    if pad < 0 do
      raise ArgumentError,
            "Quantization.pack_table_arena/1 offset overlap: pos=#{pos} > target_off=#{target_off}"
    end

    acc = if pad > 0, do: [<<0::unit(8)-size(pad)>> | acc], else: acc
    {[bin | acc], target_off + byte_size(bin)}
  end

  defp build_gather_rows_fallback(v_rows, k, group_size, :affine, type, zero_oob?) do
    fn indices, packed, scales, biases ->
      gather_rows_fallback(
        indices,
        packed,
        scales,
        biases,
        v_rows,
        k,
        4,
        group_size,
        :affine,
        type,
        zero_oob?
      )
    end
  end

  defp build_gather_rows_fallback(v_rows, k, group_size, :symmetric, type, zero_oob?) do
    fn indices, packed, scales ->
      gather_rows_fallback(
        indices,
        packed,
        scales,
        nil,
        v_rows,
        k,
        4,
        group_size,
        :symmetric,
        type,
        zero_oob?
      )
    end
  end

  defp build_gather_arenas_fallback(table_rows, dim, group_size, mode, type, zero_oob?) do
    n_arenas = div(length(table_rows) + 1, 2)

    case n_arenas do
      1 ->
        fn idx, a0 ->
          gather_arenas_fallback(idx, [a0], table_rows, dim, group_size, mode, type, zero_oob?)
        end

      2 ->
        fn idx, a0, a1 ->
          gather_arenas_fallback(
            idx,
            [a0, a1],
            table_rows,
            dim,
            group_size,
            mode,
            type,
            zero_oob?
          )
        end

      3 ->
        fn idx, a0, a1, a2 ->
          gather_arenas_fallback(
            idx,
            [a0, a1, a2],
            table_rows,
            dim,
            group_size,
            mode,
            type,
            zero_oob?
          )
        end

      4 ->
        fn idx, a0, a1, a2, a3 ->
          gather_arenas_fallback(
            idx,
            [a0, a1, a2, a3],
            table_rows,
            dim,
            group_size,
            mode,
            type,
            zero_oob?
          )
        end

      5 ->
        fn idx, a0, a1, a2, a3, a4 ->
          gather_arenas_fallback(
            idx,
            [a0, a1, a2, a3, a4],
            table_rows,
            dim,
            group_size,
            mode,
            type,
            zero_oob?
          )
        end

      6 ->
        fn idx, a0, a1, a2, a3, a4, a5 ->
          gather_arenas_fallback(
            idx,
            [a0, a1, a2, a3, a4, a5],
            table_rows,
            dim,
            group_size,
            mode,
            type,
            zero_oob?
          )
        end

      7 ->
        fn idx, a0, a1, a2, a3, a4, a5, a6 ->
          gather_arenas_fallback(
            idx,
            [a0, a1, a2, a3, a4, a5, a6],
            table_rows,
            dim,
            group_size,
            mode,
            type,
            zero_oob?
          )
        end

      8 ->
        fn idx, a0, a1, a2, a3, a4, a5, a6, a7 ->
          gather_arenas_fallback(
            idx,
            [a0, a1, a2, a3, a4, a5, a6, a7],
            table_rows,
            dim,
            group_size,
            mode,
            type,
            zero_oob?
          )
        end
    end
  end

  defp gather_arenas_fallback(indices, arenas, table_rows, dim, group_size, mode, type, zero_oob?) do
    n_tables = length(table_rows)
    out_shape = Tuple.insert_at(indices.shape, tuple_size(indices.shape), dim)
    n_tok = div(Nx.size(indices), n_tables)

    if n_tok == 0 do
      Nx.broadcast(Nx.tensor(0.0, type: type), out_shape)
    else
      idx_2d = Nx.reshape(indices, {n_tok, n_tables})
      k_words = div(dim, 8)
      n_groups = div(dim, group_size)

      slices =
        Enum.with_index(arenas)
        |> Enum.flat_map(fn {arena, a_idx} ->
          pair_rows = Enum.slice(table_rows, a_idx * 2, 2)

          %{tables: segs} =
            arena_layout(pair_rows, dim, type: type, group_size: group_size, mode: mode)

          Enum.with_index(segs)
          |> Enum.map(fn {seg, slot} ->
            tab = a_idx * 2 + slot
            tab_ids = idx_2d |> Nx.slice([0, tab], [n_tok, 1]) |> Nx.reshape({n_tok})

            if seg.rows == 0 do
              Nx.broadcast(Nx.tensor(0.0, type: type), {n_tok, 1, dim})
            else
              {valid, idx_safe} = clamp_gather_indices(tab_ids, seg.rows)

              # Gather ONLY the n_tok rows in raw :u8 BEFORE widening to :u32 / :u16.
              w_g =
                arena
                |> Nx.slice([seg.w_off], [seg.w_len])
                |> Nx.reshape({seg.rows, k_words * 4})
                |> Nx.take(idx_safe, axis: 0)
                |> u8_bytes_to_u32({n_tok, k_words})

              s_g =
                arena
                |> Nx.slice([seg.s_off], [seg.s_len])
                |> Nx.reshape({seg.rows, n_groups * 2})
                |> Nx.take(idx_safe, axis: 0)
                |> u8_bytes_to_fp16(type, {n_tok, n_groups})

              b_g =
                if mode == :affine do
                  arena
                  |> Nx.slice([seg.b_off], [seg.b_len])
                  |> Nx.reshape({seg.rows, n_groups * 2})
                  |> Nx.take(idx_safe, axis: 0)
                  |> u8_bytes_to_fp16(type, {n_tok, n_groups})
                else
                  nil
                end

              deq = dequantize_fallback(w_g, s_g, b_g, 4, group_size, mode, type, {n_tok, dim})

              out =
                if zero_oob? do
                  mask_b = valid |> Nx.reshape({n_tok, 1}) |> Nx.broadcast({n_tok, dim})
                  Nx.select(mask_b, deq, Nx.tensor(0.0, type: type))
                else
                  deq
                end

              Nx.reshape(out, {n_tok, 1, dim})
            end
          end)
        end)

      slices
      |> Nx.concatenate(axis: 1)
      |> Nx.reshape(out_shape)
    end
  end

  defp u8_bytes_to_u32(raw_u8, shape) do
    n_words = div(Nx.size(raw_u8), 4)

    bytes =
      raw_u8
      |> Nx.reshape({n_words, 4})
      |> Nx.as_type({:u, 32})

    b0 = bytes |> Nx.slice([0, 0], [n_words, 1]) |> Nx.reshape({n_words})
    b1 = bytes |> Nx.slice([0, 1], [n_words, 1]) |> Nx.reshape({n_words})
    b2 = bytes |> Nx.slice([0, 2], [n_words, 1]) |> Nx.reshape({n_words})
    b3 = bytes |> Nx.slice([0, 3], [n_words, 1]) |> Nx.reshape({n_words})

    b0
    |> Nx.bitwise_or(Nx.left_shift(b1, 8))
    |> Nx.bitwise_or(Nx.left_shift(b2, 16))
    |> Nx.bitwise_or(Nx.left_shift(b3, 24))
    |> Nx.reshape(shape)
  end

  defp u8_bytes_to_fp16(raw_u8, type, shape) do
    n_elems = div(Nx.size(raw_u8), 2)

    bytes =
      raw_u8
      |> Nx.reshape({n_elems, 2})
      |> Nx.as_type({:u, 16})

    b0 = bytes |> Nx.slice([0, 0], [n_elems, 1]) |> Nx.reshape({n_elems})
    b1 = bytes |> Nx.slice([0, 1], [n_elems, 1]) |> Nx.reshape({n_elems})

    b0
    |> Nx.bitwise_or(Nx.left_shift(b1, 8))
    |> Nx.bitcast(type)
    |> Nx.reshape(shape)
  end

  defp clamp_gather_indices(idx_flat, v_rows) do
    valid = index_in_bounds(idx_flat, v_rows)
    max_row = v_rows - 1

    idx_safe =
      case idx_flat.type do
        {:u, 32} ->
          Nx.select(
            Nx.less(idx_flat, Nx.tensor(v_rows, type: {:u, 32})),
            idx_flat,
            Nx.tensor(max_row, type: {:u, 32})
          )
          |> Nx.as_type(:s64)

        _ ->
          idx_flat
          |> Nx.as_type(:s64)
          |> Nx.max(0)
          |> Nx.min(max_row)
      end

    {valid, idx_safe}
  end

  defp gather_rows_fallback(
         indices,
         packed,
         scales,
         biases,
         v_rows,
         k,
         bits,
         group_size,
         mode,
         type,
         zero_oob?
       ) do
    out_shape = Tuple.insert_at(indices.shape, tuple_size(indices.shape), k)
    n_tok = Nx.size(indices)

    if n_tok == 0 or v_rows == 0 do
      Nx.broadcast(Nx.tensor(0.0, type: type), out_shape)
    else
      idx_flat = Nx.reshape(indices, {n_tok})
      {valid, idx_safe} = clamp_gather_indices(idx_flat, v_rows)

      w_g = Nx.take(packed, idx_safe, axis: 0)
      s_g = Nx.take(scales, idx_safe, axis: 0)
      b_g = if mode == :affine, do: Nx.take(biases, idx_safe, axis: 0), else: nil

      deq =
        dequantize_fallback(w_g, s_g, b_g, bits, group_size, mode, type, {n_tok, k})

      out =
        if zero_oob? do
          mask_b = valid |> Nx.reshape({n_tok, 1}) |> Nx.broadcast({n_tok, k})
          Nx.select(mask_b, deq, Nx.tensor(0.0, type: type))
        else
          deq
        end

      Nx.reshape(out, out_shape)
    end
  end

  defp resolve_gather_shapes!(x_shape, x_lead, rhs_shape, nil) do
    rhs_dims = Tuple.to_list(rhs_shape)
    x_rank_lead = length(x_lead)
    rhs_rank = length(rhs_dims)

    cond do
      x_lead == rhs_dims ->
        {:per_pair, rhs_shape, 1}

      rhs_rank >= 1 and x_lead == Enum.drop(rhs_dims, -1) ->
        {:broadcast_t, rhs_shape, List.last(rhs_dims)}

      rhs_rank >= 1 and x_rank_lead == rhs_rank and List.last(x_lead) == 1 and
          Enum.drop(x_lead, -1) == Enum.drop(rhs_dims, -1) ->
        {:broadcast_t, rhs_shape, List.last(rhs_dims)}

      true ->
        raise ArgumentError,
              "Quantization.gather_matmul/4 batch dimension mismatch: activation shape #{inspect(x_shape)} is incompatible with rhs_indices shape #{inspect(rhs_shape)}"
    end
  end

  defp resolve_gather_shapes!(_x_shape, _x_lead, rhs_shape, %Nx.Tensor{shape: lhs_shape}) do
    idx_shape = broadcast_index_shapes!(lhs_shape, rhs_shape)
    {:lhs_indexed, idx_shape, 1}
  end

  defp broadcast_index_shapes!(lhs_shape, rhs_shape) do
    l_dims = Tuple.to_list(lhs_shape)
    r_dims = Tuple.to_list(rhs_shape)
    max_r = max(length(l_dims), length(r_dims))
    l_pad = List.duplicate(1, max_r - length(l_dims)) ++ l_dims
    r_pad = List.duplicate(1, max_r - length(r_dims)) ++ r_dims

    merged =
      Enum.zip(l_pad, r_pad)
      |> Enum.map(fn
        {d, d} ->
          d

        {1, d} ->
          d

        {d, 1} ->
          d

        _ ->
          raise ArgumentError,
                "Quantization.gather_matmul/4 cannot broadcast lhs_indices shape #{inspect(lhs_shape)} with rhs_indices shape #{inspect(rhs_shape)}"
      end)

    List.to_tuple(merged)
  end

  defp pack_quantized_u32(q_u32, leading, k, bits) when bits in [4, 8] do
    pack_factor = div(32, bits)
    shifts = Nx.multiply(Nx.iota({pack_factor}, type: {:u, 32}), bits)
    q_words = Nx.reshape(q_u32, List.to_tuple(leading ++ [div(k, pack_factor), pack_factor]))
    q_words |> Nx.left_shift(shifts) |> Nx.sum(axes: [-1])
  end

  defp pack_quantized_u32(q_u32, leading, k, bits) when bits in [3, 6] do
    per_v24 = div(24, bits)
    per_3w = per_v24 * 4
    n_blocks = div(k, per_3w)
    shifts = Nx.multiply(Nx.iota({per_v24}, type: {:u, 32}), bits)

    v =
      q_u32
      |> Nx.reshape(List.to_tuple(leading ++ [n_blocks, 4, per_v24]))
      |> Nx.left_shift(shifts)
      |> Nx.sum(axes: [-1])

    v0 = Nx.slice_along_axis(v, 0, 1, axis: -1)
    v1 = Nx.slice_along_axis(v, 1, 1, axis: -1)
    v2 = Nx.slice_along_axis(v, 2, 1, axis: -1)
    v3 = Nx.slice_along_axis(v, 3, 1, axis: -1)

    u0 = Nx.bitwise_or(v0, Nx.left_shift(Nx.bitwise_and(v1, 0xFF), 24))
    u1 = Nx.bitwise_or(Nx.right_shift(v1, 8), Nx.left_shift(Nx.bitwise_and(v2, 0xFFFF), 16))
    u2 = Nx.bitwise_or(Nx.right_shift(v2, 16), Nx.left_shift(v3, 8))

    Nx.concatenate([u0, u1, u2], axis: -1)
    |> Nx.reshape(List.to_tuple(leading ++ [div(k * bits, 32)]))
  end

  defp unpack_quantized_u32(packed, leading, _k, num_groups, group_size, bits)
       when bits in [4, 8] do
    pack_factor = div(32, bits)
    mask = Bitwise.bsl(1, bits) - 1
    shifts = Nx.multiply(Nx.iota({pack_factor}, type: {:u, 32}), bits)

    packed
    |> Nx.new_axis(-1)
    |> Nx.right_shift(shifts)
    |> Nx.bitwise_and(mask)
    |> Nx.reshape(List.to_tuple(leading ++ [num_groups, group_size]))
  end

  defp unpack_quantized_u32(packed, leading, k, num_groups, group_size, bits)
       when bits in [3, 6] do
    per_v24 = div(24, bits)
    per_3w = per_v24 * 4
    n_blocks = div(k, per_3w)
    mask = Bitwise.bsl(1, bits) - 1
    shifts = Nx.multiply(Nx.iota({per_v24}, type: {:u, 32}), bits)

    p3 = Nx.reshape(packed, List.to_tuple(leading ++ [n_blocks, 3]))
    u0 = Nx.slice_along_axis(p3, 0, 1, axis: -1)
    u1 = Nx.slice_along_axis(p3, 1, 1, axis: -1)
    u2 = Nx.slice_along_axis(p3, 2, 1, axis: -1)

    v0 = Nx.bitwise_and(u0, 0xFFFFFF)
    v1 = Nx.bitwise_or(Nx.right_shift(u0, 24), Nx.left_shift(Nx.bitwise_and(u1, 0xFFFF), 8))
    v2 = Nx.bitwise_or(Nx.right_shift(u1, 16), Nx.left_shift(Nx.bitwise_and(u2, 0xFF), 16))
    v3 = Nx.right_shift(u2, 8)

    Nx.concatenate([v0, v1, v2, v3], axis: -1)
    |> Nx.new_axis(-1)
    |> Nx.right_shift(shifts)
    |> Nx.bitwise_and(mask)
    |> Nx.reshape(List.to_tuple(leading ++ [num_groups, group_size]))
  end

  @doc false
  def packed_words!(k, bits) when is_integer(k) and k >= 0 and bits in [3, 4, 6, 8] do
    if bits in [3, 6] and rem(k, 32) != 0 do
      raise ArgumentError,
            "Quantization #{bits}-bit packing requires K (#{k}) to be divisible by 32"
    end

    if rem(k * bits, 32) != 0 do
      raise ArgumentError,
            "Quantization #{bits}-bit packing requires K * bits (#{k} * #{bits}) to be divisible by 32"
    end

    div(k * bits, 32)
  end

  @doc false
  def k_from_packed_words!(k_words, bits)
      when is_integer(k_words) and k_words >= 0 and bits in [3, 4, 6, 8] do
    if rem(k_words * 32, bits) != 0 do
      raise ArgumentError,
            "Quantization #{bits}-bit packed last dimension (#{k_words}) is not divisible by #{div(bits, Integer.gcd(32, bits))}"
    end

    k = div(k_words * 32, bits)

    if bits in [3, 6] and rem(k, 32) != 0 do
      raise ArgumentError,
            "Quantization #{bits}-bit reconstructed in_features (#{k}) must be divisible by 32"
    end

    k
  end

  ## Validation Helpers

  defp validate_config!(bits, group_size, mode) do
    unless bits in @valid_bits do
      raise ArgumentError, "Quantization :bits must be 3, 4, 6, or 8, got #{inspect(bits)}"
    end

    unless group_size in @valid_group_sizes do
      raise ArgumentError,
            "Quantization :group_size must be 32, 64, or 128, got #{inspect(group_size)}"
    end

    unless mode in @valid_modes do
      raise ArgumentError,
            "Quantization :mode must be :affine, :symmetric, or :mxfp4, got #{inspect(mode)}"
    end

    if mode == :mxfp4 do
      if bits != 4 do
        raise ArgumentError, "Quantization :mxfp4 mode requires bits: 4, got #{inspect(bits)}"
      end

      if group_size != 32 do
        raise ArgumentError,
              "Quantization :mxfp4 mode requires group_size: 32, got #{inspect(group_size)}"
      end
    end
  end

  defp validate_rotation!(rotation, mode) do
    unless rotation in @valid_rotations do
      raise ArgumentError,
            "Quantization :rotation must be :none or :hadamard32, got #{inspect(rotation)}"
    end

    if rotation == :hadamard32 and mode != :mxfp4 do
      raise ArgumentError,
            "Quantization rotation: :hadamard32 is only supported for :mxfp4 mode, got #{inspect(mode)}"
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
    validate_rotation!(qw.rotation, qw.mode)

    unless is_struct(qw.packed, Nx.Tensor) and qw.packed.type == {:u, 32} do
      raise ArgumentError, "QuantizedWeight :packed must be a {:u, 32} tensor"
    end

    if qw.packed.vectorized_axes != [] do
      raise ArgumentError,
            "QuantizedWeight :packed must not have vectorized axes, got #{inspect(qw.packed.vectorized_axes)}"
    end

    case qw.mode do
      :mxfp4 ->
        unless is_struct(qw.scales, Nx.Tensor) and qw.scales.type == {:u, 8} do
          raise ArgumentError, "mxfp4 QuantizedWeight :scales must be a {:u, 8} tensor"
        end

        unless qw.type in @valid_float_types do
          raise ArgumentError,
                "mxfp4 QuantizedWeight :type must be :f16, :bf16, or :f32, got #{inspect(qw.type)}"
        end

      _ ->
        unless is_struct(qw.scales, Nx.Tensor) and qw.scales.type in @valid_float_types do
          raise ArgumentError, "QuantizedWeight :scales must be an :f16, :bf16, or :f32 tensor"
        end
    end

    if qw.scales.vectorized_axes != [] do
      raise ArgumentError,
            "QuantizedWeight :scales must not have vectorized axes, got #{inspect(qw.scales.vectorized_axes)}"
    end

    unless is_tuple(qw.shape) and tuple_size(qw.shape) >= 2 do
      raise ArgumentError,
            "QuantizedWeight :shape must be a tuple of rank >= 2, got #{inspect(qw.shape)}"
    end

    dims = Tuple.to_list(qw.shape)
    leading = Enum.drop(dims, -1)
    k = List.last(dims)

    if rem(k, qw.group_size) != 0 do
      raise ArgumentError,
            "QuantizedWeight last axis (#{k}) must be divisible by group_size (#{qw.group_size})"
    end

    expected_packed_shape = List.to_tuple(leading ++ [packed_words!(k, qw.bits)])
    expected_group_shape = List.to_tuple(leading ++ [div(k, qw.group_size)])

    if qw.packed.shape != expected_packed_shape do
      raise ArgumentError,
            "QuantizedWeight :packed shape #{inspect(qw.packed.shape)} does not match expected #{inspect(expected_packed_shape)}"
    end

    if qw.scales.shape != expected_group_shape do
      raise ArgumentError,
            "QuantizedWeight :scales shape #{inspect(qw.scales.shape)} does not match expected #{inspect(expected_group_shape)}"
    end

    if qw.mode != :mxfp4 and qw.type != qw.scales.type do
      raise ArgumentError,
            "QuantizedWeight :type #{inspect(qw.type)} does not match :scales type #{inspect(qw.scales.type)}"
    end

    case {qw.mode, qw.biases} do
      {:affine, %Nx.Tensor{} = b} ->
        if b.vectorized_axes != [] do
          raise ArgumentError,
                "affine QuantizedWeight :biases must not have vectorized axes, got #{inspect(b.vectorized_axes)}"
        end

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

      {:mxfp4, nil} ->
        :ok

      {:mxfp4, _} ->
        raise ArgumentError, "mxfp4 QuantizedWeight must not carry biases"
    end
  end

  @shortlist_min_vocab 65_536

  @doc """
  Builds a `Q2_g64_mse` coarse shortlist projection on GPU from an affine `4-bit` or `6-bit`
  (`group_size: 64`, `:bf16` or `:f16`) rank-2 `QuantizedWeight` (`{V, K}`).

  Uses the Metal 4 `dfm_m4_q{6,4}g64_to_q2g64_mse_{bf16,f16}` kernel (7-alpha midpoint/mean
  clipping grid search + 1-step closed-form LSQ refinement, `~16.7 ms` and `151.56 MiB` for
  `248,320 x 2048` on Apple M6).
  """
  @spec quantize_lm_head_q2_mse!(QuantizedWeight.t(), keyword()) :: Q2Shortlist.t()
  def quantize_lm_head_q2_mse!(%QuantizedWeight{} = qw, opts \\ []) when is_list(opts) do
    validate_quantized_weight!(qw)

    unless qw.bits in [4, 6] and qw.group_size == 64 and qw.mode == :affine and
             qw.type in [{:bf, 16}, {:f, 16}] and tuple_size(qw.shape) == 2 do
      raise ArgumentError,
            "quantize_lm_head_q2_mse!/2 requires rank-2 affine 4-bit or 6-bit group_size=64 :bf16/:f16 QuantizedWeight, " <>
              "got bits=#{inspect(qw.bits)} group_size=#{inspect(qw.group_size)} mode=#{inspect(qw.mode)} type=#{inspect(qw.type)} shape=#{inspect(qw.shape)}"
    end

    {vocab, k} = qw.shape

    unless vocab >= 1 and k >= 64 and rem(k, 64) == 0 do
      raise ArgumentError,
            "quantize_lm_head_q2_mse!/2 requires V >= 1 and K >= 64 divisible by 64, got {#{vocab}, #{k}}"
    end

    device_id = Keyword.get(opts, :device_id, infer_qw_device_id(qw))
    gpu_backend = {Backend, device: :gpu, device_id: device_id}

    w_t = ensure_gpu_tensor(qw.packed, gpu_backend, device_id)
    s_t = ensure_gpu_tensor(qw.scales, gpu_backend, device_id)
    b_t = ensure_gpu_tensor(qw.biases, gpu_backend, device_id)

    %Backend{ref: w_ref} = w_t.data
    %Backend{ref: s_ref} = s_t.data
    %Backend{ref: b_ref} = b_t.data

    num_groups = div(k, 64)
    k_words = if qw.bits == 6, do: div(k * 6, 32), else: div(k, 8)
    w_bytes = vocab * k_words * 4
    sb_src_bytes = vocab * num_groups * 2
    w2_bytes = vocab * num_groups * 16
    sb2_bytes = vocab * num_groups * 4

    kid =
      case {qw.bits, qw.type} do
        {6, {:bf, 16}} -> ABI.k_q6g64_to_q2g64_mse_bf16()
        {6, {:f, 16}} -> ABI.k_q6g64_to_q2g64_mse_f16()
        {4, {:bf, 16}} -> ABI.k_q4g64_to_q2g64_mse_bf16()
        {4, {:f, 16}} -> ABI.k_q4g64_to_q2g64_mse_f16()
      end

    args = [
      ABI.make_arg(ABI.space_in(), ABI.arg_read(), 0, 0, w_bytes),
      ABI.make_arg(ABI.space_in(), ABI.arg_read(), 1, 0, sb_src_bytes),
      ABI.make_arg(ABI.space_in(), ABI.arg_read(), 2, 0, sb_src_bytes),
      ABI.make_arg(ABI.space_out(), ABI.arg_write(), 0, 0, w2_bytes),
      ABI.make_arg(ABI.space_out(), ABI.arg_write(), 1, 0, sb2_bytes)
    ]

    params =
      <<vocab::unsigned-little-32, k::unsigned-little-32, 0::unsigned-little-32,
        0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
        0::unsigned-little-32, 0::unsigned-little-32>>

    gx = div(vocab + 1, 2)

    cmd =
      ABI.pack_cmd(
        kid,
        ABI.no_inplace(),
        ABI.no_alias(),
        ABI.no_alias(),
        0,
        {gx, 1, 1},
        {64, 1, 1},
        args,
        params
      )

    hdr =
      <<ABI.plan_magic()::unsigned-little-32, ABI.plan_abi()::unsigned-little-32,
        1::unsigned-little-32, ABI.plan_flag_flush()::unsigned-little-32, 0::unsigned-little-64>>

    plan_bin = IO.iodata_to_binary([hdr, cmd])

    {:ok, ctx} = GPU.context(device_id: device_id)

    case GPU.exec_metal4(
           ctx,
           plan_bin,
           [w_ref, s_ref, b_ref],
           [w2_bytes, sb2_bytes],
           0,
           :device,
           [],
           0,
           []
         ) do
      {:ok, [w2_ref, sb2_ref]} ->
        w2_shape = {vocab, num_groups * 4}
        sb2_shape = {vocab, num_groups * 2}

        w2_t = %Nx.Tensor{
          type: {:u, 32},
          shape: w2_shape,
          names: [nil, nil],
          data: %Backend{
            device: :gpu,
            device_id: device_id,
            ref: w2_ref
          }
        }

        sb2_t = %Nx.Tensor{
          type: {:f, 16},
          shape: sb2_shape,
          names: [nil, nil],
          data: %Backend{
            device: :gpu,
            device_id: device_id,
            ref: sb2_ref
          }
        }

        %Q2Shortlist{
          w2: w2_t,
          sb2: sb2_t,
          vocab_size: vocab,
          hidden_size: k,
          source_bits: qw.bits,
          source_type: qw.type,
          group_size: 64
        }

      {:error, reason} ->
        raise RuntimeError,
              "quantize_lm_head_q2_mse!/2 Metal 4 execution failed: #{inspect(reason)}"
    end
  end

  @doc """
  Computes greedy decode `argmax(x @ transpose(lm_head))` via the two-pass Metal 4
  `Q2_g64_mse` shortlist + exact `6b_g64`/`4b_g64` Top-K rerank kernel.

  Strictly gated to `M == 1` (`x` shape `{1, K}` or `{K}`), affine `4-bit`/`6-bit`
  `group_size: 64` `:bf16`/`:f16` weights, and `V >= 65_536` (unless `force: true` is passed).
  Non-finite inputs (`NaN`, `+Inf`, `-Inf`) fail closed and return `V` (`vocab_size`), never `0`.

  ## Options

    * `:top_k` - shortlist rerank width in `1..128` (default `64`; `32` also supported)
    * `:rows_per_sg` - Pass 1 rows per simdgroup in `1..128` (default `32`)
    * `:type` - output integer type `:s64` (default) or `:u32`
    * `:round_score` - when `true` (default), compares exact rescored logits rounded to
      `lm_head.type` for bit-exact tie parity with dense `Quantization.matmul |> Nx.argmax`
    * `:force` - bypass `V >= 65_536` policy threshold (intended for small synthetic tests)
    * `:out_buf` - optional preallocated scalar `{}` tensor of matching `:type` to write
      in place via strict buffer donation (`0` runtime GPU allocations)
  """
  deftransform lm_head_shortlist_argmax(x, lm_head, q2_shortlist, opts \\ []) do
    do_lm_head_shortlist_argmax(x, lm_head, q2_shortlist, opts)
  end

  @doc false
  def do_lm_head_shortlist_argmax(
        %Nx.Tensor{} = x,
        %QuantizedWeight{} = qw,
        %Q2Shortlist{} = q2,
        opts
      )
      when is_list(opts) do
    validate_quantized_weight!(qw)

    opts =
      Keyword.validate!(opts,
        top_k: 64,
        rows_per_sg: 32,
        type: :s64,
        round_score: true,
        force: false,
        out_buf: nil
      )

    top_k = Keyword.fetch!(opts, :top_k)
    rows_per_sg = Keyword.fetch!(opts, :rows_per_sg)
    out_type = opts |> Keyword.fetch!(:type) |> Nx.Type.normalize!()
    round_score? = Keyword.fetch!(opts, :round_score)
    force? = Keyword.fetch!(opts, :force)
    out_buf = Keyword.fetch!(opts, :out_buf)

    unless out_type in [{:s, 64}, {:u, 32}] do
      raise ArgumentError,
            "lm_head_shortlist_argmax/4 :type must be :s64 or :u32, got #{inspect(out_type)}"
    end

    unless is_integer(top_k) and top_k >= 1 and top_k <= 128 do
      raise ArgumentError,
            "lm_head_shortlist_argmax/4 :top_k must be in 1..128, got #{inspect(top_k)}"
    end

    unless is_integer(rows_per_sg) and rows_per_sg >= 1 and rows_per_sg <= 128 do
      raise ArgumentError,
            "lm_head_shortlist_argmax/4 :rows_per_sg must be in 1..128, got #{inspect(rows_per_sg)}"
    end

    unless qw.bits in [4, 6] and qw.group_size == 64 and qw.mode == :affine and
             qw.type in [{:bf, 16}, {:f, 16}] and tuple_size(qw.shape) == 2 do
      raise ArgumentError,
            "lm_head_shortlist_argmax/4 requires rank-2 affine 4-bit or 6-bit group_size=64 :bf16/:f16 lm_head"
    end

    {vocab, k} = qw.shape

    unless q2.vocab_size == vocab and q2.hidden_size == k and q2.source_bits == qw.bits and
             q2.source_type == qw.type and q2.group_size == 64 do
      raise ArgumentError,
            "lm_head_shortlist_argmax/4 Q2Shortlist metadata mismatch vs lm_head"
    end

    x_2d =
      case x.shape do
        {1, ^k} ->
          x

        {^k} ->
          Nx.reshape(x, {1, k})

        other ->
          raise ArgumentError,
                "lm_head_shortlist_argmax/4 strictly requires M == 1 ({1, #{k}} or {#{k}}), got #{inspect(other)}"
      end

    if x.type != qw.type do
      raise ArgumentError,
            "lm_head_shortlist_argmax/4 x dtype #{inspect(x.type)} must match lm_head dtype #{inspect(qw.type)}"
    end

    if out_buf != nil do
      unless match?(%Nx.Tensor{shape: {}, type: ^out_type}, out_buf) do
        raise ArgumentError,
              "lm_head_shortlist_argmax/4 :out_buf must be a scalar {} tensor of type #{inspect(out_type)}, got #{inspect(out_buf)}"
      end
    end

    if vocab < @shortlist_min_vocab and not force? do
      logits = do_matmul(x_2d, qw) |> Nx.reshape({vocab})
      Nx.argmax(logits, axis: -1, type: out_type)
    else
      out_tmpl = Nx.template({}, out_type)

      attrs = %{
        bits: qw.bits,
        top_k: top_k,
        rows_per_sg: rows_per_sg,
        round_score?: round_score? == true
      }

      if out_buf != nil do
        Builtin.invoke(
          :q2_lm_head_argmax,
          [x_2d, qw.packed, qw.scales, qw.biases, q2.w2, q2.sb2, out_buf],
          out_tmpl,
          attrs,
          in_place: [{0, 6, :strict}],
          fallback: fn x_in, wp, sp, bp, _w2, _sb2, _ob ->
            fallback_qw = %QuantizedWeight{
              packed: wp,
              scales: sp,
              biases: bp,
              shape: {vocab, k},
              bits: qw.bits,
              group_size: 64,
              mode: :affine,
              type: qw.type
            }

            do_matmul(x_in, fallback_qw)
            |> Nx.reshape({vocab})
            |> Nx.argmax(axis: -1, type: out_type)
          end
        )
      else
        Builtin.invoke(
          :q2_lm_head_argmax,
          [x_2d, qw.packed, qw.scales, qw.biases, q2.w2, q2.sb2],
          out_tmpl,
          attrs,
          fallback: fn x_in, wp, sp, bp, _w2, _sb2 ->
            fallback_qw = %QuantizedWeight{
              packed: wp,
              scales: sp,
              biases: bp,
              shape: {vocab, k},
              bits: qw.bits,
              group_size: 64,
              mode: :affine,
              type: qw.type
            }

            do_matmul(x_in, fallback_qw)
            |> Nx.reshape({vocab})
            |> Nx.argmax(axis: -1, type: out_type)
          end
        )
      end
    end
  end

  defp infer_qw_device_id(%QuantizedWeight{
         packed: %Nx.Tensor{data: %Backend{device: :gpu, device_id: id}}
       }),
       do: id

  defp infer_qw_device_id(_), do: 0

  defp ensure_gpu_tensor(
         %Nx.Tensor{data: %Backend{device: :gpu, device_id: dev_id, ref: ref}} = t,
         _gpu_backend,
         device_id
       )
       when is_reference(ref) and dev_id == device_id,
       do: t

  defp ensure_gpu_tensor(%Nx.Tensor{} = t, gpu_backend, _device_id),
    do: Nx.backend_copy(t, gpu_backend)
end
