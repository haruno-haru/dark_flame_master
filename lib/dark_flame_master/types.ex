defmodule DarkFlameMaster.Types do
  @moduledoc false

  alias DarkFlameMaster.{Coordinator, GPU}

  @type nx_type :: {atom(), pos_integer()}

  @spec mojo_dtype(nx_type()) :: String.t()
  def mojo_dtype({:f, 8}), do: "DType.float8_e5m2"
  def mojo_dtype({:f8_e4m3fn, 8}), do: "DType.float8_e4m3fn"
  def mojo_dtype({:f, 16}), do: "DType.float16"
  def mojo_dtype({:bf, 16}), do: "DType.bfloat16"
  def mojo_dtype({:f, 32}), do: "DType.float32"
  def mojo_dtype({:f, 64}), do: "DType.float64"
  def mojo_dtype({:s, 8}), do: "DType.int8"
  def mojo_dtype({:s, 16}), do: "DType.int16"
  def mojo_dtype({:s, 32}), do: "DType.int32"
  def mojo_dtype({:s, 64}), do: "DType.int64"
  def mojo_dtype({:u, 8}), do: "DType.uint8"
  def mojo_dtype({:u, 16}), do: "DType.uint16"
  def mojo_dtype({:u, 32}), do: "DType.uint32"
  def mojo_dtype({:u, 64}), do: "DType.uint64"

  def mojo_dtype(other) do
    raise ArgumentError, "unsupported Nx type for Mojo codegen: #{inspect(other)}"
  end

  @spec mojo_scalar(nx_type()) :: String.t()
  def mojo_scalar({:f, 8}), do: "Float8_e5m2"
  def mojo_scalar({:f8_e4m3fn, 8}), do: "Float8_e4m3fn"
  def mojo_scalar({:f, 16}), do: "Float16"
  def mojo_scalar({:bf, 16}), do: "BFloat16"
  def mojo_scalar({:f, 32}), do: "Float32"
  def mojo_scalar({:f, 64}), do: "Float64"
  def mojo_scalar({:c, 64}), do: "ComplexFloat32"
  def mojo_scalar({:c, 128}), do: "ComplexFloat64"
  def mojo_scalar({:s, 8}), do: "Int8"
  def mojo_scalar({:s, 16}), do: "Int16"
  def mojo_scalar({:s, 32}), do: "Int32"
  def mojo_scalar({:s, 64}), do: "Int64"
  def mojo_scalar({:u, 8}), do: "UInt8"
  def mojo_scalar({:u, 16}), do: "UInt16"
  def mojo_scalar({:u, 32}), do: "UInt32"
  def mojo_scalar({:u, 64}), do: "UInt64"

  def mojo_scalar(other) do
    raise ArgumentError, "unsupported Nx type for Mojo codegen: #{inspect(other)}"
  end

  @spec byte_width(nx_type()) :: pos_integer()
  def byte_width({_kind, bits}) when is_integer(bits) and bits >= 8 and rem(bits, 8) == 0 do
    div(bits, 8)
  end

  def byte_width(other) do
    raise ArgumentError, "unsupported sub-byte or non-byte-aligned Nx type: #{inspect(other)}"
  end

  @spec complex_type?(nx_type()) :: boolean()
  def complex_type?({:c, _}), do: true
  def complex_type?(_), do: false

  @spec complex_component_type(nx_type()) :: nx_type()
  def complex_component_type({:c, 64}), do: {:f, 32}
  def complex_component_type({:c, 128}), do: {:f, 64}

  @spec buffer_dtype(nx_type()) :: String.t()
  def buffer_dtype({:c, 64}), do: "DType.float32"
  def buffer_dtype({:c, 128}), do: "DType.float64"
  def buffer_dtype(type), do: mojo_dtype(type)

  @spec buffer_scalar(nx_type()) :: String.t()
  def buffer_scalar({:c, 64}), do: "Float32"
  def buffer_scalar({:c, 128}), do: "Float64"
  def buffer_scalar(type), do: mojo_scalar(type)

  @spec buffer_elem_count(DarkFlameMaster.SymDim.t(), nx_type()) :: DarkFlameMaster.SymDim.t()
  def buffer_elem_count(elem_count, {:c, _}), do: DarkFlameMaster.SymDim.mul(elem_count, 2)
  def buffer_elem_count(elem_count, _type), do: elem_count

  @spec fp8_type?(nx_type()) :: boolean()
  def fp8_type?({:f, 8}), do: true
  def fp8_type?({:f8_e4m3fn, 8}), do: true
  def fp8_type?(_), do: false

  @spec float_type?(nx_type()) :: boolean()
  def float_type?({:f, _}), do: true
  def float_type?({:bf, _}), do: true
  def float_type?({:f8_e4m3fn, _}), do: true
  def float_type?(_), do: false

  @spec compute_type(nx_type()) :: nx_type()
  def compute_type(type), do: if(fp8_type?(type), do: {:f, 32}, else: type)

  @spec to_compute(String.t(), nx_type()) :: String.t()
  def to_compute(expr, type) do
    if fp8_type?(type), do: "(#{expr}).cast[DType.float32]()", else: expr
  end

  @spec from_compute(String.t(), nx_type()) :: String.t()
  def from_compute(expr, type) do
    if fp8_type?(type), do: cast_expr(expr, {:f, 32}, type), else: expr
  end

  @spec cast_expr(String.t(), nx_type(), nx_type()) :: String.t()
  def cast_expr(expr, same, same), do: expr

  def cast_expr(expr, {:c, 64}, {:c, 128}) do
    "ComplexFloat64((#{expr}).re.cast[DType.float64](), (#{expr}).im.cast[DType.float64]())"
  end

  def cast_expr(expr, {:c, 128}, {:c, 64}) do
    "ComplexFloat32((#{expr}).re.cast[DType.float32](), (#{expr}).im.cast[DType.float32]())"
  end

  def cast_expr(expr, from_type, {:c, _} = to_type) do
    comp = complex_component_type(to_type)
    "#{mojo_scalar(to_type)}(#{cast_expr(expr, from_type, comp)}, #{format_literal(0.0, comp)})"
  end

  def cast_expr(expr, {:c, _} = from_type, to_type) do
    comp = complex_component_type(from_type)
    cast_expr("(#{expr}).re", comp, to_type)
  end

  def cast_expr(expr, from_type, {:f, 8}) do
    f32 = if from_type == {:f, 32}, do: expr, else: "(#{expr}).cast[DType.float32]()"
    "_dfm_f32_to_e5m2(#{f32})"
  end

  def cast_expr(expr, from_type, {:f8_e4m3fn, 8}) do
    f32 = if from_type == {:f, 32}, do: expr, else: "(#{expr}).cast[DType.float32]()"
    "(#{f32}).cast[DType.float8_e4m3fn]()"
  end

  def cast_expr(expr, from_type, to_type) when from_type in [{:f, 8}, {:f8_e4m3fn, 8}] do
    cond do
      to_type == {:f, 32} ->
        "(#{expr}).cast[DType.float32]()"

      int_type?(to_type) ->
        "_dfm_ftoi[#{mojo_dtype(to_type)}]((#{expr}).cast[DType.float32]())"

      true ->
        "(#{expr}).cast[DType.float32]().cast[#{mojo_dtype(to_type)}]()"
    end
  end

  def cast_expr(expr, from_type, to_type) do
    if float_type?(from_type) and int_type?(to_type) do
      "_dfm_ftoi[#{mojo_dtype(to_type)}](#{expr})"
    else
      "(#{expr}).cast[#{mojo_dtype(to_type)}]()"
    end
  end

  @spec int_type?(nx_type()) :: boolean()
  def int_type?({kind, _}) when kind in [:s, :u], do: true
  def int_type?(_), do: false

  @spec signed_int_type?(nx_type()) :: boolean()
  def signed_int_type?({:s, _}), do: true
  def signed_int_type?(_), do: false

  @spec validate_target_type!(nx_type(), :cpu | :gpu) :: :ok
  def validate_target_type!({:f, 64}, :gpu) do
    if metal_gpu?() do
      raise ArgumentError,
            "Metal GPU does not support f64 tensors; cast inputs/constants to f32 or use device: :cpu"
    end

    :ok
  end

  def validate_target_type!({:c, 128}, :gpu) do
    if metal_gpu?() do
      raise ArgumentError,
            "Metal GPU does not support c128 tensors; cast inputs/constants to c64 or use device: :cpu"
    end

    :ok
  end

  def validate_target_type!({:c, bits}, _target) when bits in [64, 128], do: :ok

  def validate_target_type!(type, _target) do
    _ = mojo_dtype(type)
    :ok
  end

  defp metal_gpu? do
    case Coordinator.runtime_get({GPU, :device_api, 0}) do
      {:ok, api} -> api == "metal"
      :miss -> match?({:unix, :darwin}, :os.type())
    end
  end

  @spec shape_size(tuple()) :: DarkFlameMaster.SymDim.t()
  def shape_size(shape) when is_tuple(shape) do
    DarkFlameMaster.SymDim.shape_size(shape)
  end

  @spec byte_size(tuple(), nx_type()) :: DarkFlameMaster.SymDim.t()
  def byte_size(shape, type) when is_tuple(shape) do
    DarkFlameMaster.SymDim.byte_size(shape, type)
  end

  @spec row_major_strides(tuple()) :: [DarkFlameMaster.SymDim.t()]
  def row_major_strides(shape) when is_tuple(shape) do
    DarkFlameMaster.SymDim.row_major_strides(shape)
  end

  @spec format_literal(number() | atom() | Complex.t(), nx_type()) :: String.t()
  def format_literal(%Complex{re: re, im: im}, {:c, _} = type) do
    comp = complex_component_type(type)
    "#{mojo_scalar(type)}(#{format_literal(re, comp)}, #{format_literal(im, comp)})"
  end

  def format_literal(val, {:c, _} = type) do
    comp = complex_component_type(type)
    "#{mojo_scalar(type)}(#{format_literal(val, comp)}, #{format_literal(0.0, comp)})"
  end

  def format_literal(:infinity, {:f8_e4m3fn, 8}), do: "Float32(448.0).cast[DType.float8_e4m3fn]()"

  def format_literal(:neg_infinity, {:f8_e4m3fn, 8}),
    do: "Float32(-448.0).cast[DType.float8_e4m3fn]()"

  def format_literal(:nan, {:f8_e4m3fn, 8}),
    do: "(Float32(0.0) / Float32(0.0)).cast[DType.float8_e4m3fn]()"

  def format_literal(val, {:f8_e4m3fn, 8}) when is_number(val) do
    "Float32(#{Float.to_string(val * 1.0)}).cast[DType.float8_e4m3fn]()"
  end

  def format_literal(:infinity, {:f, 8}), do: "bitcast[DType.float8_e5m2, 1](UInt8(0x7C))"
  def format_literal(:neg_infinity, {:f, 8}), do: "bitcast[DType.float8_e5m2, 1](UInt8(0xFC))"
  def format_literal(:nan, {:f, 8}), do: "bitcast[DType.float8_e5m2, 1](UInt8(0x7E))"

  def format_literal(val, {:f, 8}) when is_number(val) do
    fval = val * 1.0

    cond do
      fval >= 61440.0 -> "bitcast[DType.float8_e5m2, 1](UInt8(0x7C))"
      fval <= -61440.0 -> "bitcast[DType.float8_e5m2, 1](UInt8(0xFC))"
      true -> "Float32(#{Float.to_string(fval)}).cast[DType.float8_e5m2]()"
    end
  end

  def format_literal(:infinity, {kind, _} = type) when kind in [:f, :bf],
    do: "#{mojo_scalar(type)}(1.0) / #{mojo_scalar(type)}(0.0)"

  def format_literal(:neg_infinity, {kind, _} = type) when kind in [:f, :bf],
    do: "#{mojo_scalar(type)}(-1.0) / #{mojo_scalar(type)}(0.0)"

  def format_literal(:nan, {kind, _} = type) when kind in [:f, :bf],
    do: "#{mojo_scalar(type)}(0.0) / #{mojo_scalar(type)}(0.0)"

  def format_literal(val, {kind, _} = type) when kind in [:f, :bf] and is_number(val) do
    "#{mojo_scalar(type)}(#{Float.to_string(val * 1.0)})"
  end

  def format_literal(val, type) when is_integer(val) do
    "#{mojo_scalar(type)}(#{Integer.to_string(val)})"
  end

  def format_literal(val, type) when is_float(val) do
    "#{mojo_scalar(type)}(#{Integer.to_string(trunc(val))})"
  end

  @spec format_simd_literal(number() | atom(), nx_type(), String.t()) :: String.t()
  def format_simd_literal(val, type, width_var) do
    "SIMD[#{mojo_dtype(type)}, #{width_var}](#{format_literal(val, type)})"
  end
end
