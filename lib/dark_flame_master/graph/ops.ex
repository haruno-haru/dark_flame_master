defmodule DarkFlameMaster.Graph.Ops do
  @moduledoc false

  @unary_ops [
    :negate,
    :abs,
    :exp,
    :expm1,
    :log,
    :log1p,
    :sqrt,
    :rsqrt,
    :cbrt,
    :sin,
    :cos,
    :tan,
    :asin,
    :acos,
    :atan,
    :sinh,
    :cosh,
    :tanh,
    :asinh,
    :acosh,
    :atanh,
    :sigmoid,
    :erf,
    :erfc,
    :erf_inv,
    :ceil,
    :floor,
    :round,
    :sign,
    :is_nan,
    :is_infinity,
    :conjugate,
    :real,
    :imag,
    :bitwise_not,
    :count_leading_zeros,
    :population_count
  ]

  @binary_ops [
    :add,
    :subtract,
    :multiply,
    :divide,
    :pow,
    :atan2,
    :max,
    :min,
    :remainder,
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

  @reduce_ops [:sum, :product, :reduce_max, :reduce_min, :all, :any]
  @arg_reduce_ops [:argmax, :argmin]
  @window_reduce_ops [:window_sum, :window_product, :window_max, :window_min]
  @window_scatter_ops [:window_scatter_max, :window_scatter_min]
  @sort_ops [:sort, :argsort]

  @topk_gpu_types [
    {:f, 32},
    {:f, 16},
    {:bf, 16},
    {:f, 64},
    {:s, 8},
    {:s, 16},
    {:s, 32},
    {:s, 64},
    {:u, 8},
    {:u, 16},
    {:u, 32},
    {:u, 64}
  ]

  @barrier_ops [
    :dot,
    :conv,
    :triangular_solve,
    :fft,
    :ifft,
    :eigh,
    :svd,
    :cholesky,
    :lu,
    :solve,
    :determinant,
    :qr,
    :top_k,
    :quant_quantize,
    :quant_dequantize,
    :quant_matmul,
    :gather_quant_matmul,
    :transpose,
    :slice,
    :put_slice,
    :concatenate,
    :reverse,
    :pad,
    :gather,
    :indexed_add,
    :indexed_put,
    :custom_reduce,
    :custom_window_reduce,
    :cond,
    :while,
    :custom_kernel,
    :io_call,
    :runtime_call,
    :cumulative_scan
    | @reduce_ops ++ @arg_reduce_ops ++ @window_reduce_ops ++ @window_scatter_ops ++ @sort_ops
  ]

  @fast_float_types [{:f, 32}, {:f, 16}, {:bf, 16}]

  @doc false
  def unary_ops, do: @unary_ops

  @doc false
  def binary_ops, do: @binary_ops

  @doc false
  def reduce_ops, do: @reduce_ops

  @doc false
  def arg_reduce_ops, do: @arg_reduce_ops

  @doc false
  def window_reduce_ops, do: @window_reduce_ops

  @doc false
  def window_scatter_ops, do: @window_scatter_ops

  @doc false
  def sort_ops, do: @sort_ops

  @doc false
  def topk_gpu_types, do: @topk_gpu_types

  @doc false
  def barrier_ops, do: @barrier_ops

  @doc false
  def fast_float_types, do: @fast_float_types

  @doc false
  def int_fits_type?(val, {:u, bits}) when is_integer(val),
    do: val >= 0 and val < Bitwise.bsl(1, bits)

  def int_fits_type?(val, {:s, bits}) when is_integer(val) do
    half = Bitwise.bsl(1, bits - 1)
    val >= -half and val < half
  end

  def int_fits_type?(_, _), do: false
end
