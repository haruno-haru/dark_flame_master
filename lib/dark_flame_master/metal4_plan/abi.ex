defmodule DarkFlameMaster.Metal4Plan.ABI do
  @moduledoc false

  import Bitwise

  alias DarkFlameMaster.{SymDim, Types}

  @plan_magic 0x344D4644
  defmacro plan_magic, do: @plan_magic
  @plan_abi 2
  defmacro plan_abi, do: @plan_abi
  @bridge_abi 30
  defmacro bridge_abi, do: @bridge_abi
  @kernel_count 354
  defmacro kernel_count, do: @kernel_count
  @base_kernel_count 325
  defmacro base_kernel_count, do: @base_kernel_count
  @m41_kernel_base 290
  defmacro m41_kernel_base, do: @m41_kernel_base
  @m41_kernel_end 319
  defmacro m41_kernel_end, do: @m41_kernel_end
  @plan_flag_flush 1
  defmacro plan_flag_flush, do: @plan_flag_flush
  @plan_flag_concurrent 2
  defmacro plan_flag_concurrent, do: @plan_flag_concurrent
  @max_args 14
  defmacro max_args, do: @max_args
  @max_params 128
  defmacro max_params, do: @max_params
  @max_cmds 4096
  defmacro max_cmds, do: @max_cmds
  @max_u16 0xFFFF
  defmacro max_u16, do: @max_u16
  @max_u32 0xFFFFFFFF
  defmacro max_u32, do: @max_u32
  @max_i32 0x7FFFFFFF
  defmacro max_i32, do: @max_i32
  @max_u64 0xFFFFFFFFFFFFFFFF
  defmacro max_u64, do: @max_u64

  @space_null 0
  defmacro space_null, do: @space_null
  @space_in 1
  defmacro space_in, do: @space_in
  @space_out 2
  defmacro space_out, do: @space_out
  @space_scratch 3
  defmacro space_scratch, do: @space_scratch

  @arg_read 1
  defmacro arg_read, do: @arg_read
  @arg_write 2
  defmacro arg_write, do: @arg_write
  @arg_rw 3
  defmacro arg_rw, do: @arg_rw

  @flag_skip_if_same_buf 1
  defmacro flag_skip_if_same_buf, do: @flag_skip_if_same_buf
  @flag_null_alias_a_on_inpl 2
  defmacro flag_null_alias_a_on_inpl, do: @flag_null_alias_a_on_inpl

  @no_inplace 0xFFFF
  defmacro no_inplace, do: @no_inplace
  @no_alias 0xFF
  defmacro no_alias, do: @no_alias
  @jit_base 0x8000
  defmacro jit_base, do: @jit_base

  # Kernel IDs matching c_src/dfm_metal4_bridge.h
  @k_qmm_w4_gemv_bf16 0
  defmacro k_qmm_w4_gemv_bf16, do: @k_qmm_w4_gemv_bf16
  @k_qmm_w4_gemv_bf16_inplace 1
  defmacro k_qmm_w4_gemv_bf16_inplace, do: @k_qmm_w4_gemv_bf16_inplace
  @k_qmm_w4_gemv_f16 2
  defmacro k_qmm_w4_gemv_f16, do: @k_qmm_w4_gemv_f16
  @k_qmm_w4_gemv_f16_inplace 3
  defmacro k_qmm_w4_gemv_f16_inplace, do: @k_qmm_w4_gemv_f16_inplace
  @k_qmm_w4_gemv_f32 4
  defmacro k_qmm_w4_gemv_f32, do: @k_qmm_w4_gemv_f32
  @k_qmm_w4_gemv_f32_inplace 5
  defmacro k_qmm_w4_gemv_f32_inplace, do: @k_qmm_w4_gemv_f32_inplace
  @k_qmm_w8_gemv_bf16 6
  defmacro k_qmm_w8_gemv_bf16, do: @k_qmm_w8_gemv_bf16
  @k_qmm_w8_gemv_bf16_inplace 7
  defmacro k_qmm_w8_gemv_bf16_inplace, do: @k_qmm_w8_gemv_bf16_inplace
  @k_qmm_w8_gemv_f16 8
  defmacro k_qmm_w8_gemv_f16, do: @k_qmm_w8_gemv_f16
  @k_qmm_w8_gemv_f16_inplace 9
  defmacro k_qmm_w8_gemv_f16_inplace, do: @k_qmm_w8_gemv_f16_inplace
  @k_qmm_w8_gemv_f32 10
  defmacro k_qmm_w8_gemv_f32, do: @k_qmm_w8_gemv_f32
  @k_qmm_w8_gemv_f32_inplace 11
  defmacro k_qmm_w8_gemv_f32_inplace, do: @k_qmm_w8_gemv_f32_inplace

  @k_qmm_w4_nax_64x64_bf16 12
  defmacro k_qmm_w4_nax_64x64_bf16, do: @k_qmm_w4_nax_64x64_bf16
  @k_qmm_w4_nax_64x64_bf16_inplace 13
  defmacro k_qmm_w4_nax_64x64_bf16_inplace, do: @k_qmm_w4_nax_64x64_bf16_inplace
  @k_qmm_w4_nax_128x64_bf16 14
  defmacro k_qmm_w4_nax_128x64_bf16, do: @k_qmm_w4_nax_128x64_bf16
  @k_qmm_w4_nax_128x64_bf16_inplace 15
  defmacro k_qmm_w4_nax_128x64_bf16_inplace, do: @k_qmm_w4_nax_128x64_bf16_inplace
  @k_qmm_w4_nax_32x64_bf16 16
  defmacro k_qmm_w4_nax_32x64_bf16, do: @k_qmm_w4_nax_32x64_bf16
  @k_qmm_w4_nax_32x64_bf16_inplace 17
  defmacro k_qmm_w4_nax_32x64_bf16_inplace, do: @k_qmm_w4_nax_32x64_bf16_inplace
  @k_qmm_w4_nax_64x64_f16 18
  defmacro k_qmm_w4_nax_64x64_f16, do: @k_qmm_w4_nax_64x64_f16
  @k_qmm_w4_nax_64x64_f16_inplace 19
  defmacro k_qmm_w4_nax_64x64_f16_inplace, do: @k_qmm_w4_nax_64x64_f16_inplace
  @k_qmm_w4_nax_128x64_f16 20
  defmacro k_qmm_w4_nax_128x64_f16, do: @k_qmm_w4_nax_128x64_f16
  @k_qmm_w4_nax_128x64_f16_inplace 21
  defmacro k_qmm_w4_nax_128x64_f16_inplace, do: @k_qmm_w4_nax_128x64_f16_inplace
  @k_qmm_w4_nax_32x64_f16 22
  defmacro k_qmm_w4_nax_32x64_f16, do: @k_qmm_w4_nax_32x64_f16
  @k_qmm_w4_nax_32x64_f16_inplace 23
  defmacro k_qmm_w4_nax_32x64_f16_inplace, do: @k_qmm_w4_nax_32x64_f16_inplace
  @k_qmm_w8_nax_64x64_bf16 24
  defmacro k_qmm_w8_nax_64x64_bf16, do: @k_qmm_w8_nax_64x64_bf16
  @k_qmm_w8_nax_64x64_bf16_inplace 25
  defmacro k_qmm_w8_nax_64x64_bf16_inplace, do: @k_qmm_w8_nax_64x64_bf16_inplace
  @k_qmm_w8_nax_64x64_f16 26
  defmacro k_qmm_w8_nax_64x64_f16, do: @k_qmm_w8_nax_64x64_f16
  @k_qmm_w8_nax_64x64_f16_inplace 27
  defmacro k_qmm_w8_nax_64x64_f16_inplace, do: @k_qmm_w8_nax_64x64_f16_inplace
  @k_qmm_w4_nax_32x64_f32 28
  defmacro k_qmm_w4_nax_32x64_f32, do: @k_qmm_w4_nax_32x64_f32
  @k_qmm_w4_nax_32x64_f32_inplace 29
  defmacro k_qmm_w4_nax_32x64_f32_inplace, do: @k_qmm_w4_nax_32x64_f32_inplace
  @k_qmm_w8_nax_32x64_f32 30
  defmacro k_qmm_w8_nax_32x64_f32, do: @k_qmm_w8_nax_32x64_f32
  @k_qmm_w8_nax_32x64_f32_inplace 31
  defmacro k_qmm_w8_nax_32x64_f32_inplace, do: @k_qmm_w8_nax_32x64_f32_inplace

  @k_gemm_nt_bf16 32
  defmacro k_gemm_nt_bf16, do: @k_gemm_nt_bf16
  @k_gemm_nt_bf16_inplace 33
  defmacro k_gemm_nt_bf16_inplace, do: @k_gemm_nt_bf16_inplace
  @k_gemm_nn_bf16 34
  defmacro k_gemm_nn_bf16, do: @k_gemm_nn_bf16
  @k_gemm_nn_bf16_inplace 35
  defmacro k_gemm_nn_bf16_inplace, do: @k_gemm_nn_bf16_inplace
  @k_gemm_nt_f16 36
  defmacro k_gemm_nt_f16, do: @k_gemm_nt_f16
  @k_gemm_nt_f16_inplace 37
  defmacro k_gemm_nt_f16_inplace, do: @k_gemm_nt_f16_inplace
  @k_gemm_nn_f16 38
  defmacro k_gemm_nn_f16, do: @k_gemm_nn_f16
  @k_gemm_nn_f16_inplace 39
  defmacro k_gemm_nn_f16_inplace, do: @k_gemm_nn_f16_inplace
  @k_gemm_nt_f32 40
  defmacro k_gemm_nt_f32, do: @k_gemm_nt_f32
  @k_gemm_nt_f32_inplace 41
  defmacro k_gemm_nt_f32_inplace, do: @k_gemm_nt_f32_inplace
  @k_gemm_nn_f32 42
  defmacro k_gemm_nn_f32, do: @k_gemm_nn_f32
  @k_gemm_nn_f32_inplace 43
  defmacro k_gemm_nn_f32_inplace, do: @k_gemm_nn_f32_inplace

  @k_rms_norm_bf16 44
  defmacro k_rms_norm_bf16, do: @k_rms_norm_bf16
  @k_rms_norm_f16 45
  defmacro k_rms_norm_f16, do: @k_rms_norm_f16
  @k_rms_norm_f32 46
  defmacro k_rms_norm_f32, do: @k_rms_norm_f32
  @k_qkv_post_bf16 47
  defmacro k_qkv_post_bf16, do: @k_qkv_post_bf16
  @k_qkv_post_f16 48
  defmacro k_qkv_post_f16, do: @k_qkv_post_f16
  @k_qkv_post_f32 49
  defmacro k_qkv_post_f32, do: @k_qkv_post_f32
  @k_flash_decode_split_bf16 50
  defmacro k_flash_decode_split_bf16, do: @k_flash_decode_split_bf16
  @k_flash_decode_split_f16 51
  defmacro k_flash_decode_split_f16, do: @k_flash_decode_split_f16
  @k_flash_decode_split_f32 52
  defmacro k_flash_decode_split_f32, do: @k_flash_decode_split_f32
  @k_flash_decode_combine_bf16 53
  defmacro k_flash_decode_combine_bf16, do: @k_flash_decode_combine_bf16
  @k_flash_decode_combine_f16 54
  defmacro k_flash_decode_combine_f16, do: @k_flash_decode_combine_f16
  @k_flash_decode_combine_f32 55
  defmacro k_flash_decode_combine_f32, do: @k_flash_decode_combine_f32
  @k_flash_prefill_d64_bf16 56
  defmacro k_flash_prefill_d64_bf16, do: @k_flash_prefill_d64_bf16
  @k_flash_prefill_d128_bf16 57
  defmacro k_flash_prefill_d128_bf16, do: @k_flash_prefill_d128_bf16
  @k_flash_prefill_d64_f16 58
  defmacro k_flash_prefill_d64_f16, do: @k_flash_prefill_d64_f16
  @k_flash_prefill_d128_f16 59
  defmacro k_flash_prefill_d128_f16, do: @k_flash_prefill_d128_f16
  @k_flash_prefill_d64_f32 60
  defmacro k_flash_prefill_d64_f32, do: @k_flash_prefill_d64_f32
  @k_flash_prefill_d128_f32 61
  defmacro k_flash_prefill_d128_f32, do: @k_flash_prefill_d128_f32

  @k_split_swiglu_bf16 62
  defmacro k_split_swiglu_bf16, do: @k_split_swiglu_bf16
  @k_split_swiglu_f16 63
  defmacro k_split_swiglu_f16, do: @k_split_swiglu_f16
  @k_split_swiglu_f32 64
  defmacro k_split_swiglu_f32, do: @k_split_swiglu_f32
  @k_quant_dequant_bf16 65
  defmacro k_quant_dequant_bf16, do: @k_quant_dequant_bf16
  @k_quant_dequant_f16 66
  defmacro k_quant_dequant_f16, do: @k_quant_dequant_f16
  @k_quant_dequant_f32 67
  defmacro k_quant_dequant_f32, do: @k_quant_dequant_f32
  @k_gather_1d 68
  defmacro k_gather_1d, do: @k_gather_1d
  @k_copy_bytes 69
  defmacro k_copy_bytes, do: @k_copy_bytes
  @k_slice_nd 70
  defmacro k_slice_nd, do: @k_slice_nd
  @k_put_slice_nd 71
  defmacro k_put_slice_nd, do: @k_put_slice_nd
  @k_iota_s64 72
  defmacro k_iota_s64, do: @k_iota_s64
  @k_iota_le_mask_u8 73
  defmacro k_iota_le_mask_u8, do: @k_iota_le_mask_u8
  @k_elem_binary_bf16 74
  defmacro k_elem_binary_bf16, do: @k_elem_binary_bf16
  @k_elem_binary_f16 75
  defmacro k_elem_binary_f16, do: @k_elem_binary_f16
  @k_elem_binary_f32 76
  defmacro k_elem_binary_f32, do: @k_elem_binary_f32
  @k_elem_unary_bf16 77
  defmacro k_elem_unary_bf16, do: @k_elem_unary_bf16
  @k_elem_unary_f16 78
  defmacro k_elem_unary_f16, do: @k_elem_unary_f16
  @k_elem_unary_f32 79
  defmacro k_elem_unary_f32, do: @k_elem_unary_f32
  @k_cast 80
  defmacro k_cast, do: @k_cast
  @k_arg_reduce 81
  defmacro k_arg_reduce, do: @k_arg_reduce

  @k_rms_norm_bf16_inplace 82
  defmacro k_rms_norm_bf16_inplace, do: @k_rms_norm_bf16_inplace
  @k_rms_norm_f16_inplace 83
  defmacro k_rms_norm_f16_inplace, do: @k_rms_norm_f16_inplace
  @k_rms_norm_f32_inplace 84
  defmacro k_rms_norm_f32_inplace, do: @k_rms_norm_f32_inplace
  @k_elem_binary_bf16_inplace 85
  defmacro k_elem_binary_bf16_inplace, do: @k_elem_binary_bf16_inplace
  @k_elem_binary_f16_inplace 86
  defmacro k_elem_binary_f16_inplace, do: @k_elem_binary_f16_inplace
  @k_elem_binary_f32_inplace 87
  defmacro k_elem_binary_f32_inplace, do: @k_elem_binary_f32_inplace
  @k_elem_unary_bf16_inplace 88
  defmacro k_elem_unary_bf16_inplace, do: @k_elem_unary_bf16_inplace
  @k_elem_unary_f16_inplace 89
  defmacro k_elem_unary_f16_inplace, do: @k_elem_unary_f16_inplace
  @k_elem_unary_f32_inplace 90
  defmacro k_elem_unary_f32_inplace, do: @k_elem_unary_f32_inplace

  @k_qmm_w4_nax_staged64_bf16 91
  defmacro k_qmm_w4_nax_staged64_bf16, do: @k_qmm_w4_nax_staged64_bf16
  @k_qmm_w4_nax_staged64_bf16_inplace 92
  defmacro k_qmm_w4_nax_staged64_bf16_inplace, do: @k_qmm_w4_nax_staged64_bf16_inplace
  @k_qmm_w4_nax_staged64_f16 93
  defmacro k_qmm_w4_nax_staged64_f16, do: @k_qmm_w4_nax_staged64_f16
  @k_qmm_w4_nax_staged64_f16_inplace 94
  defmacro k_qmm_w4_nax_staged64_f16_inplace, do: @k_qmm_w4_nax_staged64_f16_inplace
  @k_arg_reduce_part 95
  defmacro k_arg_reduce_part, do: @k_arg_reduce_part
  @k_arg_reduce_final 96
  defmacro k_arg_reduce_final, do: @k_arg_reduce_final
  @k_qmm_w4_gemv_g64_bf16 97
  defmacro k_qmm_w4_gemv_g64_bf16, do: @k_qmm_w4_gemv_g64_bf16
  @k_qmm_w4_gemv_g64_bf16_inplace 98
  defmacro k_qmm_w4_gemv_g64_bf16_inplace, do: @k_qmm_w4_gemv_g64_bf16_inplace
  @k_qmm_w4_gemv_g64_f16 99
  defmacro k_qmm_w4_gemv_g64_f16, do: @k_qmm_w4_gemv_g64_f16
  @k_qmm_w4_gemv_g64_f16_inplace 100
  defmacro k_qmm_w4_gemv_g64_f16_inplace, do: @k_qmm_w4_gemv_g64_f16_inplace
  @k_qmm_w4_gemv_g64x2_bf16 101
  defmacro k_qmm_w4_gemv_g64x2_bf16, do: @k_qmm_w4_gemv_g64x2_bf16
  @k_qmm_w4_gemv_g64x2_bf16_inplace 102
  defmacro k_qmm_w4_gemv_g64x2_bf16_inplace, do: @k_qmm_w4_gemv_g64x2_bf16_inplace
  @k_qmm_w4_gemv_g64x2_f16 103
  defmacro k_qmm_w4_gemv_g64x2_f16, do: @k_qmm_w4_gemv_g64x2_f16
  @k_qmm_w4_gemv_g64x2_f16_inplace 104
  defmacro k_qmm_w4_gemv_g64x2_f16_inplace, do: @k_qmm_w4_gemv_g64x2_f16_inplace
  @k_qmm_w4_gemv_g64_rms_bf16 105
  defmacro k_qmm_w4_gemv_g64_rms_bf16, do: @k_qmm_w4_gemv_g64_rms_bf16
  @k_qmm_w4_gemv_g64_rms_f16 106
  defmacro k_qmm_w4_gemv_g64_rms_f16, do: @k_qmm_w4_gemv_g64_rms_f16
  @k_qmm_w4_gemv_g64_swiglu_bf16 107
  defmacro k_qmm_w4_gemv_g64_swiglu_bf16, do: @k_qmm_w4_gemv_g64_swiglu_bf16
  @k_qmm_w4_gemv_g64_swiglu_f16 108
  defmacro k_qmm_w4_gemv_g64_swiglu_f16, do: @k_qmm_w4_gemv_g64_swiglu_f16
  @k_qmm_w4_gemv_g64_rms_swiglu_bf16 109
  defmacro k_qmm_w4_gemv_g64_rms_swiglu_bf16, do: @k_qmm_w4_gemv_g64_rms_swiglu_bf16
  @k_qmm_w4_gemv_g64_rms_swiglu_f16 110
  defmacro k_qmm_w4_gemv_g64_rms_swiglu_f16, do: @k_qmm_w4_gemv_g64_rms_swiglu_f16
  @k_causal_depthwise_conv1d_bf16 111
  defmacro k_causal_depthwise_conv1d_bf16, do: @k_causal_depthwise_conv1d_bf16
  @k_causal_depthwise_conv1d_f16 112
  defmacro k_causal_depthwise_conv1d_f16, do: @k_causal_depthwise_conv1d_f16
  @k_causal_depthwise_conv1d_f32 113
  defmacro k_causal_depthwise_conv1d_f32, do: @k_causal_depthwise_conv1d_f32
  @k_rms_norm_ex_bf16 114
  defmacro k_rms_norm_ex_bf16, do: @k_rms_norm_ex_bf16
  @k_rms_norm_ex_bf16_inplace 115
  defmacro k_rms_norm_ex_bf16_inplace, do: @k_rms_norm_ex_bf16_inplace
  @k_rms_norm_ex_f16 116
  defmacro k_rms_norm_ex_f16, do: @k_rms_norm_ex_f16
  @k_rms_norm_ex_f16_inplace 117
  defmacro k_rms_norm_ex_f16_inplace, do: @k_rms_norm_ex_f16_inplace
  @k_rms_norm_ex_f32 118
  defmacro k_rms_norm_ex_f32, do: @k_rms_norm_ex_f32
  @k_rms_norm_ex_f32_inplace 119
  defmacro k_rms_norm_ex_f32_inplace, do: @k_rms_norm_ex_f32_inplace
  @k_gated_delta_step_bf16 120
  defmacro k_gated_delta_step_bf16, do: @k_gated_delta_step_bf16
  @k_gated_delta_step_f16 121
  defmacro k_gated_delta_step_f16, do: @k_gated_delta_step_f16
  @k_gated_delta_step_f32 122
  defmacro k_gated_delta_step_f32, do: @k_gated_delta_step_f32
  @k_gated_delta_packed_bf16 123
  defmacro k_gated_delta_packed_bf16, do: @k_gated_delta_packed_bf16
  @k_gated_delta_packed_f16 124
  defmacro k_gated_delta_packed_f16, do: @k_gated_delta_packed_f16
  @k_gated_delta_packed_f32 125
  defmacro k_gated_delta_packed_f32, do: @k_gated_delta_packed_f32
  @k_qmm_w4_gemv_shortk8_bf16 126
  defmacro k_qmm_w4_gemv_shortk8_bf16, do: @k_qmm_w4_gemv_shortk8_bf16
  @k_qmm_w4_gemv_shortk8_bf16_inplace 127
  defmacro k_qmm_w4_gemv_shortk8_bf16_inplace, do: @k_qmm_w4_gemv_shortk8_bf16_inplace
  @k_qmm_w4_gemv_shortk8_f16 128
  defmacro k_qmm_w4_gemv_shortk8_f16, do: @k_qmm_w4_gemv_shortk8_f16
  @k_qmm_w4_gemv_shortk8_f16_inplace 129
  defmacro k_qmm_w4_gemv_shortk8_f16_inplace, do: @k_qmm_w4_gemv_shortk8_f16_inplace
  @k_qmm_w4_gemv_shortk16_bf16 130
  defmacro k_qmm_w4_gemv_shortk16_bf16, do: @k_qmm_w4_gemv_shortk16_bf16
  @k_qmm_w4_gemv_shortk16_bf16_inplace 131
  defmacro k_qmm_w4_gemv_shortk16_bf16_inplace, do: @k_qmm_w4_gemv_shortk16_bf16_inplace
  @k_qmm_w4_gemv_shortk16_f16 132
  defmacro k_qmm_w4_gemv_shortk16_f16, do: @k_qmm_w4_gemv_shortk16_f16
  @k_qmm_w4_gemv_shortk16_f16_inplace 133
  defmacro k_qmm_w4_gemv_shortk16_f16_inplace, do: @k_qmm_w4_gemv_shortk16_f16_inplace
  @k_quant_gather_w4_bf16 134
  defmacro k_quant_gather_w4_bf16, do: @k_quant_gather_w4_bf16
  @k_quant_gather_w4_f16 135
  defmacro k_quant_gather_w4_f16, do: @k_quant_gather_w4_f16
  @k_top_k_norm_f32 136
  defmacro k_top_k_norm_f32, do: @k_top_k_norm_f32
  @k_top_k_norm_bf16 137
  defmacro k_top_k_norm_bf16, do: @k_top_k_norm_bf16
  @k_top_k_norm_f16 138
  defmacro k_top_k_norm_f16, do: @k_top_k_norm_f16
  @k_bf16_gemv_f32 139
  defmacro k_bf16_gemv_f32, do: @k_bf16_gemv_f32
  @k_bf16_gemm_f32 140
  defmacro k_bf16_gemm_f32, do: @k_bf16_gemm_f32
  @k_weighted_combine_bf16 141
  defmacro k_weighted_combine_bf16, do: @k_weighted_combine_bf16
  @k_weighted_combine_bf16_inplace 142
  defmacro k_weighted_combine_bf16_inplace, do: @k_weighted_combine_bf16_inplace
  @k_weighted_combine_f16 143
  defmacro k_weighted_combine_f16, do: @k_weighted_combine_f16
  @k_weighted_combine_f16_inplace 144
  defmacro k_weighted_combine_f16_inplace, do: @k_weighted_combine_f16_inplace
  @k_weighted_combine_f32 145
  defmacro k_weighted_combine_f32, do: @k_weighted_combine_f32
  @k_weighted_combine_f32_inplace 146
  defmacro k_weighted_combine_f32_inplace, do: @k_weighted_combine_f32_inplace
  @k_gather_qmm_w4g64_dec_bf16 147
  defmacro k_gather_qmm_w4g64_dec_bf16, do: @k_gather_qmm_w4g64_dec_bf16
  @k_gather_qmm_w4g64_dec_f16 148
  defmacro k_gather_qmm_w4g64_dec_f16, do: @k_gather_qmm_w4g64_dec_f16
  @k_gather_qmm_w4g64_glu_bf16 149
  defmacro k_gather_qmm_w4g64_glu_bf16, do: @k_gather_qmm_w4g64_glu_bf16
  @k_gather_qmm_w4g64_glu_f16 150
  defmacro k_gather_qmm_w4g64_glu_f16, do: @k_gather_qmm_w4g64_glu_f16
  @k_gather_qmm_w4g64_combine_bf16 151
  defmacro k_gather_qmm_w4g64_combine_bf16, do: @k_gather_qmm_w4g64_combine_bf16
  @k_gather_qmm_w4g64_combine_bf16_inplace 152
  defmacro k_gather_qmm_w4g64_combine_bf16_inplace, do: @k_gather_qmm_w4g64_combine_bf16_inplace
  @k_gather_qmm_w4g64_combine_f16 153
  defmacro k_gather_qmm_w4g64_combine_f16, do: @k_gather_qmm_w4g64_combine_f16
  @k_gather_qmm_w4g64_combine_f16_inplace 154
  defmacro k_gather_qmm_w4g64_combine_f16_inplace, do: @k_gather_qmm_w4g64_combine_f16_inplace
  @k_moe_route_plan 155
  defmacro k_moe_route_plan, do: @k_moe_route_plan
  @k_gather_qmm_w4g64_expert_bf16 156
  defmacro k_gather_qmm_w4g64_expert_bf16, do: @k_gather_qmm_w4g64_expert_bf16
  @k_gather_qmm_w4g64_expert_f16 157
  defmacro k_gather_qmm_w4g64_expert_f16, do: @k_gather_qmm_w4g64_expert_f16
  @k_qkv_post_ex_bf16 158
  defmacro k_qkv_post_ex_bf16, do: @k_qkv_post_ex_bf16
  @k_qkv_post_ex_f16 159
  defmacro k_qkv_post_ex_f16, do: @k_qkv_post_ex_f16
  @k_qkv_post_ex_f32 160
  defmacro k_qkv_post_ex_f32, do: @k_qkv_post_ex_f32
  @k_flash_decode_gqa_bf16 161
  defmacro k_flash_decode_gqa_bf16, do: @k_flash_decode_gqa_bf16
  @k_flash_decode_gqa_f16 162
  defmacro k_flash_decode_gqa_f16, do: @k_flash_decode_gqa_f16
  @k_flash_decode_gqa_f32 163
  defmacro k_flash_decode_gqa_f32, do: @k_flash_decode_gqa_f32
  @k_flash_decode_gqa_combine_bf16 164
  defmacro k_flash_decode_gqa_combine_bf16, do: @k_flash_decode_gqa_combine_bf16
  @k_flash_decode_gqa_combine_f16 165
  defmacro k_flash_decode_gqa_combine_f16, do: @k_flash_decode_gqa_combine_f16
  @k_flash_decode_gqa_combine_f32 166
  defmacro k_flash_decode_gqa_combine_f32, do: @k_flash_decode_gqa_combine_f32
  @k_flash_prefill_d256_bf16 167
  defmacro k_flash_prefill_d256_bf16, do: @k_flash_prefill_d256_bf16
  @k_flash_prefill_d256_f16 168
  defmacro k_flash_prefill_d256_f16, do: @k_flash_prefill_d256_f16
  @k_key_compress_append_bf16 169
  defmacro k_key_compress_append_bf16, do: @k_key_compress_append_bf16
  @k_key_compress_append_f16 170
  defmacro k_key_compress_append_f16, do: @k_key_compress_append_f16
  @k_key_compress_append_f32 171
  defmacro k_key_compress_append_f32, do: @k_key_compress_append_f32
  @k_block_score_relu_bf16 172
  defmacro k_block_score_relu_bf16, do: @k_block_score_relu_bf16
  @k_block_score_relu_f16 173
  defmacro k_block_score_relu_f16, do: @k_block_score_relu_f16
  @k_block_score_relu_f32 174
  defmacro k_block_score_relu_f32, do: @k_block_score_relu_f32
  @k_topk_select_large_f32 175
  defmacro k_topk_select_large_f32, do: @k_topk_select_large_f32
  @k_qmm_w4_gemv_shortk8_gmix_bf16 176
  defmacro k_qmm_w4_gemv_shortk8_gmix_bf16, do: @k_qmm_w4_gemv_shortk8_gmix_bf16
  @k_qmm_w4_gemv_shortk8_gmix_f16 177
  defmacro k_qmm_w4_gemv_shortk8_gmix_f16, do: @k_qmm_w4_gemv_shortk8_gmix_f16
  @k_gated_group_mean_bf16 178
  defmacro k_gated_group_mean_bf16, do: @k_gated_group_mean_bf16
  @k_gated_group_mean_f16 179
  defmacro k_gated_group_mean_f16, do: @k_gated_group_mean_f16
  @k_gated_group_mean_f32 180
  defmacro k_gated_group_mean_f32, do: @k_gated_group_mean_f32
  @k_bcast_gated_add_bf16 181
  defmacro k_bcast_gated_add_bf16, do: @k_bcast_gated_add_bf16
  @k_bcast_gated_add_bf16_inplace 182
  defmacro k_bcast_gated_add_bf16_inplace, do: @k_bcast_gated_add_bf16_inplace
  @k_bcast_gated_add_f16 183
  defmacro k_bcast_gated_add_f16, do: @k_bcast_gated_add_f16
  @k_bcast_gated_add_f16_inplace 184
  defmacro k_bcast_gated_add_f16_inplace, do: @k_bcast_gated_add_f16_inplace
  @k_bcast_gated_add_f32 185
  defmacro k_bcast_gated_add_f32, do: @k_bcast_gated_add_f32
  @k_bcast_gated_add_f32_inplace 186
  defmacro k_bcast_gated_add_f32_inplace, do: @k_bcast_gated_add_f32_inplace
  @k_qmm_w4_nax_staged64_part_bf16 187
  defmacro k_qmm_w4_nax_staged64_part_bf16, do: @k_qmm_w4_nax_staged64_part_bf16
  @k_qmm_w4_nax_staged64_part_f16 188
  defmacro k_qmm_w4_nax_staged64_part_f16, do: @k_qmm_w4_nax_staged64_part_f16
  @k_splitk_reduce_bf16 189
  defmacro k_splitk_reduce_bf16, do: @k_splitk_reduce_bf16
  @k_splitk_reduce_bf16_inplace 190
  defmacro k_splitk_reduce_bf16_inplace, do: @k_splitk_reduce_bf16_inplace
  @k_splitk_reduce_f16 191
  defmacro k_splitk_reduce_f16, do: @k_splitk_reduce_f16
  @k_splitk_reduce_f16_inplace 192
  defmacro k_splitk_reduce_f16_inplace, do: @k_splitk_reduce_f16_inplace
  @k_bcast_gated_add_rms_norm_bf16 193
  defmacro k_bcast_gated_add_rms_norm_bf16, do: @k_bcast_gated_add_rms_norm_bf16
  @k_bcast_gated_add_rms_norm_bf16_inplace 194
  defmacro k_bcast_gated_add_rms_norm_bf16_inplace, do: @k_bcast_gated_add_rms_norm_bf16_inplace
  @k_bcast_gated_add_rms_norm_f16 195
  defmacro k_bcast_gated_add_rms_norm_f16, do: @k_bcast_gated_add_rms_norm_f16
  @k_bcast_gated_add_rms_norm_f16_inplace 196
  defmacro k_bcast_gated_add_rms_norm_f16_inplace, do: @k_bcast_gated_add_rms_norm_f16_inplace
  @k_bcast_gated_add_rms_norm_f32 197
  defmacro k_bcast_gated_add_rms_norm_f32, do: @k_bcast_gated_add_rms_norm_f32
  @k_bcast_gated_add_rms_norm_f32_inplace 198
  defmacro k_bcast_gated_add_rms_norm_f32_inplace, do: @k_bcast_gated_add_rms_norm_f32_inplace
  @k_gated_delta_step_norm_bf16 199
  defmacro k_gated_delta_step_norm_bf16, do: @k_gated_delta_step_norm_bf16
  @k_gated_delta_step_norm_f16 200
  defmacro k_gated_delta_step_norm_f16, do: @k_gated_delta_step_norm_f16
  @k_gated_delta_step_norm_f32 201
  defmacro k_gated_delta_step_norm_f32, do: @k_gated_delta_step_norm_f32
  @k_qmm_w4_gemv_g64_narrow_bf16 202
  defmacro k_qmm_w4_gemv_g64_narrow_bf16, do: @k_qmm_w4_gemv_g64_narrow_bf16
  @k_qmm_w4_gemv_g64_narrow_f16 203
  defmacro k_qmm_w4_gemv_g64_narrow_f16, do: @k_qmm_w4_gemv_g64_narrow_f16
  @k_qmm_w4_gemv_g64_swiglu_aux_bf16 204
  defmacro k_qmm_w4_gemv_g64_swiglu_aux_bf16, do: @k_qmm_w4_gemv_g64_swiglu_aux_bf16
  @k_qmm_w4_gemv_g64_swiglu_aux_f16 205
  defmacro k_qmm_w4_gemv_g64_swiglu_aux_f16, do: @k_qmm_w4_gemv_g64_swiglu_aux_f16
  @k_kv_compact_path_bf16 206
  defmacro k_kv_compact_path_bf16, do: @k_kv_compact_path_bf16
  @k_kv_compact_path_f16 207
  defmacro k_kv_compact_path_f16, do: @k_kv_compact_path_f16
  @k_kv_compact_path_f32 208
  defmacro k_kv_compact_path_f32, do: @k_kv_compact_path_f32
  @k_gated_delta_verify_tree_bf16 209
  defmacro k_gated_delta_verify_tree_bf16, do: @k_gated_delta_verify_tree_bf16
  @k_gated_delta_verify_tree_f16 210
  defmacro k_gated_delta_verify_tree_f16, do: @k_gated_delta_verify_tree_f16
  @k_gated_delta_verify_tree_f32 211
  defmacro k_gated_delta_verify_tree_f32, do: @k_gated_delta_verify_tree_f32
  @k_gated_delta_commit_path_bf16 212
  defmacro k_gated_delta_commit_path_bf16, do: @k_gated_delta_commit_path_bf16
  @k_gated_delta_commit_path_f16 213
  defmacro k_gated_delta_commit_path_f16, do: @k_gated_delta_commit_path_f16
  @k_gated_delta_commit_path_f32 214
  defmacro k_gated_delta_commit_path_f32, do: @k_gated_delta_commit_path_f32
  @k_gather_qmm_w4g64_expert_glu_bf16 215
  defmacro k_gather_qmm_w4g64_expert_glu_bf16, do: @k_gather_qmm_w4g64_expert_glu_bf16
  @k_gather_qmm_w4g64_expert_glu_f16 216
  defmacro k_gather_qmm_w4g64_expert_glu_f16, do: @k_gather_qmm_w4g64_expert_glu_f16
  @k_top_k_radix_zero 217
  defmacro k_top_k_radix_zero, do: @k_top_k_radix_zero
  @k_top_k_radix_hist 218
  defmacro k_top_k_radix_hist, do: @k_top_k_radix_hist
  @k_top_k_radix_compact 219
  defmacro k_top_k_radix_compact, do: @k_top_k_radix_compact
  @k_top_k_radix_sort 220
  defmacro k_top_k_radix_sort, do: @k_top_k_radix_sort
  @k_qmm_mxfp4_gemv_bf16 221
  defmacro k_qmm_mxfp4_gemv_bf16, do: @k_qmm_mxfp4_gemv_bf16
  @k_qmm_mxfp4_gemv_bf16_inplace 222
  defmacro k_qmm_mxfp4_gemv_bf16_inplace, do: @k_qmm_mxfp4_gemv_bf16_inplace
  @k_qmm_mxfp4_gemv_f16 223
  defmacro k_qmm_mxfp4_gemv_f16, do: @k_qmm_mxfp4_gemv_f16
  @k_qmm_mxfp4_gemv_f16_inplace 224
  defmacro k_qmm_mxfp4_gemv_f16_inplace, do: @k_qmm_mxfp4_gemv_f16_inplace
  @k_qmm_mxfp4_gemv_f32 225
  defmacro k_qmm_mxfp4_gemv_f32, do: @k_qmm_mxfp4_gemv_f32
  @k_qmm_mxfp4_gemv_f32_inplace 226
  defmacro k_qmm_mxfp4_gemv_f32_inplace, do: @k_qmm_mxfp4_gemv_f32_inplace
  @k_qmm_mxfp4_nax_bf16 227
  defmacro k_qmm_mxfp4_nax_bf16, do: @k_qmm_mxfp4_nax_bf16
  @k_qmm_mxfp4_nax_bf16_inplace 228
  defmacro k_qmm_mxfp4_nax_bf16_inplace, do: @k_qmm_mxfp4_nax_bf16_inplace
  @k_qmm_mxfp4_nax_f16 229
  defmacro k_qmm_mxfp4_nax_f16, do: @k_qmm_mxfp4_nax_f16
  @k_qmm_mxfp4_nax_f16_inplace 230
  defmacro k_qmm_mxfp4_nax_f16_inplace, do: @k_qmm_mxfp4_nax_f16_inplace
  @k_qmm_mxfp4_nax_f32 231
  defmacro k_qmm_mxfp4_nax_f32, do: @k_qmm_mxfp4_nax_f32
  @k_qmm_mxfp4_nax_f32_inplace 232
  defmacro k_qmm_mxfp4_nax_f32_inplace, do: @k_qmm_mxfp4_nax_f32_inplace
  @k_quant_dequant_mxfp4_bf16 233
  defmacro k_quant_dequant_mxfp4_bf16, do: @k_quant_dequant_mxfp4_bf16
  @k_quant_dequant_mxfp4_f16 234
  defmacro k_quant_dequant_mxfp4_f16, do: @k_quant_dequant_mxfp4_f16
  @k_quant_dequant_mxfp4_f32 235
  defmacro k_quant_dequant_mxfp4_f32, do: @k_quant_dequant_mxfp4_f32
  @k_gemm_nt_bf16_64x128 236
  defmacro k_gemm_nt_bf16_64x128, do: @k_gemm_nt_bf16_64x128
  @k_gemm_nt_bf16_64x128_inplace 237
  defmacro k_gemm_nt_bf16_64x128_inplace, do: @k_gemm_nt_bf16_64x128_inplace
  @k_gemm_nn_bf16_64x128 238
  defmacro k_gemm_nn_bf16_64x128, do: @k_gemm_nn_bf16_64x128
  @k_gemm_nn_bf16_64x128_inplace 239
  defmacro k_gemm_nn_bf16_64x128_inplace, do: @k_gemm_nn_bf16_64x128_inplace
  @k_gemm_nt_f16_64x128 240
  defmacro k_gemm_nt_f16_64x128, do: @k_gemm_nt_f16_64x128
  @k_gemm_nt_f16_64x128_inplace 241
  defmacro k_gemm_nt_f16_64x128_inplace, do: @k_gemm_nt_f16_64x128_inplace
  @k_gemm_nn_f16_64x128 242
  defmacro k_gemm_nn_f16_64x128, do: @k_gemm_nn_f16_64x128
  @k_gemm_nn_f16_64x128_inplace 243
  defmacro k_gemm_nn_f16_64x128_inplace, do: @k_gemm_nn_f16_64x128_inplace
  @k_gather_qmm_w4g64_combine_shared_bf16 244
  defmacro k_gather_qmm_w4g64_combine_shared_bf16, do: @k_gather_qmm_w4g64_combine_shared_bf16
  @k_gather_qmm_w4g64_combine_shared_bf16_inplace 245

  defmacro k_gather_qmm_w4g64_combine_shared_bf16_inplace,
    do: @k_gather_qmm_w4g64_combine_shared_bf16_inplace

  @k_gather_qmm_w4g64_combine_shared_f16 246
  defmacro k_gather_qmm_w4g64_combine_shared_f16, do: @k_gather_qmm_w4g64_combine_shared_f16
  @k_gather_qmm_w4g64_combine_shared_f16_inplace 247

  defmacro k_gather_qmm_w4g64_combine_shared_f16_inplace,
    do: @k_gather_qmm_w4g64_combine_shared_f16_inplace

  @k_qmm_w3_gemv_bf16 248
  defmacro k_qmm_w3_gemv_bf16, do: @k_qmm_w3_gemv_bf16
  @k_qmm_w3_gemv_bf16_inplace 249
  defmacro k_qmm_w3_gemv_bf16_inplace, do: @k_qmm_w3_gemv_bf16_inplace
  @k_qmm_w3_gemv_f16 250
  defmacro k_qmm_w3_gemv_f16, do: @k_qmm_w3_gemv_f16
  @k_qmm_w3_gemv_f16_inplace 251
  defmacro k_qmm_w3_gemv_f16_inplace, do: @k_qmm_w3_gemv_f16_inplace
  @k_qmm_w3_gemv_f32 252
  defmacro k_qmm_w3_gemv_f32, do: @k_qmm_w3_gemv_f32
  @k_qmm_w3_gemv_f32_inplace 253
  defmacro k_qmm_w3_gemv_f32_inplace, do: @k_qmm_w3_gemv_f32_inplace
  @k_qmm_w6_gemv_bf16 254
  defmacro k_qmm_w6_gemv_bf16, do: @k_qmm_w6_gemv_bf16
  @k_qmm_w6_gemv_bf16_inplace 255
  defmacro k_qmm_w6_gemv_bf16_inplace, do: @k_qmm_w6_gemv_bf16_inplace
  @k_qmm_w6_gemv_f16 256
  defmacro k_qmm_w6_gemv_f16, do: @k_qmm_w6_gemv_f16
  @k_qmm_w6_gemv_f16_inplace 257
  defmacro k_qmm_w6_gemv_f16_inplace, do: @k_qmm_w6_gemv_f16_inplace
  @k_qmm_w6_gemv_f32 258
  defmacro k_qmm_w6_gemv_f32, do: @k_qmm_w6_gemv_f32
  @k_qmm_w6_gemv_f32_inplace 259
  defmacro k_qmm_w6_gemv_f32_inplace, do: @k_qmm_w6_gemv_f32_inplace
  @k_qmm_w3_nax_bf16 260
  defmacro k_qmm_w3_nax_bf16, do: @k_qmm_w3_nax_bf16
  @k_qmm_w3_nax_bf16_inplace 261
  defmacro k_qmm_w3_nax_bf16_inplace, do: @k_qmm_w3_nax_bf16_inplace
  @k_qmm_w3_nax_f16 262
  defmacro k_qmm_w3_nax_f16, do: @k_qmm_w3_nax_f16
  @k_qmm_w3_nax_f16_inplace 263
  defmacro k_qmm_w3_nax_f16_inplace, do: @k_qmm_w3_nax_f16_inplace
  @k_qmm_w3_nax_f32 264
  defmacro k_qmm_w3_nax_f32, do: @k_qmm_w3_nax_f32
  @k_qmm_w3_nax_f32_inplace 265
  defmacro k_qmm_w3_nax_f32_inplace, do: @k_qmm_w3_nax_f32_inplace
  @k_qmm_w6_nax_bf16 266
  defmacro k_qmm_w6_nax_bf16, do: @k_qmm_w6_nax_bf16
  @k_qmm_w6_nax_bf16_inplace 267
  defmacro k_qmm_w6_nax_bf16_inplace, do: @k_qmm_w6_nax_bf16_inplace
  @k_qmm_w6_nax_f16 268
  defmacro k_qmm_w6_nax_f16, do: @k_qmm_w6_nax_f16
  @k_qmm_w6_nax_f16_inplace 269
  defmacro k_qmm_w6_nax_f16_inplace, do: @k_qmm_w6_nax_f16_inplace
  @k_qmm_w6_nax_f32 270
  defmacro k_qmm_w6_nax_f32, do: @k_qmm_w6_nax_f32
  @k_qmm_w6_nax_f32_inplace 271
  defmacro k_qmm_w6_nax_f32_inplace, do: @k_qmm_w6_nax_f32_inplace
  @k_gather_qmm_w3_dec_bf16 272
  defmacro k_gather_qmm_w3_dec_bf16, do: @k_gather_qmm_w3_dec_bf16
  @k_gather_qmm_w3_dec_f16 273
  defmacro k_gather_qmm_w3_dec_f16, do: @k_gather_qmm_w3_dec_f16
  @k_gather_qmm_w3_glu_bf16 274
  defmacro k_gather_qmm_w3_glu_bf16, do: @k_gather_qmm_w3_glu_bf16
  @k_gather_qmm_w3_glu_f16 275
  defmacro k_gather_qmm_w3_glu_f16, do: @k_gather_qmm_w3_glu_f16
  @k_gather_qmm_w3_combine_bf16 276
  defmacro k_gather_qmm_w3_combine_bf16, do: @k_gather_qmm_w3_combine_bf16
  @k_gather_qmm_w3_combine_bf16_inplace 277
  defmacro k_gather_qmm_w3_combine_bf16_inplace, do: @k_gather_qmm_w3_combine_bf16_inplace
  @k_gather_qmm_w3_combine_f16 278
  defmacro k_gather_qmm_w3_combine_f16, do: @k_gather_qmm_w3_combine_f16
  @k_gather_qmm_w3_combine_f16_inplace 279
  defmacro k_gather_qmm_w3_combine_f16_inplace, do: @k_gather_qmm_w3_combine_f16_inplace
  @k_gather_qmm_w3_combine_shared_bf16 280
  defmacro k_gather_qmm_w3_combine_shared_bf16, do: @k_gather_qmm_w3_combine_shared_bf16
  @k_gather_qmm_w3_combine_shared_bf16_inplace 281

  defmacro k_gather_qmm_w3_combine_shared_bf16_inplace,
    do: @k_gather_qmm_w3_combine_shared_bf16_inplace

  @k_gather_qmm_w3_combine_shared_f16 282
  defmacro k_gather_qmm_w3_combine_shared_f16, do: @k_gather_qmm_w3_combine_shared_f16
  @k_gather_qmm_w3_combine_shared_f16_inplace 283

  defmacro k_gather_qmm_w3_combine_shared_f16_inplace,
    do: @k_gather_qmm_w3_combine_shared_f16_inplace

  @k_gather_qmm_w3_expert_bf16 284
  defmacro k_gather_qmm_w3_expert_bf16, do: @k_gather_qmm_w3_expert_bf16
  @k_gather_qmm_w3_expert_f16 285
  defmacro k_gather_qmm_w3_expert_f16, do: @k_gather_qmm_w3_expert_f16
  @k_gather_qmm_w6_dec_bf16 286
  defmacro k_gather_qmm_w6_dec_bf16, do: @k_gather_qmm_w6_dec_bf16
  @k_gather_qmm_w6_dec_f16 287
  defmacro k_gather_qmm_w6_dec_f16, do: @k_gather_qmm_w6_dec_f16
  @k_gather_qmm_w6_expert_bf16 288
  defmacro k_gather_qmm_w6_expert_bf16, do: @k_gather_qmm_w6_expert_bf16
  @k_gather_qmm_w6_expert_f16 289
  defmacro k_gather_qmm_w6_expert_f16, do: @k_gather_qmm_w6_expert_f16

  @k_qmm_mxfp4_hw_f16 290
  defmacro k_qmm_mxfp4_hw_f16, do: @k_qmm_mxfp4_hw_f16
  @k_qmm_mxfp4_hw_f16_inplace 291
  defmacro k_qmm_mxfp4_hw_f16_inplace, do: @k_qmm_mxfp4_hw_f16_inplace
  @k_gemm_fp8_e4m3_nt 292
  defmacro k_gemm_fp8_e4m3_nt, do: @k_gemm_fp8_e4m3_nt
  @k_gemm_fp8_e4m3_nt_inplace 293
  defmacro k_gemm_fp8_e4m3_nt_inplace, do: @k_gemm_fp8_e4m3_nt_inplace
  @k_gemm_fp8_e4m3_nn 294
  defmacro k_gemm_fp8_e4m3_nn, do: @k_gemm_fp8_e4m3_nn
  @k_gemm_fp8_e4m3_nn_inplace 295
  defmacro k_gemm_fp8_e4m3_nn_inplace, do: @k_gemm_fp8_e4m3_nn_inplace
  @k_gemm_fp8_e5m2_nt 296
  defmacro k_gemm_fp8_e5m2_nt, do: @k_gemm_fp8_e5m2_nt
  @k_gemm_fp8_e5m2_nt_inplace 297
  defmacro k_gemm_fp8_e5m2_nt_inplace, do: @k_gemm_fp8_e5m2_nt_inplace
  @k_gemm_fp8_e5m2_nn 298
  defmacro k_gemm_fp8_e5m2_nn, do: @k_gemm_fp8_e5m2_nn
  @k_gemm_fp8_e5m2_nn_inplace 299
  defmacro k_gemm_fp8_e5m2_nn_inplace, do: @k_gemm_fp8_e5m2_nn_inplace
  @k_gemm_int8_nt 300
  defmacro k_gemm_int8_nt, do: @k_gemm_int8_nt
  @k_gemm_int8_nt_inplace 301
  defmacro k_gemm_int8_nt_inplace, do: @k_gemm_int8_nt_inplace
  @k_gemm_int8_nn 302
  defmacro k_gemm_int8_nn, do: @k_gemm_int8_nn
  @k_gemm_int8_nn_inplace 303
  defmacro k_gemm_int8_nn_inplace, do: @k_gemm_int8_nn_inplace
  @k_qmm_int8_w4_nax 304
  defmacro k_qmm_int8_w4_nax, do: @k_qmm_int8_w4_nax
  @k_qmm_int8_w2_nax 305
  defmacro k_qmm_int8_w2_nax, do: @k_qmm_int8_w2_nax
  @k_gemm_fp8_e4m3_nt_persist 306
  defmacro k_gemm_fp8_e4m3_nt_persist, do: @k_gemm_fp8_e4m3_nt_persist
  @k_gemm_fp8_e4m3_nt_64x128 307
  defmacro k_gemm_fp8_e4m3_nt_64x128, do: @k_gemm_fp8_e4m3_nt_64x128
  @k_gemm_fp8_e4m3_nt_64x128_inplace 308
  defmacro k_gemm_fp8_e4m3_nt_64x128_inplace, do: @k_gemm_fp8_e4m3_nt_64x128_inplace
  @k_gemm_fp8_e4m3_nn_64x128 309
  defmacro k_gemm_fp8_e4m3_nn_64x128, do: @k_gemm_fp8_e4m3_nn_64x128
  @k_gemm_fp8_e4m3_nn_64x128_inplace 310
  defmacro k_gemm_fp8_e4m3_nn_64x128_inplace, do: @k_gemm_fp8_e4m3_nn_64x128_inplace
  @k_gemm_fp8_e5m2_nt_64x128 311
  defmacro k_gemm_fp8_e5m2_nt_64x128, do: @k_gemm_fp8_e5m2_nt_64x128
  @k_gemm_fp8_e5m2_nt_64x128_inplace 312
  defmacro k_gemm_fp8_e5m2_nt_64x128_inplace, do: @k_gemm_fp8_e5m2_nt_64x128_inplace
  @k_gemm_fp8_e5m2_nn_64x128 313
  defmacro k_gemm_fp8_e5m2_nn_64x128, do: @k_gemm_fp8_e5m2_nn_64x128
  @k_gemm_fp8_e5m2_nn_64x128_inplace 314
  defmacro k_gemm_fp8_e5m2_nn_64x128_inplace, do: @k_gemm_fp8_e5m2_nn_64x128_inplace
  @k_gemm_int8_nt_64x128 315
  defmacro k_gemm_int8_nt_64x128, do: @k_gemm_int8_nt_64x128
  @k_gemm_int8_nt_64x128_inplace 316
  defmacro k_gemm_int8_nt_64x128_inplace, do: @k_gemm_int8_nt_64x128_inplace
  @k_gemm_int8_nn_64x128 317
  defmacro k_gemm_int8_nn_64x128, do: @k_gemm_int8_nn_64x128
  @k_gemm_int8_nn_64x128_inplace 318
  defmacro k_gemm_int8_nn_64x128_inplace, do: @k_gemm_int8_nn_64x128_inplace

  @k_prefault_pages 319
  defmacro k_prefault_pages, do: @k_prefault_pages
  @k_q6g64_to_q2g64_mse_bf16 320
  defmacro k_q6g64_to_q2g64_mse_bf16, do: @k_q6g64_to_q2g64_mse_bf16
  @k_q6g64_to_q2g64_mse_f16 321
  defmacro k_q6g64_to_q2g64_mse_f16, do: @k_q6g64_to_q2g64_mse_f16
  @k_q4g64_to_q2g64_mse_bf16 322
  defmacro k_q4g64_to_q2g64_mse_bf16, do: @k_q4g64_to_q2g64_mse_bf16
  @k_q4g64_to_q2g64_mse_f16 323
  defmacro k_q4g64_to_q2g64_mse_f16, do: @k_q4g64_to_q2g64_mse_f16
  @k_q2_g64_pass1_top2_bf16 324
  defmacro k_q2_g64_pass1_top2_bf16, do: @k_q2_g64_pass1_top2_bf16
  @k_q2_g64_pass1_top2_f16 325
  defmacro k_q2_g64_pass1_top2_f16, do: @k_q2_g64_pass1_top2_f16
  @k_q2_pass2_rerank_w6g64_bf16 326
  defmacro k_q2_pass2_rerank_w6g64_bf16, do: @k_q2_pass2_rerank_w6g64_bf16
  @k_q2_pass2_rerank_w6g64_f16 327
  defmacro k_q2_pass2_rerank_w6g64_f16, do: @k_q2_pass2_rerank_w6g64_f16
  @k_q2_pass2_rerank_w4g64_bf16 328
  defmacro k_q2_pass2_rerank_w4g64_bf16, do: @k_q2_pass2_rerank_w4g64_bf16
  @k_q2_pass2_rerank_w4g64_f16 329
  defmacro k_q2_pass2_rerank_w4g64_f16, do: @k_q2_pass2_rerank_w4g64_f16
  @k_gemm_nt_bf16_part 330
  defmacro k_gemm_nt_bf16_part, do: @k_gemm_nt_bf16_part
  @k_gemm_nn_bf16_part 331
  defmacro k_gemm_nn_bf16_part, do: @k_gemm_nn_bf16_part
  @k_gemm_nt_f16_part 332
  defmacro k_gemm_nt_f16_part, do: @k_gemm_nt_f16_part
  @k_gemm_nn_f16_part 333
  defmacro k_gemm_nn_f16_part, do: @k_gemm_nn_f16_part
  @k_splitk_reduce_f32 334
  defmacro k_splitk_reduce_f32, do: @k_splitk_reduce_f32
  @k_splitk_reduce_f32_inplace 335
  defmacro k_splitk_reduce_f32_inplace, do: @k_splitk_reduce_f32_inplace
  @k_gemm_f32a_nt_bf16_part 336
  defmacro k_gemm_f32a_nt_bf16_part, do: @k_gemm_f32a_nt_bf16_part
  @k_gemm_f32a_nn_bf16_part 337
  defmacro k_gemm_f32a_nn_bf16_part, do: @k_gemm_f32a_nn_bf16_part
  @k_gemm_f32a_nt_f16_part 338
  defmacro k_gemm_f32a_nt_f16_part, do: @k_gemm_f32a_nt_f16_part
  @k_gemm_f32a_nn_f16_part 339
  defmacro k_gemm_f32a_nn_f16_part, do: @k_gemm_f32a_nn_f16_part
  @k_gdn_precompute_bf16 340
  defmacro k_gdn_precompute_bf16, do: @k_gdn_precompute_bf16
  @k_gdn_precompute_f16 341
  defmacro k_gdn_precompute_f16, do: @k_gdn_precompute_f16
  @k_gdn_scan_bf16 342
  defmacro k_gdn_scan_bf16, do: @k_gdn_scan_bf16
  @k_gdn_scan_f16 343
  defmacro k_gdn_scan_f16, do: @k_gdn_scan_f16
  @k_qmm_w4g64_nax_gmix_bf16 344
  defmacro k_qmm_w4g64_nax_gmix_bf16, do: @k_qmm_w4g64_nax_gmix_bf16
  @k_qmm_w4g64_nax_gmix_f16 345
  defmacro k_qmm_w4g64_nax_gmix_f16, do: @k_qmm_w4g64_nax_gmix_f16
  @k_qmm_w8g64_nax_gmix_bf16 346
  defmacro k_qmm_w8g64_nax_gmix_bf16, do: @k_qmm_w8g64_nax_gmix_bf16
  @k_qmm_w8g64_nax_gmix_f16 347
  defmacro k_qmm_w8g64_nax_gmix_f16, do: @k_qmm_w8g64_nax_gmix_f16
  @k_hadamard32_bf16 348
  defmacro k_hadamard32_bf16, do: @k_hadamard32_bf16
  @k_hadamard32_bf16_inplace 349
  defmacro k_hadamard32_bf16_inplace, do: @k_hadamard32_bf16_inplace
  @k_hadamard32_f16 350
  defmacro k_hadamard32_f16, do: @k_hadamard32_f16
  @k_hadamard32_f16_inplace 351
  defmacro k_hadamard32_f16_inplace, do: @k_hadamard32_f16_inplace
  @k_hadamard32_f32 352
  defmacro k_hadamard32_f32, do: @k_hadamard32_f32
  @k_hadamard32_f32_inplace 353
  defmacro k_hadamard32_f32_inplace, do: @k_hadamard32_f32_inplace

  @zero_arg <<0::unsigned-8, 0::unsigned-8, 0::unsigned-little-16, 0::unsigned-little-32,
              0::unsigned-little-64, 0::unsigned-little-64>>

  def null_arg, do: make_arg(@space_null, @arg_read, 0, 0, 0)

  def arg_offset(<<_::binary-size(8), offset::unsigned-little-64, _::binary-size(8)>>),
    do: offset

  def make_arg(space, flags, slot, offset, length) do
    <<space::unsigned-8, flags::unsigned-8, u16!(slot)::unsigned-little-16, 0::unsigned-little-32,
      u64!(offset)::unsigned-little-64, u64!(length)::unsigned-little-64>>
  end

  def pack_cmd(
        kernel_id,
        kernel_inplace,
        alias_a,
        alias_b,
        cmd_flags,
        {gx, gy, gz},
        {tx, ty, tz},
        args,
        params,
        reserved \\ 0
      ) do
    nargs = length(args)
    plen = byte_size(params)

    if nargs > @max_args or plen > @max_params do
      throw(:metal4_encode_unsupported)
    end

    gx = grid_dim!(gx)
    gy = grid_dim!(gy)
    gz = grid_dim!(gz)
    {tx, ty, tz} = tg_dims!({tx, ty, tz})
    _ = u32!(gx * tx)
    _ = u32!(gy * ty)
    _ = u32!(gz * tz)

    args_pad = :binary.copy(@zero_arg, @max_args - nargs)
    params_pad = :binary.copy(<<0>>, @max_params - plen)

    [
      <<kernel_id::unsigned-little-16, kernel_inplace::unsigned-little-16, nargs::unsigned-8,
        plen::unsigned-8, alias_a::unsigned-8, alias_b::unsigned-8,
        u32!(cmd_flags)::unsigned-little-32, u32!(reserved)::unsigned-little-32,
        gx::unsigned-little-32, gy::unsigned-little-32, gz::unsigned-little-32,
        tx::unsigned-little-32, ty::unsigned-little-32, tz::unsigned-little-32>>,
      args,
      args_pad,
      params,
      params_pad
    ]
  end

  def pack_u32_array!(list, fixed_len) do
    padded = list ++ List.duplicate(0, max(0, fixed_len - length(list)))
    for v <- Enum.take(padded, fixed_len), into: <<>>, do: <<u32!(v)::unsigned-little-32>>
  end

  def u16!(v) when is_integer(v) and v >= 0 and v <= @max_u16, do: v
  def u16!(_), do: throw(:metal4_encode_unsupported)

  def u32!(v) when is_integer(v) and v >= 0 and v <= @max_u32, do: v
  def u32!(_), do: throw(:metal4_encode_unsupported)

  def i32_nonneg!(v) when is_integer(v) and v >= 0 and v <= @max_i32, do: v
  def i32_nonneg!(_), do: throw(:metal4_encode_unsupported)

  def i64!(v)
      when is_integer(v) and v >= -9_223_372_036_854_775_808 and v <= 9_223_372_036_854_775_807,
      do: v

  def i64!(_), do: throw(:metal4_encode_unsupported)

  def u64!(v) when is_integer(v) and v >= 0 and v <= @max_u64, do: v
  def u64!(_), do: throw(:metal4_encode_unsupported)

  def grid_dim!(v) when is_integer(v) and v >= 1 and v <= @max_u32, do: v
  def grid_dim!(_), do: throw(:metal4_encode_unsupported)

  def tg_dims!({tx, ty, tz})
      when is_integer(tx) and is_integer(ty) and is_integer(tz) and tx >= 1 and ty >= 1 and
             tz >= 1 and tx <= 1024 and ty <= 1024 and tz <= 1024 and tx * ty * tz <= 1024 do
    {tx, ty, tz}
  end

  def tg_dims!(_), do: throw(:metal4_encode_unsupported)

  def row_major_strides_int(dims) do
    {strides, _} =
      dims
      |> Enum.reverse()
      |> Enum.map_reduce(1, fn d, acc -> {acc, acc * max(d, 1)} end)

    Enum.reverse(strides)
  end

  def node_byte_size_expr(%{shape: shape, type: type}) do
    SymDim.mul(Types.shape_size(shape), elem_bytes(type))
  end

  @doc false
  def elem_bytes({_tag, bits}) when is_integer(bits) and rem(bits, 8) == 0, do: div(bits, 8)
  def elem_bytes(_), do: 0

  @doc false
  def cast_type_code({:bf, 16}), do: 0
  def cast_type_code({:f, 16}), do: 1
  def cast_type_code({:f, 32}), do: 2
  def cast_type_code({:s, 32}), do: 3
  def cast_type_code({:s, 64}), do: 4
  def cast_type_code({:u, 8}), do: 5
  def cast_type_code({:u, 32}), do: 6
  def cast_type_code(_), do: nil

  @doc false
  def arg_reduce_in_code({:bf, 16}), do: 0
  def arg_reduce_in_code({:f, 16}), do: 1
  def arg_reduce_in_code({:f, 32}), do: 2
  def arg_reduce_in_code({:s, 32}), do: 3
  def arg_reduce_in_code({:s, 64}), do: 4
  def arg_reduce_in_code(_), do: nil

  @doc false
  def arg_reduce_out_code({:s, 64}), do: 0
  def arg_reduce_out_code({:s, 32}), do: 1
  def arg_reduce_out_code(_), do: nil

  @doc false
  def binary_op_code(:add), do: 0
  def binary_op_code(:subtract), do: 1
  def binary_op_code(:multiply), do: 2
  def binary_op_code(:divide), do: 3
  def binary_op_code(:max), do: 4
  def binary_op_code(:min), do: 5

  @doc false
  def unary_op_code(:negate), do: 1
  def unary_op_code(:sigmoid), do: 3
  def unary_op_code(:exp), do: 4
  def unary_op_code(:rsqrt), do: 5
  def unary_op_code(:abs), do: 8
  def unary_op_code(:sqrt), do: 9

  def eval_dim(v, _dims) when is_integer(v), do: v
  def eval_dim(expr, dims), do: SymDim.eval(expr, dims)

  def align256(0), do: 0
  def align256(n), do: n + 255 &&& bnot(255)

  def ceil_div(a, b) when a > 0, do: div(a + b - 1, b)
  def ceil_div(_, _), do: 1

  def bool_u32(true), do: 1
  def bool_u32(false), do: 0

  def bit(true, shift), do: 1 <<< shift
  def bit(false, _shift), do: 0

  @f32_max 3.4028234663852886e38
  @f16_max 65504.0

  def f32_bits(val) when is_number(val) do
    f =
      try do
        val * 1.0
      rescue
        ArithmeticError -> throw(:metal4_encode_unsupported)
      end

    if abs(f) > @f32_max do
      throw(:metal4_encode_unsupported)
    end

    <<bits::unsigned-little-32>> = <<f::float-little-32>>
    bits
  end

  def f32_bits(_), do: throw(:metal4_encode_unsupported)

  def f32_pos_normal?(val) when is_number(val) do
    f = val * 1.0

    if abs(f) <= @f32_max do
      <<bits::unsigned-little-32>> = <<f::float-little-32>>
      (bits &&& 0x80000000) == 0 and (bits &&& 0x7F800000) not in [0, 0x7F800000]
    else
      false
    end
  rescue
    ArithmeticError -> false
  end

  def f32_pos_normal?(_), do: false

  def f32_nonneg_finite?(val) when is_number(val) do
    f = val * 1.0

    if f >= 0.0 and abs(f) <= @f32_max do
      <<bits::unsigned-little-32>> = <<f::float-little-32>>

      (bits &&& 0x7F800000) != 0x7F800000 and
        ((bits &&& 0x80000000) == 0 or (bits &&& 0x7FFFFFFF) == 0)
    else
      false
    end
  rescue
    ArithmeticError -> false
  end

  def f32_nonneg_finite?(_), do: false

  @doc false
  def quantize_const_f32_bits(val, {:bf, 16}) when is_integer(val), do: bf16_bits_from_int(val)
  def quantize_const_f32_bits(val, {:bf, 16}) when is_float(val), do: bf16_bits_from_float(val)

  def quantize_const_f32_bits(val, dtype) when is_number(val) do
    f =
      try do
        val * 1.0
      rescue
        ArithmeticError -> :overflow
      end

    cond do
      f == :overflow or abs(f) > @f32_max ->
        :unsupported

      dtype == {:f, 32} ->
        <<bits::unsigned-little-32>> = <<f::float-little-32>>
        {:ok, bits}

      dtype == {:f, 16} ->
        if abs(f) > @f16_max do
          :unsupported
        else
          <<h::float-little-16>> = <<f::float-little-16>>
          <<bits::unsigned-little-32>> = <<h::float-little-32>>
          {:ok, bits}
        end

      true ->
        :unsupported
    end
  end

  defp bf16_bits_from_int(0), do: {:ok, 0}

  defp bf16_bits_from_int(val) when is_integer(val) do
    sign = if val < 0, do: 1, else: 0
    mag = abs(val)
    e = int_msb_index(mag)

    {bf_exp, bf_frac} =
      if e <= 7 do
        sig8 = mag <<< (7 - e)
        {e + 127, sig8 &&& 0x7F}
      else
        shift = e - 7
        top8 = mag >>> shift
        rem_bits = mag &&& (1 <<< shift) - 1
        half = 1 <<< (shift - 1)
        inc = if rem_bits > half or (rem_bits == half and (top8 &&& 1) == 1), do: 1, else: 0
        rounded8 = top8 + inc

        if rounded8 == 256 do
          {e + 128, 0}
        else
          {e + 127, rounded8 &&& 0x7F}
        end
      end

    if bf_exp >= 255 do
      :unsupported
    else
      {:ok, (sign <<< 15 ||| bf_exp <<< 7 ||| bf_frac) <<< 16}
    end
  end

  defp bf16_bits_from_float(f) when is_float(f) do
    <<sign::1, exp64::11, frac64::52>> = <<f::float-big-64>>

    cond do
      exp64 == 2047 ->
        :unsupported

      exp64 == 0 ->
        {:ok, sign <<< 31}

      true ->
        e = exp64 - 1023
        sig53 = 1 <<< 52 ||| frac64

        cond do
          e < -134 ->
            {:ok, sign <<< 31}

          e < -126 ->
            shift = 45 + (-126 - e)
            top = sig53 >>> shift
            rem_bits = sig53 &&& (1 <<< shift) - 1
            half = 1 <<< (shift - 1)
            inc = if rem_bits > half or (rem_bits == half and (top &&& 1) == 1), do: 1, else: 0
            rounded = top + inc
            bf_exp = rounded >>> 7
            bf_frac = rounded &&& 0x7F
            {:ok, (sign <<< 15 ||| bf_exp <<< 7 ||| bf_frac) <<< 16}

          true ->
            top8 = sig53 >>> 45
            rem45 = sig53 &&& (1 <<< 45) - 1
            half45 = 1 <<< 44
            inc = if rem45 > half45 or (rem45 == half45 and (top8 &&& 1) == 1), do: 1, else: 0
            rounded8 = top8 + inc

            {bf_exp, bf_frac} =
              if rounded8 == 256 do
                {e + 128, 0}
              else
                {e + 127, rounded8 &&& 0x7F}
              end

            if bf_exp >= 255 do
              :unsupported
            else
              {:ok, (sign <<< 15 ||| bf_exp <<< 7 ||| bf_frac) <<< 16}
            end
        end
    end
  end

  defp int_msb_index(n) when n > 0 do
    bin = :binary.encode_unsigned(n)
    first = :binary.first(bin)
    (byte_size(bin) - 1) * 8 + byte_msb_index(first, 0)
  end

  defp byte_msb_index(1, acc), do: acc
  defp byte_msb_index(b, acc), do: byte_msb_index(b >>> 1, acc + 1)
end
