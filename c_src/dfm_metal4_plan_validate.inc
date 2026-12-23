/*
 * Pure-C11 Metal 4 plan validator and kernel metadata table.
 *
 * Included by c_src/dfm_metal4_bridge.m (single-TU static inlining with zero
 * runtime overhead) and by standalone pure-C11 sanitizer/fuzz tests on both
 * macOS and Linux without Objective-C or Metal.framework.
 */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_bridge.m or pure-C validator tests"
#endif

static const char *const kKernelNames[] = {
    /* 0..11: W4/W8 quantized decode GEMV */
    "dfm_m4_qmm_w4_gemv_bf16",
    "dfm_m4_qmm_w4_gemv_bf16_inplace",
    "dfm_m4_qmm_w4_gemv_f16",
    "dfm_m4_qmm_w4_gemv_f16_inplace",
    "dfm_m4_qmm_w4_gemv_f32",
    "dfm_m4_qmm_w4_gemv_f32_inplace",
    "dfm_m4_qmm_w8_gemv_bf16",
    "dfm_m4_qmm_w8_gemv_bf16_inplace",
    "dfm_m4_qmm_w8_gemv_f16",
    "dfm_m4_qmm_w8_gemv_f16_inplace",
    "dfm_m4_qmm_w8_gemv_f32",
    "dfm_m4_qmm_w8_gemv_f32_inplace",

    /* 12..31: W4/W8 quantized prefill NAX matmul2d */
    "dfm_m4_qmm_w4_nax_64x64_bf16",
    "dfm_m4_qmm_w4_nax_64x64_bf16_inplace",
    "dfm_m4_qmm_w4_nax_128x64_bf16",
    "dfm_m4_qmm_w4_nax_128x64_bf16_inplace",
    "dfm_m4_qmm_w4_nax_32x64_bf16",
    "dfm_m4_qmm_w4_nax_32x64_bf16_inplace",
    "dfm_m4_qmm_w4_nax_64x64_f16",
    "dfm_m4_qmm_w4_nax_64x64_f16_inplace",
    "dfm_m4_qmm_w4_nax_128x64_f16",
    "dfm_m4_qmm_w4_nax_128x64_f16_inplace",
    "dfm_m4_qmm_w4_nax_32x64_f16",
    "dfm_m4_qmm_w4_nax_32x64_f16_inplace",
    "dfm_m4_qmm_w8_nax_64x64_bf16",
    "dfm_m4_qmm_w8_nax_64x64_bf16_inplace",
    "dfm_m4_qmm_w8_nax_64x64_f16",
    "dfm_m4_qmm_w8_nax_64x64_f16_inplace",
    "dfm_m4_qmm_w4_nax_32x64_f32",
    "dfm_m4_qmm_w4_nax_32x64_f32_inplace",
    "dfm_m4_qmm_w8_nax_32x64_f32",
    "dfm_m4_qmm_w8_nax_32x64_f32_inplace",

    /* 32..43: Dense NAX matmul2d (NT & NN) */
    "dfm_m4_gemm_nt_bf16",
    "dfm_m4_gemm_nt_bf16_inplace",
    "dfm_m4_gemm_nn_bf16",
    "dfm_m4_gemm_nn_bf16_inplace",
    "dfm_m4_gemm_nt_f16",
    "dfm_m4_gemm_nt_f16_inplace",
    "dfm_m4_gemm_nn_f16",
    "dfm_m4_gemm_nn_f16_inplace",
    "dfm_m4_gemm_nt_f32",
    "dfm_m4_gemm_nt_f32_inplace",
    "dfm_m4_gemm_nn_f32",
    "dfm_m4_gemm_nn_f32_inplace",

    /* 44..61: RMSNorm, QKV-post, FlashDecode, FlashAttention prefill */
    "dfm_m4_rms_norm_bf16",
    "dfm_m4_rms_norm_f16",
    "dfm_m4_rms_norm_f32",
    "dfm_m4_qkv_post_bf16",
    "dfm_m4_qkv_post_f16",
    "dfm_m4_qkv_post_f32",
    "dfm_m4_flash_decode_split_bf16",
    "dfm_m4_flash_decode_split_f16",
    "dfm_m4_flash_decode_split_f32",
    "dfm_m4_flash_decode_combine_bf16",
    "dfm_m4_flash_decode_combine_f16",
    "dfm_m4_flash_decode_combine_f32",
    "dfm_m4_flash_prefill_d64_bf16",
    "dfm_m4_flash_prefill_d128_bf16",
    "dfm_m4_flash_prefill_d64_f16",
    "dfm_m4_flash_prefill_d128_f16",
    "dfm_m4_flash_prefill_d64_f32",
    "dfm_m4_flash_prefill_d128_f32",

    /* 62..81: SplitSwiGLU, dequantize, indexing, elementwise, argmax */
    "dfm_m4_split_swiglu_bf16",
    "dfm_m4_split_swiglu_f16",
    "dfm_m4_split_swiglu_f32",
    "dfm_m4_quant_dequant_bf16",
    "dfm_m4_quant_dequant_f16",
    "dfm_m4_quant_dequant_f32",
    "dfm_m4_gather_1d",
    "dfm_m4_copy_bytes",
    "dfm_m4_slice_nd",
    "dfm_m4_put_slice_nd",
    "dfm_m4_iota_s64",
    "dfm_m4_iota_le_mask_u8",
    "dfm_m4_elem_binary_bf16",
    "dfm_m4_elem_binary_f16",
    "dfm_m4_elem_binary_f32",
    "dfm_m4_elem_unary_bf16",
    "dfm_m4_elem_unary_f16",
    "dfm_m4_elem_unary_f32",
    "dfm_m4_cast",
    "dfm_m4_arg_reduce",

    /* 82..90: MSL Section 5.2 strict in-place variants */
    "dfm_m4_rms_norm_bf16_inplace",
    "dfm_m4_rms_norm_f16_inplace",
    "dfm_m4_rms_norm_f32_inplace",
    "dfm_m4_elem_binary_bf16_inplace",
    "dfm_m4_elem_binary_f16_inplace",
    "dfm_m4_elem_binary_f32_inplace",
    "dfm_m4_elem_unary_bf16_inplace",
    "dfm_m4_elem_unary_f16_inplace",
    "dfm_m4_elem_unary_f32_inplace",

    /* 91..96: Staged W4 NAX 64x64 and two-pass parallel arg_reduce */
    "dfm_m4_qmm_w4_nax_staged64_bf16",
    "dfm_m4_qmm_w4_nax_staged64_bf16_inplace",
    "dfm_m4_qmm_w4_nax_staged64_f16",
    "dfm_m4_qmm_w4_nax_staged64_f16_inplace",
    "dfm_m4_arg_reduce_part",
    "dfm_m4_arg_reduce_final",

    /* 97..100: Dedicated minimal-register M=1 group_size=64 W4 decode GEMV */
    "dfm_m4_qmm_w4_gemv_g64_bf16",
    "dfm_m4_qmm_w4_gemv_g64_bf16_inplace",
    "dfm_m4_qmm_w4_gemv_g64_f16",
    "dfm_m4_qmm_w4_gemv_g64_f16_inplace",

    /* 101..104: Cooperative 4-simdgroup 2-row exact M=1 group_size=64 W4 decode GEMV */
    "dfm_m4_qmm_w4_gemv_g64x2_bf16",
    "dfm_m4_qmm_w4_gemv_g64x2_bf16_inplace",
    "dfm_m4_qmm_w4_gemv_g64x2_f16",
    "dfm_m4_qmm_w4_gemv_g64x2_f16_inplace",

    /* 105..110: Fused RMSNorm prologue and/or Split-SwiGLU epilogue W4 g64 decode GEMV */
    "dfm_m4_qmm_w4_gemv_g64_rms_bf16",
    "dfm_m4_qmm_w4_gemv_g64_rms_f16",
    "dfm_m4_qmm_w4_gemv_g64_swiglu_bf16",
    "dfm_m4_qmm_w4_gemv_g64_swiglu_f16",
    "dfm_m4_qmm_w4_gemv_g64_rms_swiglu_bf16",
    "dfm_m4_qmm_w4_gemv_g64_rms_swiglu_f16",

    /* 111..119: Causal depthwise 1D convolution and extended RMSNorm */
    "dfm_m4_causal_depthwise_conv1d_bf16",
    "dfm_m4_causal_depthwise_conv1d_f16",
    "dfm_m4_causal_depthwise_conv1d_f32",
    "dfm_m4_rms_norm_ex_bf16",
    "dfm_m4_rms_norm_ex_bf16_inplace",
    "dfm_m4_rms_norm_ex_f16",
    "dfm_m4_rms_norm_ex_f16_inplace",
    "dfm_m4_rms_norm_ex_f32",
    "dfm_m4_rms_norm_ex_f32_inplace",

    /* 120..125: Gated delta rule linear recurrence (general & packed 8-row/SG) */
    "dfm_m4_gated_delta_step_bf16",
    "dfm_m4_gated_delta_step_f16",
    "dfm_m4_gated_delta_step_f32",
    "dfm_m4_gated_delta_packed_bf16",
    "dfm_m4_gated_delta_packed_f16",
    "dfm_m4_gated_delta_packed_f32",

    /* 126..133: Short-K subgroup-local W4 g64 GEMV */
    "dfm_m4_qmm_w4_gemv_shortk8_bf16",
    "dfm_m4_qmm_w4_gemv_shortk8_bf16_inplace",
    "dfm_m4_qmm_w4_gemv_shortk8_f16",
    "dfm_m4_qmm_w4_gemv_shortk8_f16_inplace",
    "dfm_m4_qmm_w4_gemv_shortk16_bf16",
    "dfm_m4_qmm_w4_gemv_shortk16_bf16_inplace",
    "dfm_m4_qmm_w4_gemv_shortk16_f16",
    "dfm_m4_qmm_w4_gemv_shortk16_f16_inplace",

    /* 134..135: Quantized 4-bit embedding row gather */
    "dfm_m4_quant_gather_w4_bf16",
    "dfm_m4_quant_gather_w4_f16",

    /* 136..138: Row-wise Top-K with optional softmax/sum normalization */
    "dfm_m4_top_k_norm_f32",
    "dfm_m4_top_k_norm_bf16",
    "dfm_m4_top_k_norm_f16",

    /* 139..140: Dense mixed-precision BF16/F16-weight GEMV & GEMM */
    "dfm_m4_bf16_gemv_f32",
    "dfm_m4_bf16_gemm_f32",

    /* 141..146: Fused zero-temp weighted combine with optional residual */
    "dfm_m4_weighted_combine_bf16",
    "dfm_m4_weighted_combine_bf16_inplace",
    "dfm_m4_weighted_combine_f16",
    "dfm_m4_weighted_combine_f16_inplace",
    "dfm_m4_weighted_combine_f32",
    "dfm_m4_weighted_combine_f32_inplace",

    /* 147..154: Native W4 g64 MoE decode kernels */
    "dfm_m4_gather_qmm_w4g64_dec_bf16",
    "dfm_m4_gather_qmm_w4g64_dec_f16",
    "dfm_m4_gather_qmm_w4g64_glu_bf16",
    "dfm_m4_gather_qmm_w4g64_glu_f16",
    "dfm_m4_gather_qmm_w4g64_combine_bf16",
    "dfm_m4_gather_qmm_w4g64_combine_bf16_inplace",
    "dfm_m4_gather_qmm_w4g64_combine_f16",
    "dfm_m4_gather_qmm_w4g64_combine_f16_inplace",

    /* 155..157: GPU-sorted adaptive W4 g64 MoE prefill kernels */
    "dfm_m4_moe_route_plan",
    "dfm_m4_gather_qmm_w4g64_expert_bf16",
    "dfm_m4_gather_qmm_w4g64_expert_f16",

    /* 158..168: Partial-RoPE QKV post, GQA FlashDecode (D <= 256), and D=256 FlashPrefill */
    "dfm_m4_qkv_post_ex_bf16",
    "dfm_m4_qkv_post_ex_f16",
    "dfm_m4_qkv_post_ex_f32",
    "dfm_m4_flash_decode_gqa_bf16",
    "dfm_m4_flash_decode_gqa_f16",
    "dfm_m4_flash_decode_gqa_f32",
    "dfm_m4_flash_decode_gqa_combine_bf16",
    "dfm_m4_flash_decode_gqa_combine_f16",
    "dfm_m4_flash_decode_gqa_combine_f32",
    "dfm_m4_flash_prefill_d256_bf16",
    "dfm_m4_flash_prefill_d256_f16",

    /* 169..175: Compressed-key cache append and block-sparse scoring + large top-k selection */
    "dfm_m4_key_compress_append_bf16",
    "dfm_m4_key_compress_append_f16",
    "dfm_m4_key_compress_append_f32",
    "dfm_m4_block_score_relu_bf16",
    "dfm_m4_block_score_relu_f16",
    "dfm_m4_block_score_relu_f32",
    "dfm_m4_topk_select_large_f32",

    /* 176..192: Fused short-K W4 group-mix GEMV, gated group mean, broadcast gated add, split-K W4 NAX */
    "dfm_m4_qmm_w4_gemv_shortk8_gmix_bf16",
    "dfm_m4_qmm_w4_gemv_shortk8_gmix_f16",
    "dfm_m4_gated_group_mean_bf16",
    "dfm_m4_gated_group_mean_f16",
    "dfm_m4_gated_group_mean_f32",
    "dfm_m4_bcast_gated_add_bf16",
    "dfm_m4_bcast_gated_add_bf16_inplace",
    "dfm_m4_bcast_gated_add_f16",
    "dfm_m4_bcast_gated_add_f16_inplace",
    "dfm_m4_bcast_gated_add_f32",
    "dfm_m4_bcast_gated_add_f32_inplace",
    "dfm_m4_qmm_w4_nax_staged64_part_bf16",
    "dfm_m4_qmm_w4_nax_staged64_part_f16",
    "dfm_m4_splitk_reduce_bf16",
    "dfm_m4_splitk_reduce_bf16_inplace",
    "dfm_m4_splitk_reduce_f16",
    "dfm_m4_splitk_reduce_f16_inplace",

    /* 193..198: Fused broadcast gated residual add + grouped RMSNorm */
    "dfm_m4_bcast_gated_add_rms_norm_bf16",
    "dfm_m4_bcast_gated_add_rms_norm_bf16_inplace",
    "dfm_m4_bcast_gated_add_rms_norm_f16",
    "dfm_m4_bcast_gated_add_rms_norm_f16_inplace",
    "dfm_m4_bcast_gated_add_rms_norm_f32",
    "dfm_m4_bcast_gated_add_rms_norm_f32_inplace"
};

_Static_assert(
    sizeof(kKernelNames) / sizeof(kKernelNames[0]) == DFM_M4_KERNEL_COUNT,
    "kKernelNames length mismatch with DFM_M4_KERNEL_COUNT"
);

/* Mirror of shader POD parameter structs for exact pre-encode validation. */
typedef struct {
    uint32_t M, N, K, group_size, has_bias, epilogue, pad0, pad1;
} M4QmmParams;

typedef struct {
    uint32_t M, N, K, epilogue, batch_count, a_batch_stride, b_batch_stride, out_batch_stride;
} M4GemmParams;

typedef struct {
    uint32_t rows, cols, has_gamma, cast_before_gamma, eps_bits, denom_bits, gamma_shift_bits, round_shift;
} M4RmsNormParams;

typedef struct {
    uint32_t half_d, q_rows, kv_rows, flags;
    uint32_t q_slice_stride, q_slice_off, q_slice_heads;
    uint32_t k_slice_stride, k_slice_off, k_slice_heads;
    uint32_t v_slice_stride, v_slice_off, v_slice_heads;
    uint32_t q_norm_eps_bits, q_norm_inv_denom_bits;
    uint32_t k_norm_eps_bits, k_norm_inv_denom_bits;
    uint32_t S, H_q, H_kv;
    uint32_t cos_sb, cos_ss, cos_sh;
    uint32_t sin_sb, sin_ss, sin_sh;
    uint64_t static_tbase;
    uint64_t dyn_stride;
    uint32_t dyn_max_start;
    uint32_t k_seq_dim;
} M4QkvPostParams;

typedef struct {
    uint32_t B, H_q, H_kv, S_q, S_kv, D, num_splits, scale_bits, flags, pad0, pad1, pad2;
} M4FlashDecodeParams;

typedef struct {
    uint32_t B, H_q, H_kv, S_q, S_kv, scale_bits, flags, pad0;
} M4FlashPrefillParams;

typedef struct {
    uint32_t rows, src_last, dst_last, gate_off, up_off, flags, pad0, pad1;
} M4SplitSwigluParams;

typedef struct {
    uint32_t rows, k_in, bits, group_size, has_bias, pad0, pad1, pad2;
} M4QuantDequantParams;

typedef struct {
    uint32_t num_indices, row_bytes, table_rows, idx_is_s32;
} M4Gather1DParams;

typedef struct {
    uint64_t nbytes;
} M4CopyBytesParams;

typedef struct {
    uint32_t ndim, elem_bytes, total_elems, pad0;
    uint32_t out_shape[6];
    uint32_t in_strides[6];
    uint32_t starts[6];
} M4SliceNdParams;

typedef struct {
    uint32_t ndim, elem_bytes, total_elems, dyn_axis, dyn_max, dyn_is_s32;
    uint32_t src_shape[6];
    uint32_t dst_strides[6];
    uint32_t starts[6];
} M4PutSliceNdParams;

typedef struct {
    uint32_t total_elems, axis_len, inner_stride, pad0;
} M4IotaParams;

typedef struct {
    uint32_t total_elems, axis_len, inner_stride, cmp_op, pos_is_s32, pad0, pad1, pad2;
} M4IotaMaskParams;

typedef struct {
    uint32_t total_elems, op, a_is_scalar, b_is_scalar, scalar_b_bits, flags, pad0, pad1;
} M4ElemBinaryParams;

typedef struct {
    uint32_t total_elems, op, pad0, pad1;
} M4ElemUnaryParams;

typedef struct {
    uint32_t total_elems, src_code, dst_code, pad0;
} M4CastParams;

typedef struct {
    uint32_t outer_size, red_size, in_dtype, out_dtype, is_min, tie_high, num_splits, pad1;
} M4ArgReduceParams;

typedef struct {
    uint32_t N, K, w_rows, has_bias, gate_off, up_off, flags, eps_bits, denom_bits, gamma_shift_bits, pad0, pad1;
} M4QmmFusedParams;

typedef struct {
    uint32_t b, t, c, ksz, dil, flags, x_tok_stride, x_off, out_tok_stride, state_rows, pad0, pad1;
} M4Conv1dDwParams;

typedef struct {
    uint32_t rows, cols, group_size, gamma_groups, flags, gate_act, eps_bits, denom_bits, gamma_shift_bits, pad0, pad1, pad2;
} M4RmsNormExParams;

typedef struct {
    uint32_t b, t, hk, hv, dk, dv, flags, qk_rms_eps_bits, q_scale_bits, k_scale_bits, pad0, pad1;
} M4GatedDeltaParams;

typedef struct {
    uint32_t n_tok, dim, group_size, n_tables, n_arenas, idx_dtype, flags, pad0;
    uint32_t table_rows[16];
} M4QuantGatherW4Params;

typedef struct {
    uint32_t rows, cols, k, norm_mode, val_dtype, idx_dtype, pad0, pad1;
} M4TopKParams;

typedef struct {
    uint32_t M, N, K, flags, batch_count, a_batch_stride, b_batch_stride, out_batch_stride;
} M4GemmMixedParams;

typedef struct {
    uint32_t m_outer, k, d, x_dtype, w_dtype, res_dtype, epilogue, res_gate_flags;
} M4WeightedCombineParams;

typedef struct {
    uint32_t pairs, E, N, K, m_lhs, t_dim, x_mode, has_bias, rhs_idx_is_s32, lhs_idx_is_s32, lanes_per_row, pad0;
} M4GatherQmmDecParams;

typedef struct {
    uint32_t M, K_top, E, N, K, w_rows, gate_off, up_off, has_bias, is_paired, idx_is_s32, flags, lanes_per_row, pad0;
} M4GatherQmmGluParams;

typedef struct {
    uint32_t M, K_top, E, N, K, has_bias, idx_is_s32, w_dtype, res_dtype, epilogue, lanes_per_row, res_gate_flags;
} M4GatherQmmCombineParams;

typedef struct {
    uint32_t pairs, E, bm, max_tiles, idx_is_s32, pad0, pad1, pad2;
} M4MoeRoutePlanParams;

typedef struct {
    uint32_t pairs, E, N, K, m_lhs, t_dim, x_mode, has_bias, lhs_idx_is_s32, bm, max_tiles, pad0;
} M4GatherQmmExpertParams;

typedef struct {
    uint32_t B, T, H_q, H_kv, D, rotary_dim, capacity, pos_static;
    uint32_t q_tok_stride, q_off, q_head_stride;
    uint32_t k_tok_stride, k_off;
    uint32_t v_tok_stride, v_off;
    uint32_t flags;
    uint32_t q_eps_bits, k_eps_bits, q_gamma_shift_bits, k_gamma_shift_bits;
    uint32_t log2_theta_bits, rope_scale_bits, pad0, pad1;
} M4QkvPostExParams;

typedef struct {
    uint32_t B, H_q, H_kv, S_q, capacity, D, num_splits, pos_static, sel_len, scale_bits, flags, pad0;
} M4FlashDecodeGqaParams;

typedef struct {
    uint32_t B, H_q, H_kv, S_q, capacity, pos_static, sel_len, scale_bits, flags, pad0, pad1, pad2;
} M4FlashPrefillD256Params;

typedef struct {
    uint32_t B, T, D, rotary_dim, compress_ratio, capacity, pos_static;
    uint32_t raw_tok_stride, raw_off, flags;
    uint32_t eps_bits, gamma_shift_bits, log2_theta_bits, rope_scale_bits, pad0, pad1;
} M4KeyCompressAppendParams;

typedef struct {
    uint32_t B, T, H_idx, D_idx, rotary_dim, compress_ratio, block_topk, budget;
    uint32_t capacity, max_blocks, pos_static, q_tok_stride, q_off, flags;
    uint32_t eps_bits, gamma_shift_bits, log2_theta_bits, rope_scale_bits, pad0, pad1;
} M4BlockScoreReluParams;

typedef struct {
    uint32_t B, T, compress_ratio, block_topk, budget, capacity, max_blocks, pos_static;
    uint32_t flags, pad0, pad1, pad2;
} M4TopkSelectLargeParams;

typedef struct {
    uint32_t N_out, K, G, x_off, has_bias, flags, pro_div_bits, out_div_bits;
} M4QmmShortkGmixParams;

typedef struct {
    uint32_t M, G, D, flags, out_div_bits, pad0, pad1, pad2;
} M4GatedGroupMeanParams;

typedef struct {
    uint32_t M, G, D, s_stride, s_off, act_mode, scale_div_bits, scale_mul_bits, flags, pad0, pad1, pad2;
} M4BcastGatedAddParams;

typedef struct {
    uint32_t total_elems, split_k, epilogue, pad0, pad1, pad2, pad3, pad4;
} M4SplitkReduceParams;

typedef struct {
    uint32_t M, G, D, s_stride, s_off, act_mode, scale_div_bits, scale_mul_bits;
    uint32_t gamma_groups, eps_bits, denom_bits, gamma_shift_bits, flags, pad0, pad1, pad2;
} M4BcastGatedAddRmsNormParams;

_Static_assert(sizeof(M4QmmParams) == 32, "M4QmmParams size mismatch");
_Static_assert(sizeof(M4GemmParams) == 32, "M4GemmParams size mismatch");
_Static_assert(sizeof(M4RmsNormParams) == 32, "M4RmsNormParams size mismatch");
_Static_assert(sizeof(M4QkvPostParams) == 128, "M4QkvPostParams size mismatch");
_Static_assert(sizeof(M4FlashDecodeParams) == 48, "M4FlashDecodeParams size mismatch");
_Static_assert(sizeof(M4FlashPrefillParams) == 32, "M4FlashPrefillParams size mismatch");
_Static_assert(sizeof(M4SplitSwigluParams) == 32, "M4SplitSwigluParams size mismatch");
_Static_assert(sizeof(M4QuantDequantParams) == 32, "M4QuantDequantParams size mismatch");
_Static_assert(sizeof(M4Gather1DParams) == 16, "M4Gather1DParams size mismatch");
_Static_assert(sizeof(M4CopyBytesParams) == 8, "M4CopyBytesParams size mismatch");
_Static_assert(sizeof(M4SliceNdParams) == 88, "M4SliceNdParams size mismatch");
_Static_assert(sizeof(M4PutSliceNdParams) == 96, "M4PutSliceNdParams size mismatch");
_Static_assert(sizeof(M4IotaParams) == 16, "M4IotaParams size mismatch");
_Static_assert(sizeof(M4IotaMaskParams) == 32, "M4IotaMaskParams size mismatch");
_Static_assert(sizeof(M4ElemBinaryParams) == 32, "M4ElemBinaryParams size mismatch");
_Static_assert(sizeof(M4ElemUnaryParams) == 16, "M4ElemUnaryParams size mismatch");
_Static_assert(sizeof(M4CastParams) == 16, "M4CastParams size mismatch");
_Static_assert(sizeof(M4ArgReduceParams) == 32, "M4ArgReduceParams size mismatch");
_Static_assert(sizeof(M4QmmFusedParams) == 48, "M4QmmFusedParams size mismatch");
_Static_assert(sizeof(M4Conv1dDwParams) == 48, "M4Conv1dDwParams size mismatch");
_Static_assert(sizeof(M4RmsNormExParams) == 48, "M4RmsNormExParams size mismatch");
_Static_assert(sizeof(M4GatedDeltaParams) == 48, "M4GatedDeltaParams size mismatch");
_Static_assert(sizeof(M4QuantGatherW4Params) == 96, "M4QuantGatherW4Params size mismatch");
_Static_assert(sizeof(M4TopKParams) == 32, "M4TopKParams size mismatch");
_Static_assert(sizeof(M4GemmMixedParams) == 32, "M4GemmMixedParams size mismatch");
_Static_assert(sizeof(M4WeightedCombineParams) == 32, "M4WeightedCombineParams size mismatch");
_Static_assert(sizeof(M4GatherQmmDecParams) == 48, "M4GatherQmmDecParams size mismatch");
_Static_assert(sizeof(M4GatherQmmGluParams) == 56, "M4GatherQmmGluParams size mismatch");
_Static_assert(sizeof(M4GatherQmmCombineParams) == 48, "M4GatherQmmCombineParams size mismatch");
_Static_assert(sizeof(M4MoeRoutePlanParams) == 32, "M4MoeRoutePlanParams size mismatch");
_Static_assert(sizeof(M4GatherQmmExpertParams) == 48, "M4GatherQmmExpertParams size mismatch");
_Static_assert(sizeof(M4QkvPostExParams) == 96, "M4QkvPostExParams size mismatch");
_Static_assert(sizeof(M4FlashDecodeGqaParams) == 48, "M4FlashDecodeGqaParams size mismatch");
_Static_assert(sizeof(M4FlashPrefillD256Params) == 48, "M4FlashPrefillD256Params size mismatch");
_Static_assert(sizeof(M4KeyCompressAppendParams) == 64, "M4KeyCompressAppendParams size mismatch");
_Static_assert(sizeof(M4BlockScoreReluParams) == 80, "M4BlockScoreReluParams size mismatch");
_Static_assert(sizeof(M4TopkSelectLargeParams) == 48, "M4TopkSelectLargeParams size mismatch");
_Static_assert(sizeof(M4QmmShortkGmixParams) == 32, "M4QmmShortkGmixParams size mismatch");
_Static_assert(sizeof(M4GatedGroupMeanParams) == 32, "M4GatedGroupMeanParams size mismatch");
_Static_assert(sizeof(M4BcastGatedAddParams) == 48, "M4BcastGatedAddParams size mismatch");
_Static_assert(sizeof(M4SplitkReduceParams) == 32, "M4SplitkReduceParams size mismatch");
_Static_assert(sizeof(M4BcastGatedAddRmsNormParams) == 64, "M4BcastGatedAddRmsNormParams size mismatch");

typedef enum {
    M4_FAM_UNKNOWN = 0,
    M4_FAM_QMM_W4_GEMV,
    M4_FAM_QMM_W8_GEMV,
    M4_FAM_QMM_W4_NAX,
    M4_FAM_QMM_W8_NAX,
    M4_FAM_QMM_W4_STAGED64,
    M4_FAM_QMM_W4_GEMV_G64,
    M4_FAM_QMM_W4_GEMV_G64X2,
    M4_FAM_QMM_W4_GEMV_G64_FUSED,
    M4_FAM_GEMM,
    M4_FAM_RMS_NORM,
    M4_FAM_QKV_POST,
    M4_FAM_FLASH_DECODE_SPLIT,
    M4_FAM_FLASH_DECODE_COMBINE,
    M4_FAM_FLASH_PREFILL,
    M4_FAM_SPLIT_SWIGLU,
    M4_FAM_QUANT_DEQUANT,
    M4_FAM_GATHER_1D,
    M4_FAM_COPY_BYTES,
    M4_FAM_SLICE_ND,
    M4_FAM_PUT_SLICE_ND,
    M4_FAM_IOTA_S64,
    M4_FAM_IOTA_MASK,
    M4_FAM_ELEM_BINARY,
    M4_FAM_ELEM_UNARY,
    M4_FAM_CAST,
    M4_FAM_ARG_REDUCE,
    M4_FAM_ARG_REDUCE_PART,
    M4_FAM_ARG_REDUCE_FINAL,
    M4_FAM_CAUSAL_DEPTHWISE_CONV1D,
    M4_FAM_RMS_NORM_EX,
    M4_FAM_GATED_DELTA_STEP,
    M4_FAM_QMM_W4_GEMV_SHORTK8,
    M4_FAM_QMM_W4_GEMV_SHORTK16,
    M4_FAM_QUANT_GATHER_W4,
    M4_FAM_TOP_K_NORM,
    M4_FAM_BF16_GEMV_F32,
    M4_FAM_BF16_GEMM_F32,
    M4_FAM_WEIGHTED_COMBINE,
    M4_FAM_GATHER_QMM_DEC,
    M4_FAM_GATHER_QMM_GLU,
    M4_FAM_GATHER_QMM_COMBINE,
    M4_FAM_MOE_ROUTE_PLAN,
    M4_FAM_GATHER_QMM_EXPERT,
    M4_FAM_QKV_POST_EX,
    M4_FAM_FLASH_DECODE_GQA,
    M4_FAM_FLASH_DECODE_GQA_COMBINE,
    M4_FAM_FLASH_PREFILL_D256,
    M4_FAM_KEY_COMPRESS_APPEND,
    M4_FAM_BLOCK_SCORE_RELU,
    M4_FAM_TOPK_SELECT_LARGE_F32,
    M4_FAM_QMM_W4_GEMV_SHORTK8_GMIX,
    M4_FAM_GATED_GROUP_MEAN,
    M4_FAM_BCAST_GATED_ADD,
    M4_FAM_QMM_W4_STAGED64_PART,
    M4_FAM_SPLITK_REDUCE,
    M4_FAM_BCAST_GATED_ADD_RMS_NORM
} M4KernelFamily;

typedef struct {
    M4KernelFamily family;
    uint8_t nargs;
    uint8_t params_len;
    uint8_t elem_bytes;
    uint8_t is_inplace;
    uint16_t inplace_partner;
    uint8_t alias_a;
    uint8_t alias_b;
    uint16_t write_mask;
    uint16_t aux0; /* tile BM or head_dim or bits */
    uint16_t aux1; /* tile BN or trans_b */
} M4KernelMeta;

struct DfmM4Ctx {
    void *device;                                   /* CFBridgingRetain(id<MTLDevice>) */
    void *library;                                  /* CFBridgingRetain(id<MTLLibrary>) */
    void *null_buf;                                 /* CFBridgingRetain(id<MTLBuffer>) */
    void *psos[DFM_M4_KERNEL_COUNT];                /* CFBridgingRetain(id<MTLComputePipelineState>) */
    uint32_t max_tg_threads[DFM_M4_KERNEL_COUNT];
    uint64_t metallib_bytes;
    DfmM4Counters *counters;                        /* Borrowed from DfmRtState (NULL if standalone) */
    int fast_nax_ok;
    int staged_w4_ok;
    int prefill_nax_ok;
    int jit_ok;
    uint32_t jit_lang;
    int shader_validation;
    uint64_t registry_id;
    char device_name[128];
    char gpu_arch[64];
    char os_build[32];
};

static inline int dfm_m4_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return 1;
    }
    if (a > UINT64_MAX / b) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static inline int dfm_m4_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static inline int dfm_m4_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t *out) {
    uint64_t ab = 0;
    return dfm_m4_mul_u64(a, b, &ab) && dfm_m4_mul_u64(ab, c, out);
}

static inline int dfm_m4_mul4_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t *out) {
    uint64_t abc = 0;
    return dfm_m4_mul3_u64(a, b, c, &abc) && dfm_m4_mul_u64(abc, d, out);
}

static inline uint64_t dfm_m4_ceil_div_u64(uint64_t a, uint64_t b) {
    if (b == 0u || a == 0u) return 0u;
    return (a - 1u) / b + 1u;
}

static inline int dfm_m4_align16_u64(uint64_t a, uint64_t *out) {
    if (a > UINT64_MAX - 15u) return 0;
    *out = (a + 15u) & ~(uint64_t)15u;
    return 1;
}

static M4KernelMeta dfm_m4_kernel_meta(uint16_t kid) {
    M4KernelMeta m;
    memset(&m, 0, sizeof(m));
    m.inplace_partner = 0xFFFFu;
    m.alias_a = 0xFFu;
    m.alias_b = 0xFFu;

    if (kid <= 11u) {
        int is_w8 = (kid >= 6u);
        uint16_t base = is_w8 ? (uint16_t)(kid - 6u) : kid;
        m.family = is_w8 ? M4_FAM_QMM_W8_GEMV : M4_FAM_QMM_W4_GEMV;
        m.nargs = 6u;
        m.params_len = sizeof(M4QmmParams);
        m.elem_bytes = (base >= 4u) ? 4u : 2u;
        m.is_inplace = (uint8_t)(kid & 1u);
        m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
        m.alias_a = 4u;
        m.alias_b = 5u;
        m.write_mask = (uint16_t)(1u << 5);
        m.aux0 = is_w8 ? 8u : 4u;
        return m;
    }
    if (kid <= 31u) {
        m.nargs = 6u;
        m.params_len = sizeof(M4QmmParams);
        m.is_inplace = (uint8_t)(kid & 1u);
        m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
        m.alias_a = 4u;
        m.alias_b = 5u;
        m.write_mask = (uint16_t)(1u << 5);
        m.aux1 = 64u;
        if (kid <= 23u) {
            m.family = M4_FAM_QMM_W4_NAX;
            m.elem_bytes = 2u;
            uint16_t off = (uint16_t)((kid - 12u) % 6u);
            m.aux0 = (off < 2u) ? 64u : ((off < 4u) ? 128u : 32u);
        } else if (kid <= 27u) {
            m.family = M4_FAM_QMM_W8_NAX;
            m.elem_bytes = 2u;
            m.aux0 = 64u;
        } else if (kid <= 29u) {
            m.family = M4_FAM_QMM_W4_NAX;
            m.elem_bytes = 4u;
            m.aux0 = 32u;
        } else {
            m.family = M4_FAM_QMM_W8_NAX;
            m.elem_bytes = 4u;
            m.aux0 = 32u;
        }
        return m;
    }
    if (kid <= 43u) {
        m.family = M4_FAM_GEMM;
        m.nargs = 4u;
        m.params_len = sizeof(M4GemmParams);
        m.elem_bytes = (kid >= 40u) ? 4u : 2u;
        m.is_inplace = (uint8_t)(kid & 1u);
        m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
        m.alias_a = 2u;
        m.alias_b = 3u;
        m.write_mask = (uint16_t)(1u << 3);
        m.aux0 = (kid >= 40u) ? 32u : 64u;
        m.aux1 = (uint16_t)((((kid - 32u) / 2u) % 2u) == 0u ? 1u : 0u); /* 1=NT, 0=NN */
        return m;
    }
    switch (kid) {
        case DFM_M4_K_RMS_NORM_BF16:
        case DFM_M4_K_RMS_NORM_F16:
        case DFM_M4_K_RMS_NORM_F32:
            m.family = M4_FAM_RMS_NORM;
            m.nargs = 3u;
            m.params_len = sizeof(M4RmsNormParams);
            m.elem_bytes = (kid == DFM_M4_K_RMS_NORM_F32) ? 4u : 2u;
            m.inplace_partner = (uint16_t)(DFM_M4_K_RMS_NORM_BF16_INPLACE + (kid - DFM_M4_K_RMS_NORM_BF16));
            m.alias_a = 0u;
            m.alias_b = 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_RMS_NORM_BF16_INPLACE:
        case DFM_M4_K_RMS_NORM_F16_INPLACE:
        case DFM_M4_K_RMS_NORM_F32_INPLACE:
            m.family = M4_FAM_RMS_NORM;
            m.nargs = 3u;
            m.params_len = sizeof(M4RmsNormParams);
            m.elem_bytes = (kid == DFM_M4_K_RMS_NORM_F32_INPLACE) ? 4u : 2u;
            m.is_inplace = 1u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_QKV_POST_BF16:
        case DFM_M4_K_QKV_POST_F16:
        case DFM_M4_K_QKV_POST_F32:
            m.family = M4_FAM_QKV_POST;
            m.nargs = 13u;
            m.params_len = sizeof(M4QkvPostParams);
            m.elem_bytes = (kid == DFM_M4_K_QKV_POST_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 5) | (1u << 6) | (1u << 7) | (1u << 10) | (1u << 11));
            return m;
        case DFM_M4_K_FLASH_DECODE_SPLIT_BF16:
        case DFM_M4_K_FLASH_DECODE_SPLIT_F16:
        case DFM_M4_K_FLASH_DECODE_SPLIT_F32:
            m.family = M4_FAM_FLASH_DECODE_SPLIT;
            m.nargs = 7u;
            m.params_len = sizeof(M4FlashDecodeParams);
            m.elem_bytes = (kid == DFM_M4_K_FLASH_DECODE_SPLIT_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 4) | (1u << 5) | (1u << 6));
            return m;
        case DFM_M4_K_FLASH_DECODE_COMBINE_BF16:
        case DFM_M4_K_FLASH_DECODE_COMBINE_F16:
        case DFM_M4_K_FLASH_DECODE_COMBINE_F32:
            m.family = M4_FAM_FLASH_DECODE_COMBINE;
            m.nargs = 3u;
            m.params_len = sizeof(M4FlashDecodeParams);
            m.elem_bytes = (kid == DFM_M4_K_FLASH_DECODE_COMBINE_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_FLASH_PREFILL_D64_BF16:
        case DFM_M4_K_FLASH_PREFILL_D128_BF16:
        case DFM_M4_K_FLASH_PREFILL_D64_F16:
        case DFM_M4_K_FLASH_PREFILL_D128_F16:
        case DFM_M4_K_FLASH_PREFILL_D64_F32:
        case DFM_M4_K_FLASH_PREFILL_D128_F32:
            m.family = M4_FAM_FLASH_PREFILL;
            m.nargs = 5u;
            m.params_len = sizeof(M4FlashPrefillParams);
            m.elem_bytes = (kid >= DFM_M4_K_FLASH_PREFILL_D64_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 4);
            m.aux0 = ((kid - DFM_M4_K_FLASH_PREFILL_D64_BF16) & 1u) ? 128u : 64u;
            return m;
        case DFM_M4_K_SPLIT_SWIGLU_BF16:
        case DFM_M4_K_SPLIT_SWIGLU_F16:
        case DFM_M4_K_SPLIT_SWIGLU_F32:
            m.family = M4_FAM_SPLIT_SWIGLU;
            m.nargs = 2u;
            m.params_len = sizeof(M4SplitSwigluParams);
            m.elem_bytes = (kid == DFM_M4_K_SPLIT_SWIGLU_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_QUANT_DEQUANT_BF16:
        case DFM_M4_K_QUANT_DEQUANT_F16:
        case DFM_M4_K_QUANT_DEQUANT_F32:
            m.family = M4_FAM_QUANT_DEQUANT;
            m.nargs = 4u;
            m.params_len = sizeof(M4QuantDequantParams);
            m.elem_bytes = (kid == DFM_M4_K_QUANT_DEQUANT_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_GATHER_1D:
            m.family = M4_FAM_GATHER_1D;
            m.nargs = 3u;
            m.params_len = sizeof(M4Gather1DParams);
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_COPY_BYTES:
            m.family = M4_FAM_COPY_BYTES;
            m.nargs = 2u;
            m.params_len = sizeof(M4CopyBytesParams);
            m.alias_a = 0u;
            m.alias_b = 1u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_SLICE_ND:
            m.family = M4_FAM_SLICE_ND;
            m.nargs = 2u;
            m.params_len = sizeof(M4SliceNdParams);
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_PUT_SLICE_ND:
            m.family = M4_FAM_PUT_SLICE_ND;
            m.nargs = 3u;
            m.params_len = sizeof(M4PutSliceNdParams);
            m.write_mask = (uint16_t)(1u << 0);
            return m;
        case DFM_M4_K_IOTA_S64:
            m.family = M4_FAM_IOTA_S64;
            m.nargs = 1u;
            m.params_len = sizeof(M4IotaParams);
            m.write_mask = (uint16_t)(1u << 0);
            return m;
        case DFM_M4_K_IOTA_LE_MASK_U8:
            m.family = M4_FAM_IOTA_MASK;
            m.nargs = 2u;
            m.params_len = sizeof(M4IotaMaskParams);
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_ELEM_BINARY_BF16:
        case DFM_M4_K_ELEM_BINARY_F16:
        case DFM_M4_K_ELEM_BINARY_F32:
            m.family = M4_FAM_ELEM_BINARY;
            m.nargs = 3u;
            m.params_len = sizeof(M4ElemBinaryParams);
            m.elem_bytes = (kid == DFM_M4_K_ELEM_BINARY_F32) ? 4u : 2u;
            m.inplace_partner = (uint16_t)(DFM_M4_K_ELEM_BINARY_BF16_INPLACE + (kid - DFM_M4_K_ELEM_BINARY_BF16));
            m.alias_a = 0u;
            m.alias_b = 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_ELEM_BINARY_BF16_INPLACE:
        case DFM_M4_K_ELEM_BINARY_F16_INPLACE:
        case DFM_M4_K_ELEM_BINARY_F32_INPLACE:
            m.family = M4_FAM_ELEM_BINARY;
            m.nargs = 3u;
            m.params_len = sizeof(M4ElemBinaryParams);
            m.elem_bytes = (kid == DFM_M4_K_ELEM_BINARY_F32_INPLACE) ? 4u : 2u;
            m.is_inplace = 1u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_ELEM_UNARY_BF16:
        case DFM_M4_K_ELEM_UNARY_F16:
        case DFM_M4_K_ELEM_UNARY_F32:
            m.family = M4_FAM_ELEM_UNARY;
            m.nargs = 2u;
            m.params_len = sizeof(M4ElemUnaryParams);
            m.elem_bytes = (kid == DFM_M4_K_ELEM_UNARY_F32) ? 4u : 2u;
            m.inplace_partner = (uint16_t)(DFM_M4_K_ELEM_UNARY_BF16_INPLACE + (kid - DFM_M4_K_ELEM_UNARY_BF16));
            m.alias_a = 0u;
            m.alias_b = 1u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_ELEM_UNARY_BF16_INPLACE:
        case DFM_M4_K_ELEM_UNARY_F16_INPLACE:
        case DFM_M4_K_ELEM_UNARY_F32_INPLACE:
            m.family = M4_FAM_ELEM_UNARY;
            m.nargs = 2u;
            m.params_len = sizeof(M4ElemUnaryParams);
            m.elem_bytes = (kid == DFM_M4_K_ELEM_UNARY_F32_INPLACE) ? 4u : 2u;
            m.is_inplace = 1u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_CAST:
            m.family = M4_FAM_CAST;
            m.nargs = 2u;
            m.params_len = sizeof(M4CastParams);
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_ARG_REDUCE:
            m.family = M4_FAM_ARG_REDUCE;
            m.nargs = 2u;
            m.params_len = sizeof(M4ArgReduceParams);
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_QMM_W4_NAX_STAGED64_BF16:
        case DFM_M4_K_QMM_W4_NAX_STAGED64_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_NAX_STAGED64_F16:
        case DFM_M4_K_QMM_W4_NAX_STAGED64_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_STAGED64;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_NAX_STAGED64_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = 64u;
            m.aux1 = 64u;
            return m;
        case DFM_M4_K_ARG_REDUCE_PART:
            m.family = M4_FAM_ARG_REDUCE_PART;
            m.nargs = 3u;
            m.params_len = sizeof(M4ArgReduceParams);
            m.write_mask = (uint16_t)((1u << 1) | (1u << 2));
            return m;
        case DFM_M4_K_ARG_REDUCE_FINAL:
            m.family = M4_FAM_ARG_REDUCE_FINAL;
            m.nargs = 3u;
            m.params_len = sizeof(M4ArgReduceParams);
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_GEMV_G64_F16:
        case DFM_M4_K_QMM_W4_GEMV_G64_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_GEMV_G64;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_GEMV_G64_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64X2_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64X2_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_GEMV_G64X2_F16:
        case DFM_M4_K_QMM_W4_GEMV_G64X2_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_GEMV_G64X2;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_GEMV_G64X2_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_RMS_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_RMS_F16:
            m.family = M4_FAM_QMM_W4_GEMV_G64_FUSED;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmFusedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = 0u; /* RMSNorm + GEMV */
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_F16:
            m.family = M4_FAM_QMM_W4_GEMV_G64_FUSED;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmFusedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = 1u; /* GEMV + SwiGLU */
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_RMS_SWIGLU_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_RMS_SWIGLU_F16:
            m.family = M4_FAM_QMM_W4_GEMV_G64_FUSED;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmFusedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = 2u; /* RMSNorm + GEMV + SwiGLU */
            return m;
        case DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_BF16:
        case DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_F16:
        case DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_F32:
            m.family = M4_FAM_CAUSAL_DEPTHWISE_CONV1D;
            m.nargs = 6u;
            m.params_len = sizeof(M4Conv1dDwParams);
            m.elem_bytes = (kid == DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 4) | (1u << 5));
            return m;
        case DFM_M4_K_RMS_NORM_EX_BF16:
        case DFM_M4_K_RMS_NORM_EX_BF16_INPLACE:
        case DFM_M4_K_RMS_NORM_EX_F16:
        case DFM_M4_K_RMS_NORM_EX_F16_INPLACE:
        case DFM_M4_K_RMS_NORM_EX_F32:
        case DFM_M4_K_RMS_NORM_EX_F32_INPLACE:
            m.family = M4_FAM_RMS_NORM_EX;
            m.nargs = 5u;
            m.params_len = sizeof(M4RmsNormExParams);
            m.elem_bytes = (kid >= DFM_M4_K_RMS_NORM_EX_F32) ? 4u : 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_RMS_NORM_EX_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 0u;
            m.alias_b = 4u;
            m.write_mask = (uint16_t)(1u << 4);
            return m;
        case DFM_M4_K_GATED_DELTA_STEP_BF16:
        case DFM_M4_K_GATED_DELTA_STEP_F16:
        case DFM_M4_K_GATED_DELTA_STEP_F32:
            m.family = M4_FAM_GATED_DELTA_STEP;
            m.nargs = 10u;
            m.params_len = sizeof(M4GatedDeltaParams);
            m.elem_bytes = (kid == DFM_M4_K_GATED_DELTA_STEP_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 8) | (1u << 9));
            m.aux0 = 0u; /* general */
            return m;
        case DFM_M4_K_GATED_DELTA_PACKED_BF16:
        case DFM_M4_K_GATED_DELTA_PACKED_F16:
        case DFM_M4_K_GATED_DELTA_PACKED_F32:
            m.family = M4_FAM_GATED_DELTA_STEP;
            m.nargs = 10u;
            m.params_len = sizeof(M4GatedDeltaParams);
            m.elem_bytes = (kid == DFM_M4_K_GATED_DELTA_PACKED_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 8) | (1u << 9));
            m.aux0 = 1u; /* packed */
            return m;
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_BF16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_F16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_GEMV_SHORTK8;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_GEMV_SHORTK8_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_SHORTK16_BF16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK16_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK16_F16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK16_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_GEMV_SHORTK16;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_GEMV_SHORTK16_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_QUANT_GATHER_W4_BF16:
        case DFM_M4_K_QUANT_GATHER_W4_F16:
            m.family = M4_FAM_QUANT_GATHER_W4;
            m.nargs = 10u;
            m.params_len = sizeof(M4QuantGatherW4Params);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_TOP_K_NORM_F32:
        case DFM_M4_K_TOP_K_NORM_BF16:
        case DFM_M4_K_TOP_K_NORM_F16:
            m.family = M4_FAM_TOP_K_NORM;
            m.nargs = 3u;
            m.params_len = sizeof(M4TopKParams);
            m.elem_bytes = (kid == DFM_M4_K_TOP_K_NORM_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 1) | (1u << 2));
            return m;
        case DFM_M4_K_BF16_GEMV_F32:
            m.family = M4_FAM_BF16_GEMV_F32;
            m.nargs = 4u;
            m.params_len = sizeof(M4GemmMixedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_BF16_GEMM_F32:
            m.family = M4_FAM_BF16_GEMM_F32;
            m.nargs = 4u;
            m.params_len = sizeof(M4GemmMixedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_WEIGHTED_COMBINE_BF16:
        case DFM_M4_K_WEIGHTED_COMBINE_BF16_INPLACE:
        case DFM_M4_K_WEIGHTED_COMBINE_F16:
        case DFM_M4_K_WEIGHTED_COMBINE_F16_INPLACE:
        case DFM_M4_K_WEIGHTED_COMBINE_F32:
        case DFM_M4_K_WEIGHTED_COMBINE_F32_INPLACE:
            m.family = M4_FAM_WEIGHTED_COMBINE;
            m.nargs = 5u;
            m.params_len = sizeof(M4WeightedCombineParams);
            m.elem_bytes = (kid >= DFM_M4_K_WEIGHTED_COMBINE_F32) ? 4u : 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_WEIGHTED_COMBINE_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 2u;
            m.alias_b = 3u;
            m.write_mask = (uint16_t)(1u << 3);
            m.aux0 = (uint16_t)((kid - DFM_M4_K_WEIGHTED_COMBINE_BF16) / 2u); /* 0:bf16, 1:f16, 2:f32 */
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_DEC_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_DEC_F16:
            m.family = M4_FAM_GATHER_QMM_DEC;
            m.nargs = 7u;
            m.params_len = sizeof(M4GatherQmmDecParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 6);
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_GLU_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_GLU_F16:
            m.family = M4_FAM_GATHER_QMM_GLU;
            m.nargs = 9u;
            m.params_len = sizeof(M4GatherQmmGluParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 8);
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16_INPLACE:
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_F16:
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_F16_INPLACE:
            m.family = M4_FAM_GATHER_QMM_COMBINE;
            m.nargs = 9u;
            m.params_len = sizeof(M4GatherQmmCombineParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 6u;
            m.alias_b = 7u;
            m.write_mask = (uint16_t)(1u << 7);
            m.aux0 = (uint16_t)((kid - DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16) / 2u); /* 0:bf16, 1:f16 */
            return m;
        case DFM_M4_K_MOE_ROUTE_PLAN:
            m.family = M4_FAM_MOE_ROUTE_PLAN;
            m.nargs = 4u;
            m.params_len = sizeof(M4MoeRoutePlanParams);
            m.elem_bytes = 4u;
            m.write_mask = (uint16_t)((1u << 1) | (1u << 2) | (1u << 3));
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_EXPERT_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_EXPERT_F16:
            m.family = M4_FAM_GATHER_QMM_EXPERT;
            m.nargs = 9u;
            m.params_len = sizeof(M4GatherQmmExpertParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 8);
            return m;
        case DFM_M4_K_QKV_POST_EX_BF16:
        case DFM_M4_K_QKV_POST_EX_F16:
        case DFM_M4_K_QKV_POST_EX_F32:
            m.family = M4_FAM_QKV_POST_EX;
            m.nargs = 10u;
            m.params_len = sizeof(M4QkvPostExParams);
            m.elem_bytes = (kid == DFM_M4_K_QKV_POST_EX_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 6) | (1u << 7) | (1u << 8) | (1u << 9));
            return m;
        case DFM_M4_K_FLASH_DECODE_GQA_BF16:
        case DFM_M4_K_FLASH_DECODE_GQA_F16:
        case DFM_M4_K_FLASH_DECODE_GQA_F32:
            m.family = M4_FAM_FLASH_DECODE_GQA;
            m.nargs = 9u;
            m.params_len = sizeof(M4FlashDecodeGqaParams);
            m.elem_bytes = (kid == DFM_M4_K_FLASH_DECODE_GQA_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 6) | (1u << 7) | (1u << 8));
            return m;
        case DFM_M4_K_FLASH_DECODE_GQA_COMBINE_BF16:
        case DFM_M4_K_FLASH_DECODE_GQA_COMBINE_F16:
        case DFM_M4_K_FLASH_DECODE_GQA_COMBINE_F32:
            m.family = M4_FAM_FLASH_DECODE_GQA_COMBINE;
            m.nargs = 4u;
            m.params_len = sizeof(M4FlashDecodeGqaParams);
            m.elem_bytes = (kid == DFM_M4_K_FLASH_DECODE_GQA_COMBINE_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_FLASH_PREFILL_D256_BF16:
        case DFM_M4_K_FLASH_PREFILL_D256_F16:
            m.family = M4_FAM_FLASH_PREFILL_D256;
            m.nargs = 7u;
            m.params_len = sizeof(M4FlashPrefillD256Params);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 6);
            m.aux0 = 256u;
            return m;
        case DFM_M4_K_KEY_COMPRESS_APPEND_BF16:
        case DFM_M4_K_KEY_COMPRESS_APPEND_F16:
        case DFM_M4_K_KEY_COMPRESS_APPEND_F32:
            m.family = M4_FAM_KEY_COMPRESS_APPEND;
            m.nargs = 5u;
            m.params_len = sizeof(M4KeyCompressAppendParams);
            m.elem_bytes = (kid == DFM_M4_K_KEY_COMPRESS_APPEND_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 3) | (1u << 4));
            return m;
        case DFM_M4_K_BLOCK_SCORE_RELU_BF16:
        case DFM_M4_K_BLOCK_SCORE_RELU_F16:
        case DFM_M4_K_BLOCK_SCORE_RELU_F32:
            m.family = M4_FAM_BLOCK_SCORE_RELU;
            m.nargs = 5u;
            m.params_len = sizeof(M4BlockScoreReluParams);
            m.elem_bytes = (kid == DFM_M4_K_BLOCK_SCORE_RELU_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 4);
            return m;
        case DFM_M4_K_TOPK_SELECT_LARGE_F32:
            m.family = M4_FAM_TOPK_SELECT_LARGE_F32;
            m.nargs = 3u;
            m.params_len = sizeof(M4TopkSelectLargeParams);
            m.elem_bytes = 4u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_BF16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_F16:
            m.family = M4_FAM_QMM_W4_GEMV_SHORTK8_GMIX;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmShortkGmixParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_GATED_GROUP_MEAN_BF16:
        case DFM_M4_K_GATED_GROUP_MEAN_F16:
        case DFM_M4_K_GATED_GROUP_MEAN_F32:
            m.family = M4_FAM_GATED_GROUP_MEAN;
            m.nargs = 3u;
            m.params_len = sizeof(M4GatedGroupMeanParams);
            m.elem_bytes = (kid == DFM_M4_K_GATED_GROUP_MEAN_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_BCAST_GATED_ADD_BF16:
        case DFM_M4_K_BCAST_GATED_ADD_BF16_INPLACE:
        case DFM_M4_K_BCAST_GATED_ADD_F16:
        case DFM_M4_K_BCAST_GATED_ADD_F16_INPLACE:
        case DFM_M4_K_BCAST_GATED_ADD_F32:
        case DFM_M4_K_BCAST_GATED_ADD_F32_INPLACE:
            m.family = M4_FAM_BCAST_GATED_ADD;
            m.nargs = 4u;
            m.params_len = sizeof(M4BcastGatedAddParams);
            m.elem_bytes = (kid >= DFM_M4_K_BCAST_GATED_ADD_F32) ? 4u : 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_BCAST_GATED_ADD_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 0u;
            m.alias_b = 3u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_QMM_W4_NAX_STAGED64_PART_BF16:
        case DFM_M4_K_QMM_W4_NAX_STAGED64_PART_F16:
            m.family = M4_FAM_QMM_W4_STAGED64_PART;
            m.nargs = 5u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 4);
            m.aux0 = 64u;
            m.aux1 = 64u;
            return m;
        case DFM_M4_K_SPLITK_REDUCE_BF16:
        case DFM_M4_K_SPLITK_REDUCE_BF16_INPLACE:
        case DFM_M4_K_SPLITK_REDUCE_F16:
        case DFM_M4_K_SPLITK_REDUCE_F16_INPLACE:
            m.family = M4_FAM_SPLITK_REDUCE;
            m.nargs = 3u;
            m.params_len = sizeof(M4SplitkReduceParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_SPLITK_REDUCE_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 1u;
            m.alias_b = 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16_INPLACE:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16_INPLACE:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F32:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F32_INPLACE:
            m.family = M4_FAM_BCAST_GATED_ADD_RMS_NORM;
            m.nargs = 6u;
            m.params_len = sizeof(M4BcastGatedAddRmsNormParams);
            m.elem_bytes = (kid >= DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F32) ? 4u : 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 0u;
            m.alias_b = 4u;
            m.write_mask = (uint16_t)((1u << 4) | (1u << 5));
            return m;
        default:
            return m;
    }
}

typedef struct {
    void *mtl_buf;
    uint64_t abs_offset;
    uint64_t rel_offset;
    uint64_t length;
    uint8_t space;
    uint8_t flags;
    uint8_t is_null;
    uint16_t slot;
} DfmM4ResolvedArg;

static int32_t dfm_m4_resolve_arg(
    const DfmM4Ctx *ctx,
    const DfmM4Arg *arg,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    DfmM4ResolvedArg *out
) {
    const DfmM4BufBinding *b = NULL;
    if (arg->reserved != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    if (arg->space == DFM_M4_SPACE_NULL) {
        if (arg->slot != 0u || arg->offset != 0u || arg->length != 0u) {
            return DFM_M4_E_BOUNDS;
        }
        out->mtl_buf = ctx->null_buf;
        out->abs_offset = 0;
        out->rel_offset = 0;
        out->length = 0;
        out->space = arg->space;
        out->flags = arg->flags;
        out->is_null = 1;
        out->slot = 0;
        return DFM_M4_OK;
    } else if (arg->space == DFM_M4_SPACE_IN) {
        if (arg->slot >= num_inputs) return DFM_M4_E_BOUNDS;
        b = &inputs[arg->slot];
    } else if (arg->space == DFM_M4_SPACE_OUT) {
        if (arg->slot >= num_outputs) return DFM_M4_E_BOUNDS;
        b = &outputs[arg->slot];
    } else if (arg->space == DFM_M4_SPACE_SCRATCH) {
        b = scratch;
    } else {
        return DFM_M4_E_BOUNDS;
    }

    if (!b || !b->supported) {
        return DFM_M4_E_UNSUPPORTED;
    }
    /* Strict overflow-safe logical bounds validation (disallow offset >= logical_len on nonempty buffers). */
    if ((b->logical_len > 0u && arg->offset >= b->logical_len) ||
        arg->offset > b->logical_len ||
        arg->length > b->logical_len - arg->offset) {
        return DFM_M4_E_BOUNDS;
    }
    if (b->mtl_buf == NULL) {
        if (arg->offset != 0 || arg->length != 0) {
            return DFM_M4_E_UNSUPPORTED;
        }
        out->mtl_buf = ctx->null_buf;
        out->abs_offset = 0;
        out->rel_offset = 0;
        out->length = 0;
        out->space = arg->space;
        out->flags = arg->flags;
        out->is_null = 1;
        out->slot = arg->slot;
        return DFM_M4_OK;
    }
    /*
     * Overflow-safe physical MTLBuffer capacity check (mandatory for slab sub-bindings).
     * Metal requires setBuffer offset < buffer.length for every active binding.
     */
    if (b->base_offset >= b->mtl_cap ||
        arg->offset >= b->mtl_cap - b->base_offset ||
        arg->length > b->mtl_cap - b->base_offset - arg->offset) {
        return DFM_M4_E_BOUNDS;
    }
    if (arg->length == 0u) {
        out->mtl_buf = ctx->null_buf;
        out->abs_offset = 0;
        out->rel_offset = 0;
        out->length = 0;
        out->space = arg->space;
        out->flags = arg->flags;
        out->is_null = 1;
        out->slot = arg->slot;
        return DFM_M4_OK;
    }
    out->mtl_buf = b->mtl_buf;
    out->abs_offset = b->base_offset + arg->offset;
    out->rel_offset = arg->offset;
    out->length = arg->length;
    out->space = arg->space;
    out->flags = arg->flags;
    out->is_null = 0;
    out->slot = arg->slot;
    return DFM_M4_OK;
}

static int dfm_m4_ranges_overlap(const DfmM4ResolvedArg *a, const DfmM4ResolvedArg *b) {
    if (a->is_null || b->is_null) return 0;
    if (a->mtl_buf != b->mtl_buf) return 0;
    if (a->length == 0 || b->length == 0) return 0;
    uint64_t a_end = a->abs_offset + a->length;
    uint64_t b_end = b->abs_offset + b->length;
    return (a->abs_offset < b_end) && (b->abs_offset < a_end);
}

static int dfm_m4_binding_overlaps_arg(const DfmM4BufBinding *b, const DfmM4ResolvedArg *a) {
    if (!b || !b->supported || b->mtl_buf == NULL || b->logical_len == 0u) return 0;
    if (!a || a->is_null || a->mtl_buf == NULL || a->length == 0u) return 0;
    if (b->mtl_buf != a->mtl_buf) return 0;
    uint64_t b_end = 0, a_end = 0;
    if (!dfm_m4_add_u64(b->base_offset, b->logical_len, &b_end) ||
        !dfm_m4_add_u64(a->abs_offset, a->length, &a_end)) {
        return 1;
    }
    return (b->base_offset < a_end) && (a->abs_offset < b_end);
}

static int dfm_m4_bindings_overlap(const DfmM4BufBinding *a, const DfmM4BufBinding *b) {
    if (!a || !b || !a->supported || !b->supported) return 0;
    if (a->mtl_buf == NULL || b->mtl_buf == NULL) return 0;
    if (a->logical_len == 0u || b->logical_len == 0u) return 0;
    if (a->mtl_buf != b->mtl_buf) return 0;
    uint64_t a_end = 0, b_end = 0;
    if (!dfm_m4_add_u64(a->base_offset, a->logical_len, &a_end) ||
        !dfm_m4_add_u64(b->base_offset, b->logical_len, &b_end)) {
        return 1;
    }
    return (a->base_offset < b_end) && (b->base_offset < a_end);
}

static int dfm_m4_binding_within(const DfmM4BufBinding *inner, const DfmM4BufBinding *outer) {
    if (!inner || !outer || !inner->supported || !outer->supported) return 0;
    if (inner->mtl_buf == NULL || outer->mtl_buf == NULL) return 0;
    if (inner->mtl_buf != outer->mtl_buf) return 0;
    if (inner->logical_len == 0u) return 1;
    uint64_t in_end = 0, out_end = 0;
    if (!dfm_m4_add_u64(inner->base_offset, inner->logical_len, &in_end) ||
        !dfm_m4_add_u64(outer->base_offset, outer->logical_len, &out_end)) {
        return 0;
    }
    return (inner->base_offset >= outer->base_offset && in_end <= out_end) ? 1 : 0;
}

typedef struct {
    uint64_t s;
    uint64_t e;
} M4ByteRange;

typedef struct {
    M4ByteRange *items;
    size_t count;
    size_t cap;
    M4ByteRange stack_buf[64];
} M4RangeSet;

static void dfm_m4_rset_init(M4RangeSet *rs) {
    rs->items = rs->stack_buf;
    rs->count = 0;
    rs->cap = 64;
}

static void dfm_m4_rset_destroy(M4RangeSet *rs) {
    if (rs->items != rs->stack_buf) {
        free(rs->items);
    }
    rs->items = rs->stack_buf;
    rs->count = 0;
    rs->cap = 64;
}

static int dfm_m4_rset_covers(const M4RangeSet *rs, uint64_t s, uint64_t e) {
    if (s >= e) return 1;
    size_t lo = 0, hi = rs->count;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (rs->items[mid].e <= s) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (lo < rs->count && rs->items[lo].s <= s && rs->items[lo].e >= e) ? 1 : 0;
}

static int dfm_m4_rset_add(M4RangeSet *rs, uint64_t s, uint64_t e) {
    if (s >= e) return 1;
    size_t pos = 0;
    while (pos < rs->count && rs->items[pos].e < s) {
        pos++;
    }
    size_t end_pos = pos;
    uint64_t ns = s, ne = e;
    while (end_pos < rs->count && rs->items[end_pos].s <= ne) {
        if (rs->items[end_pos].s < ns) ns = rs->items[end_pos].s;
        if (rs->items[end_pos].e > ne) ne = rs->items[end_pos].e;
        end_pos++;
    }
    size_t removed = end_pos - pos;
    size_t new_count = rs->count - removed + 1u;
    if (new_count > rs->cap) {
        size_t new_cap = rs->cap * 2u;
        while (new_cap < new_count) new_cap *= 2u;
        M4ByteRange *nb = (M4ByteRange *)malloc(new_cap * sizeof(M4ByteRange));
        if (!nb) return 0;
        memcpy(nb, rs->items, rs->count * sizeof(M4ByteRange));
        if (rs->items != rs->stack_buf) free(rs->items);
        rs->items = nb;
        rs->cap = new_cap;
    }
    if (end_pos < rs->count) {
        memmove(&rs->items[pos + 1u], &rs->items[end_pos], (rs->count - end_pos) * sizeof(M4ByteRange));
    }
    rs->items[pos].s = ns;
    rs->items[pos].e = ne;
    rs->count = new_count;
    return 1;
}

static inline int dfm_m4_f32_is_pos_finite(uint32_t bits) {
    uint32_t exp = bits & 0x7F800000u;
    return ((bits & 0x80000000u) == 0u) && (exp != 0u) && (exp != 0x7F800000u);
}

static inline int dfm_m4_f32_is_pos_normal_f16(uint32_t bits) {
    /* IEEE-754 binary16 positive normal finite range: [2^-14, 65504.0]. */
    return ((bits & 0x80000000u) == 0u) && (bits >= 0x38800000u) && (bits <= 0x477FE000u);
}

static inline int dfm_m4_f32_is_finite_f16(uint32_t bits) {
    return (bits & 0x7FFFFFFFu) <= 0x477FE000u;
}

static inline int dfm_m4_f32_is_nonneg_finite(uint32_t bits) {
    return ((bits & 0x7F800000u) != 0x7F800000u) &&
           (((bits & 0x80000000u) == 0u) || ((bits & 0x7FFFFFFFu) == 0u));
}

static inline int dfm_m4_need_buf(const DfmM4ResolvedArg *ra, uint64_t req_bytes, uint64_t align_bytes) {
    if (req_bytes == 0u) return 1;
    if (ra->is_null || ra->length < req_bytes) return 0;
    if (align_bytes > 1u && (ra->abs_offset % align_bytes) != 0u) return 0;
    return 1;
}

static inline uint32_t dfm_m4_cast_eb(uint32_t code) {
    switch (code) {
        case 0u: case 1u: return 2u;
        case 2u: case 3u: case 6u: return 4u;
        case 4u: return 8u;
        case 5u: return 1u;
        default: return 0u;
    }
}

static inline uint32_t dfm_m4_arg_in_eb(uint32_t code) {
    switch (code) {
        case 0u: case 1u: return 2u;
        case 2u: case 3u: return 4u;
        case 4u: return 8u;
        default: return 0u;
    }
}

/*
 * Validates shader parameter block against resolved argument footprints, alignments,
 * exact dispatch geometry, intra-argument write safety, and authoritative read/write
 * roles. Outputs exact per-argument read_bytes and full_write_bytes for sequential
 * initialization and plan-wide donation liveness tracking.
 */
static int32_t dfm_m4_validate_kernel_params(
    const M4KernelMeta *meta,
    const DfmM4Cmd *cmd,
    uint64_t tg_total,
    const DfmM4ResolvedArg *rargs,
    uint16_t *out_eff_read_mask,
    uint16_t *out_eff_write_mask,
    uint16_t *out_full_write_mask,
    uint64_t out_read_bytes[DFM_M4_MAX_ARGS],
    uint64_t out_write_bytes[DFM_M4_MAX_ARGS]
) {
    uint16_t rmask = 0u;
    uint16_t wmask = meta->write_mask;
    uint16_t full_wmask = 0u;
    uint64_t req = 0u;
    uint64_t eb = meta->elem_bytes;
    uint16_t kid = cmd->kernel_id;
    memset(out_read_bytes, 0, sizeof(uint64_t) * DFM_M4_MAX_ARGS);
    memset(out_write_bytes, 0, sizeof(uint64_t) * DFM_M4_MAX_ARGS);

    if (meta->family != M4_FAM_QMM_W4_STAGED64 &&
        meta->family != M4_FAM_QMM_W4_STAGED64_PART) {
        if (cmd->tg[1] != 1u || cmd->tg[2] != 1u) {
            return DFM_M4_E_BOUNDS;
        }
    }

    switch (meta->family) {
        case M4_FAM_QMM_W4_GEMV:
        case M4_FAM_QMM_W8_GEMV:
        case M4_FAM_QMM_W4_NAX:
        case M4_FAM_QMM_W8_NAX:
        case M4_FAM_QMM_W4_STAGED64:
        case M4_FAM_QMM_W4_GEMV_G64:
        case M4_FAM_QMM_W4_GEMV_G64X2:
        case M4_FAM_QMM_W4_GEMV_SHORTK8:
        case M4_FAM_QMM_W4_GEMV_SHORTK16: {
            M4QmmParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.group_size != 32u && p.group_size != 64u && p.group_size != 128u) return DFM_M4_E_BOUNDS;
            if (p.has_bias > 1u || p.epilogue > 2u || p.M == 0u || p.N == 0u ||
                p.pad0 != 0u || p.pad1 != 0u) return DFM_M4_E_BOUNDS;
            if (meta->is_inplace && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 2u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) return DFM_M4_E_BOUNDS;
            int is_w8 = (meta->family == M4_FAM_QMM_W8_GEMV || meta->family == M4_FAM_QMM_W8_NAX);
            uint32_t k_pack_div = is_w8 ? 4u : 8u;
            uint32_t k_align = is_w8 ? 16u : 32u;
            if (p.K > 0u && ((p.K % p.group_size) != 0u || (p.K % k_align) != 0u)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->family == M4_FAM_QMM_W4_GEMV_G64 ||
                meta->family == M4_FAM_QMM_W4_GEMV_G64X2 ||
                meta->family == M4_FAM_QMM_W4_GEMV_SHORTK8 ||
                meta->family == M4_FAM_QMM_W4_GEMV_SHORTK16) {
                uint64_t tg_need = (meta->family == M4_FAM_QMM_W4_GEMV_G64) ? 64u : 128u;
                uint64_t rpt = 2u;
                if (meta->family == M4_FAM_QMM_W4_GEMV_SHORTK8) rpt = 16u;
                else if (meta->family == M4_FAM_QMM_W4_GEMV_SHORTK16) rpt = 8u;
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rpt);
                if (tg_total != tg_need || p.M != 1u || p.K == 0u || p.group_size != 64u ||
                    (p.K % 64u) != 0u || cmd->grid[0] != gx_need ||
                    cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
                if ((rargs[0].abs_offset & 7u) != 0u) return DFM_M4_E_BOUNDS;
            } else if (meta->family == M4_FAM_QMM_W4_GEMV || meta->family == M4_FAM_QMM_W8_GEMV) {
                if (tg_total != 128u || p.M > 8u) return DFM_M4_E_BOUNDS;
                uint64_t rows_per_tg = (p.M == 1u && is_w8) ? 8u : 4u;
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
                if (cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (meta->family == M4_FAM_QMM_W4_STAGED64) {
                if (tg_total != 128u || cmd->tg[0] != 32u || cmd->tg[1] != 4u || cmd->tg[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
                if (p.K == 0u || p.group_size != 64u || !p.has_bias ||
                    (p.K % 64u) != 0u ||
                    p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, 64u);
                uint64_t gy_need = dfm_m4_ceil_div_u64(p.M, 64u);
                if (cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
                if ((rargs[0].abs_offset & 7u) != 0u || (rargs[5].abs_offset & 7u) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!meta->is_inplace && p.epilogue == 1u && (rargs[4].abs_offset & 7u) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (tg_total != 128u) return DFM_M4_E_BOUNDS;
                if (p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t tiles_n = dfm_m4_ceil_div_u64(p.N, meta->aux1);
                uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, meta->aux0);
                uint64_t prod_tiles = 0;
                if (!dfm_m4_mul_u64(tiles_m, tiles_n, &prod_tiles) ||
                    prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u ||
                    cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.K > 0u) {
                uint64_t x_req = 0, w_req = 0, s_req = 0;
                if (!dfm_m4_mul3_u64(p.M, p.K, eb, &x_req) || !dfm_m4_need_buf(&rargs[0], x_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!dfm_m4_mul3_u64(p.N, p.K / k_pack_div, 4u, &w_req) || !dfm_m4_need_buf(&rargs[1], w_req, 16u)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!dfm_m4_mul3_u64(p.N, p.K / p.group_size, eb, &s_req) || !dfm_m4_need_buf(&rargs[2], s_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
                out_read_bytes[0] = x_req;
                out_read_bytes[1] = w_req;
                out_read_bytes[2] = s_req;
                if (p.has_bias) {
                    if (!dfm_m4_need_buf(&rargs[3], s_req, eb)) return DFM_M4_E_BOUNDS;
                    rmask |= (uint16_t)(1u << 3);
                    out_read_bytes[3] = s_req;
                }
            }
            if (!dfm_m4_mul3_u64(p.M, p.N, eb, &req) || !dfm_m4_need_buf(&rargs[5], req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 5);
                out_read_bytes[5] = req;
            } else if (p.epilogue == 1u) {
                if (!dfm_m4_need_buf(&rargs[4], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = req;
            }
            full_wmask |= (uint16_t)(1u << 5);
            out_write_bytes[5] = req;
            break;
        }
        case M4_FAM_QMM_W4_GEMV_G64_FUSED: {
            M4QmmFusedParams p;
            memcpy(&p, cmd->params, sizeof(p));
            int has_rms = (meta->aux0 == 0u || meta->aux0 == 2u);
            int has_swiglu = (meta->aux0 == 1u || meta->aux0 == 2u);
            uint64_t rpt = (meta->aux0 == 0u) ? 2u : 1u;
            if (tg_total != 128u || p.N == 0u || p.K == 0u || (p.K % 64u) != 0u ||
                p.w_rows == 0u || p.has_bias > 1u || (p.flags & ~0xFu) != 0u ||
                p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_rms) {
                if (p.K > 4096u || p.has_bias != 1u || (p.flags & 0xEu) != 2u ||
                    p.gamma_shift_bits != 0u ||
                    !dfm_m4_f32_is_pos_finite(p.denom_bits) ||
                    !dfm_m4_f32_is_nonneg_finite(p.eps_bits)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if ((p.flags & 0xEu) != 0u || p.eps_bits != 0u ||
                    p.denom_bits != 0u || p.gamma_shift_bits != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (has_swiglu) {
                uint64_t g_end = 0u, u_end = 0u;
                if (!dfm_m4_add_u64(p.gate_off, p.N, &g_end) || g_end > p.w_rows ||
                    !dfm_m4_add_u64(p.up_off, p.N, &u_end) || u_end > p.w_rows) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if ((p.flags & 1u) != 0u || p.gate_off != 0u || p.up_off != 0u || p.w_rows != p.N) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rpt);
            if (cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, out_req = 0u;
            if (!dfm_m4_mul_u64(p.K, eb, &x_req) || !dfm_m4_need_buf(&rargs[0], x_req, 8u)) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_rms && (p.flags & 2u) != 0u) {
                if (!dfm_m4_need_buf(&rargs[1], x_req, 8u)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = x_req;
            }
            if (!dfm_m4_mul3_u64(p.w_rows, p.K / 8u, 4u, &w_req) ||
                !dfm_m4_need_buf(&rargs[2], w_req, 16u)) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul3_u64(p.w_rows, p.K / 64u, eb, &s_req) ||
                !dfm_m4_need_buf(&rargs[3], s_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[4], s_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = s_req;
            }
            if (!dfm_m4_mul_u64(p.N, eb, &out_req) || !dfm_m4_need_buf(&rargs[5], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 2) | (1u << 3));
            out_read_bytes[0] = x_req;
            out_read_bytes[2] = w_req;
            out_read_bytes[3] = s_req;
            full_wmask |= (uint16_t)(1u << 5);
            out_write_bytes[5] = out_req;
            break;
        }
        case M4_FAM_GEMM: {
            M4GemmParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.epilogue > 2u || p.M == 0u || p.N == 0u || p.batch_count == 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 2u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) return DFM_M4_E_BOUNDS;
            if (p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t tiles_n = dfm_m4_ceil_div_u64(p.N, meta->aux0);
            uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, meta->aux0);
            uint64_t prod_tiles = 0;
            if (!dfm_m4_mul_u64(tiles_m, tiles_n, &prod_tiles) ||
                prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u ||
                cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m || cmd->grid[2] != p.batch_count) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t mk = 0, kn = 0, mn = 0;
            if (!dfm_m4_mul_u64(p.M, p.K, &mk) ||
                !dfm_m4_mul_u64(p.K, p.N, &kn) ||
                !dfm_m4_mul_u64(p.M, p.N, &mn)) {
                return DFM_M4_E_BOUNDS;
            }
            /* Prevent concurrent cross-batch output write races (out_batch_stride == 0 or overlapping). */
            if (p.batch_count > 1u && (uint64_t)p.out_batch_stride < mn) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t a_elems = mk, b_elems = kn, o_elems = mn;
            if (p.batch_count > 1u) {
                uint64_t bm1 = (uint64_t)(p.batch_count - 1u);
                uint64_t sa = 0, sb = 0, so = 0;
                if (!dfm_m4_mul_u64(bm1, p.a_batch_stride, &sa) || !dfm_m4_add_u64(sa, mk, &a_elems) ||
                    !dfm_m4_mul_u64(bm1, p.b_batch_stride, &sb) || !dfm_m4_add_u64(sb, kn, &b_elems) ||
                    !dfm_m4_mul_u64(bm1, p.out_batch_stride, &so) || !dfm_m4_add_u64(so, mn, &o_elems)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.K > 0u) {
                uint64_t a_req = 0, b_req = 0;
                if (!dfm_m4_mul_u64(a_elems, eb, &a_req) || !dfm_m4_need_buf(&rargs[0], a_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!dfm_m4_mul_u64(b_elems, eb, &b_req) || !dfm_m4_need_buf(&rargs[1], b_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_read_bytes[0] = a_req;
                out_read_bytes[1] = b_req;
            }
            if (!dfm_m4_mul_u64(o_elems, eb, &req) || !dfm_m4_need_buf(&rargs[3], req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = req;
            } else if (p.epilogue == 1u) {
                if (!dfm_m4_need_buf(&rargs[2], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = req;
            }
            uint64_t contig_out = 0;
            if (dfm_m4_mul3_u64(p.batch_count, mn, eb, &contig_out) &&
                (p.batch_count == 1u || (uint64_t)p.out_batch_stride == mn)) {
                full_wmask |= (uint16_t)(1u << 3);
                out_write_bytes[3] = contig_out;
            }
            break;
        }
        case M4_FAM_RMS_NORM: {
            M4RmsNormParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 256u || p.rows == 0u || p.cols == 0u ||
                cmd->grid[0] != p.rows || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul3_u64(p.rows, p.cols, eb, &req)) return DFM_M4_E_BOUNDS;
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = req;
            }
            if (p.has_gamma) {
                uint64_t greq = 0;
                if (!dfm_m4_mul_u64(p.cols, eb, &greq) || !dfm_m4_need_buf(&rargs[1], greq, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = greq;
            }
            if (!dfm_m4_need_buf(&rargs[2], req, eb)) return DFM_M4_E_BOUNDS;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = req;
            break;
        }
        case M4_FAM_QKV_POST: {
            M4QkvPostParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.half_d == 0u) return DFM_M4_E_BOUNDS;
            uint64_t dim = 0, tot_rows = 0;
            if (!dfm_m4_mul_u64(p.half_d, 2u, &dim)) return DFM_M4_E_BOUNDS;
            if (!dfm_m4_add_u64(p.q_rows, (uint64_t)p.kv_rows * 2u, &tot_rows)) return DFM_M4_E_BOUNDS;
            if (tot_rows == 0u || tot_rows > UINT32_MAX) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(tot_rows, 4u);
            if (cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t k_s = (p.k_seq_dim > 0u) ? p.k_seq_dim : p.S;
            uint64_t sh_q = 0, sh_kv = 0;
            if (!dfm_m4_mul_u64(p.S, p.H_q, &sh_q) || !dfm_m4_mul_u64(k_s, p.H_kv, &sh_kv)) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.q_rows > 0u && (p.S == 0u || p.H_q == 0u || sh_q > UINT32_MAX)) ||
                (p.kv_rows > 0u && (k_s == 0u || p.H_kv == 0u || sh_kv > UINT32_MAX))) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            wmask = 0u;
            if (p.q_rows > 0u) wmask |= (uint16_t)(1u << 5);
            if (p.kv_rows > 0u) wmask |= (uint16_t)((1u << 6) | (1u << 7));
            if ((fl & (1u << 9)) != 0u && p.kv_rows > 0u) wmask |= (uint16_t)(1u << 10);
            if ((fl & (1u << 10)) != 0u && p.kv_rows > 0u) wmask |= (uint16_t)(1u << 11);

            /* Helper checks for q_in (0), k_in (1), v_in (2) */
            const uint32_t in_rows[3] = { p.q_rows, p.kv_rows, p.kv_rows };
            const uint32_t sl_st[3] = { p.q_slice_stride, p.k_slice_stride, p.v_slice_stride };
            const uint32_t sl_of[3] = { p.q_slice_off, p.k_slice_off, p.v_slice_off };
            const uint32_t sl_hd[3] = { p.q_slice_heads, p.k_slice_heads, p.v_slice_heads };
            for (int k = 0; k < 3; k++) {
                if (in_rows[k] == 0u) continue;
                uint64_t max_elems = 0;
                if (sl_st[k] == 0u) {
                    if (!dfm_m4_mul_u64(in_rows[k], dim, &max_elems)) return DFM_M4_E_BOUNDS;
                } else {
                    uint64_t slice_span = 0;
                    if (sl_hd[k] == 0u || !dfm_m4_mul_u64(sl_hd[k], dim, &slice_span) ||
                        (uint64_t)sl_st[k] < slice_span) {
                        return DFM_M4_E_BOUNDS;
                    }
                    uint32_t last = in_rows[k] - 1u;
                    uint64_t tok = last / sl_hd[k];
                    uint64_t hd = last % sl_hd[k];
                    uint64_t t1 = 0, t2 = 0, t3 = 0, cand1 = 0;
                    if (!dfm_m4_mul_u64(tok, sl_st[k], &t1) ||
                        !dfm_m4_add_u64(t1, sl_of[k], &t2) ||
                        !dfm_m4_mul_u64(hd + 1u, dim, &t3) ||
                        !dfm_m4_add_u64(t2, t3, &cand1)) {
                        return DFM_M4_E_BOUNDS;
                    }
                    max_elems = cand1;
                    if (tok > 0u) {
                        uint64_t p1 = 0, p2 = 0, cand2 = 0;
                        if (!dfm_m4_mul_u64(tok - 1u, sl_st[k], &p1) ||
                            !dfm_m4_add_u64(p1, sl_of[k], &p2) ||
                            !dfm_m4_add_u64(p2, slice_span, &cand2)) {
                            return DFM_M4_E_BOUNDS;
                        }
                        if (cand2 > max_elems) max_elems = cand2;
                    }
                }
                if (!dfm_m4_mul_u64(max_elems, eb, &req) || !dfm_m4_need_buf(&rargs[k], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << k);
                out_read_bytes[k] = req;
            }
            /* Validate cos (3) and sin (4) max offsets */
            uint64_t cs_span = ((fl & (1u << 6)) != 0u) ? dim : (uint64_t)p.half_d;
            uint64_t cos_tail = ((fl & (1u << 7)) != 0u) ? 1u : cs_span;
            uint64_t sin_tail = ((fl & (1u << 8)) != 0u) ? 1u : cs_span;
            uint64_t max_cos_req = 0u, max_sin_req = 0u;
            for (int which = 0; which < 2; which++) {
                uint32_t nr = (which == 0) ? p.q_rows : p.kv_rows;
                if (nr == 0u) continue;
                uint32_t S_cur = (which == 0) ? p.S : k_s;
                uint32_t H_cur = (which == 0) ? p.H_q : p.H_kv;
                uint64_t sh_cur = (uint64_t)S_cur * (uint64_t)H_cur;
                uint64_t max_b = (uint64_t)(nr - 1u) / sh_cur;
                uint64_t max_s = (max_b > 0u) ? (uint64_t)(S_cur - 1u) : (((uint64_t)(nr - 1u) % sh_cur) / H_cur);
                uint64_t max_h = (max_b > 0u || max_s > 0u) ? (uint64_t)(H_cur - 1u) : ((uint64_t)(nr - 1u) % H_cur);
                uint64_t c0 = 0, c1 = 0, c2 = 0, cs = 0, ct = 0;
                if (!dfm_m4_mul_u64(max_b, p.cos_sb, &c0) ||
                    !dfm_m4_mul_u64(max_s, p.cos_ss, &c1) ||
                    !dfm_m4_mul_u64(max_h, p.cos_sh, &c2) ||
                    !dfm_m4_add_u64(c0, c1, &cs) || !dfm_m4_add_u64(cs, c2, &cs) ||
                    !dfm_m4_add_u64(cs, cos_tail, &ct) ||
                    !dfm_m4_mul_u64(ct, eb, &req) || !dfm_m4_need_buf(&rargs[3], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (req > max_cos_req) max_cos_req = req;
                if (!dfm_m4_mul_u64(max_b, p.sin_sb, &c0) ||
                    !dfm_m4_mul_u64(max_s, p.sin_ss, &c1) ||
                    !dfm_m4_mul_u64(max_h, p.sin_sh, &c2) ||
                    !dfm_m4_add_u64(c0, c1, &cs) || !dfm_m4_add_u64(cs, c2, &cs) ||
                    !dfm_m4_add_u64(cs, sin_tail, &ct) ||
                    !dfm_m4_mul_u64(ct, eb, &req) || !dfm_m4_need_buf(&rargs[4], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (req > max_sin_req) max_sin_req = req;
            }
            if (max_cos_req > 0u) {
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = max_cos_req;
            }
            if (max_sin_req > 0u) {
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = max_sin_req;
            }
            if (p.q_rows > 0u) {
                if (!dfm_m4_mul3_u64(p.q_rows, dim, eb, &req) || !dfm_m4_need_buf(&rargs[5], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                full_wmask |= (uint16_t)(1u << 5);
                out_write_bytes[5] = req;
            }
            if ((fl & (1u << 2)) != 0u) {
                if (!dfm_m4_mul_u64(dim, eb, &req) || !dfm_m4_need_buf(&rargs[8], req, eb)) return DFM_M4_E_BOUNDS;
                if (p.q_rows > 0u) {
                    rmask |= (uint16_t)(1u << 8);
                    out_read_bytes[8] = req;
                }
            }
            if ((fl & (1u << 3)) != 0u) {
                if (!dfm_m4_mul_u64(dim, eb, &req) || !dfm_m4_need_buf(&rargs[9], req, eb)) return DFM_M4_E_BOUNDS;
                if (p.kv_rows > 0u) {
                    rmask |= (uint16_t)(1u << 9);
                    out_read_bytes[9] = req;
                }
            }
            uint64_t max_tbase = p.static_tbase;
            if ((fl & (1u << 11)) != 0u) {
                uint64_t dsz = ((fl & (1u << 12)) != 0u) ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[12], dsz, dsz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 12);
                out_read_bytes[12] = dsz;
                uint64_t dspan = 0;
                if (!dfm_m4_mul_u64(p.dyn_max_start, p.dyn_stride, &dspan) ||
                    !dfm_m4_add_u64(max_tbase, dspan, &max_tbase)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.kv_rows > 0u) {
                uint64_t kv_elems = 0, kv_end = 0;
                if (!dfm_m4_mul_u64(p.kv_rows, dim, &kv_elems) ||
                    !dfm_m4_add_u64(max_tbase, kv_elems, &kv_end) ||
                    !dfm_m4_mul_u64(kv_end, eb, &req) ||
                    !dfm_m4_need_buf(&rargs[6], req, eb) ||
                    !dfm_m4_need_buf(&rargs[7], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t kv_sl_bytes = 0;
                if (!dfm_m4_mul_u64(kv_elems, eb, &kv_sl_bytes)) return DFM_M4_E_BOUNDS;
                if ((fl & (1u << 9)) != 0u) {
                    if (!dfm_m4_need_buf(&rargs[10], kv_sl_bytes, eb)) return DFM_M4_E_BOUNDS;
                    full_wmask |= (uint16_t)(1u << 10);
                    out_write_bytes[10] = kv_sl_bytes;
                }
                if ((fl & (1u << 10)) != 0u) {
                    if (!dfm_m4_need_buf(&rargs[11], kv_sl_bytes, eb)) return DFM_M4_E_BOUNDS;
                    full_wmask |= (uint16_t)(1u << 11);
                    out_write_bytes[11] = kv_sl_bytes;
                }
            }
            break;
        }
        case M4_FAM_FLASH_DECODE_SPLIT: {
            M4FlashDecodeParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.B == 0u || p.H_q == 0u || p.H_kv == 0u ||
                (p.H_q % p.H_kv) != 0u || p.S_q == 0u || p.D == 0u || p.D > 256u ||
                p.num_splits == 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = 0;
            if (!dfm_m4_mul3_u64(p.B, p.H_kv, p.S_q, &gx_need) ||
                gx_need > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.num_splits || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_bytes = 0, kv_bytes = 0, rows = 0;
            if (!dfm_m4_mul3_u64(p.B, p.H_q, p.S_q, &rows) ||
                !dfm_m4_mul3_u64(rows, p.D, eb, &q_bytes) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.S_kv, p.D, &kv_bytes) ||
                !dfm_m4_mul_u64(kv_bytes, eb, &kv_bytes)) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], kv_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = kv_bytes;
            out_read_bytes[2] = kv_bytes;
            if ((p.flags & 2u) != 0u) {
                uint64_t m_bytes = 0;
                uint64_t mb = ((p.flags & 4u) != 0u) ? p.B : 1u;
                if (!dfm_m4_mul_u64(mb, p.S_kv, &m_bytes) || !dfm_m4_need_buf(&rargs[3], m_bytes, 1u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = m_bytes;
            }
            if (p.num_splits == 1u) {
                wmask = (uint16_t)(1u << 6);
                if (!dfm_m4_need_buf(&rargs[6], q_bytes, eb)) return DFM_M4_E_BOUNDS;
                full_wmask |= (uint16_t)(1u << 6);
                out_write_bytes[6] = q_bytes;
            } else {
                wmask = (uint16_t)((1u << 4) | (1u << 5));
                uint64_t po_bytes = 0, pml_bytes = 0;
                if (!dfm_m4_mul4_u64(rows, p.num_splits, p.D, 4u, &po_bytes) ||
                    !dfm_m4_mul4_u64(rows, p.num_splits, 2u, 4u, &pml_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], po_bytes, 16u) ||
                    !dfm_m4_need_buf(&rargs[5], pml_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                full_wmask |= (uint16_t)((1u << 4) | (1u << 5));
                out_write_bytes[4] = po_bytes;
                out_write_bytes[5] = pml_bytes;
            }
            break;
        }
        case M4_FAM_FLASH_DECODE_COMBINE: {
            M4FlashDecodeParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.B == 0u || p.H_q == 0u || p.S_q == 0u || p.D == 0u || p.D > 256u || p.num_splits == 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int fast_comb = (eb == 2u && p.D == 128u && p.num_splits <= 32u &&
                             (rargs[2].abs_offset & 7u) == 0u && (rargs[0].abs_offset & 15u) == 0u);
            if (!(tg_total == 128u || (fast_comb && tg_total == 32u))) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t rows = 0, po_bytes = 0, pml_bytes = 0, out_bytes = 0;
            if (!dfm_m4_mul3_u64(p.B, p.H_q, p.S_q, &rows) || rows > UINT32_MAX ||
                cmd->grid[0] != rows || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul4_u64(rows, p.num_splits, p.D, 4u, &po_bytes) ||
                !dfm_m4_mul4_u64(rows, p.num_splits, 2u, 4u, &pml_bytes) ||
                !dfm_m4_mul3_u64(rows, p.D, eb, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[0], po_bytes, 16u) ||
                !dfm_m4_need_buf(&rargs[1], pml_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[2], out_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = po_bytes;
            out_read_bytes[1] = pml_bytes;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = out_bytes;
            break;
        }
        case M4_FAM_FLASH_PREFILL: {
            M4FlashPrefillParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t D = meta->aux0;
            if (tg_total != 128u || p.B == 0u || p.H_q == 0u || p.H_kv == 0u ||
                (p.H_q % p.H_kv) != 0u || p.S_q == 0u || p.S_kv == 0u ||
                p.S_q > (uint32_t)INT32_MAX || p.S_kv > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_stride = ((p.flags & 1u) != 0u) ? (uint64_t)p.H_q * D : D;
            uint64_t kv_stride = ((p.flags & 1u) != 0u) ? (uint64_t)p.H_kv * D : D;
            if (q_stride > (uint32_t)INT32_MAX || kv_stride > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bh = 0;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.S_q, 64u);
            if (!dfm_m4_mul_u64(p.B, p.H_q, &bh) || bh > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != bh || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_bytes = 0, kv_bytes = 0;
            if (!dfm_m4_mul4_u64(bh, p.S_q, D, eb, &q_bytes) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.S_kv, D, &kv_bytes) ||
                !dfm_m4_mul_u64(kv_bytes, eb, &kv_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[4], q_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = kv_bytes;
            out_read_bytes[2] = kv_bytes;
            if ((p.flags & 4u) != 0u) {
                uint64_t mb = ((p.flags & 8u) != 0u) ? p.B : 1u;
                if (!dfm_m4_mul_u64(mb, p.S_kv, &req) || !dfm_m4_need_buf(&rargs[3], req, 1u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = req;
            }
            full_wmask |= (uint16_t)(1u << 4);
            out_write_bytes[4] = q_bytes;
            break;
        }
        case M4_FAM_SPLIT_SWIGLU: {
            M4SplitSwigluParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.rows == 0u || p.dst_last == 0u) return DFM_M4_E_BOUNDS;
            uint64_t g_end = 0, u_end = 0;
            if (!dfm_m4_add_u64(p.gate_off, p.dst_last, &g_end) || g_end > p.src_last ||
                !dfm_m4_add_u64(p.up_off, p.dst_last, &u_end) || u_end > p.src_last) {
                return DFM_M4_E_BOUNDS;
            }
            int vec4 = ((p.flags & 2u) != 0u && eb == 2u);
            if (vec4) {
                if ((p.dst_last & 3u) != 0u || (p.src_last & 3u) != 0u ||
                    (p.gate_off & 3u) != 0u || (p.up_off & 3u) != 0u ||
                    (rargs[0].abs_offset & 7u) != 0u || (rargs[1].abs_offset & 7u) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t cols_need = vec4 ? (p.dst_last >> 2) : p.dst_last;
            uint64_t gx_need = dfm_m4_ceil_div_u64(cols_need, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] > p.rows || cmd->grid[1] > 65535u ||
                cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t src_bytes = 0, out_bytes = 0;
            if (!dfm_m4_mul3_u64(p.rows, p.src_last, eb, &src_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.dst_last, eb, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[0], src_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], out_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = src_bytes;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = out_bytes;
            break;
        }
        case M4_FAM_QUANT_DEQUANT: {
            M4QuantDequantParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.rows == 0u || p.k_in == 0u || (p.bits != 4u && p.bits != 8u) ||
                (p.group_size != 32u && p.group_size != 64u && p.group_size != 128u) ||
                p.has_bias > 1u || (p.k_in % 16u) != 0u || (p.k_in % p.group_size) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t chunks = 0, gx_tot = 0;
            if (!dfm_m4_mul_u64(p.rows, p.k_in >> 4, &chunks) || chunks == 0u || chunks > UINT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(chunks, cmd->tg[0]);
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t k_div = (p.bits == 4u) ? 8u : 4u;
            uint64_t w_bytes = 0, sg_bytes = 0, dst_bytes = 0;
            if (!dfm_m4_mul3_u64(p.rows, p.k_in / k_div, 4u, &w_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.k_in / p.group_size, eb, &sg_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.k_in, eb, &dst_bytes) ||
                !dfm_m4_need_buf(&rargs[0], w_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[1], sg_bytes, eb) ||
                (p.has_bias && !dfm_m4_need_buf(&rargs[2], sg_bytes, eb)) ||
                !dfm_m4_need_buf(&rargs[3], dst_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = w_bytes;
            out_read_bytes[1] = sg_bytes;
            if (p.has_bias) {
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = sg_bytes;
            }
            full_wmask |= (uint16_t)(1u << 3);
            out_write_bytes[3] = dst_bytes;
            break;
        }
        case M4_FAM_GATHER_1D: {
            M4Gather1DParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 256u || p.num_indices == 0u || p.row_bytes == 0u ||
                cmd->grid[0] != p.num_indices || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t t_bytes = 0, i_bytes = 0, o_bytes = 0;
            uint64_t ieb = p.idx_is_s32 ? 4u : 8u;
            if (!dfm_m4_mul_u64(p.table_rows, p.row_bytes, &t_bytes) ||
                !dfm_m4_mul_u64(p.num_indices, ieb, &i_bytes) ||
                !dfm_m4_mul_u64(p.num_indices, p.row_bytes, &o_bytes) ||
                !dfm_m4_need_buf(&rargs[2], o_bytes, 1u)) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.table_rows > 0u) {
                if (!dfm_m4_need_buf(&rargs[0], t_bytes, 1u) ||
                    !dfm_m4_need_buf(&rargs[1], i_bytes, ieb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_read_bytes[0] = t_bytes;
                out_read_bytes[1] = i_bytes;
            }
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = o_bytes;
            break;
        }
        case M4_FAM_COPY_BYTES: {
            M4CopyBytesParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t gx_tot = 0;
            if (p.nbytes == 0u || cmd->grid[0] > 65535u || cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                !dfm_m4_mul_u64(cmd->grid[0], cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_need_buf(&rargs[0], p.nbytes, 1u) ||
                !dfm_m4_need_buf(&rargs[1], p.nbytes, 1u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = p.nbytes;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = p.nbytes;
            break;
        }
        case M4_FAM_SLICE_ND: {
            M4SliceNdParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.ndim == 0u || p.ndim > 6u || p.total_elems == 0u ||
                (p.elem_bytes != 1u && p.elem_bytes != 2u && p.elem_bytes != 4u && p.elem_bytes != 8u)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t prod = 1u, max_idx = 0u;
            for (uint32_t d = 0; d < p.ndim; d++) {
                if (p.out_shape[d] == 0u) return DFM_M4_E_BOUNDS;
                if (!dfm_m4_mul_u64(prod, p.out_shape[d], &prod)) return DFM_M4_E_BOUNDS;
                uint64_t end_c = 0, term = 0;
                if (!dfm_m4_add_u64(p.starts[d], (uint64_t)p.out_shape[d] - 1u, &end_c) ||
                    !dfm_m4_mul_u64(end_c, p.in_strides[d], &term) ||
                    !dfm_m4_add_u64(max_idx, term, &max_idx)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (prod != p.total_elems) return DFM_M4_E_BOUNDS;
            uint64_t out_bytes = 0, src_bytes = 0, src_elems = 0;
            if (!dfm_m4_mul_u64(p.total_elems, p.elem_bytes, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[1], out_bytes, p.elem_bytes) ||
                !dfm_m4_add_u64(max_idx, 1u, &src_elems) ||
                !dfm_m4_mul_u64(src_elems, p.elem_bytes, &src_bytes) ||
                !dfm_m4_need_buf(&rargs[0], src_bytes, p.elem_bytes)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = src_bytes;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = out_bytes;
            break;
        }
        case M4_FAM_PUT_SLICE_ND: {
            M4PutSliceNdParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.ndim == 0u || p.ndim > 6u || p.total_elems == 0u ||
                (p.elem_bytes != 1u && p.elem_bytes != 2u && p.elem_bytes != 4u && p.elem_bytes != 8u) ||
                (p.dyn_axis != 0xFFu && p.dyn_axis >= p.ndim)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t prod = 1u, max_idx = 0u;
            uint32_t act_dims[6];
            uint32_t n_act = 0u;
            for (uint32_t d = 0; d < p.ndim; d++) {
                if (p.src_shape[d] == 0u) return DFM_M4_E_BOUNDS;
                if (!dfm_m4_mul_u64(prod, p.src_shape[d], &prod)) return DFM_M4_E_BOUNDS;
                uint64_t st = (d == p.dyn_axis) ? p.dyn_max : p.starts[d];
                uint64_t end_c = 0, term = 0;
                if (!dfm_m4_add_u64(st, (uint64_t)p.src_shape[d] - 1u, &end_c) ||
                    !dfm_m4_mul_u64(end_c, p.dst_strides[d], &term) ||
                    !dfm_m4_add_u64(max_idx, term, &max_idx)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (p.src_shape[d] > 1u) {
                    if (p.dst_strides[d] == 0u) return DFM_M4_E_BOUNDS;
                    act_dims[n_act++] = d;
                }
            }
            if (prod != p.total_elems) return DFM_M4_E_BOUNDS;
            /* Reject any intra-argument write race / self-overlapping output strides. */
            for (uint32_t i = 1u; i < n_act; i++) {
                uint32_t key = act_dims[i];
                uint32_t j = i;
                while (j > 0u && p.dst_strides[act_dims[j - 1u]] > p.dst_strides[key]) {
                    act_dims[j] = act_dims[j - 1u];
                    j--;
                }
                act_dims[j] = key;
            }
            uint64_t covered_span = 0u;
            for (uint32_t i = 0u; i < n_act; i++) {
                uint32_t d = act_dims[i];
                if ((uint64_t)p.dst_strides[d] <= covered_span) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t term = 0u;
                if (!dfm_m4_mul_u64((uint64_t)p.src_shape[d] - 1u, p.dst_strides[d], &term) ||
                    !dfm_m4_add_u64(covered_span, term, &covered_span)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t src_bytes = 0, dst_bytes = 0, dst_elems = 0;
            if (!dfm_m4_mul_u64(p.total_elems, p.elem_bytes, &src_bytes) ||
                !dfm_m4_need_buf(&rargs[1], src_bytes, p.elem_bytes) ||
                !dfm_m4_add_u64(max_idx, 1u, &dst_elems) ||
                !dfm_m4_mul_u64(dst_elems, p.elem_bytes, &dst_bytes) ||
                !dfm_m4_need_buf(&rargs[0], dst_bytes, p.elem_bytes)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 1);
            out_read_bytes[1] = src_bytes;
            if (p.dyn_axis < p.ndim) {
                uint64_t dsz = p.dyn_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[2], dsz, dsz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = dsz;
            }
            /* PUT_SLICE_ND writes a sub-slice; full output definition comes from preceding COPY_BYTES. */
            break;
        }
        case M4_FAM_IOTA_S64: {
            M4IotaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.total_elems == 0u || p.axis_len == 0u || p.inner_stride == 0u) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul_u64(p.total_elems, 8u, &req) || !dfm_m4_need_buf(&rargs[0], req, 8u)) {
                return DFM_M4_E_BOUNDS;
            }
            full_wmask |= (uint16_t)(1u << 0);
            out_write_bytes[0] = req;
            break;
        }
        case M4_FAM_IOTA_MASK: {
            M4IotaMaskParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.total_elems == 0u || p.axis_len == 0u || p.inner_stride == 0u || p.cmp_op > 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t psz = p.pos_is_s32 ? 4u : 8u;
            if (!dfm_m4_need_buf(&rargs[0], psz, psz) ||
                !dfm_m4_need_buf(&rargs[1], p.total_elems, 1u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = psz;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = p.total_elems;
            break;
        }
        case M4_FAM_ELEM_BINARY: {
            M4ElemBinaryParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.total_elems == 0u || p.op > 6u || p.a_is_scalar > 1u || p.b_is_scalar > 1u ||
                (p.flags & ~1u) != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.flags & 1u) == 0u && p.scalar_b_bits != 0u) return DFM_M4_E_BOUNDS;
            if (meta->is_inplace && p.a_is_scalar != 0u) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul_u64(p.total_elems, eb, &req) || !dfm_m4_need_buf(&rargs[2], req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = req;
            } else {
                uint64_t a_n = p.a_is_scalar ? 1u : (uint64_t)p.total_elems;
                uint64_t a_req = 0;
                if (!dfm_m4_mul_u64(a_n, eb, &a_req) || !dfm_m4_need_buf(&rargs[0], a_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = a_req;
            }
            if ((p.flags & 1u) == 0u) {
                uint64_t b_n = p.b_is_scalar ? 1u : (uint64_t)p.total_elems;
                uint64_t b_req = 0;
                if (!dfm_m4_mul_u64(b_n, eb, &b_req) || !dfm_m4_need_buf(&rargs[1], b_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = b_req;
            }
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = req;
            break;
        }
        case M4_FAM_ELEM_UNARY: {
            M4ElemUnaryParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.total_elems == 0u || p.op > 10u || p.pad1 != 0u) return DFM_M4_E_BOUNDS;
            if (p.op == 10u) {
                int is_f16 = (kid == DFM_M4_K_ELEM_UNARY_F16 ||
                              kid == DFM_M4_K_ELEM_UNARY_F16_INPLACE);
                if (is_f16 ? !dfm_m4_f32_is_pos_normal_f16(p.pad0)
                           : !dfm_m4_f32_is_pos_finite(p.pad0)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul_u64(p.total_elems, eb, &req) || !dfm_m4_need_buf(&rargs[1], req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = req;
            }
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = req;
            break;
        }
        case M4_FAM_CAST: {
            M4CastParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t seb = dfm_m4_cast_eb(p.src_code);
            uint32_t deb = dfm_m4_cast_eb(p.dst_code);
            if (p.total_elems == 0u || seb == 0u || deb == 0u) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.total_elems, cmd->tg[0]);
            uint64_t gx_tot = 0;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t sb = 0, db = 0;
            if (!dfm_m4_mul_u64(p.total_elems, seb, &sb) || !dfm_m4_need_buf(&rargs[0], sb, seb) ||
                !dfm_m4_mul_u64(p.total_elems, deb, &db) || !dfm_m4_need_buf(&rargs[1], db, deb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = sb;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = db;
            break;
        }
        case M4_FAM_ARG_REDUCE: {
            M4ArgReduceParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t ieb = dfm_m4_arg_in_eb(p.in_dtype);
            uint32_t oeb = (p.out_dtype == 0u) ? 8u : ((p.out_dtype == 1u) ? 4u : 0u);
            if (tg_total != 256u || p.outer_size == 0u || p.red_size == 0u ||
                ieb == 0u || oeb == 0u ||
                (p.out_dtype == 1u && p.red_size > (uint32_t)INT32_MAX) ||
                cmd->grid[0] != p.outer_size || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t ib = 0, ob = 0;
            if (!dfm_m4_mul3_u64(p.outer_size, p.red_size, ieb, &ib) || !dfm_m4_need_buf(&rargs[0], ib, ieb) ||
                !dfm_m4_mul_u64(p.outer_size, oeb, &ob) || !dfm_m4_need_buf(&rargs[1], ob, oeb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = ib;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = ob;
            break;
        }
        case M4_FAM_ARG_REDUCE_PART: {
            M4ArgReduceParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t ieb = dfm_m4_arg_in_eb(p.in_dtype);
            if (tg_total != 256u || p.outer_size == 0u || p.red_size == 0u ||
                ieb == 0u || p.out_dtype > 1u ||
                (p.out_dtype == 1u && p.red_size > (uint32_t)INT32_MAX) ||
                p.num_splits == 0u || p.num_splits > 64u ||
                cmd->grid[0] != p.num_splits || cmd->grid[1] != p.outer_size || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t ib = 0, pb = 0;
            if (!dfm_m4_mul3_u64(p.outer_size, p.red_size, ieb, &ib) || !dfm_m4_need_buf(&rargs[0], ib, ieb) ||
                !dfm_m4_mul3_u64(p.outer_size, p.num_splits, 8u, &pb) ||
                !dfm_m4_need_buf(&rargs[1], pb, 8u) || !dfm_m4_need_buf(&rargs[2], pb, 8u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = ib;
            full_wmask |= (uint16_t)((1u << 1) | (1u << 2));
            out_write_bytes[1] = pb;
            out_write_bytes[2] = pb;
            break;
        }
        case M4_FAM_ARG_REDUCE_FINAL: {
            M4ArgReduceParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t ieb = dfm_m4_arg_in_eb(p.in_dtype);
            uint32_t oeb = (p.out_dtype == 0u) ? 8u : ((p.out_dtype == 1u) ? 4u : 0u);
            if (tg_total != 64u || p.outer_size == 0u || p.red_size == 0u ||
                ieb == 0u || oeb == 0u ||
                (p.out_dtype == 1u && p.red_size > (uint32_t)INT32_MAX) ||
                p.num_splits == 0u || p.num_splits > 64u ||
                cmd->grid[0] != p.outer_size || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t pb = 0, ob = 0;
            if (!dfm_m4_mul3_u64(p.outer_size, p.num_splits, 8u, &pb) ||
                !dfm_m4_need_buf(&rargs[0], pb, 8u) || !dfm_m4_need_buf(&rargs[1], pb, 8u) ||
                !dfm_m4_mul_u64(p.outer_size, oeb, &ob) || !dfm_m4_need_buf(&rargs[2], ob, oeb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = pb;
            out_read_bytes[1] = pb;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = ob;
            break;
        }
        case M4_FAM_CAUSAL_DEPTHWISE_CONV1D: {
            M4Conv1dDwParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 256u || p.b == 0u || p.t == 0u || p.c == 0u ||
                p.ksz == 0u || p.ksz > 8u || p.dil == 0u ||
                (p.flags & ~0xFu) != 0u ||
                ((p.flags & 8u) != 0u && (p.flags & 1u) == 0u) ||
                p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t exp_sr = 0u;
            if (!dfm_m4_mul_u64((uint64_t)(p.ksz - 1u), p.dil, &exp_sr) ||
                exp_sr != (uint64_t)p.state_rows) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.flags & 4u) != 0u) {
                /* Masked path performs O(T * state_rows) state shifts per thread; bound work. */
                uint64_t mask_work = 0u;
                if (p.dil > 1024u ||
                    !dfm_m4_mul_u64(p.t, p.state_rows, &mask_work) ||
                    mask_work > 4194304u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t x_stride = (p.x_tok_stride == 0u) ? (uint64_t)p.c : (uint64_t)p.x_tok_stride;
            if (p.x_tok_stride == 0u && p.x_off != 0u) return DFM_M4_E_BOUNDS;
            uint64_t x_end = 0u;
            if (!dfm_m4_add_u64(p.x_off, p.c, &x_end) || x_end > x_stride) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t out_stride = (p.out_tok_stride == 0u) ? (uint64_t)p.c : (uint64_t)p.out_tok_stride;
            if (out_stride < (uint64_t)p.c) return DFM_M4_E_BOUNDS;

            uint64_t bc = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.b, p.c, &bc) || bc > UINT32_MAX) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(bc, 256u);
            if (!dfm_m4_mul_u64(gx_need, 256u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bt = 0u, x_bytes = 0u, w_bytes = 0u, y_bytes = 0u;
            if (!dfm_m4_mul_u64(p.b, p.t, &bt) ||
                !dfm_m4_mul3_u64(bt, x_stride, eb, &x_bytes) ||
                !dfm_m4_mul3_u64(p.c, p.ksz, eb, &w_bytes) ||
                !dfm_m4_mul3_u64(bt, out_stride, eb, &y_bytes) ||
                !dfm_m4_need_buf(&rargs[0], x_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], w_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[5], y_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = x_bytes;
            out_read_bytes[1] = w_bytes;
            if ((p.flags & 2u) != 0u) {
                uint64_t b_bytes = 0u;
                if (!dfm_m4_mul_u64(p.c, eb, &b_bytes) || !dfm_m4_need_buf(&rargs[2], b_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = b_bytes;
            }
            if ((p.flags & 4u) != 0u) {
                if (!dfm_m4_need_buf(&rargs[3], bt, 1u)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = bt;
            }
            wmask = (uint16_t)(1u << 5);
            if (p.state_rows > 0u) {
                uint64_t st_bytes = 0u;
                if (!dfm_m4_mul4_u64(p.b, p.state_rows, p.c, eb, &st_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], st_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = st_bytes;
                wmask |= (uint16_t)(1u << 4);
                full_wmask |= (uint16_t)(1u << 4);
                out_write_bytes[4] = st_bytes;
            }
            if (out_stride == (uint64_t)p.c) {
                full_wmask |= (uint16_t)(1u << 5);
                out_write_bytes[5] = y_bytes;
            }
            break;
        }
        case M4_FAM_RMS_NORM_EX: {
            M4RmsNormExParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.rows == 0u || p.cols == 0u || p.group_size == 0u ||
                p.group_size > (uint32_t)INT32_MAX ||
                (p.cols % p.group_size) != 0u ||
                (p.flags & ~0x3Fu) != 0u || p.gate_act > 3u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_f32_is_nonneg_finite(p.eps_bits) ||
                !dfm_m4_f32_is_pos_finite(p.denom_bits) ||
                (p.gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t num_groups = p.cols / p.group_size;
            int has_gamma = (p.flags & 1u) != 0u;
            int has_preadd = (p.flags & 8u) != 0u;
            if (has_gamma) {
                if (p.gamma_groups != 1u && p.gamma_groups != num_groups) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (p.gamma_groups != 0u || (p.flags & 6u) != 0u || p.gamma_shift_bits != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (!has_preadd && (p.flags & 16u) != 0u) return DFM_M4_E_BOUNDS;
            if (p.gate_act == 0u && (p.flags & 32u) != 0u) return DFM_M4_E_BOUNDS;

            uint64_t tg_need = (p.group_size <= 128u) ? 32u : 256u;
            uint64_t total_groups = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.rows, num_groups, &total_groups) ||
                total_groups > UINT32_MAX ||
                !dfm_m4_mul_u64(total_groups, tg_need, &gx_tot) ||
                gx_tot > UINT32_MAX ||
                tg_total != tg_need ||
                cmd->grid[0] != total_groups || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul3_u64(p.rows, p.cols, eb, &req)) return DFM_M4_E_BOUNDS;
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = req;
            }
            if (has_gamma) {
                uint64_t g_bytes = 0u;
                if (!dfm_m4_mul3_u64(p.gamma_groups, p.group_size, eb, &g_bytes) ||
                    !dfm_m4_need_buf(&rargs[1], g_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = g_bytes;
            }
            if (p.gate_act != 0u) {
                if (!dfm_m4_need_buf(&rargs[2], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = req;
            }
            if (has_preadd) {
                if (!dfm_m4_need_buf(&rargs[3], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = req;
            }
            if (!dfm_m4_need_buf(&rargs[4], req, eb)) return DFM_M4_E_BOUNDS;
            full_wmask |= (uint16_t)(1u << 4);
            out_write_bytes[4] = req;
            break;
        }
        case M4_FAM_GATED_DELTA_STEP: {
            M4GatedDeltaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.b == 0u || p.t == 0u || p.hk == 0u || p.hv == 0u ||
                (p.hv % p.hk) != 0u ||
                p.dk < 32u || p.dk > 512u || (p.dk % 32u) != 0u || p.dv == 0u ||
                (p.flags & ~0x7Fu) != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int norm_qk = (p.flags & 1u) != 0u;
            int decay_from_a = (p.flags & 2u) != 0u;
            int beta_from_b = (p.flags & 4u) != 0u;
            int beta_is_f32 = (p.flags & 8u) != 0u;
            int alog_is_f32 = (p.flags & 16u) != 0u;
            int has_mask = (p.flags & 32u) != 0u;
            int packed = (p.flags & 64u) != 0u;
            if (packed != (meta->aux0 != 0u)) return DFM_M4_E_BOUNDS;

            if (beta_from_b && beta_is_f32) return DFM_M4_E_BOUNDS;
            if (!decay_from_a && alog_is_f32) return DFM_M4_E_BOUNDS;
            if (norm_qk) {
                if (!dfm_m4_f32_is_nonneg_finite(p.qk_rms_eps_bits) ||
                    (p.q_scale_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.k_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (p.qk_rms_eps_bits != 0u || p.q_scale_bits != 0u || p.k_scale_bits != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (packed) {
                if (p.dk != 128u || (p.dv % 8u) != 0u || has_mask) return DFM_M4_E_BOUNDS;
            }
            uint64_t bhv = 0u, gx_need = 0u, gx_tot = 0u;
            uint64_t tg_need = packed ? 64u : 128u;
            gx_need = packed ? dfm_m4_ceil_div_u64(p.dv / 8u, 2u) : dfm_m4_ceil_div_u64(p.dv, 4u);
            if (!dfm_m4_mul_u64(p.b, p.hv, &bhv) || bhv > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, tg_need, &gx_tot) || gx_tot > UINT32_MAX ||
                tg_total != tg_need ||
                cmd->grid[0] != gx_need || cmd->grid[1] != bhv || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bt = 0u, qk_bytes = 0u, vy_bytes = 0u, g_bytes = 0u, beta_bytes = 0u, st_bytes = 0u;
            uint64_t g_eb = decay_from_a ? eb : 4u;
            uint64_t beta_eb = beta_is_f32 ? 4u : eb;
            if (!dfm_m4_mul_u64(p.b, p.t, &bt) ||
                !dfm_m4_mul4_u64(bt, p.hk, p.dk, eb, &qk_bytes) ||
                !dfm_m4_mul4_u64(bt, p.hv, p.dv, eb, &vy_bytes) ||
                !dfm_m4_mul3_u64(bt, p.hv, g_eb, &g_bytes) ||
                !dfm_m4_mul3_u64(bt, p.hv, beta_eb, &beta_bytes) ||
                !dfm_m4_mul4_u64(bhv, p.dv, p.dk, 4u, &st_bytes) ||
                !dfm_m4_need_buf(&rargs[0], qk_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], qk_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], vy_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[3], g_bytes, g_eb) ||
                !dfm_m4_need_buf(&rargs[4], beta_bytes, beta_eb) ||
                !dfm_m4_need_buf(&rargs[8], st_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[9], vy_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 8));
            out_read_bytes[0] = qk_bytes;
            out_read_bytes[1] = qk_bytes;
            out_read_bytes[2] = vy_bytes;
            out_read_bytes[3] = g_bytes;
            out_read_bytes[4] = beta_bytes;
            out_read_bytes[8] = st_bytes;
            if (decay_from_a) {
                uint64_t alog_eb = alog_is_f32 ? 4u : eb;
                uint64_t alog_bytes = 0u, dt_bytes = 0u;
                if (!dfm_m4_mul_u64(p.hv, alog_eb, &alog_bytes) ||
                    !dfm_m4_mul_u64(p.hv, eb, &dt_bytes) ||
                    !dfm_m4_need_buf(&rargs[5], alog_bytes, alog_eb) ||
                    !dfm_m4_need_buf(&rargs[6], dt_bytes, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 5) | (1u << 6));
                out_read_bytes[5] = alog_bytes;
                out_read_bytes[6] = dt_bytes;
            }
            if (has_mask) {
                if (!dfm_m4_need_buf(&rargs[7], bt, 1u)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 7);
                out_read_bytes[7] = bt;
            }
            full_wmask |= (uint16_t)((1u << 8) | (1u << 9));
            out_write_bytes[8] = st_bytes;
            out_write_bytes[9] = vy_bytes;
            break;
        }
        case M4_FAM_QUANT_GATHER_W4: {
            M4QuantGatherW4Params p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.n_tok == 0u || p.dim == 0u ||
                (p.group_size != 32u && p.group_size != 64u && p.group_size != 128u) ||
                (p.dim % p.group_size) != 0u || (p.dim % 32u) != 0u ||
                p.idx_dtype > 2u || (p.flags & ~7u) != 0u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int arena_mode = (p.flags & 1u) != 0u;
            int has_bias = (p.flags & 2u) != 0u;
            if (!arena_mode) {
                if (p.n_tables != 1u || p.n_arenas != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if (p.n_tables == 0u || p.n_tables > 16u ||
                    p.n_arenas == 0u || p.n_arenas > 8u ||
                    p.n_arenas != dfm_m4_ceil_div_u64(p.n_tables, 2u)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            for (uint32_t ti = p.n_tables; ti < 16u; ti++) {
                if (p.table_rows[ti] != 0u) return DFM_M4_E_BOUNDS;
            }
            uint64_t k_words = p.dim / 8u;
            uint64_t tg_need = (k_words <= 32u) ? 32u : 256u;
            if (tg_total != tg_need ||
                cmd->grid[0] != p.n_tables || cmd->grid[1] != p.n_tok || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t out_bytes = 0u;
            if (!dfm_m4_mul4_u64(p.n_tok, p.n_tables, p.dim, eb, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[1], out_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            int any_nonzero = 0;
            for (uint32_t ti = 0u; ti < p.n_tables; ti++) {
                if (p.table_rows[ti] > 0u) any_nonzero = 1;
            }
            if (any_nonzero) {
                uint64_t idx_eb = (p.idx_dtype == 2u) ? 8u : 4u;
                uint64_t ids_bytes = 0u;
                if (!dfm_m4_mul3_u64(p.n_tok, p.n_tables, idx_eb, &ids_bytes) ||
                    !dfm_m4_need_buf(&rargs[0], ids_bytes, idx_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = ids_bytes;
            }
            uint64_t w_row_bytes = k_words * 4u;
            uint64_t sb_row_bytes = (uint64_t)(p.dim / p.group_size) * eb;
            if (!arena_mode) {
                uint64_t rows0 = p.table_rows[0];
                if (rows0 > 0u) {
                    uint64_t w_req = 0u, sb_req = 0u;
                    if (!dfm_m4_mul_u64(rows0, w_row_bytes, &w_req) ||
                        !dfm_m4_mul_u64(rows0, sb_row_bytes, &sb_req) ||
                        !dfm_m4_need_buf(&rargs[2], w_req, 4u) ||
                        !dfm_m4_need_buf(&rargs[3], sb_req, eb)) {
                        return DFM_M4_E_BOUNDS;
                    }
                    rmask |= (uint16_t)((1u << 2) | (1u << 3));
                    out_read_bytes[2] = w_req;
                    out_read_bytes[3] = sb_req;
                    if (has_bias) {
                        if (!dfm_m4_need_buf(&rargs[4], sb_req, eb)) return DFM_M4_E_BOUNDS;
                        rmask |= (uint16_t)(1u << 4);
                        out_read_bytes[4] = sb_req;
                    }
                }
            } else {
                for (uint32_t a = 0u; a < p.n_arenas; a++) {
                    uint64_t r0 = p.table_rows[a * 2u];
                    uint64_t has_t1 = ((a * 2u + 1u) < p.n_tables) ? 1u : 0u;
                    uint64_t r1 = has_t1 ? (uint64_t)p.table_rows[a * 2u + 1u] : 0u;
                    uint64_t w0_b = 0u, sb0_b = 0u, s0_off = 0u, b0_off = 0u, end0 = 0u;
                    uint64_t req_a = 0u;
                    if (!dfm_m4_mul_u64(r0, w_row_bytes, &w0_b) ||
                        !dfm_m4_mul_u64(r0, sb_row_bytes, &sb0_b) ||
                        !dfm_m4_align16_u64(w0_b, &s0_off)) {
                        return DFM_M4_E_BOUNDS;
                    }
                    if (has_bias) {
                        uint64_t tmp = 0u;
                        if (!dfm_m4_add_u64(s0_off, sb0_b, &tmp) ||
                            !dfm_m4_align16_u64(tmp, &b0_off) ||
                            !dfm_m4_add_u64(b0_off, sb0_b, &end0)) {
                            return DFM_M4_E_BOUNDS;
                        }
                    } else {
                        if (!dfm_m4_add_u64(s0_off, sb0_b, &end0)) return DFM_M4_E_BOUNDS;
                    }
                    if (!has_t1) {
                        req_a = end0;
                    } else {
                        uint64_t w1_off = 0u, w1_b = 0u, sb1_b = 0u, tmp1 = 0u, s1_off = 0u, b1_off = 0u;
                        if (!dfm_m4_align16_u64(end0, &w1_off) ||
                            !dfm_m4_mul_u64(r1, w_row_bytes, &w1_b) ||
                            !dfm_m4_mul_u64(r1, sb_row_bytes, &sb1_b) ||
                            !dfm_m4_add_u64(w1_off, w1_b, &tmp1) ||
                            !dfm_m4_align16_u64(tmp1, &s1_off)) {
                            return DFM_M4_E_BOUNDS;
                        }
                        if (has_bias) {
                            uint64_t tmp2 = 0u;
                            if (!dfm_m4_add_u64(s1_off, sb1_b, &tmp2) ||
                                !dfm_m4_align16_u64(tmp2, &b1_off) ||
                                !dfm_m4_add_u64(b1_off, sb1_b, &req_a)) {
                                return DFM_M4_E_BOUNDS;
                            }
                        } else {
                            if (!dfm_m4_add_u64(s1_off, sb1_b, &req_a)) return DFM_M4_E_BOUNDS;
                        }
                    }
                    if (req_a > 0u) {
                        if (!dfm_m4_need_buf(&rargs[2u + a], req_a, 16u)) return DFM_M4_E_BOUNDS;
                        rmask |= (uint16_t)(1u << (2u + a));
                        out_read_bytes[2u + a] = req_a;
                    }
                }
            }
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = out_bytes;
            break;
        }
        case M4_FAM_TOP_K_NORM: {
            M4TopKParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.rows == 0u || p.cols == 0u || p.k == 0u || p.k > 32u || p.k > p.cols ||
                p.norm_mode > 2u || p.val_dtype > 2u || p.idx_dtype > 1u ||
                p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.rows > (uint32_t)INT32_MAX || p.cols > (uint32_t)INT32_MAX) return DFM_M4_E_BOUNDS;
            uint64_t tg_need = 0u, gx_need = 0u;
            if (p.cols <= 256u) {
                tg_need = (p.rows == 1u) ? 32u : 128u;
                uint64_t nwarps = tg_need / 32u;
                gx_need = dfm_m4_ceil_div_u64(p.rows, nwarps);
                if (gx_need > 65535u) gx_need = 65535u;
            } else {
                tg_need = 256u;
                gx_need = (p.rows > 65535u) ? 65535u : (uint64_t)p.rows;
            }
            if (tg_total != tg_need ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t val_eb = (p.val_dtype == 2u) ? 4u : 2u;
            uint64_t idx_eb = (p.idx_dtype == 1u) ? 8u : 4u;
            uint64_t in_bytes = 0u, val_bytes = 0u, idx_bytes = 0u;
            if (!dfm_m4_mul3_u64(p.rows, p.cols, eb, &in_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.k, val_eb, &val_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.k, idx_eb, &idx_bytes) ||
                !dfm_m4_need_buf(&rargs[0], in_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], val_bytes, val_eb) ||
                !dfm_m4_need_buf(&rargs[2], idx_bytes, idx_eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = in_bytes;
            full_wmask |= (uint16_t)((1u << 1) | (1u << 2));
            out_write_bytes[1] = val_bytes;
            out_write_bytes[2] = idx_bytes;
            break;
        }
        case M4_FAM_BF16_GEMV_F32:
        case M4_FAM_BF16_GEMM_F32: {
            M4GemmMixedParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.M == 0u || p.N == 0u || p.batch_count == 0u || (p.flags & ~0x1Fu) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int x_is_f32 = (p.flags & 1u) != 0u;
            int trans_b = (p.flags & 2u) != 0u;
            int has_res = (p.flags & 4u) != 0u;
            int out_is_half = (p.flags & 8u) != 0u;
            if (meta->family == M4_FAM_BF16_GEMV_F32) {
                if (p.M > 8u || !trans_b ||
                    p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                int coop_ok = (tg_total == 128u && p.M == 1u &&
                               cmd->grid[0] == p.N && cmd->grid[1] == 1u &&
                               cmd->grid[2] == p.batch_count);
                int pair_ok = (tg_total == 64u &&
                               cmd->grid[0] == dfm_m4_ceil_div_u64(p.N, 2u) &&
                               cmd->grid[1] == 1u && cmd->grid[2] == p.batch_count);
                if (!coop_ok && !pair_ok) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (tg_total != 128u ||
                    p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t tiles_n = dfm_m4_ceil_div_u64(p.N, 32u);
                uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, 32u);
                uint64_t prod_tiles = 0u;
                if (!dfm_m4_mul_u64(tiles_m, tiles_n, &prod_tiles) ||
                    prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u ||
                    cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m || cmd->grid[2] != p.batch_count) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t mk = 0u, kn = 0u, mn = 0u;
            if (!dfm_m4_mul_u64(p.M, p.K, &mk) ||
                !dfm_m4_mul_u64(p.K, p.N, &kn) ||
                !dfm_m4_mul_u64(p.M, p.N, &mn)) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.batch_count > 1u && (uint64_t)p.out_batch_stride < mn) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t a_elems = mk, b_elems = kn, o_elems = mn;
            if (p.batch_count > 1u) {
                uint64_t bm1 = (uint64_t)(p.batch_count - 1u);
                uint64_t sa = 0u, sb = 0u, so = 0u;
                if (!dfm_m4_mul_u64(bm1, p.a_batch_stride, &sa) || !dfm_m4_add_u64(sa, mk, &a_elems) ||
                    !dfm_m4_mul_u64(bm1, p.b_batch_stride, &sb) || !dfm_m4_add_u64(sb, kn, &b_elems) ||
                    !dfm_m4_mul_u64(bm1, p.out_batch_stride, &so) || !dfm_m4_add_u64(so, mn, &o_elems)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t a_eb = x_is_f32 ? 4u : 2u;
            uint64_t b_eb = 2u;
            uint64_t o_eb = out_is_half ? 2u : 4u;
            if (p.K > 0u) {
                uint64_t a_req = 0u, b_req = 0u;
                if (!dfm_m4_mul_u64(a_elems, a_eb, &a_req) || !dfm_m4_need_buf(&rargs[0], a_req, a_eb) ||
                    !dfm_m4_mul_u64(b_elems, b_eb, &b_req) || !dfm_m4_need_buf(&rargs[1], b_req, b_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_read_bytes[0] = a_req;
                out_read_bytes[1] = b_req;
            }
            uint64_t o_req = 0u;
            if (!dfm_m4_mul_u64(o_elems, o_eb, &o_req) || !dfm_m4_need_buf(&rargs[3], o_req, o_eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_res) {
                if (!dfm_m4_need_buf(&rargs[2], o_req, o_eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = o_req;
            }
            uint64_t contig_out = 0u;
            if (dfm_m4_mul3_u64(p.batch_count, mn, o_eb, &contig_out) &&
                (p.batch_count == 1u || (uint64_t)p.out_batch_stride == mn)) {
                full_wmask |= (uint16_t)(1u << 3);
                out_write_bytes[3] = contig_out;
            }
            break;
        }
        case M4_FAM_WEIGHTED_COMBINE: {
            M4WeightedCombineParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t rg_fl = p.res_gate_flags;
            uint32_t rg_mode = rg_fl & 3u;
            uint32_t rg_bcast = (rg_fl >> 2) & 1u;
            uint32_t rg_dt = (rg_fl >> 3) & 3u;
            uint32_t rg_round_acc = (rg_fl >> 6) & 1u;
            if (tg_total != 128u || p.m_outer == 0u || p.d == 0u ||
                p.m_outer > (uint32_t)INT32_MAX || p.d > (uint32_t)INT32_MAX ||
                p.k > (uint32_t)INT32_MAX ||
                p.x_dtype > 2u || p.w_dtype > 2u || p.res_dtype > 2u ||
                p.epilogue > 2u || (rg_fl & ~0x7Fu) != 0u || rg_mode > 2u) {
                return DFM_M4_E_BOUNDS;
            }
            if (rg_round_acc != 0u && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (rg_mode == 0u) {
                if ((rg_fl & 0x3Fu) != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if (p.epilogue == 0u || rg_dt > 2u) return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                if (p.epilogue == 0u || p.res_dtype != meta->aux0) return DFM_M4_E_BOUNDS;
            } else {
                if (p.epilogue == 2u) return DFM_M4_E_BOUNDS;
                if (p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) return DFM_M4_E_BOUNDS;
                if (p.epilogue == 1u && p.res_dtype != meta->aux0 && cmd->kernel_inplace != 0xFFFFu) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t d_vec = dfm_m4_ceil_div_u64(p.d, 4u);
            uint64_t gx_need = dfm_m4_ceil_div_u64(d_vec, 128u);
            uint64_t gy_need = (p.m_outer > 65535u) ? 65535u : (uint64_t)p.m_outer;
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_eb = (p.x_dtype == 2u) ? 4u : 2u;
            uint64_t w_eb = (p.w_dtype == 2u) ? 4u : 2u;
            uint64_t r_eb = (p.res_dtype == 2u) ? 4u : 2u;
            if (p.k > 0u) {
                uint64_t x_req = 0u, w_req = 0u;
                if (!dfm_m4_mul4_u64(p.m_outer, p.k, p.d, x_eb, &x_req) ||
                    !dfm_m4_mul3_u64(p.m_outer, p.k, w_eb, &w_req) ||
                    !dfm_m4_need_buf(&rargs[0], x_req, x_eb) ||
                    !dfm_m4_need_buf(&rargs[1], w_req, w_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_read_bytes[0] = x_req;
                out_read_bytes[1] = w_req;
            }
            uint64_t o_req = 0u;
            if (!dfm_m4_mul3_u64(p.m_outer, p.d, eb, &o_req) ||
                !dfm_m4_need_buf(&rargs[3], o_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = o_req;
            } else if (p.epilogue == 1u) {
                uint64_t r_req = 0u;
                if (!dfm_m4_mul3_u64(p.m_outer, p.d, r_eb, &r_req) ||
                    !dfm_m4_need_buf(&rargs[2], r_req, r_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = r_req;
            }
            if (rg_mode != 0u) {
                uint64_t g_eb = (rg_dt == 2u) ? 4u : 2u;
                uint64_t g_req = 0u;
                int ok_g = rg_bcast
                    ? dfm_m4_mul_u64(p.m_outer, g_eb, &g_req)
                    : dfm_m4_mul3_u64(p.m_outer, p.d, g_eb, &g_req);
                if (!ok_g || !dfm_m4_need_buf(&rargs[4], g_req, g_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = g_req;
            }
            full_wmask |= (uint16_t)(1u << 3);
            out_write_bytes[3] = o_req;
            break;
        }
        case M4_FAM_GATHER_QMM_DEC: {
            M4GatherQmmDecParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if ((tg_total != 64u && tg_total != 128u) ||
                (p.lanes_per_row != 8u && p.lanes_per_row != 16u && p.lanes_per_row != 32u) ||
                p.pairs == 0u || p.E == 0u || p.N == 0u || p.K == 0u || (p.K % 64u) != 0u ||
                p.m_lhs == 0u || p.x_mode > 2u || p.has_bias > 1u ||
                p.rhs_idx_is_s32 > 1u || p.lhs_idx_is_s32 > 1u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.x_mode == 0u && p.t_dim == 0u) return DFM_M4_E_BOUNDS;
            uint64_t rows_per_tg = tg_total / (uint64_t)p.lanes_per_row;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, tg_total, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.pairs || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, rhs_req = 0u, out_req = 0u;
            uint64_t rhs_eb = p.rhs_idx_is_s32 ? 4u : 8u;
            if (!dfm_m4_mul3_u64(p.m_lhs, p.K, eb, &x_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / 8u, 4u, &w_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / 64u, eb, &s_req) ||
                !dfm_m4_mul_u64(p.pairs, rhs_eb, &rhs_req) ||
                !dfm_m4_mul3_u64(p.pairs, p.N, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], w_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], rhs_req, rhs_eb) ||
                !dfm_m4_need_buf(&rargs[6], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = s_req;
            out_read_bytes[4] = rhs_req;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], s_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = s_req;
            }
            if (p.x_mode == 2u) {
                uint64_t lhs_eb = p.lhs_idx_is_s32 ? 4u : 8u;
                uint64_t lhs_req = 0u;
                if (!dfm_m4_mul_u64(p.pairs, lhs_eb, &lhs_req) ||
                    !dfm_m4_need_buf(&rargs[5], lhs_req, lhs_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 5);
                out_read_bytes[5] = lhs_req;
            }
            full_wmask |= (uint16_t)(1u << 6);
            out_write_bytes[6] = out_req;
            break;
        }
        case M4_FAM_GATHER_QMM_GLU: {
            M4GatherQmmGluParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if ((tg_total != 64u && tg_total != 128u) ||
                (p.lanes_per_row != 8u && p.lanes_per_row != 16u && p.lanes_per_row != 32u) ||
                p.M == 0u || p.M > 8u || p.K_top == 0u || p.E == 0u || p.N == 0u ||
                p.K == 0u || (p.K % 64u) != 0u || p.w_rows == 0u ||
                p.has_bias > 1u || p.is_paired > 1u || p.idx_is_s32 > 1u ||
                (p.flags & ~3u) != 0u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.is_paired) {
                if (p.w_rows != p.N || p.gate_off != 0u || p.up_off != 0u) return DFM_M4_E_BOUNDS;
            } else {
                uint64_t g_end = 0u, u_end = 0u;
                if (!dfm_m4_add_u64(p.gate_off, p.N, &g_end) || g_end > p.w_rows ||
                    !dfm_m4_add_u64(p.up_off, p.N, &u_end) || u_end > p.w_rows) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t pairs = 0u;
            uint64_t rows_per_tg = tg_total / (uint64_t)p.lanes_per_row;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.M, p.K_top, &pairs) || pairs > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, tg_total, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != pairs || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, gw_req = 0u, gs_req = 0u, idx_req = 0u, out_req = 0u;
            uint64_t idx_eb = p.idx_is_s32 ? 4u : 8u;
            if (!dfm_m4_mul3_u64(p.M, p.K, eb, &x_req) ||
                !dfm_m4_mul4_u64(p.E, p.w_rows, p.K / 8u, 4u, &gw_req) ||
                !dfm_m4_mul4_u64(p.E, p.w_rows, p.K / 64u, eb, &gs_req) ||
                !dfm_m4_mul_u64(pairs, idx_eb, &idx_req) ||
                !dfm_m4_mul3_u64(pairs, p.N, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], gw_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], gs_req, eb) ||
                !dfm_m4_need_buf(&rargs[7], idx_req, idx_eb) ||
                !dfm_m4_need_buf(&rargs[8], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 7));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = gw_req;
            out_read_bytes[2] = gs_req;
            out_read_bytes[7] = idx_req;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], gs_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = gs_req;
            }
            if (p.is_paired) {
                if (!dfm_m4_need_buf(&rargs[4], gw_req, 16u) ||
                    !dfm_m4_need_buf(&rargs[5], gs_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 4) | (1u << 5));
                out_read_bytes[4] = gw_req;
                out_read_bytes[5] = gs_req;
                if (p.has_bias) {
                    if (!dfm_m4_need_buf(&rargs[6], gs_req, eb)) return DFM_M4_E_BOUNDS;
                    rmask |= (uint16_t)(1u << 6);
                    out_read_bytes[6] = gs_req;
                }
            }
            full_wmask |= (uint16_t)(1u << 8);
            out_write_bytes[8] = out_req;
            break;
        }
        case M4_FAM_GATHER_QMM_COMBINE: {
            M4GatherQmmCombineParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t rg_fl = p.res_gate_flags;
            uint32_t rg_mode = rg_fl & 3u;
            uint32_t rg_bcast = (rg_fl >> 2) & 1u;
            uint32_t rg_dt = (rg_fl >> 3) & 3u;
            uint32_t rg_round_acc = (rg_fl >> 6) & 1u;
            if ((tg_total != 64u && tg_total != 128u) ||
                (p.lanes_per_row != 8u && p.lanes_per_row != 16u && p.lanes_per_row != 32u) ||
                p.M == 0u || p.M > 8u || p.K_top == 0u || p.E == 0u || p.N == 0u ||
                p.K == 0u || (p.K % 64u) != 0u || p.has_bias > 1u || p.idx_is_s32 > 1u ||
                p.w_dtype > 2u || p.res_dtype > 2u || p.epilogue > 2u ||
                (rg_fl & ~0x7Fu) != 0u || rg_mode > 2u) {
                return DFM_M4_E_BOUNDS;
            }
            if (rg_round_acc != 0u && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (rg_mode == 0u) {
                if ((rg_fl & 0x3Fu) != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if (p.epilogue == 0u || rg_dt > 2u) return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                if (p.epilogue == 0u || p.res_dtype != meta->aux0) return DFM_M4_E_BOUNDS;
            } else {
                if (p.epilogue == 2u) return DFM_M4_E_BOUNDS;
                if (p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) return DFM_M4_E_BOUNDS;
                if (p.epilogue == 1u && p.res_dtype != meta->aux0 && cmd->kernel_inplace != 0xFFFFu) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t pairs = 0u;
            uint64_t rows_per_tg = tg_total / (uint64_t)p.lanes_per_row;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.M, p.K_top, &pairs) || pairs > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, tg_total, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.M || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t idx_eb = p.idx_is_s32 ? 4u : 8u;
            uint64_t w_eb = (p.w_dtype == 2u) ? 4u : 2u;
            uint64_t r_eb = (p.res_dtype == 2u) ? 4u : 2u;
            uint64_t mid_req = 0u, dw_req = 0u, ds_req = 0u, idx_req = 0u, wr_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(pairs, p.K, eb, &mid_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / 8u, 4u, &dw_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / 64u, eb, &ds_req) ||
                !dfm_m4_mul_u64(pairs, idx_eb, &idx_req) ||
                !dfm_m4_mul_u64(pairs, w_eb, &wr_req) ||
                !dfm_m4_mul3_u64(p.M, p.N, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], mid_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], dw_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], ds_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], idx_req, idx_eb) ||
                !dfm_m4_need_buf(&rargs[5], wr_req, w_eb) ||
                !dfm_m4_need_buf(&rargs[7], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5));
            out_read_bytes[0] = mid_req;
            out_read_bytes[1] = dw_req;
            out_read_bytes[2] = ds_req;
            out_read_bytes[4] = idx_req;
            out_read_bytes[5] = wr_req;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], ds_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = ds_req;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 7);
                out_read_bytes[7] = out_req;
            } else if (p.epilogue == 1u) {
                uint64_t r_req = 0u;
                if (!dfm_m4_mul3_u64(p.M, p.N, r_eb, &r_req) ||
                    !dfm_m4_need_buf(&rargs[6], r_req, r_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 6);
                out_read_bytes[6] = r_req;
            }
            if (rg_mode != 0u) {
                uint64_t g_eb = (rg_dt == 2u) ? 4u : 2u;
                uint64_t g_req = 0u;
                int ok_g = rg_bcast
                    ? dfm_m4_mul_u64(p.M, g_eb, &g_req)
                    : dfm_m4_mul3_u64(p.M, p.N, g_eb, &g_req);
                if (!ok_g || !dfm_m4_need_buf(&rargs[8], g_req, g_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 8);
                out_read_bytes[8] = g_req;
            }
            full_wmask |= (uint16_t)(1u << 7);
            out_write_bytes[7] = out_req;
            break;
        }
        case M4_FAM_MOE_ROUTE_PLAN: {
            M4MoeRoutePlanParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 256u || cmd->grid[0] != 1u || cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                p.pairs == 0u || p.pairs > (uint32_t)INT32_MAX ||
                p.E == 0u || p.E > 1024u || p.bm != 32u ||
                p.idx_is_s32 > 1u || p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t expected_max_tiles = (uint64_t)(p.pairs / p.bm) + (uint64_t)p.E + 1u;
            if (expected_max_tiles > UINT32_MAX || p.max_tiles != expected_max_tiles) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t idx_eb = p.idx_is_s32 ? 4u : 8u;
            uint64_t idx_req = 0u, sp_req = 0u, td_req = 0u;
            if (!dfm_m4_mul_u64(p.pairs, idx_eb, &idx_req) ||
                !dfm_m4_mul_u64(p.pairs, 4u, &sp_req) ||
                !dfm_m4_mul_u64(p.max_tiles, 16u, &td_req) ||
                !dfm_m4_need_buf(&rargs[0], idx_req, idx_eb) ||
                !dfm_m4_need_buf(&rargs[1], sp_req, 4u) ||
                !dfm_m4_need_buf(&rargs[2], td_req, 16u) ||
                !dfm_m4_need_buf(&rargs[3], 4u, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = idx_req;
            full_wmask |= (uint16_t)((1u << 1) | (1u << 2) | (1u << 3));
            out_write_bytes[1] = sp_req;
            out_write_bytes[2] = td_req;
            out_write_bytes[3] = 4u;
            break;
        }
        case M4_FAM_GATHER_QMM_EXPERT: {
            M4GatherQmmExpertParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.pairs == 0u || p.pairs > (uint32_t)INT32_MAX ||
                p.E == 0u || p.E > 1024u || p.N == 0u ||
                p.K == 0u || p.K > (uint32_t)INT32_MAX || (p.K % 64u) != 0u ||
                p.m_lhs == 0u || p.x_mode > 2u ||
                p.has_bias > 1u || p.lhs_idx_is_s32 > 1u || p.bm != 32u ||
                p.max_tiles == 0u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t expected_max_tiles = (uint64_t)(p.pairs / p.bm) + (uint64_t)p.E + 1u;
            if (expected_max_tiles > UINT32_MAX || p.max_tiles != expected_max_tiles) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.x_mode == 0u && p.t_dim == 0u) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, 64u);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.max_tiles || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, sp_req = 0u, td_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(p.m_lhs, p.K, eb, &x_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / 8u, 4u, &w_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / 64u, eb, &s_req) ||
                !dfm_m4_mul_u64(p.pairs, 4u, &sp_req) ||
                !dfm_m4_mul_u64(p.max_tiles, 16u, &td_req) ||
                !dfm_m4_mul3_u64(p.pairs, p.N, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], w_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], sp_req, 4u) ||
                !dfm_m4_need_buf(&rargs[5], td_req, 16u) ||
                !dfm_m4_need_buf(&rargs[6], 4u, 4u) ||
                !dfm_m4_need_buf(&rargs[8], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5) | (1u << 6));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = s_req;
            out_read_bytes[4] = sp_req;
            out_read_bytes[5] = td_req;
            out_read_bytes[6] = 4u;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], s_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = s_req;
            }
            if (p.x_mode == 2u) {
                uint64_t lhs_eb = p.lhs_idx_is_s32 ? 4u : 8u;
                uint64_t lhs_req = 0u;
                if (!dfm_m4_mul_u64(p.pairs, lhs_eb, &lhs_req) ||
                    !dfm_m4_need_buf(&rargs[7], lhs_req, lhs_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 7);
                out_read_bytes[7] = lhs_req;
            }
            full_wmask |= (uint16_t)(1u << 8);
            out_write_bytes[8] = out_req;
            break;
        }
        case M4_FAM_QKV_POST_EX: {
            M4QkvPostExParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.T == 0u || p.H_q == 0u || p.H_kv == 0u ||
                p.D == 0u || p.D > 512u || p.rotary_dim > p.D || (p.rotary_dim & 1u) != 0u ||
                p.capacity < p.T || (p.flags & ~0x1FFFu) != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int q_norm = (fl & (1u << 0)) != 0u;
            int k_norm = (fl & (1u << 1)) != 0u;
            int q_has_gam = (fl & (1u << 2)) != 0u;
            int k_has_gam = (fl & (1u << 3)) != 0u;
            int q_cbg = (fl & (1u << 4)) != 0u;
            int k_cbg = (fl & (1u << 5)) != 0u;
            int has_gate = (fl & (1u << 6)) != 0u;
            int has_pos_buf = (fl & (1u << 9)) != 0u;
            int pos_is_s32 = (fl & (1u << 10)) != 0u;

            if ((q_has_gam && !q_norm) || (k_has_gam && !k_norm) ||
                (q_cbg && !q_has_gam) || (k_cbg && !k_has_gam) ||
                (!has_pos_buf && pos_is_s32)) {
                return DFM_M4_E_BOUNDS;
            }
            if (q_norm) {
                if (!dfm_m4_f32_is_nonneg_finite(p.q_eps_bits) ||
                    (p.q_gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (k_norm) {
                if (!dfm_m4_f32_is_nonneg_finite(p.k_eps_bits) ||
                    (p.k_gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.rotary_dim > 0u) {
                if ((p.log2_theta_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.rope_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (!has_pos_buf) {
                uint64_t end_pos = 0u;
                if (!dfm_m4_add_u64(p.pos_static, p.T, &end_pos) || end_pos > p.capacity) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t min_q_hs = has_gate ? ((uint64_t)p.D * 2u) : (uint64_t)p.D;
            if ((uint64_t)p.q_head_stride < min_q_hs) return DFM_M4_E_BOUNDS;

            uint64_t q_span = 0u, k_span = 0u, v_span = 0u;
            if (!dfm_m4_mul_u64(p.H_q, p.q_head_stride, &q_span) ||
                !dfm_m4_mul_u64(p.H_kv, p.D, &k_span)) {
                return DFM_M4_E_BOUNDS;
            }
            v_span = k_span;

            uint64_t q_ts = (p.q_tok_stride == 0u) ? q_span : (uint64_t)p.q_tok_stride;
            uint64_t k_ts = (p.k_tok_stride == 0u) ? k_span : (uint64_t)p.k_tok_stride;
            uint64_t v_ts = (p.v_tok_stride == 0u) ? v_span : (uint64_t)p.v_tok_stride;
            if ((p.q_tok_stride == 0u && p.q_off != 0u) ||
                (p.k_tok_stride == 0u && p.k_off != 0u) ||
                (p.v_tok_stride == 0u && p.v_off != 0u)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_end = 0u, k_end = 0u, v_end = 0u;
            if (!dfm_m4_add_u64(p.q_off, q_span, &q_end) || q_end > q_ts ||
                !dfm_m4_add_u64(p.k_off, k_span, &k_end) || k_end > k_ts ||
                !dfm_m4_add_u64(p.v_off, v_span, &v_end) || v_end > v_ts) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bt = 0u, q_rows = 0u, kv_rows = 0u, kv2 = 0u, tot_rows = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.B, p.T, &bt) ||
                !dfm_m4_mul_u64(bt, p.H_q, &q_rows) ||
                !dfm_m4_mul_u64(bt, p.H_kv, &kv_rows) ||
                !dfm_m4_mul_u64(kv_rows, 2u, &kv2) ||
                !dfm_m4_add_u64(q_rows, kv2, &tot_rows) ||
                tot_rows == 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(tot_rows, 4u);
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t q_in_req = 0u, k_in_req = 0u, v_in_req = 0u, q_out_req = 0u, kv_cache_req = 0u;
            if (!dfm_m4_mul3_u64(bt, q_ts, eb, &q_in_req) ||
                !dfm_m4_mul3_u64(bt, k_ts, eb, &k_in_req) ||
                !dfm_m4_mul3_u64(bt, v_ts, eb, &v_in_req) ||
                !dfm_m4_mul3_u64(q_rows, p.D, eb, &q_out_req) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.capacity, p.D, &kv_cache_req) ||
                !dfm_m4_mul_u64(kv_cache_req, eb, &kv_cache_req) ||
                !dfm_m4_need_buf(&rargs[0], q_in_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], k_in_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], v_in_req, eb) ||
                !dfm_m4_need_buf(&rargs[6], q_out_req, eb) ||
                !dfm_m4_need_buf(&rargs[8], kv_cache_req, eb) ||
                !dfm_m4_need_buf(&rargs[9], kv_cache_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_in_req;
            out_read_bytes[1] = k_in_req;
            out_read_bytes[2] = v_in_req;

            if (q_has_gam) {
                if (!dfm_m4_mul_u64(p.D, eb, &req) || !dfm_m4_need_buf(&rargs[3], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = req;
            }
            if (k_has_gam) {
                if (!dfm_m4_mul_u64(p.D, eb, &req) || !dfm_m4_need_buf(&rargs[4], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = req;
            }
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[5], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 5);
                out_read_bytes[5] = psz;
            }

            wmask = (uint16_t)((1u << 6) | (1u << 8) | (1u << 9));
            full_wmask |= (uint16_t)(1u << 6);
            out_write_bytes[6] = q_out_req;
            if (has_gate) {
                if (!dfm_m4_need_buf(&rargs[7], q_out_req, eb)) return DFM_M4_E_BOUNDS;
                wmask |= (uint16_t)(1u << 7);
                full_wmask |= (uint16_t)(1u << 7);
                out_write_bytes[7] = q_out_req;
            }
            /* k_cache (8) and v_cache (9) are partial writes; full def comes from preceding COPY_BYTES. */
            break;
        }
        case M4_FAM_FLASH_DECODE_GQA: {
            M4FlashDecodeGqaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.H_q == 0u || p.H_kv == 0u || (p.H_q % p.H_kv) != 0u ||
                (p.H_q / p.H_kv) > 16u || p.S_q == 0u || p.capacity == 0u ||
                p.capacity > (uint32_t)INT32_MAX || p.sel_len > (uint32_t)INT32_MAX ||
                p.D == 0u || p.D > 256u || p.num_splits == 0u || p.num_splits > 64u ||
                (p.flags & ~0xFFFu) != 0u || p.pad0 != 0u ||
                (p.scale_bits & 0x7F800000u) == 0x7F800000u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int has_pos_buf = (fl & (1u << 3)) != 0u;
            int pos_is_s32 = (fl & (1u << 4)) != 0u;
            int sparse = (fl & (1u << 5)) != 0u;
            int has_gate = (fl & (1u << 6)) != 0u;
            int gate_native = (fl & (1u << 7)) != 0u;
            int has_mask = (fl & (1u << 8)) != 0u;
            int mask_batched = (fl & (1u << 9)) != 0u;
            if ((sparse && has_mask) || (sparse && p.sel_len == 0u) || (!sparse && p.sel_len != 0u) ||
                (!has_pos_buf && pos_is_s32) || (!has_gate && gate_native) ||
                (!has_mask && mask_batched)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = 0u, gx_tot = 0u;
            if (!dfm_m4_mul3_u64(p.B, p.H_kv, p.S_q, &gx_need) ||
                !dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.num_splits || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t rows = 0u, q_bytes = 0u, kv_bytes = 0u;
            if (!dfm_m4_mul3_u64(p.B, p.H_q, p.S_q, &rows) ||
                !dfm_m4_mul3_u64(rows, p.D, eb, &q_bytes) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.capacity, p.D, &kv_bytes) ||
                !dfm_m4_mul_u64(kv_bytes, eb, &kv_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], kv_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = kv_bytes;
            out_read_bytes[2] = kv_bytes;
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[3], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = psz;
            }
            if (sparse) {
                uint64_t sel_bytes = 0u;
                if (!dfm_m4_mul4_u64(p.B, p.S_q, p.sel_len, 4u, &sel_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], sel_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = sel_bytes;
            } else if (has_mask) {
                uint64_t mb = mask_batched ? p.B : 1u;
                uint64_t m_bytes = 0u;
                if (!dfm_m4_mul_u64(mb, p.capacity, &m_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], m_bytes, 1u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = m_bytes;
            }
            if (p.num_splits == 1u) {
                if (has_gate) {
                    if (!dfm_m4_need_buf(&rargs[5], q_bytes, eb)) return DFM_M4_E_BOUNDS;
                    rmask |= (uint16_t)(1u << 5);
                    out_read_bytes[5] = q_bytes;
                }
                wmask = (uint16_t)(1u << 8);
                if (!dfm_m4_need_buf(&rargs[8], q_bytes, eb)) return DFM_M4_E_BOUNDS;
                full_wmask |= (uint16_t)(1u << 8);
                out_write_bytes[8] = q_bytes;
            } else {
                wmask = (uint16_t)((1u << 6) | (1u << 7));
                uint64_t po_bytes = 0u, pml_bytes = 0u;
                if (!dfm_m4_mul4_u64(rows, p.num_splits, p.D, 4u, &po_bytes) ||
                    !dfm_m4_mul4_u64(rows, p.num_splits, 2u, 4u, &pml_bytes) ||
                    !dfm_m4_need_buf(&rargs[6], po_bytes, 16u) ||
                    !dfm_m4_need_buf(&rargs[7], pml_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                full_wmask |= (uint16_t)((1u << 6) | (1u << 7));
                out_write_bytes[6] = po_bytes;
                out_write_bytes[7] = pml_bytes;
            }
            break;
        }
        case M4_FAM_FLASH_DECODE_GQA_COMBINE: {
            M4FlashDecodeGqaParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.H_q == 0u || p.H_kv == 0u || (p.H_q % p.H_kv) != 0u ||
                p.S_q == 0u || p.D == 0u || p.D > 256u ||
                p.num_splits == 0u || p.num_splits > 64u ||
                (p.flags & ~0xFFFu) != 0u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int has_gate = (p.flags & (1u << 6)) != 0u;
            int gate_native = (p.flags & (1u << 7)) != 0u;
            if (!has_gate && gate_native) return DFM_M4_E_BOUNDS;
            uint64_t rows = 0u, gx_tot = 0u;
            if (!dfm_m4_mul3_u64(p.B, p.H_q, p.S_q, &rows) ||
                !dfm_m4_mul_u64(rows, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != rows || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t po_bytes = 0u, pml_bytes = 0u, out_bytes = 0u;
            if (!dfm_m4_mul4_u64(rows, p.num_splits, p.D, 4u, &po_bytes) ||
                !dfm_m4_mul4_u64(rows, p.num_splits, 2u, 4u, &pml_bytes) ||
                !dfm_m4_mul3_u64(rows, p.D, eb, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[0], po_bytes, 16u) ||
                !dfm_m4_need_buf(&rargs[1], pml_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[3], out_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = po_bytes;
            out_read_bytes[1] = pml_bytes;
            if (has_gate) {
                if (!dfm_m4_need_buf(&rargs[2], out_bytes, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = out_bytes;
            }
            full_wmask |= (uint16_t)(1u << 3);
            out_write_bytes[3] = out_bytes;
            break;
        }
        case M4_FAM_FLASH_PREFILL_D256: {
            M4FlashPrefillD256Params p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t D = 256u;
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.H_q == 0u || p.H_kv == 0u || (p.H_q % p.H_kv) != 0u ||
                p.S_q == 0u || p.S_q > (uint32_t)INT32_MAX ||
                p.capacity == 0u || p.capacity > (uint32_t)INT32_MAX ||
                (p.flags & ~0xFFFu) != 0u || p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u ||
                (p.scale_bits & 0x7F800000u) == 0x7F800000u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int q_bshd = (fl & (1u << 0)) != 0u;
            int kv_bshd = (fl & (1u << 1)) != 0u;
            int has_pos_buf = (fl & (1u << 3)) != 0u;
            int pos_is_s32 = (fl & (1u << 4)) != 0u;
            int sparse = (fl & (1u << 5)) != 0u;
            int has_gate = (fl & (1u << 6)) != 0u;
            int gate_native = (fl & (1u << 7)) != 0u;
            int has_mask = (fl & (1u << 8)) != 0u;
            int mask_batched = (fl & (1u << 9)) != 0u;
            if ((sparse && has_mask) || (sparse && p.sel_len == 0u) || (!sparse && p.sel_len != 0u) ||
                (!has_pos_buf && pos_is_s32) || (!has_gate && gate_native) ||
                (!has_mask && mask_batched)) {
                return DFM_M4_E_BOUNDS;
            }
            if (sparse) {
                if ((p.H_q / p.H_kv) > 16u || p.sel_len > (uint32_t)INT32_MAX) return DFM_M4_E_BOUNDS;
                uint64_t bh_kv = 0u, gx_tot = 0u;
                if (!dfm_m4_mul_u64(p.B, p.H_kv, &bh_kv) || bh_kv > UINT32_MAX ||
                    !dfm_m4_mul_u64(p.S_q, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                    cmd->grid[0] != p.S_q || cmd->grid[1] != bh_kv || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                uint64_t q_stride = q_bshd ? ((uint64_t)p.H_q * D) : D;
                uint64_t kv_stride = kv_bshd ? ((uint64_t)p.H_kv * D) : D;
                if (q_stride > (uint32_t)INT32_MAX || kv_stride > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t bh = 0u, gx_tot = 0u;
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.S_q, 16u);
                if (!dfm_m4_mul_u64(p.B, p.H_q, &bh) || bh > UINT32_MAX ||
                    !dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                    cmd->grid[0] != gx_need || cmd->grid[1] != bh || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t q_bytes = 0u, kv_bytes = 0u;
            if (!dfm_m4_mul4_u64(p.B, p.H_q, p.S_q, D, &q_bytes) ||
                !dfm_m4_mul_u64(q_bytes, eb, &q_bytes) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.capacity, D, &kv_bytes) ||
                !dfm_m4_mul_u64(kv_bytes, eb, &kv_bytes) ||
                !dfm_m4_need_buf(&rargs[0], q_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[2], kv_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[6], q_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_bytes;
            out_read_bytes[1] = kv_bytes;
            out_read_bytes[2] = kv_bytes;
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[3], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = psz;
            }
            if (sparse) {
                uint64_t sel_bytes = 0u;
                if (!dfm_m4_mul4_u64(p.B, p.S_q, p.sel_len, 4u, &sel_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], sel_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = sel_bytes;
            } else if (has_mask) {
                uint64_t mb = mask_batched ? p.B : 1u;
                uint64_t m_bytes = 0u;
                if (!dfm_m4_mul_u64(mb, p.capacity, &m_bytes) ||
                    !dfm_m4_need_buf(&rargs[4], m_bytes, 1u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = m_bytes;
            }
            if (has_gate) {
                if (!dfm_m4_need_buf(&rargs[5], q_bytes, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 5);
                out_read_bytes[5] = q_bytes;
            }
            full_wmask |= (uint16_t)(1u << 6);
            out_write_bytes[6] = q_bytes;
            break;
        }
        case M4_FAM_KEY_COMPRESS_APPEND: {
            M4KeyCompressAppendParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 32u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.T == 0u || p.D == 0u || p.D > 512u ||
                p.rotary_dim > p.D || (p.rotary_dim & 1u) != 0u ||
                p.compress_ratio == 0u || p.compress_ratio > 64u ||
                p.capacity == 0u || (p.flags & ~0x7Fu) != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int has_norm = (fl & (1u << 0)) != 0u;
            int has_gam = (fl & (1u << 1)) != 0u;
            int cbg = (fl & (1u << 2)) != 0u;
            int has_pos_buf = (fl & (1u << 3)) != 0u;
            int pos_is_s32 = (fl & (1u << 4)) != 0u;
            if ((has_gam && !has_norm) || (cbg && !has_gam) || (!has_pos_buf && pos_is_s32)) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_norm) {
                if (!dfm_m4_f32_is_nonneg_finite(p.eps_bits) ||
                    (p.gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.rotary_dim > 0u) {
                if ((p.log2_theta_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.rope_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (!has_pos_buf) {
                uint64_t end_pos = 0u;
                if (!dfm_m4_add_u64(p.pos_static, p.T, &end_pos) || end_pos > p.capacity) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t tok_stride = (p.raw_tok_stride == 0u) ? (uint64_t)p.D : (uint64_t)p.raw_tok_stride;
            uint64_t raw_end = 0u;
            if ((p.raw_tok_stride == 0u && p.raw_off != 0u) ||
                !dfm_m4_add_u64(p.raw_off, p.D, &raw_end) || raw_end > tok_stride) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bt = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.B, p.T, &bt) || bt == 0u ||
                !dfm_m4_mul_u64(bt, 32u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != bt || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t raw_req = 0u, cache_req = 0u;
            if (!dfm_m4_mul3_u64(bt, tok_stride, eb, &raw_req) ||
                !dfm_m4_mul4_u64(p.B, p.capacity, p.D, eb, &cache_req) ||
                !dfm_m4_need_buf(&rargs[0], raw_req, eb) ||
                !dfm_m4_need_buf(&rargs[3], cache_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], cache_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 3));
            out_read_bytes[0] = raw_req;
            out_read_bytes[3] = cache_req;
            if (has_gam) {
                if (!dfm_m4_mul_u64(p.D, eb, &req) || !dfm_m4_need_buf(&rargs[1], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = req;
            }
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[2], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = psz;
            }
            /* raw_cache (3) and block_cache (4) are partial writes; defined by preceding COPY_BYTES. */
            break;
        }
        case M4_FAM_BLOCK_SCORE_RELU: {
            M4BlockScoreReluParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.T == 0u || p.H_idx == 0u || p.H_idx > 16u ||
                p.D_idx == 0u || p.D_idx > 256u ||
                p.rotary_dim > p.D_idx || (p.rotary_dim & 1u) != 0u ||
                p.compress_ratio == 0u || p.compress_ratio > 64u ||
                p.block_topk == 0u || p.capacity < p.compress_ratio ||
                p.max_blocks != (p.capacity / p.compress_ratio) || p.max_blocks == 0u ||
                (p.flags & ~0x7Fu) != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int has_norm = (fl & (1u << 0)) != 0u;
            int has_gam = (fl & (1u << 1)) != 0u;
            int cbg = (fl & (1u << 2)) != 0u;
            int has_pos_buf = (fl & (1u << 3)) != 0u;
            int pos_is_s32 = (fl & (1u << 4)) != 0u;
            if ((has_gam && !has_norm) || (cbg && !has_gam) || (!has_pos_buf && pos_is_s32)) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_norm) {
                if (!dfm_m4_f32_is_nonneg_finite(p.eps_bits) ||
                    (p.gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.rotary_dim > 0u) {
                if ((p.log2_theta_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.rope_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t q_span = 0u, kp1 = 0u, sel_len_chk = 0u;
            if (!dfm_m4_mul_u64(p.H_idx, p.D_idx, &q_span) ||
                !dfm_m4_add_u64(p.block_topk, 1u, &kp1) ||
                !dfm_m4_mul_u64(kp1, p.compress_ratio, &sel_len_chk) ||
                sel_len_chk > UINT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_ts = (p.q_tok_stride == 0u) ? q_span : (uint64_t)p.q_tok_stride;
            uint64_t q_end = 0u;
            if ((p.q_tok_stride == 0u && p.q_off != 0u) ||
                !dfm_m4_add_u64(p.q_off, q_span, &q_end) || q_end > q_ts) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bt = 0u, gx_need = dfm_m4_ceil_div_u64(p.max_blocks, 32u), gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.B, p.T, &bt) || bt == 0u || bt > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != bt || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_req = 0u, bc_req = 0u, sc_req = 0u;
            if (!dfm_m4_mul3_u64(bt, q_ts, eb, &q_req) ||
                !dfm_m4_mul4_u64(p.B, p.capacity, p.D_idx, eb, &bc_req) ||
                !dfm_m4_mul3_u64(bt, p.max_blocks, 4u, &sc_req) ||
                !dfm_m4_need_buf(&rargs[0], q_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], bc_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], sc_req, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 2));
            out_read_bytes[0] = q_req;
            out_read_bytes[2] = bc_req;
            if (has_gam) {
                if (!dfm_m4_mul_u64(p.D_idx, eb, &req) || !dfm_m4_need_buf(&rargs[1], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = req;
            }
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[3], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = psz;
            }
            full_wmask |= (uint16_t)(1u << 4);
            out_write_bytes[4] = sc_req;
            break;
        }
        case M4_FAM_TOPK_SELECT_LARGE_F32: {
            M4TopkSelectLargeParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 256u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.T == 0u ||
                p.compress_ratio == 0u || p.compress_ratio > 64u ||
                p.block_topk == 0u || p.capacity < p.compress_ratio ||
                p.max_blocks != (p.capacity / p.compress_ratio) || p.max_blocks == 0u ||
                (p.flags & ~3u) != 0u || p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int has_pos_buf = (p.flags & 1u) != 0u;
            int pos_is_s32 = (p.flags & 2u) != 0u;
            if (!has_pos_buf && pos_is_s32) return DFM_M4_E_BOUNDS;

            uint64_t bt = 0u, gx_tot = 0u, kp1 = 0u, sel_len = 0u;
            if (!dfm_m4_mul_u64(p.B, p.T, &bt) || bt == 0u ||
                !dfm_m4_mul_u64(bt, 256u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != bt || cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                !dfm_m4_add_u64(p.block_topk, 1u, &kp1) ||
                !dfm_m4_mul_u64(kp1, p.compress_ratio, &sel_len) || sel_len > UINT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t sc_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(bt, p.max_blocks, 4u, &sc_req) ||
                !dfm_m4_mul3_u64(bt, sel_len, 4u, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], sc_req, 4u) ||
                !dfm_m4_need_buf(&rargs[2], out_req, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = sc_req;
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[1], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = psz;
            }
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = out_req;
            break;
        }
        case M4_FAM_QMM_W4_GEMV_SHORTK8_GMIX: {
            M4QmmShortkGmixParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.N_out == 0u || p.K < 64u || p.K > 256u ||
                (p.K % 64u) != 0u || p.G == 0u || p.G > 8u ||
                p.has_bias > 1u || (p.flags & ~7u) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int is_f16 = (kid == DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_F16);
            if ((p.flags & 1u) != 0u) {
                if (is_f16 ? !dfm_m4_f32_is_pos_normal_f16(p.pro_div_bits)
                           : !dfm_m4_f32_is_pos_finite(p.pro_div_bits)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.pro_div_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.flags & 2u) != 0u) {
                if (is_f16 ? !dfm_m4_f32_is_pos_normal_f16(p.out_div_bits)
                           : !dfm_m4_f32_is_pos_finite(p.out_div_bits)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.out_div_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t ch_per_tg = (p.G == 4u) ? 4u : 16u;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N_out, ch_per_tg);
            uint64_t gx_tot = 0u, x_end = 0u, w_rows = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                !dfm_m4_add_u64(p.x_off, p.K, &x_end) ||
                !dfm_m4_mul_u64(p.G, p.N_out, &w_rows)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, aux_req = 0u, out_req = 0u;
            if (!dfm_m4_mul_u64(x_end, eb, &x_req) ||
                !dfm_m4_mul3_u64(w_rows, p.K / 8u, 4u, &w_req) ||
                !dfm_m4_mul3_u64(w_rows, p.K / 64u, eb, &s_req) ||
                !dfm_m4_mul_u64(w_rows, eb, &aux_req) ||
                !dfm_m4_mul_u64(p.N_out, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], w_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], aux_req, eb) ||
                !dfm_m4_need_buf(&rargs[5], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = s_req;
            out_read_bytes[4] = aux_req;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], s_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = s_req;
            }
            full_wmask |= (uint16_t)(1u << 5);
            out_write_bytes[5] = out_req;
            break;
        }
        case M4_FAM_GATED_GROUP_MEAN: {
            M4GatedGroupMeanParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.M == 0u || p.M > (uint32_t)INT32_MAX ||
                p.G == 0u || p.G > 64u || p.D == 0u || p.D > (uint32_t)INT32_MAX ||
                (p.flags & ~3u) != 0u || p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.flags & 2u) != 0u) {
                int is_f16 = (kid == DFM_M4_K_GATED_GROUP_MEAN_F16);
                if (is_f16 ? !dfm_m4_f32_is_pos_normal_f16(p.out_div_bits)
                           : !dfm_m4_f32_is_pos_finite(p.out_div_bits)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.out_div_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t d_vec = dfm_m4_ceil_div_u64(p.D, 4u);
            uint64_t gx_need = dfm_m4_ceil_div_u64(d_vec, 128u);
            uint64_t gy_need = (p.M > 65535u) ? 65535u : (uint64_t)p.M;
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t in_req = 0u, out_req = 0u;
            if (!dfm_m4_mul4_u64(p.M, p.G, p.D, eb, &in_req) ||
                !dfm_m4_mul3_u64(p.M, p.D, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], in_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], in_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = in_req;
            out_read_bytes[1] = in_req;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = out_req;
            break;
        }
        case M4_FAM_BCAST_GATED_ADD: {
            M4BcastGatedAddParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t s_end = 0u;
            if (tg_total != 128u || p.M == 0u || p.M > (uint32_t)INT32_MAX ||
                p.G == 0u || p.G > 64u || p.D == 0u || p.D > (uint32_t)INT32_MAX ||
                !dfm_m4_add_u64(p.s_off, p.G, &s_end) || s_end > p.s_stride ||
                p.act_mode > 1u || (p.flags & ~1u) != 0u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.act_mode == 1u) {
                int is_f16 = (kid == DFM_M4_K_BCAST_GATED_ADD_F16 ||
                              kid == DFM_M4_K_BCAST_GATED_ADD_F16_INPLACE);
                int f16_round = is_f16 && ((p.flags & 1u) != 0u);
                if ((f16_round ? !dfm_m4_f32_is_pos_normal_f16(p.scale_div_bits)
                               : !dfm_m4_f32_is_pos_finite(p.scale_div_bits)) ||
                    (f16_round ? !dfm_m4_f32_is_finite_f16(p.scale_mul_bits)
                               : ((p.scale_mul_bits & 0x7F800000u) == 0x7F800000u))) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.scale_div_bits != 0u || p.scale_mul_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t d_vec = dfm_m4_ceil_div_u64(p.D, 4u);
            uint64_t gx_need = dfm_m4_ceil_div_u64(d_vec, 128u);
            uint64_t gy_need = (p.M > 65535u) ? 65535u : (uint64_t)p.M;
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bg_req = 0u, src_req = 0u, sc_req = 0u;
            if (!dfm_m4_mul4_u64(p.M, p.G, p.D, eb, &bg_req) ||
                !dfm_m4_mul3_u64(p.M, p.D, eb, &src_req) ||
                !dfm_m4_mul3_u64(p.M, p.s_stride, eb, &sc_req) ||
                !dfm_m4_need_buf(&rargs[1], src_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], sc_req, eb) ||
                !dfm_m4_need_buf(&rargs[3], bg_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 1) | (1u << 2));
            out_read_bytes[1] = src_req;
            out_read_bytes[2] = sc_req;
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = bg_req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], bg_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = bg_req;
            }
            full_wmask |= (uint16_t)(1u << 3);
            out_write_bytes[3] = bg_req;
            break;
        }
        case M4_FAM_BCAST_GATED_ADD_RMS_NORM: {
            M4BcastGatedAddRmsNormParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t s_end = 0u, mg = 0u, gx_tot = 0u;
            if (tg_total != 256u || p.M == 0u || p.G == 0u || p.G > 64u ||
                p.D == 0u || p.D > (uint32_t)INT32_MAX ||
                !dfm_m4_add_u64(p.s_off, p.G, &s_end) || s_end > p.s_stride ||
                p.act_mode > 1u || (p.flags & ~0xFu) != 0u ||
                !dfm_m4_f32_is_pos_finite(p.denom_bits) ||
                !dfm_m4_f32_is_nonneg_finite(p.eps_bits) ||
                (p.gamma_shift_bits & 0x7F800000u) == 0x7F800000u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.act_mode == 1u) {
                int is_f16 = (kid == DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16 ||
                              kid == DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16_INPLACE);
                int f16_round = is_f16 && ((p.flags & 1u) != 0u);
                if ((f16_round ? !dfm_m4_f32_is_pos_normal_f16(p.scale_div_bits)
                               : !dfm_m4_f32_is_pos_finite(p.scale_div_bits)) ||
                    (f16_round ? !dfm_m4_f32_is_finite_f16(p.scale_mul_bits)
                               : ((p.scale_mul_bits & 0x7F800000u) == 0x7F800000u))) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.scale_div_bits != 0u || p.scale_mul_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int has_gamma = (p.flags & 2u) != 0u;
            if (has_gamma) {
                if (p.gamma_groups != 1u && p.gamma_groups != p.G) return DFM_M4_E_BOUNDS;
            } else if (p.gamma_groups != 0u || (p.flags & 12u) != 0u ||
                       p.gamma_shift_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul_u64(p.M, p.G, &mg) || mg > UINT32_MAX ||
                !dfm_m4_mul_u64(mg, 256u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != mg || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bg_req = 0u, src_req = 0u, sc_req = 0u;
            if (!dfm_m4_mul4_u64(p.M, p.G, p.D, eb, &bg_req) ||
                !dfm_m4_mul3_u64(p.M, p.D, eb, &src_req) ||
                !dfm_m4_mul3_u64(p.M, p.s_stride, eb, &sc_req) ||
                !dfm_m4_need_buf(&rargs[1], src_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], sc_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], bg_req, eb) ||
                !dfm_m4_need_buf(&rargs[5], bg_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 1) | (1u << 2));
            out_read_bytes[1] = src_req;
            out_read_bytes[2] = sc_req;
            if (has_gamma) {
                uint64_t g_req = 0u;
                if (!dfm_m4_mul3_u64(p.gamma_groups, p.D, eb, &g_req) ||
                    !dfm_m4_need_buf(&rargs[3], g_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = g_req;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = bg_req;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], bg_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = bg_req;
            }
            full_wmask |= (uint16_t)((1u << 4) | (1u << 5));
            out_write_bytes[4] = bg_req;
            out_write_bytes[5] = bg_req;
            break;
        }
        case M4_FAM_QMM_W4_STAGED64_PART: {
            M4QmmParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t split_k = p.pad0;
            if (tg_total != 128u || cmd->tg[0] != 32u || cmd->tg[1] != 4u || cmd->tg[2] != 1u ||
                p.M == 0u || p.N == 0u || p.K == 0u || p.group_size != 64u ||
                p.has_bias != 1u || p.epilogue != 0u || (p.K % 64u) != 0u ||
                split_k < 2u || split_k > 32u || p.pad1 != 0u ||
                p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, 64u);
            uint64_t gy_need = dfm_m4_ceil_div_u64(p.M, 64u);
            if (cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != split_k) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(p.M, p.K, eb, &x_req) ||
                !dfm_m4_mul3_u64(p.N, p.K / 8u, 4u, &w_req) ||
                !dfm_m4_mul3_u64(p.N, p.K / 64u, eb, &s_req) ||
                !dfm_m4_mul4_u64(split_k, p.M, p.N, 4u, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, 8u) ||
                !dfm_m4_need_buf(&rargs[1], w_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[3], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], out_req, 16u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = s_req;
            out_read_bytes[3] = s_req;
            full_wmask |= (uint16_t)(1u << 4);
            out_write_bytes[4] = out_req;
            break;
        }
        case M4_FAM_SPLITK_REDUCE: {
            M4SplitkReduceParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.total_elems == 0u || p.split_k < 2u || p.split_k > 32u || p.epilogue > 2u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u || p.pad3 != 0u || p.pad4 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 2u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t t_vec = dfm_m4_ceil_div_u64(p.total_elems, 4u);
            uint64_t gx_need = dfm_m4_ceil_div_u64(t_vec, cmd->tg[0]);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > (UINT32_MAX / 4u) ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t p_req = 0u, o_req = 0u;
            if (!dfm_m4_mul3_u64(p.split_k, p.total_elems, 4u, &p_req) ||
                !dfm_m4_mul_u64(p.total_elems, eb, &o_req) ||
                !dfm_m4_need_buf(&rargs[0], p_req, 4u) ||
                !dfm_m4_need_buf(&rargs[2], o_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = p_req;
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = o_req;
            } else if (p.epilogue == 1u) {
                if (!dfm_m4_need_buf(&rargs[1], o_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = o_req;
            }
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = o_req;
            break;
        }
        case M4_FAM_UNKNOWN:
        default:
            return DFM_M4_E_UNSUPPORTED;
    }

    *out_eff_read_mask = rmask;
    *out_eff_write_mask = wmask;
    *out_full_write_mask = full_wmask;
    return DFM_M4_OK;
}

/*
 * Resolves in-place / skip-if-same-buf / commutative donated-b rewrite for one command.
 * Shared identically between Pass 1 (validation) and Pass 2 (encoding).
 */
static int32_t dfm_m4_prepare_cmd_bindings(
    const DfmM4Ctx *ctx,
    const DfmM4Cmd *cmd,
    const M4KernelMeta *base_meta,
    DfmM4ResolvedArg *rargs,
    uint16_t *out_eff_kernel,
    int *out_skip,
    uint8_t *out_inpl_src_arg
) {
    uint16_t eff_kernel = cmd->kernel_id;
    int skip = 0;
    uint8_t inpl_src_arg = 0xFFu;

    if (cmd->alias_a != 0xFFu || cmd->alias_b != 0xFFu) {
        if (cmd->alias_a >= cmd->nargs || cmd->alias_b >= cmd->nargs || cmd->alias_a == cmd->alias_b) {
            return DFM_M4_E_BOUNDS;
        }
        if (cmd->alias_a != base_meta->alias_a || cmd->alias_b != base_meta->alias_b) {
            return DFM_M4_E_BOUNDS;
        }
        const DfmM4ResolvedArg *ra = &rargs[cmd->alias_a];
        const DfmM4ResolvedArg *rb = &rargs[cmd->alias_b];
        int same_exact = (!ra->is_null && !rb->is_null &&
                          ra->mtl_buf == rb->mtl_buf &&
                          ra->abs_offset == rb->abs_offset &&
                          ra->length == rb->length);
        if (same_exact) {
            if ((cmd->cmd_flags & DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF) != 0u) {
                if (cmd->kernel_id != DFM_M4_K_COPY_BYTES) return DFM_M4_E_BOUNDS;
                skip = 1;
            } else if (cmd->kernel_inplace != 0xFFFFu) {
                if (cmd->kernel_inplace != base_meta->inplace_partner) {
                    return DFM_M4_E_BOUNDS;
                }
                int allow_inplace = 1;
                if (base_meta->family == M4_FAM_ELEM_BINARY &&
                    cmd->params_len == sizeof(M4ElemBinaryParams)) {
                    M4ElemBinaryParams bp;
                    memcpy(&bp, cmd->params, sizeof(bp));
                    if (bp.a_is_scalar != 0u) {
                        allow_inplace = 0;
                    }
                } else if ((base_meta->family == M4_FAM_QMM_W4_GEMV ||
                            base_meta->family == M4_FAM_QMM_W8_GEMV ||
                            base_meta->family == M4_FAM_QMM_W4_NAX ||
                            base_meta->family == M4_FAM_QMM_W8_NAX ||
                            base_meta->family == M4_FAM_QMM_W4_STAGED64 ||
                            base_meta->family == M4_FAM_QMM_W4_GEMV_G64 ||
                            base_meta->family == M4_FAM_QMM_W4_GEMV_G64X2 ||
                            base_meta->family == M4_FAM_QMM_W4_GEMV_SHORTK8 ||
                            base_meta->family == M4_FAM_QMM_W4_GEMV_SHORTK16) &&
                           cmd->params_len == sizeof(M4QmmParams)) {
                    M4QmmParams qp;
                    memcpy(&qp, cmd->params, sizeof(qp));
                    if (qp.epilogue != 1u) {
                        allow_inplace = 0;
                    }
                } else if (base_meta->family == M4_FAM_GEMM &&
                           cmd->params_len == sizeof(M4GemmParams)) {
                    M4GemmParams gp;
                    memcpy(&gp, cmd->params, sizeof(gp));
                    if (gp.epilogue != 1u) {
                        allow_inplace = 0;
                    }
                } else if (base_meta->family == M4_FAM_WEIGHTED_COMBINE &&
                           cmd->params_len == sizeof(M4WeightedCombineParams)) {
                    M4WeightedCombineParams wp;
                    memcpy(&wp, cmd->params, sizeof(wp));
                    if (wp.epilogue != 1u || wp.res_dtype != base_meta->aux0) {
                        allow_inplace = 0;
                    }
                } else if (base_meta->family == M4_FAM_GATHER_QMM_COMBINE &&
                           cmd->params_len == sizeof(M4GatherQmmCombineParams)) {
                    M4GatherQmmCombineParams cp;
                    memcpy(&cp, cmd->params, sizeof(cp));
                    if (cp.epilogue != 1u || cp.res_dtype != base_meta->aux0) {
                        allow_inplace = 0;
                    }
                } else if (base_meta->family == M4_FAM_SPLITK_REDUCE &&
                           cmd->params_len == sizeof(M4SplitkReduceParams)) {
                    M4SplitkReduceParams sp;
                    memcpy(&sp, cmd->params, sizeof(sp));
                    if (sp.epilogue != 1u) {
                        allow_inplace = 0;
                    }
                }
                if (allow_inplace) {
                    if (ctx->psos[cmd->kernel_inplace] == NULL) {
                        return DFM_M4_E_UNSUPPORTED;
                    }
                    eff_kernel = cmd->kernel_inplace;
                    inpl_src_arg = cmd->alias_a;
                    if ((cmd->cmd_flags & DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL) != 0u) {
                        rargs[cmd->alias_a].mtl_buf = ctx->null_buf;
                        rargs[cmd->alias_a].abs_offset = 0;
                        rargs[cmd->alias_a].rel_offset = 0;
                        rargs[cmd->alias_a].length = 0;
                        rargs[cmd->alias_a].is_null = 1;
                    }
                }
            }
        } else if (base_meta->family == M4_FAM_ELEM_BINARY &&
                   !base_meta->is_inplace &&
                   cmd->kernel_inplace == base_meta->inplace_partner &&
                   cmd->kernel_inplace != 0xFFFFu &&
                   cmd->params_len == sizeof(M4ElemBinaryParams)) {
            /* Commutative donated-b swap: add(0), mul(2), max(4), min(5) when b == out and a != out. */
            M4ElemBinaryParams bp;
            memcpy(&bp, cmd->params, sizeof(bp));
            if ((bp.op == 0u || bp.op == 2u || bp.op == 4u || bp.op == 5u) &&
                bp.a_is_scalar == 0u && bp.b_is_scalar == 0u && (bp.flags & 1u) == 0u &&
                !rargs[1].is_null && !rargs[2].is_null &&
                rargs[1].mtl_buf == rargs[2].mtl_buf &&
                rargs[1].abs_offset == rargs[2].abs_offset &&
                rargs[1].length == rargs[2].length &&
                !dfm_m4_ranges_overlap(&rargs[0], &rargs[2])) {
                if (ctx->psos[cmd->kernel_inplace] == NULL) {
                    return DFM_M4_E_UNSUPPORTED;
                }
                eff_kernel = cmd->kernel_inplace;
                inpl_src_arg = 1u;
                rargs[1] = rargs[0];
                rargs[0].mtl_buf = ctx->null_buf;
                rargs[0].abs_offset = 0;
                rargs[0].rel_offset = 0;
                rargs[0].length = 0;
                rargs[0].is_null = 1;
            }
        }
    } else {
        if ((cmd->cmd_flags & (DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF | DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL)) != 0u ||
            cmd->kernel_inplace != 0xFFFFu) {
            return DFM_M4_E_BOUNDS;
        }
    }

    *out_eff_kernel = eff_kernel;
    *out_skip = skip;
    if (out_inpl_src_arg) *out_inpl_src_arg = inpl_src_arg;
    return DFM_M4_OK;
}

typedef struct {
    uint8_t nargs;
    uint8_t inpl_src_arg;
    uint16_t eff_rmask;
    uint16_t eff_wmask;
    uint16_t full_wmask;
    uint64_t read_bytes[DFM_M4_MAX_ARGS];
    uint64_t write_bytes[DFM_M4_MAX_ARGS];
    void *pso;
    uint32_t max_tg;
} M4CmdFacts;

int32_t dfm_m4_jit_desc_audit(const DfmM4JitKernelDesc *desc) {
    if (!desc) return DFM_M4_E_BOUNDS;
    if (desc->desc_abi != DFM_M4_JIT_DESC_ABI) return DFM_M4_E_BOUNDS;
    if (desc->nargs < 1u || desc->nargs > DFM_M4_MAX_ARGS) return DFM_M4_E_BOUNDS;
    if (desc->params_len < 4u || desc->params_len > DFM_M4_MAX_PARAMS ||
        (desc->params_len & 3u) != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    if ((desc->flags & ~(DFM_M4_JIT_F_GRID_STRIDE | DFM_M4_JIT_F_IDX32)) != 0u ||
        (desc->flags & DFM_M4_JIT_F_GRID_STRIDE) == 0u) {
        return DFM_M4_E_BOUNDS;
    }
    if (desc->tg_multiple != 1u && desc->tg_multiple != 32u) return DFM_M4_E_BOUNDS;
    if (desc->tg_max < desc->tg_multiple || desc->tg_max > 1024u ||
        (desc->tg_max % desc->tg_multiple) != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    if (desc->key_tag == 0u) return DFM_M4_E_BOUNDS;

    uint32_t nwords = (uint32_t)desc->params_len / 4u;
    uint16_t exp_rmask = 0u;
    uint16_t exp_wmask = 0u;
    uint16_t exp_fmask = 0u;

    for (uint8_t a = 0; a < desc->nargs; a++) {
        const DfmM4JitArgDesc *ad = &desc->args[a];
        if (ad->const_elems == 0u) return DFM_M4_E_BOUNDS;
        if (ad->access == 0u ||
            (ad->access & ~(DFM_M4_ARG_READ | DFM_M4_ARG_WRITE)) != 0u) {
            return DFM_M4_E_BOUNDS;
        }
        if (ad->full_write > 1u) return DFM_M4_E_BOUNDS;
        if (ad->full_write != 0u && (ad->access & DFM_M4_ARG_WRITE) == 0u) {
            return DFM_M4_E_BOUNDS;
        }
        if (ad->elem_bytes != 1u && ad->elem_bytes != 2u &&
            ad->elem_bytes != 4u && ad->elem_bytes != 8u) {
            return DFM_M4_E_BOUNDS;
        }
        if (ad->align == 0u || ad->align > 16u ||
            (ad->align & (uint8_t)(ad->align - 1u)) != 0u ||
            ad->align < ad->elem_bytes) {
            return DFM_M4_E_BOUNDS;
        }
        if (ad->ndyn > DFM_M4_JIT_MAX_DYN) return DFM_M4_E_BOUNDS;
        for (uint8_t i = 0; i < ad->ndyn; i++) {
            if ((uint32_t)ad->dyn_word[i] >= nwords) return DFM_M4_E_BOUNDS;
        }
        for (uint8_t i = ad->ndyn; i < DFM_M4_JIT_MAX_DYN; i++) {
            if (ad->dyn_word[i] != 0xFFu) return DFM_M4_E_BOUNDS;
        }
        for (uint8_t r = 0; r < 7u; r++) {
            if (ad->reserved[r] != 0u) return DFM_M4_E_BOUNDS;
        }
        if ((ad->access & DFM_M4_ARG_READ) != 0u) exp_rmask |= (uint16_t)(1u << a);
        if ((ad->access & DFM_M4_ARG_WRITE) != 0u) exp_wmask |= (uint16_t)(1u << a);
        if (ad->full_write != 0u) exp_fmask |= (uint16_t)(1u << a);
    }

    for (uint8_t a = desc->nargs; a < DFM_M4_MAX_ARGS; a++) {
        const uint8_t *raw = (const uint8_t *)&desc->args[a];
        for (size_t k = 0; k < sizeof(DfmM4JitArgDesc); k++) {
            if (raw[k] != 0u) return DFM_M4_E_BOUNDS;
        }
    }

    if (exp_wmask == 0u) return DFM_M4_E_BOUNDS;
    if (desc->read_mask != exp_rmask ||
        desc->write_mask != exp_wmask ||
        desc->full_write_mask != exp_fmask) {
        return DFM_M4_E_BOUNDS;
    }

    if (desc->alias_a != 0xFFu || desc->alias_b != 0xFFu) {
        if (desc->alias_a >= desc->nargs || desc->alias_b >= desc->nargs ||
            desc->alias_a == desc->alias_b) {
            return DFM_M4_E_BOUNDS;
        }
        const DfmM4JitArgDesc *aa = &desc->args[desc->alias_a];
        const DfmM4JitArgDesc *ab = &desc->args[desc->alias_b];
        if (aa->access != DFM_M4_ARG_READ || ab->full_write != 1u) {
            return DFM_M4_E_BOUNDS;
        }
        if (aa->elem_bytes != ab->elem_bytes ||
            aa->const_elems != ab->const_elems ||
            aa->ndyn != ab->ndyn ||
            memcmp(aa->dyn_word, ab->dyn_word, DFM_M4_JIT_MAX_DYN) != 0) {
            return DFM_M4_E_BOUNDS;
        }
    }
    return DFM_M4_OK;
}

/*
 * Resolves strict MSL Section 5.2 in-place aliasing for a runtime-compiled kernel command.
 * Shared identically between Pass 1 (validation) and Pass 2 (encoding).
 */
static int32_t dfm_m4_prepare_jit_bindings(
    const DfmM4Ctx *ctx,
    const DfmM4Cmd *cmd,
    const DfmM4JitView *jv,
    DfmM4ResolvedArg *rargs,
    int *out_use_inplace,
    void **out_pso,
    uint32_t *out_max_tg,
    uint8_t *out_inpl_src_arg
) {
    const DfmM4JitKernelDesc *desc = jv->desc;
    int use_inplace = 0;
    void *pso = jv->pso;
    uint32_t max_tg = jv->max_tg;
    if (max_tg > desc->tg_max) max_tg = desc->tg_max;
    uint8_t inpl_src_arg = 0xFFu;

    if (cmd->kernel_inplace == 0xFFFFu) {
        if (cmd->alias_a != 0xFFu || cmd->alias_b != 0xFFu || cmd->cmd_flags != 0u) {
            return DFM_M4_E_BOUNDS;
        }
    } else if (cmd->kernel_inplace == cmd->kernel_id) {
        if (desc->alias_a == 0xFFu || desc->alias_b == 0xFFu ||
            cmd->alias_a != desc->alias_a || cmd->alias_b != desc->alias_b ||
            cmd->cmd_flags != DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL) {
            return DFM_M4_E_BOUNDS;
        }
        const DfmM4ResolvedArg *ra = &rargs[cmd->alias_a];
        const DfmM4ResolvedArg *rb = &rargs[cmd->alias_b];
        int same_exact = (!ra->is_null && !rb->is_null &&
                          ra->mtl_buf == rb->mtl_buf &&
                          ra->abs_offset == rb->abs_offset &&
                          ra->length == rb->length);
        if (same_exact) {
            if (jv->pso_inplace == NULL) {
                return DFM_M4_E_UNSUPPORTED;
            }
            use_inplace = 1;
            pso = jv->pso_inplace;
            max_tg = jv->max_tg_inplace;
            if (max_tg > desc->tg_max) max_tg = desc->tg_max;
            inpl_src_arg = cmd->alias_a;
            rargs[cmd->alias_a].mtl_buf = ctx->null_buf;
            rargs[cmd->alias_a].abs_offset = 0;
            rargs[cmd->alias_a].rel_offset = 0;
            rargs[cmd->alias_a].length = 0;
            rargs[cmd->alias_a].is_null = 1;
        }
    } else {
        return DFM_M4_E_BOUNDS;
    }

    if (out_use_inplace) *out_use_inplace = use_inplace;
    if (out_pso) *out_pso = pso;
    if (out_max_tg) *out_max_tg = max_tg;
    if (out_inpl_src_arg) *out_inpl_src_arg = inpl_src_arg;
    return DFM_M4_OK;
}

static int32_t dfm_m4_validate_jit_cmd(
    const DfmM4JitKernelDesc *desc,
    const DfmM4Cmd *cmd,
    const DfmM4ResolvedArg *rargs,
    int use_inplace,
    uint32_t eff_max_tg,
    M4CmdFacts *facts
) {
    if (eff_max_tg == 0u ||
        cmd->tg[0] > eff_max_tg ||
        (cmd->tg[0] % desc->tg_multiple) != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    uint64_t grid_prod = 0u, total_threads = 0u;
    if (!dfm_m4_mul3_u64(cmd->grid[0], cmd->grid[1], cmd->grid[2], &grid_prod) ||
        !dfm_m4_mul_u64(grid_prod, cmd->tg[0], &total_threads) ||
        total_threads > UINT32_MAX) {
        return DFM_M4_E_BOUNDS;
    }

    facts->nargs = desc->nargs;
    facts->eff_rmask = desc->read_mask;
    facts->eff_wmask = desc->write_mask;
    facts->full_wmask = desc->full_write_mask;
    memset(facts->read_bytes, 0, sizeof(facts->read_bytes));
    memset(facts->write_bytes, 0, sizeof(facts->write_bytes));

    uint64_t fp_bytes_arr[DFM_M4_MAX_ARGS];
    memset(fp_bytes_arr, 0, sizeof(fp_bytes_arr));

    for (uint8_t a = 0; a < desc->nargs; a++) {
        const DfmM4JitArgDesc *ad = &desc->args[a];
        uint64_t elems = ad->const_elems;
        for (uint8_t i = 0; i < ad->ndyn; i++) {
            uint32_t w = 0u;
            memcpy(&w, cmd->params + (size_t)ad->dyn_word[i] * 4u, sizeof(w));
            if (!dfm_m4_mul_u64(elems, (uint64_t)w, &elems)) {
                return DFM_M4_E_BOUNDS;
            }
        }
        if ((desc->flags & DFM_M4_JIT_F_IDX32) != 0u && elems > UINT32_MAX) {
            return DFM_M4_E_BOUNDS;
        }
        uint64_t fp_bytes = 0u;
        if (!dfm_m4_mul_u64(elems, (uint64_t)ad->elem_bytes, &fp_bytes)) {
            return DFM_M4_E_BOUNDS;
        }
        fp_bytes_arr[a] = fp_bytes;

        const DfmM4ResolvedArg *check_ra = (use_inplace && a == cmd->alias_a)
            ? &rargs[cmd->alias_b]
            : &rargs[a];
        if (!dfm_m4_need_buf(check_ra, fp_bytes, (uint64_t)ad->align)) {
            return DFM_M4_E_BOUNDS;
        }
        if ((desc->read_mask & (uint16_t)(1u << a)) != 0u) {
            facts->read_bytes[a] = fp_bytes;
        }
        if ((desc->write_mask & (uint16_t)(1u << a)) != 0u) {
            facts->write_bytes[a] = fp_bytes;
        }
    }

    if (use_inplace) {
        facts->eff_rmask &= (uint16_t)~(1u << cmd->alias_a);
        facts->read_bytes[cmd->alias_a] = 0u;
        facts->eff_rmask |= (uint16_t)(1u << cmd->alias_b);
        facts->read_bytes[cmd->alias_b] = fp_bytes_arr[cmd->alias_b];
    }
    return DFM_M4_OK;
}

static int32_t dfm_m4_validate_plan_internal(
    const DfmM4Ctx *ctx,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    const DfmM4JitView *jit_kernels,
    uint32_t num_jit_kernels,
    uint32_t *out_active_cmds,
    DfmM4PlanHdr *out_hdr,
    int *out_has_jit
) {
    if (!ctx || !plan_data || plan_len < sizeof(DfmM4PlanHdr) ||
        (num_inputs > 0u && !inputs) || (num_outputs > 0u && !outputs) ||
        (num_jit_kernels > 0u && !jit_kernels)) {
        return DFM_M4_E_BOUNDS;
    }

    DfmM4PlanHdr hdr;
    memcpy(&hdr, plan_data, sizeof(hdr));
    if (hdr.magic != DFM_M4_PLAN_MAGIC ||
        hdr.plan_abi != DFM_M4_PLAN_ABI ||
        hdr.ncmd > DFM_M4_MAX_CMDS ||
        (hdr.flags & ~(DFM_M4_PLAN_FLAG_FLUSH | DFM_M4_PLAN_FLAG_CONCURRENT)) != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    size_t expected_len = sizeof(DfmM4PlanHdr) + (size_t)hdr.ncmd * sizeof(DfmM4Cmd);
    if (plan_len != expected_len) {
        return DFM_M4_E_BOUNDS;
    }
    if (hdr.scratch_bytes > 0u) {
        if (!scratch || !scratch->supported || scratch->logical_len < hdr.scratch_bytes) {
            return DFM_M4_E_BOUNDS;
        }
    }

    /* Audit every supplied runtime kernel descriptor once per plan validation. */
    for (uint32_t j = 0; j < num_jit_kernels; j++) {
        if (jit_kernels[j].desc == NULL ||
            jit_kernels[j].pso == NULL ||
            dfm_m4_jit_desc_audit(jit_kernels[j].desc) != DFM_M4_OK) {
            return DFM_M4_E_UNSUPPORTED;
        }
    }

    /* Clamp effective scratch logical extent strictly to hdr.scratch_bytes. */
    DfmM4BufBinding eff_scratch;
    memset(&eff_scratch, 0, sizeof(eff_scratch));
    if (scratch != NULL) {
        eff_scratch = *scratch;
        if (eff_scratch.logical_len > hdr.scratch_bytes) {
            eff_scratch.logical_len = hdr.scratch_bytes;
        }
    }

    /* Reject physically overlapping distinct output buffers or scratch aliasing inputs/outputs. */
    for (uint32_t j = 0; j < num_outputs; j++) {
        for (uint32_t k = j + 1u; k < num_outputs; k++) {
            if (dfm_m4_bindings_overlap(&outputs[j], &outputs[k])) {
                return DFM_M4_E_UNSUPPORTED;
            }
        }
        if (hdr.scratch_bytes > 0u && dfm_m4_bindings_overlap(&eff_scratch, &outputs[j])) {
            return DFM_M4_E_UNSUPPORTED;
        }
    }
    if (hdr.scratch_bytes > 0u) {
        for (uint32_t k = 0; k < num_inputs; k++) {
            if (dfm_m4_bindings_overlap(&eff_scratch, &inputs[k])) {
                return DFM_M4_E_UNSUPPORTED;
            }
        }
    }

    uint8_t out_def_stack[64];
    uint8_t out_rd_stack[64];
    uint8_t in_ow_stack[64];
    uint32_t aliased_in_stack[64];
    uint8_t *out_defined = (num_outputs <= 64u)
        ? out_def_stack
        : (uint8_t *)calloc(num_outputs > 0u ? num_outputs : 1u, 1u);
    uint8_t *out_readable = (num_outputs <= 64u)
        ? out_rd_stack
        : (uint8_t *)calloc(num_outputs > 0u ? num_outputs : 1u, 1u);
    uint8_t *in_overwritten = (num_inputs <= 64u)
        ? in_ow_stack
        : (uint8_t *)calloc(num_inputs > 0u ? num_inputs : 1u, 1u);
    uint32_t *aliased_in = (num_inputs <= 64u)
        ? aliased_in_stack
        : (uint32_t *)malloc((size_t)(num_inputs > 0u ? num_inputs : 1u) * sizeof(uint32_t));
    if (!out_defined || !out_readable || !in_overwritten || !aliased_in) {
        if (out_defined && out_defined != out_def_stack) free(out_defined);
        if (out_readable && out_readable != out_rd_stack) free(out_readable);
        if (in_overwritten && in_overwritten != in_ow_stack) free(in_overwritten);
        if (aliased_in && aliased_in != aliased_in_stack) free(aliased_in);
        return DFM_M4_E_ENCODE;
    }
    if (out_defined == out_def_stack && num_outputs > 0u) memset(out_def_stack, 0, num_outputs);
    if (out_readable == out_rd_stack && num_outputs > 0u) memset(out_rd_stack, 0, num_outputs);
    if (in_overwritten == in_ow_stack && num_inputs > 0u) memset(in_ow_stack, 0, num_inputs);

    /*
     * Precompute:
     * 1) out_readable[j]: output j is zero-byte or fully backed by an input (donated).
     * 2) aliased_in[0..n_aliased_in): exact subset of inputs physically overlapping any output.
     *    Because scratch is already verified disjoint from all inputs, only writes to SPACE_OUT
     *    can overwrite an input, and only inputs in aliased_in[] can ever be affected.
     */
    uint32_t n_aliased_in = 0u;
    for (uint32_t j = 0; j < num_outputs; j++) {
        if (outputs[j].logical_len == 0u) {
            out_readable[j] = 1u;
        }
    }
    for (uint32_t k = 0; k < num_inputs; k++) {
        int any_ov = 0;
        for (uint32_t j = 0; j < num_outputs; j++) {
            if (outputs[j].logical_len == 0u) continue;
            if (dfm_m4_bindings_overlap(&outputs[j], &inputs[k])) {
                any_ov = 1;
                if (!out_readable[j] && dfm_m4_binding_within(&outputs[j], &inputs[k])) {
                    out_readable[j] = 1u;
                }
            }
        }
        if (any_ov) {
            aliased_in[n_aliased_in++] = k;
        }
    }

    M4RangeSet scr_init;
    dfm_m4_rset_init(&scr_init);

    typedef struct {
        uint32_t pairs;
        uint32_t E;
        uint32_t bm;
        uint32_t max_tiles;
        DfmM4ResolvedArg sp_arg;
        DfmM4ResolvedArg td_arg;
        DfmM4ResolvedArg nt_arg;
    } M4MoeRouteTrack;
    M4MoeRouteTrack route_plans[64];
    uint32_t num_route_plans = 0u;

    const uint8_t *cmd_bytes = plan_data + sizeof(DfmM4PlanHdr);
    uint32_t active_cmds = 0;
    int has_jit = 0;
    int32_t rc = DFM_M4_OK;

    for (uint32_t ci = 0; ci < hdr.ncmd; ci++) {
        DfmM4Cmd cmd;
        memcpy(&cmd, cmd_bytes + (size_t)ci * sizeof(DfmM4Cmd), sizeof(cmd));

        DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
        DfmM4ResolvedArg orig_rargs[DFM_M4_MAX_ARGS];
        M4CmdFacts facts;
        memset(&facts, 0, sizeof(facts));
        facts.inpl_src_arg = 0xFFu;

        if (cmd.kernel_id >= DFM_M4_JIT_BASE) {
            uint32_t j = (uint32_t)cmd.kernel_id - DFM_M4_JIT_BASE;
            if (j >= num_jit_kernels) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            const DfmM4JitView *jv = &jit_kernels[j];
            const DfmM4JitKernelDesc *desc = jv->desc;
            if (cmd.nargs != desc->nargs ||
                cmd.params_len != desc->params_len ||
                cmd.reserved != desc->key_tag ||
                cmd.grid[0] == 0u || cmd.grid[1] != 1u || cmd.grid[2] != 1u ||
                cmd.tg[0] == 0u || cmd.tg[1] != 1u || cmd.tg[2] != 1u) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }

            for (uint8_t a = 0; a < cmd.nargs; a++) {
                rc = dfm_m4_resolve_arg(
                    ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, &eff_scratch, &rargs[a]
                );
                if (rc != DFM_M4_OK) break;
            }
            if (rc != DFM_M4_OK) break;
            memcpy(orig_rargs, rargs, (size_t)cmd.nargs * sizeof(DfmM4ResolvedArg));

            int use_inplace = 0;
            rc = dfm_m4_prepare_jit_bindings(
                ctx, &cmd, jv, rargs, &use_inplace, &facts.pso, &facts.max_tg, &facts.inpl_src_arg
            );
            if (rc != DFM_M4_OK) break;

            rc = dfm_m4_validate_jit_cmd(desc, &cmd, rargs, use_inplace, facts.max_tg, &facts);
            if (rc != DFM_M4_OK) break;
            has_jit = 1;
        } else {
            if (cmd.kernel_id >= DFM_M4_KERNEL_COUNT) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            if (ctx->psos[cmd.kernel_id] == NULL) {
                rc = DFM_M4_E_UNSUPPORTED;
                break;
            }
            M4KernelMeta base_meta = dfm_m4_kernel_meta(cmd.kernel_id);
            if (base_meta.family == M4_FAM_UNKNOWN) {
                rc = DFM_M4_E_UNSUPPORTED;
                break;
            }
            if (cmd.nargs != base_meta.nargs ||
                cmd.nargs == 0 || cmd.nargs > DFM_M4_MAX_ARGS ||
                cmd.params_len != base_meta.params_len ||
                cmd.params_len > DFM_M4_MAX_PARAMS ||
                cmd.reserved != 0u ||
                (cmd.cmd_flags & ~(DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF | DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL)) != 0u) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            if (cmd.kernel_inplace != 0xFFFFu && cmd.kernel_inplace != base_meta.inplace_partner) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            if (cmd.grid[0] == 0u || cmd.grid[1] == 0u || cmd.grid[2] == 0u ||
                cmd.tg[0] == 0u || cmd.tg[1] == 0u || cmd.tg[2] == 0u) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }

            for (uint8_t a = 0; a < cmd.nargs; a++) {
                rc = dfm_m4_resolve_arg(
                    ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, &eff_scratch, &rargs[a]
                );
                if (rc != DFM_M4_OK) break;
            }
            if (rc != DFM_M4_OK) break;
            memcpy(orig_rargs, rargs, (size_t)cmd.nargs * sizeof(DfmM4ResolvedArg));

            uint16_t eff_kernel = cmd.kernel_id;
            int skip = 0;
            rc = dfm_m4_prepare_cmd_bindings(
                ctx, &cmd, &base_meta, rargs, &eff_kernel, &skip, &facts.inpl_src_arg
            );
            if (rc != DFM_M4_OK) break;

            if (skip) {
                /* Skipped COPY_BYTES requires src to be readable and defines dst_out when full-sized. */
                M4CopyBytesParams cp;
                memcpy(&cp, cmd.params, sizeof(cp));
                if (cp.nbytes > rargs[0].length || cp.nbytes > rargs[1].length) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
                if (cp.nbytes > 0u) {
                    if (rargs[0].space == DFM_M4_SPACE_IN) {
                        if (in_overwritten[rargs[0].slot]) {
                            rc = DFM_M4_E_UNSUPPORTED;
                            break;
                        }
                    } else if (rargs[0].space == DFM_M4_SPACE_OUT) {
                        if (!out_readable[rargs[0].slot]) {
                            rc = DFM_M4_E_BOUNDS;
                            break;
                        }
                    } else if (rargs[0].space == DFM_M4_SPACE_SCRATCH) {
                        uint64_t r_end = 0;
                        if (!dfm_m4_add_u64(rargs[0].rel_offset, cp.nbytes, &r_end) ||
                            !dfm_m4_rset_covers(&scr_init, rargs[0].rel_offset, r_end)) {
                            rc = DFM_M4_E_BOUNDS;
                            break;
                        }
                    }
                }
                if (rargs[1].space == DFM_M4_SPACE_OUT &&
                    rargs[1].rel_offset == 0u &&
                    cp.nbytes == outputs[rargs[1].slot].logical_len) {
                    out_defined[rargs[1].slot] = 1u;
                    out_readable[rargs[1].slot] = 1u;
                }
                continue;
            }

            /* Overflow-safe threadgroup size check against effective PSO maxTotalThreadsPerThreadgroup. */
            uint32_t max_tpg = ctx->max_tg_threads[eff_kernel];
            if (max_tpg == 0u ||
                cmd.tg[0] > max_tpg || cmd.tg[1] > max_tpg || cmd.tg[2] > max_tpg) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            uint64_t tg_total = 0u;
            if (!dfm_m4_mul3_u64(cmd.tg[0], cmd.tg[1], cmd.tg[2], &tg_total) ||
                tg_total > (uint64_t)max_tpg) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }

            M4KernelMeta eff_meta = dfm_m4_kernel_meta(eff_kernel);
            if (eff_meta.family == M4_FAM_UNKNOWN) {
                rc = DFM_M4_E_UNSUPPORTED;
                break;
            }
            facts.nargs = cmd.nargs;
            facts.pso = ctx->psos[eff_kernel];
            facts.max_tg = max_tpg;
            rc = dfm_m4_validate_kernel_params(
                &eff_meta, &cmd, tg_total, rargs,
                &facts.eff_rmask, &facts.eff_wmask, &facts.full_wmask,
                facts.read_bytes, facts.write_bytes
            );
            if (rc != DFM_M4_OK) break;

            if (eff_meta.family == M4_FAM_GATHER_QMM_EXPERT) {
                /* Prove args 4..6 were produced by a live matching MOE_ROUTE_PLAN so full_wmask bit 8 is sound. */
                M4GatherQmmExpertParams ep;
                memcpy(&ep, cmd.params, sizeof(ep));
                int route_ok = 0;
                for (uint32_t ri = 0u; ri < num_route_plans; ri++) {
                    const M4MoeRouteTrack *tr = &route_plans[ri];
                    if (tr->pairs == ep.pairs && tr->E == ep.E && tr->bm == ep.bm &&
                        tr->max_tiles == ep.max_tiles &&
                        tr->sp_arg.mtl_buf == rargs[4].mtl_buf &&
                        tr->sp_arg.abs_offset == rargs[4].abs_offset &&
                        tr->sp_arg.length == rargs[4].length &&
                        tr->td_arg.mtl_buf == rargs[5].mtl_buf &&
                        tr->td_arg.abs_offset == rargs[5].abs_offset &&
                        tr->td_arg.length == rargs[5].length &&
                        tr->nt_arg.mtl_buf == rargs[6].mtl_buf &&
                        tr->nt_arg.abs_offset == rargs[6].abs_offset &&
                        tr->nt_arg.length == rargs[6].length) {
                        route_ok = 1;
                        break;
                    }
                }
                if (!route_ok) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
            }
        }

        /* Enforce authoritative read/write roles: never allow writing to SPACE_IN or SPACE_NULL. */
        for (uint8_t a = 0; a < facts.nargs; a++) {
            int is_write = ((facts.eff_wmask & (uint16_t)(1u << a)) != 0u);
            if (is_write) {
                if ((cmd.args[a].flags & DFM_M4_ARG_WRITE) == 0u) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
                if (rargs[a].space == DFM_M4_SPACE_IN || rargs[a].space == DFM_M4_SPACE_NULL) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
                rargs[a].flags = (uint8_t)(DFM_M4_ARG_READ | DFM_M4_ARG_WRITE);
            } else {
                rargs[a].flags = DFM_M4_ARG_READ;
            }
        }
        if (rc != DFM_M4_OK) break;

        /* Enforce MSL Section 5.2 non-aliasing using authoritative shader write roles. */
        for (uint8_t a = 0; a < facts.nargs; a++) {
            for (uint8_t b = a + 1u; b < facts.nargs; b++) {
                if (((rargs[a].flags | rargs[b].flags) & DFM_M4_ARG_WRITE) != 0 &&
                    dfm_m4_ranges_overlap(&rargs[a], &rargs[b])) {
                    rc = DFM_M4_E_UNSUPPORTED;
                    break;
                }
            }
            if (rc != DFM_M4_OK) break;
        }
        if (rc != DFM_M4_OK) break;

        /* Sequential initialization and plan-wide donated input liveness check before writes. */
        if (facts.inpl_src_arg != 0xFFu &&
            cmd.alias_b < facts.nargs &&
            (facts.eff_rmask & (uint16_t)(1u << cmd.alias_b)) != 0u &&
            facts.read_bytes[cmd.alias_b] > 0u &&
            orig_rargs[facts.inpl_src_arg].space == DFM_M4_SPACE_IN &&
            in_overwritten[orig_rargs[facts.inpl_src_arg].slot]) {
            rc = DFM_M4_E_UNSUPPORTED;
            break;
        }
        for (uint8_t a = 0; a < facts.nargs; a++) {
            if ((facts.eff_rmask & (uint16_t)(1u << a)) == 0u || facts.read_bytes[a] == 0u) continue;
            if (rargs[a].space == DFM_M4_SPACE_IN) {
                if (in_overwritten[rargs[a].slot]) {
                    rc = DFM_M4_E_UNSUPPORTED;
                    break;
                }
            } else if (rargs[a].space == DFM_M4_SPACE_OUT) {
                if (!out_readable[rargs[a].slot]) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
            } else if (rargs[a].space == DFM_M4_SPACE_SCRATCH) {
                uint64_t r_end = 0;
                if (!dfm_m4_add_u64(rargs[a].rel_offset, facts.read_bytes[a], &r_end) ||
                    !dfm_m4_rset_covers(&scr_init, rargs[a].rel_offset, r_end)) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
            }
        }
        if (rc != DFM_M4_OK) break;

        /* Record writes: taint any physically aliased inputs, invalidate overwritten route plans, and advance coverage. */
        for (uint8_t a = 0; a < facts.nargs; a++) {
            if ((facts.eff_wmask & (uint16_t)(1u << a)) == 0u) continue;
            for (uint32_t ri = 0u; ri < num_route_plans; ) {
                if (dfm_m4_ranges_overlap(&rargs[a], &route_plans[ri].sp_arg) ||
                    dfm_m4_ranges_overlap(&rargs[a], &route_plans[ri].td_arg) ||
                    dfm_m4_ranges_overlap(&rargs[a], &route_plans[ri].nt_arg)) {
                    route_plans[ri] = route_plans[--num_route_plans];
                } else {
                    ri++;
                }
            }
            if (rargs[a].space == DFM_M4_SPACE_OUT && n_aliased_in > 0u) {
                for (uint32_t ai = 0; ai < n_aliased_in; ai++) {
                    uint32_t k = aliased_in[ai];
                    if (!in_overwritten[k] && dfm_m4_binding_overlaps_arg(&inputs[k], &rargs[a])) {
                        in_overwritten[k] = 1u;
                    }
                }
            }
            if ((facts.full_wmask & (uint16_t)(1u << a)) != 0u) {
                if (rargs[a].space == DFM_M4_SPACE_OUT &&
                    rargs[a].rel_offset == 0u &&
                    facts.write_bytes[a] == outputs[rargs[a].slot].logical_len) {
                    out_defined[rargs[a].slot] = 1u;
                    out_readable[rargs[a].slot] = 1u;
                } else if (rargs[a].space == DFM_M4_SPACE_SCRATCH && facts.write_bytes[a] > 0u) {
                    uint64_t w_end = 0;
                    if (!dfm_m4_add_u64(rargs[a].rel_offset, facts.write_bytes[a], &w_end) ||
                        !dfm_m4_rset_add(&scr_init, rargs[a].rel_offset, w_end)) {
                        rc = DFM_M4_E_ENCODE;
                        break;
                    }
                }
            }
        }
        if (rc != DFM_M4_OK) break;

        if (cmd.kernel_id == DFM_M4_K_MOE_ROUTE_PLAN) {
            M4MoeRoutePlanParams rp;
            memcpy(&rp, cmd.params, sizeof(rp));
            if (num_route_plans == 64u) {
                memmove(&route_plans[0], &route_plans[1], 63u * sizeof(M4MoeRouteTrack));
                num_route_plans = 63u;
            }
            route_plans[num_route_plans].pairs = rp.pairs;
            route_plans[num_route_plans].E = rp.E;
            route_plans[num_route_plans].bm = rp.bm;
            route_plans[num_route_plans].max_tiles = rp.max_tiles;
            route_plans[num_route_plans].sp_arg = rargs[1];
            route_plans[num_route_plans].td_arg = rargs[2];
            route_plans[num_route_plans].nt_arg = rargs[3];
            num_route_plans++;
        }

        active_cmds++;
    }

    if (rc == DFM_M4_OK) {
        /* Reject empty or incomplete plans that leave any nonempty output buffer uninitialized. */
        for (uint32_t j = 0; j < num_outputs; j++) {
            if (outputs[j].logical_len > 0u && !out_defined[j]) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
        }
    }

    dfm_m4_rset_destroy(&scr_init);
    if (out_defined != out_def_stack) free(out_defined);
    if (out_readable != out_rd_stack) free(out_readable);
    if (in_overwritten != in_ow_stack) free(in_overwritten);
    if (aliased_in != aliased_in_stack) free(aliased_in);
    if (rc == DFM_M4_OK) {
        if (out_active_cmds) *out_active_cmds = active_cmds;
        if (out_hdr) *out_hdr = hdr;
        if (out_has_jit) *out_has_jit = has_jit;
    }
    return rc;
}
