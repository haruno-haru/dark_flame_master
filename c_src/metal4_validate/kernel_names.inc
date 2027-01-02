/* Metal 4 kernel name table and mirror of shader POD parameter structs. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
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
    "dfm_m4_bcast_gated_add_rms_norm_f32_inplace",

    /* 199..201: Fused T=1 gated delta step + grouped/gated RMSNorm */
    "dfm_m4_gated_delta_step_norm_bf16",
    "dfm_m4_gated_delta_step_norm_f16",
    "dfm_m4_gated_delta_step_norm_f32",

    /* 202..205: Narrow-N multi-SG W4 g64 GEMV and fused SwiGLU + auxiliary sibling GEMV */
    "dfm_m4_qmm_w4_gemv_g64_narrow_bf16",
    "dfm_m4_qmm_w4_gemv_g64_narrow_f16",
    "dfm_m4_qmm_w4_gemv_g64_swiglu_aux_bf16",
    "dfm_m4_qmm_w4_gemv_g64_swiglu_aux_f16",

    /* 206..208: In-place alias-safe KV cache path compaction */
    "dfm_m4_kv_compact_path_bf16",
    "dfm_m4_kv_compact_path_f16",
    "dfm_m4_kv_compact_path_f32",

    /* 209..214: Read-only tree-verify and rank-a path-commit gated delta recurrence */
    "dfm_m4_gated_delta_verify_tree_bf16",
    "dfm_m4_gated_delta_verify_tree_f16",
    "dfm_m4_gated_delta_verify_tree_f32",
    "dfm_m4_gated_delta_commit_path_bf16",
    "dfm_m4_gated_delta_commit_path_f16",
    "dfm_m4_gated_delta_commit_path_f32",

    /* 215..216: Fused GPU-sorted expert-stationary W4 g64 Gate+Up+SwiGLU */
    "dfm_m4_gather_qmm_w4g64_expert_glu_bf16",
    "dfm_m4_gather_qmm_w4g64_expert_glu_f16",

    /* 217..220: Multi-TG 11-bit radix/histogram row-wise Top-K */
    "dfm_m4_top_k_radix_zero",
    "dfm_m4_top_k_radix_hist",
    "dfm_m4_top_k_radix_compact",
    "dfm_m4_top_k_radix_sort",

    /* 221..235: Safe split-scale OCP MXFP4 GEMV, NAX, and dequantize */
    "dfm_m4_qmm_mxfp4_gemv_bf16",
    "dfm_m4_qmm_mxfp4_gemv_bf16_inplace",
    "dfm_m4_qmm_mxfp4_gemv_f16",
    "dfm_m4_qmm_mxfp4_gemv_f16_inplace",
    "dfm_m4_qmm_mxfp4_gemv_f32",
    "dfm_m4_qmm_mxfp4_gemv_f32_inplace",
    "dfm_m4_qmm_mxfp4_nax_bf16",
    "dfm_m4_qmm_mxfp4_nax_bf16_inplace",
    "dfm_m4_qmm_mxfp4_nax_f16",
    "dfm_m4_qmm_mxfp4_nax_f16_inplace",
    "dfm_m4_qmm_mxfp4_nax_f32",
    "dfm_m4_qmm_mxfp4_nax_f32_inplace",
    "dfm_m4_quant_dequant_mxfp4_bf16",
    "dfm_m4_quant_dequant_mxfp4_f16",
    "dfm_m4_quant_dequant_mxfp4_f32",

    /* 236..243: Wide-tile (64x128) dense BF16/F16 NAX matmul2d */
    "dfm_m4_gemm_nt_bf16_64x128",
    "dfm_m4_gemm_nt_bf16_64x128_inplace",
    "dfm_m4_gemm_nn_bf16_64x128",
    "dfm_m4_gemm_nn_bf16_64x128_inplace",
    "dfm_m4_gemm_nt_f16_64x128",
    "dfm_m4_gemm_nt_f16_64x128_inplace",
    "dfm_m4_gemm_nn_f16_64x128",
    "dfm_m4_gemm_nn_f16_64x128_inplace",

    /* 244..247: Fused MoE routed down+combine + shared down_proj (+ optional HC inject) */
    "dfm_m4_gather_qmm_w4g64_combine_shared_bf16",
    "dfm_m4_gather_qmm_w4g64_combine_shared_bf16_inplace",
    "dfm_m4_gather_qmm_w4g64_combine_shared_f16",
    "dfm_m4_gather_qmm_w4g64_combine_shared_f16_inplace",

    /* 248..259: MLX 3-bit and 6-bit quantized decode GEMV */
    "dfm_m4_qmm_w3_gemv_bf16",
    "dfm_m4_qmm_w3_gemv_bf16_inplace",
    "dfm_m4_qmm_w3_gemv_f16",
    "dfm_m4_qmm_w3_gemv_f16_inplace",
    "dfm_m4_qmm_w3_gemv_f32",
    "dfm_m4_qmm_w3_gemv_f32_inplace",
    "dfm_m4_qmm_w6_gemv_bf16",
    "dfm_m4_qmm_w6_gemv_bf16_inplace",
    "dfm_m4_qmm_w6_gemv_f16",
    "dfm_m4_qmm_w6_gemv_f16_inplace",
    "dfm_m4_qmm_w6_gemv_f32",
    "dfm_m4_qmm_w6_gemv_f32_inplace",

    /* 260..271: MLX 3-bit and 6-bit quantized prefill NAX matmul2d */
    "dfm_m4_qmm_w3_nax_bf16",
    "dfm_m4_qmm_w3_nax_bf16_inplace",
    "dfm_m4_qmm_w3_nax_f16",
    "dfm_m4_qmm_w3_nax_f16_inplace",
    "dfm_m4_qmm_w3_nax_f32",
    "dfm_m4_qmm_w3_nax_f32_inplace",
    "dfm_m4_qmm_w6_nax_bf16",
    "dfm_m4_qmm_w6_nax_bf16_inplace",
    "dfm_m4_qmm_w6_nax_f16",
    "dfm_m4_qmm_w6_nax_f16_inplace",
    "dfm_m4_qmm_w6_nax_f32",
    "dfm_m4_qmm_w6_nax_f32_inplace",

    /* 272..289: MLX 3-bit and 6-bit MoE gather, fused GLU, combine/shared, and expert NAX */
    "dfm_m4_gather_qmm_w3_dec_bf16",
    "dfm_m4_gather_qmm_w3_dec_f16",
    "dfm_m4_gather_qmm_w3_glu_bf16",
    "dfm_m4_gather_qmm_w3_glu_f16",
    "dfm_m4_gather_qmm_w3_combine_bf16",
    "dfm_m4_gather_qmm_w3_combine_bf16_inplace",
    "dfm_m4_gather_qmm_w3_combine_f16",
    "dfm_m4_gather_qmm_w3_combine_f16_inplace",
    "dfm_m4_gather_qmm_w3_combine_shared_bf16",
    "dfm_m4_gather_qmm_w3_combine_shared_bf16_inplace",
    "dfm_m4_gather_qmm_w3_combine_shared_f16",
    "dfm_m4_gather_qmm_w3_combine_shared_f16_inplace",
    "dfm_m4_gather_qmm_w3_expert_bf16",
    "dfm_m4_gather_qmm_w3_expert_f16",
    "dfm_m4_gather_qmm_w6_dec_bf16",
    "dfm_m4_gather_qmm_w6_dec_f16",
    "dfm_m4_gather_qmm_w6_expert_bf16",
    "dfm_m4_gather_qmm_w6_expert_f16",

    /* 290..291: Metal 4.1 hardware tensor_blockwise OCP MXFP4 f16 */
    "dfm_m4_qmm_mxfp4_hw_f16",
    "dfm_m4_qmm_mxfp4_hw_f16_inplace",

    /* 292..306: Metal 4.1 matmul2d_v2 FP8, INT8, sub-byte INT4/INT2, and persistent TG */
    "dfm_m4_gemm_fp8_e4m3_nt",
    "dfm_m4_gemm_fp8_e4m3_nt_inplace",
    "dfm_m4_gemm_fp8_e4m3_nn",
    "dfm_m4_gemm_fp8_e4m3_nn_inplace",
    "dfm_m4_gemm_fp8_e5m2_nt",
    "dfm_m4_gemm_fp8_e5m2_nt_inplace",
    "dfm_m4_gemm_fp8_e5m2_nn",
    "dfm_m4_gemm_fp8_e5m2_nn_inplace",
    "dfm_m4_gemm_int8_nt",
    "dfm_m4_gemm_int8_nt_inplace",
    "dfm_m4_gemm_int8_nn",
    "dfm_m4_gemm_int8_nn_inplace",
    "dfm_m4_qmm_int8_w4_nax",
    "dfm_m4_qmm_int8_w2_nax",
    "dfm_m4_gemm_fp8_e4m3_nt_persist",

    /* 307..318: Metal 4.1 matmul2d_v2 wide-tile (64x128) FP8 and INT8 */
    "dfm_m4_gemm_fp8_e4m3_nt_64x128",
    "dfm_m4_gemm_fp8_e4m3_nt_64x128_inplace",
    "dfm_m4_gemm_fp8_e4m3_nn_64x128",
    "dfm_m4_gemm_fp8_e4m3_nn_64x128_inplace",
    "dfm_m4_gemm_fp8_e5m2_nt_64x128",
    "dfm_m4_gemm_fp8_e5m2_nt_64x128_inplace",
    "dfm_m4_gemm_fp8_e5m2_nn_64x128",
    "dfm_m4_gemm_fp8_e5m2_nn_64x128_inplace",
    "dfm_m4_gemm_int8_nt_64x128",
    "dfm_m4_gemm_int8_nt_64x128_inplace",
    "dfm_m4_gemm_int8_nn_64x128",
    "dfm_m4_gemm_int8_nn_64x128_inplace",

    /* 319..329: 16 KiB page-table prefault and Q2_g64_mse lm_head shortlist rerank */
    "dfm_m4_prefault_pages",
    "dfm_m4_q6g64_to_q2g64_mse_bf16",
    "dfm_m4_q6g64_to_q2g64_mse_f16",
    "dfm_m4_q4g64_to_q2g64_mse_bf16",
    "dfm_m4_q4g64_to_q2g64_mse_f16",
    "dfm_m4_q2_g64_pass1_top2_bf16",
    "dfm_m4_q2_g64_pass1_top2_f16",
    "dfm_m4_q2_pass2_rerank_w6g64_bf16",
    "dfm_m4_q2_pass2_rerank_w6g64_f16",
    "dfm_m4_q2_pass2_rerank_w4g64_bf16",
    "dfm_m4_q2_pass2_rerank_w4g64_f16",

    /* 330..339: Split-K narrow-N dense/mixed GEMM partials and F32 reduction */
    "dfm_m4_gemm_nt_bf16_part",
    "dfm_m4_gemm_nn_bf16_part",
    "dfm_m4_gemm_nt_f16_part",
    "dfm_m4_gemm_nn_f16_part",
    "dfm_m4_splitk_reduce_f32",
    "dfm_m4_splitk_reduce_f32_inplace",
    "dfm_m4_gemm_f32a_nt_bf16_part",
    "dfm_m4_gemm_f32a_nn_bf16_part",
    "dfm_m4_gemm_f32a_nt_f16_part",
    "dfm_m4_gemm_f32a_nn_f16_part",

    /* 340..343: Two-pass factorized chunked Gated DeltaNet prefill */
    "dfm_m4_gdn_precompute_bf16",
    "dfm_m4_gdn_precompute_f16",
    "dfm_m4_gdn_scan_bf16",
    "dfm_m4_gdn_scan_f16",

    /* 344..347: Fused prefill W4/W8 g64 NAX projection + sigmoid-gated group mix */
    "dfm_m4_qmm_w4g64_nax_gmix_bf16",
    "dfm_m4_qmm_w4g64_nax_gmix_f16",
    "dfm_m4_qmm_w8g64_nax_gmix_bf16",
    "dfm_m4_qmm_w8g64_nax_gmix_f16",

    /* 348..353: Block-32 normalized Walsh-Hadamard transform (H_32 / sqrt(32)) */
    "dfm_m4_hadamard32_bf16",
    "dfm_m4_hadamard32_bf16_inplace",
    "dfm_m4_hadamard32_f16",
    "dfm_m4_hadamard32_f16_inplace",
    "dfm_m4_hadamard32_f32",
    "dfm_m4_hadamard32_f32_inplace"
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
    uint32_t M, N, K, out_dtype, epilogue, batch_count;
    uint32_t a_batch_stride, b_batch_stride, out_batch_stride;
    uint32_t persist_tgs, pad0, pad1;
} M4GemmV2Params;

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
    uint32_t b, t, c, ksz, dil, flags, x_tok_stride, x_off, out_tok_stride, state_rows, max_accept, pad1;
} M4Conv1dDwParams;

typedef struct {
    uint32_t rows, cols, group_size, gamma_groups, flags, gate_act, eps_bits, denom_bits, gamma_shift_bits, gate_row_stride, gate_off, pad2;
} M4RmsNormExParams;

typedef struct {
    uint32_t b, t, hk, hv, dk, dv, flags, qk_rms_eps_bits, q_scale_bits, k_scale_bits;
    uint32_t q_tok_stride, q_off, k_tok_stride, k_off, v_tok_stride, v_off, g_tok_stride, g_off, beta_tok_stride, beta_off;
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
    uint32_t M, K_top, E, N, K, K_sh, flags, w_dtype, lanes_per_row, res_gate_flags;
    uint32_t hc_G, hc_s_stride, hc_s_off, hc_act_mode, hc_sdiv_bits, hc_smul_bits;
} M4GatherQmmCombineSharedParams;

typedef struct {
    uint32_t pairs, E, bm, max_tiles, idx_is_s32, pad0, pad1, pad2;
} M4MoeRoutePlanParams;

typedef struct {
    uint32_t pairs, E, N, K, m_lhs, t_dim, x_mode, has_bias, lhs_idx_is_s32, bm, max_tiles, pad0;
} M4GatherQmmExpertParams;

typedef struct {
    uint32_t M, K_top, E, N, K, w_rows, gate_off, up_off, has_bias, is_paired, flags, bm, max_tiles, pad0;
} M4GatherQmmExpertGluParams;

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

typedef struct {
    uint32_t b, hk, hv, dk, dv, gd_flags, qk_rms_eps_bits, q_scale_bits, k_scale_bits;
    uint32_t gamma_groups, norm_flags, gate_act, norm_eps_bits, norm_denom_bits, gamma_shift_bits;
    uint32_t q_tok_stride, q_off, k_tok_stride, k_off, v_tok_stride, v_off, g_tok_stride, g_off, beta_tok_stride, beta_off;
    uint32_t gate_tok_stride, gate_off, pad0;
} M4GatedDeltaNormParams;

typedef struct {
    uint32_t N_main, N_aux, K, w_rows, gate_off, up_off, flags, pad0;
} M4QmmSwigluAuxParams;

typedef struct {
    uint32_t B, H_kv, capacity, D, max_tree, pos_static, accept_static, flags;
} M4KvCompactPathParams;

typedef struct {
    uint32_t b, m, hk, hv, dk, dv, flags, qk_rms_eps_bits, q_scale_bits, k_scale_bits;
    uint32_t q_tok_stride, q_off, k_tok_stride, k_off, v_tok_stride, v_off, g_tok_stride, g_off, beta_tok_stride, beta_off;
} M4GatedDeltaVerifyTreeParams;

typedef struct {
    uint32_t b, m, hk, hv, dk, dv, max_accept, pad0;
} M4GatedDeltaCommitPathParams;

typedef struct {
    uint32_t rows, cols, k, splits, in_dtype, norm_mode, val_dtype, idx_dtype, cand_cap, pad0, pad1, pad2;
} M4TopKRadixParams;

typedef struct {
    uint64_t num_pages;
    uint32_t pad0, pad1;
} M4PrefaultPagesParams;

typedef struct {
    uint32_t N, K, rows_per_sg, top_k, num_cands, flags, pad0, pad1;
} M4Q2ShortlistParams;

typedef struct {
    uint32_t M, D, K, G, has_bias, flags, out_div_bits, pad0;
} M4QmmNaxGmixParams;

typedef struct {
    uint32_t num_blocks, pad0, pad1, pad2;
} M4Hadamard32Params;

_Static_assert(sizeof(M4QmmParams) == 32, "M4QmmParams size mismatch");
_Static_assert(sizeof(M4GemmParams) == 32, "M4GemmParams size mismatch");
_Static_assert(sizeof(M4GemmV2Params) == 48, "M4GemmV2Params size mismatch");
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
_Static_assert(sizeof(M4GatedDeltaParams) == 80, "M4GatedDeltaParams size mismatch");
_Static_assert(sizeof(M4QuantGatherW4Params) == 96, "M4QuantGatherW4Params size mismatch");
_Static_assert(sizeof(M4TopKParams) == 32, "M4TopKParams size mismatch");
_Static_assert(sizeof(M4GemmMixedParams) == 32, "M4GemmMixedParams size mismatch");
_Static_assert(sizeof(M4WeightedCombineParams) == 32, "M4WeightedCombineParams size mismatch");
_Static_assert(sizeof(M4GatherQmmDecParams) == 48, "M4GatherQmmDecParams size mismatch");
_Static_assert(sizeof(M4GatherQmmGluParams) == 56, "M4GatherQmmGluParams size mismatch");
_Static_assert(sizeof(M4GatherQmmCombineParams) == 48, "M4GatherQmmCombineParams size mismatch");
_Static_assert(sizeof(M4GatherQmmCombineSharedParams) == 64, "M4GatherQmmCombineSharedParams size mismatch");
_Static_assert(sizeof(M4MoeRoutePlanParams) == 32, "M4MoeRoutePlanParams size mismatch");
_Static_assert(sizeof(M4GatherQmmExpertParams) == 48, "M4GatherQmmExpertParams size mismatch");
_Static_assert(sizeof(M4GatherQmmExpertGluParams) == 56, "M4GatherQmmExpertGluParams size mismatch");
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
_Static_assert(sizeof(M4GatedDeltaNormParams) == 112, "M4GatedDeltaNormParams size mismatch");
_Static_assert(sizeof(M4QmmSwigluAuxParams) == 32, "M4QmmSwigluAuxParams size mismatch");
_Static_assert(sizeof(M4KvCompactPathParams) == 32, "M4KvCompactPathParams size mismatch");
_Static_assert(sizeof(M4GatedDeltaVerifyTreeParams) == 80, "M4GatedDeltaVerifyTreeParams size mismatch");
_Static_assert(sizeof(M4GatedDeltaCommitPathParams) == 32, "M4GatedDeltaCommitPathParams size mismatch");
_Static_assert(sizeof(M4TopKRadixParams) == 48, "M4TopKRadixParams size mismatch");
_Static_assert(sizeof(M4PrefaultPagesParams) == 16, "M4PrefaultPagesParams size mismatch");
_Static_assert(sizeof(M4Q2ShortlistParams) == 32, "M4Q2ShortlistParams size mismatch");
_Static_assert(sizeof(M4QmmNaxGmixParams) == 32, "M4QmmNaxGmixParams size mismatch");
_Static_assert(sizeof(M4Hadamard32Params) == 16, "M4Hadamard32Params size mismatch");
