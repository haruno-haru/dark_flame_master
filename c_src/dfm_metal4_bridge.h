/*
 * Pure C11 ABI for the native Apple Metal 4 compute bridge.
 *
 * This header intentionally includes only standard C11 headers so it compiles
 * cleanly on all platforms and in strict pure-C11 translation units.
 */
#ifndef DFM_METAL4_BRIDGE_H
#define DFM_METAL4_BRIDGE_H

#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdatomic.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define DFM_M4_BRIDGE_ABI            30u
#define DFM_M4_BASE_KERNEL_COUNT     325u
#define DFM_M4_M41_KERNEL_BASE       290u
#define DFM_M4_M41_KERNEL_END        319u
#define DFM_M4_M41_KERNEL_COUNT      (DFM_M4_M41_KERNEL_END - DFM_M4_M41_KERNEL_BASE)
#define DFM_M4_PLAN_MAGIC            0x344D4644u /* "DFM4" */
#define DFM_M4_PLAN_ABI              2u
#define DFM_M4_PLAN_FLAG_FLUSH       1u
#define DFM_M4_PLAN_FLAG_CONCURRENT  2u
#define DFM_M4_MAX_ARGS              14u
#define DFM_M4_MAX_PARAMS            128u
#define DFM_M4_MAX_CMDS              4096u
#define DFM_M4_NULL_BUF_BYTES        16384u

/* Runtime-compiled kernel ID base and descriptor contract constants. */
#define DFM_M4_JIT_BASE              0x8000u
#define DFM_M4_MAX_JIT_KERNELS       4096u
#define DFM_M4_JIT_DESC_ABI          1u
#define DFM_M4_JIT_MAX_DYN           4u
#define DFM_M4_JIT_F_GRID_STRIDE     1u
#define DFM_M4_JIT_F_IDX32           2u

/*
 * Non-dereferenceable sentinel stored in backing/slab m4_buf slots when no-copy
 * wrapping fails, preventing repeated wrap retries on the same allocation.
 * dfm_m4_unwrap_buf() ignores both NULL and DFM_M4_NOWRAP; callers must never
 * place DFM_M4_NOWRAP into DfmM4BufBinding.mtl_buf.
 */
#define DFM_M4_NOWRAP                ((void *)(uintptr_t)1)

/* Bridge status codes. UNSUPPORTED and BOUNDS occur strictly before encoding. */
#define DFM_M4_OK                    0
#define DFM_M4_E_UNSUPPORTED         1
#define DFM_M4_E_BOUNDS              2
#define DFM_M4_E_ENCODE              4
#define DFM_M4_E_GPU                 5
#define DFM_M4_E_READONLY_MUTATED    6

/* Buffer binding spaces inside DfmM4Arg.space. */
#define DFM_M4_SPACE_NULL            0u
#define DFM_M4_SPACE_IN              1u
#define DFM_M4_SPACE_OUT             2u
#define DFM_M4_SPACE_SCRATCH         3u

/* Access flags inside DfmM4Arg.flags. */
#define DFM_M4_ARG_READ              1u
#define DFM_M4_ARG_WRITE             2u

/* Command flags inside DfmM4Cmd.cmd_flags. */
#define DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF      1u
#define DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL  2u

/* Kernel IDs matching the embedded Metal 4.0 shader library. */
typedef enum {
    /* W4 / W8 quantized decode GEMV (M <= 8) */
    DFM_M4_K_QMM_W4_GEMV_BF16 = 0,
    DFM_M4_K_QMM_W4_GEMV_BF16_INPLACE = 1,
    DFM_M4_K_QMM_W4_GEMV_F16 = 2,
    DFM_M4_K_QMM_W4_GEMV_F16_INPLACE = 3,
    DFM_M4_K_QMM_W4_GEMV_F32 = 4,
    DFM_M4_K_QMM_W4_GEMV_F32_INPLACE = 5,
    DFM_M4_K_QMM_W8_GEMV_BF16 = 6,
    DFM_M4_K_QMM_W8_GEMV_BF16_INPLACE = 7,
    DFM_M4_K_QMM_W8_GEMV_F16 = 8,
    DFM_M4_K_QMM_W8_GEMV_F16_INPLACE = 9,
    DFM_M4_K_QMM_W8_GEMV_F32 = 10,
    DFM_M4_K_QMM_W8_GEMV_F32_INPLACE = 11,

    /* W4 / W8 quantized prefill NAX matmul2d */
    DFM_M4_K_QMM_W4_NAX_64X64_BF16 = 12,
    DFM_M4_K_QMM_W4_NAX_64X64_BF16_INPLACE = 13,
    DFM_M4_K_QMM_W4_NAX_128X64_BF16 = 14,
    DFM_M4_K_QMM_W4_NAX_128X64_BF16_INPLACE = 15,
    DFM_M4_K_QMM_W4_NAX_32X64_BF16 = 16,
    DFM_M4_K_QMM_W4_NAX_32X64_BF16_INPLACE = 17,
    DFM_M4_K_QMM_W4_NAX_64X64_F16 = 18,
    DFM_M4_K_QMM_W4_NAX_64X64_F16_INPLACE = 19,
    DFM_M4_K_QMM_W4_NAX_128X64_F16 = 20,
    DFM_M4_K_QMM_W4_NAX_128X64_F16_INPLACE = 21,
    DFM_M4_K_QMM_W4_NAX_32X64_F16 = 22,
    DFM_M4_K_QMM_W4_NAX_32X64_F16_INPLACE = 23,
    DFM_M4_K_QMM_W8_NAX_64X64_BF16 = 24,
    DFM_M4_K_QMM_W8_NAX_64X64_BF16_INPLACE = 25,
    DFM_M4_K_QMM_W8_NAX_64X64_F16 = 26,
    DFM_M4_K_QMM_W8_NAX_64X64_F16_INPLACE = 27,
    DFM_M4_K_QMM_W4_NAX_32X64_F32 = 28,
    DFM_M4_K_QMM_W4_NAX_32X64_F32_INPLACE = 29,
    DFM_M4_K_QMM_W8_NAX_32X64_F32 = 30,
    DFM_M4_K_QMM_W8_NAX_32X64_F32_INPLACE = 31,

    /* Dense NAX matmul2d (NT & NN) */
    DFM_M4_K_GEMM_NT_BF16 = 32,
    DFM_M4_K_GEMM_NT_BF16_INPLACE = 33,
    DFM_M4_K_GEMM_NN_BF16 = 34,
    DFM_M4_K_GEMM_NN_BF16_INPLACE = 35,
    DFM_M4_K_GEMM_NT_F16 = 36,
    DFM_M4_K_GEMM_NT_F16_INPLACE = 37,
    DFM_M4_K_GEMM_NN_F16 = 38,
    DFM_M4_K_GEMM_NN_F16_INPLACE = 39,
    DFM_M4_K_GEMM_NT_F32 = 40,
    DFM_M4_K_GEMM_NT_F32_INPLACE = 41,
    DFM_M4_K_GEMM_NN_F32 = 42,
    DFM_M4_K_GEMM_NN_F32_INPLACE = 43,

    /* Transformer norm, RoPE/QKV-post, attention */
    DFM_M4_K_RMS_NORM_BF16 = 44,
    DFM_M4_K_RMS_NORM_F16 = 45,
    DFM_M4_K_RMS_NORM_F32 = 46,
    DFM_M4_K_QKV_POST_BF16 = 47,
    DFM_M4_K_QKV_POST_F16 = 48,
    DFM_M4_K_QKV_POST_F32 = 49,
    DFM_M4_K_FLASH_DECODE_SPLIT_BF16 = 50,
    DFM_M4_K_FLASH_DECODE_SPLIT_F16 = 51,
    DFM_M4_K_FLASH_DECODE_SPLIT_F32 = 52,
    DFM_M4_K_FLASH_DECODE_COMBINE_BF16 = 53,
    DFM_M4_K_FLASH_DECODE_COMBINE_F16 = 54,
    DFM_M4_K_FLASH_DECODE_COMBINE_F32 = 55,
    DFM_M4_K_FLASH_PREFILL_D64_BF16 = 56,
    DFM_M4_K_FLASH_PREFILL_D128_BF16 = 57,
    DFM_M4_K_FLASH_PREFILL_D64_F16 = 58,
    DFM_M4_K_FLASH_PREFILL_D128_F16 = 59,
    DFM_M4_K_FLASH_PREFILL_D64_F32 = 60,
    DFM_M4_K_FLASH_PREFILL_D128_F32 = 61,

    /* Activation, dequantize, indexing, elementwise, argmax */
    DFM_M4_K_SPLIT_SWIGLU_BF16 = 62,
    DFM_M4_K_SPLIT_SWIGLU_F16 = 63,
    DFM_M4_K_SPLIT_SWIGLU_F32 = 64,
    DFM_M4_K_QUANT_DEQUANT_BF16 = 65,
    DFM_M4_K_QUANT_DEQUANT_F16 = 66,
    DFM_M4_K_QUANT_DEQUANT_F32 = 67,
    DFM_M4_K_GATHER_1D = 68,
    DFM_M4_K_COPY_BYTES = 69,
    DFM_M4_K_SLICE_ND = 70,
    DFM_M4_K_PUT_SLICE_ND = 71,
    DFM_M4_K_IOTA_S64 = 72,
    DFM_M4_K_IOTA_LE_MASK_U8 = 73,
    DFM_M4_K_ELEM_BINARY_BF16 = 74,
    DFM_M4_K_ELEM_BINARY_F16 = 75,
    DFM_M4_K_ELEM_BINARY_F32 = 76,
    DFM_M4_K_ELEM_UNARY_BF16 = 77,
    DFM_M4_K_ELEM_UNARY_F16 = 78,
    DFM_M4_K_ELEM_UNARY_F32 = 79,
    DFM_M4_K_CAST = 80,
    DFM_M4_K_ARG_REDUCE = 81,

    /* MSL Section 5.2 strict in-place variants for donated input == output */
    DFM_M4_K_RMS_NORM_BF16_INPLACE = 82,
    DFM_M4_K_RMS_NORM_F16_INPLACE = 83,
    DFM_M4_K_RMS_NORM_F32_INPLACE = 84,
    DFM_M4_K_ELEM_BINARY_BF16_INPLACE = 85,
    DFM_M4_K_ELEM_BINARY_F16_INPLACE = 86,
    DFM_M4_K_ELEM_BINARY_F32_INPLACE = 87,
    DFM_M4_K_ELEM_UNARY_BF16_INPLACE = 88,
    DFM_M4_K_ELEM_UNARY_F16_INPLACE = 89,
    DFM_M4_K_ELEM_UNARY_F32_INPLACE = 90,

    /* Software-pipelined staged W4 NAX 64x64 (group_size=64) and two-pass parallel arg_reduce */
    DFM_M4_K_QMM_W4_NAX_STAGED64_BF16 = 91,
    DFM_M4_K_QMM_W4_NAX_STAGED64_BF16_INPLACE = 92,
    DFM_M4_K_QMM_W4_NAX_STAGED64_F16 = 93,
    DFM_M4_K_QMM_W4_NAX_STAGED64_F16_INPLACE = 94,
    DFM_M4_K_ARG_REDUCE_PART = 95,
    DFM_M4_K_ARG_REDUCE_FINAL = 96,

    /* Dedicated minimal-register M=1 group_size=64 W4 decode GEMV (2 simdgroups/TG) */
    DFM_M4_K_QMM_W4_GEMV_G64_BF16 = 97,
    DFM_M4_K_QMM_W4_GEMV_G64_BF16_INPLACE = 98,
    DFM_M4_K_QMM_W4_GEMV_G64_F16 = 99,
    DFM_M4_K_QMM_W4_GEMV_G64_F16_INPLACE = 100,

    /* Cooperative 4-simdgroup 2-row exact M=1 group_size=64 W4 decode GEMV */
    DFM_M4_K_QMM_W4_GEMV_G64X2_BF16 = 101,
    DFM_M4_K_QMM_W4_GEMV_G64X2_BF16_INPLACE = 102,
    DFM_M4_K_QMM_W4_GEMV_G64X2_F16 = 103,
    DFM_M4_K_QMM_W4_GEMV_G64X2_F16_INPLACE = 104,

    /* Fused RMSNorm prologue and/or Split-SwiGLU epilogue M=1 group_size=64 W4 decode GEMV */
    DFM_M4_K_QMM_W4_GEMV_G64_RMS_BF16 = 105,
    DFM_M4_K_QMM_W4_GEMV_G64_RMS_F16 = 106,
    DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_BF16 = 107,
    DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_F16 = 108,
    DFM_M4_K_QMM_W4_GEMV_G64_RMS_SWIGLU_BF16 = 109,
    DFM_M4_K_QMM_W4_GEMV_G64_RMS_SWIGLU_F16 = 110,

    /* Causal depthwise 1D convolution and extended grouped/gated/pre-add RMSNorm */
    DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_BF16 = 111,
    DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_F16 = 112,
    DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_F32 = 113,
    DFM_M4_K_RMS_NORM_EX_BF16 = 114,
    DFM_M4_K_RMS_NORM_EX_BF16_INPLACE = 115,
    DFM_M4_K_RMS_NORM_EX_F16 = 116,
    DFM_M4_K_RMS_NORM_EX_F16_INPLACE = 117,
    DFM_M4_K_RMS_NORM_EX_F32 = 118,
    DFM_M4_K_RMS_NORM_EX_F32_INPLACE = 119,

    /* Gated delta rule linear recurrence with f32 register-resident state */
    DFM_M4_K_GATED_DELTA_STEP_BF16 = 120,
    DFM_M4_K_GATED_DELTA_STEP_F16 = 121,
    DFM_M4_K_GATED_DELTA_STEP_F32 = 122,
    DFM_M4_K_GATED_DELTA_PACKED_BF16 = 123,
    DFM_M4_K_GATED_DELTA_PACKED_F16 = 124,
    DFM_M4_K_GATED_DELTA_PACKED_F32 = 125,

    /* Short-K subgroup-local W4 g64 GEMV */
    DFM_M4_K_QMM_W4_GEMV_SHORTK8_BF16 = 126,
    DFM_M4_K_QMM_W4_GEMV_SHORTK8_BF16_INPLACE = 127,
    DFM_M4_K_QMM_W4_GEMV_SHORTK8_F16 = 128,
    DFM_M4_K_QMM_W4_GEMV_SHORTK8_F16_INPLACE = 129,
    DFM_M4_K_QMM_W4_GEMV_SHORTK16_BF16 = 130,
    DFM_M4_K_QMM_W4_GEMV_SHORTK16_BF16_INPLACE = 131,
    DFM_M4_K_QMM_W4_GEMV_SHORTK16_F16 = 132,
    DFM_M4_K_QMM_W4_GEMV_SHORTK16_F16_INPLACE = 133,

    /* Quantized 4-bit embedding row gather (single table and paired contiguous arenas) */
    DFM_M4_K_QUANT_GATHER_W4_BF16 = 134,
    DFM_M4_K_QUANT_GATHER_W4_F16 = 135,

    /* Row-wise Top-K with optional softmax/sum normalization */
    DFM_M4_K_TOP_K_NORM_F32 = 136,
    DFM_M4_K_TOP_K_NORM_BF16 = 137,
    DFM_M4_K_TOP_K_NORM_F16 = 138,

    /* Dense mixed-precision BF16/F16-weight GEMV/GEMM with F32 accumulation */
    DFM_M4_K_BF16_GEMV_F32 = 139,
    DFM_M4_K_BF16_GEMM_F32 = 140,

    /* Fused zero-temp weighted combine with optional residual add */
    DFM_M4_K_WEIGHTED_COMBINE_BF16 = 141,
    DFM_M4_K_WEIGHTED_COMBINE_BF16_INPLACE = 142,
    DFM_M4_K_WEIGHTED_COMBINE_F16 = 143,
    DFM_M4_K_WEIGHTED_COMBINE_F16_INPLACE = 144,
    DFM_M4_K_WEIGHTED_COMBINE_F32 = 145,
    DFM_M4_K_WEIGHTED_COMBINE_F32_INPLACE = 146,

    /* Native W4 g64 MoE decode kernels (single gather, fused GLU, fused down+combine) */
    DFM_M4_K_GATHER_QMM_W4G64_DEC_BF16 = 147,
    DFM_M4_K_GATHER_QMM_W4G64_DEC_F16 = 148,
    DFM_M4_K_GATHER_QMM_W4G64_GLU_BF16 = 149,
    DFM_M4_K_GATHER_QMM_W4G64_GLU_F16 = 150,
    DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16 = 151,
    DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16_INPLACE = 152,
    DFM_M4_K_GATHER_QMM_W4G64_COMBINE_F16 = 153,
    DFM_M4_K_GATHER_QMM_W4G64_COMBINE_F16_INPLACE = 154,

    /* GPU-sorted adaptive W4 g64 MoE prefill (shared route planner + expert-stationary compute) */
    DFM_M4_K_MOE_ROUTE_PLAN = 155,
    DFM_M4_K_GATHER_QMM_W4G64_EXPERT_BF16 = 156,
    DFM_M4_K_GATHER_QMM_W4G64_EXPERT_F16 = 157,

    /* Partial-RoPE strided QKV post, GQA FlashDecode (D <= 256, G <= 16), and D=256 FlashPrefill */
    DFM_M4_K_QKV_POST_EX_BF16 = 158,
    DFM_M4_K_QKV_POST_EX_F16 = 159,
    DFM_M4_K_QKV_POST_EX_F32 = 160,
    DFM_M4_K_FLASH_DECODE_GQA_BF16 = 161,
    DFM_M4_K_FLASH_DECODE_GQA_F16 = 162,
    DFM_M4_K_FLASH_DECODE_GQA_F32 = 163,
    DFM_M4_K_FLASH_DECODE_GQA_COMBINE_BF16 = 164,
    DFM_M4_K_FLASH_DECODE_GQA_COMBINE_F16 = 165,
    DFM_M4_K_FLASH_DECODE_GQA_COMBINE_F32 = 166,
    DFM_M4_K_FLASH_PREFILL_D256_BF16 = 167,
    DFM_M4_K_FLASH_PREFILL_D256_F16 = 168,

    /* Compressed-key cache append and block-sparse ReLU scoring + large top-k selection */
    DFM_M4_K_KEY_COMPRESS_APPEND_BF16 = 169,
    DFM_M4_K_KEY_COMPRESS_APPEND_F16 = 170,
    DFM_M4_K_KEY_COMPRESS_APPEND_F32 = 171,
    DFM_M4_K_BLOCK_SCORE_RELU_BF16 = 172,
    DFM_M4_K_BLOCK_SCORE_RELU_F16 = 173,
    DFM_M4_K_BLOCK_SCORE_RELU_F32 = 174,
    DFM_M4_K_TOPK_SELECT_LARGE_F32 = 175,

    /* Fused short-K W4 group-mix GEMV, gated group mean, broadcast gated add, and split-K W4 NAX */
    DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_BF16 = 176,
    DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_F16 = 177,
    DFM_M4_K_GATED_GROUP_MEAN_BF16 = 178,
    DFM_M4_K_GATED_GROUP_MEAN_F16 = 179,
    DFM_M4_K_GATED_GROUP_MEAN_F32 = 180,
    DFM_M4_K_BCAST_GATED_ADD_BF16 = 181,
    DFM_M4_K_BCAST_GATED_ADD_BF16_INPLACE = 182,
    DFM_M4_K_BCAST_GATED_ADD_F16 = 183,
    DFM_M4_K_BCAST_GATED_ADD_F16_INPLACE = 184,
    DFM_M4_K_BCAST_GATED_ADD_F32 = 185,
    DFM_M4_K_BCAST_GATED_ADD_F32_INPLACE = 186,
    DFM_M4_K_QMM_W4_NAX_STAGED64_PART_BF16 = 187,
    DFM_M4_K_QMM_W4_NAX_STAGED64_PART_F16 = 188,
    DFM_M4_K_SPLITK_REDUCE_BF16 = 189,
    DFM_M4_K_SPLITK_REDUCE_BF16_INPLACE = 190,
    DFM_M4_K_SPLITK_REDUCE_F16 = 191,
    DFM_M4_K_SPLITK_REDUCE_F16_INPLACE = 192,

    /* Fused broadcast gated residual add + grouped RMSNorm (single pass over h) */
    DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16 = 193,
    DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16_INPLACE = 194,
    DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16 = 195,
    DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16_INPLACE = 196,
    DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F32 = 197,
    DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F32_INPLACE = 198,

    /* Fused T=1 gated delta linear recurrence + grouped/gated RMSNorm */
    DFM_M4_K_GATED_DELTA_STEP_NORM_BF16 = 199,
    DFM_M4_K_GATED_DELTA_STEP_NORM_F16 = 200,
    DFM_M4_K_GATED_DELTA_STEP_NORM_F32 = 201,

    /* Narrow-N multi-SG W4 g64 GEMV and fused SwiGLU + auxiliary sibling GEMV */
    DFM_M4_K_QMM_W4_GEMV_G64_NARROW_BF16 = 202,
    DFM_M4_K_QMM_W4_GEMV_G64_NARROW_F16 = 203,
    DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_AUX_BF16 = 204,
    DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_AUX_F16 = 205,

    /* In-place alias-safe KV cache path compaction */
    DFM_M4_K_KV_COMPACT_PATH_BF16 = 206,
    DFM_M4_K_KV_COMPACT_PATH_F16 = 207,
    DFM_M4_K_KV_COMPACT_PATH_F32 = 208,

    /* Read-only tree-verify and rank-a path-commit gated delta recurrence */
    DFM_M4_K_GATED_DELTA_VERIFY_TREE_BF16 = 209,
    DFM_M4_K_GATED_DELTA_VERIFY_TREE_F16 = 210,
    DFM_M4_K_GATED_DELTA_VERIFY_TREE_F32 = 211,
    DFM_M4_K_GATED_DELTA_COMMIT_PATH_BF16 = 212,
    DFM_M4_K_GATED_DELTA_COMMIT_PATH_F16 = 213,
    DFM_M4_K_GATED_DELTA_COMMIT_PATH_F32 = 214,

    /* Fused GPU-sorted expert-stationary W4 g64 Gate+Up+SwiGLU */
    DFM_M4_K_GATHER_QMM_W4G64_EXPERT_GLU_BF16 = 215,
    DFM_M4_K_GATHER_QMM_W4G64_EXPERT_GLU_F16 = 216,

    /* Multi-TG 11-bit radix/histogram row-wise Top-K (k <= 64, large cols) */
    DFM_M4_K_TOP_K_RADIX_ZERO = 217,
    DFM_M4_K_TOP_K_RADIX_HIST = 218,
    DFM_M4_K_TOP_K_RADIX_COMPACT = 219,
    DFM_M4_K_TOP_K_RADIX_SORT = 220,

    /* Safe split-scale OCP MXFP4 (fp4_e2m1 + UE8M0 g32) GEMV, NAX, and dequantize */
    DFM_M4_K_QMM_MXFP4_GEMV_BF16 = 221,
    DFM_M4_K_QMM_MXFP4_GEMV_BF16_INPLACE = 222,
    DFM_M4_K_QMM_MXFP4_GEMV_F16 = 223,
    DFM_M4_K_QMM_MXFP4_GEMV_F16_INPLACE = 224,
    DFM_M4_K_QMM_MXFP4_GEMV_F32 = 225,
    DFM_M4_K_QMM_MXFP4_GEMV_F32_INPLACE = 226,
    DFM_M4_K_QMM_MXFP4_NAX_BF16 = 227,
    DFM_M4_K_QMM_MXFP4_NAX_BF16_INPLACE = 228,
    DFM_M4_K_QMM_MXFP4_NAX_F16 = 229,
    DFM_M4_K_QMM_MXFP4_NAX_F16_INPLACE = 230,
    DFM_M4_K_QMM_MXFP4_NAX_F32 = 231,
    DFM_M4_K_QMM_MXFP4_NAX_F32_INPLACE = 232,
    DFM_M4_K_QUANT_DEQUANT_MXFP4_BF16 = 233,
    DFM_M4_K_QUANT_DEQUANT_MXFP4_F16 = 234,
    DFM_M4_K_QUANT_DEQUANT_MXFP4_F32 = 235,

    /* Wide-tile (64x128) dense BF16/F16 NAX matmul2d */
    DFM_M4_K_GEMM_NT_BF16_64X128 = 236,
    DFM_M4_K_GEMM_NT_BF16_64X128_INPLACE = 237,
    DFM_M4_K_GEMM_NN_BF16_64X128 = 238,
    DFM_M4_K_GEMM_NN_BF16_64X128_INPLACE = 239,
    DFM_M4_K_GEMM_NT_F16_64X128 = 240,
    DFM_M4_K_GEMM_NT_F16_64X128_INPLACE = 241,
    DFM_M4_K_GEMM_NN_F16_64X128 = 242,
    DFM_M4_K_GEMM_NN_F16_64X128_INPLACE = 243,

    /* Fused MoE routed down+combine + shared down_proj (+ optional HC residual inject) */
    DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_BF16 = 244,
    DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_BF16_INPLACE = 245,
    DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_F16 = 246,
    DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_F16_INPLACE = 247,

    /* MLX 3-bit and 6-bit quantized decode GEMV (M <= 8, g32/g64/g128) */
    DFM_M4_K_QMM_W3_GEMV_BF16 = 248,
    DFM_M4_K_QMM_W3_GEMV_BF16_INPLACE = 249,
    DFM_M4_K_QMM_W3_GEMV_F16 = 250,
    DFM_M4_K_QMM_W3_GEMV_F16_INPLACE = 251,
    DFM_M4_K_QMM_W3_GEMV_F32 = 252,
    DFM_M4_K_QMM_W3_GEMV_F32_INPLACE = 253,
    DFM_M4_K_QMM_W6_GEMV_BF16 = 254,
    DFM_M4_K_QMM_W6_GEMV_BF16_INPLACE = 255,
    DFM_M4_K_QMM_W6_GEMV_F16 = 256,
    DFM_M4_K_QMM_W6_GEMV_F16_INPLACE = 257,
    DFM_M4_K_QMM_W6_GEMV_F32 = 258,
    DFM_M4_K_QMM_W6_GEMV_F32_INPLACE = 259,

    /* MLX 3-bit and 6-bit quantized prefill NAX matmul2d (g32/g64/g128) */
    DFM_M4_K_QMM_W3_NAX_BF16 = 260,
    DFM_M4_K_QMM_W3_NAX_BF16_INPLACE = 261,
    DFM_M4_K_QMM_W3_NAX_F16 = 262,
    DFM_M4_K_QMM_W3_NAX_F16_INPLACE = 263,
    DFM_M4_K_QMM_W3_NAX_F32 = 264,
    DFM_M4_K_QMM_W3_NAX_F32_INPLACE = 265,
    DFM_M4_K_QMM_W6_NAX_BF16 = 266,
    DFM_M4_K_QMM_W6_NAX_BF16_INPLACE = 267,
    DFM_M4_K_QMM_W6_NAX_F16 = 268,
    DFM_M4_K_QMM_W6_NAX_F16_INPLACE = 269,
    DFM_M4_K_QMM_W6_NAX_F32 = 270,
    DFM_M4_K_QMM_W6_NAX_F32_INPLACE = 271,

    /* MLX 3-bit and 6-bit MoE gather, fused GLU, fused combine/shared, and expert NAX */
    DFM_M4_K_GATHER_QMM_W3_DEC_BF16 = 272,
    DFM_M4_K_GATHER_QMM_W3_DEC_F16 = 273,
    DFM_M4_K_GATHER_QMM_W3_GLU_BF16 = 274,
    DFM_M4_K_GATHER_QMM_W3_GLU_F16 = 275,
    DFM_M4_K_GATHER_QMM_W3_COMBINE_BF16 = 276,
    DFM_M4_K_GATHER_QMM_W3_COMBINE_BF16_INPLACE = 277,
    DFM_M4_K_GATHER_QMM_W3_COMBINE_F16 = 278,
    DFM_M4_K_GATHER_QMM_W3_COMBINE_F16_INPLACE = 279,
    DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_BF16 = 280,
    DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_BF16_INPLACE = 281,
    DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_F16 = 282,
    DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_F16_INPLACE = 283,
    DFM_M4_K_GATHER_QMM_W3_EXPERT_BF16 = 284,
    DFM_M4_K_GATHER_QMM_W3_EXPERT_F16 = 285,
    DFM_M4_K_GATHER_QMM_W6_DEC_BF16 = 286,
    DFM_M4_K_GATHER_QMM_W6_DEC_F16 = 287,
    DFM_M4_K_GATHER_QMM_W6_EXPERT_BF16 = 288,
    DFM_M4_K_GATHER_QMM_W6_EXPERT_F16 = 289,

    /* Metal 4.1 hardware tensor_blockwise OCP MXFP4 (half x fp4_e2m1 + UE8M0 g32) */
    DFM_M4_K_QMM_MXFP4_HW_F16 = 290,
    DFM_M4_K_QMM_MXFP4_HW_F16_INPLACE = 291,

    /* Metal 4.1 matmul2d_v2 native FP8, INT8, sub-byte INT4/INT2, and persistent TG */
    DFM_M4_K_GEMM_FP8_E4M3_NT = 292,
    DFM_M4_K_GEMM_FP8_E4M3_NT_INPLACE = 293,
    DFM_M4_K_GEMM_FP8_E4M3_NN = 294,
    DFM_M4_K_GEMM_FP8_E4M3_NN_INPLACE = 295,
    DFM_M4_K_GEMM_FP8_E5M2_NT = 296,
    DFM_M4_K_GEMM_FP8_E5M2_NT_INPLACE = 297,
    DFM_M4_K_GEMM_FP8_E5M2_NN = 298,
    DFM_M4_K_GEMM_FP8_E5M2_NN_INPLACE = 299,
    DFM_M4_K_GEMM_INT8_NT = 300,
    DFM_M4_K_GEMM_INT8_NT_INPLACE = 301,
    DFM_M4_K_GEMM_INT8_NN = 302,
    DFM_M4_K_GEMM_INT8_NN_INPLACE = 303,
    DFM_M4_K_QMM_INT8_W4_NAX = 304,
    DFM_M4_K_QMM_INT8_W2_NAX = 305,
    DFM_M4_K_GEMM_FP8_E4M3_NT_PERSIST = 306,

    /* Metal 4.1 matmul2d_v2 wide-tile (64x128) FP8 and INT8 */
    DFM_M4_K_GEMM_FP8_E4M3_NT_64X128 = 307,
    DFM_M4_K_GEMM_FP8_E4M3_NT_64X128_INPLACE = 308,
    DFM_M4_K_GEMM_FP8_E4M3_NN_64X128 = 309,
    DFM_M4_K_GEMM_FP8_E4M3_NN_64X128_INPLACE = 310,
    DFM_M4_K_GEMM_FP8_E5M2_NT_64X128 = 311,
    DFM_M4_K_GEMM_FP8_E5M2_NT_64X128_INPLACE = 312,
    DFM_M4_K_GEMM_FP8_E5M2_NN_64X128 = 313,
    DFM_M4_K_GEMM_FP8_E5M2_NN_64X128_INPLACE = 314,
    DFM_M4_K_GEMM_INT8_NT_64X128 = 315,
    DFM_M4_K_GEMM_INT8_NT_64X128_INPLACE = 316,
    DFM_M4_K_GEMM_INT8_NN_64X128 = 317,
    DFM_M4_K_GEMM_INT8_NN_64X128_INPLACE = 318,

    /* 16 KiB page-table prefault and Q2_g64_mse lm_head shortlist rerank (Metal 4.0) */
    DFM_M4_K_PREFAULT_PAGES = 319,
    DFM_M4_K_Q6G64_TO_Q2G64_MSE_BF16 = 320,
    DFM_M4_K_Q6G64_TO_Q2G64_MSE_F16 = 321,
    DFM_M4_K_Q4G64_TO_Q2G64_MSE_BF16 = 322,
    DFM_M4_K_Q4G64_TO_Q2G64_MSE_F16 = 323,
    DFM_M4_K_Q2_G64_PASS1_TOP2_BF16 = 324,
    DFM_M4_K_Q2_G64_PASS1_TOP2_F16 = 325,
    DFM_M4_K_Q2_PASS2_RERANK_W6G64_BF16 = 326,
    DFM_M4_K_Q2_PASS2_RERANK_W6G64_F16 = 327,
    DFM_M4_K_Q2_PASS2_RERANK_W4G64_BF16 = 328,
    DFM_M4_K_Q2_PASS2_RERANK_W4G64_F16 = 329,

    /* Split-K narrow-N dense/mixed GEMM partials and F32 reduction */
    DFM_M4_K_GEMM_NT_BF16_PART = 330,
    DFM_M4_K_GEMM_NN_BF16_PART = 331,
    DFM_M4_K_GEMM_NT_F16_PART = 332,
    DFM_M4_K_GEMM_NN_F16_PART = 333,
    DFM_M4_K_SPLITK_REDUCE_F32 = 334,
    DFM_M4_K_SPLITK_REDUCE_F32_INPLACE = 335,
    DFM_M4_K_GEMM_F32A_NT_BF16_PART = 336,
    DFM_M4_K_GEMM_F32A_NN_BF16_PART = 337,
    DFM_M4_K_GEMM_F32A_NT_F16_PART = 338,
    DFM_M4_K_GEMM_F32A_NN_F16_PART = 339,

    /* Two-pass factorized chunked Gated DeltaNet prefill (precompute + scan) */
    DFM_M4_K_GDN_PRECOMPUTE_BF16 = 340,
    DFM_M4_K_GDN_PRECOMPUTE_F16 = 341,
    DFM_M4_K_GDN_SCAN_BF16 = 342,
    DFM_M4_K_GDN_SCAN_F16 = 343,

    /* Fused prefill W4/W8 g64 NAX projection + sigmoid-gated group mix */
    DFM_M4_K_QMM_W4G64_NAX_GMIX_BF16 = 344,
    DFM_M4_K_QMM_W4G64_NAX_GMIX_F16 = 345,
    DFM_M4_K_QMM_W8G64_NAX_GMIX_BF16 = 346,
    DFM_M4_K_QMM_W8G64_NAX_GMIX_F16 = 347,

    /* Block-32 normalized Walsh-Hadamard transform (H_32 / sqrt(32)) */
    DFM_M4_K_HADAMARD32_BF16 = 348,
    DFM_M4_K_HADAMARD32_BF16_INPLACE = 349,
    DFM_M4_K_HADAMARD32_F16 = 350,
    DFM_M4_K_HADAMARD32_F16_INPLACE = 351,
    DFM_M4_K_HADAMARD32_F32 = 352,
    DFM_M4_K_HADAMARD32_F32_INPLACE = 353,

    DFM_M4_KERNEL_COUNT = 354
} DfmM4KernelId;

typedef struct {
    uint32_t magic;
    uint32_t plan_abi;
    uint32_t ncmd;
    uint32_t flags;
    uint64_t scratch_bytes;
} DfmM4PlanHdr;

typedef struct {
    uint8_t space;
    uint8_t flags;
    uint16_t slot;
    uint32_t reserved;
    uint64_t offset;
    uint64_t length;
} DfmM4Arg;

typedef struct {
    uint16_t kernel_id;
    uint16_t kernel_inplace; /* 0xFFFF if none */
    uint8_t nargs;
    uint8_t params_len;
    uint8_t alias_a;         /* 0xFF if unused */
    uint8_t alias_b;         /* 0xFF if unused */
    uint32_t cmd_flags;
    uint32_t reserved;       /* 0 for built-ins; key_tag for JIT commands */
    uint32_t grid[3];
    uint32_t tg[3];
    DfmM4Arg args[DFM_M4_MAX_ARGS];
    uint8_t params[DFM_M4_MAX_PARAMS];
} DfmM4Cmd;

/* Immutable per-argument footprint and access contract for runtime-compiled kernels. */
typedef struct {
    uint64_t const_elems;
    uint8_t access;
    uint8_t full_write;
    uint8_t elem_bytes;
    uint8_t align;
    uint8_t ndyn;
    uint8_t dyn_word[DFM_M4_JIT_MAX_DYN];
    uint8_t reserved[7];
} DfmM4JitArgDesc;

/* Immutable kernel descriptor audited before compilation and before plan execution. */
typedef struct {
    uint32_t desc_abi;
    uint8_t nargs;
    uint8_t params_len;
    uint8_t alias_a;
    uint8_t alias_b;
    uint16_t read_mask;
    uint16_t write_mask;
    uint16_t full_write_mask;
    uint16_t tg_multiple;
    uint16_t tg_max;
    uint16_t flags;
    uint32_t key_tag;
    DfmM4JitArgDesc args[DFM_M4_MAX_ARGS];
} DfmM4JitKernelDesc;

/* Per-invocation read-only view of a compiled runtime kernel passed to plan execution. */
typedef struct {
    const DfmM4JitKernelDesc *desc;
    void *pso;
    void *pso_inplace;
    uint32_t max_tg;
    uint32_t max_tg_inplace;
} DfmM4JitView;

/* Resolved buffer binding passed from dfm_nif.c to the bridge for one slot. */
typedef struct {
    void *mtl_buf;           /* Retained id<MTLBuffer> or NULL (zero-byte/unsupported) */
    uint64_t base_offset;    /* Byte offset into mtl_buf (e.g. slab offset) */
    uint64_t logical_len;    /* Logical tensor byte size */
    uint64_t mtl_cap;        /* Total byte capacity of mtl_buf */
    uint8_t supported;       /* 1 if owned & wrapped (or zero-byte); 0 -> UNSUPPORTED */
    uint8_t persistent;      /* 1 if registered in device persistent-weight residency set */
} DfmM4BufBinding;

/* Shared atomic counters owned by DfmRtState so NIF hot upgrades preserve telemetry. */
#ifndef __cplusplus
typedef struct {
    _Atomic uint64_t exec_count;
    _Atomic uint64_t fallback_count;
    _Atomic uint64_t dispatch_count;
    _Atomic uint64_t cb_commit_count;
    _Atomic uint64_t queue_switch_count;
    _Atomic uint64_t gpu_time_ns;
    _Atomic uint64_t host_encode_ns;
    _Atomic uint64_t jit_compile_count;
    _Atomic uint64_t jit_compile_error;
    _Atomic uint64_t jit_compile_ns;
    _Atomic uint64_t jit_archive_hit;
    _Atomic uint64_t jit_archive_miss;
    _Atomic uint64_t jit_archive_store_fail;
    _Atomic uint64_t jit_dispatch_count;
    _Atomic uint64_t jit_live_kernels;
    _Atomic uint64_t concurrent_exec_count;
    _Atomic uint64_t concurrent_barrier_count;
    _Atomic uint64_t residency_count;
    _Atomic uint64_t residency_renewals;
} DfmM4Counters;
#else
typedef struct DfmM4Counters DfmM4Counters;
#endif

/* Runtime capability and telemetry snapshot for NIF.gpu_metal4_bridge_info/0. */
typedef struct {
    int compiled;
    int available;
    int enabled;
    int apple10_nax;
    int context_ready;
    int fast_nax_ok;
    int staged_w4_ok;
    int prefill_nax_ok;
    uint32_t bridge_abi;
    uint32_t kernel_count;
    uint64_t metallib_bytes;
    uint64_t exec_count;
    uint64_t fallback_count;
    uint64_t dispatch_count;
    uint64_t cb_commit_count;
    uint64_t queue_switch_count;
    uint64_t gpu_time_ns;
    uint64_t host_encode_ns;
    char device_name[128];
    char reason[128];
    int jit_ok;
    uint32_t jit_lang;
    uint64_t jit_compile_count;
    uint64_t jit_compile_error;
    uint64_t jit_compile_ns;
    uint64_t jit_archive_hit;
    uint64_t jit_archive_miss;
    uint64_t jit_archive_store_fail;
    uint64_t jit_dispatch_count;
    uint64_t jit_live_kernels;
    uint64_t concurrent_exec_count;
    uint64_t concurrent_barrier_count;
    uint64_t residency_count;
    uint64_t residency_renewals;
    uint64_t residency_bytes;
    uint64_t residency_cap_bytes;
    uint64_t residency_overflow_count;
    char gpu_arch[64];
    char os_build[32];
    uint64_t registry_id;
    uint8_t shader_validation;
    uint32_t api_version;
    int apple11;
    int metal41_ok;
    uint32_t persistent_tg_128;
    uint32_t gpu_core_count;
} DfmM4Info;

/* Compilation timing and archive telemetry returned by dfm_m4_jit_compile(). */
typedef struct {
    uint32_t archive;        /* 0=off, 1=hit, 2=miss_stored, 3=miss_unstored */
    uint32_t lang_version;   /* 400 or 410 */
    uint64_t lib_ns;
    uint64_t pso_ns;
    uint32_t max_tg;
    uint32_t max_tg_inplace;
} DfmM4JitCompileInfo;

typedef struct DfmM4Ctx DfmM4Ctx;
typedef struct DfmM4Stream DfmM4Stream;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(DfmM4PlanHdr) == 24, "DfmM4PlanHdr layout mismatch");
_Static_assert(sizeof(DfmM4Arg) == 24, "DfmM4Arg layout mismatch");
_Static_assert(sizeof(DfmM4Cmd) == 504, "DfmM4Cmd layout mismatch");
_Static_assert(sizeof(DfmM4JitArgDesc) == 24, "DfmM4JitArgDesc layout mismatch");
_Static_assert(sizeof(DfmM4JitKernelDesc) == 360, "DfmM4JitKernelDesc layout mismatch");
_Static_assert(sizeof(DfmM4Counters) == 152, "DfmM4Counters layout mismatch");
#endif

/* Query process-wide Metal 4 bridge capability and shared counters. */
void dfm_m4_global_info(const DfmM4Counters *counters, DfmM4Info *out_info);

/*
 * Create/destroy per-device bridge context.
 * Validates macOS 26+, Apple10, embedded metallib, PSO compilation, and runs a
 * deterministic cooperative-tensor lane layout self-test.
 */
DfmM4Ctx *dfm_m4_ctx_create(
    const char *expected_device_name,
    DfmM4Counters *counters,
    char *err_reason,
    size_t err_reason_cap
);
void dfm_m4_ctx_destroy(DfmM4Ctx *ctx);
int dfm_m4_ctx_fast_nax_ok(const DfmM4Ctx *ctx);
int dfm_m4_ctx_staged_w4_ok(const DfmM4Ctx *ctx);
int dfm_m4_ctx_prefill_nax_ok(const DfmM4Ctx *ctx);
int dfm_m4_ctx_jit_ok(const DfmM4Ctx *ctx);
uint32_t dfm_m4_ctx_jit_lang(const DfmM4Ctx *ctx);
int dfm_m4_ctx_shader_validation(const DfmM4Ctx *ctx);
uint32_t dfm_m4_ctx_api_version(const DfmM4Ctx *ctx);
int dfm_m4_ctx_apple11(const DfmM4Ctx *ctx);
int dfm_m4_ctx_metal41_ok(const DfmM4Ctx *ctx);
uint32_t dfm_m4_ctx_persistent_tg_128(const DfmM4Ctx *ctx);
uint32_t dfm_m4_ctx_gpu_core_count(const DfmM4Ctx *ctx);
void dfm_m4_ctx_identity(
    const DfmM4Ctx *ctx,
    uint64_t *out_registry_id,
    char *out_device_name,
    size_t device_name_cap,
    char *out_gpu_arch,
    size_t gpu_arch_cap,
    char *out_os_build,
    size_t os_build_cap
);
const void *dfm_m4_ctx_device_ptr(const DfmM4Ctx *ctx);

/*
 * Compile MSL source into retained MTLComputePipelineState handle(s) with
 * optional atomic MTLBinaryArchive caching. Thread-safe on MTLDevice and safe
 * to invoke concurrently with Metal 4 command encoding.
 */
int32_t dfm_m4_jit_compile(
    DfmM4Ctx *ctx,
    const char *src,
    size_t src_len,
    const char *entry,
    const char *entry_inplace,
    const DfmM4JitKernelDesc *desc,
    const char *archive_read_path,
    const char *archive_write_path,
    const char *archive_tmp_path,
    void **out_pso,
    void **out_pso_inplace,
    DfmM4JitCompileInfo *out_info,
    char *err,
    size_t err_cap
);
void dfm_m4_jit_release(void *pso);

/*
 * Zero-copy wrap/unwrap of page-aligned unified host memory (deallocator:nil).
 * dfm_m4_wrap_host() requires ptr and length to satisfy Metal's page-alignment
 * rules (16 KiB on Apple Silicon) and returns a retained MTLBuffer handle or
 * NULL on failure (callers may cache DFM_M4_NOWRAP). dfm_m4_unwrap_buf() safely
 * ignores NULL and DFM_M4_NOWRAP and releases handles from wrap_host/alloc_buf.
 */
void *dfm_m4_wrap_host(DfmM4Ctx *ctx, void *ptr, size_t length);
void dfm_m4_unwrap_buf(void *mtl_buf);

/*
 * Persistent-weight residency set membership (macOS 15+ MTLResidencySet; no-op if unavailable).
 * dfm_m4_residency_add returns 1 if the buffer is resident in the persistent set, or 0 if
 * skipped (unavailable or adding it would exceed residency_cap_bytes; caller leaves persistent=0
 * so the buffer is tracked per-CB in transient_rset).
 */
int dfm_m4_residency_add(DfmM4Ctx *ctx, void *mtl_buf);
void dfm_m4_residency_remove(DfmM4Ctx *ctx, void *mtl_buf);
void dfm_m4_residency_set_cap(DfmM4Ctx *ctx, uint64_t cap_bytes);
void dfm_m4_residency_stats(
    const DfmM4Ctx *ctx,
    uint64_t *out_bytes,
    uint64_t *out_cap_bytes,
    uint64_t *out_overflow_count
);

/* Bridge-owned shared buffer allocation for per-stream scratch. */
void *dfm_m4_alloc_buf(DfmM4Ctx *ctx, size_t length);

/* Per-stream persistent compute encoder lifecycle (strictly single-thread worker-owned). */
DfmM4Stream *dfm_m4_stream_create(DfmM4Ctx *ctx);
void dfm_m4_stream_destroy(DfmM4Stream *stream);

/* Pure-C11 structural audit of an immutable runtime kernel descriptor. */
int32_t dfm_m4_jit_desc_audit(const DfmM4JitKernelDesc *desc);

/* Pure read-only pre-encode validation of a binary POD plan against bound buffers. */
int32_t dfm_m4_validate_plan(
    const DfmM4Ctx *ctx,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    const DfmM4JitView *jit_kernels,
    uint32_t num_jit_kernels
);

/*
 * Validate and encode a binary POD plan into the stream's persistent compute encoder
 * (concurrent with hazard barriers, or serial when DFM_M4_CONCURRENT=0).
 * Never mutates encoder state if validation returns UNSUPPORTED or BOUNDS.
 * *out_did_encode is set to 1 strictly once this job enters the command stream.
 * *out_completed_seq receives the latest proven error-free GPU completion watermark.
 */
int32_t dfm_m4_stream_exec(
    DfmM4Stream *stream,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    const DfmM4JitView *jit_kernels,
    uint32_t num_jit_kernels,
    uint64_t exec_seq,
    int do_sync,
    int *out_did_encode,
    uint64_t *out_completed_seq
);

/* End open encoder and commit open command buffer without blocking on GPU completion. */
int32_t dfm_m4_stream_flush(DfmM4Stream *stream, uint64_t *out_completed_seq);

/* Wait only until command buffers covering target_seq have completed (preserves pipelining). */
int32_t dfm_m4_stream_wait_seq(
    DfmM4Stream *stream,
    uint64_t target_seq,
    uint64_t *out_completed_seq,
    int *out_all_idle
);

/* Flush any open encoder/CB and wait until all in-flight command buffers complete. */
int32_t dfm_m4_stream_sync(DfmM4Stream *stream, uint64_t *out_completed_seq);

/* Latest physically finished GPU command sequence (advances even for faulted command buffers). */
uint64_t dfm_m4_stream_retired_seq(const DfmM4Stream *stream);

/* Drain all in-flight work, recreate the Metal command queue, and clear sticky stream poison. */
int32_t dfm_m4_stream_reset(DfmM4Stream *stream, uint64_t reset_seq);

/* Cross-thread CPU/GPU shared event lifecycle and host signaling (MTLSharedEvent). */
void *dfm_m4_event_create(DfmM4Ctx *ctx);
void dfm_m4_event_destroy(void *mtl_event);
void dfm_m4_event_signal_host(void *mtl_event, uint64_t value);
uint64_t dfm_m4_event_signaled_value(void *mtl_event);

/*
 * Flush any open command buffer on stream and schedule a GPU-side wait for
 * mtl_event to reach value before subsequent work executes on stream.
 */
int32_t dfm_m4_stream_wait_event(
    DfmM4Stream *stream,
    void *mtl_event,
    uint64_t value,
    uint64_t *out_completed_seq
);

/*
 * Touch one byte per 16 KiB Apple Silicon page across each bound buffer on GPU
 * so XNU/AGX GPU IOPT page tables are wired at load time rather than Request #1.
 */
int32_t dfm_m4_prefault_buffers(
    DfmM4Stream *stream,
    const DfmM4BufBinding *bufs,
    uint32_t num_bufs,
    uint64_t *out_pages,
    uint64_t *out_bytes,
    uint64_t *out_completed_seq
);

#ifdef __cplusplus
}
#endif

#endif /* DFM_METAL4_BRIDGE_H */
