/*
 * Native Apple Metal 4 compute bridge (Objective-C ARC, zero ObjC classes/blocks).
 *
 * Uses classic MTLCommandQueue + MTLCommandBuffer + MTLDispatchTypeSerial
 * MTLComputeCommandEncoder to execute embedded Metal 4.0 shaders (including
 * mpp::tensor_ops::matmul2d NAX) with zero macOS 26-only ObjC symbols.
 *
 * Safe under RTLD_NODELETE and NIF hot upgrades:
 *   - ZERO Objective-C @interface / @implementation classes
 *   - ZERO Objective-C blocks / completion handlers / GCD queues
 *   - Every C export wrapped in @autoreleasepool {}
 *   - All retained Foundation/Metal handles bridged via CFBridgingRetain / CFRelease
 *   - Telemetry counters live in caller-owned DfmM4Counters (shared across upgrades)
 *
 * Note: DFM_METAL4=0 is checked via process-level getenv() at probe/context creation.
 */

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/getsect.h>
#include <mach-o/loader.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "dfm_metal4_bridge.h"

#define DFM_M4_RING_CAP              4u
#define DFM_M4_MAX_INFLIGHT_CBS      4u
#define DFM_M4_MAX_DISPATCHES_PER_CB 512u
#define DFM_M4_APPLE10_FAMILY        ((MTLGPUFamily)1010)

static const char *const kKernelNames[DFM_M4_KERNEL_COUNT] = {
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
    "dfm_m4_qmm_w4_gemv_g64_f16_inplace"
};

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

typedef enum {
    M4_FAM_QMM_W4_GEMV = 0,
    M4_FAM_QMM_W8_GEMV,
    M4_FAM_QMM_W4_NAX,
    M4_FAM_QMM_W8_NAX,
    M4_FAM_QMM_W4_STAGED64,
    M4_FAM_QMM_W4_GEMV_G64,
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
    M4_FAM_ARG_REDUCE_FINAL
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
    char device_name[128];
};

struct DfmM4Stream {
    DfmM4Ctx *ctx;
    void *queue;                                    /* CFBridgingRetain(id<MTLCommandQueue>) */
    void *open_cb;                                  /* CFBridgingRetain(id<MTLCommandBuffer>) */
    void *open_enc;                                 /* CFBridgingRetain(id<MTLComputeCommandEncoder>) */
    uint32_t open_dispatches;
    uint64_t open_min_seq;
    uint64_t open_max_seq;
    void *inflight[DFM_M4_RING_CAP];                /* CFBridgingRetain(id<MTLCommandBuffer>) */
    uint64_t inflight_min_seq[DFM_M4_RING_CAP];
    uint64_t inflight_max_seq[DFM_M4_RING_CAP];
    uint32_t inflight_head;
    uint32_t inflight_count;
    uint64_t last_retired_seq;                      /* Physically finished on GPU (ok or error) */
    uint64_t last_valid_seq;                        /* Proven error-free completion watermark */
    uint64_t first_failed_seq;                      /* 0 if healthy, else sticky earliest failed seq */
};

static pthread_once_t g_m4_probe_once = PTHREAD_ONCE_INIT;
static int g_m4_probe_available = 0;
static int g_m4_probe_apple10 = 0;
static uint64_t g_m4_probe_metallib_bytes = 0;
static char g_m4_probe_dev_name[128] = {0};
static char g_m4_probe_reason[128] = {0};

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

static inline uint16_t dfm_f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float dfm_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t dfm_f32_to_f16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 128) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp >= -14) {
        uint32_t m_round = mant + 0x0FFFu + ((mant >> 13) & 1u);
        if (m_round & 0x800000u) {
            m_round = 0;
            exp += 1;
            if (exp > 15) return (uint16_t)(sign | 0x7C00u);
        }
        return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | (m_round >> 13));
    }
    if (exp >= -24) {
        uint32_t shift = (uint32_t)(-14 - exp);
        uint32_t full_m = 0x800000u | mant;
        uint32_t half_ulp = 1u << (shift + 12u);
        uint32_t rem = full_m & ((1u << (shift + 13u)) - 1u);
        uint32_t sub = full_m >> (shift + 13u);
        if (rem > half_ulp || (rem == half_ulp && (sub & 1u))) sub++;
        return (uint16_t)(sign | sub);
    }
    return (uint16_t)sign;
}

static inline float dfm_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint64_t dfm_m4_ceil_div_u64(uint64_t a, uint64_t b) {
    return (a == 0u) ? 0u : ((a - 1u) / b + 1u);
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
        default:
            return m;
    }
}

static int dfm_m4_env_disabled(void) {
    const char *env = getenv("DFM_METAL4");
    return (env != NULL && strcmp(env, "0") == 0);
}

static const uint8_t *dfm_m4_find_embedded_metallib(unsigned long *out_size) {
    if (out_size) *out_size = 0;
    Dl_info info;
    if (!dladdr((const void *)dfm_m4_find_embedded_metallib, &info) || info.dli_fbase == NULL) {
        return NULL;
    }
    unsigned long sec_size = 0;
    const uint8_t *sec_data = getsectiondata(
        (const struct mach_header_64 *)info.dli_fbase,
        "__DATA",
        "__dfm_m4lib",
        &sec_size
    );
    if (sec_data == NULL || sec_size == 0) {
        return NULL;
    }
    if (out_size) *out_size = sec_size;
    return sec_data;
}

static int dfm_m4_probe_device_caps(
    id<MTLDevice> *out_dev,
    char *reason_buf,
    size_t reason_cap,
    int *out_apple10,
    uint64_t *out_lib_bytes
) {
    if (out_dev) *out_dev = nil;
    if (out_apple10) *out_apple10 = 0;
    if (out_lib_bytes) *out_lib_bytes = 0;

    if (!@available(macOS 26.0, *)) {
        snprintf(reason_buf, reason_cap, "requires macOS 26.0 or newer");
        return 0;
    }

    unsigned long lib_sz = 0;
    const uint8_t *lib_ptr = dfm_m4_find_embedded_metallib(&lib_sz);
    if (lib_ptr == NULL || lib_sz == 0) {
        snprintf(reason_buf, reason_cap, "embedded __DATA,__dfm_m4lib section missing");
        return 0;
    }
    if (out_lib_bytes) *out_lib_bytes = (uint64_t)lib_sz;

    NSArray<id<MTLDevice>> *all_devs = MTLCopyAllDevices();
    if (all_devs == nil || [all_devs count] != 1) {
        snprintf(reason_buf, reason_cap, "unambiguous single Metal device required");
        return 0;
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil || [all_devs objectAtIndex:0] != dev) {
        snprintf(reason_buf, reason_cap, "MTLCreateSystemDefaultDevice mismatch");
        return 0;
    }
    if (!dev.hasUnifiedMemory) {
        snprintf(reason_buf, reason_cap, "Metal device lacks unified memory");
        return 0;
    }
    BOOL has_apple10 = [dev supportsFamily:DFM_M4_APPLE10_FAMILY];
    if (out_apple10) *out_apple10 = has_apple10 ? 1 : 0;
    if (!has_apple10) {
        snprintf(reason_buf, reason_cap, "Metal device lacks MTLGPUFamilyApple10");
        return 0;
    }

    if (out_dev) *out_dev = dev;
    snprintf(reason_buf, reason_cap, "ok");
    return 1;
}

static void dfm_m4_run_global_probe(void) {
    @autoreleasepool {
        id<MTLDevice> dev = nil;
        int apple10 = 0;
        uint64_t lib_bytes = 0;
        int ok = dfm_m4_probe_device_caps(
            &dev, g_m4_probe_reason, sizeof(g_m4_probe_reason), &apple10, &lib_bytes
        );
        g_m4_probe_apple10 = apple10;
        g_m4_probe_metallib_bytes = lib_bytes;
        if (dev != nil && dev.name != nil) {
            snprintf(g_m4_probe_dev_name, sizeof(g_m4_probe_dev_name), "%s", dev.name.UTF8String);
        } else {
            g_m4_probe_dev_name[0] = '\0';
        }
        if (ok && dev != nil) {
            unsigned long lib_sz = 0;
            const uint8_t *lib_ptr = dfm_m4_find_embedded_metallib(&lib_sz);
            if (lib_ptr != NULL && lib_sz > 0) {
                dispatch_data_t data = dispatch_data_create(
                    lib_ptr, (size_t)lib_sz, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT
                );
                NSError *err = nil;
                id<MTLLibrary> lib = (data != nil) ? [dev newLibraryWithData:data error:&err] : nil;
                if (lib != nil) {
                    g_m4_probe_available = 1;
                    snprintf(g_m4_probe_reason, sizeof(g_m4_probe_reason), "ready");
                } else {
                    g_m4_probe_available = 0;
                    snprintf(
                        g_m4_probe_reason, sizeof(g_m4_probe_reason),
                        "newLibraryWithData failed: %s",
                        err != nil ? err.localizedDescription.UTF8String : "unknown"
                    );
                }
            }
        }
    }
}

void dfm_m4_global_info(const DfmM4Counters *counters, DfmM4Info *out_info) {
    if (!out_info) return;
    memset(out_info, 0, sizeof(*out_info));
    (void)pthread_once(&g_m4_probe_once, dfm_m4_run_global_probe);

    int disabled = dfm_m4_env_disabled();
    out_info->compiled = 1;
    out_info->available = g_m4_probe_available;
    out_info->enabled = (g_m4_probe_available && !disabled) ? 1 : 0;
    out_info->apple10_nax = g_m4_probe_apple10;
    out_info->context_ready = 0;
    out_info->fast_nax_ok = 0;
    out_info->staged_w4_ok = 0;
    out_info->prefill_nax_ok = 0;
    out_info->bridge_abi = DFM_M4_BRIDGE_ABI;
    out_info->kernel_count = DFM_M4_KERNEL_COUNT;
    out_info->metallib_bytes = g_m4_probe_metallib_bytes;
    if (counters != NULL) {
        out_info->exec_count = atomic_load_explicit(&counters->exec_count, memory_order_relaxed);
        out_info->fallback_count = atomic_load_explicit(&counters->fallback_count, memory_order_relaxed);
        out_info->dispatch_count = atomic_load_explicit(&counters->dispatch_count, memory_order_relaxed);
        out_info->cb_commit_count = atomic_load_explicit(&counters->cb_commit_count, memory_order_relaxed);
        out_info->queue_switch_count = atomic_load_explicit(&counters->queue_switch_count, memory_order_relaxed);
        out_info->gpu_time_ns = atomic_load_explicit(&counters->gpu_time_ns, memory_order_relaxed);
        out_info->host_encode_ns = atomic_load_explicit(&counters->host_encode_ns, memory_order_relaxed);
    }
    snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", g_m4_probe_dev_name);
    if (disabled) {
        snprintf(out_info->reason, sizeof(out_info->reason), "disabled via DFM_METAL4=0");
    } else {
        snprintf(out_info->reason, sizeof(out_info->reason), "%s", g_m4_probe_reason);
    }
}

/*
 * One-time deterministic GPU known-answer self-test verifying cooperative-tensor
 * lane mapping across staged64 W4 NAX (bf16 & f16) and reg32 FlashPrefill
 * (D=64 & D=128, bf16 & f16) with non-repeating column patterns and tight
 * tolerances. Disables only the failing kernel family if a future GPU or
 * Metal toolchain alters lane layout.
 */
static void dfm_m4_run_lane_self_test(DfmM4Ctx *ctx, id<MTLDevice> dev) {
    int staged64_ok = 0;
    int reg32_fa_ok = 0;

    int can_run_staged =
        (ctx->max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16_INPLACE] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_F16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_F16_INPLACE] >= 128u);
    int can_run_fa =
        (ctx->max_tg_threads[DFM_M4_K_FLASH_PREFILL_D64_BF16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_FLASH_PREFILL_D128_BF16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_FLASH_PREFILL_D64_F16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_FLASH_PREFILL_D128_F16] >= 128u);

    @autoreleasepool {
        if (!can_run_staged && !can_run_fa) {
            goto disable_failed;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = (q != nil) ? [q commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = (cb != nil)
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial]
            : nil;
        if (enc == nil) {
            goto disable_failed;
        }

        __unsafe_unretained id<MTLBuffer> nbuf = (__bridge id<MTLBuffer>)ctx->null_buf;

        /* Self-test 1: staged64 W4 NAX (bf16 + f16, M=16, N=64, K=64, non-repeating columns) */
        const uint32_t st_M = 16u, st_N = 64u, st_K = 64u;
        id<MTLBuffer> bx_bf = nil, bw = nil, bs_bf = nil, bb_bf = nil, bo_bf = nil;
        id<MTLBuffer> bx_f16 = nil, bs_f16 = nil, bb_f16 = nil, bo_f16 = nil;
        if (can_run_staged) {
            bx_bf  = [dev newBufferWithLength:st_M * st_K * 2u options:MTLResourceStorageModeShared];
            bx_f16 = [dev newBufferWithLength:st_M * st_K * 2u options:MTLResourceStorageModeShared];
            bw     = [dev newBufferWithLength:st_N * (st_K / 8u) * 4u options:MTLResourceStorageModeShared];
            bs_bf  = [dev newBufferWithLength:st_N * 2u options:MTLResourceStorageModeShared];
            bb_bf  = [dev newBufferWithLength:st_N * 2u options:MTLResourceStorageModeShared];
            bo_bf  = [dev newBufferWithLength:st_M * st_N * 2u options:MTLResourceStorageModeShared];
            bs_f16 = [dev newBufferWithLength:st_N * 2u options:MTLResourceStorageModeShared];
            bb_f16 = [dev newBufferWithLength:st_N * 2u options:MTLResourceStorageModeShared];
            bo_f16 = [dev newBufferWithLength:st_M * st_N * 2u options:MTLResourceStorageModeShared];
            if (!bx_bf || !bx_f16 || !bw || !bs_bf || !bb_bf || !bo_bf ||
                !bs_f16 || !bb_f16 || !bo_f16) {
                can_run_staged = 0;
            }
        }

        /* Self-test 2: reg32 FlashPrefill D=64 & D=128 (bf16 + f16, S_q=16, S_kv=32) */
        const uint32_t fa_Sq = 16u, fa_Skv = 32u;
        const uint32_t fa_dims[2] = { 64u, 128u };
        id<MTLBuffer> fq_bf[2] = { nil, nil }, fk_bf[2] = { nil, nil }, fv_bf[2] = { nil, nil }, fo_bf[2] = { nil, nil };
        id<MTLBuffer> fq_f16[2] = { nil, nil }, fk_f16[2] = { nil, nil }, fv_f16[2] = { nil, nil }, fo_f16[2] = { nil, nil };
        if (can_run_fa) {
            for (int di = 0; di < 2; di++) {
                uint32_t D = fa_dims[di];
                fq_bf[di]  = [dev newBufferWithLength:fa_Sq * D * 2u options:MTLResourceStorageModeShared];
                fk_bf[di]  = [dev newBufferWithLength:fa_Skv * D * 2u options:MTLResourceStorageModeShared];
                fv_bf[di]  = [dev newBufferWithLength:fa_Skv * D * 2u options:MTLResourceStorageModeShared];
                fo_bf[di]  = [dev newBufferWithLength:fa_Sq * D * 2u options:MTLResourceStorageModeShared];
                fq_f16[di] = [dev newBufferWithLength:fa_Sq * D * 2u options:MTLResourceStorageModeShared];
                fk_f16[di] = [dev newBufferWithLength:fa_Skv * D * 2u options:MTLResourceStorageModeShared];
                fv_f16[di] = [dev newBufferWithLength:fa_Skv * D * 2u options:MTLResourceStorageModeShared];
                fo_f16[di] = [dev newBufferWithLength:fa_Sq * D * 2u options:MTLResourceStorageModeShared];
                if (!fq_bf[di] || !fk_bf[di] || !fv_bf[di] || !fo_bf[di] ||
                    !fq_f16[di] || !fk_f16[di] || !fv_f16[di] || !fo_f16[di]) {
                    can_run_fa = 0;
                    break;
                }
            }
        }

        if (!can_run_staged && !can_run_fa) {
            [enc endEncoding];
            goto disable_failed;
        }

        if (can_run_staged) {
            uint16_t *xp_bf = (uint16_t *)[bx_bf contents];
            uint16_t *xp_f16 = (uint16_t *)[bx_f16 contents];
            uint32_t *wp = (uint32_t *)[bw contents];
            uint16_t *sp_bf = (uint16_t *)[bs_bf contents];
            uint16_t *bp_bf = (uint16_t *)[bb_bf contents];
            uint16_t *sp_f16 = (uint16_t *)[bs_f16 contents];
            uint16_t *bp_f16 = (uint16_t *)[bb_f16 contents];
            memset([bo_bf contents], 0, st_M * st_N * 2u);
            memset([bo_f16 contents], 0, st_M * st_N * 2u);

            for (uint32_t m = 0; m < st_M; m++) {
                for (uint32_t k = 0; k < st_K; k++) {
                    int v = (int)((m * 11u + k * 5u + (m >> 3)) % 13u) - 6;
                    float fv_val = (float)v * 0.125f;
                    xp_bf[m * st_K + k] = dfm_f32_to_bf16(fv_val);
                    xp_f16[m * st_K + k] = dfm_f32_to_f16(fv_val);
                }
            }
            for (uint32_t n = 0; n < st_N; n++) {
                float sc_val = 0.125f + 0.0078125f * (float)((n * 11u + 3u) % 37u);
                float bi_val = -1.5f + 0.03125f * (float)n;
                sp_bf[n] = dfm_f32_to_bf16(sc_val);
                bp_bf[n] = dfm_f32_to_bf16(bi_val);
                sp_f16[n] = dfm_f32_to_f16(sc_val);
                bp_f16[n] = dfm_f32_to_f16(bi_val);
                for (uint32_t w = 0; w < st_K / 8u; w++) {
                    uint32_t pack = 0;
                    for (uint32_t j = 0; j < 8u; j++) {
                        uint32_t k = w * 8u + j;
                        uint32_t nib = (n * 13u + k * 7u + (n >> 4) * 3u + 1u) % 15u;
                        pack |= (nib << (j * 4u));
                    }
                    wp[n * (st_K / 8u) + w] = pack;
                }
            }

            M4QmmParams qp_st = { st_M, st_N, st_K, 64u, 1u, 0u, 0u, 0u };
            __unsafe_unretained id<MTLComputePipelineState> pso_st_bf =
                (__bridge id<MTLComputePipelineState>)ctx->psos[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16];
            [enc setComputePipelineState:pso_st_bf];
            [enc setBuffer:bx_bf offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bs_bf offset:0 atIndex:2];
            [enc setBuffer:bb_bf offset:0 atIndex:3];
            [enc setBuffer:nbuf offset:0 atIndex:4];
            [enc setBuffer:bo_bf offset:0 atIndex:5];
            [enc setBytes:&qp_st length:sizeof(qp_st) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            __unsafe_unretained id<MTLComputePipelineState> pso_st_f16 =
                (__bridge id<MTLComputePipelineState>)ctx->psos[DFM_M4_K_QMM_W4_NAX_STAGED64_F16];
            [enc setComputePipelineState:pso_st_f16];
            [enc setBuffer:bx_f16 offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bs_f16 offset:0 atIndex:2];
            [enc setBuffer:bb_f16 offset:0 atIndex:3];
            [enc setBuffer:nbuf offset:0 atIndex:4];
            [enc setBuffer:bo_f16 offset:0 atIndex:5];
            [enc setBytes:&qp_st length:sizeof(qp_st) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }

        if (can_run_fa) {
            float fa_scale = 0.375f;
            uint32_t fa_scale_bits = 0;
            memcpy(&fa_scale_bits, &fa_scale, sizeof(fa_scale_bits));
            M4FlashPrefillParams fp_st = { 1u, 1u, 1u, fa_Sq, fa_Skv, fa_scale_bits, 0u, 0u };
            const uint32_t bf_kids[2] = { DFM_M4_K_FLASH_PREFILL_D64_BF16, DFM_M4_K_FLASH_PREFILL_D128_BF16 };
            const uint32_t f16_kids[2] = { DFM_M4_K_FLASH_PREFILL_D64_F16, DFM_M4_K_FLASH_PREFILL_D128_F16 };

            for (int di = 0; di < 2; di++) {
                uint32_t D = fa_dims[di];
                uint16_t *qp_bf = (uint16_t *)[fq_bf[di] contents];
                uint16_t *kp_bf = (uint16_t *)[fk_bf[di] contents];
                uint16_t *vp_bf = (uint16_t *)[fv_bf[di] contents];
                uint16_t *qp_f16 = (uint16_t *)[fq_f16[di] contents];
                uint16_t *kp_f16 = (uint16_t *)[fk_f16[di] contents];
                uint16_t *vp_f16 = (uint16_t *)[fv_f16[di] contents];
                memset(qp_bf, 0, fa_Sq * D * 2u);
                memset(kp_bf, 0, fa_Skv * D * 2u);
                memset([fo_bf[di] contents], 0, fa_Sq * D * 2u);
                memset(qp_f16, 0, fa_Sq * D * 2u);
                memset(kp_f16, 0, fa_Skv * D * 2u);
                memset([fo_f16[di] contents], 0, fa_Sq * D * 2u);

                for (uint32_t r = 0; r < fa_Sq; r++) {
                    uint32_t ks = (r * 5u + 3u) % fa_Skv;
                    qp_bf[r * D + ks] = dfm_f32_to_bf16(8.0f);
                    qp_f16[r * D + ks] = dfm_f32_to_f16(8.0f);
                }
                for (uint32_t k = 0; k < fa_Skv; k++) {
                    kp_bf[k * D + k] = dfm_f32_to_bf16(8.0f);
                    kp_f16[k * D + k] = dfm_f32_to_f16(8.0f);
                    for (uint32_t d = 0; d < D; d++) {
                        /* Exact multiples of 0.25 in [-8.0, 7.5], prime-strided across (k, d). */
                        float v_exact = -8.0f + 0.25f * (float)((k * 17u + d * 29u + 7u) % 63u);
                        vp_bf[k * D + d] = dfm_f32_to_bf16(v_exact);
                        vp_f16[k * D + d] = dfm_f32_to_f16(v_exact);
                    }
                }

                __unsafe_unretained id<MTLComputePipelineState> pso_bf =
                    (__bridge id<MTLComputePipelineState>)ctx->psos[bf_kids[di]];
                [enc setComputePipelineState:pso_bf];
                [enc setBuffer:fq_bf[di] offset:0 atIndex:0];
                [enc setBuffer:fk_bf[di] offset:0 atIndex:1];
                [enc setBuffer:fv_bf[di] offset:0 atIndex:2];
                [enc setBuffer:nbuf offset:0 atIndex:3];
                [enc setBuffer:fo_bf[di] offset:0 atIndex:4];
                [enc setBytes:&fp_st length:sizeof(fp_st) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                __unsafe_unretained id<MTLComputePipelineState> pso_f16 =
                    (__bridge id<MTLComputePipelineState>)ctx->psos[f16_kids[di]];
                [enc setComputePipelineState:pso_f16];
                [enc setBuffer:fq_f16[di] offset:0 atIndex:0];
                [enc setBuffer:fk_f16[di] offset:0 atIndex:1];
                [enc setBuffer:fv_f16[di] offset:0 atIndex:2];
                [enc setBuffer:nbuf offset:0 atIndex:3];
                [enc setBuffer:fo_f16[di] offset:0 atIndex:4];
                [enc setBytes:&fp_st length:sizeof(fp_st) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] == MTLCommandBufferStatusCompleted) {
            if (can_run_staged) {
                const uint16_t *xp_bf = (const uint16_t *)[bx_bf contents];
                const uint16_t *sp_bf = (const uint16_t *)[bs_bf contents];
                const uint16_t *bp_bf = (const uint16_t *)[bb_bf contents];
                const uint16_t *op_bf = (const uint16_t *)[bo_bf contents];
                const uint16_t *xp_f16 = (const uint16_t *)[bx_f16 contents];
                const uint16_t *sp_f16 = (const uint16_t *)[bs_f16 contents];
                const uint16_t *bp_f16 = (const uint16_t *)[bb_f16 contents];
                const uint16_t *op_f16 = (const uint16_t *)[bo_f16 contents];
                staged64_ok = 1;
                for (uint32_t m = 0; m < st_M && staged64_ok; m++) {
                    for (uint32_t n = 0; n < st_N; n++) {
                        float sc_b = dfm_bf16_to_f32(sp_bf[n]);
                        float bi_b = dfm_bf16_to_f32(bp_bf[n]);
                        float sc_h = dfm_f16_to_f32(sp_f16[n]);
                        float bi_h = dfm_f16_to_f32(bp_f16[n]);
                        float acc_b = 0.0f, acc_h = 0.0f;
                        for (uint32_t k = 0; k < st_K; k++) {
                            uint32_t nib = (n * 13u + k * 7u + (n >> 4) * 3u + 1u) % 15u;
                            float wv_b = dfm_bf16_to_f32(dfm_f32_to_bf16((float)nib * sc_b + bi_b));
                            float wv_h = dfm_f16_to_f32(dfm_f32_to_f16((float)nib * sc_h + bi_h));
                            acc_b += dfm_bf16_to_f32(xp_bf[m * st_K + k]) * wv_b;
                            acc_h += dfm_f16_to_f32(xp_f16[m * st_K + k]) * wv_h;
                        }
                        float got_b = dfm_bf16_to_f32(op_bf[m * st_N + n]);
                        float got_h = dfm_f16_to_f32(op_f16[m * st_N + n]);
                        float tol_b = fmaxf(0.0625f, fabsf(acc_b) * 0.01f);
                        float tol_h = fmaxf(0.015625f, fabsf(acc_h) * 0.002f);
                        if (!isfinite(got_b) || fabsf(got_b - acc_b) > tol_b ||
                            !isfinite(got_h) || fabsf(got_h - acc_h) > tol_h) {
                            staged64_ok = 0;
                            break;
                        }
                    }
                }
            }

            if (can_run_fa) {
                reg32_fa_ok = 1;
                for (int di = 0; di < 2 && reg32_fa_ok; di++) {
                    uint32_t D = fa_dims[di];
                    const uint16_t *vp_bf = (const uint16_t *)[fv_bf[di] contents];
                    const uint16_t *fop_bf = (const uint16_t *)[fo_bf[di] contents];
                    const uint16_t *vp_f16 = (const uint16_t *)[fv_f16[di] contents];
                    const uint16_t *fop_f16 = (const uint16_t *)[fo_f16[di] contents];
                    for (uint32_t r = 0; r < fa_Sq && reg32_fa_ok; r++) {
                        uint32_t ks = (r * 5u + 3u) % fa_Skv;
                        for (uint32_t d = 0; d < D; d++) {
                            float want_b = dfm_bf16_to_f32(vp_bf[ks * D + d]);
                            float got_b = dfm_bf16_to_f32(fop_bf[r * D + d]);
                            float want_h = dfm_f16_to_f32(vp_f16[ks * D + d]);
                            float got_h = dfm_f16_to_f32(fop_f16[r * D + d]);
                            if (!isfinite(got_b) || fabsf(got_b - want_b) > 0.01f ||
                                !isfinite(got_h) || fabsf(got_h - want_h) > 0.01f) {
                                reg32_fa_ok = 0;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

disable_failed:
    if (!staged64_ok) {
        for (uint32_t k = DFM_M4_K_QMM_W4_NAX_STAGED64_BF16;
             k <= DFM_M4_K_QMM_W4_NAX_STAGED64_F16_INPLACE;
             k++) {
            if (ctx->psos[k] != NULL) {
                CFRelease(ctx->psos[k]);
                ctx->psos[k] = NULL;
            }
        }
    }
    if (!reg32_fa_ok) {
        for (uint32_t k = DFM_M4_K_FLASH_PREFILL_D64_BF16;
             k <= DFM_M4_K_FLASH_PREFILL_D128_F16;
             k++) {
            if (ctx->psos[k] != NULL) {
                CFRelease(ctx->psos[k]);
                ctx->psos[k] = NULL;
            }
        }
    }
    ctx->staged_w4_ok = staged64_ok;
    ctx->prefill_nax_ok = reg32_fa_ok;
    ctx->fast_nax_ok = (staged64_ok && reg32_fa_ok) ? 1 : 0;
}

DfmM4Ctx *dfm_m4_ctx_create(
    const char *expected_device_name,
    DfmM4Counters *counters,
    char *err_reason,
    size_t err_reason_cap
) {
    if (err_reason && err_reason_cap > 0) err_reason[0] = '\0';
    @autoreleasepool {
        if (dfm_m4_env_disabled()) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "disabled via DFM_METAL4=0");
            }
            return NULL;
        }
        id<MTLDevice> dev = nil;
        int apple10 = 0;
        uint64_t lib_bytes = 0;
        char reason[128] = {0};
        if (!dfm_m4_probe_device_caps(&dev, reason, sizeof(reason), &apple10, &lib_bytes) || dev == nil) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "%s", reason);
            }
            return NULL;
        }
        const char *dev_name_c = (dev.name != nil) ? dev.name.UTF8String : "";
        if (expected_device_name != NULL && expected_device_name[0] != '\0') {
            if (strcmp(dev_name_c, expected_device_name) != 0) {
                if (err_reason && err_reason_cap > 0) {
                    snprintf(err_reason, err_reason_cap, "Metal device name mismatch");
                }
                return NULL;
            }
        }
        unsigned long lib_sz = 0;
        const uint8_t *lib_ptr = dfm_m4_find_embedded_metallib(&lib_sz);
        if (lib_ptr == NULL || lib_sz == 0) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "embedded metallib missing");
            }
            return NULL;
        }
        dispatch_data_t data = dispatch_data_create(
            lib_ptr, (size_t)lib_sz, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT
        );
        if (data == nil) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "dispatch_data_create failed");
            }
            return NULL;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithData:data error:&err];
        if (lib == nil) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "newLibraryWithData failed: %s",
                         err != nil ? err.localizedDescription.UTF8String : "unknown");
            }
            return NULL;
        }
        id<MTLBuffer> null_buf = [dev newBufferWithLength:DFM_M4_NULL_BUF_BYTES
                                                  options:MTLResourceStorageModeShared];
        if (null_buf == nil) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "null scratch buffer allocation failed");
            }
            return NULL;
        }
        memset([null_buf contents], 0, DFM_M4_NULL_BUF_BYTES);

        DfmM4Ctx *ctx = (DfmM4Ctx *)calloc(1, sizeof(DfmM4Ctx));
        if (!ctx) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "out of memory");
            }
            return NULL;
        }
        ctx->device = (void *)CFBridgingRetain(dev);
        ctx->library = (void *)CFBridgingRetain(lib);
        ctx->null_buf = (void *)CFBridgingRetain(null_buf);
        ctx->metallib_bytes = (uint64_t)lib_sz;
        ctx->counters = counters;
        snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", dev_name_c);

        for (uint32_t i = 0; i < DFM_M4_KERNEL_COUNT; i++) {
            NSString *fnName = [NSString stringWithUTF8String:kKernelNames[i]];
            id<MTLFunction> fn = (fnName != nil) ? [lib newFunctionWithName:fnName] : nil;
            if (fn == nil) {
                if (err_reason && err_reason_cap > 0) {
                    snprintf(err_reason, err_reason_cap, "missing shader function: %s", kKernelNames[i]);
                }
                dfm_m4_ctx_destroy(ctx);
                return NULL;
            }
            NSError *psoErr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&psoErr];
            if (pso == nil) {
                if (err_reason && err_reason_cap > 0) {
                    snprintf(err_reason, err_reason_cap, "pipeline creation failed (%s): %s",
                             kKernelNames[i],
                             psoErr != nil ? psoErr.localizedDescription.UTF8String : "unknown");
                }
                dfm_m4_ctx_destroy(ctx);
                return NULL;
            }
            ctx->psos[i] = (void *)CFBridgingRetain(pso);
            NSUInteger max_t = [pso maxTotalThreadsPerThreadgroup];
            ctx->max_tg_threads[i] = (max_t > 1024u) ? 1024u : (uint32_t)max_t;
        }

        dfm_m4_run_lane_self_test(ctx, dev);
        if (err_reason && err_reason_cap > 0) {
            const char *st_msg = "ready";
            if (!ctx->staged_w4_ok && !ctx->prefill_nax_ok) {
                st_msg = "ready (generic NAX fallback)";
            } else if (!ctx->staged_w4_ok) {
                st_msg = "ready (staged W4 disabled)";
            } else if (!ctx->prefill_nax_ok) {
                st_msg = "ready (prefill NAX disabled)";
            }
            snprintf(err_reason, err_reason_cap, "%s", st_msg);
        }
        return ctx;
    }
}

int dfm_m4_ctx_fast_nax_ok(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->fast_nax_ok : 0;
}

int dfm_m4_ctx_staged_w4_ok(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->staged_w4_ok : 0;
}

int dfm_m4_ctx_prefill_nax_ok(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->prefill_nax_ok : 0;
}

void dfm_m4_ctx_destroy(DfmM4Ctx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        for (uint32_t i = 0; i < DFM_M4_KERNEL_COUNT; i++) {
            if (ctx->psos[i] != NULL) {
                CFRelease(ctx->psos[i]);
                ctx->psos[i] = NULL;
            }
        }
        if (ctx->null_buf != NULL) {
            CFRelease(ctx->null_buf);
            ctx->null_buf = NULL;
        }
        if (ctx->library != NULL) {
            CFRelease(ctx->library);
            ctx->library = NULL;
        }
        if (ctx->device != NULL) {
            CFRelease(ctx->device);
            ctx->device = NULL;
        }
        free(ctx);
    }
}

void *dfm_m4_wrap_host(DfmM4Ctx *ctx, void *ptr, size_t length) {
    if (!ctx || !ctx->device || !ptr || length == 0) {
        return NULL;
    }
    @autoreleasepool {
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                                   length:length
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        if (buf == nil) {
            return NULL;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

void dfm_m4_unwrap_buf(void *mtl_buf) {
    if (mtl_buf == NULL || mtl_buf == DFM_M4_NOWRAP) {
        return;
    }
    @autoreleasepool {
        CFRelease(mtl_buf);
    }
}

void *dfm_m4_alloc_buf(DfmM4Ctx *ctx, size_t length) {
    if (!ctx || !ctx->device || length == 0) {
        return NULL;
    }
    @autoreleasepool {
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = [dev newBufferWithLength:length
                                             options:MTLResourceStorageModeShared];
        if (buf == nil) {
            return NULL;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

DfmM4Stream *dfm_m4_stream_create(DfmM4Ctx *ctx) {
    if (!ctx || !ctx->device) {
        return NULL;
    }
    @autoreleasepool {
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            return NULL;
        }
        DfmM4Stream *st = (DfmM4Stream *)calloc(1, sizeof(DfmM4Stream));
        if (!st) {
            return NULL;
        }
        st->ctx = ctx;
        st->queue = (void *)CFBridgingRetain(q);
        return st;
    }
}

static void dfm_m4_wait_oldest_inflight(DfmM4Stream *st) {
    if (st->inflight_count == 0) return;
    uint32_t idx = st->inflight_head;
    void *cb_ptr = st->inflight[idx];
    uint64_t cb_min_seq = st->inflight_min_seq[idx];
    uint64_t cb_max_seq = st->inflight_max_seq[idx];
    st->inflight[idx] = NULL;
    st->inflight_min_seq[idx] = 0;
    st->inflight_max_seq[idx] = 0;
    st->inflight_head = (idx + 1u) % DFM_M4_RING_CAP;
    st->inflight_count--;
    if (cb_ptr != NULL) {
        __unsafe_unretained id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        [cb waitUntilCompleted];
        if (cb_max_seq > st->last_retired_seq) {
            st->last_retired_seq = cb_max_seq;
        }
        if ([cb status] == MTLCommandBufferStatusError) {
            uint64_t fseq = (cb_min_seq > 0) ? cb_min_seq : 1u;
            if (st->first_failed_seq == 0 || fseq < st->first_failed_seq) {
                st->first_failed_seq = fseq;
            }
        } else {
            if (st->first_failed_seq == 0 && cb_max_seq > st->last_valid_seq) {
                st->last_valid_seq = cb_max_seq;
            }
            CFTimeInterval t_start = [cb GPUStartTime];
            CFTimeInterval t_end = [cb GPUEndTime];
            if (t_end > t_start && t_start > 0.0 && st->ctx && st->ctx->counters) {
                uint64_t ns = (uint64_t)((t_end - t_start) * 1.0e9);
                atomic_fetch_add_explicit(&st->ctx->counters->gpu_time_ns, ns, memory_order_relaxed);
            }
        }
        CFRelease(cb_ptr);
    }
}

int32_t dfm_m4_stream_flush(DfmM4Stream *st, uint64_t *out_completed_seq) {
    if (out_completed_seq) *out_completed_seq = 0;
    if (!st) return DFM_M4_OK;
    @autoreleasepool {
        if (st->open_enc != NULL) {
            __unsafe_unretained id<MTLComputeCommandEncoder> enc =
                (__bridge id<MTLComputeCommandEncoder>)st->open_enc;
            [enc endEncoding];
            CFRelease(st->open_enc);
            st->open_enc = NULL;
        }
        if (st->open_cb != NULL) {
            while (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                dfm_m4_wait_oldest_inflight(st);
            }
            __unsafe_unretained id<MTLCommandBuffer> cb =
                (__bridge id<MTLCommandBuffer>)st->open_cb;
            [cb commit];
            uint32_t slot = (st->inflight_head + st->inflight_count) % DFM_M4_RING_CAP;
            st->inflight[slot] = st->open_cb;
            st->inflight_min_seq[slot] = st->open_min_seq;
            st->inflight_max_seq[slot] = st->open_max_seq;
            st->inflight_count++;
            st->open_cb = NULL;
            st->open_dispatches = 0;
            st->open_min_seq = 0;
            st->open_max_seq = 0;
            if (st->ctx && st->ctx->counters) {
                atomic_fetch_add_explicit(&st->ctx->counters->cb_commit_count, 1, memory_order_relaxed);
            }
        }
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return (st->first_failed_seq != 0) ? DFM_M4_E_GPU : DFM_M4_OK;
    }
}

int32_t dfm_m4_stream_wait_seq(
    DfmM4Stream *st,
    uint64_t target_seq,
    uint64_t *out_completed_seq,
    int *out_all_idle
) {
    if (out_completed_seq) *out_completed_seq = 0;
    if (out_all_idle) *out_all_idle = 1;
    if (!st) return DFM_M4_OK;
    @autoreleasepool {
        if (target_seq == 0) {
            int32_t rc = dfm_m4_stream_sync(st, out_completed_seq);
            if (out_all_idle) {
                *out_all_idle = (st->open_cb == NULL && st->inflight_count == 0 && st->first_failed_seq == 0) ? 1 : 0;
            }
            return rc;
        }

        if (st->last_retired_seq < target_seq) {
            uint64_t max_inflight_seq = st->last_retired_seq;
            for (uint32_t i = 0; i < st->inflight_count; i++) {
                uint32_t slot = (st->inflight_head + i) % DFM_M4_RING_CAP;
                if (st->inflight_max_seq[slot] > max_inflight_seq) {
                    max_inflight_seq = st->inflight_max_seq[slot];
                }
            }
            if (max_inflight_seq < target_seq && st->open_cb != NULL) {
                (void)dfm_m4_stream_flush(st, NULL);
            }
            while (st->inflight_count > 0 && st->last_retired_seq < target_seq) {
                dfm_m4_wait_oldest_inflight(st);
            }
        }

        if (st->inflight_count == 0) {
            st->inflight_head = 0;
        }
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        /* Never clear first_failed_seq and never report all_idle when poisoned. */
        int poisoned = (st->first_failed_seq != 0 && target_seq >= st->first_failed_seq);
        if (out_all_idle) {
            *out_all_idle = (!poisoned && st->first_failed_seq == 0 &&
                             st->open_cb == NULL && st->inflight_count == 0) ? 1 : 0;
        }
        return poisoned ? DFM_M4_E_GPU : DFM_M4_OK;
    }
}

int32_t dfm_m4_stream_sync(DfmM4Stream *st, uint64_t *out_completed_seq) {
    if (out_completed_seq) *out_completed_seq = 0;
    if (!st) return DFM_M4_OK;
    @autoreleasepool {
        (void)dfm_m4_stream_flush(st, NULL);
        while (st->inflight_count > 0) {
            dfm_m4_wait_oldest_inflight(st);
        }
        st->inflight_head = 0;
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return (st->first_failed_seq != 0) ? DFM_M4_E_GPU : DFM_M4_OK;
    }
}

uint64_t dfm_m4_stream_retired_seq(const DfmM4Stream *st) {
    return st ? st->last_retired_seq : 0u;
}

int32_t dfm_m4_stream_reset(DfmM4Stream *st, uint64_t reset_seq) {
    if (!st || !st->ctx || !st->ctx->device) {
        return DFM_M4_E_BOUNDS;
    }
    @autoreleasepool {
        (void)dfm_m4_stream_flush(st, NULL);
        while (st->inflight_count > 0) {
            dfm_m4_wait_oldest_inflight(st);
        }
        st->inflight_head = 0;
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)st->ctx->device;
        id<MTLCommandQueue> new_q = [dev newCommandQueue];
        if (new_q == nil) {
            return DFM_M4_E_ENCODE;
        }
        if (st->queue != NULL) {
            CFRelease(st->queue);
        }
        st->queue = (void *)CFBridgingRetain(new_q);
        st->first_failed_seq = 0u;
        if (reset_seq > st->last_retired_seq) st->last_retired_seq = reset_seq;
        if (reset_seq > st->last_valid_seq) st->last_valid_seq = reset_seq;
        return DFM_M4_OK;
    }
}

void dfm_m4_stream_destroy(DfmM4Stream *st) {
    if (!st) return;
    @autoreleasepool {
        (void)dfm_m4_stream_sync(st, NULL);
        if (st->queue != NULL) {
            CFRelease(st->queue);
            st->queue = NULL;
        }
        free(st);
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
    memset(out_read_bytes, 0, sizeof(uint64_t) * DFM_M4_MAX_ARGS);
    memset(out_write_bytes, 0, sizeof(uint64_t) * DFM_M4_MAX_ARGS);

    if (meta->family != M4_FAM_QMM_W4_STAGED64) {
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
        case M4_FAM_QMM_W4_GEMV_G64: {
            M4QmmParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.group_size != 32u && p.group_size != 64u && p.group_size != 128u) return DFM_M4_E_BOUNDS;
            if (p.has_bias > 1u || p.epilogue > 2u || p.M == 0u || p.N == 0u) return DFM_M4_E_BOUNDS;
            if (meta->is_inplace && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 2u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) return DFM_M4_E_BOUNDS;
            int is_w8 = (meta->family == M4_FAM_QMM_W8_GEMV || meta->family == M4_FAM_QMM_W8_NAX);
            uint32_t k_pack_div = is_w8 ? 4u : 8u;
            uint32_t k_align = is_w8 ? 16u : 32u;
            if (p.K > 0u && ((p.K % p.group_size) != 0u || (p.K % k_align) != 0u)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->family == M4_FAM_QMM_W4_GEMV_G64) {
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, 2u);
                if (tg_total != 64u || p.M != 1u || p.K == 0u || p.group_size != 64u ||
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
                if (p.N < 64u || p.K == 0u || p.group_size != 64u || !p.has_bias ||
                    (p.N % 64u) != 0u || (p.K % 64u) != 0u ||
                    p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t gx_need = p.N / 64u;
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
            if (p.total_elems == 0u || p.op > 5u) return DFM_M4_E_BOUNDS;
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
            if (p.total_elems == 0u || p.op > 9u) return DFM_M4_E_BOUNDS;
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
                            base_meta->family == M4_FAM_QMM_W4_GEMV_G64) &&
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

static int32_t dfm_m4_validate_plan_internal(
    const DfmM4Ctx *ctx,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    uint32_t *out_active_cmds,
    DfmM4PlanHdr *out_hdr
) {
    if (!ctx || !plan_data || plan_len < sizeof(DfmM4PlanHdr)) {
        return DFM_M4_E_BOUNDS;
    }

    DfmM4PlanHdr hdr;
    memcpy(&hdr, plan_data, sizeof(hdr));
    if (hdr.magic != DFM_M4_PLAN_MAGIC ||
        hdr.plan_abi != DFM_M4_PLAN_ABI ||
        hdr.ncmd > DFM_M4_MAX_CMDS ||
        (hdr.flags & ~DFM_M4_PLAN_FLAG_FLUSH) != 0u) {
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

    const uint8_t *cmd_bytes = plan_data + sizeof(DfmM4PlanHdr);
    uint32_t active_cmds = 0;
    int32_t rc = DFM_M4_OK;

    for (uint32_t ci = 0; ci < hdr.ncmd; ci++) {
        DfmM4Cmd cmd;
        memcpy(&cmd, cmd_bytes + (size_t)ci * sizeof(DfmM4Cmd), sizeof(cmd));

        if (cmd.kernel_id >= DFM_M4_KERNEL_COUNT) {
            rc = DFM_M4_E_BOUNDS;
            break;
        }
        if (ctx->psos[cmd.kernel_id] == NULL) {
            rc = DFM_M4_E_UNSUPPORTED;
            break;
        }
        M4KernelMeta base_meta = dfm_m4_kernel_meta(cmd.kernel_id);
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

        DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
        for (uint8_t a = 0; a < cmd.nargs; a++) {
            rc = dfm_m4_resolve_arg(
                ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, &eff_scratch, &rargs[a]
            );
            if (rc != DFM_M4_OK) {
                break;
            }
        }
        if (rc != DFM_M4_OK) break;

        DfmM4ResolvedArg orig_rargs[DFM_M4_MAX_ARGS];
        memcpy(orig_rargs, rargs, (size_t)cmd.nargs * sizeof(DfmM4ResolvedArg));

        uint16_t eff_kernel = cmd.kernel_id;
        int skip = 0;
        uint8_t inpl_src_arg = 0xFFu;
        rc = dfm_m4_prepare_cmd_bindings(ctx, &cmd, &base_meta, rargs, &eff_kernel, &skip, &inpl_src_arg);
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
        uint64_t tg_total = (uint64_t)cmd.tg[0] * (uint64_t)cmd.tg[1] * (uint64_t)cmd.tg[2];
        if (tg_total > (uint64_t)max_tpg) {
            rc = DFM_M4_E_BOUNDS;
            break;
        }

        M4KernelMeta eff_meta = dfm_m4_kernel_meta(eff_kernel);
        uint16_t eff_rmask = 0u;
        uint16_t eff_wmask = 0u;
        uint16_t full_wmask = 0u;
        uint64_t read_bytes[DFM_M4_MAX_ARGS];
        uint64_t write_bytes[DFM_M4_MAX_ARGS];
        rc = dfm_m4_validate_kernel_params(
            &eff_meta, &cmd, tg_total, rargs,
            &eff_rmask, &eff_wmask, &full_wmask, read_bytes, write_bytes
        );
        if (rc != DFM_M4_OK) break;

        /* Enforce authoritative read/write roles: never allow writing to SPACE_IN or SPACE_NULL. */
        for (uint8_t a = 0; a < cmd.nargs; a++) {
            int is_write = ((eff_wmask & (uint16_t)(1u << a)) != 0u);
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
        for (uint8_t a = 0; a < cmd.nargs; a++) {
            for (uint8_t b = a + 1u; b < cmd.nargs; b++) {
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
        if (inpl_src_arg != 0xFFu &&
            cmd.alias_b < cmd.nargs &&
            (eff_rmask & (uint16_t)(1u << cmd.alias_b)) != 0u &&
            read_bytes[cmd.alias_b] > 0u &&
            orig_rargs[inpl_src_arg].space == DFM_M4_SPACE_IN &&
            in_overwritten[orig_rargs[inpl_src_arg].slot]) {
            rc = DFM_M4_E_UNSUPPORTED;
            break;
        }
        for (uint8_t a = 0; a < cmd.nargs; a++) {
            if ((eff_rmask & (uint16_t)(1u << a)) == 0u || read_bytes[a] == 0u) continue;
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
                if (!dfm_m4_add_u64(rargs[a].rel_offset, read_bytes[a], &r_end) ||
                    !dfm_m4_rset_covers(&scr_init, rargs[a].rel_offset, r_end)) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
            }
        }
        if (rc != DFM_M4_OK) break;

        /* Record writes: taint any physically aliased inputs and advance output/scratch coverage. */
        for (uint8_t a = 0; a < cmd.nargs; a++) {
            if ((eff_wmask & (uint16_t)(1u << a)) == 0u) continue;
            if (rargs[a].space == DFM_M4_SPACE_OUT && n_aliased_in > 0u) {
                for (uint32_t ai = 0; ai < n_aliased_in; ai++) {
                    uint32_t k = aliased_in[ai];
                    if (!in_overwritten[k] && dfm_m4_binding_overlaps_arg(&inputs[k], &rargs[a])) {
                        in_overwritten[k] = 1u;
                    }
                }
            }
            if ((full_wmask & (uint16_t)(1u << a)) != 0u) {
                if (rargs[a].space == DFM_M4_SPACE_OUT &&
                    rargs[a].rel_offset == 0u &&
                    write_bytes[a] == outputs[rargs[a].slot].logical_len) {
                    out_defined[rargs[a].slot] = 1u;
                    out_readable[rargs[a].slot] = 1u;
                } else if (rargs[a].space == DFM_M4_SPACE_SCRATCH && write_bytes[a] > 0u) {
                    uint64_t w_end = 0;
                    if (!dfm_m4_add_u64(rargs[a].rel_offset, write_bytes[a], &w_end) ||
                        !dfm_m4_rset_add(&scr_init, rargs[a].rel_offset, w_end)) {
                        rc = DFM_M4_E_ENCODE;
                        break;
                    }
                }
            }
        }
        if (rc != DFM_M4_OK) break;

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
    }
    return rc;
}

int32_t dfm_m4_validate_plan(
    const DfmM4Ctx *ctx,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch
) {
    return dfm_m4_validate_plan_internal(
        ctx, plan_data, plan_len, inputs, num_inputs, outputs, num_outputs, scratch, NULL, NULL
    );
}

int32_t dfm_m4_stream_exec(
    DfmM4Stream *st,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    uint64_t exec_seq,
    int do_sync,
    int *out_did_encode,
    uint64_t *out_completed_seq
) {
    if (out_did_encode) *out_did_encode = 0;
    if (out_completed_seq) *out_completed_seq = st ? st->last_valid_seq : 0u;
    if (!st || !st->ctx) {
        return DFM_M4_E_BOUNDS;
    }

    uint64_t enc_t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t wait_ns = 0;

    DfmM4Ctx *ctx = st->ctx;
    DfmM4PlanHdr hdr;
    uint32_t active_cmds = 0;

    /*
     * Pass 1: Pre-encode validation of ALL commands, shader access footprints, and output coverage.
     * Any UNSUPPORTED or BOUNDS error aborts cleanly with ZERO Metal state mutated.
     */
    int32_t vrc = dfm_m4_validate_plan_internal(
        ctx, plan_data, plan_len, inputs, num_inputs, outputs, num_outputs, scratch,
        &active_cmds, &hdr
    );
    if (vrc != DFM_M4_OK) {
        return vrc;
    }

    /* Refuse new work on a stream that already suffered a fatal GPU fault (before encoding). */
    if (st->first_failed_seq != 0u) {
        return DFM_M4_E_GPU;
    }

    const uint8_t *cmd_bytes = plan_data + sizeof(DfmM4PlanHdr);

    /*
     * Pass 2: Encode validated commands into the stream's persistent serial encoder.
     */
    @autoreleasepool {
        if (active_cmds == 0) {
            if (out_did_encode) *out_did_encode = 1;
            if (ctx->counters) {
                atomic_fetch_add_explicit(&ctx->counters->exec_count, 1, memory_order_relaxed);
            }
            if (st->open_cb != NULL) {
                if (st->open_min_seq == 0 || exec_seq < st->open_min_seq) st->open_min_seq = exec_seq;
                if (exec_seq > st->open_max_seq) st->open_max_seq = exec_seq;
            } else if (st->inflight_count > 0) {
                uint32_t last_slot = (st->inflight_head + st->inflight_count - 1u) % DFM_M4_RING_CAP;
                if (exec_seq > st->inflight_max_seq[last_slot]) {
                    st->inflight_max_seq[last_slot] = exec_seq;
                }
            } else if (st->first_failed_seq == 0) {
                if (exec_seq > st->last_retired_seq) st->last_retired_seq = exec_seq;
                if (exec_seq > st->last_valid_seq) st->last_valid_seq = exec_seq;
            }
            if (do_sync) {
                return dfm_m4_stream_sync(st, out_completed_seq);
            }
            if ((hdr.flags & DFM_M4_PLAN_FLAG_FLUSH) != 0) {
                return dfm_m4_stream_flush(st, out_completed_seq);
            }
            if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
            return DFM_M4_OK;
        }

        if (st->open_cb != NULL &&
            st->open_dispatches > 0 &&
            st->open_dispatches + active_cmds > DFM_M4_MAX_DISPATCHES_PER_CB) {
            uint64_t wt0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            int32_t frc = dfm_m4_stream_flush(st, out_completed_seq);
            uint64_t wt1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (wt1 > wt0) wait_ns += (wt1 - wt0);
            if (frc != DFM_M4_OK) {
                return frc;
            }
        }

        if (st->open_cb == NULL) {
            if (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                uint64_t wt0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                while (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                    dfm_m4_wait_oldest_inflight(st);
                }
                uint64_t wt1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                if (wt1 > wt0) wait_ns += (wt1 - wt0);
                if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
            }
            if (st->first_failed_seq != 0u) {
                return DFM_M4_E_GPU;
            }
            __unsafe_unretained id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (cb == nil) {
                return DFM_M4_E_ENCODE;
            }
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            if (enc == nil) {
                return DFM_M4_E_ENCODE;
            }
            st->open_cb = (void *)CFBridgingRetain(cb);
            st->open_enc = (void *)CFBridgingRetain(enc);
            st->open_dispatches = 0;
            st->open_min_seq = 0;
            st->open_max_seq = 0;
        }

        /* Point of no return: encoder is open and commands for this job are being encoded. */
        if (out_did_encode) *out_did_encode = 1;

        __unsafe_unretained id<MTLComputeCommandEncoder> enc =
            (__bridge id<MTLComputeCommandEncoder>)st->open_enc;
        void *last_pso_ptr = NULL;

        for (uint32_t ci = 0; ci < hdr.ncmd; ci++) {
            DfmM4Cmd cmd;
            memcpy(&cmd, cmd_bytes + (size_t)ci * sizeof(DfmM4Cmd), sizeof(cmd));

            DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
            for (uint8_t a = 0; a < cmd.nargs; a++) {
                (void)dfm_m4_resolve_arg(
                    ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, scratch, &rargs[a]
                );
            }

            M4KernelMeta base_meta = dfm_m4_kernel_meta(cmd.kernel_id);
            uint16_t eff_kernel = cmd.kernel_id;
            int skip = 0;
            (void)dfm_m4_prepare_cmd_bindings(ctx, &cmd, &base_meta, rargs, &eff_kernel, &skip, NULL);
            if (skip) continue;

            void *pso_ptr = ctx->psos[eff_kernel];
            if (pso_ptr != last_pso_ptr) {
                __unsafe_unretained id<MTLComputePipelineState> pso =
                    (__bridge id<MTLComputePipelineState>)pso_ptr;
                [enc setComputePipelineState:pso];
                last_pso_ptr = pso_ptr;
            }
            for (uint8_t a = 0; a < cmd.nargs; a++) {
                __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)rargs[a].mtl_buf;
                [enc setBuffer:buf offset:(NSUInteger)rargs[a].abs_offset atIndex:(NSUInteger)a];
            }
            if (cmd.params_len > 0) {
                [enc setBytes:cmd.params length:(NSUInteger)cmd.params_len atIndex:(NSUInteger)cmd.nargs];
            }
            [enc dispatchThreadgroups:MTLSizeMake(cmd.grid[0], cmd.grid[1], cmd.grid[2])
                threadsPerThreadgroup:MTLSizeMake(cmd.tg[0], cmd.tg[1], cmd.tg[2])];
            st->open_dispatches++;
        }

        if (st->open_min_seq == 0 || exec_seq < st->open_min_seq) {
            st->open_min_seq = exec_seq;
        }
        if (exec_seq > st->open_max_seq) {
            st->open_max_seq = exec_seq;
        }
        if (ctx->counters) {
            atomic_fetch_add_explicit(&ctx->counters->exec_count, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->counters->dispatch_count, (uint64_t)active_cmds, memory_order_relaxed);
            uint64_t enc_t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (enc_t1 > enc_t0 + wait_ns) {
                atomic_fetch_add_explicit(&ctx->counters->host_encode_ns, (enc_t1 - enc_t0) - wait_ns, memory_order_relaxed);
            }
        }

        if (do_sync) {
            return dfm_m4_stream_sync(st, out_completed_seq);
        }
        if ((hdr.flags & DFM_M4_PLAN_FLAG_FLUSH) != 0 ||
            st->open_dispatches >= DFM_M4_MAX_DISPATCHES_PER_CB) {
            return dfm_m4_stream_flush(st, out_completed_seq);
        }
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return DFM_M4_OK;
    }
}
