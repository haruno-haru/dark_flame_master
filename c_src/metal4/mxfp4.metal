#include "dfm_m4_common.h"

/* =========================================================================
 * OCP MXFP4 (fp4_e2m1 + UE8M0 group_size=32) Safe Split-Scale Kernels
 *
 * Shift-only unscaled FP4 E2M1 -> half2 unpack produces exact 2^-14 * fp4_e2m1
 * for all 16 nibble codes (preserving FP16 subnormals +-0.5 and -0.0).
 * Branch-free split-scale UE8M0 applies two normal FP32 powers of two with
 * reassociation disabled so all 4,096 (fp4, UE8M0) pairs avoid exponent
 * overflow and sign-bit wraparound across sc in [0..255].
 * ========================================================================= */

static inline half2 dfm_mxfp4_lo2_h2(uint byte_lo) {
    uint u = (byte_lo & 0x0000000Fu) | ((byte_lo & 0x000000F0u) << 12);
    uint h = ((u & 0x00070007u) << 9) | ((u & 0x00080008u) << 12);
    return as_type<half2>(h);
}

static inline float4 dfm_mxfp4_unpack4_unscaled(uint half_word) {
    half2 h01 = dfm_mxfp4_lo2_h2(half_word);
    half2 h23 = dfm_mxfp4_lo2_h2(half_word >> 8);
    return float4(float2(h01), float2(h23));
}

static inline void dfm_mxfp4_split_scale(uchar sc, thread float &s1, thread float &s2) {
    uint u = uint(sc);
    uint half_u = u >> 1;
    uint e1 = half_u + 64u;
    uint e2 = (u - half_u) + 77u;
    s1 = as_type<float>((u == 255u) ? 0x7FC00000u : (e1 << 23));
    s2 = as_type<float>(e2 << 23);
}

static inline float4 dfm_mxfp4_scale4(float4 v, float s1, float s2) {
    #pragma clang fp reassociate(off)
    float4 t = v * s1;
    return t * s2;
}

static inline float dfm_mxfp4_scale1(float v, float s1, float s2) {
    #pragma clang fp reassociate(off)
    float t = v * s1;
    return t * s2;
}

/* =========================================================================
 * Decode GEMV: Safe Split-Scale Shift-Only MXFP4 (M <= 8, optimized M <= 4)
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_qmm_mxfp4_gemv_impl(
    const device T *x,
    const device uint *w_packed,
    const device uchar *scales,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint epilogue = INPLACE ? 2u : p.epilogue;

    uint r0 = tgid_x * 4u + sid;
    if (r0 >= N || M == 0u) return;

    if (K == 0u) {
        if (lid == 0u) {
            for (uint m = 0u; m < M; m++) {
                ulong o_idx = ulong(m) * N + r0;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = T(v);
            }
        }
        return;
    }

    uint k_words = K >> 3;
    uint num_groups = K >> 5;
    const device uint4 *w4_r = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * k_words);
    const device uchar *s_r = scales + ulong(r0) * num_groups;

    if (M == 1u) {
        float acc = 0.0f;
        if constexpr (!is_same_v<T, float>) {
            if ((ulong(x) & 7ul) == 0ul) {
                using Vec4 = vec<T, 4>;
                const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
                for (uint g = lid; g < num_groups; g += 32u) {
                    uint4 wd = w4_r[g];
                    float s1, s2;
                    dfm_mxfp4_split_scale(s_r[g], s1, s2);
                    uint xb = g << 3;
                    float4 d = float4(x4[xb + 0u]) * dfm_mxfp4_unpack4_unscaled(wd.x);
                    d = fma(float4(x4[xb + 1u]), dfm_mxfp4_unpack4_unscaled(wd.x >> 16), d);
                    d = fma(float4(x4[xb + 2u]), dfm_mxfp4_unpack4_unscaled(wd.y), d);
                    d = fma(float4(x4[xb + 3u]), dfm_mxfp4_unpack4_unscaled(wd.y >> 16), d);
                    d = fma(float4(x4[xb + 4u]), dfm_mxfp4_unpack4_unscaled(wd.z), d);
                    d = fma(float4(x4[xb + 5u]), dfm_mxfp4_unpack4_unscaled(wd.z >> 16), d);
                    d = fma(float4(x4[xb + 6u]), dfm_mxfp4_unpack4_unscaled(wd.w), d);
                    d = fma(float4(x4[xb + 7u]), dfm_mxfp4_unpack4_unscaled(wd.w >> 16), d);
                    float dg = (d.x + d.y) + (d.z + d.w);
                    acc += dfm_mxfp4_scale1(dg, s1, s2);
                }
            } else {
                for (uint g = lid; g < num_groups; g += 32u) {
                    uint4 wd = w4_r[g];
                    float s1, s2;
                    dfm_mxfp4_split_scale(s_r[g], s1, s2);
                    uint kb = g << 5;
                    float4 d = float4(x[kb + 0], x[kb + 1], x[kb + 2], x[kb + 3]) * dfm_mxfp4_unpack4_unscaled(wd.x);
                    d = fma(float4(x[kb + 4], x[kb + 5], x[kb + 6], x[kb + 7]), dfm_mxfp4_unpack4_unscaled(wd.x >> 16), d);
                    d = fma(float4(x[kb + 8], x[kb + 9], x[kb + 10], x[kb + 11]), dfm_mxfp4_unpack4_unscaled(wd.y), d);
                    d = fma(float4(x[kb + 12], x[kb + 13], x[kb + 14], x[kb + 15]), dfm_mxfp4_unpack4_unscaled(wd.y >> 16), d);
                    d = fma(float4(x[kb + 16], x[kb + 17], x[kb + 18], x[kb + 19]), dfm_mxfp4_unpack4_unscaled(wd.z), d);
                    d = fma(float4(x[kb + 20], x[kb + 21], x[kb + 22], x[kb + 23]), dfm_mxfp4_unpack4_unscaled(wd.z >> 16), d);
                    d = fma(float4(x[kb + 24], x[kb + 25], x[kb + 26], x[kb + 27]), dfm_mxfp4_unpack4_unscaled(wd.w), d);
                    d = fma(float4(x[kb + 28], x[kb + 29], x[kb + 30], x[kb + 31]), dfm_mxfp4_unpack4_unscaled(wd.w >> 16), d);
                    float dg = (d.x + d.y) + (d.z + d.w);
                    acc += dfm_mxfp4_scale1(dg, s1, s2);
                }
            }
        } else {
            for (uint g = lid; g < num_groups; g += 32u) {
                uint4 wd = w4_r[g];
                float s1, s2;
                dfm_mxfp4_split_scale(s_r[g], s1, s2);
                uint kb = g << 5;
                float4 d = float4(x[kb + 0], x[kb + 1], x[kb + 2], x[kb + 3]) * dfm_mxfp4_unpack4_unscaled(wd.x);
                d = fma(float4(x[kb + 4], x[kb + 5], x[kb + 6], x[kb + 7]), dfm_mxfp4_unpack4_unscaled(wd.x >> 16), d);
                d = fma(float4(x[kb + 8], x[kb + 9], x[kb + 10], x[kb + 11]), dfm_mxfp4_unpack4_unscaled(wd.y), d);
                d = fma(float4(x[kb + 12], x[kb + 13], x[kb + 14], x[kb + 15]), dfm_mxfp4_unpack4_unscaled(wd.y >> 16), d);
                d = fma(float4(x[kb + 16], x[kb + 17], x[kb + 18], x[kb + 19]), dfm_mxfp4_unpack4_unscaled(wd.z), d);
                d = fma(float4(x[kb + 20], x[kb + 21], x[kb + 22], x[kb + 23]), dfm_mxfp4_unpack4_unscaled(wd.z >> 16), d);
                d = fma(float4(x[kb + 24], x[kb + 25], x[kb + 26], x[kb + 27]), dfm_mxfp4_unpack4_unscaled(wd.w), d);
                d = fma(float4(x[kb + 28], x[kb + 29], x[kb + 30], x[kb + 31]), dfm_mxfp4_unpack4_unscaled(wd.w >> 16), d);
                float dg = (d.x + d.y) + (d.z + d.w);
                acc += dfm_mxfp4_scale1(dg, s1, s2);
            }
        }
        float v = simd_sum(acc);
        if (lid == 0u) {
            if constexpr (INPLACE) v += float(out[r0]);
            else if (epilogue == 1u) v += float(res[r0]);
            out[r0] = T(v);
        }
        return;
    }

    /* Multi-row decode (M = 2..8): amortize weight & scale loads across all M rows. */
    float acc[8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 8u; m++) acc[m] = 0.0f;

    bool x_aligned8 = (!is_same_v<T, float>) && ((ulong(x) & 7ul) == 0ul);
    for (uint g = lid; g < num_groups; g += 32u) {
        uint4 wd = w4_r[g];
        float s1, s2;
        dfm_mxfp4_split_scale(s_r[g], s1, s2);
        float4 w0 = dfm_mxfp4_unpack4_unscaled(wd.x);
        float4 w1 = dfm_mxfp4_unpack4_unscaled(wd.x >> 16);
        float4 w2 = dfm_mxfp4_unpack4_unscaled(wd.y);
        float4 w3 = dfm_mxfp4_unpack4_unscaled(wd.y >> 16);
        float4 w4 = dfm_mxfp4_unpack4_unscaled(wd.z);
        float4 w5 = dfm_mxfp4_unpack4_unscaled(wd.z >> 16);
        float4 w6 = dfm_mxfp4_unpack4_unscaled(wd.w);
        float4 w7 = dfm_mxfp4_unpack4_unscaled(wd.w >> 16);

        if constexpr (!is_same_v<T, float>) {
            if (x_aligned8) {
                using Vec4 = vec<T, 4>;
                uint xb = g << 3;
                uint row_v4 = K >> 2;
                const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
                for (uint m = 0u; m < M; m++) {
                    const device Vec4 *xm = x4 + ulong(m) * row_v4 + xb;
                    float4 d = float4(xm[0]) * w0;
                    d = fma(float4(xm[1]), w1, d);
                    d = fma(float4(xm[2]), w2, d);
                    d = fma(float4(xm[3]), w3, d);
                    d = fma(float4(xm[4]), w4, d);
                    d = fma(float4(xm[5]), w5, d);
                    d = fma(float4(xm[6]), w6, d);
                    d = fma(float4(xm[7]), w7, d);
                    acc[m] += dfm_mxfp4_scale1((d.x + d.y) + (d.z + d.w), s1, s2);
                }
            } else {
                uint kb = g << 5;
                for (uint m = 0u; m < M; m++) {
                    const device T *xm = x + ulong(m) * K + kb;
                    float4 d = float4(xm[0], xm[1], xm[2], xm[3]) * w0;
                    d = fma(float4(xm[4], xm[5], xm[6], xm[7]), w1, d);
                    d = fma(float4(xm[8], xm[9], xm[10], xm[11]), w2, d);
                    d = fma(float4(xm[12], xm[13], xm[14], xm[15]), w3, d);
                    d = fma(float4(xm[16], xm[17], xm[18], xm[19]), w4, d);
                    d = fma(float4(xm[20], xm[21], xm[22], xm[23]), w5, d);
                    d = fma(float4(xm[24], xm[25], xm[26], xm[27]), w6, d);
                    d = fma(float4(xm[28], xm[29], xm[30], xm[31]), w7, d);
                    acc[m] += dfm_mxfp4_scale1((d.x + d.y) + (d.z + d.w), s1, s2);
                }
            }
        } else {
            uint kb = g << 5;
            for (uint m = 0u; m < M; m++) {
                const device float *xm = x + ulong(m) * K + kb;
                float4 d = float4(xm[0], xm[1], xm[2], xm[3]) * w0;
                d = fma(float4(xm[4], xm[5], xm[6], xm[7]), w1, d);
                d = fma(float4(xm[8], xm[9], xm[10], xm[11]), w2, d);
                d = fma(float4(xm[12], xm[13], xm[14], xm[15]), w3, d);
                d = fma(float4(xm[16], xm[17], xm[18], xm[19]), w4, d);
                d = fma(float4(xm[20], xm[21], xm[22], xm[23]), w5, d);
                d = fma(float4(xm[24], xm[25], xm[26], xm[27]), w6, d);
                d = fma(float4(xm[28], xm[29], xm[30], xm[31]), w7, d);
                acc[m] += dfm_mxfp4_scale1((d.x + d.y) + (d.z + d.w), s1, s2);
            }
        }
    }

    for (uint m = 0u; m < M; m++) {
        float v = simd_sum(acc[m]);
        if (lid == 0u) {
            ulong o_idx = ulong(m) * N + r0;
            if constexpr (INPLACE) v += float(out[o_idx]);
            else if (epilogue == 1u) v += float(res[o_idx]);
            out[o_idx] = T(v);
        }
    }
}

#define DEFINE_QMM_MXFP4_GEMV_PAIR(SFX, T)                                                \
kernel void dfm_m4_qmm_mxfp4_gemv_##SFX(                                                  \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device uchar *s [[buffer(2)]],                                                  \
    const device T *res [[buffer(3)]],                                                    \
    device T *out [[buffer(4)]],                                                          \
    constant QmmParams &p [[buffer(5)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_mxfp4_gemv_impl<T, false>(x, w, s, res, out, p, tgid_x, sid, lid);            \
}                                                                                         \
kernel void dfm_m4_qmm_mxfp4_gemv_##SFX##_inplace(                                        \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device uchar *s [[buffer(2)]],                                                  \
    const device T *res [[buffer(3)]],                                                    \
    device T *out [[buffer(4)]],                                                          \
    constant QmmParams &p [[buffer(5)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_mxfp4_gemv_impl<T, true>(x, w, s, res, out, p, tgid_x, sid, lid);             \
}

DEFINE_QMM_MXFP4_GEMV_PAIR(bf16, bfloat)
DEFINE_QMM_MXFP4_GEMV_PAIR(f16,  half)
DEFINE_QMM_MXFP4_GEMV_PAIR(f32,  float)

/* =========================================================================
 * Prefill NAX matmul2d: Safe Split-Scale Shift-Only MXFP4
 *   - bfloat: covers full UE8M0 [0..254] + NaN without staging overflow
 *   - half:   fast NAX when tile scales in [104..140], exact FP32 K-tile fallback otherwise
 *   - float:  32x32 NAX tile, covers full UE8M0 [0..255]
 * ========================================================================= */

template <typename T, int BM, int BN, bool INPLACE>
static void dfm_qmm_mxfp4_nax_impl(
    const device T *x,
    const device uint *w_packed,
    const device uchar *scales,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    threadgroup T *smem_b,
    threadgroup uint *smem_ovf,
    uint2 tgid,
    uint tid,
    uint sid,
    uint lid
) {
    constexpr int BK = 32;
    constexpr int B_STRIDE = BK + 8;
    constexpr int SG_M = 2;
    constexpr int SG_N = 2;
    constexpr int SG_ROWS = BM / SG_M;
    constexpr int SG_COLS = BN / SG_N;

    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    if (M == 0u || N == 0u) return;

    uint tiles_m = (M + uint(BM) - 1u) / uint(BM);
    uint tiles_n = (N + uint(BN) - 1u) / uint(BN);
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;

    uint2 swiz = dfm_swizzle_tile_2d(tgid, tiles_m, tiles_n, uint(BM));
    uint m0 = swiz.y * uint(BM);
    uint n0 = swiz.x * uint(BN);
    if (m0 >= M || n0 >= N) return;

    uint epilogue = INPLACE ? 2u : p.epilogue;
    if (K == 0u) {
        uint total = uint(BM) * uint(BN);
        for (uint idx = tid; idx < total; idx += 128u) {
            uint r = m0 + (idx / uint(BN));
            uint c = n0 + (idx % uint(BN));
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = T(v);
            }
        }
        return;
    }

    uint sg_m = sid / uint(SG_N);
    uint sg_n = sid % uint(SG_N);
    int sg_m_off = int(m0) + int(sg_m) * SG_ROWS;

    constexpr auto desc = matmul2d_descriptor(
        SG_ROWS, SG_COLS, BK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;

    auto A_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(x), dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto B_smem = tensor<threadgroup T, extents<int32_t, B_STRIDE, BN>, tensor_inline>(
        smem_b, extents<int32_t, B_STRIDE, BN>()
    );
    auto A_proto = A_dev.slice(0, sg_m_off);
    auto B_sg = B_smem.template slice<BK, SG_COLS>(0, int(sg_n) * SG_COLS);
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_proto), decltype(B_sg), float>();

    for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            c_coop[i] = 0.0f;
        }
    }

    uint num_groups = K >> 5;
    uint k_words = K >> 3;
    constexpr uint ELEMS_PER_T = uint((BN * BK) / 128);
    constexpr uint T_PER_ROW = uint(BK / ELEMS_PER_T);
    uint lr = tid / T_PER_ROW;
    uint lc = (tid % T_PER_ROW) * ELEMS_PER_T;

    for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
        uint g_idx = k0 >> 5;
        uint gn = n0 + lr;
        uint gk = k0 + lc;
        threadgroup T *dst_row = smem_b + lr * uint(B_STRIDE) + lc;

        bool local_ovf = false;
        if (gn < N && gk < K) {
            uchar sc_u8 = scales[ulong(gn) * num_groups + g_idx];
            if constexpr (is_same_v<T, half>) {
                if (sc_u8 < 104u || sc_u8 > 140u) {
                    local_ovf = true;
                }
            }
            if (!local_ovf) {
                float s1, s2;
                dfm_mxfp4_split_scale(sc_u8, s1, s2);
                const device uint *wp = w_packed + ulong(gn) * k_words + (gk >> 3);
                if constexpr (ELEMS_PER_T == 16u && !is_same_v<T, float>) {
                    using Vec4 = vec<T, 4>;
                    uint w0 = wp[0];
                    uint w1 = wp[1];
                    threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row);
                    dst4[0] = Vec4(dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w0), s1, s2));
                    dst4[1] = Vec4(dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w0 >> 16), s1, s2));
                    dst4[2] = Vec4(dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w1), s1, s2));
                    dst4[3] = Vec4(dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w1 >> 16), s1, s2));
                } else {
                    constexpr uint NW = ELEMS_PER_T / 8u;
                    for (uint wi = 0u; wi < NW; wi++) {
                        uint w = wp[wi];
                        float4 f0 = dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w), s1, s2);
                        float4 f1 = dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w >> 16), s1, s2);
                        dst_row[wi * 8u + 0u] = T(f0.x);
                        dst_row[wi * 8u + 1u] = T(f0.y);
                        dst_row[wi * 8u + 2u] = T(f0.z);
                        dst_row[wi * 8u + 3u] = T(f0.w);
                        dst_row[wi * 8u + 4u] = T(f1.x);
                        dst_row[wi * 8u + 5u] = T(f1.y);
                        dst_row[wi * 8u + 6u] = T(f1.z);
                        dst_row[wi * 8u + 7u] = T(f1.w);
                    }
                }
            }
        } else {
            for (uint e = 0u; e < ELEMS_PER_T; e++) dst_row[e] = T(0.0f);
        }

        if constexpr (is_same_v<T, half>) {
            bool sg_ovf = simd_any(local_ovf);
            if (lid == 0u) {
                smem_ovf[sid] = sg_ovf ? 1u : 0u;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (is_same_v<T, half>) {
            uint any_ovf = (smem_ovf[0] | smem_ovf[1]) | (smem_ovf[2] | smem_ovf[3]);
            if (__builtin_expect(any_ovf != 0u, 0)) {
                /* Exact FP32 fallback for K-tiles with extreme UE8M0 outside half range. */
                for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) {
                        auto idx = c_coop.get_multidimensional_index(i);
                        uint r = uint(sg_m_off) + uint(idx[1]);
                        uint c = n0 + sg_n * uint(SG_COLS) + uint(idx[0]);
                        if (r < M && c < N) {
                            const device uint4 *w4_c = reinterpret_cast<const device uint4 *>(
                                w_packed + ulong(c) * k_words + (k0 >> 3)
                            );
                            uint4 wd = w4_c[0];
                            float s1, s2;
                            dfm_mxfp4_split_scale(scales[ulong(c) * num_groups + g_idx], s1, s2);
                            const device T *xr = x + ulong(r) * K + k0;
                            float4 d = float4(xr[0], xr[1], xr[2], xr[3]) * dfm_mxfp4_unpack4_unscaled(wd.x);
                            d = fma(float4(xr[4], xr[5], xr[6], xr[7]), dfm_mxfp4_unpack4_unscaled(wd.x >> 16), d);
                            d = fma(float4(xr[8], xr[9], xr[10], xr[11]), dfm_mxfp4_unpack4_unscaled(wd.y), d);
                            d = fma(float4(xr[12], xr[13], xr[14], xr[15]), dfm_mxfp4_unpack4_unscaled(wd.y >> 16), d);
                            d = fma(float4(xr[16], xr[17], xr[18], xr[19]), dfm_mxfp4_unpack4_unscaled(wd.z), d);
                            d = fma(float4(xr[20], xr[21], xr[22], xr[23]), dfm_mxfp4_unpack4_unscaled(wd.z >> 16), d);
                            d = fma(float4(xr[24], xr[25], xr[26], xr[27]), dfm_mxfp4_unpack4_unscaled(wd.w), d);
                            d = fma(float4(xr[28], xr[29], xr[30], xr[31]), dfm_mxfp4_unpack4_unscaled(wd.w >> 16), d);
                            c_coop[i] += dfm_mxfp4_scale1((d.x + d.y) + (d.z + d.w), s1, s2);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
        }

        auto A_sub = A_dev.template slice<BK, SG_ROWS>(int32_t(k0), sg_m_off);
        op.run(A_sub, B_sg, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint r = uint(sg_m_off) + uint(idx[1]);
            uint c = n0 + sg_n * uint(SG_COLS) + uint(idx[0]);
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = c_coop[i];
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = T(v);
            }
        }
    }
}

#define DEFINE_QMM_MXFP4_NAX_PAIR(SFX, T, BM, BN)                                         \
kernel void dfm_m4_qmm_mxfp4_nax_##SFX(                                                   \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device uchar *s [[buffer(2)]],                                                  \
    const device T *res [[buffer(3)]],                                                    \
    device T *out [[buffer(4)]],                                                          \
    constant QmmParams &p [[buffer(5)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup T smem_b[BN * (32 + 8)];                                                  \
    threadgroup uint smem_ovf[4];                                                         \
    dfm_qmm_mxfp4_nax_impl<T, BM, BN, false>(x, w, s, res, out, p, smem_b, smem_ovf, tgid, tid, sid, lid); \
}                                                                                         \
kernel void dfm_m4_qmm_mxfp4_nax_##SFX##_inplace(                                         \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device uchar *s [[buffer(2)]],                                                  \
    const device T *res [[buffer(3)]],                                                    \
    device T *out [[buffer(4)]],                                                          \
    constant QmmParams &p [[buffer(5)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup T smem_b[BN * (32 + 8)];                                                  \
    threadgroup uint smem_ovf[4];                                                         \
    dfm_qmm_mxfp4_nax_impl<T, BM, BN, true>(x, w, s, res, out, p, smem_b, smem_ovf, tgid, tid, sid, lid);  \
}

DEFINE_QMM_MXFP4_NAX_PAIR(bf16, bfloat, 64, 64)
DEFINE_QMM_MXFP4_NAX_PAIR(f16,  half,   64, 64)
DEFINE_QMM_MXFP4_NAX_PAIR(f32,  float,  32, 32)

/* =========================================================================
 * Bit-Exact MXFP4 Dequantization (16 elements / thread)
 * ========================================================================= */

template <typename T>
static void dfm_quant_dequant_mxfp4_impl(
    const device uint *packed,
    const device uchar *scales,
    device T *dst,
    constant QuantDequantParams &p,
    uint gid
) {
    uint k_chunks = p.k_in >> 4;
    if (gid >= p.rows * k_chunks) return;
    uint row = gid / k_chunks;
    uint c_idx = gid - row * k_chunks;
    uint num_groups = p.k_in >> 5;
    uint g_idx = c_idx >> 1;
    uchar sc_u8 = scales[ulong(row) * num_groups + g_idx];
    float s1, s2;
    dfm_mxfp4_split_scale(sc_u8, s1, s2);

    uint k_words = p.k_in >> 3;
    ulong w_off = ulong(row) * k_words + ulong(c_idx << 1);
    ulong dst_off = ulong(row) * p.k_in + ulong(c_idx << 4);
    uint w0 = packed[w_off];
    uint w1 = packed[w_off + 1ul];

    float4 o0 = dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w0), s1, s2);
    float4 o1 = dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w0 >> 16), s1, s2);
    float4 o2 = dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w1), s1, s2);
    float4 o3 = dfm_mxfp4_scale4(dfm_mxfp4_unpack4_unscaled(w1 >> 16), s1, s2);

    dst[dst_off + 0]  = T(o0.x); dst[dst_off + 1]  = T(o0.y); dst[dst_off + 2]  = T(o0.z); dst[dst_off + 3]  = T(o0.w);
    dst[dst_off + 4]  = T(o1.x); dst[dst_off + 5]  = T(o1.y); dst[dst_off + 6]  = T(o1.z); dst[dst_off + 7]  = T(o1.w);
    dst[dst_off + 8]  = T(o2.x); dst[dst_off + 9]  = T(o2.y); dst[dst_off + 10] = T(o2.z); dst[dst_off + 11] = T(o2.w);
    dst[dst_off + 12] = T(o3.x); dst[dst_off + 13] = T(o3.y); dst[dst_off + 14] = T(o3.z); dst[dst_off + 15] = T(o3.w);
}

#define DEFINE_QUANT_DEQUANT_MXFP4(SFX, T)                                                \
kernel void dfm_m4_quant_dequant_mxfp4_##SFX(                                             \
    const device uint *packed [[buffer(0)]],                                              \
    const device uchar *scales [[buffer(1)]],                                             \
    device T *dst [[buffer(2)]],                                                          \
    constant QuantDequantParams &p [[buffer(3)]],                                         \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_quant_dequant_mxfp4_impl<T>(packed, scales, dst, p, gid);                         \
}

DEFINE_QUANT_DEQUANT_MXFP4(bf16, bfloat)
DEFINE_QUANT_DEQUANT_MXFP4(f16,  half)
DEFINE_QUANT_DEQUANT_MXFP4(f32,  float)

/* =========================================================================
 * Block-32 Normalized Walsh-Hadamard Transform (H_32 / sqrt(32))
 * 5-stage register-only simd_shuffle_xor butterfly (0 B threadgroup memory).
 * ========================================================================= */

static inline float dfm_hadamard32_lane(float v, uint lid) {
    float p;
    p = simd_shuffle_xor(v, 1u);  v = ((lid & 1u)  == 0u) ? (v + p) : (p - v);
    p = simd_shuffle_xor(v, 2u);  v = ((lid & 2u)  == 0u) ? (v + p) : (p - v);
    p = simd_shuffle_xor(v, 4u);  v = ((lid & 4u)  == 0u) ? (v + p) : (p - v);
    p = simd_shuffle_xor(v, 8u);  v = ((lid & 8u)  == 0u) ? (v + p) : (p - v);
    p = simd_shuffle_xor(v, 16u); v = ((lid & 16u) == 0u) ? (v + p) : (p - v);
    return v * 0.1767766952966368811f;
}

template <typename T, bool INPLACE>
static inline void dfm_hadamard32_impl(
    const device T *x,
    device T *out,
    constant Hadamard32Params &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    uint blk = tgid_x * 4u + sid;
    if (blk >= p.num_blocks) return;
    ulong idx = (ulong(blk) << 5) + lid;
    float v = INPLACE ? float(out[idx]) : float(x[idx]);
    v = dfm_hadamard32_lane(v, lid);
    out[idx] = T(v);
}

#define DEFINE_HADAMARD32_PAIR(SFX, T)                                                    \
kernel void dfm_m4_hadamard32_##SFX(                                                      \
    const device T *x [[buffer(0)]],                                                      \
    device T *out [[buffer(1)]],                                                          \
    constant Hadamard32Params &p [[buffer(2)]],                                           \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_hadamard32_impl<T, false>(x, out, p, tgid_x, sid, lid);                           \
}                                                                                         \
kernel void dfm_m4_hadamard32_##SFX##_inplace(                                            \
    const device T *x [[buffer(0)]],                                                      \
    device T *out [[buffer(1)]],                                                          \
    constant Hadamard32Params &p [[buffer(2)]],                                           \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_hadamard32_impl<T, true>(x, out, p, tgid_x, sid, lid);                            \
}

DEFINE_HADAMARD32_PAIR(bf16, bfloat)
DEFINE_HADAMARD32_PAIR(f16,  half)
DEFINE_HADAMARD32_PAIR(f32,  float)
