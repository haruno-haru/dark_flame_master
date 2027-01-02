#include "dfm_m4_common.h"

/* =========================================================================
 * Group A2: W4 & W8 Quantized Prefill NAX matmul2d
 * ========================================================================= */

template <typename T, int BM, int BN, int BK, int SG_M, int SG_N, int BITS, bool INPLACE>
static void dfm_qmm_nax_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    threadgroup T *smem_b,
    uint2 tgid,
    uint tid,
    uint sid
) {
    constexpr int B_STRIDE = BK + 8;
    constexpr int SG_ROWS = BM / SG_M;
    constexpr int SG_COLS = BN / SG_N;

    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    if (M == 0u || N == 0u) return;
    /* L2 tile swizzle: group SWIZ N-tiles across all M-tiles so W stays hot in L2 */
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
    int sg_n_off = int(n0) + int(sg_n) * SG_COLS;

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

    bool has_bias = (p.has_bias != 0u);
    uint gs_shift = (p.group_size == 32u) ? 5u : ((p.group_size == 64u) ? 6u : 7u);
    uint num_groups = K >> gs_shift;
    uint k_words = (BITS == 3) ? ((K * 3u) >> 5)
                 : ((BITS == 4) ? (K >> 3)
                 : ((BITS == 6) ? ((K * 6u) >> 5) : (K >> 2)));
    float sub_bias = (BITS == 4) ? (has_bias ? 128.0f : 136.0f) : (has_bias ? 0.0f : 128.0f);

    /* 128 threads cooperatively dequantize BN x BK into smem_b each K-tile */
    constexpr uint ELEMS_PER_T = uint((BN * BK) / 128);
    constexpr uint T_PER_ROW = uint(BK / ELEMS_PER_T);
    uint lr = tid / T_PER_ROW;
    uint lc = (tid % T_PER_ROW) * ELEMS_PER_T;

    for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
        uint gn = n0 + lr;
        uint gk = k0 + lc;
        threadgroup T *dst_row = smem_b + lr * uint(B_STRIDE) + lc;

        if (gn < N && gk < K) {
            if constexpr (BITS == 3) {
                uint g_idx = gk >> gs_shift;
                float sc = float(scales[ulong(gn) * num_groups + g_idx]);
                float bi = has_bias ? float(biases[ulong(gn) * num_groups + g_idx]) : 0.0f;
                const device uint *wp = w_packed + ulong(gn) * k_words + (gk >> 5) * 3u;
                if constexpr (ELEMS_PER_T == 32u && !is_same_v<T, float>) {
                    using Vec4 = vec<T, 4>;
                    uint v0, v1, v2, v3;
                    dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                    threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row);
                    if (has_bias) {
                        dst4[0] = Vec4(fma(dfm_unpack_w3_lo4(v0), sc, bi));
                        dst4[1] = Vec4(fma(dfm_unpack_w3_hi4(v0), sc, bi));
                        dst4[2] = Vec4(fma(dfm_unpack_w3_lo4(v1), sc, bi));
                        dst4[3] = Vec4(fma(dfm_unpack_w3_hi4(v1), sc, bi));
                        dst4[4] = Vec4(fma(dfm_unpack_w3_lo4(v2), sc, bi));
                        dst4[5] = Vec4(fma(dfm_unpack_w3_hi4(v2), sc, bi));
                        dst4[6] = Vec4(fma(dfm_unpack_w3_lo4(v3), sc, bi));
                        dst4[7] = Vec4(fma(dfm_unpack_w3_hi4(v3), sc, bi));
                    } else {
                        dst4[0] = Vec4((dfm_unpack_w3_lo4(v0) - 4.0f) * sc);
                        dst4[1] = Vec4((dfm_unpack_w3_hi4(v0) - 4.0f) * sc);
                        dst4[2] = Vec4((dfm_unpack_w3_lo4(v1) - 4.0f) * sc);
                        dst4[3] = Vec4((dfm_unpack_w3_hi4(v1) - 4.0f) * sc);
                        dst4[4] = Vec4((dfm_unpack_w3_lo4(v2) - 4.0f) * sc);
                        dst4[5] = Vec4((dfm_unpack_w3_hi4(v2) - 4.0f) * sc);
                        dst4[6] = Vec4((dfm_unpack_w3_lo4(v3) - 4.0f) * sc);
                        dst4[7] = Vec4((dfm_unpack_w3_hi4(v3) - 4.0f) * sc);
                    }
                } else {
                    /* ELEMS_PER_T == 16 (f32 BK=32) */
                    uint v0, v1;
                    if ((gk & 16u) == 0u) {
                        uint w0 = wp[0];
                        uint w1 = wp[1];
                        v0 = w0;
                        v1 = (w0 >> 24) | (w1 << 8);
                    } else {
                        uint w1 = wp[1];
                        uint w2 = wp[2];
                        v0 = (w1 >> 16) | (w2 << 16);
                        v1 = w2 >> 8;
                    }
                    float4 q0 = dfm_unpack_w3_lo4(v0);
                    float4 q1 = dfm_unpack_w3_hi4(v0);
                    float4 q2 = dfm_unpack_w3_lo4(v1);
                    float4 q3 = dfm_unpack_w3_hi4(v1);
                    float4 f0 = has_bias ? fma(q0, sc, bi) : ((q0 - 4.0f) * sc);
                    float4 f1 = has_bias ? fma(q1, sc, bi) : ((q1 - 4.0f) * sc);
                    float4 f2 = has_bias ? fma(q2, sc, bi) : ((q2 - 4.0f) * sc);
                    float4 f3 = has_bias ? fma(q3, sc, bi) : ((q3 - 4.0f) * sc);
                    dst_row[0]  = T(f0.x); dst_row[1]  = T(f0.y); dst_row[2]  = T(f0.z); dst_row[3]  = T(f0.w);
                    dst_row[4]  = T(f1.x); dst_row[5]  = T(f1.y); dst_row[6]  = T(f1.z); dst_row[7]  = T(f1.w);
                    dst_row[8]  = T(f2.x); dst_row[9]  = T(f2.y); dst_row[10] = T(f2.z); dst_row[11] = T(f2.w);
                    dst_row[12] = T(f3.x); dst_row[13] = T(f3.y); dst_row[14] = T(f3.z); dst_row[15] = T(f3.w);
                }
            } else if constexpr (BITS == 6) {
                uint g_idx = gk >> gs_shift;
                float sc = float(scales[ulong(gn) * num_groups + g_idx]);
                float bi = has_bias ? float(biases[ulong(gn) * num_groups + g_idx]) : 0.0f;
                const device uint *wp = w_packed + ulong(gn) * k_words + (gk >> 4) * 3u;
                if constexpr (ELEMS_PER_T == 32u && !is_same_v<T, float>) {
                    using Vec4 = vec<T, 4>;
                    uint v0, v1, v2, v3, v4, v5, v6, v7;
                    dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                    dfm_split_3words_to_4x24(wp[3], wp[4], wp[5], v4, v5, v6, v7);
                    threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row);
                    if (has_bias) {
                        dst4[0] = Vec4(fma(dfm_unpack_w6_4(v0), sc, bi));
                        dst4[1] = Vec4(fma(dfm_unpack_w6_4(v1), sc, bi));
                        dst4[2] = Vec4(fma(dfm_unpack_w6_4(v2), sc, bi));
                        dst4[3] = Vec4(fma(dfm_unpack_w6_4(v3), sc, bi));
                        dst4[4] = Vec4(fma(dfm_unpack_w6_4(v4), sc, bi));
                        dst4[5] = Vec4(fma(dfm_unpack_w6_4(v5), sc, bi));
                        dst4[6] = Vec4(fma(dfm_unpack_w6_4(v6), sc, bi));
                        dst4[7] = Vec4(fma(dfm_unpack_w6_4(v7), sc, bi));
                    } else {
                        dst4[0] = Vec4((dfm_unpack_w6_4(v0) - 32.0f) * sc);
                        dst4[1] = Vec4((dfm_unpack_w6_4(v1) - 32.0f) * sc);
                        dst4[2] = Vec4((dfm_unpack_w6_4(v2) - 32.0f) * sc);
                        dst4[3] = Vec4((dfm_unpack_w6_4(v3) - 32.0f) * sc);
                        dst4[4] = Vec4((dfm_unpack_w6_4(v4) - 32.0f) * sc);
                        dst4[5] = Vec4((dfm_unpack_w6_4(v5) - 32.0f) * sc);
                        dst4[6] = Vec4((dfm_unpack_w6_4(v6) - 32.0f) * sc);
                        dst4[7] = Vec4((dfm_unpack_w6_4(v7) - 32.0f) * sc);
                    }
                } else {
                    /* ELEMS_PER_T == 16 (f32 BK=32) */
                    uint v0, v1, v2, v3;
                    dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                    float4 q0 = dfm_unpack_w6_4(v0);
                    float4 q1 = dfm_unpack_w6_4(v1);
                    float4 q2 = dfm_unpack_w6_4(v2);
                    float4 q3 = dfm_unpack_w6_4(v3);
                    float4 f0 = has_bias ? fma(q0, sc, bi) : ((q0 - 32.0f) * sc);
                    float4 f1 = has_bias ? fma(q1, sc, bi) : ((q1 - 32.0f) * sc);
                    float4 f2 = has_bias ? fma(q2, sc, bi) : ((q2 - 32.0f) * sc);
                    float4 f3 = has_bias ? fma(q3, sc, bi) : ((q3 - 32.0f) * sc);
                    dst_row[0]  = T(f0.x); dst_row[1]  = T(f0.y); dst_row[2]  = T(f0.z); dst_row[3]  = T(f0.w);
                    dst_row[4]  = T(f1.x); dst_row[5]  = T(f1.y); dst_row[6]  = T(f1.z); dst_row[7]  = T(f1.w);
                    dst_row[8]  = T(f2.x); dst_row[9]  = T(f2.y); dst_row[10] = T(f2.z); dst_row[11] = T(f2.w);
                    dst_row[12] = T(f3.x); dst_row[13] = T(f3.y); dst_row[14] = T(f3.z); dst_row[15] = T(f3.w);
                }
            } else if constexpr (BITS == 4) {
                uint g_idx = gk >> gs_shift;
                float sc = float(scales[ulong(gn) * num_groups + g_idx]);
                float bi = has_bias ? float(biases[ulong(gn) * num_groups + g_idx]) : 0.0f;
                const device uint *wp = w_packed + ulong(gn) * k_words + (gk >> 3);

                if constexpr (ELEMS_PER_T == 32u && !is_same_v<T, float>) {
                    using Vec4 = vec<T, 4>;
                    if (k0 + uint(BK) <= K) {
                        uint4 wq = *reinterpret_cast<const device uint4 *>(wp);
                        threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row);
                        dst4[0] = Vec4(has_bias ? fma(dfm_unpack_w4_lo4(wq.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wq.x, sub_bias) * sc));
                        dst4[1] = Vec4(has_bias ? fma(dfm_unpack_w4_hi4(wq.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wq.x, sub_bias) * sc));
                        dst4[2] = Vec4(has_bias ? fma(dfm_unpack_w4_lo4(wq.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wq.y, sub_bias) * sc));
                        dst4[3] = Vec4(has_bias ? fma(dfm_unpack_w4_hi4(wq.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wq.y, sub_bias) * sc));
                        dst4[4] = Vec4(has_bias ? fma(dfm_unpack_w4_lo4(wq.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wq.z, sub_bias) * sc));
                        dst4[5] = Vec4(has_bias ? fma(dfm_unpack_w4_hi4(wq.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wq.z, sub_bias) * sc));
                        dst4[6] = Vec4(has_bias ? fma(dfm_unpack_w4_lo4(wq.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wq.w, sub_bias) * sc));
                        dst4[7] = Vec4(has_bias ? fma(dfm_unpack_w4_hi4(wq.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wq.w, sub_bias) * sc));
                    } else {
                        for (uint wi = 0u; wi < 4u; wi++) {
                            uint k_cur = gk + wi * 8u;
                            if (k_cur < K) {
                                uint w = wp[wi];
                                float4 q0 = dfm_unpack_w4_lo4(w, sub_bias);
                                float4 q1 = dfm_unpack_w4_hi4(w, sub_bias);
                                float4 f0 = has_bias ? fma(q0, sc, bi) : (q0 * sc);
                                float4 f1 = has_bias ? fma(q1, sc, bi) : (q1 * sc);
                                threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row + wi * 8u);
                                dst4[0] = Vec4(f0);
                                dst4[1] = Vec4(f1);
                            } else {
                                threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row + wi * 8u);
                                dst4[0] = Vec4(T(0.0f));
                                dst4[1] = Vec4(T(0.0f));
                            }
                        }
                    }
                } else {
                    constexpr uint NW = ELEMS_PER_T / 8u;
                    for (uint wi = 0u; wi < NW; wi++) {
                        uint k_cur = gk + wi * 8u;
                        if (k_cur < K) {
                            uint w = wp[wi];
                            float4 q0 = dfm_unpack_w4_lo4(w, sub_bias);
                            float4 q1 = dfm_unpack_w4_hi4(w, sub_bias);
                            float4 f0 = has_bias ? fma(q0, sc, bi) : (q0 * sc);
                            float4 f1 = has_bias ? fma(q1, sc, bi) : (q1 * sc);
                            dst_row[wi * 8u + 0u] = T(f0.x);
                            dst_row[wi * 8u + 1u] = T(f0.y);
                            dst_row[wi * 8u + 2u] = T(f0.z);
                            dst_row[wi * 8u + 3u] = T(f0.w);
                            dst_row[wi * 8u + 4u] = T(f1.x);
                            dst_row[wi * 8u + 5u] = T(f1.y);
                            dst_row[wi * 8u + 6u] = T(f1.z);
                            dst_row[wi * 8u + 7u] = T(f1.w);
                        } else {
                            for (uint e = 0u; e < 8u; e++) dst_row[wi * 8u + e] = T(0.0f);
                        }
                    }
                }
            } else {
                uint g_idx = gk >> gs_shift;
                float sc = float(scales[ulong(gn) * num_groups + g_idx]);
                float bi = has_bias ? float(biases[ulong(gn) * num_groups + g_idx]) : 0.0f;
                const device uint *wp = w_packed + ulong(gn) * k_words + (gk >> 2);

                if constexpr (ELEMS_PER_T == 32u && !is_same_v<T, float>) {
                    using Vec4 = vec<T, 4>;
                    if (k0 + uint(BK) <= K) {
                        uint4 wq0 = *reinterpret_cast<const device uint4 *>(wp);
                        uint4 wq1 = *reinterpret_cast<const device uint4 *>(wp + 4u);
                        threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row);
                        dst4[0] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq0.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq0.x, sub_bias) * sc));
                        dst4[1] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq0.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq0.y, sub_bias) * sc));
                        dst4[2] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq0.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq0.z, sub_bias) * sc));
                        dst4[3] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq0.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq0.w, sub_bias) * sc));
                        dst4[4] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq1.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq1.x, sub_bias) * sc));
                        dst4[5] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq1.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq1.y, sub_bias) * sc));
                        dst4[6] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq1.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq1.z, sub_bias) * sc));
                        dst4[7] = Vec4(has_bias ? fma(dfm_unpack_w8_4(wq1.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wq1.w, sub_bias) * sc));
                    } else {
                        for (uint wi = 0u; wi < 8u; wi++) {
                            uint k_cur = gk + wi * 4u;
                            threadgroup Vec4 *dst4 = reinterpret_cast<threadgroup Vec4 *>(dst_row + wi * 4u);
                            if (k_cur < K) {
                                float4 q0 = dfm_unpack_w8_4(wp[wi], sub_bias);
                                dst4[0] = Vec4(has_bias ? fma(q0, sc, bi) : (q0 * sc));
                            } else {
                                dst4[0] = Vec4(T(0.0f));
                            }
                        }
                    }
                } else {
                    constexpr uint NW = ELEMS_PER_T / 4u;
                    for (uint wi = 0u; wi < NW; wi++) {
                        uint k_cur = gk + wi * 4u;
                        if (k_cur < K) {
                            uint w = wp[wi];
                            float4 q0 = dfm_unpack_w8_4(w, sub_bias);
                            float4 f0 = has_bias ? fma(q0, sc, bi) : (q0 * sc);
                            dst_row[wi * 4u + 0u] = T(f0.x);
                            dst_row[wi * 4u + 1u] = T(f0.y);
                            dst_row[wi * 4u + 2u] = T(f0.z);
                            dst_row[wi * 4u + 3u] = T(f0.w);
                        } else {
                            for (uint e = 0u; e < 4u; e++) dst_row[wi * 4u + e] = T(0.0f);
                        }
                    }
                }
            }
        } else {
            for (uint e = 0u; e < ELEMS_PER_T; e++) {
                dst_row[e] = T(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto A_sg = A_dev.slice(int32_t(k0), sg_m_off);
        op.run(A_sg, B_sg, c_coop);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint r = uint(sg_m_off + idx[1]);
            uint c = uint(sg_n_off + idx[0]);
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = c_coop[i];
                if constexpr (INPLACE) {
                    v += float(out[o_idx]);
                } else if (epilogue == 1u) {
                    v += float(res[o_idx]);
                }
                out[o_idx] = T(v);
            }
        }
    }
}

#define DEFINE_QMM_NAX_PAIR(NAME, T, BM, BN, BK, SGM, SGN, BITS)                          \
kernel void dfm_m4_qmm_##NAME(                                                            \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]]                                           \
) {                                                                                       \
    threadgroup T smem_b[BN * (BK + 8)];                                                  \
    dfm_qmm_nax_impl<T, BM, BN, BK, SGM, SGN, BITS, false>(x, w, s, b, res, out, p, smem_b, tgid, tid, sid); \
}                                                                                         \
kernel void dfm_m4_qmm_##NAME##_inplace(                                                  \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]]                                           \
) {                                                                                       \
    threadgroup T smem_b[BN * (BK + 8)];                                                  \
    dfm_qmm_nax_impl<T, BM, BN, BK, SGM, SGN, BITS, true>(x, w, s, b, res, out, p, smem_b, tgid, tid, sid);  \
}

DEFINE_QMM_NAX_PAIR(w4_nax_64x64_bf16,  bfloat,  64, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_128x64_bf16, bfloat, 128, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_64x64_f16,   half,    64, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_128x64_f16,  half,   128, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w8_nax_64x64_bf16,  bfloat,  64, 64, 64, 2, 2, 8)
DEFINE_QMM_NAX_PAIR(w8_nax_64x64_f16,   half,    64, 64, 64, 2, 2, 8)
DEFINE_QMM_NAX_PAIR(w4_nax_32x64_f32,   float,   32, 64, 32, 1, 4, 4)
DEFINE_QMM_NAX_PAIR(w8_nax_32x64_f32,   float,   32, 64, 32, 1, 4, 8)
DEFINE_QMM_NAX_PAIR(w3_nax_bf16,        bfloat,  64, 64, 64, 2, 2, 3)
DEFINE_QMM_NAX_PAIR(w3_nax_f16,         half,    64, 64, 64, 2, 2, 3)
DEFINE_QMM_NAX_PAIR(w3_nax_f32,         float,   32, 64, 32, 1, 4, 3)
DEFINE_QMM_NAX_PAIR(w6_nax_bf16,        bfloat,  64, 64, 64, 2, 2, 6)
DEFINE_QMM_NAX_PAIR(w6_nax_f16,         half,    64, 64, 64, 2, 2, 6)
DEFINE_QMM_NAX_PAIR(w6_nax_f32,         float,   32, 64, 32, 1, 4, 6)

/* =========================================================================
 * Register-Decode W4 g64 NAX Helpers (Zero K-Loop SMEM / Barriers)
 * ========================================================================= */
__attribute__((always_inline)) static short2 dfm_nax_16x32_coord(uint lid) {
    short qid = short(lid >> 2);
    short fm = short((qid & 4) | ((lid >> 1) & 3));
    short fn = short(((qid & 2) | (lid & 1)) * 4);
    return short2(fn, fm);
}

template <typename T>
__attribute__((always_inline)) static vec<T, 4> dfm_unpack_w4_subnorm(
    ushort u,
    float sc24,
    float bi_eff
) {
    ushort4 nib = ushort4(u & 0xFu, (u >> 4) & 0xFu, (u >> 8) & 0xFu, u >> 12);
    float4 q = float4(as_type<half4>(nib));
    return vec<T, 4>(fma(q, sc24, bi_eff));
}

template <typename T>
__attribute__((always_inline)) static bool dfm_w4_g64_lane_ovf(bool active, T sc_t, T bi_t, bool has_bias) {
    constexpr float k_max_fin = is_same_v<T, half> ? 65504.0f : 3.38953139e38f;
    float sc_f = float(sc_t);
    float bi_f = has_bias ? float(bi_t) : 0.0f;
    return active && !(fabs(sc_f) * 15.0f + fabs(bi_f) <= k_max_fin && fabs(sc_f) <= 1e30f);
}

/*
 * Transpose a 16x64 W4 block in registers across 32 lanes (1 uint4 per lane).
 * Lane lid with fm = (b4,b2,b1), b3 = (lid>>3)&1, b0 = lid&1 provides:
 *   w: row (fm + 8*b3), K half (b0==0: 0..31, b0==1: 32..63)
 *   sc_t, bi_t (valid on b0==0): group scale and bias for row (fm + 8*b3)
 * Produces row_p[0..1] (4 x ushort nibble quads for s=0..3 at fn=4*(2*b3+b0))
 * and per-row (sc24, bi_eff) for rows fm+{0,8}.
 */
template <typename T>
__attribute__((always_inline)) static void dfm_transpose_w4_16x64_regs(
    uint4 w,
    T sc_t,
    T bi_t,
    bool has_bias,
    uint lid,
    thread uint2 row_p[2],
    thread float sc24[2],
    thread float bi_eff[2]
) {
    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;

    uint sb_mine = uint(as_type<ushort>(sc_t)) | (uint(as_type<ushort>(bi_t)) << 16);
    uint sb_row = simd_shuffle(sb_mine, lid & ~1u);
    uint sb_other = simd_shuffle_xor(sb_row, 8);
    uint sbs[2] = { b3 ? sb_other : sb_row, b3 ? sb_row : sb_other };
    #pragma clang loop unroll(full)
    for (int r = 0; r < 2; r++) {
        float s_r = float(as_type<T>(ushort(sbs[r] & 0xFFFFu)));
        float b_r = has_bias ? float(as_type<T>(ushort(sbs[r] >> 16))) : (-8.0f * s_r);
        sc24[r] = s_r * 0x1p24f;
        bi_eff[r] = b_r;
    }

    uint2 ev = uint2(w.x, w.z);
    uint2 od = uint2(w.y, w.w);
    uint2 send8 = b3 ? ev : od;
    uint2 keep8 = b3 ? od : ev;
    uint2 recv8 = uint2(simd_shuffle_xor(send8.x, 8), simd_shuffle_xor(send8.y, 8));
    uint2 r0 = b3 ? recv8 : keep8;
    uint2 r1 = b3 ? keep8 : recv8;

    uint lo0 = (r0.x & 0xFFFFu) | (r0.y << 16);
    uint hi0 = (r0.x >> 16) | (r0.y & 0xFFFF0000u);
    uint lo1 = (r1.x & 0xFFFFu) | (r1.y << 16);
    uint hi1 = (r1.x >> 16) | (r1.y & 0xFFFF0000u);

    uint send1_0 = b0 ? lo0 : hi0;
    uint send1_1 = b0 ? lo1 : hi1;
    uint recv1_0 = simd_shuffle_xor(send1_0, 1);
    uint recv1_1 = simd_shuffle_xor(send1_1, 1);
    row_p[0] = b0 ? uint2(recv1_0, hi0) : uint2(lo0, recv1_0);
    row_p[1] = b0 ? uint2(recv1_1, hi1) : uint2(lo1, recv1_1);
}

/*
 * Transpose a 32x64 W4 block in registers across 32 lanes (2 uint4 per lane).
 * Lane lid with fm = (b4,b2,b1), q = (b3<<1)|b0 provides row (fm + 8*q), K=0..63.
 * Produces row_p[0..3] and per-row (sc24, bi_eff) for rows fm+{0,8,16,24}.
 */
template <typename T>
__attribute__((always_inline)) static void dfm_transpose_w4_32x64_regs(
    uint4 w0,
    uint4 w1,
    T sc_t,
    T bi_t,
    bool has_bias,
    uint lid,
    thread uint2 row_p[4],
    thread float sc24[4],
    thread float bi_eff[4]
) {
    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;

    uint sb = uint(as_type<ushort>(sc_t)) | (uint(as_type<ushort>(bi_t)) << 16);
    uint sb_p1 = simd_shuffle_xor(sb, 1);
    uint sb_e = b0 ? sb_p1 : sb;
    uint sb_o = b0 ? sb : sb_p1;
    uint sb_e2 = simd_shuffle_xor(sb_e, 8);
    uint sb_o2 = simd_shuffle_xor(sb_o, 8);
    uint sbs[4] = {
        b3 ? sb_e2 : sb_e,
        b3 ? sb_o2 : sb_o,
        b3 ? sb_e : sb_e2,
        b3 ? sb_o : sb_o2
    };
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        float s_r = float(as_type<T>(ushort(sbs[r] & 0xFFFFu)));
        float b_r = has_bias ? float(as_type<T>(ushort(sbs[r] >> 16))) : (-8.0f * s_r);
        sc24[r] = s_r * 0x1p24f;
        bi_eff[r] = b_r;
    }

    uint4 ev = uint4(w0.x, w0.z, w1.x, w1.z);
    uint4 od = uint4(w0.y, w0.w, w1.y, w1.w);
    uint4 send8 = b3 ? ev : od;
    uint4 keep8 = b3 ? od : ev;
    uint4 recv8 = uint4(
        simd_shuffle_xor(send8.x, 8),
        simd_shuffle_xor(send8.y, 8),
        simd_shuffle_xor(send8.z, 8),
        simd_shuffle_xor(send8.w, 8)
    );
    uint4 rA = b3 ? recv8 : keep8;
    uint4 rB = b3 ? keep8 : recv8;

    uint2 loA = uint2((rA.x & 0xFFFFu) | (rA.y << 16), (rA.z & 0xFFFFu) | (rA.w << 16));
    uint2 hiA = uint2((rA.x >> 16) | (rA.y & 0xFFFF0000u), (rA.z >> 16) | (rA.w & 0xFFFF0000u));
    uint2 loB = uint2((rB.x & 0xFFFFu) | (rB.y << 16), (rB.z & 0xFFFFu) | (rB.w << 16));
    uint2 hiB = uint2((rB.x >> 16) | (rB.y & 0xFFFF0000u), (rB.z >> 16) | (rB.w & 0xFFFF0000u));

    uint2 send1A = b0 ? loA : hiA;
    uint2 send1B = b0 ? loB : hiB;
    uint2 keep1A = b0 ? hiA : loA;
    uint2 keep1B = b0 ? hiB : loB;
    uint2 recv1A = uint2(simd_shuffle_xor(send1A.x, 1), simd_shuffle_xor(send1A.y, 1));
    uint2 recv1B = uint2(simd_shuffle_xor(send1B.x, 1), simd_shuffle_xor(send1B.y, 1));
    row_p[0] = b0 ? recv1A : keep1A;
    row_p[1] = b0 ? keep1A : recv1A;
    row_p[2] = b0 ? recv1B : keep1B;
    row_p[3] = b0 ? keep1B : recv1B;
}

template <typename T, int NT>
__attribute__((noinline)) static void dfm_qmm_w4_k64_f32_fallback_sg(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    int r0,
    int r1,
    bool has_r1,
    int sn,
    uint k0,
    int N,
    int K,
    uint k_words,
    uint num_groups,
    bool has_bias,
    short2 sc,
    thread float acc_lo[NT * 4],
    thread float acc_hi[NT * 4]
) {
    const device T *xr0 = x + ulong(r0) * ulong(K) + ulong(k0);
    const device T *xr1 = has_r1 ? (x + ulong(r1) * ulong(K) + ulong(k0)) : xr0;
    ulong g = ulong(k0 >> 6);
    ulong kw_off = ulong(k0 >> 3);
    float sub_bias = has_bias ? 128.0f : 136.0f;
    for (short n = 0; n < NT; n++) {
        int oc_base = sn + int(n) * 16 + int(sc.x);
        for (short c = 0; c < 4; c++) {
            int col = oc_base + int(c);
            if (col < N) {
                ulong col_u = ulong(col);
                float sc_c = float(scales[col_u * ulong(num_groups) + g]);
                float bi_c = has_bias ? float(biases[col_u * ulong(num_groups) + g]) : 0.0f;
                const device uint *wp_c = w_packed + col_u * ulong(k_words) + kw_off;
                float a0 = 0.0f;
                float a1 = 0.0f;
                for (uint wi = 0u; wi < 8u; wi++) {
                    uint raw_w = wp_c[wi];
                    float4 qlo = dfm_unpack_w4_lo4(raw_w, sub_bias);
                    float4 qhi = dfm_unpack_w4_hi4(raw_w, sub_bias);
                    float4 wlo = has_bias ? fma(qlo, sc_c, bi_c) : (qlo * sc_c);
                    float4 whi = has_bias ? fma(qhi, sc_c, bi_c) : (qhi * sc_c);
                    uint bk = wi * 8u;
                    float4 x0_lo = float4(float(xr0[bk + 0u]), float(xr0[bk + 1u]), float(xr0[bk + 2u]), float(xr0[bk + 3u]));
                    float4 x0_hi = float4(float(xr0[bk + 4u]), float(xr0[bk + 5u]), float(xr0[bk + 6u]), float(xr0[bk + 7u]));
                    a0 += dot(x0_lo, wlo) + dot(x0_hi, whi);
                    if (has_r1) {
                        float4 x1_lo = float4(float(xr1[bk + 0u]), float(xr1[bk + 1u]), float(xr1[bk + 2u]), float(xr1[bk + 3u]));
                        float4 x1_hi = float4(float(xr1[bk + 4u]), float(xr1[bk + 5u]), float(xr1[bk + 6u]), float(xr1[bk + 7u]));
                        a1 += dot(x1_lo, wlo) + dot(x1_hi, whi);
                    }
                }
                acc_lo[n * 4 + c] += a0;
                if (has_r1) acc_hi[n * 4 + c] += a1;
            }
        }
    }
}

template <typename T, int NT, bool INPLACE>
__attribute__((always_inline)) static void dfm_qmm_w4_reg_store_epilogue(
    const device T *res,
    device T *out,
    int M,
    int N,
    int base_m,
    int sn,
    uint epilogue,
    short2 sc,
    const thread float v_lo[NT * 4],
    const thread float v_hi[NT * 4]
) {
    using Vec4 = vec<T, 4>;
    int or0 = base_m + int(sc.y);
    int or1 = or0 + 8;
    #pragma clang loop unroll(full)
    for (short n = 0; n < NT; n++) {
        int oc = sn + int(n) * 16 + int(sc.x);
        if (oc < N) {
            if (or0 < M) {
                ulong o0 = ulong(or0) * ulong(N) + ulong(oc);
                float4 v0 = float4(v_lo[n * 4 + 0], v_lo[n * 4 + 1], v_lo[n * 4 + 2], v_lo[n * 4 + 3]);
                bool v4_ok = (oc + 4 <= N) && ((ulong(out + o0) & 7ul) == 0ul) &&
                             (INPLACE || epilogue != 1u || ((ulong(res + o0) & 7ul) == 0ul));
                if (v4_ok) {
                    if constexpr (INPLACE) v0 += float4(*reinterpret_cast<const device Vec4 *>(out + o0));
                    else if (epilogue == 1u) v0 += float4(*reinterpret_cast<const device Vec4 *>(res + o0));
                    *reinterpret_cast<device Vec4 *>(out + o0) = Vec4(v0);
                } else {
                    for (int c = 0; c < 4 && oc + c < N; c++) {
                        float v = v0[c];
                        if constexpr (INPLACE) v += float(out[o0 + uint(c)]);
                        else if (epilogue == 1u) v += float(res[o0 + uint(c)]);
                        out[o0 + uint(c)] = T(v);
                    }
                }
            }
            if (or1 < M) {
                ulong o1 = ulong(or1) * ulong(N) + ulong(oc);
                float4 v1 = float4(v_hi[n * 4 + 0], v_hi[n * 4 + 1], v_hi[n * 4 + 2], v_hi[n * 4 + 3]);
                bool v4_ok = (oc + 4 <= N) && ((ulong(out + o1) & 7ul) == 0ul) &&
                             (INPLACE || epilogue != 1u || ((ulong(res + o1) & 7ul) == 0ul));
                if (v4_ok) {
                    if constexpr (INPLACE) v1 += float4(*reinterpret_cast<const device Vec4 *>(out + o1));
                    else if (epilogue == 1u) v1 += float4(*reinterpret_cast<const device Vec4 *>(res + o1));
                    *reinterpret_cast<device Vec4 *>(out + o1) = Vec4(v1);
                } else {
                    for (int c = 0; c < 4 && oc + c < N; c++) {
                        float v = v1[c];
                        if constexpr (INPLACE) v += float(out[o1 + uint(c)]);
                        else if (epilogue == 1u) v += float(res[o1 + uint(c)]);
                        out[o1 + uint(c)] = T(v);
                    }
                }
            }
        }
    }
}

/* Small-M (M <= 16) register-decode W4 g64 NAX: BN=16, 4-way K split on 16x16x32. */
template <typename T, bool INPLACE>
static void dfm_qmm_w4_reg_bn16_k4(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    threadgroup float *sm_red,
    uint2 tgid,
    uint sid,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    int m0 = int(tgid.y) * 16;
    int sn = int(tgid.x) * 16;
    if (m0 >= M || sn >= N) return;

    uint num_groups = uint(K >> 6);
    uint k_words = uint(K >> 3);
    bool has_bias = (p.has_bias != 0u);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    short2 sc = dfm_nax_16x32_coord(lid);
    bool has_r1 = (m0 + 8 < M);
    int r0 = min(m0 + int(sc.y), M - 1);
    int r1 = min(m0 + int(sc.y) + 8, M - 1);
    const device T *x0 = x + ulong(r0) * ulong(K) + uint(sc.x);
    const device T *x1 = x + ulong(r1) * ulong(K) + uint(sc.x);

    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;
    int gn_i = sn + int(sc.y) + int(b3 * 8u);
    bool gn_ok = (gn_i < N);
    ulong gn = ulong(gn_ok ? gn_i : 0);
    const device uint4 *w_row = reinterpret_cast<const device uint4 *>(w_packed + gn * ulong(k_words));
    const device T *s_row = scales + gn * ulong(num_groups);
    const device T *b_row = has_bias ? (biases + gn * ulong(num_groups)) : s_row;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto ct_c = op.template get_destination_cooperative_tensor<
        decltype(op.template get_left_input_cooperative_tensor<T, T, float>()),
        decltype(op.template get_right_input_cooperative_tensor<T, T, float>()),
        float
    >();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) ct_c[i] = 0.0f;

    if (sid < num_groups) {
        uint4 w_cur = uint4(0u);
        T sc_cur = T(0.0f), bi_cur = T(0.0f);
        if (gn_ok) {
            w_cur = w_row[sid * 2u + b0];
            if (b0 == 0u) {
                sc_cur = s_row[sid];
                bi_cur = has_bias ? b_row[sid] : T(0.0f);
            }
        }
        for (uint g = sid; g < num_groups; g += 4u) {
            uint k0 = g << 6;
            bool row_ovf = dfm_w4_g64_lane_ovf<T>((b0 == 0u) && gn_ok, sc_cur, bi_cur, has_bias);
            bool any_ovf = (simd_or(uint(row_ovf)) != 0u);
            if (__builtin_expect(any_ovf, 0)) {
                float d0[4], d1[4];
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) { d0[c] = ct_c[c]; d1[c] = ct_c[4 + c]; }
                dfm_qmm_w4_k64_f32_fallback_sg<T, 1>(
                    x, w_packed, scales, biases, r0, r1, has_r1, sn, k0,
                    N, K, k_words, num_groups, has_bias, sc, d0, d1
                );
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) { ct_c[c] = d0[c]; ct_c[4 + c] = d1[c]; }
                uint ng = g + 4u;
                if (ng < num_groups && gn_ok) {
                    w_cur = w_row[ng * 2u + b0];
                    if (b0 == 0u) {
                        sc_cur = s_row[ng];
                        bi_cur = has_bias ? b_row[ng] : T(0.0f);
                    }
                }
            } else {
                uint2 rp[2];
                float sc24[2], bi_eff[2];
                dfm_transpose_w4_16x64_regs<T>(w_cur, sc_cur, bi_cur, has_bias, lid, rp, sc24, bi_eff);

                uint ng = g + 4u;
                if (ng < num_groups && gn_ok) {
                    w_cur = w_row[ng * 2u + b0];
                    if (b0 == 0u) {
                        sc_cur = s_row[ng];
                        bi_cur = has_bias ? b_row[ng] : T(0.0f);
                    }
                }

                #pragma clang loop unroll(full)
                for (short h = 0; h < 2; h++) {
                    uint kh = k0 + uint(h * 32);
                    Vec4 a00 = *reinterpret_cast<const device Vec4 *>(x0 + kh);
                    Vec4 a01 = has_r1 ? *reinterpret_cast<const device Vec4 *>(x1 + kh) : Vec4(T(0.0f));
                    Vec4 a10 = *reinterpret_cast<const device Vec4 *>(x0 + kh + 16u);
                    Vec4 a11 = has_r1 ? *reinterpret_cast<const device Vec4 *>(x1 + kh + 16u) : Vec4(T(0.0f));
                    auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        ct_a[c] = a00[c]; ct_a[4 + c] = a01[c];
                        ct_a[8 + c] = a10[c]; ct_a[12 + c] = a11[c];
                    }

                    uint w0h = (h == 0) ? rp[0].x : rp[0].y;
                    uint w1h = (h == 0) ? rp[1].x : rp[1].y;
                    Vec4 b00 = dfm_unpack_w4_subnorm<T>(ushort(w0h),       sc24[0], bi_eff[0]);
                    Vec4 b01 = dfm_unpack_w4_subnorm<T>(ushort(w1h),       sc24[1], bi_eff[1]);
                    Vec4 b10 = dfm_unpack_w4_subnorm<T>(ushort(w0h >> 16), sc24[0], bi_eff[0]);
                    Vec4 b11 = dfm_unpack_w4_subnorm<T>(ushort(w1h >> 16), sc24[1], bi_eff[1]);
                    auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        ct_b[c] = b00[c]; ct_b[4 + c] = b01[c];
                        ct_b[8 + c] = b10[c]; ct_b[12 + c] = b11[c];
                    }
                    op.run(ct_a, ct_b, ct_c);
                }
            }
        }
    }

    threadgroup float *my_slot = sm_red + (sid * 32u + lid) * 8u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) my_slot[i] = ct_c[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid != 0u) return;
    threadgroup float *s1 = sm_red + (1u * 32u + lid) * 8u;
    threadgroup float *s2 = sm_red + (2u * 32u + lid) * 8u;
    threadgroup float *s3 = sm_red + (3u * 32u + lid) * 8u;
    float v_lo[4], v_hi[4];
    #pragma clang loop unroll(full)
    for (short c = 0; c < 4; c++) {
        v_lo[c] = ct_c[c] + s1[c] + s2[c] + s3[c];
        v_hi[c] = ct_c[4 + c] + s1[4 + c] + s2[4 + c] + s3[4 + c];
    }
    dfm_qmm_w4_reg_store_epilogue<T, 1, INPLACE>(res, out, M, N, m0, sn, epilogue, sc, v_lo, v_hi);
}

/* Small-M (M <= 32) register-decode W4 g64 NAX: BN=32, 4-way K (M<=16) or 2x2 (17<=M<=32) on 16x32x16. */
template <typename T, bool INPLACE>
static void dfm_qmm_w4_reg_bn32_k4(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    threadgroup float *sm_red,
    uint2 tgid,
    uint sid,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    int m0 = int(tgid.y) * 32;
    int sn = int(tgid.x) * 32;
    if (m0 >= M || sn >= N) return;

    int tile_rows = min(32, M - m0);
    uint num_groups = uint(K >> 6);
    uint k_words = uint(K >> 3);
    bool has_bias = (p.has_bias != 0u);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    bool k4_mode = (tile_rows <= 16);
    uint sg_m = k4_mode ? 0u : (sid >> 1);
    uint sg_k = k4_mode ? sid : (sid & 1u);
    uint k_ways = k4_mode ? 4u : 2u;

    int sm = m0 + int(sg_m) * 16;
    short2 sc = dfm_nax_16x32_coord(lid);
    bool has_r1 = (sm + 8 < M);
    int r0 = min(sm + int(sc.y), M - 1);
    int r1 = min(sm + int(sc.y) + 8, M - 1);
    const device T *x0 = x + ulong(r0) * ulong(K) + uint(sc.x);
    const device T *x1 = x + ulong(r1) * ulong(K) + uint(sc.x);

    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;
    int gn_i = sn + int(sc.y) + int(((b3 << 1) | b0) * 8u);
    bool gn_ok = (gn_i < N);
    ulong gn = ulong(gn_ok ? gn_i : 0);
    const device uint4 *w_row = reinterpret_cast<const device uint4 *>(w_packed + gn * ulong(k_words));
    const device T *s_row = scales + gn * ulong(num_groups);
    const device T *b_row = has_bias ? (biases + gn * ulong(num_groups)) : s_row;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto ct_c = op.template get_destination_cooperative_tensor<
        decltype(op.template get_left_input_cooperative_tensor<T, T, float>()),
        decltype(op.template get_right_input_cooperative_tensor<T, T, float>()),
        float
    >();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; i++) ct_c[i] = 0.0f;

    if (sm < M && sg_k < num_groups) {
        uint4 w0_cur = uint4(0u), w1_cur = uint4(0u);
        T sc_cur = T(0.0f), bi_cur = T(0.0f);
        if (gn_ok) {
            w0_cur = w_row[sg_k * 2u + 0u];
            w1_cur = w_row[sg_k * 2u + 1u];
            sc_cur = s_row[sg_k];
            bi_cur = has_bias ? b_row[sg_k] : T(0.0f);
        }
        for (uint g = sg_k; g < num_groups; g += k_ways) {
            uint k0 = g << 6;
            bool row_ovf = dfm_w4_g64_lane_ovf<T>(gn_ok, sc_cur, bi_cur, has_bias);
            bool any_ovf = (simd_or(uint(row_ovf)) != 0u);
            if (__builtin_expect(any_ovf, 0)) {
                float d0[8], d1[8];
                #pragma clang loop unroll(full)
                for (short n = 0; n < 2; n++) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        d0[n * 4 + c] = ct_c[n * 8 + c];
                        d1[n * 4 + c] = ct_c[n * 8 + 4 + c];
                    }
                }
                dfm_qmm_w4_k64_f32_fallback_sg<T, 2>(
                    x, w_packed, scales, biases, r0, r1, has_r1, sn, k0,
                    N, K, k_words, num_groups, has_bias, sc, d0, d1
                );
                #pragma clang loop unroll(full)
                for (short n = 0; n < 2; n++) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        ct_c[n * 8 + c] = d0[n * 4 + c];
                        ct_c[n * 8 + 4 + c] = d1[n * 4 + c];
                    }
                }
                uint ng = g + k_ways;
                if (ng < num_groups && gn_ok) {
                    w0_cur = w_row[ng * 2u + 0u];
                    w1_cur = w_row[ng * 2u + 1u];
                    sc_cur = s_row[ng];
                    bi_cur = has_bias ? b_row[ng] : T(0.0f);
                }
            } else {
                uint2 rp[4];
                float sc24[4], bi_eff[4];
                dfm_transpose_w4_32x64_regs<T>(w0_cur, w1_cur, sc_cur, bi_cur, has_bias, lid, rp, sc24, bi_eff);

                uint ng = g + k_ways;
                if (ng < num_groups && gn_ok) {
                    w0_cur = w_row[ng * 2u + 0u];
                    w1_cur = w_row[ng * 2u + 1u];
                    sc_cur = s_row[ng];
                    bi_cur = has_bias ? b_row[ng] : T(0.0f);
                }

                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    uint ks = k0 + uint(s * 16);
                    Vec4 a0 = *reinterpret_cast<const device Vec4 *>(x0 + ks);
                    Vec4 a1 = has_r1 ? *reinterpret_cast<const device Vec4 *>(x1 + ks) : Vec4(T(0.0f));
                    auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) { ct_a[c] = a0[c]; ct_a[4 + c] = a1[c]; }

                    ushort u0 = (s == 0) ? ushort(rp[0].x) : ((s == 1) ? ushort(rp[0].x >> 16) : ((s == 2) ? ushort(rp[0].y) : ushort(rp[0].y >> 16)));
                    ushort u1 = (s == 0) ? ushort(rp[1].x) : ((s == 1) ? ushort(rp[1].x >> 16) : ((s == 2) ? ushort(rp[1].y) : ushort(rp[1].y >> 16)));
                    ushort u2 = (s == 0) ? ushort(rp[2].x) : ((s == 1) ? ushort(rp[2].x >> 16) : ((s == 2) ? ushort(rp[2].y) : ushort(rp[2].y >> 16)));
                    ushort u3 = (s == 0) ? ushort(rp[3].x) : ((s == 1) ? ushort(rp[3].x >> 16) : ((s == 2) ? ushort(rp[3].y) : ushort(rp[3].y >> 16)));

                    Vec4 b00 = dfm_unpack_w4_subnorm<T>(u0, sc24[0], bi_eff[0]);
                    Vec4 b01 = dfm_unpack_w4_subnorm<T>(u1, sc24[1], bi_eff[1]);
                    Vec4 b10 = dfm_unpack_w4_subnorm<T>(u2, sc24[2], bi_eff[2]);
                    Vec4 b11 = dfm_unpack_w4_subnorm<T>(u3, sc24[3], bi_eff[3]);
                    auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        ct_b[c] = b00[c]; ct_b[4 + c] = b01[c];
                        ct_b[8 + c] = b10[c]; ct_b[12 + c] = b11[c];
                    }
                    op.run(ct_a, ct_b, ct_c);
                }
            }
        }
    }

    threadgroup float *my_slot = sm_red + (sid * 32u + lid) * 16u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; i++) my_slot[i] = ct_c[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_k != 0u || sm >= M) return;
    float v_lo[8], v_hi[8];
    if (k4_mode) {
        threadgroup float *s1 = sm_red + (1u * 32u + lid) * 16u;
        threadgroup float *s2 = sm_red + (2u * 32u + lid) * 16u;
        threadgroup float *s3 = sm_red + (3u * 32u + lid) * 16u;
        #pragma clang loop unroll(full)
        for (short n = 0; n < 2; n++) {
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) {
                short lo_i = n * 8 + c;
                short hi_i = n * 8 + 4 + c;
                v_lo[n * 4 + c] = ct_c[lo_i] + s1[lo_i] + s2[lo_i] + s3[lo_i];
                v_hi[n * 4 + c] = ct_c[hi_i] + s1[hi_i] + s2[hi_i] + s3[hi_i];
            }
        }
    } else {
        threadgroup float *s1 = sm_red + ((sid + 1u) * 32u + lid) * 16u;
        #pragma clang loop unroll(full)
        for (short n = 0; n < 2; n++) {
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) {
                short lo_i = n * 8 + c;
                short hi_i = n * 8 + 4 + c;
                v_lo[n * 4 + c] = ct_c[lo_i] + s1[lo_i];
                v_hi[n * 4 + c] = ct_c[hi_i] + s1[hi_i];
            }
        }
    }
    dfm_qmm_w4_reg_store_epilogue<T, 2, INPLACE>(res, out, M, N, sm, sn, epilogue, sc, v_lo, v_hi);
}

template <typename T, bool INPLACE>
static void dfm_qmm_w4_nax_32x64_dispatch(
    const device T *x,
    const device uint *w,
    const device T *s,
    const device T *b,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    threadgroup uint *smem_raw,
    uint2 tgid,
    uint2 num_tgs,
    uint tid,
    uint sid,
    uint lid
) {
    bool reg_ok = (p.M > 0u && p.M <= 32u && p.N > 0u && p.K > 0u &&
                   p.group_size == 64u && (p.K & 63u) == 0u && ((ulong(x) & 7ul) == 0ul));
    if (reg_ok) {
        uint c16 = (p.N + 15u) >> 4;
        uint c32 = (p.N + 31u) >> 5;
        if (p.M <= 16u && num_tgs.x == c16) {
            dfm_qmm_w4_reg_bn16_k4<T, INPLACE>(
                x, w, s, b, res, out, p, reinterpret_cast<threadgroup float *>(smem_raw), tgid, sid, lid
            );
            return;
        }
        if (num_tgs.x == c32) {
            dfm_qmm_w4_reg_bn32_k4<T, INPLACE>(
                x, w, s, b, res, out, p, reinterpret_cast<threadgroup float *>(smem_raw), tgid, sid, lid
            );
            return;
        }
    }
    dfm_qmm_nax_impl<T, 32, 64, 64, 1, 4, 4, INPLACE>(
        x, w, s, b, res, out, p, reinterpret_cast<threadgroup T *>(smem_raw), tgid, tid, sid
    );
}

#define DEFINE_QMM_W4_REG_32X64_PAIR(SFX, T)                                              \
kernel void dfm_m4_qmm_w4_nax_32x64_##SFX(                                                \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint2 num_tgs [[threadgroups_per_grid]],                                              \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup uint smem_raw[64 * 36];                                                   \
    dfm_qmm_w4_nax_32x64_dispatch<T, false>(                                              \
        x, w, s, b, res, out, p, smem_raw, tgid, num_tgs, tid, sid, lid                   \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_qmm_w4_nax_32x64_##SFX##_inplace(                                      \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint2 num_tgs [[threadgroups_per_grid]],                                              \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup uint smem_raw[64 * 36];                                                   \
    dfm_qmm_w4_nax_32x64_dispatch<T, true>(                                               \
        x, w, s, b, res, out, p, smem_raw, tgid, num_tgs, tid, sid, lid                   \
    );                                                                                    \
}

DEFINE_QMM_W4_REG_32X64_PAIR(bf16, bfloat)
DEFINE_QMM_W4_REG_32X64_PAIR(f16,  half)

/* =========================================================================
 * Prefill 0-SMEM Register-Decode W4 g64 NAX 64x64 (2x2 SGs, 0 Barriers)
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_qmm_w4_staged64_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    uint2 tgid,
    uint sid,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    constexpr int BM = 64, BN = 64;

    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    if (M <= 0 || N <= 0) return;

    uint tiles_m = (uint(M) + 63u) >> 6;
    uint tiles_n = (uint(N) + 63u) >> 6;
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;
    uint2 swiz = dfm_swizzle_tile_2d(tgid, tiles_m, tiles_n, uint(BM));

    int m0 = int(swiz.y) * BM;
    int n0 = int(swiz.x) * BN;
    if (m0 >= M || n0 >= N) return;

    int tile_rows = min(BM, M - m0);
    uint sg_m = sid >> 1;
    uint sg_n = sid & 1u;
    int sm0 = m0 + int(sg_m) * ((tile_rows <= 32) ? 16 : 32);
    int sn = n0 + int(sg_n) * 32;
    if (sm0 >= M || sn >= N) return;

    bool has_m1 = (tile_rows > 32) && (sm0 + 16 < M);
    bool has_r1 = (sm0 + 8 < M);
    bool has_r3 = has_m1 && (sm0 + 24 < M);

    short2 sc = dfm_nax_16x32_coord(lid);
    int r0 = min(sm0 + int(sc.y), M - 1);
    int r1 = min(sm0 + int(sc.y) + 8, M - 1);
    int r2 = min(sm0 + 16 + int(sc.y), M - 1);
    int r3 = min(sm0 + 16 + int(sc.y) + 8, M - 1);
    const device T *x0 = x + ulong(r0) * ulong(K) + uint(sc.x);
    const device T *x1 = x + ulong(r1) * ulong(K) + uint(sc.x);
    const device T *x2 = x + ulong(r2) * ulong(K) + uint(sc.x);
    const device T *x3 = x + ulong(r3) * ulong(K) + uint(sc.x);

    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;
    int gn_i = sn + int(sc.y) + int(((b3 << 1) | b0) * 8u);
    bool gn_ok = (gn_i < N);
    ulong gn = ulong(gn_ok ? gn_i : 0);
    uint k_words = uint(K >> 3);
    uint num_groups = uint(K >> 6);
    const device uint4 *w_row = reinterpret_cast<const device uint4 *>(w_packed + gn * ulong(k_words));
    const device T *s_row = scales + gn * ulong(num_groups);
    const device T *b_row = biases + gn * ulong(num_groups);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto ct_c0 = op.template get_destination_cooperative_tensor<
        decltype(op.template get_left_input_cooperative_tensor<T, T, float>()),
        decltype(op.template get_right_input_cooperative_tensor<T, T, float>()),
        float
    >();
    auto ct_c1 = op.template get_destination_cooperative_tensor<
        decltype(op.template get_left_input_cooperative_tensor<T, T, float>()),
        decltype(op.template get_right_input_cooperative_tensor<T, T, float>()),
        float
    >();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; i++) { ct_c0[i] = 0.0f; ct_c1[i] = 0.0f; }

    for (uint g = 0u; g < num_groups; g++) {
        uint k0 = g << 6;
        uint4 w0 = uint4(0u), w1 = uint4(0u);
        T sc_t = T(0.0f), bi_t = T(0.0f);
        if (gn_ok) {
            w0 = w_row[g * 2u + 0u];
            w1 = w_row[g * 2u + 1u];
            sc_t = s_row[g];
            bi_t = b_row[g];
        }
        bool any_ovf = (simd_or(uint(dfm_w4_g64_lane_ovf<T>(gn_ok, sc_t, bi_t, true))) != 0u);
        if (__builtin_expect(any_ovf, 0)) {
            float d0[8], d1[8];
            #pragma clang loop unroll(full)
            for (short n = 0; n < 2; n++) {
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) {
                    d0[n * 4 + c] = ct_c0[n * 8 + c];
                    d1[n * 4 + c] = ct_c0[n * 8 + 4 + c];
                }
            }
            dfm_qmm_w4_k64_f32_fallback_sg<T, 2>(
                x, w_packed, scales, biases, r0, r1, has_r1, sn, k0,
                N, K, k_words, num_groups, true, sc, d0, d1
            );
            #pragma clang loop unroll(full)
            for (short n = 0; n < 2; n++) {
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) {
                    ct_c0[n * 8 + c] = d0[n * 4 + c];
                    ct_c0[n * 8 + 4 + c] = d1[n * 4 + c];
                }
            }
            if (has_m1) {
                #pragma clang loop unroll(full)
                for (short n = 0; n < 2; n++) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        d0[n * 4 + c] = ct_c1[n * 8 + c];
                        d1[n * 4 + c] = ct_c1[n * 8 + 4 + c];
                    }
                }
                dfm_qmm_w4_k64_f32_fallback_sg<T, 2>(
                    x, w_packed, scales, biases, r2, r3, has_r3, sn, k0,
                    N, K, k_words, num_groups, true, sc, d0, d1
                );
                #pragma clang loop unroll(full)
                for (short n = 0; n < 2; n++) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        ct_c1[n * 8 + c] = d0[n * 4 + c];
                        ct_c1[n * 8 + 4 + c] = d1[n * 4 + c];
                    }
                }
            }
        } else {
            uint2 rp[4];
            float sc24[4], bi_eff[4];
            dfm_transpose_w4_32x64_regs<T>(w0, w1, sc_t, bi_t, true, lid, rp, sc24, bi_eff);

            #pragma clang loop unroll(full)
            for (short s = 0; s < 4; s++) {
                ushort u0 = (s == 0) ? ushort(rp[0].x) : ((s == 1) ? ushort(rp[0].x >> 16) : ((s == 2) ? ushort(rp[0].y) : ushort(rp[0].y >> 16)));
                ushort u1 = (s == 0) ? ushort(rp[1].x) : ((s == 1) ? ushort(rp[1].x >> 16) : ((s == 2) ? ushort(rp[1].y) : ushort(rp[1].y >> 16)));
                ushort u2 = (s == 0) ? ushort(rp[2].x) : ((s == 1) ? ushort(rp[2].x >> 16) : ((s == 2) ? ushort(rp[2].y) : ushort(rp[2].y >> 16)));
                ushort u3 = (s == 0) ? ushort(rp[3].x) : ((s == 1) ? ushort(rp[3].x >> 16) : ((s == 2) ? ushort(rp[3].y) : ushort(rp[3].y >> 16)));

                Vec4 b00 = dfm_unpack_w4_subnorm<T>(u0, sc24[0], bi_eff[0]);
                Vec4 b01 = dfm_unpack_w4_subnorm<T>(u1, sc24[1], bi_eff[1]);
                Vec4 b10 = dfm_unpack_w4_subnorm<T>(u2, sc24[2], bi_eff[2]);
                Vec4 b11 = dfm_unpack_w4_subnorm<T>(u3, sc24[3], bi_eff[3]);

                auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) {
                    ct_b[c] = b00[c]; ct_b[4 + c] = b01[c];
                    ct_b[8 + c] = b10[c]; ct_b[12 + c] = b11[c];
                }

                uint ks = k0 + uint(s * 16);
                auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
                {
                    Vec4 a0 = *reinterpret_cast<const device Vec4 *>(x0 + ks);
                    Vec4 a1 = has_r1 ? *reinterpret_cast<const device Vec4 *>(x1 + ks) : Vec4(T(0.0f));
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) { ct_a[c] = a0[c]; ct_a[4 + c] = a1[c]; }
                    op.run(ct_a, ct_b, ct_c0);
                }
                if (has_m1) {
                    Vec4 a2 = *reinterpret_cast<const device Vec4 *>(x2 + ks);
                    Vec4 a3 = has_r3 ? *reinterpret_cast<const device Vec4 *>(x3 + ks) : Vec4(T(0.0f));
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) { ct_a[c] = a2[c]; ct_a[4 + c] = a3[c]; }
                    op.run(ct_a, ct_b, ct_c1);
                }
            }
        }
    }

    uint epilogue = INPLACE ? 2u : p.epilogue;
    float v_lo[8], v_hi[8];
    #pragma clang loop unroll(full)
    for (short n = 0; n < 2; n++) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; c++) {
            v_lo[n * 4 + c] = ct_c0[n * 8 + c];
            v_hi[n * 4 + c] = ct_c0[n * 8 + 4 + c];
        }
    }
    dfm_qmm_w4_reg_store_epilogue<T, 2, INPLACE>(res, out, M, N, sm0, sn, epilogue, sc, v_lo, v_hi);
    if (has_m1) {
        #pragma clang loop unroll(full)
        for (short n = 0; n < 2; n++) {
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) {
                v_lo[n * 4 + c] = ct_c1[n * 8 + c];
                v_hi[n * 4 + c] = ct_c1[n * 8 + 4 + c];
            }
        }
        dfm_qmm_w4_reg_store_epilogue<T, 2, INPLACE>(res, out, M, N, sm0 + 16, sn, epilogue, sc, v_lo, v_hi);
    }
}

#define DEFINE_QMM_STAGED64_PAIR(SFX, T)                                                  \
kernel void dfm_m4_qmm_w4_nax_staged64_##SFX(                                             \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_staged64_impl<T, false>(x, w, s, b, res, out, p, tgid, sid, lid);          \
}                                                                                         \
kernel void dfm_m4_qmm_w4_nax_staged64_##SFX##_inplace(                                   \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_staged64_impl<T, true>(x, w, s, b, res, out, p, tgid, sid, lid);           \
}

DEFINE_QMM_STAGED64_PAIR(bf16, bfloat)
DEFINE_QMM_STAGED64_PAIR(f16,  half)

/* =========================================================================
 * Split-K Register-Decode W4 g64 NAX 64x64 Partial Kernel (F32 Out)
 * ========================================================================= */

template <typename T>
static void dfm_qmm_w4_staged64_part_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    device float *part_out,
    constant QmmParams &p,
    threadgroup float *sm_red,
    uint3 tgid,
    uint sid,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    constexpr int BM = 64, BN = 64;

    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    uint split_k = p.pad0;
    uint sk_id = tgid.z;
    if (sk_id >= split_k) return;

    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    uint k_tiles = uint(K >> 6);
    uint g_begin = (sk_id * k_tiles) / split_k;
    uint g_end = ((sk_id + 1u) * k_tiles) / split_k;

    int tile_rows = min(BM, M - m0);
    bool split_k_sg = (tile_rows <= 16) && (g_end > g_begin + 1u);
    uint sg_m = split_k_sg ? 0u : (sid >> 1);
    uint sg_k = split_k_sg ? (sid >> 1) : 0u;
    uint sg_n = sid & 1u;

    int sm0 = m0 + int(sg_m) * ((tile_rows <= 32) ? 16 : 32);
    int sn = n0 + int(sg_n) * 32;
    bool sg_active = (sm0 < M) && (sn < N);
    bool has_m1 = (!split_k_sg) && (tile_rows > 32) && (sm0 + 16 < M);
    bool has_r1 = (sm0 + 8 < M);
    bool has_r3 = has_m1 && (sm0 + 24 < M);

    short2 sc = dfm_nax_16x32_coord(lid);
    int r0 = min(sm0 + int(sc.y), M - 1);
    int r1 = min(sm0 + int(sc.y) + 8, M - 1);
    int r2 = min(sm0 + 16 + int(sc.y), M - 1);
    int r3 = min(sm0 + 16 + int(sc.y) + 8, M - 1);
    const device T *x0 = x + ulong(r0) * ulong(K) + uint(sc.x);
    const device T *x1 = x + ulong(r1) * ulong(K) + uint(sc.x);
    const device T *x2 = x + ulong(r2) * ulong(K) + uint(sc.x);
    const device T *x3 = x + ulong(r3) * ulong(K) + uint(sc.x);

    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;
    int gn_i = sn + int(sc.y) + int(((b3 << 1) | b0) * 8u);
    bool gn_ok = sg_active && (gn_i < N);
    ulong gn = ulong(gn_ok ? gn_i : 0);
    uint k_words = uint(K >> 3);
    const device uint4 *w_row = reinterpret_cast<const device uint4 *>(w_packed + gn * ulong(k_words));
    const device T *s_row = scales + gn * ulong(k_tiles);
    const device T *b_row = biases + gn * ulong(k_tiles);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto ct_c0 = op.template get_destination_cooperative_tensor<
        decltype(op.template get_left_input_cooperative_tensor<T, T, float>()),
        decltype(op.template get_right_input_cooperative_tensor<T, T, float>()),
        float
    >();
    auto ct_c1 = op.template get_destination_cooperative_tensor<
        decltype(op.template get_left_input_cooperative_tensor<T, T, float>()),
        decltype(op.template get_right_input_cooperative_tensor<T, T, float>()),
        float
    >();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; i++) { ct_c0[i] = 0.0f; ct_c1[i] = 0.0f; }

    if (sg_active) {
        uint g_start = g_begin + (split_k_sg ? sg_k : 0u);
        uint g_step = split_k_sg ? 2u : 1u;
        for (uint g = g_start; g < g_end; g += g_step) {
            uint k0 = g << 6;
            uint4 w0 = uint4(0u), w1 = uint4(0u);
            T sc_t = T(0.0f), bi_t = T(0.0f);
            if (gn_ok) {
                w0 = w_row[g * 2u + 0u];
                w1 = w_row[g * 2u + 1u];
                sc_t = s_row[g];
                bi_t = b_row[g];
            }
            bool any_ovf = (simd_or(uint(dfm_w4_g64_lane_ovf<T>(gn_ok, sc_t, bi_t, true))) != 0u);
            if (__builtin_expect(any_ovf, 0)) {
                float d0[8], d1[8];
                #pragma clang loop unroll(full)
                for (short n = 0; n < 2; n++) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        d0[n * 4 + c] = ct_c0[n * 8 + c];
                        d1[n * 4 + c] = ct_c0[n * 8 + 4 + c];
                    }
                }
                dfm_qmm_w4_k64_f32_fallback_sg<T, 2>(
                    x, w_packed, scales, biases, r0, r1, has_r1, sn, k0,
                    N, K, k_words, k_tiles, true, sc, d0, d1
                );
                #pragma clang loop unroll(full)
                for (short n = 0; n < 2; n++) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        ct_c0[n * 8 + c] = d0[n * 4 + c];
                        ct_c0[n * 8 + 4 + c] = d1[n * 4 + c];
                    }
                }
                if (has_m1) {
                    #pragma clang loop unroll(full)
                    for (short n = 0; n < 2; n++) {
                        #pragma clang loop unroll(full)
                        for (short c = 0; c < 4; c++) {
                            d0[n * 4 + c] = ct_c1[n * 8 + c];
                            d1[n * 4 + c] = ct_c1[n * 8 + 4 + c];
                        }
                    }
                    dfm_qmm_w4_k64_f32_fallback_sg<T, 2>(
                        x, w_packed, scales, biases, r2, r3, has_r3, sn, k0,
                        N, K, k_words, k_tiles, true, sc, d0, d1
                    );
                    #pragma clang loop unroll(full)
                    for (short n = 0; n < 2; n++) {
                        #pragma clang loop unroll(full)
                        for (short c = 0; c < 4; c++) {
                            ct_c1[n * 8 + c] = d0[n * 4 + c];
                            ct_c1[n * 8 + 4 + c] = d1[n * 4 + c];
                        }
                    }
                }
            } else {
                uint2 rp[4];
                float sc24[4], bi_eff[4];
                dfm_transpose_w4_32x64_regs<T>(w0, w1, sc_t, bi_t, true, lid, rp, sc24, bi_eff);

                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    ushort u0 = (s == 0) ? ushort(rp[0].x) : ((s == 1) ? ushort(rp[0].x >> 16) : ((s == 2) ? ushort(rp[0].y) : ushort(rp[0].y >> 16)));
                    ushort u1 = (s == 0) ? ushort(rp[1].x) : ((s == 1) ? ushort(rp[1].x >> 16) : ((s == 2) ? ushort(rp[1].y) : ushort(rp[1].y >> 16)));
                    ushort u2 = (s == 0) ? ushort(rp[2].x) : ((s == 1) ? ushort(rp[2].x >> 16) : ((s == 2) ? ushort(rp[2].y) : ushort(rp[2].y >> 16)));
                    ushort u3 = (s == 0) ? ushort(rp[3].x) : ((s == 1) ? ushort(rp[3].x >> 16) : ((s == 2) ? ushort(rp[3].y) : ushort(rp[3].y >> 16)));

                    Vec4 b00 = dfm_unpack_w4_subnorm<T>(u0, sc24[0], bi_eff[0]);
                    Vec4 b01 = dfm_unpack_w4_subnorm<T>(u1, sc24[1], bi_eff[1]);
                    Vec4 b10 = dfm_unpack_w4_subnorm<T>(u2, sc24[2], bi_eff[2]);
                    Vec4 b11 = dfm_unpack_w4_subnorm<T>(u3, sc24[3], bi_eff[3]);

                    auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        ct_b[c] = b00[c]; ct_b[4 + c] = b01[c];
                        ct_b[8 + c] = b10[c]; ct_b[12 + c] = b11[c];
                    }

                    uint ks = k0 + uint(s * 16);
                    auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
                    {
                        Vec4 a0 = *reinterpret_cast<const device Vec4 *>(x0 + ks);
                        Vec4 a1 = has_r1 ? *reinterpret_cast<const device Vec4 *>(x1 + ks) : Vec4(T(0.0f));
                        #pragma clang loop unroll(full)
                        for (short c = 0; c < 4; c++) { ct_a[c] = a0[c]; ct_a[4 + c] = a1[c]; }
                        op.run(ct_a, ct_b, ct_c0);
                    }
                    if (has_m1) {
                        Vec4 a2 = *reinterpret_cast<const device Vec4 *>(x2 + ks);
                        Vec4 a3 = has_r3 ? *reinterpret_cast<const device Vec4 *>(x3 + ks) : Vec4(T(0.0f));
                        #pragma clang loop unroll(full)
                        for (short c = 0; c < 4; c++) { ct_a[c] = a2[c]; ct_a[4 + c] = a3[c]; }
                        op.run(ct_a, ct_b, ct_c1);
                    }
                }
            }
        }
    }

    if (split_k_sg) {
        threadgroup float *slot = sm_red + (sg_n * 32u + lid) * 16u;
        if (sg_k == 1u) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; i++) slot[i] = ct_c0[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 1u) return;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) ct_c0[i] += slot[i];
    }

    if (!sg_active) return;
    ulong slice_base = ulong(sk_id) * ulong(M) * ulong(N);
    auto store_part = [&](int base_m, thread auto &cc) __attribute__((always_inline)) {
        int or0 = base_m + int(sc.y);
        int or1 = or0 + 8;
        #pragma clang loop unroll(full)
        for (short n = 0; n < 2; n++) {
            int oc = sn + int(n) * 16 + int(sc.x);
            if (oc < N) {
                bool vec4_ok = (oc + 4 <= N) && ((N & 3) == 0);
                if (or0 < M) {
                    ulong o0 = slice_base + ulong(or0) * ulong(N) + ulong(oc);
                    float4 v0 = float4(cc[n * 8 + 0], cc[n * 8 + 1], cc[n * 8 + 2], cc[n * 8 + 3]);
                    if (vec4_ok) *reinterpret_cast<device float4 *>(part_out + o0) = v0;
                    else for (int c = 0; c < 4 && oc + c < N; c++) part_out[o0 + uint(c)] = v0[c];
                }
                if (or1 < M) {
                    ulong o1 = slice_base + ulong(or1) * ulong(N) + ulong(oc);
                    float4 v1 = float4(cc[n * 8 + 4], cc[n * 8 + 5], cc[n * 8 + 6], cc[n * 8 + 7]);
                    if (vec4_ok) *reinterpret_cast<device float4 *>(part_out + o1) = v1;
                    else for (int c = 0; c < 4 && oc + c < N; c++) part_out[o1 + uint(c)] = v1[c];
                }
            }
        }
    };
    store_part(sm0, ct_c0);
    if (has_m1) store_part(sm0 + 16, ct_c1);
}

#define DEFINE_QMM_STAGED64_PART(SFX, T)                                                  \
kernel void dfm_m4_qmm_w4_nax_staged64_part_##SFX(                                        \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    device float *part_out [[buffer(4)]],                                                 \
    constant QmmParams &p [[buffer(5)]],                                                  \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_red[2 * 32 * 16];                                                \
    dfm_qmm_w4_staged64_part_impl<T>(x, w, s, b, part_out, p, sm_red, tgid, sid, lid);    \
}

DEFINE_QMM_STAGED64_PART(bf16, bfloat)
DEFINE_QMM_STAGED64_PART(f16,  half)

/* =========================================================================
 * Fused Prefill 0-SMEM Register-Decode W4/W8 g64 NAX + Sigmoid-Gated Group Mix
 * ========================================================================= */

template <typename T>
__attribute__((always_inline)) static vec<T, 4> dfm_unpack_w8_subnorm(
    uint u,
    float sc24,
    float bi_eff
) {
    ushort4 b = ushort4(u & 0xFFu, (u >> 8) & 0xFFu, (u >> 16) & 0xFFu, u >> 24);
    float4 q = float4(as_type<half4>(b));
    return vec<T, 4>(fma(q, sc24, bi_eff));
}

template <typename T>
__attribute__((always_inline)) static bool dfm_w8_g64_lane_ovf(
    bool active,
    T sc_t,
    T bi_t,
    bool has_bias
) {
    constexpr float k_max_fin = is_same_v<T, half> ? 65504.0f : 3.38953139e38f;
    float sc_f = float(sc_t);
    float bi_f = has_bias ? float(bi_t) : 0.0f;
    return active && !(fabs(sc_f) * 255.0f + fabs(bi_f) <= k_max_fin && fabs(sc_f) <= 1e30f);
}

template <typename T>
__attribute__((always_inline)) static void dfm_transpose_sb_4rows_g64_v(
    T sc_t,
    T bi_t,
    bool has_bias,
    float sym_off,
    uint lid,
    thread float4 &sc24,
    thread float4 &bi_eff
) {
    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;
    uint sb = uint(as_type<ushort>(sc_t)) | (uint(as_type<ushort>(bi_t)) << 16);
    uint sb_p1 = simd_shuffle_xor(sb, 1);
    uint sb_e = b0 ? sb_p1 : sb;
    uint sb_o = b0 ? sb : sb_p1;
    uint sb_e2 = simd_shuffle_xor(sb_e, 8);
    uint sb_o2 = simd_shuffle_xor(sb_o, 8);
    uint s0 = b3 ? sb_e2 : sb_e;
    uint s1 = b3 ? sb_o2 : sb_o;
    uint s2 = b3 ? sb_e : sb_e2;
    uint s3 = b3 ? sb_o : sb_o2;

    float sr0 = float(as_type<T>(ushort(s0 & 0xFFFFu)));
    float sr1 = float(as_type<T>(ushort(s1 & 0xFFFFu)));
    float sr2 = float(as_type<T>(ushort(s2 & 0xFFFFu)));
    float sr3 = float(as_type<T>(ushort(s3 & 0xFFFFu)));
    sc24 = float4(sr0, sr1, sr2, sr3) * 0x1p24f;
    bi_eff = has_bias
        ? float4(
            float(as_type<T>(ushort(s0 >> 16))),
            float(as_type<T>(ushort(s1 >> 16))),
            float(as_type<T>(ushort(s2 >> 16))),
            float(as_type<T>(ushort(s3 >> 16)))
          )
        : (float4(sr0, sr1, sr2, sr3) * sym_off);
}

template <typename T>
__attribute__((always_inline)) static void dfm_transpose_w4_32x64_regs_v(
    uint4 w0,
    uint4 w1,
    T sc_t,
    T bi_t,
    bool has_bias,
    uint lid,
    thread uint2 &rp0,
    thread uint2 &rp1,
    thread uint2 &rp2,
    thread uint2 &rp3,
    thread float4 &sc24,
    thread float4 &bi_eff
) {
    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;
    dfm_transpose_sb_4rows_g64_v<T>(sc_t, bi_t, has_bias, -8.0f, lid, sc24, bi_eff);

    uint4 ev = uint4(w0.x, w0.z, w1.x, w1.z);
    uint4 od = uint4(w0.y, w0.w, w1.y, w1.w);
    uint4 send8 = b3 ? ev : od;
    uint4 keep8 = b3 ? od : ev;
    uint4 recv8 = uint4(
        simd_shuffle_xor(send8.x, 8),
        simd_shuffle_xor(send8.y, 8),
        simd_shuffle_xor(send8.z, 8),
        simd_shuffle_xor(send8.w, 8)
    );
    uint4 rA = b3 ? recv8 : keep8;
    uint4 rB = b3 ? keep8 : recv8;

    uint2 loA = uint2((rA.x & 0xFFFFu) | (rA.y << 16), (rA.z & 0xFFFFu) | (rA.w << 16));
    uint2 hiA = uint2((rA.x >> 16) | (rA.y & 0xFFFF0000u), (rA.z >> 16) | (rA.w & 0xFFFF0000u));
    uint2 loB = uint2((rB.x & 0xFFFFu) | (rB.y << 16), (rB.z & 0xFFFFu) | (rB.w << 16));
    uint2 hiB = uint2((rB.x >> 16) | (rB.y & 0xFFFF0000u), (rB.z >> 16) | (rB.w & 0xFFFF0000u));

    uint2 send1A = b0 ? loA : hiA;
    uint2 send1B = b0 ? loB : hiB;
    uint2 keep1A = b0 ? hiA : loA;
    uint2 keep1B = b0 ? hiB : loB;
    uint2 recv1A = uint2(simd_shuffle_xor(send1A.x, 1), simd_shuffle_xor(send1A.y, 1));
    uint2 recv1B = uint2(simd_shuffle_xor(send1B.x, 1), simd_shuffle_xor(send1B.y, 1));
    rp0 = b0 ? recv1A : keep1A;
    rp1 = b0 ? keep1A : recv1A;
    rp2 = b0 ? recv1B : keep1B;
    rp3 = b0 ? keep1B : recv1B;
}

/*
 * Transpose a 32x16 W8 sub-tile in registers across 32 lanes (1 uint4 per lane).
 * Lane lid with fm=(b4,b2,b1), q=(b3<<1)|b0 provides row (fm + 8*q), K=0..15.
 * Returns uint4(row_fm, row_fm+8, row_fm+16, row_fm+24) at K-quad fn=4*q.
 */
__attribute__((always_inline)) static uint4 dfm_transpose_w8_32x16_regs(uint4 w, uint lid) {
    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;
    uint2 lo = uint2(w.x, w.y);
    uint2 hi = uint2(w.z, w.w);
    uint2 send8 = b3 ? lo : hi;
    uint2 keep8 = b3 ? hi : lo;
    uint2 recv8 = uint2(simd_shuffle_xor(send8.x, 8), simd_shuffle_xor(send8.y, 8));
    uint2 rA = b3 ? recv8 : keep8;
    uint2 rB = b3 ? keep8 : recv8;
    uint2 send1 = b0 ? uint2(rA.x, rB.x) : uint2(rA.y, rB.y);
    uint2 keep1 = b0 ? uint2(rA.y, rB.y) : uint2(rA.x, rB.x);
    uint2 recv1 = uint2(simd_shuffle_xor(send1.x, 1), simd_shuffle_xor(send1.y, 1));
    uint row0 = b0 ? recv1.x : keep1.x;
    uint row1 = b0 ? keep1.x : recv1.x;
    uint row2 = b0 ? recv1.y : keep1.y;
    uint row3 = b0 ? keep1.y : recv1.y;
    return uint4(row0, row1, row2, row3);
}

template <typename T, int BITS>
__attribute__((noinline)) static void dfm_qmm_gmix_k64_f32_fallback_sg(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    int r0,
    int r1,
    bool has_r1,
    int sd,
    ulong grp_row_base,
    uint k0,
    int D,
    int K,
    uint k_words,
    uint num_groups,
    bool has_bias,
    short2 sc,
    thread float4 &c0_lo,
    thread float4 &c0_hi,
    thread float4 &c1_lo,
    thread float4 &c1_hi
) {
    const device T *xr0 = x + ulong(r0) * ulong(K) + ulong(k0);
    const device T *xr1 = has_r1 ? (x + ulong(r1) * ulong(K) + ulong(k0)) : xr0;
    ulong g = ulong(k0 >> 6);
    #pragma clang loop unroll(full)
    for (short n = 0; n < 2; n++) {
        int oc_base = sd + int(n) * 16 + int(sc.x);
        float4 d0 = float4(0.0f);
        float4 d1 = float4(0.0f);
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; c++) {
            int col = oc_base + int(c);
            if (col < D) {
                ulong w_row_base = grp_row_base + ulong(col);
                float sc_c = float(scales[w_row_base * ulong(num_groups) + g]);
                float bi_c = has_bias ? float(biases[w_row_base * ulong(num_groups) + g]) : 0.0f;
                float a0 = 0.0f;
                float a1 = 0.0f;
                if constexpr (BITS == 4) {
                    float sub_bias = has_bias ? 128.0f : 136.0f;
                    const device uint *wp_c = w_packed + w_row_base * ulong(k_words) + ulong(k0 >> 3);
                    for (uint wi = 0u; wi < 8u; wi++) {
                        uint raw_w = wp_c[wi];
                        float4 qlo = dfm_unpack_w4_lo4(raw_w, sub_bias);
                        float4 qhi = dfm_unpack_w4_hi4(raw_w, sub_bias);
                        float4 wlo = has_bias ? fma(qlo, sc_c, bi_c) : (qlo * sc_c);
                        float4 whi = has_bias ? fma(qhi, sc_c, bi_c) : (qhi * sc_c);
                        uint bk = wi * 8u;
                        float4 x0_lo = float4(float(xr0[bk + 0u]), float(xr0[bk + 1u]), float(xr0[bk + 2u]), float(xr0[bk + 3u]));
                        float4 x0_hi = float4(float(xr0[bk + 4u]), float(xr0[bk + 5u]), float(xr0[bk + 6u]), float(xr0[bk + 7u]));
                        a0 += dot(x0_lo, wlo) + dot(x0_hi, whi);
                        if (has_r1) {
                            float4 x1_lo = float4(float(xr1[bk + 0u]), float(xr1[bk + 1u]), float(xr1[bk + 2u]), float(xr1[bk + 3u]));
                            float4 x1_hi = float4(float(xr1[bk + 4u]), float(xr1[bk + 5u]), float(xr1[bk + 6u]), float(xr1[bk + 7u]));
                            a1 += dot(x1_lo, wlo) + dot(x1_hi, whi);
                        }
                    }
                } else {
                    float sub_bias = has_bias ? 0.0f : 128.0f;
                    const device uint *wp_c = w_packed + w_row_base * ulong(k_words) + ulong(k0 >> 2);
                    for (uint wi = 0u; wi < 16u; wi++) {
                        float4 q0 = dfm_unpack_w8_4(wp_c[wi], sub_bias);
                        float4 w0 = has_bias ? fma(q0, sc_c, bi_c) : (q0 * sc_c);
                        uint bk = wi * 4u;
                        float4 x0_v = float4(float(xr0[bk + 0u]), float(xr0[bk + 1u]), float(xr0[bk + 2u]), float(xr0[bk + 3u]));
                        a0 += dot(x0_v, w0);
                        if (has_r1) {
                            float4 x1_v = float4(float(xr1[bk + 0u]), float(xr1[bk + 1u]), float(xr1[bk + 2u]), float(xr1[bk + 3u]));
                            a1 += dot(x1_v, w0);
                        }
                    }
                }
                d0[c] = a0;
                if (has_r1) d1[c] = a1;
            }
        }
        if (n == 0) {
            c0_lo += d0;
            c0_hi += d1;
        } else {
            c1_lo += d0;
            c1_hi += d1;
        }
    }
}

template <typename T>
__attribute__((always_inline)) static float4 dfm_gmix_accum4(
    float4 acc,
    float4 up_f32,
    float4 xv,
    bool round_inter
) {
    using Vec4 = vec<T, 4>;
    float4 wv = float4(Vec4(up_f32));
    float4 sv = float4(1.0f) / (float4(1.0f) + exp(-wv));
    if (round_inter) {
        sv = float4(Vec4(sv));
        return acc + float4(Vec4(sv * xv));
    }
    return fma(sv, xv, acc);
}

template <typename T>
__attribute__((always_inline)) static float4 dfm_gmix_load_aux4(
    const device T *aux,
    ulong base_off,
    int oc,
    int D
) {
    using Vec4 = vec<T, 4>;
    ulong off = base_off + ulong(oc);
    if ((oc + 4 <= D) && ((ulong(aux + off) & 7ul) == 0ul)) {
        return float4(*reinterpret_cast<const device Vec4 *>(aux + off));
    }
    float4 v = float4(0.0f);
    if (oc + 0 < D) v.x = float(aux[off + 0ul]);
    if (oc + 1 < D) v.y = float(aux[off + 1ul]);
    if (oc + 2 < D) v.z = float(aux[off + 2ul]);
    if (oc + 3 < D) v.w = float(aux[off + 3ul]);
    return v;
}

template <typename T>
__attribute__((always_inline)) static void dfm_gmix_store_out4(
    device T *out,
    ulong row_off,
    int oc,
    int D,
    float4 v,
    bool out_mean,
    bool round_inter,
    float out_div
) {
    using Vec4 = vec<T, 4>;
    if (out_mean) {
        if (round_inter) v = float4(Vec4(v));
        v = v / out_div;
    }
    ulong off = row_off + ulong(oc);
    if ((oc + 4 <= D) && ((ulong(out + off) & 7ul) == 0ul)) {
        *reinterpret_cast<device Vec4 *>(out + off) = Vec4(v);
    } else {
        if (oc + 0 < D) out[off + 0ul] = T(v.x);
        if (oc + 1 < D) out[off + 1ul] = T(v.y);
        if (oc + 2 < D) out[off + 2ul] = T(v.z);
        if (oc + 3 < D) out[off + 3ul] = T(v.w);
    }
}

template <typename T, int BITS>
static void dfm_qmm_nax_gmix_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *aux,
    device T *out,
    constant QmmNaxGmixParams &p,
    uint2 tgid,
    uint sid,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    int M = int(p.M);
    int D = int(p.D);
    int K = int(p.K);
    uint G = p.G;
    if (M <= 0 || D <= 0) return;

    bool has_bias = (p.has_bias != 0u);
    bool round_inter = (p.flags & 1u) != 0u;
    bool out_mean = (p.flags & 2u) != 0u;
    float out_div = out_mean ? float(T(as_type<float>(p.out_div_bits))) : 1.0f;

    uint tiles_m = (uint(M) + 31u) >> 5;
    uint tiles_d = (uint(D) + 63u) >> 6;
    if (tgid.x >= tiles_d || tgid.y >= tiles_m) return;
    uint2 swiz = dfm_swizzle_tile_2d(tgid, tiles_m, tiles_d, 32u);
    int m0 = int(swiz.y) * 32;
    int d0 = int(swiz.x) * 64;

    uint sg_m = sid >> 1;
    uint sg_d = sid & 1u;
    int sm = m0 + int(sg_m) * 16;
    int sd = d0 + int(sg_d) * 32;
    if (sm >= M || sd >= D) return;

    short2 sc = dfm_nax_16x32_coord(lid);
    bool has_r1 = (sm + 8 < M);
    int r0 = min(sm + int(sc.y), M - 1);
    int r1 = min(sm + int(sc.y) + 8, M - 1);
    int or0 = sm + int(sc.y);
    int or1 = or0 + 8;
    const device T *x0 = x + ulong(r0) * ulong(K) + uint(sc.x);
    const device T *x1 = x + ulong(r1) * ulong(K) + uint(sc.x);

    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;
    int gd_i = sd + int(sc.y) + int(((b3 << 1) | b0) * 8u);
    bool gd_ok = (gd_i < D);
    uint k_words = (BITS == 4) ? uint(K >> 3) : uint(K >> 2);
    uint num_groups = uint(K >> 6);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;

    float4 mix0_lo = float4(0.0f);
    float4 mix0_hi = float4(0.0f);
    float4 mix1_lo = float4(0.0f);
    float4 mix1_hi = float4(0.0f);

    for (uint grp = 0u; grp < G; grp++) {
        auto ct_c = op.template get_destination_cooperative_tensor<
            decltype(op.template get_left_input_cooperative_tensor<T, T, float>()),
            decltype(op.template get_right_input_cooperative_tensor<T, T, float>()),
            float
        >();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) ct_c[i] = 0.0f;

        ulong grp_row_base = ulong(grp) * ulong(D);
        ulong w_row_idx = gd_ok ? (grp_row_base + ulong(gd_i)) : 0ul;
        const device uint4 *w_row = reinterpret_cast<const device uint4 *>(w_packed + w_row_idx * ulong(k_words));
        const device T *s_row = scales + w_row_idx * ulong(num_groups);
        const device T *b_row = has_bias ? (biases + w_row_idx * ulong(num_groups)) : s_row;

        for (uint g = 0u; g < num_groups; g++) {
            uint k0 = g << 6;
            T sc_t = gd_ok ? s_row[g] : T(0.0f);
            T bi_t = (gd_ok && has_bias) ? b_row[g] : T(0.0f);
            bool lane_ovf = (BITS == 4)
                ? dfm_w4_g64_lane_ovf<T>(gd_ok, sc_t, bi_t, has_bias)
                : dfm_w8_g64_lane_ovf<T>(gd_ok, sc_t, bi_t, has_bias);
            bool any_ovf = (simd_or(uint(lane_ovf)) != 0u);

            if (__builtin_expect(any_ovf, 0)) {
                float4 c0_lo = float4(ct_c[0], ct_c[1], ct_c[2], ct_c[3]);
                float4 c0_hi = float4(ct_c[4], ct_c[5], ct_c[6], ct_c[7]);
                float4 c1_lo = float4(ct_c[8], ct_c[9], ct_c[10], ct_c[11]);
                float4 c1_hi = float4(ct_c[12], ct_c[13], ct_c[14], ct_c[15]);
                dfm_qmm_gmix_k64_f32_fallback_sg<T, BITS>(
                    x, w_packed, scales, biases, r0, r1, has_r1, sd, grp_row_base,
                    k0, D, K, k_words, num_groups, has_bias, sc,
                    c0_lo, c0_hi, c1_lo, c1_hi
                );
                ct_c[0] = c0_lo.x; ct_c[1] = c0_lo.y; ct_c[2] = c0_lo.z; ct_c[3] = c0_lo.w;
                ct_c[4] = c0_hi.x; ct_c[5] = c0_hi.y; ct_c[6] = c0_hi.z; ct_c[7] = c0_hi.w;
                ct_c[8] = c1_lo.x; ct_c[9] = c1_lo.y; ct_c[10] = c1_lo.z; ct_c[11] = c1_lo.w;
                ct_c[12] = c1_hi.x; ct_c[13] = c1_hi.y; ct_c[14] = c1_hi.z; ct_c[15] = c1_hi.w;
            } else if constexpr (BITS == 4) {
                uint4 w0 = gd_ok ? w_row[g * 2u + 0u] : uint4(0u);
                uint4 w1 = gd_ok ? w_row[g * 2u + 1u] : uint4(0u);
                uint2 rp0, rp1, rp2, rp3;
                float4 sc24, bi_eff;
                dfm_transpose_w4_32x64_regs_v<T>(w0, w1, sc_t, bi_t, has_bias, lid, rp0, rp1, rp2, rp3, sc24, bi_eff);

                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    ushort u0 = (s == 0) ? ushort(rp0.x) : ((s == 1) ? ushort(rp0.x >> 16) : ((s == 2) ? ushort(rp0.y) : ushort(rp0.y >> 16)));
                    ushort u1 = (s == 0) ? ushort(rp1.x) : ((s == 1) ? ushort(rp1.x >> 16) : ((s == 2) ? ushort(rp1.y) : ushort(rp1.y >> 16)));
                    ushort u2 = (s == 0) ? ushort(rp2.x) : ((s == 1) ? ushort(rp2.x >> 16) : ((s == 2) ? ushort(rp2.y) : ushort(rp2.y >> 16)));
                    ushort u3 = (s == 0) ? ushort(rp3.x) : ((s == 1) ? ushort(rp3.x >> 16) : ((s == 2) ? ushort(rp3.y) : ushort(rp3.y >> 16)));

                    Vec4 b00 = dfm_unpack_w4_subnorm<T>(u0, sc24.x, bi_eff.x);
                    Vec4 b01 = dfm_unpack_w4_subnorm<T>(u1, sc24.y, bi_eff.y);
                    Vec4 b10 = dfm_unpack_w4_subnorm<T>(u2, sc24.z, bi_eff.z);
                    Vec4 b11 = dfm_unpack_w4_subnorm<T>(u3, sc24.w, bi_eff.w);

                    auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        ct_b[c] = b00[c]; ct_b[4 + c] = b01[c];
                        ct_b[8 + c] = b10[c]; ct_b[12 + c] = b11[c];
                    }

                    uint ks = k0 + uint(s * 16);
                    Vec4 a0 = *reinterpret_cast<const device Vec4 *>(x0 + ks);
                    Vec4 a1 = has_r1 ? *reinterpret_cast<const device Vec4 *>(x1 + ks) : Vec4(T(0.0f));
                    auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) { ct_a[c] = a0[c]; ct_a[4 + c] = a1[c]; }
                    op.run(ct_a, ct_b, ct_c);
                }
            } else {
                float4 sc24, bi_eff;
                dfm_transpose_sb_4rows_g64_v<T>(sc_t, bi_t, has_bias, -128.0f, lid, sc24, bi_eff);

                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    uint4 wq = gd_ok ? w_row[g * 4u + uint(s)] : uint4(0u);
                    uint4 tr = dfm_transpose_w8_32x16_regs(wq, lid);

                    Vec4 b00 = dfm_unpack_w8_subnorm<T>(tr.x, sc24.x, bi_eff.x);
                    Vec4 b01 = dfm_unpack_w8_subnorm<T>(tr.y, sc24.y, bi_eff.y);
                    Vec4 b10 = dfm_unpack_w8_subnorm<T>(tr.z, sc24.z, bi_eff.z);
                    Vec4 b11 = dfm_unpack_w8_subnorm<T>(tr.w, sc24.w, bi_eff.w);

                    auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        ct_b[c] = b00[c]; ct_b[4 + c] = b01[c];
                        ct_b[8 + c] = b10[c]; ct_b[12 + c] = b11[c];
                    }

                    uint ks = k0 + uint(s * 16);
                    Vec4 a0 = *reinterpret_cast<const device Vec4 *>(x0 + ks);
                    Vec4 a1 = has_r1 ? *reinterpret_cast<const device Vec4 *>(x1 + ks) : Vec4(T(0.0f));
                    auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) { ct_a[c] = a0[c]; ct_a[4 + c] = a1[c]; }
                    op.run(ct_a, ct_b, ct_c);
                }
            }
        }

        ulong ag0 = (ulong(or0) * ulong(G) + ulong(grp)) * ulong(D);
        ulong ag1 = (ulong(or1) * ulong(G) + ulong(grp)) * ulong(D);
        int oc0 = sd + int(sc.x);
        int oc1 = sd + 16 + int(sc.x);

        if (oc0 < D) {
            if (or0 < M) {
                float4 up0 = float4(ct_c[0], ct_c[1], ct_c[2], ct_c[3]);
                float4 xv0 = dfm_gmix_load_aux4<T>(aux, ag0, oc0, D);
                mix0_lo = dfm_gmix_accum4<T>(mix0_lo, up0, xv0, round_inter);
            }
            if (or1 < M) {
                float4 up1 = float4(ct_c[4], ct_c[5], ct_c[6], ct_c[7]);
                float4 xv1 = dfm_gmix_load_aux4<T>(aux, ag1, oc0, D);
                mix0_hi = dfm_gmix_accum4<T>(mix0_hi, up1, xv1, round_inter);
            }
        }
        if (oc1 < D) {
            if (or0 < M) {
                float4 up0 = float4(ct_c[8], ct_c[9], ct_c[10], ct_c[11]);
                float4 xv0 = dfm_gmix_load_aux4<T>(aux, ag0, oc1, D);
                mix1_lo = dfm_gmix_accum4<T>(mix1_lo, up0, xv0, round_inter);
            }
            if (or1 < M) {
                float4 up1 = float4(ct_c[12], ct_c[13], ct_c[14], ct_c[15]);
                float4 xv1 = dfm_gmix_load_aux4<T>(aux, ag1, oc1, D);
                mix1_hi = dfm_gmix_accum4<T>(mix1_hi, up1, xv1, round_inter);
            }
        }
    }

    int oc0 = sd + int(sc.x);
    int oc1 = sd + 16 + int(sc.x);
    if (oc0 < D) {
        if (or0 < M) dfm_gmix_store_out4<T>(out, ulong(or0) * ulong(D), oc0, D, mix0_lo, out_mean, round_inter, out_div);
        if (or1 < M) dfm_gmix_store_out4<T>(out, ulong(or1) * ulong(D), oc0, D, mix0_hi, out_mean, round_inter, out_div);
    }
    if (oc1 < D) {
        if (or0 < M) dfm_gmix_store_out4<T>(out, ulong(or0) * ulong(D), oc1, D, mix1_lo, out_mean, round_inter, out_div);
        if (or1 < M) dfm_gmix_store_out4<T>(out, ulong(or1) * ulong(D), oc1, D, mix1_hi, out_mean, round_inter, out_div);
    }
}

#define DEFINE_QMM_NAX_GMIX(NAME, T, BITS)                                                \
kernel void dfm_m4_qmm_##NAME(                                                            \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *aux [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmNaxGmixParams &p [[buffer(6)]],                                           \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_nax_gmix_impl<T, BITS>(x, w, s, b, aux, out, p, tgid, sid, lid);              \
}

DEFINE_QMM_NAX_GMIX(w4g64_nax_gmix_bf16, bfloat, 4)
DEFINE_QMM_NAX_GMIX(w4g64_nax_gmix_f16,  half,   4)
DEFINE_QMM_NAX_GMIX(w8g64_nax_gmix_bf16, bfloat, 8)
DEFINE_QMM_NAX_GMIX(w8g64_nax_gmix_f16,  half,   8)
