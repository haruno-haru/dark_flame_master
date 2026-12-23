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
    uint tm = tgid.y;
    uint tn = tgid.x;
    if (tiles_m > 1u && tiles_n > 1u) {
        constexpr uint SWIZ = 8u;
        uint lin = tgid.y * tiles_n + tgid.x;
        uint chunk_size = tiles_m * SWIZ;
        uint chunk_id = lin / chunk_size;
        uint rem = lin % chunk_size;
        uint n_base = chunk_id * SWIZ;
        uint cur_swiz = min(SWIZ, tiles_n - n_base);
        tm = rem / cur_swiz;
        tn = n_base + (rem % cur_swiz);
    }
    uint m0 = tm * uint(BM);
    uint n0 = tn * uint(BN);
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
    uint num_groups = K / p.group_size;
    uint k_words = (BITS == 4) ? (K >> 3) : (K >> 2);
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
            if constexpr (BITS == 4) {
                uint g_idx = gk / p.group_size;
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
                uint g_idx = gk / p.group_size;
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
DEFINE_QMM_NAX_PAIR(w4_nax_32x64_bf16,  bfloat,  32, 64, 64, 1, 4, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_64x64_f16,   half,    64, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_128x64_f16,  half,   128, 64, 64, 2, 2, 4)
DEFINE_QMM_NAX_PAIR(w4_nax_32x64_f16,   half,    32, 64, 64, 1, 4, 4)
DEFINE_QMM_NAX_PAIR(w8_nax_64x64_bf16,  bfloat,  64, 64, 64, 2, 2, 8)
DEFINE_QMM_NAX_PAIR(w8_nax_64x64_f16,   half,    64, 64, 64, 2, 2, 8)
DEFINE_QMM_NAX_PAIR(w4_nax_32x64_f32,   float,   32, 64, 32, 1, 4, 4)
DEFINE_QMM_NAX_PAIR(w8_nax_32x64_f32,   float,   32, 64, 32, 1, 4, 8)

/* Software-pipelined double-buffered staged W4 NAX 64x64 (4x1 SGs, group_size=64, aligned N/K) */
__attribute__((always_inline)) static short2 dfm_nax_16x32_coord(uint lid) {
    short qid = short(lid >> 2);
    short fm = short((qid & 4) | ((lid >> 1) & 3));
    short fn = short(((qid & 2) | (lid & 1)) * 4);
    return short2(fn, fm);
}

template <typename T>
__attribute__((always_inline)) static void dfm_nax_mma_16x32x16(
    thread vec<float, 8> &c0,
    thread vec<float, 8> &c1,
    const thread vec<T, 8> &a,
    const thread vec<T, 8> &b0,
    const thread vec<T, 8> &b1
) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) ct_a[i] = a[i];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { ct_c[i] = c0[i]; ct_c[8 + i] = c1[i]; }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { c0[i] = ct_c[i]; c1[i] = ct_c[8 + i]; }
}

template <typename T>
__attribute__((noinline)) static void dfm_qmm_w4_k64_f32_fallback(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    int y_row,
    int y_col,
    int r0,
    int r1,
    int k,
    int N,
    int K,
    int K_w,
    int K_g,
    short2 sc,
    thread vec<float, 8> D[4]
) {
    const device T *xr0 = x + ulong(y_row + r0) * ulong(K) + ulong(k);
    const device T *xr1 = x + ulong(y_row + r1) * ulong(K) + ulong(k);
    ulong g = ulong(k >> 6);
    ulong kw_off = ulong(k >> 3);
    for (short n = 0; n < 4; n++) {
        int oc_base = y_col + int(n) * 16 + int(sc.x);
        for (short c = 0; c < 4; c++) {
            int col = oc_base + int(c);
            if (col < N) {
                ulong col_u = ulong(col);
                float sc_c = float(scales[col_u * ulong(K_g) + g]);
                float bi_c = float(biases[col_u * ulong(K_g) + g]);
                const device uint *wp_c = w_packed + col_u * ulong(K_w) + kw_off;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                for (uint wi = 0u; wi < 8u; wi++) {
                    uint raw_w = wp_c[wi];
                    float4 wlo = fma(dfm_unpack_w4_lo4(raw_w, 128.0f), sc_c, bi_c);
                    float4 whi = fma(dfm_unpack_w4_hi4(raw_w, 128.0f), sc_c, bi_c);
                    uint bk = wi * 8u;
                    float4 x0_lo = float4(float(xr0[bk + 0u]), float(xr0[bk + 1u]), float(xr0[bk + 2u]), float(xr0[bk + 3u]));
                    float4 x0_hi = float4(float(xr0[bk + 4u]), float(xr0[bk + 5u]), float(xr0[bk + 6u]), float(xr0[bk + 7u]));
                    float4 x1_lo = float4(float(xr1[bk + 0u]), float(xr1[bk + 1u]), float(xr1[bk + 2u]), float(xr1[bk + 3u]));
                    float4 x1_hi = float4(float(xr1[bk + 4u]), float(xr1[bk + 5u]), float(xr1[bk + 6u]), float(xr1[bk + 7u]));
                    acc0 += dot(x0_lo, wlo) + dot(x0_hi, whi);
                    acc1 += dot(x1_lo, wlo) + dot(x1_hi, whi);
                }
                D[n][c] += acc0;
                D[n][4 + c] += acc1;
            }
        }
    }
}

template <typename T, bool INPLACE>
__attribute__((always_inline)) static void dfm_qmm_w4_staged64_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    threadgroup T *Ws,
    threadgroup uint *Ws_ovf,
    uint2 tgid,
    uint sid,
    uint lid
) {
    constexpr int BM = 64, BN = 64, BK = 64, BK_pad = 72, tile_size = BN * BK_pad;
    using Vec4 = vec<T, 4>;
    using Vec8 = vec<T, 8>;

    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    int y_row = int(tgid.y) * BM;
    int y_col = int(tgid.x) * BN;
    if (y_row >= M || y_col >= N) return;

    short tid_lin = short(sid * 32u + lid);
    short bi = tid_lin >> 1;
    short bj = (tid_lin & 1) * 16;
    int gn_i = y_col + int(bi);
    bool gn_ok = (gn_i < N);
    ulong gn = ulong(gn_ok ? gn_i : 0);
    int K_w = K >> 3;
    int K_g = K >> 6;
    const device uint *w_src = w_packed + gn * uint(K_w) + (bj >> 2);
    const device T *s_src = scales + gn * uint(K_g);
    const device T *b_src = biases + gn * uint(K_g);

    auto do_store = [&](const thread uint raw[4], T sc_t, T bi_t, threadgroup T *dst_base, uint buf_idx) {
        threadgroup Vec8 *d8 = reinterpret_cast<threadgroup Vec8 *>(dst_base + int(bi) * BK_pad + int(bj) * 2);
        constexpr float k_max_fin = is_same_v<T, half> ? 65504.0f : 3.38953139e38f;
        float sc = float(sc_t);
        float bi_f = float(bi_t);
        bool row_ovf = gn_ok && !(fabs(sc) * 15.0f + fabs(bi_f) <= k_max_fin);
        uint warp_ovf = simd_or(uint(row_ovf));
        if (lid == 0u) Ws_ovf[buf_idx * 4u + sid] = warp_ovf;
        if (!gn_ok) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) d8[i] = Vec8(T(0.0f));
            return;
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) {
            Vec4 a0 = Vec4(fma(dfm_unpack_w4_lo4(raw[i], 128.0f), sc, bi_f));
            Vec4 a1 = Vec4(fma(dfm_unpack_w4_hi4(raw[i], 128.0f), sc, bi_f));
            d8[i] = Vec8(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
        }
    };

    int tile_rows = min(BM, M - y_row);
    int sm = 16 * int(sid);
    int rows = min(16, tile_rows - sm);
    short2 sc = dfm_nax_16x32_coord(lid);
    int r0 = min(sm + int(sc.y), tile_rows - 1);
    int r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
    const device T *x0 = x + ulong(y_row + r0) * uint(K) + sc.x;
    const device T *x1 = x + ulong(y_row + r1) * uint(K) + sc.x;

    vec<float, 8> D[4];
    #pragma clang loop unroll(full)
    for (short n = 0; n < 4; n++) D[n] = vec<float, 8>(0.0f);

    Vec4 a_cur[4][2];
    Vec4 a_next[4][2];

    uint raw[4] = { 0u, 0u, 0u, 0u };
    T sc_t = T(0.0f), bi_t = T(0.0f);
    {
        if (gn_ok) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) raw[i] = w_src[i];
            int g = int(bj * 2) >> 6;
            sc_t = s_src[g];
            bi_t = b_src[g];
        }
        do_store(raw, sc_t, bi_t, Ws, 0u);
    }
    if (rows > 0) {
        #pragma clang loop unroll(full)
        for (short s = 0; s < 4; s++) {
            a_cur[s][0] = *reinterpret_cast<const device Vec4 *>(x0 + s * 16);
            a_cur[s][1] = *reinterpret_cast<const device Vec4 *>(x1 + s * 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0, it = 0; k < K; k += BK, it++) {
        bool more = (k + BK < K);
        if (more && gn_ok) {
            const device uint *wp = w_src + ((k + BK) >> 3);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) raw[i] = wp[i];
            int g = (k + BK + int(bj * 2)) >> 6;
            sc_t = s_src[g];
            bi_t = b_src[g];
        }
        if (rows > 0) {
            int kn = more ? (k + BK) : k;
            #pragma clang loop unroll(full)
            for (short s = 0; s < 4; s++) {
                a_next[s][0] = *reinterpret_cast<const device Vec4 *>(x0 + kn + s * 16);
                a_next[s][1] = *reinterpret_cast<const device Vec4 *>(x1 + kn + s * 16);
            }
            uint cur_buf = uint(it) & 1u;
            bool tile_ovf = ((Ws_ovf[cur_buf * 4u + 0u] | Ws_ovf[cur_buf * 4u + 1u] |
                              Ws_ovf[cur_buf * 4u + 2u] | Ws_ovf[cur_buf * 4u + 3u]) != 0u);
            if (__builtin_expect(tile_ovf, 0)) {
                dfm_qmm_w4_k64_f32_fallback<T>(
                    x, w_packed, scales, biases, y_row, y_col, r0, r1, k, N, K, K_w, K_g, sc, D
                );
            } else {
                const threadgroup T *ws = Ws + cur_buf * tile_size + sc.y * BK_pad + sc.x;
                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; j += 2) {
                        const threadgroup T *p0 = ws + (j * 16) * BK_pad + s * 16;
                        const threadgroup T *p1 = p0 + 16 * BK_pad;
                        Vec8 b0, b1;
                        #pragma clang loop unroll(full)
                        for (short h = 0; h < 2; h++) {
                            Vec4 u0 = *reinterpret_cast<const threadgroup Vec4 *>(p0 + h * 8 * BK_pad);
                            Vec4 u1 = *reinterpret_cast<const threadgroup Vec4 *>(p1 + h * 8 * BK_pad);
                            #pragma clang loop unroll(full)
                            for (short c = 0; c < 4; c++) { b0[h * 4 + c] = u0[c]; b1[h * 4 + c] = u1[c]; }
                        }
                        Vec8 a;
                        #pragma clang loop unroll(full)
                        for (short c = 0; c < 4; c++) { a[c] = a_cur[s][0][c]; a[4 + c] = a_cur[s][1][c]; }
                        dfm_nax_mma_16x32x16<T>(D[j], D[j + 1], a, b0, b1);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (short s = 0; s < 4; s++) {
                a_cur[s][0] = a_next[s][0];
                a_cur[s][1] = a_next[s][1];
            }
        }
        if (more) {
            uint next_buf = uint(it + 1) & 1u;
            do_store(raw, sc_t, bi_t, Ws + next_buf * tile_size, next_buf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rows <= 0) return;
    int or0 = y_row + sm + int(sc.y);
    int or1 = or0 + 8;
    #pragma clang loop unroll(full)
    for (short n = 0; n < 4; n++) {
        int oc = y_col + n * 16 + int(sc.x);
        if (oc < N) {
            bool vec4_ok = (oc + 4 <= N) && ((N & 3) == 0);
            if (or0 < M) {
                ulong o0 = ulong(or0) * uint(N) + uint(oc);
                float4 v0 = float4(D[n][0], D[n][1], D[n][2], D[n][3]);
                if (vec4_ok) {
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
                ulong o1 = ulong(or1) * uint(N) + uint(oc);
                float4 v1 = float4(D[n][4], D[n][5], D[n][6], D[n][7]);
                if (vec4_ok) {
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
    threadgroup T Ws[2 * 64 * 72];                                                        \
    threadgroup uint Ws_ovf[8];                                                           \
    dfm_qmm_w4_staged64_impl<T, false>(x, w, s, b, res, out, p, Ws, Ws_ovf, tgid, sid, lid); \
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
    threadgroup T Ws[2 * 64 * 72];                                                        \
    threadgroup uint Ws_ovf[8];                                                           \
    dfm_qmm_w4_staged64_impl<T, true>(x, w, s, b, res, out, p, Ws, Ws_ovf, tgid, sid, lid); \
}

DEFINE_QMM_STAGED64_PAIR(bf16, bfloat)
DEFINE_QMM_STAGED64_PAIR(f16,  half)

/* =========================================================================
 * Split-K Software-Pipelined Staged W4 NAX 64x64 Partial Kernel (F32 Out)
 * ========================================================================= */

template <typename T>
__attribute__((always_inline)) static void dfm_qmm_w4_staged64_part_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    device float *part_out,
    constant QmmParams &p,
    threadgroup T *Ws,
    threadgroup uint *Ws_ovf,
    uint3 tgid,
    uint sid,
    uint lid
) {
    constexpr int BM = 64, BN = 64, BK = 64, BK_pad = 72, tile_size = BN * BK_pad;
    using Vec4 = vec<T, 4>;
    using Vec8 = vec<T, 8>;

    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    uint split_k = p.pad0;
    uint sk_id = tgid.z;
    if (sk_id >= split_k) return;

    int y_row = int(tgid.y) * BM;
    int y_col = int(tgid.x) * BN;
    if (y_row >= M || y_col >= N) return;

    uint k_tiles = uint(K >> 6);
    uint kt_start = (sk_id * k_tiles) / split_k;
    uint kt_end = ((sk_id + 1u) * k_tiles) / split_k;
    int k_begin = int(kt_start << 6);
    int k_end = int(kt_end << 6);

    short tid_lin = short(sid * 32u + lid);
    short bi = tid_lin >> 1;
    short bj = (tid_lin & 1) * 16;
    int gn_i = y_col + int(bi);
    bool gn_ok = (gn_i < N);
    ulong gn = ulong(gn_ok ? gn_i : 0);
    int K_w = K >> 3;
    int K_g = K >> 6;
    const device uint *w_src = w_packed + gn * uint(K_w) + (bj >> 2);
    const device T *s_src = scales + gn * uint(K_g);
    const device T *b_src = biases + gn * uint(K_g);

    auto do_store = [&](const thread uint raw[4], T sc_t, T bi_t, threadgroup T *dst_base, uint buf_idx) {
        threadgroup Vec8 *d8 = reinterpret_cast<threadgroup Vec8 *>(dst_base + int(bi) * BK_pad + int(bj) * 2);
        constexpr float k_max_fin = is_same_v<T, half> ? 65504.0f : 3.38953139e38f;
        float sc = float(sc_t);
        float bi_f = float(bi_t);
        bool row_ovf = gn_ok && !(fabs(sc) * 15.0f + fabs(bi_f) <= k_max_fin);
        uint warp_ovf = simd_or(uint(row_ovf));
        if (lid == 0u) Ws_ovf[buf_idx * 4u + sid] = warp_ovf;
        if (!gn_ok) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) d8[i] = Vec8(T(0.0f));
            return;
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) {
            Vec4 a0 = Vec4(fma(dfm_unpack_w4_lo4(raw[i], 128.0f), sc, bi_f));
            Vec4 a1 = Vec4(fma(dfm_unpack_w4_hi4(raw[i], 128.0f), sc, bi_f));
            d8[i] = Vec8(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
        }
    };

    int tile_rows = min(BM, M - y_row);
    int sm = 16 * int(sid);
    int rows = min(16, tile_rows - sm);
    short2 sc = dfm_nax_16x32_coord(lid);
    int r0 = min(sm + int(sc.y), tile_rows - 1);
    int r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
    const device T *x0 = x + ulong(y_row + r0) * uint(K) + sc.x;
    const device T *x1 = x + ulong(y_row + r1) * uint(K) + sc.x;

    vec<float, 8> D[4];
    #pragma clang loop unroll(full)
    for (short n = 0; n < 4; n++) D[n] = vec<float, 8>(0.0f);

    if (k_begin < k_end) {
        Vec4 a_cur[4][2];
        Vec4 a_next[4][2];
        uint raw[4] = { 0u, 0u, 0u, 0u };
        T sc_t = T(0.0f), bi_t = T(0.0f);
        {
            if (gn_ok) {
                const device uint *wp = w_src + (k_begin >> 3);
                #pragma clang loop unroll(full)
                for (short i = 0; i < 4; i++) raw[i] = wp[i];
                int g = (k_begin + int(bj * 2)) >> 6;
                sc_t = s_src[g];
                bi_t = b_src[g];
            }
            do_store(raw, sc_t, bi_t, Ws, 0u);
        }
        if (rows > 0) {
            #pragma clang loop unroll(full)
            for (short s = 0; s < 4; s++) {
                a_cur[s][0] = *reinterpret_cast<const device Vec4 *>(x0 + k_begin + s * 16);
                a_cur[s][1] = *reinterpret_cast<const device Vec4 *>(x1 + k_begin + s * 16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = k_begin, it = 0; k < k_end; k += BK, it++) {
            bool more = (k + BK < k_end);
            if (more && gn_ok) {
                const device uint *wp = w_src + ((k + BK) >> 3);
                #pragma clang loop unroll(full)
                for (short i = 0; i < 4; i++) raw[i] = wp[i];
                int g = (k + BK + int(bj * 2)) >> 6;
                sc_t = s_src[g];
                bi_t = b_src[g];
            }
            if (rows > 0) {
                int kn = more ? (k + BK) : k;
                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    a_next[s][0] = *reinterpret_cast<const device Vec4 *>(x0 + kn + s * 16);
                    a_next[s][1] = *reinterpret_cast<const device Vec4 *>(x1 + kn + s * 16);
                }
                uint cur_buf = uint(it) & 1u;
                bool tile_ovf = ((Ws_ovf[cur_buf * 4u + 0u] | Ws_ovf[cur_buf * 4u + 1u] |
                                  Ws_ovf[cur_buf * 4u + 2u] | Ws_ovf[cur_buf * 4u + 3u]) != 0u);
                if (__builtin_expect(tile_ovf, 0)) {
                    dfm_qmm_w4_k64_f32_fallback<T>(
                        x, w_packed, scales, biases, y_row, y_col, r0, r1, k, N, K, K_w, K_g, sc, D
                    );
                } else {
                    const threadgroup T *ws = Ws + cur_buf * tile_size + sc.y * BK_pad + sc.x;
                    #pragma clang loop unroll(full)
                    for (short s = 0; s < 4; s++) {
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; j += 2) {
                            const threadgroup T *p0 = ws + (j * 16) * BK_pad + s * 16;
                            const threadgroup T *p1 = p0 + 16 * BK_pad;
                            Vec8 b0, b1;
                            #pragma clang loop unroll(full)
                            for (short h = 0; h < 2; h++) {
                                Vec4 u0 = *reinterpret_cast<const threadgroup Vec4 *>(p0 + h * 8 * BK_pad);
                                Vec4 u1 = *reinterpret_cast<const threadgroup Vec4 *>(p1 + h * 8 * BK_pad);
                                #pragma clang loop unroll(full)
                                for (short c = 0; c < 4; c++) { b0[h * 4 + c] = u0[c]; b1[h * 4 + c] = u1[c]; }
                            }
                            Vec8 a;
                            #pragma clang loop unroll(full)
                            for (short c = 0; c < 4; c++) { a[c] = a_cur[s][0][c]; a[4 + c] = a_cur[s][1][c]; }
                            dfm_nax_mma_16x32x16<T>(D[j], D[j + 1], a, b0, b1);
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    a_cur[s][0] = a_next[s][0];
                    a_cur[s][1] = a_next[s][1];
                }
            }
            if (more) {
                uint next_buf = uint(it + 1) & 1u;
                do_store(raw, sc_t, bi_t, Ws + next_buf * tile_size, next_buf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (rows <= 0) return;
    ulong slice_base = ulong(sk_id) * ulong(M) * ulong(N);
    int or0 = y_row + sm + int(sc.y);
    int or1 = or0 + 8;
    #pragma clang loop unroll(full)
    for (short n = 0; n < 4; n++) {
        int oc = y_col + n * 16 + int(sc.x);
        if (oc < N) {
            bool vec4_ok = (oc + 4 <= N) && ((N & 3) == 0);
            if (or0 < M) {
                ulong o0 = slice_base + ulong(or0) * uint(N) + uint(oc);
                float4 v0 = float4(D[n][0], D[n][1], D[n][2], D[n][3]);
                if (vec4_ok) {
                    *reinterpret_cast<device float4 *>(part_out + o0) = v0;
                } else {
                    for (int c = 0; c < 4 && oc + c < N; c++) part_out[o0 + uint(c)] = v0[c];
                }
            }
            if (or1 < M) {
                ulong o1 = slice_base + ulong(or1) * uint(N) + uint(oc);
                float4 v1 = float4(D[n][4], D[n][5], D[n][6], D[n][7]);
                if (vec4_ok) {
                    *reinterpret_cast<device float4 *>(part_out + o1) = v1;
                } else {
                    for (int c = 0; c < 4 && oc + c < N; c++) part_out[o1 + uint(c)] = v1[c];
                }
            }
        }
    }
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
    threadgroup T Ws[2 * 64 * 72];                                                        \
    threadgroup uint Ws_ovf[8];                                                           \
    dfm_qmm_w4_staged64_part_impl<T>(x, w, s, b, part_out, p, Ws, Ws_ovf, tgid, sid, lid); \
}

DEFINE_QMM_STAGED64_PART(bf16, bfloat)
DEFINE_QMM_STAGED64_PART(f16,  half)
