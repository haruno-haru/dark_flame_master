#include "dfm_m4_common.h"

/* =========================================================================
 * Group A1: W4 & W8 Quantized Decode GEMV (M <= 8, 128-bit coalesced)
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_qmm_w4_gemv_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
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
    bool has_bias = (p.has_bias != 0u);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    if (M == 1u) {
        /* NR=1 (1 output row per simdgroup, 4 rows/TG) for maximum Apple10 occupancy + shift-free W4 dot */
        uint r0 = tgid_x * 4u + sid;
        if (r0 >= N) return;

        if (K == 0u) {
            if (lid == 0u) {
                float v0 = 0.0f;
                if constexpr (INPLACE) {
                    v0 += float(out[r0]);
                } else if (epilogue == 1u) {
                    v0 += float(res[r0]);
                }
                out[r0] = T(v0);
            }
            return;
        }

        uint k_words = K >> 3;
        uint k_quads = K >> 5;
        uint num_groups = K / p.group_size;
        uint qg_shift = dfm_qg_shift_w4(p.group_size);

        const device uint4 *w4_r0 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * k_words);
        const device T *s_r0 = scales + ulong(r0) * num_groups;
        const device T *b_r0 = has_bias ? (biases + ulong(r0) * num_groups) : s_r0;

        float acc0 = 0.0f;
        float sub_bias = has_bias ? 128.0f : 136.0f;

        if constexpr (!is_same_v<T, float>) {
            if ((ulong(x) & 7ul) == 0ul) {
                using Vec4 = vec<T, 4>;
                const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
                float4 acc4 = float4(0.0f);
                if (p.group_size == 64u && (K & 63u) == 0u) {
                    /* Amortized group-64 loop: dequantize each nibble with scale/bias before multiplying by x. */
                    for (uint g = lid; g < num_groups; g += 32u) {
                        uint q0 = g << 1;
                        uint4 wd0 = w4_r0[q0];
                        uint4 wd1 = w4_r0[q0 + 1u];
                        float sc = float(s_r0[g]);
                        float bi = has_bias ? float(b_r0[g]) : 0.0f;
                        uint xb = g << 4;

                        float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd0.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd0.x, sub_bias) * sc);
                        float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd0.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd0.x, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 0u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 1u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd0.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd0.y, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd0.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd0.y, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 2u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 3u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd0.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd0.z, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd0.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd0.z, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 4u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 5u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd0.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd0.w, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd0.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd0.w, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 6u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 7u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd1.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd1.x, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd1.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd1.x, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 8u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 9u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd1.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd1.y, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd1.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd1.y, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 10u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 11u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd1.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd1.z, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd1.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd1.z, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 12u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 13u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd1.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd1.w, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd1.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd1.w, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 14u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 15u]), w1, acc4);
                    }
                } else {
                    for (uint q = lid; q < k_quads; q += 32u) {
                        uint g = q >> qg_shift;
                        uint4 wd = w4_r0[q];
                        float sc = float(s_r0[g]);
                        float bi = has_bias ? float(b_r0[g]) : 0.0f;
                        uint xb = q << 3;

                        float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.x, sub_bias) * sc);
                        float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.x, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 0u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 1u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.y, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.y, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 2u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 3u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.z, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.z, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 4u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 5u]), w1, acc4);

                        w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.w, sub_bias) * sc);
                        w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.w, sub_bias) * sc);
                        acc4 = fma(float4(x4[xb + 6u]), w0, acc4);
                        acc4 = fma(float4(x4[xb + 7u]), w1, acc4);
                    }
                }
                acc0 = (acc4.x + acc4.y) + (acc4.z + acc4.w);
            } else {
                for (uint q = lid; q < k_quads; q += 32u) {
                    uint k_off = q << 5;
                    uint g = q >> qg_shift;
                    uint4 wd = w4_r0[q];
                    float sc = float(s_r0[g]);
                    float bi = has_bias ? float(b_r0[g]) : 0.0f;
                    float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.x, sub_bias) * sc);
                    float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.x, sub_bias) * sc);
                    float4 w2 = has_bias ? fma(dfm_unpack_w4_lo4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.y, sub_bias) * sc);
                    float4 w3 = has_bias ? fma(dfm_unpack_w4_hi4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.y, sub_bias) * sc);
                    float4 w4 = has_bias ? fma(dfm_unpack_w4_lo4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.z, sub_bias) * sc);
                    float4 w5 = has_bias ? fma(dfm_unpack_w4_hi4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.z, sub_bias) * sc);
                    float4 w6 = has_bias ? fma(dfm_unpack_w4_lo4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.w, sub_bias) * sc);
                    float4 w7 = has_bias ? fma(dfm_unpack_w4_hi4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.w, sub_bias) * sc);
                    float4 d = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]) * w0;
                    d = fma(float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]), w1, d);
                    d = fma(float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]), w2, d);
                    d = fma(float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]), w3, d);
                    d = fma(float4(x[k_off + 16], x[k_off + 17], x[k_off + 18], x[k_off + 19]), w4, d);
                    d = fma(float4(x[k_off + 20], x[k_off + 21], x[k_off + 22], x[k_off + 23]), w5, d);
                    d = fma(float4(x[k_off + 24], x[k_off + 25], x[k_off + 26], x[k_off + 27]), w6, d);
                    d = fma(float4(x[k_off + 28], x[k_off + 29], x[k_off + 30], x[k_off + 31]), w7, d);
                    acc0 += (d.x + d.y) + (d.z + d.w);
                }
            }
        } else {
            for (uint q = lid; q < k_quads; q += 32u) {
                uint k_off = q << 5;
                uint g = q >> qg_shift;
                uint4 wd = w4_r0[q];
                float sc = float(s_r0[g]);
                float bi = has_bias ? float(b_r0[g]) : 0.0f;
                float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.x, sub_bias) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.x, sub_bias) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w4_lo4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.y, sub_bias) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w4_hi4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.y, sub_bias) * sc);
                float4 w4 = has_bias ? fma(dfm_unpack_w4_lo4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.z, sub_bias) * sc);
                float4 w5 = has_bias ? fma(dfm_unpack_w4_hi4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.z, sub_bias) * sc);
                float4 w6 = has_bias ? fma(dfm_unpack_w4_lo4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.w, sub_bias) * sc);
                float4 w7 = has_bias ? fma(dfm_unpack_w4_hi4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.w, sub_bias) * sc);
                float4 x0 = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]);
                float4 x1 = float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]);
                float4 x2 = float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]);
                float4 x3 = float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]);
                float4 x4v = float4(x[k_off + 16], x[k_off + 17], x[k_off + 18], x[k_off + 19]);
                float4 x5 = float4(x[k_off + 20], x[k_off + 21], x[k_off + 22], x[k_off + 23]);
                float4 x6 = float4(x[k_off + 24], x[k_off + 25], x[k_off + 26], x[k_off + 27]);
                float4 x7 = float4(x[k_off + 28], x[k_off + 29], x[k_off + 30], x[k_off + 31]);
                float4 d = x0 * w0;
                d = fma(x1, w1, d);
                d = fma(x2, w2, d);
                d = fma(x3, w3, d);
                d = fma(x4v, w4, d);
                d = fma(x5, w5, d);
                d = fma(x6, w6, d);
                d = fma(x7, w7, d);
                acc0 += (d.x + d.y) + (d.z + d.w);
            }
        }

        acc0 = simd_sum(acc0);

        if (lid == 0u) {
            if constexpr (INPLACE) {
                acc0 += float(out[r0]);
            } else if (epilogue == 1u) {
                acc0 += float(res[r0]);
            }
            out[r0] = T(acc0);
        }
        return;
    }

    /* Multi-row decode (2 <= M <= 8): 1 output row per simdgroup, reuse unpacked weights across M */
    uint r = tgid_x * 4u + sid;
    if (r >= N) return;

    if (K == 0u) {
        if (lid == 0u) {
            for (uint m = 0u; m < M; m++) {
                ulong o_idx = ulong(m) * N + r;
                float v = 0.0f;
                if constexpr (INPLACE) {
                    v += float(out[o_idx]);
                } else if (epilogue == 1u) {
                    v += float(res[o_idx]);
                }
                out[o_idx] = T(v);
            }
        }
        return;
    }

    uint k_words = K >> 3;
    uint k_quads = K >> 5;
    uint num_groups = K / p.group_size;
    uint qg_shift = dfm_qg_shift_w4(p.group_size);
    float sub_bias = has_bias ? 128.0f : 136.0f;

    const device uint4 *w4_r = reinterpret_cast<const device uint4 *>(w_packed + ulong(r) * k_words);
    const device T *s_r = scales + ulong(r) * num_groups;
    const device T *b_r = has_bias ? (biases + ulong(r) * num_groups) : s_r;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint q = lid; q < k_quads; q += 32u) {
        uint k_off = q << 5;
        uint g = q >> qg_shift;
        uint4 wd = w4_r[q];
        float sc = float(s_r[g]);
        float bi = has_bias ? float(b_r[g]) : 0.0f;

        float4 w0 = has_bias ? fma(dfm_unpack_w4_lo4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.x, sub_bias) * sc);
        float4 w1 = has_bias ? fma(dfm_unpack_w4_hi4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.x, sub_bias) * sc);
        float4 w2 = has_bias ? fma(dfm_unpack_w4_lo4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.y, sub_bias) * sc);
        float4 w3 = has_bias ? fma(dfm_unpack_w4_hi4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.y, sub_bias) * sc);
        float4 w4 = has_bias ? fma(dfm_unpack_w4_lo4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.z, sub_bias) * sc);
        float4 w5 = has_bias ? fma(dfm_unpack_w4_hi4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.z, sub_bias) * sc);
        float4 w6 = has_bias ? fma(dfm_unpack_w4_lo4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(wd.w, sub_bias) * sc);
        float4 w7 = has_bias ? fma(dfm_unpack_w4_hi4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(wd.w, sub_bias) * sc);

        for (uint m = 0u; m < M; m++) {
            const device T *xm = x + ulong(m) * K + k_off;
            float4 d = float4(xm[0], xm[1], xm[2], xm[3]) * w0;
            d = fma(float4(xm[4], xm[5], xm[6], xm[7]), w1, d);
            d = fma(float4(xm[8], xm[9], xm[10], xm[11]), w2, d);
            d = fma(float4(xm[12], xm[13], xm[14], xm[15]), w3, d);
            d = fma(float4(xm[16], xm[17], xm[18], xm[19]), w4, d);
            d = fma(float4(xm[20], xm[21], xm[22], xm[23]), w5, d);
            d = fma(float4(xm[24], xm[25], xm[26], xm[27]), w6, d);
            d = fma(float4(xm[28], xm[29], xm[30], xm[31]), w7, d);
            acc[m] += (d.x + d.y) + (d.z + d.w);
        }
    }

    for (uint m = 0u; m < M; m++) {
        float v = simd_sum(acc[m]);
        if (lid == 0u) {
            ulong o_idx = ulong(m) * N + r;
            if constexpr (INPLACE) {
                v += float(out[o_idx]);
            } else if (epilogue == 1u) {
                v += float(res[o_idx]);
            }
            out[o_idx] = T(v);
        }
    }
}

template <typename T, bool INPLACE>
static void dfm_qmm_w8_gemv_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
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
    bool has_bias = (p.has_bias != 0u);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    if (M == 1u) {
        uint r0 = (tgid_x * 4u + sid) * 2u;
        uint r1 = r0 + 1u;
        if (r0 >= N) return;

        if (K == 0u) {
            if (lid == 0u) {
                float v0 = 0.0f;
                if constexpr (INPLACE) v0 += float(out[r0]);
                else if (epilogue == 1u) v0 += float(res[r0]);
                out[r0] = T(v0);
                if (r1 < N) {
                    float v1 = 0.0f;
                    if constexpr (INPLACE) v1 += float(out[r1]);
                    else if (epilogue == 1u) v1 += float(res[r1]);
                    out[r1] = T(v1);
                }
            }
            return;
        }

        uint k_words = K >> 2;
        uint k_quads = K >> 4;
        uint num_groups = K / p.group_size;
        uint qg_shift = dfm_qg_shift_w8(p.group_size);
        float sub_bias = has_bias ? 0.0f : 128.0f;
        bool has_r1 = (r1 < N);

        const device uint4 *w4_r0 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * k_words);
        const device uint4 *w4_r1 = has_r1
            ? reinterpret_cast<const device uint4 *>(w_packed + ulong(r1) * k_words)
            : w4_r0;
        const device T *s_r0 = scales + ulong(r0) * num_groups;
        const device T *s_r1 = has_r1 ? (scales + ulong(r1) * num_groups) : s_r0;
        const device T *b_r0 = has_bias ? (biases + ulong(r0) * num_groups) : s_r0;
        const device T *b_r1 = (has_bias && has_r1) ? (biases + ulong(r1) * num_groups) : b_r0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint q = lid; q < k_quads; q += 32u) {
            uint k_off = q << 4;
            uint g = q >> qg_shift;

            float4 x0 = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]);
            float4 x1 = float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]);
            float4 x2 = float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]);
            float4 x3 = float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]);

            {
                uint4 wd = w4_r0[q];
                float sc = float(s_r0[g]);
                float bi = has_bias ? float(b_r0[g]) : 0.0f;
                float4 w0 = has_bias ? fma(dfm_unpack_w8_4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.x, sub_bias) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w8_4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.y, sub_bias) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w8_4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.z, sub_bias) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w8_4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.w, sub_bias) * sc);
                float4 d = x0 * w0;
                d = fma(x1, w1, d);
                d = fma(x2, w2, d);
                d = fma(x3, w3, d);
                acc0 += (d.x + d.y) + (d.z + d.w);
            }
            if (has_r1) {
                uint4 wd = w4_r1[q];
                float sc = float(s_r1[g]);
                float bi = has_bias ? float(b_r1[g]) : 0.0f;
                float4 w0 = has_bias ? fma(dfm_unpack_w8_4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.x, sub_bias) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w8_4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.y, sub_bias) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w8_4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.z, sub_bias) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w8_4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.w, sub_bias) * sc);
                float4 d = x0 * w0;
                d = fma(x1, w1, d);
                d = fma(x2, w2, d);
                d = fma(x3, w3, d);
                acc1 += (d.x + d.y) + (d.z + d.w);
            }
        }

        acc0 = simd_sum(acc0);
        if (has_r1) acc1 = simd_sum(acc1);

        if (lid == 0u) {
            if constexpr (INPLACE) acc0 += float(out[r0]);
            else if (epilogue == 1u) acc0 += float(res[r0]);
            out[r0] = T(acc0);
            if (has_r1) {
                if constexpr (INPLACE) acc1 += float(out[r1]);
                else if (epilogue == 1u) acc1 += float(res[r1]);
                out[r1] = T(acc1);
            }
        }
        return;
    }

    uint r = tgid_x * 4u + sid;
    if (r >= N) return;

    if (K == 0u) {
        if (lid == 0u) {
            for (uint m = 0u; m < M; m++) {
                ulong o_idx = ulong(m) * N + r;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = T(v);
            }
        }
        return;
    }

    uint k_words = K >> 2;
    uint k_quads = K >> 4;
    uint num_groups = K / p.group_size;
    uint qg_shift = dfm_qg_shift_w8(p.group_size);
    float sub_bias = has_bias ? 0.0f : 128.0f;

    const device uint4 *w4_r = reinterpret_cast<const device uint4 *>(w_packed + ulong(r) * k_words);
    const device T *s_r = scales + ulong(r) * num_groups;
    const device T *b_r = has_bias ? (biases + ulong(r) * num_groups) : s_r;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint q = lid; q < k_quads; q += 32u) {
        uint k_off = q << 4;
        uint g = q >> qg_shift;
        uint4 wd = w4_r[q];
        float sc = float(s_r[g]);
        float bi = has_bias ? float(b_r[g]) : 0.0f;
        float4 w0 = has_bias ? fma(dfm_unpack_w8_4(wd.x, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.x, sub_bias) * sc);
        float4 w1 = has_bias ? fma(dfm_unpack_w8_4(wd.y, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.y, sub_bias) * sc);
        float4 w2 = has_bias ? fma(dfm_unpack_w8_4(wd.z, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.z, sub_bias) * sc);
        float4 w3 = has_bias ? fma(dfm_unpack_w8_4(wd.w, sub_bias), sc, bi) : (dfm_unpack_w8_4(wd.w, sub_bias) * sc);

        for (uint m = 0u; m < M; m++) {
            const device T *xm = x + ulong(m) * K + k_off;
            float4 d = float4(xm[0], xm[1], xm[2], xm[3]) * w0;
            d = fma(float4(xm[4], xm[5], xm[6], xm[7]), w1, d);
            d = fma(float4(xm[8], xm[9], xm[10], xm[11]), w2, d);
            d = fma(float4(xm[12], xm[13], xm[14], xm[15]), w3, d);
            acc[m] += (d.x + d.y) + (d.z + d.w);
        }
    }

    for (uint m = 0u; m < M; m++) {
        float v = simd_sum(acc[m]);
        if (lid == 0u) {
            ulong o_idx = ulong(m) * N + r;
            if constexpr (INPLACE) v += float(out[o_idx]);
            else if (epilogue == 1u) v += float(res[o_idx]);
            out[o_idx] = T(v);
        }
    }
}

#define DEFINE_QMM_GEMV_KERNELS(SFX, T)                                                   \
kernel void dfm_m4_qmm_w4_gemv_##SFX(                                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_impl<T, false>(x, w, s, b, res, out, p, tgid_x, sid, lid);            \
}                                                                                         \
kernel void dfm_m4_qmm_w4_gemv_##SFX##_inplace(                                           \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_impl<T, true>(x, w, s, b, res, out, p, tgid_x, sid, lid);             \
}                                                                                         \
kernel void dfm_m4_qmm_w8_gemv_##SFX(                                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w8_gemv_impl<T, false>(x, w, s, b, res, out, p, tgid_x, sid, lid);            \
}                                                                                         \
kernel void dfm_m4_qmm_w8_gemv_##SFX##_inplace(                                           \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w8_gemv_impl<T, true>(x, w, s, b, res, out, p, tgid_x, sid, lid);             \
}

DEFINE_QMM_GEMV_KERNELS(bf16, bfloat)
DEFINE_QMM_GEMV_KERNELS(f16, half)
DEFINE_QMM_GEMV_KERNELS(f32, float)

/* =========================================================================
 * Dedicated Minimal-Register W4 Decode GEMV (M=1, group_size=64, 2 SG/TG)
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_qmm_w4_gemv_g64_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    uint r0 = tgid_x * 2u + sid;
    if (r0 >= p.N) return;

    uint K = p.K;
    uint num_groups = K >> 6;
    uint k_quads = K >> 5;
    bool has_bias = (p.has_bias != 0u);

    const device uint4 *w4 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * (K >> 3));
    const device T *s_r = scales + ulong(r0) * num_groups;
    const device T *b_r = has_bias ? (biases + ulong(r0) * num_groups) : s_r;
    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);

    float4 acc4 = float4(0.0f);
    if (has_bias) {
        for (uint q = lid; q < k_quads; q += 32u) {
            uint g = q >> 1;
            float sc = float(s_r[g]);
            float bi = float(b_r[g]);
            uint4 wd = w4[q];
            uint xb = q << 3;

            #define DFM_G64_AFF(W, OFF) do {                                                \
                ushort lo_ = ushort(W);                                                     \
                ushort hi_ = ushort((W) >> 16);                                             \
                float4 q0_ = float4(lo_ & 0xFu, (lo_ >> 4) & 0xFu, (lo_ >> 8) & 0xFu, lo_ >> 12); \
                float4 q1_ = float4(hi_ & 0xFu, (hi_ >> 4) & 0xFu, (hi_ >> 8) & 0xFu, hi_ >> 12); \
                acc4 = fma(float4(x4[xb + (OFF)]), fma(q0_, sc, bi), acc4);                 \
                acc4 = fma(float4(x4[xb + (OFF) + 1u]), fma(q1_, sc, bi), acc4);            \
            } while (0)
            DFM_G64_AFF(wd.x, 0u);
            DFM_G64_AFF(wd.y, 2u);
            DFM_G64_AFF(wd.z, 4u);
            DFM_G64_AFF(wd.w, 6u);
            #undef DFM_G64_AFF
        }
    } else {
        for (uint q = lid; q < k_quads; q += 32u) {
            uint g = q >> 1;
            float sc = float(s_r[g]);
            uint4 wd = w4[q];
            uint xb = q << 3;

            #define DFM_G64_SYM(W, OFF) do {                                                \
                ushort lo_ = ushort(W);                                                     \
                ushort hi_ = ushort((W) >> 16);                                             \
                float4 q0_ = float4(int(lo_ & 0xFu) - 8, int((lo_ >> 4) & 0xFu) - 8, int((lo_ >> 8) & 0xFu) - 8, int(lo_ >> 12) - 8); \
                float4 q1_ = float4(int(hi_ & 0xFu) - 8, int((hi_ >> 4) & 0xFu) - 8, int((hi_ >> 8) & 0xFu) - 8, int(hi_ >> 12) - 8); \
                acc4 = fma(float4(x4[xb + (OFF)]), q0_ * sc, acc4);                         \
                acc4 = fma(float4(x4[xb + (OFF) + 1u]), q1_ * sc, acc4);                    \
            } while (0)
            DFM_G64_SYM(wd.x, 0u);
            DFM_G64_SYM(wd.y, 2u);
            DFM_G64_SYM(wd.z, 4u);
            DFM_G64_SYM(wd.w, 6u);
            #undef DFM_G64_SYM
        }
    }

    float acc = simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
    if (lid == 0u) {
        if constexpr (INPLACE) {
            acc += float(out[r0]);
        } else if (p.epilogue == 1u) {
            acc += float(res[r0]);
        }
        out[r0] = T(acc);
    }
}

#define DEFINE_W4_GEMV_G64(SFX, T)                                                        \
kernel void dfm_m4_qmm_w4_gemv_g64_##SFX(                                                 \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_g64_impl<T, false>(x, w, s, b, res, out, p, tgid_x, sid, lid);        \
}                                                                                         \
kernel void dfm_m4_qmm_w4_gemv_g64_##SFX##_inplace(                                       \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_g64_impl<T, true>(x, w, s, b, res, out, p, tgid_x, sid, lid);         \
}

DEFINE_W4_GEMV_G64(bf16, bfloat)
DEFINE_W4_GEMV_G64(f16,  half)

/* =========================================================================
 * Cooperative 4-Simdgroup 2-Row Exact W4 Decode GEMV (M=1, group_size=64)
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_qmm_w4_gemv_g64x2_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    threadgroup float *sm_acc,
    uint tgid_x,
    uint sid,
    uint lid
) {
    uint r0 = tgid_x * 2u;
    if (r0 >= p.N) return;

    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint K = p.K;
    uint num_groups = K >> 6;
    uint k_quads = K >> 5;
    uint k_words = K >> 3;
    bool has_bias = (p.has_bias != 0u);

    const device uint4 *w4_0 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * k_words);
    const device uint4 *w4_1 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r1) * k_words);
    const device T *s0 = scales + ulong(r0) * num_groups;
    const device T *s1 = scales + ulong(r1) * num_groups;
    const device T *b0 = has_bias ? (biases + ulong(r0) * num_groups) : s0;
    const device T *b1 = has_bias ? (biases + ulong(r1) * num_groups) : s1;
    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);

    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);

    if (has_bias) {
        for (uint q = sid * 32u + lid; q < k_quads; q += 128u) {
            uint g = q >> 1;
            uint xb = q << 3;
            uint4 wd0 = w4_0[q];
            float sc0 = float(s0[g]);
            float bi0 = float(b0[g]);
            uint4 wd1 = w4_1[q];
            float sc1 = float(s1[g]);
            float bi1 = float(b1[g]);
            float4 xv0 = float4(x4[xb + 0u]);
            float4 xv1 = float4(x4[xb + 1u]);
            float4 xv2 = float4(x4[xb + 2u]);
            float4 xv3 = float4(x4[xb + 3u]);
            float4 xv4 = float4(x4[xb + 4u]);
            float4 xv5 = float4(x4[xb + 5u]);
            float4 xv6 = float4(x4[xb + 6u]);
            float4 xv7 = float4(x4[xb + 7u]);
            a0 = dfm_w4_step_aff_exact(wd0, sc0, bi0, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, a0);
            a1 = dfm_w4_step_aff_exact(wd1, sc1, bi1, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, a1);
        }
    } else {
        for (uint q = sid * 32u + lid; q < k_quads; q += 128u) {
            uint g = q >> 1;
            uint xb = q << 3;
            uint4 wd0 = w4_0[q];
            float sc0 = float(s0[g]);
            uint4 wd1 = w4_1[q];
            float sc1 = float(s1[g]);
            float4 xv0 = float4(x4[xb + 0u]);
            float4 xv1 = float4(x4[xb + 1u]);
            float4 xv2 = float4(x4[xb + 2u]);
            float4 xv3 = float4(x4[xb + 3u]);
            float4 xv4 = float4(x4[xb + 4u]);
            float4 xv5 = float4(x4[xb + 5u]);
            float4 xv6 = float4(x4[xb + 6u]);
            float4 xv7 = float4(x4[xb + 7u]);
            a0 = dfm_w4_step_sym_exact(wd0, sc0, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, a0);
            a1 = dfm_w4_step_sym_exact(wd1, sc1, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, a1);
        }
    }

    float v0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
    float v1 = simd_sum((a1.x + a1.y) + (a1.z + a1.w));
    if (lid == 0u) {
        sm_acc[sid * 2u] = v0;
        sm_acc[sid * 2u + 1u] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid == 0u && lid < 2u) {
        if (lid == 0u || has_r1) {
            uint ri = r0 + lid;
            float acc = (sm_acc[lid] + sm_acc[2u + lid]) + (sm_acc[4u + lid] + sm_acc[6u + lid]);
            if constexpr (INPLACE) {
                acc += float(out[ri]);
            } else if (p.epilogue == 1u) {
                acc += float(res[ri]);
            }
            out[ri] = T(acc);
        }
    }
}

#define DEFINE_W4_GEMV_G64X2(SFX, T)                                                      \
kernel void dfm_m4_qmm_w4_gemv_g64x2_##SFX(                                               \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_acc[8];                                                          \
    dfm_qmm_w4_gemv_g64x2_impl<T, false>(x, w, s, b, res, out, p, sm_acc, tgid_x, sid, lid); \
}                                                                                         \
kernel void dfm_m4_qmm_w4_gemv_g64x2_##SFX##_inplace(                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_acc[8];                                                          \
    dfm_qmm_w4_gemv_g64x2_impl<T, true>(x, w, s, b, res, out, p, sm_acc, tgid_x, sid, lid); \
}

DEFINE_W4_GEMV_G64X2(bf16, bfloat)
DEFINE_W4_GEMV_G64X2(f16,  half)

/* =========================================================================
 * Fused RMSNorm Prologue and/or Split-SwiGLU Epilogue W4 g64 Decode GEMV
 * ========================================================================= */

template <typename T>
static void dfm_qmm_w4_gemv_g64_rms_impl(
    const device T *x_raw,
    const device T *gamma,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    device T *out,
    constant QmmFusedParams &p,
    threadgroup float *sm_sq,
    threadgroup float *sm_acc,
    uint tgid_x,
    uint tid,
    uint sid,
    uint lid
) {
    uint r0 = tgid_x * 2u;
    if (r0 >= p.N) return;

    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint K = p.K;
    uint k_quads = K >> 5;
    uint num_groups = K >> 6;
    uint k_words = K >> 3;
    float eps = as_type<float>(p.eps_bits);
    float denom = as_type<float>(p.denom_bits);

    bool active_k = (tid < k_quads);
    uint g_idx = tid >> 1;

    /* Issue cold-DRAM weight & metadata loads before the RMSNorm reduction barrier. */
    uint4 wd0 = uint4(0u), wd1 = uint4(0u);
    float sc0 = 0.0f, bi0 = 0.0f, sc1 = 0.0f, bi1 = 0.0f;
    if (active_k) {
        wd0 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * k_words)[tid];
        sc0 = float(scales[ulong(r0) * num_groups + g_idx]);
        bi0 = float(biases[ulong(r0) * num_groups + g_idx]);
        wd1 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r1) * k_words)[tid];
        sc1 = float(scales[ulong(r1) * num_groups + g_idx]);
        bi1 = float(biases[ulong(r1) * num_groups + g_idx]);
    }

    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_raw);
    const device Vec4 *g4 = reinterpret_cast<const device Vec4 *>(gamma);

    float4 xv0 = float4(0.0f), xv1 = float4(0.0f), xv2 = float4(0.0f), xv3 = float4(0.0f);
    float4 xv4 = float4(0.0f), xv5 = float4(0.0f), xv6 = float4(0.0f), xv7 = float4(0.0f);
    float sq = 0.0f;
    if (active_k) {
        uint xb = tid << 3;
        xv0 = float4(x4[xb + 0u]); sq = fma(xv0.x, xv0.x, fma(xv0.y, xv0.y, fma(xv0.z, xv0.z, fma(xv0.w, xv0.w, sq))));
        xv1 = float4(x4[xb + 1u]); sq = fma(xv1.x, xv1.x, fma(xv1.y, xv1.y, fma(xv1.z, xv1.z, fma(xv1.w, xv1.w, sq))));
        xv2 = float4(x4[xb + 2u]); sq = fma(xv2.x, xv2.x, fma(xv2.y, xv2.y, fma(xv2.z, xv2.z, fma(xv2.w, xv2.w, sq))));
        xv3 = float4(x4[xb + 3u]); sq = fma(xv3.x, xv3.x, fma(xv3.y, xv3.y, fma(xv3.z, xv3.z, fma(xv3.w, xv3.w, sq))));
        xv4 = float4(x4[xb + 4u]); sq = fma(xv4.x, xv4.x, fma(xv4.y, xv4.y, fma(xv4.z, xv4.z, fma(xv4.w, xv4.w, sq))));
        xv5 = float4(x4[xb + 5u]); sq = fma(xv5.x, xv5.x, fma(xv5.y, xv5.y, fma(xv5.z, xv5.z, fma(xv5.w, xv5.w, sq))));
        xv6 = float4(x4[xb + 6u]); sq = fma(xv6.x, xv6.x, fma(xv6.y, xv6.y, fma(xv6.z, xv6.z, fma(xv6.w, xv6.w, sq))));
        xv7 = float4(x4[xb + 7u]); sq = fma(xv7.x, xv7.x, fma(xv7.y, xv7.y, fma(xv7.z, xv7.z, fma(xv7.w, xv7.w, sq))));
    }
    float inv_rms = dfm_rms_norm_inv_rms_sg<4u>(sq, sm_sq, sid, lid, denom, eps);

    float s0 = 0.0f;
    float s1 = 0.0f;
    if (active_k) {
        uint xb = tid << 3;
        xv0 = float4(Vec4((xv0 * inv_rms) * float4(g4[xb + 0u])));
        xv1 = float4(Vec4((xv1 * inv_rms) * float4(g4[xb + 1u])));
        xv2 = float4(Vec4((xv2 * inv_rms) * float4(g4[xb + 2u])));
        xv3 = float4(Vec4((xv3 * inv_rms) * float4(g4[xb + 3u])));
        xv4 = float4(Vec4((xv4 * inv_rms) * float4(g4[xb + 4u])));
        xv5 = float4(Vec4((xv5 * inv_rms) * float4(g4[xb + 5u])));
        xv6 = float4(Vec4((xv6 * inv_rms) * float4(g4[xb + 6u])));
        xv7 = float4(Vec4((xv7 * inv_rms) * float4(g4[xb + 7u])));
        float4 a0 = dfm_w4_step_aff_exact(wd0, sc0, bi0, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, float4(0.0f));
        s0 = (a0.x + a0.y) + (a0.z + a0.w);
        float4 a1 = dfm_w4_step_aff_exact(wd1, sc1, bi1, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, float4(0.0f));
        s1 = (a1.x + a1.y) + (a1.z + a1.w);
    }

    float v0 = simd_sum(s0);
    float v1 = simd_sum(s1);
    if (lid == 0u) {
        sm_acc[sid * 2u] = v0;
        sm_acc[sid * 2u + 1u] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid == 0u && lid < 2u) {
        if (lid == 0u || has_r1) {
            float acc = (sm_acc[lid] + sm_acc[2u + lid]) + (sm_acc[4u + lid] + sm_acc[6u + lid]);
            out[r0 + lid] = T(acc);
        }
    }
}

template <typename T>
static void dfm_qmm_w4_gemv_g64_swiglu_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    device T *out,
    constant QmmFusedParams &p,
    threadgroup float *sm_acc,
    uint tgid_x,
    uint sid,
    uint lid
) {
    uint ji = tgid_x;
    if (ji >= p.N) return;

    uint K = p.K;
    uint k_quads = K >> 5;
    uint num_groups = K >> 6;
    uint k_words = K >> 3;
    bool has_bias = (p.has_bias != 0u);
    bool silu_on_up = (p.flags & 1u) != 0u;
    uint rg = p.gate_off + ji;
    uint ru = p.up_off + ji;

    const device uint4 *wg = reinterpret_cast<const device uint4 *>(w_packed + ulong(rg) * k_words);
    const device uint4 *wu = reinterpret_cast<const device uint4 *>(w_packed + ulong(ru) * k_words);
    const device T *sg = scales + ulong(rg) * num_groups;
    const device T *su = scales + ulong(ru) * num_groups;
    const device T *bg = has_bias ? (biases + ulong(rg) * num_groups) : sg;
    const device T *bu = has_bias ? (biases + ulong(ru) * num_groups) : su;
    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);

    float4 ag = float4(0.0f);
    float4 au = float4(0.0f);
    if (has_bias) {
        for (uint q = sid * 32u + lid; q < k_quads; q += 128u) {
            uint g = q >> 1;
            uint xb = q << 3;
            uint4 wdg = wg[q];
            float scg = float(sg[g]);
            float big = float(bg[g]);
            uint4 wdu = wu[q];
            float scu = float(su[g]);
            float biu = float(bu[g]);
            float4 xv0 = float4(x4[xb + 0u]);
            float4 xv1 = float4(x4[xb + 1u]);
            float4 xv2 = float4(x4[xb + 2u]);
            float4 xv3 = float4(x4[xb + 3u]);
            float4 xv4 = float4(x4[xb + 4u]);
            float4 xv5 = float4(x4[xb + 5u]);
            float4 xv6 = float4(x4[xb + 6u]);
            float4 xv7 = float4(x4[xb + 7u]);
            ag = dfm_w4_step_aff_exact(wdg, scg, big, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, ag);
            au = dfm_w4_step_aff_exact(wdu, scu, biu, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, au);
        }
    } else {
        for (uint q = sid * 32u + lid; q < k_quads; q += 128u) {
            uint g = q >> 1;
            uint xb = q << 3;
            uint4 wdg = wg[q];
            float scg = float(sg[g]);
            uint4 wdu = wu[q];
            float scu = float(su[g]);
            float4 xv0 = float4(x4[xb + 0u]);
            float4 xv1 = float4(x4[xb + 1u]);
            float4 xv2 = float4(x4[xb + 2u]);
            float4 xv3 = float4(x4[xb + 3u]);
            float4 xv4 = float4(x4[xb + 4u]);
            float4 xv5 = float4(x4[xb + 5u]);
            float4 xv6 = float4(x4[xb + 6u]);
            float4 xv7 = float4(x4[xb + 7u]);
            ag = dfm_w4_step_sym_exact(wdg, scg, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, ag);
            au = dfm_w4_step_sym_exact(wdu, scu, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, au);
        }
    }

    float vg = simd_sum((ag.x + ag.y) + (ag.z + ag.w));
    float vu = simd_sum((au.x + au.y) + (au.z + au.w));
    if (lid == 0u) {
        sm_acc[sid * 2u] = vg;
        sm_acc[sid * 2u + 1u] = vu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid == 0u && lid == 0u) {
        float gsum = (sm_acc[0u] + sm_acc[2u]) + (sm_acc[4u] + sm_acc[6u]);
        float usum = (sm_acc[1u] + sm_acc[3u]) + (sm_acc[5u] + sm_acc[7u]);
        float gf = float(T(gsum));
        float uf = float(T(usum));
        float a = silu_on_up ? uf : gf;
        float b = silu_on_up ? gf : uf;
        float sg = float(T(1.0f / (1.0f + exp(-a))));
        float si = float(T(a * sg));
        out[ji] = T(si * b);
    }
}

template <typename T>
static void dfm_qmm_w4_gemv_g64_rms_swiglu_impl(
    const device T *x_raw,
    const device T *gamma,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    device T *out,
    constant QmmFusedParams &p,
    threadgroup float *sm_sq,
    threadgroup float *sm_acc,
    uint tgid_x,
    uint tid,
    uint sid,
    uint lid
) {
    uint ji = tgid_x;
    if (ji >= p.N) return;

    uint K = p.K;
    uint k_quads = K >> 5;
    uint num_groups = K >> 6;
    uint k_words = K >> 3;
    bool silu_on_up = (p.flags & 1u) != 0u;
    float eps = as_type<float>(p.eps_bits);
    float denom = as_type<float>(p.denom_bits);

    uint rg = p.gate_off + ji;
    uint ru = p.up_off + ji;
    bool active_k = (tid < k_quads);
    uint g_idx = tid >> 1;

    /* Issue gate & up cold-DRAM weight loads before the RMSNorm barrier. */
    uint4 wdg = uint4(0u), wdu = uint4(0u);
    float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
    if (active_k) {
        wdg = reinterpret_cast<const device uint4 *>(w_packed + ulong(rg) * k_words)[tid];
        scg = float(scales[ulong(rg) * num_groups + g_idx]);
        big = float(biases[ulong(rg) * num_groups + g_idx]);
        wdu = reinterpret_cast<const device uint4 *>(w_packed + ulong(ru) * k_words)[tid];
        scu = float(scales[ulong(ru) * num_groups + g_idx]);
        biu = float(biases[ulong(ru) * num_groups + g_idx]);
    }

    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_raw);
    const device Vec4 *g4 = reinterpret_cast<const device Vec4 *>(gamma);

    float4 xv0 = float4(0.0f), xv1 = float4(0.0f), xv2 = float4(0.0f), xv3 = float4(0.0f);
    float4 xv4 = float4(0.0f), xv5 = float4(0.0f), xv6 = float4(0.0f), xv7 = float4(0.0f);
    float sq = 0.0f;
    if (active_k) {
        uint xb = tid << 3;
        xv0 = float4(x4[xb + 0u]); sq = fma(xv0.x, xv0.x, fma(xv0.y, xv0.y, fma(xv0.z, xv0.z, fma(xv0.w, xv0.w, sq))));
        xv1 = float4(x4[xb + 1u]); sq = fma(xv1.x, xv1.x, fma(xv1.y, xv1.y, fma(xv1.z, xv1.z, fma(xv1.w, xv1.w, sq))));
        xv2 = float4(x4[xb + 2u]); sq = fma(xv2.x, xv2.x, fma(xv2.y, xv2.y, fma(xv2.z, xv2.z, fma(xv2.w, xv2.w, sq))));
        xv3 = float4(x4[xb + 3u]); sq = fma(xv3.x, xv3.x, fma(xv3.y, xv3.y, fma(xv3.z, xv3.z, fma(xv3.w, xv3.w, sq))));
        xv4 = float4(x4[xb + 4u]); sq = fma(xv4.x, xv4.x, fma(xv4.y, xv4.y, fma(xv4.z, xv4.z, fma(xv4.w, xv4.w, sq))));
        xv5 = float4(x4[xb + 5u]); sq = fma(xv5.x, xv5.x, fma(xv5.y, xv5.y, fma(xv5.z, xv5.z, fma(xv5.w, xv5.w, sq))));
        xv6 = float4(x4[xb + 6u]); sq = fma(xv6.x, xv6.x, fma(xv6.y, xv6.y, fma(xv6.z, xv6.z, fma(xv6.w, xv6.w, sq))));
        xv7 = float4(x4[xb + 7u]); sq = fma(xv7.x, xv7.x, fma(xv7.y, xv7.y, fma(xv7.z, xv7.z, fma(xv7.w, xv7.w, sq))));
    }
    float inv_rms = dfm_rms_norm_inv_rms_sg<4u>(sq, sm_sq, sid, lid, denom, eps);

    float sg = 0.0f;
    float su = 0.0f;
    if (active_k) {
        uint xb = tid << 3;
        xv0 = float4(Vec4((xv0 * inv_rms) * float4(g4[xb + 0u])));
        xv1 = float4(Vec4((xv1 * inv_rms) * float4(g4[xb + 1u])));
        xv2 = float4(Vec4((xv2 * inv_rms) * float4(g4[xb + 2u])));
        xv3 = float4(Vec4((xv3 * inv_rms) * float4(g4[xb + 3u])));
        xv4 = float4(Vec4((xv4 * inv_rms) * float4(g4[xb + 4u])));
        xv5 = float4(Vec4((xv5 * inv_rms) * float4(g4[xb + 5u])));
        xv6 = float4(Vec4((xv6 * inv_rms) * float4(g4[xb + 6u])));
        xv7 = float4(Vec4((xv7 * inv_rms) * float4(g4[xb + 7u])));
        float4 ag = dfm_w4_step_aff_exact(wdg, scg, big, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, float4(0.0f));
        sg = (ag.x + ag.y) + (ag.z + ag.w);
        float4 au = dfm_w4_step_aff_exact(wdu, scu, biu, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, float4(0.0f));
        su = (au.x + au.y) + (au.z + au.w);
    }

    float vg = simd_sum(sg);
    float vu = simd_sum(su);
    if (lid == 0u) {
        sm_acc[sid * 2u] = vg;
        sm_acc[sid * 2u + 1u] = vu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid == 0u && lid == 0u) {
        float gsum = (sm_acc[0u] + sm_acc[2u]) + (sm_acc[4u] + sm_acc[6u]);
        float usum = (sm_acc[1u] + sm_acc[3u]) + (sm_acc[5u] + sm_acc[7u]);
        float gf = float(T(gsum));
        float uf = float(T(usum));
        float a = silu_on_up ? uf : gf;
        float b = silu_on_up ? gf : uf;
        float sg = float(T(1.0f / (1.0f + exp(-a))));
        float si = float(T(a * sg));
        out[ji] = T(si * b);
    }
}

#define DEFINE_W4_GEMV_G64_FUSED(SFX, T)                                                  \
kernel void dfm_m4_qmm_w4_gemv_g64_rms_##SFX(                                             \
    const device T *x [[buffer(0)]],                                                      \
    const device T *gamma [[buffer(1)]],                                                  \
    const device uint *w [[buffer(2)]],                                                   \
    const device T *s [[buffer(3)]],                                                      \
    const device T *b [[buffer(4)]],                                                      \
    device T *out [[buffer(5)]],                                                          \
    constant QmmFusedParams &p [[buffer(6)]],                                             \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[4];                                                           \
    threadgroup float sm_acc[8];                                                          \
    dfm_qmm_w4_gemv_g64_rms_impl<T>(                                                      \
        x, gamma, w, s, b, out, p, sm_sq, sm_acc, tgid_x, tid, sid, lid                   \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_qmm_w4_gemv_g64_swiglu_##SFX(                                          \
    const device T *x [[buffer(0)]],                                                      \
    const device T *gamma [[buffer(1)]],                                                  \
    const device uint *w [[buffer(2)]],                                                   \
    const device T *s [[buffer(3)]],                                                      \
    const device T *b [[buffer(4)]],                                                      \
    device T *out [[buffer(5)]],                                                          \
    constant QmmFusedParams &p [[buffer(6)]],                                             \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    (void)gamma;                                                                          \
    threadgroup float sm_acc[8];                                                          \
    dfm_qmm_w4_gemv_g64_swiglu_impl<T>(                                                   \
        x, w, s, b, out, p, sm_acc, tgid_x, sid, lid                                      \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_qmm_w4_gemv_g64_rms_swiglu_##SFX(                                      \
    const device T *x [[buffer(0)]],                                                      \
    const device T *gamma [[buffer(1)]],                                                  \
    const device uint *w [[buffer(2)]],                                                   \
    const device T *s [[buffer(3)]],                                                      \
    const device T *b [[buffer(4)]],                                                      \
    device T *out [[buffer(5)]],                                                          \
    constant QmmFusedParams &p [[buffer(6)]],                                             \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[4];                                                           \
    threadgroup float sm_acc[8];                                                          \
    dfm_qmm_w4_gemv_g64_rms_swiglu_impl<T>(                                               \
        x, gamma, w, s, b, out, p, sm_sq, sm_acc, tgid_x, tid, sid, lid                   \
    );                                                                                    \
}

DEFINE_W4_GEMV_G64_FUSED(bf16, bfloat)
DEFINE_W4_GEMV_G64_FUSED(f16,  half)

/* =========================================================================
 * Short-K Subgroup-Local Exact W4 g64 Decode GEMV (8 or 16 lanes/row)
 * ========================================================================= */

template <typename T, bool INPLACE, uint LANES_PER_ROW>
static void dfm_qmm_w4_gemv_shortk_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *res,
    device T *out,
    constant QmmParams &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    constexpr uint ROWS_PER_SG = 32u / LANES_PER_ROW;
    constexpr uint ROWS_PER_TG = 4u * ROWS_PER_SG;
    uint row_in_sg = lid / LANES_PER_ROW;
    uint lane_in_row = lid & (LANES_PER_ROW - 1u);
    uint r0 = tgid_x * ROWS_PER_TG + sid * ROWS_PER_SG + row_in_sg;
    if (r0 >= p.N) return;

    uint K = p.K;
    uint num_groups = K >> 6;
    uint k_quads = K >> 5;
    uint k_words = K >> 3;
    bool has_bias = (p.has_bias != 0u);

    const device uint4 *w4 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * ulong(k_words));
    const device T *s_r = scales + ulong(r0) * ulong(num_groups);
    const device T *b_r = has_bias ? (biases + ulong(r0) * ulong(num_groups)) : s_r;
    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);

    float4 acc4 = float4(0.0f);
    if (has_bias) {
        for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
            uint g = q >> 1;
            float sc = float(s_r[g]);
            float bi = float(b_r[g]);
            uint4 wd = w4[q];
            uint xb = q << 3;
            acc4 = dfm_w4_step_aff_exact(
                wd, sc, bi,
                float4(x4[xb + 0u]), float4(x4[xb + 1u]),
                float4(x4[xb + 2u]), float4(x4[xb + 3u]),
                float4(x4[xb + 4u]), float4(x4[xb + 5u]),
                float4(x4[xb + 6u]), float4(x4[xb + 7u]),
                acc4
            );
        }
    } else {
        for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
            uint g = q >> 1;
            float sc = float(s_r[g]);
            uint4 wd = w4[q];
            uint xb = q << 3;
            acc4 = dfm_w4_step_sym_exact(
                wd, sc,
                float4(x4[xb + 0u]), float4(x4[xb + 1u]),
                float4(x4[xb + 2u]), float4(x4[xb + 3u]),
                float4(x4[xb + 4u]), float4(x4[xb + 5u]),
                float4(x4[xb + 6u]), float4(x4[xb + 7u]),
                acc4
            );
        }
    }

    float acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    if constexpr (LANES_PER_ROW == 16u) {
        acc += simd_shuffle_xor(acc, 8);
    }

    if (lane_in_row == 0u) {
        if constexpr (INPLACE) {
            acc += float(out[r0]);
        } else if (p.epilogue == 1u) {
            acc += float(res[r0]);
        }
        out[r0] = T(acc);
    }
}

#define DEFINE_W4_GEMV_SHORTK(LANES, SFX, T)                                              \
kernel void dfm_m4_qmm_w4_gemv_shortk##LANES##_##SFX(                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_shortk_impl<T, false, LANES##u>(x, w, s, b, res, out, p, tgid_x, sid, lid); \
}                                                                                         \
kernel void dfm_m4_qmm_w4_gemv_shortk##LANES##_##SFX##_inplace(                           \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w4_gemv_shortk_impl<T, true, LANES##u>(x, w, s, b, res, out, p, tgid_x, sid, lid); \
}

DEFINE_W4_GEMV_SHORTK(8,  bf16, bfloat)
DEFINE_W4_GEMV_SHORTK(8,  f16,  half)
DEFINE_W4_GEMV_SHORTK(16, bf16, bfloat)
DEFINE_W4_GEMV_SHORTK(16, f16,  half)

/* =========================================================================
 * Fused Short-K W4 g64 Decode GEMV + Optional Scaled-SiLU Prologue +
 * Sigmoid-Gated Group-Mean Epilogue (K <= 256, 1 <= G <= 8)
 * ========================================================================= */

template <typename T>
static void dfm_qmm_w4_gemv_shortk8_gmix_impl(
    const device T *x_raw,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device T *aux,
    device T *out,
    constant QmmShortkGmixParams &p,
    threadgroup float *sm_x,
    uint tgid_x,
    uint tid,
    uint sid,
    uint lid
) {
    uint N_out = p.N_out;
    uint K = p.K;
    uint G = p.G;
    bool has_bias = (p.has_bias != 0u);
    bool pro_silu = (p.flags & 1u) != 0u;
    bool out_mean = (p.flags & 2u) != 0u;
    bool round_inter = (p.flags & 4u) != 0u;
    float pro_div = pro_silu ? float(T(as_type<float>(p.pro_div_bits))) : 1.0f;
    float out_div = out_mean ? float(T(as_type<float>(p.out_div_bits))) : 1.0f;

    /* Load (and optionally scaled-SiLU activate) x_raw[x_off..x_off+K-1] into SMEM once. */
    for (uint k = tid; k < K; k += 128u) {
        float v = float(x_raw[ulong(p.x_off) + ulong(k)]);
        if (pro_silu) {
            float sc = float(T(v / pro_div));
            float sg = float(T(1.0f / (1.0f + exp(-sc))));
            v = float(T(sc * sg));
        }
        sm_x[k] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_groups = K >> 6;
    uint k_quads = K >> 5;
    uint k_words = K >> 3;

    /* Fast 4-group-per-SG layout: 8 lanes/row x 4 groups = 32 lanes -> 1 SG produces 1 channel d! */
    if (G == 4u) {
        uint d = tgid_x * 4u + sid;
        if (d >= N_out) return;
        uint g_idx = lid >> 3;
        uint lane = lid & 7u;
        ulong row = ulong(g_idx) * ulong(N_out) + ulong(d);

        const device uint4 *w4 = reinterpret_cast<const device uint4 *>(w_packed + row * ulong(k_words));
        const device T *s_r = scales + row * ulong(num_groups);
        const device T *b_r = has_bias ? (biases + row * ulong(num_groups)) : s_r;
        const threadgroup float4 *x4 = reinterpret_cast<const threadgroup float4 *>(sm_x);

        float4 acc4 = float4(0.0f);
        if (has_bias) {
            for (uint q = lane; q < k_quads; q += 8u) {
                uint gq = q >> 1;
                float sc = float(s_r[gq]);
                float bi = float(b_r[gq]);
                uint4 wd = w4[q];
                uint xb = q << 3;
                acc4 = dfm_w4_step_aff_exact(
                    wd, sc, bi,
                    x4[xb + 0u], x4[xb + 1u], x4[xb + 2u], x4[xb + 3u],
                    x4[xb + 4u], x4[xb + 5u], x4[xb + 6u], x4[xb + 7u],
                    acc4
                );
            }
        } else {
            for (uint q = lane; q < k_quads; q += 8u) {
                uint gq = q >> 1;
                float sc = float(s_r[gq]);
                uint4 wd = w4[q];
                uint xb = q << 3;
                acc4 = dfm_w4_step_sym_exact(
                    wd, sc,
                    x4[xb + 0u], x4[xb + 1u], x4[xb + 2u], x4[xb + 3u],
                    x4[xb + 4u], x4[xb + 5u], x4[xb + 6u], x4[xb + 7u],
                    acc4
                );
            }
        }

        float dot_v = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        dot_v += simd_shuffle_xor(dot_v, 1);
        dot_v += simd_shuffle_xor(dot_v, 2);
        dot_v += simd_shuffle_xor(dot_v, 4);

        float prod = 0.0f;
        if (lane == 0u) {
            float up_t = float(T(dot_v));
            float sv = 1.0f / (1.0f + exp(-up_t));
            float av = float(aux[row]);
            if (round_inter) {
                sv = float(T(sv));
                prod = float(T(sv * av));
            } else {
                prod = sv * av;
            }
        }
        /* Reduce across the 4 groups (lanes 0, 8, 16, 24) in registers with zero barriers. */
        prod += simd_shuffle_xor(prod, 8);
        prod += simd_shuffle_xor(prod, 16);

        if (lid == 0u) {
            float res_v = prod;
            if (out_mean) {
                if (round_inter) res_v = float(T(res_v));
                res_v = res_v / out_div;
            }
            out[d] = T(res_v);
        }
        return;
    }

    /* General path for arbitrary 1 <= G <= 8: 4 channels/SG (16 channels/TG), 8 lanes/channel. */
    uint ch_in_sg = lid >> 3;
    uint lane = lid & 7u;
    uint d = tgid_x * 16u + sid * 4u + ch_in_sg;
    if (d >= N_out) return;

    const threadgroup float4 *x4 = reinterpret_cast<const threadgroup float4 *>(sm_x);
    float sum_g = 0.0f;
    for (uint g_idx = 0u; g_idx < G; g_idx++) {
        ulong row = ulong(g_idx) * ulong(N_out) + ulong(d);
        const device uint4 *w4 = reinterpret_cast<const device uint4 *>(w_packed + row * ulong(k_words));
        const device T *s_r = scales + row * ulong(num_groups);
        const device T *b_r = has_bias ? (biases + row * ulong(num_groups)) : s_r;

        float4 acc4 = float4(0.0f);
        if (has_bias) {
            for (uint q = lane; q < k_quads; q += 8u) {
                uint gq = q >> 1;
                float sc = float(s_r[gq]);
                float bi = float(b_r[gq]);
                uint4 wd = w4[q];
                uint xb = q << 3;
                acc4 = dfm_w4_step_aff_exact(
                    wd, sc, bi,
                    x4[xb + 0u], x4[xb + 1u], x4[xb + 2u], x4[xb + 3u],
                    x4[xb + 4u], x4[xb + 5u], x4[xb + 6u], x4[xb + 7u],
                    acc4
                );
            }
        } else {
            for (uint q = lane; q < k_quads; q += 8u) {
                uint gq = q >> 1;
                float sc = float(s_r[gq]);
                uint4 wd = w4[q];
                uint xb = q << 3;
                acc4 = dfm_w4_step_sym_exact(
                    wd, sc,
                    x4[xb + 0u], x4[xb + 1u], x4[xb + 2u], x4[xb + 3u],
                    x4[xb + 4u], x4[xb + 5u], x4[xb + 6u], x4[xb + 7u],
                    acc4
                );
            }
        }
        float dot_v = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        dot_v += simd_shuffle_xor(dot_v, 1);
        dot_v += simd_shuffle_xor(dot_v, 2);
        dot_v += simd_shuffle_xor(dot_v, 4);
        if (lane == 0u) {
            float up_t = float(T(dot_v));
            float sv = 1.0f / (1.0f + exp(-up_t));
            float av = float(aux[row]);
            if (round_inter) {
                sv = float(T(sv));
                sum_g += float(T(sv * av));
            } else {
                sum_g = fma(sv, av, sum_g);
            }
        }
    }
    if (lane == 0u) {
        float res_v = sum_g;
        if (out_mean) {
            if (round_inter) res_v = float(T(res_v));
            res_v = res_v / out_div;
        }
        out[d] = T(res_v);
    }
}

#define DEFINE_W4_GEMV_SHORTK8_GMIX(SFX, T)                                               \
kernel void dfm_m4_qmm_w4_gemv_shortk8_gmix_##SFX(                                        \
    const device T *x_raw [[buffer(0)]],                                                  \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *aux [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmShortkGmixParams &p [[buffer(6)]],                                        \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    alignas(16) threadgroup float sm_x[256];                                              \
    dfm_qmm_w4_gemv_shortk8_gmix_impl<T>(                                                 \
        x_raw, w, s, b, aux, out, p, sm_x, tgid_x, tid, sid, lid                          \
    );                                                                                    \
}

DEFINE_W4_GEMV_SHORTK8_GMIX(bf16, bfloat)
DEFINE_W4_GEMV_SHORTK8_GMIX(f16,  half)

/* =========================================================================
 * Narrow-N Multi-Simdgroup W4 g64 Decode GEMV (1 TG / row, 8 SGs = 256 lanes)
 * ========================================================================= */

template <typename T>
static void dfm_qmm_w4_gemv_g64_narrow_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    device T *out,
    constant QmmParams &p,
    threadgroup float *sm_acc,
    uint tgid_x,
    uint tid,
    uint sid,
    uint lid
) {
    uint r0 = tgid_x;
    if (r0 >= p.N) return;

    uint K = p.K;
    uint num_groups = K >> 6;
    uint k_quads = K >> 5;
    uint k_words = K >> 3;
    bool has_bias = (p.has_bias != 0u);

    const device uint4 *w4 = reinterpret_cast<const device uint4 *>(w_packed + ulong(r0) * k_words);
    const device T *s_r = scales + ulong(r0) * num_groups;
    const device T *b_r = has_bias ? (biases + ulong(r0) * num_groups) : s_r;
    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);

    float4 acc4 = float4(0.0f);
    if (has_bias) {
        for (uint q = tid; q < k_quads; q += 256u) {
            uint g = q >> 1;
            uint xb = q << 3;
            acc4 = dfm_w4_step_aff_exact(
                w4[q], float(s_r[g]), float(b_r[g]),
                float4(x4[xb + 0u]), float4(x4[xb + 1u]),
                float4(x4[xb + 2u]), float4(x4[xb + 3u]),
                float4(x4[xb + 4u]), float4(x4[xb + 5u]),
                float4(x4[xb + 6u]), float4(x4[xb + 7u]),
                acc4
            );
        }
    } else {
        for (uint q = tid; q < k_quads; q += 256u) {
            uint g = q >> 1;
            uint xb = q << 3;
            acc4 = dfm_w4_step_sym_exact(
                w4[q], float(s_r[g]),
                float4(x4[xb + 0u]), float4(x4[xb + 1u]),
                float4(x4[xb + 2u]), float4(x4[xb + 3u]),
                float4(x4[xb + 4u]), float4(x4[xb + 5u]),
                float4(x4[xb + 6u]), float4(x4[xb + 7u]),
                acc4
            );
        }
    }

    float v = simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
    if (lid == 0u) sm_acc[sid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid == 0u && lid == 0u) {
        float acc = ((sm_acc[0] + sm_acc[1]) + (sm_acc[2] + sm_acc[3])) +
                    ((sm_acc[4] + sm_acc[5]) + (sm_acc[6] + sm_acc[7]));
        out[r0] = T(acc);
    }
}

#define DEFINE_W4_GEMV_G64_NARROW(SFX, T)                                                 \
kernel void dfm_m4_qmm_w4_gemv_g64_narrow_##SFX(                                          \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    (void)res;                                                                            \
    threadgroup float sm_acc[8];                                                          \
    dfm_qmm_w4_gemv_g64_narrow_impl<T>(x, w, s, b, out, p, sm_acc, tgid_x, tid, sid, lid); \
}

DEFINE_W4_GEMV_G64_NARROW(bf16, bfloat)
DEFINE_W4_GEMV_G64_NARROW(f16,  half)

/* =========================================================================
 * Fused W4 g64 SwiGLU Decode GEMV + Independent Auxiliary Sibling GEMV
 * (Shared input x; TGs 0..N_main-1 compute SwiGLU, N_main..N_main+N_aux-1
 *  compute 1 auxiliary row per TG across all 4 simdgroups)
 * ========================================================================= */

template <typename T>
__attribute__((always_inline)) static inline void dfm_qmm_w4_gemv_g64_swiglu_aux_impl(
    const device T *x,
    const device uint *w_main,
    const device T *s_main,
    const device T *b_main,
    const device uint *w_aux,
    const device T *s_aux,
    const device T *b_aux,
    device T *out_main,
    device T *out_aux,
    constant QmmSwigluAuxParams &p,
    threadgroup float *sm_acc,
    uint tgid_x,
    uint sid,
    uint lid
) {
    uint K = p.K;
    uint k_quads = K >> 5;
    uint num_groups = K >> 6;
    uint k_words = K >> 3;
    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);

    if (tgid_x < p.N_main) {
        uint ji = tgid_x;
        bool silu_on_up = (p.flags & 1u) != 0u;
        bool main_bias = (p.flags & 2u) != 0u;
        uint rg = p.gate_off + ji;
        uint ru = p.up_off + ji;

        const device uint4 *wg = reinterpret_cast<const device uint4 *>(w_main + ulong(rg) * k_words);
        const device uint4 *wu = reinterpret_cast<const device uint4 *>(w_main + ulong(ru) * k_words);
        const device T *sg = s_main + ulong(rg) * num_groups;
        const device T *su = s_main + ulong(ru) * num_groups;
        const device T *bg = main_bias ? (b_main + ulong(rg) * num_groups) : sg;
        const device T *bu = main_bias ? (b_main + ulong(ru) * num_groups) : su;

        float4 ag = float4(0.0f);
        float4 au = float4(0.0f);
        if (main_bias) {
            for (uint q = sid * 32u + lid; q < k_quads; q += 128u) {
                uint g = q >> 1;
                uint xb = q << 3;
                uint4 wdg = wg[q];
                float scg = float(sg[g]);
                float big = float(bg[g]);
                uint4 wdu = wu[q];
                float scu = float(su[g]);
                float biu = float(bu[g]);
                float4 xv0 = float4(x4[xb + 0u]);
                float4 xv1 = float4(x4[xb + 1u]);
                float4 xv2 = float4(x4[xb + 2u]);
                float4 xv3 = float4(x4[xb + 3u]);
                float4 xv4 = float4(x4[xb + 4u]);
                float4 xv5 = float4(x4[xb + 5u]);
                float4 xv6 = float4(x4[xb + 6u]);
                float4 xv7 = float4(x4[xb + 7u]);
                ag = dfm_w4_step_aff_exact(wdg, scg, big, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, ag);
                au = dfm_w4_step_aff_exact(wdu, scu, biu, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, au);
            }
        } else {
            for (uint q = sid * 32u + lid; q < k_quads; q += 128u) {
                uint g = q >> 1;
                uint xb = q << 3;
                uint4 wdg = wg[q];
                float scg = float(sg[g]);
                uint4 wdu = wu[q];
                float scu = float(su[g]);
                float4 xv0 = float4(x4[xb + 0u]);
                float4 xv1 = float4(x4[xb + 1u]);
                float4 xv2 = float4(x4[xb + 2u]);
                float4 xv3 = float4(x4[xb + 3u]);
                float4 xv4 = float4(x4[xb + 4u]);
                float4 xv5 = float4(x4[xb + 5u]);
                float4 xv6 = float4(x4[xb + 6u]);
                float4 xv7 = float4(x4[xb + 7u]);
                ag = dfm_w4_step_sym_exact(wdg, scg, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, ag);
                au = dfm_w4_step_sym_exact(wdu, scu, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, au);
            }
        }

        float vg = simd_sum((ag.x + ag.y) + (ag.z + ag.w));
        float vu = simd_sum((au.x + au.y) + (au.z + au.w));
        if (lid == 0u) {
            sm_acc[sid * 2u] = vg;
            sm_acc[sid * 2u + 1u] = vu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sid == 0u && lid == 0u) {
            float gsum = (sm_acc[0u] + sm_acc[2u]) + (sm_acc[4u] + sm_acc[6u]);
            float usum = (sm_acc[1u] + sm_acc[3u]) + (sm_acc[5u] + sm_acc[7u]);
            float gf = float(T(gsum));
            float uf = float(T(usum));
            float a = silu_on_up ? uf : gf;
            float b = silu_on_up ? gf : uf;
            float sig = float(T(1.0f / (1.0f + exp(-a))));
            float si = float(T(a * sig));
            out_main[ji] = T(si * b);
        }
        return;
    }

    uint ai = tgid_x - p.N_main;
    if (ai >= p.N_aux) return;

    bool aux_bias = (p.flags & 4u) != 0u;
    const device uint4 *wa = reinterpret_cast<const device uint4 *>(w_aux + ulong(ai) * k_words);
    const device T *sa = s_aux + ulong(ai) * num_groups;
    const device T *ba = aux_bias ? (b_aux + ulong(ai) * num_groups) : sa;

    float4 acc4 = float4(0.0f);
    if (aux_bias) {
        for (uint q = sid * 32u + lid; q < k_quads; q += 128u) {
            uint g = q >> 1;
            uint xb = q << 3;
            acc4 = dfm_w4_step_aff_exact(
                wa[q], float(sa[g]), float(ba[g]),
                float4(x4[xb + 0u]), float4(x4[xb + 1u]),
                float4(x4[xb + 2u]), float4(x4[xb + 3u]),
                float4(x4[xb + 4u]), float4(x4[xb + 5u]),
                float4(x4[xb + 6u]), float4(x4[xb + 7u]),
                acc4
            );
        }
    } else {
        for (uint q = sid * 32u + lid; q < k_quads; q += 128u) {
            uint g = q >> 1;
            uint xb = q << 3;
            acc4 = dfm_w4_step_sym_exact(
                wa[q], float(sa[g]),
                float4(x4[xb + 0u]), float4(x4[xb + 1u]),
                float4(x4[xb + 2u]), float4(x4[xb + 3u]),
                float4(x4[xb + 4u]), float4(x4[xb + 5u]),
                float4(x4[xb + 6u]), float4(x4[xb + 7u]),
                acc4
            );
        }
    }

    float va = simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
    if (lid == 0u) sm_acc[sid] = va;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid == 0u && lid == 0u) {
        out_aux[ai] = T((sm_acc[0u] + sm_acc[1u]) + (sm_acc[2u] + sm_acc[3u]));
    }
}

#define DEFINE_W4_GEMV_G64_SWIGLU_AUX(SFX, T)                                             \
kernel void dfm_m4_qmm_w4_gemv_g64_swiglu_aux_##SFX(                                      \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w_main [[buffer(1)]],                                              \
    const device T *s_main [[buffer(2)]],                                                 \
    const device T *b_main [[buffer(3)]],                                                 \
    const device uint *w_aux [[buffer(4)]],                                               \
    const device T *s_aux [[buffer(5)]],                                                  \
    const device T *b_aux [[buffer(6)]],                                                  \
    device T *out_main [[buffer(7)]],                                                     \
    device T *out_aux [[buffer(8)]],                                                      \
    constant QmmSwigluAuxParams &p [[buffer(9)]],                                         \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_acc[8];                                                          \
    dfm_qmm_w4_gemv_g64_swiglu_aux_impl<T>(                                               \
        x, w_main, s_main, b_main, w_aux, s_aux, b_aux, out_main, out_aux, p,             \
        sm_acc, tgid_x, sid, lid                                                          \
    );                                                                                    \
}

DEFINE_W4_GEMV_G64_SWIGLU_AUX(bf16, bfloat)
DEFINE_W4_GEMV_G64_SWIGLU_AUX(f16,  half)

/* =========================================================================
 * Group A1b: W3 & W6 MLX Bitstream Quantized Decode GEMV (M <= 8)
 *   - 3-bit: 32 weights = 3 uint words (12 bytes), 8 weights per 24-bit chunk
 *   - 6-bit: 32 weights = 6 uint words (24 bytes), 4 weights per 24-bit chunk
 * ========================================================================= */

template <typename T, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_qmm_w3_gemv_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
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
    bool has_bias = (p.has_bias != 0u);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    uint r = tgid_x * 4u + sid;
    if (r >= N) return;

    if (K == 0u) {
        if (lid == 0u) {
            for (uint m = 0u; m < M; m++) {
                ulong o_idx = ulong(m) * N + r;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = T(v);
            }
        }
        return;
    }

    uint k_words = (K * 3u) >> 5;
    uint k_blks = K >> 5;
    uint num_groups = K / p.group_size;
    uint qg_shift = dfm_qg_shift_w4(p.group_size);

    const device uint *w_r = w_packed + ulong(r) * k_words;
    const device T *s_r = scales + ulong(r) * num_groups;
    const device T *b_r = has_bias ? (biases + ulong(r) * num_groups) : s_r;

    if (M == 1u) {
        float acc0 = 0.0f;
        if constexpr (!is_same_v<T, float>) {
            if ((ulong(x) & 7ul) == 0ul) {
                using Vec4 = vec<T, 4>;
                const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
                float4 acc4 = float4(0.0f);
                if (has_bias) {
                    for (uint q = lid; q < k_blks; q += 32u) {
                        uint g = q >> qg_shift;
                        float sc = float(s_r[g]);
                        float bi = float(b_r[g]);
                        const device uint *wp = w_r + q * 3u;
                        uint v0, v1, v2, v3;
                        dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                        uint xb = q << 3;
                        acc4 = fma(float4(x4[xb + 0u]), fma(dfm_unpack_w3_lo4(v0), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 1u]), fma(dfm_unpack_w3_hi4(v0), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 2u]), fma(dfm_unpack_w3_lo4(v1), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 3u]), fma(dfm_unpack_w3_hi4(v1), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 4u]), fma(dfm_unpack_w3_lo4(v2), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 5u]), fma(dfm_unpack_w3_hi4(v2), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 6u]), fma(dfm_unpack_w3_lo4(v3), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 7u]), fma(dfm_unpack_w3_hi4(v3), sc, bi), acc4);
                    }
                } else {
                    for (uint q = lid; q < k_blks; q += 32u) {
                        uint g = q >> qg_shift;
                        float sc = float(s_r[g]);
                        const device uint *wp = w_r + q * 3u;
                        uint v0, v1, v2, v3;
                        dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                        uint xb = q << 3;
                        acc4 = fma(float4(x4[xb + 0u]), (dfm_unpack_w3_lo4(v0) - 4.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 1u]), (dfm_unpack_w3_hi4(v0) - 4.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 2u]), (dfm_unpack_w3_lo4(v1) - 4.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 3u]), (dfm_unpack_w3_hi4(v1) - 4.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 4u]), (dfm_unpack_w3_lo4(v2) - 4.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 5u]), (dfm_unpack_w3_hi4(v2) - 4.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 6u]), (dfm_unpack_w3_lo4(v3) - 4.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 7u]), (dfm_unpack_w3_hi4(v3) - 4.0f) * sc, acc4);
                    }
                }
                acc0 = (acc4.x + acc4.y) + (acc4.z + acc4.w);
            } else {
                for (uint q = lid; q < k_blks; q += 32u) {
                    uint k_off = q << 5;
                    uint g = q >> qg_shift;
                    float sc = float(s_r[g]);
                    float bi = has_bias ? float(b_r[g]) : 0.0f;
                    const device uint *wp = w_r + q * 3u;
                    uint v0, v1, v2, v3;
                    dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                    float4 w0 = has_bias ? fma(dfm_unpack_w3_lo4(v0), sc, bi) : ((dfm_unpack_w3_lo4(v0) - 4.0f) * sc);
                    float4 w1 = has_bias ? fma(dfm_unpack_w3_hi4(v0), sc, bi) : ((dfm_unpack_w3_hi4(v0) - 4.0f) * sc);
                    float4 w2 = has_bias ? fma(dfm_unpack_w3_lo4(v1), sc, bi) : ((dfm_unpack_w3_lo4(v1) - 4.0f) * sc);
                    float4 w3 = has_bias ? fma(dfm_unpack_w3_hi4(v1), sc, bi) : ((dfm_unpack_w3_hi4(v1) - 4.0f) * sc);
                    float4 w4 = has_bias ? fma(dfm_unpack_w3_lo4(v2), sc, bi) : ((dfm_unpack_w3_lo4(v2) - 4.0f) * sc);
                    float4 w5 = has_bias ? fma(dfm_unpack_w3_hi4(v2), sc, bi) : ((dfm_unpack_w3_hi4(v2) - 4.0f) * sc);
                    float4 w6 = has_bias ? fma(dfm_unpack_w3_lo4(v3), sc, bi) : ((dfm_unpack_w3_lo4(v3) - 4.0f) * sc);
                    float4 w7 = has_bias ? fma(dfm_unpack_w3_hi4(v3), sc, bi) : ((dfm_unpack_w3_hi4(v3) - 4.0f) * sc);
                    float4 d = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]) * w0;
                    d = fma(float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]),  w1, d);
                    d = fma(float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]), w2, d);
                    d = fma(float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]), w3, d);
                    d = fma(float4(x[k_off + 16], x[k_off + 17], x[k_off + 18], x[k_off + 19]), w4, d);
                    d = fma(float4(x[k_off + 20], x[k_off + 21], x[k_off + 22], x[k_off + 23]), w5, d);
                    d = fma(float4(x[k_off + 24], x[k_off + 25], x[k_off + 26], x[k_off + 27]), w6, d);
                    d = fma(float4(x[k_off + 28], x[k_off + 29], x[k_off + 30], x[k_off + 31]), w7, d);
                    acc0 += (d.x + d.y) + (d.z + d.w);
                }
            }
        } else {
            for (uint q = lid; q < k_blks; q += 32u) {
                uint k_off = q << 5;
                uint g = q >> qg_shift;
                float sc = float(s_r[g]);
                float bi = has_bias ? float(b_r[g]) : 0.0f;
                const device uint *wp = w_r + q * 3u;
                uint v0, v1, v2, v3;
                dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                float4 w0 = has_bias ? fma(dfm_unpack_w3_lo4(v0), sc, bi) : ((dfm_unpack_w3_lo4(v0) - 4.0f) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w3_hi4(v0), sc, bi) : ((dfm_unpack_w3_hi4(v0) - 4.0f) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w3_lo4(v1), sc, bi) : ((dfm_unpack_w3_lo4(v1) - 4.0f) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w3_hi4(v1), sc, bi) : ((dfm_unpack_w3_hi4(v1) - 4.0f) * sc);
                float4 w4 = has_bias ? fma(dfm_unpack_w3_lo4(v2), sc, bi) : ((dfm_unpack_w3_lo4(v2) - 4.0f) * sc);
                float4 w5 = has_bias ? fma(dfm_unpack_w3_hi4(v2), sc, bi) : ((dfm_unpack_w3_hi4(v2) - 4.0f) * sc);
                float4 w6 = has_bias ? fma(dfm_unpack_w3_lo4(v3), sc, bi) : ((dfm_unpack_w3_lo4(v3) - 4.0f) * sc);
                float4 w7 = has_bias ? fma(dfm_unpack_w3_hi4(v3), sc, bi) : ((dfm_unpack_w3_hi4(v3) - 4.0f) * sc);
                float4 d = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]) * w0;
                d = fma(float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]),  w1, d);
                d = fma(float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]), w2, d);
                d = fma(float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]), w3, d);
                d = fma(float4(x[k_off + 16], x[k_off + 17], x[k_off + 18], x[k_off + 19]), w4, d);
                d = fma(float4(x[k_off + 20], x[k_off + 21], x[k_off + 22], x[k_off + 23]), w5, d);
                d = fma(float4(x[k_off + 24], x[k_off + 25], x[k_off + 26], x[k_off + 27]), w6, d);
                d = fma(float4(x[k_off + 28], x[k_off + 29], x[k_off + 30], x[k_off + 31]), w7, d);
                acc0 += (d.x + d.y) + (d.z + d.w);
            }
        }
        acc0 = simd_sum(acc0);
        if (lid == 0u) {
            if constexpr (INPLACE) acc0 += float(out[r]);
            else if (epilogue == 1u) acc0 += float(res[r]);
            out[r] = T(acc0);
        }
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (!is_same_v<T, float>) {
        if ((ulong(x) & 7ul) == 0ul) {
            using Vec4 = vec<T, 4>;
            uint k_vec4 = K >> 2;
            const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
            for (uint q = lid; q < k_blks; q += 32u) {
                uint xb = q << 3;
                uint g = q >> qg_shift;
                float sc = float(s_r[g]);
                float bi = has_bias ? float(b_r[g]) : 0.0f;
                const device uint *wp = w_r + q * 3u;
                uint v0, v1, v2, v3;
                dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                float4 w0 = has_bias ? fma(dfm_unpack_w3_lo4(v0), sc, bi) : ((dfm_unpack_w3_lo4(v0) - 4.0f) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w3_hi4(v0), sc, bi) : ((dfm_unpack_w3_hi4(v0) - 4.0f) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w3_lo4(v1), sc, bi) : ((dfm_unpack_w3_lo4(v1) - 4.0f) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w3_hi4(v1), sc, bi) : ((dfm_unpack_w3_hi4(v1) - 4.0f) * sc);
                float4 w4 = has_bias ? fma(dfm_unpack_w3_lo4(v2), sc, bi) : ((dfm_unpack_w3_lo4(v2) - 4.0f) * sc);
                float4 w5 = has_bias ? fma(dfm_unpack_w3_hi4(v2), sc, bi) : ((dfm_unpack_w3_hi4(v2) - 4.0f) * sc);
                float4 w6 = has_bias ? fma(dfm_unpack_w3_lo4(v3), sc, bi) : ((dfm_unpack_w3_lo4(v3) - 4.0f) * sc);
                float4 w7 = has_bias ? fma(dfm_unpack_w3_hi4(v3), sc, bi) : ((dfm_unpack_w3_hi4(v3) - 4.0f) * sc);
                for (uint m = 0u; m < M; m++) {
                    const device Vec4 *xm4 = x4 + ulong(m) * k_vec4 + xb;
                    float4 d = float4(xm4[0]) * w0;
                    d = fma(float4(xm4[1]), w1, d);
                    d = fma(float4(xm4[2]), w2, d);
                    d = fma(float4(xm4[3]), w3, d);
                    d = fma(float4(xm4[4]), w4, d);
                    d = fma(float4(xm4[5]), w5, d);
                    d = fma(float4(xm4[6]), w6, d);
                    d = fma(float4(xm4[7]), w7, d);
                    acc[m] += (d.x + d.y) + (d.z + d.w);
                }
            }
            for (uint m = 0u; m < M; m++) {
                float v = simd_sum(acc[m]);
                if (lid == 0u) {
                    ulong o_idx = ulong(m) * N + r;
                    if constexpr (INPLACE) v += float(out[o_idx]);
                    else if (epilogue == 1u) v += float(res[o_idx]);
                    out[o_idx] = T(v);
                }
            }
            return;
        }
    }
    for (uint q = lid; q < k_blks; q += 32u) {
        uint k_off = q << 5;
        uint g = q >> qg_shift;
        float sc = float(s_r[g]);
        float bi = has_bias ? float(b_r[g]) : 0.0f;
        const device uint *wp = w_r + q * 3u;
        uint v0, v1, v2, v3;
        dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
        float4 w0 = has_bias ? fma(dfm_unpack_w3_lo4(v0), sc, bi) : ((dfm_unpack_w3_lo4(v0) - 4.0f) * sc);
        float4 w1 = has_bias ? fma(dfm_unpack_w3_hi4(v0), sc, bi) : ((dfm_unpack_w3_hi4(v0) - 4.0f) * sc);
        float4 w2 = has_bias ? fma(dfm_unpack_w3_lo4(v1), sc, bi) : ((dfm_unpack_w3_lo4(v1) - 4.0f) * sc);
        float4 w3 = has_bias ? fma(dfm_unpack_w3_hi4(v1), sc, bi) : ((dfm_unpack_w3_hi4(v1) - 4.0f) * sc);
        float4 w4 = has_bias ? fma(dfm_unpack_w3_lo4(v2), sc, bi) : ((dfm_unpack_w3_lo4(v2) - 4.0f) * sc);
        float4 w5 = has_bias ? fma(dfm_unpack_w3_hi4(v2), sc, bi) : ((dfm_unpack_w3_hi4(v2) - 4.0f) * sc);
        float4 w6 = has_bias ? fma(dfm_unpack_w3_lo4(v3), sc, bi) : ((dfm_unpack_w3_lo4(v3) - 4.0f) * sc);
        float4 w7 = has_bias ? fma(dfm_unpack_w3_hi4(v3), sc, bi) : ((dfm_unpack_w3_hi4(v3) - 4.0f) * sc);
        for (uint m = 0u; m < M; m++) {
            const device T *xm = x + ulong(m) * K + k_off;
            float4 d = float4(xm[0], xm[1], xm[2], xm[3]) * w0;
            d = fma(float4(xm[4],  xm[5],  xm[6],  xm[7]),  w1, d);
            d = fma(float4(xm[8],  xm[9],  xm[10], xm[11]), w2, d);
            d = fma(float4(xm[12], xm[13], xm[14], xm[15]), w3, d);
            d = fma(float4(xm[16], xm[17], xm[18], xm[19]), w4, d);
            d = fma(float4(xm[20], xm[21], xm[22], xm[23]), w5, d);
            d = fma(float4(xm[24], xm[25], xm[26], xm[27]), w6, d);
            d = fma(float4(xm[28], xm[29], xm[30], xm[31]), w7, d);
            acc[m] += (d.x + d.y) + (d.z + d.w);
        }
    }

    for (uint m = 0u; m < M; m++) {
        float v = simd_sum(acc[m]);
        if (lid == 0u) {
            ulong o_idx = ulong(m) * N + r;
            if constexpr (INPLACE) v += float(out[o_idx]);
            else if (epilogue == 1u) v += float(res[o_idx]);
            out[o_idx] = T(v);
        }
    }
}

template <typename T, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_qmm_w6_gemv_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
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
    bool has_bias = (p.has_bias != 0u);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    uint r = tgid_x * 4u + sid;
    if (r >= N) return;

    if (K == 0u) {
        if (lid == 0u) {
            for (uint m = 0u; m < M; m++) {
                ulong o_idx = ulong(m) * N + r;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = T(v);
            }
        }
        return;
    }

    uint k_words = (K * 6u) >> 5;
    uint k_blks = K >> 5;
    uint num_groups = K / p.group_size;
    uint qg_shift = dfm_qg_shift_w4(p.group_size);

    const device uint *w_r = w_packed + ulong(r) * k_words;
    const device T *s_r = scales + ulong(r) * num_groups;
    const device T *b_r = has_bias ? (biases + ulong(r) * num_groups) : s_r;

    if (M == 1u) {
        float acc0 = 0.0f;
        if constexpr (!is_same_v<T, float>) {
            if ((ulong(x) & 7ul) == 0ul) {
                using Vec4 = vec<T, 4>;
                const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
                float4 acc4 = float4(0.0f);
                if (has_bias) {
                    for (uint q = lid; q < k_blks; q += 32u) {
                        uint g = q >> qg_shift;
                        float sc = float(s_r[g]);
                        float bi = float(b_r[g]);
                        const device uint *wp = w_r + q * 6u;
                        uint v0, v1, v2, v3, v4, v5, v6, v7;
                        dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                        dfm_split_3words_to_4x24(wp[3], wp[4], wp[5], v4, v5, v6, v7);
                        uint xb = q << 3;
                        acc4 = fma(float4(x4[xb + 0u]), fma(dfm_unpack_w6_4(v0), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 1u]), fma(dfm_unpack_w6_4(v1), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 2u]), fma(dfm_unpack_w6_4(v2), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 3u]), fma(dfm_unpack_w6_4(v3), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 4u]), fma(dfm_unpack_w6_4(v4), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 5u]), fma(dfm_unpack_w6_4(v5), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 6u]), fma(dfm_unpack_w6_4(v6), sc, bi), acc4);
                        acc4 = fma(float4(x4[xb + 7u]), fma(dfm_unpack_w6_4(v7), sc, bi), acc4);
                    }
                } else {
                    for (uint q = lid; q < k_blks; q += 32u) {
                        uint g = q >> qg_shift;
                        float sc = float(s_r[g]);
                        const device uint *wp = w_r + q * 6u;
                        uint v0, v1, v2, v3, v4, v5, v6, v7;
                        dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                        dfm_split_3words_to_4x24(wp[3], wp[4], wp[5], v4, v5, v6, v7);
                        uint xb = q << 3;
                        acc4 = fma(float4(x4[xb + 0u]), (dfm_unpack_w6_4(v0) - 32.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 1u]), (dfm_unpack_w6_4(v1) - 32.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 2u]), (dfm_unpack_w6_4(v2) - 32.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 3u]), (dfm_unpack_w6_4(v3) - 32.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 4u]), (dfm_unpack_w6_4(v4) - 32.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 5u]), (dfm_unpack_w6_4(v5) - 32.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 6u]), (dfm_unpack_w6_4(v6) - 32.0f) * sc, acc4);
                        acc4 = fma(float4(x4[xb + 7u]), (dfm_unpack_w6_4(v7) - 32.0f) * sc, acc4);
                    }
                }
                acc0 = (acc4.x + acc4.y) + (acc4.z + acc4.w);
            } else {
                for (uint q = lid; q < k_blks; q += 32u) {
                    uint k_off = q << 5;
                    uint g = q >> qg_shift;
                    float sc = float(s_r[g]);
                    float bi = has_bias ? float(b_r[g]) : 0.0f;
                    const device uint *wp = w_r + q * 6u;
                    uint v0, v1, v2, v3, v4, v5, v6, v7;
                    dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                    dfm_split_3words_to_4x24(wp[3], wp[4], wp[5], v4, v5, v6, v7);
                    float4 w0 = has_bias ? fma(dfm_unpack_w6_4(v0), sc, bi) : ((dfm_unpack_w6_4(v0) - 32.0f) * sc);
                    float4 w1 = has_bias ? fma(dfm_unpack_w6_4(v1), sc, bi) : ((dfm_unpack_w6_4(v1) - 32.0f) * sc);
                    float4 w2 = has_bias ? fma(dfm_unpack_w6_4(v2), sc, bi) : ((dfm_unpack_w6_4(v2) - 32.0f) * sc);
                    float4 w3 = has_bias ? fma(dfm_unpack_w6_4(v3), sc, bi) : ((dfm_unpack_w6_4(v3) - 32.0f) * sc);
                    float4 w4 = has_bias ? fma(dfm_unpack_w6_4(v4), sc, bi) : ((dfm_unpack_w6_4(v4) - 32.0f) * sc);
                    float4 w5 = has_bias ? fma(dfm_unpack_w6_4(v5), sc, bi) : ((dfm_unpack_w6_4(v5) - 32.0f) * sc);
                    float4 w6 = has_bias ? fma(dfm_unpack_w6_4(v6), sc, bi) : ((dfm_unpack_w6_4(v6) - 32.0f) * sc);
                    float4 w7 = has_bias ? fma(dfm_unpack_w6_4(v7), sc, bi) : ((dfm_unpack_w6_4(v7) - 32.0f) * sc);
                    float4 d = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]) * w0;
                    d = fma(float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]),  w1, d);
                    d = fma(float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]), w2, d);
                    d = fma(float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]), w3, d);
                    d = fma(float4(x[k_off + 16], x[k_off + 17], x[k_off + 18], x[k_off + 19]), w4, d);
                    d = fma(float4(x[k_off + 20], x[k_off + 21], x[k_off + 22], x[k_off + 23]), w5, d);
                    d = fma(float4(x[k_off + 24], x[k_off + 25], x[k_off + 26], x[k_off + 27]), w6, d);
                    d = fma(float4(x[k_off + 28], x[k_off + 29], x[k_off + 30], x[k_off + 31]), w7, d);
                    acc0 += (d.x + d.y) + (d.z + d.w);
                }
            }
        } else {
            for (uint q = lid; q < k_blks; q += 32u) {
                uint k_off = q << 5;
                uint g = q >> qg_shift;
                float sc = float(s_r[g]);
                float bi = has_bias ? float(b_r[g]) : 0.0f;
                const device uint *wp = w_r + q * 6u;
                uint v0, v1, v2, v3, v4, v5, v6, v7;
                dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                dfm_split_3words_to_4x24(wp[3], wp[4], wp[5], v4, v5, v6, v7);
                float4 w0 = has_bias ? fma(dfm_unpack_w6_4(v0), sc, bi) : ((dfm_unpack_w6_4(v0) - 32.0f) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w6_4(v1), sc, bi) : ((dfm_unpack_w6_4(v1) - 32.0f) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w6_4(v2), sc, bi) : ((dfm_unpack_w6_4(v2) - 32.0f) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w6_4(v3), sc, bi) : ((dfm_unpack_w6_4(v3) - 32.0f) * sc);
                float4 w4 = has_bias ? fma(dfm_unpack_w6_4(v4), sc, bi) : ((dfm_unpack_w6_4(v4) - 32.0f) * sc);
                float4 w5 = has_bias ? fma(dfm_unpack_w6_4(v5), sc, bi) : ((dfm_unpack_w6_4(v5) - 32.0f) * sc);
                float4 w6 = has_bias ? fma(dfm_unpack_w6_4(v6), sc, bi) : ((dfm_unpack_w6_4(v6) - 32.0f) * sc);
                float4 w7 = has_bias ? fma(dfm_unpack_w6_4(v7), sc, bi) : ((dfm_unpack_w6_4(v7) - 32.0f) * sc);
                float4 d = float4(x[k_off + 0],  x[k_off + 1],  x[k_off + 2],  x[k_off + 3]) * w0;
                d = fma(float4(x[k_off + 4],  x[k_off + 5],  x[k_off + 6],  x[k_off + 7]),  w1, d);
                d = fma(float4(x[k_off + 8],  x[k_off + 9],  x[k_off + 10], x[k_off + 11]), w2, d);
                d = fma(float4(x[k_off + 12], x[k_off + 13], x[k_off + 14], x[k_off + 15]), w3, d);
                d = fma(float4(x[k_off + 16], x[k_off + 17], x[k_off + 18], x[k_off + 19]), w4, d);
                d = fma(float4(x[k_off + 20], x[k_off + 21], x[k_off + 22], x[k_off + 23]), w5, d);
                d = fma(float4(x[k_off + 24], x[k_off + 25], x[k_off + 26], x[k_off + 27]), w6, d);
                d = fma(float4(x[k_off + 28], x[k_off + 29], x[k_off + 30], x[k_off + 31]), w7, d);
                acc0 += (d.x + d.y) + (d.z + d.w);
            }
        }
        acc0 = simd_sum(acc0);
        if (lid == 0u) {
            if constexpr (INPLACE) acc0 += float(out[r]);
            else if (epilogue == 1u) acc0 += float(res[r]);
            out[r] = T(acc0);
        }
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (!is_same_v<T, float>) {
        if ((ulong(x) & 7ul) == 0ul) {
            using Vec4 = vec<T, 4>;
            uint k_vec4 = K >> 2;
            const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
            for (uint q = lid; q < k_blks; q += 32u) {
                uint xb = q << 3;
                uint g = q >> qg_shift;
                float sc = float(s_r[g]);
                float bi = has_bias ? float(b_r[g]) : 0.0f;
                const device uint *wp = w_r + q * 6u;
                uint v0, v1, v2, v3, v4, v5, v6, v7;
                dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                dfm_split_3words_to_4x24(wp[3], wp[4], wp[5], v4, v5, v6, v7);
                float4 w0 = has_bias ? fma(dfm_unpack_w6_4(v0), sc, bi) : ((dfm_unpack_w6_4(v0) - 32.0f) * sc);
                float4 w1 = has_bias ? fma(dfm_unpack_w6_4(v1), sc, bi) : ((dfm_unpack_w6_4(v1) - 32.0f) * sc);
                float4 w2 = has_bias ? fma(dfm_unpack_w6_4(v2), sc, bi) : ((dfm_unpack_w6_4(v2) - 32.0f) * sc);
                float4 w3 = has_bias ? fma(dfm_unpack_w6_4(v3), sc, bi) : ((dfm_unpack_w6_4(v3) - 32.0f) * sc);
                float4 w4 = has_bias ? fma(dfm_unpack_w6_4(v4), sc, bi) : ((dfm_unpack_w6_4(v4) - 32.0f) * sc);
                float4 w5 = has_bias ? fma(dfm_unpack_w6_4(v5), sc, bi) : ((dfm_unpack_w6_4(v5) - 32.0f) * sc);
                float4 w6 = has_bias ? fma(dfm_unpack_w6_4(v6), sc, bi) : ((dfm_unpack_w6_4(v6) - 32.0f) * sc);
                float4 w7 = has_bias ? fma(dfm_unpack_w6_4(v7), sc, bi) : ((dfm_unpack_w6_4(v7) - 32.0f) * sc);
                for (uint m = 0u; m < M; m++) {
                    const device Vec4 *xm4 = x4 + ulong(m) * k_vec4 + xb;
                    float4 d = float4(xm4[0]) * w0;
                    d = fma(float4(xm4[1]), w1, d);
                    d = fma(float4(xm4[2]), w2, d);
                    d = fma(float4(xm4[3]), w3, d);
                    d = fma(float4(xm4[4]), w4, d);
                    d = fma(float4(xm4[5]), w5, d);
                    d = fma(float4(xm4[6]), w6, d);
                    d = fma(float4(xm4[7]), w7, d);
                    acc[m] += (d.x + d.y) + (d.z + d.w);
                }
            }
            for (uint m = 0u; m < M; m++) {
                float v = simd_sum(acc[m]);
                if (lid == 0u) {
                    ulong o_idx = ulong(m) * N + r;
                    if constexpr (INPLACE) v += float(out[o_idx]);
                    else if (epilogue == 1u) v += float(res[o_idx]);
                    out[o_idx] = T(v);
                }
            }
            return;
        }
    }
    for (uint q = lid; q < k_blks; q += 32u) {
        uint k_off = q << 5;
        uint g = q >> qg_shift;
        float sc = float(s_r[g]);
        float bi = has_bias ? float(b_r[g]) : 0.0f;
        const device uint *wp = w_r + q * 6u;
        uint v0, v1, v2, v3, v4, v5, v6, v7;
        dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
        dfm_split_3words_to_4x24(wp[3], wp[4], wp[5], v4, v5, v6, v7);
        float4 w0 = has_bias ? fma(dfm_unpack_w6_4(v0), sc, bi) : ((dfm_unpack_w6_4(v0) - 32.0f) * sc);
        float4 w1 = has_bias ? fma(dfm_unpack_w6_4(v1), sc, bi) : ((dfm_unpack_w6_4(v1) - 32.0f) * sc);
        float4 w2 = has_bias ? fma(dfm_unpack_w6_4(v2), sc, bi) : ((dfm_unpack_w6_4(v2) - 32.0f) * sc);
        float4 w3 = has_bias ? fma(dfm_unpack_w6_4(v3), sc, bi) : ((dfm_unpack_w6_4(v3) - 32.0f) * sc);
        float4 w4 = has_bias ? fma(dfm_unpack_w6_4(v4), sc, bi) : ((dfm_unpack_w6_4(v4) - 32.0f) * sc);
        float4 w5 = has_bias ? fma(dfm_unpack_w6_4(v5), sc, bi) : ((dfm_unpack_w6_4(v5) - 32.0f) * sc);
        float4 w6 = has_bias ? fma(dfm_unpack_w6_4(v6), sc, bi) : ((dfm_unpack_w6_4(v6) - 32.0f) * sc);
        float4 w7 = has_bias ? fma(dfm_unpack_w6_4(v7), sc, bi) : ((dfm_unpack_w6_4(v7) - 32.0f) * sc);
        for (uint m = 0u; m < M; m++) {
            const device T *xm = x + ulong(m) * K + k_off;
            float4 d = float4(xm[0], xm[1], xm[2], xm[3]) * w0;
            d = fma(float4(xm[4],  xm[5],  xm[6],  xm[7]),  w1, d);
            d = fma(float4(xm[8],  xm[9],  xm[10], xm[11]), w2, d);
            d = fma(float4(xm[12], xm[13], xm[14], xm[15]), w3, d);
            d = fma(float4(xm[16], xm[17], xm[18], xm[19]), w4, d);
            d = fma(float4(xm[20], xm[21], xm[22], xm[23]), w5, d);
            d = fma(float4(xm[24], xm[25], xm[26], xm[27]), w6, d);
            d = fma(float4(xm[28], xm[29], xm[30], xm[31]), w7, d);
            acc[m] += (d.x + d.y) + (d.z + d.w);
        }
    }

    for (uint m = 0u; m < M; m++) {
        float v = simd_sum(acc[m]);
        if (lid == 0u) {
            ulong o_idx = ulong(m) * N + r;
            if constexpr (INPLACE) v += float(out[o_idx]);
            else if (epilogue == 1u) v += float(res[o_idx]);
            out[o_idx] = T(v);
        }
    }
}

#define DEFINE_QMM_W36_GEMV_KERNELS(SFX, T)                                               \
kernel void dfm_m4_qmm_w3_gemv_##SFX(                                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w3_gemv_impl<T, false>(x, w, s, b, res, out, p, tgid_x, sid, lid);            \
}                                                                                         \
kernel void dfm_m4_qmm_w3_gemv_##SFX##_inplace(                                           \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w3_gemv_impl<T, true>(x, w, s, b, res, out, p, tgid_x, sid, lid);             \
}                                                                                         \
kernel void dfm_m4_qmm_w6_gemv_##SFX(                                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w6_gemv_impl<T, false>(x, w, s, b, res, out, p, tgid_x, sid, lid);            \
}                                                                                         \
kernel void dfm_m4_qmm_w6_gemv_##SFX##_inplace(                                           \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device T *res [[buffer(4)]],                                                    \
    device T *out [[buffer(5)]],                                                          \
    constant QmmParams &p [[buffer(6)]],                                                  \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qmm_w6_gemv_impl<T, true>(x, w, s, b, res, out, p, tgid_x, sid, lid);             \
}

DEFINE_QMM_W36_GEMV_KERNELS(bf16, bfloat)
DEFINE_QMM_W36_GEMV_KERNELS(f16,  half)
DEFINE_QMM_W36_GEMV_KERNELS(f32,  float)
