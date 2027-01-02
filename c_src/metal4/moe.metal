#include "dfm_m4_common.h"

/* =========================================================================
 * Native W4 group_size=64 Mixture-of-Experts Kernels
 * ========================================================================= */

static inline float dfm_moe_read_f32(const device uchar *buf, ulong idx, uint dtype) {
    if (dtype == 0u) return float(reinterpret_cast<const device bfloat *>(buf)[idx]);
    if (dtype == 1u) return float(reinterpret_cast<const device half *>(buf)[idx]);
    return reinterpret_cast<const device float *>(buf)[idx];
}

static inline long dfm_moe_read_idx(const device uchar *buf, ulong idx, uint is_s32) {
    if (is_s32 != 0u) {
        return long(reinterpret_cast<const device int *>(buf)[idx]);
    }
    return reinterpret_cast<const device long *>(buf)[idx];
}

template <typename T>
__attribute__((always_inline)) static inline float4 dfm_moe_w4_quad_aff(
    uint4 wd,
    float sc,
    float bi,
    const device vec<T, 4> *x4,
    uint xb,
    float4 acc
) {
    #define DFM_MOE_AFF(W, OFF) do {                                                    \
        ushort lo_ = ushort(W);                                                         \
        ushort hi_ = ushort((W) >> 16);                                                 \
        float4 q0_ = float4(lo_ & 0xFu, (lo_ >> 4) & 0xFu, (lo_ >> 8) & 0xFu, lo_ >> 12); \
        float4 q1_ = float4(hi_ & 0xFu, (hi_ >> 4) & 0xFu, (hi_ >> 8) & 0xFu, hi_ >> 12); \
        acc = fma(float4(x4[xb + (OFF)]), fma(q0_, sc, bi), acc);                       \
        acc = fma(float4(x4[xb + (OFF) + 1u]), fma(q1_, sc, bi), acc);                  \
    } while (0)
    DFM_MOE_AFF(wd.x, 0u);
    DFM_MOE_AFF(wd.y, 2u);
    DFM_MOE_AFF(wd.z, 4u);
    DFM_MOE_AFF(wd.w, 6u);
    #undef DFM_MOE_AFF
    return acc;
}

template <typename T>
__attribute__((always_inline)) static inline float4 dfm_moe_w4_quad_sym(
    uint4 wd,
    float sc,
    const device vec<T, 4> *x4,
    uint xb,
    float4 acc
) {
    #define DFM_MOE_SYM(W, OFF) do {                                                    \
        ushort lo_ = ushort(W);                                                         \
        ushort hi_ = ushort((W) >> 16);                                                 \
        float4 q0_ = float4(int(lo_ & 0xFu) - 8, int((lo_ >> 4) & 0xFu) - 8, int((lo_ >> 8) & 0xFu) - 8, int(lo_ >> 12) - 8); \
        float4 q1_ = float4(int(hi_ & 0xFu) - 8, int((hi_ >> 4) & 0xFu) - 8, int((hi_ >> 8) & 0xFu) - 8, int(hi_ >> 12) - 8); \
        acc = fma(float4(x4[xb + (OFF)]), q0_ * sc, acc);                               \
        acc = fma(float4(x4[xb + (OFF) + 1u]), q1_ * sc, acc);                          \
    } while (0)
    DFM_MOE_SYM(wd.x, 0u);
    DFM_MOE_SYM(wd.y, 2u);
    DFM_MOE_SYM(wd.z, 4u);
    DFM_MOE_SYM(wd.w, 6u);
    #undef DFM_MOE_SYM
    return acc;
}

template <typename T>
__attribute__((always_inline)) static inline float4 dfm_moe_w4_quad_scalar(
    uint4 wd,
    float sc,
    float bi,
    bool has_bias,
    const device T *x,
    uint k_off,
    float4 acc
) {
    float4 xv0 = float4(x[k_off + 0u],  x[k_off + 1u],  x[k_off + 2u],  x[k_off + 3u]);
    float4 xv1 = float4(x[k_off + 4u],  x[k_off + 5u],  x[k_off + 6u],  x[k_off + 7u]);
    float4 xv2 = float4(x[k_off + 8u],  x[k_off + 9u],  x[k_off + 10u], x[k_off + 11u]);
    float4 xv3 = float4(x[k_off + 12u], x[k_off + 13u], x[k_off + 14u], x[k_off + 15u]);
    float4 xv4 = float4(x[k_off + 16u], x[k_off + 17u], x[k_off + 18u], x[k_off + 19u]);
    float4 xv5 = float4(x[k_off + 20u], x[k_off + 21u], x[k_off + 22u], x[k_off + 23u]);
    float4 xv6 = float4(x[k_off + 24u], x[k_off + 25u], x[k_off + 26u], x[k_off + 27u]);
    float4 xv7 = float4(x[k_off + 28u], x[k_off + 29u], x[k_off + 30u], x[k_off + 31u]);
    if (has_bias) {
        return dfm_w4_step_aff_exact(wd, sc, bi, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, acc);
    }
    return dfm_w4_step_sym_exact(wd, sc, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, acc);
}

struct DfmMoePairAcc {
    float4 g;
    float4 u;
};

template <typename T>
static inline DfmMoePairAcc dfm_moe_w4_pair_quad_aff(
    uint4 wdg,
    float scg,
    float big,
    uint4 wdu,
    float scu,
    float biu,
    const device vec<T, 4> *x4,
    uint xb,
    DfmMoePairAcc acc
) {
    #define DFM_MOE_PAIR_AFF(WG, WU, OFF) do {                                          \
        float4 x0_ = float4(x4[xb + (OFF)]);                                            \
        float4 x1_ = float4(x4[xb + (OFF) + 1u]);                                       \
        ushort lg_ = ushort(WG);                                                        \
        ushort hg_ = ushort((WG) >> 16);                                                \
        float4 qg0_ = float4(lg_ & 0xFu, (lg_ >> 4) & 0xFu, (lg_ >> 8) & 0xFu, lg_ >> 12); \
        float4 qg1_ = float4(hg_ & 0xFu, (hg_ >> 4) & 0xFu, (hg_ >> 8) & 0xFu, hg_ >> 12); \
        acc.g = fma(x0_, fma(qg0_, scg, big), acc.g);                                   \
        acc.g = fma(x1_, fma(qg1_, scg, big), acc.g);                                   \
        ushort lu_ = ushort(WU);                                                        \
        ushort hu_ = ushort((WU) >> 16);                                                \
        float4 qu0_ = float4(lu_ & 0xFu, (lu_ >> 4) & 0xFu, (lu_ >> 8) & 0xFu, lu_ >> 12); \
        float4 qu1_ = float4(hu_ & 0xFu, (hu_ >> 4) & 0xFu, (hu_ >> 8) & 0xFu, hu_ >> 12); \
        acc.u = fma(x0_, fma(qu0_, scu, biu), acc.u);                                   \
        acc.u = fma(x1_, fma(qu1_, scu, biu), acc.u);                                   \
    } while (0)
    DFM_MOE_PAIR_AFF(wdg.x, wdu.x, 0u);
    DFM_MOE_PAIR_AFF(wdg.y, wdu.y, 2u);
    DFM_MOE_PAIR_AFF(wdg.z, wdu.z, 4u);
    DFM_MOE_PAIR_AFF(wdg.w, wdu.w, 6u);
    #undef DFM_MOE_PAIR_AFF
    return acc;
}

template <typename T>
static inline DfmMoePairAcc dfm_moe_w4_pair_quad_sym(
    uint4 wdg,
    float scg,
    uint4 wdu,
    float scu,
    const device vec<T, 4> *x4,
    uint xb,
    DfmMoePairAcc acc
) {
    #define DFM_MOE_PAIR_SYM(WG, WU, OFF) do {                                          \
        float4 x0_ = float4(x4[xb + (OFF)]);                                            \
        float4 x1_ = float4(x4[xb + (OFF) + 1u]);                                       \
        ushort lg_ = ushort(WG);                                                        \
        ushort hg_ = ushort((WG) >> 16);                                                \
        float4 qg0_ = float4(int(lg_ & 0xFu) - 8, int((lg_ >> 4) & 0xFu) - 8, int((lg_ >> 8) & 0xFu) - 8, int(lg_ >> 12) - 8); \
        float4 qg1_ = float4(int(hg_ & 0xFu) - 8, int((hg_ >> 4) & 0xFu) - 8, int((hg_ >> 8) & 0xFu) - 8, int(hg_ >> 12) - 8); \
        acc.g = fma(x0_, qg0_ * scg, acc.g);                                            \
        acc.g = fma(x1_, qg1_ * scg, acc.g);                                            \
        ushort lu_ = ushort(WU);                                                        \
        ushort hu_ = ushort((WU) >> 16);                                                \
        float4 qu0_ = float4(int(lu_ & 0xFu) - 8, int((lu_ >> 4) & 0xFu) - 8, int((lu_ >> 8) & 0xFu) - 8, int(lu_ >> 12) - 8); \
        float4 qu1_ = float4(int(hu_ & 0xFu) - 8, int((hu_ >> 4) & 0xFu) - 8, int((hu_ >> 8) & 0xFu) - 8, int(hu_ >> 12) - 8); \
        acc.u = fma(x0_, qu0_ * scu, acc.u);                                            \
        acc.u = fma(x1_, qu1_ * scu, acc.u);                                            \
    } while (0)
    DFM_MOE_PAIR_SYM(wdg.x, wdu.x, 0u);
    DFM_MOE_PAIR_SYM(wdg.y, wdu.y, 2u);
    DFM_MOE_PAIR_SYM(wdg.z, wdu.z, 4u);
    DFM_MOE_PAIR_SYM(wdg.w, wdu.w, 6u);
    #undef DFM_MOE_PAIR_SYM
    return acc;
}

template <typename T, uint LANES_PER_ROW>
__attribute__((always_inline)) static inline float dfm_moe_dot_w4g64_row(
    const device T *x_row,
    const device uint4 *w4,
    const device T *s_r,
    const device T *b_r,
    uint K,
    bool has_bias,
    uint lane_in_row
) {
    uint k_quads = K >> 5;
    float4 acc4 = float4(0.0f);

    if ((ulong(x_row) & 7ul) == 0ul) {
        using Vec4 = vec<T, 4>;
        const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_row);
        if (has_bias) {
            for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
                uint g = q >> 1;
                float sc = float(s_r[g]);
                float bi = float(b_r[g]);
                uint4 wd = w4[q];
                acc4 = dfm_moe_w4_quad_aff(wd, sc, bi, x4, q << 3, acc4);
            }
        } else {
            for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
                uint g = q >> 1;
                float sc = float(s_r[g]);
                uint4 wd = w4[q];
                acc4 = dfm_moe_w4_quad_sym(wd, sc, x4, q << 3, acc4);
            }
        }
    } else {
        for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
            uint g = q >> 1;
            float sc = float(s_r[g]);
            float bi = has_bias ? float(b_r[g]) : 0.0f;
            acc4 = dfm_moe_w4_quad_scalar(w4[q], sc, bi, has_bias, x_row, q << 5, acc4);
        }
    }

    float acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    if constexpr (LANES_PER_ROW >= 16u) {
        acc += simd_shuffle_xor(acc, 8);
    }
    if constexpr (LANES_PER_ROW >= 32u) {
        acc += simd_shuffle_xor(acc, 16);
    }
    return acc;
}

/* =========================================================================
 * 1. General Single Gather W4 g64 Decode Kernel (arbitrary E, N, K%64==0)
 * ========================================================================= */

template <typename T, uint LANES_PER_ROW>
static inline void dfm_gather_qmm_dec_lanes(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uchar *rhs_idx,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmDecParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint num_sgs
) {
    constexpr uint ROWS_PER_SG = 32u / LANES_PER_ROW;
    uint rows_per_tg = num_sgs * ROWS_PER_SG;
    uint row_in_sg = lid / LANES_PER_ROW;
    uint lane_in_row = lid & (LANES_PER_ROW - 1u);
    uint r = tgid.x * rows_per_tg + sid * ROWS_PER_SG + row_in_sg;
    uint pair = tgid.y;
    if (pair >= p.pairs || r >= p.N) return;

    long raw_e = dfm_moe_read_idx(rhs_idx, ulong(pair), p.rhs_idx_is_s32);
    bool e_ok = (raw_e >= 0L) && (ulong(raw_e) < ulong(p.E));

    long raw_x = 0L;
    if (p.x_mode == 0u) {
        raw_x = long(pair / p.t_dim);
    } else if (p.x_mode == 1u) {
        raw_x = long(pair);
    } else {
        raw_x = dfm_moe_read_idx(lhs_idx, ulong(pair), p.lhs_idx_is_s32);
    }
    bool x_ok = (raw_x >= 0L) && (ulong(raw_x) < ulong(p.m_lhs));

    if (!e_ok || !x_ok) {
        if (lane_in_row == 0u) {
            out[ulong(pair) * ulong(p.N) + ulong(r)] = T(0.0f);
        }
        return;
    }

    uint e = uint(raw_e);
    uint x_r = uint(raw_x);
    uint K = p.K;
    uint k_words = K >> 3;
    uint num_groups = K >> 6;
    bool has_bias = (p.has_bias != 0u);

    ulong e_row = ulong(e) * ulong(p.N) + ulong(r);
    const device uint4 *w4 = reinterpret_cast<const device uint4 *>(w_packed + e_row * ulong(k_words));
    const device T *s_r = scales + e_row * ulong(num_groups);
    const device T *b_r = has_bias ? (biases + e_row * ulong(num_groups)) : s_r;
    const device T *x_row = x + ulong(x_r) * ulong(K);

    float acc = dfm_moe_dot_w4g64_row<T, LANES_PER_ROW>(x_row, w4, s_r, b_r, K, has_bias, lane_in_row);
    if (lane_in_row == 0u) {
        out[ulong(pair) * ulong(p.N) + ulong(r)] = T(acc);
    }
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_gather_qmm_w4g64_dec_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uchar *rhs_idx,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmDecParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint num_sgs = tg_size >> 5;
    if (p.lanes_per_row == 8u) {
        dfm_gather_qmm_dec_lanes<T, 8u>(x, w_packed, scales, biases, rhs_idx, lhs_idx, out, p, tgid, sid, lid, num_sgs);
    } else if (p.lanes_per_row == 16u) {
        dfm_gather_qmm_dec_lanes<T, 16u>(x, w_packed, scales, biases, rhs_idx, lhs_idx, out, p, tgid, sid, lid, num_sgs);
    } else {
        dfm_gather_qmm_dec_lanes<T, 32u>(x, w_packed, scales, biases, rhs_idx, lhs_idx, out, p, tgid, sid, lid, num_sgs);
    }
}

#define DEFINE_GATHER_QMM_W4G64_DEC(SFX, T)                                               \
kernel void dfm_m4_gather_qmm_w4g64_dec_##SFX(                                            \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *lhs_idx [[buffer(5)]],                                            \
    device T *out [[buffer(6)]],                                                          \
    constant GatherQmmDecParams &p [[buffer(7)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w4g64_dec_impl<T>(                                                     \
        x, w, s, b, rhs_idx, lhs_idx, out, p, tgid, sid, lid, tg_size.x                   \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W4G64_DEC(bf16, bfloat)
DEFINE_GATHER_QMM_W4G64_DEC(f16,  half)

/* =========================================================================
 * 2. Fused Zero-SMEM Decode Dispatch 1: Gate + Up + SwiGLU (Stacked & Paired)
 * ========================================================================= */

template <typename T, uint LANES_PER_ROW>
static inline void dfm_gather_qmm_glu_lanes(
    const device T *x,
    const device uint *gate_w,
    const device T *gate_s,
    const device T *gate_b,
    const device uint *up_w,
    const device T *up_s,
    const device T *up_b,
    const device uchar *rhs_idx,
    device T *out,
    constant GatherQmmGluParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint num_sgs
) {
    constexpr uint ROWS_PER_SG = 32u / LANES_PER_ROW;
    uint rows_per_tg = num_sgs * ROWS_PER_SG;
    uint row_in_sg = lid / LANES_PER_ROW;
    uint lane_in_row = lid & (LANES_PER_ROW - 1u);
    uint r = tgid.x * rows_per_tg + sid * ROWS_PER_SG + row_in_sg;
    uint pair = tgid.y;
    uint total_pairs = p.M * p.K_top;
    if (pair >= total_pairs || r >= p.N) return;

    long raw_e = dfm_moe_read_idx(rhs_idx, ulong(pair), p.idx_is_s32);
    bool e_ok = (raw_e >= 0L) && (ulong(raw_e) < ulong(p.E));
    if (!e_ok) {
        if (lane_in_row == 0u) {
            out[ulong(pair) * ulong(p.N) + ulong(r)] = T(0.0f);
        }
        return;
    }

    uint e = uint(raw_e);
    uint m = pair / p.K_top;
    uint K = p.K;
    uint k_words = K >> 3;
    uint k_quads = K >> 5;
    uint num_groups = K >> 6;
    bool has_bias = (p.has_bias != 0u);
    bool is_paired = (p.is_paired != 0u);
    bool silu_on_up = (p.flags & 1u) != 0u;

    ulong g_row = ulong(e) * ulong(p.w_rows) + ulong(p.gate_off + r);
    ulong u_row = is_paired
        ? (ulong(e) * ulong(p.N) + ulong(r))
        : (ulong(e) * ulong(p.w_rows) + ulong(p.up_off + r));

    const device uint4 *wg = reinterpret_cast<const device uint4 *>(gate_w + g_row * ulong(k_words));
    const device T *sg = gate_s + g_row * ulong(num_groups);
    const device T *bg = has_bias ? (gate_b + g_row * ulong(num_groups)) : sg;

    const device uint *uw_base = is_paired ? up_w : gate_w;
    const device T *us_base = is_paired ? up_s : gate_s;
    const device T *ub_base = is_paired ? up_b : gate_b;
    const device uint4 *wu = reinterpret_cast<const device uint4 *>(uw_base + u_row * ulong(k_words));
    const device T *su = us_base + u_row * ulong(num_groups);
    const device T *bu = has_bias ? (ub_base + u_row * ulong(num_groups)) : su;

    const device T *x_row = x + ulong(m) * ulong(K);

    DfmMoePairAcc acc = { float4(0.0f), float4(0.0f) };

    if ((ulong(x_row) & 7ul) == 0ul) {
        using Vec4 = vec<T, 4>;
        const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_row);
        /* Contiguous per-lane quad stride keeps uint4 weight reads 100% coalesced and minimizes register pressure. */
        if (has_bias) {
            for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
                uint g = q >> 1;
                float scg = float(sg[g]);
                float big = float(bg[g]);
                float scu = float(su[g]);
                float biu = float(bu[g]);
                uint4 wdg = wg[q];
                uint4 wdu = wu[q];
                acc = dfm_moe_w4_pair_quad_aff(wdg, scg, big, wdu, scu, biu, x4, q << 3, acc);
            }
        } else {
            for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
                uint g = q >> 1;
                float scg = float(sg[g]);
                float scu = float(su[g]);
                uint4 wdg = wg[q];
                uint4 wdu = wu[q];
                acc = dfm_moe_w4_pair_quad_sym(wdg, scg, wdu, scu, x4, q << 3, acc);
            }
        }
    } else {
        for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
            uint g = q >> 1;
            uint k_off = q << 5;
            float scg = float(sg[g]);
            float big = has_bias ? float(bg[g]) : 0.0f;
            float scu = float(su[g]);
            float biu = has_bias ? float(bu[g]) : 0.0f;
            acc.g = dfm_moe_w4_quad_scalar(wg[q], scg, big, has_bias, x_row, k_off, acc.g);
            acc.u = dfm_moe_w4_quad_scalar(wu[q], scu, biu, has_bias, x_row, k_off, acc.u);
        }
    }

    float gsum = (acc.g.x + acc.g.y) + (acc.g.z + acc.g.w);
    float usum = (acc.u.x + acc.u.y) + (acc.u.z + acc.u.w);
    gsum += simd_shuffle_xor(gsum, 1);
    usum += simd_shuffle_xor(usum, 1);
    gsum += simd_shuffle_xor(gsum, 2);
    usum += simd_shuffle_xor(usum, 2);
    gsum += simd_shuffle_xor(gsum, 4);
    usum += simd_shuffle_xor(usum, 4);
    if constexpr (LANES_PER_ROW >= 16u) {
        gsum += simd_shuffle_xor(gsum, 8);
        usum += simd_shuffle_xor(usum, 8);
    }
    if constexpr (LANES_PER_ROW >= 32u) {
        gsum += simd_shuffle_xor(gsum, 16);
        usum += simd_shuffle_xor(usum, 16);
    }

    if (lane_in_row == 0u) {
        float gf = float(T(gsum));
        float uf = float(T(usum));
        bool round_step = (p.flags & 2u) != 0u;
        float a = silu_on_up ? uf : gf;
        float b = silu_on_up ? gf : uf;
        float act;
        if (round_step) {
            float sg = float(T(1.0f / (1.0f + exp(-a))));
            float si = float(T(a * sg));
            act = si * b;
        } else {
            act = (a / (1.0f + exp(-a))) * b;
        }
        out[ulong(pair) * ulong(p.N) + ulong(r)] = T(act);
    }
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_gather_qmm_w4g64_glu_impl(
    const device T *x,
    const device uint *gate_w,
    const device T *gate_s,
    const device T *gate_b,
    const device uint *up_w,
    const device T *up_s,
    const device T *up_b,
    const device uchar *rhs_idx,
    device T *out,
    constant GatherQmmGluParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint num_sgs = tg_size >> 5;
    if (p.lanes_per_row == 8u) {
        dfm_gather_qmm_glu_lanes<T, 8u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, rhs_idx, out, p, tgid, sid, lid, num_sgs);
    } else if (p.lanes_per_row == 16u) {
        dfm_gather_qmm_glu_lanes<T, 16u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, rhs_idx, out, p, tgid, sid, lid, num_sgs);
    } else {
        dfm_gather_qmm_glu_lanes<T, 32u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, rhs_idx, out, p, tgid, sid, lid, num_sgs);
    }
}

#define DEFINE_GATHER_QMM_W4G64_GLU(SFX, T)                                               \
kernel void dfm_m4_gather_qmm_w4g64_glu_##SFX(                                            \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *gate_w [[buffer(1)]],                                              \
    const device T *gate_s [[buffer(2)]],                                                 \
    const device T *gate_b [[buffer(3)]],                                                 \
    const device uint *up_w [[buffer(4)]],                                                \
    const device T *up_s [[buffer(5)]],                                                   \
    const device T *up_b [[buffer(6)]],                                                   \
    const device uchar *rhs_idx [[buffer(7)]],                                            \
    device T *out [[buffer(8)]],                                                          \
    constant GatherQmmGluParams &p [[buffer(9)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w4g64_glu_impl<T>(                                                     \
        x, gate_w, gate_s, gate_b, up_w, up_s, up_b, rhs_idx, out, p, tgid, sid, lid, tg_size.x \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W4G64_GLU(bf16, bfloat)
DEFINE_GATHER_QMM_W4G64_GLU(f16,  half)

/* =========================================================================
 * 3. Fused Zero-SMEM Decode Dispatch 2: Down-Proj + Weighted Combine (+ Res)
 * ========================================================================= */

static inline float dfm_moe_round_dtype(float v, uint dtype) {
    if (dtype == 0u) return float(bfloat(v));
    if (dtype == 1u) return float(half(v));
    return v;
}

template <typename T, bool INPLACE, uint LANES_PER_ROW>
static inline void dfm_gather_qmm_combine_lanes(
    const device T *mid,
    const device uint *down_w,
    const device T *down_s,
    const device T *down_b,
    const device uchar *rhs_idx,
    const device uchar *w_route,
    const device uchar *res,
    device T *out,
    const device uchar *res_gate,
    constant GatherQmmCombineParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint num_sgs
) {
    constexpr uint ROWS_PER_SG = 32u / LANES_PER_ROW;
    uint rows_per_tg = num_sgs * ROWS_PER_SG;
    uint row_in_sg = lid / LANES_PER_ROW;
    uint lane_in_row = lid & (LANES_PER_ROW - 1u);
    uint r = tgid.x * rows_per_tg + sid * ROWS_PER_SG + row_in_sg;
    uint m = tgid.y;
    if (m >= p.M || r >= p.N) return;

    uint K = p.K;
    uint k_words = K >> 3;
    uint num_groups = K >> 6;
    bool has_bias = (p.has_bias != 0u);

    float total = 0.0f;
    ulong pair_base = ulong(m) * ulong(p.K_top);

    for (uint k_i = 0u; k_i < p.K_top; k_i++) {
        ulong pair = pair_base + ulong(k_i);
        long raw_e = dfm_moe_read_idx(rhs_idx, pair, p.idx_is_s32);
        bool ok = (raw_e >= 0L) && (ulong(raw_e) < ulong(p.E));
        if (!ok) {
            if (lane_in_row == 0u) {
                float w = dfm_moe_read_f32(w_route, pair, p.w_dtype);
                total = fma(w, 0.0f, total);
            }
            continue;
        }

        uint e = uint(raw_e);
        ulong e_row = ulong(e) * ulong(p.N) + ulong(r);
        const device uint4 *w4 = reinterpret_cast<const device uint4 *>(down_w + e_row * ulong(k_words));
        const device T *s_r = down_s + e_row * ulong(num_groups);
        const device T *b_r = has_bias ? (down_b + e_row * ulong(num_groups)) : s_r;
        const device T *x_row = mid + pair * ulong(K);

        float acc = dfm_moe_dot_w4g64_row<T, LANES_PER_ROW>(x_row, w4, s_r, b_r, K, has_bias, lane_in_row);
        if (lane_in_row == 0u) {
            float w = dfm_moe_read_f32(w_route, pair, p.w_dtype);
            total = fma(w, float(T(acc)), total);
        }
    }

    if (lane_in_row == 0u) {
        ulong o_idx = ulong(m) * ulong(p.N) + ulong(r);
        bool has_res = INPLACE || (p.epilogue == 1u);
        if (has_res) {
            float rv = INPLACE ? float(out[o_idx]) : dfm_moe_read_f32(res, o_idx, p.res_dtype);
            uint rg_fl = p.res_gate_flags;
            uint rg_mode = rg_fl & 3u;
            if (rg_mode != 0u) {
                bool rg_bcast = ((rg_fl >> 2) & 1u) != 0u;
                uint rg_dt = (rg_fl >> 3) & 3u;
                bool rg_round = ((rg_fl >> 5) & 1u) != 0u;
                ulong g_idx = rg_bcast ? ulong(m) : o_idx;
                float gv = dfm_moe_read_f32(res_gate, g_idx, rg_dt);
                if (rg_mode == 2u) {
                    gv = 1.0f / (1.0f + exp(-gv));
                    if (rg_round) gv = dfm_moe_round_dtype(gv, rg_dt);
                }
                rv = rv * gv;
                if (rg_round) rv = dfm_moe_round_dtype(rv, p.res_dtype);
            }
            if (((rg_fl >> 6) & 1u) != 0u) total = float(T(total));
            total += rv;
        }
        out[o_idx] = T(total);
    }
}

template <typename T, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_gather_qmm_w4g64_combine_impl(
    const device T *mid,
    const device uint *down_w,
    const device T *down_s,
    const device T *down_b,
    const device uchar *rhs_idx,
    const device uchar *w_route,
    const device uchar *res,
    device T *out,
    const device uchar *res_gate,
    constant GatherQmmCombineParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint num_sgs = tg_size >> 5;
    if (p.lanes_per_row == 8u) {
        dfm_gather_qmm_combine_lanes<T, INPLACE, 8u>(mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, num_sgs);
    } else if (p.lanes_per_row == 16u) {
        dfm_gather_qmm_combine_lanes<T, INPLACE, 16u>(mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, num_sgs);
    } else {
        dfm_gather_qmm_combine_lanes<T, INPLACE, 32u>(mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, num_sgs);
    }
}

#define DEFINE_GATHER_QMM_W4G64_COMBINE(SFX, T)                                           \
kernel void dfm_m4_gather_qmm_w4g64_combine_##SFX(                                        \
    const device T *mid [[buffer(0)]],                                                    \
    const device uint *down_w [[buffer(1)]],                                              \
    const device T *down_s [[buffer(2)]],                                                 \
    const device T *down_b [[buffer(3)]],                                                 \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *w_route [[buffer(5)]],                                            \
    const device uchar *res [[buffer(6)]],                                                \
    device T *out [[buffer(7)]],                                                          \
    const device uchar *res_gate [[buffer(8)]],                                           \
    constant GatherQmmCombineParams &p [[buffer(9)]],                                     \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w4g64_combine_impl<T, false>(                                          \
        mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, tg_size.x \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_gather_qmm_w4g64_combine_##SFX##_inplace(                              \
    const device T *mid [[buffer(0)]],                                                    \
    const device uint *down_w [[buffer(1)]],                                              \
    const device T *down_s [[buffer(2)]],                                                 \
    const device T *down_b [[buffer(3)]],                                                 \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *w_route [[buffer(5)]],                                            \
    const device uchar *res [[buffer(6)]],                                                \
    device T *out [[buffer(7)]],                                                          \
    const device uchar *res_gate [[buffer(8)]],                                           \
    constant GatherQmmCombineParams &p [[buffer(9)]],                                     \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w4g64_combine_impl<T, true>(                                           \
        mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, tg_size.x \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W4G64_COMBINE(bf16, bfloat)
DEFINE_GATHER_QMM_W4G64_COMBINE(f16,  half)

/* =========================================================================
 * 3b. Fused Zero-SMEM Decode: Routed Down+Combine + Shared Down (+ HC Inject)
 * ========================================================================= */

template <typename T, bool INPLACE, uint LANES_PER_ROW>
__attribute__((always_inline)) static inline void dfm_gather_qmm_combine_shared_lanes(
    const device T *mid,
    const device uint *down_w,
    const device T *down_s,
    const device T *down_b,
    const device uchar *rhs_idx,
    const device uchar *w_route,
    const device T *sh_x,
    const device uint *sh_w,
    const device T *sh_s,
    const device T *sh_b,
    const device uchar *sh_gate,
    const device T *hc_base,
    const device T *hc_scale,
    device T *out,
    constant GatherQmmCombineSharedParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint num_sgs
) {
    constexpr uint ROWS_PER_SG = 32u / LANES_PER_ROW;
    uint rows_per_tg = num_sgs * ROWS_PER_SG;
    uint row_in_sg = lid / LANES_PER_ROW;
    uint lane_in_row = lid & (LANES_PER_ROW - 1u);
    uint r = tgid.x * rows_per_tg + sid * ROWS_PER_SG + row_in_sg;
    uint m = tgid.y;
    if (m >= p.M || r >= p.N) return;

    uint K = p.K;
    uint k_words = K >> 3;
    uint num_groups = K >> 6;
    bool has_bias = (p.flags & 1u) != 0u;
    bool sh_has_bias = (p.flags & 2u) != 0u;
    uint idx_is_s32 = (p.flags >> 2) & 1u;
    bool has_hc = INPLACE || ((p.flags & 8u) != 0u);
    bool hc_round_act = (p.flags & 16u) != 0u;

    float total = 0.0f;
    ulong pair_base = ulong(m) * ulong(p.K_top);

    for (uint k_i = 0u; k_i < p.K_top; k_i++) {
        ulong pair = pair_base + ulong(k_i);
        long raw_e = dfm_moe_read_idx(rhs_idx, pair, idx_is_s32);
        bool ok = (raw_e >= 0L) && (ulong(raw_e) < ulong(p.E));
        if (!ok) {
            if (lane_in_row == 0u) {
                float w = dfm_moe_read_f32(w_route, pair, p.w_dtype);
                total = fma(w, 0.0f, total);
            }
            continue;
        }

        uint e = uint(raw_e);
        ulong e_row = ulong(e) * ulong(p.N) + ulong(r);
        const device uint4 *w4 = reinterpret_cast<const device uint4 *>(down_w + e_row * ulong(k_words));
        const device T *s_r = down_s + e_row * ulong(num_groups);
        const device T *b_r = has_bias ? (down_b + e_row * ulong(num_groups)) : s_r;
        const device T *x_row = mid + pair * ulong(K);

        float acc = dfm_moe_dot_w4g64_row<T, LANES_PER_ROW>(x_row, w4, s_r, b_r, K, has_bias, lane_in_row);
        if (lane_in_row == 0u) {
            float w = dfm_moe_read_f32(w_route, pair, p.w_dtype);
            total = fma(w, float(T(acc)), total);
        }
    }

    /* Shared expert down_proj using identical lane reduction order. */
    uint K_sh = p.K_sh;
    uint sh_k_words = K_sh >> 3;
    uint sh_num_groups = K_sh >> 6;
    const device uint4 *sh_w4 = reinterpret_cast<const device uint4 *>(sh_w + ulong(r) * ulong(sh_k_words));
    const device T *sh_s_r = sh_s + ulong(r) * ulong(sh_num_groups);
    const device T *sh_b_r = sh_has_bias ? (sh_b + ulong(r) * ulong(sh_num_groups)) : sh_s_r;
    const device T *sh_x_row = sh_x + ulong(m) * ulong(K_sh);

    float sh_acc = dfm_moe_dot_w4g64_row<T, LANES_PER_ROW>(sh_x_row, sh_w4, sh_s_r, sh_b_r, K_sh, sh_has_bias, lane_in_row);

    float mlp_v = 0.0f;
    if (lane_in_row == 0u) {
        ulong o_idx = ulong(m) * ulong(p.N) + ulong(r);
        float rv = float(T(sh_acc));
        uint rg_fl = p.res_gate_flags;
        uint rg_mode = rg_fl & 3u;
        if (rg_mode != 0u) {
            bool rg_bcast = ((rg_fl >> 2) & 1u) != 0u;
            uint rg_dt = (rg_fl >> 3) & 3u;
            bool rg_round = ((rg_fl >> 5) & 1u) != 0u;
            ulong g_idx = rg_bcast ? ulong(m) : o_idx;
            float gv = dfm_moe_read_f32(sh_gate, g_idx, rg_dt);
            if (rg_mode == 2u) {
                gv = 1.0f / (1.0f + exp(-gv));
                if (rg_round) gv = dfm_moe_round_dtype(gv, rg_dt);
            }
            rv = rv * gv;
            if (rg_round) rv = float(T(rv));
        }
        if (((rg_fl >> 6) & 1u) != 0u) total = float(T(total));
        mlp_v = float(T(total + rv));
        if (!has_hc) {
            out[o_idx] = T(mlp_v);
        }
    }

    if (has_hc) {
        float src_v = simd_shuffle(mlp_v, row_in_sg * LANES_PER_ROW);
        uint G = p.hc_G;
        float s_div = (p.hc_act_mode == 1u)
            ? (hc_round_act ? float(T(as_type<float>(p.hc_sdiv_bits))) : as_type<float>(p.hc_sdiv_bits))
            : 1.0f;
        float s_mul = (p.hc_act_mode == 1u)
            ? (hc_round_act ? float(T(as_type<float>(p.hc_smul_bits))) : as_type<float>(p.hc_smul_bits))
            : 1.0f;
        ulong s_base = ulong(m) * ulong(p.hc_s_stride) + ulong(p.hc_s_off);
        ulong bg_base = ulong(m) * ulong(G) * ulong(p.N) + ulong(r);

        for (uint g = lane_in_row; g < G; g += LANES_PER_ROW) {
            float gv = float(hc_scale[s_base + ulong(g)]);
            if (p.hc_act_mode == 1u) {
                float sc = hc_round_act ? float(T(gv / s_div)) : (gv / s_div);
                float sg = 1.0f / (1.0f + exp(-sc));
                if (hc_round_act) sg = float(T(sg));
                gv = s_mul * sg;
                if (hc_round_act) gv = float(T(gv));
            }
            ulong h_off = bg_base + ulong(g) * ulong(p.N);
            float bv = INPLACE ? float(out[h_off]) : float(hc_base[h_off]);
            float prod = hc_round_act ? float(T(src_v * gv)) : (src_v * gv);
            out[h_off] = T(bv + prod);
        }
    }
}

template <typename T, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_gather_qmm_w4g64_combine_shared_impl(
    const device T *mid,
    const device uint *down_w,
    const device T *down_s,
    const device T *down_b,
    const device uchar *rhs_idx,
    const device uchar *w_route,
    const device T *sh_x,
    const device uint *sh_w,
    const device T *sh_s,
    const device T *sh_b,
    const device uchar *sh_gate,
    const device T *hc_base,
    const device T *hc_scale,
    device T *out,
    constant GatherQmmCombineSharedParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint num_sgs = tg_size >> 5;
    if (p.lanes_per_row == 8u) {
        dfm_gather_qmm_combine_shared_lanes<T, INPLACE, 8u>(
            mid, down_w, down_s, down_b, rhs_idx, w_route,
            sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,
            tgid, sid, lid, num_sgs
        );
    } else if (p.lanes_per_row == 16u) {
        dfm_gather_qmm_combine_shared_lanes<T, INPLACE, 16u>(
            mid, down_w, down_s, down_b, rhs_idx, w_route,
            sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,
            tgid, sid, lid, num_sgs
        );
    } else {
        dfm_gather_qmm_combine_shared_lanes<T, INPLACE, 32u>(
            mid, down_w, down_s, down_b, rhs_idx, w_route,
            sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,
            tgid, sid, lid, num_sgs
        );
    }
}

#define DEFINE_GATHER_QMM_W4G64_COMBINE_SHARED(SFX, T)                                    \
kernel void dfm_m4_gather_qmm_w4g64_combine_shared_##SFX(                                 \
    const device T *mid [[buffer(0)]],                                                    \
    const device uint *down_w [[buffer(1)]],                                              \
    const device T *down_s [[buffer(2)]],                                                 \
    const device T *down_b [[buffer(3)]],                                                 \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *w_route [[buffer(5)]],                                            \
    const device T *sh_x [[buffer(6)]],                                                   \
    const device uint *sh_w [[buffer(7)]],                                                \
    const device T *sh_s [[buffer(8)]],                                                   \
    const device T *sh_b [[buffer(9)]],                                                   \
    const device uchar *sh_gate [[buffer(10)]],                                           \
    const device T *hc_base [[buffer(11)]],                                               \
    const device T *hc_scale [[buffer(12)]],                                              \
    device T *out [[buffer(13)]],                                                         \
    constant GatherQmmCombineSharedParams &p [[buffer(14)]],                              \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w4g64_combine_shared_impl<T, false>(                                   \
        mid, down_w, down_s, down_b, rhs_idx, w_route,                                    \
        sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,                       \
        tgid, sid, lid, tg_size.x                                                         \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_gather_qmm_w4g64_combine_shared_##SFX##_inplace(                       \
    const device T *mid [[buffer(0)]],                                                    \
    const device uint *down_w [[buffer(1)]],                                              \
    const device T *down_s [[buffer(2)]],                                                 \
    const device T *down_b [[buffer(3)]],                                                 \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *w_route [[buffer(5)]],                                            \
    const device T *sh_x [[buffer(6)]],                                                   \
    const device uint *sh_w [[buffer(7)]],                                                \
    const device T *sh_s [[buffer(8)]],                                                   \
    const device T *sh_b [[buffer(9)]],                                                   \
    const device uchar *sh_gate [[buffer(10)]],                                           \
    const device T *hc_base [[buffer(11)]],                                               \
    const device T *hc_scale [[buffer(12)]],                                              \
    device T *out [[buffer(13)]],                                                         \
    constant GatherQmmCombineSharedParams &p [[buffer(14)]],                              \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w4g64_combine_shared_impl<T, true>(                                    \
        mid, down_w, down_s, down_b, rhs_idx, w_route,                                    \
        sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,                       \
        tgid, sid, lid, tg_size.x                                                         \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W4G64_COMBINE_SHARED(bf16, bfloat)
DEFINE_GATHER_QMM_W4G64_COMBINE_SHARED(f16,  half)

/* =========================================================================
 * 4. GPU Counting Sort & Static-Upper-Bound Tile Planner (E <= 1024)
 * ========================================================================= */

kernel void dfm_m4_moe_route_plan(
    const device uchar *rhs_idx [[buffer(0)]],
    device uint *sorted_pairs [[buffer(1)]],
    device uint4 *tile_desc [[buffer(2)]],
    device uint *num_tiles [[buffer(3)]],
    constant MoeRoutePlanParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint hist[1025];
    threadgroup uint offsets[1025];
    threadgroup uint tile_prefix[1025];
    threadgroup uint sm_wc[8];
    threadgroup uint sm_wt[8];
    threadgroup uint sm_tot_tiles;

    uint E = p.E;
    uint bm = p.bm;
    uint pairs = p.pairs;

    /* 1. Zero histogram buckets 0..E (bucket E collects OOB expert IDs). */
    for (uint b = tid; b <= E; b += 256u) {
        atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 2. Histogram pass over all pairs. */
    for (ulong i = ulong(tid); i < ulong(pairs); i += 256ul) {
        long raw_e = dfm_moe_read_idx(rhs_idx, i, p.idx_is_s32);
        uint b = (raw_e >= 0L && ulong(raw_e) < ulong(E)) ? uint(raw_e) : E;
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 3. Two-level exclusive prefix sum across 0..E (up to 1025 buckets -> 5/thread). */
    uint b0 = tid * 5u;
    uint lc[5];
    uint lt[5];
    uint sum_c = 0u;
    uint sum_t = 0u;
    for (uint j = 0u; j < 5u; j++) {
        uint b = b0 + j;
        uint cnt = (b <= E) ? atomic_load_explicit(&hist[b], memory_order_relaxed) : 0u;
        uint nt = (cnt == 0u) ? 0u : uint((ulong(cnt) + ulong(bm) - 1ul) / ulong(bm));
        lc[j] = sum_c;
        lt[j] = sum_t;
        sum_c += cnt;
        sum_t += nt;
    }

    uint wc_excl = simd_prefix_exclusive_sum(sum_c);
    uint wt_excl = simd_prefix_exclusive_sum(sum_t);
    if (lid == 31u) {
        sm_wc[sid] = wc_excl + sum_c;
        sm_wt[sid] = wt_excl + sum_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid == 0u) {
        uint vc = (lid < 8u) ? sm_wc[lid] : 0u;
        uint vt = (lid < 8u) ? sm_wt[lid] : 0u;
        uint sc = simd_prefix_exclusive_sum(vc);
        uint st = simd_prefix_exclusive_sum(vt);
        uint tot_t = simd_sum(vt);
        if (lid < 8u) {
            sm_wc[lid] = sc;
            sm_wt[lid] = st;
        }
        if (lid == 0u) {
            uint clamped_t = min(tot_t, p.max_tiles);
            sm_tot_tiles = clamped_t;
            num_tiles[0] = clamped_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_c = sm_wc[sid] + wc_excl;
    uint base_t = sm_wt[sid] + wt_excl;
    for (uint j = 0u; j < 5u; j++) {
        uint b = b0 + j;
        if (b <= E) {
            uint off = base_c + lc[j];
            offsets[b] = off;
            tile_prefix[b] = base_t + lt[j];
            atomic_store_explicit(&hist[b], off, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 4. Scatter pair indices into expert-contiguous sorted_pairs[0..pairs-1]. */
    for (ulong i = ulong(tid); i < ulong(pairs); i += 256ul) {
        long raw_e = dfm_moe_read_idx(rhs_idx, i, p.idx_is_s32);
        uint b = (raw_e >= 0L && ulong(raw_e) < ulong(E)) ? uint(raw_e) : E;
        uint pos = atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        sorted_pairs[pos] = uint(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 5. Emit active tile descriptors + sentinel-fill unused tail [tot_tiles..max_tiles-1]. */
    for (uint b = tid; b <= E; b += 256u) {
        uint start = offsets[b];
        uint end = atomic_load_explicit(&hist[b], memory_order_relaxed);
        uint cnt = end - start;
        if (cnt > 0u) {
            uint t0 = tile_prefix[b];
            uint nt = uint((ulong(cnt) + ulong(bm) - 1ul) / ulong(bm));
            uint exp_val = (b < E) ? b : 0xFFFFFFFFu;
            for (uint ti = 0u; ti < nt; ti++) {
                if (t0 + ti < p.max_tiles) {
                    uint s = start + ti * bm;
                    uint c = min(bm, cnt - ti * bm);
                    tile_desc[t0 + ti] = uint4(exp_val, s, c, cnt);
                }
            }
        }
    }
    ulong tot_tiles = ulong(sm_tot_tiles);
    for (ulong ti = tot_tiles + ulong(tid); ti < ulong(p.max_tiles); ti += 256ul) {
        tile_desc[ti] = uint4(0xFFFFFFFFu, 0u, 0u, 0u);
    }
}

/* =========================================================================
 * 5. Zero-SMEM Register-Decode Expert-Stationary W4 g64 NAX Prefill Kernel
 * ========================================================================= */

__attribute__((always_inline)) static short2 dfm_moe_nax_16x32_coord(uint lid) {
    short qid = short(lid >> 2);
    short fm = short((qid & 4) | ((lid >> 1) & 3));
    short fn = short(((qid & 2) | (lid & 1)) * 4);
    return short2(fn, fm);
}

template <typename T>
__attribute__((always_inline)) static void dfm_moe_nax_mma_16x16x32(
    thread vec<float, 8> &c0,
    const thread vec<T, 8> &a0,
    const thread vec<T, 8> &a1,
    const thread vec<T, 8> &b0,
    const thread vec<T, 8> &b1
) {
    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { ct_a[i] = a0[i]; ct_a[8 + i] = a1[i]; }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) ct_c[i] = c0[i];
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) c0[i] = ct_c[i];
}

/*
 * Transposes 4-bit weight nibbles across each 4-lane quad (b3, b0) for a 16-col x 64-K tile.
 * Each lane loads 1 uint4 (32 K elems of row b0, half b3) and receives both rows (r0, r1)
 * for all four 16-elem K slices at its own fn coordinate in 4 simd_shuffle_xor ops.
 */
__attribute__((always_inline)) static uint4 dfm_moe_transpose_packs_16(uint4 w, uint b0, uint b3) {
    ushort2 p0 = as_type<ushort2>(w.x);
    ushort2 p1 = as_type<ushort2>(w.y);
    ushort2 p2 = as_type<ushort2>(w.z);
    ushort2 p3 = as_type<ushort2>(w.w);
    uint v0 = as_type<uint>(ushort2(p0.x, p2.x));
    uint v1 = as_type<uint>(ushort2(p0.y, p2.y));
    uint v2 = as_type<uint>(ushort2(p1.x, p3.x));
    uint v3 = as_type<uint>(ushort2(p1.y, p3.y));

    uint x0 = simd_shuffle_xor((b3 == 0u) ? v2 : v0, 8);
    uint x1 = simd_shuffle_xor((b3 == 0u) ? v3 : v1, 8);
    uint h0_e = (b3 == 0u) ? v0 : x0;
    uint h0_o = (b3 == 0u) ? v1 : x1;
    uint h1_e = (b3 == 0u) ? x0 : v2;
    uint h1_o = (b3 == 0u) ? x1 : v3;

    uint y0 = simd_shuffle_xor((b0 == 0u) ? h0_o : h0_e, 1);
    uint y1 = simd_shuffle_xor((b0 == 0u) ? h1_o : h1_e, 1);
    return uint4(
        (b0 == 0u) ? h0_e : y0,
        (b0 == 0u) ? y0   : h0_o,
        (b0 == 0u) ? h1_e : y1,
        (b0 == 0u) ? y1   : h1_o
    );
}

template <typename T>
__attribute__((always_inline)) static void dfm_moe_dequant_pair_w4(
    uint pk,
    float sc24,
    float bi_eff,
    thread vec<T, 4> &out_a,
    thread vec<T, 4> &out_b
) {
    /* IEEE-754 half subnormal nibbles (nib * 2^-24) scaled by (sc * 2^24) keep nib*sc+bi bit-exact. */
    half2 h0 = as_type<half2>(pk & 0x000F000Fu);
    half2 h1 = as_type<half2>((pk >> 4) & 0x000F000Fu);
    half2 h2 = as_type<half2>((pk >> 8) & 0x000F000Fu);
    half2 h3 = as_type<half2>((pk >> 12) & 0x000F000Fu);
    out_a = vec<T, 4>(fma(float4(h0.x, h1.x, h2.x, h3.x), sc24, bi_eff));
    out_b = vec<T, 4>(fma(float4(h0.y, h1.y, h2.y, h3.y), sc24, bi_eff));
}

template <typename T>
static inline void dfm_moe_unpack_sb_w4(uint sb, bool has_bias, thread float &sc24, thread float &bi_eff) {
    float sc = float(as_type<T>(ushort(sb)));
    float bi = has_bias ? float(as_type<T>(ushort(sb >> 16))) : (-8.0f * sc);
    sc24 = sc * 0x1p24f;
    bi_eff = bi;
}

template <typename T, bool ALIGNED8>
__attribute__((always_inline)) static vec<T, 4> dfm_moe_load_vec4(const device T *ptr) {
    using Vec4 = vec<T, 4>;
    if constexpr (ALIGNED8) {
        return *reinterpret_cast<const device Vec4 *>(ptr);
    } else {
        return Vec4(ptr[0], ptr[1], ptr[2], ptr[3]);
    }
}

template <typename T>
static inline void dfm_moe_store_vec4(device T *out, uint pair, uint oc, uint N, float4 v) {
    using Vec4 = vec<T, 4>;
    ulong o_off = ulong(pair) * ulong(N) + ulong(oc);
    if (oc + 4u <= N && ((ulong(out + o_off) & 7ul) == 0ul)) {
        *reinterpret_cast<device Vec4 *>(out + o_off) = Vec4(v);
    } else {
        for (uint c = 0u; c < 4u && oc + c < N; c++) {
            out[o_off + c] = T(v[c]);
        }
    }
}

static inline void dfm_moe_resolve_xrow(
    const device uint *sorted_pairs,
    const device uchar *lhs_idx,
    constant GatherQmmExpertParams &p,
    uint start,
    uint count,
    uint row_in_tile,
    thread uint &out_xrow,
    thread bool &out_xok
) {
    if (row_in_tile >= count) {
        out_xrow = 0u;
        out_xok = false;
        return;
    }
    uint pair = sorted_pairs[start + row_in_tile];
    if (pair >= p.pairs) {
        out_xrow = 0u;
        out_xok = false;
        return;
    }
    long raw_x = 0L;
    if (p.x_mode == 0u) {
        raw_x = long(pair / p.t_dim);
    } else if (p.x_mode == 1u) {
        raw_x = long(pair);
    } else {
        raw_x = dfm_moe_read_idx(lhs_idx, ulong(pair), p.lhs_idx_is_s32);
    }
    bool x_ok = (raw_x >= 0L) && (ulong(raw_x) < ulong(p.m_lhs));
    out_xok = x_ok;
    out_xrow = x_ok ? uint(raw_x) : 0u;
}

template <typename T>
__attribute__((noinline)) static void dfm_moe_w4_full_f32_fallback_16(
    const device T *x0_base,
    const device T *x1_base,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    uint e,
    uint n0,
    uint sn_col,
    bool ok0,
    bool ok1,
    uint N,
    uint w_rows,
    uint row_off,
    uint k_words,
    uint num_groups,
    bool has_bias,
    short2 sc,
    thread vec<float, 8> &D
) {
    D = vec<float, 8>(0.0f);
    const device T *x0_start = ok0 ? (x0_base - ulong(uint(sc.x))) : x0_base;
    const device T *x1_start = ok1 ? (x1_base - ulong(uint(sc.x))) : x1_base;
    float sub_bias = has_bias ? 128.0f : 136.0f;
    uint oc_base = n0 + sn_col + uint(sc.x);
    for (uint c = 0u; c < 4u; c++) {
        uint col = oc_base + c;
        if (col < N) {
            ulong e_col = ulong(e) * ulong(w_rows) + ulong(row_off + col);
            const device uint *wp_col = w_packed + e_col * ulong(k_words);
            const device T *sc_col = scales + e_col * ulong(num_groups);
            const device T *bi_col = has_bias ? (biases + e_col * ulong(num_groups)) : sc_col;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (uint g = 0u; g < num_groups; g++) {
                float sc_c = float(sc_col[g]);
                float bi_c = has_bias ? float(bi_col[g]) : 0.0f;
                const device uint *wp_g = wp_col + ulong(g) * 8ul;
                const device T *x0_row = x0_start + (ulong(g) << 6);
                const device T *x1_row = x1_start + (ulong(g) << 6);
                for (uint wi = 0u; wi < 8u; wi++) {
                    uint raw_w = wp_g[wi];
                    float4 qlo = dfm_unpack_w4_lo4(raw_w, sub_bias);
                    float4 qhi = dfm_unpack_w4_hi4(raw_w, sub_bias);
                    float4 wlo = has_bias ? fma(qlo, sc_c, bi_c) : (qlo * sc_c);
                    float4 whi = has_bias ? fma(qhi, sc_c, bi_c) : (qhi * sc_c);
                    uint bk = wi * 8u;
                    if (ok0) {
                        float4 x0_lo = float4(float(x0_row[bk + 0u]), float(x0_row[bk + 1u]), float(x0_row[bk + 2u]), float(x0_row[bk + 3u]));
                        float4 x0_hi = float4(float(x0_row[bk + 4u]), float(x0_row[bk + 5u]), float(x0_row[bk + 6u]), float(x0_row[bk + 7u]));
                        acc0 += dot(x0_lo, wlo) + dot(x0_hi, whi);
                    }
                    if (ok1) {
                        float4 x1_lo = float4(float(x1_row[bk + 0u]), float(x1_row[bk + 1u]), float(x1_row[bk + 2u]), float(x1_row[bk + 3u]));
                        float4 x1_hi = float4(float(x1_row[bk + 4u]), float(x1_row[bk + 5u]), float(x1_row[bk + 6u]), float(x1_row[bk + 7u]));
                        acc1 += dot(x1_lo, wlo) + dot(x1_hi, whi);
                    }
                }
            }
            if (ok0) D[c] = acc0;
            if (ok1) D[4u + c] = acc1;
        }
    }
}

template <typename T, bool ALIGNED8>
static inline void dfm_moe_expert_sg_16x16(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uint *sorted_pairs,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmExpertParams &p,
    uint e,
    uint start,
    uint count,
    uint n0,
    uint sn_col,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    using Vec8 = vec<T, 8>;
    /* Exponent bounds guarantee |sc|*15+|bi| fits in T and |sc|*2^24 stays finite in f32 (also traps NaN/Inf). */
    constexpr ushort k_exp_mask = is_same_v<T, half> ? 0x7C00u : 0x7F80u;
    constexpr ushort k_sc_lim   = is_same_v<T, half> ? 0x6800u : 0x7000u;
    constexpr ushort k_bi_lim   = is_same_v<T, half> ? 0x7800u : 0x7000u;

    short2 sc = dfm_moe_nax_16x32_coord(lid);
    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;

    uint r0 = uint(sc.y);
    uint r1 = r0 + 8u;
    uint xr0, xr1;
    bool ok0, ok1;
    dfm_moe_resolve_xrow(sorted_pairs, lhs_idx, p, start, count, r0, xr0, ok0);
    dfm_moe_resolve_xrow(sorted_pairs, lhs_idx, p, start, count, r1, xr1, ok1);

    uint K = p.K;
    uint k_words = K >> 3;
    uint num_groups = K >> 6;
    bool has_bias = (p.has_bias != 0u);

    const device T *x0 = ok0 ? (x + ulong(xr0) * ulong(K) + uint(sc.x)) : x;
    const device T *x1 = ok1 ? (x + ulong(xr1) * ulong(K) + uint(sc.x)) : x;

    uint my_col = n0 + sn_col + b0 * 8u + uint(sc.y);
    bool my_ok = (my_col < p.N);
    ulong e_row = ulong(e) * ulong(p.N) + ulong(my_ok ? my_col : 0u);
    const device uint4 *w4 = reinterpret_cast<const device uint4 *>(w_packed + e_row * ulong(k_words)) + b3;
    const device T *s_row = scales + e_row * ulong(num_groups);
    const device T *b_row = has_bias ? (biases + e_row * ulong(num_groups)) : s_row;

    vec<float, 8> D = vec<float, 8>(0.0f);

    uint4 cur_w = my_ok ? w4[0] : uint4(0u);
    T cur_s = my_ok ? s_row[0] : T(0.0f);
    T cur_b = (my_ok && has_bias) ? b_row[0] : T(0.0f);
    uint ovf_any = 0u;

    for (uint g = 0u; g < num_groups; g++) {
        uint4 wv = cur_w;
        ushort sc_u = as_type<ushort>(cur_s);
        ushort bi_u = as_type<ushort>(cur_b);
        if (g + 1u < num_groups && my_ok) {
            cur_w = w4[(g + 1u) * 2u];
            cur_s = s_row[g + 1u];
            cur_b = has_bias ? b_row[g + 1u] : T(0.0f);
        }
        ovf_any |= uint((sc_u & k_exp_mask) >= k_sc_lim) | uint((bi_u & k_exp_mask) >= k_bi_lim);

        uint sb = uint(sc_u) | (uint(bi_u) << 16);
        uint sb_x1 = simd_shuffle_xor(sb, 1);
        float s0, b0f, s1, b1f;
        dfm_moe_unpack_sb_w4<T>((b0 == 0u) ? sb : sb_x1, has_bias, s0, b0f);
        dfm_moe_unpack_sb_w4<T>((b0 == 0u) ? sb_x1 : sb, has_bias, s1, b1f);

        uint4 pk = dfm_moe_transpose_packs_16(wv, b0, b3);
        ulong k_off = ulong(g) << 6;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; h++) {
            ulong hk = k_off + ulong(h * 32u);
            Vec4 x0_a = ok0 ? dfm_moe_load_vec4<T, ALIGNED8>(x0 + hk) : Vec4(T(0.0f));
            Vec4 x1_a = ok1 ? dfm_moe_load_vec4<T, ALIGNED8>(x1 + hk) : Vec4(T(0.0f));
            Vec4 x0_b = ok0 ? dfm_moe_load_vec4<T, ALIGNED8>(x0 + hk + 16ul) : Vec4(T(0.0f));
            Vec4 x1_b = ok1 ? dfm_moe_load_vec4<T, ALIGNED8>(x1 + hk + 16ul) : Vec4(T(0.0f));
            Vec4 w0a, w0b, w1a, w1b;
            dfm_moe_dequant_pair_w4<T>((h == 0u) ? pk.x : pk.z, s0, b0f, w0a, w0b);
            dfm_moe_dequant_pair_w4<T>((h == 0u) ? pk.y : pk.w, s1, b1f, w1a, w1b);
            dfm_moe_nax_mma_16x16x32<T>(
                D,
                Vec8(x0_a.x, x0_a.y, x0_a.z, x0_a.w, x1_a.x, x1_a.y, x1_a.z, x1_a.w),
                Vec8(x0_b.x, x0_b.y, x0_b.z, x0_b.w, x1_b.x, x1_b.y, x1_b.z, x1_b.w),
                Vec8(w0a.x, w0a.y, w0a.z, w0a.w, w1a.x, w1a.y, w1a.z, w1a.w),
                Vec8(w0b.x, w0b.y, w0b.z, w0b.w, w1b.x, w1b.y, w1b.z, w1b.w)
            );
        }
    }

    if (__builtin_expect(simd_or(ovf_any) != 0u, 0)) {
        dfm_moe_w4_full_f32_fallback_16<T>(
            x0, x1, w_packed, scales, biases, e, n0, sn_col, ok0, ok1,
            p.N, p.N, 0u, k_words, num_groups, has_bias, sc, D
        );
    }

    uint oc = n0 + sn_col + uint(sc.x);
    if (oc < p.N) {
        if (r0 < count) {
            uint pair0 = sorted_pairs[start + r0];
            if (pair0 < p.pairs) {
                float4 v0 = ok0 ? float4(D[0], D[1], D[2], D[3]) : float4(0.0f);
                dfm_moe_store_vec4<T>(out, pair0, oc, p.N, v0);
            }
        }
        if (r1 < count) {
            uint pair1 = sorted_pairs[start + r1];
            if (pair1 < p.pairs) {
                float4 v1 = ok1 ? float4(D[4], D[5], D[6], D[7]) : float4(0.0f);
                dfm_moe_store_vec4<T>(out, pair1, oc, p.N, v1);
            }
        }
    }
}

template <typename T, bool ALIGNED8>
static inline void dfm_moe_expert_sg_32x16(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uint *sorted_pairs,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmExpertParams &p,
    uint e,
    uint start,
    uint count,
    uint n0,
    uint sn_col,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    using Vec8 = vec<T, 8>;
    constexpr ushort k_exp_mask = is_same_v<T, half> ? 0x7C00u : 0x7F80u;
    constexpr ushort k_sc_lim   = is_same_v<T, half> ? 0x6800u : 0x7000u;
    constexpr ushort k_bi_lim   = is_same_v<T, half> ? 0x7800u : 0x7000u;

    short2 sc = dfm_moe_nax_16x32_coord(lid);
    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;

    uint ra0 = uint(sc.y);
    uint ra1 = ra0 + 8u;
    uint rb0 = ra0 + 16u;
    uint rb1 = ra0 + 24u;
    uint xra0, xra1, xrb0, xrb1;
    bool oka0, oka1, okb0, okb1;
    dfm_moe_resolve_xrow(sorted_pairs, lhs_idx, p, start, count, ra0, xra0, oka0);
    dfm_moe_resolve_xrow(sorted_pairs, lhs_idx, p, start, count, ra1, xra1, oka1);
    dfm_moe_resolve_xrow(sorted_pairs, lhs_idx, p, start, count, rb0, xrb0, okb0);
    dfm_moe_resolve_xrow(sorted_pairs, lhs_idx, p, start, count, rb1, xrb1, okb1);

    uint K = p.K;
    uint k_words = K >> 3;
    uint num_groups = K >> 6;
    bool has_bias = (p.has_bias != 0u);

    const device T *xa0 = oka0 ? (x + ulong(xra0) * ulong(K) + uint(sc.x)) : x;
    const device T *xa1 = oka1 ? (x + ulong(xra1) * ulong(K) + uint(sc.x)) : x;
    const device T *xb0 = okb0 ? (x + ulong(xrb0) * ulong(K) + uint(sc.x)) : x;
    const device T *xb1 = okb1 ? (x + ulong(xrb1) * ulong(K) + uint(sc.x)) : x;

    uint my_col = n0 + sn_col + b0 * 8u + uint(sc.y);
    bool my_ok = (my_col < p.N);
    ulong e_row = ulong(e) * ulong(p.N) + ulong(my_ok ? my_col : 0u);
    const device uint4 *w4 = reinterpret_cast<const device uint4 *>(w_packed + e_row * ulong(k_words)) + b3;
    const device T *s_row = scales + e_row * ulong(num_groups);
    const device T *b_row = has_bias ? (biases + e_row * ulong(num_groups)) : s_row;

    vec<float, 8> Da = vec<float, 8>(0.0f);
    vec<float, 8> Db = vec<float, 8>(0.0f);

    uint4 cur_w = my_ok ? w4[0] : uint4(0u);
    T cur_s = my_ok ? s_row[0] : T(0.0f);
    T cur_b = (my_ok && has_bias) ? b_row[0] : T(0.0f);
    uint ovf_any = 0u;

    for (uint g = 0u; g < num_groups; g++) {
        uint4 wv = cur_w;
        ushort sc_u = as_type<ushort>(cur_s);
        ushort bi_u = as_type<ushort>(cur_b);
        if (g + 1u < num_groups && my_ok) {
            cur_w = w4[(g + 1u) * 2u];
            cur_s = s_row[g + 1u];
            cur_b = has_bias ? b_row[g + 1u] : T(0.0f);
        }
        ovf_any |= uint((sc_u & k_exp_mask) >= k_sc_lim) | uint((bi_u & k_exp_mask) >= k_bi_lim);

        uint sb = uint(sc_u) | (uint(bi_u) << 16);
        uint sb_x1 = simd_shuffle_xor(sb, 1);
        float s0, b0f, s1, b1f;
        dfm_moe_unpack_sb_w4<T>((b0 == 0u) ? sb : sb_x1, has_bias, s0, b0f);
        dfm_moe_unpack_sb_w4<T>((b0 == 0u) ? sb_x1 : sb, has_bias, s1, b1f);

        uint4 pk = dfm_moe_transpose_packs_16(wv, b0, b3);
        ulong k_off = ulong(g) << 6;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; h++) {
            ulong hk = k_off + ulong(h * 32u);
            Vec4 w0a, w0b, w1a, w1b;
            dfm_moe_dequant_pair_w4<T>((h == 0u) ? pk.x : pk.z, s0, b0f, w0a, w0b);
            dfm_moe_dequant_pair_w4<T>((h == 0u) ? pk.y : pk.w, s1, b1f, w1a, w1b);
            Vec8 b_0(w0a.x, w0a.y, w0a.z, w0a.w, w1a.x, w1a.y, w1a.z, w1a.w);
            Vec8 b_1(w0b.x, w0b.y, w0b.z, w0b.w, w1b.x, w1b.y, w1b.z, w1b.w);

            Vec4 ta0 = oka0 ? dfm_moe_load_vec4<T, ALIGNED8>(xa0 + hk) : Vec4(T(0.0f));
            Vec4 ta1 = oka1 ? dfm_moe_load_vec4<T, ALIGNED8>(xa1 + hk) : Vec4(T(0.0f));
            Vec4 ta2 = oka0 ? dfm_moe_load_vec4<T, ALIGNED8>(xa0 + hk + 16ul) : Vec4(T(0.0f));
            Vec4 ta3 = oka1 ? dfm_moe_load_vec4<T, ALIGNED8>(xa1 + hk + 16ul) : Vec4(T(0.0f));
            dfm_moe_nax_mma_16x16x32<T>(
                Da,
                Vec8(ta0.x, ta0.y, ta0.z, ta0.w, ta1.x, ta1.y, ta1.z, ta1.w),
                Vec8(ta2.x, ta2.y, ta2.z, ta2.w, ta3.x, ta3.y, ta3.z, ta3.w),
                b_0, b_1
            );

            Vec4 tb0 = okb0 ? dfm_moe_load_vec4<T, ALIGNED8>(xb0 + hk) : Vec4(T(0.0f));
            Vec4 tb1 = okb1 ? dfm_moe_load_vec4<T, ALIGNED8>(xb1 + hk) : Vec4(T(0.0f));
            Vec4 tb2 = okb0 ? dfm_moe_load_vec4<T, ALIGNED8>(xb0 + hk + 16ul) : Vec4(T(0.0f));
            Vec4 tb3 = okb1 ? dfm_moe_load_vec4<T, ALIGNED8>(xb1 + hk + 16ul) : Vec4(T(0.0f));
            dfm_moe_nax_mma_16x16x32<T>(
                Db,
                Vec8(tb0.x, tb0.y, tb0.z, tb0.w, tb1.x, tb1.y, tb1.z, tb1.w),
                Vec8(tb2.x, tb2.y, tb2.z, tb2.w, tb3.x, tb3.y, tb3.z, tb3.w),
                b_0, b_1
            );
        }
    }

    if (__builtin_expect(simd_or(ovf_any) != 0u, 0)) {
        dfm_moe_w4_full_f32_fallback_16<T>(
            xa0, xa1, w_packed, scales, biases, e, n0, sn_col, oka0, oka1,
            p.N, p.N, 0u, k_words, num_groups, has_bias, sc, Da
        );
        dfm_moe_w4_full_f32_fallback_16<T>(
            xb0, xb1, w_packed, scales, biases, e, n0, sn_col, okb0, okb1,
            p.N, p.N, 0u, k_words, num_groups, has_bias, sc, Db
        );
    }

    uint oc = n0 + sn_col + uint(sc.x);
    if (oc < p.N) {
        if (ra0 < count) {
            uint pa0 = sorted_pairs[start + ra0];
            if (pa0 < p.pairs) {
                float4 va0 = oka0 ? float4(Da[0], Da[1], Da[2], Da[3]) : float4(0.0f);
                dfm_moe_store_vec4<T>(out, pa0, oc, p.N, va0);
            }
        }
        if (ra1 < count) {
            uint pa1 = sorted_pairs[start + ra1];
            if (pa1 < p.pairs) {
                float4 va1 = oka1 ? float4(Da[4], Da[5], Da[6], Da[7]) : float4(0.0f);
                dfm_moe_store_vec4<T>(out, pa1, oc, p.N, va1);
            }
        }
        if (rb0 < count) {
            uint pb0 = sorted_pairs[start + rb0];
            if (pb0 < p.pairs) {
                float4 vb0 = okb0 ? float4(Db[0], Db[1], Db[2], Db[3]) : float4(0.0f);
                dfm_moe_store_vec4<T>(out, pb0, oc, p.N, vb0);
            }
        }
        if (rb1 < count) {
            uint pb1 = sorted_pairs[start + rb1];
            if (pb1 < p.pairs) {
                float4 vb1 = okb1 ? float4(Db[4], Db[5], Db[6], Db[7]) : float4(0.0f);
                dfm_moe_store_vec4<T>(out, pb1, oc, p.N, vb1);
            }
        }
    }
}

template <typename T>
__attribute__((noinline)) static void dfm_moe_expert_unaligned_x(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uint *sorted_pairs,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmExpertParams &p,
    uint e,
    uint start,
    uint count,
    uint n0,
    uint sn_col,
    uint lid
) {
    if (count <= 16u) {
        dfm_moe_expert_sg_16x16<T, false>(
            x, w_packed, scales, biases, sorted_pairs, lhs_idx, out, p,
            e, start, count, n0, sn_col, lid
        );
    } else {
        dfm_moe_expert_sg_32x16<T, false>(
            x, w_packed, scales, biases, sorted_pairs, lhs_idx, out, p,
            e, start, count, n0, sn_col, lid
        );
    }
}

template <typename T>
static void dfm_gather_qmm_w4g64_expert_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uint *sorted_pairs,
    const device uint4 *tile_desc,
    const device uint *num_tiles,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmExpertParams &p,
    uint2 tgid,
    uint tid,
    uint sid,
    uint lid
) {
    /* Grid is (max_tiles, ceil_div(N, 64), 1): 2D hardware rasterization keeps expert weights & activations hot in L2. */
    uint tile_id = tgid.x;
    uint n0 = tgid.y * 64u;
    if (n0 >= p.N) return;

    uint active_tiles = num_tiles[0];
    if (tile_id >= active_tiles || tile_id >= p.max_tiles) return;

    uint4 td = tile_desc[tile_id];
    uint raw_e = td.x;
    uint start = td.y;
    uint count = td.z;
    if (count == 0u || start >= p.pairs) return;
    if (count > p.bm) count = p.bm;
    if (start + count > p.pairs) count = p.pairs - start;

    /* Sentinel OOB expert index: zero output rows for all OOB pairs in this tile. */
    if (raw_e >= p.E) {
        uint total = count * 64u;
        for (uint i = tid; i < total; i += 128u) {
            uint ci = i >> 6;
            uint col = n0 + (i & 63u);
            if (col < p.N) {
                uint pair = sorted_pairs[start + ci];
                if (pair < p.pairs) {
                    out[ulong(pair) * ulong(p.N) + ulong(col)] = T(0.0f);
                }
            }
        }
        return;
    }

    /* 1x4 simdgroups (each owns 16 cols of BN=64): 100% SG utilization at count <= 16 and shared-W at 17..32. */
    uint sn_col = sid * 16u;
    if (__builtin_expect((ulong(x) & 7ul) != 0ul, 0)) {
        dfm_moe_expert_unaligned_x<T>(
            x, w_packed, scales, biases, sorted_pairs, lhs_idx, out, p,
            raw_e, start, count, n0, sn_col, lid
        );
        return;
    }
    if (count <= 16u) {
        dfm_moe_expert_sg_16x16<T, true>(
            x, w_packed, scales, biases, sorted_pairs, lhs_idx, out, p,
            raw_e, start, count, n0, sn_col, lid
        );
    } else {
        dfm_moe_expert_sg_32x16<T, true>(
            x, w_packed, scales, biases, sorted_pairs, lhs_idx, out, p,
            raw_e, start, count, n0, sn_col, lid
        );
    }
}

#define DEFINE_GATHER_QMM_W4G64_EXPERT(SFX, T)                                            \
kernel void dfm_m4_gather_qmm_w4g64_expert_##SFX(                                         \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device uint *sorted_pairs [[buffer(4)]],                                        \
    const device uint4 *tile_desc [[buffer(5)]],                                          \
    const device uint *num_tiles [[buffer(6)]],                                           \
    const device uchar *lhs_idx [[buffer(7)]],                                            \
    device T *out [[buffer(8)]],                                                          \
    constant GatherQmmExpertParams &p [[buffer(9)]],                                      \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_gather_qmm_w4g64_expert_impl<T>(                                                  \
        x, w, s, b, sorted_pairs, tile_desc, num_tiles, lhs_idx, out, p,                  \
        tgid, tid, sid, lid                                                               \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W4G64_EXPERT(bf16, bfloat)
DEFINE_GATHER_QMM_W4G64_EXPERT(f16,  half)

/* =========================================================================
 * 6. Fused Zero-SMEM Expert-Stationary W4 g64 Gate+Up+SwiGLU Kernel
 *    - count <= 3: 4-SG K-coalesced multi-token W4 GEMV (512B sweeps, 1x W read)
 *    - count >= 4: 2x2-SG 0-SMEM reg-decode NAX matmul2d(16,16,32) (16 F32 accs)
 * ========================================================================= */

template <typename T>
__attribute__((always_inline)) static float dfm_moe_swiglu_scalar(
    float gv,
    float uv,
    bool silu_on_up,
    bool round_step
) {
    float gf = float(T(gv));
    float uf = float(T(uv));
    float a = silu_on_up ? uf : gf;
    float b = silu_on_up ? gf : uf;
    if (round_step) {
        float sg = float(T(1.0f / (1.0f + exp(-a))));
        float si = float(T(a * sg));
        return si * b;
    }
    return (a / (1.0f + exp(-a))) * b;
}

template <typename T>
__attribute__((always_inline)) static float4 dfm_moe_swiglu_vec4(
    float4 gv,
    float4 uv,
    bool silu_on_up,
    bool round_step
) {
    using Vec4 = vec<T, 4>;
    float4 gf = float4(Vec4(gv));
    float4 uf = float4(Vec4(uv));
    float4 a = silu_on_up ? uf : gf;
    float4 b = silu_on_up ? gf : uf;
    if (round_step) {
        float4 sg = float4(Vec4(1.0f / (1.0f + exp(-a))));
        float4 si = float4(Vec4(a * sg));
        return si * b;
    }
    return (a / (1.0f + exp(-a))) * b;
}

__attribute__((always_inline)) static void dfm_moe_resolve_glu_pair(
    const device uint *sorted_pairs,
    uint pairs,
    uint K_top,
    uint M,
    uint start,
    uint count,
    uint row_in_tile,
    thread uint &out_pair,
    thread uint &out_xrow,
    thread bool &out_ok
) {
    if (row_in_tile >= count) {
        out_pair = 0u;
        out_xrow = 0u;
        out_ok = false;
        return;
    }
    uint pair = sorted_pairs[start + row_in_tile];
    if (pair >= pairs) {
        out_pair = 0u;
        out_xrow = 0u;
        out_ok = false;
        return;
    }
    uint m = pair / K_top;
    out_pair = pair;
    out_xrow = (m < M) ? m : 0u;
    out_ok = (m < M);
}

template <typename T, uint C, bool ALIGNED8>
static inline void dfm_moe_expert_glu_gemv(
    const device T *x,
    const device uint *gate_w,
    const device T *gate_s,
    const device T *gate_b,
    const device uint *up_w,
    const device T *up_s,
    const device T *up_b,
    const device uint *sorted_pairs,
    device T *out,
    constant GatherQmmExpertGluParams &p,
    uint e,
    uint start,
    uint count,
    uint n0,
    uint sid,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    uint pairs = p.M * p.K_top;
    uint K = p.K;
    uint k_words = K >> 3;
    uint k_quads = K >> 5;
    uint num_groups = K >> 6;
    bool has_bias = (p.has_bias != 0u);
    bool is_paired = (p.is_paired != 0u);
    bool silu_on_up = (p.flags & 1u) != 0u;
    bool round_step = (p.flags & 2u) != 0u;

    uint pair_c[C];
    const device T *x_c[C];
    bool ok_c[C];
    #pragma clang loop unroll(full)
    for (uint ci = 0u; ci < C; ci++) {
        uint xr;
        dfm_moe_resolve_glu_pair(
            sorted_pairs, pairs, p.K_top, p.M, start, count, ci, pair_c[ci], xr, ok_c[ci]
        );
        x_c[ci] = x + ulong(xr) * ulong(K);
    }

    const device uint *uw_base = is_paired ? up_w : gate_w;
    const device T *us_base = is_paired ? up_s : gate_s;
    const device T *ub_base = is_paired ? up_b : gate_b;

    /* 4 SGs each own 8 contiguous rows across BN=32. */
    uint r_start = n0 + sid * 8u;
    for (uint ri = 0u; ri < 8u; ri++) {
        uint r = r_start + ri;
        if (r >= p.N) break;

        ulong g_row = ulong(e) * ulong(p.w_rows) + ulong(p.gate_off + r);
        ulong u_row = is_paired
            ? (ulong(e) * ulong(p.N) + ulong(r))
            : (ulong(e) * ulong(p.w_rows) + ulong(p.up_off + r));

        const device uint4 *wg = reinterpret_cast<const device uint4 *>(gate_w + g_row * ulong(k_words));
        const device T *sg = gate_s + g_row * ulong(num_groups);
        const device T *bg = has_bias ? (gate_b + g_row * ulong(num_groups)) : sg;
        const device uint4 *wu = reinterpret_cast<const device uint4 *>(uw_base + u_row * ulong(k_words));
        const device T *su = us_base + u_row * ulong(num_groups);
        const device T *bu = has_bias ? (ub_base + u_row * ulong(num_groups)) : su;

        float4 ag[C];
        float4 au[C];
        #pragma clang loop unroll(full)
        for (uint ci = 0u; ci < C; ci++) {
            ag[ci] = float4(0.0f);
            au[ci] = float4(0.0f);
        }

        if constexpr (ALIGNED8) {
            for (uint q = lid; q < k_quads; q += 32u) {
                uint g = q >> 1;
                float scg = float(sg[g]);
                float big = has_bias ? float(bg[g]) : 0.0f;
                float scu = float(su[g]);
                float biu = has_bias ? float(bu[g]) : 0.0f;
                uint4 wdg = wg[q];
                uint4 wdu = wu[q];
                uint xb = q << 3;

                #define DFM_EXPERT_GLU_WORD(WG, WU, OFF) do { \
                    ushort lg_ = ushort(WG); ushort hg_ = ushort((WG) >> 16); \
                    float4 qg0_ = float4(lg_ & 0xFu, (lg_ >> 4) & 0xFu, (lg_ >> 8) & 0xFu, lg_ >> 12); \
                    float4 qg1_ = float4(hg_ & 0xFu, (hg_ >> 4) & 0xFu, (hg_ >> 8) & 0xFu, hg_ >> 12); \
                    float4 wg0_ = has_bias ? fma(qg0_, scg, big) : ((qg0_ - 8.0f) * scg); \
                    float4 wg1_ = has_bias ? fma(qg1_, scg, big) : ((qg1_ - 8.0f) * scg); \
                    ushort lu_ = ushort(WU); ushort hu_ = ushort((WU) >> 16); \
                    float4 qu0_ = float4(lu_ & 0xFu, (lu_ >> 4) & 0xFu, (lu_ >> 8) & 0xFu, lu_ >> 12); \
                    float4 qu1_ = float4(hu_ & 0xFu, (hu_ >> 4) & 0xFu, (hu_ >> 8) & 0xFu, hu_ >> 12); \
                    float4 wu0_ = has_bias ? fma(qu0_, scu, biu) : ((qu0_ - 8.0f) * scu); \
                    float4 wu1_ = has_bias ? fma(qu1_, scu, biu) : ((qu1_ - 8.0f) * scu); \
                    for (uint ci = 0u; ci < C; ci++) { \
                        if (ok_c[ci]) { \
                            const device Vec4 *x4_ = reinterpret_cast<const device Vec4 *>(x_c[ci]); \
                            float4 x0_ = float4(x4_[xb + (OFF)]); \
                            float4 x1_ = float4(x4_[xb + (OFF) + 1u]); \
                            ag[ci] = fma(x0_, wg0_, ag[ci]); \
                            ag[ci] = fma(x1_, wg1_, ag[ci]); \
                            au[ci] = fma(x0_, wu0_, au[ci]); \
                            au[ci] = fma(x1_, wu1_, au[ci]); \
                        } \
                    } \
                } while (0)
                DFM_EXPERT_GLU_WORD(wdg.x, wdu.x, 0u);
                DFM_EXPERT_GLU_WORD(wdg.y, wdu.y, 2u);
                DFM_EXPERT_GLU_WORD(wdg.z, wdu.z, 4u);
                DFM_EXPERT_GLU_WORD(wdg.w, wdu.w, 6u);
                #undef DFM_EXPERT_GLU_WORD
            }
        } else {
            for (uint q = lid; q < k_quads; q += 32u) {
                uint g = q >> 1;
                uint k_off = q << 5;
                float scg = float(sg[g]);
                float big = has_bias ? float(bg[g]) : 0.0f;
                float scu = float(su[g]);
                float biu = has_bias ? float(bu[g]) : 0.0f;
                uint4 wdg = wg[q];
                uint4 wdu = wu[q];
                #pragma clang loop unroll(full)
                for (uint ci = 0u; ci < C; ci++) {
                    if (ok_c[ci]) {
                        ag[ci] = dfm_moe_w4_quad_scalar(wdg, scg, big, has_bias, x_c[ci], k_off, ag[ci]);
                        au[ci] = dfm_moe_w4_quad_scalar(wdu, scu, biu, has_bias, x_c[ci], k_off, au[ci]);
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint ci = 0u; ci < C; ci++) {
            float gs = simd_sum((ag[ci].x + ag[ci].y) + (ag[ci].z + ag[ci].w));
            float us = simd_sum((au[ci].x + au[ci].y) + (au[ci].z + au[ci].w));
            if (lid == 0u && pair_c[ci] < pairs) {
                float act = ok_c[ci] ? dfm_moe_swiglu_scalar<T>(gs, us, silu_on_up, round_step) : 0.0f;
                out[ulong(pair_c[ci]) * ulong(p.N) + ulong(r)] = T(act);
            }
        }
    }
}

template <typename T, bool ALIGNED8>
static inline void dfm_moe_expert_glu_nax_16x16(
    const device T *x,
    const device uint *gate_w,
    const device T *gate_s,
    const device T *gate_b,
    const device uint *up_w,
    const device T *up_s,
    const device T *up_b,
    const device uint *sorted_pairs,
    device T *out,
    constant GatherQmmExpertGluParams &p,
    uint e,
    uint start,
    uint count,
    uint row_base,
    uint n0,
    uint sn_col,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    using Vec8 = vec<T, 8>;
    constexpr ushort k_exp_mask = is_same_v<T, half> ? 0x7C00u : 0x7F80u;
    constexpr ushort k_sc_lim   = is_same_v<T, half> ? 0x6800u : 0x7000u;
    constexpr ushort k_bi_lim   = is_same_v<T, half> ? 0x7800u : 0x7000u;

    short2 sc = dfm_moe_nax_16x32_coord(lid);
    uint b0 = lid & 1u;
    uint b3 = (lid >> 3) & 1u;

    uint pairs = p.M * p.K_top;
    uint r0 = row_base + uint(sc.y);
    uint r1 = r0 + 8u;
    uint pair0, pair1, xr0, xr1;
    bool ok0, ok1;
    dfm_moe_resolve_glu_pair(sorted_pairs, pairs, p.K_top, p.M, start, count, r0, pair0, xr0, ok0);
    dfm_moe_resolve_glu_pair(sorted_pairs, pairs, p.K_top, p.M, start, count, r1, pair1, xr1, ok1);

    uint K = p.K;
    uint k_words = K >> 3;
    uint num_groups = K >> 6;
    bool has_bias = (p.has_bias != 0u);
    bool is_paired = (p.is_paired != 0u);

    const device T *x0 = ok0 ? (x + ulong(xr0) * ulong(K) + uint(sc.x)) : x;
    const device T *x1 = ok1 ? (x + ulong(xr1) * ulong(K) + uint(sc.x)) : x;

    uint my_col = n0 + sn_col + b0 * 8u + uint(sc.y);
    bool my_ok = (my_col < p.N);
    uint col_clamped = my_ok ? my_col : 0u;
    ulong g_row = ulong(e) * ulong(p.w_rows) + ulong(p.gate_off + col_clamped);
    uint u_w_rows = is_paired ? p.N : p.w_rows;
    uint u_row_off = is_paired ? 0u : p.up_off;
    ulong u_row = ulong(e) * ulong(u_w_rows) + ulong(u_row_off + col_clamped);

    const device uint4 *wg4 = reinterpret_cast<const device uint4 *>(gate_w + g_row * ulong(k_words)) + b3;
    const device T *sg_r = gate_s + g_row * ulong(num_groups);
    const device T *bg_r = has_bias ? (gate_b + g_row * ulong(num_groups)) : sg_r;

    const device uint *uw_base = is_paired ? up_w : gate_w;
    const device T *us_base = is_paired ? up_s : gate_s;
    const device T *ub_base = is_paired ? up_b : gate_b;
    const device uint4 *wu4 = reinterpret_cast<const device uint4 *>(uw_base + u_row * ulong(k_words)) + b3;
    const device T *su_r = us_base + u_row * ulong(num_groups);
    const device T *bu_r = has_bias ? (ub_base + u_row * ulong(num_groups)) : su_r;

    vec<float, 8> Dg = vec<float, 8>(0.0f);
    vec<float, 8> Du = vec<float, 8>(0.0f);
    uint ovf_any = 0u;

    for (uint g = 0u; g < num_groups; g++) {
        uint4 wvg = my_ok ? wg4[g * 2u] : uint4(0u);
        ushort scg_u = as_type<ushort>(my_ok ? sg_r[g] : T(0.0f));
        ushort big_u = as_type<ushort>((my_ok && has_bias) ? bg_r[g] : T(0.0f));
        uint4 wvu = my_ok ? wu4[g * 2u] : uint4(0u);
        ushort scu_u = as_type<ushort>(my_ok ? su_r[g] : T(0.0f));
        ushort biu_u = as_type<ushort>((my_ok && has_bias) ? bu_r[g] : T(0.0f));

        ovf_any |= uint((scg_u & k_exp_mask) >= k_sc_lim) | uint((big_u & k_exp_mask) >= k_bi_lim) |
                   uint((scu_u & k_exp_mask) >= k_sc_lim) | uint((biu_u & k_exp_mask) >= k_bi_lim);

        uint sbg = uint(scg_u) | (uint(big_u) << 16);
        uint sbg_x1 = simd_shuffle_xor(sbg, 1);
        float sg0, bg0, sg1, bg1;
        dfm_moe_unpack_sb_w4<T>((b0 == 0u) ? sbg : sbg_x1, has_bias, sg0, bg0);
        dfm_moe_unpack_sb_w4<T>((b0 == 0u) ? sbg_x1 : sbg, has_bias, sg1, bg1);

        uint sbu = uint(scu_u) | (uint(biu_u) << 16);
        uint sbu_x1 = simd_shuffle_xor(sbu, 1);
        float su0, bu0, su1, bu1;
        dfm_moe_unpack_sb_w4<T>((b0 == 0u) ? sbu : sbu_x1, has_bias, su0, bu0);
        dfm_moe_unpack_sb_w4<T>((b0 == 0u) ? sbu_x1 : sbu, has_bias, su1, bu1);

        uint4 pkg = dfm_moe_transpose_packs_16(wvg, b0, b3);
        uint4 pku = dfm_moe_transpose_packs_16(wvu, b0, b3);

        ulong k_off = ulong(g) << 6;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; h++) {
            ulong hk = k_off + ulong(h * 32u);
            Vec4 x0_a = ok0 ? dfm_moe_load_vec4<T, ALIGNED8>(x0 + hk) : Vec4(T(0.0f));
            Vec4 x1_a = ok1 ? dfm_moe_load_vec4<T, ALIGNED8>(x1 + hk) : Vec4(T(0.0f));
            Vec4 x0_b = ok0 ? dfm_moe_load_vec4<T, ALIGNED8>(x0 + hk + 16ul) : Vec4(T(0.0f));
            Vec4 x1_b = ok1 ? dfm_moe_load_vec4<T, ALIGNED8>(x1 + hk + 16ul) : Vec4(T(0.0f));
            Vec8 xa(x0_a.x, x0_a.y, x0_a.z, x0_a.w, x1_a.x, x1_a.y, x1_a.z, x1_a.w);
            Vec8 xb(x0_b.x, x0_b.y, x0_b.z, x0_b.w, x1_b.x, x1_b.y, x1_b.z, x1_b.w);

            Vec4 w0a, w0b, w1a, w1b;
            dfm_moe_dequant_pair_w4<T>((h == 0u) ? pkg.x : pkg.z, sg0, bg0, w0a, w0b);
            dfm_moe_dequant_pair_w4<T>((h == 0u) ? pkg.y : pkg.w, sg1, bg1, w1a, w1b);
            dfm_moe_nax_mma_16x16x32<T>(
                Dg, xa, xb,
                Vec8(w0a.x, w0a.y, w0a.z, w0a.w, w1a.x, w1a.y, w1a.z, w1a.w),
                Vec8(w0b.x, w0b.y, w0b.z, w0b.w, w1b.x, w1b.y, w1b.z, w1b.w)
            );

            dfm_moe_dequant_pair_w4<T>((h == 0u) ? pku.x : pku.z, su0, bu0, w0a, w0b);
            dfm_moe_dequant_pair_w4<T>((h == 0u) ? pku.y : pku.w, su1, bu1, w1a, w1b);
            dfm_moe_nax_mma_16x16x32<T>(
                Du, xa, xb,
                Vec8(w0a.x, w0a.y, w0a.z, w0a.w, w1a.x, w1a.y, w1a.z, w1a.w),
                Vec8(w0b.x, w0b.y, w0b.z, w0b.w, w1b.x, w1b.y, w1b.z, w1b.w)
            );
        }
    }

    if (__builtin_expect(simd_or(ovf_any) != 0u, 0)) {
        dfm_moe_w4_full_f32_fallback_16<T>(
            x0, x1, gate_w, gate_s, gate_b, e, n0, sn_col, ok0, ok1,
            p.N, p.w_rows, p.gate_off, k_words, num_groups, has_bias, sc, Dg
        );
        dfm_moe_w4_full_f32_fallback_16<T>(
            x0, x1, uw_base, us_base, ub_base, e, n0, sn_col, ok0, ok1,
            p.N, u_w_rows, u_row_off, k_words, num_groups, has_bias, sc, Du
        );
    }

    uint oc = n0 + sn_col + uint(sc.x);
    bool silu_on_up = (p.flags & 1u) != 0u;
    bool round_step = (p.flags & 2u) != 0u;
    if (oc < p.N) {
        if (r0 < count && pair0 < pairs) {
            float4 v0 = ok0
                ? dfm_moe_swiglu_vec4<T>(
                      float4(Dg[0], Dg[1], Dg[2], Dg[3]),
                      float4(Du[0], Du[1], Du[2], Du[3]),
                      silu_on_up, round_step)
                : float4(0.0f);
            dfm_moe_store_vec4<T>(out, pair0, oc, p.N, v0);
        }
        if (r1 < count && pair1 < pairs) {
            float4 v1 = ok1
                ? dfm_moe_swiglu_vec4<T>(
                      float4(Dg[4], Dg[5], Dg[6], Dg[7]),
                      float4(Du[4], Du[5], Du[6], Du[7]),
                      silu_on_up, round_step)
                : float4(0.0f);
            dfm_moe_store_vec4<T>(out, pair1, oc, p.N, v1);
        }
    }
}

template <typename T>
__attribute__((noinline)) static void dfm_moe_expert_glu_unaligned_x(
    const device T *x,
    const device uint *gate_w,
    const device T *gate_s,
    const device T *gate_b,
    const device uint *up_w,
    const device T *up_s,
    const device T *up_b,
    const device uint *sorted_pairs,
    device T *out,
    constant GatherQmmExpertGluParams &p,
    uint e,
    uint start,
    uint count,
    uint expert_total,
    uint n0,
    uint sid,
    uint lid
) {
    if (expert_total <= 3u && count == 1u) {
        dfm_moe_expert_glu_gemv<T, 1u, false>(
            x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_pairs, out, p,
            e, start, count, n0, sid, lid
        );
    } else if (expert_total <= 3u && count == 2u) {
        dfm_moe_expert_glu_gemv<T, 2u, false>(
            x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_pairs, out, p,
            e, start, count, n0, sid, lid
        );
    } else if (expert_total <= 3u && count == 3u) {
        dfm_moe_expert_glu_gemv<T, 3u, false>(
            x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_pairs, out, p,
            e, start, count, n0, sid, lid
        );
    } else {
        uint row_base = (sid >> 1) * 16u;
        uint sn_col = (sid & 1u) * 16u;
        if (row_base >= count) return;
        dfm_moe_expert_glu_nax_16x16<T, false>(
            x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_pairs, out, p,
            e, start, count, row_base, n0, sn_col, lid
        );
    }
}

template <typename T>
static void dfm_gather_qmm_w4g64_expert_glu_impl(
    const device T *x,
    const device uint *gate_w,
    const device T *gate_s,
    const device T *gate_b,
    const device uint *up_w,
    const device T *up_s,
    const device T *up_b,
    const device uint *sorted_pairs,
    const device uint4 *tile_desc,
    const device uint *num_tiles,
    device T *out,
    constant GatherQmmExpertGluParams &p,
    uint2 tgid,
    uint tid,
    uint sid,
    uint lid
) {
    /* Grid is (max_tiles, ceil_div(N, 32), 1): 2x2 SGs keep accumulator count at 16 F32 regs across bm=16|32. */
    uint tile_id = tgid.x;
    uint n0 = tgid.y * 32u;
    if (n0 >= p.N) return;

    uint active_tiles = num_tiles[0];
    if (tile_id >= active_tiles || tile_id >= p.max_tiles) return;

    uint4 td = tile_desc[tile_id];
    uint raw_e = td.x;
    uint start = td.y;
    uint count = td.z;
    uint expert_total = (td.w != 0u) ? td.w : count;
    uint pairs = p.M * p.K_top;
    if (count == 0u || start >= pairs) return;
    if (count > p.bm) count = p.bm;
    if (start + count > pairs) count = pairs - start;
    if (expert_total < count) expert_total = count;

    /* Sentinel OOB expert index: zero output rows for all OOB pairs in this tile. */
    if (raw_e >= p.E) {
        uint total = count * 32u;
        for (uint i = tid; i < total; i += 128u) {
            uint ci = i >> 5;
            uint col = n0 + (i & 31u);
            if (col < p.N) {
                uint pair = sorted_pairs[start + ci];
                if (pair < pairs) {
                    out[ulong(pair) * ulong(p.N) + ulong(col)] = T(0.0f);
                }
            }
        }
        return;
    }

    if (__builtin_expect((ulong(x) & 7ul) != 0ul, 0)) {
        dfm_moe_expert_glu_unaligned_x<T>(
            x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_pairs, out, p,
            raw_e, start, count, expert_total, n0, sid, lid
        );
        return;
    }

    if (expert_total <= 3u && count == 1u) {
        dfm_moe_expert_glu_gemv<T, 1u, true>(
            x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_pairs, out, p,
            raw_e, start, count, n0, sid, lid
        );
    } else if (expert_total <= 3u && count == 2u) {
        dfm_moe_expert_glu_gemv<T, 2u, true>(
            x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_pairs, out, p,
            raw_e, start, count, n0, sid, lid
        );
    } else if (expert_total <= 3u && count == 3u) {
        dfm_moe_expert_glu_gemv<T, 3u, true>(
            x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_pairs, out, p,
            raw_e, start, count, n0, sid, lid
        );
    } else {
        uint row_base = (sid >> 1) * 16u;
        uint sn_col = (sid & 1u) * 16u;
        if (row_base >= count) return;
        dfm_moe_expert_glu_nax_16x16<T, true>(
            x, gate_w, gate_s, gate_b, up_w, up_s, up_b, sorted_pairs, out, p,
            raw_e, start, count, row_base, n0, sn_col, lid
        );
    }
}

#define DEFINE_GATHER_QMM_W4G64_EXPERT_GLU(SFX, T)                                        \
kernel void dfm_m4_gather_qmm_w4g64_expert_glu_##SFX(                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *gate_w [[buffer(1)]],                                              \
    const device T *gate_s [[buffer(2)]],                                                 \
    const device T *gate_b [[buffer(3)]],                                                 \
    const device uint *up_w [[buffer(4)]],                                                \
    const device T *up_s [[buffer(5)]],                                                   \
    const device T *up_b [[buffer(6)]],                                                   \
    const device uint *sorted_pairs [[buffer(7)]],                                        \
    const device uint4 *tile_desc [[buffer(8)]],                                          \
    const device uint *num_tiles [[buffer(9)]],                                           \
    device T *out [[buffer(10)]],                                                         \
    constant GatherQmmExpertGluParams &p [[buffer(11)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_gather_qmm_w4g64_expert_glu_impl<T>(                                              \
        x, gate_w, gate_s, gate_b, up_w, up_s, up_b,                                      \
        sorted_pairs, tile_desc, num_tiles, out, p, tgid, tid, sid, lid                   \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W4G64_EXPERT_GLU(bf16, bfloat)
DEFINE_GATHER_QMM_W4G64_EXPERT_GLU(f16,  half)

/* =========================================================================
 * 7. Native W3 & W6 (g32/g64/g128, affine & symmetric) MoE Kernels
 * ========================================================================= */

template <typename T, uint LANES_PER_ROW>
__attribute__((always_inline)) static inline float dfm_moe_dot_w3_row(
    const device T *x_row,
    const device uint *w_row,
    const device T *s_r,
    const device T *b_r,
    uint K,
    uint group_size,
    bool has_bias,
    uint lane_in_row
) {
    uint k_blks = K >> 5;
    uint qg_shift = dfm_qg_shift_w4(group_size);
    float4 acc4 = float4(0.0f);

    if ((ulong(x_row) & 7ul) == 0ul) {
        using Vec4 = vec<T, 4>;
        const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_row);
        if (has_bias) {
            for (uint q = lane_in_row; q < k_blks; q += LANES_PER_ROW) {
                uint g = q >> qg_shift;
                float sc = float(s_r[g]);
                float bi = float(b_r[g]);
                const device uint *wp = w_row + q * 3u;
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
            for (uint q = lane_in_row; q < k_blks; q += LANES_PER_ROW) {
                uint g = q >> qg_shift;
                float sc = float(s_r[g]);
                const device uint *wp = w_row + q * 3u;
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
    } else {
        for (uint q = lane_in_row; q < k_blks; q += LANES_PER_ROW) {
            uint k_off = q << 5;
            uint g = q >> qg_shift;
            float sc = float(s_r[g]);
            float bi = has_bias ? float(b_r[g]) : 0.0f;
            const device uint *wp = w_row + q * 3u;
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
            acc4 = fma(float4(x_row[k_off + 0u],  x_row[k_off + 1u],  x_row[k_off + 2u],  x_row[k_off + 3u]),  w0, acc4);
            acc4 = fma(float4(x_row[k_off + 4u],  x_row[k_off + 5u],  x_row[k_off + 6u],  x_row[k_off + 7u]),  w1, acc4);
            acc4 = fma(float4(x_row[k_off + 8u],  x_row[k_off + 9u],  x_row[k_off + 10u], x_row[k_off + 11u]), w2, acc4);
            acc4 = fma(float4(x_row[k_off + 12u], x_row[k_off + 13u], x_row[k_off + 14u], x_row[k_off + 15u]), w3, acc4);
            acc4 = fma(float4(x_row[k_off + 16u], x_row[k_off + 17u], x_row[k_off + 18u], x_row[k_off + 19u]), w4, acc4);
            acc4 = fma(float4(x_row[k_off + 20u], x_row[k_off + 21u], x_row[k_off + 22u], x_row[k_off + 23u]), w5, acc4);
            acc4 = fma(float4(x_row[k_off + 24u], x_row[k_off + 25u], x_row[k_off + 26u], x_row[k_off + 27u]), w6, acc4);
            acc4 = fma(float4(x_row[k_off + 28u], x_row[k_off + 29u], x_row[k_off + 30u], x_row[k_off + 31u]), w7, acc4);
        }
    }

    float acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    if constexpr (LANES_PER_ROW >= 16u) acc += simd_shuffle_xor(acc, 8);
    if constexpr (LANES_PER_ROW >= 32u) acc += simd_shuffle_xor(acc, 16);
    return acc;
}

template <typename T, uint LANES_PER_ROW>
__attribute__((always_inline)) static inline float dfm_moe_dot_w6_row(
    const device T *x_row,
    const device uint *w_row,
    const device T *s_r,
    const device T *b_r,
    uint K,
    uint group_size,
    bool has_bias,
    uint lane_in_row
) {
    uint k_blks = K >> 5;
    uint qg_shift = dfm_qg_shift_w4(group_size);
    float4 acc4 = float4(0.0f);

    if ((ulong(x_row) & 7ul) == 0ul) {
        using Vec4 = vec<T, 4>;
        const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_row);
        if (has_bias) {
            for (uint q = lane_in_row; q < k_blks; q += LANES_PER_ROW) {
                uint g = q >> qg_shift;
                float sc = float(s_r[g]);
                float bi = float(b_r[g]);
                const device uint *wp = w_row + q * 6u;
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
            for (uint q = lane_in_row; q < k_blks; q += LANES_PER_ROW) {
                uint g = q >> qg_shift;
                float sc = float(s_r[g]);
                const device uint *wp = w_row + q * 6u;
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
    } else {
        for (uint q = lane_in_row; q < k_blks; q += LANES_PER_ROW) {
            uint k_off = q << 5;
            uint g = q >> qg_shift;
            float sc = float(s_r[g]);
            float bi = has_bias ? float(b_r[g]) : 0.0f;
            const device uint *wp = w_row + q * 6u;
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
            acc4 = fma(float4(x_row[k_off + 0u],  x_row[k_off + 1u],  x_row[k_off + 2u],  x_row[k_off + 3u]),  w0, acc4);
            acc4 = fma(float4(x_row[k_off + 4u],  x_row[k_off + 5u],  x_row[k_off + 6u],  x_row[k_off + 7u]),  w1, acc4);
            acc4 = fma(float4(x_row[k_off + 8u],  x_row[k_off + 9u],  x_row[k_off + 10u], x_row[k_off + 11u]), w2, acc4);
            acc4 = fma(float4(x_row[k_off + 12u], x_row[k_off + 13u], x_row[k_off + 14u], x_row[k_off + 15u]), w3, acc4);
            acc4 = fma(float4(x_row[k_off + 16u], x_row[k_off + 17u], x_row[k_off + 18u], x_row[k_off + 19u]), w4, acc4);
            acc4 = fma(float4(x_row[k_off + 20u], x_row[k_off + 21u], x_row[k_off + 22u], x_row[k_off + 23u]), w5, acc4);
            acc4 = fma(float4(x_row[k_off + 24u], x_row[k_off + 25u], x_row[k_off + 26u], x_row[k_off + 27u]), w6, acc4);
            acc4 = fma(float4(x_row[k_off + 28u], x_row[k_off + 29u], x_row[k_off + 30u], x_row[k_off + 31u]), w7, acc4);
        }
    }

    float acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    if constexpr (LANES_PER_ROW >= 16u) acc += simd_shuffle_xor(acc, 8);
    if constexpr (LANES_PER_ROW >= 32u) acc += simd_shuffle_xor(acc, 16);
    return acc;
}

template <typename T, uint LANES_PER_ROW>
__attribute__((always_inline)) static inline float dfm_moe_dot_w4_row(
    const device T *x_row,
    const device uint *w_row,
    const device T *s_r,
    const device T *b_r,
    uint K,
    uint group_size,
    bool has_bias,
    uint lane_in_row
) {
    uint k_blks = K >> 5;
    uint qg_shift = dfm_qg_shift_w4(group_size);
    float4 acc4 = float4(0.0f);
    for (uint q = lane_in_row; q < k_blks; q += LANES_PER_ROW) {
        uint g = q >> qg_shift;
        float sc = float(s_r[g]);
        float bi = has_bias ? float(b_r[g]) : 0.0f;
        const device uint *wp = w_row + (q << 2);
        uint4 wd = uint4(wp[0], wp[1], wp[2], wp[3]);
        if ((ulong(x_row) & 7ul) == 0ul) {
            using Vec4 = vec<T, 4>;
            const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_row);
            acc4 = has_bias
                ? dfm_moe_w4_quad_aff(wd, sc, bi, x4, q << 3, acc4)
                : dfm_moe_w4_quad_sym(wd, sc, x4, q << 3, acc4);
        } else {
            acc4 = dfm_moe_w4_quad_scalar(wd, sc, bi, has_bias, x_row, q << 5, acc4);
        }
    }
    float acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    if constexpr (LANES_PER_ROW >= 16u) acc += simd_shuffle_xor(acc, 8);
    if constexpr (LANES_PER_ROW >= 32u) acc += simd_shuffle_xor(acc, 16);
    return acc;
}

template <typename T, uint LANES_PER_ROW>
__attribute__((always_inline)) static inline float dfm_moe_dot_w8_row(
    const device T *x_row,
    const device uint *w_row,
    const device T *s_r,
    const device T *b_r,
    uint K,
    uint group_size,
    bool has_bias,
    uint lane_in_row
) {
    uint k_blks = K >> 5;
    uint qg_shift = dfm_qg_shift_w4(group_size);
    float sub_bias = has_bias ? 0.0f : 128.0f;
    float4 acc4 = float4(0.0f);
    for (uint q = lane_in_row; q < k_blks; q += LANES_PER_ROW) {
        uint g = q >> qg_shift;
        float sc = float(s_r[g]);
        float bi = has_bias ? float(b_r[g]) : 0.0f;
        const device uint *wp = w_row + (q << 3);
        uint k_off = q << 5;
        for (uint wi = 0u; wi < 8u; wi++) {
            float4 qv = dfm_unpack_w8_4(wp[wi], sub_bias);
            float4 wv = has_bias ? fma(qv, sc, bi) : (qv * sc);
            uint ko = k_off + wi * 4u;
            acc4 = fma(float4(x_row[ko + 0u], x_row[ko + 1u], x_row[ko + 2u], x_row[ko + 3u]), wv, acc4);
        }
    }
    float acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    if constexpr (LANES_PER_ROW >= 16u) acc += simd_shuffle_xor(acc, 8);
    if constexpr (LANES_PER_ROW >= 32u) acc += simd_shuffle_xor(acc, 16);
    return acc;
}

/* 7a. W3 / W6 Single Gather Decode (g32/g64/g128, affine & symmetric) */
template <typename T, int BITS, uint LANES_PER_ROW>
static inline void dfm_gather_qmm_w36_dec_lanes(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uchar *rhs_idx,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmDecParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint num_sgs
) {
    constexpr uint ROWS_PER_SG = 32u / LANES_PER_ROW;
    uint rows_per_tg = num_sgs * ROWS_PER_SG;
    uint row_in_sg = lid / LANES_PER_ROW;
    uint lane_in_row = lid & (LANES_PER_ROW - 1u);
    uint r = tgid.x * rows_per_tg + sid * ROWS_PER_SG + row_in_sg;
    uint pair = tgid.y;
    if (pair >= p.pairs || r >= p.N) return;

    long raw_e = dfm_moe_read_idx(rhs_idx, ulong(pair), p.rhs_idx_is_s32);
    bool e_ok = (raw_e >= 0L) && (ulong(raw_e) < ulong(p.E));

    long raw_x = 0L;
    if (p.x_mode == 0u) {
        raw_x = long(pair / p.t_dim);
    } else if (p.x_mode == 1u) {
        raw_x = long(pair);
    } else {
        raw_x = dfm_moe_read_idx(lhs_idx, ulong(pair), p.lhs_idx_is_s32);
    }
    bool x_ok = (raw_x >= 0L) && (ulong(raw_x) < ulong(p.m_lhs));

    if (!e_ok || !x_ok) {
        if (lane_in_row == 0u) {
            out[ulong(pair) * ulong(p.N) + ulong(r)] = T(0.0f);
        }
        return;
    }

    uint e = uint(raw_e);
    uint x_r = uint(raw_x);
    uint K = p.K;
    uint gs = p.pad0;
    uint gs_shift = (gs == 32u) ? 5u : ((gs == 64u) ? 6u : 7u);
    uint k_words = (K * uint(BITS)) >> 5;
    uint num_groups = K >> gs_shift;
    bool has_bias = (p.has_bias != 0u);

    ulong e_row = ulong(e) * ulong(p.N) + ulong(r);
    const device uint *w_row = w_packed + e_row * ulong(k_words);
    const device T *s_r = scales + e_row * ulong(num_groups);
    const device T *b_r = has_bias ? (biases + e_row * ulong(num_groups)) : s_r;
    const device T *x_row = x + ulong(x_r) * ulong(K);

    float acc;
    if constexpr (BITS == 3) {
        acc = dfm_moe_dot_w3_row<T, LANES_PER_ROW>(x_row, w_row, s_r, b_r, K, gs, has_bias, lane_in_row);
    } else {
        acc = dfm_moe_dot_w6_row<T, LANES_PER_ROW>(x_row, w_row, s_r, b_r, K, gs, has_bias, lane_in_row);
    }
    if (lane_in_row == 0u) {
        out[ulong(pair) * ulong(p.N) + ulong(r)] = T(acc);
    }
}

template <typename T, int BITS>
__attribute__((always_inline)) static inline void dfm_gather_qmm_w36_dec_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uchar *rhs_idx,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmDecParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint num_sgs = tg_size >> 5;
    if (p.lanes_per_row == 8u) {
        dfm_gather_qmm_w36_dec_lanes<T, BITS, 8u>(x, w_packed, scales, biases, rhs_idx, lhs_idx, out, p, tgid, sid, lid, num_sgs);
    } else if (p.lanes_per_row == 16u) {
        dfm_gather_qmm_w36_dec_lanes<T, BITS, 16u>(x, w_packed, scales, biases, rhs_idx, lhs_idx, out, p, tgid, sid, lid, num_sgs);
    } else {
        dfm_gather_qmm_w36_dec_lanes<T, BITS, 32u>(x, w_packed, scales, biases, rhs_idx, lhs_idx, out, p, tgid, sid, lid, num_sgs);
    }
}

#define DEFINE_GATHER_QMM_W36_DEC(WNAME, BITS, SFX, T)                                    \
kernel void dfm_m4_gather_qmm_##WNAME##_dec_##SFX(                                        \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *lhs_idx [[buffer(5)]],                                            \
    device T *out [[buffer(6)]],                                                          \
    constant GatherQmmDecParams &p [[buffer(7)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w36_dec_impl<T, BITS>(                                                 \
        x, w, s, b, rhs_idx, lhs_idx, out, p, tgid, sid, lid, tg_size.x                   \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W36_DEC(w3, 3, bf16, bfloat)
DEFINE_GATHER_QMM_W36_DEC(w3, 3, f16,  half)
DEFINE_GATHER_QMM_W36_DEC(w6, 6, bf16, bfloat)
DEFINE_GATHER_QMM_W36_DEC(w6, 6, f16,  half)

/* 7b. W3 Fused Zero-SMEM Decode Gate + Up + SwiGLU (g32/g64/g128) */
template <typename T, uint LANES_PER_ROW>
static inline void dfm_gather_qmm_w3_glu_lanes(
    const device T *x,
    const device uint *gate_w,
    const device T *gate_s,
    const device T *gate_b,
    const device uint *up_w,
    const device T *up_s,
    const device T *up_b,
    const device uchar *rhs_idx,
    device T *out,
    constant GatherQmmGluParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint num_sgs
) {
    constexpr uint ROWS_PER_SG = 32u / LANES_PER_ROW;
    uint rows_per_tg = num_sgs * ROWS_PER_SG;
    uint row_in_sg = lid / LANES_PER_ROW;
    uint lane_in_row = lid & (LANES_PER_ROW - 1u);
    uint r = tgid.x * rows_per_tg + sid * ROWS_PER_SG + row_in_sg;
    uint pair = tgid.y;
    uint total_pairs = p.M * p.K_top;
    if (pair >= total_pairs || r >= p.N) return;

    long raw_e = dfm_moe_read_idx(rhs_idx, ulong(pair), p.idx_is_s32);
    bool e_ok = (raw_e >= 0L) && (ulong(raw_e) < ulong(p.E));
    if (!e_ok) {
        if (lane_in_row == 0u) {
            out[ulong(pair) * ulong(p.N) + ulong(r)] = T(0.0f);
        }
        return;
    }

    uint e = uint(raw_e);
    uint m = pair / p.K_top;
    uint K = p.K;
    uint gs = p.pad0;
    uint k_words = (K * 3u) >> 5;
    uint k_blks = K >> 5;
    uint num_groups = K / gs;
    uint qg_shift = dfm_qg_shift_w4(gs);
    bool has_bias = (p.has_bias != 0u);
    bool is_paired = (p.is_paired != 0u);
    bool silu_on_up = (p.flags & 1u) != 0u;

    ulong g_row = ulong(e) * ulong(p.w_rows) + ulong(p.gate_off + r);
    ulong u_row = is_paired
        ? (ulong(e) * ulong(p.N) + ulong(r))
        : (ulong(e) * ulong(p.w_rows) + ulong(p.up_off + r));

    const device uint *wg = gate_w + g_row * ulong(k_words);
    const device T *sg = gate_s + g_row * ulong(num_groups);
    const device T *bg = has_bias ? (gate_b + g_row * ulong(num_groups)) : sg;

    const device uint *uw_base = is_paired ? up_w : gate_w;
    const device T *us_base = is_paired ? up_s : gate_s;
    const device T *ub_base = is_paired ? up_b : gate_b;
    const device uint *wu = uw_base + u_row * ulong(k_words);
    const device T *su = us_base + u_row * ulong(num_groups);
    const device T *bu = has_bias ? (ub_base + u_row * ulong(num_groups)) : su;

    const device T *x_row = x + ulong(m) * ulong(K);
    float4 acc_g = float4(0.0f);
    float4 acc_u = float4(0.0f);

    if ((ulong(x_row) & 7ul) == 0ul) {
        using Vec4 = vec<T, 4>;
        const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_row);
        for (uint q = lane_in_row; q < k_blks; q += LANES_PER_ROW) {
            uint g = q >> qg_shift;
            float scg = float(sg[g]);
            float big = has_bias ? float(bg[g]) : 0.0f;
            float scu = float(su[g]);
            float biu = has_bias ? float(bu[g]) : 0.0f;
            const device uint *wgp = wg + q * 3u;
            const device uint *wup = wu + q * 3u;
            uint vg0, vg1, vg2, vg3, vu0, vu1, vu2, vu3;
            dfm_split_3words_to_4x24(wgp[0], wgp[1], wgp[2], vg0, vg1, vg2, vg3);
            dfm_split_3words_to_4x24(wup[0], wup[1], wup[2], vu0, vu1, vu2, vu3);
            uint xb = q << 3;
            #define DFM_W3_PAIR_STEP(V_G, V_U, OFF) do {                                        \
                float4 x0_ = float4(x4[xb + (OFF)]);                                            \
                float4 x1_ = float4(x4[xb + (OFF) + 1u]);                                       \
                float4 qg0_ = dfm_unpack_w3_lo4(V_G);                                           \
                float4 qg1_ = dfm_unpack_w3_hi4(V_G);                                           \
                float4 qu0_ = dfm_unpack_w3_lo4(V_U);                                           \
                float4 qu1_ = dfm_unpack_w3_hi4(V_U);                                           \
                acc_g = fma(x0_, has_bias ? fma(qg0_, scg, big) : ((qg0_ - 4.0f) * scg), acc_g);\
                acc_g = fma(x1_, has_bias ? fma(qg1_, scg, big) : ((qg1_ - 4.0f) * scg), acc_g);\
                acc_u = fma(x0_, has_bias ? fma(qu0_, scu, biu) : ((qu0_ - 4.0f) * scu), acc_u);\
                acc_u = fma(x1_, has_bias ? fma(qu1_, scu, biu) : ((qu1_ - 4.0f) * scu), acc_u);\
            } while (0)
            DFM_W3_PAIR_STEP(vg0, vu0, 0u);
            DFM_W3_PAIR_STEP(vg1, vu1, 2u);
            DFM_W3_PAIR_STEP(vg2, vu2, 4u);
            DFM_W3_PAIR_STEP(vg3, vu3, 6u);
            #undef DFM_W3_PAIR_STEP
        }
    } else {
        float gs_acc = dfm_moe_dot_w3_row<T, LANES_PER_ROW>(x_row, wg, sg, bg, K, gs, has_bias, lane_in_row);
        float us_acc = dfm_moe_dot_w3_row<T, LANES_PER_ROW>(x_row, wu, su, bu, K, gs, has_bias, lane_in_row);
        if (lane_in_row == 0u) {
            float gf = float(T(gs_acc));
            float uf = float(T(us_acc));
            bool round_step = (p.flags & 2u) != 0u;
            float a = silu_on_up ? uf : gf;
            float b = silu_on_up ? gf : uf;
            float act = round_step
                ? (float(T(a * float(T(1.0f / (1.0f + exp(-a)))))) * b)
                : ((a / (1.0f + exp(-a))) * b);
            out[ulong(pair) * ulong(p.N) + ulong(r)] = T(act);
        }
        return;
    }

    float gsum = (acc_g.x + acc_g.y) + (acc_g.z + acc_g.w);
    float usum = (acc_u.x + acc_u.y) + (acc_u.z + acc_u.w);
    gsum += simd_shuffle_xor(gsum, 1);
    usum += simd_shuffle_xor(usum, 1);
    gsum += simd_shuffle_xor(gsum, 2);
    usum += simd_shuffle_xor(usum, 2);
    gsum += simd_shuffle_xor(gsum, 4);
    usum += simd_shuffle_xor(usum, 4);
    if constexpr (LANES_PER_ROW >= 16u) {
        gsum += simd_shuffle_xor(gsum, 8);
        usum += simd_shuffle_xor(usum, 8);
    }
    if constexpr (LANES_PER_ROW >= 32u) {
        gsum += simd_shuffle_xor(gsum, 16);
        usum += simd_shuffle_xor(usum, 16);
    }

    if (lane_in_row == 0u) {
        float gf = float(T(gsum));
        float uf = float(T(usum));
        bool round_step = (p.flags & 2u) != 0u;
        float a = silu_on_up ? uf : gf;
        float b = silu_on_up ? gf : uf;
        float act;
        if (round_step) {
            float s_v = float(T(1.0f / (1.0f + exp(-a))));
            float si = float(T(a * s_v));
            act = si * b;
        } else {
            act = (a / (1.0f + exp(-a))) * b;
        }
        out[ulong(pair) * ulong(p.N) + ulong(r)] = T(act);
    }
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_gather_qmm_w3_glu_impl(
    const device T *x,
    const device uint *gate_w,
    const device T *gate_s,
    const device T *gate_b,
    const device uint *up_w,
    const device T *up_s,
    const device T *up_b,
    const device uchar *rhs_idx,
    device T *out,
    constant GatherQmmGluParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint num_sgs = tg_size >> 5;
    if (p.lanes_per_row == 8u) {
        dfm_gather_qmm_w3_glu_lanes<T, 8u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, rhs_idx, out, p, tgid, sid, lid, num_sgs);
    } else if (p.lanes_per_row == 16u) {
        dfm_gather_qmm_w3_glu_lanes<T, 16u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, rhs_idx, out, p, tgid, sid, lid, num_sgs);
    } else {
        dfm_gather_qmm_w3_glu_lanes<T, 32u>(x, gate_w, gate_s, gate_b, up_w, up_s, up_b, rhs_idx, out, p, tgid, sid, lid, num_sgs);
    }
}

#define DEFINE_GATHER_QMM_W3_GLU(SFX, T)                                                  \
kernel void dfm_m4_gather_qmm_w3_glu_##SFX(                                               \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *gate_w [[buffer(1)]],                                              \
    const device T *gate_s [[buffer(2)]],                                                 \
    const device T *gate_b [[buffer(3)]],                                                 \
    const device uint *up_w [[buffer(4)]],                                                \
    const device T *up_s [[buffer(5)]],                                                   \
    const device T *up_b [[buffer(6)]],                                                   \
    const device uchar *rhs_idx [[buffer(7)]],                                            \
    device T *out [[buffer(8)]],                                                          \
    constant GatherQmmGluParams &p [[buffer(9)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w3_glu_impl<T>(                                                        \
        x, gate_w, gate_s, gate_b, up_w, up_s, up_b, rhs_idx, out, p, tgid, sid, lid, tg_size.x \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W3_GLU(bf16, bfloat)
DEFINE_GATHER_QMM_W3_GLU(f16,  half)

/* 7c. W3 Fused Zero-SMEM Decode Down + Weighted Combine (+ Optional Residual) */
template <typename T, bool INPLACE, uint LANES_PER_ROW>
static inline void dfm_gather_qmm_w3_combine_lanes(
    const device T *mid,
    const device uint *down_w,
    const device T *down_s,
    const device T *down_b,
    const device uchar *rhs_idx,
    const device uchar *w_route,
    const device uchar *res,
    device T *out,
    const device uchar *res_gate,
    constant GatherQmmCombineParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint num_sgs
) {
    constexpr uint ROWS_PER_SG = 32u / LANES_PER_ROW;
    uint rows_per_tg = num_sgs * ROWS_PER_SG;
    uint row_in_sg = lid / LANES_PER_ROW;
    uint lane_in_row = lid & (LANES_PER_ROW - 1u);
    uint r = tgid.x * rows_per_tg + sid * ROWS_PER_SG + row_in_sg;
    uint m = tgid.y;
    if (m >= p.M || r >= p.N) return;

    uint K = p.K;
    uint gs = dfm_decode_gsize_code((p.has_bias >> 1) & 3u);
    uint k_words = (K * 3u) >> 5;
    uint num_groups = K / gs;
    bool has_bias = (p.has_bias & 1u) != 0u;

    float total = 0.0f;
    ulong pair_base = ulong(m) * ulong(p.K_top);

    for (uint k_i = 0u; k_i < p.K_top; k_i++) {
        ulong pair = pair_base + ulong(k_i);
        long raw_e = dfm_moe_read_idx(rhs_idx, pair, p.idx_is_s32);
        bool ok = (raw_e >= 0L) && (ulong(raw_e) < ulong(p.E));
        if (!ok) {
            if (lane_in_row == 0u) {
                float w = dfm_moe_read_f32(w_route, pair, p.w_dtype);
                total = fma(w, 0.0f, total);
            }
            continue;
        }

        uint e = uint(raw_e);
        ulong e_row = ulong(e) * ulong(p.N) + ulong(r);
        const device uint *w_row = down_w + e_row * ulong(k_words);
        const device T *s_r = down_s + e_row * ulong(num_groups);
        const device T *b_r = has_bias ? (down_b + e_row * ulong(num_groups)) : s_r;
        const device T *x_row = mid + pair * ulong(K);

        float acc = dfm_moe_dot_w3_row<T, LANES_PER_ROW>(x_row, w_row, s_r, b_r, K, gs, has_bias, lane_in_row);
        if (lane_in_row == 0u) {
            float w = dfm_moe_read_f32(w_route, pair, p.w_dtype);
            total = fma(w, float(T(acc)), total);
        }
    }

    if (lane_in_row == 0u) {
        ulong o_idx = ulong(m) * ulong(p.N) + ulong(r);
        bool has_res = INPLACE || (p.epilogue == 1u);
        if (has_res) {
            float rv = INPLACE ? float(out[o_idx]) : dfm_moe_read_f32(res, o_idx, p.res_dtype);
            uint rg_fl = p.res_gate_flags;
            uint rg_mode = rg_fl & 3u;
            if (rg_mode != 0u) {
                bool rg_bcast = ((rg_fl >> 2) & 1u) != 0u;
                uint rg_dt = (rg_fl >> 3) & 3u;
                bool rg_round = ((rg_fl >> 5) & 1u) != 0u;
                ulong g_idx = rg_bcast ? ulong(m) : o_idx;
                float gv = dfm_moe_read_f32(res_gate, g_idx, rg_dt);
                if (rg_mode == 2u) {
                    gv = 1.0f / (1.0f + exp(-gv));
                    if (rg_round) gv = dfm_moe_round_dtype(gv, rg_dt);
                }
                rv = rv * gv;
                if (rg_round) rv = dfm_moe_round_dtype(rv, p.res_dtype);
            }
            if (((rg_fl >> 6) & 1u) != 0u) total = float(T(total));
            total += rv;
        }
        out[o_idx] = T(total);
    }
}

template <typename T, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_gather_qmm_w3_combine_impl(
    const device T *mid,
    const device uint *down_w,
    const device T *down_s,
    const device T *down_b,
    const device uchar *rhs_idx,
    const device uchar *w_route,
    const device uchar *res,
    device T *out,
    const device uchar *res_gate,
    constant GatherQmmCombineParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint num_sgs = tg_size >> 5;
    if (p.lanes_per_row == 8u) {
        dfm_gather_qmm_w3_combine_lanes<T, INPLACE, 8u>(mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, num_sgs);
    } else if (p.lanes_per_row == 16u) {
        dfm_gather_qmm_w3_combine_lanes<T, INPLACE, 16u>(mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, num_sgs);
    } else {
        dfm_gather_qmm_w3_combine_lanes<T, INPLACE, 32u>(mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, num_sgs);
    }
}

#define DEFINE_GATHER_QMM_W3_COMBINE(SFX, T)                                              \
kernel void dfm_m4_gather_qmm_w3_combine_##SFX(                                           \
    const device T *mid [[buffer(0)]],                                                    \
    const device uint *down_w [[buffer(1)]],                                              \
    const device T *down_s [[buffer(2)]],                                                 \
    const device T *down_b [[buffer(3)]],                                                 \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *w_route [[buffer(5)]],                                            \
    const device uchar *res [[buffer(6)]],                                                \
    device T *out [[buffer(7)]],                                                          \
    const device uchar *res_gate [[buffer(8)]],                                           \
    constant GatherQmmCombineParams &p [[buffer(9)]],                                     \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w3_combine_impl<T, false>(                                             \
        mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, tg_size.x \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_gather_qmm_w3_combine_##SFX##_inplace(                                 \
    const device T *mid [[buffer(0)]],                                                    \
    const device uint *down_w [[buffer(1)]],                                              \
    const device T *down_s [[buffer(2)]],                                                 \
    const device T *down_b [[buffer(3)]],                                                 \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *w_route [[buffer(5)]],                                            \
    const device uchar *res [[buffer(6)]],                                                \
    device T *out [[buffer(7)]],                                                          \
    const device uchar *res_gate [[buffer(8)]],                                           \
    constant GatherQmmCombineParams &p [[buffer(9)]],                                     \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w3_combine_impl<T, true>(                                              \
        mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, res_gate, p, tgid, sid, lid, tg_size.x \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W3_COMBINE(bf16, bfloat)
DEFINE_GATHER_QMM_W3_COMBINE(f16,  half)

/* 7d. W3 Fused Zero-SMEM Decode: Routed W3 Down+Combine + Shared Down (W3/W4/W6/W8) (+ HC Inject) */
template <typename T, bool INPLACE, uint LANES_PER_ROW>
__attribute__((always_inline)) static inline void dfm_gather_qmm_w3_combine_shared_lanes(
    const device T *mid,
    const device uint *down_w,
    const device T *down_s,
    const device T *down_b,
    const device uchar *rhs_idx,
    const device uchar *w_route,
    const device T *sh_x,
    const device uint *sh_w,
    const device T *sh_s,
    const device T *sh_b,
    const device uchar *sh_gate,
    const device T *hc_base,
    const device T *hc_scale,
    device T *out,
    constant GatherQmmCombineSharedParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint num_sgs
) {
    constexpr uint ROWS_PER_SG = 32u / LANES_PER_ROW;
    uint rows_per_tg = num_sgs * ROWS_PER_SG;
    uint row_in_sg = lid / LANES_PER_ROW;
    uint lane_in_row = lid & (LANES_PER_ROW - 1u);
    uint r = tgid.x * rows_per_tg + sid * ROWS_PER_SG + row_in_sg;
    uint m = tgid.y;
    if (m >= p.M || r >= p.N) return;

    uint K = p.K;
    uint gs = dfm_decode_gsize_code((p.flags >> 5) & 3u);
    uint sh_bits_code = (p.flags >> 7) & 3u; /* 0:3b, 1:4b, 2:6b, 3:8b */
    uint sh_gs = dfm_decode_gsize_code((p.flags >> 9) & 3u);
    uint k_words = (K * 3u) >> 5;
    uint num_groups = K / gs;
    bool has_bias = (p.flags & 1u) != 0u;
    bool sh_has_bias = (p.flags & 2u) != 0u;
    uint idx_is_s32 = (p.flags >> 2) & 1u;
    bool has_hc = INPLACE || ((p.flags & 8u) != 0u);
    bool hc_round_act = (p.flags & 16u) != 0u;

    float total = 0.0f;
    ulong pair_base = ulong(m) * ulong(p.K_top);

    for (uint k_i = 0u; k_i < p.K_top; k_i++) {
        ulong pair = pair_base + ulong(k_i);
        long raw_e = dfm_moe_read_idx(rhs_idx, pair, idx_is_s32);
        bool ok = (raw_e >= 0L) && (ulong(raw_e) < ulong(p.E));
        if (!ok) {
            if (lane_in_row == 0u) {
                float w = dfm_moe_read_f32(w_route, pair, p.w_dtype);
                total = fma(w, 0.0f, total);
            }
            continue;
        }

        uint e = uint(raw_e);
        ulong e_row = ulong(e) * ulong(p.N) + ulong(r);
        const device uint *w_row = down_w + e_row * ulong(k_words);
        const device T *s_r = down_s + e_row * ulong(num_groups);
        const device T *b_r = has_bias ? (down_b + e_row * ulong(num_groups)) : s_r;
        const device T *x_row = mid + pair * ulong(K);

        float acc = dfm_moe_dot_w3_row<T, LANES_PER_ROW>(x_row, w_row, s_r, b_r, K, gs, has_bias, lane_in_row);
        if (lane_in_row == 0u) {
            float w = dfm_moe_read_f32(w_route, pair, p.w_dtype);
            total = fma(w, float(T(acc)), total);
        }
    }

    uint K_sh = p.K_sh;
    uint sh_bits = (sh_bits_code == 0u) ? 3u : ((sh_bits_code == 1u) ? 4u : ((sh_bits_code == 2u) ? 6u : 8u));
    uint sh_k_words = (K_sh * sh_bits) >> 5;
    uint sh_num_groups = K_sh / sh_gs;
    const device uint *sh_w_row = sh_w + ulong(r) * ulong(sh_k_words);
    const device T *sh_s_r = sh_s + ulong(r) * ulong(sh_num_groups);
    const device T *sh_b_r = sh_has_bias ? (sh_b + ulong(r) * ulong(sh_num_groups)) : sh_s_r;
    const device T *sh_x_row = sh_x + ulong(m) * ulong(K_sh);

    float sh_acc;
    if (sh_bits == 3u) {
        sh_acc = dfm_moe_dot_w3_row<T, LANES_PER_ROW>(sh_x_row, sh_w_row, sh_s_r, sh_b_r, K_sh, sh_gs, sh_has_bias, lane_in_row);
    } else if (sh_bits == 4u) {
        sh_acc = dfm_moe_dot_w4_row<T, LANES_PER_ROW>(sh_x_row, sh_w_row, sh_s_r, sh_b_r, K_sh, sh_gs, sh_has_bias, lane_in_row);
    } else if (sh_bits == 6u) {
        sh_acc = dfm_moe_dot_w6_row<T, LANES_PER_ROW>(sh_x_row, sh_w_row, sh_s_r, sh_b_r, K_sh, sh_gs, sh_has_bias, lane_in_row);
    } else {
        sh_acc = dfm_moe_dot_w8_row<T, LANES_PER_ROW>(sh_x_row, sh_w_row, sh_s_r, sh_b_r, K_sh, sh_gs, sh_has_bias, lane_in_row);
    }

    float mlp_v = 0.0f;
    if (lane_in_row == 0u) {
        ulong o_idx = ulong(m) * ulong(p.N) + ulong(r);
        float rv = float(T(sh_acc));
        uint rg_fl = p.res_gate_flags;
        uint rg_mode = rg_fl & 3u;
        if (rg_mode != 0u) {
            bool rg_bcast = ((rg_fl >> 2) & 1u) != 0u;
            uint rg_dt = (rg_fl >> 3) & 3u;
            bool rg_round = ((rg_fl >> 5) & 1u) != 0u;
            ulong g_idx = rg_bcast ? ulong(m) : o_idx;
            float gv = dfm_moe_read_f32(sh_gate, g_idx, rg_dt);
            if (rg_mode == 2u) {
                gv = 1.0f / (1.0f + exp(-gv));
                if (rg_round) gv = dfm_moe_round_dtype(gv, rg_dt);
            }
            rv = rv * gv;
            if (rg_round) rv = float(T(rv));
        }
        if (((rg_fl >> 6) & 1u) != 0u) total = float(T(total));
        mlp_v = float(T(total + rv));
        if (!has_hc) {
            out[o_idx] = T(mlp_v);
        }
    }

    if (has_hc) {
        float src_v = simd_shuffle(mlp_v, row_in_sg * LANES_PER_ROW);
        uint G = p.hc_G;
        float s_div = (p.hc_act_mode == 1u)
            ? (hc_round_act ? float(T(as_type<float>(p.hc_sdiv_bits))) : as_type<float>(p.hc_sdiv_bits))
            : 1.0f;
        float s_mul = (p.hc_act_mode == 1u)
            ? (hc_round_act ? float(T(as_type<float>(p.hc_smul_bits))) : as_type<float>(p.hc_smul_bits))
            : 1.0f;
        ulong s_base = ulong(m) * ulong(p.hc_s_stride) + ulong(p.hc_s_off);
        ulong bg_base = ulong(m) * ulong(G) * ulong(p.N) + ulong(r);

        for (uint g = lane_in_row; g < G; g += LANES_PER_ROW) {
            float gv = float(hc_scale[s_base + ulong(g)]);
            if (p.hc_act_mode == 1u) {
                float sc = hc_round_act ? float(T(gv / s_div)) : (gv / s_div);
                float sg = 1.0f / (1.0f + exp(-sc));
                if (hc_round_act) sg = float(T(sg));
                gv = s_mul * sg;
                if (hc_round_act) gv = float(T(gv));
            }
            ulong h_off = bg_base + ulong(g) * ulong(p.N);
            float bv = INPLACE ? float(out[h_off]) : float(hc_base[h_off]);
            float prod = hc_round_act ? float(T(src_v * gv)) : (src_v * gv);
            out[h_off] = T(bv + prod);
        }
    }
}

template <typename T, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_gather_qmm_w3_combine_shared_impl(
    const device T *mid,
    const device uint *down_w,
    const device T *down_s,
    const device T *down_b,
    const device uchar *rhs_idx,
    const device uchar *w_route,
    const device T *sh_x,
    const device uint *sh_w,
    const device T *sh_s,
    const device T *sh_b,
    const device uchar *sh_gate,
    const device T *hc_base,
    const device T *hc_scale,
    device T *out,
    constant GatherQmmCombineSharedParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint num_sgs = tg_size >> 5;
    if (p.lanes_per_row == 8u) {
        dfm_gather_qmm_w3_combine_shared_lanes<T, INPLACE, 8u>(
            mid, down_w, down_s, down_b, rhs_idx, w_route,
            sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,
            tgid, sid, lid, num_sgs
        );
    } else if (p.lanes_per_row == 16u) {
        dfm_gather_qmm_w3_combine_shared_lanes<T, INPLACE, 16u>(
            mid, down_w, down_s, down_b, rhs_idx, w_route,
            sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,
            tgid, sid, lid, num_sgs
        );
    } else {
        dfm_gather_qmm_w3_combine_shared_lanes<T, INPLACE, 32u>(
            mid, down_w, down_s, down_b, rhs_idx, w_route,
            sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,
            tgid, sid, lid, num_sgs
        );
    }
}

#define DEFINE_GATHER_QMM_W3_COMBINE_SHARED(SFX, T)                                       \
kernel void dfm_m4_gather_qmm_w3_combine_shared_##SFX(                                    \
    const device T *mid [[buffer(0)]],                                                    \
    const device uint *down_w [[buffer(1)]],                                              \
    const device T *down_s [[buffer(2)]],                                                 \
    const device T *down_b [[buffer(3)]],                                                 \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *w_route [[buffer(5)]],                                            \
    const device T *sh_x [[buffer(6)]],                                                   \
    const device uint *sh_w [[buffer(7)]],                                                \
    const device T *sh_s [[buffer(8)]],                                                   \
    const device T *sh_b [[buffer(9)]],                                                   \
    const device uchar *sh_gate [[buffer(10)]],                                           \
    const device T *hc_base [[buffer(11)]],                                               \
    const device T *hc_scale [[buffer(12)]],                                              \
    device T *out [[buffer(13)]],                                                         \
    constant GatherQmmCombineSharedParams &p [[buffer(14)]],                              \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w3_combine_shared_impl<T, false>(                                      \
        mid, down_w, down_s, down_b, rhs_idx, w_route,                                    \
        sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,                       \
        tgid, sid, lid, tg_size.x                                                         \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_gather_qmm_w3_combine_shared_##SFX##_inplace(                          \
    const device T *mid [[buffer(0)]],                                                    \
    const device uint *down_w [[buffer(1)]],                                              \
    const device T *down_s [[buffer(2)]],                                                 \
    const device T *down_b [[buffer(3)]],                                                 \
    const device uchar *rhs_idx [[buffer(4)]],                                            \
    const device uchar *w_route [[buffer(5)]],                                            \
    const device T *sh_x [[buffer(6)]],                                                   \
    const device uint *sh_w [[buffer(7)]],                                                \
    const device T *sh_s [[buffer(8)]],                                                   \
    const device T *sh_b [[buffer(9)]],                                                   \
    const device uchar *sh_gate [[buffer(10)]],                                           \
    const device T *hc_base [[buffer(11)]],                                               \
    const device T *hc_scale [[buffer(12)]],                                              \
    device T *out [[buffer(13)]],                                                         \
    constant GatherQmmCombineSharedParams &p [[buffer(14)]],                              \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w3_combine_shared_impl<T, true>(                                       \
        mid, down_w, down_s, down_b, rhs_idx, w_route,                                    \
        sh_x, sh_w, sh_s, sh_b, sh_gate, hc_base, hc_scale, out, p,                       \
        tgid, sid, lid, tg_size.x                                                         \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W3_COMBINE_SHARED(bf16, bfloat)
DEFINE_GATHER_QMM_W3_COMBINE_SHARED(f16,  half)

/* 7e. W3 / W6 GPU-Sorted Expert-Stationary NAX Prefill (1x4 SG, BN=64, BK=64) */
template <typename T, int BITS, int BM_TILE>
static inline void dfm_gather_qmm_w36_expert_nax(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uint *sorted_pairs,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmExpertParams &p,
    threadgroup T *smem_a,
    threadgroup T *smem_b,
    threadgroup uint *smem_xrow,
    threadgroup uchar *smem_xok,
    uint raw_e,
    uint start,
    uint count,
    uint n0,
    uint tid,
    uint sid
) {
    constexpr int BK = 64;
    constexpr int A_STRIDE = BK + 8;
    constexpr int B_STRIDE = BK + 8;
    constexpr int BN = 64;
    using Vec4 = vec<T, 4>;

    if (tid < uint(BM_TILE)) {
        uint xr = 0u;
        bool ok = false;
        dfm_moe_resolve_xrow(sorted_pairs, lhs_idx, p, start, count, tid, xr, ok);
        smem_xrow[tid] = xr;
        smem_xok[tid] = ok ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        BM_TILE, 16, BK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> op;

    auto A_smem = tensor<threadgroup T, extents<int32_t, A_STRIDE, BM_TILE>, tensor_inline>(
        smem_a, extents<int32_t, A_STRIDE, BM_TILE>()
    );
    auto B_smem = tensor<threadgroup T, extents<int32_t, B_STRIDE, BN>, tensor_inline>(
        smem_b, extents<int32_t, B_STRIDE, BN>()
    );
    auto A_sg = A_smem.template slice<BK, BM_TILE>(0, 0);
    auto B_sg = B_smem.template slice<BK, 16>(0, int(sid) * 16);
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_sg), decltype(B_sg), float>();
    for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    uint K = p.K;
    uint gs = p.pad0;
    uint gs_shift = (gs == 32u) ? 5u : ((gs == 64u) ? 6u : 7u);
    uint k_words = (K * uint(BITS)) >> 5;
    uint num_groups = K >> gs_shift;
    bool has_bias = (p.has_bias != 0u);
    ulong e_base = ulong(raw_e) * ulong(p.N);

    uint b_lr = tid >> 1;
    uint b_lc = (tid & 1u) * 32u;
    uint gn = n0 + b_lr;

    /* 128 threads load BM_TILE * 64 elements of A: 8 elems/t (BM=16) or 16 elems/t (BM=32) */
    constexpr uint A_VEC4_TOTAL = uint(BM_TILE * (BK / 4));

    for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
        for (uint idx4 = tid; idx4 < A_VEC4_TOTAL; idx4 += 128u) {
            uint ar = idx4 >> 4;
            uint ac = (idx4 & 15u) << 2;
            uint gk = k0 + ac;
            threadgroup Vec4 *dst_a4 = reinterpret_cast<threadgroup Vec4 *>(smem_a + ar * uint(A_STRIDE) + ac);
            if (smem_xok[ar] != 0u && gk < K) {
                const device T *xp = x + ulong(smem_xrow[ar]) * ulong(K) + gk;
                if ((ulong(xp) & 7ul) == 0ul) {
                    *dst_a4 = *reinterpret_cast<const device Vec4 *>(xp);
                } else {
                    *dst_a4 = Vec4(xp[0], xp[1], xp[2], xp[3]);
                }
            } else {
                *dst_a4 = Vec4(T(0.0f));
            }
        }

        uint gk = k0 + b_lc;
        threadgroup Vec4 *dst_b4 = reinterpret_cast<threadgroup Vec4 *>(smem_b + b_lr * uint(B_STRIDE) + b_lc);
        if (gn < p.N && gk < K) {
            ulong erow = e_base + ulong(gn);
            uint g_idx = gk >> gs_shift;
            float sc = float(scales[erow * ulong(num_groups) + g_idx]);
            float bi = has_bias ? float(biases[erow * ulong(num_groups) + g_idx]) : 0.0f;
            if constexpr (BITS == 3) {
                const device uint *wp = w_packed + erow * ulong(k_words) + (gk >> 5) * 3u;
                uint v0, v1, v2, v3;
                dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                if (has_bias) {
                    dst_b4[0] = Vec4(fma(dfm_unpack_w3_lo4(v0), sc, bi));
                    dst_b4[1] = Vec4(fma(dfm_unpack_w3_hi4(v0), sc, bi));
                    dst_b4[2] = Vec4(fma(dfm_unpack_w3_lo4(v1), sc, bi));
                    dst_b4[3] = Vec4(fma(dfm_unpack_w3_hi4(v1), sc, bi));
                    dst_b4[4] = Vec4(fma(dfm_unpack_w3_lo4(v2), sc, bi));
                    dst_b4[5] = Vec4(fma(dfm_unpack_w3_hi4(v2), sc, bi));
                    dst_b4[6] = Vec4(fma(dfm_unpack_w3_lo4(v3), sc, bi));
                    dst_b4[7] = Vec4(fma(dfm_unpack_w3_hi4(v3), sc, bi));
                } else {
                    dst_b4[0] = Vec4((dfm_unpack_w3_lo4(v0) - 4.0f) * sc);
                    dst_b4[1] = Vec4((dfm_unpack_w3_hi4(v0) - 4.0f) * sc);
                    dst_b4[2] = Vec4((dfm_unpack_w3_lo4(v1) - 4.0f) * sc);
                    dst_b4[3] = Vec4((dfm_unpack_w3_hi4(v1) - 4.0f) * sc);
                    dst_b4[4] = Vec4((dfm_unpack_w3_lo4(v2) - 4.0f) * sc);
                    dst_b4[5] = Vec4((dfm_unpack_w3_hi4(v2) - 4.0f) * sc);
                    dst_b4[6] = Vec4((dfm_unpack_w3_lo4(v3) - 4.0f) * sc);
                    dst_b4[7] = Vec4((dfm_unpack_w3_hi4(v3) - 4.0f) * sc);
                }
            } else {
                const device uint *wp = w_packed + erow * ulong(k_words) + (gk >> 4) * 3u;
                uint v0, v1, v2, v3, v4, v5, v6, v7;
                dfm_split_3words_to_4x24(wp[0], wp[1], wp[2], v0, v1, v2, v3);
                dfm_split_3words_to_4x24(wp[3], wp[4], wp[5], v4, v5, v6, v7);
                if (has_bias) {
                    dst_b4[0] = Vec4(fma(dfm_unpack_w6_4(v0), sc, bi));
                    dst_b4[1] = Vec4(fma(dfm_unpack_w6_4(v1), sc, bi));
                    dst_b4[2] = Vec4(fma(dfm_unpack_w6_4(v2), sc, bi));
                    dst_b4[3] = Vec4(fma(dfm_unpack_w6_4(v3), sc, bi));
                    dst_b4[4] = Vec4(fma(dfm_unpack_w6_4(v4), sc, bi));
                    dst_b4[5] = Vec4(fma(dfm_unpack_w6_4(v5), sc, bi));
                    dst_b4[6] = Vec4(fma(dfm_unpack_w6_4(v6), sc, bi));
                    dst_b4[7] = Vec4(fma(dfm_unpack_w6_4(v7), sc, bi));
                } else {
                    dst_b4[0] = Vec4((dfm_unpack_w6_4(v0) - 32.0f) * sc);
                    dst_b4[1] = Vec4((dfm_unpack_w6_4(v1) - 32.0f) * sc);
                    dst_b4[2] = Vec4((dfm_unpack_w6_4(v2) - 32.0f) * sc);
                    dst_b4[3] = Vec4((dfm_unpack_w6_4(v3) - 32.0f) * sc);
                    dst_b4[4] = Vec4((dfm_unpack_w6_4(v4) - 32.0f) * sc);
                    dst_b4[5] = Vec4((dfm_unpack_w6_4(v5) - 32.0f) * sc);
                    dst_b4[6] = Vec4((dfm_unpack_w6_4(v6) - 32.0f) * sc);
                    dst_b4[7] = Vec4((dfm_unpack_w6_4(v7) - 32.0f) * sc);
                }
            }
        } else {
            for (uint i = 0u; i < 8u; i++) dst_b4[i] = Vec4(T(0.0f));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(A_sg, B_sg, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_n0 = n0 + sid * 16u;
    for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint c = sg_n0 + uint(idx[0]);
            if (r < count && c < p.N) {
                uint pair = sorted_pairs[start + r];
                if (pair < p.pairs) {
                    float v = (smem_xok[r] != 0u) ? c_coop[i] : 0.0f;
                    out[ulong(pair) * ulong(p.N) + ulong(c)] = T(v);
                }
            }
        }
    }
}

template <typename T, int BITS>
static void dfm_gather_qmm_w36_expert_impl(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    const device uint *sorted_pairs,
    const device uint4 *tile_desc,
    const device uint *num_tiles,
    const device uchar *lhs_idx,
    device T *out,
    constant GatherQmmExpertParams &p,
    threadgroup T *smem_a,
    threadgroup T *smem_b,
    threadgroup uint *smem_xrow,
    threadgroup uchar *smem_xok,
    uint2 tgid,
    uint tid,
    uint sid
) {
    uint tile_id = tgid.x;
    uint n0 = tgid.y * 64u;
    if (n0 >= p.N) return;

    uint active_tiles = num_tiles[0];
    if (tile_id >= active_tiles || tile_id >= p.max_tiles) return;

    uint4 td = tile_desc[tile_id];
    uint raw_e = td.x;
    uint start = td.y;
    uint count = td.z;
    if (count == 0u || start >= p.pairs) return;
    if (count > p.bm) count = p.bm;
    if (start + count > p.pairs) count = p.pairs - start;

    if (raw_e >= p.E) {
        uint total = count * 64u;
        for (uint i = tid; i < total; i += 128u) {
            uint ci = i >> 6;
            uint col = n0 + (i & 63u);
            if (col < p.N) {
                uint pair = sorted_pairs[start + ci];
                if (pair < p.pairs) {
                    out[ulong(pair) * ulong(p.N) + ulong(col)] = T(0.0f);
                }
            }
        }
        return;
    }

    if (count <= 16u) {
        dfm_gather_qmm_w36_expert_nax<T, BITS, 16>(
            x, w_packed, scales, biases, sorted_pairs, lhs_idx, out, p,
            smem_a, smem_b, smem_xrow, smem_xok, raw_e, start, count, n0, tid, sid
        );
    } else {
        dfm_gather_qmm_w36_expert_nax<T, BITS, 32>(
            x, w_packed, scales, biases, sorted_pairs, lhs_idx, out, p,
            smem_a, smem_b, smem_xrow, smem_xok, raw_e, start, count, n0, tid, sid
        );
    }
}

#define DEFINE_GATHER_QMM_W36_EXPERT(WNAME, BITS, SFX, T)                                 \
kernel void dfm_m4_gather_qmm_##WNAME##_expert_##SFX(                                     \
    const device T *x [[buffer(0)]],                                                      \
    const device uint *w [[buffer(1)]],                                                   \
    const device T *s [[buffer(2)]],                                                      \
    const device T *b [[buffer(3)]],                                                      \
    const device uint *sorted_pairs [[buffer(4)]],                                        \
    const device uint4 *tile_desc [[buffer(5)]],                                          \
    const device uint *num_tiles [[buffer(6)]],                                           \
    const device uchar *lhs_idx [[buffer(7)]],                                            \
    device T *out [[buffer(8)]],                                                          \
    constant GatherQmmExpertParams &p [[buffer(9)]],                                      \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]]                                           \
) {                                                                                       \
    threadgroup T smem_a[32 * (64 + 8)];                                                  \
    threadgroup T smem_b[64 * (64 + 8)];                                                  \
    threadgroup uint smem_xrow[32];                                                       \
    threadgroup uchar smem_xok[32];                                                       \
    dfm_gather_qmm_w36_expert_impl<T, BITS>(                                              \
        x, w, s, b, sorted_pairs, tile_desc, num_tiles, lhs_idx, out, p,                  \
        smem_a, smem_b, smem_xrow, smem_xok, tgid, tid, sid                               \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W36_EXPERT(w3, 3, bf16, bfloat)
DEFINE_GATHER_QMM_W36_EXPERT(w3, 3, f16,  half)
DEFINE_GATHER_QMM_W36_EXPERT(w6, 6, bf16, bfloat)
DEFINE_GATHER_QMM_W36_EXPERT(w6, 6, f16,  half)
