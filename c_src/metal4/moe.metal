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
static inline float4 dfm_moe_w4_quad_aff(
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
static inline float4 dfm_moe_w4_quad_sym(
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
static inline float4 dfm_moe_w4_quad_scalar(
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

template <typename T>
static inline void dfm_moe_w4_pair_quad_aff(
    uint4 wdg,
    float scg,
    float big,
    uint4 wdu,
    float scu,
    float biu,
    const device vec<T, 4> *x4,
    uint xb,
    thread float4 &ag,
    thread float4 &au
) {
    #define DFM_MOE_PAIR_AFF(WG, WU, OFF) do {                                          \
        float4 x0_ = float4(x4[xb + (OFF)]);                                            \
        float4 x1_ = float4(x4[xb + (OFF) + 1u]);                                       \
        ushort lg_ = ushort(WG);                                                        \
        ushort hg_ = ushort((WG) >> 16);                                                \
        float4 qg0_ = float4(lg_ & 0xFu, (lg_ >> 4) & 0xFu, (lg_ >> 8) & 0xFu, lg_ >> 12); \
        float4 qg1_ = float4(hg_ & 0xFu, (hg_ >> 4) & 0xFu, (hg_ >> 8) & 0xFu, hg_ >> 12); \
        ag = fma(x0_, fma(qg0_, scg, big), ag);                                         \
        ag = fma(x1_, fma(qg1_, scg, big), ag);                                         \
        ushort lu_ = ushort(WU);                                                        \
        ushort hu_ = ushort((WU) >> 16);                                                \
        float4 qu0_ = float4(lu_ & 0xFu, (lu_ >> 4) & 0xFu, (lu_ >> 8) & 0xFu, lu_ >> 12); \
        float4 qu1_ = float4(hu_ & 0xFu, (hu_ >> 4) & 0xFu, (hu_ >> 8) & 0xFu, hu_ >> 12); \
        au = fma(x0_, fma(qu0_, scu, biu), au);                                         \
        au = fma(x1_, fma(qu1_, scu, biu), au);                                         \
    } while (0)
    DFM_MOE_PAIR_AFF(wdg.x, wdu.x, 0u);
    DFM_MOE_PAIR_AFF(wdg.y, wdu.y, 2u);
    DFM_MOE_PAIR_AFF(wdg.z, wdu.z, 4u);
    DFM_MOE_PAIR_AFF(wdg.w, wdu.w, 6u);
    #undef DFM_MOE_PAIR_AFF
}

template <typename T>
static inline void dfm_moe_w4_pair_quad_sym(
    uint4 wdg,
    float scg,
    uint4 wdu,
    float scu,
    const device vec<T, 4> *x4,
    uint xb,
    thread float4 &ag,
    thread float4 &au
) {
    #define DFM_MOE_PAIR_SYM(WG, WU, OFF) do {                                          \
        float4 x0_ = float4(x4[xb + (OFF)]);                                            \
        float4 x1_ = float4(x4[xb + (OFF) + 1u]);                                       \
        ushort lg_ = ushort(WG);                                                        \
        ushort hg_ = ushort((WG) >> 16);                                                \
        float4 qg0_ = float4(int(lg_ & 0xFu) - 8, int((lg_ >> 4) & 0xFu) - 8, int((lg_ >> 8) & 0xFu) - 8, int(lg_ >> 12) - 8); \
        float4 qg1_ = float4(int(hg_ & 0xFu) - 8, int((hg_ >> 4) & 0xFu) - 8, int((hg_ >> 8) & 0xFu) - 8, int(hg_ >> 12) - 8); \
        ag = fma(x0_, qg0_ * scg, ag);                                                  \
        ag = fma(x1_, qg1_ * scg, ag);                                                  \
        ushort lu_ = ushort(WU);                                                        \
        ushort hu_ = ushort((WU) >> 16);                                                \
        float4 qu0_ = float4(int(lu_ & 0xFu) - 8, int((lu_ >> 4) & 0xFu) - 8, int((lu_ >> 8) & 0xFu) - 8, int(lu_ >> 12) - 8); \
        float4 qu1_ = float4(int(hu_ & 0xFu) - 8, int((hu_ >> 4) & 0xFu) - 8, int((hu_ >> 8) & 0xFu) - 8, int(hu_ >> 12) - 8); \
        au = fma(x0_, qu0_ * scu, au);                                                  \
        au = fma(x1_, qu1_ * scu, au);                                                  \
    } while (0)
    DFM_MOE_PAIR_SYM(wdg.x, wdu.x, 0u);
    DFM_MOE_PAIR_SYM(wdg.y, wdu.y, 2u);
    DFM_MOE_PAIR_SYM(wdg.z, wdu.z, 4u);
    DFM_MOE_PAIR_SYM(wdg.w, wdu.w, 6u);
    #undef DFM_MOE_PAIR_SYM
}

template <typename T, uint LANES_PER_ROW>
static inline float dfm_moe_dot_w4g64_row(
    const device T *x_row,
    const device uint4 *w4,
    const device T *s_r,
    const device T *b_r,
    uint K,
    bool has_bias,
    uint lane_in_row
) {
    uint num_groups = K >> 6;
    uint k_quads = K >> 5;
    float4 acc4 = float4(0.0f);

    if ((ulong(x_row) & 7ul) == 0ul) {
        using Vec4 = vec<T, 4>;
        const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_row);
        if constexpr (LANES_PER_ROW == 8u || LANES_PER_ROW == 32u) {
            if (has_bias) {
                for (uint g = lane_in_row; g < num_groups; g += LANES_PER_ROW) {
                    float sc = float(s_r[g]);
                    float bi = float(b_r[g]);
                    uint q0 = g << 1;
                    uint4 wd0 = w4[q0];
                    uint4 wd1 = w4[q0 + 1u];
                    uint xb = g << 4;
                    acc4 = dfm_moe_w4_quad_aff(wd0, sc, bi, x4, xb, acc4);
                    acc4 = dfm_moe_w4_quad_aff(wd1, sc, bi, x4, xb + 8u, acc4);
                }
            } else {
                for (uint g = lane_in_row; g < num_groups; g += LANES_PER_ROW) {
                    float sc = float(s_r[g]);
                    uint q0 = g << 1;
                    uint4 wd0 = w4[q0];
                    uint4 wd1 = w4[q0 + 1u];
                    uint xb = g << 4;
                    acc4 = dfm_moe_w4_quad_sym(wd0, sc, x4, xb, acc4);
                    acc4 = dfm_moe_w4_quad_sym(wd1, sc, x4, xb + 8u, acc4);
                }
            }
        } else {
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
static void dfm_gather_qmm_w4g64_dec_impl(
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

    float4 ag = float4(0.0f);
    float4 au = float4(0.0f);

    if ((ulong(x_row) & 7ul) == 0ul) {
        using Vec4 = vec<T, 4>;
        const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x_row);
        if constexpr (LANES_PER_ROW == 8u || LANES_PER_ROW == 32u) {
            if (has_bias) {
                for (uint g = lane_in_row; g < num_groups; g += LANES_PER_ROW) {
                    float scg = float(sg[g]);
                    float big = float(bg[g]);
                    float scu = float(su[g]);
                    float biu = float(bu[g]);
                    uint q0 = g << 1;
                    uint4 wdg0 = wg[q0];
                    uint4 wdg1 = wg[q0 + 1u];
                    uint4 wdu0 = wu[q0];
                    uint4 wdu1 = wu[q0 + 1u];
                    uint xb = g << 4;
                    dfm_moe_w4_pair_quad_aff(wdg0, scg, big, wdu0, scu, biu, x4, xb, ag, au);
                    dfm_moe_w4_pair_quad_aff(wdg1, scg, big, wdu1, scu, biu, x4, xb + 8u, ag, au);
                }
            } else {
                for (uint g = lane_in_row; g < num_groups; g += LANES_PER_ROW) {
                    float scg = float(sg[g]);
                    float scu = float(su[g]);
                    uint q0 = g << 1;
                    uint4 wdg0 = wg[q0];
                    uint4 wdg1 = wg[q0 + 1u];
                    uint4 wdu0 = wu[q0];
                    uint4 wdu1 = wu[q0 + 1u];
                    uint xb = g << 4;
                    dfm_moe_w4_pair_quad_sym(wdg0, scg, wdu0, scu, x4, xb, ag, au);
                    dfm_moe_w4_pair_quad_sym(wdg1, scg, wdu1, scu, x4, xb + 8u, ag, au);
                }
            }
        } else {
            if (has_bias) {
                for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
                    uint g = q >> 1;
                    float scg = float(sg[g]);
                    float big = float(bg[g]);
                    float scu = float(su[g]);
                    float biu = float(bu[g]);
                    uint4 wdg = wg[q];
                    uint4 wdu = wu[q];
                    dfm_moe_w4_pair_quad_aff(wdg, scg, big, wdu, scu, biu, x4, q << 3, ag, au);
                }
            } else {
                for (uint q = lane_in_row; q < k_quads; q += LANES_PER_ROW) {
                    uint g = q >> 1;
                    float scg = float(sg[g]);
                    float scu = float(su[g]);
                    uint4 wdg = wg[q];
                    uint4 wdu = wu[q];
                    dfm_moe_w4_pair_quad_sym(wdg, scg, wdu, scu, x4, q << 3, ag, au);
                }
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
            ag = dfm_moe_w4_quad_scalar(wg[q], scg, big, has_bias, x_row, k_off, ag);
            au = dfm_moe_w4_quad_scalar(wu[q], scu, biu, has_bias, x_row, k_off, au);
        }
    }

    float gsum = (ag.x + ag.y) + (ag.z + ag.w);
    float usum = (au.x + au.y) + (au.z + au.w);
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
static void dfm_gather_qmm_w4g64_glu_impl(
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
        if constexpr (INPLACE) {
            total += float(out[o_idx]);
        } else if (p.epilogue == 1u) {
            total += dfm_moe_read_f32(res, o_idx, p.res_dtype);
        }
        out[o_idx] = T(total);
    }
}

template <typename T, bool INPLACE>
static void dfm_gather_qmm_w4g64_combine_impl(
    const device T *mid,
    const device uint *down_w,
    const device T *down_s,
    const device T *down_b,
    const device uchar *rhs_idx,
    const device uchar *w_route,
    const device uchar *res,
    device T *out,
    constant GatherQmmCombineParams &p,
    uint2 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint num_sgs = tg_size >> 5;
    if (p.lanes_per_row == 8u) {
        dfm_gather_qmm_combine_lanes<T, INPLACE, 8u>(mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, p, tgid, sid, lid, num_sgs);
    } else if (p.lanes_per_row == 16u) {
        dfm_gather_qmm_combine_lanes<T, INPLACE, 16u>(mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, p, tgid, sid, lid, num_sgs);
    } else {
        dfm_gather_qmm_combine_lanes<T, INPLACE, 32u>(mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, p, tgid, sid, lid, num_sgs);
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
    constant GatherQmmCombineParams &p [[buffer(8)]],                                     \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w4g64_combine_impl<T, false>(                                          \
        mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, p, tgid, sid, lid, tg_size.x \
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
    constant GatherQmmCombineParams &p [[buffer(8)]],                                     \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]],                                               \
    uint2 tg_size [[threads_per_threadgroup]]                                             \
) {                                                                                       \
    dfm_gather_qmm_w4g64_combine_impl<T, true>(                                           \
        mid, down_w, down_s, down_b, rhs_idx, w_route, res, out, p, tgid, sid, lid, tg_size.x \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W4G64_COMBINE(bf16, bfloat)
DEFINE_GATHER_QMM_W4G64_COMBINE(f16,  half)
