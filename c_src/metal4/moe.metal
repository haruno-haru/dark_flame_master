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
static void dfm_gather_qmm_w4g64_combine_impl(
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
                    tile_desc[t0 + ti] = uint4(exp_val, s, c, 0u);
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
 * 5. Software-Pipelined Expert-Stationary W4 g64 NAX Prefill Kernel (BM=32)
 * ========================================================================= */

__attribute__((always_inline)) static short2 dfm_moe_nax_16x32_coord(uint lid) {
    short qid = short(lid >> 2);
    short fm = short((qid & 4) | ((lid >> 1) & 3));
    short fn = short(((qid & 2) | (lid & 1)) * 4);
    return short2(fn, fm);
}

template <typename T>
__attribute__((always_inline)) static void dfm_moe_nax_mma_16x32x16(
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
static inline vec<T, 4> dfm_moe_load_vec4(const device T *ptr, bool aligned8) {
    using Vec4 = vec<T, 4>;
    if (aligned8) {
        return *reinterpret_cast<const device Vec4 *>(ptr);
    }
    return Vec4(ptr[0], ptr[1], ptr[2], ptr[3]);
}

template <typename T>
__attribute__((noinline)) static void dfm_moe_w4_k64_f32_fallback(
    const device T *x,
    const device uint *w_packed,
    const device T *scales,
    const device T *biases,
    uint e,
    uint n0,
    int sn_col,
    uint xr0,
    uint xr1,
    bool ok0,
    bool ok1,
    uint k,
    uint N,
    uint K,
    uint k_words,
    uint num_groups,
    bool has_bias,
    short2 sc,
    thread vec<float, 8> D[2]
) {
    const device T *x0_row = ok0 ? (x + ulong(xr0) * ulong(K) + ulong(k)) : x;
    const device T *x1_row = ok1 ? (x + ulong(xr1) * ulong(K) + ulong(k)) : x;
    ulong g = ulong(k >> 6);
    ulong kw_off = ulong(k >> 3);
    float sub_bias = has_bias ? 128.0f : 136.0f;
    for (short n = 0; n < 2; n++) {
        uint oc_base = n0 + uint(sn_col) + uint(n) * 16u + uint(sc.x);
        for (uint c = 0u; c < 4u; c++) {
            uint col = oc_base + c;
            if (col < N) {
                ulong e_col = ulong(e) * ulong(N) + ulong(col);
                float sc_c = float(scales[e_col * ulong(num_groups) + g]);
                float bi_c = has_bias ? float(biases[e_col * ulong(num_groups) + g]) : 0.0f;
                const device uint *wp_c = w_packed + e_col * ulong(k_words) + kw_off;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                for (uint wi = 0u; wi < 8u; wi++) {
                    uint raw_w = wp_c[wi];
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
                if (ok0) D[n][c] += acc0;
                if (ok1) D[n][4u + c] += acc1;
            }
        }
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
    threadgroup uint *sm_pair,
    threadgroup uint *sm_xrow,
    threadgroup T *Ws,
    threadgroup uint *Ws_ovf,
    uint2 tgid,
    uint tid,
    uint sid,
    uint lid
) {
    constexpr int BN = 64, BK = 64, BK_pad = 72, tile_size = BN * BK_pad;
    using Vec4 = vec<T, 4>;
    using Vec8 = vec<T, 8>;

    uint n0 = tgid.x * 64u;
    uint tile_id = tgid.y;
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

    /* Sentinel OOB bucket: zero output rows for all OOB pairs in this tile. */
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

    uint e = raw_e;

    if (tid < count) {
        uint pair = sorted_pairs[start + tid];
        bool p_ok = (pair < p.pairs);
        sm_pair[tid] = p_ok ? pair : 0xFFFFFFFFu;
        if (p_ok) {
            long raw_x = 0L;
            if (p.x_mode == 0u) {
                raw_x = long(pair / p.t_dim);
            } else if (p.x_mode == 1u) {
                raw_x = long(pair);
            } else {
                raw_x = dfm_moe_read_idx(lhs_idx, ulong(pair), p.lhs_idx_is_s32);
            }
            bool x_ok = (raw_x >= 0L) && (ulong(raw_x) < ulong(p.m_lhs));
            sm_xrow[tid] = x_ok ? uint(raw_x) : 0xFFFFFFFFu;
        } else {
            sm_xrow[tid] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint K = p.K;
    uint k_words = K >> 3;
    uint num_groups = K >> 6;
    bool has_bias = (p.has_bias != 0u);
    float sub_bias = has_bias ? 128.0f : 136.0f;

    /* 128 threads cooperatively prefetch & dequantize 64 x 64 B-tile into double-buffered Ws. */
    short bi = short(tid >> 1);
    short bj = short((tid & 1u) * 16u);
    uint gn = n0 + uint(bi);
    bool gn_ok = (gn < p.N);
    ulong e_row = ulong(e) * ulong(p.N) + ulong(gn_ok ? gn : 0u);
    const device uint *w_src = w_packed + e_row * ulong(k_words) + ulong(uint(bj) >> 2);
    const device T *s_src = scales + e_row * ulong(num_groups);
    const device T *b_src = has_bias ? (biases + e_row * ulong(num_groups)) : s_src;

    auto do_store = [&](const thread uint raw[4], T sc_t, T bi_t, threadgroup T *dst_base, uint buf_idx) {
        threadgroup Vec8 *d8 = reinterpret_cast<threadgroup Vec8 *>(dst_base + int(bi) * BK_pad + int(bj) * 2);
        constexpr float k_max_fin = is_same_v<T, half> ? 65504.0f : 3.38953139e38f;
        float sc = float(sc_t);
        float bi_f = has_bias ? float(bi_t) : 0.0f;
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
            float4 q0 = dfm_unpack_w4_lo4(raw[i], sub_bias);
            float4 q1 = dfm_unpack_w4_hi4(raw[i], sub_bias);
            Vec4 a0 = Vec4(has_bias ? fma(q0, sc, bi_f) : (q0 * sc));
            Vec4 a1 = Vec4(has_bias ? fma(q1, sc, bi_f) : (q1 * sc));
            d8[i] = Vec8(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
        }
    };

    /* 2x2 simdgroups: sg_m (0..1) owns 16 rows (BM=32), sg_n (0..1) owns 32 cols (BN=64). */
    int sg_m = int(sid >> 1);
    int sg_n = int(sid & 1u);
    int sm = 16 * sg_m;
    int sn_col = 32 * sg_n;
    int rows = int(count) - sm;
    short2 sc = dfm_moe_nax_16x32_coord(lid);
    int r0 = sm + int(sc.y);
    int r1 = r0 + 8;
    uint xr0 = (r0 < int(count)) ? sm_xrow[r0] : 0xFFFFFFFFu;
    uint xr1 = (r1 < int(count)) ? sm_xrow[r1] : 0xFFFFFFFFu;
    bool ok0 = (xr0 != 0xFFFFFFFFu);
    bool ok1 = (xr1 != 0xFFFFFFFFu);
    bool x_aligned8 = ((ulong(x) & 7ul) == 0ul);
    const device T *x0 = ok0 ? (x + ulong(xr0) * ulong(K) + uint(sc.x)) : x;
    const device T *x1 = ok1 ? (x + ulong(xr1) * ulong(K) + uint(sc.x)) : x;

    vec<float, 8> D[2];
    D[0] = vec<float, 8>(0.0f);
    D[1] = vec<float, 8>(0.0f);

    Vec4 a_cur[4][2];
    Vec4 a_next[4][2];

    /* Prologue: load K=0 weight tile into Ws[0] and K=0 gathered x vectors into registers. */
    uint raw[4] = { 0u, 0u, 0u, 0u };
    T sc_t = T(0.0f), bi_t = T(0.0f);
    if (gn_ok) {
        uint4 wq = *reinterpret_cast<const device uint4 *>(w_src);
        raw[0] = wq.x; raw[1] = wq.y; raw[2] = wq.z; raw[3] = wq.w;
        sc_t = s_src[0];
        bi_t = has_bias ? b_src[0] : T(0.0f);
    }
    do_store(raw, sc_t, bi_t, Ws, 0u);

    if (rows > 0) {
        #pragma clang loop unroll(full)
        for (short s = 0; s < 4; s++) {
            a_cur[s][0] = ok0 ? dfm_moe_load_vec4<T>(x0 + s * 16, x_aligned8) : Vec4(T(0.0f));
            a_cur[s][1] = ok1 ? dfm_moe_load_vec4<T>(x1 + s * 16, x_aligned8) : Vec4(T(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Software-pipelined main K loop: 1 barrier per 64-elem K-tile, zero smem_a.
     * Validator caps K <= INT32_MAX so k + BK cannot overflow uint32_t. */
    for (uint k = 0u, it = 0u; k < K; k += uint(BK), it++) {
        bool more = (k + uint(BK) < K);
        if (more && gn_ok) {
            uint4 wq = *reinterpret_cast<const device uint4 *>(w_src + (ulong(k + uint(BK)) >> 3));
            raw[0] = wq.x; raw[1] = wq.y; raw[2] = wq.z; raw[3] = wq.w;
            ulong g = ulong(k + uint(BK)) >> 6;
            sc_t = s_src[g];
            bi_t = has_bias ? b_src[g] : T(0.0f);
        }
        if (rows > 0) {
            if (more) {
                ulong kn = ulong(k + uint(BK));
                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    a_next[s][0] = ok0 ? dfm_moe_load_vec4<T>(x0 + kn + ulong(s * 16), x_aligned8) : Vec4(T(0.0f));
                    a_next[s][1] = ok1 ? dfm_moe_load_vec4<T>(x1 + kn + ulong(s * 16), x_aligned8) : Vec4(T(0.0f));
                }
            }
            uint cur_buf = it & 1u;
            bool tile_ovf = ((Ws_ovf[cur_buf * 4u + 0u] | Ws_ovf[cur_buf * 4u + 1u] |
                              Ws_ovf[cur_buf * 4u + 2u] | Ws_ovf[cur_buf * 4u + 3u]) != 0u);
            if (__builtin_expect(tile_ovf, 0)) {
                dfm_moe_w4_k64_f32_fallback<T>(
                    x, w_packed, scales, biases, e, n0, sn_col, xr0, xr1, ok0, ok1,
                    k, p.N, K, k_words, num_groups, has_bias, sc, D
                );
            } else {
                const threadgroup T *ws = Ws + cur_buf * tile_size + (sn_col + int(sc.y)) * BK_pad + int(sc.x);
                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    const threadgroup T *p0 = ws + s * 16;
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
                    dfm_moe_nax_mma_16x32x16<T>(D[0], D[1], a, b0, b1);
                }
            }
            if (more) {
                #pragma clang loop unroll(full)
                for (short s = 0; s < 4; s++) {
                    a_cur[s][0] = a_next[s][0];
                    a_cur[s][1] = a_next[s][1];
                }
            }
        }
        if (more) {
            uint next_buf = ((it + 1u) & 1u);
            do_store(raw, sc_t, bi_t, Ws + next_buf * tile_size, next_buf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rows <= 0) return;
    uint pair0 = (r0 < int(count)) ? sm_pair[r0] : 0xFFFFFFFFu;
    uint pair1 = (r1 < int(count)) ? sm_pair[r1] : 0xFFFFFFFFu;
    #pragma clang loop unroll(full)
    for (short n = 0; n < 2; n++) {
        uint oc = n0 + uint(sn_col) + uint(n) * 16u + uint(sc.x);
        if (pair0 < p.pairs && oc < p.N) {
            ulong o0 = ulong(pair0) * ulong(p.N) + ulong(oc);
            float4 v0 = ok0 ? float4(D[n][0], D[n][1], D[n][2], D[n][3]) : float4(0.0f);
            if (oc + 4u <= p.N && ((ulong(out + o0) & 7ul) == 0ul)) {
                *reinterpret_cast<device Vec4 *>(out + o0) = Vec4(v0);
            } else {
                for (uint c = 0u; c < 4u && oc + c < p.N; c++) out[o0 + c] = T(v0[c]);
            }
        }
        if (pair1 < p.pairs && oc < p.N) {
            ulong o1 = ulong(pair1) * ulong(p.N) + ulong(oc);
            float4 v1 = ok1 ? float4(D[n][4], D[n][5], D[n][6], D[n][7]) : float4(0.0f);
            if (oc + 4u <= p.N && ((ulong(out + o1) & 7ul) == 0ul)) {
                *reinterpret_cast<device Vec4 *>(out + o1) = Vec4(v1);
            } else {
                for (uint c = 0u; c < 4u && oc + c < p.N; c++) out[o1 + c] = T(v1[c]);
            }
        }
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
    threadgroup uint sm_pair[32];                                                         \
    threadgroup uint sm_xrow[32];                                                         \
    threadgroup T Ws[2 * 64 * 72];                                                        \
    threadgroup uint Ws_ovf[8];                                                           \
    dfm_gather_qmm_w4g64_expert_impl<T>(                                                  \
        x, w, s, b, sorted_pairs, tile_desc, num_tiles, lhs_idx, out, p,                  \
        sm_pair, sm_xrow, Ws, Ws_ovf, tgid, tid, sid, lid                                 \
    );                                                                                    \
}

DEFINE_GATHER_QMM_W4G64_EXPERT(bf16, bfloat)
DEFINE_GATHER_QMM_W4G64_EXPERT(f16,  half)
