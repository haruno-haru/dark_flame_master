#include "dfm_m4_common.h"

/* =========================================================================
 * Group E: GQA FlashDecode Split & Combine (bf16/f16/f32, arbitrary D<=256)
 * ========================================================================= */

/* Subnormal-safe convex blend a * wa + b * wb (prevents FTZ on near-FLT_MIN values like 2^-126). */
static inline float dfm_convex_blend_f32(float a, float wa, float b, float wb) {
    float mv = max(abs(a), abs(b));
    if (mv > 0.0f && mv < 1.0e-20f) {
        return fma(a * 0x1p+64f, wa, (b * 0x1p+64f) * wb) * 0x1p-64f;
    }
    return fma(a, wa, b * wb);
}

__attribute__((always_inline)) static inline float4 dfm_convex_blend_f32x4(float4 a, float wa, float4 b, float wb) {
    float4 m = max(abs(a), abs(b));
    float mv = max(max(m.x, m.y), max(m.z, m.w));
    if (mv > 0.0f && mv < 1.0e-20f) {
        return fma(a * 0x1p+64f, wa, (b * 0x1p+64f) * wb) * 0x1p-64f;
    }
    return fma(a, wa, b * wb);
}

template <typename T>
static void dfm_flash_decode_split_impl(
    const device T *Q,
    const device T *K,
    const device T *V,
    const device uchar *mask,
    device float *part_o,
    device float *part_ml,
    device T *out_direct,
    constant FlashDecodeParams &p,
    threadgroup int *sm_maxw,
    threadgroup float *sm_m,
    threadgroup float *sm_l,
    threadgroup float *sm_o,
    uint3 tgid,
    uint tid,
    uint sid,
    uint lid
) {
    /* Grid: x = B * H_kv * S_q (each TG handles 1 (b, sq, h_kv) across all G query heads), y = split_id */
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint S_kv = p.S_kv;
    uint D = p.D;
    uint num_splits = p.num_splits;
    if (ulong(tgid.x) >= ulong(p.B) * ulong(H_kv) * ulong(S_q) || tgid.y >= num_splits) return;
    uint G = H_q / H_kv;
    float scale = as_type<float>(p.scale_bits);
    bool bshd = (p.flags & 1u) != 0u;
    bool has_mask = (p.flags & 2u) != 0u;
    bool mask_batched = (p.flags & 4u) != 0u;
    bool causal = (p.flags & 8u) != 0u;

    uint blk_id = tgid.x;
    uint split_id = tgid.y;
    uint sq = blk_id % S_q;
    uint bh_kv = blk_id / S_q;
    uint b = bh_kv / H_kv;
    uint hkv = bh_kv % H_kv;

    uint max_k = S_kv;
    if (causal) {
        long diag_shift = long(S_kv) - long(S_q);
        long lim = long(sq) + diag_shift + 1L;
        max_k = (lim <= 0L) ? 0u : ((ulong(lim) > ulong(S_kv)) ? S_kv : uint(lim));
    }

    ulong m_base = mask_batched ? (ulong(b) * S_kv) : 0ul;

    if (has_mask && max_k >= 64u) {
        ulong n_words = ulong(max_k) >> 3;
        int max_w = -1;
        const device ulong *mask64 = reinterpret_cast<const device ulong *>(mask + m_base);
        if ((m_base & 7ul) == 0ul && ((ulong(mask) & 7ul) == 0ul)) {
            for (ulong w = ulong(tid); w < n_words; w += 128ul) {
                if (mask64[w] != 0ul) max_w = int(w);
            }
            if (tid == 0u) {
                for (ulong kt = n_words << 3; kt < ulong(max_k); kt++) {
                    if (mask[m_base + kt] != 0) max_w = int(n_words);
                }
            }
        } else {
            for (ulong kt = ulong(tid); kt < ulong(max_k); kt += 128ul) {
                if (mask[m_base + kt] != 0) max_w = int(kt >> 3);
            }
        }
        max_w = simd_max(max_w);
        if (lid == 0u) sm_maxw[sid] = max_w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int blk_max_w = -1;
        for (uint w = 0u; w < 4u; w++) blk_max_w = max(blk_max_w, sm_maxw[w]);
        if (blk_max_w < 0) {
            max_k = 0u;
        } else {
            ulong eff_k = ulong(blk_max_w + 1) << 3;
            if (eff_k < ulong(max_k)) max_k = uint(eff_k);
        }
    }

    uint k_start = (num_splits == 1u) ? 0u : uint((ulong(split_id) * max_k) / num_splits);
    uint k_end = (num_splits == 1u) ? max_k : uint((ulong(split_id + 1u) * max_k) / num_splits);

    if (k_start >= k_end) {
        if (num_splits == 1u) {
            for (ulong g = sid; g < ulong(G); g += 4ul) {
                ulong hq = ulong(hkv) * ulong(G) + g;
                ulong o_base = bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * D)
                                    : (((ulong(b) * H_q + hq) * S_q + sq) * D);
                for (uint d = lid; d < D; d += 32u) {
                    out_direct[o_base + d] = T(NAN);
                }
            }
        } else {
            for (ulong g = sid; g < ulong(G); g += 4ul) {
                ulong hq = ulong(hkv) * ulong(G) + g;
                ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
                ulong slot = row_id * num_splits + split_id;
                if (lid == 0u) {
                    part_ml[slot * 2ul] = -INFINITY;
                    part_ml[slot * 2ul + 1ul] = 0.0f;
                }
                for (uint d = lid; d < D; d += 32u) {
                    part_o[slot * D + d] = 0.0f;
                }
            }
        }
        return;
    }

    ulong kv_stride = bshd ? (ulong(H_kv) * D) : ulong(D);
    ulong kv_base = bshd ? ((ulong(b) * S_kv * H_kv + hkv) * D)
                         : ((ulong(b) * H_kv + hkv) * S_kv * D);

    /* Fast simultaneous GQA pass for bf16/f16, G <= 4, D == 128: reads K & V ONCE for all G heads! */
    if constexpr (!is_same_v<T, float>) {
        if (G <= 4u && D == 128u &&
            ((ulong(Q) & 7ul) == 0ul) && ((ulong(K) & 7ul) == 0ul) &&
            ((ulong(V) & 7ul) == 0ul) &&
            ((num_splits == 1u) ? ((ulong(out_direct) & 7ul) == 0ul)
                                : ((ulong(part_o) & 15ul) == 0ul))) {
            using Vec4 = vec<T, 4>;
            float4 q_r[4];
            float m_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            float l_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float4 acc_r[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            /* Exact power-of-2 pre-scale (via ldexp) keeps |acc_r| < FLT_MAX for bf16 V up to BF16_MAX. */
            uint k_iters = (k_end > k_start) ? (((k_end - k_start - 1u) >> 2) + 1u) : 1u;
            float v_scale = ldexp(1.0f, -int(32u - clz(k_iters)));

            for (uint g = 0u; g < G; g++) {
                uint hq = hkv * G + g;
                ulong q_off = bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * 128ul)
                                   : (((ulong(b) * H_q + hq) * S_q + sq) * 128ul);
                q_r[g] = float4(*reinterpret_cast<const device Vec4 *>(Q + q_off + lid * 4u));
            }

            /* 32-bit non-wrapping trip count (n_it <= 2^30 even when S_kv == UINT32_MAX). */
            uint n_it = (ulong(k_end) > ulong(k_start) + ulong(sid))
                ? uint(((ulong(k_end) - 1ul - (ulong(k_start) + ulong(sid))) >> 2) + 1ul)
                : 0u;
            for (uint it = 0u; it < n_it; it++) {
                uint k_idx = k_start + sid + (it << 2);
                if (has_mask && mask[m_base + ulong(k_idx)] == 0) continue;
                ulong kv_off = kv_base + ulong(k_idx) * kv_stride + lid * 4u;
                float4 kv = float4(*reinterpret_cast<const device Vec4 *>(K + kv_off));
                float4 vv = float4(*reinterpret_cast<const device Vec4 *>(V + kv_off));
                if constexpr (is_same_v<T, bfloat>) {
                    vv *= v_scale;
                }

                for (uint g = 0u; g < G; g++) {
                    float d4 = dot(q_r[g], kv);
                    float score = simd_sum(d4) * scale;
                    if (isnan(score)) {
                        m_v[g] = NAN;
                        l_v[g] = NAN;
                        acc_r[g] = float4(NAN);
                    } else if (score != -INFINITY && !isnan(l_v[g])) {
                        float m_new = (l_v[g] == 0.0f) ? score : max(m_v[g], score);
                        float alpha = (l_v[g] > 0.0f) ? exp2((m_v[g] - m_new) * DFM_LOG2E) : 0.0f;
                        float p_w = exp2((score - m_new) * DFM_LOG2E);
                        acc_r[g] = fma(acc_r[g], alpha, vv * p_w);
                        m_v[g] = m_new;
                        l_v[g] = l_v[g] * alpha + p_w;
                    }
                }
            }

            for (uint g = 0u; g < G; g++) {
                if constexpr (is_same_v<T, bfloat>) {
                    float lv = l_v[g];
                    if (lv > 0.0f && isfinite(lv)) {
                        acc_r[g] *= (1.0f / (lv * v_scale));
                    }
                }
                if (lid == 0u) {
                    sm_m[sid * 4u + g] = m_v[g];
                    sm_l[sid * 4u + g] = l_v[g];
                }
                *reinterpret_cast<threadgroup float4 *>(sm_o + (sid * 4u + g) * 128u + lid * 4u) = acc_r[g];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* All 4 simdgroups reduce in parallel (1 single barrier): sid handles head g = sid. */
            if (sid < G) {
                uint g = sid;
                uint hq = hkv * G + g;
                bool has_gm = false;
                float gm = -INFINITY;
                bool any_nan = false;
                for (uint w = 0u; w < 4u; w++) {
                    float lw = sm_l[w * 4u + g];
                    float mw = sm_m[w * 4u + g];
                    if (isnan(lw) || isnan(mw)) {
                        any_nan = true;
                    } else if (lw > 0.0f) {
                        gm = has_gm ? max(gm, mw) : mw;
                        has_gm = true;
                    }
                }
                float gl = any_nan ? NAN : 0.0f;
                float4 out4 = any_nan ? float4(NAN) : float4(0.0f);
                if (any_nan) {
                    gm = NAN;
                } else if (has_gm) {
                    if constexpr (is_same_v<T, bfloat>) {
                        float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (uint w = 0u; w < 4u; w++) {
                            float lw = sm_l[w * 4u + g];
                            if (lw > 0.0f) {
                                float wsc = lw * exp2((sm_m[w * 4u + g] - gm) * DFM_LOG2E);
                                ws[w] = wsc;
                                gl += wsc;
                            }
                        }
                        if (gl > 0.0f && isfinite(gl)) {
                            float inv_gl = 1.0f / gl;
                            for (uint w = 0u; w < 4u; w++) {
                                if (ws[w] > 0.0f) {
                                    float4 ow = *reinterpret_cast<threadgroup float4 *>(
                                        sm_o + (w * 4u + g) * 128u + lid * 4u
                                    );
                                    out4 = fma(ow, ws[w] * inv_gl, out4);
                                }
                            }
                        }
                    } else {
                        for (uint w = 0u; w < 4u; w++) {
                            float lw = sm_l[w * 4u + g];
                            if (lw > 0.0f) {
                                float sc = exp2((sm_m[w * 4u + g] - gm) * DFM_LOG2E);
                                gl += lw * sc;
                                float4 ow = *reinterpret_cast<threadgroup float4 *>(
                                    sm_o + (w * 4u + g) * 128u + lid * 4u
                                );
                                out4 = fma(ow, sc, out4);
                            }
                        }
                    }
                }

                if (num_splits == 1u) {
                    ulong o_base = bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * 128ul)
                                        : (((ulong(b) * H_q + hq) * S_q + sq) * 128ul);
                    bool ok = has_gm && !any_nan && gl > 0.0f && isfinite(gl);
                    float4 fv = is_same_v<T, bfloat>
                        ? (ok ? out4 : float4(NAN))
                        : (ok ? (out4 * (1.0f / gl)) : float4(NAN));
                    *reinterpret_cast<device Vec4 *>(out_direct + o_base + lid * 4u) = Vec4(fv);
                } else {
                    ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
                    ulong slot = row_id * num_splits + split_id;
                    if (lid == 0u) {
                        part_ml[slot * 2ul] = gm;
                        part_ml[slot * 2ul + 1ul] = gl;
                    }
                    *reinterpret_cast<device float4 *>(part_o + slot * 128ul + lid * 4u) = out4;
                }
            }
            return;
        }
    }

    /* Up to 8 dims per lane (supports arbitrary D <= 256) */
    uint d_iters = (D + 31u) >> 5; /* 2 for D=64, 4 for D=128 */

    for (uint g = 0u; g < G; g++) {
        uint hq = hkv * G + g;
        ulong q_off = bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * D)
                           : (((ulong(b) * H_q + hq) * S_q + sq) * D);

        float q_reg[8];
        for (uint it = 0u; it < d_iters; it++) {
            uint d = lid + it * 32u;
            q_reg[it] = (d < D) ? float(Q[q_off + d]) : 0.0f;
        }

        float m_val = -INFINITY;
        float l_val = 0.0f;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (ulong k_idx = ulong(k_start) + ulong(sid); k_idx < ulong(k_end); k_idx += 4ul) {
            if (has_mask && mask[m_base + k_idx] == 0) continue;

            ulong kv_off = kv_base + k_idx * kv_stride;
            float dot = 0.0f;
            for (uint it = 0u; it < d_iters; it++) {
                uint d = lid + it * 32u;
                if (d < D) {
                    dot = fma(q_reg[it], float(K[kv_off + d]), dot);
                }
            }
            float score = simd_sum(dot) * scale;
            if (isnan(score)) {
                m_val = NAN;
                l_val = NAN;
                for (uint it = 0u; it < d_iters; it++) acc[it] = NAN;
            } else if (score != -INFINITY && !isnan(l_val)) {
                float m_new = (l_val == 0.0f) ? score : max(m_val, score);
                float d_a = (l_val > 0.0f) ? ((m_val - m_new) * DFM_LOG2E) : -INFINITY;
                float d_p = (score - m_new) * DFM_LOG2E;
                float alpha = (l_val > 0.0f) ? exp2(d_a) : 0.0f;
                float p_w = exp2(d_p);
                float l_old = l_val * alpha;
                float l_new = l_old + p_w;
                if constexpr (is_same_v<T, float>) {
                    if (l_val > 0.0f && d_a <= -120.0f) {
                        float a_log2 = d_a + log2(l_val / l_new);
                        for (uint it = 0u; it < d_iters; it++) {
                            uint d = lid + it * 32u;
                            float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                            acc[it] = vv + dfm_scale_exp2_f32(acc[it], a_log2);
                        }
                    } else if (d_p <= -120.0f) {
                        float p_log2 = d_p - log2(l_new);
                        for (uint it = 0u; it < d_iters; it++) {
                            uint d = lid + it * 32u;
                            float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                            acc[it] += dfm_scale_exp2_f32(vv, p_log2);
                        }
                    } else {
                        float w_old, w_new;
                        if (p_w <= l_old) {
                            w_new = p_w / l_new;
                            w_old = 1.0f - w_new;
                        } else {
                            w_old = l_old / l_new;
                            w_new = 1.0f - w_old;
                        }
                        for (uint it = 0u; it < d_iters; it++) {
                            uint d = lid + it * 32u;
                            float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                            acc[it] = fma(acc[it], w_old, vv * w_new);
                        }
                    }
                } else if constexpr (is_same_v<T, bfloat>) {
                    float w_old, w_new;
                    if (p_w <= l_old) {
                        w_new = p_w / l_new;
                        w_old = 1.0f - w_new;
                    } else {
                        w_old = l_old / l_new;
                        w_new = 1.0f - w_old;
                    }
                    for (uint it = 0u; it < d_iters; it++) {
                        uint d = lid + it * 32u;
                        float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                        acc[it] = fma(acc[it], w_old, vv * w_new);
                    }
                } else {
                    for (uint it = 0u; it < d_iters; it++) {
                        uint d = lid + it * 32u;
                        float vv = (d < D) ? float(V[kv_off + d]) : 0.0f;
                        acc[it] = fma(acc[it], alpha, vv * p_w);
                    }
                }
                m_val = m_new;
                l_val = l_new;
            }
        }

        if (lid == 0u) {
            sm_m[sid] = m_val;
            sm_l[sid] = l_val;
        }
        for (uint it = 0u; it < d_iters; it++) {
            uint d = lid + it * 32u;
            if (d < D) sm_o[sid * 256u + d] = acc[it];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sid == 0u) {
            bool has_gm = false;
            float gm = -INFINITY;
            bool any_nan = false;
            for (uint w = 0u; w < 4u; w++) {
                float lw = sm_l[w];
                if (isnan(lw) || isnan(sm_m[w])) {
                    any_nan = true;
                } else if (lw > 0.0f) {
                    gm = has_gm ? max(gm, sm_m[w]) : sm_m[w];
                    has_gm = true;
                }
            }

            float gl = any_nan ? NAN : 0.0f;
            float out_r[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            if (any_nan) {
                gm = NAN;
                for (uint it = 0u; it < d_iters; it++) out_r[it] = NAN;
            } else if (has_gm) {
                if constexpr (is_same_v<T, float>) {
                    float gl_sum = 0.0f;
                    for (uint w = 0u; w < 4u; w++) {
                        float lw = sm_l[w];
                        if (lw > 0.0f) {
                            gl_sum += lw * exp2((sm_m[w] - gm) * DFM_LOG2E);
                        }
                    }
                    bool has_g = false;
                    float acc_l = 0.0f;
                    bool has_underflow = false;
                    float uf_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (uint w = 0u; w < 4u; w++) {
                        float lw = sm_l[w];
                        if (lw > 0.0f) {
                            float d_w = (sm_m[w] - gm) * DFM_LOG2E;
                            float l_cur = lw * exp2(d_w);
                            if (l_cur == 0.0f) {
                                has_underflow = true;
                                float eff_log2 = (gl_sum > 0.0f && isfinite(gl_sum))
                                    ? (d_w + log2(lw / gl_sum))
                                    : d_w;
                                for (uint it = 0u; it < d_iters; it++) {
                                    uint d = lid + it * 32u;
                                    if (d < D) {
                                        float ow = sm_o[w * 256u + d];
                                        uf_acc[it] += isfinite(ow)
                                            ? dfm_scale_exp2_f32(ow, eff_log2)
                                            : (ow * 0.0f);
                                    }
                                }
                            } else if (!has_g) {
                                acc_l = l_cur;
                                has_g = true;
                                for (uint it = 0u; it < d_iters; it++) {
                                    uint d = lid + it * 32u;
                                    if (d < D) out_r[it] = sm_o[w * 256u + d];
                                }
                            } else {
                                float l_new = acc_l + l_cur;
                                float wa, wb;
                                if (l_cur <= acc_l) {
                                    wb = l_cur / l_new;
                                    wa = 1.0f - wb;
                                } else {
                                    wa = acc_l / l_new;
                                    wb = 1.0f - wa;
                                }
                                for (uint it = 0u; it < d_iters; it++) {
                                    uint d = lid + it * 32u;
                                    if (d < D) out_r[it] = dfm_convex_blend_f32(out_r[it], wa, sm_o[w * 256u + d], wb);
                                }
                                acc_l = l_new;
                            }
                        }
                    }
                    if (has_underflow) {
                        for (uint it = 0u; it < d_iters; it++) {
                            out_r[it] += uf_acc[it];
                        }
                    }
                    gl = acc_l;
                } else if constexpr (is_same_v<T, bfloat>) {
                    float acc_m = -INFINITY;
                    float acc_l = 0.0f;
                    for (uint w = 0u; w < 4u; w++) {
                        float lw = sm_l[w];
                        if (lw > 0.0f) {
                            float mw = sm_m[w];
                            if (acc_l == 0.0f) {
                                acc_m = mw;
                                acc_l = lw;
                                for (uint it = 0u; it < d_iters; it++) {
                                    uint d = lid + it * 32u;
                                    if (d < D) out_r[it] = sm_o[w * 256u + d];
                                }
                            } else {
                                float m_new = max(acc_m, mw);
                                float d_a = (acc_m - m_new) * DFM_LOG2E;
                                float d_b = (mw - m_new) * DFM_LOG2E;
                                float a_s = acc_l * exp2(d_a);
                                float b_s = lw * exp2(d_b);
                                float l_new = a_s + b_s;
                                if (l_new > 0.0f) {
                                    float wa, wb;
                                    if (b_s <= a_s) {
                                        wb = b_s / l_new;
                                        wa = 1.0f - wb;
                                    } else {
                                        wa = a_s / l_new;
                                        wb = 1.0f - wa;
                                    }
                                    for (uint it = 0u; it < d_iters; it++) {
                                        uint d = lid + it * 32u;
                                        if (d < D) out_r[it] = dfm_convex_blend_f32(out_r[it], wa, sm_o[w * 256u + d], wb);
                                    }
                                }
                                acc_m = m_new;
                                acc_l = l_new;
                            }
                        }
                    }
                    gm = acc_m;
                    gl = acc_l;
                } else {
                    for (uint w = 0u; w < 4u; w++) {
                        float lw = sm_l[w];
                        if (lw > 0.0f) {
                            float sc = exp2((sm_m[w] - gm) * DFM_LOG2E);
                            gl += lw * sc;
                            for (uint it = 0u; it < d_iters; it++) {
                                uint d = lid + it * 32u;
                                if (d < D) out_r[it] = fma(sm_o[w * 256u + d], sc, out_r[it]);
                            }
                        }
                    }
                }
            }

            if (num_splits == 1u) {
                ulong o_base = q_off;
                if constexpr (is_same_v<T, float> || is_same_v<T, bfloat>) {
                    bool ok = has_gm && !any_nan && gl > 0.0f && isfinite(gl);
                    for (uint it = 0u; it < d_iters; it++) {
                        uint d = lid + it * 32u;
                        if (d < D) out_direct[o_base + d] = T(ok ? out_r[it] : NAN);
                    }
                } else {
                    bool ok = has_gm && !any_nan && gl > 0.0f && isfinite(gl);
                    float inv_gl = ok ? (1.0f / gl) : NAN;
                    for (uint it = 0u; it < d_iters; it++) {
                        uint d = lid + it * 32u;
                        if (d < D) out_direct[o_base + d] = T(ok ? (out_r[it] * inv_gl) : NAN);
                    }
                }
            } else {
                ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
                ulong slot = row_id * num_splits + split_id;
                if (lid == 0u) {
                    part_ml[slot * 2ul] = gm;
                    part_ml[slot * 2ul + 1ul] = gl;
                }
                for (uint it = 0u; it < d_iters; it++) {
                    uint d = lid + it * 32u;
                    if (d < D) part_o[slot * D + d] = out_r[it];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename T>
static void dfm_flash_decode_combine_impl(
    const device float *part_o,
    const device float *part_ml,
    device T *out,
    constant FlashDecodeParams &p,
    uint row_id,
    uint tid
) {
    uint H_q = p.H_q;
    uint S_q = p.S_q;
    uint D = p.D;
    uint num_splits = p.num_splits;
    bool bshd = (p.flags & 1u) != 0u;

    ulong total_rows = ulong(p.B) * H_q * S_q;
    if (ulong(row_id) >= total_rows) return;

    ulong out_base;
    if (bshd) {
        uint sq = row_id % S_q;
        uint bh = row_id / S_q;
        uint b = bh / H_q;
        uint hq = bh % H_q;
        out_base = ((ulong(b) * S_q + sq) * H_q + hq) * D;
    } else {
        out_base = ulong(row_id) * D;
    }

    ulong base_slot = ulong(row_id) * num_splits;

    /* Fast 1-simdgroup Vec4 combine for bf16/f16, D == 128, num_splits <= 32 (zero redundant exp2). */
    if constexpr (!is_same_v<T, float>) {
        if (D == 128u && num_splits <= 32u &&
            ((ulong(out) & 7ul) == 0ul) && ((ulong(part_o) & 15ul) == 0ul)) {
            if (tid >= 32u) return;
            using Vec4 = vec<T, 4>;
            float sm = (tid < num_splits) ? part_ml[(base_slot + tid) * 2ul] : -INFINITY;
            float sl = (tid < num_splits) ? part_ml[(base_slot + tid) * 2ul + 1ul] : 0.0f;
            bool my_nan = (tid < num_splits) && (isnan(sl) || (sl > 0.0f && isnan(sm)));
            bool any_nan = simd_any(my_nan);
            bool my_valid = (tid < num_splits) && !isnan(sl) && (sl > 0.0f) && !isnan(sm);
            bool has_gm = simd_any(my_valid);
            if (any_nan || !has_gm) {
                *reinterpret_cast<device Vec4 *>(out + out_base + tid * 4u) = Vec4(float4(NAN));
                return;
            }
            if constexpr (is_same_v<T, bfloat>) {
                float acc_m = -INFINITY;
                float acc_l = 0.0f;
                float4 acc = float4(0.0f);
                for (uint s = 0u; s < num_splits; s++) {
                    float sm_s = simd_shuffle(sm, s);
                    float sl_s = simd_shuffle(sl, s);
                    if (!isnan(sl_s) && sl_s > 0.0f && !isnan(sm_s)) {
                        float4 ov = *reinterpret_cast<const device float4 *>(
                            part_o + (base_slot + s) * 128ul + tid * 4u
                        );
                        if (acc_l == 0.0f) {
                            acc_m = sm_s;
                            acc_l = sl_s;
                            acc = ov;
                        } else {
                            float m_new = max(acc_m, sm_s);
                            float a_s = acc_l * exp2((acc_m - m_new) * DFM_LOG2E);
                            float b_s = sl_s * exp2((sm_s - m_new) * DFM_LOG2E);
                            float l_new = a_s + b_s;
                            if (l_new > 0.0f) {
                                float wa, wb;
                                if (b_s <= a_s) {
                                    wb = b_s / l_new;
                                    wa = 1.0f - wb;
                                } else {
                                    wa = a_s / l_new;
                                    wb = 1.0f - wa;
                                }
                                acc = dfm_convex_blend_f32x4(acc, wa, ov, wb);
                            }
                            acc_m = m_new;
                            acc_l = l_new;
                        }
                    }
                }
                bool ok = (acc_l > 0.0f && isfinite(acc_l));
                *reinterpret_cast<device Vec4 *>(out + out_base + tid * 4u) = Vec4(ok ? acc : float4(NAN));
                return;
            }
            float gm = simd_max(my_valid ? sm : -INFINITY);
            float sc = my_valid ? exp2((sm - gm) * DFM_LOG2E) : 0.0f;
            float gl = simd_sum(my_valid ? (sl * sc) : 0.0f);
            if (!(gl > 0.0f && isfinite(gl))) {
                *reinterpret_cast<device Vec4 *>(out + out_base + tid * 4u) = Vec4(float4(NAN));
                return;
            }
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < num_splits; s++) {
                float w = simd_shuffle(sc, s);
                if (w > 0.0f) {
                    acc = fma(
                        *reinterpret_cast<const device float4 *>(part_o + (base_slot + s) * 128ul + tid * 4u),
                        w,
                        acc
                    );
                }
            }
            *reinterpret_cast<device Vec4 *>(out + out_base + tid * 4u) = Vec4(acc * (1.0f / gl));
            return;
        }
    }

    for (uint d = tid; d < D; d += 128u) {
        bool has_gm = false;
        bool any_nan = false;
        float gm = -INFINITY;
        for (uint s = 0u; s < num_splits; s++) {
            float sl = part_ml[(base_slot + s) * 2ul + 1ul];
            float sm = part_ml[(base_slot + s) * 2ul];
            if (isnan(sl) || (sl > 0.0f && isnan(sm))) {
                any_nan = true;
            } else if (sl > 0.0f) {
                gm = has_gm ? max(gm, sm) : sm;
                has_gm = true;
            }
        }

        if (any_nan || !has_gm) {
            out[out_base + d] = T(NAN);
            continue;
        }

        float gl = 0.0f;
        float acc = 0.0f;
        if constexpr (is_same_v<T, float>) {
            float gl_sum = 0.0f;
            for (uint s = 0u; s < num_splits; s++) {
                float sl = part_ml[(base_slot + s) * 2ul + 1ul];
                if (sl > 0.0f) {
                    gl_sum += sl * exp2((part_ml[(base_slot + s) * 2ul] - gm) * DFM_LOG2E);
                }
            }
            bool has_g = false;
            float acc_l = 0.0f;
            bool has_underflow = false;
            float uf_acc = 0.0f;
            for (uint s = 0u; s < num_splits; s++) {
                float sl = part_ml[(base_slot + s) * 2ul + 1ul];
                if (sl > 0.0f) {
                    float sm = part_ml[(base_slot + s) * 2ul];
                    float ov = part_o[(base_slot + s) * D + d];
                    float d_s = (sm - gm) * DFM_LOG2E;
                    float l_cur = sl * exp2(d_s);
                    if (l_cur == 0.0f) {
                        has_underflow = true;
                        float eff_log2 = (gl_sum > 0.0f && isfinite(gl_sum))
                            ? (d_s + log2(sl / gl_sum))
                            : d_s;
                        uf_acc += isfinite(ov) ? dfm_scale_exp2_f32(ov, eff_log2) : (ov * 0.0f);
                    } else if (!has_g) {
                        acc_l = l_cur;
                        acc = ov;
                        has_g = true;
                    } else {
                        float l_new = acc_l + l_cur;
                        float wa, wb;
                        if (l_cur <= acc_l) {
                            wb = l_cur / l_new;
                            wa = 1.0f - wb;
                        } else {
                            wa = acc_l / l_new;
                            wb = 1.0f - wa;
                        }
                        acc = dfm_convex_blend_f32(acc, wa, ov, wb);
                        acc_l = l_new;
                    }
                }
            }
            if (has_underflow) acc += uf_acc;
            out[out_base + d] = T((acc_l > 0.0f && isfinite(acc_l)) ? acc : NAN);
        } else if constexpr (is_same_v<T, bfloat>) {
            float acc_m = -INFINITY;
            float acc_l = 0.0f;
            for (uint s = 0u; s < num_splits; s++) {
                float sl = part_ml[(base_slot + s) * 2ul + 1ul];
                if (sl > 0.0f) {
                    float sm = part_ml[(base_slot + s) * 2ul];
                    float ov = part_o[(base_slot + s) * D + d];
                    if (acc_l == 0.0f) {
                        acc_m = sm;
                        acc_l = sl;
                        acc = ov;
                    } else {
                        float m_new = max(acc_m, sm);
                        float d_a = (acc_m - m_new) * DFM_LOG2E;
                        float d_b = (sm - m_new) * DFM_LOG2E;
                        float a_s = acc_l * exp2(d_a);
                        float b_s = sl * exp2(d_b);
                        float l_new = a_s + b_s;
                        if (l_new > 0.0f) {
                            float wa, wb;
                            if (b_s <= a_s) {
                                wb = b_s / l_new;
                                wa = 1.0f - wb;
                            } else {
                                wa = a_s / l_new;
                                wb = 1.0f - wa;
                            }
                            acc = dfm_convex_blend_f32(acc, wa, ov, wb);
                        }
                        acc_m = m_new;
                        acc_l = l_new;
                    }
                }
            }
            out[out_base + d] = T((acc_l > 0.0f && isfinite(acc_l)) ? acc : NAN);
        } else {
            for (uint s = 0u; s < num_splits; s++) {
                float sl = part_ml[(base_slot + s) * 2ul + 1ul];
                if (sl > 0.0f) {
                    float sc = exp2((part_ml[(base_slot + s) * 2ul] - gm) * DFM_LOG2E);
                    gl += sl * sc;
                    acc = fma(part_o[(base_slot + s) * D + d], sc, acc);
                }
            }
            out[out_base + d] = T((gl > 0.0f && isfinite(gl)) ? (acc / gl) : NAN);
        }
    }
}

#define DEFINE_FLASH_DECODE(SFX, T)                                                       \
kernel void dfm_m4_flash_decode_split_##SFX(                                              \
    const device T *Q [[buffer(0)]],                                                      \
    const device T *K [[buffer(1)]],                                                      \
    const device T *V [[buffer(2)]],                                                      \
    const device uchar *mask [[buffer(3)]],                                               \
    device float *part_o [[buffer(4)]],                                                   \
    device float *part_ml [[buffer(5)]],                                                  \
    device T *out_d [[buffer(6)]],                                                        \
    constant FlashDecodeParams &p [[buffer(7)]],                                          \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup int sm_maxw[4];                                                           \
    threadgroup float sm_m[16];                                                           \
    threadgroup float sm_l[16];                                                           \
    threadgroup float sm_o[16 * 128];                                                     \
    dfm_flash_decode_split_impl<T>(Q, K, V, mask, part_o, part_ml, out_d, p,              \
                                   sm_maxw, sm_m, sm_l, sm_o, tgid, tid, sid, lid);       \
}                                                                                         \
kernel void dfm_m4_flash_decode_combine_##SFX(                                            \
    const device float *part_o [[buffer(0)]],                                             \
    const device float *part_ml [[buffer(1)]],                                            \
    device T *out [[buffer(2)]],                                                          \
    constant FlashDecodeParams &p [[buffer(3)]],                                          \
    uint row_id [[threadgroup_position_in_grid]],                                         \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_flash_decode_combine_impl<T>(part_o, part_ml, out, p, row_id, tid);               \
}

DEFINE_FLASH_DECODE(bf16, bfloat)
DEFINE_FLASH_DECODE(f16,  half)
DEFINE_FLASH_DECODE(f32,  float)

/* =========================================================================
 * General GQA FlashDecode (D <= 256, G <= 16, Dense Causal + Sparse + Gate)
 * ========================================================================= */

template <typename T>
static inline T dfm_apply_attn_gate(T val, T g_raw, bool gate_native) {
    if (gate_native) {
        T gs = dfm_sigmoid_native<T>(g_raw);
        return T(float(val) * float(gs));
    }
    float gf = float(g_raw);
    float gs = 1.0f / (1.0f + exp(-gf));
    return T(float(val) * gs);
}

__attribute__((always_inline)) static inline float4 dfm_fd_cblend_pair_v4(float4 x, float wx, float4 y, float wy) {
    float s = wx + wy;
    if (s == 0.0f) return x * 0.0f + y * 0.0f;
    float wa, wb;
    if (wy <= wx) {
        wb = wy / s;
        wa = 1.0f - wb;
    } else {
        wa = wx / s;
        wb = 1.0f - wa;
    }
    return dfm_convex_blend_f32x4(x, wa, y, wb);
}

__attribute__((always_inline)) static inline void dfm_fd_gqa_online_step1_v4(
    float s,
    float4 va,
    float4 vb,
    thread float &m_val,
    thread float &l_val,
    thread float4 &oa,
    thread float4 &ob,
    bool has_b
) {
    if (isnan(s) || isnan(l_val) || isnan(m_val)) {
        m_val = NAN;
        l_val = NAN;
        oa = float4(NAN);
        if (has_b) ob = float4(NAN);
    } else if (s != -INFINITY) {
        float mn = (l_val == 0.0f) ? s : max(m_val, s);
        float l_old = (l_val > 0.0f) ? (l_val * exp2((m_val - mn) * DFM_LOG2E)) : 0.0f;
        float pw = exp2((s - mn) * DFM_LOG2E);
        float l_new = l_old + pw;
        if (l_new > 0.0f) {
            oa = dfm_fd_cblend_pair_v4(oa, l_old, va, pw);
            if (has_b) ob = dfm_fd_cblend_pair_v4(ob, l_old, vb, pw);
        }
        m_val = mn;
        l_val = l_new;
    } else {
        /* Visible key with s == -INFINITY has weight 0; preserve 0 * NaN/Inf -> NaN. */
        oa += va * 0.0f;
        if (has_b) ob += vb * 0.0f;
    }
}

__attribute__((always_inline)) static inline void dfm_fd_gqa_online_step4_v4(
    float s0,
    float s1,
    float s2,
    float s3,
    float4 v0a, float4 v0b,
    float4 v1a, float4 v1b,
    float4 v2a, float4 v2b,
    float4 v3a, float4 v3b,
    thread float &m_val,
    thread float &l_val,
    thread float4 &oa,
    thread float4 &ob,
    bool has_b
) {
    bool any_nan = isnan(s0) || isnan(s1) || isnan(s2) || isnan(s3) || isnan(l_val) || isnan(m_val);
    float mb = max(max(s0, s1), max(s2, s3));
    if (any_nan) {
        m_val = NAN;
        l_val = NAN;
        oa = float4(NAN);
        if (has_b) ob = float4(NAN);
    } else if (mb != -INFINITY) {
        float mn = (l_val == 0.0f) ? mb : max(m_val, mb);
        float l_old = (l_val > 0.0f) ? (l_val * exp2((m_val - mn) * DFM_LOG2E)) : 0.0f;
        float p0 = (s0 == -INFINITY) ? 0.0f : exp2((s0 - mn) * DFM_LOG2E);
        float p1 = (s1 == -INFINITY) ? 0.0f : exp2((s1 - mn) * DFM_LOG2E);
        float p2 = (s2 == -INFINITY) ? 0.0f : exp2((s2 - mn) * DFM_LOG2E);
        float p3 = (s3 == -INFINITY) ? 0.0f : exp2((s3 - mn) * DFM_LOG2E);
        float l01 = p0 + p1;
        float l23 = p2 + p3;
        float l_cur = l01 + l23;
        float l_new = l_old + l_cur;
        if (l_new > 0.0f) {
            /* Pairwise convex blend keeps wa + wb <= 1 + 2^-25 across all dtypes so extreme
             * V (FP16_MAX, BF16_MAX, FLT_MAX) never drifts to +Inf, and blending at l_old == 0
             * preserves prior NaN/Inf via fma(oa, 0, vblk * 1). */
            float4 v01a = dfm_fd_cblend_pair_v4(v0a, p0, v1a, p1);
            float4 v23a = dfm_fd_cblend_pair_v4(v2a, p2, v3a, p3);
            float4 vblka = dfm_fd_cblend_pair_v4(v01a, l01, v23a, l23);
            oa = dfm_fd_cblend_pair_v4(oa, l_old, vblka, l_cur);
            if (has_b) {
                float4 v01b = dfm_fd_cblend_pair_v4(v0b, p0, v1b, p1);
                float4 v23b = dfm_fd_cblend_pair_v4(v2b, p2, v3b, p3);
                float4 vblkb = dfm_fd_cblend_pair_v4(v01b, l01, v23b, l23);
                ob = dfm_fd_cblend_pair_v4(ob, l_old, vblkb, l_cur);
            }
        }
        m_val = mn;
        l_val = l_new;
    } else {
        /* Visible keys with s == -INFINITY have weight 0; preserve 0 * NaN/Inf -> NaN.
         * Masked/invalid slots pass v == 0.0f so 0 * 0 == 0 never leaks. */
        oa += (v0a * 0.0f + v1a * 0.0f) + (v2a * 0.0f + v3a * 0.0f);
        if (has_b) ob += (v0b * 0.0f + v1b * 0.0f) + (v2b * 0.0f + v3b * 0.0f);
    }
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_fd_gqa_emit_head_v4(
    const device T *gate,
    device float *part_o,
    device float *part_ml,
    device T *out_direct,
    uint b,
    uint hq,
    uint H_q,
    uint sq,
    uint S_q,
    uint D,
    uint num_splits,
    uint split_id,
    bool q_bshd,
    bool has_gate,
    bool gate_native,
    bool zero_on_empty,
    float mg,
    float lg,
    bool any_valid,
    float4 oa,
    float4 ob,
    bool has_b,
    uint lid
) {
    if (num_splits == 1u) {
        ulong o_base = q_bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * D)
                              : (((ulong(b) * H_q + hq) * S_q + sq) * D);
        bool is_nan = isnan(lg) || (lg > 0.0f && isnan(mg)) || (any_valid && !(lg > 0.0f && isfinite(lg)));
        bool ok = (!is_nan && lg > 0.0f && isfinite(lg));
        float empty_v = zero_on_empty ? 0.0f : NAN;
        float4 fa = is_nan ? float4(NAN) : (ok ? oa : float4(empty_v));
        uint d0 = lid * 4u;
        for (uint j = 0u; j < 4u; j++) {
            T ov = T(fa[j]);
            if (has_gate) ov = dfm_apply_attn_gate<T>(ov, gate[o_base + d0 + j], gate_native);
            out_direct[o_base + d0 + j] = ov;
        }
        if (has_b) {
            float4 fb = is_nan ? float4(NAN) : (ok ? ob : float4(empty_v));
            uint d1 = (lid + 32u) * 4u;
            for (uint j = 0u; j < 4u; j++) {
                T ov = T(fb[j]);
                if (has_gate) ov = dfm_apply_attn_gate<T>(ov, gate[o_base + d1 + j], gate_native);
                out_direct[o_base + d1 + j] = ov;
            }
        }
    } else {
        ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
        ulong slot = row_id * num_splits + split_id;
        bool has_val = (lg > 0.0f || isnan(lg));
        /* Encode valid keys with all -INFINITY scores via l = -1.0f so combine distinguishes empty vs -Inf. */
        float out_l = has_val ? lg : (any_valid ? -1.0f : 0.0f);
        if (lid == 0u) {
            part_ml[slot * 2ul] = has_val ? mg : -INFINITY;
            part_ml[slot * 2ul + 1ul] = out_l;
        }
        device float4 *po4 = reinterpret_cast<device float4 *>(part_o + slot * D);
        bool keep_o = has_val || any_valid;
        po4[lid] = keep_o ? oa : float4(0.0f);
        if (has_b) {
            po4[lid + 32u] = keep_o ? ob : float4(0.0f);
        }
    }
}

static inline bool dfm_fd_gqa_resolve_item(
    uint item,
    uint vis,
    uint C,
    bool sparse,
    bool has_mask,
    bool tree_mask_u32,
    uint prefix_end,
    uint tree_neg_off,
    uint tree_row_mask,
    const device uchar *sel_or_mask,
    const device uint *sel_u32,
    ulong sel_base,
    ulong m_base,
    thread uint &kp_out
) {
    if (sparse) {
        uint raw = sel_u32[sel_base + ulong(item)];
        bool ok = (raw != 0xFFFFFFFFu) && (raw < vis) && (raw < C);
        kp_out = ok ? raw : 0u;
        return ok;
    }
    bool ok = (item < vis) && (item < C);
    if (ok && has_mask) ok = (sel_or_mask[m_base + ulong(item)] != 0u);
    if (ok && tree_mask_u32 && item >= prefix_end) {
        uint tj = (item - prefix_end) + tree_neg_off;
        ok = (tj < 32u) && (((tree_row_mask >> tj) & 1u) != 0u);
    }
    kp_out = ok ? item : 0u;
    return ok;
}

template <typename T, bool IS_D256, bool TWO_HEADS>
__attribute__((always_inline)) static inline void dfm_flash_decode_gqa_vec_pass(
    const device T *Q,
    const device T *K,
    const device T *V,
    const device uchar *sel_or_mask,
    const device T *gate,
    device float *part_o,
    device float *part_ml,
    device T *out_direct,
    constant FlashDecodeGqaParams &p,
    uint b,
    uint hkv,
    uint sq,
    uint split_id,
    uint vis,
    uint prefix_end,
    uint tree_neg_off,
    uint tree_row_mask,
    uint k_start,
    uint k_end,
    uint g0,
    uint g1,
    bool has_h1,
    uint lid
) {
    constexpr uint D_C = IS_D256 ? 256u : 128u;
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint C = p.capacity;
    uint G = H_q / H_kv;
    uint num_splits = p.num_splits;
    float scale = as_type<float>(p.scale_bits);
    uint fl = p.flags;
    bool q_bshd = (fl & (1u << 0)) != 0u;
    bool kv_bshd = (fl & (1u << 1)) != 0u;
    bool sparse = (fl & (1u << 5)) != 0u;
    bool has_gate = (fl & (1u << 6)) != 0u;
    bool gate_native = (fl & (1u << 7)) != 0u;
    bool has_mask = (fl & (1u << 8)) != 0u;
    bool mask_batched = (fl & (1u << 9)) != 0u;
    bool zero_on_empty = (fl & (1u << 10)) != 0u;
    bool tree_mask_u32 = (fl & (1u << 12)) != 0u;

    using Vec4 = vec<T, 4>;
    uint hq0 = hkv * G + g0;
    ulong q0_off = q_bshd ? (((ulong(b) * S_q + sq) * H_q + hq0) * D_C)
                          : (((ulong(b) * H_q + hq0) * S_q + sq) * D_C);
    const device Vec4 *q4_0 = reinterpret_cast<const device Vec4 *>(Q + q0_off);
    float4 q0a = float4(q4_0[lid]);
    float4 q0b = IS_D256 ? float4(q4_0[lid + 32u]) : float4(0.0f);

    float4 q1a = float4(0.0f), q1b = float4(0.0f);
    uint hq1 = hkv * G + g1;
    if constexpr (TWO_HEADS) {
        if (has_h1) {
            ulong q1_off = q_bshd ? (((ulong(b) * S_q + sq) * H_q + hq1) * D_C)
                                  : (((ulong(b) * H_q + hq1) * S_q + sq) * D_C);
            const device Vec4 *q4_1 = reinterpret_cast<const device Vec4 *>(Q + q1_off);
            q1a = float4(q4_1[lid]);
            if constexpr (IS_D256) q1b = float4(q4_1[lid + 32u]);
        }
    }

    ulong kv_stride4 = (kv_bshd ? (ulong(H_kv) * D_C) : ulong(D_C)) >> 2;
    ulong kv_base = kv_bshd ? ((ulong(b) * C * H_kv + hkv) * D_C)
                            : ((ulong(b) * H_kv + hkv) * C * D_C);
    const device Vec4 *K4 = reinterpret_cast<const device Vec4 *>(K + kv_base);
    const device Vec4 *V4 = reinterpret_cast<const device Vec4 *>(V + kv_base);

    ulong sel_base = (ulong(b) * S_q + sq) * ulong(p.sel_len);
    ulong m_base = mask_batched ? (ulong(b) * C) : 0ul;
    const device uint *sel_u32 = reinterpret_cast<const device uint *>(sel_or_mask);

    float m0 = -INFINITY, l0 = 0.0f;
    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float m1 = -INFINITY, l1 = 0.0f;
    float4 o1a = float4(0.0f), o1b = float4(0.0f);
    bool any_valid = false;

    uint k = k_start;
    if (!sparse && !has_mask) {
        /* Dense causal/unmasked fast loop: 4x unrolled K & V loads with zero barriers.
         * Under tree_mask_u32, the entire committed prefix [0, prefix_end) runs unmasked here. */
        uint vis_end = min(k_end, min(vis, C));
        uint dense_end = tree_mask_u32 ? min(vis_end, prefix_end) : vis_end;
        if (k < dense_end) any_valid = true;
        for (; k + 3u < dense_end; k += 4u) {
            ulong off0 = ulong(k + 0u) * kv_stride4 + lid;
            ulong off1 = ulong(k + 1u) * kv_stride4 + lid;
            ulong off2 = ulong(k + 2u) * kv_stride4 + lid;
            ulong off3 = ulong(k + 3u) * kv_stride4 + lid;

            float4 k0a = float4(K4[off0]);
            float4 k1a = float4(K4[off1]);
            float4 k2a = float4(K4[off2]);
            float4 k3a = float4(K4[off3]);
            float4 k0b = float4(0.0f), k1b = float4(0.0f), k2b = float4(0.0f), k3b = float4(0.0f);
            if constexpr (IS_D256) {
                k0b = float4(K4[off0 + 32ul]);
                k1b = float4(K4[off1 + 32ul]);
                k2b = float4(K4[off2 + 32ul]);
                k3b = float4(K4[off3 + 32ul]);
            }

            float d00 = IS_D256 ? (dot(q0a, k0a) + dot(q0b, k0b)) : dot(q0a, k0a);
            float d01 = IS_D256 ? (dot(q0a, k1a) + dot(q0b, k1b)) : dot(q0a, k1a);
            float d02 = IS_D256 ? (dot(q0a, k2a) + dot(q0b, k2b)) : dot(q0a, k2a);
            float d03 = IS_D256 ? (dot(q0a, k3a) + dot(q0b, k3b)) : dot(q0a, k3a);
            float s00 = simd_sum(d00) * scale;
            float s01 = simd_sum(d01) * scale;
            float s02 = simd_sum(d02) * scale;
            float s03 = simd_sum(d03) * scale;

            float s10 = -INFINITY, s11 = -INFINITY, s12 = -INFINITY, s13 = -INFINITY;
            if constexpr (TWO_HEADS) {
                if (has_h1) {
                    float d10 = IS_D256 ? (dot(q1a, k0a) + dot(q1b, k0b)) : dot(q1a, k0a);
                    float d11 = IS_D256 ? (dot(q1a, k1a) + dot(q1b, k1b)) : dot(q1a, k1a);
                    float d12 = IS_D256 ? (dot(q1a, k2a) + dot(q1b, k2b)) : dot(q1a, k2a);
                    float d13 = IS_D256 ? (dot(q1a, k3a) + dot(q1b, k3b)) : dot(q1a, k3a);
                    s10 = simd_sum(d10) * scale;
                    s11 = simd_sum(d11) * scale;
                    s12 = simd_sum(d12) * scale;
                    s13 = simd_sum(d13) * scale;
                }
            }

            float4 v0a = float4(V4[off0]);
            float4 v1a = float4(V4[off1]);
            float4 v2a = float4(V4[off2]);
            float4 v3a = float4(V4[off3]);
            float4 v0b = float4(0.0f), v1b = float4(0.0f), v2b = float4(0.0f), v3b = float4(0.0f);
            if constexpr (IS_D256) {
                v0b = float4(V4[off0 + 32ul]);
                v1b = float4(V4[off1 + 32ul]);
                v2b = float4(V4[off2 + 32ul]);
                v3b = float4(V4[off3 + 32ul]);
            }

            dfm_fd_gqa_online_step4_v4(
                s00, s01, s02, s03, v0a, v0b, v1a, v1b, v2a, v2b, v3a, v3b,
                m0, l0, o0a, o0b, IS_D256
            );
            if constexpr (TWO_HEADS) {
                if (has_h1) {
                    dfm_fd_gqa_online_step4_v4(
                        s10, s11, s12, s13, v0a, v0b, v1a, v1b, v2a, v2b, v3a, v3b,
                        m1, l1, o1a, o1b, IS_D256
                    );
                }
            }
        }
        for (; k < dense_end; k++) {
            ulong off = ulong(k) * kv_stride4 + lid;
            float4 ka = float4(K4[off]);
            float4 kb = IS_D256 ? float4(K4[off + 32ul]) : float4(0.0f);
            float4 va = float4(V4[off]);
            float4 vb = IS_D256 ? float4(V4[off + 32ul]) : float4(0.0f);
            float s0 = simd_sum(IS_D256 ? (dot(q0a, ka) + dot(q0b, kb)) : dot(q0a, ka)) * scale;
            dfm_fd_gqa_online_step1_v4(s0, va, vb, m0, l0, o0a, o0b, IS_D256);
            if constexpr (TWO_HEADS) {
                if (has_h1) {
                    float s1 = simd_sum(IS_D256 ? (dot(q1a, ka) + dot(q1b, kb)) : dot(q1a, ka)) * scale;
                    dfm_fd_gqa_online_step1_v4(s1, va, vb, m1, l1, o1a, o1b, IS_D256);
                }
            }
        }
        if (tree_mask_u32 && k < vis_end) {
            uint j_lo = (k - prefix_end) + tree_neg_off;
            if (j_lo < 32u) {
                uint count = min(vis_end - k, 32u - j_lo);
                uint cnt_mask = (count >= 32u) ? 0xFFFFFFFFu : ((1u << count) - 1u);
                uint active_mask = (tree_row_mask >> j_lo) & cnt_mask;
                while (active_mask != 0u) {
                    uint bit_off = ctz(active_mask);
                    active_mask &= (active_mask - 1u);
                    uint kk = k + bit_off;
                    any_valid = true;
                    ulong off = ulong(kk) * kv_stride4 + lid;
                    float4 ka = float4(K4[off]);
                    float4 kb = IS_D256 ? float4(K4[off + 32ul]) : float4(0.0f);
                    float4 va = float4(V4[off]);
                    float4 vb = IS_D256 ? float4(V4[off + 32ul]) : float4(0.0f);
                    float s0 = simd_sum(IS_D256 ? (dot(q0a, ka) + dot(q0b, kb)) : dot(q0a, ka)) * scale;
                    dfm_fd_gqa_online_step1_v4(s0, va, vb, m0, l0, o0a, o0b, IS_D256);
                    if constexpr (TWO_HEADS) {
                        if (has_h1) {
                            float s1 = simd_sum(IS_D256 ? (dot(q1a, ka) + dot(q1b, kb)) : dot(q1a, ka)) * scale;
                            dfm_fd_gqa_online_step1_v4(s1, va, vb, m1, l1, o1a, o1b, IS_D256);
                        }
                    }
                }
            }
        }
    } else {
        /* Sparse or masked 4x unrolled path: skips invalid/masked slots without reading V/K. */
        for (; k + 3u < k_end; k += 4u) {
            uint kp0 = 0u, kp1 = 0u, kp2 = 0u, kp3 = 0u;
            bool ok0 = dfm_fd_gqa_resolve_item(k + 0u, vis, C, sparse, has_mask, false, 0u, 0u, 0u, sel_or_mask, sel_u32, sel_base, m_base, kp0);
            bool ok1 = dfm_fd_gqa_resolve_item(k + 1u, vis, C, sparse, has_mask, false, 0u, 0u, 0u, sel_or_mask, sel_u32, sel_base, m_base, kp1);
            bool ok2 = dfm_fd_gqa_resolve_item(k + 2u, vis, C, sparse, has_mask, false, 0u, 0u, 0u, sel_or_mask, sel_u32, sel_base, m_base, kp2);
            bool ok3 = dfm_fd_gqa_resolve_item(k + 3u, vis, C, sparse, has_mask, false, 0u, 0u, 0u, sel_or_mask, sel_u32, sel_base, m_base, kp3);
            if (!ok0 && !ok1 && !ok2 && !ok3) continue;
            any_valid = true;

            ulong off0 = ulong(kp0) * kv_stride4 + lid;
            ulong off1 = ulong(kp1) * kv_stride4 + lid;
            ulong off2 = ulong(kp2) * kv_stride4 + lid;
            ulong off3 = ulong(kp3) * kv_stride4 + lid;

            float4 k0a = ok0 ? float4(K4[off0]) : float4(0.0f);
            float4 k1a = ok1 ? float4(K4[off1]) : float4(0.0f);
            float4 k2a = ok2 ? float4(K4[off2]) : float4(0.0f);
            float4 k3a = ok3 ? float4(K4[off3]) : float4(0.0f);
            float4 k0b = float4(0.0f), k1b = float4(0.0f), k2b = float4(0.0f), k3b = float4(0.0f);
            if constexpr (IS_D256) {
                k0b = ok0 ? float4(K4[off0 + 32ul]) : float4(0.0f);
                k1b = ok1 ? float4(K4[off1 + 32ul]) : float4(0.0f);
                k2b = ok2 ? float4(K4[off2 + 32ul]) : float4(0.0f);
                k3b = ok3 ? float4(K4[off3 + 32ul]) : float4(0.0f);
            }

            float s00 = ok0 ? (simd_sum(IS_D256 ? (dot(q0a, k0a) + dot(q0b, k0b)) : dot(q0a, k0a)) * scale) : -INFINITY;
            float s01 = ok1 ? (simd_sum(IS_D256 ? (dot(q0a, k1a) + dot(q0b, k1b)) : dot(q0a, k1a)) * scale) : -INFINITY;
            float s02 = ok2 ? (simd_sum(IS_D256 ? (dot(q0a, k2a) + dot(q0b, k2b)) : dot(q0a, k2a)) * scale) : -INFINITY;
            float s03 = ok3 ? (simd_sum(IS_D256 ? (dot(q0a, k3a) + dot(q0b, k3b)) : dot(q0a, k3a)) * scale) : -INFINITY;

            float s10 = -INFINITY, s11 = -INFINITY, s12 = -INFINITY, s13 = -INFINITY;
            if constexpr (TWO_HEADS) {
                if (has_h1) {
                    s10 = ok0 ? (simd_sum(IS_D256 ? (dot(q1a, k0a) + dot(q1b, k0b)) : dot(q1a, k0a)) * scale) : -INFINITY;
                    s11 = ok1 ? (simd_sum(IS_D256 ? (dot(q1a, k1a) + dot(q1b, k1b)) : dot(q1a, k1a)) * scale) : -INFINITY;
                    s12 = ok2 ? (simd_sum(IS_D256 ? (dot(q1a, k2a) + dot(q1b, k2b)) : dot(q1a, k2a)) * scale) : -INFINITY;
                    s13 = ok3 ? (simd_sum(IS_D256 ? (dot(q1a, k3a) + dot(q1b, k3b)) : dot(q1a, k3a)) * scale) : -INFINITY;
                }
            }

            float4 v0a = ok0 ? float4(V4[off0]) : float4(0.0f);
            float4 v1a = ok1 ? float4(V4[off1]) : float4(0.0f);
            float4 v2a = ok2 ? float4(V4[off2]) : float4(0.0f);
            float4 v3a = ok3 ? float4(V4[off3]) : float4(0.0f);
            float4 v0b = float4(0.0f), v1b = float4(0.0f), v2b = float4(0.0f), v3b = float4(0.0f);
            if constexpr (IS_D256) {
                v0b = ok0 ? float4(V4[off0 + 32ul]) : float4(0.0f);
                v1b = ok1 ? float4(V4[off1 + 32ul]) : float4(0.0f);
                v2b = ok2 ? float4(V4[off2 + 32ul]) : float4(0.0f);
                v3b = ok3 ? float4(V4[off3 + 32ul]) : float4(0.0f);
            }

            dfm_fd_gqa_online_step4_v4(
                s00, s01, s02, s03, v0a, v0b, v1a, v1b, v2a, v2b, v3a, v3b,
                m0, l0, o0a, o0b, IS_D256
            );
            if constexpr (TWO_HEADS) {
                if (has_h1) {
                    dfm_fd_gqa_online_step4_v4(
                        s10, s11, s12, s13, v0a, v0b, v1a, v1b, v2a, v2b, v3a, v3b,
                        m1, l1, o1a, o1b, IS_D256
                    );
                }
            }
        }
        for (; k < k_end; k++) {
            uint kp = 0u;
            if (!dfm_fd_gqa_resolve_item(k, vis, C, sparse, has_mask, false, 0u, 0u, 0u, sel_or_mask, sel_u32, sel_base, m_base, kp)) {
                continue;
            }
            any_valid = true;
            ulong off = ulong(kp) * kv_stride4 + lid;
            float4 ka = float4(K4[off]);
            float4 kb = IS_D256 ? float4(K4[off + 32ul]) : float4(0.0f);
            float4 va = float4(V4[off]);
            float4 vb = IS_D256 ? float4(V4[off + 32ul]) : float4(0.0f);
            float s0 = simd_sum(IS_D256 ? (dot(q0a, ka) + dot(q0b, kb)) : dot(q0a, ka)) * scale;
            dfm_fd_gqa_online_step1_v4(s0, va, vb, m0, l0, o0a, o0b, IS_D256);
            if constexpr (TWO_HEADS) {
                if (has_h1) {
                    float s1 = simd_sum(IS_D256 ? (dot(q1a, ka) + dot(q1b, kb)) : dot(q1a, ka)) * scale;
                    dfm_fd_gqa_online_step1_v4(s1, va, vb, m1, l1, o1a, o1b, IS_D256);
                }
            }
        }
    }

    dfm_fd_gqa_emit_head_v4<T>(
        gate, part_o, part_ml, out_direct,
        b, hq0, H_q, sq, S_q, D_C, num_splits, split_id,
        q_bshd, has_gate, gate_native, zero_on_empty,
        m0, l0, any_valid, o0a, o0b, IS_D256, lid
    );
    if constexpr (TWO_HEADS) {
        if (has_h1) {
            dfm_fd_gqa_emit_head_v4<T>(
                gate, part_o, part_ml, out_direct,
                b, hq1, H_q, sq, S_q, D_C, num_splits, split_id,
                q_bshd, has_gate, gate_native, zero_on_empty,
                m1, l1, any_valid, o1a, o1b, IS_D256, lid
            );
        }
    }
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_flash_decode_gqa_generic_pass(
    const device T *Q,
    const device T *K,
    const device T *V,
    const device uchar *sel_or_mask,
    const device T *gate,
    device float *part_o,
    device float *part_ml,
    device T *out_direct,
    constant FlashDecodeGqaParams &p,
    uint b,
    uint hkv,
    uint sq,
    uint split_id,
    uint vis,
    uint prefix_end,
    uint tree_neg_off,
    uint tree_row_mask,
    uint k_start,
    uint k_end,
    uint sid,
    uint lid
) {
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint C = p.capacity;
    uint D = p.D;
    uint G = H_q / H_kv;
    uint num_splits = p.num_splits;
    float scale = as_type<float>(p.scale_bits);
    uint fl = p.flags;
    bool q_bshd = (fl & (1u << 0)) != 0u;
    bool kv_bshd = (fl & (1u << 1)) != 0u;
    bool sparse = (fl & (1u << 5)) != 0u;
    bool has_gate = (fl & (1u << 6)) != 0u;
    bool gate_native = (fl & (1u << 7)) != 0u;
    bool has_mask = (fl & (1u << 8)) != 0u;
    bool mask_batched = (fl & (1u << 9)) != 0u;
    bool zero_on_empty = (fl & (1u << 10)) != 0u;
    bool tree_mask_u32 = (fl & (1u << 12)) != 0u;

    ulong kv_stride = kv_bshd ? (ulong(H_kv) * D) : ulong(D);
    ulong kv_base = kv_bshd ? ((ulong(b) * C * H_kv + hkv) * D)
                            : ((ulong(b) * H_kv + hkv) * C * D);
    ulong sel_base = (ulong(b) * S_q + sq) * ulong(p.sel_len);
    ulong m_base = mask_batched ? (ulong(b) * C) : 0ul;
    const device uint *sel_u32 = reinterpret_cast<const device uint *>(sel_or_mask);

    for (uint g = sid; g < G; g += 4u) {
        uint hq = hkv * G + g;
        ulong q_off = q_bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * D)
                             : (((ulong(b) * H_q + hq) * S_q + sq) * D);

        /* Zero-SMEM, zero-alloca 8-scalar register bank covers arbitrary D <= 256. */
        float4 qa = float4(
            (lid + 0u   < D) ? float(Q[q_off + lid + 0u])   : 0.0f,
            (lid + 32u  < D) ? float(Q[q_off + lid + 32u])  : 0.0f,
            (lid + 64u  < D) ? float(Q[q_off + lid + 64u])  : 0.0f,
            (lid + 96u  < D) ? float(Q[q_off + lid + 96u])  : 0.0f
        );
        float4 qb = float4(
            (lid + 128u < D) ? float(Q[q_off + lid + 128u]) : 0.0f,
            (lid + 160u < D) ? float(Q[q_off + lid + 160u]) : 0.0f,
            (lid + 192u < D) ? float(Q[q_off + lid + 192u]) : 0.0f,
            (lid + 224u < D) ? float(Q[q_off + lid + 224u]) : 0.0f
        );

        float mg = -INFINITY, lg = 0.0f;
        float4 oa = float4(0.0f), ob = float4(0.0f);
        bool has_b = (D > 128u);
        bool any_valid = false;

        for (uint item = k_start; item < k_end; item++) {
            uint kp = 0u;
            if (!dfm_fd_gqa_resolve_item(item, vis, C, sparse, has_mask, tree_mask_u32, prefix_end, tree_neg_off, tree_row_mask, sel_or_mask, sel_u32, sel_base, m_base, kp)) {
                continue;
            }
            any_valid = true;
            ulong k_off = kv_base + ulong(kp) * kv_stride;
            float4 ka = float4(
                (lid + 0u   < D) ? float(K[k_off + lid + 0u])   : 0.0f,
                (lid + 32u  < D) ? float(K[k_off + lid + 32u])  : 0.0f,
                (lid + 64u  < D) ? float(K[k_off + lid + 64u])  : 0.0f,
                (lid + 96u  < D) ? float(K[k_off + lid + 96u])  : 0.0f
            );
            float4 kb = has_b ? float4(
                (lid + 128u < D) ? float(K[k_off + lid + 128u]) : 0.0f,
                (lid + 160u < D) ? float(K[k_off + lid + 160u]) : 0.0f,
                (lid + 192u < D) ? float(K[k_off + lid + 192u]) : 0.0f,
                (lid + 224u < D) ? float(K[k_off + lid + 224u]) : 0.0f
            ) : float4(0.0f);
            float dp = has_b ? (dot(qa, ka) + dot(qb, kb)) : dot(qa, ka);
            float sc = simd_sum(dp) * scale;

            float4 va = float4(
                (lid + 0u   < D) ? float(V[k_off + lid + 0u])   : 0.0f,
                (lid + 32u  < D) ? float(V[k_off + lid + 32u])  : 0.0f,
                (lid + 64u  < D) ? float(V[k_off + lid + 64u])  : 0.0f,
                (lid + 96u  < D) ? float(V[k_off + lid + 96u])  : 0.0f
            );
            float4 vb = has_b ? float4(
                (lid + 128u < D) ? float(V[k_off + lid + 128u]) : 0.0f,
                (lid + 160u < D) ? float(V[k_off + lid + 160u]) : 0.0f,
                (lid + 192u < D) ? float(V[k_off + lid + 192u]) : 0.0f,
                (lid + 224u < D) ? float(V[k_off + lid + 224u]) : 0.0f
            ) : float4(0.0f);
            dfm_fd_gqa_online_step1_v4(sc, va, vb, mg, lg, oa, ob, has_b);
        }

        if (num_splits == 1u) {
            ulong o_base = q_off;
            bool is_nan = isnan(lg) || (lg > 0.0f && isnan(mg)) || (any_valid && !(lg > 0.0f && isfinite(lg)));
            bool ok = (!is_nan && lg > 0.0f && isfinite(lg));
            float empty_v = zero_on_empty ? 0.0f : NAN;
            #define DFM_FD_GEN_STORE(OFF, VAL) do {                                       \
                uint d_ = lid + (OFF);                                                    \
                if (d_ < D) {                                                             \
                    T ov_ = T(is_nan ? NAN : (ok ? (VAL) : empty_v));                     \
                    if (has_gate) ov_ = dfm_apply_attn_gate<T>(ov_, gate[o_base + d_], gate_native); \
                    out_direct[o_base + d_] = ov_;                                        \
                }                                                                         \
            } while (0)
            DFM_FD_GEN_STORE(0u,   oa.x);
            DFM_FD_GEN_STORE(32u,  oa.y);
            DFM_FD_GEN_STORE(64u,  oa.z);
            DFM_FD_GEN_STORE(96u,  oa.w);
            if (has_b) {
                DFM_FD_GEN_STORE(128u, ob.x);
                DFM_FD_GEN_STORE(160u, ob.y);
                DFM_FD_GEN_STORE(192u, ob.z);
                DFM_FD_GEN_STORE(224u, ob.w);
            }
            #undef DFM_FD_GEN_STORE
        } else {
            ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
            ulong slot = row_id * num_splits + split_id;
            bool has_val = (lg > 0.0f || isnan(lg));
            float out_l = has_val ? lg : (any_valid ? -1.0f : 0.0f);
            if (lid == 0u) {
                part_ml[slot * 2ul] = has_val ? mg : -INFINITY;
                part_ml[slot * 2ul + 1ul] = out_l;
            }
            bool keep_o = has_val || any_valid;
            #define DFM_FD_GEN_PART(OFF, VAL) do {                                        \
                uint d_ = lid + (OFF);                                                    \
                if (d_ < D) part_o[slot * D + d_] = keep_o ? (VAL) : 0.0f;                \
            } while (0)
            DFM_FD_GEN_PART(0u,   oa.x);
            DFM_FD_GEN_PART(32u,  oa.y);
            DFM_FD_GEN_PART(64u,  oa.z);
            DFM_FD_GEN_PART(96u,  oa.w);
            if (has_b) {
                DFM_FD_GEN_PART(128u, ob.x);
                DFM_FD_GEN_PART(160u, ob.y);
                DFM_FD_GEN_PART(192u, ob.z);
                DFM_FD_GEN_PART(224u, ob.w);
            }
            #undef DFM_FD_GEN_PART
        }
    }
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_flash_decode_gqa_impl(
    const device T *Q,
    const device T *K,
    const device T *V,
    const device uchar *pos_buf,
    const device uchar *sel_or_mask,
    const device T *gate,
    device float *part_o,
    device float *part_ml,
    device T *out_direct,
    constant FlashDecodeGqaParams &p,
    uint3 tgid,
    uint tid,
    uint sid,
    uint lid
) {
    (void)tid;
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint C = p.capacity;
    uint D = p.D;
    uint num_splits = p.num_splits;
    if (ulong(tgid.x) >= ulong(p.B) * ulong(H_kv) * ulong(S_q) || tgid.y >= num_splits) return;

    uint G = H_q / H_kv;
    uint blk_id = tgid.x;
    uint split_id = tgid.y;
    uint sq = blk_id % S_q;
    uint bh_kv = blk_id / S_q;
    uint b = bh_kv / H_kv;
    uint hkv = bh_kv % H_kv;

    uint fl = p.flags;
    bool q_bshd = (fl & (1u << 0)) != 0u;
    bool kv_bshd = (fl & (1u << 1)) != 0u;
    bool causal = (fl & (1u << 2)) != 0u;
    bool has_pos_buf = (fl & (1u << 3)) != 0u;
    bool pos_is_s32 = (fl & (1u << 4)) != 0u;
    bool sparse = (fl & (1u << 5)) != 0u;
    bool has_gate = (fl & (1u << 6)) != 0u;
    bool gate_native = (fl & (1u << 7)) != 0u;
    bool zero_on_empty = (fl & (1u << 10)) != 0u;
    bool has_vis_pos = (fl & (1u << 11)) != 0u;
    bool tree_mask_u32 = (fl & (1u << 12)) != 0u;

    long base_pos = has_pos_buf
        ? (pos_is_s32 ? long(*reinterpret_cast<const device int *>(pos_buf))
                      : *reinterpret_cast<const device long *>(pos_buf))
        : long(p.pos_static);

    uint vis = C;
    if (tree_mask_u32) {
        vis = dfm_clamp_pos_add(base_pos, ulong(S_q), C);
    } else if (causal) {
        vis = dfm_clamp_pos_add(base_pos, ulong(sq) + 1ul, C);
    } else if (has_pos_buf || has_vis_pos) {
        vis = dfm_clamp_pos_add(base_pos, ulong(S_q), C);
    }
    uint prefix_end = tree_mask_u32 ? dfm_clamp_pos_add(base_pos, 0ul, vis) : vis;
    uint tree_neg_off = (tree_mask_u32 && base_pos < 0L)
        ? uint(min(ulong(-(base_pos + 1L)) + 1ul, 32ul))
        : 0u;
    uint tree_row_mask = tree_mask_u32
        ? reinterpret_cast<const device uint *>(sel_or_mask)[sq]
        : 0u;

    uint total_items = sparse ? p.sel_len : vis;
    /* 8-key minimum split granularity keeps GPU cores saturated at short/medium context lengths. */
    uint eff_splits = (num_splits <= 1u) ? 1u : min(num_splits, max(1u, (total_items + 7u) >> 3));
    if (split_id >= eff_splits) {
        for (uint g = sid; g < G; g += 4u) {
            uint hq = hkv * G + g;
            ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
            ulong slot = row_id * num_splits + split_id;
            if (lid == 0u) {
                part_ml[slot * 2ul] = -INFINITY;
                part_ml[slot * 2ul + 1ul] = 0.0f;
            }
            for (uint d = lid; d < D; d += 32u) {
                part_o[slot * D + d] = 0.0f;
            }
        }
        return;
    }

    uint k_start = (eff_splits == 1u) ? 0u : uint((ulong(split_id) * ulong(total_items)) / ulong(eff_splits));
    uint k_end = (eff_splits == 1u) ? total_items : uint((ulong(split_id + 1u) * ulong(total_items)) / ulong(eff_splits));

    if (k_start >= k_end) {
        if (num_splits == 1u) {
            T empty_v = T(zero_on_empty ? 0.0f : NAN);
            for (uint g = sid; g < G; g += 4u) {
                uint hq = hkv * G + g;
                ulong o_base = q_bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * D)
                                      : (((ulong(b) * H_q + hq) * S_q + sq) * D);
                for (uint d = lid; d < D; d += 32u) {
                    T ov = has_gate ? dfm_apply_attn_gate<T>(empty_v, gate[o_base + d], gate_native) : empty_v;
                    out_direct[o_base + d] = ov;
                }
            }
        } else {
            for (uint g = sid; g < G; g += 4u) {
                uint hq = hkv * G + g;
                ulong row_id = (ulong(b) * H_q + hq) * S_q + sq;
                ulong slot = row_id * num_splits + split_id;
                if (lid == 0u) {
                    part_ml[slot * 2ul] = -INFINITY;
                    part_ml[slot * 2ul + 1ul] = 0.0f;
                }
                for (uint d = lid; d < D; d += 32u) {
                    part_o[slot * D + d] = 0.0f;
                }
            }
        }
        return;
    }

    constexpr ulong k_vec4_mask = ulong(alignof(vec<T, 4>)) - 1ul;
    ulong kv_base = kv_bshd ? ((ulong(b) * C * H_kv + hkv) * D)
                            : ((ulong(b) * H_kv + hkv) * C * D);
    bool vec4_ok = ((D == 256u || D == 128u) &&
                    ((ulong(Q) & k_vec4_mask) == 0ul) &&
                    ((ulong(K + kv_base) & k_vec4_mask) == 0ul) &&
                    ((ulong(V + kv_base) & k_vec4_mask) == 0ul) &&
                    ((num_splits == 1u) || ((ulong(part_o) & 15ul) == 0ul)));

    if (vec4_ok && D == 256u) {
        if (G <= 4u) {
            if (sid < G) {
                dfm_flash_decode_gqa_vec_pass<T, true, false>(
                    Q, K, V, sel_or_mask, gate, part_o, part_ml, out_direct, p,
                    b, hkv, sq, split_id, vis, prefix_end, tree_neg_off, tree_row_mask,
                    k_start, k_end, sid, 0u, false, lid
                );
            }
            return;
        }
        for (uint g_base = 0u; g_base < G; g_base += 8u) {
            uint g0 = g_base + sid;
            uint g1 = g_base + sid + 4u;
            if (g0 < G) {
                dfm_flash_decode_gqa_vec_pass<T, true, true>(
                    Q, K, V, sel_or_mask, gate, part_o, part_ml, out_direct, p,
                    b, hkv, sq, split_id, vis, prefix_end, tree_neg_off, tree_row_mask,
                    k_start, k_end, g0, g1, g1 < G, lid
                );
            }
        }
        return;
    }

    if (vec4_ok && D == 128u) {
        if (G <= 4u) {
            if (sid < G) {
                dfm_flash_decode_gqa_vec_pass<T, false, false>(
                    Q, K, V, sel_or_mask, gate, part_o, part_ml, out_direct, p,
                    b, hkv, sq, split_id, vis, prefix_end, tree_neg_off, tree_row_mask,
                    k_start, k_end, sid, 0u, false, lid
                );
            }
            return;
        }
        for (uint g_base = 0u; g_base < G; g_base += 8u) {
            uint g0 = g_base + sid;
            uint g1 = g_base + sid + 4u;
            if (g0 < G) {
                dfm_flash_decode_gqa_vec_pass<T, false, true>(
                    Q, K, V, sel_or_mask, gate, part_o, part_ml, out_direct, p,
                    b, hkv, sq, split_id, vis, prefix_end, tree_neg_off, tree_row_mask,
                    k_start, k_end, g0, g1, g1 < G, lid
                );
            }
        }
        return;
    }

    dfm_flash_decode_gqa_generic_pass<T>(
        Q, K, V, sel_or_mask, gate, part_o, part_ml, out_direct, p,
        b, hkv, sq, split_id, vis, prefix_end, tree_neg_off, tree_row_mask,
        k_start, k_end, sid, lid
    );
}

template <typename T>
static void dfm_flash_decode_gqa_combine_impl(
    const device float *part_o,
    const device float *part_ml,
    const device T *gate,
    device T *out,
    constant FlashDecodeGqaParams &p,
    threadgroup float *sm_w,
    threadgroup uint *sm_act,
    threadgroup uint *sm_meta,
    uint row_id,
    uint tid
) {
    uint H_q = p.H_q;
    uint S_q = p.S_q;
    uint D = p.D;
    uint num_splits = p.num_splits;
    uint fl = p.flags;
    bool q_bshd = (fl & (1u << 0)) != 0u;
    bool has_gate = (fl & (1u << 6)) != 0u;
    bool gate_native = (fl & (1u << 7)) != 0u;
    bool zero_on_empty = (fl & (1u << 10)) != 0u;

    ulong total_rows = ulong(p.B) * ulong(H_q) * ulong(S_q);
    if (ulong(row_id) >= total_rows) return;

    ulong out_base;
    if (q_bshd) {
        uint sq = row_id % S_q;
        uint bh = row_id / S_q;
        uint b = bh / H_q;
        uint hq = bh % H_q;
        out_base = ((ulong(b) * S_q + sq) * H_q + hq) * D;
    } else {
        out_base = ulong(row_id) * D;
    }

    ulong base_slot = ulong(row_id) * ulong(num_splits);

    /* Fast single-pass SIMD split-weight computation for half/bf16 with num_splits <= 32. */
    if constexpr (!is_same_v<T, float>) {
        if (num_splits <= 32u) {
            if (tid < 32u) {
                float sm = (tid < num_splits) ? part_ml[(base_slot + tid) * 2ul] : -INFINITY;
                float sl = (tid < num_splits) ? part_ml[(base_slot + tid) * 2ul + 1ul] : 0.0f;
                bool my_nan = (tid < num_splits) && (isnan(sl) || (sl > 0.0f && isnan(sm)));
                bool any_nan = simd_any(my_nan);
                bool my_all_neginf = (tid < num_splits) && !isnan(sl) && (sl < 0.0f);
                bool any_all_neginf = simd_any(my_all_neginf);
                bool my_valid = (tid < num_splits) && !isnan(sl) && (sl > 0.0f) && !isnan(sm);
                bool has_gm = simd_any(my_valid);
                float gm = simd_max(my_valid ? sm : -INFINITY);
                float w_raw = my_valid ? (sl * exp2((sm - gm) * DFM_LOG2E)) : 0.0f;
                float gl = simd_sum(w_raw);
                bool ok = (!any_nan && has_gm && gl > 0.0f && isfinite(gl));
                float wn = (ok && my_valid) ? (w_raw / gl) : 0.0f;
                /* Include all valid and all-(-Inf) splits (even wn == 0) so NaN in part_o propagates. */
                bool active = ok && (my_valid || my_all_neginf);
                uint pos = simd_prefix_exclusive_sum(active ? 1u : 0u);
                uint n_act = simd_sum(active ? 1u : 0u);
                if (active) {
                    sm_act[pos] = tid;
                    sm_w[pos] = wn;
                }
                if (tid == 0u) {
                    bool row_nan = any_nan || (!ok && (has_gm || any_all_neginf));
                    sm_meta[0] = n_act;
                    sm_meta[1] = row_nan ? 2u : (ok ? 1u : 0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint n_act = sm_meta[0];
            uint status = sm_meta[1];
            bool fast_f2 = ((D & 1u) == 0u) && ((ulong(part_o) & 7ul) == 0ul);
            if (fast_f2) {
                if (tid * 2u < D) {
                    uint d0 = tid * 2u;
                    float2 acc = float2(0.0f);
                    if (status == 1u) {
                        uint ai = 0u;
                        for (; ai + 3u < n_act; ai += 4u) {
                            uint s0 = sm_act[ai + 0u];
                            uint s1 = sm_act[ai + 1u];
                            uint s2 = sm_act[ai + 2u];
                            uint s3 = sm_act[ai + 3u];
                            float w0 = sm_w[ai + 0u];
                            float w1 = sm_w[ai + 1u];
                            float w2 = sm_w[ai + 2u];
                            float w3 = sm_w[ai + 3u];
                            float2 ov0 = *reinterpret_cast<const device float2 *>(part_o + (base_slot + s0) * D + d0);
                            float2 ov1 = *reinterpret_cast<const device float2 *>(part_o + (base_slot + s1) * D + d0);
                            float2 ov2 = *reinterpret_cast<const device float2 *>(part_o + (base_slot + s2) * D + d0);
                            float2 ov3 = *reinterpret_cast<const device float2 *>(part_o + (base_slot + s3) * D + d0);
                            acc = fma(ov3, float2(w3), fma(ov2, float2(w2), fma(ov1, float2(w1), fma(ov0, float2(w0), acc))));
                        }
                        for (; ai < n_act; ai++) {
                            uint s = sm_act[ai];
                            float w = sm_w[ai];
                            float2 ov = *reinterpret_cast<const device float2 *>(part_o + (base_slot + s) * D + d0);
                            acc = fma(ov, float2(w), acc);
                        }
                    }
                    T v0 = (status == 2u) ? T(NAN) : ((status == 1u) ? T(acc.x) : T(zero_on_empty ? 0.0f : NAN));
                    T v1 = (status == 2u) ? T(NAN) : ((status == 1u) ? T(acc.y) : T(zero_on_empty ? 0.0f : NAN));
                    if (has_gate) {
                        v0 = dfm_apply_attn_gate<T>(v0, gate[out_base + d0], gate_native);
                        v1 = dfm_apply_attn_gate<T>(v1, gate[out_base + d0 + 1u], gate_native);
                    }
                    out[out_base + d0] = v0;
                    out[out_base + d0 + 1u] = v1;
                }
                return;
            }
            for (uint d = tid; d < D; d += 128u) {
                float acc = 0.0f;
                if (status == 1u) {
                    for (uint ai = 0u; ai < n_act; ai++) {
                        uint s = sm_act[ai];
                        acc = fma(part_o[(base_slot + s) * D + d], sm_w[ai], acc);
                    }
                }
                T val = (status == 2u) ? T(NAN) : ((status == 1u) ? T(acc) : T(zero_on_empty ? 0.0f : NAN));
                if (has_gate) {
                    val = dfm_apply_attn_gate<T>(val, gate[out_base + d], gate_native);
                }
                out[out_base + d] = val;
            }
            return;
        }
    }

    for (uint d = tid; d < D; d += 128u) {
        bool any_nan = false;
        bool any_valid = false;
        float acc_m = -INFINITY;
        float acc_l = 0.0f;
        float acc = 0.0f;

        for (uint s = 0u; s < num_splits; s++) {
            float sl = part_ml[(base_slot + s) * 2ul + 1ul];
            float sm = part_ml[(base_slot + s) * 2ul];
            if (isnan(sl) || (sl > 0.0f && isnan(sm))) {
                any_nan = true;
                break;
            }
            if (sl < 0.0f) {
                any_valid = true;
                acc += part_o[(base_slot + s) * D + d] * 0.0f;
                continue;
            }
            /* Skip zero-mass splits completely so -INF - (-INF) = NaN never occurs. */
            if (sl > 0.0f) {
                any_valid = true;
                float ov = part_o[(base_slot + s) * D + d];
                if (acc_l == 0.0f) {
                    acc_m = sm;
                    acc_l = sl;
                    acc = fma(acc, 0.0f, ov);
                } else {
                    float m_new = max(acc_m, sm);
                    float a_s = acc_l * exp2((acc_m - m_new) * DFM_LOG2E);
                    float b_s = sl * exp2((sm - m_new) * DFM_LOG2E);
                    float l_new = a_s + b_s;
                    if (l_new > 0.0f) {
                        float wa, wb;
                        if (b_s <= a_s) {
                            wb = b_s / l_new;
                            wa = 1.0f - wb;
                        } else {
                            wa = a_s / l_new;
                            wb = 1.0f - wa;
                        }
                        acc = dfm_convex_blend_f32(acc, wa, ov, wb);
                    }
                    acc_m = m_new;
                    acc_l = l_new;
                }
            }
        }

        T val;
        if (any_nan) {
            val = T(NAN);
        } else if (acc_l > 0.0f && isfinite(acc_l)) {
            val = T(acc);
        } else if (any_valid) {
            val = T(NAN);
        } else {
            val = T(zero_on_empty ? 0.0f : NAN);
        }
        if (has_gate) {
            val = dfm_apply_attn_gate<T>(val, gate[out_base + d], gate_native);
        }
        out[out_base + d] = val;
    }
}

#define DEFINE_FLASH_DECODE_GQA(SFX, T)                                                   \
kernel void dfm_m4_flash_decode_gqa_##SFX(                                                \
    const device T *Q [[buffer(0)]],                                                      \
    const device T *K [[buffer(1)]],                                                      \
    const device T *V [[buffer(2)]],                                                      \
    const device uchar *pos_buf [[buffer(3)]],                                            \
    const device uchar *sel_or_mask [[buffer(4)]],                                        \
    const device T *gate [[buffer(5)]],                                                   \
    device float *part_o [[buffer(6)]],                                                   \
    device float *part_ml [[buffer(7)]],                                                  \
    device T *out_d [[buffer(8)]],                                                        \
    constant FlashDecodeGqaParams &p [[buffer(9)]],                                       \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_flash_decode_gqa_impl<T>(                                                         \
        Q, K, V, pos_buf, sel_or_mask, gate, part_o, part_ml, out_d, p,                   \
        tgid, tid, sid, lid                                                               \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_flash_decode_gqa_combine_##SFX(                                        \
    const device float *part_o [[buffer(0)]],                                             \
    const device float *part_ml [[buffer(1)]],                                            \
    const device T *gate [[buffer(2)]],                                                   \
    device T *out [[buffer(3)]],                                                          \
    constant FlashDecodeGqaParams &p [[buffer(4)]],                                       \
    uint row_id [[threadgroup_position_in_grid]],                                         \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    threadgroup float sm_w[32];                                                           \
    threadgroup uint sm_act[32];                                                          \
    threadgroup uint sm_meta[2];                                                          \
    dfm_flash_decode_gqa_combine_impl<T>(                                                 \
        part_o, part_ml, gate, out, p, sm_w, sm_act, sm_meta, row_id, tid                 \
    );                                                                                    \
}

DEFINE_FLASH_DECODE_GQA(bf16, bfloat)
DEFINE_FLASH_DECODE_GQA(f16,  half)
DEFINE_FLASH_DECODE_GQA(f32,  float)

/* =========================================================================
 * In-Place Alias-Safe KV Cache Path Compaction (accept_len <= max_tree <= 32)
 * ========================================================================= */

template <typename T>
static inline void dfm_kv_compact_path_impl(
    const device uchar *pos_buf,
    const device uchar *path_buf,
    const device uchar *len_buf,
    device T *k_cache,
    device T *v_cache,
    constant KvCompactPathParams &p,
    threadgroup uint *sm_src_t,
    threadgroup uint *sm_dst_t,
    threadgroup uint *sm_n_moves,
    threadgroup T *sm_vals,
    uint3 tgid,
    uint tid
) {
    uint B = p.B;
    uint H_kv = p.H_kv;
    uint C = p.capacity;
    uint D = p.D;
    uint max_tree = p.max_tree;
    uint fl = p.flags;
    bool kv_bshd = (fl & (1u << 0)) != 0u;
    bool has_v = (fl & (1u << 1)) != 0u;
    bool has_pos_buf = (fl & (1u << 2)) != 0u;
    bool pos_is_s32 = (fl & (1u << 3)) != 0u;
    bool has_len_buf = (fl & (1u << 4)) != 0u;
    bool len_is_s32 = (fl & (1u << 5)) != 0u;
    bool path_is_u32 = (fl & (1u << 6)) != 0u;
    bool path_is_s64 = (fl & (1u << 7)) != 0u;

    uint bh = B * H_kv;
    uint gy = tgid.y;
    bool is_v = (gy >= bh);
    if (is_v && !has_v) return;
    uint row = is_v ? (gy - bh) : gy;
    if (row >= bh) return;
    uint b = row / H_kv;
    uint h = row % H_kv;
    uint d = tgid.x * 128u + tid;

    if (tid < 32u) {
        long base_pos = has_pos_buf
            ? (pos_is_s32 ? long(*reinterpret_cast<const device int *>(pos_buf))
                          : *reinterpret_cast<const device long *>(pos_buf))
            : long(p.pos_static);
        long acc_raw = has_len_buf
            ? (len_is_s32 ? long(*reinterpret_cast<const device int *>(len_buf))
                          : *reinterpret_cast<const device long *>(len_buf))
            : long(p.accept_static);
        uint accept_len = (acc_raw <= 0) ? 0u : uint(min(acc_raw, long(max_tree)));
        long c_lim = long(C);
        bool mv = false;
        uint st = 0u;
        uint dt = 0u;
        if (tid < accept_len && base_pos >= 0 && base_pos < c_lim) {
            long dst_l = base_pos + long(tid);
            long idx_l = 0;
            bool idx_ok = true;
            if (path_is_u32) {
                idx_l = long(reinterpret_cast<const device uint *>(path_buf)[tid]);
            } else if (path_is_s64) {
                idx_l = reinterpret_cast<const device long *>(path_buf)[tid];
                if (idx_l < 0) idx_ok = false;
            } else {
                int raw_s = reinterpret_cast<const device int *>(path_buf)[tid];
                if (raw_s < 0) idx_ok = false;
                idx_l = long(raw_s);
            }
            if (idx_ok && dst_l < c_lim && idx_l < long(max_tree)) {
                long src_l = base_pos + idx_l;
                if (src_l < c_lim) {
                    st = uint(src_l);
                    dt = uint(dst_l);
                    mv = (st != dt);
                }
            }
        }
        uint mv_u = mv ? 1u : 0u;
        uint dst_k = simd_prefix_exclusive_sum(mv_u);
        uint total_m = simd_sum(mv_u);
        if (mv) {
            sm_src_t[dst_k] = st;
            sm_dst_t[dst_k] = dt;
        }
        if (tid == 0u) {
            sm_n_moves[0] = total_m;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_moves = sm_n_moves[0];
    if (n_moves == 0u || d >= D) return;

    device T *cache = is_v ? v_cache : k_cache;
    ulong base_off;
    ulong t_stride;
    if (kv_bshd) {
        base_off = (ulong(b) * C * H_kv + ulong(h)) * D + ulong(d);
        t_stride = ulong(H_kv) * D;
    } else {
        base_off = (ulong(b) * H_kv + h) * C * D + ulong(d);
        t_stride = ulong(D);
    }

    /* Buffer every moved source before writing any destination so arbitrary permutations are safe. */
    for (uint k = 0u; k < n_moves; k++) {
        sm_vals[k * 128u + tid] = cache[base_off + ulong(sm_src_t[k]) * t_stride];
    }
    /* Each thread exclusively owns column (is_v, b, h, d), so no extra barrier is needed. */
    for (uint k = 0u; k < n_moves; k++) {
        cache[base_off + ulong(sm_dst_t[k]) * t_stride] = sm_vals[k * 128u + tid];
    }
}

#define DEFINE_KV_COMPACT_PATH(SFX, T)                                                    \
kernel void dfm_m4_kv_compact_path_##SFX(                                                 \
    const device uchar *pos_buf [[buffer(0)]],                                            \
    const device uchar *path_buf [[buffer(1)]],                                           \
    const device uchar *len_buf [[buffer(2)]],                                            \
    device T *k_cache [[buffer(3)]],                                                      \
    device T *v_cache [[buffer(4)]],                                                      \
    constant KvCompactPathParams &p [[buffer(5)]],                                        \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    threadgroup uint sm_src_t[32];                                                        \
    threadgroup uint sm_dst_t[32];                                                        \
    threadgroup uint sm_n_moves[1];                                                       \
    threadgroup T sm_vals[32 * 128];                                                      \
    dfm_kv_compact_path_impl<T>(                                                          \
        pos_buf, path_buf, len_buf, k_cache, v_cache, p,                                  \
        sm_src_t, sm_dst_t, sm_n_moves, sm_vals, tgid, tid                                \
    );                                                                                    \
}

DEFINE_KV_COMPACT_PATH(bf16, bfloat)
DEFINE_KV_COMPACT_PATH(f16,  half)
DEFINE_KV_COMPACT_PATH(f32,  float)
