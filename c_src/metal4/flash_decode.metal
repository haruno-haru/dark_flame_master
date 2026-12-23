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

static inline float4 dfm_convex_blend_f32x4(float4 a, float wa, float4 b, float wb) {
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
