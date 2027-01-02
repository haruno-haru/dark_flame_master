#include "dfm_m4_common.h"

/* =========================================================================
 * 16 KiB Apple Silicon Page-Table Prefault & Q2_g64_mse lm_head Shortlist
 *
 * Kernels:
 *   - dfm_m4_prefault_pages
 *   - dfm_m4_q{6,4}g64_to_q2g64_mse_{bf16,f16}
 *   - dfm_m4_q2_g64_pass1_top2_{bf16,f16}
 *   - dfm_m4_q2_pass2_rerank_w{6,4}g64_{bf16,f16}
 * ========================================================================= */

__attribute__((always_inline)) static inline float4 dfm_q2_unpack_4(uint v) {
    return float4(
        float(v & 3u),
        float((v >> 2) & 3u),
        float((v >> 4) & 3u),
        float((v >> 6) & 3u)
    );
}

__attribute__((always_inline)) static inline float dfm_q2_mse_alpha(uint a) {
    switch (a) {
        case 0u: return 1.00f;
        case 1u: return 0.92f;
        case 2u: return 0.84f;
        case 3u: return 0.76f;
        case 4u: return 0.68f;
        case 5u: return 0.60f;
        default: return 0.52f;
    }
}

__attribute__((always_inline)) static inline void dfm_q2_unpack_64_w6(
    const device uint *wp,
    float sc,
    float bi,
    threadgroup float tg_vals[64][64],
    uint tid
) {
    #pragma unroll
    for (uint b = 0u; b < 4u; b++) {
        uint v0, v1, v2, v3;
        dfm_split_3words_to_4x24(wp[b * 3u + 0u], wp[b * 3u + 1u], wp[b * 3u + 2u], v0, v1, v2, v3);
        float4 f0 = fma(dfm_unpack_w6_4(v0), sc, bi);
        float4 f1 = fma(dfm_unpack_w6_4(v1), sc, bi);
        float4 f2 = fma(dfm_unpack_w6_4(v2), sc, bi);
        float4 f3 = fma(dfm_unpack_w6_4(v3), sc, bi);
        uint base = b * 16u;
        tg_vals[base +  0u][tid] = f0.x; tg_vals[base +  1u][tid] = f0.y;
        tg_vals[base +  2u][tid] = f0.z; tg_vals[base +  3u][tid] = f0.w;
        tg_vals[base +  4u][tid] = f1.x; tg_vals[base +  5u][tid] = f1.y;
        tg_vals[base +  6u][tid] = f1.z; tg_vals[base +  7u][tid] = f1.w;
        tg_vals[base +  8u][tid] = f2.x; tg_vals[base +  9u][tid] = f2.y;
        tg_vals[base + 10u][tid] = f2.z; tg_vals[base + 11u][tid] = f2.w;
        tg_vals[base + 12u][tid] = f3.x; tg_vals[base + 13u][tid] = f3.y;
        tg_vals[base + 14u][tid] = f3.z; tg_vals[base + 15u][tid] = f3.w;
    }
}

__attribute__((always_inline)) static inline void dfm_q2_unpack_64_w4(
    const device uint *wp,
    float sc,
    float bi,
    threadgroup float tg_vals[64][64],
    uint tid
) {
    #pragma unroll
    for (uint w_i = 0u; w_i < 8u; w_i++) {
        uint word = wp[w_i];
        ushort lo = ushort(word);
        ushort hi = ushort(word >> 16);
        float4 f0 = fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi);
        float4 f1 = fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi);
        uint base = w_i * 8u;
        tg_vals[base + 0u][tid] = f0.x; tg_vals[base + 1u][tid] = f0.y;
        tg_vals[base + 2u][tid] = f0.z; tg_vals[base + 3u][tid] = f0.w;
        tg_vals[base + 4u][tid] = f1.x; tg_vals[base + 5u][tid] = f1.y;
        tg_vals[base + 6u][tid] = f1.z; tg_vals[base + 7u][tid] = f1.w;
    }
}

__attribute__((always_inline)) static inline uint dfm_q2_pack_16(
    threadgroup float tg_vals[64][64],
    uint off,
    uint tid,
    float bi2,
    float inv_sc2
) {
    uint word = 0u;
    for (uint i = 0u; i < 16u; i++) {
        uint q = uint(clamp(rint((tg_vals[off + i][tid] - bi2) * inv_sc2), 0.0f, 3.0f));
        word |= (q << (2u * i));
    }
    return word;
}

template <typename T, uint SRC_BITS>
__attribute__((always_inline)) static inline void dfm_qmm_to_q2g64_mse_impl(
    const device uint *w_src,
    const device T *s_src,
    const device T *b_src,
    device uint4 *w2_out,
    device half2 *sb2_out,
    constant Q2ShortlistParams &p,
    threadgroup float tg_vals[64][64],
    uint tgid_x,
    uint tid,
    uint sid,
    uint lid
) {
    uint r = tgid_x * 2u + sid;
    if (r >= p.N) return;

    uint K = p.K;
    uint num_groups = K >> 6;
    uint k_words = (SRC_BITS == 6u) ? ((K * 6u) >> 5) : (K >> 3);
    uint group_words = (SRC_BITS == 6u) ? 12u : 8u;

    const device uint *w_row = w_src + ulong(r) * ulong(k_words);
    const device T *s_row = s_src + ulong(r) * ulong(num_groups);
    const device T *b_row = b_src + ulong(r) * ulong(num_groups);
    ulong out_row = ulong(r) * ulong(num_groups);

    for (uint g = lid; g < num_groups; g += 32u) {
        float sc_src = float(s_row[g]);
        float bi_src = float(b_row[g]);
        const device uint *wp = w_row + ulong(g) * ulong(group_words);

        if constexpr (SRC_BITS == 6u) {
            dfm_q2_unpack_64_w6(wp, sc_src, bi_src, tg_vals, tid);
        } else {
            dfm_q2_unpack_64_w4(wp, sc_src, bi_src, tg_vals, tid);
        }

        float w0 = tg_vals[0u][tid];
        float wmin = w0;
        float wmax = w0;
        float mean = w0;
        for (uint i = 1u; i < 64u; i++) {
            float v = tg_vals[i][tid];
            wmin = min(wmin, v);
            wmax = max(wmax, v);
            mean += v;
        }
        mean *= (1.0f / 64.0f);

        float best_err = INFINITY;
        float best_sc = (wmax - wmin) * (1.0f / 3.0f);
        float best_bi = wmin;

        float mid = 0.5f * (wmin + wmax);
        float half_span = 0.5f * (wmax - wmin);

        for (uint a = 0u; a < 7u; a++) {
            float alpha = dfm_q2_mse_alpha(a);
            for (uint c_mode = 0u; c_mode < 2u; c_mode++) {
                float center = (c_mode == 0u) ? mid : mean;
                float lo = center - alpha * half_span;
                float hi = center + alpha * half_span;
                float sc = (hi - lo) * (1.0f / 3.0f);
                float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                float err = 0.0f;
                for (uint i = 0u; i < 64u; i++) {
                    float v = tg_vals[i][tid];
                    float q = clamp(rint((v - lo) * inv_sc), 0.0f, 3.0f);
                    float d = v - fma(q, sc, lo);
                    err = fma(d, d, err);
                }
                if (err < best_err) {
                    best_err = err;
                    best_sc = sc;
                    best_bi = lo;
                }
            }
        }

        /* 1-step closed-form LSQ refinement of (scale, bias) */
        float inv_best = (best_sc > 0.0f) ? (1.0f / best_sc) : 0.0f;
        float sq = 0.0f, sq2 = 0.0f, sw = 0.0f, sqw = 0.0f;
        for (uint i = 0u; i < 64u; i++) {
            float v = tg_vals[i][tid];
            float q = clamp(rint((v - best_bi) * inv_best), 0.0f, 3.0f);
            sq += q;
            sq2 = fma(q, q, sq2);
            sw += v;
            sqw = fma(q, v, sqw);
        }
        float det = 64.0f * sq2 - sq * sq;
        if (det > 1e-8f) {
            float inv_det = 1.0f / det;
            float ref_sc = (64.0f * sqw - sq * sw) * inv_det;
            float ref_bi = (sq2 * sw - sq * sqw) * inv_det;
            if (ref_sc >= 0.0f && isfinite(ref_sc) && isfinite(ref_bi)) {
                best_sc = ref_sc;
                best_bi = ref_bi;
            }
        }

        half h_sc = half(best_sc);
        half h_bi = half(best_bi);
        float sc2 = float(h_sc);
        float bi2 = float(h_bi);
        float inv_sc2 = (sc2 > 0.0f) ? (1.0f / sc2) : 0.0f;

        uint4 packed;
        packed.x = dfm_q2_pack_16(tg_vals,  0u, tid, bi2, inv_sc2);
        packed.y = dfm_q2_pack_16(tg_vals, 16u, tid, bi2, inv_sc2);
        packed.z = dfm_q2_pack_16(tg_vals, 32u, tid, bi2, inv_sc2);
        packed.w = dfm_q2_pack_16(tg_vals, 48u, tid, bi2, inv_sc2);

        ulong out_idx = out_row + ulong(g);
        w2_out[out_idx] = packed;
        sb2_out[out_idx] = half2(h_sc, h_bi);
    }
}

template <typename T>
__attribute__((always_inline)) static inline float dfm_q2_dot_64(
    uint4 qw,
    const device vec<T, 4> *x4_g
) {
    float4 a = float4(0.0f);
    uint w = qw.x;
    a = fma(float4(x4_g[ 0]), dfm_q2_unpack_4(w), a);
    a = fma(float4(x4_g[ 1]), dfm_q2_unpack_4(w >> 8), a);
    a = fma(float4(x4_g[ 2]), dfm_q2_unpack_4(w >> 16), a);
    a = fma(float4(x4_g[ 3]), dfm_q2_unpack_4(w >> 24), a);
    w = qw.y;
    a = fma(float4(x4_g[ 4]), dfm_q2_unpack_4(w), a);
    a = fma(float4(x4_g[ 5]), dfm_q2_unpack_4(w >> 8), a);
    a = fma(float4(x4_g[ 6]), dfm_q2_unpack_4(w >> 16), a);
    a = fma(float4(x4_g[ 7]), dfm_q2_unpack_4(w >> 24), a);
    w = qw.z;
    a = fma(float4(x4_g[ 8]), dfm_q2_unpack_4(w), a);
    a = fma(float4(x4_g[ 9]), dfm_q2_unpack_4(w >> 8), a);
    a = fma(float4(x4_g[10]), dfm_q2_unpack_4(w >> 16), a);
    a = fma(float4(x4_g[11]), dfm_q2_unpack_4(w >> 24), a);
    w = qw.w;
    a = fma(float4(x4_g[12]), dfm_q2_unpack_4(w), a);
    a = fma(float4(x4_g[13]), dfm_q2_unpack_4(w >> 8), a);
    a = fma(float4(x4_g[14]), dfm_q2_unpack_4(w >> 16), a);
    a = fma(float4(x4_g[15]), dfm_q2_unpack_4(w >> 24), a);
    return (a.x + a.y) + (a.z + a.w);
}

__attribute__((always_inline)) static inline void dfm_q2_update_top2(
    float val,
    uint row,
    thread float &v0,
    thread uint &i0,
    thread float &v1,
    thread uint &i1,
    thread bool &bad
) {
    if (!isfinite(val)) {
        bad = true;
        return;
    }
    if (bad) return;
    if (val > v0) {
        v1 = v0;
        i1 = i0;
        v0 = val;
        i0 = row;
    } else if (val > v1) {
        v1 = val;
        i1 = row;
    }
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_q2_g64_pass1_top2_impl(
    const device T *x,
    const device uint4 *w2,
    const device half2 *sb2,
    device float *cand_val,
    device uint *cand_idx,
    constant Q2ShortlistParams &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
    uint N = p.N;
    uint num_groups = p.K >> 6;
    uint tg_row_span = 4u * p.rows_per_sg;
    ulong tg_base = ulong(tgid_x) * ulong(tg_row_span);
    ulong r_end_ul = min(tg_base + ulong(tg_row_span), ulong(N));
    uint r_end = uint(r_end_ul);
    uint r_base = (tg_base + ulong(sid) < r_end_ul) ? uint(tg_base + ulong(sid)) : r_end;

    float v0 = -INFINITY;
    float v1 = -INFINITY;
    uint i0 = N;
    uint i1 = N;
    bool bad = false;

    if (num_groups <= 32u) {
        float x_sum = 0.0f;
        const device Vec4 *x4_g = x4 + ulong(lid) * 16ul;
        if (lid < num_groups) {
            float4 xs = float4(0.0f);
            #pragma unroll
            for (uint i = 0u; i < 16u; i++) {
                xs += float4(x4_g[i]);
            }
            x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        }
        for (uint r = r_base; r < r_end; r += 4u) {
            float gval = 0.0f;
            if (lid < num_groups) {
                ulong idx = ulong(r) * ulong(num_groups) + ulong(lid);
                uint4 qw = w2[idx];
                half2 sb = sb2[idx];
                float dot_q = dfm_q2_dot_64<T>(qw, x4_g);
                gval = fma(dot_q, float(sb.x), x_sum * float(sb.y));
            }
            float score = simd_sum(gval);
            if (lid == 0u) {
                dfm_q2_update_top2(score, r, v0, i0, v1, i1, bad);
            }
        }
    } else {
        for (uint r = r_base; r < r_end; r += 4u) {
            float gsum = 0.0f;
            ulong row_base = ulong(r) * ulong(num_groups);
            for (uint g = lid; g < num_groups; g += 32u) {
                const device Vec4 *x4_g = x4 + ulong(g) * 16ul;
                float4 xs = float4(0.0f);
                #pragma unroll
                for (uint i = 0u; i < 16u; i++) {
                    xs += float4(x4_g[i]);
                }
                float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
                ulong idx = row_base + ulong(g);
                uint4 qw = w2[idx];
                half2 sb = sb2[idx];
                float dot_q = dfm_q2_dot_64<T>(qw, x4_g);
                gsum += fma(dot_q, float(sb.x), x_sum * float(sb.y));
            }
            float score = simd_sum(gsum);
            if (lid == 0u) {
                dfm_q2_update_top2(score, r, v0, i0, v1, i1, bad);
            }
        }
    }

    if (lid == 0u) {
        ulong out_base = (ulong(tgid_x) * 4ul + ulong(sid)) * 2ul;
        cand_val[out_base + 0ul] = bad ? NAN : v0;
        cand_idx[out_base + 0ul] = bad ? 0xFFFFFFFFu : i0;
        cand_val[out_base + 1ul] = v1;
        cand_idx[out_base + 1ul] = i1;
    }
}

__attribute__((always_inline)) static inline uint dfm_q2_float_to_order_key(float v) {
    uint bits = as_type<uint>(v);
    uint mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__attribute__((always_inline)) static inline void dfm_q2_radix_prefix_2048(
    threadgroup atomic_uint hist[2048],
    threadgroup uint tg_prefix[2048],
    threadgroup uint sg_sums[8],
    uint sid,
    uint lid
) {
    uint base = sid * 256u + lid * 8u;
    uint c0 = atomic_load_explicit(&hist[base + 0u], memory_order_relaxed);
    uint c1 = c0 + atomic_load_explicit(&hist[base + 1u], memory_order_relaxed);
    uint c2 = c1 + atomic_load_explicit(&hist[base + 2u], memory_order_relaxed);
    uint c3 = c2 + atomic_load_explicit(&hist[base + 3u], memory_order_relaxed);
    uint c4 = c3 + atomic_load_explicit(&hist[base + 4u], memory_order_relaxed);
    uint c5 = c4 + atomic_load_explicit(&hist[base + 5u], memory_order_relaxed);
    uint c6 = c5 + atomic_load_explicit(&hist[base + 6u], memory_order_relaxed);
    uint c7 = c6 + atomic_load_explicit(&hist[base + 7u], memory_order_relaxed);
    uint sg_inc = simd_prefix_inclusive_sum(c7);
    uint lane_excl = sg_inc - c7;
    tg_prefix[base + 0u] = lane_excl + c0;
    tg_prefix[base + 1u] = lane_excl + c1;
    tg_prefix[base + 2u] = lane_excl + c2;
    tg_prefix[base + 3u] = lane_excl + c3;
    tg_prefix[base + 4u] = lane_excl + c4;
    tg_prefix[base + 5u] = lane_excl + c5;
    tg_prefix[base + 6u] = lane_excl + c6;
    tg_prefix[base + 7u] = lane_excl + c7;
    if (lid == 31u) {
        sg_sums[sid] = sg_inc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sid == 0u) {
        uint v = (lid < 8u) ? sg_sums[lid] : 0u;
        uint excl = simd_prefix_exclusive_sum(v);
        if (lid < 8u) sg_sums[lid] = excl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_off = sg_sums[sid];
    tg_prefix[base + 0u] += sg_off;
    tg_prefix[base + 1u] += sg_off;
    tg_prefix[base + 2u] += sg_off;
    tg_prefix[base + 3u] += sg_off;
    tg_prefix[base + 4u] += sg_off;
    tg_prefix[base + 5u] += sg_off;
    tg_prefix[base + 6u] += sg_off;
    tg_prefix[base + 7u] += sg_off;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

__attribute__((always_inline)) static inline void dfm_q2_emit_tok(
    device uchar *out_best_tok,
    uint tok,
    bool out_is_s64
) {
    if (out_is_s64) {
        reinterpret_cast<device long *>(out_best_tok)[0] = long(tok);
    } else {
        reinterpret_cast<device uint *>(out_best_tok)[0] = tok;
    }
}

struct DfmQ2Pass2Shared {
    atomic_uint hist[2048];
    uint tg_prefix[2048];
    uint sg_sums[8];
    uint tg_bad_flag;
    uint tg_thresh_bin;
    atomic_uint tg_gt_count;
    atomic_uint tg_eq_count;
    uint sel_rows[128];
    float exact_vals[128];
    float eq_vals[256];
    uint eq_rows[256];
};

template <typename T, uint SRC_BITS>
__attribute__((always_inline)) static inline void dfm_q2_pass2_rerank_impl(
    const device T *x,
    const device uint *w_orig,
    const device T *s_orig,
    const device T *b_orig,
    const device float *cand_val,
    const device uint *cand_idx,
    device uchar *out_best_tok,
    constant Q2ShortlistParams &p,
    threadgroup DfmQ2Pass2Shared &sh,
    uint tid,
    uint sid,
    uint lid
) {
    uint N = p.N;
    uint K = p.K;
    uint K_sel = p.top_k;
    uint num_cands = p.num_cands;
    bool out_is_s64 = (p.flags & 1u) != 0u;
    bool round_score = (p.flags & 2u) != 0u;

    for (uint b = tid; b < 2048u; b += 256u) {
        atomic_store_explicit(&sh.hist[b], 0u, memory_order_relaxed);
    }
    if (tid < 128u) {
        sh.sel_rows[tid] = N;
        sh.exact_vals[tid] = -INFINITY;
    }
    if (tid == 0u) {
        sh.tg_bad_flag = 0u;
        atomic_store_explicit(&sh.tg_gt_count, 0u, memory_order_relaxed);
        atomic_store_explicit(&sh.tg_eq_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Step 1: Fail-closed finiteness check on x[0..K-1] */
    bool local_bad = false;
    for (uint k = tid; k < K; k += 256u) {
        if (!isfinite(float(x[k]))) local_bad = true;
    }

    /* Step 2: 11-bit MSB histogram [31..21] of valid finite candidates */
    for (uint i = tid; i < num_cands; i += 256u) {
        uint row = cand_idx[i];
        float val = cand_val[i];
        if (row == 0xFFFFFFFFu || (!isfinite(val) && row < N)) {
            local_bad = true;
        } else if (row < N) {
            uint key = dfm_q2_float_to_order_key(val);
            uint bin = 2047u - (key >> 21);
            atomic_fetch_add_explicit(&sh.hist[bin], 1u, memory_order_relaxed);
        }
    }

    if (simd_any(local_bad) && lid == 0u) {
        sh.tg_bad_flag = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sh.tg_bad_flag != 0u) {
        if (tid == 0u) {
            dfm_q2_emit_tok(out_best_tok, N, out_is_s64);
        }
        return;
    }

    /* Step 3: Level-1 prefix sum over 2048 MSB bins */
    dfm_q2_radix_prefix_2048(sh.hist, sh.tg_prefix, sh.sg_sums, sid, lid);

    uint total_valid = sh.tg_prefix[2047u];
    if (total_valid == 0u) {
        if (tid == 0u) {
            dfm_q2_emit_tok(out_best_tok, N, out_is_s64);
        }
        return;
    }

    if (total_valid <= K_sel) {
        for (uint i = tid; i < num_cands; i += 256u) {
            uint row = cand_idx[i];
            if (row < N) {
                uint pos = atomic_fetch_add_explicit(&sh.tg_gt_count, 1u, memory_order_relaxed);
                if (pos < K_sel) sh.sel_rows[pos] = row;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0u) {
            uint lo = 0u, hi = 2047u;
            while (lo < hi) {
                uint mid = (lo + hi) >> 1;
                if (sh.tg_prefix[mid] >= K_sel) hi = mid;
                else lo = mid + 1u;
            }
            sh.tg_thresh_bin = lo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tb1 = sh.tg_thresh_bin;
        for (uint b = tid; b < 2048u; b += 256u) {
            atomic_store_explicit(&sh.hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < num_cands; i += 256u) {
            uint row = cand_idx[i];
            if (row < N) {
                uint key = dfm_q2_float_to_order_key(cand_val[i]);
                uint bin1 = 2047u - (key >> 21);
                if (bin1 < tb1) {
                    uint pos = atomic_fetch_add_explicit(&sh.tg_gt_count, 1u, memory_order_relaxed);
                    if (pos < K_sel) sh.sel_rows[pos] = row;
                } else if (bin1 == tb1) {
                    uint bin2 = 2047u - ((key >> 10) & 0x7FFu);
                    atomic_fetch_add_explicit(&sh.hist[bin2], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gt1 = min(atomic_load_explicit(&sh.tg_gt_count, memory_order_relaxed), K_sel);
        if (gt1 < K_sel) {
            uint need1 = K_sel - gt1;
            dfm_q2_radix_prefix_2048(sh.hist, sh.tg_prefix, sh.sg_sums, sid, lid);

            if (tid == 0u) {
                uint lo = 0u, hi = 2047u;
                while (lo < hi) {
                    uint mid = (lo + hi) >> 1;
                    if (sh.tg_prefix[mid] >= need1) hi = mid;
                    else lo = mid + 1u;
                }
                sh.tg_thresh_bin = lo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint tb2 = sh.tg_thresh_bin;
            for (uint i = tid; i < num_cands; i += 256u) {
                uint row = cand_idx[i];
                if (row < N) {
                    float val = cand_val[i];
                    uint key = dfm_q2_float_to_order_key(val);
                    uint bin1 = 2047u - (key >> 21);
                    if (bin1 == tb1) {
                        uint bin2 = 2047u - ((key >> 10) & 0x7FFu);
                        if (bin2 < tb2) {
                            uint pos = atomic_fetch_add_explicit(&sh.tg_gt_count, 1u, memory_order_relaxed);
                            if (pos < K_sel) sh.sel_rows[pos] = row;
                        } else if (bin2 == tb2) {
                            uint pos = atomic_fetch_add_explicit(&sh.tg_eq_count, 1u, memory_order_relaxed);
                            if (pos < 256u) {
                                sh.eq_vals[pos] = val;
                                sh.eq_rows[pos] = row;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint gt_n = min(atomic_load_explicit(&sh.tg_gt_count, memory_order_relaxed), K_sel);
                uint eq_n = min(atomic_load_explicit(&sh.tg_eq_count, memory_order_relaxed), 256u);
                uint need = K_sel - gt_n;
                for (uint s = 0u; s < need; s++) {
                    float best_v = -INFINITY;
                    uint best_j = 0xFFFFFFFFu;
                    for (uint j = 0u; j < eq_n; j++) {
                        float v = sh.eq_vals[j];
                        if (v > best_v ||
                            (v == best_v && best_j != 0xFFFFFFFFu && sh.eq_rows[j] < sh.eq_rows[best_j])) {
                            best_v = v;
                            best_j = j;
                        }
                    }
                    if (best_j != 0xFFFFFFFFu) {
                        sh.sel_rows[gt_n + s] = sh.eq_rows[best_j];
                        sh.eq_vals[best_j] = -INFINITY;
                    } else {
                        sh.sel_rows[gt_n + s] = N;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    /* Step 4: Bit-exact 6b_g64 or 4b_g64 rescore across 8 SGs */
    using Vec4 = vec<T, 4>;
    const device Vec4 *x4 = reinterpret_cast<const device Vec4 *>(x);
    uint k_blks = K >> 5;
    uint num_groups = K >> 6;
    uint k_words = (SRC_BITS == 6u) ? ((K * 6u) >> 5) : (K >> 3);

    for (uint c = sid; c < K_sel; c += 8u) {
        uint r = sh.sel_rows[c];
        if (r >= N) {
            if (lid == 0u) sh.exact_vals[c] = -INFINITY;
            continue;
        }
        const device uint *w_r = w_orig + ulong(r) * ulong(k_words);
        const device T *s_r = s_orig + ulong(r) * ulong(num_groups);
        const device T *b_r = b_orig + ulong(r) * ulong(num_groups);

        float4 acc4 = float4(0.0f);
        if constexpr (SRC_BITS == 6u) {
            for (uint q = lid; q < k_blks; q += 32u) {
                uint g = q >> 1;
                float sc = float(s_r[g]);
                float bi = float(b_r[g]);
                const device uint *wp = w_r + ulong(q) * 6ul;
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
                uint g = q >> 1;
                float sc = float(s_r[g]);
                float bi = float(b_r[g]);
                const device uint *wp = w_r + (ulong(q) << 2);
                uint4 wd = uint4(wp[0], wp[1], wp[2], wp[3]);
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
        }
        float score = simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
        if (lid == 0u) {
            sh.exact_vals[c] = score;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Step 5: Exact argmax with tie-break to smallest row index + fail-closed VOCAB sentinel */
    if (tid == 0u) {
        float best_v = -INFINITY;
        uint best_r = N;
        bool bad = false;
        for (uint c = 0u; c < K_sel; c++) {
            uint r = sh.sel_rows[c];
            if (r >= N) continue;
            float v = sh.exact_vals[c];
            if (!isfinite(v)) {
                bad = true;
                break;
            }
            float cmp_v = round_score ? float(T(v)) : v;
            if (!isfinite(cmp_v)) {
                bad = true;
                break;
            }
            if (cmp_v > best_v || (cmp_v == best_v && r < best_r)) {
                best_v = cmp_v;
                best_r = r;
            }
        }
        dfm_q2_emit_tok(out_best_tok, bad ? N : best_r, out_is_s64);
    }
}

/* =========================================================================
 * Public Kernel Entry Points (IDs 319..329)
 * ========================================================================= */

kernel void dfm_m4_prefault_pages(
    const device uchar *buf [[buffer(0)]],
    device uint *sink [[buffer(1)]],
    constant PrefaultPagesParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]]
) {
    uint acc = 0u;
    ulong np = p.num_pages;
    for (ulong pg = ulong(gid); pg < np; pg += ulong(gsz)) {
        acc ^= uint(buf[pg * 16384ul]);
    }
    acc = simd_xor(acc);
    if (gid == 0u) {
        sink[0] = acc;
    }
}

kernel void dfm_m4_q6g64_to_q2g64_mse_bf16(
    const device uint *w_src [[buffer(0)]],
    const device bfloat *s_src [[buffer(1)]],
    const device bfloat *b_src [[buffer(2)]],
    device uint4 *w2_out [[buffer(3)]],
    device half2 *sb2_out [[buffer(4)]],
    constant Q2ShortlistParams &p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_vals[64][64];
    dfm_qmm_to_q2g64_mse_impl<bfloat, 6u>(w_src, s_src, b_src, w2_out, sb2_out, p, tg_vals, tgid_x, tid, sid, lid);
}

kernel void dfm_m4_q6g64_to_q2g64_mse_f16(
    const device uint *w_src [[buffer(0)]],
    const device half *s_src [[buffer(1)]],
    const device half *b_src [[buffer(2)]],
    device uint4 *w2_out [[buffer(3)]],
    device half2 *sb2_out [[buffer(4)]],
    constant Q2ShortlistParams &p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_vals[64][64];
    dfm_qmm_to_q2g64_mse_impl<half, 6u>(w_src, s_src, b_src, w2_out, sb2_out, p, tg_vals, tgid_x, tid, sid, lid);
}

kernel void dfm_m4_q4g64_to_q2g64_mse_bf16(
    const device uint *w_src [[buffer(0)]],
    const device bfloat *s_src [[buffer(1)]],
    const device bfloat *b_src [[buffer(2)]],
    device uint4 *w2_out [[buffer(3)]],
    device half2 *sb2_out [[buffer(4)]],
    constant Q2ShortlistParams &p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_vals[64][64];
    dfm_qmm_to_q2g64_mse_impl<bfloat, 4u>(w_src, s_src, b_src, w2_out, sb2_out, p, tg_vals, tgid_x, tid, sid, lid);
}

kernel void dfm_m4_q4g64_to_q2g64_mse_f16(
    const device uint *w_src [[buffer(0)]],
    const device half *s_src [[buffer(1)]],
    const device half *b_src [[buffer(2)]],
    device uint4 *w2_out [[buffer(3)]],
    device half2 *sb2_out [[buffer(4)]],
    constant Q2ShortlistParams &p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_vals[64][64];
    dfm_qmm_to_q2g64_mse_impl<half, 4u>(w_src, s_src, b_src, w2_out, sb2_out, p, tg_vals, tgid_x, tid, sid, lid);
}

kernel void dfm_m4_q2_g64_pass1_top2_bf16(
    const device bfloat *x [[buffer(0)]],
    const device uint4 *w2 [[buffer(1)]],
    const device half2 *sb2 [[buffer(2)]],
    device float *cand_val [[buffer(3)]],
    device uint *cand_idx [[buffer(4)]],
    constant Q2ShortlistParams &p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    dfm_q2_g64_pass1_top2_impl<bfloat>(x, w2, sb2, cand_val, cand_idx, p, tgid_x, sid, lid);
}

kernel void dfm_m4_q2_g64_pass1_top2_f16(
    const device half *x [[buffer(0)]],
    const device uint4 *w2 [[buffer(1)]],
    const device half2 *sb2 [[buffer(2)]],
    device float *cand_val [[buffer(3)]],
    device uint *cand_idx [[buffer(4)]],
    constant Q2ShortlistParams &p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    dfm_q2_g64_pass1_top2_impl<half>(x, w2, sb2, cand_val, cand_idx, p, tgid_x, sid, lid);
}

kernel void dfm_m4_q2_pass2_rerank_w6g64_bf16(
    const device bfloat *x [[buffer(0)]],
    const device uint *w_orig [[buffer(1)]],
    const device bfloat *s_orig [[buffer(2)]],
    const device bfloat *b_orig [[buffer(3)]],
    const device float *cand_val [[buffer(4)]],
    const device uint *cand_idx [[buffer(5)]],
    device uchar *out_best_tok [[buffer(6)]],
    constant Q2ShortlistParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    threadgroup DfmQ2Pass2Shared sh;
    dfm_q2_pass2_rerank_impl<bfloat, 6u>(x, w_orig, s_orig, b_orig, cand_val, cand_idx, out_best_tok, p, sh, tid, sid, lid);
}

kernel void dfm_m4_q2_pass2_rerank_w6g64_f16(
    const device half *x [[buffer(0)]],
    const device uint *w_orig [[buffer(1)]],
    const device half *s_orig [[buffer(2)]],
    const device half *b_orig [[buffer(3)]],
    const device float *cand_val [[buffer(4)]],
    const device uint *cand_idx [[buffer(5)]],
    device uchar *out_best_tok [[buffer(6)]],
    constant Q2ShortlistParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    threadgroup DfmQ2Pass2Shared sh;
    dfm_q2_pass2_rerank_impl<half, 6u>(x, w_orig, s_orig, b_orig, cand_val, cand_idx, out_best_tok, p, sh, tid, sid, lid);
}

kernel void dfm_m4_q2_pass2_rerank_w4g64_bf16(
    const device bfloat *x [[buffer(0)]],
    const device uint *w_orig [[buffer(1)]],
    const device bfloat *s_orig [[buffer(2)]],
    const device bfloat *b_orig [[buffer(3)]],
    const device float *cand_val [[buffer(4)]],
    const device uint *cand_idx [[buffer(5)]],
    device uchar *out_best_tok [[buffer(6)]],
    constant Q2ShortlistParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    threadgroup DfmQ2Pass2Shared sh;
    dfm_q2_pass2_rerank_impl<bfloat, 4u>(x, w_orig, s_orig, b_orig, cand_val, cand_idx, out_best_tok, p, sh, tid, sid, lid);
}

kernel void dfm_m4_q2_pass2_rerank_w4g64_f16(
    const device half *x [[buffer(0)]],
    const device uint *w_orig [[buffer(1)]],
    const device half *s_orig [[buffer(2)]],
    const device half *b_orig [[buffer(3)]],
    const device float *cand_val [[buffer(4)]],
    const device uint *cand_idx [[buffer(5)]],
    device uchar *out_best_tok [[buffer(6)]],
    constant Q2ShortlistParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    threadgroup DfmQ2Pass2Shared sh;
    dfm_q2_pass2_rerank_impl<half, 4u>(x, w_orig, s_orig, b_orig, cand_val, cand_idx, out_best_tok, p, sh, tid, sid, lid);
}
