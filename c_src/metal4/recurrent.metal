#include "dfm_m4_common.h"

/* =========================================================================
 * Causal Depthwise 1D Convolution with Rolling In-Place State
 * ========================================================================= */

template <typename T>
static void dfm_causal_depthwise_conv1d_impl(
    const device T *x,
    const device T *weight,
    const device T *bias,
    const device uchar *mask,
    device T *state_rw,
    device T *y,
    constant Conv1dDwParams &p,
    uint gid
) {
    ulong total_ch = ulong(p.b) * ulong(p.c);
    if (ulong(gid) >= total_ch) return;

    uint b_idx = uint(ulong(gid) / ulong(p.c));
    uint c_idx = uint(ulong(gid) - ulong(b_idx) * ulong(p.c));

    uint T_len = p.t;
    uint C = p.c;
    uint K = p.ksz;
    uint dil = p.dil;
    uint S = p.state_rows;
    uint x_stride = (p.x_tok_stride == 0u) ? C : p.x_tok_stride;
    uint x_off = p.x_off;
    uint out_stride = (p.out_tok_stride == 0u) ? C : p.out_tok_stride;

    bool apply_silu = (p.flags & 1u) != 0u;
    bool has_bias = (p.flags & 2u) != 0u;
    bool has_mask = (p.flags & 4u) != 0u;
    bool round_conv = (p.flags & 8u) != 0u;

    float w_reg[8];
    ulong w_base = ulong(c_idx) * ulong(K);
    for (uint j = 0u; j < K; j++) {
        w_reg[j] = float(weight[w_base + ulong(j)]);
    }
    float b_val = has_bias ? float(bias[c_idx]) : 0.0f;

    ulong x_b_base = ulong(b_idx) * ulong(T_len) * ulong(x_stride) + ulong(x_off) + ulong(c_idx);
    ulong y_b_base = ulong(b_idx) * ulong(T_len) * ulong(out_stride) + ulong(c_idx);
    ulong st_b_base = ulong(b_idx) * ulong(S) * ulong(C) + ulong(c_idx);

    if (!has_mask) {
        /* Unmasked fast path: read immutable initial state_rw + x during tau loop, then roll state_rw. */
        for (uint tau = 0u; tau < T_len; tau++) {
            float acc = 0.0f;
            for (uint j = 0u; j < K; j++) {
                ulong pos = ulong(tau) + ulong(j) * ulong(dil);
                float xv;
                if (pos < ulong(S)) {
                    xv = float(state_rw[st_b_base + pos * ulong(C)]);
                } else {
                    ulong xt = pos - ulong(S);
                    xv = float(x[x_b_base + xt * ulong(x_stride)]);
                }
                acc = fma(xv, w_reg[j], acc);
            }
            if (has_bias) acc += b_val;
            if (apply_silu) {
                float v = round_conv ? float(T(acc)) : acc;
                acc = v / (1.0f + exp(-v));
            }
            y[y_b_base + ulong(tau) * ulong(out_stride)] = T(acc);
        }

        /* Roll state_rw in-place: new_state[s] = full[T_len + s]. Since T_len >= 1, T_len + s > s strictly. */
        for (uint s = 0u; s < S; s++) {
            ulong src_pos = ulong(T_len) + ulong(s);
            T val;
            if (src_pos < ulong(S)) {
                val = state_rw[st_b_base + src_pos * ulong(C)];
            } else {
                ulong xt = src_pos - ulong(S);
                val = x[x_b_base + xt * ulong(x_stride)];
            }
            state_rw[st_b_base + ulong(s) * ulong(C)] = val;
        }
        return;
    }

    /* Masked path: freeze rolling state on masked steps (mask == 0) and write zero output. */
    ulong mask_b_base = ulong(b_idx) * ulong(T_len);
    if (S <= 16u) {
        T ring[16];
        for (uint s = 0u; s < S; s++) {
            ring[s] = state_rw[st_b_base + ulong(s) * ulong(C)];
        }
        uint head = 0u;
        for (uint tau = 0u; tau < T_len; tau++) {
            if (mask[mask_b_base + ulong(tau)] != uchar(0)) {
                T x_cur = x[x_b_base + ulong(tau) * ulong(x_stride)];
                float acc = 0.0f;
                for (uint j = 0u; j + 1u < K; j++) {
                    uint ridx = head + j * dil;
                    if (ridx >= S) ridx -= S;
                    acc = fma(float(ring[ridx]), w_reg[j], acc);
                }
                acc = fma(float(x_cur), w_reg[K - 1u], acc);
                if (has_bias) acc += b_val;
                if (apply_silu) {
                    float v = round_conv ? float(T(acc)) : acc;
                    acc = v / (1.0f + exp(-v));
                }
                y[y_b_base + ulong(tau) * ulong(out_stride)] = T(acc);
                if (S > 0u) {
                    ring[head] = x_cur;
                    head = (head + 1u == S) ? 0u : (head + 1u);
                }
            } else {
                y[y_b_base + ulong(tau) * ulong(out_stride)] = T(0.0f);
            }
        }
        for (uint s = 0u; s < S; s++) {
            uint ridx = head + s;
            if (ridx >= S) ridx -= S;
            state_rw[st_b_base + ulong(s) * ulong(C)] = ring[ridx];
        }
        return;
    }

    for (uint tau = 0u; tau < T_len; tau++) {
        if (mask[mask_b_base + ulong(tau)] != uchar(0)) {
            T x_cur = x[x_b_base + ulong(tau) * ulong(x_stride)];
            float acc = 0.0f;
            for (uint j = 0u; j + 1u < K; j++) {
                float xv = float(state_rw[st_b_base + ulong(j * dil) * ulong(C)]);
                acc = fma(xv, w_reg[j], acc);
            }
            acc = fma(float(x_cur), w_reg[K - 1u], acc);
            if (has_bias) acc += b_val;
            if (apply_silu) {
                float v = round_conv ? float(T(acc)) : acc;
                acc = v / (1.0f + exp(-v));
            }
            y[y_b_base + ulong(tau) * ulong(out_stride)] = T(acc);
            for (uint s = 0u; s + 1u < S; s++) {
                state_rw[st_b_base + ulong(s) * ulong(C)] =
                    state_rw[st_b_base + ulong(s + 1u) * ulong(C)];
            }
            if (S > 0u) {
                state_rw[st_b_base + ulong(S - 1u) * ulong(C)] = x_cur;
            }
        } else {
            y[y_b_base + ulong(tau) * ulong(out_stride)] = T(0.0f);
        }
    }
}

#define DEFINE_CAUSAL_DEPTHWISE_CONV1D(SFX, T)                                            \
kernel void dfm_m4_causal_depthwise_conv1d_##SFX(                                         \
    const device T *x [[buffer(0)]],                                                      \
    const device T *weight [[buffer(1)]],                                                 \
    const device T *bias [[buffer(2)]],                                                   \
    const device uchar *mask [[buffer(3)]],                                               \
    device T *state_rw [[buffer(4)]],                                                     \
    device T *y [[buffer(5)]],                                                            \
    constant Conv1dDwParams &p [[buffer(6)]],                                             \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_causal_depthwise_conv1d_impl<T>(x, weight, bias, mask, state_rw, y, p, gid);      \
}

DEFINE_CAUSAL_DEPTHWISE_CONV1D(bf16, bfloat)
DEFINE_CAUSAL_DEPTHWISE_CONV1D(f16,  half)
DEFINE_CAUSAL_DEPTHWISE_CONV1D(f32,  float)

/* =========================================================================
 * Gated Delta Rule Linear Recurrence (Packed 8-Row/SG & General Paths)
 * ========================================================================= */

template <typename T>
static inline float dfm_gd_load_alog(
    const device uchar *a_log,
    uint hv_idx,
    bool decay_from_a,
    bool alog_is_f32
) {
    if (!decay_from_a) return 0.0f;
    return alog_is_f32
        ? reinterpret_cast<const device float *>(a_log)[hv_idx]
        : float(reinterpret_cast<const device T *>(a_log)[hv_idx]);
}

template <typename T>
static inline float dfm_gd_compute_g_pre(
    const device uchar *g_or_a,
    ulong idx,
    float alog_f,
    float dt_b,
    bool decay_from_a
) {
    if (!decay_from_a) {
        return reinterpret_cast<const device float *>(g_or_a)[idx];
    }
    T a_val = reinterpret_cast<const device T *>(g_or_a)[idx];
    float uf = float(T(float(a_val) + dt_b));
    if (isnan(uf) || isnan(alog_f)) return NAN;
    float log_sp;
    if (uf <= -18.0f) {
        log_sp = uf;
    } else if (uf >= 20.0f) {
        log_sp = log(uf);
    } else {
        float maxv = (uf > 0.0f) ? uf : 0.0f;
        float minv = (uf < 0.0f) ? uf : 0.0f;
        float e_diff = exp(minv - maxv);
        float u1 = 1.0f + e_diff;
        float log1p_e = (u1 == 1.0f) ? e_diff : (log(u1) * (e_diff / (u1 - 1.0f)));
        float sp_f = maxv + log1p_e;
        if (fabs(alog_f) <= 80.0f) {
            return exp(-exp(alog_f) * sp_f);
        }
        log_sp = log(sp_f);
    }
    return exp(-exp(alog_f + log_sp));
}

template <typename T>
static inline float dfm_gd_compute_beta(
    const device uchar *beta_or_b,
    ulong idx,
    bool beta_from_b,
    bool beta_is_f32
) {
    if (beta_is_f32) {
        return reinterpret_cast<const device float *>(beta_or_b)[idx];
    }
    T bv = reinterpret_cast<const device T *>(beta_or_b)[idx];
    if (!beta_from_b) {
        return float(bv);
    }
    float bf = float(bv);
    float en = exp(-fabs(bf));
    float sig = (bf >= 0.0f) ? (1.0f / (1.0f + en)) : (en / (1.0f + en));
    return float(T(sig));
}

template <typename T>
static void dfm_gated_delta_packed_impl(
    const device T *q,
    const device T *k,
    const device T *v,
    const device uchar *g_or_a,
    const device uchar *beta_or_b,
    const device uchar *a_log,
    const device T *dt_bias,
    const device uchar *mask,
    device float *state_rw,
    device T *y,
    constant GatedDeltaParams &p,
    uint2 tgid,
    uint sid,
    uint lid
) {
    (void)mask;
    uint n = tgid.y;
    ulong total_bhv = ulong(p.b) * ulong(p.hv);
    if (ulong(n) >= total_bhv) return;

    uint row_group = tgid.x * 2u + sid;
    uint Dv = p.dv;
    if (row_group >= (Dv >> 3)) return;

    uint b_idx = n / p.hv;
    uint hv_idx = n - b_idx * p.hv;
    uint hk_idx = hv_idx / (p.hv / p.hk);

    uint T_len = p.t;
    uint Hk = p.hk;
    uint Hv = p.hv;

    bool norm_qk = (p.flags & 1u) != 0u;
    bool decay_from_a = (p.flags & 2u) != 0u;
    bool beta_from_b = (p.flags & 4u) != 0u;
    bool beta_is_f32 = (p.flags & 8u) != 0u;
    bool alog_is_f32 = (p.flags & 16u) != 0u;

    uint row_in_sg = lid >> 2;
    uint lane_in_row = lid & 3u;
    uint dv_idx = row_group * 8u + row_in_sg;

    ulong qk_base = (ulong(b_idx) * ulong(T_len) * ulong(Hk) + ulong(hk_idx)) * 128ul
                    + ulong(lane_in_row * 32u);
    ulong qk_step = ulong(Hk) * 128ul;
    ulong vy_base = (ulong(b_idx) * ulong(T_len) * ulong(Hv) + ulong(hv_idx)) * ulong(Dv);
    ulong vy_step = ulong(Hv) * ulong(Dv);
    ulong gb_base = ulong(b_idx) * ulong(T_len) * ulong(Hv) + ulong(hv_idx);
    ulong gb_step = ulong(Hv);

    device float *st_ptr = state_rw + (ulong(n) * ulong(Dv) + ulong(dv_idx)) * 128ul
                           + ulong(lane_in_row * 32u);

    float state[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; i++) {
        state[i] = st_ptr[i];
    }

    const device T *q_p = q + qk_base;
    const device T *k_p = k + qk_base;
    const device T *v_p = v + vy_base;
    device T *y_p = y + vy_base;
    ulong gb_idx = gb_base;
    float alog_f = dfm_gd_load_alog<T>(a_log, hv_idx, decay_from_a, alog_is_f32);
    float dt_b = decay_from_a ? float(dt_bias[hv_idx]) : 0.0f;

    if (!norm_qk) {
        bool direct_gb = !decay_from_a && !beta_from_b;
        for (uint t = 0u; t < T_len; t++) {
            float gt;
            float bt;
            if (direct_gb) {
                gt = reinterpret_cast<const device float *>(g_or_a)[gb_idx];
                bt = beta_is_f32
                    ? reinterpret_cast<const device float *>(beta_or_b)[gb_idx]
                    : float(reinterpret_cast<const device T *>(beta_or_b)[gb_idx]);
            } else {
                gt = 0.0f;
                bt = 0.0f;
                if (lid == 0u) {
                    gt = dfm_gd_compute_g_pre<T>(g_or_a, gb_idx, alog_f, dt_b, decay_from_a);
                    bt = dfm_gd_compute_beta<T>(beta_or_b, gb_idx, beta_from_b, beta_is_f32);
                }
                gt = simd_broadcast(gt, 0);
                bt = simd_broadcast(bt, 0);
            }

            float part[8];
            #pragma unroll
            for (uint pb = 0u; pb < 8u; pb++) {
                float acc = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) {
                    uint e = pb * 4u + i;
                    state[e] *= gt;
                    acc = fma(state[e], float(k_p[e]), acc);
                }
                part[pb] = acc;
            }
            float kv_mem =
                ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);

            float delta = (float(v_p[dv_idx]) - kv_mem) * bt;

            #pragma unroll
            for (uint pb = 0u; pb < 8u; pb++) {
                float acc = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) {
                    uint e = pb * 4u + i;
                    state[e] = fma(float(k_p[e]), delta, state[e]);
                    acc = fma(state[e], float(q_p[e]), acc);
                }
                part[pb] = acc;
            }
            float out =
                ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
            out += simd_shuffle_xor(out, 1);
            out += simd_shuffle_xor(out, 2);
            if (lane_in_row == 0u) {
                y_p[dv_idx] = T(out);
            }

            q_p += qk_step;
            k_p += qk_step;
            v_p += vy_step;
            y_p += vy_step;
            gb_idx += gb_step;
        }
    } else {
        float qk_rms_eps = as_type<float>(p.qk_rms_eps_bits);
        float q_scale = as_type<float>(p.q_scale_bits);
        float k_scale = as_type<float>(p.k_scale_bits);
        constexpr float inv_dk = 1.0f / 128.0f;

        for (uint t = 0u; t < T_len; t++) {
            float gt = 0.0f;
            float bt = 0.0f;
            if (lid == 0u) {
                gt = dfm_gd_compute_g_pre<T>(g_or_a, gb_idx, alog_f, dt_b, decay_from_a);
                bt = dfm_gd_compute_beta<T>(beta_or_b, gb_idx, beta_from_b, beta_is_f32);
            }
            gt = simd_broadcast(gt, 0);
            bt = simd_broadcast(bt, 0);

            float k_sq = 0.0f;
            #pragma unroll
            for (uint e = 0u; e < 32u; e++) {
                float ke = float(k_p[e]);
                k_sq = fma(ke, ke, k_sq);
            }
            k_sq += simd_shuffle_xor(k_sq, 1);
            k_sq += simd_shuffle_xor(k_sq, 2);
            float k_inv_rms = rsqrt(k_sq * inv_dk + qk_rms_eps);

            float part[8];
            #pragma unroll
            for (uint pb = 0u; pb < 8u; pb++) {
                float acc = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) {
                    uint e = pb * 4u + i;
                    state[e] *= gt;
                    float ke = float(T(float(T(float(k_p[e]) * k_inv_rms)) * k_scale));
                    acc = fma(state[e], ke, acc);
                }
                part[pb] = acc;
            }
            float kv_mem =
                ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);

            float delta = (float(v_p[dv_idx]) - kv_mem) * bt;

            float q_sq = 0.0f;
            #pragma unroll
            for (uint e = 0u; e < 32u; e++) {
                float qe = float(q_p[e]);
                q_sq = fma(qe, qe, q_sq);
            }
            q_sq += simd_shuffle_xor(q_sq, 1);
            q_sq += simd_shuffle_xor(q_sq, 2);
            float q_inv_rms = rsqrt(q_sq * inv_dk + qk_rms_eps);

            #pragma unroll
            for (uint pb = 0u; pb < 8u; pb++) {
                float acc = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) {
                    uint e = pb * 4u + i;
                    float ke = float(T(float(T(float(k_p[e]) * k_inv_rms)) * k_scale));
                    float qe = float(T(float(T(float(q_p[e]) * q_inv_rms)) * q_scale));
                    state[e] = fma(ke, delta, state[e]);
                    acc = fma(state[e], qe, acc);
                }
                part[pb] = acc;
            }
            float out =
                ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
            out += simd_shuffle_xor(out, 1);
            out += simd_shuffle_xor(out, 2);
            if (lane_in_row == 0u) {
                y_p[dv_idx] = T(out);
            }

            q_p += qk_step;
            k_p += qk_step;
            v_p += vy_step;
            y_p += vy_step;
            gb_idx += gb_step;
        }
    }

    #pragma unroll
    for (uint i = 0u; i < 32u; i++) {
        st_ptr[i] = state[i];
    }
}

template <typename T>
static void dfm_gated_delta_step_impl(
    const device T *q,
    const device T *k,
    const device T *v,
    const device uchar *g_or_a,
    const device uchar *beta_or_b,
    const device uchar *a_log,
    const device T *dt_bias,
    const device uchar *mask,
    device float *state_rw,
    device T *y,
    constant GatedDeltaParams &p,
    uint2 tgid,
    uint sid,
    uint lid
) {
    uint n = tgid.y;
    ulong total_bhv = ulong(p.b) * ulong(p.hv);
    if (ulong(n) >= total_bhv) return;

    uint b_idx = n / p.hv;
    uint hv_idx = n - b_idx * p.hv;
    uint hk_idx = hv_idx / (p.hv / p.hk);

    uint T_len = p.t;
    uint Hk = p.hk;
    uint Hv = p.hv;
    uint Dk = p.dk;
    uint Dv = p.dv;

    bool norm_qk = (p.flags & 1u) != 0u;
    bool decay_from_a = (p.flags & 2u) != 0u;
    bool beta_from_b = (p.flags & 4u) != 0u;
    bool beta_is_f32 = (p.flags & 8u) != 0u;
    bool alog_is_f32 = (p.flags & 16u) != 0u;
    bool has_mask = (p.flags & 32u) != 0u;

    /* General path: 1 simdgroup per value row (4 rows/TG), arbitrary Dk % 32 == 0 (<= 512) or masked. */
    uint dv_idx = tgid.x * 4u + sid;
    if (dv_idx >= Dv) return;

    ulong qk_base = (ulong(b_idx) * ulong(T_len) * ulong(Hk) + ulong(hk_idx)) * ulong(Dk);
    ulong qk_step = ulong(Hk) * ulong(Dk);
    ulong vy_base = (ulong(b_idx) * ulong(T_len) * ulong(Hv) + ulong(hv_idx)) * ulong(Dv);
    ulong vy_step = ulong(Hv) * ulong(Dv);
    ulong gb_base = ulong(b_idx) * ulong(T_len) * ulong(Hv) + ulong(hv_idx);
    ulong gb_step = ulong(Hv);
    ulong mask_base = ulong(b_idx) * ulong(T_len);

    device float *st_ptr = state_rw + (ulong(n) * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);

    const device T *q_p = q + qk_base;
    const device T *k_p = k + qk_base;
    const device T *v_p = v + vy_base;
    device T *y_p = y + vy_base;
    ulong gb_idx = gb_base;
    float alog_f = dfm_gd_load_alog<T>(a_log, hv_idx, decay_from_a, alog_is_f32);
    float dt_b = decay_from_a ? float(dt_bias[hv_idx]) : 0.0f;

    /* Coalesced float4 fast path for Dk == 128 unmasked decode (128-bit/lane, 4 cache lines/SG). */
    if (Dk == 128u && !has_mask && ((ulong(st_ptr) & 15ul) == 0ul)) {
        device float4 *st4 = reinterpret_cast<device float4 *>(st_ptr);
        float4 sv = st4[lid];
        uint s_off = lid * 4u;
        float qk_rms_eps = norm_qk ? as_type<float>(p.qk_rms_eps_bits) : 0.0f;
        float q_scale = norm_qk ? as_type<float>(p.q_scale_bits) : 1.0f;
        float k_scale = norm_qk ? as_type<float>(p.k_scale_bits) : 1.0f;
        constexpr float inv_dk_128 = 1.0f / 128.0f;

        for (uint t = 0u; t < T_len; t++) {
            float gt = 0.0f;
            float bt = 0.0f;
            if (lid == 0u) {
                gt = dfm_gd_compute_g_pre<T>(g_or_a, gb_idx, alog_f, dt_b, decay_from_a);
                bt = dfm_gd_compute_beta<T>(beta_or_b, gb_idx, beta_from_b, beta_is_f32);
            }
            gt = simd_broadcast(gt, 0);
            bt = simd_broadcast(bt, 0);

            float4 kv = float4(
                float(k_p[s_off + 0u]),
                float(k_p[s_off + 1u]),
                float(k_p[s_off + 2u]),
                float(k_p[s_off + 3u])
            );
            if (norm_qk) {
                float k_sq = dot(kv, kv);
                k_sq += simd_shuffle_xor(k_sq, 1);
                k_sq += simd_shuffle_xor(k_sq, 2);
                k_sq += simd_shuffle_xor(k_sq, 4);
                k_sq += simd_shuffle_xor(k_sq, 8);
                k_sq += simd_shuffle_xor(k_sq, 16);
                float k_inv_rms = rsqrt(k_sq * inv_dk_128 + qk_rms_eps);
                kv = float4(vec<T, 4>(float4(vec<T, 4>(kv * k_inv_rms)) * k_scale));
            }

            sv *= gt;
            float kv_mem = dot(sv, kv);
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            kv_mem += simd_shuffle_xor(kv_mem, 4);
            kv_mem += simd_shuffle_xor(kv_mem, 8);
            kv_mem += simd_shuffle_xor(kv_mem, 16);

            float delta = (float(v_p[dv_idx]) - kv_mem) * bt;

            float4 qv = float4(
                float(q_p[s_off + 0u]),
                float(q_p[s_off + 1u]),
                float(q_p[s_off + 2u]),
                float(q_p[s_off + 3u])
            );
            if (norm_qk) {
                float q_sq = dot(qv, qv);
                q_sq += simd_shuffle_xor(q_sq, 1);
                q_sq += simd_shuffle_xor(q_sq, 2);
                q_sq += simd_shuffle_xor(q_sq, 4);
                q_sq += simd_shuffle_xor(q_sq, 8);
                q_sq += simd_shuffle_xor(q_sq, 16);
                float q_inv_rms = rsqrt(q_sq * inv_dk_128 + qk_rms_eps);
                qv = float4(vec<T, 4>(float4(vec<T, 4>(qv * q_inv_rms)) * q_scale));
            }

            sv = fma(kv, float4(delta), sv);
            float out = dot(sv, qv);
            out += simd_shuffle_xor(out, 1);
            out += simd_shuffle_xor(out, 2);
            out += simd_shuffle_xor(out, 4);
            out += simd_shuffle_xor(out, 8);
            out += simd_shuffle_xor(out, 16);

            if (lid == 0u) {
                y_p[dv_idx] = T(out);
            }

            q_p += qk_step;
            k_p += qk_step;
            v_p += vy_step;
            y_p += vy_step;
            gb_idx += gb_step;
        }
        st4[lid] = sv;
        return;
    }

    float qk_rms_eps = norm_qk ? as_type<float>(p.qk_rms_eps_bits) : 0.0f;
    float q_scale = norm_qk ? as_type<float>(p.q_scale_bits) : 1.0f;
    float k_scale = norm_qk ? as_type<float>(p.k_scale_bits) : 1.0f;
    float inv_dk = 1.0f / float(Dk);

    uint n_per_t = Dk >> 5;
    float state[16];
    for (uint i = 0u; i < n_per_t; i++) {
        state[i] = st_ptr[n_per_t * lid + i];
    }

    for (uint t = 0u; t < T_len; t++) {
        bool active = !has_mask || (mask[mask_base + ulong(t)] != uchar(0));
        if (active) {
            float gt = 0.0f;
            float bt = 0.0f;
            if (lid == 0u) {
                gt = dfm_gd_compute_g_pre<T>(g_or_a, gb_idx, alog_f, dt_b, decay_from_a);
                bt = dfm_gd_compute_beta<T>(beta_or_b, gb_idx, beta_from_b, beta_is_f32);
            }
            gt = simd_broadcast(gt, 0);
            bt = simd_broadcast(bt, 0);

            float k_inv_rms = 1.0f;
            if (norm_qk) {
                float k_sq = 0.0f;
                for (uint i = 0u; i < n_per_t; i++) {
                    float kv = float(k_p[n_per_t * lid + i]);
                    k_sq = fma(kv, kv, k_sq);
                }
                k_sq += simd_shuffle_xor(k_sq, 1);
                k_sq += simd_shuffle_xor(k_sq, 2);
                k_sq += simd_shuffle_xor(k_sq, 4);
                k_sq += simd_shuffle_xor(k_sq, 8);
                k_sq += simd_shuffle_xor(k_sq, 16);
                k_inv_rms = rsqrt(k_sq * inv_dk + qk_rms_eps);
            }

            float kv_mem = 0.0f;
            for (uint i = 0u; i < n_per_t; i++) {
                uint s_idx = n_per_t * lid + i;
                state[i] = state[i] * gt;
                float ke = float(k_p[s_idx]);
                if (norm_qk) {
                    ke = float(T(float(T(ke * k_inv_rms)) * k_scale));
                }
                kv_mem = fma(state[i], ke, kv_mem);
            }
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            kv_mem += simd_shuffle_xor(kv_mem, 4);
            kv_mem += simd_shuffle_xor(kv_mem, 8);
            kv_mem += simd_shuffle_xor(kv_mem, 16);

            float delta = (float(v_p[dv_idx]) - kv_mem) * bt;

            float q_inv_rms = 1.0f;
            if (norm_qk) {
                float q_sq = 0.0f;
                for (uint i = 0u; i < n_per_t; i++) {
                    float qv = float(q_p[n_per_t * lid + i]);
                    q_sq = fma(qv, qv, q_sq);
                }
                q_sq += simd_shuffle_xor(q_sq, 1);
                q_sq += simd_shuffle_xor(q_sq, 2);
                q_sq += simd_shuffle_xor(q_sq, 4);
                q_sq += simd_shuffle_xor(q_sq, 8);
                q_sq += simd_shuffle_xor(q_sq, 16);
                q_inv_rms = rsqrt(q_sq * inv_dk + qk_rms_eps);
            }

            float out = 0.0f;
            for (uint i = 0u; i < n_per_t; i++) {
                uint s_idx = n_per_t * lid + i;
                float ke = float(k_p[s_idx]);
                float qe = float(q_p[s_idx]);
                if (norm_qk) {
                    ke = float(T(float(T(ke * k_inv_rms)) * k_scale));
                    qe = float(T(float(T(qe * q_inv_rms)) * q_scale));
                }
                state[i] = fma(ke, delta, state[i]);
                out = fma(state[i], qe, out);
            }
            out += simd_shuffle_xor(out, 1);
            out += simd_shuffle_xor(out, 2);
            out += simd_shuffle_xor(out, 4);
            out += simd_shuffle_xor(out, 8);
            out += simd_shuffle_xor(out, 16);
            if (lid == 0u) {
                y_p[dv_idx] = T(out);
            }
        } else if (lid == 0u) {
            y_p[dv_idx] = T(0.0f);
        }

        q_p += qk_step;
        k_p += qk_step;
        v_p += vy_step;
        y_p += vy_step;
        gb_idx += gb_step;
    }

    for (uint i = 0u; i < n_per_t; i++) {
        st_ptr[n_per_t * lid + i] = state[i];
    }
}

#define DEFINE_GATED_DELTA_STEP(SFX, T)                                                   \
kernel void dfm_m4_gated_delta_step_##SFX(                                                \
    const device T *q [[buffer(0)]],                                                      \
    const device T *k [[buffer(1)]],                                                      \
    const device T *v [[buffer(2)]],                                                      \
    const device uchar *g_or_a [[buffer(3)]],                                             \
    const device uchar *beta_or_b [[buffer(4)]],                                          \
    const device uchar *a_log [[buffer(5)]],                                              \
    const device T *dt_bias [[buffer(6)]],                                                \
    const device uchar *mask [[buffer(7)]],                                               \
    device float *state_rw [[buffer(8)]],                                                 \
    device T *y [[buffer(9)]],                                                            \
    constant GatedDeltaParams &p [[buffer(10)]],                                          \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_gated_delta_step_impl<T>(                                                         \
        q, k, v, g_or_a, beta_or_b, a_log, dt_bias, mask, state_rw, y, p, tgid, sid, lid  \
    );                                                                                    \
}                                                                                         \
kernel void dfm_m4_gated_delta_packed_##SFX(                                              \
    const device T *q [[buffer(0)]],                                                      \
    const device T *k [[buffer(1)]],                                                      \
    const device T *v [[buffer(2)]],                                                      \
    const device uchar *g_or_a [[buffer(3)]],                                             \
    const device uchar *beta_or_b [[buffer(4)]],                                          \
    const device uchar *a_log [[buffer(5)]],                                              \
    const device T *dt_bias [[buffer(6)]],                                                \
    const device uchar *mask [[buffer(7)]],                                               \
    device float *state_rw [[buffer(8)]],                                                 \
    device T *y [[buffer(9)]],                                                            \
    constant GatedDeltaParams &p [[buffer(10)]],                                          \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_gated_delta_packed_impl<T>(                                                       \
        q, k, v, g_or_a, beta_or_b, a_log, dt_bias, mask, state_rw, y, p, tgid, sid, lid  \
    );                                                                                    \
}

DEFINE_GATED_DELTA_STEP(bf16, bfloat)
DEFINE_GATED_DELTA_STEP(f16,  half)
DEFINE_GATED_DELTA_STEP(f32,  float)
