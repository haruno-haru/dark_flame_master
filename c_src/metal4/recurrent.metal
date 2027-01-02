#include "dfm_m4_common.h"

/* =========================================================================
 * Causal Depthwise 1D Convolution with Rolling In-Place State
 * ========================================================================= */

static __attribute__((always_inline)) inline float dfm_round_to_dtype_f32(float x, bfloat) {
    uint u = as_type<uint>(x);
    uint abs_u = u & 0x7FFFFFFFu;
    uint rounded = (u + (0x7FFFu + ((u >> 16) & 1u))) & 0xFFFF0000u;
    return as_type<float>((abs_u > 0x7F800000u) ? ((u | 0x00400000u) & 0xFFFF0000u) : rounded);
}

static __attribute__((always_inline)) inline float dfm_round_to_dtype_f32(float x, half) {
    return float(half(x));
}

static __attribute__((always_inline)) inline float dfm_round_to_dtype_f32(float x, float) {
    return x;
}

template <typename T>
static __attribute__((always_inline)) inline T dfm_conv1d_epilogue(
    float acc,
    bool has_bias,
    float b_val,
    bool apply_silu,
    bool round_conv
) {
    if (has_bias) acc += b_val;
    if (apply_silu) {
        float v = round_conv ? dfm_round_to_dtype_f32(acc, T(0)) : acc;
        acc = v / (1.0f + exp(-v));
    }
    return T(acc);
}

static __attribute__((always_inline)) inline float dfm_conv1d_dot4(
    float x0, float x1, float x2, float x3,
    float w0, float w1, float w2, float w3
) {
    float acc = fma(x0, w0, 0.0f);
    acc = fma(x1, w1, acc);
    acc = fma(x2, w2, acc);
    return fma(x3, w3, acc);
}

template <typename T>
static __attribute__((always_inline)) void dfm_causal_depthwise_conv1d_impl(
    const device T *x,
    const device T *weight,
    const device T *bias,
    const device uchar *mask,
    device T *state_rw,
    device T *y,
    constant Conv1dDwParams &p,
    uint gid_x,
    uint t_blk,
    uint gy
) {
    ulong total_ch = ulong(p.b) * ulong(p.c);
    if (ulong(gid_x) >= total_ch) return;

    uint C = p.c;
    uint b_idx = (p.b == 1u) ? 0u : uint(ulong(gid_x) / ulong(C));
    uint c_idx = (p.b == 1u) ? gid_x : uint(ulong(gid_x) - ulong(b_idx) * ulong(C));

    uint T_len = p.t;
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
    bool tree_verify_readonly = (p.flags & 16u) != 0u;
    bool commit_path_only = (p.flags & 32u) != 0u;

    ulong xs = ulong(x_stride);
    ulong ys = ulong(out_stride);
    ulong cs = ulong(C);
    ulong x_b_base = ulong(b_idx) * ulong(T_len) * xs + ulong(x_off) + ulong(c_idx);
    ulong st_b_base = ulong(b_idx) * ulong(S) * cs + ulong(c_idx);

    if (commit_path_only) {
        const device int *path_buf = reinterpret_cast<const device int *>(mask);
        int raw_a = path_buf[0];
        uint a = (raw_a <= 0) ? 0u : uint(min(raw_a, int(p.max_accept)));
        if (a == 0u || S == 0u) return;
        /* Strictly ascending s: src_pos = a + s > s for a >= 1, so in-place shift is alias-safe. */
        for (uint s = 0u; s < S; s++) {
            ulong src_pos = ulong(a) + ulong(s);
            T val;
            if (src_pos < ulong(S)) {
                val = state_rw[st_b_base + src_pos * cs];
            } else {
                uint pj = uint(src_pos - ulong(S));
                int raw_idx = path_buf[1u + pj];
                uint idx = uint(clamp(raw_idx, 0, int(T_len) - 1));
                val = x[x_b_base + ulong(idx) * xs];
            }
            state_rw[st_b_base + ulong(s) * cs] = val;
        }
        return;
    }

    ulong y_b_base = ulong(b_idx) * ulong(T_len) * ys + ulong(c_idx);
    float b_val = has_bias ? float(bias[c_idx]) : 0.0f;

    /* Unmasked K == 4 2D (C, T) tiled fast paths (register sliding window for dil == 1,
     * unrolled 4-tap for dil > 1) return before touching w_reg[8]. */
    if (!has_mask && !tree_verify_readonly && K == 4u) {
        uint tau_start = 0u;
        uint tau_end = T_len;
        if (gy > 1u) {
            uint base = T_len / gy;
            uint rem = T_len - base * gy;
            tau_start = t_blk * base + min(t_blk, rem);
            tau_end = tau_start + base + ((t_blk < rem) ? 1u : 0u);
        }

        ulong w_base = ulong(c_idx) * 4ul;
        float w0 = float(weight[w_base + 0ul]);
        float w1 = float(weight[w_base + 1ul]);
        float w2 = float(weight[w_base + 2ul]);
        float w3 = float(weight[w_base + 3ul]);

        if (dil == 1u) {
            if (T_len == 1u) {
                T s0 = state_rw[st_b_base];
                T s1 = state_rw[st_b_base + cs];
                T s2 = state_rw[st_b_base + 2ul * cs];
                T x_cur = x[x_b_base];
                float acc = dfm_conv1d_dot4(float(s0), float(s1), float(s2), float(x_cur), w0, w1, w2, w3);
                y[y_b_base] = dfm_conv1d_epilogue<T>(acc, has_bias, b_val, apply_silu, round_conv);
                state_rw[st_b_base] = s1;
                state_rw[st_b_base + cs] = s2;
                state_rw[st_b_base + 2ul * cs] = x_cur;
                return;
            }

            float x0, x1, x2;
            if (t_blk == 0u) {
                x0 = float(state_rw[st_b_base]);
                x1 = float(state_rw[st_b_base + cs]);
                x2 = float(state_rw[st_b_base + 2ul * cs]);
            } else {
                ulong x_pre = x_b_base + ulong(tau_start - 3u) * xs;
                x0 = float(x[x_pre]);
                x1 = float(x[x_pre + xs]);
                x2 = float(x[x_pre + 2ul * xs]);
            }

            ulong x_ptr = x_b_base + ulong(tau_start) * xs;
            ulong y_ptr = y_b_base + ulong(tau_start) * ys;
            uint tau = tau_start;
            for (; tau + 3u < tau_end; tau += 4u) {
                float x3 = float(x[x_ptr]);
                float x4 = float(x[x_ptr + xs]);
                float x5 = float(x[x_ptr + 2ul * xs]);
                float x6 = float(x[x_ptr + 3ul * xs]);

                y[y_ptr]            = dfm_conv1d_epilogue<T>(dfm_conv1d_dot4(x0, x1, x2, x3, w0, w1, w2, w3), has_bias, b_val, apply_silu, round_conv);
                y[y_ptr + ys]       = dfm_conv1d_epilogue<T>(dfm_conv1d_dot4(x1, x2, x3, x4, w0, w1, w2, w3), has_bias, b_val, apply_silu, round_conv);
                y[y_ptr + 2ul * ys] = dfm_conv1d_epilogue<T>(dfm_conv1d_dot4(x2, x3, x4, x5, w0, w1, w2, w3), has_bias, b_val, apply_silu, round_conv);
                y[y_ptr + 3ul * ys] = dfm_conv1d_epilogue<T>(dfm_conv1d_dot4(x3, x4, x5, x6, w0, w1, w2, w3), has_bias, b_val, apply_silu, round_conv);

                x0 = x4;
                x1 = x5;
                x2 = x6;
                x_ptr += 4ul * xs;
                y_ptr += 4ul * ys;
            }
            for (; tau < tau_end; tau++) {
                float x3 = float(x[x_ptr]);
                y[y_ptr] = dfm_conv1d_epilogue<T>(
                    dfm_conv1d_dot4(x0, x1, x2, x3, w0, w1, w2, w3),
                    has_bias, b_val, apply_silu, round_conv
                );
                x0 = x1;
                x1 = x2;
                x2 = x3;
                x_ptr += xs;
                y_ptr += ys;
            }

            if (t_blk == 0u) {
                if (T_len >= 3u) {
                    ulong x_tail = x_b_base + ulong(T_len - 3u) * xs;
                    state_rw[st_b_base]            = x[x_tail];
                    state_rw[st_b_base + cs]       = x[x_tail + xs];
                    state_rw[st_b_base + 2ul * cs] = x[x_tail + 2ul * xs];
                } else {
                    /* T_len == 2 (T_len == 1 returned above) */
                    state_rw[st_b_base]            = state_rw[st_b_base + 2ul * cs];
                    state_rw[st_b_base + cs]       = x[x_b_base];
                    state_rw[st_b_base + 2ul * cs] = x[x_b_base + xs];
                }
            }
            return;
        }

        /* Dilated K == 4 unrolled path (e.g. PLE conv1d with dil == 3, S == 9). */
        ulong d_xs = ulong(dil) * xs;
        if (t_blk > 0u) {
            ulong p0 = x_b_base + ulong(tau_start - S) * xs;
            ulong y_ptr = y_b_base + ulong(tau_start) * ys;
            for (uint tau = tau_start; tau < tau_end; tau++) {
                float v0 = float(x[p0]);
                float v1 = float(x[p0 + d_xs]);
                float v2 = float(x[p0 + 2ul * d_xs]);
                float v3 = float(x[p0 + 3ul * d_xs]);
                y[y_ptr] = dfm_conv1d_epilogue<T>(dfm_conv1d_dot4(v0, v1, v2, v3, w0, w1, w2, w3), has_bias, b_val, apply_silu, round_conv);
                p0 += xs;
                y_ptr += ys;
            }
            return;
        }

        uint tau_split = min(tau_end, S);
        for (uint tau = 0u; tau < tau_split; tau++) {
            ulong pos0 = ulong(tau);
            ulong pos1 = pos0 + ulong(dil);
            ulong pos2 = pos1 + ulong(dil);
            ulong pos3 = pos2 + ulong(dil);
            float v0 = float(state_rw[st_b_base + pos0 * cs]);
            float v1 = (pos1 < ulong(S)) ? float(state_rw[st_b_base + pos1 * cs])
                                         : float(x[x_b_base + (pos1 - ulong(S)) * xs]);
            float v2 = (pos2 < ulong(S)) ? float(state_rw[st_b_base + pos2 * cs])
                                         : float(x[x_b_base + (pos2 - ulong(S)) * xs]);
            float v3 = float(x[x_b_base + (pos3 - ulong(S)) * xs]);
            y[y_b_base + pos0 * ys] = dfm_conv1d_epilogue<T>(dfm_conv1d_dot4(v0, v1, v2, v3, w0, w1, w2, w3), has_bias, b_val, apply_silu, round_conv);
        }
        if (tau_split < tau_end) {
            ulong p0 = x_b_base + ulong(tau_split - S) * xs;
            ulong y_ptr = y_b_base + ulong(tau_split) * ys;
            for (uint tau = tau_split; tau < tau_end; tau++) {
                float v0 = float(x[p0]);
                float v1 = float(x[p0 + d_xs]);
                float v2 = float(x[p0 + 2ul * d_xs]);
                float v3 = float(x[p0 + 3ul * d_xs]);
                y[y_ptr] = dfm_conv1d_epilogue<T>(dfm_conv1d_dot4(v0, v1, v2, v3, w0, w1, w2, w3), has_bias, b_val, apply_silu, round_conv);
                p0 += xs;
                y_ptr += ys;
            }
        }
        for (uint s = 0u; s < S; s++) {
            ulong src_pos = ulong(T_len) + ulong(s);
            T val = (src_pos < ulong(S)) ? state_rw[st_b_base + src_pos * cs]
                                         : x[x_b_base + (src_pos - ulong(S)) * xs];
            state_rw[st_b_base + ulong(s) * cs] = val;
        }
        return;
    }

    float w_reg[8];
    ulong w_base = ulong(c_idx) * ulong(K);
    for (uint j = 0u; j < K; j++) {
        w_reg[j] = float(weight[w_base + ulong(j)]);
    }

    if (!has_mask && !tree_verify_readonly) {
        /* General unmasked K in {1, 2, 3, 5, 6, 7, 8} with 2D (C, T) tiling. */
        uint tau_start = 0u;
        uint tau_end = T_len;
        if (gy > 1u) {
            uint base = T_len / gy;
            uint rem = T_len - base * gy;
            tau_start = t_blk * base + min(t_blk, rem);
            tau_end = tau_start + base + ((t_blk < rem) ? 1u : 0u);
        }

        if (t_blk > 0u) {
            ulong d_xs = ulong(dil) * xs;
            ulong p0 = x_b_base + ulong(tau_start - S) * xs;
            ulong y_ptr = y_b_base + ulong(tau_start) * ys;
            for (uint tau = tau_start; tau < tau_end; tau++) {
                float acc = 0.0f;
                ulong xp = p0;
                for (uint j = 0u; j < K; j++) {
                    acc = fma(float(x[xp]), w_reg[j], acc);
                    xp += d_xs;
                }
                y[y_ptr] = dfm_conv1d_epilogue<T>(acc, has_bias, b_val, apply_silu, round_conv);
                p0 += xs;
                y_ptr += ys;
            }
            return;
        }

        for (uint tau = 0u; tau < tau_end; tau++) {
            float acc = 0.0f;
            for (uint j = 0u; j < K; j++) {
                ulong pos = ulong(tau) + ulong(j) * ulong(dil);
                float xv = (pos < ulong(S)) ? float(state_rw[st_b_base + pos * cs])
                                            : float(x[x_b_base + (pos - ulong(S)) * xs]);
                acc = fma(xv, w_reg[j], acc);
            }
            y[y_b_base + ulong(tau) * ys] = dfm_conv1d_epilogue<T>(acc, has_bias, b_val, apply_silu, round_conv);
        }

        /* Roll state_rw in-place: new_state[s] = full[T_len + s]. Since T_len >= 1, T_len + s > s strictly. */
        for (uint s = 0u; s < S; s++) {
            ulong src_pos = ulong(T_len) + ulong(s);
            T val = (src_pos < ulong(S)) ? state_rw[st_b_base + src_pos * cs]
                                         : x[x_b_base + (src_pos - ulong(S)) * xs];
            state_rw[st_b_base + ulong(s) * cs] = val;
        }
        return;
    }

    if (tree_verify_readonly) {
        const device int *parents = reinterpret_cast<const device int *>(mask);
        for (uint tau = 0u; tau < T_len; tau++) {
            float acc = 0.0f;
            for (uint j = 0u; j < K; j++) {
                int cur = int(tau);
                uint rem = (K - 1u - j) * dil;
                uint walked = 0u;
                while (rem > 0u && cur >= 0 && walked < T_len) {
                    int p_idx = parents[cur];
                    if (p_idx < 0 || p_idx >= cur) {
                        cur = -1;
                        break;
                    }
                    cur = p_idx;
                    rem--;
                    walked++;
                }
                float xv = 0.0f;
                if (cur >= 0) {
                    xv = float(x[x_b_base + ulong(cur) * xs]);
                } else if (rem >= 1u && rem <= S) {
                    xv = float(state_rw[st_b_base + ulong(S - rem) * cs]);
                }
                acc = fma(xv, w_reg[j], acc);
            }
            y[y_b_base + ulong(tau) * ys] = dfm_conv1d_epilogue<T>(acc, has_bias, b_val, apply_silu, round_conv);
        }
        return;
    }

    /* Masked path: freeze rolling state on masked steps (mask == 0) and write zero output. */
    ulong mask_b_base = ulong(b_idx) * ulong(T_len);
    if (S <= 16u) {
        T ring[16];
        for (uint s = 0u; s < S; s++) {
            ring[s] = state_rw[st_b_base + ulong(s) * cs];
        }
        uint head = 0u;
        for (uint tau = 0u; tau < T_len; tau++) {
            if (mask[mask_b_base + ulong(tau)] != uchar(0)) {
                T x_cur = x[x_b_base + ulong(tau) * xs];
                float acc = 0.0f;
                for (uint j = 0u; j + 1u < K; j++) {
                    uint ridx = head + j * dil;
                    if (ridx >= S) ridx -= S;
                    acc = fma(float(ring[ridx]), w_reg[j], acc);
                }
                acc = fma(float(x_cur), w_reg[K - 1u], acc);
                y[y_b_base + ulong(tau) * ys] = dfm_conv1d_epilogue<T>(acc, has_bias, b_val, apply_silu, round_conv);
                if (S > 0u) {
                    ring[head] = x_cur;
                    head = (head + 1u == S) ? 0u : (head + 1u);
                }
            } else {
                y[y_b_base + ulong(tau) * ys] = T(0.0f);
            }
        }
        for (uint s = 0u; s < S; s++) {
            uint ridx = head + s;
            if (ridx >= S) ridx -= S;
            state_rw[st_b_base + ulong(s) * cs] = ring[ridx];
        }
        return;
    }

    for (uint tau = 0u; tau < T_len; tau++) {
        if (mask[mask_b_base + ulong(tau)] != uchar(0)) {
            T x_cur = x[x_b_base + ulong(tau) * xs];
            float acc = 0.0f;
            for (uint j = 0u; j + 1u < K; j++) {
                float xv = float(state_rw[st_b_base + ulong(j * dil) * cs]);
                acc = fma(xv, w_reg[j], acc);
            }
            acc = fma(float(x_cur), w_reg[K - 1u], acc);
            y[y_b_base + ulong(tau) * ys] = dfm_conv1d_epilogue<T>(acc, has_bias, b_val, apply_silu, round_conv);
            for (uint s = 0u; s + 1u < S; s++) {
                state_rw[st_b_base + ulong(s) * cs] =
                    state_rw[st_b_base + ulong(s + 1u) * cs];
            }
            if (S > 0u) {
                state_rw[st_b_base + ulong(S - 1u) * cs] = x_cur;
            }
        } else {
            y[y_b_base + ulong(tau) * ys] = T(0.0f);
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
    uint2 gid [[thread_position_in_grid]],                                                \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint2 num_tgs [[threadgroups_per_grid]]                                               \
) {                                                                                       \
    dfm_causal_depthwise_conv1d_impl<T>(                                                  \
        x, weight, bias, mask, state_rw, y, p, gid.x, tgid.y, num_tgs.y                   \
    );                                                                                    \
}

DEFINE_CAUSAL_DEPTHWISE_CONV1D(bf16, bfloat)
DEFINE_CAUSAL_DEPTHWISE_CONV1D(f16,  half)
DEFINE_CAUSAL_DEPTHWISE_CONV1D(f32,  float)

/* =========================================================================
 * Gated Delta Rule Linear Recurrence (Chunked NAX Prefill, Multi-Row Small-T & General Paths)
 * ========================================================================= */

static inline void dfm_gd_pow2_scale_2half(float max_abs, thread float &inv_s, thread float &s_hi) {
    if (!(max_abs > 0.0f) || !isfinite(max_abs)) {
        inv_s = 1.0f;
        s_hi = 1.0f;
        return;
    }
    int exp_m = int((as_type<uint>(max_abs) >> 23) & 0xFFu) - 127;
    int e = clamp(exp_m, -120, 120);
    inv_s = as_type<float>(uint(127 - e) << 23);
    s_hi = as_type<float>(uint(127 + e) << 23);
}

static inline float dfm_gd_pow2_scale_1half(float max_abs, thread float &inv_s) {
    if (!(max_abs > 0.0f) || !isfinite(max_abs)) {
        inv_s = 1.0f;
        return 1.0f;
    }
    int exp_m = int((as_type<uint>(max_abs) >> 23) & 0xFFu) - 127;
    int e = clamp(exp_m, -120, 120);
    inv_s = as_type<float>(uint(127 - e) << 23);
    return as_type<float>(uint(127 + e) << 23);
}

static inline half dfm_gd_half_lo_residual(float sv, half hh) {
    return isfinite(sv) ? half((sv - float(hh)) * 2048.0f) : half(0.0h);
}

/* Exact forward substitution for unit lower-triangular 16x16 (I + A)^{-1}.
 * Scalar SSA registers t0..t15 avoid local-array stack spilling. */
__attribute__((always_inline)) static inline void dfm_gd_invert_unit_lower_16(threadgroup float *sm_T, uint lid) {
    float t0  = (lid ==  0u) ? 1.0f : 0.0f;
    float t1  = (lid ==  1u) ? 1.0f : 0.0f;
    float t2  = (lid ==  2u) ? 1.0f : 0.0f;
    float t3  = (lid ==  3u) ? 1.0f : 0.0f;
    float t4  = (lid ==  4u) ? 1.0f : 0.0f;
    float t5  = (lid ==  5u) ? 1.0f : 0.0f;
    float t6  = (lid ==  6u) ? 1.0f : 0.0f;
    float t7  = (lid ==  7u) ? 1.0f : 0.0f;
    float t8  = (lid ==  8u) ? 1.0f : 0.0f;
    float t9  = (lid ==  9u) ? 1.0f : 0.0f;
    float t10 = (lid == 10u) ? 1.0f : 0.0f;
    float t11 = (lid == 11u) ? 1.0f : 0.0f;
    float t12 = (lid == 12u) ? 1.0f : 0.0f;
    float t13 = (lid == 13u) ? 1.0f : 0.0f;
    float t14 = (lid == 14u) ? 1.0f : 0.0f;
    float t15 = (lid == 15u) ? 1.0f : 0.0f;
    if (lid < 16u) {
        if (1u > lid)  t1  = -(sm_T[1u * 16u + 0u] * t0);
        if (2u > lid)  t2  = -fma(sm_T[2u * 16u + 1u], t1, sm_T[2u * 16u + 0u] * t0);
        if (3u > lid)  t3  = -fma(sm_T[3u * 16u + 2u], t2, fma(sm_T[3u * 16u + 1u], t1, sm_T[3u * 16u + 0u] * t0));
        if (4u > lid)  t4  = -fma(sm_T[4u * 16u + 3u], t3, fma(sm_T[4u * 16u + 2u], t2, fma(sm_T[4u * 16u + 1u], t1, sm_T[4u * 16u + 0u] * t0)));
        if (5u > lid)  t5  = -fma(sm_T[5u * 16u + 4u], t4, fma(sm_T[5u * 16u + 3u], t3, fma(sm_T[5u * 16u + 2u], t2, fma(sm_T[5u * 16u + 1u], t1, sm_T[5u * 16u + 0u] * t0))));
        if (6u > lid)  t6  = -fma(sm_T[6u * 16u + 5u], t5, fma(sm_T[6u * 16u + 4u], t4, fma(sm_T[6u * 16u + 3u], t3, fma(sm_T[6u * 16u + 2u], t2, fma(sm_T[6u * 16u + 1u], t1, sm_T[6u * 16u + 0u] * t0)))));
        if (7u > lid)  t7  = -fma(sm_T[7u * 16u + 6u], t6, fma(sm_T[7u * 16u + 5u], t5, fma(sm_T[7u * 16u + 4u], t4, fma(sm_T[7u * 16u + 3u], t3, fma(sm_T[7u * 16u + 2u], t2, fma(sm_T[7u * 16u + 1u], t1, sm_T[7u * 16u + 0u] * t0))))));
        if (8u > lid)  t8  = -(fma(sm_T[8u * 16u + 3u], t3, fma(sm_T[8u * 16u + 2u], t2, fma(sm_T[8u * 16u + 1u], t1, sm_T[8u * 16u + 0u] * t0))) + fma(sm_T[8u * 16u + 7u], t7, fma(sm_T[8u * 16u + 6u], t6, fma(sm_T[8u * 16u + 5u], t5, sm_T[8u * 16u + 4u] * t4))));
        if (9u > lid)  t9  = -fma(sm_T[9u * 16u + 8u], t8, fma(sm_T[9u * 16u + 3u], t3, fma(sm_T[9u * 16u + 2u], t2, fma(sm_T[9u * 16u + 1u], t1, sm_T[9u * 16u + 0u] * t0))) + fma(sm_T[9u * 16u + 7u], t7, fma(sm_T[9u * 16u + 6u], t6, fma(sm_T[9u * 16u + 5u], t5, sm_T[9u * 16u + 4u] * t4))));
        if (10u > lid) t10 = -(fma(sm_T[10u * 16u + 3u], t3, fma(sm_T[10u * 16u + 2u], t2, fma(sm_T[10u * 16u + 1u], t1, sm_T[10u * 16u + 0u] * t0))) + fma(sm_T[10u * 16u + 7u], t7, fma(sm_T[10u * 16u + 6u], t6, fma(sm_T[10u * 16u + 5u], t5, sm_T[10u * 16u + 4u] * t4))) + fma(sm_T[10u * 16u + 9u], t9, sm_T[10u * 16u + 8u] * t8));
        if (11u > lid) t11 = -(fma(sm_T[11u * 16u + 3u], t3, fma(sm_T[11u * 16u + 2u], t2, fma(sm_T[11u * 16u + 1u], t1, sm_T[11u * 16u + 0u] * t0))) + fma(sm_T[11u * 16u + 7u], t7, fma(sm_T[11u * 16u + 6u], t6, fma(sm_T[11u * 16u + 5u], t5, sm_T[11u * 16u + 4u] * t4))) + fma(sm_T[11u * 16u + 10u], t10, fma(sm_T[11u * 16u + 9u], t9, sm_T[11u * 16u + 8u] * t8)));
        if (12u > lid) t12 = -(fma(sm_T[12u * 16u + 3u], t3, fma(sm_T[12u * 16u + 2u], t2, fma(sm_T[12u * 16u + 1u], t1, sm_T[12u * 16u + 0u] * t0))) + fma(sm_T[12u * 16u + 7u], t7, fma(sm_T[12u * 16u + 6u], t6, fma(sm_T[12u * 16u + 5u], t5, sm_T[12u * 16u + 4u] * t4))) + fma(sm_T[12u * 16u + 11u], t11, fma(sm_T[12u * 16u + 10u], t10, fma(sm_T[12u * 16u + 9u], t9, sm_T[12u * 16u + 8u] * t8))));
        if (13u > lid) t13 = -fma(sm_T[13u * 16u + 12u], t12, fma(sm_T[13u * 16u + 3u], t3, fma(sm_T[13u * 16u + 2u], t2, fma(sm_T[13u * 16u + 1u], t1, sm_T[13u * 16u + 0u] * t0))) + fma(sm_T[13u * 16u + 7u], t7, fma(sm_T[13u * 16u + 6u], t6, fma(sm_T[13u * 16u + 5u], t5, sm_T[13u * 16u + 4u] * t4))) + fma(sm_T[13u * 16u + 11u], t11, fma(sm_T[13u * 16u + 10u], t10, fma(sm_T[13u * 16u + 9u], t9, sm_T[13u * 16u + 8u] * t8))));
        if (14u > lid) t14 = -((fma(sm_T[14u * 16u + 3u], t3, fma(sm_T[14u * 16u + 2u], t2, fma(sm_T[14u * 16u + 1u], t1, sm_T[14u * 16u + 0u] * t0))) + fma(sm_T[14u * 16u + 7u], t7, fma(sm_T[14u * 16u + 6u], t6, fma(sm_T[14u * 16u + 5u], t5, sm_T[14u * 16u + 4u] * t4)))) + (fma(sm_T[14u * 16u + 11u], t11, fma(sm_T[14u * 16u + 10u], t10, fma(sm_T[14u * 16u + 9u], t9, sm_T[14u * 16u + 8u] * t8))) + fma(sm_T[14u * 16u + 13u], t13, sm_T[14u * 16u + 12u] * t12)));
        if (15u > lid) t15 = -((fma(sm_T[15u * 16u + 3u], t3, fma(sm_T[15u * 16u + 2u], t2, fma(sm_T[15u * 16u + 1u], t1, sm_T[15u * 16u + 0u] * t0))) + fma(sm_T[15u * 16u + 7u], t7, fma(sm_T[15u * 16u + 6u], t6, fma(sm_T[15u * 16u + 5u], t5, sm_T[15u * 16u + 4u] * t4)))) + (fma(sm_T[15u * 16u + 11u], t11, fma(sm_T[15u * 16u + 10u], t10, fma(sm_T[15u * 16u + 9u], t9, sm_T[15u * 16u + 8u] * t8))) + fma(sm_T[15u * 16u + 14u], t14, fma(sm_T[15u * 16u + 13u], t13, sm_T[15u * 16u + 12u] * t12))));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 16u) {
        sm_T[ 0u * 16u + lid] = t0;  sm_T[ 1u * 16u + lid] = t1;
        sm_T[ 2u * 16u + lid] = t2;  sm_T[ 3u * 16u + lid] = t3;
        sm_T[ 4u * 16u + lid] = t4;  sm_T[ 5u * 16u + lid] = t5;
        sm_T[ 6u * 16u + lid] = t6;  sm_T[ 7u * 16u + lid] = t7;
        sm_T[ 8u * 16u + lid] = t8;  sm_T[ 9u * 16u + lid] = t9;
        sm_T[10u * 16u + lid] = t10; sm_T[11u * 16u + lid] = t11;
        sm_T[12u * 16u + lid] = t12; sm_T[13u * 16u + lid] = t13;
        sm_T[14u * 16u + lid] = t14; sm_T[15u * 16u + lid] = t15;
    }
}

static inline void dfm_gd_load_state_tile_16x32(
    const device float *st_sg,
    threadgroup float *st_smem,
    uint koff,
    uint lid
) {
    uint sr = lid >> 3;
    uint sc4 = (lid & 7u) * 4u;
    if ((ulong(st_sg) & 15ul) == 0ul) {
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; pass++) {
            uint r = pass * 4u + sr;
            *reinterpret_cast<threadgroup float4 *>(st_smem + r * 32u + sc4) =
                *reinterpret_cast<const device float4 *>(st_sg + ulong(r) * 128ul + koff + sc4);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; pass++) {
            uint r = pass * 4u + sr;
            const device float *src = st_sg + ulong(r) * 128ul + koff + sc4;
            *reinterpret_cast<threadgroup float4 *>(st_smem + r * 32u + sc4) =
                float4(src[0], src[1], src[2], src[3]);
        }
    }
}

static inline void dfm_gd_store_state_tile_16x32(
    device float *st_sg,
    const threadgroup float *st_smem,
    uint koff,
    uint lid
) {
    uint sr = lid >> 3;
    uint sc4 = (lid & 7u) * 4u;
    if ((ulong(st_sg) & 15ul) == 0ul) {
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; pass++) {
            uint r = pass * 4u + sr;
            *reinterpret_cast<device float4 *>(st_sg + ulong(r) * 128ul + koff + sc4) =
                *reinterpret_cast<const threadgroup float4 *>(st_smem + r * 32u + sc4);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; pass++) {
            uint r = pass * 4u + sr;
            float4 v = *reinterpret_cast<const threadgroup float4 *>(st_smem + r * 32u + sc4);
            device float *dst = st_sg + ulong(r) * 128ul + koff + sc4;
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
    }
}

template <typename T, bool NEEDS_ROW_SCALE>
__attribute__((always_inline)) static inline void dfm_gd_load_kq_row_128_half(
    const device T *src,
    threadgroup half *dst,
    threadgroup float *row_scale_dst,
    bool in_bounds,
    bool norm_qk,
    float eps,
    float scale,
    uint lid
) {
    if (!in_bounds) {
        reinterpret_cast<threadgroup half4 *>(dst)[lid] = half4(0.0h);
        if (NEEDS_ROW_SCALE && lid == 0u) *row_scale_dst = 1.0f;
        return;
    }
    uint s_off = lid * 4u;
    float4 v = float4(
        float(src[s_off + 0u]),
        float(src[s_off + 1u]),
        float(src[s_off + 2u]),
        float(src[s_off + 3u])
    );
    if (norm_qk) {
        float sq = dot(v, v);
        sq += simd_shuffle_xor(sq, 1);
        sq += simd_shuffle_xor(sq, 2);
        sq += simd_shuffle_xor(sq, 4);
        sq += simd_shuffle_xor(sq, 8);
        sq += simd_shuffle_xor(sq, 16);
        float inv_rms = rsqrt(sq * (1.0f / 128.0f) + eps);
        v = float4(vec<T, 4>(float4(vec<T, 4>(v * inv_rms)) * scale));
    }
    if (NEEDS_ROW_SCALE) {
        float4 av = fabs(v);
        float gm = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
        float inv_s = 1.0f;
        float s = dfm_gd_pow2_scale_1half(gm, inv_s);
        reinterpret_cast<threadgroup half4 *>(dst)[lid] = half4(v * inv_s);
        if (lid == 0u) *row_scale_dst = s;
    } else {
        reinterpret_cast<threadgroup half4 *>(dst)[lid] = half4(v);
    }
}

static inline void dfm_gd_load_kq_row_128_f32(
    const device float *src,
    threadgroup float *dst,
    bool in_bounds,
    bool norm_qk,
    float eps,
    float scale,
    uint lid
) {
    if (!in_bounds) {
        reinterpret_cast<threadgroup float4 *>(dst)[lid] = float4(0.0f);
        return;
    }
    uint s_off = lid * 4u;
    float4 v = float4(src[s_off + 0u], src[s_off + 1u], src[s_off + 2u], src[s_off + 3u]);
    if (norm_qk) {
        float sq = dot(v, v);
        sq += simd_shuffle_xor(sq, 1);
        sq += simd_shuffle_xor(sq, 2);
        sq += simd_shuffle_xor(sq, 4);
        sq += simd_shuffle_xor(sq, 8);
        sq += simd_shuffle_xor(sq, 16);
        float inv_rms = rsqrt(sq * (1.0f / 128.0f) + eps);
        v = (v * inv_rms) * scale;
    }
    reinterpret_cast<threadgroup float4 *>(dst)[lid] = v;
}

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
__attribute__((always_inline)) static inline float dfm_gd_compute_g_pre(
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

/* Coalesced float4 multi-row sequential path for T < 16 (or Dv not a multiple of 32).
 * All 4 SGs preload and normalize up to 8 tokens of K, Q, g, and beta in parallel into
 * threadgroup memory, then each active SG updates 8 value rows (32 rows/TG) with zero
 * inner-loop Q/K reloads and bitwise parity with the T=1 recurrence. */
template <typename T>
static void dfm_gated_delta_small_t_impl(
    const device T *q,
    const device T *k,
    const device T *v,
    const device uchar *g_or_a,
    const device uchar *beta_or_b,
    const device uchar *a_log,
    const device T *dt_bias,
    device float *state_rw,
    device T *y,
    constant GatedDeltaParams &p,
    threadgroup float *sm_kq_f32,
    threadgroup float *sm_gb,
    uint2 tgid,
    uint sid,
    uint lid
) {
    uint n = tgid.y;
    ulong total_bhv = ulong(p.b) * ulong(p.hv);
    if (ulong(n) >= total_bhv) return;

    uint Dv = p.dv;
    uint dv_base = tgid.x * 32u + sid * 8u;
    bool active_sg = (dv_base < Dv);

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

    ulong q_step = (p.q_tok_stride == 0u) ? (ulong(Hk) * 128ul) : ulong(p.q_tok_stride);
    ulong q_base = ulong(b_idx) * ulong(T_len) * q_step + ulong(p.q_off) + ulong(hk_idx) * 128ul;
    ulong k_step = (p.k_tok_stride == 0u) ? (ulong(Hk) * 128ul) : ulong(p.k_tok_stride);
    ulong k_base = ulong(b_idx) * ulong(T_len) * k_step + ulong(p.k_off) + ulong(hk_idx) * 128ul;
    ulong v_step = (p.v_tok_stride == 0u) ? (ulong(Hv) * ulong(Dv)) : ulong(p.v_tok_stride);
    ulong v_base = ulong(b_idx) * ulong(T_len) * v_step + ulong(p.v_off) + ulong(hv_idx) * ulong(Dv) + ulong(dv_base);
    ulong y_step = ulong(Hv) * ulong(Dv);
    ulong y_base = (ulong(b_idx) * ulong(T_len) * ulong(Hv) + ulong(hv_idx)) * ulong(Dv) + ulong(dv_base);
    ulong g_step = (p.g_tok_stride == 0u) ? ulong(Hv) : ulong(p.g_tok_stride);
    ulong g_base = ulong(b_idx) * ulong(T_len) * g_step + ulong(p.g_off) + ulong(hv_idx);
    ulong b_step = (p.beta_tok_stride == 0u) ? ulong(Hv) : ulong(p.beta_tok_stride);
    ulong b_base = ulong(b_idx) * ulong(T_len) * b_step + ulong(p.beta_off) + ulong(hv_idx);

    device float *st_base = state_rw + (ulong(n) * ulong(Dv) + ulong(dv_base)) * 128ul;
    bool aligned_st = (ulong(st_base) & 15ul) == 0ul;
    uint s_off = lid * 4u;

    float4 sv[8];
    if (active_sg) {
        if (aligned_st) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; r++) {
                sv[r] = reinterpret_cast<const device float4 *>(st_base + ulong(r) * 128ul)[lid];
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; r++) {
                const device float *row_p = st_base + ulong(r) * 128ul + s_off;
                sv[r] = float4(row_p[0], row_p[1], row_p[2], row_p[3]);
            }
        }
    }

    float alog_f = dfm_gd_load_alog<T>(a_log, hv_idx, decay_from_a, alog_is_f32);
    float dt_b = decay_from_a ? float(dt_bias[hv_idx]) : 0.0f;
    float qk_rms_eps = norm_qk ? as_type<float>(p.qk_rms_eps_bits) : 0.0f;
    float q_scale = norm_qk ? as_type<float>(p.q_scale_bits) : 1.0f;
    float k_scale = norm_qk ? as_type<float>(p.k_scale_bits) : 1.0f;
    constexpr float inv_dk = 1.0f / 128.0f;

    /* Preload 8 tokens of K (rows 0..7) and Q (rows 8..15) into sm_kq_f32 (8192 B). */
    for (uint t0 = 0u; t0 < T_len; t0 += 8u) {
        uint rem = min(8u, T_len - t0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; j++) {
            uint row = sid * 4u + j;
            uint r = row & 7u;
            bool is_q = (row >= 8u);
            if (r < rem) {
                const device T *src = is_q
                    ? (q + q_base + ulong(t0 + r) * q_step)
                    : (k + k_base + ulong(t0 + r) * k_step);
                float4 vec_val = float4(
                    float(src[s_off + 0u]),
                    float(src[s_off + 1u]),
                    float(src[s_off + 2u]),
                    float(src[s_off + 3u])
                );
                if (norm_qk) {
                    float sq = dot(vec_val, vec_val);
                    sq += simd_shuffle_xor(sq, 1);
                    sq += simd_shuffle_xor(sq, 2);
                    sq += simd_shuffle_xor(sq, 4);
                    sq += simd_shuffle_xor(sq, 8);
                    sq += simd_shuffle_xor(sq, 16);
                    float inv_rms = rsqrt(sq * inv_dk + qk_rms_eps);
                    float sc = is_q ? q_scale : k_scale;
                    vec_val = float4(vec<T, 4>(float4(vec<T, 4>(vec_val * inv_rms)) * sc));
                }
                reinterpret_cast<threadgroup float4 *>(sm_kq_f32 + row * 128u)[lid] = vec_val;
            }
        }
        if (sid == 0u && lid < rem) {
            ulong gi = g_base + ulong(t0 + lid) * g_step;
            ulong bi = b_base + ulong(t0 + lid) * b_step;
            sm_gb[lid] = dfm_gd_compute_g_pre<T>(g_or_a, gi, alog_f, dt_b, decay_from_a);
            sm_gb[8u + lid] = dfm_gd_compute_beta<T>(beta_or_b, bi, beta_from_b, beta_is_f32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            const device T *v_p = v + v_base + ulong(t0) * v_step;
            device T *y_p = y + y_base + ulong(t0) * y_step;
            for (uint r_t = 0u; r_t < rem; r_t++) {
                float gt = sm_gb[r_t];
                float bt = sm_gb[8u + r_t];
                float4 kv = reinterpret_cast<const threadgroup float4 *>(sm_kq_f32 + r_t * 128u)[lid];
                float4 qv = reinterpret_cast<const threadgroup float4 *>(sm_kq_f32 + (8u + r_t) * 128u)[lid];

                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 8u; r++) {
                    sv[r] *= gt;
                    float kv_mem = dot(sv[r], kv);
                    kv_mem += simd_shuffle_xor(kv_mem, 1);
                    kv_mem += simd_shuffle_xor(kv_mem, 2);
                    kv_mem += simd_shuffle_xor(kv_mem, 4);
                    kv_mem += simd_shuffle_xor(kv_mem, 8);
                    kv_mem += simd_shuffle_xor(kv_mem, 16);

                    float delta = (float(v_p[r]) - kv_mem) * bt;
                    sv[r] = fma(kv, float4(delta), sv[r]);

                    float out = dot(sv[r], qv);
                    out += simd_shuffle_xor(out, 1);
                    out += simd_shuffle_xor(out, 2);
                    out += simd_shuffle_xor(out, 4);
                    out += simd_shuffle_xor(out, 8);
                    out += simd_shuffle_xor(out, 16);
                    if (lid == 0u) {
                        y_p[r] = T(out);
                    }
                }
                v_p += v_step;
                y_p += y_step;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_sg) {
        if (aligned_st) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; r++) {
                reinterpret_cast<device float4 *>(st_base + ulong(r) * 128ul)[lid] = sv[r];
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; r++) {
                device float *row_p = st_base + ulong(r) * 128ul + s_off;
                row_p[0] = sv[r].x;
                row_p[1] = sv[r].y;
                row_p[2] = sv[r].z;
                row_p[3] = sv[r].w;
            }
        }
    }
}

/* Chunked NAX block-solved Gated DeltaNet prefill for bf16/f16 (T >= 32, Dk == 128, Dv % 32 == 0).
 * Processes C = 16 tokens/chunk across BV = 32 value rows with 4 SGs (2x2 over Dv x Dk,
 * 32 FP32 state regs/lane) using 2-half FP32-accurate NAX matmul2d and direct cumulative
 * decay products (zero log/exp, safe when g_t == 0). */
template <typename T, bool NEEDS_ROW_SCALE>
__attribute__((always_inline)) static inline void dfm_gated_delta_chunked_16b_impl(
    const device T *q,
    const device T *k,
    const device T *v,
    const device uchar *g_or_a,
    const device uchar *beta_or_b,
    const device uchar *a_log,
    const device T *dt_bias,
    device float *state_rw,
    device T *y,
    constant GatedDeltaParams &p,
    threadgroup half *sm_kq,
    threadgroup float *sm_red,
    threadgroup float *sm_T,
    threadgroup float *sm_M,
    threadgroup float *sm_P,
    threadgroup float *sm_sc,
    uint2 tgid,
    uint sid,
    uint lid
) {
    uint n = tgid.y;
    ulong total_bhv = ulong(p.b) * ulong(p.hv);
    uint Dv = p.dv;
    uint dv0 = tgid.x * 32u;
    if (ulong(n) >= total_bhv || dv0 >= Dv) return;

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

    float qk_rms_eps = norm_qk ? as_type<float>(p.qk_rms_eps_bits) : 0.0f;
    float q_scale = norm_qk ? as_type<float>(p.q_scale_bits) : 1.0f;
    float k_scale = norm_qk ? as_type<float>(p.k_scale_bits) : 1.0f;
    float alog_f = dfm_gd_load_alog<T>(a_log, hv_idx, decay_from_a, alog_is_f32);
    float dt_b = decay_from_a ? float(dt_bias[hv_idx]) : 0.0f;

    uint sg_v = sid >> 1;
    uint sg_k = sid & 1u;
    uint dv_sg = dv0 + sg_v * 16u;
    uint kbase = sg_k * 64u;

    ulong q_step = (p.q_tok_stride == 0u) ? (ulong(Hk) * 128ul) : ulong(p.q_tok_stride);
    ulong q_base = ulong(b_idx) * ulong(T_len) * q_step + ulong(p.q_off) + ulong(hk_idx) * 128ul;
    ulong k_step = (p.k_tok_stride == 0u) ? (ulong(Hk) * 128ul) : ulong(p.k_tok_stride);
    ulong k_base = ulong(b_idx) * ulong(T_len) * k_step + ulong(p.k_off) + ulong(hk_idx) * 128ul;
    ulong v_step = (p.v_tok_stride == 0u) ? (ulong(Hv) * ulong(Dv)) : ulong(p.v_tok_stride);
    ulong v_base = ulong(b_idx) * ulong(T_len) * v_step + ulong(p.v_off) + ulong(hv_idx) * ulong(Dv) + ulong(dv_sg);
    ulong y_step = ulong(Hv) * ulong(Dv);
    ulong y_base = (ulong(b_idx) * ulong(T_len) * ulong(Hv) + ulong(hv_idx)) * ulong(Dv) + ulong(dv_sg);
    ulong g_step = (p.g_tok_stride == 0u) ? ulong(Hv) : ulong(p.g_tok_stride);
    ulong g_base = ulong(b_idx) * ulong(T_len) * g_step + ulong(p.g_off) + ulong(hv_idx);
    ulong b_step = (p.beta_tok_stride == 0u) ? ulong(Hv) : ulong(p.beta_tok_stride);
    ulong b_base = ulong(b_idx) * ulong(T_len) * b_step + ulong(p.beta_off) + ulong(hv_idx);
    device float *st_sg = state_rw + (ulong(n) * ulong(Dv) + ulong(dv_sg)) * 128ul + ulong(kbase);

    constexpr auto d_rd   = matmul2d_descriptor(32, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_upd  = matmul2d_descriptor(32, 16, 16, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_gram = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_m16  = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_rd,   execution_simdgroup> op_rd;
    matmul2d<d_upd,  execution_simdgroup> op_upd;
    matmul2d<d_gram, execution_simdgroup> op_gram;
    matmul2d<d_m16,  execution_simdgroup> op_m16;

    auto KQ_t   = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sm_kq, extents<int32_t, 128, 32>());
    auto K0_s   = KQ_t.slice<32, 16>(int32_t(kbase + 0u),  0);
    auto K1_s   = KQ_t.slice<32, 16>(int32_t(kbase + 32u), 0);
    auto KQ0_s  = KQ_t.slice<32, 32>(int32_t(kbase + 0u),  0);
    auto KQ1_s  = KQ_t.slice<32, 32>(int32_t(kbase + 32u), 0);
    auto K_full = KQ_t.slice<128, 16>(0, 0);
    auto Q_full = KQ_t.slice<128, 16>(0, 16);

    threadgroup float *my_red = sm_red + sg_v * 512u;
    auto HKQ_my = tensor<threadgroup float, extents<int32_t, 16, 32>, tensor_inline>(my_red, extents<int32_t, 16, 32>());
    threadgroup half *my_dhi = reinterpret_cast<threadgroup half *>(my_red);
    threadgroup half *my_dlo = my_dhi + 256u;
    auto D_hi_t = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(my_dhi, extents<int32_t, 16, 16>());
    auto D_lo_t = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(my_dlo, extents<int32_t, 16, 16>());

    auto T_hi_t = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(reinterpret_cast<threadgroup half *>(sm_T), extents<int32_t, 16, 16>());
    auto T_lo_t = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(reinterpret_cast<threadgroup half *>(sm_T) + 256u, extents<int32_t, 16, 16>());
    auto M_hi_t = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(reinterpret_cast<threadgroup half *>(sm_M), extents<int32_t, 16, 16>());
    auto M_lo_t = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(reinterpret_cast<threadgroup half *>(sm_M) + 256u, extents<int32_t, 16, 16>());

    auto S0 = op_upd.get_destination_cooperative_tensor<decltype(K0_s), decltype(D_hi_t), float>();
    auto S1 = op_upd.get_destination_cooperative_tensor<decltype(K1_s), decltype(D_hi_t), float>();

    /* Load initial recurrent state [16 Dv x 64 Dk] per SG via sm_kq staging. */
    threadgroup float *st_smem = reinterpret_cast<threadgroup float *>(sm_kq) + sid * 512u;
    for (uint kb = 0u; kb < 2u; kb++) {
        dfm_gd_load_state_tile_16x32(st_sg, st_smem, kb * 32u, lid);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (kb == 0u) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < S0.get_capacity(); ++i) {
                auto idx = S0.get_multidimensional_index(i);
                S0[i] = st_smem[uint(idx[0]) * 32u + uint(idx[1])];
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < S1.get_capacity(); ++i) {
                auto idx = S1.get_multidimensional_index(i);
                S1[i] = st_smem[uint(idx[0]) * 32u + uint(idx[1])];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c0 = 0u; c0 < T_len; c0 += 16u) {
        /* Load and normalize K (rows 0..15) and Q (rows 16..31) into sm_kq. */
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; j++) {
            uint row = sid * 8u + j;
            uint r = row & 15u;
            bool is_q = (row >= 16u);
            uint gt_idx = c0 + r;
            dfm_gd_load_kq_row_128_half<T, NEEDS_ROW_SCALE>(
                is_q ? (q + q_base + ulong(gt_idx) * q_step) : (k + k_base + ulong(gt_idx) * k_step),
                sm_kq + row * 128u,
                sm_sc + 64u + row,
                gt_idx < T_len,
                norm_qk,
                qk_rms_eps,
                is_q ? q_scale : k_scale,
                lid
            );
        }
        /* Build g, beta, cumulative decay matrix P[i, j], gamma[i], and eta[j]. */
        if (sid == 0u) {
            uint r = lid;
            uint gt_idx = c0 + r;
            bool in_chunk = (r < 16u) && (gt_idx < T_len);
            float gv = in_chunk
                ? dfm_gd_compute_g_pre<T>(g_or_a, g_base + ulong(gt_idx) * g_step, alog_f, dt_b, decay_from_a)
                : 1.0f;
            float bv = in_chunk
                ? dfm_gd_compute_beta<T>(beta_or_b, b_base + ulong(gt_idx) * b_step, beta_from_b, beta_is_f32)
                : 0.0f;
            if (r < 16u) {
                sm_sc[r] = gv;
                sm_sc[16u + r] = bv;
            }
            float g0 = simd_broadcast(gv, 0);
            float pa = 1.0f;
            for (uint i = 0u; i < 16u; i++) {
                float gi = simd_broadcast(gv, i);
                float pv = 0.0f;
                if (i == r) {
                    pa = 1.0f;
                    pv = 1.0f;
                } else if (i > r) {
                    pa *= gi;
                    pv = pa;
                }
                if (r < 16u) {
                    sm_P[i * 16u + r] = pv;
                    if (r == 0u) sm_sc[32u + i] = g0 * pa;
                }
            }
            if (r < 16u) sm_sc[48u + r] = pa;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Build T = (I + A)^{-1} on SG 0 and causal decayed QK^T matrix M on SG 2. */
        if (sid == 0u) {
            auto gkk = op_gram.get_destination_cooperative_tensor<decltype(K_full), decltype(K_full), float>();
            op_gram.run(K_full, K_full, gkk);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < gkk.get_capacity(); ++i) {
                auto idx = gkk.get_multidimensional_index(i);
                uint col = uint(idx[0]);
                uint row = uint(idx[1]);
                float sc = NEEDS_ROW_SCALE ? (sm_sc[64u + row] * sm_sc[64u + col]) : 1.0f;
                sm_T[row * 16u + col] = (col < row) ? (sm_sc[16u + row] * sm_P[row * 16u + col] * (gkk[i] * sc)) : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            dfm_gd_invert_unit_lower_16(sm_T, lid);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float vals[8];
            float lm = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; i++) {
                vals[i] = sm_T[i * 32u + lid];
                lm = max(lm, fabs(vals[i]));
            }
            float inv_s, s_hi;
            dfm_gd_pow2_scale_2half(simd_max(lm), inv_s, s_hi);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half *th = reinterpret_cast<threadgroup half *>(sm_T);
            threadgroup half *tl = th + 256u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; i++) {
                float sv = vals[i] * inv_s;
                half hh = half(sv);
                th[i * 32u + lid] = hh;
                tl[i * 32u + lid] = dfm_gd_half_lo_residual(sv, hh);
            }
            if (lid == 0u) sm_sc[100u] = s_hi;
        } else if (sid == 2u) {
            auto gqk = op_gram.get_destination_cooperative_tensor<decltype(Q_full), decltype(K_full), float>();
            op_gram.run(Q_full, K_full, gqk);
            float lm = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < gqk.get_capacity(); ++i) {
                auto idx = gqk.get_multidimensional_index(i);
                uint col = uint(idx[0]);
                uint row = uint(idx[1]);
                float sc = NEEDS_ROW_SCALE ? (sm_sc[80u + row] * sm_sc[64u + col]) : 1.0f;
                float mv = (col <= row) ? (sm_P[row * 16u + col] * (gqk[i] * sc)) : 0.0f;
                sm_M[row * 16u + col] = mv;
                lm = max(lm, fabs(mv));
            }
            float inv_s, s_hi;
            dfm_gd_pow2_scale_2half(simd_max(lm), inv_s, s_hi);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float vals[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; i++) vals[i] = sm_M[i * 32u + lid];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half *mh = reinterpret_cast<threadgroup half *>(sm_M);
            threadgroup half *ml = mh + 256u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; i++) {
                float sv = vals[i] * inv_s;
                half hh = half(sv);
                mh[i * 32u + lid] = hh;
                ml[i * 32u + lid] = dfm_gd_half_lo_residual(sv, hh);
            }
            if (lid == 0u) sm_sc[102u] = s_hi;
        }

        /* Compute inter-chunk state projections [H_K; H_Q] = [K; Q] @ S^T via 2-half NAX. */
        float lm_s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S0.get_capacity(); ++i) {
            lm_s = max(lm_s, max(fabs(S0[i]), fabs(S1[i])));
        }
        float inv_ss, s_hi_s;
        dfm_gd_pow2_scale_2half(simd_max(lm_s), inv_ss, s_hi_s);

        auto r_hi = op_rd.get_right_input_cooperative_tensor<half, half, float>();
        auto r_lo = op_rd.get_right_input_cooperative_tensor<half, half, float>();
        auto hkq_hi = op_rd.get_destination_cooperative_tensor<decltype(KQ0_s), decltype(r_hi), float>();
        auto hkq_lo = op_rd.get_destination_cooperative_tensor<decltype(KQ0_s), decltype(r_hi), float>();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < hkq_hi.get_capacity(); ++i) {
            hkq_hi[i] = 0.0f;
            hkq_lo[i] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S0.get_capacity(); ++i) {
            float sv = S0[i] * inv_ss;
            half hh = half(sv);
            r_hi[i] = hh;
            r_lo[i] = dfm_gd_half_lo_residual(sv, hh);
        }
        op_rd.run(KQ0_s, r_hi, hkq_hi);
        op_rd.run(KQ0_s, r_lo, hkq_lo);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S1.get_capacity(); ++i) {
            float sv = S1[i] * inv_ss;
            half hh = half(sv);
            r_hi[i] = hh;
            r_lo[i] = dfm_gd_half_lo_residual(sv, hh);
        }
        op_rd.run(KQ1_s, r_hi, hkq_hi);
        op_rd.run(KQ1_s, r_lo, hkq_lo);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < hkq_hi.get_capacity(); ++i) {
            hkq_hi[i] = fma(hkq_lo[i], 1.0f / 2048.0f, hkq_hi[i]) * s_hi_s;
        }

        if (sg_k == 1u) {
            hkq_hi.store(HKQ_my);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Reduce split-K projections, solve Delta = T @ RHS, emit Y, and stage Delta_dec. */
        if (sg_k == 0u) {
            float lm_r = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < hkq_hi.get_capacity(); ++i) {
                auto idx = hkq_hi.get_multidimensional_index(i);
                uint row = uint(idx[1]);
                uint col = uint(idx[0]);
                if (row < 16u) {
                    float ks_r = NEEDS_ROW_SCALE ? sm_sc[64u + row] : 1.0f;
                    float hk_tot = (hkq_hi[i] + my_red[row * 16u + col]) * ks_r;
                    uint gt_idx = c0 + row;
                    float vv = (gt_idx < T_len) ? float(v[v_base + ulong(gt_idx) * v_step + col]) : 0.0f;
                    float rv = sm_sc[16u + row] * (vv - sm_sc[32u + row] * hk_tot);
                    my_red[row * 16u + col] = rv;
                    lm_r = max(lm_r, fabs(rv));
                } else {
                    uint r = row - 16u;
                    float qs_r = NEEDS_ROW_SCALE ? sm_sc[80u + r] : 1.0f;
                    my_red[256u + r * 16u + col] =
                        sm_sc[32u + r] * qs_r * (hkq_hi[i] + my_red[256u + r * 16u + col]);
                }
            }
            float inv_sr, s_hi_r;
            dfm_gd_pow2_scale_2half(simd_max(lm_r), inv_sr, s_hi_r);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float4 ra = float4(my_red[0u * 32u + lid], my_red[1u * 32u + lid], my_red[2u * 32u + lid], my_red[3u * 32u + lid]) * inv_sr;
            float4 rb = float4(my_red[4u * 32u + lid], my_red[5u * 32u + lid], my_red[6u * 32u + lid], my_red[7u * 32u + lid]) * inv_sr;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            half4 rha = half4(ra);
            half4 rhb = half4(rb);
            my_dhi[0u * 32u + lid] = rha.x; my_dlo[0u * 32u + lid] = dfm_gd_half_lo_residual(ra.x, rha.x);
            my_dhi[1u * 32u + lid] = rha.y; my_dlo[1u * 32u + lid] = dfm_gd_half_lo_residual(ra.y, rha.y);
            my_dhi[2u * 32u + lid] = rha.z; my_dlo[2u * 32u + lid] = dfm_gd_half_lo_residual(ra.z, rha.z);
            my_dhi[3u * 32u + lid] = rha.w; my_dlo[3u * 32u + lid] = dfm_gd_half_lo_residual(ra.w, rha.w);
            my_dhi[4u * 32u + lid] = rhb.x; my_dlo[4u * 32u + lid] = dfm_gd_half_lo_residual(rb.x, rhb.x);
            my_dhi[5u * 32u + lid] = rhb.y; my_dlo[5u * 32u + lid] = dfm_gd_half_lo_residual(rb.y, rhb.y);
            my_dhi[6u * 32u + lid] = rhb.z; my_dlo[6u * 32u + lid] = dfm_gd_half_lo_residual(rb.z, rhb.z);
            my_dhi[7u * 32u + lid] = rhb.w; my_dlo[7u * 32u + lid] = dfm_gd_half_lo_residual(rb.w, rhb.w);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            auto delta_c = op_m16.get_destination_cooperative_tensor<decltype(T_hi_t), decltype(D_hi_t), float>();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) delta_c[i] = 0.0f;
            op_m16.run(T_hi_t, D_lo_t, delta_c);
            op_m16.run(T_lo_t, D_hi_t, delta_c);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) delta_c[i] *= (1.0f / 2048.0f);
            op_m16.run(T_hi_t, D_hi_t, delta_c);
            float t_r_scale = sm_sc[100u] * s_hi_r;
            float lm_d = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) {
                float dv = delta_c[i] * t_r_scale;
                delta_c[i] = dv;
                lm_d = max(lm_d, fabs(dv));
            }
            float inv_sd, s_hi_d;
            dfm_gd_pow2_scale_2half(simd_max(lm_d), inv_sd, s_hi_d);

            auto r16_hi = op_m16.get_right_input_cooperative_tensor<half, half, float>();
            auto r16_lo = op_m16.get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) {
                float sv = delta_c[i] * inv_sd;
                half hh = half(sv);
                r16_hi[i] = hh;
                r16_lo[i] = dfm_gd_half_lo_residual(sv, hh);
            }
            auto y_intra = op_m16.get_destination_cooperative_tensor<decltype(M_hi_t), decltype(r16_hi), float>();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < y_intra.get_capacity(); ++i) y_intra[i] = 0.0f;
            op_m16.run(M_hi_t, r16_lo, y_intra);
            op_m16.run(M_lo_t, r16_hi, y_intra);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < y_intra.get_capacity(); ++i) y_intra[i] *= (1.0f / 2048.0f);
            op_m16.run(M_hi_t, r16_hi, y_intra);
            float m_d_scale = sm_sc[102u] * s_hi_d;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < y_intra.get_capacity(); ++i) {
                auto idx = y_intra.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                uint c = uint(idx[0]);
                if (c0 + r < T_len) {
                    y[y_base + ulong(c0 + r) * y_step + c] =
                        T(fma(y_intra[i], m_d_scale, my_red[256u + r * 16u + c]));
                }
            }

            float lm_dk = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) {
                auto idx = delta_c.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                float ks_r = NEEDS_ROW_SCALE ? sm_sc[64u + r] : 1.0f;
                float dkv = delta_c[i] * (sm_sc[48u + r] * ks_r);
                delta_c[i] = dkv;
                lm_dk = max(lm_dk, fabs(dkv));
            }
            float inv_sdk, s_hi_dk;
            dfm_gd_pow2_scale_2half(simd_max(lm_dk), inv_sdk, s_hi_dk);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) {
                auto idx = delta_c.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                uint c = uint(idx[0]);
                float sv = delta_c[i] * inv_sdk;
                half hh = half(sv);
                my_dhi[r * 16u + c] = hh;
                my_dlo[r * 16u + c] = dfm_gd_half_lo_residual(sv, hh);
            }
            if (lid == 0u) sm_sc[104u + sg_v] = s_hi_dk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Update recurrent state S = gamma_end * S + K^T @ Delta_dec via 2-half NAX. */
        float gamma_end = sm_sc[32u + 15u];
        float s_hi_dk = sm_sc[104u + sg_v];
        auto u = op_upd.get_destination_cooperative_tensor<decltype(K0_s), decltype(D_hi_t), float>();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < u.get_capacity(); ++i) u[i] = 0.0f;
        op_upd.run(K0_s, D_lo_t, u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < u.get_capacity(); ++i) u[i] *= (1.0f / 2048.0f);
        op_upd.run(K0_s, D_hi_t, u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S0.get_capacity(); ++i) S0[i] = fma(S0[i], gamma_end, u[i] * s_hi_dk);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < u.get_capacity(); ++i) u[i] = 0.0f;
        op_upd.run(K1_s, D_lo_t, u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < u.get_capacity(); ++i) u[i] *= (1.0f / 2048.0f);
        op_upd.run(K1_s, D_hi_t, u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S1.get_capacity(); ++i) S1[i] = fma(S1[i], gamma_end, u[i] * s_hi_dk);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Store updated recurrent state back to global memory via sm_kq staging. */
    for (uint kb = 0u; kb < 2u; kb++) {
        if (kb == 0u) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < S0.get_capacity(); ++i) {
                auto idx = S0.get_multidimensional_index(i);
                st_smem[uint(idx[0]) * 32u + uint(idx[1])] = S0[i];
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < S1.get_capacity(); ++i) {
                auto idx = S1.get_multidimensional_index(i);
                st_smem[uint(idx[0]) * 32u + uint(idx[1])] = S1[i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        dfm_gd_store_state_tile_16x32(st_sg, st_smem, kb * 32u, lid);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Chunked NAX block-solved Gated DeltaNet prefill for native FP32 (T >= 32, Dk == 128, Dv % 32 == 0). */
__attribute__((always_inline)) static inline void dfm_gated_delta_chunked_f32_impl(
    const device float *q,
    const device float *k,
    const device float *v,
    const device uchar *g_or_a,
    const device uchar *beta_or_b,
    const device uchar *a_log,
    const device float *dt_bias,
    device float *state_rw,
    device float *y,
    constant GatedDeltaParams &p,
    threadgroup float *sm_kq,
    threadgroup float *sm_red,
    threadgroup float *sm_T,
    threadgroup float *sm_M,
    threadgroup float *sm_P,
    threadgroup float *sm_sc,
    uint2 tgid,
    uint sid,
    uint lid
) {
    uint n = tgid.y;
    ulong total_bhv = ulong(p.b) * ulong(p.hv);
    uint Dv = p.dv;
    uint dv0 = tgid.x * 32u;
    if (ulong(n) >= total_bhv || dv0 >= Dv) return;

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

    float qk_rms_eps = norm_qk ? as_type<float>(p.qk_rms_eps_bits) : 0.0f;
    float q_scale = norm_qk ? as_type<float>(p.q_scale_bits) : 1.0f;
    float k_scale = norm_qk ? as_type<float>(p.k_scale_bits) : 1.0f;
    float alog_f = dfm_gd_load_alog<float>(a_log, hv_idx, decay_from_a, alog_is_f32);
    float dt_b = decay_from_a ? dt_bias[hv_idx] : 0.0f;

    uint sg_v = sid >> 1;
    uint sg_k = sid & 1u;
    uint dv_sg = dv0 + sg_v * 16u;
    uint kbase = sg_k * 64u;

    ulong q_step = (p.q_tok_stride == 0u) ? (ulong(Hk) * 128ul) : ulong(p.q_tok_stride);
    ulong q_base = ulong(b_idx) * ulong(T_len) * q_step + ulong(p.q_off) + ulong(hk_idx) * 128ul;
    ulong k_step = (p.k_tok_stride == 0u) ? (ulong(Hk) * 128ul) : ulong(p.k_tok_stride);
    ulong k_base = ulong(b_idx) * ulong(T_len) * k_step + ulong(p.k_off) + ulong(hk_idx) * 128ul;
    ulong v_step = (p.v_tok_stride == 0u) ? (ulong(Hv) * ulong(Dv)) : ulong(p.v_tok_stride);
    ulong v_base = ulong(b_idx) * ulong(T_len) * v_step + ulong(p.v_off) + ulong(hv_idx) * ulong(Dv) + ulong(dv_sg);
    ulong y_step = ulong(Hv) * ulong(Dv);
    ulong y_base = (ulong(b_idx) * ulong(T_len) * ulong(Hv) + ulong(hv_idx)) * ulong(Dv) + ulong(dv_sg);
    ulong g_step = (p.g_tok_stride == 0u) ? ulong(Hv) : ulong(p.g_tok_stride);
    ulong g_base = ulong(b_idx) * ulong(T_len) * g_step + ulong(p.g_off) + ulong(hv_idx);
    ulong b_step = (p.beta_tok_stride == 0u) ? ulong(Hv) : ulong(p.beta_tok_stride);
    ulong b_base = ulong(b_idx) * ulong(T_len) * b_step + ulong(p.beta_off) + ulong(hv_idx);
    device float *st_sg = state_rw + (ulong(n) * ulong(Dv) + ulong(dv_sg)) * 128ul + ulong(kbase);

    constexpr auto d_rd   = matmul2d_descriptor(32, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_upd  = matmul2d_descriptor(32, 16, 16, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_gram = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_m16  = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_rd,   execution_simdgroup> op_rd;
    matmul2d<d_upd,  execution_simdgroup> op_upd;
    matmul2d<d_gram, execution_simdgroup> op_gram;
    matmul2d<d_m16,  execution_simdgroup> op_m16;

    auto KQ_t   = tensor<threadgroup float, extents<int32_t, 128, 32>, tensor_inline>(sm_kq, extents<int32_t, 128, 32>());
    auto K0_s   = KQ_t.slice<32, 16>(int32_t(kbase + 0u),  0);
    auto K1_s   = KQ_t.slice<32, 16>(int32_t(kbase + 32u), 0);
    auto KQ0_s  = KQ_t.slice<32, 32>(int32_t(kbase + 0u),  0);
    auto KQ1_s  = KQ_t.slice<32, 32>(int32_t(kbase + 32u), 0);
    auto K_full = KQ_t.slice<128, 16>(0, 0);
    auto Q_full = KQ_t.slice<128, 16>(0, 16);

    threadgroup float *my_red = sm_red + sg_v * 512u;
    auto HKQ_my = tensor<threadgroup float, extents<int32_t, 16, 32>, tensor_inline>(my_red, extents<int32_t, 16, 32>());
    auto D_f_t  = tensor<threadgroup float, extents<int32_t, 16, 16>, tensor_inline>(my_red, extents<int32_t, 16, 16>());
    auto T_f_t  = tensor<threadgroup float, extents<int32_t, 16, 16>, tensor_inline>(sm_T, extents<int32_t, 16, 16>());
    auto M_f_t  = tensor<threadgroup float, extents<int32_t, 16, 16>, tensor_inline>(sm_M, extents<int32_t, 16, 16>());

    auto S0 = op_upd.get_destination_cooperative_tensor<decltype(K0_s), decltype(D_f_t), float>();
    auto S1 = op_upd.get_destination_cooperative_tensor<decltype(K1_s), decltype(D_f_t), float>();

    threadgroup float *st_smem = sm_kq + sid * 512u;
    for (uint kb = 0u; kb < 2u; kb++) {
        dfm_gd_load_state_tile_16x32(st_sg, st_smem, kb * 32u, lid);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (kb == 0u) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < S0.get_capacity(); ++i) {
                auto idx = S0.get_multidimensional_index(i);
                S0[i] = st_smem[uint(idx[0]) * 32u + uint(idx[1])];
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < S1.get_capacity(); ++i) {
                auto idx = S1.get_multidimensional_index(i);
                S1[i] = st_smem[uint(idx[0]) * 32u + uint(idx[1])];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c0 = 0u; c0 < T_len; c0 += 16u) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; j++) {
            uint row = sid * 8u + j;
            uint r = row & 15u;
            bool is_q = (row >= 16u);
            uint gt_idx = c0 + r;
            dfm_gd_load_kq_row_128_f32(
                is_q ? (q + q_base + ulong(gt_idx) * q_step) : (k + k_base + ulong(gt_idx) * k_step),
                sm_kq + row * 128u,
                gt_idx < T_len,
                norm_qk,
                qk_rms_eps,
                is_q ? q_scale : k_scale,
                lid
            );
        }
        if (sid == 0u) {
            uint r = lid;
            uint gt_idx = c0 + r;
            bool in_chunk = (r < 16u) && (gt_idx < T_len);
            float gv = in_chunk
                ? dfm_gd_compute_g_pre<float>(g_or_a, g_base + ulong(gt_idx) * g_step, alog_f, dt_b, decay_from_a)
                : 1.0f;
            float bv = in_chunk
                ? dfm_gd_compute_beta<float>(beta_or_b, b_base + ulong(gt_idx) * b_step, beta_from_b, beta_is_f32)
                : 0.0f;
            if (r < 16u) {
                sm_sc[r] = gv;
                sm_sc[16u + r] = bv;
            }
            float g0 = simd_broadcast(gv, 0);
            float pa = 1.0f;
            for (uint i = 0u; i < 16u; i++) {
                float gi = simd_broadcast(gv, i);
                float pv = 0.0f;
                if (i == r) {
                    pa = 1.0f;
                    pv = 1.0f;
                } else if (i > r) {
                    pa *= gi;
                    pv = pa;
                }
                if (r < 16u) {
                    sm_P[i * 16u + r] = pv;
                    if (r == 0u) sm_sc[32u + i] = g0 * pa;
                }
            }
            if (r < 16u) sm_sc[48u + r] = pa;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sid == 0u) {
            auto gkk = op_gram.get_destination_cooperative_tensor<decltype(K_full), decltype(K_full), float>();
            op_gram.run(K_full, K_full, gkk);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < gkk.get_capacity(); ++i) {
                auto idx = gkk.get_multidimensional_index(i);
                uint col = uint(idx[0]);
                uint row = uint(idx[1]);
                sm_T[row * 16u + col] = (col < row) ? (sm_sc[16u + row] * sm_P[row * 16u + col] * gkk[i]) : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            dfm_gd_invert_unit_lower_16(sm_T, lid);
        } else if (sid == 2u) {
            auto gqk = op_gram.get_destination_cooperative_tensor<decltype(Q_full), decltype(K_full), float>();
            op_gram.run(Q_full, K_full, gqk);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < gqk.get_capacity(); ++i) {
                auto idx = gqk.get_multidimensional_index(i);
                uint col = uint(idx[0]);
                uint row = uint(idx[1]);
                sm_M[row * 16u + col] = (col <= row) ? (sm_P[row * 16u + col] * gqk[i]) : 0.0f;
            }
        }

        auto r_f = op_rd.get_right_input_cooperative_tensor<float, float, float>();
        auto hkq = op_rd.get_destination_cooperative_tensor<decltype(KQ0_s), decltype(r_f), float>();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < hkq.get_capacity(); ++i) hkq[i] = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S0.get_capacity(); ++i) r_f[i] = S0[i];
        op_rd.run(KQ0_s, r_f, hkq);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S1.get_capacity(); ++i) r_f[i] = S1[i];
        op_rd.run(KQ1_s, r_f, hkq);

        if (sg_k == 1u) {
            hkq.store(HKQ_my);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_k == 0u) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < hkq.get_capacity(); ++i) {
                auto idx = hkq.get_multidimensional_index(i);
                uint row = uint(idx[1]);
                uint col = uint(idx[0]);
                if (row < 16u) {
                    float hk_tot = hkq[i] + my_red[row * 16u + col];
                    uint gt_idx = c0 + row;
                    float vv = (gt_idx < T_len) ? v[v_base + ulong(gt_idx) * v_step + col] : 0.0f;
                    my_red[row * 16u + col] = sm_sc[16u + row] * (vv - sm_sc[32u + row] * hk_tot);
                } else {
                    uint r = row - 16u;
                    my_red[256u + r * 16u + col] = sm_sc[32u + r] * (hkq[i] + my_red[256u + r * 16u + col]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto delta_c = op_m16.get_destination_cooperative_tensor<decltype(T_f_t), decltype(D_f_t), float>();
            op_m16.run(T_f_t, D_f_t, delta_c);
            delta_c.store(D_f_t);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto y_intra = op_m16.get_destination_cooperative_tensor<decltype(M_f_t), decltype(D_f_t), float>();
            op_m16.run(M_f_t, D_f_t, y_intra);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < y_intra.get_capacity(); ++i) {
                auto idx = y_intra.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                uint c = uint(idx[0]);
                if (c0 + r < T_len) {
                    y[y_base + ulong(c0 + r) * y_step + c] = y_intra[i] + my_red[256u + r * 16u + c];
                }
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) {
                auto idx = delta_c.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                uint c = uint(idx[0]);
                my_red[r * 16u + c] = delta_c[i] * sm_sc[48u + r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gamma_end = sm_sc[32u + 15u];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S0.get_capacity(); ++i) {
            S0[i] *= gamma_end;
            S1[i] *= gamma_end;
        }
        op_upd.run(K0_s, D_f_t, S0);
        op_upd.run(K1_s, D_f_t, S1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint kb = 0u; kb < 2u; kb++) {
        if (kb == 0u) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < S0.get_capacity(); ++i) {
                auto idx = S0.get_multidimensional_index(i);
                st_smem[uint(idx[0]) * 32u + uint(idx[1])] = S0[i];
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < S1.get_capacity(); ++i) {
                auto idx = S1.get_multidimensional_index(i);
                st_smem[uint(idx[0]) * 32u + uint(idx[1])] = S1[i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        dfm_gd_store_state_tile_16x32(st_sg, st_smem, kb * 32u, lid);
        simdgroup_barrier(mem_flags::mem_threadgroup);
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

    ulong q_step = (p.q_tok_stride == 0u) ? (ulong(Hk) * ulong(Dk)) : ulong(p.q_tok_stride);
    ulong q_base = ulong(b_idx) * ulong(T_len) * q_step + ulong(p.q_off) + ulong(hk_idx) * ulong(Dk);
    ulong k_step = (p.k_tok_stride == 0u) ? (ulong(Hk) * ulong(Dk)) : ulong(p.k_tok_stride);
    ulong k_base = ulong(b_idx) * ulong(T_len) * k_step + ulong(p.k_off) + ulong(hk_idx) * ulong(Dk);
    ulong v_step = (p.v_tok_stride == 0u) ? (ulong(Hv) * ulong(Dv)) : ulong(p.v_tok_stride);
    ulong v_base = ulong(b_idx) * ulong(T_len) * v_step + ulong(p.v_off) + ulong(hv_idx) * ulong(Dv);
    ulong y_step = ulong(Hv) * ulong(Dv);
    ulong y_base = (ulong(b_idx) * ulong(T_len) * ulong(Hv) + ulong(hv_idx)) * ulong(Dv);
    ulong g_step = (p.g_tok_stride == 0u) ? ulong(Hv) : ulong(p.g_tok_stride);
    ulong g_base = ulong(b_idx) * ulong(T_len) * g_step + ulong(p.g_off) + ulong(hv_idx);
    ulong b_step = (p.beta_tok_stride == 0u) ? ulong(Hv) : ulong(p.beta_tok_stride);
    ulong b_base = ulong(b_idx) * ulong(T_len) * b_step + ulong(p.beta_off) + ulong(hv_idx);
    ulong mask_base = ulong(b_idx) * ulong(T_len);

    device float *st_ptr = state_rw + (ulong(n) * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);

    const device T *q_p = q + q_base;
    const device T *k_p = k + k_base;
    const device T *v_p = v + v_base;
    device T *y_p = y + y_base;
    ulong g_idx = g_base;
    ulong b_idx_el = b_base;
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
                gt = dfm_gd_compute_g_pre<T>(g_or_a, g_idx, alog_f, dt_b, decay_from_a);
                bt = dfm_gd_compute_beta<T>(beta_or_b, b_idx_el, beta_from_b, beta_is_f32);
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

            q_p += q_step;
            k_p += k_step;
            v_p += v_step;
            y_p += y_step;
            g_idx += g_step;
            b_idx_el += b_step;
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
                gt = dfm_gd_compute_g_pre<T>(g_or_a, g_idx, alog_f, dt_b, decay_from_a);
                bt = dfm_gd_compute_beta<T>(beta_or_b, b_idx_el, beta_from_b, beta_is_f32);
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

        q_p += q_step;
        k_p += k_step;
        v_p += v_step;
        y_p += y_step;
        g_idx += g_step;
        b_idx_el += b_step;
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
}

DEFINE_GATED_DELTA_STEP(bf16, bfloat)
DEFINE_GATED_DELTA_STEP(f16,  half)
DEFINE_GATED_DELTA_STEP(f32,  float)

#define DEFINE_GATED_DELTA_PACKED_16B(SFX, T, NEEDS_ROW_SCALE)                            \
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
    (void)mask;                                                                           \
    alignas(16) threadgroup half  sm_kq[32 * 128];                                        \
    alignas(16) threadgroup float sm_red[2 * 512];                                        \
    alignas(16) threadgroup float sm_T[256];                                              \
    alignas(16) threadgroup float sm_M[256];                                              \
    alignas(16) threadgroup float sm_P[256];                                              \
    threadgroup float sm_sc[128];                                                         \
    if (p.t >= 16u && (p.dv & 31u) == 0u) {                                               \
        dfm_gated_delta_chunked_16b_impl<T, NEEDS_ROW_SCALE>(                             \
            q, k, v, g_or_a, beta_or_b, a_log, dt_bias, state_rw, y, p,                   \
            sm_kq, sm_red, sm_T, sm_M, sm_P, sm_sc, tgid, sid, lid                        \
        );                                                                                \
    } else {                                                                              \
        dfm_gated_delta_small_t_impl<T>(                                                  \
            q, k, v, g_or_a, beta_or_b, a_log, dt_bias, state_rw, y, p,                   \
            reinterpret_cast<threadgroup float *>(sm_kq), sm_sc, tgid, sid, lid           \
        );                                                                                \
    }                                                                                     \
}

DEFINE_GATED_DELTA_PACKED_16B(bf16, bfloat, true)
DEFINE_GATED_DELTA_PACKED_16B(f16,  half,   false)

/* =========================================================================
 * Two-Pass Factorized Chunked NAX Gated DeltaNet Prefill (bf16 / f16)
 *
 * Pass 1 (dfm_m4_gdn_precompute_{bf16,f16}): Hk-grouped 4-SG chunk precompute.
 *   Loads and normalizes K/Q once per (b, hk, chunk), computes shared K@K^T
 *   and Q@K^T Gram matrices once per Hk group, then computes per-Hv decay
 *   products, T = (I + A)^{-1}, M = P * QK^T, and pre-multiplied row scales
 *   in 2560-byte (64B-aligned) chunk records across all (T/16) * B * Hk TGs.
 *
 * Pass 2 (dfm_m4_gdn_scan_{bf16,f16}): BV=16, 2-SG double-buffered chunk scan.
 *   Reads precomputed KQ and TM tensors directly from device memory (L2/SLC)
 *   with only 4,112 B of double-buffered threadgroup memory and 2 barriers per
 *   chunk, doubling grid parallelism across Dv/16 value tiles.
 *
 * Chunk TM record layout (2560 B = 1280 half = 640 float):
 *   half  [0..255]:   T_hi (16x16)     half  [256..511]: T_lo (16x16)
 *   half  [512..767]: M_hi (16x16)     half  [768..1023]: M_lo (16x16)
 *   float [512..527]: beta[16]         float [528..543]: gamma[16]
 *   float [544..559]: eta_ks[16]       float [560..575]: ks[16]
 *   float [576..591]: gamma_qs[16]     float [592..594]: s_T, s_M, gamma_end
 * ========================================================================= */

template <typename T, bool NEEDS_ROW_SCALE>
__attribute__((always_inline)) static inline void dfm_gdn_precompute_16b_impl(
    const device T *q,
    const device T *k,
    const device uchar *g_or_a,
    const device uchar *beta_or_b,
    const device uchar *a_log,
    const device T *dt_bias,
    device half *kq_out,
    device uchar *tm_out,
    constant GatedDeltaParams &p,
    threadgroup half *sm_kq,
    threadgroup float *sm_gkk,
    threadgroup float *sm_gqk,
    threadgroup float *sm_T,
    threadgroup float *sm_P,
    threadgroup float *sm_sc,
    uint2 tgid,
    uint sid,
    uint lid
) {
    uint c_idx = tgid.x;
    uint bhk = tgid.y;
    uint num_chunks = (p.t + 15u) >> 4;
    if (c_idx >= num_chunks || ulong(bhk) >= ulong(p.b) * ulong(p.hk)) return;

    uint b_idx = bhk / p.hk;
    uint hk_idx = bhk - b_idx * p.hk;
    uint ratio = p.hv / p.hk;
    uint hv_base = hk_idx * ratio;
    uint T_len = p.t;
    uint Hk = p.hk;
    uint Hv = p.hv;
    uint c0 = c_idx * 16u;

    bool norm_qk = (p.flags & 1u) != 0u;
    bool decay_from_a = (p.flags & 2u) != 0u;
    bool beta_from_b = (p.flags & 4u) != 0u;
    bool beta_is_f32 = (p.flags & 8u) != 0u;
    bool alog_is_f32 = (p.flags & 16u) != 0u;

    float qk_rms_eps = norm_qk ? as_type<float>(p.qk_rms_eps_bits) : 0.0f;
    float q_scale = norm_qk ? as_type<float>(p.q_scale_bits) : 1.0f;
    float k_scale = norm_qk ? as_type<float>(p.k_scale_bits) : 1.0f;

    ulong q_step = (p.q_tok_stride == 0u) ? (ulong(Hk) * 128ul) : ulong(p.q_tok_stride);
    ulong q_base = ulong(b_idx) * ulong(T_len) * q_step + ulong(p.q_off) + ulong(hk_idx) * 128ul;
    ulong k_step = (p.k_tok_stride == 0u) ? (ulong(Hk) * 128ul) : ulong(p.k_tok_stride);
    ulong k_base = ulong(b_idx) * ulong(T_len) * k_step + ulong(p.k_off) + ulong(hk_idx) * 128ul;
    ulong g_step = (p.g_tok_stride == 0u) ? ulong(Hv) : ulong(p.g_tok_stride);
    ulong b_step = (p.beta_tok_stride == 0u) ? ulong(Hv) : ulong(p.beta_tok_stride);

    threadgroup float *sm_kq_sc = sm_sc + 128u;
    device half *kq_dst = kq_out + (ulong(bhk) * ulong(num_chunks) + ulong(c_idx)) * 4096ul;

    /* Load and normalize K (rows 0..15) and Q (rows 16..31) once per Hk group. */
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; j++) {
        uint row = sid * 8u + j;
        uint r = row & 15u;
        bool is_q = (row >= 16u);
        uint gt_idx = c0 + r;
        dfm_gd_load_kq_row_128_half<T, NEEDS_ROW_SCALE>(
            is_q ? (q + q_base + ulong(gt_idx) * q_step) : (k + k_base + ulong(gt_idx) * k_step),
            sm_kq + row * 128u,
            sm_kq_sc + row,
            gt_idx < T_len,
            norm_qk,
            qk_rms_eps,
            is_q ? q_scale : k_scale,
            lid
        );
        reinterpret_cast<device half4 *>(kq_dst + row * 128u)[lid] =
            reinterpret_cast<threadgroup half4 *>(sm_kq + row * 128u)[lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Compute shared K@K^T (SG 0) and Q@K^T (SG 1) Gram matrices once per Hk group. */
    constexpr auto d_gram = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_gram, execution_simdgroup> op_gram;
    auto KQ_t   = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sm_kq, extents<int32_t, 128, 32>());
    auto K_full = KQ_t.slice<128, 16>(0, 0);
    auto Q_full = KQ_t.slice<128, 16>(0, 16);

    if (sid == 0u) {
        auto gkk = op_gram.get_destination_cooperative_tensor<decltype(K_full), decltype(K_full), float>();
        op_gram.run(K_full, K_full, gkk);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < gkk.get_capacity(); ++i) {
            auto idx = gkk.get_multidimensional_index(i);
            uint col = uint(idx[0]);
            uint row = uint(idx[1]);
            float sc = NEEDS_ROW_SCALE ? (sm_kq_sc[row] * sm_kq_sc[col]) : 1.0f;
            sm_gkk[row * 16u + col] = (col < row) ? (gkk[i] * sc) : 0.0f;
        }
    } else if (sid == 1u) {
        auto gqk = op_gram.get_destination_cooperative_tensor<decltype(Q_full), decltype(K_full), float>();
        op_gram.run(Q_full, K_full, gqk);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < gqk.get_capacity(); ++i) {
            auto idx = gqk.get_multidimensional_index(i);
            uint col = uint(idx[0]);
            uint row = uint(idx[1]);
            float sc = NEEDS_ROW_SCALE ? (sm_kq_sc[16u + row] * sm_kq_sc[col]) : 1.0f;
            sm_gqk[row * 16u + col] = (col <= row) ? (gqk[i] * sc) : 0.0f;
        }
    }

    for (uint rr = 0u; rr < ratio; rr += 2u) {
        if (sid >= 2u) {
            uint h_slot = sid - 2u;
            uint r_off = rr + h_slot;
            if (r_off < ratio) {
                uint hv_idx = hv_base + r_off;
                float alog_f = dfm_gd_load_alog<T>(a_log, hv_idx, decay_from_a, alog_is_f32);
                float dt_b = decay_from_a ? float(dt_bias[hv_idx]) : 0.0f;
                ulong g_base = ulong(b_idx) * ulong(T_len) * g_step + ulong(p.g_off) + ulong(hv_idx);
                ulong b_base = ulong(b_idx) * ulong(T_len) * b_step + ulong(p.beta_off) + ulong(hv_idx);
                uint r = lid;
                uint gt_idx = c0 + r;
                bool in_chunk = (r < 16u) && (gt_idx < T_len);
                float gv = in_chunk
                    ? dfm_gd_compute_g_pre<T>(g_or_a, g_base + ulong(gt_idx) * g_step, alog_f, dt_b, decay_from_a)
                    : 1.0f;
                float bv = in_chunk
                    ? dfm_gd_compute_beta<T>(beta_or_b, b_base + ulong(gt_idx) * b_step, beta_from_b, beta_is_f32)
                    : 0.0f;
                threadgroup float *my_sc = sm_sc + h_slot * 64u;
                threadgroup float *my_P  = sm_P  + h_slot * 256u;
                if (r < 16u) {
                    my_sc[r] = gv;
                    my_sc[16u + r] = bv;
                }
                float g0 = simd_broadcast(gv, 0);
                float pa = 1.0f;
                for (uint i = 0u; i < 16u; i++) {
                    float gi = simd_broadcast(gv, i);
                    float pv = 0.0f;
                    if (i == r) {
                        pa = 1.0f;
                        pv = 1.0f;
                    } else if (i > r) {
                        pa *= gi;
                        pv = pa;
                    }
                    if (r < 16u) {
                        my_P[i * 16u + r] = pv;
                        if (r == 0u) my_sc[32u + i] = g0 * pa;
                    }
                }
                if (r < 16u) my_sc[48u + r] = pa;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint h_slot = sid >> 1;
        bool is_M = (sid & 1u) != 0u;
        uint r_off = rr + h_slot;
        if (r_off < ratio) {
            uint hv_idx = hv_base + r_off;
            uint n = b_idx * Hv + hv_idx;
            device uchar *tm_base = tm_out + (ulong(n) * ulong(num_chunks) + ulong(c_idx)) * 2560ul;
            device half  *tm_h = reinterpret_cast<device half *>(tm_base);
            device float *tm_f = reinterpret_cast<device float *>(tm_base);
            threadgroup float *my_sc = sm_sc + h_slot * 64u;
            threadgroup float *my_P  = sm_P  + h_slot * 256u;
            if (!is_M) {
                threadgroup float *my_T = sm_T + h_slot * 256u;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; i++) {
                    uint idx_lin = i * 32u + lid;
                    uint row = idx_lin >> 4;
                    my_T[idx_lin] = my_sc[16u + row] * my_P[idx_lin] * sm_gkk[idx_lin];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                dfm_gd_invert_unit_lower_16(my_T, lid);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float4 va = float4(my_T[0u * 32u + lid], my_T[1u * 32u + lid], my_T[2u * 32u + lid], my_T[3u * 32u + lid]);
                float4 vb = float4(my_T[4u * 32u + lid], my_T[5u * 32u + lid], my_T[6u * 32u + lid], my_T[7u * 32u + lid]);
                float4 ma = max(fabs(va), fabs(vb));
                float lm = max(max(ma.x, ma.y), max(ma.z, ma.w));
                float inv_s, s_hi;
                dfm_gd_pow2_scale_2half(simd_max(lm), inv_s, s_hi);
                va *= inv_s;
                vb *= inv_s;
                half4 ha = half4(va);
                half4 hb = half4(vb);
                tm_h[0u * 32u + lid] = ha.x; tm_h[256u + 0u * 32u + lid] = dfm_gd_half_lo_residual(va.x, ha.x);
                tm_h[1u * 32u + lid] = ha.y; tm_h[256u + 1u * 32u + lid] = dfm_gd_half_lo_residual(va.y, ha.y);
                tm_h[2u * 32u + lid] = ha.z; tm_h[256u + 2u * 32u + lid] = dfm_gd_half_lo_residual(va.z, ha.z);
                tm_h[3u * 32u + lid] = ha.w; tm_h[256u + 3u * 32u + lid] = dfm_gd_half_lo_residual(va.w, ha.w);
                tm_h[4u * 32u + lid] = hb.x; tm_h[256u + 4u * 32u + lid] = dfm_gd_half_lo_residual(vb.x, hb.x);
                tm_h[5u * 32u + lid] = hb.y; tm_h[256u + 5u * 32u + lid] = dfm_gd_half_lo_residual(vb.y, hb.y);
                tm_h[6u * 32u + lid] = hb.z; tm_h[256u + 6u * 32u + lid] = dfm_gd_half_lo_residual(vb.z, hb.z);
                tm_h[7u * 32u + lid] = hb.w; tm_h[256u + 7u * 32u + lid] = dfm_gd_half_lo_residual(vb.w, hb.w);
                if (lid < 16u) {
                    float ks_v = NEEDS_ROW_SCALE ? sm_kq_sc[lid] : 1.0f;
                    float qs_v = NEEDS_ROW_SCALE ? sm_kq_sc[16u + lid] : 1.0f;
                    tm_f[512u + lid] = my_sc[16u + lid];
                    tm_f[528u + lid] = my_sc[32u + lid];
                    tm_f[544u + lid] = my_sc[48u + lid] * ks_v;
                    tm_f[560u + lid] = ks_v;
                    tm_f[576u + lid] = my_sc[32u + lid] * qs_v;
                }
                if (lid == 0u) {
                    tm_f[592u] = s_hi;
                    tm_f[594u] = my_sc[32u + 15u];
                }
            } else {
                float4 va = float4(
                    my_P[0u * 32u + lid] * sm_gqk[0u * 32u + lid],
                    my_P[1u * 32u + lid] * sm_gqk[1u * 32u + lid],
                    my_P[2u * 32u + lid] * sm_gqk[2u * 32u + lid],
                    my_P[3u * 32u + lid] * sm_gqk[3u * 32u + lid]
                );
                float4 vb = float4(
                    my_P[4u * 32u + lid] * sm_gqk[4u * 32u + lid],
                    my_P[5u * 32u + lid] * sm_gqk[5u * 32u + lid],
                    my_P[6u * 32u + lid] * sm_gqk[6u * 32u + lid],
                    my_P[7u * 32u + lid] * sm_gqk[7u * 32u + lid]
                );
                float4 ma = max(fabs(va), fabs(vb));
                float lm = max(max(ma.x, ma.y), max(ma.z, ma.w));
                float inv_s, s_hi;
                dfm_gd_pow2_scale_2half(simd_max(lm), inv_s, s_hi);
                va *= inv_s;
                vb *= inv_s;
                half4 ha = half4(va);
                half4 hb = half4(vb);
                tm_h[512u + 0u * 32u + lid] = ha.x; tm_h[768u + 0u * 32u + lid] = dfm_gd_half_lo_residual(va.x, ha.x);
                tm_h[512u + 1u * 32u + lid] = ha.y; tm_h[768u + 1u * 32u + lid] = dfm_gd_half_lo_residual(va.y, ha.y);
                tm_h[512u + 2u * 32u + lid] = ha.z; tm_h[768u + 2u * 32u + lid] = dfm_gd_half_lo_residual(va.z, ha.z);
                tm_h[512u + 3u * 32u + lid] = ha.w; tm_h[768u + 3u * 32u + lid] = dfm_gd_half_lo_residual(va.w, ha.w);
                tm_h[512u + 4u * 32u + lid] = hb.x; tm_h[768u + 4u * 32u + lid] = dfm_gd_half_lo_residual(vb.x, hb.x);
                tm_h[512u + 5u * 32u + lid] = hb.y; tm_h[768u + 5u * 32u + lid] = dfm_gd_half_lo_residual(vb.y, hb.y);
                tm_h[512u + 6u * 32u + lid] = hb.z; tm_h[768u + 6u * 32u + lid] = dfm_gd_half_lo_residual(vb.z, hb.z);
                tm_h[512u + 7u * 32u + lid] = hb.w; tm_h[768u + 7u * 32u + lid] = dfm_gd_half_lo_residual(vb.w, hb.w);
                if (lid == 0u) tm_f[593u] = s_hi;
            }
        }
        if (rr + 2u < ratio) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_gdn_scan_16b_impl(
    device half *kq_in,
    device uchar *tm_in,
    const device T *v,
    device float *state_rw,
    device T *y,
    constant GatedDeltaParams &p,
    threadgroup float *sm_red_all,
    uint2 tgid,
    uint sid,
    uint lid
) {
    uint n = tgid.y;
    uint Dv = p.dv;
    uint dv0 = tgid.x * 16u;
    if (ulong(n) >= ulong(p.b) * ulong(p.hv) || dv0 >= Dv) return;

    uint b_idx = n / p.hv;
    uint hv_idx = n - b_idx * p.hv;
    uint hk_idx = hv_idx / (p.hv / p.hk);
    uint T_len = p.t;
    uint Hk = p.hk;
    uint Hv = p.hv;
    uint num_chunks = (T_len + 15u) >> 4;

    uint sg_k = sid & 1u;
    uint kbase = sg_k * 64u;

    ulong v_step = (p.v_tok_stride == 0u) ? (ulong(Hv) * ulong(Dv)) : ulong(p.v_tok_stride);
    ulong v_base = ulong(b_idx) * ulong(T_len) * v_step + ulong(p.v_off) + ulong(hv_idx) * ulong(Dv) + ulong(dv0);
    ulong y_step = ulong(Hv) * ulong(Dv);
    ulong y_base = (ulong(b_idx) * ulong(T_len) * ulong(Hv) + ulong(hv_idx)) * ulong(Dv) + ulong(dv0);
    device float *st_sg = state_rw + (ulong(n) * ulong(Dv) + ulong(dv0)) * 128ul + ulong(kbase);

    device half  *kq_head = kq_in + (ulong(b_idx) * ulong(Hk) + ulong(hk_idx)) * ulong(num_chunks) * 4096ul;
    device uchar *tm_head = tm_in + ulong(n) * ulong(num_chunks) * 2560ul;

    constexpr auto d_rd  = matmul2d_descriptor(32, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_upd = matmul2d_descriptor(32, 16, 16, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_m16 = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_rd,  execution_simdgroup> op_rd;
    matmul2d<d_upd, execution_simdgroup> op_upd;
    matmul2d<d_m16, execution_simdgroup> op_m16;

    auto KQ_dummy = tensor<device half, extents<int32_t, 128, 32>, tensor_inline>(kq_head, extents<int32_t, 128, 32>());
    auto K0_dummy = KQ_dummy.slice<32, 16>(int32_t(kbase + 0u), 0);
    auto D_dummy  = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(reinterpret_cast<threadgroup half *>(sm_red_all), extents<int32_t, 16, 16>());
    auto S0 = op_upd.get_destination_cooperative_tensor<decltype(K0_dummy), decltype(D_dummy), float>();
    auto S1 = op_upd.get_destination_cooperative_tensor<decltype(K0_dummy), decltype(D_dummy), float>();

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < S0.get_capacity(); ++i) {
        auto idx = S0.get_multidimensional_index(i);
        S0[i] = st_sg[ulong(uint(idx[0])) * 128ul + ulong(uint(idx[1]))];
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < S1.get_capacity(); ++i) {
        auto idx = S1.get_multidimensional_index(i);
        S1[i] = st_sg[ulong(uint(idx[0])) * 128ul + 32ul + ulong(uint(idx[1]))];
    }

    threadgroup float *sm_s_dk = sm_red_all + 1024u;

    for (uint c_idx = 0u; c_idx < num_chunks; c_idx++) {
        uint buf = c_idx & 1u;
        threadgroup float *my_red = sm_red_all + buf * 512u;
        auto HKQ_my = tensor<threadgroup float, extents<int32_t, 16, 32>, tensor_inline>(my_red, extents<int32_t, 16, 32>());
        threadgroup half *my_dhi = reinterpret_cast<threadgroup half *>(my_red);
        threadgroup half *my_dlo = my_dhi + 256u;
        auto D_hi_t = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(my_dhi, extents<int32_t, 16, 16>());
        auto D_lo_t = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(my_dlo, extents<int32_t, 16, 16>());

        uint c0 = c_idx * 16u;
        device half  *kq_c = kq_head + ulong(c_idx) * 4096ul;
        device uchar *tm_c = tm_head + ulong(c_idx) * 2560ul;
        device half  *tm_h = reinterpret_cast<device half *>(tm_c);
        device float *tm_f = reinterpret_cast<device float *>(tm_c);

        auto KQ_t  = tensor<device half, extents<int32_t, 128, 32>, tensor_inline>(kq_c, extents<int32_t, 128, 32>());
        auto K0_s  = KQ_t.slice<32, 16>(int32_t(kbase + 0u),  0);
        auto K1_s  = KQ_t.slice<32, 16>(int32_t(kbase + 32u), 0);
        auto KQ0_s = KQ_t.slice<32, 32>(int32_t(kbase + 0u),  0);
        auto KQ1_s = KQ_t.slice<32, 32>(int32_t(kbase + 32u), 0);

        float lm_s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S0.get_capacity(); ++i) {
            lm_s = max(lm_s, max(fabs(S0[i]), fabs(S1[i])));
        }
        float inv_ss, s_hi_s;
        dfm_gd_pow2_scale_2half(simd_max(lm_s), inv_ss, s_hi_s);

        auto r_hi = op_rd.get_right_input_cooperative_tensor<half, half, float>();
        auto r_lo = op_rd.get_right_input_cooperative_tensor<half, half, float>();
        auto hkq_hi = op_rd.get_destination_cooperative_tensor<decltype(KQ0_s), decltype(r_hi), float>();
        auto hkq_lo = op_rd.get_destination_cooperative_tensor<decltype(KQ0_s), decltype(r_hi), float>();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < hkq_hi.get_capacity(); ++i) {
            hkq_hi[i] = 0.0f;
            hkq_lo[i] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S0.get_capacity(); ++i) {
            float sv = S0[i] * inv_ss;
            half hh = half(sv);
            r_hi[i] = hh;
            r_lo[i] = dfm_gd_half_lo_residual(sv, hh);
        }
        op_rd.run(KQ0_s, r_hi, hkq_hi);
        op_rd.run(KQ0_s, r_lo, hkq_lo);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S1.get_capacity(); ++i) {
            float sv = S1[i] * inv_ss;
            half hh = half(sv);
            r_hi[i] = hh;
            r_lo[i] = dfm_gd_half_lo_residual(sv, hh);
        }
        op_rd.run(KQ1_s, r_hi, hkq_hi);
        op_rd.run(KQ1_s, r_lo, hkq_lo);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < hkq_hi.get_capacity(); ++i) {
            hkq_hi[i] = fma(hkq_lo[i], 1.0f / 2048.0f, hkq_hi[i]) * s_hi_s;
        }
        if (sg_k == 1u) {
            hkq_hi.store(HKQ_my);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_k == 0u) {
            float lm_r = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < hkq_hi.get_capacity(); ++i) {
                auto idx = hkq_hi.get_multidimensional_index(i);
                uint row = uint(idx[1]);
                uint col = uint(idx[0]);
                if (row < 16u) {
                    float hk_tot = (hkq_hi[i] + my_red[row * 16u + col]) * tm_f[560u + row];
                    uint gt_idx = c0 + row;
                    float vv = (gt_idx < T_len) ? float(v[v_base + ulong(gt_idx) * v_step + col]) : 0.0f;
                    float rv = tm_f[512u + row] * (vv - tm_f[528u + row] * hk_tot);
                    my_red[row * 16u + col] = rv;
                    lm_r = max(lm_r, fabs(rv));
                } else {
                    uint r = row - 16u;
                    my_red[256u + r * 16u + col] = tm_f[576u + r] * (hkq_hi[i] + my_red[256u + r * 16u + col]);
                }
            }
            float inv_sr, s_hi_r;
            dfm_gd_pow2_scale_2half(simd_max(lm_r), inv_sr, s_hi_r);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float4 ra = float4(my_red[0u * 32u + lid], my_red[1u * 32u + lid], my_red[2u * 32u + lid], my_red[3u * 32u + lid]) * inv_sr;
            float4 rb = float4(my_red[4u * 32u + lid], my_red[5u * 32u + lid], my_red[6u * 32u + lid], my_red[7u * 32u + lid]) * inv_sr;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            half4 rha = half4(ra);
            half4 rhb = half4(rb);
            my_dhi[0u * 32u + lid] = rha.x; my_dlo[0u * 32u + lid] = dfm_gd_half_lo_residual(ra.x, rha.x);
            my_dhi[1u * 32u + lid] = rha.y; my_dlo[1u * 32u + lid] = dfm_gd_half_lo_residual(ra.y, rha.y);
            my_dhi[2u * 32u + lid] = rha.z; my_dlo[2u * 32u + lid] = dfm_gd_half_lo_residual(ra.z, rha.z);
            my_dhi[3u * 32u + lid] = rha.w; my_dlo[3u * 32u + lid] = dfm_gd_half_lo_residual(ra.w, rha.w);
            my_dhi[4u * 32u + lid] = rhb.x; my_dlo[4u * 32u + lid] = dfm_gd_half_lo_residual(rb.x, rhb.x);
            my_dhi[5u * 32u + lid] = rhb.y; my_dlo[5u * 32u + lid] = dfm_gd_half_lo_residual(rb.y, rhb.y);
            my_dhi[6u * 32u + lid] = rhb.z; my_dlo[6u * 32u + lid] = dfm_gd_half_lo_residual(rb.z, rhb.z);
            my_dhi[7u * 32u + lid] = rhb.w; my_dlo[7u * 32u + lid] = dfm_gd_half_lo_residual(rb.w, rhb.w);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            auto T_hi_t = tensor<device half, extents<int32_t, 16, 16>, tensor_inline>(tm_h + 0u,   extents<int32_t, 16, 16>());
            auto T_lo_t = tensor<device half, extents<int32_t, 16, 16>, tensor_inline>(tm_h + 256u, extents<int32_t, 16, 16>());
            auto M_hi_t = tensor<device half, extents<int32_t, 16, 16>, tensor_inline>(tm_h + 512u, extents<int32_t, 16, 16>());
            auto M_lo_t = tensor<device half, extents<int32_t, 16, 16>, tensor_inline>(tm_h + 768u, extents<int32_t, 16, 16>());

            auto delta_c = op_m16.get_destination_cooperative_tensor<decltype(T_hi_t), decltype(D_hi_t), float>();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) delta_c[i] = 0.0f;
            op_m16.run(T_hi_t, D_lo_t, delta_c);
            op_m16.run(T_lo_t, D_hi_t, delta_c);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) delta_c[i] *= (1.0f / 2048.0f);
            op_m16.run(T_hi_t, D_hi_t, delta_c);
            float t_r_scale = tm_f[592u] * s_hi_r;
            float lm_d = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) {
                float dv = delta_c[i] * t_r_scale;
                delta_c[i] = dv;
                lm_d = max(lm_d, fabs(dv));
            }
            float inv_sd, s_hi_d;
            dfm_gd_pow2_scale_2half(simd_max(lm_d), inv_sd, s_hi_d);

            auto r16_hi = op_m16.get_right_input_cooperative_tensor<half, half, float>();
            auto r16_lo = op_m16.get_right_input_cooperative_tensor<half, half, float>();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) {
                float sv = delta_c[i] * inv_sd;
                half hh = half(sv);
                r16_hi[i] = hh;
                r16_lo[i] = dfm_gd_half_lo_residual(sv, hh);
            }
            auto y_intra = op_m16.get_destination_cooperative_tensor<decltype(M_hi_t), decltype(r16_hi), float>();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < y_intra.get_capacity(); ++i) y_intra[i] = 0.0f;
            op_m16.run(M_hi_t, r16_lo, y_intra);
            op_m16.run(M_lo_t, r16_hi, y_intra);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < y_intra.get_capacity(); ++i) y_intra[i] *= (1.0f / 2048.0f);
            op_m16.run(M_hi_t, r16_hi, y_intra);
            float m_d_scale = tm_f[593u] * s_hi_d;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < y_intra.get_capacity(); ++i) {
                auto idx = y_intra.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                uint c = uint(idx[0]);
                if (c0 + r < T_len) {
                    y[y_base + ulong(c0 + r) * y_step + c] =
                        T(fma(y_intra[i], m_d_scale, my_red[256u + r * 16u + c]));
                }
            }

            float lm_dk = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) {
                auto idx = delta_c.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                float dkv = delta_c[i] * tm_f[544u + r];
                delta_c[i] = dkv;
                lm_dk = max(lm_dk, fabs(dkv));
            }
            float inv_sdk, s_hi_dk;
            dfm_gd_pow2_scale_2half(simd_max(lm_dk), inv_sdk, s_hi_dk);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < delta_c.get_capacity(); ++i) {
                auto idx = delta_c.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                uint c = uint(idx[0]);
                float sv = delta_c[i] * inv_sdk;
                half hh = half(sv);
                my_dhi[r * 16u + c] = hh;
                my_dlo[r * 16u + c] = dfm_gd_half_lo_residual(sv, hh);
            }
            if (lid == 0u) sm_s_dk[buf] = s_hi_dk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gamma_end = tm_f[594u];
        float s_hi_dk = sm_s_dk[buf];
        auto u = op_upd.get_destination_cooperative_tensor<decltype(K0_s), decltype(D_hi_t), float>();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < u.get_capacity(); ++i) u[i] = 0.0f;
        op_upd.run(K0_s, D_lo_t, u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < u.get_capacity(); ++i) u[i] *= (1.0f / 2048.0f);
        op_upd.run(K0_s, D_hi_t, u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S0.get_capacity(); ++i) S0[i] = fma(S0[i], gamma_end, u[i] * s_hi_dk);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < u.get_capacity(); ++i) u[i] = 0.0f;
        op_upd.run(K1_s, D_lo_t, u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < u.get_capacity(); ++i) u[i] *= (1.0f / 2048.0f);
        op_upd.run(K1_s, D_hi_t, u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < S1.get_capacity(); ++i) S1[i] = fma(S1[i], gamma_end, u[i] * s_hi_dk);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < S0.get_capacity(); ++i) {
        auto idx = S0.get_multidimensional_index(i);
        st_sg[ulong(uint(idx[0])) * 128ul + ulong(uint(idx[1]))] = S0[i];
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < S1.get_capacity(); ++i) {
        auto idx = S1.get_multidimensional_index(i);
        st_sg[ulong(uint(idx[0])) * 128ul + 32ul + ulong(uint(idx[1]))] = S1[i];
    }
}

#define DEFINE_GDN_PRECOMPUTE_16B(SFX, T, NEEDS_ROW_SCALE)                                \
kernel void dfm_m4_gdn_precompute_##SFX(                                                  \
    const device T *q [[buffer(0)]],                                                      \
    const device T *k [[buffer(1)]],                                                      \
    const device uchar *g_or_a [[buffer(2)]],                                             \
    const device uchar *beta_or_b [[buffer(3)]],                                          \
    const device uchar *a_log [[buffer(4)]],                                              \
    const device T *dt_bias [[buffer(5)]],                                                \
    device half *kq_out [[buffer(6)]],                                                    \
    device uchar *tm_out [[buffer(7)]],                                                   \
    constant GatedDeltaParams &p [[buffer(8)]],                                           \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    alignas(16) threadgroup half  sm_kq[32 * 128];                                        \
    alignas(16) threadgroup float sm_gkk[256];                                            \
    alignas(16) threadgroup float sm_gqk[256];                                            \
    alignas(16) threadgroup float sm_T[2 * 256];                                          \
    alignas(16) threadgroup float sm_P[2 * 256];                                          \
    threadgroup float sm_sc[2 * 64 + 32];                                                 \
    dfm_gdn_precompute_16b_impl<T, NEEDS_ROW_SCALE>(                                      \
        q, k, g_or_a, beta_or_b, a_log, dt_bias, kq_out, tm_out, p,                       \
        sm_kq, sm_gkk, sm_gqk, sm_T, sm_P, sm_sc, tgid, sid, lid                          \
    );                                                                                    \
}

DEFINE_GDN_PRECOMPUTE_16B(bf16, bfloat, true)
DEFINE_GDN_PRECOMPUTE_16B(f16,  half,   false)

#define DEFINE_GDN_SCAN_16B(SFX, T)                                                       \
kernel void dfm_m4_gdn_scan_##SFX(                                                        \
    device half *kq_in [[buffer(0)]],                                                     \
    device uchar *tm_in [[buffer(1)]],                                                    \
    const device T *v [[buffer(2)]],                                                      \
    device float *state_rw [[buffer(3)]],                                                 \
    device T *y [[buffer(4)]],                                                            \
    constant GatedDeltaParams &p [[buffer(5)]],                                           \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    alignas(16) threadgroup float sm_red[1024 + 4];                                       \
    dfm_gdn_scan_16b_impl<T>(kq_in, tm_in, v, state_rw, y, p, sm_red, tgid, sid, lid);    \
}

DEFINE_GDN_SCAN_16B(bf16, bfloat)
DEFINE_GDN_SCAN_16B(f16,  half)

kernel void dfm_m4_gated_delta_packed_f32(
    const device float *q [[buffer(0)]],
    const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]],
    const device uchar *g_or_a [[buffer(3)]],
    const device uchar *beta_or_b [[buffer(4)]],
    const device uchar *a_log [[buffer(5)]],
    const device float *dt_bias [[buffer(6)]],
    const device uchar *mask [[buffer(7)]],
    device float *state_rw [[buffer(8)]],
    device float *y [[buffer(9)]],
    constant GatedDeltaParams &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]]
) {
    (void)mask;
    alignas(16) threadgroup float sm_kq[32 * 128];
    alignas(16) threadgroup float sm_red[2 * 512];
    alignas(16) threadgroup float sm_T[256];
    alignas(16) threadgroup float sm_M[256];
    alignas(16) threadgroup float sm_P[256];
    threadgroup float sm_sc[96];
    if (p.t >= 16u && (p.dv & 31u) == 0u) {
        dfm_gated_delta_chunked_f32_impl(
            q, k, v, g_or_a, beta_or_b, a_log, dt_bias, state_rw, y, p,
            sm_kq, sm_red, sm_T, sm_M, sm_P, sm_sc, tgid, sid, lid
        );
    } else {
        dfm_gated_delta_small_t_impl<float>(
            q, k, v, g_or_a, beta_or_b, a_log, dt_bias, state_rw, y, p,
            sm_kq, sm_sc, tgid, sid, lid
        );
    }
}

/* =========================================================================
 * Fused T=1 Gated Delta Rule Linear Recurrence + Grouped/Gated RMSNorm
 * (1 TG per (b, hv) head: loads/norms Q & K once into SMEM, streams f32
 *  rec_state across 4/8 simdgroups, normalizes & gates output in SMEM)
 * ========================================================================= */

template <typename T>
__attribute__((always_inline)) static inline void dfm_gd_norm_load_qk_once(
    const device T *src,
    threadgroup float *dst,
    uint Dk,
    bool norm_qk,
    float qk_rms_eps,
    float qk_scale,
    uint lid
) {
    if (Dk == 128u) {
        uint s_off = lid * 4u;
        float4 v = float4(
            float(src[s_off + 0u]),
            float(src[s_off + 1u]),
            float(src[s_off + 2u]),
            float(src[s_off + 3u])
        );
        if (norm_qk) {
            float sq = dot(v, v);
            sq += simd_shuffle_xor(sq, 1);
            sq += simd_shuffle_xor(sq, 2);
            sq += simd_shuffle_xor(sq, 4);
            sq += simd_shuffle_xor(sq, 8);
            sq += simd_shuffle_xor(sq, 16);
            float inv_rms = rsqrt(sq * (1.0f / 128.0f) + qk_rms_eps);
            v = float4(vec<T, 4>(float4(vec<T, 4>(v * inv_rms)) * qk_scale));
        }
        reinterpret_cast<threadgroup float4 *>(dst)[lid] = v;
        return;
    }

    uint n_per_t = Dk >> 5;
    float vals[8];
    float sq = 0.0f;
    for (uint i = 0u; i < n_per_t; i++) {
        float v = float(src[n_per_t * lid + i]);
        vals[i] = v;
        if (norm_qk) sq = fma(v, v, sq);
    }
    float inv_rms = 1.0f;
    if (norm_qk) {
        sq += simd_shuffle_xor(sq, 1);
        sq += simd_shuffle_xor(sq, 2);
        sq += simd_shuffle_xor(sq, 4);
        sq += simd_shuffle_xor(sq, 8);
        sq += simd_shuffle_xor(sq, 16);
        inv_rms = rsqrt(sq * (1.0f / float(Dk)) + qk_rms_eps);
    }
    for (uint i = 0u; i < n_per_t; i++) {
        float v = vals[i];
        if (norm_qk) {
            v = float(T(float(T(v * inv_rms)) * qk_scale));
        }
        dst[n_per_t * lid + i] = v;
    }
}

template <typename T>
static inline T dfm_gd_norm_apply_epilogue(
    float v,
    float inv_rms,
    const device T *g_head,
    const device T *z_head,
    uint c,
    bool has_gamma,
    bool cbg,
    float g_shift,
    bool round_shift,
    uint gate_act,
    bool round_before_gate
) {
    float nv = v * inv_rms;
    if (has_gamma) {
        if (cbg) nv = float(T(nv));
        float gv = float(g_head[c]);
        if (g_shift != 0.0f) {
            gv += g_shift;
            if (round_shift) gv = float(T(gv));
        }
        nv *= gv;
    }
    if (gate_act != 0u) {
        if (round_before_gate) nv = float(T(nv));
        nv *= dfm_rms_ex_gate_factor<T>(float(z_head[c]), gate_act);
    }
    return T(nv);
}

template <typename T>
static void dfm_gated_delta_step_norm_impl(
    const device T *q,
    const device T *k,
    const device T *v,
    const device uchar *g_or_a,
    const device uchar *beta_or_b,
    const device uchar *a_log,
    const device T *dt_bias,
    const device T *gamma,
    const device T *gate,
    device float *state_rw,
    device T *out,
    constant GatedDeltaNormParams &p,
    threadgroup float *sm_q,
    threadgroup float *sm_k,
    threadgroup float *sm_y,
    threadgroup float *sm_gb,
    threadgroup float *sm_sq,
    uint2 tgid,
    uint tid,
    uint sid,
    uint lid
) {
    uint n = tgid.y;
    ulong total_bhv = ulong(p.b) * ulong(p.hv);
    if (ulong(n) >= total_bhv) return;

    uint Hv = p.hv;
    uint Hk = p.hk;
    uint Dk = p.dk;
    uint Dv = p.dv;
    uint b_idx = n / Hv;
    uint hv_idx = n - b_idx * Hv;
    uint hk_idx = hv_idx / (Hv / Hk);
    uint num_sgs = (Dv >= 64u) ? 8u : 4u;

    bool norm_qk = (p.gd_flags & 1u) != 0u;
    bool decay_from_a = (p.gd_flags & 2u) != 0u;
    bool beta_from_b = (p.gd_flags & 4u) != 0u;
    bool beta_is_f32 = (p.gd_flags & 8u) != 0u;
    bool alog_is_f32 = (p.gd_flags & 16u) != 0u;

    ulong q_stride = (p.q_tok_stride == 0u) ? (ulong(Hk) * ulong(Dk)) : ulong(p.q_tok_stride);
    ulong q_base = ulong(b_idx) * q_stride + ulong(p.q_off) + ulong(hk_idx) * ulong(Dk);
    ulong k_stride = (p.k_tok_stride == 0u) ? (ulong(Hk) * ulong(Dk)) : ulong(p.k_tok_stride);
    ulong k_base = ulong(b_idx) * k_stride + ulong(p.k_off) + ulong(hk_idx) * ulong(Dk);
    ulong v_stride = (p.v_tok_stride == 0u) ? (ulong(Hv) * ulong(Dv)) : ulong(p.v_tok_stride);
    ulong v_base = ulong(b_idx) * v_stride + ulong(p.v_off) + ulong(hv_idx) * ulong(Dv);
    ulong g_stride = (p.g_tok_stride == 0u) ? ulong(Hv) : ulong(p.g_tok_stride);
    ulong g_idx = ulong(b_idx) * g_stride + ulong(p.g_off) + ulong(hv_idx);
    ulong b_stride = (p.beta_tok_stride == 0u) ? ulong(Hv) : ulong(p.beta_tok_stride);
    ulong b_idx_el = ulong(b_idx) * b_stride + ulong(p.beta_off) + ulong(hv_idx);
    ulong gate_stride = (p.gate_tok_stride == 0u) ? (ulong(Hv) * ulong(Dv)) : ulong(p.gate_tok_stride);
    ulong gate_base = ulong(b_idx) * gate_stride + ulong(p.gate_off) + ulong(hv_idx) * ulong(Dv);
    ulong out_base = ulong(n) * ulong(Dv);

    /* Load & normalize Q, K and compute (gt, bt) once per head. */
    if (sid == 0u) {
        float eps_qk = norm_qk ? as_type<float>(p.qk_rms_eps_bits) : 0.0f;
        float k_sc = norm_qk ? as_type<float>(p.k_scale_bits) : 1.0f;
        dfm_gd_norm_load_qk_once<T>(k + k_base, sm_k, Dk, norm_qk, eps_qk, k_sc, lid);
    } else if (sid == 1u) {
        float eps_qk = norm_qk ? as_type<float>(p.qk_rms_eps_bits) : 0.0f;
        float q_sc = norm_qk ? as_type<float>(p.q_scale_bits) : 1.0f;
        dfm_gd_norm_load_qk_once<T>(q + q_base, sm_q, Dk, norm_qk, eps_qk, q_sc, lid);
    } else if (sid == 2u && lid == 0u) {
        float alog_f = dfm_gd_load_alog<T>(a_log, hv_idx, decay_from_a, alog_is_f32);
        float dt_b = decay_from_a ? float(dt_bias[hv_idx]) : 0.0f;
        sm_gb[0] = dfm_gd_compute_g_pre<T>(g_or_a, g_idx, alog_f, dt_b, decay_from_a);
        sm_gb[1] = dfm_gd_compute_beta<T>(beta_or_b, b_idx_el, beta_from_b, beta_is_f32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gt = sm_gb[0];
    float bt = sm_gb[1];
    const device T *v_head = v + v_base;
    device float *state_head = state_rw + ulong(n) * ulong(Dv) * ulong(Dk);

    /* Stream f32 recurrence state rows across simdgroups, writing T-rounded y into SMEM. */
    if (Dk == 128u && ((ulong(state_head) & 15ul) == 0ul)) {
        float4 kv = reinterpret_cast<const threadgroup float4 *>(sm_k)[lid];
        float4 qv = reinterpret_cast<const threadgroup float4 *>(sm_q)[lid];
        for (uint dv_idx = sid; dv_idx < Dv; dv_idx += num_sgs) {
            device float4 *st4 = reinterpret_cast<device float4 *>(state_head + ulong(dv_idx) * 128ul);
            float4 sv = st4[lid] * gt;
            float kv_mem = dot(sv, kv);
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            kv_mem += simd_shuffle_xor(kv_mem, 4);
            kv_mem += simd_shuffle_xor(kv_mem, 8);
            kv_mem += simd_shuffle_xor(kv_mem, 16);

            float delta = (float(v_head[dv_idx]) - kv_mem) * bt;
            sv = fma(kv, float4(delta), sv);
            st4[lid] = sv;

            float yv = dot(sv, qv);
            yv += simd_shuffle_xor(yv, 1);
            yv += simd_shuffle_xor(yv, 2);
            yv += simd_shuffle_xor(yv, 4);
            yv += simd_shuffle_xor(yv, 8);
            yv += simd_shuffle_xor(yv, 16);
            if (lid == 0u) {
                sm_y[dv_idx] = float(T(yv));
            }
        }
    } else {
        uint n_per_t = Dk >> 5;
        float k_reg[8];
        float q_reg[8];
        for (uint i = 0u; i < n_per_t; i++) {
            k_reg[i] = sm_k[n_per_t * lid + i];
            q_reg[i] = sm_q[n_per_t * lid + i];
        }
        for (uint dv_idx = sid; dv_idx < Dv; dv_idx += num_sgs) {
            device float *st_ptr = state_head + ulong(dv_idx) * ulong(Dk);
            float state[8];
            float kv_mem = 0.0f;
            for (uint i = 0u; i < n_per_t; i++) {
                float sv = st_ptr[n_per_t * lid + i] * gt;
                state[i] = sv;
                kv_mem = fma(sv, k_reg[i], kv_mem);
            }
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            kv_mem += simd_shuffle_xor(kv_mem, 4);
            kv_mem += simd_shuffle_xor(kv_mem, 8);
            kv_mem += simd_shuffle_xor(kv_mem, 16);

            float delta = (float(v_head[dv_idx]) - kv_mem) * bt;
            float yv = 0.0f;
            for (uint i = 0u; i < n_per_t; i++) {
                float sv = fma(k_reg[i], delta, state[i]);
                st_ptr[n_per_t * lid + i] = sv;
                yv = fma(sv, q_reg[i], yv);
            }
            yv += simd_shuffle_xor(yv, 1);
            yv += simd_shuffle_xor(yv, 2);
            yv += simd_shuffle_xor(yv, 4);
            yv += simd_shuffle_xor(yv, 8);
            yv += simd_shuffle_xor(yv, 16);
            if (lid == 0u) {
                sm_y[dv_idx] = float(T(yv));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Apply grouped/gated RMSNorm over sm_y[0..Dv-1] directly to DRAM out. */
    bool has_gamma = (p.norm_flags & 1u) != 0u;
    bool cbg = (p.norm_flags & 2u) != 0u;
    bool round_shift = (p.norm_flags & 4u) != 0u;
    bool round_before_gate = (p.norm_flags & 8u) != 0u;
    uint gate_act = p.gate_act;
    float norm_eps = as_type<float>(p.norm_eps_bits);
    float norm_denom = as_type<float>(p.norm_denom_bits);
    float g_shift = as_type<float>(p.gamma_shift_bits);

    const device T *g_head = has_gamma
        ? (gamma + ulong(hv_idx % p.gamma_groups) * ulong(Dv))
        : nullptr;
    const device T *z_head = (gate_act != 0u) ? (gate + gate_base) : nullptr;
    device T *out_head = out + out_base;

    if (Dv <= 128u) {
        if (sid != 0u) return;
        if ((Dv & 3u) == 0u) {
            uint cols4 = Dv >> 2;
            float4 v = float4(0.0f);
            float sq = 0.0f;
            if (lid < cols4) {
                v = reinterpret_cast<const threadgroup float4 *>(sm_y)[lid];
                sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
            }
            float inv_rms = rsqrt(simd_sum(sq) * (1.0f / norm_denom) + norm_eps);
            if (lid < cols4) {
                uint c0 = lid * 4u;
                out_head[c0 + 0u] = dfm_gd_norm_apply_epilogue<T>(
                    v.x, inv_rms, g_head, z_head, c0 + 0u,
                    has_gamma, cbg, g_shift, round_shift, gate_act, round_before_gate
                );
                out_head[c0 + 1u] = dfm_gd_norm_apply_epilogue<T>(
                    v.y, inv_rms, g_head, z_head, c0 + 1u,
                    has_gamma, cbg, g_shift, round_shift, gate_act, round_before_gate
                );
                out_head[c0 + 2u] = dfm_gd_norm_apply_epilogue<T>(
                    v.z, inv_rms, g_head, z_head, c0 + 2u,
                    has_gamma, cbg, g_shift, round_shift, gate_act, round_before_gate
                );
                out_head[c0 + 3u] = dfm_gd_norm_apply_epilogue<T>(
                    v.w, inv_rms, g_head, z_head, c0 + 3u,
                    has_gamma, cbg, g_shift, round_shift, gate_act, round_before_gate
                );
            }
        } else {
            float regs[4];
            float sq = 0.0f;
            uint cnt = 0u;
            for (uint c = lid; c < Dv; c += 32u) {
                float yv = sm_y[c];
                regs[cnt++] = yv;
                sq = fma(yv, yv, sq);
            }
            float inv_rms = rsqrt(simd_sum(sq) * (1.0f / norm_denom) + norm_eps);
            uint idx = 0u;
            for (uint c = lid; c < Dv; c += 32u) {
                out_head[c] = dfm_gd_norm_apply_epilogue<T>(
                    regs[idx++], inv_rms, g_head, z_head, c,
                    has_gamma, cbg, g_shift, round_shift, gate_act, round_before_gate
                );
            }
        }
        return;
    }

    /* 128 < Dv <= 256: all 256 threads (8 simdgroups) cooperate 1 element per thread. */
    float yv = (tid < Dv) ? sm_y[tid] : 0.0f;
    float inv_rms = dfm_rms_norm_inv_rms_sg<8u>(yv * yv, sm_sq, sid, lid, norm_denom, norm_eps);
    if (tid < Dv) {
        out_head[tid] = dfm_gd_norm_apply_epilogue<T>(
            yv, inv_rms, g_head, z_head, tid,
            has_gamma, cbg, g_shift, round_shift, gate_act, round_before_gate
        );
    }
}

#define DEFINE_GATED_DELTA_STEP_NORM(SFX, T)                                              \
kernel void dfm_m4_gated_delta_step_norm_##SFX(                                           \
    const device T *q [[buffer(0)]],                                                      \
    const device T *k [[buffer(1)]],                                                      \
    const device T *v [[buffer(2)]],                                                      \
    const device uchar *g_or_a [[buffer(3)]],                                             \
    const device uchar *beta_or_b [[buffer(4)]],                                          \
    const device uchar *a_log [[buffer(5)]],                                              \
    const device T *dt_bias [[buffer(6)]],                                                \
    const device T *gamma [[buffer(7)]],                                                  \
    const device T *gate [[buffer(8)]],                                                   \
    device float *state_rw [[buffer(9)]],                                                 \
    device T *out [[buffer(10)]],                                                         \
    constant GatedDeltaNormParams &p [[buffer(11)]],                                      \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    alignas(16) threadgroup float sm_q[256];                                              \
    alignas(16) threadgroup float sm_k[256];                                              \
    alignas(16) threadgroup float sm_y[256];                                              \
    threadgroup float sm_gb[2];                                                           \
    threadgroup float sm_sq[8];                                                           \
    dfm_gated_delta_step_norm_impl<T>(                                                    \
        q, k, v, g_or_a, beta_or_b, a_log, dt_bias, gamma, gate, state_rw, out, p,        \
        sm_q, sm_k, sm_y, sm_gb, sm_sq, tgid, tid, sid, lid                               \
    );                                                                                    \
}

DEFINE_GATED_DELTA_STEP_NORM(bf16, bfloat)
DEFINE_GATED_DELTA_STEP_NORM(f16,  half)
DEFINE_GATED_DELTA_STEP_NORM(f32,  float)

/* =========================================================================
 * Zero-Copy Deferred Gated Delta Tree-Verify (Read-Only State) & Rank-a Path Commit
 * ========================================================================= */

template <typename T>
static inline vec<T, 4> dfm_gd_load_norm_vec4_128(
    const device T *src,
    bool norm_qk,
    float qk_rms_eps,
    float scale,
    uint lid
) {
    uint s_off = lid * 4u;
    float4 v = float4(
        float(src[s_off + 0u]),
        float(src[s_off + 1u]),
        float(src[s_off + 2u]),
        float(src[s_off + 3u])
    );
    if (norm_qk) {
        float sq = dot(v, v);
        sq += simd_shuffle_xor(sq, 1);
        sq += simd_shuffle_xor(sq, 2);
        sq += simd_shuffle_xor(sq, 4);
        sq += simd_shuffle_xor(sq, 8);
        sq += simd_shuffle_xor(sq, 16);
        float inv_rms = rsqrt(sq * (1.0f / 128.0f) + qk_rms_eps);
        return vec<T, 4>(float4(vec<T, 4>(v * inv_rms)) * scale);
    }
    return vec<T, 4>(v);
}

template <typename T>
static void dfm_gated_delta_verify_tree_impl(
    const device T *q,
    const device T *k,
    const device T *v,
    const device uchar *g_or_a,
    const device uchar *beta_or_b,
    const device uchar *a_log,
    const device T *dt_bias,
    const device int *parents,
    const device float *state_ro,
    device T *y,
    device float *delta_tape,
    device T *k_tape,
    device float *g_tape,
    constant GatedDeltaVerifyTreeParams &p,
    threadgroup T *sm_k,
    threadgroup T *sm_q,
    threadgroup int *sm_parents,
    threadgroup float *sm_g,
    threadgroup float *sm_beta,
    threadgroup float *sm_kinv,
    threadgroup float *sm_gkk,
    threadgroup float *sm_gkq,
    threadgroup float *sm_delta,
    uint2 tgid,
    uint sid,
    uint lid
) {
    uint n = tgid.y;
    ulong total_bhv = ulong(p.b) * ulong(p.hv);
    if (ulong(n) >= total_bhv) return;

    uint M = p.m;
    uint Hk = p.hk;
    uint Hv = p.hv;
    uint Dk = p.dk;
    uint Dv = p.dv;
    uint b_idx = n / Hv;
    uint hv_idx = n - b_idx * Hv;
    uint group = Hv / Hk;
    uint hk_idx = hv_idx / group;
    bool write_k_tape = (tgid.x == 0u) && ((hv_idx % group) == 0u);
    bool write_g_tape = (tgid.x == 0u);

    bool norm_qk = (p.flags & 1u) != 0u;
    bool decay_from_a = (p.flags & 2u) != 0u;
    bool beta_from_b = (p.flags & 4u) != 0u;
    bool beta_is_f32 = (p.flags & 8u) != 0u;
    bool alog_is_f32 = (p.flags & 16u) != 0u;

    ulong q_step = (p.q_tok_stride == 0u) ? (ulong(Hk) * ulong(Dk)) : ulong(p.q_tok_stride);
    ulong q_base = ulong(b_idx) * ulong(M) * q_step + ulong(p.q_off) + ulong(hk_idx) * ulong(Dk);
    ulong k_step = (p.k_tok_stride == 0u) ? (ulong(Hk) * ulong(Dk)) : ulong(p.k_tok_stride);
    ulong k_base = ulong(b_idx) * ulong(M) * k_step + ulong(p.k_off) + ulong(hk_idx) * ulong(Dk);
    ulong kt_step = ulong(Hk) * ulong(Dk);
    ulong kt_base = (ulong(b_idx) * ulong(M) * ulong(Hk) + ulong(hk_idx)) * ulong(Dk);
    ulong v_step = (p.v_tok_stride == 0u) ? (ulong(Hv) * ulong(Dv)) : ulong(p.v_tok_stride);
    ulong v_head_base = ulong(b_idx) * ulong(M) * v_step + ulong(p.v_off) + ulong(hv_idx) * ulong(Dv);
    ulong y_step = ulong(Hv) * ulong(Dv);
    ulong y_head_base = (ulong(b_idx) * ulong(M) * ulong(Hv) + ulong(hv_idx)) * ulong(Dv);
    ulong g_step = (p.g_tok_stride == 0u) ? ulong(Hv) : ulong(p.g_tok_stride);
    ulong g_base = ulong(b_idx) * ulong(M) * g_step + ulong(p.g_off) + ulong(hv_idx);
    ulong b_step = (p.beta_tok_stride == 0u) ? ulong(Hv) : ulong(p.beta_tok_stride);
    ulong b_base = ulong(b_idx) * ulong(M) * b_step + ulong(p.beta_off) + ulong(hv_idx);
    ulong gt_step = ulong(Hv);
    ulong gt_base = ulong(b_idx) * ulong(M) * ulong(Hv) + ulong(hv_idx);

    float qk_rms_eps = norm_qk ? as_type<float>(p.qk_rms_eps_bits) : 0.0f;
    float q_scale = norm_qk ? as_type<float>(p.q_scale_bits) : 1.0f;
    float k_scale = norm_qk ? as_type<float>(p.k_scale_bits) : 1.0f;

    /* Sanitize parents and compute g[i], beta[i] once per TG on SG 0. */
    if (sid == 0u && lid < M) {
        int p_raw = parents[lid];
        sm_parents[lid] = (lid == 0u || p_raw < 0 || p_raw >= int(lid)) ? -1 : p_raw;
        float alog_f = dfm_gd_load_alog<T>(a_log, hv_idx, decay_from_a, alog_is_f32);
        float dt_b = decay_from_a ? float(dt_bias[hv_idx]) : 0.0f;
        float gv = dfm_gd_compute_g_pre<T>(g_or_a, g_base + ulong(lid) * g_step, alog_f, dt_b, decay_from_a);
        float bv = dfm_gd_compute_beta<T>(beta_or_b, b_base + ulong(lid) * b_step, beta_from_b, beta_is_f32);
        sm_g[lid] = gv;
        sm_beta[lid] = bv;
        if (write_g_tape) {
            g_tape[gt_base + ulong(lid) * gt_step] = gv;
        }
    }

    if (Dk == 128u && M <= 16u) {
        /* Coalesced 32-row/TG (8-row/SG) fast path: precompute K and ancestor Gram matrices
         * once cooperatively per TG, stream read-only sv0[0..7] into registers once, and run
         * 8 parallel lanes per SG on the scalar tree recurrence with zero inner-loop shuffles. */
        for (uint i = sid; i < M; i += 4u) {
            const device T *kp = k + k_base + ulong(i) * k_step;
            vec<T, 4> kt = dfm_gd_load_norm_vec4_128<T>(kp, norm_qk, qk_rms_eps, k_scale, lid);
            reinterpret_cast<threadgroup vec<T, 4> *>(sm_k + i * 128u)[lid] = kt;
            if (write_k_tape) {
                device T *kdst = k_tape + kt_base + ulong(i) * kt_step + lid * 4u;
                kdst[0] = kt.x;
                kdst[1] = kt.y;
                kdst[2] = kt.z;
                kdst[3] = kt.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Precompute ancestor K-K Gram entries sm_gkk[i * 16 + cur] once across all 4 SGs. */
        for (uint i = sid; i < M; i += 4u) {
            float4 ki = float4(reinterpret_cast<const threadgroup vec<T, 4> *>(sm_k + i * 128u)[lid]);
            int cur = sm_parents[i];
            while (cur >= 0) {
                float4 kc = float4(reinterpret_cast<const threadgroup vec<T, 4> *>(sm_k + uint(cur) * 128u)[lid]);
                float gkk = dot(kc, ki);
                gkk += simd_shuffle_xor(gkk, 1);
                gkk += simd_shuffle_xor(gkk, 2);
                gkk += simd_shuffle_xor(gkk, 4);
                gkk += simd_shuffle_xor(gkk, 8);
                gkk += simd_shuffle_xor(gkk, 16);
                if (lid == 0u) {
                    sm_gkk[i * 16u + uint(cur)] = gkk;
                }
                cur = sm_parents[uint(cur)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint dv_base = tgid.x * 32u + sid * 8u;
        bool active_sg = (dv_base < Dv);
        float4 sv0[8];
        if (active_sg) {
            const device float *st_base = state_ro + (ulong(n) * ulong(Dv) + ulong(dv_base)) * 128ul;
            bool aligned_st = (ulong(st_base) & 15ul) == 0ul;
            uint s_off = lid * 4u;
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; u++) {
                if (dv_base + u < Dv) {
                    const device float *row_p = st_base + ulong(u) * 128ul;
                    if (aligned_st) {
                        sv0[u] = reinterpret_cast<const device float4 *>(row_p)[lid];
                    } else {
                        sv0[u] = float4(
                            row_p[s_off + 0u],
                            row_p[s_off + 1u],
                            row_p[s_off + 2u],
                            row_p[s_off + 3u]
                        );
                    }
                } else {
                    sv0[u] = float4(0.0f);
                }
            }
        }

        ulong v_lane = v_head_base + ulong(dv_base + lid);
        ulong y_lane = y_head_base + ulong(dv_base + lid);
        bool active_lane = (lid < 8u) && ((dv_base + lid) < Dv);

        /* Process nodes in chunks of 4: preload Q[i0..i0+3] and K-Q ancestor dots once per TG. */
        for (uint i0 = 0u; i0 < M; i0 += 4u) {
            uint chunk_n = min(4u, M - i0);
            if (sid < chunk_n) {
                uint i = i0 + sid;
                const device T *qp = q + q_base + ulong(i) * q_step;
                vec<T, 4> qt = dfm_gd_load_norm_vec4_128<T>(qp, norm_qk, qk_rms_eps, q_scale, lid);
                reinterpret_cast<threadgroup vec<T, 4> *>(sm_q + sid * 128u)[lid] = qt;
                float4 qi = float4(qt);
                int cur = int(i);
                while (cur >= 0) {
                    float4 kc = float4(reinterpret_cast<const threadgroup vec<T, 4> *>(sm_k + uint(cur) * 128u)[lid]);
                    float gkq = dot(kc, qi);
                    gkq += simd_shuffle_xor(gkq, 1);
                    gkq += simd_shuffle_xor(gkq, 2);
                    gkq += simd_shuffle_xor(gkq, 4);
                    gkq += simd_shuffle_xor(gkq, 8);
                    gkq += simd_shuffle_xor(gkq, 16);
                    if (lid == 0u) {
                        sm_gkq[sid * 16u + uint(cur)] = gkq;
                    }
                    cur = sm_parents[uint(cur)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                for (uint r = 0u; r < chunk_n; r++) {
                    uint i = i0 + r;
                    float4 ki = float4(reinterpret_cast<const threadgroup vec<T, 4> *>(sm_k + i * 128u)[lid]);
                    float4 qi = float4(reinterpret_cast<const threadgroup vec<T, 4> *>(sm_q + r * 128u)[lid]);

                    float my_s0k = 0.0f;
                    float my_s0q = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint u = 0u; u < 8u; u++) {
                        float sk = dot(sv0[u], ki);
                        sk += simd_shuffle_xor(sk, 1);
                        sk += simd_shuffle_xor(sk, 2);
                        sk += simd_shuffle_xor(sk, 4);
                        sk += simd_shuffle_xor(sk, 8);
                        sk += simd_shuffle_xor(sk, 16);
                        float sq = dot(sv0[u], qi);
                        sq += simd_shuffle_xor(sq, 1);
                        sq += simd_shuffle_xor(sq, 2);
                        sq += simd_shuffle_xor(sq, 4);
                        sq += simd_shuffle_xor(sq, 8);
                        sq += simd_shuffle_xor(sq, 16);
                        if (lid == u) {
                            my_s0k = sk;
                            my_s0q = sq;
                        }
                    }

                    if (active_lane) {
                        float kv_mem = 0.0f;
                        float decay = sm_g[i];
                        int cur = sm_parents[i];
                        while (cur >= 0) {
                            kv_mem = fma(decay * sm_gkk[i * 16u + uint(cur)],
                                         sm_delta[(sid * 16u + uint(cur)) * 8u + lid], kv_mem);
                            decay *= sm_g[uint(cur)];
                            cur = sm_parents[uint(cur)];
                        }
                        kv_mem = fma(decay, my_s0k, kv_mem);
                        ulong v_idx = v_lane + ulong(i) * v_step;
                        ulong y_idx = y_lane + ulong(i) * y_step;
                        float delta_i = (float(v[v_idx]) - kv_mem) * sm_beta[i];
                        sm_delta[(sid * 16u + i) * 8u + lid] = delta_i;
                        delta_tape[y_idx] = delta_i;

                        float out = 0.0f;
                        decay = 1.0f;
                        cur = int(i);
                        while (cur >= 0) {
                            out = fma(decay * sm_gkq[r * 16u + uint(cur)],
                                      sm_delta[(sid * 16u + uint(cur)) * 8u + lid], out);
                            decay *= sm_g[uint(cur)];
                            cur = sm_parents[uint(cur)];
                        }
                        out = fma(decay, my_s0q, out);
                        y[y_idx] = T(out);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    /* General path: Dk <= 512 (Dk % 32 == 0) or M > 16 (4 rows/TG, 1 row/SG). */
    uint dv_idx = tgid.x * 4u + sid;
    bool active_sg = (dv_idx < Dv);
    ulong v_base = v_head_base + ulong(dv_idx);
    ulong y_base = y_head_base + ulong(dv_idx);

    uint n_per_t = Dk >> 5;
    float inv_dk = 1.0f / float(Dk);
    for (uint i = sid; i < M; i += 4u) {
        const device T *kp = k + k_base + ulong(i) * k_step;
        float k_inv_rms = 1.0f;
        if (norm_qk) {
            float k_sq = 0.0f;
            for (uint d = 0u; d < n_per_t; d++) {
                float kv = float(kp[n_per_t * lid + d]);
                k_sq = fma(kv, kv, k_sq);
            }
            k_sq += simd_shuffle_xor(k_sq, 1);
            k_sq += simd_shuffle_xor(k_sq, 2);
            k_sq += simd_shuffle_xor(k_sq, 4);
            k_sq += simd_shuffle_xor(k_sq, 8);
            k_sq += simd_shuffle_xor(k_sq, 16);
            k_inv_rms = rsqrt(k_sq * inv_dk + qk_rms_eps);
        }
        if (lid == 0u) {
            sm_kinv[i] = k_inv_rms;
        }
        if (write_k_tape) {
            device T *kdst = k_tape + kt_base + ulong(i) * kt_step;
            for (uint d = 0u; d < n_per_t; d++) {
                uint s_idx = n_per_t * lid + d;
                float ke = float(kp[s_idx]);
                if (norm_qk) {
                    ke = float(T(float(T(ke * k_inv_rms)) * k_scale));
                }
                kdst[s_idx] = T(ke);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!active_sg) return;

    const device float *st_ptr = state_ro + (ulong(n) * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);
    float sv0[16];
    for (uint d = 0u; d < n_per_t; d++) {
        sv0[d] = st_ptr[n_per_t * lid + d];
    }

    for (uint i = 0u; i < M; i++) {
        const device T *kp_i = k + k_base + ulong(i) * k_step;
        const device T *qp_i = q + q_base + ulong(i) * q_step;
        float k_inv_i = sm_kinv[i];

        float ki_reg[16];
        float s0k = 0.0f;
        for (uint d = 0u; d < n_per_t; d++) {
            uint s_idx = n_per_t * lid + d;
            float ke = float(kp_i[s_idx]);
            if (norm_qk) {
                ke = float(T(float(T(ke * k_inv_i)) * k_scale));
            }
            ki_reg[d] = ke;
            s0k = fma(sv0[d], ke, s0k);
        }
        s0k += simd_shuffle_xor(s0k, 1);
        s0k += simd_shuffle_xor(s0k, 2);
        s0k += simd_shuffle_xor(s0k, 4);
        s0k += simd_shuffle_xor(s0k, 8);
        s0k += simd_shuffle_xor(s0k, 16);

        float kv_mem = 0.0f;
        float decay = sm_g[i];
        int cur = sm_parents[i];
        while (cur >= 0) {
            const device T *kp_c = k + k_base + ulong(cur) * k_step;
            float k_inv_c = sm_kinv[uint(cur)];
            float gkk = 0.0f;
            for (uint d = 0u; d < n_per_t; d++) {
                uint s_idx = n_per_t * lid + d;
                float kc = float(kp_c[s_idx]);
                if (norm_qk) {
                    kc = float(T(float(T(kc * k_inv_c)) * k_scale));
                }
                gkk = fma(kc, ki_reg[d], gkk);
            }
            gkk += simd_shuffle_xor(gkk, 1);
            gkk += simd_shuffle_xor(gkk, 2);
            gkk += simd_shuffle_xor(gkk, 4);
            gkk += simd_shuffle_xor(gkk, 8);
            gkk += simd_shuffle_xor(gkk, 16);
            if (lid == 0u) {
                kv_mem = fma(decay * gkk, sm_delta[sid * 32u + uint(cur)], kv_mem);
            }
            decay *= sm_g[uint(cur)];
            cur = sm_parents[uint(cur)];
        }
        if (lid == 0u) {
            kv_mem = fma(decay, s0k, kv_mem);
            float delta_i = (float(v[v_base + ulong(i) * v_step]) - kv_mem) * sm_beta[i];
            sm_delta[sid * 32u + i] = delta_i;
            delta_tape[y_base + ulong(i) * y_step] = delta_i;
        }

        float q_inv_i = 1.0f;
        if (norm_qk) {
            float q_sq = 0.0f;
            for (uint d = 0u; d < n_per_t; d++) {
                float qv = float(qp_i[n_per_t * lid + d]);
                q_sq = fma(qv, qv, q_sq);
            }
            q_sq += simd_shuffle_xor(q_sq, 1);
            q_sq += simd_shuffle_xor(q_sq, 2);
            q_sq += simd_shuffle_xor(q_sq, 4);
            q_sq += simd_shuffle_xor(q_sq, 8);
            q_sq += simd_shuffle_xor(q_sq, 16);
            q_inv_i = rsqrt(q_sq * inv_dk + qk_rms_eps);
        }

        float qi_reg[16];
        float s0q = 0.0f;
        for (uint d = 0u; d < n_per_t; d++) {
            uint s_idx = n_per_t * lid + d;
            float qe = float(qp_i[s_idx]);
            if (norm_qk) {
                qe = float(T(float(T(qe * q_inv_i)) * q_scale));
            }
            qi_reg[d] = qe;
            s0q = fma(sv0[d], qe, s0q);
        }
        s0q += simd_shuffle_xor(s0q, 1);
        s0q += simd_shuffle_xor(s0q, 2);
        s0q += simd_shuffle_xor(s0q, 4);
        s0q += simd_shuffle_xor(s0q, 8);
        s0q += simd_shuffle_xor(s0q, 16);

        float out = 0.0f;
        decay = 1.0f;
        cur = int(i);
        while (cur >= 0) {
            float gkq = 0.0f;
            if (uint(cur) == i) {
                for (uint d = 0u; d < n_per_t; d++) {
                    gkq = fma(ki_reg[d], qi_reg[d], gkq);
                }
            } else {
                const device T *kp_c = k + k_base + ulong(cur) * k_step;
                float k_inv_c = sm_kinv[uint(cur)];
                for (uint d = 0u; d < n_per_t; d++) {
                    uint s_idx = n_per_t * lid + d;
                    float kc = float(kp_c[s_idx]);
                    if (norm_qk) {
                        kc = float(T(float(T(kc * k_inv_c)) * k_scale));
                    }
                    gkq = fma(kc, qi_reg[d], gkq);
                }
            }
            gkq += simd_shuffle_xor(gkq, 1);
            gkq += simd_shuffle_xor(gkq, 2);
            gkq += simd_shuffle_xor(gkq, 4);
            gkq += simd_shuffle_xor(gkq, 8);
            gkq += simd_shuffle_xor(gkq, 16);
            if (lid == 0u) {
                out = fma(decay * gkq, sm_delta[sid * 32u + uint(cur)], out);
            }
            decay *= sm_g[uint(cur)];
            cur = sm_parents[uint(cur)];
        }
        if (lid == 0u) {
            out = fma(decay, s0q, out);
            y[y_base + ulong(i) * y_step] = T(out);
        }
    }
}

#define DEFINE_GATED_DELTA_VERIFY_TREE(SFX, T)                                            \
kernel void dfm_m4_gated_delta_verify_tree_##SFX(                                         \
    const device T *q [[buffer(0)]],                                                      \
    const device T *k [[buffer(1)]],                                                      \
    const device T *v [[buffer(2)]],                                                      \
    const device uchar *g_or_a [[buffer(3)]],                                             \
    const device uchar *beta_or_b [[buffer(4)]],                                          \
    const device uchar *a_log [[buffer(5)]],                                              \
    const device T *dt_bias [[buffer(6)]],                                                \
    const device int *parents [[buffer(7)]],                                              \
    const device float *state_ro [[buffer(8)]],                                           \
    device T *y [[buffer(9)]],                                                            \
    device float *delta_tape [[buffer(10)]],                                              \
    device T *k_tape [[buffer(11)]],                                                      \
    device float *g_tape [[buffer(12)]],                                                  \
    constant GatedDeltaVerifyTreeParams &p [[buffer(13)]],                                \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    alignas(16) threadgroup T sm_k[16 * 128];                                             \
    alignas(16) threadgroup T sm_q[4 * 128];                                              \
    threadgroup int sm_parents[32];                                                       \
    threadgroup float sm_g[32];                                                           \
    threadgroup float sm_beta[32];                                                        \
    threadgroup float sm_kinv[32];                                                        \
    threadgroup float sm_gkk[16 * 16];                                                    \
    threadgroup float sm_gkq[4 * 16];                                                     \
    threadgroup float sm_delta[4 * 16 * 8];                                               \
    dfm_gated_delta_verify_tree_impl<T>(                                                  \
        q, k, v, g_or_a, beta_or_b, a_log, dt_bias, parents, state_ro,                    \
        y, delta_tape, k_tape, g_tape, p,                                                 \
        sm_k, sm_q, sm_parents, sm_g, sm_beta, sm_kinv, sm_gkk, sm_gkq, sm_delta,         \
        tgid, sid, lid                                                                    \
    );                                                                                    \
}

DEFINE_GATED_DELTA_VERIFY_TREE(bf16, bfloat)
DEFINE_GATED_DELTA_VERIFY_TREE(f16,  half)
DEFINE_GATED_DELTA_VERIFY_TREE(f32,  float)

template <typename T>
static void dfm_gated_delta_commit_path_impl(
    const device T *k_tape,
    const device float *delta_tape,
    const device float *g_tape,
    const device int *path_buf,
    device float *state_rw,
    constant GatedDeltaCommitPathParams &p,
    threadgroup uint *sm_path,
    threadgroup float *sm_R,
    threadgroup float *sm_G_tot,
    uint2 tgid,
    uint sid,
    uint lid
) {
    uint n = tgid.y;
    ulong total_bhv = ulong(p.b) * ulong(p.hv);
    if (ulong(n) >= total_bhv) return;

    int raw_a = path_buf[0];
    uint max_a = min(p.max_accept, p.m);
    uint a = (raw_a <= 0) ? 0u : uint(min(raw_a, int(max_a)));
    if (a == 0u) return;

    uint M = p.m;
    uint Hk = p.hk;
    uint Hv = p.hv;
    uint Dk = p.dk;
    uint Dv = p.dv;
    uint b_idx = n / Hv;
    uint hv_idx = n - b_idx * Hv;
    uint hk_idx = hv_idx / (Hv / Hk);

    ulong g_base = ulong(b_idx) * ulong(M) * ulong(Hv) + ulong(hv_idx);
    ulong g_step = ulong(Hv);

    if (sid == 0u && lid == 0u) {
        for (uint j = 0u; j < a; j++) {
            int raw_node = path_buf[1u + j];
            sm_path[j] = uint(clamp(raw_node, 0, int(M) - 1));
        }
        float r = 1.0f;
        for (int j = int(a) - 1; j >= 0; --j) {
            sm_R[j] = r;
            r *= g_tape[g_base + ulong(sm_path[j]) * g_step];
        }
        sm_G_tot[0] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dv_idx = tgid.x * 4u + sid;
    if (dv_idx >= Dv) return;

    float G_tot = sm_G_tot[0];
    ulong k_base = (ulong(b_idx) * ulong(M) * ulong(Hk) + ulong(hk_idx)) * ulong(Dk);
    ulong k_step = ulong(Hk) * ulong(Dk);
    ulong d_base = (ulong(b_idx) * ulong(M) * ulong(Hv) + ulong(hv_idx)) * ulong(Dv) + ulong(dv_idx);
    ulong d_step = ulong(Hv) * ulong(Dv);
    device float *st_ptr = state_rw + (ulong(n) * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);

    if (Dk == 128u) {
        uint s_off = lid * 4u;
        bool aligned = (ulong(st_ptr) & 15ul) == 0ul;
        float4 sv = aligned
            ? reinterpret_cast<const device float4 *>(st_ptr)[lid]
            : float4(st_ptr[s_off + 0u], st_ptr[s_off + 1u], st_ptr[s_off + 2u], st_ptr[s_off + 3u]);
        sv *= G_tot;
        for (uint j = 0u; j < a; j++) {
            uint nj = sm_path[j];
            float coeff = sm_R[j] * delta_tape[d_base + ulong(nj) * d_step];
            const device T *kp = k_tape + k_base + ulong(nj) * k_step + s_off;
            float4 kv = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
            sv = fma(kv, float4(coeff), sv);
        }
        if (aligned) {
            reinterpret_cast<device float4 *>(st_ptr)[lid] = sv;
        } else {
            st_ptr[s_off + 0u] = sv.x;
            st_ptr[s_off + 1u] = sv.y;
            st_ptr[s_off + 2u] = sv.z;
            st_ptr[s_off + 3u] = sv.w;
        }
        return;
    }

    uint n_per_t = Dk >> 5;
    float state[16];
    for (uint i = 0u; i < n_per_t; i++) {
        state[i] = st_ptr[n_per_t * lid + i] * G_tot;
    }
    for (uint j = 0u; j < a; j++) {
        uint nj = sm_path[j];
        float coeff = sm_R[j] * delta_tape[d_base + ulong(nj) * d_step];
        const device T *kp = k_tape + k_base + ulong(nj) * k_step;
        for (uint i = 0u; i < n_per_t; i++) {
            state[i] = fma(float(kp[n_per_t * lid + i]), coeff, state[i]);
        }
    }
    for (uint i = 0u; i < n_per_t; i++) {
        st_ptr[n_per_t * lid + i] = state[i];
    }
}

#define DEFINE_GATED_DELTA_COMMIT_PATH(SFX, T)                                            \
kernel void dfm_m4_gated_delta_commit_path_##SFX(                                         \
    const device T *k_tape [[buffer(0)]],                                                 \
    const device float *delta_tape [[buffer(1)]],                                         \
    const device float *g_tape [[buffer(2)]],                                             \
    const device int *path_buf [[buffer(3)]],                                             \
    device float *state_rw [[buffer(4)]],                                                 \
    constant GatedDeltaCommitPathParams &p [[buffer(5)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup uint sm_path[32];                                                         \
    threadgroup float sm_R[32];                                                           \
    threadgroup float sm_G_tot[1];                                                        \
    dfm_gated_delta_commit_path_impl<T>(                                                  \
        k_tape, delta_tape, g_tape, path_buf, state_rw, p,                                \
        sm_path, sm_R, sm_G_tot, tgid, sid, lid                                           \
    );                                                                                    \
}

DEFINE_GATED_DELTA_COMMIT_PATH(bf16, bfloat)
DEFINE_GATED_DELTA_COMMIT_PATH(f16,  half)
DEFINE_GATED_DELTA_COMMIT_PATH(f32,  float)
