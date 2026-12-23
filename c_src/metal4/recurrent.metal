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
