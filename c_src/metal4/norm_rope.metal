#include "dfm_m4_common.h"

/* =========================================================================
 * Group C: RMSNorm (1-barrier simd_sum register-cached + arbitrary fallback)
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_rms_norm_impl(
    const device T *in,
    const device T *gamma,
    device T *out,
    constant RmsNormParams &p,
    threadgroup float *sm_sq,
    uint row,
    uint tid,
    uint sid,
    uint lid
) {
    if (row >= p.rows) return;
    uint cols = p.cols;
    float eps = as_type<float>(p.eps_bits);
    float denom = as_type<float>(p.denom_bits);
    float g_shift = as_type<float>(p.gamma_shift_bits);
    bool has_gamma = (p.has_gamma != 0u);
    bool cbg = (p.cast_before_gamma != 0u);
    bool round_shift = (p.round_shift != 0u);

    ulong row_off = ulong(row) * cols;
    device T *y_row = out + row_off;

    /* Vectorized 1-pass register-cached path for cols <= 4096 (covers hidden=4096 in 1 read pass!) */
    constexpr ulong k_vec4_align_mask = ulong(alignof(vec<T, 4>)) - 1ul;
    if (cols <= 4096u && (cols & 3u) == 0u &&
        ((ulong(y_row) & k_vec4_align_mask) == 0ul) &&
        (INPLACE || ((ulong(in + row_off) & k_vec4_align_mask) == 0ul)) &&
        (!has_gamma || ((ulong(gamma) & k_vec4_align_mask) == 0ul))) {
        using Vec4 = vec<T, 4>;
        uint cols4 = cols >> 2;
        device Vec4 *y4 = reinterpret_cast<device Vec4 *>(y_row);
        const device Vec4 *x4 = INPLACE ? nullptr : reinterpret_cast<const device Vec4 *>(in + row_off);
        const device Vec4 *g4 = has_gamma ? reinterpret_cast<const device Vec4 *>(gamma) : nullptr;

        float4 regs4[4];
        float sq = 0.0f;
        uint count = 0u;
        for (uint c4 = tid; c4 < cols4; c4 += 256u) {
            float4 v = INPLACE ? float4(y4[c4]) : float4(x4[c4]);
            regs4[count++] = v;
            sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        }
        float inv_rms = dfm_rms_norm_inv_rms_sg<8u>(sq, sm_sq, sid, lid, denom, eps);

        uint idx = 0u;
        for (uint c4 = tid; c4 < cols4; c4 += 256u) {
            y4[c4] = dfm_rms_norm_apply_vec4<T>(
                regs4[idx++], inv_rms, g4, c4, has_gamma, cbg, g_shift, round_shift
            );
        }
        return;
    }

    if (cols <= 2048u) {
        float regs[8];
        float sq = 0.0f;
        uint count = 0u;
        for (uint c = tid; c < cols; c += 256u) {
            float v = INPLACE ? float(y_row[c]) : float(in[row_off + c]);
            regs[count++] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lid == 0u) sm_sq[sid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = simd_sum((lid < 8u) ? sm_sq[lid] : 0.0f);
        float inv_rms = rsqrt(tot * (1.0f / denom) + eps);

        uint idx = 0u;
        for (uint c = tid; c < cols; c += 256u) {
            float nv = regs[idx++] * inv_rms;
            if (has_gamma) {
                if (cbg) nv = float(T(nv));
                float g = float(gamma[c]);
                if (g_shift != 0.0f) {
                    g += g_shift;
                    if (round_shift) g = float(T(g));
                }
                nv *= g;
            }
            y_row[c] = T(nv);
        }
        return;
    }

    float sq = 0.0f;
    for (ulong c = ulong(tid); c < ulong(cols); c += 256ul) {
        float v = INPLACE ? float(y_row[c]) : float(in[row_off + c]);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (lid == 0u) sm_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lid < 8u) ? sm_sq[lid] : 0.0f);
    float inv_rms = rsqrt(tot * (1.0f / denom) + eps);

    for (ulong c = ulong(tid); c < ulong(cols); c += 256ul) {
        float nv = (INPLACE ? float(y_row[c]) : float(in[row_off + c])) * inv_rms;
        if (has_gamma) {
            if (cbg) nv = float(T(nv));
            float g = float(gamma[c]);
            if (g_shift != 0.0f) {
                g += g_shift;
                if (round_shift) g = float(T(g));
            }
            nv *= g;
        }
        y_row[c] = T(nv);
    }
}

#define DEFINE_RMS_NORM(SFX, T)                                                           \
kernel void dfm_m4_rms_norm_##SFX(                                                        \
    const device T *in [[buffer(0)]],                                                     \
    const device T *gamma [[buffer(1)]],                                                  \
    device T *out [[buffer(2)]],                                                          \
    constant RmsNormParams &p [[buffer(3)]],                                              \
    uint row [[threadgroup_position_in_grid]],                                            \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[8];                                                           \
    dfm_rms_norm_impl<T, false>(in, gamma, out, p, sm_sq, row, tid, sid, lid);            \
}                                                                                         \
kernel void dfm_m4_rms_norm_##SFX##_inplace(                                              \
    const device T *in [[buffer(0)]],                                                     \
    const device T *gamma [[buffer(1)]],                                                  \
    device T *out [[buffer(2)]],                                                          \
    constant RmsNormParams &p [[buffer(3)]],                                              \
    uint row [[threadgroup_position_in_grid]],                                            \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[8];                                                           \
    dfm_rms_norm_impl<T, true>(in, gamma, out, p, sm_sq, row, tid, sid, lid);             \
}

DEFINE_RMS_NORM(bf16, bfloat)
DEFINE_RMS_NORM(f16,  half)
DEFINE_RMS_NORM(f32,  float)

/* =========================================================================
 * Extended Grouped / Gated / Pre-Add RMSNorm
 * ========================================================================= */

template <typename T, bool INPLACE>
static void dfm_rms_norm_ex_impl(
    const device T *in,
    const device T *gamma,
    const device T *gate,
    const device T *residual,
    device T *out,
    constant RmsNormExParams &p,
    threadgroup float *sm_sq,
    uint g_row,
    uint tid,
    uint sid,
    uint lid
) {
    uint num_groups = p.cols / p.group_size;
    ulong total_groups = ulong(p.rows) * ulong(num_groups);
    if (ulong(g_row) >= total_groups) return;

    uint gsz = p.group_size;
    float eps = as_type<float>(p.eps_bits);
    float denom = as_type<float>(p.denom_bits);
    float g_shift = as_type<float>(p.gamma_shift_bits);

    bool has_gamma = (p.flags & 1u) != 0u;
    bool cbg = (p.flags & 2u) != 0u;
    bool round_shift = (p.flags & 4u) != 0u;
    bool has_preadd = (p.flags & 8u) != 0u;
    bool round_preadd = (p.flags & 16u) != 0u;
    bool round_before_gate = (p.flags & 32u) != 0u;
    uint gate_act = p.gate_act;
    bool has_gate = (gate_act != 0u);

    ulong row_off = ulong(g_row) * ulong(gsz);
    device T *y_row = out + row_off;
    const device T *x_row = INPLACE ? nullptr : (in + row_off);
    const device T *g_row_ptr = has_gamma
        ? (gamma + ulong(g_row % p.gamma_groups) * ulong(gsz))
        : nullptr;
    const device T *z_row = nullptr;
    if (has_gate) {
        if (p.gate_row_stride == 0u) {
            z_row = gate + row_off;
        } else {
            uint r_idx = (num_groups == 1u) ? g_row : (g_row / num_groups);
            uint g_idx = (num_groups == 1u) ? 0u : (g_row - r_idx * num_groups);
            ulong z_off = ulong(r_idx) * ulong(p.gate_row_stride) + ulong(p.gate_off) + ulong(g_idx) * ulong(gsz);
            z_row = gate + z_off;
        }
    }
    const device T *r_row = has_preadd ? (residual + row_off) : nullptr;

    /* Single-simdgroup barrier-free fast path for small groups (gsz <= 128, tg = 32). */
    if (gsz <= 128u) {
        constexpr ulong k_vec4_align_mask = ulong(alignof(vec<T, 4>)) - 1ul;
        if ((gsz & 3u) == 0u &&
            ((ulong(y_row) & k_vec4_align_mask) == 0ul) &&
            (INPLACE || ((ulong(x_row) & k_vec4_align_mask) == 0ul)) &&
            (!has_gamma || ((ulong(g_row_ptr) & k_vec4_align_mask) == 0ul)) &&
            (!has_gate || ((ulong(z_row) & k_vec4_align_mask) == 0ul)) &&
            (!has_preadd || ((ulong(r_row) & k_vec4_align_mask) == 0ul))) {
            using Vec4 = vec<T, 4>;
            uint cols4 = gsz >> 2;
            float4 v = float4(0.0f);
            float sq = 0.0f;
            if (tid < cols4) {
                device Vec4 *y4 = reinterpret_cast<device Vec4 *>(y_row);
                const device Vec4 *x4 = INPLACE ? nullptr : reinterpret_cast<const device Vec4 *>(x_row);
                v = INPLACE ? float4(y4[tid]) : float4(x4[tid]);
                if (has_preadd) {
                    const device Vec4 *r4 = reinterpret_cast<const device Vec4 *>(r_row);
                    v += float4(r4[tid]);
                    if (round_preadd) v = float4(Vec4(v));
                }
                sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
            }
            float inv_rms = rsqrt(simd_sum(sq) * (1.0f / denom) + eps);
            if (tid < cols4) {
                float4 nv = v * inv_rms;
                if (has_gamma) {
                    if (cbg) nv = float4(Vec4(nv));
                    const device Vec4 *g4 = reinterpret_cast<const device Vec4 *>(g_row_ptr);
                    float4 gv = float4(g4[tid]);
                    if (g_shift != 0.0f) {
                        gv += g_shift;
                        if (round_shift) gv = float4(Vec4(gv));
                    }
                    nv *= gv;
                }
                if (has_gate) {
                    if (round_before_gate) nv = float4(Vec4(nv));
                    const device Vec4 *z4 = reinterpret_cast<const device Vec4 *>(z_row);
                    nv *= dfm_rms_ex_gate_factor4<T>(float4(z4[tid]), gate_act);
                }
                reinterpret_cast<device Vec4 *>(y_row)[tid] = Vec4(nv);
            }
            return;
        }

        float regs[4];
        float sq = 0.0f;
        uint count = 0u;
        for (uint c = tid; c < gsz; c += 32u) {
            float v = INPLACE ? float(y_row[c]) : float(x_row[c]);
            if (has_preadd) {
                v += float(r_row[c]);
                if (round_preadd) v = float(T(v));
            }
            regs[count++] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / denom) + eps);
        uint idx = 0u;
        for (uint c = tid; c < gsz; c += 32u) {
            float nv = regs[idx++] * inv_rms;
            if (has_gamma) {
                if (cbg) nv = float(T(nv));
                float gv = float(g_row_ptr[c]);
                if (g_shift != 0.0f) {
                    gv += g_shift;
                    if (round_shift) gv = float(T(gv));
                }
                nv *= gv;
            }
            if (has_gate) {
                if (round_before_gate) nv = float(T(nv));
                nv *= dfm_rms_ex_gate_factor<T>(float(z_row[c]), gate_act);
            }
            y_row[c] = T(nv);
        }
        return;
    }

    /* 256-thread Vec4 register-cached path for 128 < gsz <= 4096. */
    constexpr ulong k_vec4_align_mask = ulong(alignof(vec<T, 4>)) - 1ul;
    if (gsz <= 4096u && (gsz & 3u) == 0u &&
        ((ulong(y_row) & k_vec4_align_mask) == 0ul) &&
        (INPLACE || ((ulong(x_row) & k_vec4_align_mask) == 0ul)) &&
        (!has_gamma || ((ulong(g_row_ptr) & k_vec4_align_mask) == 0ul)) &&
        (!has_gate || ((ulong(z_row) & k_vec4_align_mask) == 0ul)) &&
        (!has_preadd || ((ulong(r_row) & k_vec4_align_mask) == 0ul))) {
        using Vec4 = vec<T, 4>;
        uint cols4 = gsz >> 2;
        device Vec4 *y4 = reinterpret_cast<device Vec4 *>(y_row);
        const device Vec4 *x4 = INPLACE ? nullptr : reinterpret_cast<const device Vec4 *>(x_row);
        const device Vec4 *g4 = has_gamma ? reinterpret_cast<const device Vec4 *>(g_row_ptr) : nullptr;
        const device Vec4 *z4 = has_gate ? reinterpret_cast<const device Vec4 *>(z_row) : nullptr;
        const device Vec4 *r4 = has_preadd ? reinterpret_cast<const device Vec4 *>(r_row) : nullptr;

        float4 regs4[4];
        float sq = 0.0f;
        uint count = 0u;
        for (uint c4 = tid; c4 < cols4; c4 += 256u) {
            float4 v = INPLACE ? float4(y4[c4]) : float4(x4[c4]);
            if (has_preadd) {
                v += float4(r4[c4]);
                if (round_preadd) v = float4(Vec4(v));
            }
            regs4[count++] = v;
            sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        }
        float inv_rms = dfm_rms_norm_inv_rms_sg<8u>(sq, sm_sq, sid, lid, denom, eps);

        uint idx = 0u;
        for (uint c4 = tid; c4 < cols4; c4 += 256u) {
            float4 nv = regs4[idx++] * inv_rms;
            if (has_gamma) {
                if (cbg) nv = float4(Vec4(nv));
                float4 gv = float4(g4[c4]);
                if (g_shift != 0.0f) {
                    gv += g_shift;
                    if (round_shift) gv = float4(Vec4(gv));
                }
                nv *= gv;
            }
            if (has_gate) {
                if (round_before_gate) nv = float4(Vec4(nv));
                nv *= dfm_rms_ex_gate_factor4<T>(float4(z4[c4]), gate_act);
            }
            y4[c4] = Vec4(nv);
        }
        return;
    }

    if (gsz <= 2048u) {
        float regs[8];
        float sq = 0.0f;
        uint count = 0u;
        for (uint c = tid; c < gsz; c += 256u) {
            float v = INPLACE ? float(y_row[c]) : float(x_row[c]);
            if (has_preadd) {
                v += float(r_row[c]);
                if (round_preadd) v = float(T(v));
            }
            regs[count++] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = dfm_rms_norm_inv_rms_sg<8u>(sq, sm_sq, sid, lid, denom, eps);
        uint idx = 0u;
        for (uint c = tid; c < gsz; c += 256u) {
            float nv = regs[idx++] * inv_rms;
            if (has_gamma) {
                if (cbg) nv = float(T(nv));
                float gv = float(g_row_ptr[c]);
                if (g_shift != 0.0f) {
                    gv += g_shift;
                    if (round_shift) gv = float(T(gv));
                }
                nv *= gv;
            }
            if (has_gate) {
                if (round_before_gate) nv = float(T(nv));
                nv *= dfm_rms_ex_gate_factor<T>(float(z_row[c]), gate_act);
            }
            y_row[c] = T(nv);
        }
        return;
    }

    /* General arbitrary-size 2-pass fallback. */
    float sq = 0.0f;
    for (ulong c = ulong(tid); c < ulong(gsz); c += 256ul) {
        float v = INPLACE ? float(y_row[c]) : float(x_row[c]);
        if (has_preadd) {
            v += float(r_row[c]);
            if (round_preadd) v = float(T(v));
        }
        sq = fma(v, v, sq);
    }
    float inv_rms = dfm_rms_norm_inv_rms_sg<8u>(sq, sm_sq, sid, lid, denom, eps);
    for (ulong c = ulong(tid); c < ulong(gsz); c += 256ul) {
        float v = INPLACE ? float(y_row[c]) : float(x_row[c]);
        if (has_preadd) {
            v += float(r_row[c]);
            if (round_preadd) v = float(T(v));
        }
        float nv = v * inv_rms;
        if (has_gamma) {
            if (cbg) nv = float(T(nv));
            float gv = float(g_row_ptr[c]);
            if (g_shift != 0.0f) {
                gv += g_shift;
                if (round_shift) gv = float(T(gv));
            }
            nv *= gv;
        }
        if (has_gate) {
            if (round_before_gate) nv = float(T(nv));
            nv *= dfm_rms_ex_gate_factor<T>(float(z_row[c]), gate_act);
        }
        y_row[c] = T(nv);
    }
}

#define DEFINE_RMS_NORM_EX(SFX, T)                                                        \
kernel void dfm_m4_rms_norm_ex_##SFX(                                                     \
    const device T *in [[buffer(0)]],                                                     \
    const device T *gamma [[buffer(1)]],                                                  \
    const device T *gate [[buffer(2)]],                                                   \
    const device T *residual [[buffer(3)]],                                               \
    device T *out [[buffer(4)]],                                                          \
    constant RmsNormExParams &p [[buffer(5)]],                                            \
    uint g_row [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[8];                                                           \
    dfm_rms_norm_ex_impl<T, false>(in, gamma, gate, residual, out, p, sm_sq, g_row, tid, sid, lid); \
}                                                                                         \
kernel void dfm_m4_rms_norm_ex_##SFX##_inplace(                                           \
    const device T *in [[buffer(0)]],                                                     \
    const device T *gamma [[buffer(1)]],                                                  \
    const device T *gate [[buffer(2)]],                                                   \
    const device T *residual [[buffer(3)]],                                               \
    device T *out [[buffer(4)]],                                                          \
    constant RmsNormExParams &p [[buffer(5)]],                                            \
    uint g_row [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_sq[8];                                                           \
    dfm_rms_norm_ex_impl<T, true>(in, gamma, gate, residual, out, p, sm_sq, g_row, tid, sid, lid); \
}

DEFINE_RMS_NORM_EX(bf16, bfloat)
DEFINE_RMS_NORM_EX(f16,  half)
DEFINE_RMS_NORM_EX(f32,  float)

/* =========================================================================
 * Group D: Fused QKV-Post (Slice + QK-RMSNorm + RoPE + KV Cache Scatter)
 * ========================================================================= */

static inline ulong dfm_qkv_in_base(uint row, ulong dim, uint slice_stride, uint slice_off, uint slice_heads) {
    if (slice_stride == 0u) {
        return ulong(row) * dim;
    }
    uint tok = row / slice_heads;
    uint hd = row - tok * slice_heads;
    return ulong(tok) * slice_stride + ulong(slice_off) + ulong(hd) * dim;
}

static inline ulong dfm_rope_cs_base(uint row, uint S, uint H, uint sb, uint ss, uint sh) {
    ulong sh_prod = ulong(S) * ulong(H);
    ulong b = ulong(row) / sh_prod;
    ulong rem = ulong(row) - b * sh_prod;
    ulong s = rem / ulong(H);
    ulong h = rem - s * ulong(H);
    return b * ulong(sb) + s * ulong(ss) + h * ulong(sh);
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_qkv_rope_row(
    const device T *in_buf,
    ulong in_base,
    const device T *cos_buf,
    const device T *sin_buf,
    ulong cbase,
    ulong sbase,
    device T *out_buf,
    ulong out_base,
    device T *extra_out,
    ulong extra_base,
    bool has_extra,
    const device T *gamma,
    bool has_norm,
    bool has_gamma,
    bool cbg,
    float eps,
    float inv_denom,
    uint half_d,
    bool cs_full,
    bool cos_last_unit,
    bool sin_last_unit,
    uint lid
) {
    float inv_rms = 1.0f;
    if (has_norm && half_d <= 128u) {
        float ra[4] = {0, 0, 0, 0};
        float rb[4] = {0, 0, 0, 0};
        float sq = 0.0f;
        uint it = 0u;
        for (uint c = lid; c < half_d; c += 32u) {
            float a = float(in_buf[in_base + c]);
            float b = float(in_buf[in_base + half_d + c]);
            ra[it] = a;
            rb[it] = b;
            it++;
            sq = fma(a, a, sq);
            sq = fma(b, b, sq);
        }
        inv_rms = rsqrt(simd_sum(sq) * inv_denom + eps);
        it = 0u;
        for (uint c = lid; c < half_d; c += 32u) {
            float n1 = ra[it] * inv_rms;
            float n2 = rb[it] * inv_rms;
            it++;
            if (has_gamma) {
                if (cbg) {
                    n1 = float(T(n1));
                    n2 = float(T(n2));
                }
                n1 *= float(gamma[c]);
                n2 *= float(gamma[half_d + c]);
            }
            float x1 = float(T(n1));
            float x2 = float(T(n2));
            float c1 = float(cos_buf[cos_last_unit ? cbase : (cbase + c)]);
            float s1 = float(sin_buf[sin_last_unit ? sbase : (sbase + c)]);
            float c2 = (cs_full && !cos_last_unit) ? float(cos_buf[cbase + half_d + c]) : c1;
            float s2 = (cs_full && !sin_last_unit) ? float(sin_buf[sbase + half_d + c]) : s1;
            T r1 = T(x1 * c1 - x2 * s1);
            T r2 = T(x2 * c2 + x1 * s2);
            out_buf[out_base + c] = r1;
            out_buf[out_base + half_d + c] = r2;
            if (has_extra) {
                extra_out[extra_base + c] = r1;
                extra_out[extra_base + half_d + c] = r2;
            }
        }
        return;
    }

    ulong half_d_u64 = ulong(half_d);
    if (has_norm) {
        float sq = 0.0f;
        for (ulong c = ulong(lid); c < half_d_u64; c += 32ul) {
            float a = float(in_buf[in_base + c]);
            float b = float(in_buf[in_base + half_d_u64 + c]);
            sq = fma(a, a, sq);
            sq = fma(b, b, sq);
        }
        inv_rms = rsqrt(simd_sum(sq) * inv_denom + eps);
    }

    for (ulong c = ulong(lid); c < half_d_u64; c += 32ul) {
        float x1 = float(in_buf[in_base + c]);
        float x2 = float(in_buf[in_base + half_d_u64 + c]);
        if (has_norm) {
            float n1 = x1 * inv_rms;
            float n2 = x2 * inv_rms;
            if (has_gamma) {
                if (cbg) {
                    n1 = float(T(n1));
                    n2 = float(T(n2));
                }
                n1 *= float(gamma[c]);
                n2 *= float(gamma[half_d_u64 + c]);
            }
            x1 = float(T(n1));
            x2 = float(T(n2));
        }
        float c1 = float(cos_buf[cos_last_unit ? cbase : (cbase + c)]);
        float s1 = float(sin_buf[sin_last_unit ? sbase : (sbase + c)]);
        float c2 = (cs_full && !cos_last_unit) ? float(cos_buf[cbase + half_d_u64 + c]) : c1;
        float s2 = (cs_full && !sin_last_unit) ? float(sin_buf[sbase + half_d_u64 + c]) : s1;
        T r1 = T(x1 * c1 - x2 * s1);
        T r2 = T(x2 * c2 + x1 * s2);
        out_buf[out_base + c] = r1;
        out_buf[out_base + half_d_u64 + c] = r2;
        if (has_extra) {
            extra_out[extra_base + c] = r1;
            extra_out[extra_base + half_d_u64 + c] = r2;
        }
    }
}

template <typename T>
static void dfm_qkv_post_impl(
    const device T *q_in,
    const device T *k_in,
    const device T *v_in,
    const device T *cos_buf,
    const device T *sin_buf,
    device T *q_out,
    device T *k_out,
    device T *v_out,
    const device T *q_gam,
    const device T *k_gam,
    device T *k_slice_out,
    device T *v_slice_out,
    const device uchar *dyn_start_buf,
    constant QkvPostParams &p,
    uint tgid_x,
    uint sid,
    uint lid
) {
    ulong row_u64 = ulong(tgid_x) * 4ul + ulong(sid);
    ulong q_rows_u64 = ulong(p.q_rows);
    ulong kv_rows_u64 = ulong(p.kv_rows);
    uint half_d = p.half_d;
    ulong dim = ulong(half_d) * 2ul;
    uint fl = p.flags;

    ulong tbase = p.static_tbase;
    if ((fl & (1u << 11)) != 0u) {
        long raw_s = ((fl & (1u << 12)) != 0u)
            ? long(*reinterpret_cast<const device int *>(dyn_start_buf))
            : *reinterpret_cast<const device long *>(dyn_start_buf);
        if (raw_s < 0) raw_s = 0;
        if (raw_s > long(p.dyn_max_start)) raw_s = long(p.dyn_max_start);
        tbase += ulong(raw_s) * p.dyn_stride;
    }

    bool cs_full = (fl & (1u << 6)) != 0u;
    bool cos_last_unit = (fl & (1u << 7)) != 0u;
    bool sin_last_unit = (fl & (1u << 8)) != 0u;

    if (row_u64 < q_rows_u64) {
        uint row = uint(row_u64);
        ulong in_base = dfm_qkv_in_base(row, dim, p.q_slice_stride, p.q_slice_off, p.q_slice_heads);
        ulong out_base = ulong(row) * dim;
        ulong cbase = dfm_rope_cs_base(row, p.S, p.H_q, p.cos_sb, p.cos_ss, p.cos_sh);
        ulong sbase = dfm_rope_cs_base(row, p.S, p.H_q, p.sin_sb, p.sin_ss, p.sin_sh);
        dfm_qkv_rope_row<T>(
            q_in, in_base, cos_buf, sin_buf, cbase, sbase,
            q_out, out_base, q_out, 0, false, q_gam,
            (fl & 1u) != 0u, (fl & 4u) != 0u, (fl & 16u) != 0u,
            as_type<float>(p.q_norm_eps_bits), as_type<float>(p.q_norm_inv_denom_bits),
            half_d, cs_full, cos_last_unit, sin_last_unit, lid
        );
    } else if (row_u64 < q_rows_u64 + kv_rows_u64) {
        uint krow = uint(row_u64 - q_rows_u64);
        ulong in_base = dfm_qkv_in_base(krow, dim, p.k_slice_stride, p.k_slice_off, p.k_slice_heads);
        ulong kbase = ulong(krow) * dim;
        uint k_s = (p.k_seq_dim > 0u) ? p.k_seq_dim : p.S;
        ulong cbase = dfm_rope_cs_base(krow, k_s, p.H_kv, p.cos_sb, p.cos_ss, p.cos_sh);
        ulong sbase = dfm_rope_cs_base(krow, k_s, p.H_kv, p.sin_sb, p.sin_ss, p.sin_sh);
        dfm_qkv_rope_row<T>(
            k_in, in_base, cos_buf, sin_buf, cbase, sbase,
            k_out, tbase + kbase, k_slice_out, kbase, (fl & (1u << 9)) != 0u, k_gam,
            (fl & 2u) != 0u, (fl & 8u) != 0u, (fl & 32u) != 0u,
            as_type<float>(p.k_norm_eps_bits), as_type<float>(p.k_norm_inv_denom_bits),
            half_d, cs_full, cos_last_unit, sin_last_unit, lid
        );
    } else if (row_u64 < q_rows_u64 + 2ul * kv_rows_u64) {
        uint vrow = uint(row_u64 - q_rows_u64 - kv_rows_u64);
        ulong in_base = dfm_qkv_in_base(vrow, dim, p.v_slice_stride, p.v_slice_off, p.v_slice_heads);
        ulong vbase = ulong(vrow) * dim;
        bool has_vsl = (fl & (1u << 10)) != 0u;
        for (ulong c = ulong(lid); c < dim; c += 32ul) {
            T vv = v_in[in_base + c];
            v_out[tbase + vbase + c] = vv;
            if (has_vsl) v_slice_out[vbase + c] = vv;
        }
    }
}

#define DEFINE_QKV_POST(SFX, T)                                                           \
kernel void dfm_m4_qkv_post_##SFX(                                                        \
    const device T *q_in [[buffer(0)]],                                                   \
    const device T *k_in [[buffer(1)]],                                                   \
    const device T *v_in [[buffer(2)]],                                                   \
    const device T *cos_b [[buffer(3)]],                                                  \
    const device T *sin_b [[buffer(4)]],                                                  \
    device T *q_out [[buffer(5)]],                                                        \
    device T *k_out [[buffer(6)]],                                                        \
    device T *v_out [[buffer(7)]],                                                        \
    const device T *q_gam [[buffer(8)]],                                                  \
    const device T *k_gam [[buffer(9)]],                                                  \
    device T *k_sl [[buffer(10)]],                                                        \
    device T *v_sl [[buffer(11)]],                                                        \
    const device uchar *dyn_s [[buffer(12)]],                                             \
    constant QkvPostParams &p [[buffer(13)]],                                             \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    dfm_qkv_post_impl<T>(q_in, k_in, v_in, cos_b, sin_b, q_out, k_out, v_out,             \
                         q_gam, k_gam, k_sl, v_sl, dyn_s, p, tgid_x, sid, lid);           \
}

DEFINE_QKV_POST(bf16, bfloat)
DEFINE_QKV_POST(f16,  half)
DEFINE_QKV_POST(f32,  float)

/* =========================================================================
 * Extended QKV-Post: Partial RoPE, Interleaved Gate Split, Strided Slicing
 * ========================================================================= */

template <typename T>
__attribute__((always_inline)) static inline void dfm_qkv_ex_norm_rope_row(
    const device T *in_buf,
    ulong in_base,
    device T *out_buf,
    ulong out_base,
    const device T *gamma,
    threadgroup float *sg_rot,
    uint D,
    uint rotary_dim,
    bool has_norm,
    bool has_gamma,
    bool cbg,
    bool round_shift,
    bool traditional,
    float eps,
    float g_shift,
    float rope_pos,
    float log2_theta,
    uint lid
) {
    uint half_rot = rotary_dim >> 1;

    /* Fast zero-SMEM register path for D <= 256, split-half partial RoPE with half_rot % 32 == 0. */
    if (D <= 256u && !traditional && (rotary_dim == 0u || (half_rot & 31u) == 0u)) {
        float regs[8];
        float sq = 0.0f;
        uint n_it = (D + 31u) >> 5;
        for (uint k = 0u; k < n_it; k++) {
            uint c = lid + k * 32u;
            float v = (c < D) ? float(in_buf[in_base + c]) : 0.0f;
            regs[k] = v;
            if (has_norm) sq = fma(v, v, sq);
        }
        if (has_norm) {
            float inv_rms = rsqrt(simd_sum(sq) * (1.0f / float(D)) + eps);
            for (uint k = 0u; k < n_it; k++) {
                uint c = lid + k * 32u;
                if (c < D) {
                    float nv = regs[k] * inv_rms;
                    if (has_gamma) {
                        if (cbg) nv = float(T(nv));
                        float g = float(gamma[c]);
                        if (g_shift != 0.0f) {
                            g += g_shift;
                            if (round_shift) g = float(T(g));
                        }
                        nv *= g;
                    }
                    regs[k] = float(T(nv));
                }
            }
        }
        uint rot_blocks = half_rot >> 5;
        for (uint rb = 0u; rb < rot_blocks; rb++) {
            uint pair_i = rb * 32u + lid;
            float co = 1.0f;
            float si = 0.0f;
            dfm_rope_sincos(rope_pos, pair_i, rotary_dim, log2_theta, co, si);
            float x1 = regs[rb];
            float x2 = regs[rb + rot_blocks];
            regs[rb] = float(T(x1 * co - x2 * si));
            regs[rb + rot_blocks] = float(T(x2 * co + x1 * si));
        }
        for (uint k = 0u; k < n_it; k++) {
            uint c = lid + k * 32u;
            if (c < D) {
                out_buf[out_base + c] = T(regs[k]);
            }
        }
        return;
    }

    /* General path: arbitrary D <= 512, arbitrary even rotary_dim <= D, split-half or traditional. */
    float inv_rms = 1.0f;
    if (has_norm) {
        float sq = 0.0f;
        for (uint c = lid; c < D; c += 32u) {
            float v = float(in_buf[in_base + c]);
            sq = fma(v, v, sq);
        }
        inv_rms = rsqrt(simd_sum(sq) * (1.0f / float(D)) + eps);
    }

    for (uint c = lid; c < D; c += 32u) {
        float v = float(in_buf[in_base + c]);
        if (has_norm) {
            float nv = v * inv_rms;
            if (has_gamma) {
                if (cbg) nv = float(T(nv));
                float g = float(gamma[c]);
                if (g_shift != 0.0f) {
                    g += g_shift;
                    if (round_shift) g = float(T(g));
                }
                nv *= g;
            }
            v = float(T(nv));
        }
        if (c < rotary_dim) {
            sg_rot[c] = v;
        } else {
            out_buf[out_base + c] = T(v);
        }
    }

    if (half_rot > 0u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lid; i < half_rot; i += 32u) {
            uint idx1 = traditional ? (i * 2u) : i;
            uint idx2 = traditional ? (i * 2u + 1u) : (i + half_rot);
            float x1 = sg_rot[idx1];
            float x2 = sg_rot[idx2];
            float co = 1.0f;
            float si = 0.0f;
            dfm_rope_sincos(rope_pos, i, rotary_dim, log2_theta, co, si);
            out_buf[out_base + idx1] = T(x1 * co - x2 * si);
            out_buf[out_base + idx2] = T(x2 * co + x1 * si);
        }
    }
}

template <typename T>
static void dfm_qkv_post_ex_impl(
    const device T *q_in,
    const device T *k_in,
    const device T *v_in,
    const device T *q_gam,
    const device T *k_gam,
    const device uchar *pos_buf,
    device T *q_out,
    device T *gate_out,
    device T *k_cache,
    device T *v_cache,
    constant QkvPostExParams &p,
    threadgroup float *sm_rot,
    uint tgid_x,
    uint sid,
    uint lid
) {
    ulong row_u64 = ulong(tgid_x) * 4ul + ulong(sid);
    ulong bt_tot = ulong(p.B) * ulong(p.T);
    ulong q_rows = bt_tot * ulong(p.H_q);
    ulong kv_rows = bt_tot * ulong(p.H_kv);
    if (row_u64 >= q_rows + 2ul * kv_rows) return;

    uint D = p.D;
    uint fl = p.flags;
    bool q_norm = (fl & (1u << 0)) != 0u;
    bool k_norm = (fl & (1u << 1)) != 0u;
    bool q_has_gam = (fl & (1u << 2)) != 0u;
    bool k_has_gam = (fl & (1u << 3)) != 0u;
    bool q_cbg = (fl & (1u << 4)) != 0u;
    bool k_cbg = (fl & (1u << 5)) != 0u;
    bool has_gate = (fl & (1u << 6)) != 0u;
    bool q_bshd = (fl & (1u << 7)) != 0u;
    bool kv_bshd = (fl & (1u << 8)) != 0u;
    bool has_pos_buf = (fl & (1u << 9)) != 0u;
    bool pos_is_s32 = (fl & (1u << 10)) != 0u;
    bool round_shift = (fl & (1u << 11)) != 0u;
    bool traditional = (fl & (1u << 12)) != 0u;
    bool pos_tree_depths = (fl & (1u << 13)) != 0u;

    long base_pos = has_pos_buf
        ? (pos_is_s32 ? long(*reinterpret_cast<const device int *>(pos_buf))
                      : *reinterpret_cast<const device long *>(pos_buf))
        : long(p.pos_static);

    float log2_theta = as_type<float>(p.log2_theta_bits);
    float rope_scale = as_type<float>(p.rope_scale_bits);
    threadgroup float *sg_rot = sm_rot + sid * 512u;

    if (row_u64 < q_rows) {
        ulong hq = row_u64 % ulong(p.H_q);
        ulong bt = row_u64 / ulong(p.H_q);
        ulong b = bt / ulong(p.T);
        ulong t = bt % ulong(p.T);
        ulong q_ts = (p.q_tok_stride == 0u)
            ? (ulong(p.H_q) * ulong(p.q_head_stride))
            : ulong(p.q_tok_stride);
        ulong in_base = bt * q_ts + ulong(p.q_off) + hq * ulong(p.q_head_stride);
        ulong out_base = q_bshd
            ? (row_u64 * ulong(D))
            : (((b * ulong(p.H_q) + hq) * ulong(p.T) + t) * ulong(D));

        ulong rope_delta = pos_tree_depths ? dfm_read_tree_depth(pos_buf, t, pos_is_s32) : t;
        float rope_pos = dfm_rope_pos_f32(base_pos, rope_delta, rope_scale);
        dfm_qkv_ex_norm_rope_row<T>(
            q_in, in_base, q_out, out_base, q_gam, sg_rot, D, p.rotary_dim,
            q_norm, q_has_gam, q_cbg, round_shift, traditional,
            as_type<float>(p.q_eps_bits), as_type<float>(p.q_gamma_shift_bits),
            rope_pos, log2_theta, lid
        );
        if (has_gate) {
            ulong gate_in_base = in_base + ulong(D);
            for (uint c = lid; c < D; c += 32u) {
                gate_out[out_base + c] = q_in[gate_in_base + c];
            }
        }
    } else if (row_u64 < q_rows + kv_rows) {
        ulong krow = row_u64 - q_rows;
        ulong hkv = krow % ulong(p.H_kv);
        ulong bt = krow / ulong(p.H_kv);
        ulong b = bt / ulong(p.T);
        ulong t = bt % ulong(p.T);
        uint cache_t = 0u;
        if (dfm_pos_in_cap(base_pos, t, p.capacity, cache_t)) {
            ulong k_ts = (p.k_tok_stride == 0u)
                ? (ulong(p.H_kv) * ulong(D))
                : ulong(p.k_tok_stride);
            ulong in_base = bt * k_ts + ulong(p.k_off) + hkv * ulong(D);
            ulong out_base = kv_bshd
                ? (((b * ulong(p.capacity) + ulong(cache_t)) * ulong(p.H_kv) + hkv) * ulong(D))
                : (((b * ulong(p.H_kv) + hkv) * ulong(p.capacity) + ulong(cache_t)) * ulong(D));
            float rope_pos = pos_tree_depths
                ? dfm_rope_pos_f32(base_pos, dfm_read_tree_depth(pos_buf, t, pos_is_s32), rope_scale)
                : (float(cache_t) * rope_scale);
            dfm_qkv_ex_norm_rope_row<T>(
                k_in, in_base, k_cache, out_base, k_gam, sg_rot, D, p.rotary_dim,
                k_norm, k_has_gam, k_cbg, round_shift, traditional,
                as_type<float>(p.k_eps_bits), as_type<float>(p.k_gamma_shift_bits),
                rope_pos, log2_theta, lid
            );
        }
    } else {
        ulong vrow = row_u64 - q_rows - kv_rows;
        ulong hkv = vrow % ulong(p.H_kv);
        ulong bt = vrow / ulong(p.H_kv);
        ulong b = bt / ulong(p.T);
        ulong t = bt % ulong(p.T);
        uint cache_t = 0u;
        if (dfm_pos_in_cap(base_pos, t, p.capacity, cache_t)) {
            ulong v_ts = (p.v_tok_stride == 0u)
                ? (ulong(p.H_kv) * ulong(D))
                : ulong(p.v_tok_stride);
            ulong in_base = bt * v_ts + ulong(p.v_off) + hkv * ulong(D);
            ulong out_base = kv_bshd
                ? (((b * ulong(p.capacity) + ulong(cache_t)) * ulong(p.H_kv) + hkv) * ulong(D))
                : (((b * ulong(p.H_kv) + hkv) * ulong(p.capacity) + ulong(cache_t)) * ulong(D));
            for (uint c = lid; c < D; c += 32u) {
                v_cache[out_base + c] = v_in[in_base + c];
            }
        }
    }
}

#define DEFINE_QKV_POST_EX(SFX, T)                                                        \
kernel void dfm_m4_qkv_post_ex_##SFX(                                                     \
    const device T *q_in [[buffer(0)]],                                                   \
    const device T *k_in [[buffer(1)]],                                                   \
    const device T *v_in [[buffer(2)]],                                                   \
    const device T *q_gam [[buffer(3)]],                                                  \
    const device T *k_gam [[buffer(4)]],                                                  \
    const device uchar *pos_buf [[buffer(5)]],                                            \
    device T *q_out [[buffer(6)]],                                                        \
    device T *gate_out [[buffer(7)]],                                                     \
    device T *k_cache [[buffer(8)]],                                                      \
    device T *v_cache [[buffer(9)]],                                                      \
    constant QkvPostExParams &p [[buffer(10)]],                                           \
    uint tgid_x [[threadgroup_position_in_grid]],                                         \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup float sm_rot[4 * 512];                                                    \
    dfm_qkv_post_ex_impl<T>(                                                              \
        q_in, k_in, v_in, q_gam, k_gam, pos_buf,                                          \
        q_out, gate_out, k_cache, v_cache, p, sm_rot, tgid_x, sid, lid                    \
    );                                                                                    \
}

DEFINE_QKV_POST_EX(bf16, bfloat)
DEFINE_QKV_POST_EX(f16,  half)
DEFINE_QKV_POST_EX(f32,  float)
