#include "dfm_m4_common.h"

/* =========================================================================
 * Group G: SplitSwiGLU, QuantDequant, Gather, Copy, Slice, Iota, Elem, Cast, ArgReduce
 * ========================================================================= */

template <typename T>
static void dfm_split_swiglu_impl(
    const device T *src,
    device T *out,
    constant SplitSwigluParams &p,
    uint2 gid,
    uint2 grid_size
) {
    bool silu_on_up = (p.flags & 1u) != 0u;
    if constexpr (!is_same_v<T, float>) {
        if ((p.flags & 2u) != 0u && ((ulong(src) & 7ul) == 0ul) && ((ulong(out) & 7ul) == 0ul)) {
            uint dst4 = p.dst_last >> 2;
            uint col4 = gid.x;
            if (col4 >= dst4) return;
            using Vec4 = vec<T, 4>;
            uint src4 = p.src_last >> 2;
            uint go4 = p.gate_off >> 2;
            uint uo4 = p.up_off >> 2;
            const device Vec4 *s4 = reinterpret_cast<const device Vec4 *>(src);
            device Vec4 *o4 = reinterpret_cast<device Vec4 *>(out);
            for (ulong r = ulong(gid.y); r < ulong(p.rows); r += ulong(grid_size.y)) {
                ulong sbase = r * src4;
                float4 g = float4(s4[sbase + go4 + col4]);
                float4 u = float4(s4[sbase + uo4 + col4]);
                float4 a = silu_on_up ? u : g;
                float4 b = silu_on_up ? g : u;
                float4 sg = float4(Vec4(1.0f / (1.0f + exp(-a))));
                float4 si = float4(Vec4(a * sg));
                o4[r * dst4 + col4] = Vec4(si * b);
            }
            return;
        }
    }
    uint col = gid.x;
    if (col >= p.dst_last) return;
    for (ulong r = ulong(gid.y); r < ulong(p.rows); r += ulong(grid_size.y)) {
        ulong sbase = r * p.src_last;
        float g = float(src[sbase + p.gate_off + col]);
        float u = float(src[sbase + p.up_off + col]);
        float a = silu_on_up ? u : g;
        float b = silu_on_up ? g : u;
        float sg = float(T(1.0f / (1.0f + exp(-a))));
        float si = float(T(a * sg));
        out[r * p.dst_last + col] = T(si * b);
    }
}

#define DEFINE_SPLIT_SWIGLU(SFX, T)                                                       \
kernel void dfm_m4_split_swiglu_##SFX(                                                    \
    const device T *src [[buffer(0)]],                                                    \
    device T *out [[buffer(1)]],                                                          \
    constant SplitSwigluParams &p [[buffer(2)]],                                          \
    uint2 gid [[thread_position_in_grid]],                                                \
    uint2 grid_size [[threads_per_grid]]                                                  \
) {                                                                                       \
    dfm_split_swiglu_impl<T>(src, out, p, gid, grid_size);                                \
}

DEFINE_SPLIT_SWIGLU(bf16, bfloat)
DEFINE_SPLIT_SWIGLU(f16,  half)
DEFINE_SPLIT_SWIGLU(f32,  float)

template <typename T>
static void dfm_quant_dequant_impl(
    const device uint *packed,
    const device T *scales,
    const device T *biases,
    device T *dst,
    constant QuantDequantParams &p,
    uint gid
) {
    uint k_chunks = p.k_in >> 4;
    if (gid >= p.rows * k_chunks) return;
    uint row = gid / k_chunks;
    uint c_idx = gid - row * k_chunks;
    uint num_groups = p.k_in / p.group_size;
    uint g_idx = (c_idx << 4) / p.group_size;
    ulong g_off = ulong(row) * num_groups + g_idx;
    bool has_bias = (p.has_bias != 0u);
    float sc = float(scales[g_off]);
    float bi = has_bias ? float(biases[g_off]) : 0.0f;
    ulong dst_off = ulong(row) * p.k_in + ulong(c_idx << 4);

    if (p.bits == 4u) {
        uint k_words = p.k_in >> 3;
        ulong w_off = ulong(row) * k_words + ulong(c_idx << 1);
        float sub_bias = has_bias ? 128.0f : 136.0f;
        uint w0 = packed[w_off];
        uint w1 = packed[w_off + 1ul];
        float4 o0 = has_bias ? fma(dfm_unpack_w4_lo4(w0, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(w0, sub_bias) * sc);
        float4 o1 = has_bias ? fma(dfm_unpack_w4_hi4(w0, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(w0, sub_bias) * sc);
        float4 o2 = has_bias ? fma(dfm_unpack_w4_lo4(w1, sub_bias), sc, bi) : (dfm_unpack_w4_lo4(w1, sub_bias) * sc);
        float4 o3 = has_bias ? fma(dfm_unpack_w4_hi4(w1, sub_bias), sc, bi) : (dfm_unpack_w4_hi4(w1, sub_bias) * sc);
        dst[dst_off + 0]  = T(o0.x); dst[dst_off + 1]  = T(o0.y); dst[dst_off + 2]  = T(o0.z); dst[dst_off + 3]  = T(o0.w);
        dst[dst_off + 4]  = T(o1.x); dst[dst_off + 5]  = T(o1.y); dst[dst_off + 6]  = T(o1.z); dst[dst_off + 7]  = T(o1.w);
        dst[dst_off + 8]  = T(o2.x); dst[dst_off + 9]  = T(o2.y); dst[dst_off + 10] = T(o2.z); dst[dst_off + 11] = T(o2.w);
        dst[dst_off + 12] = T(o3.x); dst[dst_off + 13] = T(o3.y); dst[dst_off + 14] = T(o3.z); dst[dst_off + 15] = T(o3.w);
    } else {
        uint k_words = p.k_in >> 2;
        ulong w_off = ulong(row) * k_words + ulong(c_idx << 2);
        float sub_bias = has_bias ? 0.0f : 128.0f;
        for (uint wi = 0u; wi < 4u; wi++) {
            float4 q = dfm_unpack_w8_4(packed[w_off + wi], sub_bias);
            float4 o = has_bias ? fma(q, sc, bi) : (q * sc);
            dst[dst_off + wi * 4u + 0u] = T(o.x);
            dst[dst_off + wi * 4u + 1u] = T(o.y);
            dst[dst_off + wi * 4u + 2u] = T(o.z);
            dst[dst_off + wi * 4u + 3u] = T(o.w);
        }
    }
}

#define DEFINE_QUANT_DEQUANT(SFX, T)                                                      \
kernel void dfm_m4_quant_dequant_##SFX(                                                   \
    const device uint *packed [[buffer(0)]],                                              \
    const device T *scales [[buffer(1)]],                                                 \
    const device T *biases [[buffer(2)]],                                                 \
    device T *dst [[buffer(3)]],                                                          \
    constant QuantDequantParams &p [[buffer(4)]],                                         \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_quant_dequant_impl<T>(packed, scales, biases, dst, p, gid);                       \
}

DEFINE_QUANT_DEQUANT(bf16, bfloat)
DEFINE_QUANT_DEQUANT(f16,  half)
DEFINE_QUANT_DEQUANT(f32,  float)

template <typename T, bool INPLACE>
static void dfm_elem_binary_impl(
    const device T *a,
    const device T *b,
    device T *out,
    constant ElemBinaryParams &p,
    uint gid
) {
    if (gid >= p.total_elems) return;
    uint a_idx = (p.a_is_scalar != 0u) ? 0u : gid;
    float va = INPLACE ? float(out[a_idx]) : float(a[a_idx]);
    float vb = ((p.flags & 1u) != 0u)
        ? float(T(as_type<float>(p.scalar_b_bits)))
        : float(b[(p.b_is_scalar != 0u) ? 0u : gid]);
    float r = 0.0f;
    switch (p.op) {
        case 0u: r = va + vb; break;
        case 1u: r = va - vb; break;
        case 2u: r = va * vb; break;
        case 3u: r = va / vb; break;
        case 4u: r = (isnan(va) || isnan(vb)) ? NAN : max(va, vb); break;
        case 5u: r = (isnan(va) || isnan(vb)) ? NAN : min(va, vb); break;
        case 6u: {
            float sg = float(T(1.0f / (1.0f + exp(-va))));
            float si = float(T(va * sg));
            r = si * vb;
            break;
        }
        default: r = va; break;
    }
    out[gid] = T(r);
}

#define DEFINE_ELEM_BINARY(SFX, T)                                                        \
kernel void dfm_m4_elem_binary_##SFX(                                                     \
    const device T *a [[buffer(0)]],                                                      \
    const device T *b [[buffer(1)]],                                                      \
    device T *out [[buffer(2)]],                                                          \
    constant ElemBinaryParams &p [[buffer(3)]],                                           \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_elem_binary_impl<T, false>(a, b, out, p, gid);                                    \
}                                                                                         \
kernel void dfm_m4_elem_binary_##SFX##_inplace(                                           \
    const device T *a [[buffer(0)]],                                                      \
    const device T *b [[buffer(1)]],                                                      \
    device T *out [[buffer(2)]],                                                          \
    constant ElemBinaryParams &p [[buffer(3)]],                                           \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_elem_binary_impl<T, true>(a, b, out, p, gid);                                     \
}

DEFINE_ELEM_BINARY(bf16, bfloat)
DEFINE_ELEM_BINARY(f16,  half)
DEFINE_ELEM_BINARY(f32,  float)

template <typename T, bool INPLACE>
static void dfm_elem_unary_impl(
    const device T *in,
    device T *out,
    constant ElemUnaryParams &p,
    uint gid
) {
    if (gid >= p.total_elems) return;
    float v = INPLACE ? float(out[gid]) : float(in[gid]);
    float r = v;
    switch (p.op) {
        case 0u: r = v; break;
        case 1u: r = -v; break;
        case 2u: {
            float sg = float(T(1.0f / (1.0f + exp(-v))));
            r = v * sg;
            break;
        }
        case 3u: r = 1.0f / (1.0f + exp(-v)); break;
        case 4u: r = exp(v); break;
        case 5u: r = rsqrt(v); break;
        case 6u: r = (isnan(v)) ? NAN : max(v, 0.0f); break;
        case 7u: {
            float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
            r = 0.5f * v * (1.0f + tanh(c));
            break;
        }
        case 8u: r = fabs(v); break;
        case 9u: r = sqrt(v); break;
        default: r = v; break;
    }
    out[gid] = T(r);
}

#define DEFINE_ELEM_UNARY(SFX, T)                                                         \
kernel void dfm_m4_elem_unary_##SFX(                                                      \
    const device T *in [[buffer(0)]],                                                     \
    device T *out [[buffer(1)]],                                                          \
    constant ElemUnaryParams &p [[buffer(2)]],                                            \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_elem_unary_impl<T, false>(in, out, p, gid);                                       \
}                                                                                         \
kernel void dfm_m4_elem_unary_##SFX##_inplace(                                            \
    const device T *in [[buffer(0)]],                                                     \
    device T *out [[buffer(1)]],                                                          \
    constant ElemUnaryParams &p [[buffer(2)]],                                            \
    uint gid [[thread_position_in_grid]]                                                  \
) {                                                                                       \
    dfm_elem_unary_impl<T, true>(in, out, p, gid);                                        \
}

DEFINE_ELEM_UNARY(bf16, bfloat)
DEFINE_ELEM_UNARY(f16,  half)
DEFINE_ELEM_UNARY(f32,  float)

static inline bfloat dfm_i64_to_bf16(long v) {
    if (v == 0L) return bfloat(0.0f);
    bool neg = (v < 0L);
    ulong mag = neg ? (0ul - ulong(v)) : ulong(v);
    uint msb = 63u - uint(clz(mag));
    uint exp_b = 127u + msb;
    uint frac;
    if (msb <= 7u) {
        frac = uint((mag << (7u - msb)) & 0x7Ful);
    } else {
        uint shift = msb - 7u;
        ulong mant = mag >> shift;
        ulong rem = mag & ((1ul << shift) - 1ul);
        ulong half_ulp = 1ul << (shift - 1u);
        if (rem > half_ulp || (rem == half_ulp && ((mant & 1ul) != 0ul))) {
            mant += 1ul;
            if (mant >= 256ul) {
                mant >>= 1;
                exp_b += 1u;
            }
        }
        frac = uint(mant & 0x7Ful);
    }
    ushort bits = ushort((neg ? 0x8000u : 0u) | (exp_b << 7) | frac);
    return as_type<bfloat>(bits);
}

kernel void dfm_m4_cast(
    const device uchar *in [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant CastParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) return;
    float fv = 0.0f;
    long iv = 0;
    bool is_int_src = (p.src_code >= 3u);
    switch (p.src_code) {
        case 0u: fv = float(reinterpret_cast<const device bfloat *>(in)[gid]); break;
        case 1u: fv = float(reinterpret_cast<const device half *>(in)[gid]); break;
        case 2u: fv = reinterpret_cast<const device float *>(in)[gid]; break;
        case 3u: iv = long(reinterpret_cast<const device int *>(in)[gid]); fv = float(iv); break;
        case 4u: iv = reinterpret_cast<const device long *>(in)[gid]; fv = float(iv); break;
        case 5u: iv = long(in[gid]); fv = float(iv); break;
        case 6u: iv = long(reinterpret_cast<const device uint *>(in)[gid]); fv = float(iv); break;
        default: break;
    }
    switch (p.dst_code) {
        case 0u:
            reinterpret_cast<device bfloat *>(out)[gid] = is_int_src ? dfm_i64_to_bf16(iv) : bfloat(fv);
            break;
        case 1u: reinterpret_cast<device half *>(out)[gid] = half(fv); break;
        case 2u: reinterpret_cast<device float *>(out)[gid] = fv; break;
        case 3u: {
            int out_i;
            if (is_int_src) {
                out_i = int(iv);
            } else if (isnan(fv)) {
                out_i = 0;
            } else if (fv <= -2147483648.0f) {
                out_i = (-2147483647 - 1);
            } else if (fv >= 2147483648.0f) {
                out_i = 2147483647;
            } else {
                out_i = int(fv);
            }
            reinterpret_cast<device int *>(out)[gid] = out_i;
            break;
        }
        case 4u: {
            long out_l;
            if (is_int_src) {
                out_l = iv;
            } else if (isnan(fv)) {
                out_l = 0L;
            } else if (fv <= -9223372036854775808.0f) {
                out_l = (-9223372036854775807L - 1L);
            } else if (fv >= 9223372036854775808.0f) {
                out_l = 9223372036854775807L;
            } else {
                out_l = long(fv);
            }
            reinterpret_cast<device long *>(out)[gid] = out_l;
            break;
        }
        case 5u: {
            uchar out_u8;
            if (is_int_src) {
                out_u8 = uchar(iv);
            } else if (isnan(fv) || fv <= 0.0f) {
                out_u8 = uchar(0);
            } else if (fv >= 256.0f) {
                out_u8 = uchar(255);
            } else {
                out_u8 = uchar(fv);
            }
            out[gid] = out_u8;
            break;
        }
        case 6u: {
            uint out_u32;
            if (is_int_src) {
                out_u32 = uint(iv);
            } else if (isnan(fv) || fv <= 0.0f) {
                out_u32 = 0u;
            } else if (fv >= 4294967296.0f) {
                out_u32 = 0xFFFFFFFFu;
            } else {
                out_u32 = uint(fv);
            }
            reinterpret_cast<device uint *>(out)[gid] = out_u32;
            break;
        }
        default: break;
    }
}
