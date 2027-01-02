#include "dfm_m4_common.h"

/* =========================================================================
 * Group B: Dense NAX matmul2d (NT & NN, 2D and batched 3D)
 * ========================================================================= */

__attribute__((always_inline)) static inline uint2 dfm_gemm_tile_coord(
    uint2 tgid,
    uint tiles_m,
    uint tiles_n,
    uint bm
) {
    if (tiles_n > 1u && tiles_n <= 4u && tiles_m >= 8u) {
        /* Narrow-N: schedule all N-tiles of each M-row concurrently so large A stays hot in SLC. */
        uint lin = tgid.x * tiles_m + tgid.y;
        uint tm = lin / tiles_n;
        uint tn = lin - tm * tiles_n;
        return uint2(tn, tm);
    }
    return (tiles_m >= (2048u / bm))
        ? dfm_swizzle_tile_2d(tgid, tiles_m, tiles_n, bm)
        : tgid;
}

template <typename T, int BM, int BN, bool TRANS_B, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_gemm_nax_impl(
    const device T *A,
    const device T *B,
    const device T *res,
    device T *out,
    constant GemmParams &p,
    uint3 tgid,
    uint tid
) {
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint batch = tgid.z;
    if (batch >= p.batch_count || M == 0u || N == 0u) return;
    uint tiles_m = (M + uint(BM) - 1u) / uint(BM);
    uint tiles_n = (N + uint(BN) - 1u) / uint(BN);
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;
    uint2 swiz = dfm_gemm_tile_coord(tgid.xy, tiles_m, tiles_n, uint(BM));
    uint m0 = swiz.y * uint(BM);
    uint n0 = swiz.x * uint(BN);
    if (m0 >= M || n0 >= N) return;

    const device T *Ab = A + ulong(batch) * p.a_batch_stride;
    const device T *Bb = B + ulong(batch) * p.b_batch_stride;
    device T *Ob = out + ulong(batch) * p.out_batch_stride;
    const device T *Rb = res + ulong(batch) * p.out_batch_stride;
    uint epilogue = INPLACE ? 2u : p.epilogue;

    if (K == 0u) {
        uint total = uint(BM) * uint(BN);
        for (uint idx = tid; idx < total; idx += 128u) {
            uint r = m0 + (idx / uint(BN));
            uint c = n0 + (idx % uint(BN));
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(Ob[o_idx]);
                else if (epilogue == 1u) v += float(Rb[o_idx]);
                Ob[o_idx] = T(v);
            }
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, int(dynamic_extent),
        false, TRANS_B, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto A_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(Ab), dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto A_tile = A_dev.slice(0, int32_t(m0));

    auto B_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(Bb),
        TRANS_B ? dextents<int32_t, 2>{int32_t(K), int32_t(N)}
                : dextents<int32_t, 2>{int32_t(N), int32_t(K)}
    );
    auto B_tile = TRANS_B ? B_dev.slice(0, int32_t(n0)) : B_dev.slice(int32_t(n0), 0);

    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), float>();
    op.run(A_tile, B_tile, c_coop);

    auto C_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        Ob, dextents<int32_t, 2>{int32_t(N), int32_t(M)}
    );
    auto mC = C_dev.slice(int32_t(n0), int32_t(m0));

    if constexpr (is_same_v<T, float>) {
        if constexpr (INPLACE) {
            auto r_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), float>();
            r_coop.load(mC);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) c_coop[i] += r_coop[i];
            }
        } else if (epilogue == 1u) {
            auto R_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device float *>(Rb), dextents<int32_t, 2>{int32_t(N), int32_t(M)}
            );
            auto r_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), float>();
            r_coop.load(R_dev.slice(int32_t(n0), int32_t(m0)));
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) c_coop[i] += r_coop[i];
            }
        }
        c_coop.store(mC);
    } else {
        auto outT = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), T>();
        if (c_coop.get_capacity() == outT.get_capacity()) {
            if constexpr (INPLACE) {
                outT.load(mC);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = T(c_coop[i] + float(outT[i]));
                }
            } else if (epilogue == 1u) {
                auto R_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device T *>(Rb), dextents<int32_t, 2>{int32_t(N), int32_t(M)}
                );
                outT.load(R_dev.slice(int32_t(n0), int32_t(m0)));
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = T(c_coop[i] + float(outT[i]));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = T(c_coop[i]);
                }
            }
            outT.store(mC);
        } else {
            for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) {
                    auto idx = c_coop.get_multidimensional_index(i);
                    uint r = m0 + uint(idx[1]);
                    uint c = n0 + uint(idx[0]);
                    if (r < M && c < N) {
                        ulong o_idx = ulong(r) * N + c;
                        float v = c_coop[i];
                        if constexpr (INPLACE) v += float(Ob[o_idx]);
                        else if (epilogue == 1u) v += float(Rb[o_idx]);
                        Ob[o_idx] = T(v);
                    }
                }
            }
        }
    }
}

#define DEFINE_GEMM_PAIR(NAME, T, BM, BN, TB)                                             \
kernel void dfm_m4_gemm_##NAME(                                                           \
    const device T *A [[buffer(0)]],                                                      \
    const device T *B [[buffer(1)]],                                                      \
    const device T *res [[buffer(2)]],                                                    \
    device T *out [[buffer(3)]],                                                          \
    constant GemmParams &p [[buffer(4)]],                                                 \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_gemm_nax_impl<T, BM, BN, TB, false>(A, B, res, out, p, tgid, tid);                \
}                                                                                         \
kernel void dfm_m4_gemm_##NAME##_inplace(                                                 \
    const device T *A [[buffer(0)]],                                                      \
    const device T *B [[buffer(1)]],                                                      \
    const device T *res [[buffer(2)]],                                                    \
    device T *out [[buffer(3)]],                                                          \
    constant GemmParams &p [[buffer(4)]],                                                 \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    dfm_gemm_nax_impl<T, BM, BN, TB, true>(A, B, res, out, p, tgid, tid);                 \
}

DEFINE_GEMM_PAIR(nt_bf16,        bfloat, 64,  64, true)
DEFINE_GEMM_PAIR(nn_bf16,        bfloat, 64,  64, false)
DEFINE_GEMM_PAIR(nt_f16,         half,   64,  64, true)
DEFINE_GEMM_PAIR(nn_f16,         half,   64,  64, false)
DEFINE_GEMM_PAIR(nt_f32,         float,  32,  32, true)
DEFINE_GEMM_PAIR(nn_f32,         float,  32,  32, false)
DEFINE_GEMM_PAIR(nt_bf16_64x128, bfloat, 64, 128, true)
DEFINE_GEMM_PAIR(nn_bf16_64x128, bfloat, 64, 128, false)
DEFINE_GEMM_PAIR(nt_f16_64x128,  half,   64, 128, true)
DEFINE_GEMM_PAIR(nn_f16_64x128,  half,   64, 128, false)

/* =========================================================================
 * Group B2: Dense Mixed-Precision BF16/F16-Weight GEMV & GEMM (-> F32 / BF16)
 * ========================================================================= */

template <typename T_W>
static inline void dfm_bf16_gemv_f32_emit(
    const device uchar *res,
    device uchar *out,
    ulong o_idx,
    float v,
    bool has_res,
    bool out_is_half
) {
    if (out_is_half) {
        if (has_res) v += float(reinterpret_cast<const device T_W *>(res)[o_idx]);
        reinterpret_cast<device T_W *>(out)[o_idx] = T_W(v);
    } else {
        if (has_res) v += reinterpret_cast<const device float *>(res)[o_idx];
        reinterpret_cast<device float *>(out)[o_idx] = v;
    }
}

template <typename T_W>
static inline void dfm_bf16_gemv_f32_body(
    const device uchar *A,
    const device T_W *B,
    const device uchar *res,
    device uchar *out,
    constant GemmMixedParams &p,
    threadgroup float *sm_acc,
    uint3 tgid,
    uint sid,
    uint lid,
    uint tg_size
) {
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint batch = tgid.z;
    if (batch >= p.batch_count || M == 0u || N == 0u) return;

    bool x_is_f32 = (p.flags & 1u) != 0u;
    bool has_res = (p.flags & 4u) != 0u;
    bool out_is_half = (p.flags & 8u) != 0u;

    ulong a_b_off = ulong(batch) * ulong(p.a_batch_stride);
    ulong b_b_off = ulong(batch) * ulong(p.b_batch_stride);
    ulong o_b_off = ulong(batch) * ulong(p.out_batch_stride);

    const device float *a_f32 = reinterpret_cast<const device float *>(A) + a_b_off;
    const device T_W *a_half = reinterpret_cast<const device T_W *>(A) + a_b_off;
    using WVec4 = vec<T_W, 4>;

    /* Cooperative 4-simdgroup/row zero-alloca fast path (tg=128, M=1, grid.x=N). */
    if (tg_size == 128u) {
        uint r = tgid.x;
        if (r >= N) return;
        const device T_W *w_row = B + b_b_off + ulong(r) * ulong(K);
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        if (K > 0u) {
            bool w_vec8 = ((K & 7u) == 0u) && ((ulong(w_row) & 15ul) == 0ul);
            bool x_vec = x_is_f32
                ? (((K & 7u) == 0u) && ((ulong(a_f32) & 15ul) == 0ul))
                : (((K & 7u) == 0u) && ((ulong(a_half) & 15ul) == 0ul));
            if (w_vec8 && x_vec) {
                uint k_octs = K >> 3;
                const device uint4 *w16 = reinterpret_cast<const device uint4 *>(w_row);
                uint q = sid * 32u + lid;
                if (x_is_f32) {
                    const device float4 *x4 = reinterpret_cast<const device float4 *>(a_f32);
                    for (; q + 128u < k_octs; q += 256u) {
                        uint4 wd0 = w16[q], wd1 = w16[q + 128u];
                        uint xb0 = q << 1, xb1 = (q + 128u) << 1;
                        a0 = fma(x4[xb0], float4(as_type<WVec4>(wd0.xy)), a0);
                        a0 = fma(x4[xb0 + 1u], float4(as_type<WVec4>(wd0.zw)), a0);
                        a1 = fma(x4[xb1], float4(as_type<WVec4>(wd1.xy)), a1);
                        a1 = fma(x4[xb1 + 1u], float4(as_type<WVec4>(wd1.zw)), a1);
                    }
                    for (; q < k_octs; q += 128u) {
                        uint4 wd = w16[q];
                        uint xb = q << 1;
                        a0 = fma(x4[xb], float4(as_type<WVec4>(wd.xy)), a0);
                        a0 = fma(x4[xb + 1u], float4(as_type<WVec4>(wd.zw)), a0);
                    }
                } else {
                    const device uint4 *x16 = reinterpret_cast<const device uint4 *>(a_half);
                    for (; q + 128u < k_octs; q += 256u) {
                        uint4 wd0 = w16[q], wd1 = w16[q + 128u];
                        uint4 xd0 = x16[q], xd1 = x16[q + 128u];
                        a0 = fma(float4(as_type<WVec4>(xd0.xy)), float4(as_type<WVec4>(wd0.xy)), a0);
                        a0 = fma(float4(as_type<WVec4>(xd0.zw)), float4(as_type<WVec4>(wd0.zw)), a0);
                        a1 = fma(float4(as_type<WVec4>(xd1.xy)), float4(as_type<WVec4>(wd1.xy)), a1);
                        a1 = fma(float4(as_type<WVec4>(xd1.zw)), float4(as_type<WVec4>(wd1.zw)), a1);
                    }
                    for (; q < k_octs; q += 128u) {
                        uint4 wd = w16[q], xd = x16[q];
                        a0 = fma(float4(as_type<WVec4>(xd.xy)), float4(as_type<WVec4>(wd.xy)), a0);
                        a0 = fma(float4(as_type<WVec4>(xd.zw)), float4(as_type<WVec4>(wd.zw)), a0);
                    }
                }
            } else {
                float s = 0.0f;
                for (ulong k = ulong(sid * 32u + lid); k < ulong(K); k += 128ul) {
                    float xv = x_is_f32 ? a_f32[k] : float(a_half[k]);
                    s = fma(xv, float(w_row[k]), s);
                }
                a0.x = s;
            }
        }
        float4 a = a0 + a1;
        float v = simd_sum((a.x + a.y) + (a.z + a.w));
        if (lid == 0u) sm_acc[sid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid == 0u && lid == 0u) {
            float tot = (sm_acc[0] + sm_acc[1]) + (sm_acc[2] + sm_acc[3]);
            dfm_bf16_gemv_f32_emit<T_W>(res, out, o_b_off + ulong(r), tot, has_res, out_is_half);
        }
        return;
    }

    /* 2 simdgroups/TG (tg=64), 1 output row per simdgroup */
    uint r = tgid.x * 2u + sid;
    if (r >= N) return;
    const device T_W *w_row = B + b_b_off + ulong(r) * ulong(K);

    bool w_vec8 = ((K & 7u) == 0u) && ((ulong(w_row) & 15ul) == 0ul);
    bool x_vec = x_is_f32
        ? (((K & 7u) == 0u) && ((ulong(a_f32) & 15ul) == 0ul))
        : (((K & 7u) == 0u) && ((ulong(a_half) & 15ul) == 0ul));

    /* Zero-alloca M==1 fast path with 2x K-unroll. */
    if (M == 1u) {
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        if (K > 0u) {
            if (w_vec8 && x_vec) {
                uint k_octs = K >> 3;
                const device uint4 *w16 = reinterpret_cast<const device uint4 *>(w_row);
                uint q = lid;
                if (x_is_f32) {
                    const device float4 *x4 = reinterpret_cast<const device float4 *>(a_f32);
                    for (; q + 32u < k_octs; q += 64u) {
                        uint4 wd0 = w16[q], wd1 = w16[q + 32u];
                        uint xb0 = q << 1, xb1 = (q + 32u) << 1;
                        a0 = fma(x4[xb0], float4(as_type<WVec4>(wd0.xy)), a0);
                        a0 = fma(x4[xb0 + 1u], float4(as_type<WVec4>(wd0.zw)), a0);
                        a1 = fma(x4[xb1], float4(as_type<WVec4>(wd1.xy)), a1);
                        a1 = fma(x4[xb1 + 1u], float4(as_type<WVec4>(wd1.zw)), a1);
                    }
                    for (; q < k_octs; q += 32u) {
                        uint4 wd = w16[q];
                        uint xb = q << 1;
                        a0 = fma(x4[xb], float4(as_type<WVec4>(wd.xy)), a0);
                        a0 = fma(x4[xb + 1u], float4(as_type<WVec4>(wd.zw)), a0);
                    }
                } else {
                    const device uint4 *x16 = reinterpret_cast<const device uint4 *>(a_half);
                    for (; q + 32u < k_octs; q += 64u) {
                        uint4 wd0 = w16[q], wd1 = w16[q + 32u];
                        uint4 xd0 = x16[q], xd1 = x16[q + 32u];
                        a0 = fma(float4(as_type<WVec4>(xd0.xy)), float4(as_type<WVec4>(wd0.xy)), a0);
                        a0 = fma(float4(as_type<WVec4>(xd0.zw)), float4(as_type<WVec4>(wd0.zw)), a0);
                        a1 = fma(float4(as_type<WVec4>(xd1.xy)), float4(as_type<WVec4>(wd1.xy)), a1);
                        a1 = fma(float4(as_type<WVec4>(xd1.zw)), float4(as_type<WVec4>(wd1.zw)), a1);
                    }
                    for (; q < k_octs; q += 32u) {
                        uint4 wd = w16[q], xd = x16[q];
                        a0 = fma(float4(as_type<WVec4>(xd.xy)), float4(as_type<WVec4>(wd.xy)), a0);
                        a0 = fma(float4(as_type<WVec4>(xd.zw)), float4(as_type<WVec4>(wd.zw)), a0);
                    }
                }
            } else {
                float s = 0.0f;
                for (ulong k = ulong(lid); k < ulong(K); k += 32ul) {
                    float xv = x_is_f32 ? a_f32[k] : float(a_half[k]);
                    s = fma(xv, float(w_row[k]), s);
                }
                a0.x = s;
            }
        }
        float4 a = a0 + a1;
        float v = simd_sum((a.x + a.y) + (a.z + a.w));
        if (lid == 0u) {
            dfm_bf16_gemv_f32_emit<T_W>(res, out, o_b_off + ulong(r), v, has_res, out_is_half);
        }
        return;
    }

    /* Multi-row 2 <= M <= 8 path using register-only float4 pairs (zero stack allocas). */
    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);
    if (K > 0u) {
        if (w_vec8 && x_vec) {
            uint k_octs = K >> 3;
            const device uint4 *w16 = reinterpret_cast<const device uint4 *>(w_row);
            for (uint q = lid; q < k_octs; q += 32u) {
                uint4 wd = w16[q];
                float4 w0 = float4(as_type<WVec4>(wd.xy));
                float4 w1 = float4(as_type<WVec4>(wd.zw));
                uint k_off = q << 3;
                #define DFM_BM_ROW(MI, ACC_FIELD) do {                                    \
                    if ((MI) < M) {                                                       \
                        float4 d_;                                                        \
                        if (x_is_f32) {                                                   \
                            const device float4 *x4 = reinterpret_cast<const device float4 *>(a_f32 + ulong(MI) * ulong(K) + ulong(k_off)); \
                            d_ = fma(x4[1], w1, x4[0] * w0);                              \
                        } else {                                                          \
                            uint4 xd = *reinterpret_cast<const device uint4 *>(a_half + ulong(MI) * ulong(K) + ulong(k_off)); \
                            d_ = fma(float4(as_type<WVec4>(xd.zw)), w1, float4(as_type<WVec4>(xd.xy)) * w0); \
                        }                                                                 \
                        (ACC_FIELD) += (d_.x + d_.y) + (d_.z + d_.w);                     \
                    }                                                                     \
                } while (0)
                DFM_BM_ROW(0u, acc_lo.x); DFM_BM_ROW(1u, acc_lo.y);
                DFM_BM_ROW(2u, acc_lo.z); DFM_BM_ROW(3u, acc_lo.w);
                if (M > 4u) {
                    DFM_BM_ROW(4u, acc_hi.x); DFM_BM_ROW(5u, acc_hi.y);
                    DFM_BM_ROW(6u, acc_hi.z); DFM_BM_ROW(7u, acc_hi.w);
                }
                #undef DFM_BM_ROW
            }
        } else {
            for (ulong k = ulong(lid); k < ulong(K); k += 32ul) {
                float wv = float(w_row[k]);
                #define DFM_BM_SC(MI, ACC_FIELD) do {                                     \
                    if ((MI) < M) {                                                       \
                        ulong a_idx = ulong(MI) * ulong(K) + k;                           \
                        float xv = x_is_f32 ? a_f32[a_idx] : float(a_half[a_idx]);        \
                        (ACC_FIELD) = fma(xv, wv, (ACC_FIELD));                           \
                    }                                                                     \
                } while (0)
                DFM_BM_SC(0u, acc_lo.x); DFM_BM_SC(1u, acc_lo.y);
                DFM_BM_SC(2u, acc_lo.z); DFM_BM_SC(3u, acc_lo.w);
                if (M > 4u) {
                    DFM_BM_SC(4u, acc_hi.x); DFM_BM_SC(5u, acc_hi.y);
                    DFM_BM_SC(6u, acc_hi.z); DFM_BM_SC(7u, acc_hi.w);
                }
                #undef DFM_BM_SC
            }
        }
    }

    #define DFM_BM_EMIT(MI, VAL) do {                                                     \
        if ((MI) < M) {                                                                   \
            float v_ = simd_sum((VAL));                                                   \
            if (lid == 0u) {                                                              \
                dfm_bf16_gemv_f32_emit<T_W>(res, out, o_b_off + ulong(MI) * ulong(N) + ulong(r), v_, has_res, out_is_half); \
            }                                                                             \
        }                                                                                 \
    } while (0)
    DFM_BM_EMIT(0u, acc_lo.x); DFM_BM_EMIT(1u, acc_lo.y);
    DFM_BM_EMIT(2u, acc_lo.z); DFM_BM_EMIT(3u, acc_lo.w);
    if (M > 4u) {
        DFM_BM_EMIT(4u, acc_hi.x); DFM_BM_EMIT(5u, acc_hi.y);
        DFM_BM_EMIT(6u, acc_hi.z); DFM_BM_EMIT(7u, acc_hi.w);
    }
    #undef DFM_BM_EMIT
}

kernel void dfm_m4_bf16_gemv_f32(
    const device uchar *A [[buffer(0)]],
    const device uchar *B [[buffer(1)]],
    const device uchar *res [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant GemmMixedParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_simdgroup]],
    uint3 tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sm_acc[4];
    if ((p.flags & 16u) != 0u) {
        dfm_bf16_gemv_f32_body<half>(A, reinterpret_cast<const device half *>(B), res, out, p, sm_acc, tgid, sid, lid, tg_size.x);
    } else {
        dfm_bf16_gemv_f32_body<bfloat>(A, reinterpret_cast<const device bfloat *>(B), res, out, p, sm_acc, tgid, sid, lid, tg_size.x);
    }
}

template <typename T_W, bool TRANS_B>
__attribute__((noinline)) static void dfm_bf16_gemm_f32_half_a(
    const device T_W *Ab,
    const device T_W *Bb,
    const device uchar *res_b,
    device uchar *out_b,
    uint M,
    uint N,
    uint K,
    uint m0,
    uint n0,
    bool has_res,
    bool out_is_half
) {
    constexpr auto desc = matmul2d_descriptor(
        32, 32, int(dynamic_extent),
        false, TRANS_B, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto A_dev = tensor<device T_W, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T_W *>(Ab), dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto A_tile = A_dev.slice(0, int32_t(m0));

    auto B_dev = tensor<device T_W, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T_W *>(Bb),
        TRANS_B ? dextents<int32_t, 2>{int32_t(K), int32_t(N)}
                : dextents<int32_t, 2>{int32_t(N), int32_t(K)}
    );
    auto B_tile = TRANS_B ? B_dev.slice(0, int32_t(n0)) : B_dev.slice(int32_t(n0), 0);

    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), float>();
    op.run(A_tile, B_tile, c_coop);

    if (!out_is_half) {
        auto C_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            reinterpret_cast<device float *>(out_b), dextents<int32_t, 2>{int32_t(N), int32_t(M)}
        );
        auto mC = C_dev.slice(int32_t(n0), int32_t(m0));
        if (has_res) {
            auto R_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device float *>(reinterpret_cast<const device float *>(res_b)),
                dextents<int32_t, 2>{int32_t(N), int32_t(M)}
            );
            auto r_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), float>();
            r_coop.load(R_dev.slice(int32_t(n0), int32_t(m0)));
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) c_coop[i] += r_coop[i];
            }
        }
        c_coop.store(mC);
    } else {
        auto C_dev = tensor<device T_W, dextents<int32_t, 2>, tensor_inline>(
            reinterpret_cast<device T_W *>(out_b), dextents<int32_t, 2>{int32_t(N), int32_t(M)}
        );
        auto mC = C_dev.slice(int32_t(n0), int32_t(m0));
        auto outT = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), T_W>();
        if (c_coop.get_capacity() == outT.get_capacity()) {
            if (has_res) {
                auto R_dev = tensor<device T_W, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device T_W *>(reinterpret_cast<const device T_W *>(res_b)),
                    dextents<int32_t, 2>{int32_t(N), int32_t(M)}
                );
                outT.load(R_dev.slice(int32_t(n0), int32_t(m0)));
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = T_W(c_coop[i] + float(outT[i]));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = T_W(c_coop[i]);
                }
            }
            outT.store(mC);
        } else {
            for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) {
                    auto idx = c_coop.get_multidimensional_index(i);
                    uint r = m0 + uint(idx[1]);
                    uint c = n0 + uint(idx[0]);
                    if (r < M && c < N) {
                        ulong o_idx = ulong(r) * ulong(N) + ulong(c);
                        float v = c_coop[i];
                        if (has_res) v += float(reinterpret_cast<const device T_W *>(res_b)[o_idx]);
                        reinterpret_cast<device T_W *>(out_b)[o_idx] = T_W(v);
                    }
                }
            }
        }
    }
}

template <typename T_W, bool TRANS_B>
__attribute__((always_inline)) static inline void dfm_stage_b_f32_tile(
    const device T_W *Bb,
    threadgroup float *smem_b,
    uint N,
    uint K,
    uint n0,
    uint k0,
    uint tid
) {
    constexpr uint B_STRIDE = 36u;
    using WVec4 = vec<T_W, 4>;

    if constexpr (TRANS_B) {
        uint lr = tid >> 2;
        uint lc = (tid & 3u) * 8u;
        uint gn = n0 + lr;
        threadgroup float *dst = smem_b + lr * B_STRIDE + lc;
        if (gn < N) {
            const device T_W *src = Bb + ulong(gn) * ulong(K) + ulong(k0 + lc);
            if (k0 + lc + 8u <= K && ((ulong(src) & 15ul) == 0ul)) {
                uint4 raw = *reinterpret_cast<const device uint4 *>(src);
                *reinterpret_cast<threadgroup float4 *>(dst) = float4(as_type<WVec4>(raw.xy));
                *reinterpret_cast<threadgroup float4 *>(dst + 4u) = float4(as_type<WVec4>(raw.zw));
            } else {
                for (uint j = 0u; j < 8u; j++) {
                    uint gk = k0 + lc + j;
                    dst[j] = (gk < K) ? float(Bb[ulong(gn) * ulong(K) + ulong(gk)]) : 0.0f;
                }
            }
        } else {
            *reinterpret_cast<threadgroup float4 *>(dst) = float4(0.0f);
            *reinterpret_cast<threadgroup float4 *>(dst + 4u) = float4(0.0f);
        }
    } else {
        /* Coalesce 32 contiguous N columns per simdgroup while transposing into smem_b[cn, rk]. */
        uint cn = tid & 31u;
        uint rk0 = tid >> 5;
        uint gn = n0 + cn;
        threadgroup float *dst_col = smem_b + cn * B_STRIDE;
        if (gn < N) {
            for (uint j = 0u; j < 8u; j++) {
                uint rk = rk0 + j * 4u;
                uint gk = k0 + rk;
                dst_col[rk] = (gk < K) ? float(Bb[ulong(gk) * ulong(N) + ulong(gn)]) : 0.0f;
            }
        } else {
            for (uint j = 0u; j < 8u; j++) {
                dst_col[rk0 + j * 4u] = 0.0f;
            }
        }
    }
}

template <typename T_W, bool TRANS_B>
__attribute__((noinline)) static void dfm_bf16_gemm_f32_float_a(
    const device float *Ab,
    const device T_W *Bb,
    const device uchar *res_b,
    device uchar *out_b,
    threadgroup float *smem_b,
    uint M,
    uint N,
    uint K,
    uint m0,
    uint n0,
    bool has_res,
    bool out_is_half,
    uint tid
) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;
    constexpr int B_STRIDE = BK + 4;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto A_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device float *>(Ab), dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto B_smem = tensor<threadgroup float, extents<int32_t, B_STRIDE, BN>, tensor_inline>(
        smem_b, extents<int32_t, B_STRIDE, BN>()
    );
    auto A_proto = A_dev.slice(0, int32_t(m0));
    auto B_slice = B_smem.template slice<BK, BN>(0, 0);
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_proto), decltype(B_slice), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
        dfm_stage_b_f32_tile<T_W, TRANS_B>(Bb, smem_b, N, K, n0, k0, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto A_tile = A_dev.slice(int32_t(k0), int32_t(m0));
        op.run(A_tile, B_slice, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!out_is_half) {
        auto C_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            reinterpret_cast<device float *>(out_b), dextents<int32_t, 2>{int32_t(N), int32_t(M)}
        );
        auto mC = C_dev.slice(int32_t(n0), int32_t(m0));
        if (has_res) {
            auto R_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device float *>(reinterpret_cast<const device float *>(res_b)),
                dextents<int32_t, 2>{int32_t(N), int32_t(M)}
            );
            auto r_coop = op.template get_destination_cooperative_tensor<decltype(A_proto), decltype(B_slice), float>();
            r_coop.load(R_dev.slice(int32_t(n0), int32_t(m0)));
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) c_coop[i] += r_coop[i];
            }
        }
        c_coop.store(mC);
    } else {
        auto C_dev = tensor<device T_W, dextents<int32_t, 2>, tensor_inline>(
            reinterpret_cast<device T_W *>(out_b), dextents<int32_t, 2>{int32_t(N), int32_t(M)}
        );
        auto mC = C_dev.slice(int32_t(n0), int32_t(m0));
        auto outT = op.template get_destination_cooperative_tensor<decltype(A_proto), decltype(B_slice), T_W>();
        if (c_coop.get_capacity() == outT.get_capacity()) {
            if (has_res) {
                auto R_dev = tensor<device T_W, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device T_W *>(reinterpret_cast<const device T_W *>(res_b)),
                    dextents<int32_t, 2>{int32_t(N), int32_t(M)}
                );
                outT.load(R_dev.slice(int32_t(n0), int32_t(m0)));
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = T_W(c_coop[i] + float(outT[i]));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = T_W(c_coop[i]);
                }
            }
            outT.store(mC);
        } else {
            for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) {
                    auto idx = c_coop.get_multidimensional_index(i);
                    uint r = m0 + uint(idx[1]);
                    uint c = n0 + uint(idx[0]);
                    if (r < M && c < N) {
                        ulong o_idx = ulong(r) * ulong(N) + ulong(c);
                        float v = c_coop[i];
                        if (has_res) v += float(reinterpret_cast<const device T_W *>(res_b)[o_idx]);
                        reinterpret_cast<device T_W *>(out_b)[o_idx] = T_W(v);
                    }
                }
            }
        }
    }
}

kernel void dfm_m4_bf16_gemm_f32(
    const device uchar *A [[buffer(0)]],
    const device uchar *B [[buffer(1)]],
    const device uchar *res [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant GemmMixedParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint batch = tgid.z;
    if (batch >= p.batch_count || M == 0u || N == 0u) return;

    uint tiles_m = (M + 31u) / 32u;
    uint tiles_n = (N + 31u) / 32u;
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;

    uint2 swiz = (tiles_n > 1u && tiles_n <= 4u && tiles_m >= 8u)
        ? dfm_gemm_tile_coord(tgid.xy, tiles_m, tiles_n, 32u)
        : dfm_swizzle_tile_2d(tgid.xy, tiles_m, tiles_n, 32u);
    uint m0 = swiz.y * 32u;
    uint n0 = swiz.x * 32u;
    if (m0 >= M || n0 >= N) return;

    bool x_is_f32 = (p.flags & 1u) != 0u;
    bool trans_b = (p.flags & 2u) != 0u;
    bool has_res = (p.flags & 4u) != 0u;
    bool out_is_half = (p.flags & 8u) != 0u;
    bool w_is_f16 = (p.flags & 16u) != 0u;

    ulong o_eb = out_is_half ? 2ul : 4ul;
    const device uchar *res_b = res + ulong(batch) * ulong(p.out_batch_stride) * o_eb;
    device uchar *out_b = out + ulong(batch) * ulong(p.out_batch_stride) * o_eb;

    if (K == 0u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = m0 + (idx >> 5);
            uint c = n0 + (idx & 31u);
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * ulong(N) + ulong(c);
                float v = 0.0f;
                if (out_is_half) {
                    if (w_is_f16) {
                        if (has_res) v += float(reinterpret_cast<const device half *>(res_b)[o_idx]);
                        reinterpret_cast<device half *>(out_b)[o_idx] = half(v);
                    } else {
                        if (has_res) v += float(reinterpret_cast<const device bfloat *>(res_b)[o_idx]);
                        reinterpret_cast<device bfloat *>(out_b)[o_idx] = bfloat(v);
                    }
                } else {
                    if (has_res) v += reinterpret_cast<const device float *>(res_b)[o_idx];
                    reinterpret_cast<device float *>(out_b)[o_idx] = v;
                }
            }
        }
        return;
    }

    threadgroup float smem_b[32 * 36];

    if (!x_is_f32) {
        if (w_is_f16) {
            const device half *Ab = reinterpret_cast<const device half *>(A) + ulong(batch) * ulong(p.a_batch_stride);
            const device half *Bb = reinterpret_cast<const device half *>(B) + ulong(batch) * ulong(p.b_batch_stride);
            if (trans_b) dfm_bf16_gemm_f32_half_a<half, true>(Ab, Bb, res_b, out_b, M, N, K, m0, n0, has_res, out_is_half);
            else         dfm_bf16_gemm_f32_half_a<half, false>(Ab, Bb, res_b, out_b, M, N, K, m0, n0, has_res, out_is_half);
        } else {
            const device bfloat *Ab = reinterpret_cast<const device bfloat *>(A) + ulong(batch) * ulong(p.a_batch_stride);
            const device bfloat *Bb = reinterpret_cast<const device bfloat *>(B) + ulong(batch) * ulong(p.b_batch_stride);
            if (trans_b) dfm_bf16_gemm_f32_half_a<bfloat, true>(Ab, Bb, res_b, out_b, M, N, K, m0, n0, has_res, out_is_half);
            else         dfm_bf16_gemm_f32_half_a<bfloat, false>(Ab, Bb, res_b, out_b, M, N, K, m0, n0, has_res, out_is_half);
        }
    } else {
        const device float *Ab = reinterpret_cast<const device float *>(A) + ulong(batch) * ulong(p.a_batch_stride);
        if (w_is_f16) {
            const device half *Bb = reinterpret_cast<const device half *>(B) + ulong(batch) * ulong(p.b_batch_stride);
            if (trans_b) dfm_bf16_gemm_f32_float_a<half, true>(Ab, Bb, res_b, out_b, smem_b, M, N, K, m0, n0, has_res, out_is_half, tid);
            else         dfm_bf16_gemm_f32_float_a<half, false>(Ab, Bb, res_b, out_b, smem_b, M, N, K, m0, n0, has_res, out_is_half, tid);
        } else {
            const device bfloat *Bb = reinterpret_cast<const device bfloat *>(B) + ulong(batch) * ulong(p.b_batch_stride);
            if (trans_b) dfm_bf16_gemm_f32_float_a<bfloat, true>(Ab, Bb, res_b, out_b, smem_b, M, N, K, m0, n0, has_res, out_is_half, tid);
            else         dfm_bf16_gemm_f32_float_a<bfloat, false>(Ab, Bb, res_b, out_b, smem_b, M, N, K, m0, n0, has_res, out_is_half, tid);
        }
    }
}

/* =========================================================================
 * Group B3: Split-K Narrow-N Dense & Mixed GEMM Partials + F32 Reduction
 * ========================================================================= */

template <typename T, bool TRANS_B>
__attribute__((always_inline)) static inline void dfm_gemm_nax_part_impl(
    const device T *A,
    const device T *B,
    device float *part_out,
    constant GemmParams &p,
    uint3 tgid
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint split_k = p.epilogue;
    uint sk_id = tgid.z;
    if (sk_id >= split_k || M == 0u || N == 0u || K == 0u) return;

    uint tiles_m = (M + BM - 1u) >> 6;
    uint tiles_n = (N + BN - 1u) >> 6;
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;

    uint2 coord = dfm_gemm_tile_coord(tgid.xy, tiles_m, tiles_n, BM);
    uint m0 = coord.y * BM;
    uint n0 = coord.x * BN;
    if (m0 >= M || n0 >= N) return;

    uint k_chunks = (K + BK - 1u) >> 6;
    uint c_begin = (sk_id * k_chunks) / split_k;
    uint c_end = ((sk_id + 1u) * k_chunks) / split_k;
    uint k_begin = c_begin << 6;
    uint k_end = min(c_end << 6, K);

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, TRANS_B, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto A_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(A), dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto B_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(B),
        TRANS_B ? dextents<int32_t, 2>{int32_t(K), int32_t(N)}
                : dextents<int32_t, 2>{int32_t(N), int32_t(K)}
    );

    auto A_proto = A_dev.slice(0, int32_t(m0));
    auto B_proto = TRANS_B ? B_dev.slice(0, int32_t(n0)) : B_dev.slice(int32_t(n0), 0);
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_proto), decltype(B_proto), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    for (uint k0 = k_begin; k0 < k_end; k0 += BK) {
        auto A_tile = A_dev.slice(int32_t(k0), int32_t(m0));
        auto B_tile = TRANS_B ? B_dev.slice(int32_t(k0), int32_t(n0))
                              : B_dev.slice(int32_t(n0), int32_t(k0));
        op.run(A_tile, B_tile, c_coop);
    }

    device float *P_slice = part_out + ulong(sk_id) * ulong(M) * ulong(N);
    auto P_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        P_slice, dextents<int32_t, 2>{int32_t(N), int32_t(M)}
    );
    c_coop.store(P_dev.slice(int32_t(n0), int32_t(m0)));
}

#define DEFINE_GEMM_PART(NAME, T, TB)                                                     \
kernel void dfm_m4_gemm_##NAME##_part(                                                    \
    const device T *A [[buffer(0)]],                                                      \
    const device T *B [[buffer(1)]],                                                      \
    device float *part_out [[buffer(2)]],                                                 \
    constant GemmParams &p [[buffer(3)]],                                                 \
    uint3 tgid [[threadgroup_position_in_grid]]                                           \
) {                                                                                       \
    dfm_gemm_nax_part_impl<T, TB>(A, B, part_out, p, tgid);                               \
}

DEFINE_GEMM_PART(nt_bf16, bfloat, true)
DEFINE_GEMM_PART(nn_bf16, bfloat, false)
DEFINE_GEMM_PART(nt_f16,  half,   true)
DEFINE_GEMM_PART(nn_f16,  half,   false)

template <typename T_W, bool TRANS_B>
__attribute__((always_inline)) static inline void dfm_gemm_f32a_part_impl(
    const device float *A,
    const device T_W *B,
    device float *part_out,
    constant GemmParams &p,
    threadgroup float *smem_b,
    uint3 tgid,
    uint tid
) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;
    constexpr int B_STRIDE = BK + 4;

    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint split_k = p.epilogue;
    uint sk_id = tgid.z;
    if (sk_id >= split_k || M == 0u || N == 0u || K == 0u) return;

    uint tiles_m = (M + 31u) >> 5;
    uint tiles_n = (N + 31u) >> 5;
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;

    uint2 coord = dfm_gemm_tile_coord(tgid.xy, tiles_m, tiles_n, 32u);
    uint m0 = coord.y * 32u;
    uint n0 = coord.x * 32u;
    if (m0 >= M || n0 >= N) return;

    uint k_chunks = (K + 31u) >> 5;
    uint c_begin = (sk_id * k_chunks) / split_k;
    uint c_end = ((sk_id + 1u) * k_chunks) / split_k;
    uint k_begin = c_begin << 5;
    uint k_end = min(c_end << 5, K);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto A_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device float *>(A), dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto B_smem = tensor<threadgroup float, extents<int32_t, B_STRIDE, BN>, tensor_inline>(
        smem_b, extents<int32_t, B_STRIDE, BN>()
    );
    auto A_proto = A_dev.slice(0, int32_t(m0));
    auto B_slice = B_smem.template slice<BK, BN>(0, 0);
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_proto), decltype(B_slice), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    for (uint k0 = k_begin; k0 < k_end; k0 += uint(BK)) {
        dfm_stage_b_f32_tile<T_W, TRANS_B>(B, smem_b, N, K, n0, k0, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto A_tile = A_dev.slice(int32_t(k0), int32_t(m0));
        op.run(A_tile, B_slice, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *P_slice = part_out + ulong(sk_id) * ulong(M) * ulong(N);
    auto P_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        P_slice, dextents<int32_t, 2>{int32_t(N), int32_t(M)}
    );
    c_coop.store(P_dev.slice(int32_t(n0), int32_t(m0)));
}

#define DEFINE_GEMM_F32A_PART(NAME, T_W, TB)                                              \
kernel void dfm_m4_gemm_f32a_##NAME##_part(                                               \
    const device float *A [[buffer(0)]],                                                  \
    const device T_W *B [[buffer(1)]],                                                    \
    device float *part_out [[buffer(2)]],                                                 \
    constant GemmParams &p [[buffer(3)]],                                                 \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]]                                              \
) {                                                                                       \
    threadgroup float smem_b[32 * 36];                                                    \
    dfm_gemm_f32a_part_impl<T_W, TB>(A, B, part_out, p, smem_b, tgid, tid);               \
}

DEFINE_GEMM_F32A_PART(nt_bf16, bfloat, true)
DEFINE_GEMM_F32A_PART(nn_bf16, bfloat, false)
DEFINE_GEMM_F32A_PART(nt_f16,  half,   true)
DEFINE_GEMM_F32A_PART(nn_f16,  half,   false)

template <bool INPLACE>
__attribute__((always_inline)) static inline void dfm_splitk_reduce_f32_impl(
    const device float *part,
    const device float *res,
    device float *out,
    constant SplitkReduceParams &p,
    uint gid
) {
    uint total = p.total_elems;
    uint sk = p.split_k;
    ulong idx = ulong(gid) * 4ul;
    if (idx >= ulong(total)) return;

    bool has_res = INPLACE || (p.epilogue == 1u);
    bool vec_ok = ((total & 3u) == 0u) && (idx + 4ul <= ulong(total)) &&
                  ((ulong(part) & 15ul) == 0ul) &&
                  ((ulong(out) & 15ul) == 0ul) &&
                  (!has_res || INPLACE || ((ulong(res) & 15ul) == 0ul));

    if (vec_ok) {
        float4 acc = float4(0.0f);
        ulong tot4 = ulong(total) >> 2;
        ulong i4 = idx >> 2;
        const device float4 *p4 = reinterpret_cast<const device float4 *>(part);
        for (uint s = 0u; s < sk; s++) {
            acc += p4[ulong(s) * tot4 + i4];
        }
        if constexpr (INPLACE) {
            acc += *reinterpret_cast<const device float4 *>(out + idx);
        } else if (has_res) {
            acc += *reinterpret_cast<const device float4 *>(res + idx);
        }
        *reinterpret_cast<device float4 *>(out + idx) = acc;
    } else {
        for (uint j = 0u; j < 4u; j++) {
            ulong c = idx + ulong(j);
            if (c < ulong(total)) {
                float acc = 0.0f;
                for (uint s = 0u; s < sk; s++) {
                    acc += part[ulong(s) * ulong(total) + c];
                }
                if constexpr (INPLACE) {
                    acc += out[c];
                } else if (has_res) {
                    acc += res[c];
                }
                out[c] = acc;
            }
        }
    }
}

kernel void dfm_m4_splitk_reduce_f32(
    const device float *part [[buffer(0)]],
    const device float *res [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant SplitkReduceParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    dfm_splitk_reduce_f32_impl<false>(part, res, out, p, gid);
}

kernel void dfm_m4_splitk_reduce_f32_inplace(
    const device float *part [[buffer(0)]],
    const device float *res [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant SplitkReduceParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    dfm_splitk_reduce_f32_impl<true>(part, res, out, p, gid);
}
