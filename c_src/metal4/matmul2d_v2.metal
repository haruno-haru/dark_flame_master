#include "dfm_m4_common.h"

/* =========================================================================
 * Metal 4.1 matmul2d_v2 Hardware-Native Kernels (-std=metal4.1, macOS 27+)
 * ========================================================================= */

template <typename OutT, typename OpT, typename AType, typename BType, typename CCoopT, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_v2_store_fp_typed(
    thread OpT &op,
    thread CCoopT &c_coop,
    const device OutT *Rb,
    device OutT *Ob,
    uint M,
    uint N,
    uint m0,
    uint n0,
    uint epilogue
) {
    auto tC = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>(
        Ob, dextents<int32_t, 2>{int32_t(N), int32_t(M)}
    );
    auto mC = tC.slice(int32_t(n0), int32_t(m0));

    if constexpr (is_same_v<OutT, float>) {
        if constexpr (INPLACE) {
            auto r_coop = op.template get_destination_cooperative_tensor<AType, BType, float>();
            r_coop.load(mC);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) c_coop[i] += r_coop[i];
            }
        } else if (epilogue == 1u) {
            auto tR = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device float *>(Rb), dextents<int32_t, 2>{int32_t(N), int32_t(M)}
            );
            auto r_coop = op.template get_destination_cooperative_tensor<AType, BType, float>();
            r_coop.load(tR.slice(int32_t(n0), int32_t(m0)));
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) c_coop[i] += r_coop[i];
            }
        }
        c_coop.store(mC);
    } else {
        auto outT = op.template get_destination_cooperative_tensor<AType, BType, OutT>();
        if (c_coop.get_capacity() == outT.get_capacity()) {
            if constexpr (INPLACE) {
                outT.load(mC);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = OutT(c_coop[i] + float(outT[i]));
                }
            } else if (epilogue == 1u) {
                auto tR = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device OutT *>(Rb), dextents<int32_t, 2>{int32_t(N), int32_t(M)}
                );
                outT.load(tR.slice(int32_t(n0), int32_t(m0)));
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = OutT(c_coop[i] + float(outT[i]));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
                    if (c_coop.is_valid_element(i)) outT[i] = OutT(c_coop[i]);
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
                        if constexpr (INPLACE) v += float(Ob[o_idx]);
                        else if (epilogue == 1u) v += float(Rb[o_idx]);
                        Ob[o_idx] = OutT(v);
                    }
                }
            }
        }
    }
}

template <typename OpT, typename AType, typename BType, typename CCoopT, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_v2_store_fp_dispatch(
    thread OpT &op,
    thread CCoopT &c_coop,
    const device uchar *Rb,
    device uchar *Ob,
    uint M,
    uint N,
    uint m0,
    uint n0,
    uint out_dtype,
    uint epilogue
) {
    if (out_dtype == 0u) {
        dfm_v2_store_fp_typed<bfloat, OpT, AType, BType, CCoopT, INPLACE>(
            op, c_coop,
            reinterpret_cast<const device bfloat *>(Rb),
            reinterpret_cast<device bfloat *>(Ob),
            M, N, m0, n0, epilogue
        );
    } else if (out_dtype == 1u) {
        dfm_v2_store_fp_typed<half, OpT, AType, BType, CCoopT, INPLACE>(
            op, c_coop,
            reinterpret_cast<const device half *>(Rb),
            reinterpret_cast<device half *>(Ob),
            M, N, m0, n0, epilogue
        );
    } else {
        dfm_v2_store_fp_typed<float, OpT, AType, BType, CCoopT, INPLACE>(
            op, c_coop,
            reinterpret_cast<const device float *>(Rb),
            reinterpret_cast<device float *>(Ob),
            M, N, m0, n0, epilogue
        );
    }
}

template <typename OpT, typename AType, typename BType, typename CCoopT, bool INPLACE>
__attribute__((always_inline)) static inline void dfm_v2_store_i32(
    thread OpT &op,
    thread CCoopT &c_coop,
    const device int *Rb,
    device int *Ob,
    uint M,
    uint N,
    uint m0,
    uint n0,
    uint epilogue
) {
    auto tC = tensor<device int, dextents<int32_t, 2>, tensor_inline>(
        Ob, dextents<int32_t, 2>{int32_t(N), int32_t(M)}
    );
    auto mC = tC.slice(int32_t(n0), int32_t(m0));

    if constexpr (INPLACE) {
        auto r_coop = op.template get_destination_cooperative_tensor<AType, BType, int32_t>();
        r_coop.load(mC);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) c_coop[i] = int(uint(c_coop[i]) + uint(r_coop[i]));
        }
    } else if (epilogue == 1u) {
        auto tR = tensor<device int, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int *>(Rb), dextents<int32_t, 2>{int32_t(N), int32_t(M)}
        );
        auto r_coop = op.template get_destination_cooperative_tensor<AType, BType, int32_t>();
        r_coop.load(tR.slice(int32_t(n0), int32_t(m0)));
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) c_coop[i] = int(uint(c_coop[i]) + uint(r_coop[i]));
        }
    }
    c_coop.store(mC);
}

/*
 * Hardware tensor_blockwise OCP MXFP4 (half x fp4_e2m1 + UE8M0 group_size=32).
 * Contract: transpose_left=false, transpose_right=true, K >= 32, K % 32 == 0,
 * w_bytes 16-byte aligned, float cooperative tensor accumulation + half store.
 */
template <bool INPLACE>
static void dfm_qmm_mxfp4_hw_f16_impl(
    const device half *x,
    const device uchar *w_bytes,
    const device uchar *scales,
    const device half *res,
    device half *out,
    constant QmmParams &p,
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    if (M == 0u || N == 0u) return;

    uint tiles_m = (M + uint(BM) - 1u) / uint(BM);
    uint tiles_n = (N + uint(BN) - 1u) / uint(BN);
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;

    uint2 swiz = (tiles_m >= 32u) ? dfm_swizzle_tile_2d(tgid, tiles_m, tiles_n, uint(BM)) : tgid;
    uint m0 = swiz.y * uint(BM);
    uint n0 = swiz.x * uint(BN);
    if (m0 >= M || n0 >= N) return;

    uint epilogue = INPLACE ? 2u : p.epilogue;
    if (K == 0u) {
        uint total = uint(BM) * uint(BN);
        for (uint idx = tid; idx < total; idx += 128u) {
            uint r = m0 + (idx / uint(BN));
            uint c = n0 + (idx % uint(BN));
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = 0.0f;
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = half(v);
            }
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, int(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half *>(x),
        dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    using ScalePlane = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    auto tB = tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline, ScalePlane>(
        const_cast<device uchar *>(w_bytes),
        dextents<int32_t, 2>{int32_t(K), int32_t(N)},
        ScalePlane(const_cast<device uchar *>(scales))
    );

    auto A_tile = tA.slice(0, int32_t(m0));
    auto B_tile = tB.slice(0, int32_t(n0));

    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), float>();
    op.run(A_tile, B_tile, c_coop);

    dfm_v2_store_fp_typed<half, decltype(op), decltype(A_tile), decltype(B_tile), decltype(c_coop), INPLACE>(
        op, c_coop, res, out, M, N, m0, n0, epilogue
    );
}

kernel void dfm_m4_qmm_mxfp4_hw_f16(
    const device half *x [[buffer(0)]],
    const device uchar *w [[buffer(1)]],
    const device uchar *s [[buffer(2)]],
    const device half *res [[buffer(3)]],
    device half *out [[buffer(4)]],
    constant QmmParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    dfm_qmm_mxfp4_hw_f16_impl<false>(x, w, s, res, out, p, tgid, tid);
}

kernel void dfm_m4_qmm_mxfp4_hw_f16_inplace(
    const device half *x [[buffer(0)]],
    const device uchar *w [[buffer(1)]],
    const device uchar *s [[buffer(2)]],
    const device half *res [[buffer(3)]],
    device half *out [[buffer(4)]],
    constant QmmParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    dfm_qmm_mxfp4_hw_f16_impl<true>(x, w, s, res, out, p, tgid, tid);
}

/* =========================================================================
 * FP8 x FP8 -> {BF16, F16, F32} matmul2d (E4M3 & E5M2, NT & NN, 64x64/64x128)
 * ========================================================================= */

template <typename Fp8Fmt, int BM, int BN, bool TRANS_B, bool INPLACE>
static void dfm_gemm_fp8_impl(
    const device uchar *A,
    const device uchar *B,
    const device uchar *res,
    device uchar *out,
    constant GemmV2Params &p,
    uint3 tgid
) {
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint batch = tgid.z;
    if (batch >= p.batch_count || M == 0u || N == 0u || K == 0u) return;

    uint tiles_m = (M + uint(BM) - 1u) / uint(BM);
    uint tiles_n = (N + uint(BN) - 1u) / uint(BN);
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;

    uint2 swiz = (tiles_m >= (2048u / uint(BM)))
        ? dfm_swizzle_tile_2d(tgid.xy, tiles_m, tiles_n, uint(BM))
        : tgid.xy;
    uint m0 = swiz.y * uint(BM);
    uint n0 = swiz.x * uint(BN);
    if (m0 >= M || n0 >= N) return;

    const device uchar *Ab = A + ulong(batch) * ulong(p.a_batch_stride);
    const device uchar *Bb = B + ulong(batch) * ulong(p.b_batch_stride);
    ulong o_eb = (p.out_dtype == 2u) ? 4ul : 2ul;
    const device uchar *Rb = res + ulong(batch) * ulong(p.out_batch_stride) * o_eb;
    device uchar *Ob = out + ulong(batch) * ulong(p.out_batch_stride) * o_eb;
    uint epilogue = INPLACE ? 2u : p.epilogue;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, int(dynamic_extent),
        false, TRANS_B, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device Fp8Fmt, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device uchar *>(Ab),
        dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto tB = tensor<device Fp8Fmt, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device uchar *>(Bb),
        TRANS_B ? dextents<int32_t, 2>{int32_t(K), int32_t(N)}
                : dextents<int32_t, 2>{int32_t(N), int32_t(K)}
    );
    auto A_tile = tA.slice(0, int32_t(m0));
    auto B_tile = TRANS_B ? tB.slice(0, int32_t(n0)) : tB.slice(int32_t(n0), 0);

    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), float>();
    op.run(A_tile, B_tile, c_coop);

    dfm_v2_store_fp_dispatch<decltype(op), decltype(A_tile), decltype(B_tile), decltype(c_coop), INPLACE>(
        op, c_coop, Rb, Ob, M, N, m0, n0, p.out_dtype, epilogue
    );
}

#define DEFINE_GEMM_V2_FP8_PAIR(NAME, FMT, BM, BN, TB)                                    \
kernel void dfm_m4_gemm_##NAME(                                                           \
    const device uchar *A [[buffer(0)]],                                                  \
    const device uchar *B [[buffer(1)]],                                                  \
    const device uchar *res [[buffer(2)]],                                                \
    device uchar *out [[buffer(3)]],                                                      \
    constant GemmV2Params &p [[buffer(4)]],                                               \
    uint3 tgid [[threadgroup_position_in_grid]]                                           \
) {                                                                                       \
    dfm_gemm_fp8_impl<FMT, BM, BN, TB, false>(A, B, res, out, p, tgid);                   \
}                                                                                         \
kernel void dfm_m4_gemm_##NAME##_inplace(                                                 \
    const device uchar *A [[buffer(0)]],                                                  \
    const device uchar *B [[buffer(1)]],                                                  \
    const device uchar *res [[buffer(2)]],                                                \
    device uchar *out [[buffer(3)]],                                                      \
    constant GemmV2Params &p [[buffer(4)]],                                               \
    uint3 tgid [[threadgroup_position_in_grid]]                                           \
) {                                                                                       \
    dfm_gemm_fp8_impl<FMT, BM, BN, TB, true>(A, B, res, out, p, tgid);                    \
}

DEFINE_GEMM_V2_FP8_PAIR(fp8_e4m3_nt,        metal_fp8_e4m3_format, 64,  64, true)
DEFINE_GEMM_V2_FP8_PAIR(fp8_e4m3_nn,        metal_fp8_e4m3_format, 64,  64, false)
DEFINE_GEMM_V2_FP8_PAIR(fp8_e5m2_nt,        metal_fp8_e5m2_format, 64,  64, true)
DEFINE_GEMM_V2_FP8_PAIR(fp8_e5m2_nn,        metal_fp8_e5m2_format, 64,  64, false)
DEFINE_GEMM_V2_FP8_PAIR(fp8_e4m3_nt_64x128, metal_fp8_e4m3_format, 64, 128, true)
DEFINE_GEMM_V2_FP8_PAIR(fp8_e4m3_nn_64x128, metal_fp8_e4m3_format, 64, 128, false)
DEFINE_GEMM_V2_FP8_PAIR(fp8_e5m2_nt_64x128, metal_fp8_e5m2_format, 64, 128, true)
DEFINE_GEMM_V2_FP8_PAIR(fp8_e5m2_nn_64x128, metal_fp8_e5m2_format, 64, 128, false)

/* =========================================================================
 * INT8 x INT8 -> INT32 matmul2d (NT & NN, 64x64 / 64x128)
 * ========================================================================= */

template <int BM, int BN, bool TRANS_B, bool INPLACE>
static void dfm_gemm_int8_impl(
    const device int8_t *A,
    const device int8_t *B,
    const device int *res,
    device int *out,
    constant GemmV2Params &p,
    uint3 tgid
) {
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint batch = tgid.z;
    if (batch >= p.batch_count || M == 0u || N == 0u || K == 0u) return;

    uint tiles_m = (M + uint(BM) - 1u) / uint(BM);
    uint tiles_n = (N + uint(BN) - 1u) / uint(BN);
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;

    uint2 swiz = (tiles_m >= (2048u / uint(BM)))
        ? dfm_swizzle_tile_2d(tgid.xy, tiles_m, tiles_n, uint(BM))
        : tgid.xy;
    uint m0 = swiz.y * uint(BM);
    uint n0 = swiz.x * uint(BN);
    if (m0 >= M || n0 >= N) return;

    const device int8_t *Ab = A + ulong(batch) * ulong(p.a_batch_stride);
    const device int8_t *Bb = B + ulong(batch) * ulong(p.b_batch_stride);
    const device int *Rb = res + ulong(batch) * ulong(p.out_batch_stride);
    device int *Ob = out + ulong(batch) * ulong(p.out_batch_stride);
    uint epilogue = INPLACE ? 2u : p.epilogue;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, int(dynamic_extent),
        false, TRANS_B, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t *>(Ab),
        dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t *>(Bb),
        TRANS_B ? dextents<int32_t, 2>{int32_t(K), int32_t(N)}
                : dextents<int32_t, 2>{int32_t(N), int32_t(K)}
    );
    auto A_tile = tA.slice(0, int32_t(m0));
    auto B_tile = TRANS_B ? tB.slice(0, int32_t(n0)) : tB.slice(int32_t(n0), 0);

    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), int32_t>();
    op.run(A_tile, B_tile, c_coop);

    dfm_v2_store_i32<decltype(op), decltype(A_tile), decltype(B_tile), decltype(c_coop), INPLACE>(
        op, c_coop, Rb, Ob, M, N, m0, n0, epilogue
    );
}

#define DEFINE_GEMM_V2_INT8_PAIR(NAME, BM, BN, TB)                                        \
kernel void dfm_m4_gemm_##NAME(                                                           \
    const device int8_t *A [[buffer(0)]],                                                 \
    const device int8_t *B [[buffer(1)]],                                                 \
    const device int *res [[buffer(2)]],                                                  \
    device int *out [[buffer(3)]],                                                        \
    constant GemmV2Params &p [[buffer(4)]],                                               \
    uint3 tgid [[threadgroup_position_in_grid]]                                           \
) {                                                                                       \
    dfm_gemm_int8_impl<BM, BN, TB, false>(A, B, res, out, p, tgid);                       \
}                                                                                         \
kernel void dfm_m4_gemm_##NAME##_inplace(                                                 \
    const device int8_t *A [[buffer(0)]],                                                 \
    const device int8_t *B [[buffer(1)]],                                                 \
    const device int *res [[buffer(2)]],                                                  \
    device int *out [[buffer(3)]],                                                        \
    constant GemmV2Params &p [[buffer(4)]],                                               \
    uint3 tgid [[threadgroup_position_in_grid]]                                           \
) {                                                                                       \
    dfm_gemm_int8_impl<BM, BN, TB, true>(A, B, res, out, p, tgid);                        \
}

DEFINE_GEMM_V2_INT8_PAIR(int8_nt,        64,  64, true)
DEFINE_GEMM_V2_INT8_PAIR(int8_nn,        64,  64, false)
DEFINE_GEMM_V2_INT8_PAIR(int8_nt_64x128, 64, 128, true)
DEFINE_GEMM_V2_INT8_PAIR(int8_nn_64x128, 64, 128, false)

/* =========================================================================
 * INT8 x {INT4, INT2} -> INT32 matmul2d Building-Block Kernels (NT)
 * ========================================================================= */

template <typename SubByteFmt>
static void dfm_qmm_int8_subbyte_impl(
    const device int8_t *A,
    const device uchar *B,
    const device int *res,
    device int *out,
    constant GemmV2Params &p,
    uint3 tgid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint batch = tgid.z;
    if (batch >= p.batch_count || M == 0u || N == 0u || K == 0u) return;

    uint tiles_m = (M + uint(BM) - 1u) / uint(BM);
    uint tiles_n = (N + uint(BN) - 1u) / uint(BN);
    if (tgid.x >= tiles_n || tgid.y >= tiles_m) return;

    uint2 swiz = (tiles_m >= 32u) ? dfm_swizzle_tile_2d(tgid.xy, tiles_m, tiles_n, uint(BM)) : tgid.xy;
    uint m0 = swiz.y * uint(BM);
    uint n0 = swiz.x * uint(BN);
    if (m0 >= M || n0 >= N) return;

    const device int8_t *Ab = A + ulong(batch) * ulong(p.a_batch_stride);
    const device uchar *Bb = B + ulong(batch) * ulong(p.b_batch_stride);
    const device int *Rb = res + ulong(batch) * ulong(p.out_batch_stride);
    device int *Ob = out + ulong(batch) * ulong(p.out_batch_stride);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, int(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t *>(Ab),
        dextents<int32_t, 2>{int32_t(K), int32_t(M)}
    );
    auto tB = tensor<device SubByteFmt, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device uchar *>(Bb),
        dextents<int32_t, 2>{int32_t(K), int32_t(N)}
    );
    auto A_tile = tA.slice(0, int32_t(m0));
    auto B_tile = tB.slice(0, int32_t(n0));

    auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), int32_t>();
    op.run(A_tile, B_tile, c_coop);

    dfm_v2_store_i32<decltype(op), decltype(A_tile), decltype(B_tile), decltype(c_coop), false>(
        op, c_coop, Rb, Ob, M, N, m0, n0, p.epilogue
    );
}

kernel void dfm_m4_qmm_int8_w4_nax(
    const device int8_t *A [[buffer(0)]],
    const device uchar *B [[buffer(1)]],
    const device int *res [[buffer(2)]],
    device int *out [[buffer(3)]],
    constant GemmV2Params &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    dfm_qmm_int8_subbyte_impl<int4b_format>(A, B, res, out, p, tgid);
}

kernel void dfm_m4_qmm_int8_w2_nax(
    const device int8_t *A [[buffer(0)]],
    const device uchar *B [[buffer(1)]],
    const device int *res [[buffer(2)]],
    device int *out [[buffer(3)]],
    constant GemmV2Params &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    dfm_qmm_int8_subbyte_impl<int2b_format>(A, B, res, out, p, tgid);
}

/* =========================================================================
 * Persistent-TG FP8 E4M3 NT matmul2d (zero atomic scratch, L2 2D swizzle)
 * ========================================================================= */

kernel void dfm_m4_gemm_fp8_e4m3_nt_persist(
    const device uchar *A [[buffer(0)]],
    const device uchar *B [[buffer(1)]],
    const device uchar *res [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant GemmV2Params &p [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    uint M = p.M;
    uint N = p.N;
    uint K = p.K;
    uint persist_tgs = p.persist_tgs;
    if (M == 0u || N == 0u || K == 0u || p.batch_count == 0u || persist_tgs == 0u ||
        tgid_x >= persist_tgs) {
        return;
    }

    uint tiles_m = (M + uint(BM) - 1u) / uint(BM);
    uint tiles_n = (N + uint(BN) - 1u) / uint(BN);
    uint tiles_per_batch = tiles_m * tiles_n;
    ulong total_tiles = ulong(tiles_per_batch) * ulong(p.batch_count);
    ulong o_eb = (p.out_dtype == 2u) ? 4ul : 2ul;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, int(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    for (ulong work = ulong(tgid_x); work < total_tiles; work += ulong(persist_tgs)) {
        uint batch = uint(work / ulong(tiles_per_batch));
        uint rem = uint(work - ulong(batch) * ulong(tiles_per_batch));
        uint2 swiz;
        if (tiles_m >= 32u) {
            uint2 raw_tg = uint2(rem / tiles_m, rem % tiles_m);
            swiz = dfm_swizzle_tile_2d(raw_tg, tiles_m, tiles_n, uint(BM));
        } else {
            swiz = uint2(rem / tiles_m, rem % tiles_m);
        }
        uint m0 = swiz.y * uint(BM);
        uint n0 = swiz.x * uint(BN);
        if (m0 >= M || n0 >= N) continue;

        const device uchar *Ab = A + ulong(batch) * ulong(p.a_batch_stride);
        const device uchar *Bb = B + ulong(batch) * ulong(p.b_batch_stride);
        device uchar *Ob = out + ulong(batch) * ulong(p.out_batch_stride) * o_eb;

        auto tA = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device uchar *>(Ab),
            dextents<int32_t, 2>{int32_t(K), int32_t(M)}
        );
        auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device uchar *>(Bb),
            dextents<int32_t, 2>{int32_t(K), int32_t(N)}
        );
        auto A_tile = tA.slice(0, int32_t(m0));
        auto B_tile = tB.slice(0, int32_t(n0));

        auto c_coop = op.template get_destination_cooperative_tensor<decltype(A_tile), decltype(B_tile), float>();
        op.run(A_tile, B_tile, c_coop);

        dfm_v2_store_fp_dispatch<decltype(op), decltype(A_tile), decltype(B_tile), decltype(c_coop), false>(
            op, c_coop, res, Ob, M, N, m0, n0, p.out_dtype, 0u
        );
    }
}
