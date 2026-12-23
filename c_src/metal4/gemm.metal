#include "dfm_m4_common.h"

/* =========================================================================
 * Group B: Dense NAX matmul2d (NT & NN, 2D and batched 3D)
 * ========================================================================= */

template <typename T, int BM, int BN, bool TRANS_B, bool INPLACE>
static void dfm_gemm_nax_impl(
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
    uint tm = tgid.y;
    uint tn = tgid.x;
    if (tiles_m > 1u && tiles_n > 1u) {
        constexpr uint SWIZ = 8u;
        uint lin = tgid.y * tiles_n + tgid.x;
        uint chunk_size = tiles_m * SWIZ;
        uint chunk_id = lin / chunk_size;
        uint rem = lin % chunk_size;
        uint n_base = chunk_id * SWIZ;
        uint cur_swiz = min(SWIZ, tiles_n - n_base);
        tm = rem / cur_swiz;
        tn = n_base + (rem % cur_swiz);
    }
    uint m0 = tm * uint(BM);
    uint n0 = tn * uint(BN);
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

DEFINE_GEMM_PAIR(nt_bf16, bfloat, 64, 64, true)
DEFINE_GEMM_PAIR(nn_bf16, bfloat, 64, 64, false)
DEFINE_GEMM_PAIR(nt_f16,  half,   64, 64, true)
DEFINE_GEMM_PAIR(nn_f16,  half,   64, 64, false)
DEFINE_GEMM_PAIR(nt_f32,  float,  32, 32, true)
DEFINE_GEMM_PAIR(nn_f32,  float,  32, 32, false)
