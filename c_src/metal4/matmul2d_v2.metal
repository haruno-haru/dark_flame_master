#include "dfm_m4_common.h"

/* =========================================================================
 * Metal 4.1 matmul2d_v2 Hardware-Native Kernels (-std=metal4.1, macOS 27+)
 * ========================================================================= */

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

    uint2 swiz = dfm_swizzle_tile_2d(tgid, tiles_m, tiles_n, uint(BM));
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

    for (uint i = 0u; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint r = m0 + uint(idx[1]);
            uint c = n0 + uint(idx[0]);
            if (r < M && c < N) {
                ulong o_idx = ulong(r) * N + c;
                float v = c_coop[i];
                if constexpr (INPLACE) v += float(out[o_idx]);
                else if (epilogue == 1u) v += float(res[o_idx]);
                out[o_idx] = half(v);
            }
        }
    }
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
