#include "dfm_m4_common.h"

/* =========================================================================
 * Group F: Metal 4 NAX FlashAttention Prefill (D=64 & D=128, bf16/f16/f32)
 * ========================================================================= */

template <int D, int BM, int BN, int TPB>
static void dfm_flash_prefill_nax_f32_impl(
    const device float *Q,
    const device float *K,
    const device float *V,
    const device uchar *mask,
    device float *O,
    constant FlashPrefillParams &p,
    threadgroup float *smem_s,
    threadgroup float *smem_alpha,
    threadgroup float *smem_alog2,
    threadgroup float *smem_mnew,
    threadgroup float *smem_lnew,
    uint2 tgid,
    uint sid,
    uint lid
) {
    constexpr int S_STRIDE = BN + 4;
    constexpr int P_STRIDE = BN + 8;
    constexpr int SG_S_FLOATS = 16 * S_STRIDE;
    constexpr int SG_P_FLOATS = 16 * P_STRIDE;
    constexpr int SG_SLICE_FLOATS = (SG_S_FLOATS > SG_P_FLOATS) ? SG_S_FLOATS : SG_P_FLOATS;

    uint B = p.B;
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint S_kv = p.S_kv;
    if (S_q == 0u || ulong(tgid.y) >= ulong(B) * ulong(H_q)) return;
    float scale = as_type<float>(p.scale_bits);
    bool bshd = (p.flags & 1u) != 0u;
    bool causal = (p.flags & 2u) != 0u;
    bool has_mask = (p.flags & 4u) != 0u;
    bool mask_batched = (p.flags & 8u) != 0u;

    uint num_q_tiles = (S_q + uint(BM) - 1u) / uint(BM);
    if (tgid.x >= num_q_tiles) return;
    uint q_tile = causal ? (num_q_tiles - 1u - tgid.x) : tgid.x;
    uint q_blk = q_tile * uint(BM);
    uint bh = tgid.y;
    if (q_blk >= S_q) return;

    uint b = bh / H_q;
    uint hq = bh % H_q;
    uint hkv = hq / (H_q / H_kv);
    long diag_shift = long(S_kv) - long(S_q);

    uint k_limit = S_kv;
    if (causal) {
        long max_q = long(min(S_q - 1u, q_blk + uint(BM) - 1u));
        long lim = max_q + diag_shift + 1L;
        k_limit = (lim <= 0L) ? 0u : ((ulong(lim) > ulong(S_kv)) ? S_kv : uint(lim));
    }

    ulong q_row_stride = bshd ? (ulong(H_q) * D) : ulong(D);
    ulong kv_row_stride = bshd ? (ulong(H_kv) * D) : ulong(D);
    ulong q_base = bshd ? ((ulong(b) * S_q) * q_row_stride + ulong(hq) * D)
                        : ((ulong(b) * H_q + hq) * S_q * D);
    ulong kv_base = bshd ? ((ulong(b) * S_kv) * kv_row_stride + ulong(hkv) * D)
                         : ((ulong(b) * H_kv + hkv) * S_kv * D);
    ulong m_base = mask_batched ? (ulong(b) * S_kv) : 0ul;

    /* Disjoint per-simdgroup SMEM slice so S and P never alias across simdgroups (zero TG barriers!) */
    threadgroup float *sg_s_ptr = smem_s + sid * uint(SG_SLICE_FLOATS);
    threadgroup float *sg_p_ptr = sg_s_ptr;

    constexpr auto desc_qk = matmul2d_descriptor(
        16, BN, D, false, true, false, matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        16, D, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto Q_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device float *>(Q + q_base), dextents<int32_t, 2>{int32_t(q_row_stride), int32_t(S_q)}
    );
    auto K_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device float *>(K + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), int32_t(S_kv)}
    );
    auto V_dev = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device float *>(V + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), int32_t(S_kv)}
    );
    auto S_t = tensor<threadgroup float, extents<int32_t, S_STRIDE, 16>, tensor_inline>(
        sg_s_ptr, extents<int32_t, S_STRIDE, 16>()
    );
    auto P_t = tensor<threadgroup float, extents<int32_t, P_STRIDE, 16>, tensor_inline>(
        sg_p_ptr, extents<int32_t, P_STRIDE, 16>()
    );

    int sg_row0 = int(sid) * 16;
    if (q_blk + uint(sg_row0) >= S_q) return;

    auto Q_sg = Q_dev.template slice<D, dynamic_extent>(0, int32_t(q_blk) + sg_row0);
    auto S_sg = S_t.template slice<BN, 16>(0, 0);
    auto P_sg = P_t.template slice<BN, 16>(0, 0);
    auto V_proto = V_dev.template slice<D, dynamic_extent>(0, 0);

    auto o_coop = op_pv.template get_destination_cooperative_tensor<decltype(P_sg), decltype(V_proto), float>();
    for (uint i = 0u; i < o_coop.get_capacity(); ++i) {
        if (o_coop.is_valid_element(i)) o_coop[i] = 0.0f;
    }

    uint r_local = lid >> 1;      /* 0..15 */
    uint half_lane = lid & 1u;    /* 0..1 */
    uint q_row_global = q_blk + uint(sg_row0) + r_local;
    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    uint sg_k_limit = k_limit;
    if (causal) {
        long sg_max_q = long(min(S_q - 1u, q_blk + uint(sg_row0) + 15u));
        long lim = sg_max_q + diag_shift + 1L;
        sg_k_limit = (lim <= 0L) ? 0u : ((ulong(lim) > ulong(S_kv)) ? S_kv : uint(lim));
    }

    for (uint k0 = 0u; k0 < sg_k_limit; k0 += uint(BN)) {
        auto K_sub = K_dev.template slice<D, dynamic_extent>(0, int32_t(k0));
        auto V_sub = V_dev.template slice<D, dynamic_extent>(0, int32_t(k0));

        /* 1. S = Q @ K^T via NAX matmul2d */
        op_qk.run(Q_sg, K_sub, S_sg);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. Exact online softmax in registers */
        constexpr uint COLS_PER_LANE = uint(BN / 2);
        float s_vals[COLS_PER_LANE];
        float local_max = -INFINITY;
        uint col_base = half_lane * COLS_PER_LANE;
        uint s_row_off = r_local * uint(S_STRIDE) + col_base;
        for (uint j = 0u; j < COLS_PER_LANE; j++) {
            uint gk = k0 + col_base + j;
            float sv = sg_s_ptr[s_row_off + j] * scale;
            bool masked = (gk >= S_kv) || (causal && long(gk) > long(q_row_global) + diag_shift);
            if (!masked && has_mask && mask[m_base + gk] == 0) masked = true;
            if (masked) sv = -INFINITY;
            s_vals[j] = sv;
            local_max = (isnan(local_max) || isnan(sv)) ? NAN : max(local_max, sv);
        }
        float peer_max = simd_shuffle_xor(local_max, 1u);
        float row_max = (isnan(local_max) || isnan(peer_max)) ? NAN : max(local_max, peer_max);

        float p_vals[COLS_PER_LANE];
        float alpha_o = 1.0f;
        float alog2_o = 0.0f;
        bool local_tiny_p = false;
        if (isnan(row_max) || isnan(l_prev)) {
            m_prev = NAN;
            l_prev = NAN;
            alpha_o = NAN;
            for (uint j = 0u; j < COLS_PER_LANE; j++) p_vals[j] = 0.0f;
        } else if (row_max == -INFINITY) {
            for (uint j = 0u; j < COLS_PER_LANE; j++) p_vals[j] = 0.0f;
            alpha_o = 1.0f;
        } else {
            float m_new = (l_prev == 0.0f) ? row_max : max(m_prev, row_max);
            float d_a = (l_prev > 0.0f) ? ((m_prev - m_new) * DFM_LOG2E) : -INFINITY;
            float alpha = (l_prev > 0.0f) ? exp2(d_a) : 0.0f;
            float local_sum = 0.0f;
            float p_f[COLS_PER_LANE];
            for (uint j = 0u; j < COLS_PER_LANE; j++) {
                if (s_vals[j] == -INFINITY) {
                    p_f[j] = 0.0f;
                } else {
                    float dp = (s_vals[j] - m_new) * DFM_LOG2E;
                    if (dp <= -120.0f) {
                        p_f[j] = 0.0f;
                        local_tiny_p = true;
                    } else {
                        float pv = exp2(dp);
                        p_f[j] = pv;
                        local_sum += pv;
                    }
                }
            }
            float row_sum = local_sum + simd_shuffle_xor(local_sum, 1u);
            float l_old = l_prev * alpha;
            float l_new = l_old + row_sum;
            float w_cur;
            if (l_prev > 0.0f && d_a <= -120.0f) {
                alog2_o = d_a + log2(l_prev / l_new);
                alpha_o = 0.0f;
                w_cur = 1.0f;
            } else if (row_sum <= l_old) {
                w_cur = (l_new > 0.0f) ? (row_sum / l_new) : 0.0f;
                alpha_o = 1.0f - w_cur;
            } else {
                alpha_o = (l_new > 0.0f) ? (l_old / l_new) : 0.0f;
                w_cur = 1.0f - alpha_o;
            }
            float p_scale = (row_sum > 0.0f) ? (w_cur / row_sum) : 0.0f;
            for (uint j = 0u; j < COLS_PER_LANE; j++) p_vals[j] = p_f[j] * p_scale;
            m_prev = m_new;
            l_prev = l_new;
        }

        if (half_lane == 0u) {
            uint row_slot = uint(sg_row0) + r_local;
            smem_alpha[row_slot] = alpha_o;
            smem_alog2[row_slot] = alog2_o;
            smem_mnew[row_slot] = m_prev;
            smem_lnew[row_slot] = l_prev;
        }
        bool any_tiny_p = simd_any(local_tiny_p);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        /* 3a. Rescale O accumulator (using two-step log2 scaling for extreme score gaps) */
        for (uint i = 0u; i < o_coop.get_capacity(); ++i) {
            if (o_coop.is_valid_element(i)) {
                auto idx = o_coop.get_multidimensional_index(i);
                uint row_slot = uint(sg_row0) + uint(idx[1]);
                float dl2 = smem_alog2[row_slot];
                if (dl2 < 0.0f) {
                    o_coop[i] = dfm_scale_exp2_f32(o_coop[i], dl2);
                } else {
                    o_coop[i] *= smem_alpha[row_slot];
                }
            }
        }

        /* 3b. Cold path: preserve sub-2^-120 weight contributions when V is large (before sg_p_ptr aliases sg_s_ptr) */
        if (any_tiny_p) {
            for (uint i = 0u; i < o_coop.get_capacity(); ++i) {
                if (o_coop.is_valid_element(i)) {
                    auto idx = o_coop.get_multidimensional_index(i);
                    uint r_loc = uint(idx[1]);
                    uint q_row_i = q_blk + uint(sg_row0) + r_loc;
                    uint c = uint(idx[0]);
                    if (q_row_i < S_q && c < uint(D)) {
                        uint row_slot = uint(sg_row0) + r_loc;
                        float mn = smem_mnew[row_slot];
                        float ln = smem_lnew[row_slot];
                        if (ln > 0.0f && isfinite(ln) && isfinite(mn)) {
                            float log_ln = log2(ln);
                            for (uint k = 0u; k < uint(BN); k++) {
                                uint gk = k0 + k;
                                if (gk >= S_kv) break;
                                if (causal && long(gk) > long(q_row_i) + diag_shift) continue;
                                if (has_mask && mask[m_base + gk] == 0) continue;
                                float sv = sg_s_ptr[r_loc * uint(S_STRIDE) + k] * scale;
                                if (sv != -INFINITY && !isnan(sv)) {
                                    float dp = (sv - mn) * DFM_LOG2E;
                                    if (dp <= -120.0f) {
                                        float vv = V[kv_base + ulong(gk) * kv_row_stride + c];
                                        o_coop[i] += dfm_scale_exp2_f32(vv, dp - log_ln);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 3c. Write P tile and accumulate P @ V via NAX matmul2d */
        uint p_row_off = r_local * uint(P_STRIDE) + col_base;
        for (uint j = 0u; j < COLS_PER_LANE; j++) {
            sg_p_ptr[p_row_off + j] = p_vals[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(P_sg, V_sub, o_coop);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (half_lane == 0u) {
        smem_alpha[uint(sg_row0) + r_local] = (l_prev > 0.0f && isfinite(l_prev)) ? 1.0f : NAN;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < o_coop.get_capacity(); ++i) {
        if (o_coop.is_valid_element(i)) {
            auto idx = o_coop.get_multidimensional_index(i);
            uint r_loc = uint(idx[1]);
            uint r = q_blk + uint(sg_row0) + r_loc;
            uint c = uint(idx[0]);
            if (r < S_q && c < uint(D)) {
                float inv = smem_alpha[uint(sg_row0) + r_loc];
                float val = isnan(inv) ? inv : o_coop[i];
                O[q_base + ulong(r) * q_row_stride + c] = val;
            }
        }
    }
}

/* Register-softmax NAX FlashAttention Prefill for bf16/f16 (zero S/alpha SMEM, 5 KB P SMEM!) */
template <typename T, int D>
__attribute__((always_inline)) static void dfm_flash_prefill_reg32_impl(
    const device T *Q,
    const device T *K,
    const device T *V,
    const device uchar *mask,
    device T *O,
    constant FlashPrefillParams &p,
    threadgroup T *smem_p,
    uint2 tgid,
    uint sid,
    uint lid
) {
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr int P_STRIDE = 40;
    constexpr int D_BLKS = D / 16;
    using Vec4 = vec<T, 4>;

    uint B = p.B;
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint S_kv = p.S_kv;
    if (S_q == 0u || ulong(tgid.y) >= ulong(B) * ulong(H_q)) return;
    float scale = as_type<float>(p.scale_bits);
    bool bshd = (p.flags & 1u) != 0u;
    bool causal = (p.flags & 2u) != 0u;
    bool has_mask = (p.flags & 4u) != 0u;
    bool mask_batched = (p.flags & 8u) != 0u;

    uint num_q_tiles = (S_q + uint(BM) - 1u) / uint(BM);
    if (tgid.x >= num_q_tiles) return;
    uint q_tile = causal ? (num_q_tiles - 1u - tgid.x) : tgid.x;
    uint q_blk = q_tile * uint(BM);
    uint bh = tgid.y;
    if (q_blk >= S_q) return;

    uint b = bh / H_q;
    uint hq = bh % H_q;
    uint hkv = hq / (H_q / H_kv);
    long diag_shift = long(S_kv) - long(S_q);

    ulong q_row_stride = bshd ? (ulong(H_q) * D) : ulong(D);
    ulong kv_row_stride = bshd ? (ulong(H_kv) * D) : ulong(D);
    ulong q_base = bshd ? ((ulong(b) * S_q) * q_row_stride + ulong(hq) * D)
                        : ((ulong(b) * H_q + hq) * S_q * D);
    ulong kv_base = bshd ? ((ulong(b) * S_kv) * kv_row_stride + ulong(hkv) * D)
                         : ((ulong(b) * H_kv + hkv) * S_kv * D);
    ulong m_base = mask_batched ? (ulong(b) * S_kv) : 0ul;

    int sg_row0 = int(sid) * 16;
    if (q_blk + uint(sg_row0) >= S_q) return;

    threadgroup T *sg_p = smem_p + sid * uint(16 * P_STRIDE);

    constexpr auto desc_qk = matmul2d_descriptor(
        16, BN, D, false, true, false, matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        16, D, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto Q_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(Q + q_base), dextents<int32_t, 2>{int32_t(q_row_stride), int32_t(S_q)}
    );
    auto K_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(K + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), int32_t(S_kv)}
    );
    auto V_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device T *>(V + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), int32_t(S_kv)}
    );
    auto P_t = tensor<threadgroup T, extents<int32_t, P_STRIDE, 16>, tensor_inline>(
        sg_p, extents<int32_t, P_STRIDE, 16>()
    );

    auto Q_sg_dyn = Q_dev.template slice<D, dynamic_extent>(0, int32_t(q_blk) + sg_row0);
    auto K_proto = K_dev.template slice<D, dynamic_extent>(0, 0);
    auto P_sg = P_t.template slice<BN, 16>(0, 0);
    auto V_proto = V_dev.template slice<D, dynamic_extent>(0, 0);

    auto s_coop = op_qk.template get_destination_cooperative_tensor<decltype(Q_sg_dyn), decltype(K_proto), float>();
    auto o_coop = op_pv.template get_destination_cooperative_tensor<decltype(P_sg), decltype(V_proto), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < uint(D_BLKS * 8); ++i) o_coop[i] = 0.0f;

    uint qid = lid >> 2;
    uint sc_y = (qid & 4u) | ((lid >> 1) & 3u);
    uint sc_x = ((qid & 2u) | (lid & 1u)) << 2;
    uint qr0 = q_blk + uint(sg_row0) + sc_y;
    uint qr1 = qr0 + 8u;

    float m0 = -INFINITY, l0 = 0.0f, wsum0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f, wsum1 = 0.0f;

    long sg_min_q = long(q_blk + uint(sg_row0));
    bool q_in_bounds = (q_blk + uint(sg_row0) + 16u <= S_q);
    uint sg_k_limit = S_kv;
    if (causal) {
        long sg_max_q = long(min(S_q - 1u, q_blk + uint(sg_row0) + 15u));
        long lim = sg_max_q + diag_shift + 1L;
        sg_k_limit = (lim <= 0L) ? 0u : ((ulong(lim) > ulong(S_kv)) ? S_kv : uint(lim));
    }

    for (uint k0 = 0u; k0 < sg_k_limit; k0 += uint(BN)) {
        bool kv_in_bounds = (k0 + uint(BN) <= S_kv);
        if (q_in_bounds && kv_in_bounds) {
            auto Q_sg_full = Q_dev.template slice<D, 16>(0, int32_t(q_blk) + sg_row0);
            auto K_sub_full = K_dev.template slice<D, BN>(0, int32_t(k0));
            op_qk.run(Q_sg_full, K_sub_full, s_coop);
        } else {
            auto K_sub_dyn = K_dev.template slice<D, dynamic_extent>(0, int32_t(k0));
            op_qk.run(Q_sg_dyn, K_sub_dyn, s_coop);
        }

        float s0[8] = {
            s_coop[0], s_coop[1], s_coop[2], s_coop[3],
            s_coop[8], s_coop[9], s_coop[10], s_coop[11]
        };
        float s1[8] = {
            s_coop[4], s_coop[5], s_coop[6], s_coop[7],
            s_coop[12], s_coop[13], s_coop[14], s_coop[15]
        };

        bool interior = !has_mask && (k0 + uint(BN) <= S_kv) &&
                        (!causal || (long(k0 + uint(BN) - 1u) <= sg_min_q + diag_shift));
        float lm0 = -INFINITY, lm1 = -INFINITY;
        if (interior) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                s0[j] *= scale;
                s1[j] *= scale;
                lm0 = (isnan(lm0) || isnan(s0[j])) ? NAN : max(lm0, s0[j]);
                lm1 = (isnan(lm1) || isnan(s1[j])) ? NAN : max(lm1, s1[j]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                uint gk = k0 + sc_x + uint((j & 3) + ((j >> 2) * 16));
                bool oob = (gk >= S_kv);
                bool km = !oob && has_mask && (mask[m_base + gk] == 0);
                bool msk0 = oob || km || (causal && long(gk) > long(qr0) + diag_shift);
                bool msk1 = oob || km || (causal && long(gk) > long(qr1) + diag_shift);
                s0[j] = msk0 ? -INFINITY : (s0[j] * scale);
                s1[j] = msk1 ? -INFINITY : (s1[j] * scale);
                lm0 = (isnan(lm0) || isnan(s0[j])) ? NAN : max(lm0, s0[j]);
                lm1 = (isnan(lm1) || isnan(s1[j])) ? NAN : max(lm1, s1[j]);
            }
        }

        auto smax4 = [](float v) {
            float x1 = simd_shuffle_xor(v, 1u);
            v = (isnan(v) || isnan(x1)) ? NAN : max(v, x1);
            float x8 = simd_shuffle_xor(v, 8u);
            return (isnan(v) || isnan(x8)) ? NAN : max(v, x8);
        };
        float rm0 = smax4(lm0);
        float rm1 = smax4(lm1);

        float a0 = 1.0f, a1 = 1.0f;
        T p0[8], p1[8];
        if (isnan(rm0) || isnan(l0)) {
            m0 = NAN; l0 = NAN; wsum0 = NAN; a0 = NAN;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) p0[j] = T(0.0f);
        } else if (rm0 == -INFINITY) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) p0[j] = T(0.0f);
        } else {
            /* Half-scaled rounded-weight convex combination: prevents V=BF16_MAX/F16_MAX matmul2d
             * overflow while tracking exact rounded weight sum wsum to eliminate weight-rounding bias. */
            float pf0[8];
            float ls0 = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                float pv = (s0[j] == -INFINITY) ? 0.0f : exp2((s0[j] - rm0) * DFM_LOG2E);
                pf0[j] = pv;
                ls0 += pv;
            }
            float rs0 = ls0 + simd_shuffle_xor(ls0, 1u);
            rs0 += simd_shuffle_xor(rs0, 8u);
            float mn0 = (l0 == 0.0f) ? rm0 : max(m0, rm0);
            float l_old0 = (l0 > 0.0f) ? (l0 * exp2((m0 - mn0) * DFM_LOG2E)) : 0.0f;
            float l_cur0 = rs0 * exp2((rm0 - mn0) * DFM_LOG2E);
            float l_new0 = l_old0 + l_cur0;
            float w_cur0;
            if (l_cur0 <= l_old0) {
                w_cur0 = l_cur0 / l_new0;
                a0 = 1.0f - w_cur0;
            } else {
                a0 = l_old0 / l_new0;
                w_cur0 = 1.0f - a0;
            }
            float p_scale0 = (0.5f * w_cur0) / rs0;
            float lw0 = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                T pq = T(pf0[j] * p_scale0);
                p0[j] = pq;
                lw0 += float(pq);
            }
            float rw0 = lw0 + simd_shuffle_xor(lw0, 1u);
            rw0 += simd_shuffle_xor(rw0, 8u);
            wsum0 = fma(wsum0, a0, rw0);
            l0 = l_new0;
            m0 = mn0;
        }

        if (isnan(rm1) || isnan(l1)) {
            m1 = NAN; l1 = NAN; wsum1 = NAN; a1 = NAN;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) p1[j] = T(0.0f);
        } else if (rm1 == -INFINITY) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) p1[j] = T(0.0f);
        } else {
            float pf1[8];
            float ls1 = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                float pv = (s1[j] == -INFINITY) ? 0.0f : exp2((s1[j] - rm1) * DFM_LOG2E);
                pf1[j] = pv;
                ls1 += pv;
            }
            float rs1 = ls1 + simd_shuffle_xor(ls1, 1u);
            rs1 += simd_shuffle_xor(rs1, 8u);
            float mn1 = (l1 == 0.0f) ? rm1 : max(m1, rm1);
            float l_old1 = (l1 > 0.0f) ? (l1 * exp2((m1 - mn1) * DFM_LOG2E)) : 0.0f;
            float l_cur1 = rs1 * exp2((rm1 - mn1) * DFM_LOG2E);
            float l_new1 = l_old1 + l_cur1;
            float w_cur1;
            if (l_cur1 <= l_old1) {
                w_cur1 = l_cur1 / l_new1;
                a1 = 1.0f - w_cur1;
            } else {
                a1 = l_old1 / l_new1;
                w_cur1 = 1.0f - a1;
            }
            float p_scale1 = (0.5f * w_cur1) / rs1;
            float lw1 = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; j++) {
                T pq = T(pf1[j] * p_scale1);
                p1[j] = pq;
                lw1 += float(pq);
            }
            float rw1 = lw1 + simd_shuffle_xor(lw1, 1u);
            rw1 += simd_shuffle_xor(rw1, 8u);
            wsum1 = fma(wsum1, a1, rw1);
            l1 = l_new1;
            m1 = mn1;
        }

        *reinterpret_cast<threadgroup Vec4 *>(sg_p + sc_y * uint(P_STRIDE) + sc_x) =
            Vec4(p0[0], p0[1], p0[2], p0[3]);
        *reinterpret_cast<threadgroup Vec4 *>(sg_p + sc_y * uint(P_STRIDE) + sc_x + 16u) =
            Vec4(p0[4], p0[5], p0[6], p0[7]);
        *reinterpret_cast<threadgroup Vec4 *>(sg_p + (sc_y + 8u) * uint(P_STRIDE) + sc_x) =
            Vec4(p1[0], p1[1], p1[2], p1[3]);
        *reinterpret_cast<threadgroup Vec4 *>(sg_p + (sc_y + 8u) * uint(P_STRIDE) + sc_x + 16u) =
            Vec4(p1[4], p1[5], p1[6], p1[7]);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint blk = 0u; blk < uint(D_BLKS); blk++) {
                uint base = blk * 8u;
                o_coop[base + 0u] *= a0; o_coop[base + 1u] *= a0;
                o_coop[base + 2u] *= a0; o_coop[base + 3u] *= a0;
                o_coop[base + 4u] *= a1; o_coop[base + 5u] *= a1;
                o_coop[base + 6u] *= a1; o_coop[base + 7u] *= a1;
            }
        }
        if (kv_in_bounds) {
            auto V_sub_full = V_dev.template slice<D, BN>(0, int32_t(k0));
            op_pv.run(P_sg, V_sub_full, o_coop);
        } else {
            auto V_sub_dyn = V_dev.template slice<D, dynamic_extent>(0, int32_t(k0));
            op_pv.run(P_sg, V_sub_dyn, o_coop);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv0 = (l0 > 0.0f && isfinite(l0) && wsum0 > 0.0f && isfinite(wsum0)) ? (1.0f / wsum0) : NAN;
    float inv1 = (l1 > 0.0f && isfinite(l1) && wsum1 > 0.0f && isfinite(wsum1)) ? (1.0f / wsum1) : NAN;
    bool aligned_o = ((ulong(O + q_base) & 7ul) == 0ul);
    #pragma clang loop unroll(full)
    for (uint blk = 0u; blk < uint(D_BLKS); blk++) {
        uint c = blk * 16u + sc_x;
        uint base = blk * 8u;
        if (qr0 < S_q) {
            float4 v0 = isnan(inv0) ? float4(NAN)
                : float4(o_coop[base + 0u], o_coop[base + 1u], o_coop[base + 2u], o_coop[base + 3u]) * inv0;
            device T *dst0 = O + q_base + ulong(qr0) * q_row_stride + c;
            if (aligned_o) {
                *reinterpret_cast<device Vec4 *>(dst0) = Vec4(v0);
            } else {
                dst0[0] = T(v0.x); dst0[1] = T(v0.y); dst0[2] = T(v0.z); dst0[3] = T(v0.w);
            }
        }
        if (qr1 < S_q) {
            float4 v1 = isnan(inv1) ? float4(NAN)
                : float4(o_coop[base + 4u], o_coop[base + 5u], o_coop[base + 6u], o_coop[base + 7u]) * inv1;
            device T *dst1 = O + q_base + ulong(qr1) * q_row_stride + c;
            if (aligned_o) {
                *reinterpret_cast<device Vec4 *>(dst1) = Vec4(v1);
            } else {
                dst1[0] = T(v1.x); dst1[1] = T(v1.y); dst1[2] = T(v1.z); dst1[3] = T(v1.w);
            }
        }
    }
}

#define DEFINE_FLASH_PREFILL_REG(NAME, T, D)                                              \
kernel void dfm_m4_flash_prefill_##NAME(                                                  \
    const device T *Q [[buffer(0)]],                                                      \
    const device T *K [[buffer(1)]],                                                      \
    const device T *V [[buffer(2)]],                                                      \
    const device uchar *mask [[buffer(3)]],                                               \
    device T *O [[buffer(4)]],                                                            \
    constant FlashPrefillParams &p [[buffer(5)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup T smem_p[4 * 16 * 40];                                                    \
    dfm_flash_prefill_reg32_impl<T, D>(Q, K, V, mask, O, p, smem_p, tgid, sid, lid);      \
}

#define DEFINE_FLASH_PREFILL_F32(NAME, D, BM, BN, TPB)                                    \
kernel void dfm_m4_flash_prefill_##NAME(                                                  \
    const device float *Q [[buffer(0)]],                                                  \
    const device float *K [[buffer(1)]],                                                  \
    const device float *V [[buffer(2)]],                                                  \
    const device uchar *mask [[buffer(3)]],                                               \
    device float *O [[buffer(4)]],                                                        \
    constant FlashPrefillParams &p [[buffer(5)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    constexpr int _SG_S = 16 * (BN + 4);                                                  \
    constexpr int _SG_P = 16 * (BN + 8);                                                  \
    constexpr int _SG_SL = (_SG_S > _SG_P) ? _SG_S : _SG_P;                               \
    constexpr int _SF = (BM / 16) * _SG_SL;                                               \
    threadgroup float smem_s[_SF];                                                        \
    threadgroup float smem_alpha[BM];                                                     \
    threadgroup float smem_alog2[BM];                                                     \
    threadgroup float smem_mnew[BM];                                                      \
    threadgroup float smem_lnew[BM];                                                      \
    dfm_flash_prefill_nax_f32_impl<D, BM, BN, TPB>(                                       \
        Q, K, V, mask, O, p, smem_s, smem_alpha, smem_alog2, smem_mnew, smem_lnew,        \
        tgid, sid, lid                                                                    \
    );                                                                                    \
}

DEFINE_FLASH_PREFILL_REG(d64_bf16,  bfloat,  64)
DEFINE_FLASH_PREFILL_REG(d128_bf16, bfloat, 128)
DEFINE_FLASH_PREFILL_REG(d64_f16,   half,    64)
DEFINE_FLASH_PREFILL_REG(d128_f16,  half,   128)
DEFINE_FLASH_PREFILL_F32(d64_f32,    64, 64, 32, 128)
DEFINE_FLASH_PREFILL_F32(d128_f32,  128, 64, 32, 128)
