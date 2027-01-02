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

/* =========================================================================
 * D=256 NAX FlashAttention Prefill (4-SG D-Split, Dense Causal & Sparse)
 * Strictly <= 28.0 KB static threadgroup memory (limit 32 KB: 26,624 B BF16, 28,672 B F16).
 * ========================================================================= */

template <typename T>
static inline T dfm_prefill_apply_gate(T val, T g_raw, bool gate_native) {
    if (gate_native) {
        T gs = dfm_sigmoid_native<T>(g_raw);
        return T(float(val) * float(gs));
    }
    float gf = float(g_raw);
    float gs = 1.0f / (1.0f + exp(-gf));
    return T(float(val) * gs);
}

template <typename T>
__attribute__((always_inline)) static inline void dfm_prefill_d256_online_row(
    const thread float s_row[8],
    thread float &m,
    thread float &l,
    thread float &wsum,
    thread float &alpha_out,
    thread T p_out[8]
) {
    float lm = -INFINITY;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++) {
        lm = (isnan(lm) || isnan(s_row[j])) ? NAN : max(lm, s_row[j]);
    }
    float x1 = simd_shuffle_xor(lm, 1u);
    lm = (isnan(lm) || isnan(x1)) ? NAN : max(lm, x1);
    float x8 = simd_shuffle_xor(lm, 8u);
    float rm = (isnan(lm) || isnan(x8)) ? NAN : max(lm, x8);

    alpha_out = 1.0f;
    if (isnan(rm) || isnan(l)) {
        m = NAN; l = NAN; wsum = NAN; alpha_out = NAN;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) p_out[j] = T(0.0f);
    } else if (rm == -INFINITY) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) p_out[j] = T(0.0f);
    } else {
        float pf[8];
        float ls = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            float pv = (s_row[j] == -INFINITY) ? 0.0f : exp2((s_row[j] - rm) * DFM_LOG2E);
            pf[j] = pv;
            ls += pv;
        }
        float rs = ls + simd_shuffle_xor(ls, 1u);
        rs += simd_shuffle_xor(rs, 8u);
        float mn = (l == 0.0f) ? rm : max(m, rm);
        float l_old = (l > 0.0f) ? (l * exp2((m - mn) * DFM_LOG2E)) : 0.0f;
        float l_cur = rs * exp2((rm - mn) * DFM_LOG2E);
        float l_new = l_old + l_cur;
        float w_cur;
        if (l_cur <= l_old) {
            w_cur = l_cur / l_new;
            alpha_out = 1.0f - w_cur;
        } else {
            alpha_out = l_old / l_new;
            w_cur = 1.0f - alpha_out;
        }
        constexpr float k_p_mult = is_same_v<T, half> ? 32768.0f : 0.5f;
        float p_scale = (k_p_mult * w_cur) / rs;
        float lw = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            T pq = T(pf[j] * p_scale);
            p_out[j] = pq;
            lw += float(pq);
        }
        float rw = lw + simd_shuffle_xor(lw, 1u);
        rw += simd_shuffle_xor(rw, 8u);
        wsum = fma(wsum, alpha_out, rw);
        l = l_new;
        m = mn;
    }
}

template <typename T>
__attribute__((always_inline)) static void dfm_flash_prefill_d256_impl(
    const device T *Q,
    const device T *K,
    const device T *V,
    const device uchar *pos_buf,
    const device uchar *sel_or_mask,
    const device T *gate,
    device T *O,
    constant FlashPrefillD256Params &p,
    threadgroup uint4 *sm_raw,
    uint2 tgid,
    uint tid,
    uint sid,
    uint lid
) {
    constexpr int D = 256;
    constexpr int D_SG = 64;
    constexpr int BN = 32;
    constexpr int P_STRIDE = 40;
    constexpr int D_BLKS = D_SG / 16; /* 4 */
    using Vec4 = vec<T, 4>;

    uint B = p.B;
    uint H_q = p.H_q;
    uint H_kv = p.H_kv;
    uint S_q = p.S_q;
    uint C = p.capacity;
    if (S_q == 0u || C == 0u) return;

    float scale = as_type<float>(p.scale_bits);
    uint fl = p.flags;
    bool q_bshd = (fl & (1u << 0)) != 0u;
    bool kv_bshd = (fl & (1u << 1)) != 0u;
    bool causal = (fl & (1u << 2)) != 0u;
    bool has_pos_buf = (fl & (1u << 3)) != 0u;
    bool pos_is_s32 = (fl & (1u << 4)) != 0u;
    bool sparse = (fl & (1u << 5)) != 0u;
    bool has_gate = (fl & (1u << 6)) != 0u;
    bool gate_native = (fl & (1u << 7)) != 0u;
    bool has_mask = (fl & (1u << 8)) != 0u;
    bool mask_batched = (fl & (1u << 9)) != 0u;
    bool zero_on_empty = (fl & (1u << 10)) != 0u;
    bool has_vis_pos = (fl & (1u << 11)) != 0u;

    long base_pos = has_pos_buf
        ? (pos_is_s32 ? long(*reinterpret_cast<const device int *>(pos_buf))
                      : *reinterpret_cast<const device long *>(pos_buf))
        : long(p.pos_static);

    constexpr auto desc_qk = matmul2d_descriptor(
        16, BN, D_SG, false, true, false, matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        16, D_SG, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    uint qid = lid >> 2;
    uint sc_y = (qid & 4u) | ((lid >> 1) & 3u);
    uint sc_x = ((qid & 2u) | (lid & 1u)) << 2;

    if (!sparse) {
        /* Dense causal/full prefill: 1 TG = 16 Q rows x 1 head, 4 SGs split D=256 into 4x64. */
        if (ulong(tgid.y) >= ulong(B) * ulong(H_q)) return;
        uint num_q_tiles = (S_q + 15u) >> 4;
        if (tgid.x >= num_q_tiles) return;
        uint q_tile = causal ? (num_q_tiles - 1u - tgid.x) : tgid.x;
        uint q_blk = q_tile * 16u;
        if (q_blk >= S_q) return;

        uint b = tgid.y / H_q;
        uint hq = tgid.y % H_q;
        uint hkv = hq / (H_q / H_kv);

        ulong q_row_stride = q_bshd ? (ulong(H_q) * ulong(D)) : ulong(D);
        ulong kv_row_stride = kv_bshd ? (ulong(H_kv) * ulong(D)) : ulong(D);
        ulong q_base = q_bshd ? ((ulong(b) * S_q) * q_row_stride + ulong(hq) * ulong(D))
                              : ((ulong(b) * H_q + hq) * S_q * ulong(D));
        ulong kv_base = kv_bshd ? ((ulong(b) * C) * kv_row_stride + ulong(hkv) * ulong(D))
                                : ((ulong(b) * H_kv + hkv) * C * ulong(D));
        ulong m_base = mask_batched ? (ulong(b) * C) : 0ul;

        threadgroup float *smem_s = reinterpret_cast<threadgroup float *>(sm_raw);
        threadgroup T *smem_p = reinterpret_cast<threadgroup T *>(sm_raw + 512);

        uint k_limit = C;
        if (causal) {
            uint max_q = min(S_q - 1u, q_blk + 15u);
            k_limit = dfm_clamp_pos_add(base_pos, ulong(max_q) + 1ul, C);
        } else if (has_pos_buf || has_vis_pos) {
            k_limit = dfm_clamp_pos_add(base_pos, ulong(S_q), C);
        }
        int32_t kv_ext = int32_t(k_limit > 0u ? k_limit : 1u);

        auto Q_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device T *>(Q + q_base), dextents<int32_t, 2>{int32_t(q_row_stride), int32_t(S_q)}
        );
        auto K_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device T *>(K + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), kv_ext}
        );
        auto V_dev = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device T *>(V + kv_base), dextents<int32_t, 2>{int32_t(kv_row_stride), kv_ext}
        );
        auto P_t = tensor<threadgroup T, extents<int32_t, P_STRIDE, 16>, tensor_inline>(
            smem_p, extents<int32_t, P_STRIDE, 16>()
        );

        int32_t d_off = int32_t(sid * uint(D_SG));
        auto Q_sg_dyn = Q_dev.template slice<D_SG, dynamic_extent>(d_off, int32_t(q_blk));
        auto K_proto = K_dev.template slice<D_SG, dynamic_extent>(d_off, 0);
        auto P_sg = P_t.template slice<BN, 16>(0, 0);
        auto V_proto = V_dev.template slice<D_SG, dynamic_extent>(d_off, 0);

        auto s_coop = op_qk.template get_destination_cooperative_tensor<decltype(Q_sg_dyn), decltype(K_proto), float>();
        auto o_coop = op_pv.template get_destination_cooperative_tensor<decltype(P_sg), decltype(V_proto), float>();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < uint(D_BLKS * 8); ++i) o_coop[i] = 0.0f;

        uint qr0 = q_blk + sc_y;
        uint qr1 = qr0 + 8u;
        float m0 = -INFINITY, l0 = 0.0f, wsum0 = 0.0f;
        float m1 = -INFINITY, l1 = 0.0f, wsum1 = 0.0f;
        bool any_valid0 = false, any_valid1 = false;

        bool q_in_bounds = (q_blk + 16u <= S_q);

        for (ulong k0_u = 0ul; k0_u < ulong(k_limit); k0_u += ulong(BN)) {
            uint k0 = uint(k0_u);
            bool kv_in_bounds = (k0_u + ulong(BN) <= ulong(k_limit));
            if (q_in_bounds && kv_in_bounds) {
                auto Q_sg_full = Q_dev.template slice<D_SG, 16>(d_off, int32_t(q_blk));
                auto K_sub_full = K_dev.template slice<D_SG, BN>(d_off, int32_t(k0));
                op_qk.run(Q_sg_full, K_sub_full, s_coop);
            } else {
                auto K_sub_dyn = K_dev.template slice<D_SG, dynamic_extent>(d_off, int32_t(k0));
                op_qk.run(Q_sg_dyn, K_sub_dyn, s_coop);
            }

            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; i++) {
                smem_s[sid * 512u + i * 32u + lid] = s_coop[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s_tot[16];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; i++) {
                uint idx0 = i * 32u + lid;
                s_tot[i] = smem_s[idx0] + smem_s[512u + idx0] + smem_s[1024u + idx0] + smem_s[1536u + idx0];
            }

            float s0[8] = {
                s_tot[0], s_tot[1], s_tot[2], s_tot[3],
                s_tot[8], s_tot[9], s_tot[10], s_tot[11]
            };
            float s1[8] = {
                s_tot[4], s_tot[5], s_tot[6], s_tot[7],
                s_tot[12], s_tot[13], s_tot[14], s_tot[15]
            };

            bool interior = !has_mask && kv_in_bounds &&
                            (!causal || (long(k0_u + ulong(BN) - 1ul) - long(q_blk) <= base_pos));
            if (interior) {
                any_valid0 = true;
                any_valid1 = true;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 8; j++) {
                    s0[j] *= scale;
                    s1[j] *= scale;
                }
            } else {
                uint v0_blk = 0u, v1_blk = 0u;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 8; j++) {
                    ulong gk_u = k0_u + ulong(sc_x) + ulong((j & 3) + ((j >> 2) * 16));
                    bool oob = (gk_u >= ulong(k_limit));
                    bool km = !oob && has_mask && (sel_or_mask[m_base + gk_u] == 0u);
                    bool msk0 = oob || km || (causal && (long(gk_u) - long(qr0) > base_pos));
                    bool msk1 = oob || km || (causal && (long(gk_u) - long(qr1) > base_pos));
                    if (!msk0) v0_blk = 1u;
                    if (!msk1) v1_blk = 1u;
                    s0[j] = msk0 ? -INFINITY : (s0[j] * scale);
                    s1[j] = msk1 ? -INFINITY : (s1[j] * scale);
                }
                v0_blk |= simd_shuffle_xor(v0_blk, 1u);
                v0_blk |= simd_shuffle_xor(v0_blk, 8u);
                v1_blk |= simd_shuffle_xor(v1_blk, 1u);
                v1_blk |= simd_shuffle_xor(v1_blk, 8u);
                if (v0_blk != 0u) any_valid0 = true;
                if (v1_blk != 0u) any_valid1 = true;
            }

            float wsum0_prev = wsum0, wsum1_prev = wsum1;
            float a0, a1;
            T p0[8], p1[8];
            dfm_prefill_d256_online_row<T>(s0, m0, l0, wsum0, a0, p0);
            dfm_prefill_d256_online_row<T>(s1, m1, l1, wsum1, a1, p1);

            if (sid == 0u) {
                *reinterpret_cast<threadgroup Vec4 *>(smem_p + sc_y * uint(P_STRIDE) + sc_x) =
                    Vec4(p0[0], p0[1], p0[2], p0[3]);
                *reinterpret_cast<threadgroup Vec4 *>(smem_p + sc_y * uint(P_STRIDE) + sc_x + 16u) =
                    Vec4(p0[4], p0[5], p0[6], p0[7]);
                *reinterpret_cast<threadgroup Vec4 *>(smem_p + (sc_y + 8u) * uint(P_STRIDE) + sc_x) =
                    Vec4(p1[0], p1[1], p1[2], p1[3]);
                *reinterpret_cast<threadgroup Vec4 *>(smem_p + (sc_y + 8u) * uint(P_STRIDE) + sc_x + 16u) =
                    Vec4(p1[4], p1[5], p1[6], p1[7]);
            }
            uint k_cnt = (k0_u < ulong(k_limit)) ? uint(min(ulong(BN), ulong(k_limit) - k0_u)) : 0u;
            bool scan_v = !interior || is_same_v<T, half>;
            if (scan_v) {
                uint my_bad = 0u;
                constexpr uint exp_lo = is_same_v<T, half> ? 0x7C00u : 0x7F80u;
                constexpr uint exp_hi = exp_lo << 16;
                if (((ulong(V + kv_base) & 15ul) == 0ul) && ((kv_row_stride & 7ul) == 0ul)) {
                    uint total_v8 = k_cnt * 32u;
                    for (uint idx = sid * 32u + lid; idx < total_v8; idx += 128u) {
                        uint ki = idx >> 5;
                        uint c = (idx & 31u) << 3;
                        uint4 w = *reinterpret_cast<const device uint4 *>(
                            V + kv_base + (k0_u + ulong(ki)) * kv_row_stride + ulong(c)
                        );
                        if (((w.x & exp_lo) == exp_lo) || ((w.x & exp_hi) == exp_hi) ||
                            ((w.y & exp_lo) == exp_lo) || ((w.y & exp_hi) == exp_hi) ||
                            ((w.z & exp_lo) == exp_lo) || ((w.z & exp_hi) == exp_hi) ||
                            ((w.w & exp_lo) == exp_lo) || ((w.w & exp_hi) == exp_hi)) {
                            my_bad = 1u;
                        }
                    }
                } else {
                    uint total_v = k_cnt * 256u;
                    for (uint idx = sid * 32u + lid; idx < total_v; idx += 128u) {
                        uint ki = idx >> 8;
                        uint c = idx & 255u;
                        ushort bits = as_type<ushort>(
                            V[kv_base + (k0_u + ulong(ki)) * kv_row_stride + ulong(c)]
                        );
                        if ((uint(bits) & exp_lo) == exp_lo) my_bad = 1u;
                    }
                }
                my_bad = simd_or(my_bad);
                if (lid == 0u) {
                    reinterpret_cast<threadgroup uint *>(sm_raw + 600)[sid] = my_bad;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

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
            bool v_bad = false;
            if (scan_v) {
                threadgroup const uint *sm_v_bad = reinterpret_cast<threadgroup const uint *>(sm_raw + 600);
                v_bad = ((sm_v_bad[0] | sm_v_bad[1] | sm_v_bad[2] | sm_v_bad[3]) != 0u);
            }
            if (!v_bad) {
                if (kv_in_bounds) {
                    auto V_sub_full = V_dev.template slice<D_SG, BN>(d_off, int32_t(k0));
                    op_pv.run(P_sg, V_sub_full, o_coop);
                } else {
                    auto V_sub_dyn = V_dev.template slice<D_SG, dynamic_extent>(d_off, int32_t(k0));
                    op_pv.run(P_sg, V_sub_dyn, o_coop);
                }
            } else {
                /* Non-finite V tile: reconstruct exact F32 softmax weights from untouched smem_s
                 * so low-weight positive probabilities never underflow to 0.0h before multiplying Inf. */
                threadgroup float *smem_pf = reinterpret_cast<threadgroup float *>(sm_raw + 608);
                if (sid == 0u) {
                    constexpr float k_p_mult = is_same_v<T, half> ? 32768.0f : 0.5f;
                    float inv_l0 = (l0 > 0.0f && isfinite(l0)) ? (k_p_mult / l0) : 0.0f;
                    float inv_l1 = (l1 > 0.0f && isfinite(l1)) ? (k_p_mult / l1) : 0.0f;
                    float st_fb[16];
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 16u; i++) {
                        uint idx0 = i * 32u + lid;
                        st_fb[i] = smem_s[idx0] + smem_s[512u + idx0] + smem_s[1024u + idx0] + smem_s[1536u + idx0];
                    }
                    float s0_fb[8] = {
                        st_fb[0], st_fb[1], st_fb[2], st_fb[3],
                        st_fb[8], st_fb[9], st_fb[10], st_fb[11]
                    };
                    float s1_fb[8] = {
                        st_fb[4], st_fb[5], st_fb[6], st_fb[7],
                        st_fb[12], st_fb[13], st_fb[14], st_fb[15]
                    };
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 8; j++) {
                        uint col = sc_x + uint((j & 3) + ((j >> 2) * 16));
                        ulong gk_u = k0_u + ulong(col);
                        bool oob = (gk_u >= ulong(k_limit));
                        bool km = !oob && has_mask && (sel_or_mask[m_base + gk_u] == 0u);
                        bool msk0 = oob || km || (causal && (long(gk_u) - long(qr0) > base_pos));
                        bool msk1 = oob || km || (causal && (long(gk_u) - long(qr1) > base_pos));
                        float sv0 = msk0 ? -INFINITY : (s0_fb[j] * scale);
                        float sv1 = msk1 ? -INFINITY : (s1_fb[j] * scale);
                        smem_pf[sc_y * 32u + col] =
                            (sv0 == -INFINITY) ? 0.0f : (exp2((sv0 - m0) * DFM_LOG2E) * inv_l0);
                        smem_pf[(sc_y + 8u) * 32u + col] =
                            (sv1 == -INFINITY) ? 0.0f : (exp2((sv1 - m1) * DFM_LOG2E) * inv_l1);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float rw0_f = 0.0f, rw1_f = 0.0f;
                for (uint ki = 0u; ki < k_cnt; ki++) {
                    ulong gk_u = k0_u + ulong(ki);
                    if (has_mask && sel_or_mask[m_base + gk_u] == 0u) continue;
                    bool v0 = (qr0 < S_q) && (!causal || (long(gk_u) - long(qr0) <= base_pos));
                    bool v1 = (qr1 < S_q) && (!causal || (long(gk_u) - long(qr1) <= base_pos));
                    if (!v0 && !v1) continue;
                    float pv0 = v0 ? smem_pf[sc_y * 32u + ki] : 0.0f;
                    float pv1 = v1 ? smem_pf[(sc_y + 8u) * 32u + ki] : 0.0f;
                    rw0_f += pv0;
                    rw1_f += pv1;
                    ulong v_row_base = kv_base + gk_u * kv_row_stride;
                    #pragma clang loop unroll(full)
                    for (uint blk = 0u; blk < uint(D_BLKS); blk++) {
                        uint c = uint(d_off) + blk * 16u + sc_x;
                        uint base = blk * 8u;
                        float4 vv = float4(
                            float(V[v_row_base + ulong(c + 0u)]),
                            float(V[v_row_base + ulong(c + 1u)]),
                            float(V[v_row_base + ulong(c + 2u)]),
                            float(V[v_row_base + ulong(c + 3u)])
                        );
                        if (v0) {
                            o_coop[base + 0u] = fma(pv0, vv.x, o_coop[base + 0u]);
                            o_coop[base + 1u] = fma(pv0, vv.y, o_coop[base + 1u]);
                            o_coop[base + 2u] = fma(pv0, vv.z, o_coop[base + 2u]);
                            o_coop[base + 3u] = fma(pv0, vv.w, o_coop[base + 3u]);
                        }
                        if (v1) {
                            o_coop[base + 4u] = fma(pv1, vv.x, o_coop[base + 4u]);
                            o_coop[base + 5u] = fma(pv1, vv.y, o_coop[base + 5u]);
                            o_coop[base + 6u] = fma(pv1, vv.z, o_coop[base + 6u]);
                            o_coop[base + 7u] = fma(pv1, vv.w, o_coop[base + 7u]);
                        }
                    }
                }
                if (!isnan(wsum0)) wsum0 = fma(wsum0_prev, a0, rw0_f);
                if (!isnan(wsum1)) wsum1 = fma(wsum1_prev, a1, rw1_f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        bool ok0 = (l0 > 0.0f && isfinite(l0) && wsum0 > 0.0f && isfinite(wsum0));
        bool ok1 = (l1 > 0.0f && isfinite(l1) && wsum1 > 0.0f && isfinite(wsum1));
        bool nan0 = isnan(l0) || isnan(wsum0) || (!ok0 && any_valid0);
        bool nan1 = isnan(l1) || isnan(wsum1) || (!ok1 && any_valid1);
        float inv0 = ok0 ? (1.0f / wsum0) : 0.0f;
        float inv1 = ok1 ? (1.0f / wsum1) : 0.0f;
        float empty_v = zero_on_empty ? 0.0f : NAN;

        #pragma clang loop unroll(full)
        for (uint blk = 0u; blk < uint(D_BLKS); blk++) {
            uint c = uint(d_off) + blk * 16u + sc_x;
            uint base = blk * 8u;
            if (qr0 < S_q) {
                float4 fv = nan0 ? float4(NAN) : (ok0
                    ? float4(o_coop[base + 0u], o_coop[base + 1u], o_coop[base + 2u], o_coop[base + 3u]) * inv0
                    : float4(empty_v));
                ulong off0 = q_base + ulong(qr0) * q_row_stride + ulong(c);
                device T *dst0 = O + off0;
                if (has_gate) {
                    const device T *g0 = gate + off0;
                    dst0[0] = dfm_prefill_apply_gate<T>(T(fv.x), g0[0], gate_native);
                    dst0[1] = dfm_prefill_apply_gate<T>(T(fv.y), g0[1], gate_native);
                    dst0[2] = dfm_prefill_apply_gate<T>(T(fv.z), g0[2], gate_native);
                    dst0[3] = dfm_prefill_apply_gate<T>(T(fv.w), g0[3], gate_native);
                } else {
                    dst0[0] = T(fv.x); dst0[1] = T(fv.y); dst0[2] = T(fv.z); dst0[3] = T(fv.w);
                }
            }
            if (qr1 < S_q) {
                float4 fv = nan1 ? float4(NAN) : (ok1
                    ? float4(o_coop[base + 4u], o_coop[base + 5u], o_coop[base + 6u], o_coop[base + 7u]) * inv1
                    : float4(empty_v));
                ulong off1 = q_base + ulong(qr1) * q_row_stride + ulong(c);
                device T *dst1 = O + off1;
                if (has_gate) {
                    const device T *g1 = gate + off1;
                    dst1[0] = dfm_prefill_apply_gate<T>(T(fv.x), g1[0], gate_native);
                    dst1[1] = dfm_prefill_apply_gate<T>(T(fv.y), g1[1], gate_native);
                    dst1[2] = dfm_prefill_apply_gate<T>(T(fv.z), g1[2], gate_native);
                    dst1[3] = dfm_prefill_apply_gate<T>(T(fv.w), g1[3], gate_native);
                } else {
                    dst1[0] = T(fv.x); dst1[1] = T(fv.y); dst1[2] = T(fv.z); dst1[3] = T(fv.w);
                }
            }
        }
        return;
    }

    /* Sparse GQA-packed NAX prefill: 1 TG = (b, sq, hkv), rows = G <= 16 heads, 4 SGs split D=256. */
    uint sq = tgid.x;
    uint bh_kv = tgid.y;
    if (sq >= S_q || ulong(bh_kv) >= ulong(B) * ulong(H_kv)) return;
    uint b = bh_kv / H_kv;
    uint hkv = bh_kv % H_kv;
    uint G = H_q / H_kv;

    uint vis = C;
    if (causal) {
        vis = dfm_clamp_pos_add(base_pos, ulong(sq) + 1ul, C);
    } else if (has_pos_buf || has_vis_pos) {
        vis = dfm_clamp_pos_add(base_pos, ulong(S_q), C);
    }

    /* Static SMEM layout inside sm_raw[1664] (BF16: 26,624 B) / sm_raw[1792] (F16: 28,672 B <= 32,768 B):
     *   [0..511]     uint4: smem_q     [16 * 256] T     (8,192 B)
     *   [512..1535]  uint4: smem_kv    [32 * 256] T    (16,384 B) / union smem_s [4 * 512] float (8,192 B)
     *   [1536..1615] uint4: smem_p     [16 * 40]  T     (1,280 B)
     *   [1616..1623] uint4: sm_kp      [32]       u32     (128 B)
     *   [1624..1631] uint4: sm_ok      [32]       u32     (128 B)
     *   [1632]       uint4: sm_any     [4]        u32      (16 B)
     *   [1664..1791] uint4: smem_pf_sp [16 * 32]  float (2,048 B, F16 only) */
    threadgroup T *smem_q = reinterpret_cast<threadgroup T *>(sm_raw);
    threadgroup T *smem_kv = reinterpret_cast<threadgroup T *>(sm_raw + 512);
    threadgroup float *smem_s = reinterpret_cast<threadgroup float *>(sm_raw + 512);
    threadgroup T *smem_p = reinterpret_cast<threadgroup T *>(sm_raw + 1536);
    threadgroup uint *sm_kp = reinterpret_cast<threadgroup uint *>(sm_raw + 1616);
    threadgroup uint *sm_ok = reinterpret_cast<threadgroup uint *>(sm_raw + 1624);
    threadgroup uint *sm_any = reinterpret_cast<threadgroup uint *>(sm_raw + 1632);

    /* Load G query heads into smem_q[16, 256], zero-padding rows G..15. */
    for (uint idx = tid; idx < 16u * 256u; idx += 128u) {
        uint g = idx >> 8;
        uint d = idx & 255u;
        if (g < G) {
            uint hq = hkv * G + g;
            ulong q_off = q_bshd ? (((ulong(b) * S_q + sq) * H_q + hq) * ulong(D) + d)
                                 : (((ulong(b) * H_q + hq) * S_q + sq) * ulong(D) + d);
            smem_q[idx] = Q[q_off];
        } else {
            smem_q[idx] = T(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong kv_stride = kv_bshd ? (ulong(H_kv) * ulong(D)) : ulong(D);
    ulong kv_base = kv_bshd ? ((ulong(b) * C * H_kv + hkv) * ulong(D))
                            : ((ulong(b) * H_kv + hkv) * C * ulong(D));
    const device uint *sel_u32 = reinterpret_cast<const device uint *>(sel_or_mask);
    ulong sel_base = (ulong(b) * S_q + sq) * ulong(p.sel_len);

    auto Q_t = tensor<threadgroup T, extents<int32_t, 256, 16>, tensor_inline>(
        smem_q, extents<int32_t, 256, 16>()
    );
    auto KV_t = tensor<threadgroup T, extents<int32_t, 256, BN>, tensor_inline>(
        smem_kv, extents<int32_t, 256, BN>()
    );
    auto P_t = tensor<threadgroup T, extents<int32_t, P_STRIDE, 16>, tensor_inline>(
        smem_p, extents<int32_t, P_STRIDE, 16>()
    );

    int32_t d_off = int32_t(sid * uint(D_SG));
    auto Q_sg = Q_t.template slice<D_SG, 16>(d_off, 0);
    auto KV_sg = KV_t.template slice<D_SG, BN>(d_off, 0);
    auto P_sg = P_t.template slice<BN, 16>(0, 0);

    auto s_coop = op_qk.template get_destination_cooperative_tensor<decltype(Q_sg), decltype(KV_sg), float>();
    auto o_coop = op_pv.template get_destination_cooperative_tensor<decltype(P_sg), decltype(KV_sg), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < uint(D_BLKS * 8); ++i) o_coop[i] = 0.0f;

    float m0 = -INFINITY, l0 = 0.0f, wsum0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f, wsum1 = 0.0f;
    bool has_acc = false;

    uint g_row = tid >> 2;        /* 0..31 */
    uint g_col0 = (tid & 3u) * 64u; /* 0, 64, 128, 192 */

    for (ulong k0 = 0ul; k0 < ulong(p.sel_len); k0 += ulong(BN)) {
        if (sid == 0u) {
            ulong item = k0 + ulong(lid);
            bool ok = false;
            uint kp = 0u;
            if (item < ulong(p.sel_len)) {
                uint raw = sel_u32[sel_base + item];
                ok = (raw != 0xFFFFFFFFu) && (raw < vis) && (raw < C);
                kp = ok ? raw : 0u;
            }
            sm_kp[lid] = kp;
            sm_ok[lid] = ok ? 1u : 0u;
            bool any_ok = simd_any(ok);
            if (lid == 0u) sm_any[0] = any_ok ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_ok_tg = sm_any[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_ok_tg == 0u) continue;

        /* Gather 32x256 K rows (4 threads per row, contiguous 64-elem slice). */
        {
            threadgroup T *dst = smem_kv + g_row * 256u + g_col0;
            if (sm_ok[g_row] != 0u) {
                const device T *src = K + kv_base + ulong(sm_kp[g_row]) * kv_stride + ulong(g_col0);
                for (uint c = 0u; c < 64u; c++) dst[c] = src[c];
            } else {
                for (uint c = 0u; c < 64u; c++) dst[c] = T(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Q @ K^T via 4-SG parallel NAX matmul2d(16, 32, 64). */
        op_qk.run(Q_sg, KV_sg, s_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* K in smem_kv is now dead; sum s_coop across 4 SGs via union smem_s. */
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; i++) {
            smem_s[sid * 512u + i * 32u + lid] = s_coop[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_tot[16];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; i++) {
            uint idx0 = i * 32u + lid;
            s_tot[i] = smem_s[idx0] + smem_s[512u + idx0] + smem_s[1024u + idx0] + smem_s[1536u + idx0];
        }

        float s0[8] = {
            s_tot[0], s_tot[1], s_tot[2], s_tot[3],
            s_tot[8], s_tot[9], s_tot[10], s_tot[11]
        };
        float s1[8] = {
            s_tot[4], s_tot[5], s_tot[6], s_tot[7],
            s_tot[12], s_tot[13], s_tot[14], s_tot[15]
        };
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++) {
            uint col = sc_x + uint((j & 3) + ((j >> 2) * 16));
            bool ok = (sm_ok[col] != 0u);
            s0[j] = ok ? (s0[j] * scale) : -INFINITY;
            s1[j] = ok ? (s1[j] * scale) : -INFINITY;
        }

        float wsum0_prev = wsum0, wsum1_prev = wsum1;
        float a0, a1;
        T p0[8], p1[8];
        dfm_prefill_d256_online_row<T>(s0, m0, l0, wsum0, a0, p0);
        dfm_prefill_d256_online_row<T>(s1, m1, l1, wsum1, a1, p1);

        if (sid == 0u) {
            *reinterpret_cast<threadgroup Vec4 *>(smem_p + sc_y * uint(P_STRIDE) + sc_x) =
                Vec4(p0[0], p0[1], p0[2], p0[3]);
            *reinterpret_cast<threadgroup Vec4 *>(smem_p + sc_y * uint(P_STRIDE) + sc_x + 16u) =
                Vec4(p0[4], p0[5], p0[6], p0[7]);
            *reinterpret_cast<threadgroup Vec4 *>(smem_p + (sc_y + 8u) * uint(P_STRIDE) + sc_x) =
                Vec4(p1[0], p1[1], p1[2], p1[3]);
            *reinterpret_cast<threadgroup Vec4 *>(smem_p + (sc_y + 8u) * uint(P_STRIDE) + sc_x + 16u) =
                Vec4(p1[4], p1[5], p1[6], p1[7]);
            if constexpr (is_same_v<T, half>) {
                threadgroup float *smem_pf_sp = reinterpret_cast<threadgroup float *>(sm_raw + 1664);
                float inv_l0 = (l0 > 0.0f && isfinite(l0)) ? (32768.0f / l0) : 0.0f;
                float inv_l1 = (l1 > 0.0f && isfinite(l1)) ? (32768.0f / l1) : 0.0f;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 8; j++) {
                    uint col = sc_x + uint((j & 3) + ((j >> 2) * 16));
                    smem_pf_sp[sc_y * 32u + col] =
                        (s0[j] == -INFINITY) ? 0.0f : (exp2((s0[j] - m0) * DFM_LOG2E) * inv_l0);
                    smem_pf_sp[(sc_y + 8u) * 32u + col] =
                        (s1[j] == -INFINITY) ? 0.0f : (exp2((s1[j] - m1) * DFM_LOG2E) * inv_l1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Gather 32x256 V rows into smem_kv (smem_s is now dead). */
        uint sp_my_bad = 0u;
        {
            threadgroup T *dst = smem_kv + g_row * 256u + g_col0;
            if (sm_ok[g_row] != 0u) {
                const device T *src = V + kv_base + ulong(sm_kp[g_row]) * kv_stride + ulong(g_col0);
                for (uint c = 0u; c < 64u; c++) {
                    T vv = src[c];
                    if constexpr (is_same_v<T, half>) {
                        if ((uint(as_type<ushort>(vv)) & 0x7C00u) == 0x7C00u) sp_my_bad = 1u;
                    }
                    dst[c] = vv;
                }
            } else {
                for (uint c = 0u; c < 64u; c++) dst[c] = T(0.0f);
            }
        }
        if constexpr (is_same_v<T, half>) {
            sp_my_bad = simd_or(sp_my_bad);
            if (lid == 0u) sm_any[sid] = sp_my_bad;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_acc) {
            #pragma clang loop unroll(full)
            for (uint blk = 0u; blk < uint(D_BLKS); blk++) {
                uint base = blk * 8u;
                o_coop[base + 0u] *= a0; o_coop[base + 1u] *= a0;
                o_coop[base + 2u] *= a0; o_coop[base + 3u] *= a0;
                o_coop[base + 4u] *= a1; o_coop[base + 5u] *= a1;
                o_coop[base + 6u] *= a1; o_coop[base + 7u] *= a1;
            }
        }
        bool sp_v_bad = false;
        if constexpr (is_same_v<T, half>) {
            sp_v_bad = ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0u);
        }
        if (!sp_v_bad) {
            op_pv.run(P_sg, KV_sg, o_coop);
        } else {
            threadgroup const float *smem_pf_sp = reinterpret_cast<threadgroup const float *>(sm_raw + 1664);
            float rw0_f = 0.0f, rw1_f = 0.0f;
            for (uint ki = 0u; ki < uint(BN); ki++) {
                if (sm_ok[ki] == 0u) continue;
                float pv0 = (sc_y < G) ? smem_pf_sp[sc_y * 32u + ki] : 0.0f;
                float pv1 = (sc_y + 8u < G) ? smem_pf_sp[(sc_y + 8u) * 32u + ki] : 0.0f;
                rw0_f += pv0;
                rw1_f += pv1;
                const threadgroup T *vrow = smem_kv + ki * 256u;
                #pragma clang loop unroll(full)
                for (uint blk = 0u; blk < uint(D_BLKS); blk++) {
                    uint c = uint(d_off) + blk * 16u + sc_x;
                    uint base = blk * 8u;
                    float4 vv = float4(float(vrow[c + 0u]), float(vrow[c + 1u]), float(vrow[c + 2u]), float(vrow[c + 3u]));
                    if (sc_y < G) {
                        o_coop[base + 0u] = fma(pv0, vv.x, o_coop[base + 0u]);
                        o_coop[base + 1u] = fma(pv0, vv.y, o_coop[base + 1u]);
                        o_coop[base + 2u] = fma(pv0, vv.z, o_coop[base + 2u]);
                        o_coop[base + 3u] = fma(pv0, vv.w, o_coop[base + 3u]);
                    }
                    if (sc_y + 8u < G) {
                        o_coop[base + 4u] = fma(pv1, vv.x, o_coop[base + 4u]);
                        o_coop[base + 5u] = fma(pv1, vv.y, o_coop[base + 5u]);
                        o_coop[base + 6u] = fma(pv1, vv.z, o_coop[base + 6u]);
                        o_coop[base + 7u] = fma(pv1, vv.w, o_coop[base + 7u]);
                    }
                }
            }
            if (!isnan(wsum0)) wsum0 = fma(wsum0_prev, a0, rw0_f);
            if (!isnan(wsum1)) wsum1 = fma(wsum1_prev, a1, rw1_f);
        }
        has_acc = true;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool ok0 = (l0 > 0.0f && isfinite(l0) && wsum0 > 0.0f && isfinite(wsum0));
    bool ok1 = (l1 > 0.0f && isfinite(l1) && wsum1 > 0.0f && isfinite(wsum1));
    bool nan0 = isnan(l0) || isnan(wsum0) || (!ok0 && has_acc);
    bool nan1 = isnan(l1) || isnan(wsum1) || (!ok1 && has_acc);
    float inv0 = ok0 ? (1.0f / wsum0) : 0.0f;
    float inv1 = ok1 ? (1.0f / wsum1) : 0.0f;
    float empty_v = zero_on_empty ? 0.0f : NAN;

    uint g0_idx = sc_y;
    uint g1_idx = sc_y + 8u;
    #pragma clang loop unroll(full)
    for (uint blk = 0u; blk < uint(D_BLKS); blk++) {
        uint c = uint(d_off) + blk * 16u + sc_x;
        uint base = blk * 8u;
        if (g0_idx < G) {
            uint hq0 = hkv * G + g0_idx;
            ulong off0 = q_bshd ? (((ulong(b) * S_q + sq) * H_q + hq0) * ulong(D) + ulong(c))
                                : (((ulong(b) * H_q + hq0) * S_q + sq) * ulong(D) + ulong(c));
            float4 fv = nan0 ? float4(NAN) : (ok0
                ? float4(o_coop[base + 0u], o_coop[base + 1u], o_coop[base + 2u], o_coop[base + 3u]) * inv0
                : float4(empty_v));
            device T *dst0 = O + off0;
            if (has_gate) {
                const device T *gp0 = gate + off0;
                dst0[0] = dfm_prefill_apply_gate<T>(T(fv.x), gp0[0], gate_native);
                dst0[1] = dfm_prefill_apply_gate<T>(T(fv.y), gp0[1], gate_native);
                dst0[2] = dfm_prefill_apply_gate<T>(T(fv.z), gp0[2], gate_native);
                dst0[3] = dfm_prefill_apply_gate<T>(T(fv.w), gp0[3], gate_native);
            } else {
                dst0[0] = T(fv.x); dst0[1] = T(fv.y); dst0[2] = T(fv.z); dst0[3] = T(fv.w);
            }
        }
        if (g1_idx < G) {
            uint hq1 = hkv * G + g1_idx;
            ulong off1 = q_bshd ? (((ulong(b) * S_q + sq) * H_q + hq1) * ulong(D) + ulong(c))
                                : (((ulong(b) * H_q + hq1) * S_q + sq) * ulong(D) + ulong(c));
            float4 fv = nan1 ? float4(NAN) : (ok1
                ? float4(o_coop[base + 4u], o_coop[base + 5u], o_coop[base + 6u], o_coop[base + 7u]) * inv1
                : float4(empty_v));
            device T *dst1 = O + off1;
            if (has_gate) {
                const device T *gp1 = gate + off1;
                dst1[0] = dfm_prefill_apply_gate<T>(T(fv.x), gp1[0], gate_native);
                dst1[1] = dfm_prefill_apply_gate<T>(T(fv.y), gp1[1], gate_native);
                dst1[2] = dfm_prefill_apply_gate<T>(T(fv.z), gp1[2], gate_native);
                dst1[3] = dfm_prefill_apply_gate<T>(T(fv.w), gp1[3], gate_native);
            } else {
                dst1[0] = T(fv.x); dst1[1] = T(fv.y); dst1[2] = T(fv.z); dst1[3] = T(fv.w);
            }
        }
    }
}

#define DEFINE_FLASH_PREFILL_D256(SFX, T)                                                 \
kernel void dfm_m4_flash_prefill_d256_##SFX(                                              \
    const device T *Q [[buffer(0)]],                                                      \
    const device T *K [[buffer(1)]],                                                      \
    const device T *V [[buffer(2)]],                                                      \
    const device uchar *pos_buf [[buffer(3)]],                                            \
    const device uchar *sel_or_mask [[buffer(4)]],                                        \
    const device T *gate [[buffer(5)]],                                                   \
    device T *O [[buffer(6)]],                                                            \
    constant FlashPrefillD256Params &p [[buffer(7)]],                                     \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                             \
    uint sid [[simdgroup_index_in_threadgroup]],                                          \
    uint lid [[thread_index_in_simdgroup]]                                                \
) {                                                                                       \
    threadgroup uint4 sm_raw[is_same_v<T, half> ? 1792 : 1664];                           \
    dfm_flash_prefill_d256_impl<T>(                                                       \
        Q, K, V, pos_buf, sel_or_mask, gate, O, p, sm_raw, tgid, tid, sid, lid            \
    );                                                                                    \
}

DEFINE_FLASH_PREFILL_D256(bf16, bfloat)
DEFINE_FLASH_PREFILL_D256(f16,  half)
