#ifndef DFM_M4_COMMON_H
#define DFM_M4_COMMON_H

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;


static constant float DFM_LOG2E = 1.44269504088896340736f;

/* =========================================================================
 * POD Parameter Structs (<= 128 bytes each, bound at buffer(nargs))
 * ========================================================================= */

struct QmmParams {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint has_bias;
    uint epilogue;   /* 0: none, 1: separate residual, 2: in-place residual */
    uint pad0;
    uint pad1;
};

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint epilogue;
    uint batch_count;
    uint a_batch_stride;
    uint b_batch_stride;
    uint out_batch_stride;
};

struct GemmV2Params {
    uint M;
    uint N;
    uint K;
    uint out_dtype;        /* 0: bf16, 1: f16, 2: f32, 3: s32 */
    uint epilogue;         /* 0: none, 1: separate residual, 2: in-place residual */
    uint batch_count;
    uint a_batch_stride;
    uint b_batch_stride;
    uint out_batch_stride;
    uint persist_tgs;      /* 0 for non-persistent; 1..persistent_tg_128 for persistent */
    uint pad0;
    uint pad1;
};

struct RmsNormParams {
    uint rows;
    uint cols;
    uint has_gamma;
    uint cast_before_gamma;
    uint eps_bits;
    uint denom_bits;
    uint gamma_shift_bits;
    uint round_shift;
};

struct QkvPostParams {
    uint half_d;
    uint q_rows;
    uint kv_rows;
    uint flags; /* bit0:q_norm, bit1:k_norm, bit2:q_gam, bit3:k_gam, bit4:q_cbg, bit5:k_cbg,
                   bit6:cs_full, bit7:cos_last_unit, bit8:sin_last_unit, bit9:has_k_slice,
                   bit10:has_v_slice, bit11:has_dyn_start, bit12:dyn_is_s32 */
    uint q_slice_stride;
    uint q_slice_off;
    uint q_slice_heads;
    uint k_slice_stride;
    uint k_slice_off;
    uint k_slice_heads;
    uint v_slice_stride;
    uint v_slice_off;
    uint v_slice_heads;
    uint q_norm_eps_bits;
    uint q_norm_inv_denom_bits;
    uint k_norm_eps_bits;
    uint k_norm_inv_denom_bits;
    uint S;
    uint H_q;
    uint H_kv;
    uint cos_sb;
    uint cos_ss;
    uint cos_sh;
    uint sin_sb;
    uint sin_ss;
    uint sin_sh;
    ulong static_tbase;
    ulong dyn_stride;
    uint dyn_max_start;
    uint k_seq_dim;
};

struct FlashDecodeParams {
    uint B;
    uint H_q;
    uint H_kv;
    uint S_q;
    uint S_kv;
    uint D;
    uint num_splits;
    uint scale_bits;
    uint flags; /* bit0:bshd, bit1:has_mask, bit2:mask_batched, bit3:causal */
    uint pad0;
    uint pad1;
    uint pad2;
};

struct FlashPrefillParams {
    uint B;
    uint H_q;
    uint H_kv;
    uint S_q;
    uint S_kv;
    uint scale_bits;
    uint flags; /* bit0:bshd, bit1:causal, bit2:has_mask, bit3:mask_batched */
    uint pad0;
};

struct SplitSwigluParams {
    uint rows;
    uint src_last;
    uint dst_last;
    uint gate_off;
    uint up_off;
    uint flags; /* bit0: silu_on_up */
    uint pad0;
    uint pad1;
};

struct QuantDequantParams {
    uint rows;
    uint k_in;
    uint bits;       /* 4 or 8 */
    uint group_size; /* 32, 64, 128 */
    uint has_bias;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct Gather1DParams {
    uint num_indices;
    uint row_bytes;
    uint table_rows;
    uint idx_is_s32;
};

struct CopyBytesParams {
    ulong nbytes;
};

struct SliceNdParams {
    uint ndim;
    uint elem_bytes;
    uint total_elems;
    uint pad0;
    uint out_shape[6];
    uint in_strides[6];
    uint starts[6];
};

struct PutSliceNdParams {
    uint ndim;
    uint elem_bytes;
    uint total_elems;
    uint dyn_axis; /* 0xFF if none */
    uint dyn_max;
    uint dyn_is_s32;
    uint src_shape[6];
    uint dst_strides[6];
    uint starts[6];
};

struct IotaParams {
    uint total_elems;
    uint axis_len;
    uint inner_stride;
    uint pad0;
};

struct IotaMaskParams {
    uint total_elems;
    uint axis_len;
    uint inner_stride;
    uint cmp_op; /* 0: <=, 1: < */
    uint pos_is_s32;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ElemBinaryParams {
    uint total_elems;
    uint op; /* 0:add, 1:sub, 2:mul, 3:div, 4:max, 5:min */
    uint a_is_scalar;
    uint b_is_scalar;
    uint scalar_b_bits;
    uint flags; /* bit0: b_is_const_scalar */
    uint pad0;
    uint pad1;
};

struct ElemUnaryParams {
    uint total_elems;
    uint op; /* 0:copy, 1:neg, 2:silu, 3:sigmoid, 4:exp, 5:rsqrt, 6:relu, 7:gelu_tanh, 8:abs, 9:sqrt */
    uint pad0;
    uint pad1;
};

struct CastParams {
    uint total_elems;
    uint src_code; /* 0:bf16, 1:f16, 2:f32, 3:s32, 4:s64, 5:u8, 6:u32 */
    uint dst_code;
    uint pad0;
};

struct ArgReduceParams {
    uint outer_size;
    uint red_size;
    uint in_dtype;   /* 0:bf16, 1:f16, 2:f32, 3:s32, 4:s64 */
    uint out_dtype;  /* 0:s64, 1:s32 */
    uint is_min;     /* 0:argmax, 1:argmin */
    uint tie_high;   /* 0:low, 1:high */
    uint num_splits; /* 2-stage split count (<= 64); 0 for single-stage */
    uint pad1;
};

struct QmmFusedParams {
    uint N;                /* output width: full N (rms) or dst_last (swiglu) */
    uint K;                /* reduction dim (K > 0, K % 64 == 0; K <= 4096 when rms) */
    uint w_rows;           /* total rows in packed weight matrix */
    uint has_bias;         /* 0: symmetric, 1: affine */
    uint gate_off;         /* gate row offset (0 when not swiglu) */
    uint up_off;           /* up row offset (0 when not swiglu) */
    uint flags;            /* bit0:silu_on_up, bit1:has_gamma, bit2:cast_before_gamma, bit3:round_shift */
    uint eps_bits;         /* f32 bits of RMSNorm eps */
    uint denom_bits;       /* f32 bits of RMSNorm denom */
    uint gamma_shift_bits; /* f32 bits of RMSNorm gamma_shift */
    uint pad0;
    uint pad1;
};

struct Conv1dDwParams {
    uint b;
    uint t;
    uint c;
    uint ksz;            /* 1 <= ksz <= 8 (0 when COMMIT_PATH_ONLY) */
    uint dil;            /* dil >= 1 (0 when COMMIT_PATH_ONLY) */
    uint flags;          /* bit0:ACT_SILU, bit1:HAS_BIAS, bit2:HAS_MASK, bit3:ROUND_CONV,
                            bit4:TREE_VERIFY_READONLY, bit5:COMMIT_PATH_ONLY */
    uint x_tok_stride;   /* 0 -> c, else >= x_off + c */
    uint x_off;          /* 0 when x_tok_stride == 0 */
    uint out_tok_stride; /* 0 -> c, else >= c (0 when COMMIT_PATH_ONLY) */
    uint state_rows;     /* (ksz - 1) * dil (or S >= 1 when COMMIT_PATH_ONLY) */
    uint max_accept;     /* 1 <= max_accept <= 32 when COMMIT_PATH_ONLY, else 0 */
    uint pad1;
};

struct RmsNormExParams {
    uint rows;             /* outer rows (> 0) */
    uint cols;             /* total last-dim C (> 0) */
    uint group_size;       /* group size (> 0, cols % group_size == 0) */
    uint gamma_groups;     /* 0 if !HAS_GAMMA, else 1 or (cols / group_size) */
    uint flags;            /* bit0:HAS_GAMMA, bit1:CAST_BEFORE_GAMMA, bit2:ROUND_SHIFT,
                              bit3:HAS_PREADD, bit4:ROUND_PREADD, bit5:ROUND_BEFORE_GATE */
    uint gate_act;         /* 0:none, 1:sigmoid_f32, 2:silu_f32, 3:sigmoid_t */
    uint eps_bits;         /* f32 bits of RMSNorm eps */
    uint denom_bits;       /* f32 bits of RMSNorm denom */
    uint gamma_shift_bits; /* f32 bits of RMSNorm gamma_shift */
    uint gate_row_stride;  /* 0 -> cols, else >= gate_off + cols (0 when gate_act == 0) */
    uint gate_off;         /* 0 when gate_row_stride == 0 */
    uint pad2;
};

struct GatedDeltaParams {
    uint b;
    uint t;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
    uint flags;           /* bit0:NORMALIZE_QK, bit1:DECAY_FROM_A, bit2:BETA_FROM_B,
                             bit3:BETA_IS_F32, bit4:ALOG_IS_F32, bit5:HAS_MASK, bit6:PACKED */
    uint qk_rms_eps_bits; /* f32 bits of (eps / dk), 0 when !NORMALIZE_QK */
    uint q_scale_bits;    /* f32 bits of q post-norm scale, 0 when !NORMALIZE_QK */
    uint k_scale_bits;    /* f32 bits of k post-norm scale, 0 when !NORMALIZE_QK */
    uint q_tok_stride;    /* 0 -> hk * dk, else >= q_off + hk * dk */
    uint q_off;           /* 0 when q_tok_stride == 0 */
    uint k_tok_stride;    /* 0 -> hk * dk, else >= k_off + hk * dk */
    uint k_off;           /* 0 when k_tok_stride == 0 */
    uint v_tok_stride;    /* 0 -> hv * dv, else >= v_off + hv * dv */
    uint v_off;           /* 0 when v_tok_stride == 0 */
    uint g_tok_stride;    /* 0 -> hv, else >= g_off + hv */
    uint g_off;           /* 0 when g_tok_stride == 0 */
    uint beta_tok_stride; /* 0 -> hv, else >= beta_off + hv */
    uint beta_off;        /* 0 when beta_tok_stride == 0 */
};

struct QuantGatherW4Params {
    uint n_tok;
    uint dim;
    uint group_size;
    uint n_tables;
    uint n_arenas;
    uint idx_dtype;       /* 0: s32, 1: u32, 2: s64 */
    uint flags;           /* bit0: ARENA_MODE, bit1: HAS_BIAS, bit2: ZERO_OOB */
    uint pad0;
    uint table_rows[16];
};

struct TopKParams {
    uint rows;
    uint cols;
    uint k;               /* 1 <= k <= 32, k <= cols */
    uint norm_mode;       /* 0: none, 1: softmax, 2: sum */
    uint val_dtype;       /* 0: bf16, 1: f16, 2: f32 */
    uint idx_dtype;       /* 0: s32, 1: s64 */
    uint pad0;
    uint pad1;
};

struct TopKRadixParams {
    uint rows;            /* 1 <= rows <= 4096 */
    uint cols;            /* k <= cols <= INT32_MAX */
    uint k;               /* 1 <= k <= 64 */
    uint splits;          /* 1 <= splits <= 64 */
    uint in_dtype;        /* 0: bf16, 1: f16, 2: f32 */
    uint norm_mode;       /* 0: none, 1: softmax, 2: sum */
    uint val_dtype;       /* 0: bf16, 1: f16, 2: f32 */
    uint idx_dtype;       /* 0: s32, 1: s64 */
    uint cand_cap;        /* max(512, splits * k) <= 4096 */
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GemmMixedParams {
    uint M;
    uint N;
    uint K;
    uint flags;           /* bit0: x_is_f32, bit1: trans_b, bit2: has_res, bit3: out_is_half, bit4: w_is_f16 */
    uint batch_count;
    uint a_batch_stride;
    uint b_batch_stride;
    uint out_batch_stride;
};

struct WeightedCombineParams {
    uint m_outer;
    uint k;
    uint d;
    uint x_dtype;         /* 0: bf16, 1: f16, 2: f32 */
    uint w_dtype;         /* 0: bf16, 1: f16, 2: f32 */
    uint res_dtype;       /* 0: bf16, 1: f16, 2: f32 */
    uint epilogue;        /* 0: no res, 1: separate res, 2: in-place res */
    uint res_gate_flags;  /* bits0..1:mode(0:none,1:mul,2:sigmoid_mul), bit2:bcast, bits3..4:g_dtype, bit5:round */
};

struct GatherQmmDecParams {
    uint pairs;
    uint E;
    uint N;
    uint K;
    uint m_lhs;
    uint t_dim;
    uint x_mode;          /* 0: broadcast_t, 1: per_pair, 2: lhs_indexed */
    uint has_bias;
    uint rhs_idx_is_s32;
    uint lhs_idx_is_s32;
    uint lanes_per_row;   /* 8, 16, or 32 */
    uint pad0;
};

struct GatherQmmGluParams {
    uint M;
    uint K_top;
    uint E;
    uint N;
    uint K;
    uint w_rows;
    uint gate_off;
    uint up_off;
    uint has_bias;
    uint is_paired;       /* 0: stacked single weight, 1: separate gate/up weights */
    uint idx_is_s32;
    uint flags;           /* bit0: silu_on_up */
    uint lanes_per_row;   /* 8, 16, or 32 */
    uint pad0;
};

struct GatherQmmCombineParams {
    uint M;
    uint K_top;
    uint E;
    uint N;
    uint K;
    uint has_bias;
    uint idx_is_s32;
    uint w_dtype;         /* 0: bf16, 1: f16, 2: f32 */
    uint res_dtype;       /* 0: bf16, 1: f16, 2: f32 */
    uint epilogue;        /* 0: no res, 1: separate res, 2: in-place res */
    uint lanes_per_row;   /* 8, 16, or 32 */
    uint res_gate_flags;  /* bits0..1:mode(0:none,1:mul,2:sigmoid_mul), bit2:bcast, bits3..4:g_dtype, bit5:round */
};

struct GatherQmmCombineSharedParams {
    uint M;
    uint K_top;
    uint E;
    uint N;
    uint K;
    uint K_sh;
    uint flags;           /* bit0:has_bias, bit1:sh_has_bias, bit2:idx_is_s32, bit3:has_hc, bit4:hc_round_act */
    uint w_dtype;         /* 0: bf16, 1: f16, 2: f32 */
    uint lanes_per_row;   /* 8, 16, or 32 */
    uint res_gate_flags;  /* bits0..1:mode(0:none,1:mul,2:sigmoid_mul), bit2:bcast, bits3..4:g_dtype, bit5:round, bit6:round_acc */
    uint hc_G;            /* 1..64 if has_hc, else 0 */
    uint hc_s_stride;     /* >= hc_s_off + hc_G if has_hc, else 0 */
    uint hc_s_off;
    uint hc_act_mode;     /* 0: identity, 1: scale_mul * sigmoid(x / scale_div) */
    uint hc_sdiv_bits;
    uint hc_smul_bits;
};

struct MoeRoutePlanParams {
    uint pairs;
    uint E;
    uint bm;
    uint max_tiles;
    uint idx_is_s32;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GatherQmmExpertParams {
    uint pairs;
    uint E;
    uint N;
    uint K;
    uint m_lhs;
    uint t_dim;
    uint x_mode;          /* 0: broadcast_t, 1: per_pair, 2: lhs_indexed */
    uint has_bias;
    uint lhs_idx_is_s32;
    uint bm;
    uint max_tiles;
    uint pad0;
};

struct GatherQmmExpertGluParams {
    uint M;
    uint K_top;
    uint E;
    uint N;
    uint K;
    uint w_rows;
    uint gate_off;
    uint up_off;
    uint has_bias;
    uint is_paired;       /* 0: stacked single weight, 1: separate gate/up weights */
    uint flags;           /* bit0: silu_on_up, bit1: round_step, bit2: skip_gemv, bit3: nax_1x4_bn64 */
    uint bm;              /* 16 or 32 */
    uint max_tiles;
    uint pad0;
};

struct QkvPostExParams {
    uint B;
    uint T;
    uint H_q;
    uint H_kv;
    uint D;
    uint rotary_dim;      /* 0 <= rotary_dim <= D, rotary_dim % 2 == 0 */
    uint capacity;        /* C >= T */
    uint pos_static;      /* used when !HAS_POS_BUF */
    uint q_tok_stride;    /* 0 -> H_q * q_head_stride */
    uint q_off;
    uint q_head_stride;   /* D (no gate) or >= 2 * D (interleaved q|gate) */
    uint k_tok_stride;    /* 0 -> H_kv * D */
    uint k_off;
    uint v_tok_stride;    /* 0 -> H_kv * D */
    uint v_off;
    uint flags;           /* bit0:Q_NORM, bit1:K_NORM, bit2:Q_GAMMA, bit3:K_GAMMA,
                             bit4:Q_CBG, bit5:K_CBG, bit6:HAS_GATE_OUT,
                             bit7:Q_BSHD, bit8:KV_BSHD, bit9:HAS_POS_BUF,
                             bit10:POS_IS_S32, bit11:ROUND_SHIFT, bit12:ROPE_TRADITIONAL,
                             bit13:POS_TREE_DEPTHS */
    uint q_eps_bits;
    uint k_eps_bits;
    uint q_gamma_shift_bits;
    uint k_gamma_shift_bits;
    uint log2_theta_bits; /* f32 bits of log2(rope_theta) */
    uint rope_scale_bits; /* f32 bits of position scale */
    uint pad0;
    uint pad1;
};

struct FlashDecodeGqaParams {
    uint B;
    uint H_q;
    uint H_kv;
    uint S_q;
    uint capacity;        /* C */
    uint D;               /* 1 <= D <= 256 */
    uint num_splits;      /* 1 <= num_splits <= 64 */
    uint pos_static;      /* causal/vis offset when !HAS_POS_BUF */
    uint sel_len;         /* M_sel when SPARSE, else 0 */
    uint scale_bits;      /* f32 bits of attention scale */
    uint flags;           /* bit0:Q_BSHD, bit1:KV_BSHD, bit2:CAUSAL, bit3:HAS_POS_BUF,
                             bit4:POS_IS_S32, bit5:SPARSE, bit6:HAS_GATE,
                             bit7:GATE_NATIVE_SIGMOID, bit8:HAS_MASK, bit9:MASK_BATCHED,
                             bit10:ZERO_ON_EMPTY, bit11:HAS_VIS_POS, bit12:TREE_MASK_U32 */
    uint pad0;
};

struct FlashPrefillD256Params {
    uint B;
    uint H_q;
    uint H_kv;
    uint S_q;
    uint capacity;        /* C */
    uint pos_static;      /* causal/vis offset when !HAS_POS_BUF */
    uint sel_len;         /* M_sel when SPARSE, else 0 */
    uint scale_bits;      /* f32 bits of attention scale */
    uint flags;           /* bit0:Q_BSHD, bit1:KV_BSHD, bit2:CAUSAL, bit3:HAS_POS_BUF,
                             bit4:POS_IS_S32, bit5:SPARSE, bit6:HAS_GATE,
                             bit7:GATE_NATIVE_SIGMOID, bit8:HAS_MASK, bit9:MASK_BATCHED,
                             bit10:ZERO_ON_EMPTY, bit11:HAS_VIS_POS */
    uint pad0;
    uint pad1;
    uint pad2;
};

struct KeyCompressAppendParams {
    uint B;
    uint T;
    uint D;               /* 1 <= D <= 512 */
    uint rotary_dim;      /* 0 <= rotary_dim <= D, even */
    uint compress_ratio;  /* 1 <= r <= 64 */
    uint capacity;        /* C >= 1 */
    uint pos_static;      /* used when !HAS_POS_BUF */
    uint raw_tok_stride;  /* 0 -> D, else >= raw_off + D */
    uint raw_off;
    uint flags;           /* bit0:HAS_NORM, bit1:HAS_GAMMA, bit2:CBG, bit3:HAS_POS_BUF,
                             bit4:POS_IS_S32, bit5:ROUND_SHIFT, bit6:ROPE_TRADITIONAL,
                             bit7:POS_TREE_DEPTHS */
    uint eps_bits;
    uint gamma_shift_bits;
    uint log2_theta_bits;
    uint rope_scale_bits;
    uint pad0;
    uint pad1;
};

struct BlockScoreReluParams {
    uint B;
    uint T;
    uint H_idx;           /* 1 <= H_idx <= 16 */
    uint D_idx;           /* 1 <= D_idx <= 256 */
    uint rotary_dim;      /* 0 <= rotary_dim <= D_idx, even */
    uint compress_ratio;  /* 1 <= r <= 64 */
    uint block_topk;      /* K >= 1 */
    uint budget;          /* token budget (0 -> always score) */
    uint capacity;        /* C >= r */
    uint max_blocks;      /* C / r >= 1 */
    uint pos_static;
    uint q_tok_stride;    /* 0 -> H_idx * D_idx, else >= q_off + H_idx * D_idx */
    uint q_off;
    uint flags;           /* bit0:HAS_NORM, bit1:HAS_GAMMA, bit2:CBG, bit3:HAS_POS_BUF,
                             bit4:POS_IS_S32, bit5:ROUND_SHIFT, bit6:ROPE_TRADITIONAL */
    uint eps_bits;
    uint gamma_shift_bits;
    uint log2_theta_bits;
    uint rope_scale_bits;
    uint pad0;
    uint pad1;
};

struct TopkSelectLargeParams {
    uint B;
    uint T;
    uint compress_ratio;  /* 1 <= r <= 64 */
    uint block_topk;      /* K >= 1 */
    uint budget;          /* token budget (0 -> always select) */
    uint capacity;        /* C >= r */
    uint max_blocks;      /* C / r >= 1 */
    uint pos_static;
    uint flags;           /* bit0:HAS_POS_BUF, bit1:POS_IS_S32 */
    uint pad0;
    uint pad1;
    uint pad2;
};

struct QmmShortkGmixParams {
    uint N_out;           /* output width D (> 0) */
    uint K;               /* reduction dim (64 <= K <= 256, K % 64 == 0) */
    uint G;               /* group count (1 <= G <= 8), W_rows = G * N_out */
    uint x_off;           /* element offset into x_raw */
    uint has_bias;        /* 0: symmetric, 1: affine */
    uint flags;           /* bit0:PRO_SILU_DIV, bit1:OUT_MEAN, bit2:ROUND_INTERMEDIATE */
    uint pro_div_bits;    /* f32 bits of prologue divisor when PRO_SILU_DIV */
    uint out_div_bits;    /* f32 bits of output divisor when OUT_MEAN */
};

struct GatedGroupMeanParams {
    uint M;
    uint G;               /* 1 <= G <= 64 */
    uint D;               /* > 0 */
    uint flags;           /* bit0:ROUND_INTERMEDIATE, bit1:OUT_MEAN */
    uint out_div_bits;    /* f32 bits of output divisor when OUT_MEAN */
    uint pad0;
    uint pad1;
    uint pad2;
};

struct BcastGatedAddParams {
    uint M;
    uint G;               /* 1 <= G <= 64 */
    uint D;               /* > 0 */
    uint s_stride;        /* >= s_off + G */
    uint s_off;
    uint act_mode;        /* 0: identity, 1: scale_mul * sigmoid(x / scale_div) */
    uint scale_div_bits;  /* f32 bits when act_mode == 1 */
    uint scale_mul_bits;  /* f32 bits when act_mode == 1 */
    uint flags;           /* bit0:ROUND_ACT */
    uint pad0;
    uint pad1;
    uint pad2;
};

struct SplitkReduceParams {
    uint total_elems;
    uint split_k;         /* 2 <= split_k <= 32 */
    uint epilogue;        /* 0: none, 1: separate res, 2: in-place */
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
    uint pad4;
};

struct BcastGatedAddRmsNormParams {
    uint M;
    uint G;               /* 1 <= G <= 64 */
    uint D;               /* > 0 */
    uint s_stride;        /* >= s_off + G */
    uint s_off;
    uint act_mode;        /* 0: identity, 1: scale_mul * sigmoid(x / scale_div) */
    uint scale_div_bits;  /* f32 bits when act_mode == 1 */
    uint scale_mul_bits;  /* f32 bits when act_mode == 1 */
    uint gamma_groups;    /* 0 if !HAS_GAMMA, else >= 1 (1 or G) */
    uint eps_bits;
    uint denom_bits;
    uint gamma_shift_bits;
    uint flags;           /* bit0:ROUND_ACT, bit1:HAS_GAMMA, bit2:CBG, bit3:ROUND_SHIFT */
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GatedDeltaNormParams {
    uint b;
    uint hk;
    uint hv;
    uint dk;              /* 32 <= dk <= 256, dk % 32 == 0 */
    uint dv;              /* 1 <= dv <= 256 */
    uint gd_flags;        /* bit0:NORMALIZE_QK, bit1:DECAY_FROM_A, bit2:BETA_FROM_B,
                             bit3:BETA_IS_F32, bit4:ALOG_IS_F32 */
    uint qk_rms_eps_bits; /* f32 bits of (eps / dk), 0 when !NORMALIZE_QK */
    uint q_scale_bits;    /* f32 bits of q post-norm scale, 0 when !NORMALIZE_QK */
    uint k_scale_bits;    /* f32 bits of k post-norm scale, 0 when !NORMALIZE_QK */
    uint gamma_groups;    /* 0 if !HAS_GAMMA, else 1 or hv */
    uint norm_flags;      /* bit0:HAS_GAMMA, bit1:CBG, bit2:ROUND_SHIFT, bit3:ROUND_BEFORE_GATE */
    uint gate_act;        /* 0:none, 1:sigmoid_f32, 2:silu_f32, 3:sigmoid_t */
    uint norm_eps_bits;
    uint norm_denom_bits;
    uint gamma_shift_bits;
    uint q_tok_stride;    /* 0 -> hk * dk, else >= q_off + hk * dk */
    uint q_off;           /* 0 when q_tok_stride == 0 */
    uint k_tok_stride;    /* 0 -> hk * dk, else >= k_off + hk * dk */
    uint k_off;           /* 0 when k_tok_stride == 0 */
    uint v_tok_stride;    /* 0 -> hv * dv, else >= v_off + hv * dv */
    uint v_off;           /* 0 when v_tok_stride == 0 */
    uint g_tok_stride;    /* 0 -> hv, else >= g_off + hv */
    uint g_off;           /* 0 when g_tok_stride == 0 */
    uint beta_tok_stride; /* 0 -> hv, else >= beta_off + hv */
    uint beta_off;        /* 0 when beta_tok_stride == 0 */
    uint gate_tok_stride; /* 0 -> hv * dv, else >= gate_off + hv * dv (0 when gate_act == 0) */
    uint gate_off;        /* 0 when gate_tok_stride == 0 */
    uint pad0;
};

struct QmmSwigluAuxParams {
    uint N_main;       /* SwiGLU output width (> 0) */
    uint N_aux;        /* auxiliary output width (1 <= N_aux <= 16) */
    uint K;            /* reduction dim (K >= 64, K % 64 == 0) */
    uint w_rows;       /* total rows in main packed weight matrix */
    uint gate_off;     /* gate row offset in main weights */
    uint up_off;       /* up row offset in main weights */
    uint flags;        /* bit0:silu_on_up, bit1:main_has_bias, bit2:aux_has_bias */
    uint pad0;
};

struct KvCompactPathParams {
    uint B;
    uint H_kv;
    uint capacity;       /* C >= 1 */
    uint D;              /* D >= 1 */
    uint max_tree;       /* 1 <= max_tree <= 32 */
    uint pos_static;     /* used when !HAS_POS_BUF */
    uint accept_static;  /* used when !HAS_LEN_BUF */
    uint flags;          /* bit0:KV_BSHD, bit1:HAS_V_CACHE, bit2:HAS_POS_BUF,
                            bit3:POS_IS_S32, bit4:HAS_LEN_BUF, bit5:LEN_IS_S32,
                            bit6:PATH_IS_U32, bit7:PATH_IS_S64 */
};

struct GatedDeltaVerifyTreeParams {
    uint b;
    uint m;               /* 1 <= m <= 32 */
    uint hk;
    uint hv;
    uint dk;              /* 32 <= dk <= 512, dk % 32 == 0 */
    uint dv;
    uint flags;           /* bit0:NORMALIZE_QK, bit1:DECAY_FROM_A, bit2:BETA_FROM_B,
                             bit3:BETA_IS_F32, bit4:ALOG_IS_F32 */
    uint qk_rms_eps_bits; /* f32 bits of (eps / dk), 0 when !NORMALIZE_QK */
    uint q_scale_bits;    /* f32 bits of q post-norm scale, 0 when !NORMALIZE_QK */
    uint k_scale_bits;    /* f32 bits of k post-norm scale, 0 when !NORMALIZE_QK */
    uint q_tok_stride;    /* 0 -> hk * dk, else >= q_off + hk * dk */
    uint q_off;           /* 0 when q_tok_stride == 0 */
    uint k_tok_stride;    /* 0 -> hk * dk, else >= k_off + hk * dk */
    uint k_off;           /* 0 when k_tok_stride == 0 */
    uint v_tok_stride;    /* 0 -> hv * dv, else >= v_off + hv * dv */
    uint v_off;           /* 0 when v_tok_stride == 0 */
    uint g_tok_stride;    /* 0 -> hv, else >= g_off + hv */
    uint g_off;           /* 0 when g_tok_stride == 0 */
    uint beta_tok_stride; /* 0 -> hv, else >= beta_off + hv */
    uint beta_off;        /* 0 when beta_tok_stride == 0 */
};

struct GatedDeltaCommitPathParams {
    uint b;
    uint m;               /* 1 <= m <= 32 */
    uint hk;
    uint hv;
    uint dk;              /* 32 <= dk <= 512, dk % 32 == 0 */
    uint dv;
    uint max_accept;      /* 1 <= max_accept <= 32 */
    uint pad0;
};

struct PrefaultPagesParams {
    ulong num_pages;      /* >= 1: number of 16 KiB Apple Silicon pages to touch */
    uint pad0;
    uint pad1;
};

struct Q2ShortlistParams {
    uint N;               /* vocab rows (>= 1) */
    uint K;               /* hidden dim (>= 64, K % 64 == 0) */
    uint rows_per_sg;     /* Pass 1: rows per SG (1..128, default 32); 0 otherwise */
    uint top_k;           /* Pass 2: shortlist size (1..128, default 64); 0 otherwise */
    uint num_cands;       /* Pass 1/2: total candidates (= pass1_grid_x * 8); 0 for convert */
    uint flags;           /* Pass 2: bit0=out_is_s64, bit1=round_score_to_t; 0 otherwise */
    uint pad0;
    uint pad1;
};

struct QmmNaxGmixParams {
    uint M;               /* rows (> 0, <= INT32_MAX) */
    uint D;               /* output width per group (> 0, <= INT32_MAX) */
    uint K;               /* reduction dim (>= 64, K % 64 == 0, <= INT32_MAX) */
    uint G;               /* group count (1 <= G <= 8), W_rows = G * D */
    uint has_bias;        /* 0: symmetric, 1: affine */
    uint flags;           /* bit0: ROUND_INTERMEDIATE, bit1: OUT_MEAN */
    uint out_div_bits;    /* f32 bits of output divisor when OUT_MEAN, else 0 */
    uint pad0;
};

struct Hadamard32Params {
    uint num_blocks;      /* total 32-element blocks (> 0) */
    uint pad0;
    uint pad1;
    uint pad2;
};


/* =========================================================================
 * Exact-F32 Quantized Unpack Helpers (zero BF16(z - 128*s) cancellation)
 * ========================================================================= */

static inline float4 dfm_unpack_w4_raw_lo4(uint w) {
    ushort4 nib = ushort4(
        ushort(w & 0xFu),
        ushort((w >> 4) & 0xFu),
        ushort((w >> 8) & 0xFu),
        ushort((w >> 12) & 0xFu)
    );
    return float4(as_type<bfloat4>(ushort4(0x4300u) | nib));
}

static inline float4 dfm_unpack_w4_raw_hi4(uint w) {
    ushort4 nib = ushort4(
        ushort((w >> 16) & 0xFu),
        ushort((w >> 20) & 0xFu),
        ushort((w >> 24) & 0xFu),
        ushort((w >> 28) & 0xFu)
    );
    return float4(as_type<bfloat4>(ushort4(0x4300u) | nib));
}

static inline float4 dfm_unpack_w4_lo4(uint w, float sub_bias) {
    return dfm_unpack_w4_raw_lo4(w) - sub_bias;
}

static inline float4 dfm_unpack_w4_hi4(uint w, float sub_bias) {
    return dfm_unpack_w4_raw_hi4(w) - sub_bias;
}

__attribute__((always_inline)) static inline float4 dfm_w4_step_aff_exact(
    uint4 wd,
    float sc,
    float bi,
    float4 xv0,
    float4 xv1,
    float4 xv2,
    float4 xv3,
    float4 xv4,
    float4 xv5,
    float4 xv6,
    float4 xv7,
    float4 acc
) {
    ushort lo = ushort(wd.x);
    ushort hi = ushort(wd.x >> 16);
    acc = fma(xv0, fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi), acc);
    acc = fma(xv1, fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi), acc);
    lo = ushort(wd.y);
    hi = ushort(wd.y >> 16);
    acc = fma(xv2, fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi), acc);
    acc = fma(xv3, fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi), acc);
    lo = ushort(wd.z);
    hi = ushort(wd.z >> 16);
    acc = fma(xv4, fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi), acc);
    acc = fma(xv5, fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi), acc);
    lo = ushort(wd.w);
    hi = ushort(wd.w >> 16);
    acc = fma(xv6, fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi), acc);
    acc = fma(xv7, fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi), acc);
    return acc;
}

__attribute__((always_inline)) static inline float4 dfm_w4_step_sym_exact(
    uint4 wd,
    float sc,
    float4 xv0,
    float4 xv1,
    float4 xv2,
    float4 xv3,
    float4 xv4,
    float4 xv5,
    float4 xv6,
    float4 xv7,
    float4 acc
) {
    ushort lo = ushort(wd.x);
    ushort hi = ushort(wd.x >> 16);
    acc = fma(xv0, float4(int(lo & 0xFu) - 8, int((lo >> 4) & 0xFu) - 8, int((lo >> 8) & 0xFu) - 8, int(lo >> 12) - 8) * sc, acc);
    acc = fma(xv1, float4(int(hi & 0xFu) - 8, int((hi >> 4) & 0xFu) - 8, int((hi >> 8) & 0xFu) - 8, int(hi >> 12) - 8) * sc, acc);
    lo = ushort(wd.y);
    hi = ushort(wd.y >> 16);
    acc = fma(xv2, float4(int(lo & 0xFu) - 8, int((lo >> 4) & 0xFu) - 8, int((lo >> 8) & 0xFu) - 8, int(lo >> 12) - 8) * sc, acc);
    acc = fma(xv3, float4(int(hi & 0xFu) - 8, int((hi >> 4) & 0xFu) - 8, int((hi >> 8) & 0xFu) - 8, int(hi >> 12) - 8) * sc, acc);
    lo = ushort(wd.z);
    hi = ushort(wd.z >> 16);
    acc = fma(xv4, float4(int(lo & 0xFu) - 8, int((lo >> 4) & 0xFu) - 8, int((lo >> 8) & 0xFu) - 8, int(lo >> 12) - 8) * sc, acc);
    acc = fma(xv5, float4(int(hi & 0xFu) - 8, int((hi >> 4) & 0xFu) - 8, int((hi >> 8) & 0xFu) - 8, int(hi >> 12) - 8) * sc, acc);
    lo = ushort(wd.w);
    hi = ushort(wd.w >> 16);
    acc = fma(xv6, float4(int(lo & 0xFu) - 8, int((lo >> 4) & 0xFu) - 8, int((lo >> 8) & 0xFu) - 8, int(lo >> 12) - 8) * sc, acc);
    acc = fma(xv7, float4(int(hi & 0xFu) - 8, int((hi >> 4) & 0xFu) - 8, int((hi >> 8) & 0xFu) - 8, int(hi >> 12) - 8) * sc, acc);
    return acc;
}

static inline float4 dfm_unpack_w8_4(uint w, float sub_bias) {
    return float4(
        float(w & 0xFFu),
        float((w >> 8) & 0xFFu),
        float((w >> 16) & 0xFFu),
        float((w >> 24) & 0xFFu)
    ) - sub_bias;
}

static inline float4 dfm_unpack_w3_lo4(uint v) {
    return float4(
        float(v & 7u),
        float((v >> 3) & 7u),
        float((v >> 6) & 7u),
        float((v >> 9) & 7u)
    );
}

static inline float4 dfm_unpack_w3_hi4(uint v) {
    return float4(
        float((v >> 12) & 7u),
        float((v >> 15) & 7u),
        float((v >> 18) & 7u),
        float((v >> 21) & 7u)
    );
}

static inline float4 dfm_unpack_w6_4(uint v) {
    return float4(
        float(v & 0x3Fu),
        float((v >> 6) & 0x3Fu),
        float((v >> 12) & 0x3Fu),
        float((v >> 18) & 0x3Fu)
    );
}

static inline void dfm_split_3words_to_4x24(
    uint w0,
    uint w1,
    uint w2,
    thread uint &v0,
    thread uint &v1,
    thread uint &v2,
    thread uint &v3
) {
    v0 = w0;
    v1 = (w0 >> 24) | (w1 << 8);
    v2 = (w1 >> 16) | (w2 << 16);
    v3 = w2 >> 8;
}

static inline uint dfm_decode_gsize_code(uint code) {
    return (code == 0u) ? 32u : ((code == 1u) ? 64u : 128u);
}

static inline uint dfm_qg_shift_w4(uint group_size) {
    return (group_size == 32u) ? 0u : ((group_size == 64u) ? 1u : 2u);
}

static inline uint dfm_qg_shift_w8(uint group_size) {
    return (group_size == 32u) ? 1u : ((group_size == 64u) ? 2u : 3u);
}

/* Overflow/underflow-safe F32 scaling by exp2(d_log2) across extreme score gaps with large V. */
static inline float dfm_scale_exp2_f32(float x, float d_log2) {
    if (!isfinite(x)) return x * exp2(d_log2);
    if (d_log2 > -120.0f) return x * exp2(d_log2);
    if (d_log2 >= -240.0f) {
        float s = exp2(d_log2 * 0.5f);
        return (x * s) * s;
    }
    if (d_log2 >= -360.0f) {
        float s = exp2(d_log2 * (1.0f / 3.0f));
        return ((x * s) * s) * s;
    }
    return 0.0f;
}

/* Shared RMSNorm reduction and gamma-application helpers (used by norm_rope and qmm_gemv). */
template <uint NSG>
static inline float dfm_rms_norm_inv_rms_sg(
    float local_sq,
    threadgroup float *sm_sq,
    uint sid,
    uint lid,
    float denom,
    float eps
) {
    float sq = simd_sum(local_sq);
    if (lid == 0u) sm_sq[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lid < NSG) ? sm_sq[lid] : 0.0f);
    return rsqrt(tot * (1.0f / denom) + eps);
}

template <typename T>
static inline vec<T, 4> dfm_rms_norm_apply_vec4(
    float4 v,
    float inv_rms,
    const device vec<T, 4> *g4,
    uint c4,
    bool has_gamma,
    bool cbg,
    float g_shift,
    bool round_shift
) {
    using Vec4 = vec<T, 4>;
    float4 nv = v * inv_rms;
    if (has_gamma) {
        if (cbg) nv = float4(Vec4(nv));
        float4 gv = float4(g4[c4]);
        if (g_shift != 0.0f) {
            gv += g_shift;
            if (round_shift) gv = float4(Vec4(gv));
        }
        nv *= gv;
    }
    return Vec4(nv);
}

/* Native-precision sigmoid using overflow-free exp(-|x|) formulation. */
template <typename T>
static inline T dfm_sigmoid_native(T x) {
    float xf = float(x);
    float en = exp(-fabs(xf));
    float sig = (xf >= 0.0f) ? (1.0f / (1.0f + en)) : (en / (1.0f + en));
    return T(sig);
}

/* Shared RMSNormEx gate activation helpers (used by norm_rope and recurrent). */
template <typename T>
static inline float dfm_rms_ex_gate_factor(float z, uint gate_act) {
    float s = 1.0f / (1.0f + exp(-z));
    if (gate_act == 1u) return s;
    if (gate_act == 2u) return z * s;
    return float(T(s));
}

template <typename T>
static inline float4 dfm_rms_ex_gate_factor4(float4 z, uint gate_act) {
    float4 s = 1.0f / (1.0f + exp(-z));
    if (gate_act == 1u) return s;
    if (gate_act == 2u) return z * s;
    return float4(vec<T, 4>(s));
}

/* Partial-RoPE angle cosine/sine for pair index i in [0, rotary_dim/2). */
static inline void dfm_rope_sincos(
    float rope_pos,
    uint pair_idx,
    uint rotary_dim,
    float log2_theta,
    thread float &c_out,
    thread float &s_out
) {
    float inv_freq = exp2(-log2_theta * (float(pair_idx * 2u) / float(rotary_dim)));
    float ang = rope_pos * inv_freq;
    s_out = sincos(ang, c_out);
}

/* Overflow-safe clamp of (base_pos + delta) to [0, cap] for arbitrary signed 64-bit base_pos. */
static inline uint dfm_clamp_pos_add(long base_pos, ulong delta, uint cap) {
    if (base_pos >= long(cap)) return cap;
    if (base_pos >= 0L) {
        ulong rem = ulong(cap) - ulong(base_pos);
        return (delta >= rem) ? cap : uint(ulong(base_pos) + delta);
    }
    ulong neg_dist = ulong(-(base_pos + 1L)) + 1ul;
    if (delta <= neg_dist) return 0u;
    ulong pos = delta - neg_dist;
    return (pos >= ulong(cap)) ? cap : uint(pos);
}

/* Overflow-safe check whether (base_pos + delta) lies in [0, cap), writing out_pos when true. */
static inline bool dfm_pos_in_cap(long base_pos, ulong delta, uint cap, thread uint &out_pos) {
    if (base_pos >= long(cap)) return false;
    if (base_pos >= 0L) {
        ulong rem = ulong(cap) - ulong(base_pos);
        if (delta >= rem) return false;
        out_pos = uint(ulong(base_pos) + delta);
        return true;
    }
    ulong neg_dist = ulong(-(base_pos + 1L)) + 1ul;
    if (delta < neg_dist) return false;
    ulong pos = delta - neg_dist;
    if (pos >= ulong(cap)) return false;
    out_pos = uint(pos);
    return true;
}

/* Read non-negative per-token RoPE depth at pos_buf[1 + t] (negative entries clamped to 0). */
static inline ulong dfm_read_tree_depth(
    const device uchar *pos_buf,
    ulong t,
    bool pos_is_s32
) {
    long raw_d = pos_is_s32
        ? long(reinterpret_cast<const device int *>(pos_buf)[1ul + t])
        : reinterpret_cast<const device long *>(pos_buf)[1ul + t];
    return (raw_d > 0L) ? ulong(raw_d) : 0ul;
}

/* Overflow-safe float32 RoPE position for signed base_pos + non-negative delta <= INT64_MAX. */
static inline float dfm_rope_pos_f32(long base_pos, ulong delta_nonneg, float rope_scale) {
    float pos_f = (base_pos >= 0L)
        ? float(ulong(base_pos) + delta_nonneg)
        : float(base_pos + long(delta_nonneg));
    return pos_f * rope_scale;
}

/*
 * L2/SLC tile coordinate swizzle returning (tn, tm) in [0, tiles_n) x [0, tiles_m).
 * Uses hardware-order (column-major TG dispatch on Apple GPUs) 16x8 2D super-tiles
 * when tiles_m * bm >= 2048 to bound both A and B working sets in small SLCs, and
 * keeps 1D N-band (width 8) swizzling for smaller M.
 * Caller guarantees tgid.x < tiles_n, tgid.y < tiles_m, tiles_m * tiles_n <= UINT32_MAX,
 * and tiles_m <= UINT32_MAX / 8.
 */
static inline uint2 dfm_swizzle_tile_2d(uint2 tgid, uint tiles_m, uint tiles_n, uint bm) {
    if (tiles_m <= 1u || tiles_n <= 1u) {
        return tgid;
    }
    if (tiles_m >= (2048u / bm)) {
        constexpr uint SWIZ_M = 16u;
        constexpr uint SWIZ_N = 8u;
        /* Apple GPUs dispatch 2D grids column-major (tgid.y fastest). */
        uint lin = tgid.x * tiles_m + tgid.y;
        uint band_size = SWIZ_M * tiles_n;
        uint m_band = lin / band_size;
        uint rem_band = lin - m_band * band_size;
        uint m_base = m_band * SWIZ_M;
        uint cur_m = min(SWIZ_M, tiles_m - m_base);
        uint super_size = cur_m * SWIZ_N;
        uint n_block = rem_band / super_size;
        uint rem_super = rem_band - n_block * super_size;
        uint n_base = n_block * SWIZ_N;
        uint tm = m_base + (rem_super % cur_m);
        uint tn = n_base + (rem_super / cur_m);
        return uint2(tn, tm);
    }
    constexpr uint SWIZ_N = 8u;
    uint lin = tgid.y * tiles_n + tgid.x;
    uint chunk_size = tiles_m * SWIZ_N;
    uint chunk_id = lin / chunk_size;
    uint rem = lin - chunk_id * chunk_size;
    uint n_base = chunk_id * SWIZ_N;
    uint cur_swiz = min(SWIZ_N, tiles_n - n_base);
    uint tm = rem / cur_swiz;
    uint tn = n_base + (rem % cur_swiz);
    return uint2(tn, tm);
}

#endif /* DFM_M4_COMMON_H */
