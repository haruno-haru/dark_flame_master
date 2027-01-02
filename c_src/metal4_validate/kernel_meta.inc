/* Metal 4 kernel family enum, metadata table, and runtime bridge context. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
#endif

typedef enum {
    M4_FAM_UNKNOWN = 0,
    M4_FAM_QMM_W4_GEMV,
    M4_FAM_QMM_W8_GEMV,
    M4_FAM_QMM_W3_GEMV,
    M4_FAM_QMM_W6_GEMV,
    M4_FAM_QMM_W4_NAX,
    M4_FAM_QMM_W8_NAX,
    M4_FAM_QMM_W3_NAX,
    M4_FAM_QMM_W6_NAX,
    M4_FAM_QMM_W4_STAGED64,
    M4_FAM_QMM_W4_GEMV_G64,
    M4_FAM_QMM_W4_GEMV_G64X2,
    M4_FAM_QMM_W4_GEMV_G64_FUSED,
    M4_FAM_GEMM,
    M4_FAM_RMS_NORM,
    M4_FAM_QKV_POST,
    M4_FAM_FLASH_DECODE_SPLIT,
    M4_FAM_FLASH_DECODE_COMBINE,
    M4_FAM_FLASH_PREFILL,
    M4_FAM_SPLIT_SWIGLU,
    M4_FAM_QUANT_DEQUANT,
    M4_FAM_GATHER_1D,
    M4_FAM_COPY_BYTES,
    M4_FAM_SLICE_ND,
    M4_FAM_PUT_SLICE_ND,
    M4_FAM_IOTA_S64,
    M4_FAM_IOTA_MASK,
    M4_FAM_ELEM_BINARY,
    M4_FAM_ELEM_UNARY,
    M4_FAM_CAST,
    M4_FAM_ARG_REDUCE,
    M4_FAM_ARG_REDUCE_PART,
    M4_FAM_ARG_REDUCE_FINAL,
    M4_FAM_CAUSAL_DEPTHWISE_CONV1D,
    M4_FAM_RMS_NORM_EX,
    M4_FAM_GATED_DELTA_STEP,
    M4_FAM_QMM_W4_GEMV_SHORTK8,
    M4_FAM_QMM_W4_GEMV_SHORTK16,
    M4_FAM_QUANT_GATHER_W4,
    M4_FAM_TOP_K_NORM,
    M4_FAM_TOP_K_RADIX_ZERO,
    M4_FAM_TOP_K_RADIX_HIST,
    M4_FAM_TOP_K_RADIX_COMPACT,
    M4_FAM_TOP_K_RADIX_SORT,
    M4_FAM_BF16_GEMV_F32,
    M4_FAM_BF16_GEMM_F32,
    M4_FAM_WEIGHTED_COMBINE,
    M4_FAM_GATHER_QMM_DEC,
    M4_FAM_GATHER_QMM_GLU,
    M4_FAM_GATHER_QMM_COMBINE,
    M4_FAM_GATHER_QMM_COMBINE_SHARED,
    M4_FAM_MOE_ROUTE_PLAN,
    M4_FAM_GATHER_QMM_EXPERT,
    M4_FAM_GATHER_QMM_EXPERT_GLU,
    M4_FAM_QKV_POST_EX,
    M4_FAM_FLASH_DECODE_GQA,
    M4_FAM_FLASH_DECODE_GQA_COMBINE,
    M4_FAM_FLASH_PREFILL_D256,
    M4_FAM_KEY_COMPRESS_APPEND,
    M4_FAM_BLOCK_SCORE_RELU,
    M4_FAM_TOPK_SELECT_LARGE_F32,
    M4_FAM_QMM_W4_GEMV_SHORTK8_GMIX,
    M4_FAM_GATED_GROUP_MEAN,
    M4_FAM_BCAST_GATED_ADD,
    M4_FAM_QMM_W4_STAGED64_PART,
    M4_FAM_SPLITK_REDUCE,
    M4_FAM_BCAST_GATED_ADD_RMS_NORM,
    M4_FAM_GATED_DELTA_STEP_NORM,
    M4_FAM_QMM_W4_GEMV_G64_NARROW,
    M4_FAM_QMM_W4_GEMV_G64_SWIGLU_AUX,
    M4_FAM_KV_COMPACT_PATH,
    M4_FAM_GATED_DELTA_VERIFY_TREE,
    M4_FAM_GATED_DELTA_COMMIT_PATH,
    M4_FAM_QMM_MXFP4_GEMV,
    M4_FAM_QMM_MXFP4_NAX,
    M4_FAM_QMM_MXFP4_HW_F16,
    M4_FAM_QUANT_DEQUANT_MXFP4,
    M4_FAM_GEMM_V2_FP8,
    M4_FAM_GEMM_V2_INT8,
    M4_FAM_QMM_INT8_SUBBYTE,
    M4_FAM_GEMM_V2_FP8_PERSIST,
    M4_FAM_PREFAULT_PAGES,
    M4_FAM_QMM_TO_Q2_G64_MSE,
    M4_FAM_Q2_G64_PASS1_TOP2,
    M4_FAM_Q2_PASS2_RERANK,
    M4_FAM_GEMM_SPLITK_PART,
    M4_FAM_GDN_PRECOMPUTE,
    M4_FAM_GDN_SCAN,
    M4_FAM_QMM_NAX_GMIX,
    M4_FAM_HADAMARD32,
    M4_FAM_COUNT
} M4KernelFamily;

typedef struct {
    M4KernelFamily family;
    uint8_t nargs;
    uint8_t params_len;
    uint8_t elem_bytes;
    uint8_t is_inplace;
    uint16_t inplace_partner;
    uint8_t alias_a;
    uint8_t alias_b;
    uint16_t write_mask;
    uint16_t aux0; /* tile BM or head_dim or bits */
    uint16_t aux1; /* tile BN or trans_b */
} M4KernelMeta;

struct DfmM4Ctx {
    void *device;                                   /* CFBridgingRetain(id<MTLDevice>) */
    void *library;                                  /* CFBridgingRetain(id<MTLLibrary>) */
    void *library41;                                /* CFBridgingRetain(id<MTLLibrary>) or NULL */
    void *null_buf;                                 /* CFBridgingRetain(id<MTLBuffer>) */
    void *prefault_sink;                            /* CFBridgingRetain(id<MTLBuffer>) */
    void *psos[DFM_M4_KERNEL_COUNT];                /* CFBridgingRetain(id<MTLComputePipelineState>) */
    uint32_t max_tg_threads[DFM_M4_KERNEL_COUNT];
    uint64_t metallib_bytes;
    DfmM4Counters *counters;                        /* Borrowed from DfmRtState (NULL if standalone) */
    void *residency;                                /* Bridge-private residency set state (NULL if unavailable) */
    int fast_nax_ok;
    int staged_w4_ok;
    int prefill_nax_ok;
    int jit_ok;
    uint32_t jit_lang;
    uint32_t api_version;
    int apple11;
    int metal41_ok;
    uint32_t persistent_tg_128;
    uint32_t gpu_core_count;
    uint64_t null_gpu_addr;
    uint64_t prefault_sink_gpu_addr;
    int shader_validation;
    int verify_readonly;
    uint64_t registry_id;
    char device_name[128];
    char gpu_arch[64];
    char os_build[32];
};

static M4KernelMeta dfm_m4_kernel_meta(uint16_t kid) {
    M4KernelMeta m;
    memset(&m, 0, sizeof(m));
    m.inplace_partner = 0xFFFFu;
    m.alias_a = 0xFFu;
    m.alias_b = 0xFFu;

    if (kid <= 11u) {
        int is_w8 = (kid >= 6u);
        uint16_t base = is_w8 ? (uint16_t)(kid - 6u) : kid;
        m.family = is_w8 ? M4_FAM_QMM_W8_GEMV : M4_FAM_QMM_W4_GEMV;
        m.nargs = 6u;
        m.params_len = sizeof(M4QmmParams);
        m.elem_bytes = (base >= 4u) ? 4u : 2u;
        m.is_inplace = (uint8_t)(kid & 1u);
        m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
        m.alias_a = 4u;
        m.alias_b = 5u;
        m.write_mask = (uint16_t)(1u << 5);
        m.aux0 = is_w8 ? 8u : 4u;
        return m;
    }
    if (kid <= 31u) {
        m.nargs = 6u;
        m.params_len = sizeof(M4QmmParams);
        m.is_inplace = (uint8_t)(kid & 1u);
        m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
        m.alias_a = 4u;
        m.alias_b = 5u;
        m.write_mask = (uint16_t)(1u << 5);
        m.aux1 = 64u;
        if (kid <= 23u) {
            m.family = M4_FAM_QMM_W4_NAX;
            m.elem_bytes = 2u;
            uint16_t off = (uint16_t)((kid - 12u) % 6u);
            m.aux0 = (off < 2u) ? 64u : ((off < 4u) ? 128u : 32u);
        } else if (kid <= 27u) {
            m.family = M4_FAM_QMM_W8_NAX;
            m.elem_bytes = 2u;
            m.aux0 = 64u;
        } else if (kid <= 29u) {
            m.family = M4_FAM_QMM_W4_NAX;
            m.elem_bytes = 4u;
            m.aux0 = 32u;
        } else {
            m.family = M4_FAM_QMM_W8_NAX;
            m.elem_bytes = 4u;
            m.aux0 = 32u;
        }
        return m;
    }
    if (kid <= 43u) {
        m.family = M4_FAM_GEMM;
        m.nargs = 4u;
        m.params_len = sizeof(M4GemmParams);
        m.elem_bytes = (kid >= 40u) ? 4u : 2u;
        m.is_inplace = (uint8_t)(kid & 1u);
        m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
        m.alias_a = 2u;
        m.alias_b = 3u;
        m.write_mask = (uint16_t)(1u << 3);
        m.aux0 = (kid >= 40u) ? 32u : 64u;
        m.aux1 = (kid >= 40u) ? 32u : 64u;
        return m;
    }
    switch (kid) {
        case DFM_M4_K_RMS_NORM_BF16:
        case DFM_M4_K_RMS_NORM_F16:
        case DFM_M4_K_RMS_NORM_F32:
            m.family = M4_FAM_RMS_NORM;
            m.nargs = 3u;
            m.params_len = sizeof(M4RmsNormParams);
            m.elem_bytes = (kid == DFM_M4_K_RMS_NORM_F32) ? 4u : 2u;
            m.inplace_partner = (uint16_t)(DFM_M4_K_RMS_NORM_BF16_INPLACE + (kid - DFM_M4_K_RMS_NORM_BF16));
            m.alias_a = 0u;
            m.alias_b = 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_RMS_NORM_BF16_INPLACE:
        case DFM_M4_K_RMS_NORM_F16_INPLACE:
        case DFM_M4_K_RMS_NORM_F32_INPLACE:
            m.family = M4_FAM_RMS_NORM;
            m.nargs = 3u;
            m.params_len = sizeof(M4RmsNormParams);
            m.elem_bytes = (kid == DFM_M4_K_RMS_NORM_F32_INPLACE) ? 4u : 2u;
            m.is_inplace = 1u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_QKV_POST_BF16:
        case DFM_M4_K_QKV_POST_F16:
        case DFM_M4_K_QKV_POST_F32:
            m.family = M4_FAM_QKV_POST;
            m.nargs = 13u;
            m.params_len = sizeof(M4QkvPostParams);
            m.elem_bytes = (kid == DFM_M4_K_QKV_POST_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 5) | (1u << 6) | (1u << 7) | (1u << 10) | (1u << 11));
            return m;
        case DFM_M4_K_FLASH_DECODE_SPLIT_BF16:
        case DFM_M4_K_FLASH_DECODE_SPLIT_F16:
        case DFM_M4_K_FLASH_DECODE_SPLIT_F32:
            m.family = M4_FAM_FLASH_DECODE_SPLIT;
            m.nargs = 7u;
            m.params_len = sizeof(M4FlashDecodeParams);
            m.elem_bytes = (kid == DFM_M4_K_FLASH_DECODE_SPLIT_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 4) | (1u << 5) | (1u << 6));
            return m;
        case DFM_M4_K_FLASH_DECODE_COMBINE_BF16:
        case DFM_M4_K_FLASH_DECODE_COMBINE_F16:
        case DFM_M4_K_FLASH_DECODE_COMBINE_F32:
            m.family = M4_FAM_FLASH_DECODE_COMBINE;
            m.nargs = 3u;
            m.params_len = sizeof(M4FlashDecodeParams);
            m.elem_bytes = (kid == DFM_M4_K_FLASH_DECODE_COMBINE_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_FLASH_PREFILL_D64_BF16:
        case DFM_M4_K_FLASH_PREFILL_D128_BF16:
        case DFM_M4_K_FLASH_PREFILL_D64_F16:
        case DFM_M4_K_FLASH_PREFILL_D128_F16:
        case DFM_M4_K_FLASH_PREFILL_D64_F32:
        case DFM_M4_K_FLASH_PREFILL_D128_F32:
            m.family = M4_FAM_FLASH_PREFILL;
            m.nargs = 5u;
            m.params_len = sizeof(M4FlashPrefillParams);
            m.elem_bytes = (kid >= DFM_M4_K_FLASH_PREFILL_D64_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 4);
            m.aux0 = ((kid - DFM_M4_K_FLASH_PREFILL_D64_BF16) & 1u) ? 128u : 64u;
            return m;
        case DFM_M4_K_SPLIT_SWIGLU_BF16:
        case DFM_M4_K_SPLIT_SWIGLU_F16:
        case DFM_M4_K_SPLIT_SWIGLU_F32:
            m.family = M4_FAM_SPLIT_SWIGLU;
            m.nargs = 2u;
            m.params_len = sizeof(M4SplitSwigluParams);
            m.elem_bytes = (kid == DFM_M4_K_SPLIT_SWIGLU_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_QUANT_DEQUANT_BF16:
        case DFM_M4_K_QUANT_DEQUANT_F16:
        case DFM_M4_K_QUANT_DEQUANT_F32:
            m.family = M4_FAM_QUANT_DEQUANT;
            m.nargs = 4u;
            m.params_len = sizeof(M4QuantDequantParams);
            m.elem_bytes = (kid == DFM_M4_K_QUANT_DEQUANT_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_GATHER_1D:
            m.family = M4_FAM_GATHER_1D;
            m.nargs = 3u;
            m.params_len = sizeof(M4Gather1DParams);
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_COPY_BYTES:
            m.family = M4_FAM_COPY_BYTES;
            m.nargs = 2u;
            m.params_len = sizeof(M4CopyBytesParams);
            m.alias_a = 0u;
            m.alias_b = 1u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_SLICE_ND:
            m.family = M4_FAM_SLICE_ND;
            m.nargs = 2u;
            m.params_len = sizeof(M4SliceNdParams);
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_PUT_SLICE_ND:
            m.family = M4_FAM_PUT_SLICE_ND;
            m.nargs = 3u;
            m.params_len = sizeof(M4PutSliceNdParams);
            m.write_mask = (uint16_t)(1u << 0);
            return m;
        case DFM_M4_K_IOTA_S64:
            m.family = M4_FAM_IOTA_S64;
            m.nargs = 1u;
            m.params_len = sizeof(M4IotaParams);
            m.write_mask = (uint16_t)(1u << 0);
            return m;
        case DFM_M4_K_IOTA_LE_MASK_U8:
            m.family = M4_FAM_IOTA_MASK;
            m.nargs = 2u;
            m.params_len = sizeof(M4IotaMaskParams);
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_ELEM_BINARY_BF16:
        case DFM_M4_K_ELEM_BINARY_F16:
        case DFM_M4_K_ELEM_BINARY_F32:
            m.family = M4_FAM_ELEM_BINARY;
            m.nargs = 3u;
            m.params_len = sizeof(M4ElemBinaryParams);
            m.elem_bytes = (kid == DFM_M4_K_ELEM_BINARY_F32) ? 4u : 2u;
            m.inplace_partner = (uint16_t)(DFM_M4_K_ELEM_BINARY_BF16_INPLACE + (kid - DFM_M4_K_ELEM_BINARY_BF16));
            m.alias_a = 0u;
            m.alias_b = 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_ELEM_BINARY_BF16_INPLACE:
        case DFM_M4_K_ELEM_BINARY_F16_INPLACE:
        case DFM_M4_K_ELEM_BINARY_F32_INPLACE:
            m.family = M4_FAM_ELEM_BINARY;
            m.nargs = 3u;
            m.params_len = sizeof(M4ElemBinaryParams);
            m.elem_bytes = (kid == DFM_M4_K_ELEM_BINARY_F32_INPLACE) ? 4u : 2u;
            m.is_inplace = 1u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_ELEM_UNARY_BF16:
        case DFM_M4_K_ELEM_UNARY_F16:
        case DFM_M4_K_ELEM_UNARY_F32:
            m.family = M4_FAM_ELEM_UNARY;
            m.nargs = 2u;
            m.params_len = sizeof(M4ElemUnaryParams);
            m.elem_bytes = (kid == DFM_M4_K_ELEM_UNARY_F32) ? 4u : 2u;
            m.inplace_partner = (uint16_t)(DFM_M4_K_ELEM_UNARY_BF16_INPLACE + (kid - DFM_M4_K_ELEM_UNARY_BF16));
            m.alias_a = 0u;
            m.alias_b = 1u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_ELEM_UNARY_BF16_INPLACE:
        case DFM_M4_K_ELEM_UNARY_F16_INPLACE:
        case DFM_M4_K_ELEM_UNARY_F32_INPLACE:
            m.family = M4_FAM_ELEM_UNARY;
            m.nargs = 2u;
            m.params_len = sizeof(M4ElemUnaryParams);
            m.elem_bytes = (kid == DFM_M4_K_ELEM_UNARY_F32_INPLACE) ? 4u : 2u;
            m.is_inplace = 1u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_CAST:
            m.family = M4_FAM_CAST;
            m.nargs = 2u;
            m.params_len = sizeof(M4CastParams);
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_ARG_REDUCE:
            m.family = M4_FAM_ARG_REDUCE;
            m.nargs = 2u;
            m.params_len = sizeof(M4ArgReduceParams);
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_QMM_W4_NAX_STAGED64_BF16:
        case DFM_M4_K_QMM_W4_NAX_STAGED64_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_NAX_STAGED64_F16:
        case DFM_M4_K_QMM_W4_NAX_STAGED64_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_STAGED64;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_NAX_STAGED64_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = 64u;
            m.aux1 = 64u;
            return m;
        case DFM_M4_K_ARG_REDUCE_PART:
            m.family = M4_FAM_ARG_REDUCE_PART;
            m.nargs = 3u;
            m.params_len = sizeof(M4ArgReduceParams);
            m.write_mask = (uint16_t)((1u << 1) | (1u << 2));
            return m;
        case DFM_M4_K_ARG_REDUCE_FINAL:
            m.family = M4_FAM_ARG_REDUCE_FINAL;
            m.nargs = 3u;
            m.params_len = sizeof(M4ArgReduceParams);
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_GEMV_G64_F16:
        case DFM_M4_K_QMM_W4_GEMV_G64_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_GEMV_G64;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_GEMV_G64_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64X2_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64X2_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_GEMV_G64X2_F16:
        case DFM_M4_K_QMM_W4_GEMV_G64X2_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_GEMV_G64X2;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_GEMV_G64X2_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_RMS_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_RMS_F16:
            m.family = M4_FAM_QMM_W4_GEMV_G64_FUSED;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmFusedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = 0u; /* RMSNorm + GEMV */
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_F16:
            m.family = M4_FAM_QMM_W4_GEMV_G64_FUSED;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmFusedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = 1u; /* GEMV + SwiGLU */
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_RMS_SWIGLU_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_RMS_SWIGLU_F16:
            m.family = M4_FAM_QMM_W4_GEMV_G64_FUSED;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmFusedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = 2u; /* RMSNorm + GEMV + SwiGLU */
            return m;
        case DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_BF16:
        case DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_F16:
        case DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_F32:
            m.family = M4_FAM_CAUSAL_DEPTHWISE_CONV1D;
            m.nargs = 6u;
            m.params_len = sizeof(M4Conv1dDwParams);
            m.elem_bytes = (kid == DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 4) | (1u << 5));
            return m;
        case DFM_M4_K_RMS_NORM_EX_BF16:
        case DFM_M4_K_RMS_NORM_EX_BF16_INPLACE:
        case DFM_M4_K_RMS_NORM_EX_F16:
        case DFM_M4_K_RMS_NORM_EX_F16_INPLACE:
        case DFM_M4_K_RMS_NORM_EX_F32:
        case DFM_M4_K_RMS_NORM_EX_F32_INPLACE:
            m.family = M4_FAM_RMS_NORM_EX;
            m.nargs = 5u;
            m.params_len = sizeof(M4RmsNormExParams);
            m.elem_bytes = (kid >= DFM_M4_K_RMS_NORM_EX_F32) ? 4u : 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_RMS_NORM_EX_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 0u;
            m.alias_b = 4u;
            m.write_mask = (uint16_t)(1u << 4);
            return m;
        case DFM_M4_K_GATED_DELTA_STEP_BF16:
        case DFM_M4_K_GATED_DELTA_STEP_F16:
        case DFM_M4_K_GATED_DELTA_STEP_F32:
            m.family = M4_FAM_GATED_DELTA_STEP;
            m.nargs = 10u;
            m.params_len = sizeof(M4GatedDeltaParams);
            m.elem_bytes = (kid == DFM_M4_K_GATED_DELTA_STEP_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 8) | (1u << 9));
            m.aux0 = 0u; /* general */
            return m;
        case DFM_M4_K_GATED_DELTA_PACKED_BF16:
        case DFM_M4_K_GATED_DELTA_PACKED_F16:
        case DFM_M4_K_GATED_DELTA_PACKED_F32:
            m.family = M4_FAM_GATED_DELTA_STEP;
            m.nargs = 10u;
            m.params_len = sizeof(M4GatedDeltaParams);
            m.elem_bytes = (kid == DFM_M4_K_GATED_DELTA_PACKED_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 8) | (1u << 9));
            m.aux0 = 1u; /* packed */
            return m;
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_BF16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_F16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_GEMV_SHORTK8;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_GEMV_SHORTK8_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_SHORTK16_BF16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK16_BF16_INPLACE:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK16_F16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK16_F16_INPLACE:
            m.family = M4_FAM_QMM_W4_GEMV_SHORTK16;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_QMM_W4_GEMV_SHORTK16_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_QUANT_GATHER_W4_BF16:
        case DFM_M4_K_QUANT_GATHER_W4_F16:
            m.family = M4_FAM_QUANT_GATHER_W4;
            m.nargs = 10u;
            m.params_len = sizeof(M4QuantGatherW4Params);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_TOP_K_NORM_F32:
        case DFM_M4_K_TOP_K_NORM_BF16:
        case DFM_M4_K_TOP_K_NORM_F16:
            m.family = M4_FAM_TOP_K_NORM;
            m.nargs = 3u;
            m.params_len = sizeof(M4TopKParams);
            m.elem_bytes = (kid == DFM_M4_K_TOP_K_NORM_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 1) | (1u << 2));
            return m;
        case DFM_M4_K_BF16_GEMV_F32:
            m.family = M4_FAM_BF16_GEMV_F32;
            m.nargs = 4u;
            m.params_len = sizeof(M4GemmMixedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_BF16_GEMM_F32:
            m.family = M4_FAM_BF16_GEMM_F32;
            m.nargs = 4u;
            m.params_len = sizeof(M4GemmMixedParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_WEIGHTED_COMBINE_BF16:
        case DFM_M4_K_WEIGHTED_COMBINE_BF16_INPLACE:
        case DFM_M4_K_WEIGHTED_COMBINE_F16:
        case DFM_M4_K_WEIGHTED_COMBINE_F16_INPLACE:
        case DFM_M4_K_WEIGHTED_COMBINE_F32:
        case DFM_M4_K_WEIGHTED_COMBINE_F32_INPLACE:
            m.family = M4_FAM_WEIGHTED_COMBINE;
            m.nargs = 5u;
            m.params_len = sizeof(M4WeightedCombineParams);
            m.elem_bytes = (kid >= DFM_M4_K_WEIGHTED_COMBINE_F32) ? 4u : 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_WEIGHTED_COMBINE_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 2u;
            m.alias_b = 3u;
            m.write_mask = (uint16_t)(1u << 3);
            m.aux0 = (uint16_t)((kid - DFM_M4_K_WEIGHTED_COMBINE_BF16) / 2u); /* 0:bf16, 1:f16, 2:f32 */
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_DEC_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_DEC_F16:
            m.family = M4_FAM_GATHER_QMM_DEC;
            m.nargs = 7u;
            m.params_len = sizeof(M4GatherQmmDecParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 6);
            m.aux1 = 4u;
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_GLU_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_GLU_F16:
            m.family = M4_FAM_GATHER_QMM_GLU;
            m.nargs = 9u;
            m.params_len = sizeof(M4GatherQmmGluParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 8);
            m.aux1 = 4u;
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16_INPLACE:
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_F16:
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_F16_INPLACE:
            m.family = M4_FAM_GATHER_QMM_COMBINE;
            m.nargs = 9u;
            m.params_len = sizeof(M4GatherQmmCombineParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 6u;
            m.alias_b = 7u;
            m.write_mask = (uint16_t)(1u << 7);
            m.aux0 = (uint16_t)((kid - DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16) / 2u); /* 0:bf16, 1:f16 */
            m.aux1 = 4u;
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_BF16_INPLACE:
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_F16:
        case DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_F16_INPLACE:
            m.family = M4_FAM_GATHER_QMM_COMBINE_SHARED;
            m.nargs = 14u;
            m.params_len = sizeof(M4GatherQmmCombineSharedParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 11u;
            m.alias_b = 13u;
            m.write_mask = (uint16_t)(1u << 13);
            m.aux0 = (uint16_t)((kid - DFM_M4_K_GATHER_QMM_W4G64_COMBINE_SHARED_BF16) / 2u); /* 0:bf16, 1:f16 */
            m.aux1 = 4u;
            return m;
        case DFM_M4_K_MOE_ROUTE_PLAN:
            m.family = M4_FAM_MOE_ROUTE_PLAN;
            m.nargs = 4u;
            m.params_len = sizeof(M4MoeRoutePlanParams);
            m.elem_bytes = 4u;
            m.write_mask = (uint16_t)((1u << 1) | (1u << 2) | (1u << 3));
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_EXPERT_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_EXPERT_F16:
            m.family = M4_FAM_GATHER_QMM_EXPERT;
            m.nargs = 9u;
            m.params_len = sizeof(M4GatherQmmExpertParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 8);
            m.aux1 = 4u;
            return m;
        case DFM_M4_K_GATHER_QMM_W4G64_EXPERT_GLU_BF16:
        case DFM_M4_K_GATHER_QMM_W4G64_EXPERT_GLU_F16:
            m.family = M4_FAM_GATHER_QMM_EXPERT_GLU;
            m.nargs = 11u;
            m.params_len = sizeof(M4GatherQmmExpertGluParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 10);
            return m;
        case DFM_M4_K_QKV_POST_EX_BF16:
        case DFM_M4_K_QKV_POST_EX_F16:
        case DFM_M4_K_QKV_POST_EX_F32:
            m.family = M4_FAM_QKV_POST_EX;
            m.nargs = 10u;
            m.params_len = sizeof(M4QkvPostExParams);
            m.elem_bytes = (kid == DFM_M4_K_QKV_POST_EX_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 6) | (1u << 7) | (1u << 8) | (1u << 9));
            return m;
        case DFM_M4_K_FLASH_DECODE_GQA_BF16:
        case DFM_M4_K_FLASH_DECODE_GQA_F16:
        case DFM_M4_K_FLASH_DECODE_GQA_F32:
            m.family = M4_FAM_FLASH_DECODE_GQA;
            m.nargs = 9u;
            m.params_len = sizeof(M4FlashDecodeGqaParams);
            m.elem_bytes = (kid == DFM_M4_K_FLASH_DECODE_GQA_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 6) | (1u << 7) | (1u << 8));
            return m;
        case DFM_M4_K_FLASH_DECODE_GQA_COMBINE_BF16:
        case DFM_M4_K_FLASH_DECODE_GQA_COMBINE_F16:
        case DFM_M4_K_FLASH_DECODE_GQA_COMBINE_F32:
            m.family = M4_FAM_FLASH_DECODE_GQA_COMBINE;
            m.nargs = 4u;
            m.params_len = sizeof(M4FlashDecodeGqaParams);
            m.elem_bytes = (kid == DFM_M4_K_FLASH_DECODE_GQA_COMBINE_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_FLASH_PREFILL_D256_BF16:
        case DFM_M4_K_FLASH_PREFILL_D256_F16:
            m.family = M4_FAM_FLASH_PREFILL_D256;
            m.nargs = 7u;
            m.params_len = sizeof(M4FlashPrefillD256Params);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 6);
            m.aux0 = 256u;
            return m;
        case DFM_M4_K_KEY_COMPRESS_APPEND_BF16:
        case DFM_M4_K_KEY_COMPRESS_APPEND_F16:
        case DFM_M4_K_KEY_COMPRESS_APPEND_F32:
            m.family = M4_FAM_KEY_COMPRESS_APPEND;
            m.nargs = 5u;
            m.params_len = sizeof(M4KeyCompressAppendParams);
            m.elem_bytes = (kid == DFM_M4_K_KEY_COMPRESS_APPEND_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 3) | (1u << 4));
            return m;
        case DFM_M4_K_BLOCK_SCORE_RELU_BF16:
        case DFM_M4_K_BLOCK_SCORE_RELU_F16:
        case DFM_M4_K_BLOCK_SCORE_RELU_F32:
            m.family = M4_FAM_BLOCK_SCORE_RELU;
            m.nargs = 5u;
            m.params_len = sizeof(M4BlockScoreReluParams);
            m.elem_bytes = (kid == DFM_M4_K_BLOCK_SCORE_RELU_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 4);
            return m;
        case DFM_M4_K_TOPK_SELECT_LARGE_F32:
            m.family = M4_FAM_TOPK_SELECT_LARGE_F32;
            m.nargs = 3u;
            m.params_len = sizeof(M4TopkSelectLargeParams);
            m.elem_bytes = 4u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_BF16:
        case DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_F16:
            m.family = M4_FAM_QMM_W4_GEMV_SHORTK8_GMIX;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmShortkGmixParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_GATED_GROUP_MEAN_BF16:
        case DFM_M4_K_GATED_GROUP_MEAN_F16:
        case DFM_M4_K_GATED_GROUP_MEAN_F32:
            m.family = M4_FAM_GATED_GROUP_MEAN;
            m.nargs = 3u;
            m.params_len = sizeof(M4GatedGroupMeanParams);
            m.elem_bytes = (kid == DFM_M4_K_GATED_GROUP_MEAN_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_BCAST_GATED_ADD_BF16:
        case DFM_M4_K_BCAST_GATED_ADD_BF16_INPLACE:
        case DFM_M4_K_BCAST_GATED_ADD_F16:
        case DFM_M4_K_BCAST_GATED_ADD_F16_INPLACE:
        case DFM_M4_K_BCAST_GATED_ADD_F32:
        case DFM_M4_K_BCAST_GATED_ADD_F32_INPLACE:
            m.family = M4_FAM_BCAST_GATED_ADD;
            m.nargs = 4u;
            m.params_len = sizeof(M4BcastGatedAddParams);
            m.elem_bytes = (kid >= DFM_M4_K_BCAST_GATED_ADD_F32) ? 4u : 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_BCAST_GATED_ADD_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 0u;
            m.alias_b = 3u;
            m.write_mask = (uint16_t)(1u << 3);
            return m;
        case DFM_M4_K_QMM_W4_NAX_STAGED64_PART_BF16:
        case DFM_M4_K_QMM_W4_NAX_STAGED64_PART_F16:
            m.family = M4_FAM_QMM_W4_STAGED64_PART;
            m.nargs = 5u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 4);
            m.aux0 = 64u;
            m.aux1 = 64u;
            return m;
        case DFM_M4_K_SPLITK_REDUCE_BF16:
        case DFM_M4_K_SPLITK_REDUCE_BF16_INPLACE:
        case DFM_M4_K_SPLITK_REDUCE_F16:
        case DFM_M4_K_SPLITK_REDUCE_F16_INPLACE:
            m.family = M4_FAM_SPLITK_REDUCE;
            m.nargs = 3u;
            m.params_len = sizeof(M4SplitkReduceParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_SPLITK_REDUCE_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 1u;
            m.alias_b = 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16_INPLACE:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16_INPLACE:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F32:
        case DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F32_INPLACE:
            m.family = M4_FAM_BCAST_GATED_ADD_RMS_NORM;
            m.nargs = 6u;
            m.params_len = sizeof(M4BcastGatedAddRmsNormParams);
            m.elem_bytes = (kid >= DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F32) ? 4u : 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 0u;
            m.alias_b = 4u;
            m.write_mask = (uint16_t)((1u << 4) | (1u << 5));
            return m;
        case DFM_M4_K_GATED_DELTA_STEP_NORM_BF16:
        case DFM_M4_K_GATED_DELTA_STEP_NORM_F16:
        case DFM_M4_K_GATED_DELTA_STEP_NORM_F32:
            m.family = M4_FAM_GATED_DELTA_STEP_NORM;
            m.nargs = 11u;
            m.params_len = sizeof(M4GatedDeltaNormParams);
            m.elem_bytes = (kid == DFM_M4_K_GATED_DELTA_STEP_NORM_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 9) | (1u << 10));
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_NARROW_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_NARROW_F16:
            m.family = M4_FAM_QMM_W4_GEMV_G64_NARROW;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            return m;
        case DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_AUX_BF16:
        case DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_AUX_F16:
            m.family = M4_FAM_QMM_W4_GEMV_G64_SWIGLU_AUX;
            m.nargs = 9u;
            m.params_len = sizeof(M4QmmSwigluAuxParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)((1u << 7) | (1u << 8));
            return m;
        case DFM_M4_K_KV_COMPACT_PATH_BF16:
        case DFM_M4_K_KV_COMPACT_PATH_F16:
        case DFM_M4_K_KV_COMPACT_PATH_F32:
            m.family = M4_FAM_KV_COMPACT_PATH;
            m.nargs = 5u;
            m.params_len = sizeof(M4KvCompactPathParams);
            m.elem_bytes = (kid == DFM_M4_K_KV_COMPACT_PATH_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 3) | (1u << 4));
            return m;
        case DFM_M4_K_GATED_DELTA_VERIFY_TREE_BF16:
        case DFM_M4_K_GATED_DELTA_VERIFY_TREE_F16:
        case DFM_M4_K_GATED_DELTA_VERIFY_TREE_F32:
            m.family = M4_FAM_GATED_DELTA_VERIFY_TREE;
            m.nargs = 13u;
            m.params_len = sizeof(M4GatedDeltaVerifyTreeParams);
            m.elem_bytes = (kid == DFM_M4_K_GATED_DELTA_VERIFY_TREE_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)((1u << 9) | (1u << 10) | (1u << 11) | (1u << 12));
            return m;
        case DFM_M4_K_GATED_DELTA_COMMIT_PATH_BF16:
        case DFM_M4_K_GATED_DELTA_COMMIT_PATH_F16:
        case DFM_M4_K_GATED_DELTA_COMMIT_PATH_F32:
            m.family = M4_FAM_GATED_DELTA_COMMIT_PATH;
            m.nargs = 5u;
            m.params_len = sizeof(M4GatedDeltaCommitPathParams);
            m.elem_bytes = (kid == DFM_M4_K_GATED_DELTA_COMMIT_PATH_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 4);
            return m;
        case DFM_M4_K_TOP_K_RADIX_ZERO:
            m.family = M4_FAM_TOP_K_RADIX_ZERO;
            m.nargs = 2u;
            m.params_len = sizeof(M4TopKRadixParams);
            m.elem_bytes = 4u;
            m.write_mask = (uint16_t)((1u << 0) | (1u << 1));
            return m;
        case DFM_M4_K_TOP_K_RADIX_HIST:
            m.family = M4_FAM_TOP_K_RADIX_HIST;
            m.nargs = 2u;
            m.params_len = sizeof(M4TopKRadixParams);
            m.elem_bytes = 4u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_TOP_K_RADIX_COMPACT:
            m.family = M4_FAM_TOP_K_RADIX_COMPACT;
            m.nargs = 5u;
            m.params_len = sizeof(M4TopKRadixParams);
            m.elem_bytes = 4u;
            m.write_mask = (uint16_t)((1u << 2) | (1u << 3) | (1u << 4));
            return m;
        case DFM_M4_K_TOP_K_RADIX_SORT:
            m.family = M4_FAM_TOP_K_RADIX_SORT;
            m.nargs = 5u;
            m.params_len = sizeof(M4TopKRadixParams);
            m.elem_bytes = 4u;
            m.write_mask = (uint16_t)((1u << 3) | (1u << 4));
            return m;
        case DFM_M4_K_QMM_MXFP4_GEMV_BF16:
        case DFM_M4_K_QMM_MXFP4_GEMV_BF16_INPLACE:
        case DFM_M4_K_QMM_MXFP4_GEMV_F16:
        case DFM_M4_K_QMM_MXFP4_GEMV_F16_INPLACE:
        case DFM_M4_K_QMM_MXFP4_GEMV_F32:
        case DFM_M4_K_QMM_MXFP4_GEMV_F32_INPLACE: {
            uint16_t off = (uint16_t)(kid - DFM_M4_K_QMM_MXFP4_GEMV_BF16);
            m.family = M4_FAM_QMM_MXFP4_GEMV;
            m.nargs = 5u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = (off >= 4u) ? 4u : 2u;
            m.is_inplace = (uint8_t)(off & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 3u;
            m.alias_b = 4u;
            m.write_mask = (uint16_t)(1u << 4);
            return m;
        }
        case DFM_M4_K_QMM_MXFP4_NAX_BF16:
        case DFM_M4_K_QMM_MXFP4_NAX_BF16_INPLACE:
        case DFM_M4_K_QMM_MXFP4_NAX_F16:
        case DFM_M4_K_QMM_MXFP4_NAX_F16_INPLACE:
        case DFM_M4_K_QMM_MXFP4_NAX_F32:
        case DFM_M4_K_QMM_MXFP4_NAX_F32_INPLACE: {
            uint16_t off = (uint16_t)(kid - DFM_M4_K_QMM_MXFP4_NAX_BF16);
            m.family = M4_FAM_QMM_MXFP4_NAX;
            m.nargs = 5u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = (off >= 4u) ? 4u : 2u;
            m.is_inplace = (uint8_t)(off & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 3u;
            m.alias_b = 4u;
            m.write_mask = (uint16_t)(1u << 4);
            m.aux0 = (off >= 4u) ? 32u : 64u;
            m.aux1 = (off >= 4u) ? 32u : 64u;
            return m;
        }
        case DFM_M4_K_QUANT_DEQUANT_MXFP4_BF16:
        case DFM_M4_K_QUANT_DEQUANT_MXFP4_F16:
        case DFM_M4_K_QUANT_DEQUANT_MXFP4_F32:
            m.family = M4_FAM_QUANT_DEQUANT_MXFP4;
            m.nargs = 3u;
            m.params_len = sizeof(M4QuantDequantParams);
            m.elem_bytes = (kid == DFM_M4_K_QUANT_DEQUANT_MXFP4_F32) ? 4u : 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_GEMM_NT_BF16_64X128:
        case DFM_M4_K_GEMM_NT_BF16_64X128_INPLACE:
        case DFM_M4_K_GEMM_NN_BF16_64X128:
        case DFM_M4_K_GEMM_NN_BF16_64X128_INPLACE:
        case DFM_M4_K_GEMM_NT_F16_64X128:
        case DFM_M4_K_GEMM_NT_F16_64X128_INPLACE:
        case DFM_M4_K_GEMM_NN_F16_64X128:
        case DFM_M4_K_GEMM_NN_F16_64X128_INPLACE: {
            uint16_t off = (uint16_t)(kid - DFM_M4_K_GEMM_NT_BF16_64X128);
            m.family = M4_FAM_GEMM;
            m.nargs = 4u;
            m.params_len = sizeof(M4GemmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)(off & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 2u;
            m.alias_b = 3u;
            m.write_mask = (uint16_t)(1u << 3);
            m.aux0 = 64u;
            m.aux1 = 128u;
            return m;
        }
        case DFM_M4_K_QMM_W3_GEMV_BF16:
        case DFM_M4_K_QMM_W3_GEMV_BF16_INPLACE:
        case DFM_M4_K_QMM_W3_GEMV_F16:
        case DFM_M4_K_QMM_W3_GEMV_F16_INPLACE:
        case DFM_M4_K_QMM_W3_GEMV_F32:
        case DFM_M4_K_QMM_W3_GEMV_F32_INPLACE:
        case DFM_M4_K_QMM_W6_GEMV_BF16:
        case DFM_M4_K_QMM_W6_GEMV_BF16_INPLACE:
        case DFM_M4_K_QMM_W6_GEMV_F16:
        case DFM_M4_K_QMM_W6_GEMV_F16_INPLACE:
        case DFM_M4_K_QMM_W6_GEMV_F32:
        case DFM_M4_K_QMM_W6_GEMV_F32_INPLACE: {
            int is_w6 = (kid >= DFM_M4_K_QMM_W6_GEMV_BF16);
            uint16_t base = is_w6 ? DFM_M4_K_QMM_W6_GEMV_BF16 : DFM_M4_K_QMM_W3_GEMV_BF16;
            uint16_t off = (uint16_t)(kid - base);
            m.family = is_w6 ? M4_FAM_QMM_W6_GEMV : M4_FAM_QMM_W3_GEMV;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = (off >= 4u) ? 4u : 2u;
            m.is_inplace = (uint8_t)(off & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = 4u;
            return m;
        }
        case DFM_M4_K_QMM_W3_NAX_BF16:
        case DFM_M4_K_QMM_W3_NAX_BF16_INPLACE:
        case DFM_M4_K_QMM_W3_NAX_F16:
        case DFM_M4_K_QMM_W3_NAX_F16_INPLACE:
        case DFM_M4_K_QMM_W3_NAX_F32:
        case DFM_M4_K_QMM_W3_NAX_F32_INPLACE:
        case DFM_M4_K_QMM_W6_NAX_BF16:
        case DFM_M4_K_QMM_W6_NAX_BF16_INPLACE:
        case DFM_M4_K_QMM_W6_NAX_F16:
        case DFM_M4_K_QMM_W6_NAX_F16_INPLACE:
        case DFM_M4_K_QMM_W6_NAX_F32:
        case DFM_M4_K_QMM_W6_NAX_F32_INPLACE: {
            int is_w6 = (kid >= DFM_M4_K_QMM_W6_NAX_BF16);
            uint16_t base = is_w6 ? DFM_M4_K_QMM_W6_NAX_BF16 : DFM_M4_K_QMM_W3_NAX_BF16;
            uint16_t off = (uint16_t)(kid - base);
            m.family = is_w6 ? M4_FAM_QMM_W6_NAX : M4_FAM_QMM_W3_NAX;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = (off >= 4u) ? 4u : 2u;
            m.is_inplace = (uint8_t)(off & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 4u;
            m.alias_b = 5u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = (off >= 4u) ? 32u : 64u;
            m.aux1 = 64u;
            return m;
        }
        case DFM_M4_K_GATHER_QMM_W3_DEC_BF16:
        case DFM_M4_K_GATHER_QMM_W3_DEC_F16:
        case DFM_M4_K_GATHER_QMM_W6_DEC_BF16:
        case DFM_M4_K_GATHER_QMM_W6_DEC_F16:
            m.family = M4_FAM_GATHER_QMM_DEC;
            m.nargs = 7u;
            m.params_len = sizeof(M4GatherQmmDecParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 6);
            m.aux1 = (kid >= DFM_M4_K_GATHER_QMM_W6_DEC_BF16) ? 6u : 3u;
            return m;
        case DFM_M4_K_GATHER_QMM_W3_GLU_BF16:
        case DFM_M4_K_GATHER_QMM_W3_GLU_F16:
            m.family = M4_FAM_GATHER_QMM_GLU;
            m.nargs = 9u;
            m.params_len = sizeof(M4GatherQmmGluParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 8);
            m.aux1 = 3u;
            return m;
        case DFM_M4_K_GATHER_QMM_W3_COMBINE_BF16:
        case DFM_M4_K_GATHER_QMM_W3_COMBINE_BF16_INPLACE:
        case DFM_M4_K_GATHER_QMM_W3_COMBINE_F16:
        case DFM_M4_K_GATHER_QMM_W3_COMBINE_F16_INPLACE:
            m.family = M4_FAM_GATHER_QMM_COMBINE;
            m.nargs = 9u;
            m.params_len = sizeof(M4GatherQmmCombineParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_GATHER_QMM_W3_COMBINE_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 6u;
            m.alias_b = 7u;
            m.write_mask = (uint16_t)(1u << 7);
            m.aux0 = (uint16_t)((kid - DFM_M4_K_GATHER_QMM_W3_COMBINE_BF16) / 2u); /* 0:bf16, 1:f16 */
            m.aux1 = 3u;
            return m;
        case DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_BF16:
        case DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_BF16_INPLACE:
        case DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_F16:
        case DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_F16_INPLACE:
            m.family = M4_FAM_GATHER_QMM_COMBINE_SHARED;
            m.nargs = 14u;
            m.params_len = sizeof(M4GatherQmmCombineSharedParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)((kid - DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_BF16) & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 11u;
            m.alias_b = 13u;
            m.write_mask = (uint16_t)(1u << 13);
            m.aux0 = (uint16_t)((kid - DFM_M4_K_GATHER_QMM_W3_COMBINE_SHARED_BF16) / 2u); /* 0:bf16, 1:f16 */
            m.aux1 = 3u;
            return m;
        case DFM_M4_K_GATHER_QMM_W3_EXPERT_BF16:
        case DFM_M4_K_GATHER_QMM_W3_EXPERT_F16:
        case DFM_M4_K_GATHER_QMM_W6_EXPERT_BF16:
        case DFM_M4_K_GATHER_QMM_W6_EXPERT_F16:
            m.family = M4_FAM_GATHER_QMM_EXPERT;
            m.nargs = 9u;
            m.params_len = sizeof(M4GatherQmmExpertParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 8);
            m.aux1 = (kid >= DFM_M4_K_GATHER_QMM_W6_EXPERT_BF16) ? 6u : 3u;
            return m;
        case DFM_M4_K_QMM_MXFP4_HW_F16:
        case DFM_M4_K_QMM_MXFP4_HW_F16_INPLACE:
            m.family = M4_FAM_QMM_MXFP4_HW_F16;
            m.nargs = 5u;
            m.params_len = sizeof(M4QmmParams);
            m.elem_bytes = 2u;
            m.is_inplace = (uint8_t)(kid == DFM_M4_K_QMM_MXFP4_HW_F16_INPLACE);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : DFM_M4_K_QMM_MXFP4_HW_F16_INPLACE;
            m.alias_a = 3u;
            m.alias_b = 4u;
            m.write_mask = (uint16_t)(1u << 4);
            m.aux0 = 64u;
            m.aux1 = 64u;
            return m;
        case DFM_M4_K_GEMM_FP8_E4M3_NT:
        case DFM_M4_K_GEMM_FP8_E4M3_NT_INPLACE:
        case DFM_M4_K_GEMM_FP8_E4M3_NN:
        case DFM_M4_K_GEMM_FP8_E4M3_NN_INPLACE:
        case DFM_M4_K_GEMM_FP8_E5M2_NT:
        case DFM_M4_K_GEMM_FP8_E5M2_NT_INPLACE:
        case DFM_M4_K_GEMM_FP8_E5M2_NN:
        case DFM_M4_K_GEMM_FP8_E5M2_NN_INPLACE:
        case DFM_M4_K_GEMM_FP8_E4M3_NT_64X128:
        case DFM_M4_K_GEMM_FP8_E4M3_NT_64X128_INPLACE:
        case DFM_M4_K_GEMM_FP8_E4M3_NN_64X128:
        case DFM_M4_K_GEMM_FP8_E4M3_NN_64X128_INPLACE:
        case DFM_M4_K_GEMM_FP8_E5M2_NT_64X128:
        case DFM_M4_K_GEMM_FP8_E5M2_NT_64X128_INPLACE:
        case DFM_M4_K_GEMM_FP8_E5M2_NN_64X128:
        case DFM_M4_K_GEMM_FP8_E5M2_NN_64X128_INPLACE: {
            int is_wide = (kid >= DFM_M4_K_GEMM_FP8_E4M3_NT_64X128);
            uint16_t base = is_wide ? DFM_M4_K_GEMM_FP8_E4M3_NT_64X128 : DFM_M4_K_GEMM_FP8_E4M3_NT;
            uint16_t off = (uint16_t)(kid - base);
            m.family = M4_FAM_GEMM_V2_FP8;
            m.nargs = 4u;
            m.params_len = sizeof(M4GemmV2Params);
            m.elem_bytes = 1u;
            m.is_inplace = (uint8_t)(off & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 2u;
            m.alias_b = 3u;
            m.write_mask = (uint16_t)(1u << 3);
            m.aux0 = is_wide ? 128u : 64u;
            m.aux1 = (uint16_t)((((off / 2u) % 2u) == 0u) ? 1u : 0u); /* 1=NT, 0=NN */
            return m;
        }
        case DFM_M4_K_GEMM_INT8_NT:
        case DFM_M4_K_GEMM_INT8_NT_INPLACE:
        case DFM_M4_K_GEMM_INT8_NN:
        case DFM_M4_K_GEMM_INT8_NN_INPLACE:
        case DFM_M4_K_GEMM_INT8_NT_64X128:
        case DFM_M4_K_GEMM_INT8_NT_64X128_INPLACE:
        case DFM_M4_K_GEMM_INT8_NN_64X128:
        case DFM_M4_K_GEMM_INT8_NN_64X128_INPLACE: {
            int is_wide = (kid >= DFM_M4_K_GEMM_INT8_NT_64X128);
            uint16_t base = is_wide ? DFM_M4_K_GEMM_INT8_NT_64X128 : DFM_M4_K_GEMM_INT8_NT;
            uint16_t off = (uint16_t)(kid - base);
            m.family = M4_FAM_GEMM_V2_INT8;
            m.nargs = 4u;
            m.params_len = sizeof(M4GemmV2Params);
            m.elem_bytes = 1u;
            m.is_inplace = (uint8_t)(off & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 2u;
            m.alias_b = 3u;
            m.write_mask = (uint16_t)(1u << 3);
            m.aux0 = is_wide ? 128u : 64u;
            m.aux1 = (uint16_t)((off < 2u) ? 1u : 0u); /* 1=NT, 0=NN */
            return m;
        }
        case DFM_M4_K_QMM_INT8_W4_NAX:
        case DFM_M4_K_QMM_INT8_W2_NAX:
            m.family = M4_FAM_QMM_INT8_SUBBYTE;
            m.nargs = 4u;
            m.params_len = sizeof(M4GemmV2Params);
            m.elem_bytes = 1u;
            m.write_mask = (uint16_t)(1u << 3);
            m.aux0 = 64u;
            m.aux1 = (kid == DFM_M4_K_QMM_INT8_W4_NAX) ? 4u : 2u;
            return m;
        case DFM_M4_K_GEMM_FP8_E4M3_NT_PERSIST:
            m.family = M4_FAM_GEMM_V2_FP8_PERSIST;
            m.nargs = 4u;
            m.params_len = sizeof(M4GemmV2Params);
            m.elem_bytes = 1u;
            m.write_mask = (uint16_t)(1u << 3);
            m.aux0 = 64u;
            m.aux1 = 1u;
            return m;
        case DFM_M4_K_PREFAULT_PAGES:
            m.family = M4_FAM_PREFAULT_PAGES;
            m.nargs = 2u;
            m.params_len = sizeof(M4PrefaultPagesParams);
            m.elem_bytes = 1u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        case DFM_M4_K_Q6G64_TO_Q2G64_MSE_BF16:
        case DFM_M4_K_Q6G64_TO_Q2G64_MSE_F16:
        case DFM_M4_K_Q4G64_TO_Q2G64_MSE_BF16:
        case DFM_M4_K_Q4G64_TO_Q2G64_MSE_F16:
            m.family = M4_FAM_QMM_TO_Q2_G64_MSE;
            m.nargs = 5u;
            m.params_len = sizeof(M4Q2ShortlistParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)((1u << 3) | (1u << 4));
            m.aux0 = (kid >= DFM_M4_K_Q4G64_TO_Q2G64_MSE_BF16) ? 4u : 6u;
            return m;
        case DFM_M4_K_Q2_G64_PASS1_TOP2_BF16:
        case DFM_M4_K_Q2_G64_PASS1_TOP2_F16:
            m.family = M4_FAM_Q2_G64_PASS1_TOP2;
            m.nargs = 5u;
            m.params_len = sizeof(M4Q2ShortlistParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)((1u << 3) | (1u << 4));
            return m;
        case DFM_M4_K_Q2_PASS2_RERANK_W6G64_BF16:
        case DFM_M4_K_Q2_PASS2_RERANK_W6G64_F16:
        case DFM_M4_K_Q2_PASS2_RERANK_W4G64_BF16:
        case DFM_M4_K_Q2_PASS2_RERANK_W4G64_F16:
            m.family = M4_FAM_Q2_PASS2_RERANK;
            m.nargs = 7u;
            m.params_len = sizeof(M4Q2ShortlistParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 6);
            m.aux0 = (kid >= DFM_M4_K_Q2_PASS2_RERANK_W4G64_BF16) ? 4u : 6u;
            return m;
        case DFM_M4_K_GEMM_NT_BF16_PART:
        case DFM_M4_K_GEMM_NN_BF16_PART:
        case DFM_M4_K_GEMM_NT_F16_PART:
        case DFM_M4_K_GEMM_NN_F16_PART:
            m.family = M4_FAM_GEMM_SPLITK_PART;
            m.nargs = 3u;
            m.params_len = sizeof(M4GemmParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 2);
            m.aux0 = 64u;
            m.aux1 = 64u;
            return m;
        case DFM_M4_K_SPLITK_REDUCE_F32:
        case DFM_M4_K_SPLITK_REDUCE_F32_INPLACE:
            m.family = M4_FAM_SPLITK_REDUCE;
            m.nargs = 3u;
            m.params_len = sizeof(M4SplitkReduceParams);
            m.elem_bytes = 4u;
            m.is_inplace = (uint8_t)(kid == DFM_M4_K_SPLITK_REDUCE_F32_INPLACE);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : DFM_M4_K_SPLITK_REDUCE_F32_INPLACE;
            m.alias_a = 1u;
            m.alias_b = 2u;
            m.write_mask = (uint16_t)(1u << 2);
            return m;
        case DFM_M4_K_GEMM_F32A_NT_BF16_PART:
        case DFM_M4_K_GEMM_F32A_NN_BF16_PART:
        case DFM_M4_K_GEMM_F32A_NT_F16_PART:
        case DFM_M4_K_GEMM_F32A_NN_F16_PART:
            m.family = M4_FAM_GEMM_SPLITK_PART;
            m.nargs = 3u;
            m.params_len = sizeof(M4GemmParams);
            m.elem_bytes = 4u;
            m.write_mask = (uint16_t)(1u << 2);
            m.aux0 = 32u;
            m.aux1 = 32u;
            return m;
        case DFM_M4_K_GDN_PRECOMPUTE_BF16:
        case DFM_M4_K_GDN_PRECOMPUTE_F16:
            m.family = M4_FAM_GDN_PRECOMPUTE;
            m.nargs = 8u;
            m.params_len = sizeof(M4GatedDeltaParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)((1u << 6) | (1u << 7));
            return m;
        case DFM_M4_K_GDN_SCAN_BF16:
        case DFM_M4_K_GDN_SCAN_F16:
            m.family = M4_FAM_GDN_SCAN;
            m.nargs = 5u;
            m.params_len = sizeof(M4GatedDeltaParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)((1u << 3) | (1u << 4));
            return m;
        case DFM_M4_K_QMM_W4G64_NAX_GMIX_BF16:
        case DFM_M4_K_QMM_W4G64_NAX_GMIX_F16:
        case DFM_M4_K_QMM_W8G64_NAX_GMIX_BF16:
        case DFM_M4_K_QMM_W8G64_NAX_GMIX_F16:
            m.family = M4_FAM_QMM_NAX_GMIX;
            m.nargs = 6u;
            m.params_len = sizeof(M4QmmNaxGmixParams);
            m.elem_bytes = 2u;
            m.write_mask = (uint16_t)(1u << 5);
            m.aux0 = (kid >= DFM_M4_K_QMM_W8G64_NAX_GMIX_BF16) ? 8u : 4u;
            return m;
        case DFM_M4_K_HADAMARD32_BF16:
        case DFM_M4_K_HADAMARD32_BF16_INPLACE:
        case DFM_M4_K_HADAMARD32_F16:
        case DFM_M4_K_HADAMARD32_F16_INPLACE:
        case DFM_M4_K_HADAMARD32_F32:
        case DFM_M4_K_HADAMARD32_F32_INPLACE: {
            uint16_t off = (uint16_t)(kid - DFM_M4_K_HADAMARD32_BF16);
            m.family = M4_FAM_HADAMARD32;
            m.nargs = 2u;
            m.params_len = sizeof(M4Hadamard32Params);
            m.elem_bytes = (off >= 4u) ? 4u : 2u;
            m.is_inplace = (uint8_t)(off & 1u);
            m.inplace_partner = m.is_inplace ? 0xFFFFu : (uint16_t)(kid + 1u);
            m.alias_a = 0u;
            m.alias_b = 1u;
            m.write_mask = (uint16_t)(1u << 1);
            return m;
        }
        default:
            return m;
    }
}
