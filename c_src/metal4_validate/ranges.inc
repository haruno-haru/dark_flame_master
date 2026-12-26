/* Overflow-checked arithmetic, buffer range resolution, and parameter check helpers. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
#endif

static inline int dfm_m4_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return 1;
    }
    if (a > UINT64_MAX / b) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static inline int dfm_m4_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static inline int dfm_m4_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t *out) {
    uint64_t ab = 0;
    return dfm_m4_mul_u64(a, b, &ab) && dfm_m4_mul_u64(ab, c, out);
}

static inline int dfm_m4_mul4_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t *out) {
    uint64_t abc = 0;
    return dfm_m4_mul3_u64(a, b, c, &abc) && dfm_m4_mul_u64(abc, d, out);
}

static inline uint64_t dfm_m4_ceil_div_u64(uint64_t a, uint64_t b) {
    if (b == 0u || a == 0u) return 0u;
    return (a - 1u) / b + 1u;
}

static inline int dfm_m4_align16_u64(uint64_t a, uint64_t *out) {
    if (a > UINT64_MAX - 15u) return 0;
    *out = (a + 15u) & ~(uint64_t)15u;
    return 1;
}

typedef struct {
    void *mtl_buf;
    uint64_t abs_offset;
    uint64_t rel_offset;
    uint64_t length;
    uint8_t space;
    uint8_t flags;
    uint8_t is_null;
    uint8_t is_persistent;
    uint16_t slot;
} DfmM4ResolvedArg;

static int32_t dfm_m4_resolve_arg(
    const DfmM4Ctx *ctx,
    const DfmM4Arg *arg,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    DfmM4ResolvedArg *out
) {
    const DfmM4BufBinding *b = NULL;
    if (arg->reserved != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    if (arg->space == DFM_M4_SPACE_NULL) {
        if (arg->slot != 0u || arg->offset != 0u || arg->length != 0u) {
            return DFM_M4_E_BOUNDS;
        }
        out->mtl_buf = ctx->null_buf;
        out->abs_offset = 0;
        out->rel_offset = 0;
        out->length = 0;
        out->space = arg->space;
        out->flags = arg->flags;
        out->is_null = 1;
        out->is_persistent = 0;
        out->slot = 0;
        return DFM_M4_OK;
    } else if (arg->space == DFM_M4_SPACE_IN) {
        if (arg->slot >= num_inputs) return DFM_M4_E_BOUNDS;
        b = &inputs[arg->slot];
    } else if (arg->space == DFM_M4_SPACE_OUT) {
        if (arg->slot >= num_outputs) return DFM_M4_E_BOUNDS;
        b = &outputs[arg->slot];
    } else if (arg->space == DFM_M4_SPACE_SCRATCH) {
        b = scratch;
    } else {
        return DFM_M4_E_BOUNDS;
    }

    if (!b || !b->supported) {
        return DFM_M4_E_UNSUPPORTED;
    }
    /* Strict overflow-safe logical bounds validation (disallow offset >= logical_len on nonempty buffers). */
    if ((b->logical_len > 0u && arg->offset >= b->logical_len) ||
        arg->offset > b->logical_len ||
        arg->length > b->logical_len - arg->offset) {
        return DFM_M4_E_BOUNDS;
    }
    if (b->mtl_buf == NULL) {
        if (arg->offset != 0 || arg->length != 0) {
            return DFM_M4_E_UNSUPPORTED;
        }
        out->mtl_buf = ctx->null_buf;
        out->abs_offset = 0;
        out->rel_offset = 0;
        out->length = 0;
        out->space = arg->space;
        out->flags = arg->flags;
        out->is_null = 1;
        out->is_persistent = 0;
        out->slot = arg->slot;
        return DFM_M4_OK;
    }
    /*
     * Overflow-safe physical MTLBuffer capacity check (mandatory for slab sub-bindings).
     * Metal requires setBuffer offset < buffer.length for every active binding.
     */
    if (b->base_offset >= b->mtl_cap ||
        arg->offset >= b->mtl_cap - b->base_offset ||
        arg->length > b->mtl_cap - b->base_offset - arg->offset) {
        return DFM_M4_E_BOUNDS;
    }
    if (arg->length == 0u) {
        out->mtl_buf = ctx->null_buf;
        out->abs_offset = 0;
        out->rel_offset = 0;
        out->length = 0;
        out->space = arg->space;
        out->flags = arg->flags;
        out->is_null = 1;
        out->is_persistent = 0;
        out->slot = arg->slot;
        return DFM_M4_OK;
    }
    out->mtl_buf = b->mtl_buf;
    out->abs_offset = b->base_offset + arg->offset;
    out->rel_offset = arg->offset;
    out->length = arg->length;
    out->space = arg->space;
    out->flags = arg->flags;
    out->is_null = 0;
    out->is_persistent = b->persistent;
    out->slot = arg->slot;
    return DFM_M4_OK;
}

static int dfm_m4_ranges_overlap(const DfmM4ResolvedArg *a, const DfmM4ResolvedArg *b) {
    if (a->is_null || b->is_null) return 0;
    if (a->mtl_buf != b->mtl_buf) return 0;
    if (a->length == 0 || b->length == 0) return 0;
    uint64_t a_end = a->abs_offset + a->length;
    uint64_t b_end = b->abs_offset + b->length;
    return (a->abs_offset < b_end) && (b->abs_offset < a_end);
}

static int dfm_m4_binding_overlaps_arg(const DfmM4BufBinding *b, const DfmM4ResolvedArg *a) {
    if (!b || !b->supported || b->mtl_buf == NULL || b->logical_len == 0u) return 0;
    if (!a || a->is_null || a->mtl_buf == NULL || a->length == 0u) return 0;
    if (b->mtl_buf != a->mtl_buf) return 0;
    uint64_t b_end = 0, a_end = 0;
    if (!dfm_m4_add_u64(b->base_offset, b->logical_len, &b_end) ||
        !dfm_m4_add_u64(a->abs_offset, a->length, &a_end)) {
        return 1;
    }
    return (b->base_offset < a_end) && (a->abs_offset < b_end);
}

static int dfm_m4_bindings_overlap(const DfmM4BufBinding *a, const DfmM4BufBinding *b) {
    if (!a || !b || !a->supported || !b->supported) return 0;
    if (a->mtl_buf == NULL || b->mtl_buf == NULL) return 0;
    if (a->logical_len == 0u || b->logical_len == 0u) return 0;
    if (a->mtl_buf != b->mtl_buf) return 0;
    uint64_t a_end = 0, b_end = 0;
    if (!dfm_m4_add_u64(a->base_offset, a->logical_len, &a_end) ||
        !dfm_m4_add_u64(b->base_offset, b->logical_len, &b_end)) {
        return 1;
    }
    return (a->base_offset < b_end) && (b->base_offset < a_end);
}

static int dfm_m4_binding_within(const DfmM4BufBinding *inner, const DfmM4BufBinding *outer) {
    if (!inner || !outer || !inner->supported || !outer->supported) return 0;
    if (inner->mtl_buf == NULL || outer->mtl_buf == NULL) return 0;
    if (inner->mtl_buf != outer->mtl_buf) return 0;
    if (inner->logical_len == 0u) return 1;
    uint64_t in_end = 0, out_end = 0;
    if (!dfm_m4_add_u64(inner->base_offset, inner->logical_len, &in_end) ||
        !dfm_m4_add_u64(outer->base_offset, outer->logical_len, &out_end)) {
        return 0;
    }
    return (inner->base_offset >= outer->base_offset && in_end <= out_end) ? 1 : 0;
}

typedef struct {
    uint64_t s;
    uint64_t e;
} M4ByteRange;

typedef struct {
    M4ByteRange *items;
    size_t count;
    size_t cap;
    M4ByteRange stack_buf[64];
} M4RangeSet;

static void dfm_m4_rset_init(M4RangeSet *rs) {
    rs->items = rs->stack_buf;
    rs->count = 0;
    rs->cap = 64;
}

static void dfm_m4_rset_destroy(M4RangeSet *rs) {
    if (rs->items != rs->stack_buf) {
        free(rs->items);
    }
    rs->items = rs->stack_buf;
    rs->count = 0;
    rs->cap = 64;
}

static int dfm_m4_rset_covers(const M4RangeSet *rs, uint64_t s, uint64_t e) {
    if (s >= e) return 1;
    size_t lo = 0, hi = rs->count;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (rs->items[mid].e <= s) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (lo < rs->count && rs->items[lo].s <= s && rs->items[lo].e >= e) ? 1 : 0;
}

static int dfm_m4_rset_add(M4RangeSet *rs, uint64_t s, uint64_t e) {
    if (s >= e) return 1;
    size_t pos = 0;
    while (pos < rs->count && rs->items[pos].e < s) {
        pos++;
    }
    size_t end_pos = pos;
    uint64_t ns = s, ne = e;
    while (end_pos < rs->count && rs->items[end_pos].s <= ne) {
        if (rs->items[end_pos].s < ns) ns = rs->items[end_pos].s;
        if (rs->items[end_pos].e > ne) ne = rs->items[end_pos].e;
        end_pos++;
    }
    size_t removed = end_pos - pos;
    size_t new_count = rs->count - removed + 1u;
    if (new_count > rs->cap) {
        size_t new_cap = rs->cap * 2u;
        while (new_cap < new_count) new_cap *= 2u;
        M4ByteRange *nb = (M4ByteRange *)malloc(new_cap * sizeof(M4ByteRange));
        if (!nb) return 0;
        memcpy(nb, rs->items, rs->count * sizeof(M4ByteRange));
        if (rs->items != rs->stack_buf) free(rs->items);
        rs->items = nb;
        rs->cap = new_cap;
    }
    if (end_pos < rs->count) {
        memmove(&rs->items[pos + 1u], &rs->items[end_pos], (rs->count - end_pos) * sizeof(M4ByteRange));
    }
    rs->items[pos].s = ns;
    rs->items[pos].e = ne;
    rs->count = new_count;
    return 1;
}

static inline int dfm_m4_f32_is_pos_finite(uint32_t bits) {
    uint32_t exp = bits & 0x7F800000u;
    return ((bits & 0x80000000u) == 0u) && (exp != 0u) && (exp != 0x7F800000u);
}

static inline int dfm_m4_f32_is_pos_normal_f16(uint32_t bits) {
    /* IEEE-754 binary16 positive normal finite range: [2^-14, 65504.0]. */
    return ((bits & 0x80000000u) == 0u) && (bits >= 0x38800000u) && (bits <= 0x477FE000u);
}

static inline int dfm_m4_f32_is_finite_f16(uint32_t bits) {
    return (bits & 0x7FFFFFFFu) <= 0x477FE000u;
}

static inline int dfm_m4_f32_is_nonneg_finite(uint32_t bits) {
    return ((bits & 0x7F800000u) != 0x7F800000u) &&
           (((bits & 0x80000000u) == 0u) || ((bits & 0x7FFFFFFFu) == 0u));
}

static inline int dfm_m4_need_buf(const DfmM4ResolvedArg *ra, uint64_t req_bytes, uint64_t align_bytes) {
    if (req_bytes == 0u) return 1;
    if (ra->is_null || ra->length < req_bytes) return 0;
    if (align_bytes > 1u && (ra->abs_offset % align_bytes) != 0u) return 0;
    return 1;
}

static inline uint32_t dfm_m4_cast_eb(uint32_t code) {
    switch (code) {
        case 0u: case 1u: return 2u;
        case 2u: case 3u: case 6u: return 4u;
        case 4u: return 8u;
        case 5u: return 1u;
        default: return 0u;
    }
}

static inline uint32_t dfm_m4_arg_in_eb(uint32_t code) {
    switch (code) {
        case 0u: case 1u: return 2u;
        case 2u: case 3u: return 4u;
        case 4u: return 8u;
        default: return 0u;
    }
}

typedef struct {
    const DfmM4Ctx *ctx;
    const M4KernelMeta *meta;
    const DfmM4Cmd *cmd;
    uint64_t tg_total;
    const DfmM4ResolvedArg *rargs;
    uint16_t rmask;
    uint16_t wmask;
    uint16_t full_wmask;
    uint64_t *read_bytes;
    uint64_t *write_bytes;
} M4ParamValCtx;
