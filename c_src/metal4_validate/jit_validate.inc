/* Runtime-compiled JIT kernel descriptor audit, aliasing, and command validation. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
#endif

typedef struct {
    uint8_t nargs;
    uint8_t inpl_src_arg;
    uint16_t eff_rmask;
    uint16_t eff_wmask;
    uint16_t full_wmask;
    uint64_t read_bytes[DFM_M4_MAX_ARGS];
    uint64_t write_bytes[DFM_M4_MAX_ARGS];
    void *pso;
    uint32_t max_tg;
} M4CmdFacts;

int32_t dfm_m4_jit_desc_audit(const DfmM4JitKernelDesc *desc) {
    if (!desc) return DFM_M4_E_BOUNDS;
    if (desc->desc_abi != DFM_M4_JIT_DESC_ABI) return DFM_M4_E_BOUNDS;
    if (desc->nargs < 1u || desc->nargs > DFM_M4_MAX_ARGS) return DFM_M4_E_BOUNDS;
    if (desc->params_len < 4u || desc->params_len > DFM_M4_MAX_PARAMS ||
        (desc->params_len & 3u) != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    if ((desc->flags & ~(DFM_M4_JIT_F_GRID_STRIDE | DFM_M4_JIT_F_IDX32)) != 0u ||
        (desc->flags & DFM_M4_JIT_F_GRID_STRIDE) == 0u) {
        return DFM_M4_E_BOUNDS;
    }
    if (desc->tg_multiple != 1u && desc->tg_multiple != 32u) return DFM_M4_E_BOUNDS;
    if (desc->tg_max < desc->tg_multiple || desc->tg_max > 1024u ||
        (desc->tg_max % desc->tg_multiple) != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    if (desc->key_tag == 0u) return DFM_M4_E_BOUNDS;

    uint32_t nwords = (uint32_t)desc->params_len / 4u;
    uint16_t exp_rmask = 0u;
    uint16_t exp_wmask = 0u;
    uint16_t exp_fmask = 0u;

    for (uint8_t a = 0; a < desc->nargs; a++) {
        const DfmM4JitArgDesc *ad = &desc->args[a];
        if (ad->const_elems == 0u) return DFM_M4_E_BOUNDS;
        if (ad->access == 0u ||
            (ad->access & ~(DFM_M4_ARG_READ | DFM_M4_ARG_WRITE)) != 0u) {
            return DFM_M4_E_BOUNDS;
        }
        if (ad->full_write > 1u) return DFM_M4_E_BOUNDS;
        if (ad->full_write != 0u && (ad->access & DFM_M4_ARG_WRITE) == 0u) {
            return DFM_M4_E_BOUNDS;
        }
        if (ad->elem_bytes != 1u && ad->elem_bytes != 2u &&
            ad->elem_bytes != 4u && ad->elem_bytes != 8u) {
            return DFM_M4_E_BOUNDS;
        }
        if (ad->align == 0u || ad->align > 16u ||
            (ad->align & (uint8_t)(ad->align - 1u)) != 0u ||
            ad->align < ad->elem_bytes) {
            return DFM_M4_E_BOUNDS;
        }
        if (ad->ndyn > DFM_M4_JIT_MAX_DYN) return DFM_M4_E_BOUNDS;
        for (uint8_t i = 0; i < ad->ndyn; i++) {
            if ((uint32_t)ad->dyn_word[i] >= nwords) return DFM_M4_E_BOUNDS;
        }
        for (uint8_t i = ad->ndyn; i < DFM_M4_JIT_MAX_DYN; i++) {
            if (ad->dyn_word[i] != 0xFFu) return DFM_M4_E_BOUNDS;
        }
        for (uint8_t r = 0; r < 7u; r++) {
            if (ad->reserved[r] != 0u) return DFM_M4_E_BOUNDS;
        }
        if ((ad->access & DFM_M4_ARG_READ) != 0u) exp_rmask |= (uint16_t)(1u << a);
        if ((ad->access & DFM_M4_ARG_WRITE) != 0u) exp_wmask |= (uint16_t)(1u << a);
        if (ad->full_write != 0u) exp_fmask |= (uint16_t)(1u << a);
    }

    for (uint8_t a = desc->nargs; a < DFM_M4_MAX_ARGS; a++) {
        const uint8_t *raw = (const uint8_t *)&desc->args[a];
        for (size_t k = 0; k < sizeof(DfmM4JitArgDesc); k++) {
            if (raw[k] != 0u) return DFM_M4_E_BOUNDS;
        }
    }

    if (exp_wmask == 0u) return DFM_M4_E_BOUNDS;
    if (desc->read_mask != exp_rmask ||
        desc->write_mask != exp_wmask ||
        desc->full_write_mask != exp_fmask) {
        return DFM_M4_E_BOUNDS;
    }

    if (desc->alias_a != 0xFFu || desc->alias_b != 0xFFu) {
        if (desc->alias_a >= desc->nargs || desc->alias_b >= desc->nargs ||
            desc->alias_a == desc->alias_b) {
            return DFM_M4_E_BOUNDS;
        }
        const DfmM4JitArgDesc *aa = &desc->args[desc->alias_a];
        const DfmM4JitArgDesc *ab = &desc->args[desc->alias_b];
        if (aa->access != DFM_M4_ARG_READ || ab->full_write != 1u) {
            return DFM_M4_E_BOUNDS;
        }
        if (aa->elem_bytes != ab->elem_bytes ||
            aa->const_elems != ab->const_elems ||
            aa->ndyn != ab->ndyn ||
            memcmp(aa->dyn_word, ab->dyn_word, DFM_M4_JIT_MAX_DYN) != 0) {
            return DFM_M4_E_BOUNDS;
        }
    }
    return DFM_M4_OK;
}

/*
 * Resolves strict MSL Section 5.2 in-place aliasing for a runtime-compiled kernel command.
 * Shared identically between Pass 1 (validation) and Pass 2 (encoding).
 */
static int32_t dfm_m4_prepare_jit_bindings(
    const DfmM4Ctx *ctx,
    const DfmM4Cmd *cmd,
    const DfmM4JitView *jv,
    DfmM4ResolvedArg *rargs,
    int *out_use_inplace,
    void **out_pso,
    uint32_t *out_max_tg,
    uint8_t *out_inpl_src_arg
) {
    const DfmM4JitKernelDesc *desc = jv->desc;
    int use_inplace = 0;
    void *pso = jv->pso;
    uint32_t max_tg = jv->max_tg;
    if (max_tg > desc->tg_max) max_tg = desc->tg_max;
    uint8_t inpl_src_arg = 0xFFu;

    if (cmd->kernel_inplace == 0xFFFFu) {
        if (cmd->alias_a != 0xFFu || cmd->alias_b != 0xFFu || cmd->cmd_flags != 0u) {
            return DFM_M4_E_BOUNDS;
        }
    } else if (cmd->kernel_inplace == cmd->kernel_id) {
        if (desc->alias_a == 0xFFu || desc->alias_b == 0xFFu ||
            cmd->alias_a != desc->alias_a || cmd->alias_b != desc->alias_b ||
            cmd->cmd_flags != DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL) {
            return DFM_M4_E_BOUNDS;
        }
        const DfmM4ResolvedArg *ra = &rargs[cmd->alias_a];
        const DfmM4ResolvedArg *rb = &rargs[cmd->alias_b];
        int same_exact = (!ra->is_null && !rb->is_null &&
                          ra->mtl_buf == rb->mtl_buf &&
                          ra->abs_offset == rb->abs_offset &&
                          ra->length == rb->length);
        if (same_exact) {
            if (jv->pso_inplace == NULL) {
                return DFM_M4_E_UNSUPPORTED;
            }
            use_inplace = 1;
            pso = jv->pso_inplace;
            max_tg = jv->max_tg_inplace;
            if (max_tg > desc->tg_max) max_tg = desc->tg_max;
            inpl_src_arg = cmd->alias_a;
            rargs[cmd->alias_a].mtl_buf = ctx->null_buf;
            rargs[cmd->alias_a].abs_offset = 0;
            rargs[cmd->alias_a].rel_offset = 0;
            rargs[cmd->alias_a].length = 0;
            rargs[cmd->alias_a].is_null = 1;
            rargs[cmd->alias_a].is_persistent = 0;
        }
    } else {
        return DFM_M4_E_BOUNDS;
    }

    if (out_use_inplace) *out_use_inplace = use_inplace;
    if (out_pso) *out_pso = pso;
    if (out_max_tg) *out_max_tg = max_tg;
    if (out_inpl_src_arg) *out_inpl_src_arg = inpl_src_arg;
    return DFM_M4_OK;
}

static int32_t dfm_m4_validate_jit_cmd(
    const DfmM4JitKernelDesc *desc,
    const DfmM4Cmd *cmd,
    const DfmM4ResolvedArg *rargs,
    int use_inplace,
    uint32_t eff_max_tg,
    M4CmdFacts *facts
) {
    if (eff_max_tg == 0u ||
        cmd->tg[0] > eff_max_tg ||
        (cmd->tg[0] % desc->tg_multiple) != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    uint64_t grid_prod = 0u, total_threads = 0u;
    if (!dfm_m4_mul3_u64(cmd->grid[0], cmd->grid[1], cmd->grid[2], &grid_prod) ||
        !dfm_m4_mul_u64(grid_prod, cmd->tg[0], &total_threads) ||
        total_threads > UINT32_MAX) {
        return DFM_M4_E_BOUNDS;
    }

    facts->nargs = desc->nargs;
    facts->eff_rmask = desc->read_mask;
    facts->eff_wmask = desc->write_mask;
    facts->full_wmask = desc->full_write_mask;
    memset(facts->read_bytes, 0, sizeof(facts->read_bytes));
    memset(facts->write_bytes, 0, sizeof(facts->write_bytes));

    uint64_t fp_bytes_arr[DFM_M4_MAX_ARGS];
    memset(fp_bytes_arr, 0, sizeof(fp_bytes_arr));

    for (uint8_t a = 0; a < desc->nargs; a++) {
        const DfmM4JitArgDesc *ad = &desc->args[a];
        uint64_t elems = ad->const_elems;
        for (uint8_t i = 0; i < ad->ndyn; i++) {
            uint32_t w = 0u;
            memcpy(&w, cmd->params + (size_t)ad->dyn_word[i] * 4u, sizeof(w));
            if (!dfm_m4_mul_u64(elems, (uint64_t)w, &elems)) {
                return DFM_M4_E_BOUNDS;
            }
        }
        if ((desc->flags & DFM_M4_JIT_F_IDX32) != 0u && elems > UINT32_MAX) {
            return DFM_M4_E_BOUNDS;
        }
        uint64_t fp_bytes = 0u;
        if (!dfm_m4_mul_u64(elems, (uint64_t)ad->elem_bytes, &fp_bytes)) {
            return DFM_M4_E_BOUNDS;
        }
        fp_bytes_arr[a] = fp_bytes;

        const DfmM4ResolvedArg *check_ra = (use_inplace && a == cmd->alias_a)
            ? &rargs[cmd->alias_b]
            : &rargs[a];
        if (!dfm_m4_need_buf(check_ra, fp_bytes, (uint64_t)ad->align)) {
            return DFM_M4_E_BOUNDS;
        }
        if ((desc->read_mask & (uint16_t)(1u << a)) != 0u) {
            facts->read_bytes[a] = fp_bytes;
        }
        if ((desc->write_mask & (uint16_t)(1u << a)) != 0u) {
            facts->write_bytes[a] = fp_bytes;
        }
    }

    if (use_inplace) {
        facts->eff_rmask &= (uint16_t)~(1u << cmd->alias_a);
        facts->read_bytes[cmd->alias_a] = 0u;
        facts->eff_rmask |= (uint16_t)(1u << cmd->alias_b);
        facts->read_bytes[cmd->alias_b] = fp_bytes_arr[cmd->alias_b];
    }
    return DFM_M4_OK;
}
