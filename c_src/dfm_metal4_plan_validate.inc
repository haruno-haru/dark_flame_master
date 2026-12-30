/*
 * Pure-C11 Metal 4 plan validator and kernel metadata table.
 *
 * Included by c_src/dfm_metal4_bridge.m (single-TU static inlining with zero
 * runtime overhead) and by standalone pure-C11 sanitizer/fuzz tests on both
 * macOS and Linux without Objective-C or Metal.framework.
 */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_bridge.m or pure-C validator tests"
#endif

#include "metal4_validate/kernel_names.inc"
#include "metal4_validate/kernel_meta.inc"
#include "metal4_validate/ranges.inc"
#include "metal4_validate/params_gemm_quant.inc"
#include "metal4_validate/params_attention.inc"
#include "metal4_validate/params_kv_qkv.inc"
#include "metal4_validate/params_moe.inc"
#include "metal4_validate/params_norm_recurrence.inc"
#include "metal4_validate/params_elementwise.inc"

/*
 * Validates shader parameter block against resolved argument footprints, alignments,
 * exact dispatch geometry, intra-argument write safety, and authoritative read/write
 * roles. Outputs exact per-argument read_bytes and full_write_bytes for sequential
 * initialization and plan-wide donation liveness tracking.
 */
static int32_t dfm_m4_validate_kernel_params(
    const DfmM4Ctx *ctx,
    const M4KernelMeta *meta,
    const DfmM4Cmd *cmd,
    uint64_t tg_total,
    const DfmM4ResolvedArg *rargs,
    uint16_t *out_eff_read_mask,
    uint16_t *out_eff_write_mask,
    uint16_t *out_full_write_mask,
    uint64_t out_read_bytes[DFM_M4_MAX_ARGS],
    uint64_t out_write_bytes[DFM_M4_MAX_ARGS]
) {
    memset(out_read_bytes, 0, sizeof(uint64_t) * DFM_M4_MAX_ARGS);
    memset(out_write_bytes, 0, sizeof(uint64_t) * DFM_M4_MAX_ARGS);

    if (meta->family != M4_FAM_QMM_W4_STAGED64 &&
        meta->family != M4_FAM_QMM_W4_STAGED64_PART) {
        if (cmd->tg[1] != 1u || cmd->tg[2] != 1u) {
            return DFM_M4_E_BOUNDS;
        }
    }

    M4ParamValCtx vc;
    vc.ctx = ctx;
    vc.meta = meta;
    vc.cmd = cmd;
    vc.tg_total = tg_total;
    vc.rargs = rargs;
    vc.rmask = 0u;
    vc.wmask = meta->write_mask;
    vc.full_wmask = 0u;
    vc.read_bytes = out_read_bytes;
    vc.write_bytes = out_write_bytes;

    int32_t rc = dfm_m4_validate_params_gemm_quant(&vc);
    if (rc < 0) rc = dfm_m4_validate_params_attention(&vc);
    if (rc < 0) rc = dfm_m4_validate_params_kv_qkv(&vc);
    if (rc < 0) rc = dfm_m4_validate_params_moe(&vc);
    if (rc < 0) rc = dfm_m4_validate_params_norm_recurrence(&vc);
    if (rc < 0) rc = dfm_m4_validate_params_elementwise(&vc);
    if (rc < 0) return DFM_M4_E_UNSUPPORTED;
    if (rc != DFM_M4_OK) return rc;

    *out_eff_read_mask = vc.rmask;
    *out_eff_write_mask = vc.wmask;
    *out_full_write_mask = vc.full_wmask;
    return DFM_M4_OK;
}

/*
 * Resolves in-place / skip-if-same-buf / commutative donated-b rewrite for one command.
 * Shared identically between Pass 1 (validation) and Pass 2 (encoding).
 */
static int32_t dfm_m4_prepare_cmd_bindings(
    const DfmM4Ctx *ctx,
    const DfmM4Cmd *cmd,
    const M4KernelMeta *base_meta,
    DfmM4ResolvedArg *rargs,
    uint16_t *out_eff_kernel,
    int *out_skip,
    uint8_t *out_inpl_src_arg
) {
    uint16_t eff_kernel = cmd->kernel_id;
    int skip = 0;
    uint8_t inpl_src_arg = 0xFFu;

    if (cmd->alias_a != 0xFFu || cmd->alias_b != 0xFFu) {
        if (cmd->alias_a >= cmd->nargs || cmd->alias_b >= cmd->nargs || cmd->alias_a == cmd->alias_b) {
            return DFM_M4_E_BOUNDS;
        }
        if (cmd->alias_a != base_meta->alias_a || cmd->alias_b != base_meta->alias_b) {
            return DFM_M4_E_BOUNDS;
        }
        const DfmM4ResolvedArg *ra = &rargs[cmd->alias_a];
        const DfmM4ResolvedArg *rb = &rargs[cmd->alias_b];
        int same_exact = (!ra->is_null && !rb->is_null &&
                          ra->mtl_buf == rb->mtl_buf &&
                          ra->abs_offset == rb->abs_offset &&
                          ra->length == rb->length);
        if (same_exact) {
            if ((cmd->cmd_flags & DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF) != 0u) {
                if (cmd->kernel_id != DFM_M4_K_COPY_BYTES) return DFM_M4_E_BOUNDS;
                skip = 1;
            } else if (cmd->kernel_inplace != 0xFFFFu) {
                if (cmd->kernel_inplace != base_meta->inplace_partner) {
                    return DFM_M4_E_BOUNDS;
                }
                int allow_inplace = 1;
                if (base_meta->family == M4_FAM_ELEM_BINARY &&
                    cmd->params_len == sizeof(M4ElemBinaryParams)) {
                    M4ElemBinaryParams bp;
                    memcpy(&bp, cmd->params, sizeof(bp));
                    if (bp.a_is_scalar != 0u) {
                        allow_inplace = 0;
                    }
                } else if ((base_meta->family == M4_FAM_QMM_W4_GEMV ||
                            base_meta->family == M4_FAM_QMM_W8_GEMV ||
                            base_meta->family == M4_FAM_QMM_W3_GEMV ||
                            base_meta->family == M4_FAM_QMM_W6_GEMV ||
                            base_meta->family == M4_FAM_QMM_W4_NAX ||
                            base_meta->family == M4_FAM_QMM_W8_NAX ||
                            base_meta->family == M4_FAM_QMM_W3_NAX ||
                            base_meta->family == M4_FAM_QMM_W6_NAX ||
                            base_meta->family == M4_FAM_QMM_W4_STAGED64 ||
                            base_meta->family == M4_FAM_QMM_W4_GEMV_G64 ||
                            base_meta->family == M4_FAM_QMM_W4_GEMV_G64X2 ||
                            base_meta->family == M4_FAM_QMM_W4_GEMV_SHORTK8 ||
                            base_meta->family == M4_FAM_QMM_W4_GEMV_SHORTK16 ||
                            base_meta->family == M4_FAM_QMM_MXFP4_GEMV ||
                            base_meta->family == M4_FAM_QMM_MXFP4_NAX ||
                            base_meta->family == M4_FAM_QMM_MXFP4_HW_F16) &&
                           cmd->params_len == sizeof(M4QmmParams)) {
                    M4QmmParams qp;
                    memcpy(&qp, cmd->params, sizeof(qp));
                    if (qp.epilogue != 1u) {
                        allow_inplace = 0;
                    }
                } else if (base_meta->family == M4_FAM_GEMM &&
                           cmd->params_len == sizeof(M4GemmParams)) {
                    M4GemmParams gp;
                    memcpy(&gp, cmd->params, sizeof(gp));
                    if (gp.epilogue != 1u) {
                        allow_inplace = 0;
                    }
                } else if ((base_meta->family == M4_FAM_GEMM_V2_FP8 ||
                            base_meta->family == M4_FAM_GEMM_V2_INT8) &&
                           cmd->params_len == sizeof(M4GemmV2Params)) {
                    M4GemmV2Params vp;
                    memcpy(&vp, cmd->params, sizeof(vp));
                    if (vp.epilogue != 1u) {
                        allow_inplace = 0;
                    }
                } else if (base_meta->family == M4_FAM_WEIGHTED_COMBINE &&
                           cmd->params_len == sizeof(M4WeightedCombineParams)) {
                    M4WeightedCombineParams wp;
                    memcpy(&wp, cmd->params, sizeof(wp));
                    if (wp.epilogue != 1u || wp.res_dtype != base_meta->aux0) {
                        allow_inplace = 0;
                    }
                } else if (base_meta->family == M4_FAM_GATHER_QMM_COMBINE &&
                           cmd->params_len == sizeof(M4GatherQmmCombineParams)) {
                    M4GatherQmmCombineParams cp;
                    memcpy(&cp, cmd->params, sizeof(cp));
                    if (cp.epilogue != 1u || cp.res_dtype != base_meta->aux0) {
                        allow_inplace = 0;
                    }
                } else if (base_meta->family == M4_FAM_GATHER_QMM_COMBINE_SHARED &&
                           cmd->params_len == sizeof(M4GatherQmmCombineSharedParams)) {
                    M4GatherQmmCombineSharedParams csp;
                    memcpy(&csp, cmd->params, sizeof(csp));
                    if ((csp.flags & 8u) == 0u) {
                        allow_inplace = 0;
                    }
                } else if (base_meta->family == M4_FAM_SPLITK_REDUCE &&
                           cmd->params_len == sizeof(M4SplitkReduceParams)) {
                    M4SplitkReduceParams sp;
                    memcpy(&sp, cmd->params, sizeof(sp));
                    if (sp.epilogue != 1u) {
                        allow_inplace = 0;
                    }
                }
                if (allow_inplace) {
                    if (ctx->psos[cmd->kernel_inplace] == NULL) {
                        return DFM_M4_E_UNSUPPORTED;
                    }
                    eff_kernel = cmd->kernel_inplace;
                    inpl_src_arg = cmd->alias_a;
                    if ((cmd->cmd_flags & DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL) != 0u) {
                        rargs[cmd->alias_a].mtl_buf = ctx->null_buf;
                        rargs[cmd->alias_a].abs_offset = 0;
                        rargs[cmd->alias_a].rel_offset = 0;
                        rargs[cmd->alias_a].length = 0;
                        rargs[cmd->alias_a].is_null = 1;
                        rargs[cmd->alias_a].is_persistent = 0;
                    }
                }
            }
        } else if (base_meta->family == M4_FAM_ELEM_BINARY &&
                   !base_meta->is_inplace &&
                   cmd->kernel_inplace == base_meta->inplace_partner &&
                   cmd->kernel_inplace != 0xFFFFu &&
                   cmd->params_len == sizeof(M4ElemBinaryParams)) {
            /* Commutative donated-b swap: add(0), mul(2), max(4), min(5) when b == out and a != out. */
            M4ElemBinaryParams bp;
            memcpy(&bp, cmd->params, sizeof(bp));
            if ((bp.op == 0u || bp.op == 2u || bp.op == 4u || bp.op == 5u) &&
                bp.a_is_scalar == 0u && bp.b_is_scalar == 0u && (bp.flags & 1u) == 0u &&
                !rargs[1].is_null && !rargs[2].is_null &&
                rargs[1].mtl_buf == rargs[2].mtl_buf &&
                rargs[1].abs_offset == rargs[2].abs_offset &&
                rargs[1].length == rargs[2].length &&
                !dfm_m4_ranges_overlap(&rargs[0], &rargs[2])) {
                if (ctx->psos[cmd->kernel_inplace] == NULL) {
                    return DFM_M4_E_UNSUPPORTED;
                }
                eff_kernel = cmd->kernel_inplace;
                inpl_src_arg = 1u;
                rargs[1] = rargs[0];
                rargs[0].mtl_buf = ctx->null_buf;
                rargs[0].abs_offset = 0;
                rargs[0].rel_offset = 0;
                rargs[0].length = 0;
                rargs[0].is_null = 1;
                rargs[0].is_persistent = 0;
            }
        }
    } else {
        if ((cmd->cmd_flags & (DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF | DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL)) != 0u ||
            cmd->kernel_inplace != 0xFFFFu) {
            return DFM_M4_E_BOUNDS;
        }
    }

    *out_eff_kernel = eff_kernel;
    *out_skip = skip;
    if (out_inpl_src_arg) *out_inpl_src_arg = inpl_src_arg;
    return DFM_M4_OK;
}

#include "metal4_validate/jit_validate.inc"

static int32_t dfm_m4_validate_plan_internal(
    const DfmM4Ctx *ctx,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    const DfmM4JitView *jit_kernels,
    uint32_t num_jit_kernels,
    uint32_t *out_active_cmds,
    DfmM4PlanHdr *out_hdr,
    int *out_has_jit
) {
    if (!ctx || !plan_data || plan_len < sizeof(DfmM4PlanHdr) ||
        (num_inputs > 0u && !inputs) || (num_outputs > 0u && !outputs) ||
        (num_jit_kernels > 0u && !jit_kernels)) {
        return DFM_M4_E_BOUNDS;
    }

    DfmM4PlanHdr hdr;
    memcpy(&hdr, plan_data, sizeof(hdr));
    if (hdr.magic != DFM_M4_PLAN_MAGIC ||
        hdr.plan_abi != DFM_M4_PLAN_ABI ||
        hdr.ncmd > DFM_M4_MAX_CMDS ||
        (hdr.flags & ~(DFM_M4_PLAN_FLAG_FLUSH | DFM_M4_PLAN_FLAG_CONCURRENT)) != 0u) {
        return DFM_M4_E_BOUNDS;
    }
    size_t expected_len = sizeof(DfmM4PlanHdr) + (size_t)hdr.ncmd * sizeof(DfmM4Cmd);
    if (plan_len != expected_len) {
        return DFM_M4_E_BOUNDS;
    }
    if (hdr.scratch_bytes > 0u) {
        if (!scratch || !scratch->supported || scratch->logical_len < hdr.scratch_bytes) {
            return DFM_M4_E_BOUNDS;
        }
    }

    /* Audit every supplied runtime kernel descriptor once per plan validation. */
    for (uint32_t j = 0; j < num_jit_kernels; j++) {
        if (jit_kernels[j].desc == NULL ||
            jit_kernels[j].pso == NULL ||
            dfm_m4_jit_desc_audit(jit_kernels[j].desc) != DFM_M4_OK) {
            return DFM_M4_E_UNSUPPORTED;
        }
    }

    /* Clamp effective scratch logical extent strictly to hdr.scratch_bytes. */
    DfmM4BufBinding eff_scratch;
    memset(&eff_scratch, 0, sizeof(eff_scratch));
    if (scratch != NULL) {
        eff_scratch = *scratch;
        if (eff_scratch.logical_len > hdr.scratch_bytes) {
            eff_scratch.logical_len = hdr.scratch_bytes;
        }
    }

    /* Reject physically overlapping distinct output buffers or scratch aliasing inputs/outputs. */
    for (uint32_t j = 0; j < num_outputs; j++) {
        for (uint32_t k = j + 1u; k < num_outputs; k++) {
            if (dfm_m4_bindings_overlap(&outputs[j], &outputs[k])) {
                return DFM_M4_E_UNSUPPORTED;
            }
        }
        if (hdr.scratch_bytes > 0u && dfm_m4_bindings_overlap(&eff_scratch, &outputs[j])) {
            return DFM_M4_E_UNSUPPORTED;
        }
    }
    if (hdr.scratch_bytes > 0u) {
        for (uint32_t k = 0; k < num_inputs; k++) {
            if (dfm_m4_bindings_overlap(&eff_scratch, &inputs[k])) {
                return DFM_M4_E_UNSUPPORTED;
            }
        }
    }

    uint8_t out_def_stack[64];
    uint8_t out_rd_stack[64];
    uint8_t in_ow_stack[64];
    uint32_t aliased_in_stack[64];
    uint8_t *out_defined = (num_outputs <= 64u)
        ? out_def_stack
        : (uint8_t *)calloc(num_outputs > 0u ? num_outputs : 1u, 1u);
    uint8_t *out_readable = (num_outputs <= 64u)
        ? out_rd_stack
        : (uint8_t *)calloc(num_outputs > 0u ? num_outputs : 1u, 1u);
    uint8_t *in_overwritten = (num_inputs <= 64u)
        ? in_ow_stack
        : (uint8_t *)calloc(num_inputs > 0u ? num_inputs : 1u, 1u);
    uint32_t *aliased_in = (num_inputs <= 64u)
        ? aliased_in_stack
        : (uint32_t *)malloc((size_t)(num_inputs > 0u ? num_inputs : 1u) * sizeof(uint32_t));
    if (!out_defined || !out_readable || !in_overwritten || !aliased_in) {
        if (out_defined && out_defined != out_def_stack) free(out_defined);
        if (out_readable && out_readable != out_rd_stack) free(out_readable);
        if (in_overwritten && in_overwritten != in_ow_stack) free(in_overwritten);
        if (aliased_in && aliased_in != aliased_in_stack) free(aliased_in);
        return DFM_M4_E_ENCODE;
    }
    if (out_defined == out_def_stack && num_outputs > 0u) memset(out_def_stack, 0, num_outputs);
    if (out_readable == out_rd_stack && num_outputs > 0u) memset(out_rd_stack, 0, num_outputs);
    if (in_overwritten == in_ow_stack && num_inputs > 0u) memset(in_ow_stack, 0, num_inputs);

    /*
     * Precompute:
     * 1) out_readable[j]: output j is zero-byte or fully backed by an input (donated).
     * 2) aliased_in[0..n_aliased_in): exact subset of inputs physically overlapping any output.
     *    Because scratch is already verified disjoint from all inputs, only writes to SPACE_OUT
     *    can overwrite an input, and only inputs in aliased_in[] can ever be affected.
     */
    uint32_t n_aliased_in = 0u;
    for (uint32_t j = 0; j < num_outputs; j++) {
        if (outputs[j].logical_len == 0u) {
            out_readable[j] = 1u;
        }
    }
    for (uint32_t k = 0; k < num_inputs; k++) {
        int any_ov = 0;
        for (uint32_t j = 0; j < num_outputs; j++) {
            if (outputs[j].logical_len == 0u) continue;
            if (dfm_m4_bindings_overlap(&outputs[j], &inputs[k])) {
                any_ov = 1;
                if (!out_readable[j] && dfm_m4_binding_within(&outputs[j], &inputs[k])) {
                    out_readable[j] = 1u;
                }
            }
        }
        if (any_ov) {
            aliased_in[n_aliased_in++] = k;
        }
    }

    M4RangeSet scr_init;
    dfm_m4_rset_init(&scr_init);

    typedef struct {
        uint32_t pairs;
        uint32_t E;
        uint32_t bm;
        uint32_t max_tiles;
        DfmM4ResolvedArg sp_arg;
        DfmM4ResolvedArg td_arg;
        DfmM4ResolvedArg nt_arg;
    } M4MoeRouteTrack;
    M4MoeRouteTrack route_plans[64];
    uint32_t num_route_plans = 0u;

    const uint8_t *cmd_bytes = plan_data + sizeof(DfmM4PlanHdr);
    uint32_t active_cmds = 0;
    int has_jit = 0;
    int32_t rc = DFM_M4_OK;

    for (uint32_t ci = 0; ci < hdr.ncmd; ci++) {
        DfmM4Cmd cmd;
        memcpy(&cmd, cmd_bytes + (size_t)ci * sizeof(DfmM4Cmd), sizeof(cmd));

        DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
        DfmM4ResolvedArg orig_rargs[DFM_M4_MAX_ARGS];
        M4CmdFacts facts;
        memset(&facts, 0, sizeof(facts));
        facts.inpl_src_arg = 0xFFu;

        if (cmd.kernel_id >= DFM_M4_JIT_BASE) {
            uint32_t j = (uint32_t)cmd.kernel_id - DFM_M4_JIT_BASE;
            if (j >= num_jit_kernels) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            const DfmM4JitView *jv = &jit_kernels[j];
            const DfmM4JitKernelDesc *desc = jv->desc;
            if (cmd.nargs != desc->nargs ||
                cmd.params_len != desc->params_len ||
                cmd.reserved != desc->key_tag ||
                cmd.grid[0] == 0u || cmd.grid[1] != 1u || cmd.grid[2] != 1u ||
                cmd.tg[0] == 0u || cmd.tg[1] != 1u || cmd.tg[2] != 1u) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }

            for (uint8_t a = 0; a < cmd.nargs; a++) {
                rc = dfm_m4_resolve_arg(
                    ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, &eff_scratch, &rargs[a]
                );
                if (rc != DFM_M4_OK) break;
            }
            if (rc != DFM_M4_OK) break;
            memcpy(orig_rargs, rargs, (size_t)cmd.nargs * sizeof(DfmM4ResolvedArg));

            int use_inplace = 0;
            rc = dfm_m4_prepare_jit_bindings(
                ctx, &cmd, jv, rargs, &use_inplace, &facts.pso, &facts.max_tg, &facts.inpl_src_arg
            );
            if (rc != DFM_M4_OK) break;

            rc = dfm_m4_validate_jit_cmd(desc, &cmd, rargs, use_inplace, facts.max_tg, &facts);
            if (rc != DFM_M4_OK) break;
            has_jit = 1;
        } else {
            if (cmd.kernel_id >= DFM_M4_KERNEL_COUNT) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            if (ctx->psos[cmd.kernel_id] == NULL) {
                rc = DFM_M4_E_UNSUPPORTED;
                break;
            }
            M4KernelMeta base_meta = dfm_m4_kernel_meta(cmd.kernel_id);
            if (base_meta.family == M4_FAM_UNKNOWN) {
                rc = DFM_M4_E_UNSUPPORTED;
                break;
            }
            if (cmd.nargs != base_meta.nargs ||
                cmd.nargs == 0 || cmd.nargs > DFM_M4_MAX_ARGS ||
                cmd.params_len != base_meta.params_len ||
                cmd.params_len > DFM_M4_MAX_PARAMS ||
                cmd.reserved != 0u ||
                (cmd.cmd_flags & ~(DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF | DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL)) != 0u) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            if (cmd.kernel_inplace != 0xFFFFu && cmd.kernel_inplace != base_meta.inplace_partner) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            if (cmd.grid[0] == 0u || cmd.grid[1] == 0u || cmd.grid[2] == 0u ||
                cmd.tg[0] == 0u || cmd.tg[1] == 0u || cmd.tg[2] == 0u) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }

            for (uint8_t a = 0; a < cmd.nargs; a++) {
                rc = dfm_m4_resolve_arg(
                    ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, &eff_scratch, &rargs[a]
                );
                if (rc != DFM_M4_OK) break;
            }
            if (rc != DFM_M4_OK) break;
            memcpy(orig_rargs, rargs, (size_t)cmd.nargs * sizeof(DfmM4ResolvedArg));

            uint16_t eff_kernel = cmd.kernel_id;
            int skip = 0;
            rc = dfm_m4_prepare_cmd_bindings(
                ctx, &cmd, &base_meta, rargs, &eff_kernel, &skip, &facts.inpl_src_arg
            );
            if (rc != DFM_M4_OK) break;

            if (skip) {
                /* Skipped COPY_BYTES requires src to be readable and defines dst_out when full-sized. */
                M4CopyBytesParams cp;
                memcpy(&cp, cmd.params, sizeof(cp));
                if (cp.nbytes > rargs[0].length || cp.nbytes > rargs[1].length) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
                if (cp.nbytes > 0u) {
                    if (rargs[0].space == DFM_M4_SPACE_IN) {
                        if (in_overwritten[rargs[0].slot]) {
                            rc = DFM_M4_E_UNSUPPORTED;
                            break;
                        }
                    } else if (rargs[0].space == DFM_M4_SPACE_OUT) {
                        if (!out_readable[rargs[0].slot]) {
                            rc = DFM_M4_E_BOUNDS;
                            break;
                        }
                    } else if (rargs[0].space == DFM_M4_SPACE_SCRATCH) {
                        uint64_t r_end = 0;
                        if (!dfm_m4_add_u64(rargs[0].rel_offset, cp.nbytes, &r_end) ||
                            !dfm_m4_rset_covers(&scr_init, rargs[0].rel_offset, r_end)) {
                            rc = DFM_M4_E_BOUNDS;
                            break;
                        }
                    }
                }
                if (rargs[1].space == DFM_M4_SPACE_OUT &&
                    rargs[1].rel_offset == 0u &&
                    cp.nbytes == outputs[rargs[1].slot].logical_len) {
                    out_defined[rargs[1].slot] = 1u;
                    out_readable[rargs[1].slot] = 1u;
                }
                continue;
            }

            /* Overflow-safe threadgroup size check against effective PSO maxTotalThreadsPerThreadgroup. */
            uint32_t max_tpg = ctx->max_tg_threads[eff_kernel];
            if (max_tpg == 0u ||
                cmd.tg[0] > max_tpg || cmd.tg[1] > max_tpg || cmd.tg[2] > max_tpg) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
            uint64_t tg_total = 0u;
            if (!dfm_m4_mul3_u64(cmd.tg[0], cmd.tg[1], cmd.tg[2], &tg_total) ||
                tg_total > (uint64_t)max_tpg) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }

            M4KernelMeta eff_meta = dfm_m4_kernel_meta(eff_kernel);
            if (eff_meta.family == M4_FAM_UNKNOWN) {
                rc = DFM_M4_E_UNSUPPORTED;
                break;
            }
            facts.nargs = cmd.nargs;
            facts.pso = ctx->psos[eff_kernel];
            facts.max_tg = max_tpg;
            rc = dfm_m4_validate_kernel_params(
                ctx, &eff_meta, &cmd, tg_total, rargs,
                &facts.eff_rmask, &facts.eff_wmask, &facts.full_wmask,
                facts.read_bytes, facts.write_bytes
            );
            if (rc != DFM_M4_OK) break;

            if (eff_meta.family == M4_FAM_GATHER_QMM_EXPERT ||
                eff_meta.family == M4_FAM_GATHER_QMM_EXPERT_GLU) {
                /* Prove sorted_pairs/tile_desc/num_tiles came from a live matching MOE_ROUTE_PLAN so full_wmask is sound. */
                uint32_t rt_pairs = 0u, rt_E = 0u, rt_bm = 0u, rt_max_tiles = 0u;
                uint8_t sp_i = 4u, td_i = 5u, nt_i = 6u;
                if (eff_meta.family == M4_FAM_GATHER_QMM_EXPERT) {
                    M4GatherQmmExpertParams ep;
                    memcpy(&ep, cmd.params, sizeof(ep));
                    rt_pairs = ep.pairs;
                    rt_E = ep.E;
                    rt_bm = ep.bm;
                    rt_max_tiles = ep.max_tiles;
                } else {
                    M4GatherQmmExpertGluParams gp;
                    memcpy(&gp, cmd.params, sizeof(gp));
                    rt_pairs = gp.M * gp.K_top;
                    rt_E = gp.E;
                    rt_bm = gp.bm;
                    rt_max_tiles = gp.max_tiles;
                    sp_i = 7u;
                    td_i = 8u;
                    nt_i = 9u;
                }
                int route_ok = 0;
                for (uint32_t ri = 0u; ri < num_route_plans; ri++) {
                    const M4MoeRouteTrack *tr = &route_plans[ri];
                    if (tr->pairs == rt_pairs && tr->E == rt_E && tr->bm == rt_bm &&
                        tr->max_tiles == rt_max_tiles &&
                        tr->sp_arg.mtl_buf == rargs[sp_i].mtl_buf &&
                        tr->sp_arg.abs_offset == rargs[sp_i].abs_offset &&
                        tr->sp_arg.length == rargs[sp_i].length &&
                        tr->td_arg.mtl_buf == rargs[td_i].mtl_buf &&
                        tr->td_arg.abs_offset == rargs[td_i].abs_offset &&
                        tr->td_arg.length == rargs[td_i].length &&
                        tr->nt_arg.mtl_buf == rargs[nt_i].mtl_buf &&
                        tr->nt_arg.abs_offset == rargs[nt_i].abs_offset &&
                        tr->nt_arg.length == rargs[nt_i].length) {
                        route_ok = 1;
                        break;
                    }
                }
                if (!route_ok) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
            }
        }

        /* Enforce authoritative read/write roles: never allow writing to SPACE_IN or SPACE_NULL. */
        for (uint8_t a = 0; a < facts.nargs; a++) {
            int is_write = ((facts.eff_wmask & (uint16_t)(1u << a)) != 0u);
            if (is_write) {
                if ((cmd.args[a].flags & DFM_M4_ARG_WRITE) == 0u) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
                if (rargs[a].space == DFM_M4_SPACE_IN || rargs[a].space == DFM_M4_SPACE_NULL) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
                rargs[a].flags = (uint8_t)(DFM_M4_ARG_READ | DFM_M4_ARG_WRITE);
            } else {
                rargs[a].flags = DFM_M4_ARG_READ;
            }
        }
        if (rc != DFM_M4_OK) break;

        /* Enforce MSL Section 5.2 non-aliasing using authoritative shader write roles. */
        for (uint8_t a = 0; a < facts.nargs; a++) {
            for (uint8_t b = a + 1u; b < facts.nargs; b++) {
                if (((rargs[a].flags | rargs[b].flags) & DFM_M4_ARG_WRITE) != 0 &&
                    dfm_m4_ranges_overlap(&rargs[a], &rargs[b])) {
                    rc = DFM_M4_E_UNSUPPORTED;
                    break;
                }
            }
            if (rc != DFM_M4_OK) break;
        }
        if (rc != DFM_M4_OK) break;

        /* Sequential initialization and plan-wide donated input liveness check before writes. */
        if (facts.inpl_src_arg != 0xFFu &&
            cmd.alias_b < facts.nargs &&
            (facts.eff_rmask & (uint16_t)(1u << cmd.alias_b)) != 0u &&
            facts.read_bytes[cmd.alias_b] > 0u &&
            orig_rargs[facts.inpl_src_arg].space == DFM_M4_SPACE_IN &&
            in_overwritten[orig_rargs[facts.inpl_src_arg].slot]) {
            rc = DFM_M4_E_UNSUPPORTED;
            break;
        }
        for (uint8_t a = 0; a < facts.nargs; a++) {
            if ((facts.eff_rmask & (uint16_t)(1u << a)) == 0u || facts.read_bytes[a] == 0u) continue;
            if (rargs[a].space == DFM_M4_SPACE_IN) {
                if (in_overwritten[rargs[a].slot]) {
                    rc = DFM_M4_E_UNSUPPORTED;
                    break;
                }
            } else if (rargs[a].space == DFM_M4_SPACE_OUT) {
                if (!out_readable[rargs[a].slot]) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
            } else if (rargs[a].space == DFM_M4_SPACE_SCRATCH) {
                uint64_t r_end = 0;
                if (!dfm_m4_add_u64(rargs[a].rel_offset, facts.read_bytes[a], &r_end) ||
                    !dfm_m4_rset_covers(&scr_init, rargs[a].rel_offset, r_end)) {
                    rc = DFM_M4_E_BOUNDS;
                    break;
                }
            }
        }
        if (rc != DFM_M4_OK) break;

        /* Record writes: taint any physically aliased inputs, invalidate overwritten route plans, and advance coverage. */
        for (uint8_t a = 0; a < facts.nargs; a++) {
            if ((facts.eff_wmask & (uint16_t)(1u << a)) == 0u) continue;
            for (uint32_t ri = 0u; ri < num_route_plans; ) {
                if (dfm_m4_ranges_overlap(&rargs[a], &route_plans[ri].sp_arg) ||
                    dfm_m4_ranges_overlap(&rargs[a], &route_plans[ri].td_arg) ||
                    dfm_m4_ranges_overlap(&rargs[a], &route_plans[ri].nt_arg)) {
                    route_plans[ri] = route_plans[--num_route_plans];
                } else {
                    ri++;
                }
            }
            if (rargs[a].space == DFM_M4_SPACE_OUT && n_aliased_in > 0u) {
                for (uint32_t ai = 0; ai < n_aliased_in; ai++) {
                    uint32_t k = aliased_in[ai];
                    if (!in_overwritten[k] && dfm_m4_binding_overlaps_arg(&inputs[k], &rargs[a])) {
                        in_overwritten[k] = 1u;
                    }
                }
            }
            if ((facts.full_wmask & (uint16_t)(1u << a)) != 0u) {
                if (rargs[a].space == DFM_M4_SPACE_OUT &&
                    rargs[a].rel_offset == 0u &&
                    facts.write_bytes[a] == outputs[rargs[a].slot].logical_len) {
                    out_defined[rargs[a].slot] = 1u;
                    out_readable[rargs[a].slot] = 1u;
                } else if (rargs[a].space == DFM_M4_SPACE_SCRATCH && facts.write_bytes[a] > 0u) {
                    uint64_t w_end = 0;
                    if (!dfm_m4_add_u64(rargs[a].rel_offset, facts.write_bytes[a], &w_end) ||
                        !dfm_m4_rset_add(&scr_init, rargs[a].rel_offset, w_end)) {
                        rc = DFM_M4_E_ENCODE;
                        break;
                    }
                }
            }
        }
        if (rc != DFM_M4_OK) break;

        if (cmd.kernel_id == DFM_M4_K_MOE_ROUTE_PLAN) {
            M4MoeRoutePlanParams rp;
            memcpy(&rp, cmd.params, sizeof(rp));
            if (num_route_plans == 64u) {
                memmove(&route_plans[0], &route_plans[1], 63u * sizeof(M4MoeRouteTrack));
                num_route_plans = 63u;
            }
            route_plans[num_route_plans].pairs = rp.pairs;
            route_plans[num_route_plans].E = rp.E;
            route_plans[num_route_plans].bm = rp.bm;
            route_plans[num_route_plans].max_tiles = rp.max_tiles;
            route_plans[num_route_plans].sp_arg = rargs[1];
            route_plans[num_route_plans].td_arg = rargs[2];
            route_plans[num_route_plans].nt_arg = rargs[3];
            num_route_plans++;
        }

        active_cmds++;
    }

    if (rc == DFM_M4_OK) {
        /* Reject empty or incomplete plans that leave any nonempty output buffer uninitialized. */
        for (uint32_t j = 0; j < num_outputs; j++) {
            if (outputs[j].logical_len > 0u && !out_defined[j]) {
                rc = DFM_M4_E_BOUNDS;
                break;
            }
        }
    }

    dfm_m4_rset_destroy(&scr_init);
    if (out_defined != out_def_stack) free(out_defined);
    if (out_readable != out_rd_stack) free(out_readable);
    if (in_overwritten != in_ow_stack) free(in_overwritten);
    if (aliased_in != aliased_in_stack) free(aliased_in);
    if (rc == DFM_M4_OK) {
        if (out_active_cmds) *out_active_cmds = active_cmds;
        if (out_hdr) *out_hdr = hdr;
        if (out_has_jit) *out_has_jit = has_jit;
    }
    return rc;
}
