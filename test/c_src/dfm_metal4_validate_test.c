/*
 * Standalone pure-C11 GPU-free sanitizer and fuzz test for the Metal 4 plan
 * validator (c_src/dfm_metal4_plan_validate.inc).
 *
 * Compiles with strict -std=c11 -Wall -Wextra -Werror on both macOS and Linux
 * with zero Objective-C or Metal.framework dependencies.
 *
 * Run via: make test-c-nif-sanitizers
 */
#ifdef NDEBUG
#error "dfm_metal4_validate_test.c must be compiled without NDEBUG"
#endif

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            abort();                                                                          \
        }                                                                                     \
    } while (0)

#include "c_src/dfm_metal4_bridge.h"

#define DFM_M4_VALIDATE_INCLUDED 1
#include "c_src/dfm_metal4_plan_validate.inc"
#undef DFM_M4_VALIDATE_INCLUDED

/* Distinct non-NULL sentinel handles representing synthetic MTLBuffer and JIT PSO objects. */
static uint8_t g_fake_null_buf_obj;
static uint8_t g_fake_pso_objs[DFM_M4_KERNEL_COUNT];
static uint8_t g_fake_jit_pso_objs[16];
static uint8_t g_fake_jit_pso_inpl_objs[16];
static uint8_t g_fake_buf_objs[128];

static int32_t validate_plan_no_jit(
    const DfmM4Ctx *ctx,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    uint32_t *out_active_cmds,
    DfmM4PlanHdr *out_hdr
) {
    return dfm_m4_validate_plan_internal(
        ctx, plan_data, plan_len, inputs, num_inputs, outputs, num_outputs, scratch,
        NULL, 0u, out_active_cmds, out_hdr, NULL
    );
}

static void init_fake_ctx(DfmM4Ctx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->null_buf = &g_fake_null_buf_obj;
    ctx->fast_nax_ok = 1;
    ctx->staged_w4_ok = 1;
    ctx->prefill_nax_ok = 1;
    ctx->apple11 = 1;
    ctx->metal41_ok = 1;
    ctx->persistent_tg_128 = 96u;
    ctx->gpu_core_count = 12u;
    for (uint32_t i = 0; i < DFM_M4_KERNEL_COUNT; i++) {
        ctx->psos[i] = &g_fake_pso_objs[i];
        ctx->max_tg_threads[i] = 1024u;
    }
}

static DfmM4BufBinding make_binding(uint32_t obj_idx, uint64_t base_off, uint64_t len, uint64_t cap) {
    DfmM4BufBinding b;
    memset(&b, 0, sizeof(b));
    b.mtl_buf = &g_fake_buf_objs[obj_idx];
    b.base_offset = base_off;
    b.logical_len = len;
    b.mtl_cap = cap;
    b.supported = 1u;
    return b;
}

static DfmM4Arg make_arg(uint8_t space, uint8_t flags, uint16_t slot, uint64_t offset, uint64_t length) {
    DfmM4Arg a;
    memset(&a, 0, sizeof(a));
    a.space = space;
    a.flags = flags;
    a.slot = slot;
    a.reserved = 0u;
    a.offset = offset;
    a.length = length;
    return a;
}

static size_t pack_plan(
    uint8_t *buf,
    size_t cap,
    const DfmM4Cmd *cmds,
    uint32_t ncmd,
    uint64_t scratch_bytes,
    uint32_t flags
) {
    size_t total = sizeof(DfmM4PlanHdr) + (size_t)ncmd * sizeof(DfmM4Cmd);
    CHECK(total <= cap);
    DfmM4PlanHdr hdr;
    hdr.magic = DFM_M4_PLAN_MAGIC;
    hdr.plan_abi = DFM_M4_PLAN_ABI;
    hdr.ncmd = ncmd;
    hdr.flags = flags;
    hdr.scratch_bytes = scratch_bytes;
    memcpy(buf, &hdr, sizeof(hdr));
    if (ncmd > 0u) {
        memcpy(buf + sizeof(hdr), cmds, (size_t)ncmd * sizeof(DfmM4Cmd));
    }
    return total;
}

static DfmM4Cmd make_rms_norm_cmd(uint32_t rows, uint32_t cols, uint16_t kid, uint16_t kid_inpl) {
    DfmM4Cmd c;
    memset(&c, 0, sizeof(c));
    c.kernel_id = kid;
    c.kernel_inplace = kid_inpl;
    c.nargs = 3u;
    c.params_len = sizeof(M4RmsNormParams);
    c.alias_a = (kid_inpl != 0xFFFFu) ? 0u : 0xFFu;
    c.alias_b = (kid_inpl != 0xFFFFu) ? 2u : 0xFFu;
    c.cmd_flags = (kid_inpl != 0xFFFFu) ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
    c.grid[0] = rows;
    c.grid[1] = 1u;
    c.grid[2] = 1u;
    c.tg[0] = 256u;
    c.tg[1] = 1u;
    c.tg[2] = 1u;
    uint64_t eb = (kid == DFM_M4_K_RMS_NORM_F32 || kid == DFM_M4_K_RMS_NORM_F32_INPLACE) ? 4u : 2u;
    uint64_t nbytes = (uint64_t)rows * (uint64_t)cols * eb;
    c.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, nbytes);
    c.args[1] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    c.args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, nbytes);
    M4RmsNormParams p;
    memset(&p, 0, sizeof(p));
    p.rows = rows;
    p.cols = cols;
    p.has_gamma = 0u;
    memcpy(c.params, &p, sizeof(p));
    return c;
}

static DfmM4Cmd make_copy_cmd(uint8_t src_sp, uint16_t src_slot, uint64_t src_off,
                              uint8_t dst_sp, uint16_t dst_slot, uint64_t dst_off,
                              uint64_t nbytes, int skip_same) {
    DfmM4Cmd c;
    memset(&c, 0, sizeof(c));
    c.kernel_id = DFM_M4_K_COPY_BYTES;
    c.kernel_inplace = 0xFFFFu;
    c.nargs = 2u;
    c.params_len = sizeof(M4CopyBytesParams);
    c.alias_a = skip_same ? 0u : 0xFFu;
    c.alias_b = skip_same ? 1u : 0xFFu;
    c.cmd_flags = skip_same ? DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF : 0u;
    c.grid[0] = 1u;
    c.grid[1] = 1u;
    c.grid[2] = 1u;
    c.tg[0] = 256u;
    c.tg[1] = 1u;
    c.tg[2] = 1u;
    c.args[0] = make_arg(src_sp, DFM_M4_ARG_READ, src_slot, src_off, nbytes);
    c.args[1] = make_arg(dst_sp, DFM_M4_ARG_WRITE, dst_slot, dst_off, nbytes);
    M4CopyBytesParams p;
    p.nbytes = nbytes;
    memcpy(c.params, &p, sizeof(p));
    return c;
}

static DfmM4Cmd make_elem_binary_cmd(uint32_t elems, uint32_t op, uint16_t kid, uint16_t kid_inpl) {
    DfmM4Cmd c;
    memset(&c, 0, sizeof(c));
    c.kernel_id = kid;
    c.kernel_inplace = kid_inpl;
    c.nargs = 3u;
    c.params_len = sizeof(M4ElemBinaryParams);
    c.alias_a = (kid_inpl != 0xFFFFu) ? 0u : 0xFFu;
    c.alias_b = (kid_inpl != 0xFFFFu) ? 2u : 0xFFu;
    c.cmd_flags = (kid_inpl != 0xFFFFu) ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
    c.tg[0] = 256u;
    c.tg[1] = 1u;
    c.tg[2] = 1u;
    c.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(elems, 256u);
    c.grid[1] = 1u;
    c.grid[2] = 1u;
    uint64_t eb = (kid == DFM_M4_K_ELEM_BINARY_F32 || kid == DFM_M4_K_ELEM_BINARY_F32_INPLACE) ? 4u : 2u;
    uint64_t nbytes = (uint64_t)elems * eb;
    c.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, nbytes);
    c.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, nbytes);
    c.args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, nbytes);
    M4ElemBinaryParams p;
    memset(&p, 0, sizeof(p));
    p.total_elems = elems;
    p.op = op;
    memcpy(c.params, &p, sizeof(p));
    return c;
}

static DfmM4Cmd make_qmm_cmd(uint16_t kid, uint16_t kid_inpl, uint32_t M, uint32_t N, uint32_t K,
                             uint32_t gs, uint32_t has_bias, uint32_t epilogue) {
    DfmM4Cmd c;
    memset(&c, 0, sizeof(c));
    M4KernelMeta meta = dfm_m4_kernel_meta(kid);
    c.kernel_id = kid;
    c.kernel_inplace = kid_inpl;
    c.nargs = 6u;
    c.params_len = sizeof(M4QmmParams);
    c.alias_a = (kid_inpl != 0xFFFFu) ? 4u : 0xFFu;
    c.alias_b = (kid_inpl != 0xFFFFu) ? 5u : 0xFFu;
    c.cmd_flags = (kid_inpl != 0xFFFFu) ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
    if (meta.family == M4_FAM_QMM_W4_GEMV_G64 || meta.family == M4_FAM_QMM_W4_GEMV_G64X2) {
        c.tg[0] = (meta.family == M4_FAM_QMM_W4_GEMV_G64X2) ? 128u : 64u; c.tg[1] = 1u; c.tg[2] = 1u;
        c.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, 2u); c.grid[1] = 1u; c.grid[2] = 1u;
    } else if (meta.family == M4_FAM_QMM_W4_GEMV || meta.family == M4_FAM_QMM_W8_GEMV) {
        uint64_t rpt = (M == 1u && meta.family == M4_FAM_QMM_W8_GEMV) ? 8u : 4u;
        c.tg[0] = 128u; c.tg[1] = 1u; c.tg[2] = 1u;
        c.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, rpt); c.grid[1] = 1u; c.grid[2] = 1u;
    } else if (meta.family == M4_FAM_QMM_W4_STAGED64) {
        c.tg[0] = 32u; c.tg[1] = 4u; c.tg[2] = 1u;
        c.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, 64u); c.grid[1] = (uint32_t)dfm_m4_ceil_div_u64(M, 64u); c.grid[2] = 1u;
    } else {
        c.tg[0] = 128u; c.tg[1] = 1u; c.tg[2] = 1u;
        c.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, meta.aux1);
        c.grid[1] = (uint32_t)dfm_m4_ceil_div_u64(M, meta.aux0);
        c.grid[2] = 1u;
    }
    uint64_t eb = meta.elem_bytes;
    int is_w8 = (meta.family == M4_FAM_QMM_W8_GEMV || meta.family == M4_FAM_QMM_W8_NAX);
    uint64_t k_div = is_w8 ? 4u : 8u;
    c.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, (uint64_t)M * K * eb);
    c.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, (uint64_t)N * (K / k_div) * 4u);
    c.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, (uint64_t)N * (K / gs) * eb);
    c.args[3] = has_bias
        ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, (uint64_t)N * (K / gs) * eb)
        : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    c.args[4] = (!meta.is_inplace && epilogue == 1u)
        ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, (uint64_t)M * N * eb)
        : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    c.args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, (uint64_t)M * N * eb);
    M4QmmParams p;
    memset(&p, 0, sizeof(p));
    p.M = M; p.N = N; p.K = K; p.group_size = gs; p.has_bias = has_bias; p.epilogue = epilogue;
    memcpy(c.params, &p, sizeof(p));
    return c;
}

static DfmM4Cmd make_qmm_fused_cmd(
    uint16_t kid,
    uint32_t N,
    uint32_t K,
    uint32_t w_rows,
    uint32_t has_bias,
    uint32_t gate_off,
    uint32_t up_off,
    uint32_t flags
) {
    DfmM4Cmd c;
    memset(&c, 0, sizeof(c));
    M4KernelMeta meta = dfm_m4_kernel_meta(kid);
    c.kernel_id = kid;
    c.kernel_inplace = 0xFFFFu;
    c.nargs = 6u;
    c.params_len = sizeof(M4QmmFusedParams);
    c.alias_a = 0xFFu;
    c.alias_b = 0xFFu;
    c.cmd_flags = 0u;
    uint64_t rpt = (meta.aux0 == 0u) ? 2u : 1u;
    c.tg[0] = 128u; c.tg[1] = 1u; c.tg[2] = 1u;
    c.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, rpt); c.grid[1] = 1u; c.grid[2] = 1u;
    uint64_t eb = meta.elem_bytes;
    int has_rms = (meta.aux0 == 0u || meta.aux0 == 2u);
    int has_gamma = has_rms && ((flags & 2u) != 0u);
    c.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, (uint64_t)K * eb);
    c.args[1] = has_gamma
        ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, (uint64_t)K * eb)
        : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    c.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, (uint64_t)w_rows * (K / 8u) * 4u);
    c.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, (uint64_t)w_rows * (K / 64u) * eb);
    c.args[4] = has_bias
        ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, (uint64_t)w_rows * (K / 64u) * eb)
        : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    c.args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, (uint64_t)N * eb);
    M4QmmFusedParams p;
    memset(&p, 0, sizeof(p));
    p.N = N; p.K = K; p.w_rows = w_rows; p.has_bias = has_bias;
    p.gate_off = gate_off; p.up_off = up_off; p.flags = flags;
    p.denom_bits = has_rms ? 0x43000000u : 0u; /* 128.0f when RMS active, 0 when unused */
    memcpy(c.params, &p, sizeof(p));
    return c;
}

/* ---------------- Unit Tests ---------------- */

static void test_kernel_metadata_table(void) {
    CHECK(sizeof(kKernelNames) / sizeof(kKernelNames[0]) == DFM_M4_KERNEL_COUNT);
    uint8_t fam_seen[M4_FAM_COUNT];
    memset(fam_seen, 0, sizeof(fam_seen));
    for (uint32_t i = 0; i < DFM_M4_KERNEL_COUNT; i++) {
        CHECK(kKernelNames[i] != NULL);
        CHECK(strncmp(kKernelNames[i], "dfm_m4_", 7) == 0);
        for (uint32_t j = i + 1u; j < DFM_M4_KERNEL_COUNT; j++) {
            CHECK(strcmp(kKernelNames[i], kKernelNames[j]) != 0);
        }
        M4KernelMeta m = dfm_m4_kernel_meta((uint16_t)i);
        CHECK(m.family != M4_FAM_UNKNOWN);
        CHECK((unsigned)m.family < (unsigned)M4_FAM_COUNT);
        fam_seen[m.family] = 1u;
        CHECK(m.nargs >= 1u && m.nargs <= DFM_M4_MAX_ARGS);
        CHECK(m.params_len >= 8u && m.params_len <= DFM_M4_MAX_PARAMS);
        CHECK(m.write_mask != 0u);
        if (m.inplace_partner != 0xFFFFu) {
            CHECK(m.inplace_partner < DFM_M4_KERNEL_COUNT);
            M4KernelMeta ip = dfm_m4_kernel_meta(m.inplace_partner);
            CHECK(ip.is_inplace == 1u);
            CHECK(ip.family == m.family);
            CHECK(ip.nargs == m.nargs);
            CHECK(ip.params_len == m.params_len);
            CHECK(m.alias_a < m.nargs && m.alias_b < m.nargs && m.alias_a != m.alias_b);
        }
    }
    for (unsigned f = (unsigned)M4_FAM_QMM_W4_GEMV; f < (unsigned)M4_FAM_COUNT; f++) {
        CHECK(fam_seen[f] == 1u);
    }
    uint16_t bad_kids[] = { DFM_M4_KERNEL_COUNT, (uint16_t)(DFM_M4_KERNEL_COUNT + 1u), 0x7FFFu, 0xFFFFu };
    for (size_t i = 0; i < sizeof(bad_kids) / sizeof(bad_kids[0]); i++) {
        M4KernelMeta bad = dfm_m4_kernel_meta(bad_kids[i]);
        CHECK(bad.family == M4_FAM_UNKNOWN);
        CHECK(bad.nargs == 0u);
    }
    printf("PASS: test_kernel_metadata_table\n");
}

static void test_unknown_kernel_and_family_rejection(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);

    DfmM4Cmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.grid[0] = 1u;
    cmd.grid[1] = 1u;
    cmd.grid[2] = 1u;
    cmd.tg[0] = 64u;
    cmd.tg[1] = 1u;
    cmd.tg[2] = 1u;

    DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
    memset(rargs, 0, sizeof(rargs));
    uint16_t eff_rmask = 0u, eff_wmask = 0u, full_wmask = 0u;
    uint64_t rbytes[DFM_M4_MAX_ARGS], wbytes[DFM_M4_MAX_ARGS];

    M4KernelFamily bad_fams[] = {
        M4_FAM_UNKNOWN,
        M4_FAM_COUNT,
        (M4KernelFamily)999,
        (M4KernelFamily)-1
    };
    for (size_t i = 0; i < sizeof(bad_fams) / sizeof(bad_fams[0]); i++) {
        M4KernelMeta meta;
        memset(&meta, 0, sizeof(meta));
        meta.family = bad_fams[i];
        int32_t rc = dfm_m4_validate_kernel_params(
            &ctx, &meta, &cmd, 64u, rargs, &eff_rmask, &eff_wmask, &full_wmask, rbytes, wbytes
        );
        CHECK(rc == DFM_M4_E_UNSUPPORTED);
    }

    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];
    DfmM4BufBinding ins[1] = { make_binding(0u, 0u, 512u, 4096u) };
    DfmM4BufBinding outs[1] = { make_binding(1u, 0u, 512u, 4096u) };
    uint16_t bad_plan_kids[] = { DFM_M4_KERNEL_COUNT, (uint16_t)(DFM_M4_KERNEL_COUNT + 5u), 0x7FFFu };
    for (size_t i = 0; i < sizeof(bad_plan_kids) / sizeof(bad_plan_kids[0]); i++) {
        DfmM4Cmd bad_cmd = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, 0xFFFFu);
        bad_cmd.kernel_id = bad_plan_kids[i];
        size_t plen = pack_plan(plan, sizeof(plan), &bad_cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }
    printf("PASS: test_unknown_kernel_and_family_rejection\n");
}

static void test_null_and_header_guards(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];
    DfmM4Cmd c = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, 0xFFFFu);
    size_t plen = pack_plan(plan, sizeof(plan), &c, 1u, 0u, 0u);
    DfmM4BufBinding ins[1] = { make_binding(0u, 0u, 512u, 4096u) };
    DfmM4BufBinding outs[1] = { make_binding(1u, 0u, 512u, 4096u) };

    CHECK(validate_plan_no_jit(NULL, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(validate_plan_no_jit(&ctx, NULL, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(validate_plan_no_jit(&ctx, plan, sizeof(DfmM4PlanHdr) - 1u, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, NULL, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, NULL, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(validate_plan_no_jit(&ctx, plan, plen - 1u, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(dfm_m4_ceil_div_u64(128u, 0u) == 0u);

    /* Corrupt magic, abi (including legacy ABI 1), flags */
    DfmM4PlanHdr hdr;
    memcpy(&hdr, plan, sizeof(hdr));
    hdr.magic ^= 1u;
    memcpy(plan, &hdr, sizeof(hdr));
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    hdr.magic = DFM_M4_PLAN_MAGIC;
    hdr.plan_abi = 1u;
    memcpy(plan, &hdr, sizeof(hdr));
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    hdr.plan_abi = DFM_M4_PLAN_ABI + 1u;
    memcpy(plan, &hdr, sizeof(hdr));
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    hdr.plan_abi = DFM_M4_PLAN_ABI;
    hdr.flags = DFM_M4_PLAN_FLAG_CONCURRENT;
    memcpy(plan, &hdr, sizeof(hdr));
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    hdr.flags = DFM_M4_PLAN_FLAG_FLUSH | DFM_M4_PLAN_FLAG_CONCURRENT;
    memcpy(plan, &hdr, sizeof(hdr));
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    hdr.flags = 4u;
    memcpy(plan, &hdr, sizeof(hdr));
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Exact-sized DFM_M4_MAX_CMDS + 1 valid-command plan isolates the max-cmds guard */
    size_t over_ncmd = (size_t)DFM_M4_MAX_CMDS + 1u;
    size_t over_len = sizeof(DfmM4PlanHdr) + over_ncmd * sizeof(DfmM4Cmd);
    uint8_t *over_plan = (uint8_t *)calloc(1u, over_len);
    CHECK(over_plan != NULL);
    hdr.flags = 0u;
    hdr.ncmd = (uint32_t)over_ncmd;
    memcpy(over_plan, &hdr, sizeof(hdr));
    for (size_t ci = 0u; ci < over_ncmd; ci++) {
        memcpy(over_plan + sizeof(DfmM4PlanHdr) + ci * sizeof(DfmM4Cmd), &c, sizeof(c));
    }
    CHECK(validate_plan_no_jit(&ctx, over_plan, over_len, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    free(over_plan);

    /* Valid baseline */
    hdr.ncmd = 1u;
    memcpy(plan, &hdr, sizeof(hdr));
    uint32_t active = 0u;
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 1u);
    printf("PASS: test_null_and_header_guards\n");
}

static void test_grid_alignment_and_bounds(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];

    /* 0) Direct dfm_m4_mul3_u64 overflow and threadgroup product bounds coverage */
    uint64_t mul_out = 0u;
    CHECK(dfm_m4_mul3_u64(0x100000001ULL, 0x100000000ULL, 1ULL, &mul_out) == 0);
    CHECK(dfm_m4_mul3_u64(1ULL << 22, 1ULL << 22, 1ULL << 22, &mul_out) == 0);
    CHECK(dfm_m4_mul3_u64(32u, 4u, 1u, &mul_out) == 1 && mul_out == 128u);

    /* 1) QMM W4 GEMV G64: requires tg=64, M=1, gs=64, K%64==0, 8B align on X, 16B align on W */
    DfmM4BufBinding ins[5] = {
        make_binding(0u, 0u, 256u, 4096u),   /* X: 1*128*2 = 256 */
        make_binding(1u, 0u, 4096u, 8192u),  /* W: 64*(128/8)*4 = 4096 */
        make_binding(2u, 0u, 256u, 4096u),   /* S: 64*(128/64)*2 = 256 */
        make_binding(3u, 0u, 256u, 4096u),   /* B: 256 */
        make_binding(4u, 0u, 128u, 4096u)    /* res: 1*64*2 = 128 */
    };
    DfmM4BufBinding outs[1] = { make_binding(5u, 0u, 128u, 4096u) };
    DfmM4Cmd c = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_G64_BF16, 0xFFFFu, 1u, 64u, 128u, 64u, 1u, 0u);
    size_t plen = pack_plan(plan, sizeof(plan), &c, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Misaligned X (offset 4, needs 8B) */
    ins[0].base_offset = 4u;
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ins[0].base_offset = 0u;

    /* Misaligned W (offset 8, needs 16B) */
    ins[1].base_offset = 8u;
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ins[1].base_offset = 0u;

    /* Wrong grid[0] */
    c.grid[0] = 31u;
    plen = pack_plan(plan, sizeof(plan), &c, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    c.grid[0] = 32u;

    /* Non-1 tg[1] on non-staged64 kernel */
    c.tg[0] = 32u; c.tg[1] = 2u;
    plen = pack_plan(plan, sizeof(plan), &c, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    c.tg[0] = 64u; c.tg[1] = 1u;

    /* Physical mtl_cap overflow on slab sub-binding */
    ins[0].base_offset = 4000u; /* 4000 + 256 > 4096 */
    plen = pack_plan(plan, sizeof(plan), &c, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ins[0].base_offset = 0u;

    /* Unsupported binding -> UNSUPPORTED */
    ins[0].supported = 0u;
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);
    ins[0].supported = 1u;

    /* 1b) QMM W4 GEMV G64X2: requires tg=128, M=1, gs=64, K%64==0, 8B align on X, 16B align on W */
    DfmM4Cmd cx2 = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_G64X2_BF16, DFM_M4_K_QMM_W4_GEMV_G64X2_BF16_INPLACE,
                                1u, 64u, 128u, 64u, 1u, 1u);
    plen = pack_plan(plan, sizeof(plan), &cx2, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* In-place donated residual matches inplace partner cleanly */
    DfmM4BufBinding outs_inpl[1] = { ins[4] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_inpl, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Non-residual epilogue=2 with aliased arg4/arg5 must reject inplace promotion on G64X2 (BF16 & F16) */
    DfmM4Cmd cx2_ep2_bf16 = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_G64X2_BF16,
                                         DFM_M4_K_QMM_W4_GEMV_G64X2_BF16_INPLACE,
                                         1u, 64u, 128u, 64u, 1u, 2u);
    plen = pack_plan(plan, sizeof(plan), &cx2_ep2_bf16, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_inpl, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    DfmM4Cmd cx2_ep2_f16 = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_G64X2_F16,
                                        DFM_M4_K_QMM_W4_GEMV_G64X2_F16_INPLACE,
                                        1u, 64u, 128u, 64u, 1u, 2u);
    plen = pack_plan(plan, sizeof(plan), &cx2_ep2_f16, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_inpl, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Wrong tg=64 rejected for G64X2 */
    cx2.tg[0] = 64u;
    plen = pack_plan(plan, sizeof(plan), &cx2, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cx2.tg[0] = 128u;

    /* Misaligned X rejected for G64X2 */
    plen = pack_plan(plan, sizeof(plan), &cx2, 1u, 0u, 0u);
    ins[0].base_offset = 4u;
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ins[0].base_offset = 0u;

    /* Odd N tail grid=ceil_div(63, 2)=32 accepted, grid=31 rejected */
    DfmM4Cmd cx2_odd = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_G64X2_F16, 0xFFFFu, 1u, 63u, 128u, 64u, 0u, 0u);
    DfmM4BufBinding outs_odd[1] = { make_binding(5u, 0u, 126u, 4096u) };
    plen = pack_plan(plan, sizeof(plan), &cx2_odd, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_odd, 1u, NULL, NULL, NULL) == DFM_M4_OK);
    cx2_odd.grid[0] = 31u;
    plen = pack_plan(plan, sizeof(plan), &cx2_odd, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_odd, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 1c) Fused RMSNorm/SwiGLU W4 G64 GEMV validation (bounds, K<=4096, gate/up ranges, 8B align, flags) */
    DfmM4BufBinding f_ins[5] = {
        make_binding(0u, 0u, 256u, 8192u),   /* X: K=128 -> 256B */
        make_binding(1u, 0u, 256u, 8192u),   /* gamma: 256B */
        make_binding(2u, 0u, 8192u, 16384u), /* W: 128 rows * 16 * 4 = 8192B */
        make_binding(3u, 0u, 512u, 8192u),   /* S: 128 * 2 * 2 = 512B */
        make_binding(4u, 0u, 512u, 8192u)    /* B: 512B */
    };
    DfmM4BufBinding f_outs[1] = { make_binding(5u, 0u, 128u, 8192u) }; /* out: N=64 -> 128B */

    /* Valid RMS+GEMV (N=64, w_rows=64, K=128, gamma+bias) */
    DfmM4Cmd cf_rms = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_RMS_BF16, 64u, 128u, 64u, 1u, 0u, 0u, 2u);
    plen = pack_plan(plan, sizeof(plan), &cf_rms, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject K > 4096 for RMS fused */
    DfmM4Cmd cf_bigk = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_RMS_BF16, 64u, 4160u, 64u, 1u, 0u, 0u, 2u);
    plen = pack_plan(plan, sizeof(plan), &cf_bigk, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject misaligned gamma (offset 4, needs 8B) */
    plen = pack_plan(plan, sizeof(plan), &cf_rms, 1u, 0u, 0u);
    f_ins[1].base_offset = 4u;
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    f_ins[1].base_offset = 0u;

    /* Reject donated aliasing x == out -> UNSUPPORTED */
    DfmM4BufBinding f_outs_alias[1] = { f_ins[0] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs_alias, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* Reject reserved flag bits or silu_on_up on RMS-only */
    DfmM4Cmd cf_badfl = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_RMS_BF16, 64u, 128u, 64u, 1u, 0u, 0u, 1u);
    plen = pack_plan(plan, sizeof(plan), &cf_badfl, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Valid SwiGLU-only (N=64, w_rows=128, gate_off=0, up_off=64) for K=128 and K=4160 (> 4096) */
    DfmM4Cmd cf_sw = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_F16, 64u, 128u, 128u, 0u, 0u, 64u, 1u);
    plen = pack_plan(plan, sizeof(plan), &cf_sw, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    DfmM4BufBinding f_ins_bigk[5] = {
        make_binding(0u, 0u, 4160u * 2u, 16384u),
        make_binding(1u, 0u, 256u, 8192u),
        make_binding(2u, 0u, 128u * (4160u / 8u) * 4u, 524288u),
        make_binding(3u, 0u, 128u * (4160u / 64u) * 2u, 65536u),
        make_binding(4u, 0u, 128u * (4160u / 64u) * 2u, 65536u)
    };
    DfmM4Cmd cf_sw_bigk = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_BF16, 64u, 4160u, 128u, 1u, 0u, 64u, 0u);
    plen = pack_plan(plan, sizeof(plan), &cf_sw_bigk, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins_bigk, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject non-zero reserved pad0/pad1 or unused RMS scalars on SwiGLU-only (107/108) */
    {
        M4QmmFusedParams pbad;
        DfmM4Cmd ctmp;

        ctmp = cf_sw;
        memcpy(&pbad, ctmp.params, sizeof(pbad));
        pbad.pad0 = 1u;
        memcpy(ctmp.params, &pbad, sizeof(pbad));
        plen = pack_plan(plan, sizeof(plan), &ctmp, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        ctmp = cf_sw;
        memcpy(&pbad, ctmp.params, sizeof(pbad));
        pbad.pad1 = 1u;
        memcpy(ctmp.params, &pbad, sizeof(pbad));
        plen = pack_plan(plan, sizeof(plan), &ctmp, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        ctmp = cf_sw;
        memcpy(&pbad, ctmp.params, sizeof(pbad));
        pbad.denom_bits = 0x3F800000u; /* unused denom must be 0 */
        memcpy(ctmp.params, &pbad, sizeof(pbad));
        plen = pack_plan(plan, sizeof(plan), &ctmp, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        ctmp = cf_sw;
        memcpy(&pbad, ctmp.params, sizeof(pbad));
        pbad.eps_bits = 0x3727C5ACu; /* unused eps must be 0 */
        memcpy(ctmp.params, &pbad, sizeof(pbad));
        plen = pack_plan(plan, sizeof(plan), &ctmp, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        ctmp = cf_sw;
        memcpy(&pbad, ctmp.params, sizeof(pbad));
        pbad.gamma_shift_bits = 0x80000000u; /* unused gamma_shift must be 0 */
        memcpy(ctmp.params, &pbad, sizeof(pbad));
        plen = pack_plan(plan, sizeof(plan), &ctmp, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* Reject RMS flags set on SwiGLU-only */
    DfmM4Cmd cf_sw_bad = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_F16, 64u, 128u, 128u, 0u, 0u, 64u, 2u);
    plen = pack_plan(plan, sizeof(plan), &cf_sw_bad, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Valid RMS+SwiGLU (N=63 odd, w_rows=128, gate_off=64, up_off=0, weighted standard RMSNorm + silu_on_up) */
    DfmM4Cmd cf_rsw = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_RMS_SWIGLU_BF16, 63u, 128u, 128u, 1u, 64u, 0u, 3u);
    DfmM4BufBinding f_outs_odd[1] = { make_binding(5u, 0u, 126u, 8192u) };
    plen = pack_plan(plan, sizeof(plan), &cf_rsw, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs_odd, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject symmetric (has_bias=0), cbg/unweighted flags, or non-zero gamma_shift on RMS-fused */
    DfmM4Cmd cf_rsw_sym = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_RMS_SWIGLU_BF16, 64u, 128u, 128u, 0u, 0u, 64u, 2u);
    plen = pack_plan(plan, sizeof(plan), &cf_rsw_sym, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    DfmM4Cmd cf_rms_cbg = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_RMS_BF16, 64u, 128u, 64u, 1u, 0u, 0u, 6u);
    plen = pack_plan(plan, sizeof(plan), &cf_rms_cbg, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    DfmM4Cmd cf_rms_shift = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_RMS_BF16, 64u, 128u, 64u, 1u, 0u, 0u, 2u);
    M4QmmFusedParams pshift;
    memcpy(&pshift, cf_rms_shift.params, sizeof(pshift));
    pshift.gamma_shift_bits = 0x3F800000u; /* 1.0f */
    memcpy(cf_rms_shift.params, &pshift, sizeof(pshift));
    plen = pack_plan(plan, sizeof(plan), &cf_rms_shift, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject -0.0 gamma_shift, invalid/subnormal denom (0/-0/subnormal/-1/Inf/NaN), invalid eps (-1/Inf/NaN), and non-zero pad on RMS-fused */
    {
        const uint32_t bad_denoms[7] = {
            0x00000000u, 0x80000000u, 0x00000001u, 0x007FFFFFu,
            0xBF800000u, 0x7F800000u, 0x7FC00000u
        };
        const uint32_t bad_eps[3] = { 0xBF800000u, 0x7F800000u, 0x7FC00000u };
        M4QmmFusedParams pb;
        DfmM4Cmd ct;

        ct = cf_rms;
        memcpy(&pb, ct.params, sizeof(pb));
        pb.gamma_shift_bits = 0x80000000u; /* -0.0f */
        memcpy(ct.params, &pb, sizeof(pb));
        plen = pack_plan(plan, sizeof(plan), &ct, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        for (size_t di = 0; di < 7u; di++) {
            ct = cf_rms;
            memcpy(&pb, ct.params, sizeof(pb));
            pb.denom_bits = bad_denoms[di];
            memcpy(ct.params, &pb, sizeof(pb));
            plen = pack_plan(plan, sizeof(plan), &ct, 1u, 0u, 0u);
            CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        }

        /* Smallest positive normal f32 denom (2^-126) is accepted */
        ct = cf_rms;
        memcpy(&pb, ct.params, sizeof(pb));
        pb.denom_bits = 0x00800000u;
        memcpy(ct.params, &pb, sizeof(pb));
        plen = pack_plan(plan, sizeof(plan), &ct, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        for (size_t ei = 0; ei < 3u; ei++) {
            ct = cf_rms;
            memcpy(&pb, ct.params, sizeof(pb));
            pb.eps_bits = bad_eps[ei];
            memcpy(ct.params, &pb, sizeof(pb));
            plen = pack_plan(plan, sizeof(plan), &ct, 1u, 0u, 0u);
            CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        }

        ct = cf_rms;
        memcpy(&pb, ct.params, sizeof(pb));
        pb.pad0 = 1u;
        memcpy(ct.params, &pb, sizeof(pb));
        plen = pack_plan(plan, sizeof(plan), &ct, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* Reject gate_off + N overflow / OOB > w_rows */
    DfmM4Cmd cf_rsw_oob = make_qmm_fused_cmd(DFM_M4_K_QMM_W4_GEMV_G64_RMS_SWIGLU_BF16, 64u, 128u, 128u, 1u, 65u, 0u, 2u);
    plen = pack_plan(plan, sizeof(plan), &cf_rsw_oob, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 5u, f_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2) STAGED64 requires exact tg = {32, 4, 1} and 8B align on X/out */
    DfmM4BufBinding st_ins[5] = {
        make_binding(0u, 0u, 64u * 64u * 2u, 65536u),
        make_binding(1u, 0u, 64u * 8u * 4u, 65536u),
        make_binding(2u, 0u, 64u * 2u, 65536u),
        make_binding(3u, 0u, 64u * 2u, 65536u),
        make_binding(4u, 0u, 64u * 64u * 2u, 65536u)
    };
    DfmM4BufBinding st_outs[1] = { make_binding(5u, 0u, 64u * 64u * 2u, 65536u) };
    DfmM4Cmd st = make_qmm_cmd(DFM_M4_K_QMM_W4_NAX_STAGED64_BF16, 0xFFFFu, 64u, 64u, 64u, 64u, 1u, 0u);
    plen = pack_plan(plan, sizeof(plan), &st, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, st_ins, 5u, st_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Product 32*4*1 = 128 exceeds max_tg_threads = 64 even though each axis <= 64 */
    ctx.max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] = 64u;
    CHECK(validate_plan_no_jit(&ctx, plan, plen, st_ins, 5u, st_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ctx.max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] = 1024u;

    st.tg[0] = 128u; st.tg[1] = 1u;
    plen = pack_plan(plan, sizeof(plan), &st, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, st_ins, 5u, st_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    st.tg[0] = 32u; st.tg[1] = 4u;

    /* Disabled PSO (e.g. lane self-test failed) -> UNSUPPORTED */
    ctx.psos[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] = NULL;
    plen = pack_plan(plan, sizeof(plan), &st, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, st_ins, 5u, st_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);
    ctx.psos[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] = &g_fake_pso_objs[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16];

    /* 3) Epilogue == 2 and in-place contracts (use donated output to isolate epilogue checks) */
    DfmM4BufBinding don_out[1] = { ins[4] };
    DfmM4Cmd ok_ip_ep2 = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_BF16_INPLACE, 0xFFFFu, 1u, 64u, 128u, 64u, 1u, 2u);
    plen = pack_plan(plan, sizeof(plan), &ok_ip_ep2, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Same epilogue==2 inplace on NON-donated output fails because out[0] is unreadable */
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    DfmM4Cmd bad_ep2 = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_BF16, 0xFFFFu, 1u, 64u, 128u, 64u, 1u, 2u);
    plen = pack_plan(plan, sizeof(plan), &bad_ep2, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* In-place kernel with epilogue==0 on donated output isolates the epilogue-zero guard */
    DfmM4Cmd bad_ip_ep0 = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_BF16_INPLACE, 0xFFFFu, 1u, 64u, 128u, 64u, 1u, 0u);
    plen = pack_plan(plan, sizeof(plan), &bad_ip_ep0, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    DfmM4Cmd bad_ep0_partner = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_BF16, DFM_M4_K_QMM_W4_GEMV_BF16_INPLACE, 1u, 64u, 128u, 64u, 1u, 0u);
    plen = pack_plan(plan, sizeof(plan), &bad_ep0_partner, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_grid_alignment_and_bounds\n");
}

static void test_scratch_and_range_set_growth(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    DfmM4BufBinding ins[1] = { make_binding(0u, 0u, 1024u, 4096u) };
    DfmM4BufBinding outs[1] = { make_binding(1u, 0u, 128u, 4096u) };
    DfmM4BufBinding scr = make_binding(2u, 0u, 8192u, 8192u);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 80u * sizeof(DfmM4Cmd)];

    /* 1) Reading uninitialized scratch -> BOUNDS */
    DfmM4Cmd bad_read = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, 128u, 0);
    size_t plen = pack_plan(plan, sizeof(plan), &bad_read, 1u, 256u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2) Valid 3-command adjacent scratch write + merge round trip ([0,64) + [64,128) -> [0,128)) */
    DfmM4Cmd cmds[3];
    cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 0u, 64u, 0);
    cmds[1] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 64u, DFM_M4_SPACE_SCRATCH, 0u, 64u, 64u, 0);
    cmds[2] = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, 128u, 0);
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 128u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, &scr, NULL, NULL) == DFM_M4_OK);

    /* 3) Missing or undersized scratch binding on an otherwise valid plan -> BOUNDS.
     * Use commands touching only [0, 64) with hdr.scratch_bytes = 128 so small_scr (64 B)
     * satisfies every per-arg offset check and isolates the header scratch-size guard. */
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    DfmM4BufBinding out64[1] = { make_binding(1u, 0u, 64u, 4096u) };
    DfmM4Cmd scr64_cmds[2];
    scr64_cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 0u, 64u, 0);
    scr64_cmds[1] = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, 64u, 0);
    size_t scr64_len = pack_plan(plan, sizeof(plan), scr64_cmds, 2u, 128u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, scr64_len, ins, 1u, out64, 1u, &scr, NULL, NULL) == DFM_M4_OK);
    DfmM4BufBinding small_scr = make_binding(2u, 0u, 64u, 64u);
    CHECK(validate_plan_no_jit(&ctx, plan, scr64_len, ins, 1u, out64, 1u, &small_scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Restore 3-command plan for overlap checks */
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 128u, 0u);

    /* 4) Scratch overlapping input or output -> UNSUPPORTED */
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, &ins[0], NULL, NULL) == DFM_M4_E_UNSUPPORTED);
    DfmM4BufBinding ov_out = make_binding(1u, 0u, 512u, 4096u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, &ov_out, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 5) Writing and reading initialized [128, 192) beyond hdr.scratch_bytes (128) even when
     * scr.logical_len (8192) is larger -> BOUNDS; passes with hdr.scratch_bytes = 192 to isolate clamp. */
    DfmM4Cmd clamp_cmds[2];
    clamp_cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 128u, 64u, 0);
    clamp_cmds[1] = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 128u, DFM_M4_SPACE_OUT, 0u, 0u, 64u, 0);
    size_t clamp_ok_len = pack_plan(plan, sizeof(plan), clamp_cmds, 2u, 192u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, clamp_ok_len, ins, 1u, out64, 1u, &scr, NULL, NULL) == DFM_M4_OK);
    size_t clamp_bad_len = pack_plan(plan, sizeof(plan), clamp_cmds, 2u, 128u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, clamp_bad_len, ins, 1u, out64, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 6) Force M4RangeSet heap expansion (> 64 disjoint ranges) + clean free */
    DfmM4Cmd many[72];
    for (uint32_t i = 0; i < 70u; i++) {
        /* Disjoint 16B slices at offset i*32 -> 70 distinct ranges in M4RangeSet */
        many[i] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, (uint64_t)i * 32u, 16u, 0);
    }
    many[70] = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 69u * 32u, DFM_M4_SPACE_OUT, 0u, 0u, 16u, 0);
    DfmM4BufBinding out16[1] = { make_binding(1u, 0u, 16u, 4096u) };
    plen = pack_plan(plan, sizeof(plan), many, 71u, 4096u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, out16, 1u, &scr, NULL, NULL) == DFM_M4_OK);

    printf("PASS: test_scratch_and_range_set_growth\n");
}

static void test_qkv_post_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];

    /* Q=8 rows, KV=4 rows, half_d=32 (dim=64), bf16 (eb=2), Q+K norm + KV cache dynamic scatter */
    const uint32_t half_d = 32u, dim = 64u, eb = 2u;
    const uint32_t q_rows = 8u, kv_rows = 4u, S = 1u, H_q = 8u, H_kv = 4u;
    const uint32_t max_start = 16u;
    const uint64_t dyn_stride = (uint64_t)H_kv * dim;
    const uint64_t kv_cache_bytes = (max_start * dyn_stride + (uint64_t)kv_rows * dim) * eb;

    DfmM4BufBinding ins[6] = {
        make_binding(0u, 0u, (uint64_t)q_rows * dim * eb, 8192u),   /* 0: q_in */
        make_binding(1u, 0u, (uint64_t)kv_rows * dim * eb, 8192u),  /* 1: k_in */
        make_binding(2u, 0u, (uint64_t)kv_rows * dim * eb, 8192u),  /* 2: v_in */
        make_binding(3u, 0u, (uint64_t)half_d * eb, 8192u),         /* 3: cos */
        make_binding(4u, 0u, (uint64_t)dim * eb, 8192u),            /* 4: norm gamma */
        make_binding(5u, 0u, 4u, 4096u)                             /* 5: dyn_start s32 */
    };
    DfmM4BufBinding outs[3] = {
        make_binding(10u, 0u, (uint64_t)q_rows * dim * eb, 8192u),  /* 0: q_out */
        make_binding(11u, 0u, kv_cache_bytes, 65536u),              /* 1: k_cache (donated/pre-copied) */
        make_binding(12u, 0u, kv_cache_bytes, 65536u)               /* 2: v_cache */
    };

    /* For full plan validity, outputs 1 & 2 are defined by preceding copy or donated */
    DfmM4BufBinding ins_full[8] = {
        ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], outs[1], outs[2]
    };

    DfmM4Cmd cmds[3];
    /* Two skipped copies (donated KV caches) + QKV_POST */
    cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 6u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, kv_cache_bytes, 1);
    cmds[1] = make_copy_cmd(DFM_M4_SPACE_IN, 7u, 0u, DFM_M4_SPACE_OUT, 2u, 0u, kv_cache_bytes, 1);

    DfmM4Cmd qkv;
    memset(&qkv, 0, sizeof(qkv));
    qkv.kernel_id = DFM_M4_K_QKV_POST_BF16;
    qkv.kernel_inplace = 0xFFFFu;
    qkv.nargs = 13u;
    qkv.params_len = sizeof(M4QkvPostParams);
    qkv.alias_a = 0xFFu;
    qkv.alias_b = 0xFFu;
    qkv.tg[0] = 128u; qkv.tg[1] = 1u; qkv.tg[2] = 1u;
    qkv.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(q_rows + 2u * kv_rows, 4u);
    qkv.grid[1] = 1u; qkv.grid[2] = 1u;
    qkv.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, ins[0].logical_len);
    qkv.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, ins[1].logical_len);
    qkv.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, ins[2].logical_len);
    qkv.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, ins[3].logical_len);
    qkv.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, ins[3].logical_len);
    qkv.args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, outs[0].logical_len);
    qkv.args[6] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, outs[1].logical_len);
    qkv.args[7] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 2u, 0u, outs[2].logical_len);
    qkv.args[8] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, ins[4].logical_len);
    qkv.args[9] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, ins[4].logical_len);
    qkv.args[10] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    qkv.args[11] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    qkv.args[12] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, 4u);

    M4QkvPostParams p;
    memset(&p, 0, sizeof(p));
    p.half_d = half_d; p.q_rows = q_rows; p.kv_rows = kv_rows;
    p.flags = (1u << 2) | (1u << 3) | (1u << 11) | (1u << 12); /* q_norm, k_norm, dyn, dyn_s32 */
    p.S = S; p.H_q = H_q; p.H_kv = H_kv;
    p.dyn_stride = dyn_stride;
    p.dyn_max_start = max_start;
    memcpy(qkv.params, &p, sizeof(p));
    cmds[2] = qkv;

    uint8_t plan3[sizeof(DfmM4PlanHdr) + 3u * sizeof(DfmM4Cmd)];
    size_t plen = pack_plan(plan3, sizeof(plan3), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan3, plen, ins_full, 8u, outs, 3u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Short k_cache arg length on QKV_POST only (COPY_BYTES passes cleanly) -> BOUNDS */
    cmds[2].args[6].length = outs[1].logical_len - 2u;
    plen = pack_plan(plan3, sizeof(plan3), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan3, plen, ins_full, 8u, outs, 3u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cmds[2].args[6].length = outs[1].logical_len;

    /* Invalid slice stride < slice_heads * dim -> BOUNDS */
    p.q_slice_stride = 32u;
    p.q_slice_heads = 2u;
    memcpy(cmds[2].params, &p, sizeof(p));
    plen = pack_plan(plan3, sizeof(plan3), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan3, plen, ins_full, 8u, outs, 3u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Without preceding copy on outputs 1&2 -> out_defined[1]==0 -> BOUNDS */
    p.q_slice_stride = 0u; p.q_slice_heads = 0u;
    memcpy(qkv.params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), &qkv, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 6u, outs, 3u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_qkv_post_validation\n");
}

static void test_out_defined_donation_liveness_and_aliasing(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 4u * sizeof(DfmM4Cmd)];

    /* 1) Empty plan rejects nonempty output, accepts zero-byte output */
    DfmM4BufBinding out_nonempty[1] = { make_binding(1u, 0u, 64u, 4096u) };
    DfmM4BufBinding out_empty[1] = { make_binding(1u, 0u, 0u, 4096u) };
    size_t plen = pack_plan(plan, sizeof(plan), NULL, 0u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, NULL, 0u, out_nonempty, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, NULL, 0u, out_empty, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* 2) Valid donated in-place RMSNorm */
    DfmM4BufBinding don_in[1] = { make_binding(0u, 0u, 512u, 4096u) };
    DfmM4BufBinding don_out[1] = { don_in[0] };
    DfmM4Cmd c_rms = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, DFM_M4_K_RMS_NORM_BF16_INPLACE);
    plen = pack_plan(plan, sizeof(plan), &c_rms, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, don_in, 1u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* 3) Donation liveness violation: cmd 0 overwrites donated in[0] via out[0], cmd 1 reads in[0] */
    DfmM4BufBinding two_outs[2] = { don_in[0], make_binding(2u, 0u, 512u, 4096u) };
    DfmM4Cmd cmds[2];
    cmds[0] = c_rms;
    cmds[1] = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, 0xFFFFu);
    cmds[1].args[2].slot = 1u; /* writes out[1], reads overwritten in[0] */
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, don_in, 1u, two_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 4) Donation liveness via inpl_src_arg: cmd 0 overwrites in[0], cmd 1 aliases in[0] -> out[0] again */
    cmds[1] = c_rms;
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, don_in, 1u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 5) Commutative ELEM_BINARY donated-b swap (add ok, sub rejected) */
    DfmM4BufBinding bin_ins[2] = {
        make_binding(0u, 0u, 256u, 4096u),
        make_binding(1u, 0u, 256u, 4096u)
    };
    DfmM4BufBinding bin_out_b[1] = { bin_ins[1] }; /* out == b, a != out */
    DfmM4Cmd add_cmd = make_elem_binary_cmd(128u, 0u, DFM_M4_K_ELEM_BINARY_BF16, DFM_M4_K_ELEM_BINARY_BF16_INPLACE);
    plen = pack_plan(plan, sizeof(plan), &add_cmd, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bin_ins, 2u, bin_out_b, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    DfmM4Cmd sub_cmd = make_elem_binary_cmd(128u, 1u, DFM_M4_K_ELEM_BINARY_BF16, DFM_M4_K_ELEM_BINARY_BF16_INPLACE);
    plen = pack_plan(plan, sizeof(plan), &sub_cmd, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bin_ins, 2u, bin_out_b, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 6) Overlapping distinct output buffers -> UNSUPPORTED */
    DfmM4BufBinding ov_outs[2] = {
        make_binding(3u, 0u, 256u, 4096u),
        make_binding(3u, 128u, 256u, 4096u)
    };
    plen = pack_plan(plan, sizeof(plan), &add_cmd, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bin_ins, 2u, ov_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 7) Writing to SPACE_IN or missing ARG_WRITE flag (512B baseline passes first) -> BOUNDS */
    DfmM4BufBinding out_512[1] = { make_binding(4u, 0u, 512u, 4096u) };
    DfmM4Cmd bad_wr = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, 0xFFFFu);
    plen = pack_plan(plan, sizeof(plan), &bad_wr, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, don_in, 1u, out_512, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    bad_wr.args[2].flags = DFM_M4_ARG_READ;
    plen = pack_plan(plan, sizeof(plan), &bad_wr, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, don_in, 1u, out_512, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    bad_wr.args[2].flags = DFM_M4_ARG_WRITE;
    bad_wr.args[2].space = DFM_M4_SPACE_IN;
    plen = pack_plan(plan, sizeof(plan), &bad_wr, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, don_in, 1u, out_512, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_out_defined_donation_liveness_and_aliasing\n");
}

static void test_intra_arg_write_races(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 2u * sizeof(DfmM4Cmd)];

    /* 1) Batched GEMM with overlapping out_batch_stride < M*N (pre-defined output isolates stride check) -> BOUNDS */
    DfmM4BufBinding g_ins[2] = {
        make_binding(0u, 0u, 2u * 16u * 16u * 2u, 65536u),
        make_binding(1u, 0u, 2u * 16u * 16u * 2u, 65536u)
    };
    DfmM4BufBinding g_outs[1] = { make_binding(2u, 0u, 2u * 16u * 16u * 2u, 65536u) };
    DfmM4Cmd g_cmds[2];
    g_cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, g_outs[0].logical_len, 0);
    DfmM4Cmd gemm;
    memset(&gemm, 0, sizeof(gemm));
    gemm.kernel_id = DFM_M4_K_GEMM_NN_BF16;
    gemm.kernel_inplace = 0xFFFFu;
    gemm.nargs = 4u;
    gemm.params_len = sizeof(M4GemmParams);
    gemm.alias_a = 0xFFu; gemm.alias_b = 0xFFu;
    gemm.grid[0] = 1u; gemm.grid[1] = 1u; gemm.grid[2] = 2u;
    gemm.tg[0] = 128u; gemm.tg[1] = 1u; gemm.tg[2] = 1u;
    gemm.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, g_ins[0].logical_len);
    gemm.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, g_ins[1].logical_len);
    gemm.args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    gemm.args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, g_outs[0].logical_len);
    M4GemmParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.M = 16u; gp.N = 16u; gp.K = 16u; gp.batch_count = 2u;
    gp.a_batch_stride = 256u; gp.b_batch_stride = 256u; gp.out_batch_stride = 256u;
    memcpy(gemm.params, &gp, sizeof(gp));
    g_cmds[1] = gemm;
    size_t plen = pack_plan(plan, sizeof(plan), g_cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, g_ins, 2u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    gp.out_batch_stride = 128u; /* < M*N = 256 -> race! */
    memcpy(g_cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), g_cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, g_ins, 2u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2) PUT_SLICE_ND with overlapping dst_strides (src_shape={4,4}, dst_strides={2,1}) -> BOUNDS */
    DfmM4BufBinding ps_ins[2] = {
        make_binding(0u, 0u, 64u * 4u, 4096u), /* base copy src */
        make_binding(1u, 0u, 16u * 4u, 4096u)  /* slice src */
    };
    DfmM4BufBinding ps_outs[1] = { make_binding(2u, 0u, 64u * 4u, 4096u) };
    DfmM4Cmd cmds[2];
    cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, 64u * 4u, 0);
    DfmM4Cmd ps;
    memset(&ps, 0, sizeof(ps));
    ps.kernel_id = DFM_M4_K_PUT_SLICE_ND;
    ps.kernel_inplace = 0xFFFFu;
    ps.nargs = 3u;
    ps.params_len = sizeof(M4PutSliceNdParams);
    ps.alias_a = 0xFFu; ps.alias_b = 0xFFu;
    ps.grid[0] = 1u; ps.grid[1] = 1u; ps.grid[2] = 1u;
    ps.tg[0] = 64u; ps.tg[1] = 1u; ps.tg[2] = 1u;
    ps.args[0] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 64u * 4u);
    ps.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 16u * 4u);
    ps.args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    M4PutSliceNdParams psp;
    memset(&psp, 0, sizeof(psp));
    psp.ndim = 2u; psp.elem_bytes = 4u; psp.total_elems = 16u; psp.dyn_axis = 0xFFu;
    psp.src_shape[0] = 4u; psp.src_shape[1] = 4u;
    psp.dst_strides[0] = 8u; psp.dst_strides[1] = 1u;
    memcpy(ps.params, &psp, sizeof(psp));
    cmds[1] = ps;
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ps_ins, 2u, ps_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Without preceding COPY_BYTES, PUT_SLICE_ND alone does not define output -> BOUNDS */
    plen = pack_plan(plan, sizeof(plan), &ps, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ps_ins, 2u, ps_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Overlapping strides {2, 1} on {4, 4} -> intra-arg write race -> BOUNDS */
    psp.dst_strides[0] = 2u;
    memcpy(cmds[1].params, &psp, sizeof(psp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ps_ins, 2u, ps_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Zero stride on active axis -> BOUNDS */
    psp.dst_strides[0] = 0u;
    memcpy(cmds[1].params, &psp, sizeof(psp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ps_ins, 2u, ps_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_intra_arg_write_races\n");
}

/* ---------------- Runtime Kernel Descriptor & Mixed-Plan Unit Tests ---------------- */

static DfmM4JitArgDesc make_jit_arg_desc(
    uint64_t const_elems,
    uint8_t access,
    uint8_t full_write,
    uint8_t elem_bytes,
    uint8_t align,
    uint8_t ndyn,
    const uint8_t *dyn_words
) {
    DfmM4JitArgDesc a;
    memset(&a, 0, sizeof(a));
    a.const_elems = const_elems;
    a.access = access;
    a.full_write = full_write;
    a.elem_bytes = elem_bytes;
    a.align = align;
    a.ndyn = ndyn;
    for (uint8_t i = 0; i < DFM_M4_JIT_MAX_DYN; i++) {
        a.dyn_word[i] = (i < ndyn && dyn_words) ? dyn_words[i] : 0xFFu;
    }
    return a;
}

static DfmM4JitKernelDesc make_jit_binary_desc(
    uint64_t const_elems,
    uint8_t elem_bytes,
    uint8_t ndyn,
    const uint8_t *dyn_words,
    uint8_t params_len,
    uint16_t flags,
    uint32_t key_tag,
    int allow_inplace
) {
    DfmM4JitKernelDesc d;
    memset(&d, 0, sizeof(d));
    d.desc_abi = DFM_M4_JIT_DESC_ABI;
    d.nargs = 3u;
    d.params_len = params_len;
    d.alias_a = allow_inplace ? 0u : 0xFFu;
    d.alias_b = allow_inplace ? 2u : 0xFFu;
    d.read_mask = (uint16_t)((1u << 0) | (1u << 1));
    d.write_mask = (uint16_t)(1u << 2);
    d.full_write_mask = (uint16_t)(1u << 2);
    d.tg_multiple = 1u;
    d.tg_max = 256u;
    d.flags = flags;
    d.key_tag = key_tag;
    d.args[0] = make_jit_arg_desc(const_elems, DFM_M4_ARG_READ, 0u, elem_bytes, elem_bytes, ndyn, dyn_words);
    d.args[1] = make_jit_arg_desc(const_elems, DFM_M4_ARG_READ, 0u, elem_bytes, elem_bytes, ndyn, dyn_words);
    d.args[2] = make_jit_arg_desc(const_elems, DFM_M4_ARG_WRITE, 1u, elem_bytes, elem_bytes, ndyn, dyn_words);
    return d;
}

static DfmM4Cmd make_jit_binary_cmd(
    uint16_t jit_idx,
    const DfmM4JitKernelDesc *desc,
    uint32_t n_elems,
    uint64_t nbytes,
    int enable_inplace
) {
    DfmM4Cmd c;
    memset(&c, 0, sizeof(c));
    c.kernel_id = (uint16_t)(DFM_M4_JIT_BASE + jit_idx);
    c.kernel_inplace = enable_inplace ? c.kernel_id : 0xFFFFu;
    c.nargs = desc->nargs;
    c.params_len = desc->params_len;
    c.alias_a = enable_inplace ? desc->alias_a : 0xFFu;
    c.alias_b = enable_inplace ? desc->alias_b : 0xFFu;
    c.cmd_flags = enable_inplace ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
    c.reserved = desc->key_tag;
    c.tg[0] = 64u; c.tg[1] = 1u; c.tg[2] = 1u;
    uint64_t gx = dfm_m4_ceil_div_u64(n_elems > 0u ? n_elems : 1u, c.tg[0]);
    c.grid[0] = (gx > 65535u) ? 65535u : (uint32_t)gx;
    c.grid[1] = 1u; c.grid[2] = 1u;
    c.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, nbytes);
    c.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, nbytes);
    c.args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, nbytes);
    memcpy(c.params, &n_elems, sizeof(n_elems));
    return c;
}

static void test_jit_desc_audit(void) {
    const uint8_t dw0[1] = { 0u };
    DfmM4JitKernelDesc base = make_jit_binary_desc(
        1u, 4u, 1u, dw0, 8u, DFM_M4_JIT_F_GRID_STRIDE | DFM_M4_JIT_F_IDX32, 0xA1B2C3D4u, 1
    );
    CHECK(dfm_m4_jit_desc_audit(NULL) == DFM_M4_E_BOUNDS);
    CHECK(dfm_m4_jit_desc_audit(&base) == DFM_M4_OK);

    /* tg_multiple == 32 with tg_max divisible by 32 */
    DfmM4JitKernelDesc d = base;
    d.tg_multiple = 32u; d.tg_max = 512u;
    CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_OK);
    d.tg_max = 500u; /* not divisible by 32 */
    CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d.tg_multiple = 16u; d.tg_max = 256u;
    CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d.tg_multiple = 1u; d.tg_max = 1025u;
    CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);

    /* desc_abi, nargs, params_len, flags, key_tag */
    d = base; d.desc_abi = 0u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.nargs = 0u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.nargs = DFM_M4_MAX_ARGS + 1u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.params_len = 0u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.params_len = 6u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.params_len = 132u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.flags = DFM_M4_JIT_F_IDX32; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.flags = DFM_M4_JIT_F_GRID_STRIDE | 4u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.key_tag = 0u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);

    /* Per-arg field validation */
    d = base; d.args[0].const_elems = 0u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].access = 0u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].access = 4u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].full_write = 1u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[2].full_write = 2u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].elem_bytes = 3u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].align = 2u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].align = 6u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].align = 32u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].ndyn = 5u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].dyn_word[0] = 2u; /* params_len=8 -> nwords=2 */ CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].dyn_word[1] = 0u; /* unused must be 0xFF */ CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].reserved[3] = 1u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[3].const_elems = 1u; /* unused slot must be all-zero */ CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);

    /* Mask consistency & non-zero write_mask */
    d = base; d.read_mask ^= 1u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.write_mask ^= (1u << 2); CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.full_write_mask = 0u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base;
    d.alias_a = 0xFFu; d.alias_b = 0xFFu;
    d.args[2].access = DFM_M4_ARG_READ; d.args[2].full_write = 0u;
    d.read_mask = 7u; d.write_mask = 0u; d.full_write_mask = 0u;
    CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);

    /* Alias pair contracts */
    d = base; d.alias_a = 0u; d.alias_b = 0xFFu; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.alias_a = 2u; d.alias_b = 2u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.alias_a = 0u; d.alias_b = 1u; /* arg 1 is not full_write */ CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base;
    d.args[0].access = (uint8_t)(DFM_M4_ARG_READ | DFM_M4_ARG_WRITE);
    d.write_mask |= 1u;
    CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].const_elems = 2u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].elem_bytes = 2u; d.args[0].align = 2u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);
    d = base; d.args[0].dyn_word[0] = 1u; CHECK(dfm_m4_jit_desc_audit(&d) == DFM_M4_E_BOUNDS);

    printf("PASS: test_jit_desc_audit\n");
}

static void test_jit_plan_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 4u * sizeof(DfmM4Cmd)];

    const uint8_t dw0[1] = { 0u };
    DfmM4JitKernelDesc desc0 = make_jit_binary_desc(
        1u, 4u, 1u, dw0, 8u, DFM_M4_JIT_F_GRID_STRIDE | DFM_M4_JIT_F_IDX32, 0x11223344u, 1
    );
    DfmM4JitKernelDesc desc1 = make_jit_binary_desc(
        1u, 4u, 1u, dw0, 8u, DFM_M4_JIT_F_GRID_STRIDE | DFM_M4_JIT_F_IDX32, 0x55667788u, 1
    );
    DfmM4JitView jits[2] = {
        { &desc0, &g_fake_jit_pso_objs[0], &g_fake_jit_pso_inpl_objs[0], 256u, 128u },
        { &desc1, &g_fake_jit_pso_objs[1], NULL, 256u, 0u }
    };

    DfmM4BufBinding ins[2] = {
        make_binding(0u, 0u, 1024u, 4096u),
        make_binding(1u, 0u, 1024u, 4096u)
    };
    DfmM4BufBinding outs[1] = { make_binding(2u, 0u, 1024u, 4096u) };

    /* 1) Valid out-of-place JIT command */
    DfmM4Cmd c0 = make_jit_binary_cmd(0u, &desc0, 256u, 1024u, 0);
    size_t plen = pack_plan(plan, sizeof(plan), &c0, 1u, 0u, 0u);
    uint32_t active = 0u;
    int has_jit = 0;
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, &active, NULL, &has_jit) == DFM_M4_OK);
    CHECK(active == 1u && has_jit == 1);

    /* 2) Index bounds: j >= num_jit_kernels and kernel_id in gap [101, 0x8000) -> BOUNDS */
    DfmM4Cmd c_oob = c0;
    c_oob.kernel_id = (uint16_t)(DFM_M4_JIT_BASE + 2u);
    plen = pack_plan(plan, sizeof(plan), &c_oob, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    c_oob.kernel_id = DFM_M4_KERNEL_COUNT;
    plen = pack_plan(plan, sizeof(plan), &c_oob, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 3) Anti-swap key_tag rejection: passing swapped jits = {desc1, desc0} rejects cmd targeting desc0 */
    DfmM4JitView swapped[2] = { jits[1], jits[0] };
    plen = pack_plan(plan, sizeof(plan), &c0, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, swapped, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 4) NULL desc / NULL pso / corrupt desc -> UNSUPPORTED */
    DfmM4JitView bad_j = jits[0];
    bad_j.pso = NULL;
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, &bad_j, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);
    bad_j = jits[0];
    bad_j.desc = NULL;
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, &bad_j, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);
    DfmM4JitKernelDesc corrupt = desc0;
    corrupt.flags = 0u;
    bad_j = jits[0];
    bad_j.desc = &corrupt;
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, &bad_j, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 5) Reject SKIP_IF_SAME_BUF, bad tg, and grid*tg > UINT32_MAX */
    DfmM4Cmd c_bad = c0;
    c_bad.cmd_flags = DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF;
    plen = pack_plan(plan, sizeof(plan), &c_bad, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    c_bad = c0; c_bad.tg[1] = 2u;
    plen = pack_plan(plan, sizeof(plan), &c_bad, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    c_bad = c0; c_bad.tg[0] = 512u; /* > max_tg = 256 */
    plen = pack_plan(plan, sizeof(plan), &c_bad, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    c_bad = c0; c_bad.grid[1] = 2u; /* 1D JIT grid requires grid[1] == 1 */
    plen = pack_plan(plan, sizeof(plan), &c_bad, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    c_bad = c0; c_bad.grid[2] = 2u; /* 1D JIT grid requires grid[2] == 1 */
    plen = pack_plan(plan, sizeof(plan), &c_bad, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    c_bad = c0; c_bad.grid[0] = 0x4000000u; c_bad.grid[1] = 1u; c_bad.tg[0] = 64u; /* 2^32 > UINT32_MAX */
    plen = pack_plan(plan, sizeof(plan), &c_bad, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 6) Footprint uint64 overflow and IDX32 boundary */
    const uint8_t dw01[2] = { 0u, 1u };
    DfmM4JitKernelDesc ov_desc = make_jit_binary_desc(
        1ULL << 40, 4u, 1u, dw0, 8u, DFM_M4_JIT_F_GRID_STRIDE, 0xCAFEBABEu, 0
    );
    DfmM4JitView ov_view = { &ov_desc, &g_fake_jit_pso_objs[2], NULL, 256u, 0u };
    DfmM4Cmd c_ov = make_jit_binary_cmd(0u, &ov_desc, 1u << 26, 1024u, 0); /* 2^40 * 2^26 overflows u64 */
    plen = pack_plan(plan, sizeof(plan), &c_ov, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, &ov_view, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    DfmM4JitKernelDesc idx32_desc = make_jit_binary_desc(
        1u, 1u, 2u, dw01, 8u, DFM_M4_JIT_F_GRID_STRIDE | DFM_M4_JIT_F_IDX32, 0x33445566u, 0
    );
    DfmM4JitView idx32_view = { &idx32_desc, &g_fake_jit_pso_objs[3], NULL, 256u, 0u };
    uint64_t huge_cap = (1ULL << 33);
    DfmM4BufBinding huge_ins[2] = {
        make_binding(0u, 0u, huge_cap, huge_cap),
        make_binding(1u, 0u, huge_cap, huge_cap)
    };
    DfmM4BufBinding huge_out[1] = { make_binding(2u, 0u, 0xFFFFFFFFULL, huge_cap) };
    DfmM4Cmd c_idx = make_jit_binary_cmd(0u, &idx32_desc, 1u, 0xFFFFFFFFULL, 0);
    uint32_t w0 = 0xFFFFFFFFu, w1 = 1u; /* elems = 2^32 - 1 -> OK under IDX32 */
    memcpy(c_idx.params + 0u, &w0, 4u);
    memcpy(c_idx.params + 4u, &w1, 4u);
    plen = pack_plan(plan, sizeof(plan), &c_idx, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, huge_ins, 2u, huge_out, 1u, NULL, &idx32_view, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* elems = 2^32 -> rejected under IDX32, accepted without IDX32 */
    w0 = 0x80000000u; w1 = 2u;
    huge_out[0] = make_binding(2u, 0u, 0x100000000ULL, huge_cap);
    c_idx = make_jit_binary_cmd(0u, &idx32_desc, 1u, 0x100000000ULL, 0);
    memcpy(c_idx.params + 0u, &w0, 4u);
    memcpy(c_idx.params + 4u, &w1, 4u);
    plen = pack_plan(plan, sizeof(plan), &c_idx, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, huge_ins, 2u, huge_out, 1u, NULL, &idx32_view, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    idx32_desc.flags = DFM_M4_JIT_F_GRID_STRIDE; /* 64-bit indexing */
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, huge_ins, 2u, huge_out, 1u, NULL, &idx32_view, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* 7) Strict MSL 5.2 in-place aliasing: with pso_inplace -> OK; without pso_inplace -> UNSUPPORTED; partial overlap -> UNSUPPORTED */
    DfmM4BufBinding don_out[1] = { ins[0] };
    DfmM4Cmd c_inpl = make_jit_binary_cmd(0u, &desc0, 256u, 1024u, 1);
    plen = pack_plan(plan, sizeof(plan), &c_inpl, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, don_out, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_OK);

    /* max_tg_inplace = 128 rejects tg[0] = 256 on in-place execution while allowing it out-of-place */
    c_inpl.tg[0] = 256u;
    plen = pack_plan(plan, sizeof(plan), &c_inpl, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_OK);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, don_out, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    c_inpl.tg[0] = 64u;

    /* Exact aliasing when pso_inplace == NULL (jits[1]) -> UNSUPPORTED */
    DfmM4Cmd c_no_ip = make_jit_binary_cmd(1u, &desc1, 256u, 1024u, 1);
    plen = pack_plan(plan, sizeof(plan), &c_no_ip, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, don_out, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* Partial overlap between alias_a and alias_b -> UNSUPPORTED */
    DfmM4BufBinding part_out[1] = { make_binding(0u, 128u, 1024u, 4096u) };
    plen = pack_plan(plan, sizeof(plan), &c_inpl, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, part_out, 1u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 8) Mixed built-in + JIT scratch handoff & donation liveness */
    DfmM4BufBinding scr = make_binding(20u, 0u, 2048u, 4096u);
    DfmM4Cmd mixed[2];
    mixed[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 0u, 1024u, 0);
    mixed[1] = make_jit_binary_cmd(0u, &desc0, 256u, 1024u, 0);
    mixed[1].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, 1024u);
    plen = pack_plan(plan, sizeof(plan), mixed, 2u, 1024u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, &scr, jits, 2u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Uninitialized scratch read by JIT -> BOUNDS */
    plen = pack_plan(plan, sizeof(plan), &mixed[1], 1u, 1024u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, outs, 1u, &scr, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Donation liveness: JIT cmd 0 overwrites donated in[0] via out[0], built-in cmd 1 reads in[0] -> UNSUPPORTED */
    DfmM4BufBinding two_outs[2] = { ins[0], make_binding(5u, 0u, 1024u, 4096u) };
    mixed[0] = make_jit_binary_cmd(0u, &desc0, 256u, 1024u, 1);
    mixed[1] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, 1024u, 0);
    plen = pack_plan(plan, sizeof(plan), mixed, 2u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, two_outs, 2u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* Reverse direction: built-in cmd 0 overwrites donated in[0], JIT cmd 1 tries in-place on in[0] -> UNSUPPORTED */
    mixed[0] = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_F32, DFM_M4_K_RMS_NORM_F32_INPLACE);
    mixed[1] = make_jit_binary_cmd(0u, &desc0, 256u, 1024u, 1);
    mixed[1].args[2].slot = 1u;
    plen = pack_plan(plan, sizeof(plan), mixed, 2u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 2u, two_outs, 2u, NULL, jits, 2u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    printf("PASS: test_jit_plan_validation\n");
}

/* ---------------- Deterministic 20,000-Iteration Malformed-POD Fuzzer ---------------- */

static uint64_t g_rng = 0x5EED1234CAFEBABEULL;

static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}

static uint32_t rng_u32(uint32_t bound) {
    return (bound == 0u) ? 0u : (uint32_t)(rng_next() % (uint64_t)bound);
}

static void fill_random_bytes(uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = (uint8_t)(rng_next() & 0xFFu);
    }
}

static void assert_valid_rc(int32_t rc) {
    CHECK(rc == DFM_M4_OK || rc == DFM_M4_E_BOUNDS ||
          rc == DFM_M4_E_UNSUPPORTED || rc == DFM_M4_E_ENCODE);
}

/* Post-validation oracle: replays every command of an accepted plan and enforces physical & logical bounds. */
static void verify_accepted_plan_oracle(
    const DfmM4Ctx *ctx,
    const uint8_t *plan_buf,
    size_t plen,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    const DfmM4JitView *jit_kernels,
    uint32_t num_jit_kernels,
    uint32_t active,
    const DfmM4PlanHdr *hdr,
    uint32_t *ok_by_kid
) {
    CHECK(hdr->magic == DFM_M4_PLAN_MAGIC);
    CHECK(hdr->plan_abi == DFM_M4_PLAN_ABI);
    CHECK(hdr->ncmd <= DFM_M4_MAX_CMDS);
    CHECK(plen == sizeof(DfmM4PlanHdr) + (size_t)hdr->ncmd * sizeof(DfmM4Cmd));
    CHECK(active <= hdr->ncmd);

    for (uint32_t j = 0; j < num_jit_kernels; j++) {
        CHECK(jit_kernels != NULL);
        CHECK(jit_kernels[j].desc != NULL && jit_kernels[j].pso != NULL);
        CHECK(dfm_m4_jit_desc_audit(jit_kernels[j].desc) == DFM_M4_OK);
    }

    DfmM4BufBinding eff_scratch_buf;
    const DfmM4BufBinding *eff_scratch = NULL;
    if (hdr->scratch_bytes > 0u) {
        CHECK(scratch != NULL && scratch->supported != 0u);
        CHECK(scratch->logical_len >= hdr->scratch_bytes);
        eff_scratch_buf = *scratch;
        eff_scratch_buf.logical_len = hdr->scratch_bytes;
        eff_scratch = &eff_scratch_buf;
    }

    const uint8_t *cmd_bytes = plan_buf + sizeof(DfmM4PlanHdr);
    uint32_t oracle_active = 0u;

    for (uint32_t ci = 0; ci < hdr->ncmd; ci++) {
        DfmM4Cmd cmd;
        memcpy(&cmd, cmd_bytes + (size_t)ci * sizeof(DfmM4Cmd), sizeof(cmd));
        CHECK(cmd.nargs <= DFM_M4_MAX_ARGS);

        DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
        for (uint8_t a = 0; a < cmd.nargs; a++) {
            int32_t rrc = dfm_m4_resolve_arg(
                ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, eff_scratch, &rargs[a]
            );
            CHECK(rrc == DFM_M4_OK);

            if (!rargs[a].is_null) {
                const DfmM4BufBinding *b = NULL;
                if (rargs[a].space == DFM_M4_SPACE_IN) {
                    CHECK(rargs[a].slot < num_inputs);
                    b = &inputs[rargs[a].slot];
                } else if (rargs[a].space == DFM_M4_SPACE_OUT) {
                    CHECK(rargs[a].slot < num_outputs);
                    b = &outputs[rargs[a].slot];
                } else if (rargs[a].space == DFM_M4_SPACE_SCRATCH) {
                    CHECK(eff_scratch != NULL);
                    b = eff_scratch;
                } else {
                    CHECK(0);
                }

                CHECK(b != NULL && b->supported != 0u && b->mtl_buf != NULL);
                CHECK(rargs[a].rel_offset <= b->logical_len);
                CHECK(rargs[a].length <= b->logical_len - rargs[a].rel_offset);
                CHECK(b->base_offset <= b->mtl_cap);
                CHECK(rargs[a].abs_offset >= b->base_offset);
                CHECK(rargs[a].abs_offset <= b->mtl_cap);
                CHECK(rargs[a].length <= b->mtl_cap - rargs[a].abs_offset);
                CHECK(rargs[a].abs_offset + rargs[a].length <= b->mtl_cap);
                CHECK(rargs[a].rel_offset + rargs[a].length <= b->logical_len);
            }
        }

        if (cmd.kernel_id >= DFM_M4_JIT_BASE) {
            uint32_t j = (uint32_t)cmd.kernel_id - DFM_M4_JIT_BASE;
            CHECK(j < num_jit_kernels);
            const DfmM4JitView *jv = &jit_kernels[j];
            const DfmM4JitKernelDesc *desc = jv->desc;
            CHECK(cmd.reserved == desc->key_tag);
            CHECK(cmd.nargs == desc->nargs && cmd.params_len == desc->params_len);
            int use_inplace = 0;
            void *eff_pso = NULL;
            uint32_t eff_max_tg = 0u;
            int32_t prc = dfm_m4_prepare_jit_bindings(
                ctx, &cmd, jv, rargs, &use_inplace, &eff_pso, &eff_max_tg, NULL
            );
            CHECK(prc == DFM_M4_OK);
            CHECK(eff_pso != NULL);
            CHECK(cmd.grid[0] >= 1u && cmd.grid[1] == 1u && cmd.grid[2] == 1u);
            CHECK(cmd.tg[1] == 1u && cmd.tg[2] == 1u);
            CHECK(cmd.tg[0] >= 1u && cmd.tg[0] <= eff_max_tg && (cmd.tg[0] % desc->tg_multiple) == 0u);
            uint64_t gprod = 0u, tot = 0u;
            CHECK(dfm_m4_mul3_u64(cmd.grid[0], cmd.grid[1], cmd.grid[2], &gprod) == 1);
            CHECK(dfm_m4_mul_u64(gprod, cmd.tg[0], &tot) == 1 && tot <= UINT32_MAX);
            for (uint8_t a = 0; a < desc->nargs; a++) {
                const DfmM4JitArgDesc *ad = &desc->args[a];
                uint64_t elems = ad->const_elems;
                for (uint8_t i = 0; i < ad->ndyn; i++) {
                    uint32_t w = 0u;
                    memcpy(&w, cmd.params + (size_t)ad->dyn_word[i] * 4u, 4u);
                    CHECK(dfm_m4_mul_u64(elems, (uint64_t)w, &elems) == 1);
                }
                if ((desc->flags & DFM_M4_JIT_F_IDX32) != 0u) {
                    CHECK(elems <= UINT32_MAX);
                }
                uint64_t fp_bytes = 0u;
                CHECK(dfm_m4_mul_u64(elems, (uint64_t)ad->elem_bytes, &fp_bytes) == 1);
                const DfmM4ResolvedArg *check_ra = (use_inplace && a == cmd.alias_a)
                    ? &rargs[cmd.alias_b] : &rargs[a];
                CHECK(dfm_m4_need_buf(check_ra, fp_bytes, (uint64_t)ad->align) == 1);
            }
            oracle_active++;
        } else {
            CHECK(cmd.kernel_id < DFM_M4_KERNEL_COUNT);
            M4KernelMeta base_meta = dfm_m4_kernel_meta(cmd.kernel_id);
            uint16_t eff_kernel = cmd.kernel_id;
            int skip = 0;
            int32_t prc = dfm_m4_prepare_cmd_bindings(
                ctx, &cmd, &base_meta, rargs, &eff_kernel, &skip, NULL
            );
            CHECK(prc == DFM_M4_OK);
            if (skip) continue;

            CHECK(eff_kernel < DFM_M4_KERNEL_COUNT);
            CHECK(ctx->psos[eff_kernel] != NULL);
            uint64_t tg_total = 0u;
            CHECK(dfm_m4_mul3_u64(cmd.tg[0], cmd.tg[1], cmd.tg[2], &tg_total) == 1);
            CHECK(tg_total >= 1u && tg_total <= (uint64_t)ctx->max_tg_threads[eff_kernel]);
            if (ok_by_kid != NULL) ok_by_kid[eff_kernel]++;
            oracle_active++;
        }
    }

    CHECK(oracle_active == active);
}

/* Constructs a valid 1..3-command plan exercising exact effective opcode `kid` (111..198). */
static void build_valid_plan_for_kid(
    uint16_t kid,
    DfmM4Cmd *cmds,
    uint32_t *out_ncmd,
    DfmM4BufBinding *ins,
    uint32_t *out_num_in,
    DfmM4BufBinding *outs,
    uint32_t *out_num_out,
    DfmM4BufBinding *scr,
    const DfmM4BufBinding **out_scr_ptr,
    uint64_t *out_scr_bytes
) {
    M4KernelMeta m = dfm_m4_kernel_meta(kid);
    int want_inpl = (m.is_inplace != 0u);
    uint16_t base_kid = want_inpl ? (uint16_t)(kid - 1u) : kid;
    M4KernelMeta bm = dfm_m4_kernel_meta(base_kid);
    uint64_t eb = (uint64_t)bm.elem_bytes;

    memset(cmds, 0, 3u * sizeof(DfmM4Cmd));
    *out_ncmd = 1u;
    *out_num_in = 0u;
    *out_num_out = 1u;
    *out_scr_ptr = NULL;
    *out_scr_bytes = 0u;

    switch (bm.family) {
        case M4_FAM_CAUSAL_DEPTHWISE_CONV1D: {
            uint64_t x_b = 2u * 4u * 16u * eb, w_b = 16u * 4u * eb, st_b = 2u * 3u * 16u * eb;
            ins[0] = make_binding(0u, 0u, x_b, 4096u);
            ins[1] = make_binding(1u, 0u, w_b, 4096u);
            ins[2] = make_binding(2u, 0u, st_b, 4096u);
            outs[0] = make_binding(10u, 0u, x_b, 4096u);
            outs[1] = make_binding(11u, 0u, st_b, 4096u);
            *out_num_in = 3u; *out_num_out = 2u; *out_ncmd = 2u;
            cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 2u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, st_b, 1);
            cmds[1].kernel_id = base_kid; cmds[1].kernel_inplace = 0xFFFFu;
            cmds[1].nargs = 6u; cmds[1].params_len = sizeof(M4Conv1dDwParams);
            cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
            cmds[1].grid[0] = 1u; cmds[1].grid[1] = 1u; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 256u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[1].args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[1].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, st_b);
            cmds[1].args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, x_b);
            M4Conv1dDwParams p;
            memset(&p, 0, sizeof(p));
            p.b = 2u; p.t = 4u; p.c = 16u; p.ksz = 4u; p.dil = 1u; p.state_rows = 3u;
            memcpy(cmds[1].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_RMS_NORM_EX: {
            uint64_t x_b = 2u * 64u * eb, g_b = 64u * eb;
            ins[0] = make_binding(0u, 0u, x_b, 4096u);
            ins[1] = make_binding(1u, 0u, g_b, 4096u);
            outs[0] = want_inpl ? ins[0] : make_binding(10u, 0u, x_b, 4096u);
            *out_num_in = 2u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 5u; cmds[0].params_len = sizeof(M4RmsNormExParams);
            cmds[0].alias_a = want_inpl ? 0u : 0xFFu;
            cmds[0].alias_b = want_inpl ? 4u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            cmds[0].grid[0] = 2u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 32u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, g_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_OUT, want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE, 0u, 0u, x_b);
            M4RmsNormExParams p;
            memset(&p, 0, sizeof(p));
            p.rows = 2u; p.cols = 64u; p.group_size = 64u; p.gamma_groups = 1u;
            p.flags = 1u; p.eps_bits = 0x358637BDu; p.denom_bits = 0x42800000u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GATED_DELTA_STEP: {
            int packed = (bm.aux0 != 0u);
            uint64_t qk_b = 1u * 2u * 2u * 128u * eb;
            uint64_t vy_b = 1u * 2u * 4u * 16u * eb;
            uint64_t ab_b = 1u * 2u * 4u * eb;
            uint64_t hv_b = 4u * eb;
            uint64_t st_b = 1u * 4u * 16u * 128u * 4u;
            ins[0] = make_binding(0u, 0u, qk_b, 8192u);
            ins[1] = make_binding(1u, 0u, qk_b, 8192u);
            ins[2] = make_binding(2u, 0u, vy_b, 4096u);
            ins[3] = make_binding(3u, 0u, ab_b, 4096u);
            ins[4] = make_binding(4u, 0u, ab_b, 4096u);
            ins[5] = make_binding(5u, 0u, hv_b, 4096u);
            ins[6] = make_binding(6u, 0u, hv_b, 4096u);
            ins[7] = make_binding(7u, 0u, st_b, 65536u);
            outs[0] = make_binding(10u, 0u, vy_b, 4096u);
            outs[1] = make_binding(11u, 0u, st_b, 65536u);
            *out_num_in = 8u; *out_num_out = 2u; *out_ncmd = 2u;
            cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 7u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, st_b, 1);
            cmds[1].kernel_id = base_kid; cmds[1].kernel_inplace = 0xFFFFu;
            cmds[1].nargs = 10u; cmds[1].params_len = sizeof(M4GatedDeltaParams);
            cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
            cmds[1].grid[0] = packed ? 1u : 4u; cmds[1].grid[1] = 4u; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 128u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qk_b);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, qk_b);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, vy_b);
            cmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, ab_b);
            cmds[1].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, ab_b);
            cmds[1].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, hv_b);
            cmds[1].args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, hv_b);
            cmds[1].args[7] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[1].args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, st_b);
            cmds[1].args[9] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, vy_b);
            M4GatedDeltaParams p;
            memset(&p, 0, sizeof(p));
            p.b = 1u; p.t = 2u; p.hk = 2u; p.hv = 4u; p.dk = 128u; p.dv = 16u;
            p.flags = 1u | 2u | 4u | (packed ? 64u : 0u);
            p.qk_rms_eps_bits = 0x320637BDu; p.q_scale_bits = 0x3C000000u; p.k_scale_bits = 0x3DB50000u;
            memcpy(cmds[1].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_QMM_W4_GEMV_SHORTK8:
        case M4_FAM_QMM_W4_GEMV_SHORTK16: {
            uint32_t k = (bm.family == M4_FAM_QMM_W4_GEMV_SHORTK8) ? 256u : 512u;
            uint32_t n = 32u;
            uint32_t gx = (bm.family == M4_FAM_QMM_W4_GEMV_SHORTK8) ? 2u : 4u;
            ins[0] = make_binding(0u, 0u, k * eb, 8192u);
            ins[1] = make_binding(1u, 0u, n * (k / 8u) * 4u, 65536u);
            ins[2] = make_binding(2u, 0u, n * (k / 64u) * eb, 8192u);
            ins[3] = make_binding(3u, 0u, n * (k / 64u) * eb, 8192u);
            ins[4] = make_binding(4u, 0u, n * eb, 4096u);
            outs[0] = want_inpl ? ins[4] : make_binding(10u, 0u, n * eb, 4096u);
            *out_num_in = 5u; *out_num_out = 1u;
            cmds[0] = make_qmm_cmd(base_kid, want_inpl ? kid : 0xFFFFu, 1u, n, k, 64u, 1u, 1u);
            cmds[0].grid[0] = gx; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            break;
        }
        case M4_FAM_QUANT_GATHER_W4: {
            ins[0] = make_binding(0u, 0u, 12u, 4096u);
            ins[1] = make_binding(1u, 0u, 1024u, 4096u);
            ins[2] = make_binding(2u, 0u, 64u, 4096u);
            ins[3] = make_binding(3u, 0u, 64u, 4096u);
            outs[0] = make_binding(10u, 0u, 768u, 4096u);
            *out_num_in = 4u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 10u; cmds[0].params_len = sizeof(M4QuantGatherW4Params);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 3u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 32u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 12u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 768u);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 1024u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 64u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 64u);
            for (uint8_t a = 5u; a < 10u; a++) {
                cmds[0].args[a] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            }
            M4QuantGatherW4Params p;
            memset(&p, 0, sizeof(p));
            p.n_tok = 3u; p.dim = 128u; p.group_size = 64u; p.n_tables = 1u; p.flags = 2u; p.table_rows[0] = 16u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_TOP_K_NORM: {
            uint64_t in_b = 256u * eb, ov_b = 8u * 4u, oi_b = 8u * 4u;
            ins[0] = make_binding(0u, 0u, in_b, 4096u);
            outs[0] = make_binding(10u, 0u, ov_b, 4096u);
            outs[1] = make_binding(11u, 0u, oi_b, 4096u);
            *out_num_in = 1u; *out_num_out = 2u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 3u; cmds[0].params_len = sizeof(M4TopKParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 32u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, in_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, ov_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, oi_b);
            M4TopKParams p;
            memset(&p, 0, sizeof(p));
            p.rows = 1u; p.cols = 256u; p.k = 8u; p.norm_mode = 1u; p.val_dtype = 2u; p.idx_dtype = 0u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_TOP_K_RADIX_ZERO:
        case M4_FAM_TOP_K_RADIX_HIST:
        case M4_FAM_TOP_K_RADIX_COMPACT:
        case M4_FAM_TOP_K_RADIX_SORT: {
            uint32_t rows = 2u, cols = 4096u, k = 64u, splits = 8u, cand_cap = 512u;
            uint64_t in_b = (uint64_t)rows * cols * 2u;
            uint64_t hist_b = (uint64_t)rows * 2048u * 4u;
            uint64_t cnt_b = (uint64_t)rows * 4u;
            uint64_t cand_b = (uint64_t)rows * cand_cap * 4u;
            uint64_t val_b = (uint64_t)rows * k * 2u;
            uint64_t idx_b = (uint64_t)rows * k * 4u;
            M4TopKRadixParams p;
            memset(&p, 0, sizeof(p));
            p.rows = rows; p.cols = cols; p.k = k; p.splits = splits;
            p.in_dtype = 0u; p.norm_mode = 0u; p.val_dtype = 0u; p.idx_dtype = 0u;
            p.cand_cap = cand_cap;

            if (bm.family == M4_FAM_TOP_K_RADIX_ZERO) {
                outs[0] = make_binding(10u, 0u, hist_b, 32768u);
                outs[1] = make_binding(11u, 0u, cnt_b, 4096u);
                *out_num_in = 0u; *out_num_out = 2u; *out_ncmd = 1u;
                cmds[0].kernel_id = DFM_M4_K_TOP_K_RADIX_ZERO; cmds[0].kernel_inplace = 0xFFFFu;
                cmds[0].nargs = 2u; cmds[0].params_len = sizeof(p);
                cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
                cmds[0].grid[0] = rows * 8u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
                cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
                cmds[0].args[0] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, hist_b);
                cmds[0].args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, cnt_b);
                memcpy(cmds[0].params, &p, sizeof(p));
            } else if (bm.family == M4_FAM_TOP_K_RADIX_HIST) {
                ins[0] = make_binding(0u, 0u, in_b, 32768u);
                outs[0] = make_binding(10u, 0u, hist_b, 32768u);
                outs[1] = make_binding(11u, 0u, cnt_b, 4096u);
                *out_num_in = 1u; *out_num_out = 2u; *out_ncmd = 2u;
                cmds[0].kernel_id = DFM_M4_K_TOP_K_RADIX_ZERO; cmds[0].kernel_inplace = 0xFFFFu;
                cmds[0].nargs = 2u; cmds[0].params_len = sizeof(p);
                cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
                cmds[0].grid[0] = rows * 8u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
                cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
                cmds[0].args[0] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, hist_b);
                cmds[0].args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, cnt_b);
                memcpy(cmds[0].params, &p, sizeof(p));

                cmds[1].kernel_id = DFM_M4_K_TOP_K_RADIX_HIST; cmds[1].kernel_inplace = 0xFFFFu;
                cmds[1].nargs = 2u; cmds[1].params_len = sizeof(p);
                cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
                cmds[1].grid[0] = splits; cmds[1].grid[1] = rows; cmds[1].grid[2] = 1u;
                cmds[1].tg[0] = 256u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
                cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, in_b);
                cmds[1].args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, hist_b);
                memcpy(cmds[1].params, &p, sizeof(p));
            } else if (bm.family == M4_FAM_TOP_K_RADIX_COMPACT) {
                uint64_t hist_off = 0u;
                uint64_t cnt_off = (hist_b + 255u) & ~255ULL;
                uint64_t tot_scr = cnt_off + ((cnt_b + 255u) & ~255ULL);
                ins[0] = make_binding(0u, 0u, in_b, 32768u);
                outs[0] = make_binding(10u, 0u, cand_b, 16384u);
                outs[1] = make_binding(11u, 0u, cand_b, 16384u);
                *scr = make_binding(20u, 0u, tot_scr, tot_scr + 4096u);
                *out_scr_ptr = scr;
                *out_scr_bytes = tot_scr;
                *out_num_in = 1u; *out_num_out = 2u; *out_ncmd = 2u;

                cmds[0].kernel_id = DFM_M4_K_TOP_K_RADIX_ZERO; cmds[0].kernel_inplace = 0xFFFFu;
                cmds[0].nargs = 2u; cmds[0].params_len = sizeof(p);
                cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
                cmds[0].grid[0] = rows * 8u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
                cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
                cmds[0].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, hist_off, hist_b);
                cmds[0].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, cnt_off, cnt_b);
                memcpy(cmds[0].params, &p, sizeof(p));

                cmds[1].kernel_id = DFM_M4_K_TOP_K_RADIX_COMPACT; cmds[1].kernel_inplace = 0xFFFFu;
                cmds[1].nargs = 5u; cmds[1].params_len = sizeof(p);
                cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
                cmds[1].grid[0] = splits; cmds[1].grid[1] = rows; cmds[1].grid[2] = 1u;
                cmds[1].tg[0] = 256u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
                cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, in_b);
                cmds[1].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, hist_off, hist_b);
                cmds[1].args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, cand_b);
                cmds[1].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, cand_b);
                cmds[1].args[4] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, cnt_off, cnt_b);
                memcpy(cmds[1].params, &p, sizeof(p));
            } else {
                ins[0] = make_binding(0u, 0u, cand_b, 16384u);
                ins[1] = make_binding(1u, 0u, cand_b, 16384u);
                ins[2] = make_binding(2u, 0u, cnt_b, 4096u);
                outs[0] = make_binding(10u, 0u, val_b, 4096u);
                outs[1] = make_binding(11u, 0u, idx_b, 4096u);
                *out_num_in = 3u; *out_num_out = 2u; *out_ncmd = 1u;
                cmds[0].kernel_id = DFM_M4_K_TOP_K_RADIX_SORT; cmds[0].kernel_inplace = 0xFFFFu;
                cmds[0].nargs = 5u; cmds[0].params_len = sizeof(p);
                cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
                cmds[0].grid[0] = rows; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
                cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
                cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, cand_b);
                cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, cand_b);
                cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, cnt_b);
                cmds[0].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, val_b);
                cmds[0].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, idx_b);
                memcpy(cmds[0].params, &p, sizeof(p));
            }
            break;
        }
        case M4_FAM_BF16_GEMV_F32:
        case M4_FAM_BF16_GEMM_F32: {
            int is_gemm = (bm.family == M4_FAM_BF16_GEMM_F32);
            uint32_t m_rows = is_gemm ? 32u : 1u, n_cols = is_gemm ? 32u : 16u, k_dim = 64u;
            uint64_t x_b = (uint64_t)m_rows * k_dim * 4u;
            uint64_t w_b = (uint64_t)n_cols * k_dim * 2u;
            uint64_t o_b = (uint64_t)m_rows * n_cols * 4u;
            ins[0] = make_binding(0u, 0u, x_b, 16384u);
            ins[1] = make_binding(1u, 0u, w_b, 16384u);
            outs[0] = make_binding(10u, 0u, o_b, 16384u);
            *out_num_in = 2u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 4u; cmds[0].params_len = sizeof(M4GemmMixedParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = is_gemm ? 1u : 8u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = is_gemm ? 128u : 64u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, o_b);
            M4GemmMixedParams p;
            memset(&p, 0, sizeof(p));
            p.M = m_rows; p.N = n_cols; p.K = k_dim; p.flags = 1u | 2u; p.batch_count = 1u;
            p.a_batch_stride = m_rows * k_dim; p.b_batch_stride = n_cols * k_dim; p.out_batch_stride = m_rows * n_cols;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_WEIGHTED_COMBINE: {
            uint64_t x_b = 2u * 8u * 64u * eb, w_b = 2u * 8u * 4u, r_b = 2u * 64u * eb;
            ins[0] = make_binding(0u, 0u, x_b, 8192u);
            ins[1] = make_binding(1u, 0u, w_b, 4096u);
            ins[2] = make_binding(2u, 0u, r_b, 4096u);
            outs[0] = want_inpl ? ins[2] : make_binding(10u, 0u, r_b, 4096u);
            *out_num_in = 3u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 5u; cmds[0].params_len = sizeof(M4WeightedCombineParams);
            cmds[0].alias_a = want_inpl ? 2u : 0xFFu; cmds[0].alias_b = want_inpl ? 3u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 2u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, r_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_OUT, want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE, 0u, 0u, r_b);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            M4WeightedCombineParams p;
            memset(&p, 0, sizeof(p));
            p.m_outer = 2u; p.k = 8u; p.d = 64u;
            p.x_dtype = bm.aux0; p.w_dtype = 2u; p.res_dtype = bm.aux0; p.epilogue = 1u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GATHER_QMM_DEC: {
            uint32_t bits = bm.aux1;
            uint32_t gs = (bits == 4u) ? 64u : 64u;
            uint64_t w_b = (uint64_t)4u * 16u * ((64u * bits) / 32u) * 4u;
            ins[0] = make_binding(0u, 0u, 128u, 4096u);
            ins[1] = make_binding(1u, 0u, w_b, 8192u);
            ins[2] = make_binding(2u, 0u, 128u, 4096u);
            ins[3] = make_binding(3u, 0u, 128u, 4096u);
            ins[4] = make_binding(4u, 0u, 8u, 4096u);
            outs[0] = make_binding(10u, 0u, 64u, 4096u);
            *out_num_in = 5u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 7u; cmds[0].params_len = sizeof(M4GatherQmmDecParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 2u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 128u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 128u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 128u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 8u);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 64u);
            M4GatherQmmDecParams p;
            memset(&p, 0, sizeof(p));
            p.pairs = 2u; p.E = 4u; p.N = 16u; p.K = 64u; p.m_lhs = 1u; p.t_dim = 2u;
            p.has_bias = 1u; p.rhs_idx_is_s32 = 1u; p.lanes_per_row = 8u;
            p.pad0 = (bits == 4u) ? 0u : gs;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GATHER_QMM_GLU: {
            uint32_t bits = bm.aux1;
            uint64_t w_b = (uint64_t)4u * 8u * ((64u * bits) / 32u) * 4u;
            ins[0] = make_binding(0u, 0u, 256u, 4096u);
            ins[1] = make_binding(1u, 0u, w_b, 8192u);
            ins[2] = make_binding(2u, 0u, 64u, 4096u);
            ins[3] = make_binding(3u, 0u, 64u, 4096u);
            ins[4] = make_binding(4u, 0u, w_b, 8192u);
            ins[5] = make_binding(5u, 0u, 64u, 4096u);
            ins[6] = make_binding(6u, 0u, 64u, 4096u);
            ins[7] = make_binding(7u, 0u, 16u, 4096u);
            outs[0] = make_binding(10u, 0u, 64u, 4096u);
            *out_num_in = 8u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 9u; cmds[0].params_len = sizeof(M4GatherQmmGluParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 4u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 256u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 64u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 64u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, w_b);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, 64u);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, 64u);
            cmds[0].args[7] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 7u, 0u, 16u);
            cmds[0].args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 64u);
            M4GatherQmmGluParams p;
            memset(&p, 0, sizeof(p));
            p.M = 2u; p.K_top = 2u; p.E = 4u; p.N = 8u; p.K = 64u; p.w_rows = 8u;
            p.has_bias = 1u; p.is_paired = 1u; p.idx_is_s32 = 1u; p.lanes_per_row = 16u;
            p.pad0 = (bits == 4u) ? 0u : 64u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GATHER_QMM_COMBINE: {
            uint32_t bits = bm.aux1;
            uint64_t w_b = (uint64_t)4u * 16u * ((64u * bits) / 32u) * 4u;
            ins[0] = make_binding(0u, 0u, 512u, 4096u);
            ins[1] = make_binding(1u, 0u, w_b, 8192u);
            ins[2] = make_binding(2u, 0u, 128u, 4096u);
            ins[3] = make_binding(3u, 0u, 128u, 4096u);
            ins[4] = make_binding(4u, 0u, 16u, 4096u);
            ins[5] = make_binding(5u, 0u, 16u, 4096u);
            ins[6] = make_binding(6u, 0u, 64u, 4096u);
            outs[0] = want_inpl ? ins[6] : make_binding(10u, 0u, 64u, 4096u);
            *out_num_in = 7u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 9u; cmds[0].params_len = sizeof(M4GatherQmmCombineParams);
            cmds[0].alias_a = want_inpl ? 6u : 0xFFu; cmds[0].alias_b = want_inpl ? 7u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            cmds[0].grid[0] = 2u; cmds[0].grid[1] = 2u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 512u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 128u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 128u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 16u);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, 16u);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, 64u);
            cmds[0].args[7] = make_arg(DFM_M4_SPACE_OUT, want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE, 0u, 0u, 64u);
            cmds[0].args[8] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            M4GatherQmmCombineParams p;
            memset(&p, 0, sizeof(p));
            p.M = 2u; p.K_top = 2u; p.E = 4u; p.N = 16u; p.K = 64u;
            p.has_bias = (bits == 4u) ? 1u : (1u | (1u << 1));
            p.idx_is_s32 = 1u; p.w_dtype = 2u; p.res_dtype = bm.aux0;
            p.epilogue = 1u; p.lanes_per_row = 16u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GATHER_QMM_COMBINE_SHARED: {
            uint32_t bits = bm.aux1;
            uint64_t dw_b = (uint64_t)4u * 16u * ((64u * bits) / 32u) * 4u;
            uint64_t shw_b = (uint64_t)16u * ((64u * 4u) / 32u) * 4u;
            ins[0] = make_binding(0u, 0u, 512u, 4096u);
            ins[1] = make_binding(1u, 0u, dw_b, 8192u);
            ins[2] = make_binding(2u, 0u, 128u, 4096u);
            ins[3] = make_binding(3u, 0u, 128u, 4096u);
            ins[4] = make_binding(4u, 0u, 16u, 4096u);
            ins[5] = make_binding(5u, 0u, 16u, 4096u);
            ins[6] = make_binding(6u, 0u, 256u, 4096u);
            ins[7] = make_binding(7u, 0u, shw_b, 4096u);
            ins[8] = make_binding(8u, 0u, 32u, 4096u);
            ins[9] = make_binding(9u, 0u, 32u, 4096u);
            ins[10] = make_binding(10u, 0u, 4u, 4096u);
            ins[11] = make_binding(11u, 0u, 256u, 4096u);
            ins[12] = make_binding(12u, 0u, 32u, 4096u);
            outs[0] = want_inpl ? ins[11] : make_binding(20u, 0u, 64u, 4096u);
            *out_num_in = 13u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 14u; cmds[0].params_len = sizeof(M4GatherQmmCombineSharedParams);
            cmds[0].alias_a = want_inpl ? 11u : 0xFFu; cmds[0].alias_b = want_inpl ? 13u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            cmds[0].grid[0] = 2u; cmds[0].grid[1] = 2u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 512u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, dw_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 128u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 128u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 16u);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, 16u);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, 256u);
            cmds[0].args[7] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 7u, 0u, shw_b);
            cmds[0].args[8] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 8u, 0u, 32u);
            cmds[0].args[9] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 9u, 0u, 32u);
            cmds[0].args[10] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 10u, 0u, 4u);
            cmds[0].args[11] = want_inpl
                ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 11u, 0u, 256u)
                : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[12] = want_inpl
                ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 12u, 0u, 32u)
                : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[13] = make_arg(DFM_M4_SPACE_OUT, want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE, 0u, 0u, want_inpl ? 256u : 64u);
            M4GatherQmmCombineSharedParams p;
            memset(&p, 0, sizeof(p));
            p.M = 2u; p.K_top = 2u; p.E = 4u; p.N = 16u; p.K = 64u; p.K_sh = 64u;
            uint32_t extra_fl = (bits == 4u) ? 0u : ((1u << 5) | (1u << 7) | (1u << 9));
            p.flags = 1u | 2u | 4u | (want_inpl ? 8u : 0u) | extra_fl;
            p.w_dtype = 2u; p.lanes_per_row = 16u;
            p.res_gate_flags = 2u | (1u << 2) | (bm.aux0 << 3) | (1u << 5);
            if (want_inpl) {
                p.hc_G = 4u; p.hc_s_stride = 8u; p.hc_s_off = 4u; p.hc_act_mode = 0u;
            }
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_MOE_ROUTE_PLAN:
        case M4_FAM_GATHER_QMM_EXPERT: {
            uint32_t pairs = 128u, E = 8u, N = 96u, K = 64u, bm_t = 32u;
            uint32_t max_tiles = (pairs / bm_t) + E + 1u;
            uint64_t sp_b = (uint64_t)pairs * 4u, td_b = (uint64_t)max_tiles * 16u;
            uint16_t exp_kid = (bm.family == M4_FAM_MOE_ROUTE_PLAN) ? DFM_M4_K_GATHER_QMM_W4G64_EXPERT_BF16 : base_kid;
            uint32_t bits = (bm.family == M4_FAM_MOE_ROUTE_PLAN) ? 4u : bm.aux1;
            uint64_t w_b = (uint64_t)E * N * ((K * bits) / 32u) * 4u;
            ins[0] = make_binding(0u, 0u, 16u * K * 2u, 4096u);
            ins[1] = make_binding(1u, 0u, w_b, 65536u);
            ins[2] = make_binding(2u, 0u, E * N * (K / 64u) * 2u, 4096u);
            ins[3] = make_binding(3u, 0u, E * N * (K / 64u) * 2u, 4096u);
            ins[4] = make_binding(4u, 0u, pairs * 4u, 4096u);
            outs[0] = make_binding(10u, 0u, pairs * N * 2u, 65536u);
            *scr = make_binding(30u, 0u, 1024u, 4096u);
            *out_scr_ptr = scr; *out_scr_bytes = 1024u;
            *out_num_in = 5u; *out_num_out = 1u; *out_ncmd = 2u;

            cmds[0].kernel_id = DFM_M4_K_MOE_ROUTE_PLAN; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 4u; cmds[0].params_len = sizeof(M4MoeRoutePlanParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, pairs * 4u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, sp_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 512u, td_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 768u, 4u);
            M4MoeRoutePlanParams rp;
            memset(&rp, 0, sizeof(rp));
            rp.pairs = pairs; rp.E = E; rp.bm = bm_t; rp.max_tiles = max_tiles; rp.idx_is_s32 = 1u;
            memcpy(cmds[0].params, &rp, sizeof(rp));

            cmds[1].kernel_id = exp_kid; cmds[1].kernel_inplace = 0xFFFFu;
            cmds[1].nargs = 9u; cmds[1].params_len = sizeof(M4GatherQmmExpertParams);
            cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
            cmds[1].grid[0] = max_tiles; cmds[1].grid[1] = 2u; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 128u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 16u * K * 2u);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, E * N * (K / 64u) * 2u);
            cmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, E * N * (K / 64u) * 2u);
            cmds[1].args[4] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, sp_b);
            cmds[1].args[5] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 512u, td_b);
            cmds[1].args[6] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 768u, 4u);
            cmds[1].args[7] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[1].args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, pairs * N * 2u);
            M4GatherQmmExpertParams ep;
            memset(&ep, 0, sizeof(ep));
            ep.pairs = pairs; ep.E = E; ep.N = N; ep.K = K; ep.m_lhs = 16u; ep.t_dim = 8u;
            ep.bm = bm_t; ep.max_tiles = max_tiles; ep.has_bias = 1u;
            ep.pad0 = (bits == 4u) ? 0u : 64u;
            memcpy(cmds[1].params, &ep, sizeof(ep));
            break;
        }
        case M4_FAM_GATHER_QMM_EXPERT_GLU: {
            uint32_t M = 16u, K_top = 8u, pairs = M * K_top, E = 8u, N = 64u, K = 64u, bm_t = 32u;
            uint32_t max_tiles = (pairs / bm_t) + E + 1u;
            uint64_t sp_b = (uint64_t)pairs * 4u, td_b = (uint64_t)max_tiles * 16u;
            uint64_t w_b = (uint64_t)E * N * (K / 8u) * 4u, s_b = (uint64_t)E * N * (K / 64u) * 2u;
            ins[0] = make_binding(0u, 0u, M * K * 2u, 4096u);
            ins[1] = make_binding(1u, 0u, w_b, 65536u);
            ins[2] = make_binding(2u, 0u, s_b, 4096u);
            ins[3] = make_binding(3u, 0u, s_b, 4096u);
            ins[4] = make_binding(4u, 0u, w_b, 65536u);
            ins[5] = make_binding(5u, 0u, s_b, 4096u);
            ins[6] = make_binding(6u, 0u, s_b, 4096u);
            ins[7] = make_binding(7u, 0u, pairs * 4u, 4096u);
            outs[0] = make_binding(10u, 0u, pairs * N * 2u, 65536u);
            *scr = make_binding(30u, 0u, 1024u, 4096u);
            *out_scr_ptr = scr; *out_scr_bytes = 1024u;
            *out_num_in = 8u; *out_num_out = 1u; *out_ncmd = 2u;

            cmds[0].kernel_id = DFM_M4_K_MOE_ROUTE_PLAN; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 4u; cmds[0].params_len = sizeof(M4MoeRoutePlanParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 7u, 0u, pairs * 4u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, sp_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 512u, td_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 768u, 4u);
            M4MoeRoutePlanParams rp;
            memset(&rp, 0, sizeof(rp));
            rp.pairs = pairs; rp.E = E; rp.bm = bm_t; rp.max_tiles = max_tiles; rp.idx_is_s32 = 1u;
            memcpy(cmds[0].params, &rp, sizeof(rp));

            cmds[1].kernel_id = base_kid; cmds[1].kernel_inplace = 0xFFFFu;
            cmds[1].nargs = 11u; cmds[1].params_len = sizeof(M4GatherQmmExpertGluParams);
            cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
            cmds[1].grid[0] = max_tiles; cmds[1].grid[1] = 2u; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 128u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, M * K * 2u);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, s_b);
            cmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, s_b);
            cmds[1].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, w_b);
            cmds[1].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, s_b);
            cmds[1].args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, s_b);
            cmds[1].args[7] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, sp_b);
            cmds[1].args[8] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 512u, td_b);
            cmds[1].args[9] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 768u, 4u);
            cmds[1].args[10] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, pairs * N * 2u);
            M4GatherQmmExpertGluParams gp;
            memset(&gp, 0, sizeof(gp));
            gp.M = M; gp.K_top = K_top; gp.E = E; gp.N = N; gp.K = K; gp.w_rows = N;
            gp.has_bias = 1u; gp.is_paired = 1u; gp.flags = 2u; gp.bm = bm_t; gp.max_tiles = max_tiles;
            memcpy(cmds[1].params, &gp, sizeof(gp));
            break;
        }
        case M4_FAM_QKV_POST_EX: {
            uint64_t q_b = 2u * 4u * 64u * eb, kv_in_b = 2u * 2u * 64u * eb, kv_c = 2u * 16u * 64u * eb;
            ins[0] = make_binding(0u, 0u, q_b, 8192u);
            ins[1] = make_binding(1u, 0u, kv_in_b, 8192u);
            ins[2] = make_binding(2u, 0u, kv_in_b, 8192u);
            ins[3] = make_binding(3u, 0u, kv_c, 16384u);
            ins[4] = make_binding(4u, 0u, kv_c, 16384u);
            outs[0] = make_binding(10u, 0u, q_b, 8192u);
            outs[1] = make_binding(11u, 0u, kv_c, 16384u);
            outs[2] = make_binding(12u, 0u, kv_c, 16384u);
            *out_num_in = 5u; *out_num_out = 3u; *out_ncmd = 3u;
            cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 3u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, kv_c, 1);
            cmds[1] = make_copy_cmd(DFM_M4_SPACE_IN, 4u, 0u, DFM_M4_SPACE_OUT, 2u, 0u, kv_c, 1);
            cmds[2].kernel_id = base_kid; cmds[2].kernel_inplace = 0xFFFFu;
            cmds[2].nargs = 10u; cmds[2].params_len = sizeof(M4QkvPostExParams);
            cmds[2].alias_a = 0xFFu; cmds[2].alias_b = 0xFFu;
            cmds[2].grid[0] = 4u; cmds[2].grid[1] = 1u; cmds[2].grid[2] = 1u;
            cmds[2].tg[0] = 128u; cmds[2].tg[1] = 1u; cmds[2].tg[2] = 1u;
            cmds[2].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, q_b);
            cmds[2].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, kv_in_b);
            cmds[2].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, kv_in_b);
            cmds[2].args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[2].args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[2].args[5] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[2].args[6] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, q_b);
            cmds[2].args[7] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[2].args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, kv_c);
            cmds[2].args[9] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 2u, 0u, kv_c);
            M4QkvPostExParams p;
            memset(&p, 0, sizeof(p));
            p.B = 1u; p.T = 2u; p.H_q = 4u; p.H_kv = 2u; p.D = 64u; p.rotary_dim = 32u; p.capacity = 16u;
            p.q_head_stride = 64u; p.log2_theta_bits = 0x41B9D3A6u; p.rope_scale_bits = 0x3F800000u;
            memcpy(cmds[2].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_FLASH_DECODE_GQA:
        case M4_FAM_FLASH_DECODE_GQA_COMBINE: {
            uint16_t dec_kid = (bm.family == M4_FAM_FLASH_DECODE_GQA)
                ? base_kid
                : (uint16_t)(DFM_M4_K_FLASH_DECODE_GQA_BF16 + (base_kid - DFM_M4_K_FLASH_DECODE_GQA_COMBINE_BF16));
            uint16_t comb_kid = (uint16_t)(DFM_M4_K_FLASH_DECODE_GQA_COMBINE_BF16 + (dec_kid - DFM_M4_K_FLASH_DECODE_GQA_BF16));
            uint32_t Hq = 4u, Hkv = 2u, D = 64u, C = 32u, splits = 2u;
            uint64_t q_b = (uint64_t)Hq * D * eb, kv_b = (uint64_t)Hkv * C * D * eb;
            uint64_t po_b = (uint64_t)Hq * splits * D * 4u, pml_b = (uint64_t)Hq * splits * 8u;
            uint64_t po_s = (po_b + 255u) & ~255ULL, sc_b = po_s + ((pml_b + 255u) & ~255ULL);
            ins[0] = make_binding(0u, 0u, q_b, 8192u);
            ins[1] = make_binding(1u, 0u, kv_b, 32768u);
            ins[2] = make_binding(2u, 0u, kv_b, 32768u);
            outs[0] = make_binding(10u, 0u, q_b, 8192u);
            *scr = make_binding(30u, 0u, sc_b, 16384u);
            *out_scr_ptr = scr; *out_scr_bytes = sc_b;
            *out_num_in = 3u; *out_num_out = 1u; *out_ncmd = 2u;

            cmds[0].kernel_id = dec_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 9u; cmds[0].params_len = sizeof(M4FlashDecodeGqaParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = Hkv; cmds[0].grid[1] = splits; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, q_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, kv_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, kv_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, po_b);
            cmds[0].args[7] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, po_s, pml_b);
            cmds[0].args[8] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);

            cmds[1].kernel_id = comb_kid; cmds[1].kernel_inplace = 0xFFFFu;
            cmds[1].nargs = 4u; cmds[1].params_len = sizeof(M4FlashDecodeGqaParams);
            cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
            cmds[1].grid[0] = Hq; cmds[1].grid[1] = 1u; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 128u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, po_b);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, po_s, pml_b);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[1].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, q_b);

            M4FlashDecodeGqaParams p;
            memset(&p, 0, sizeof(p));
            p.B = 1u; p.H_q = Hq; p.H_kv = Hkv; p.S_q = 1u; p.capacity = C; p.D = D;
            p.num_splits = splits; p.scale_bits = 0x3E000000u; p.flags = (1u << 2) | (1u << 10);
            memcpy(cmds[0].params, &p, sizeof(p));
            memcpy(cmds[1].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_FLASH_PREFILL_D256: {
            uint64_t q_b = 4u * 16u * 256u * 2u, kv_b = 2u * 32u * 256u * 2u;
            ins[0] = make_binding(0u, 0u, q_b, 65536u);
            ins[1] = make_binding(1u, 0u, kv_b, 65536u);
            ins[2] = make_binding(2u, 0u, kv_b, 65536u);
            outs[0] = make_binding(10u, 0u, q_b, 65536u);
            *out_num_in = 3u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 7u; cmds[0].params_len = sizeof(M4FlashPrefillD256Params);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 4u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, q_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, kv_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, kv_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, q_b);
            M4FlashPrefillD256Params p;
            memset(&p, 0, sizeof(p));
            p.B = 1u; p.H_q = 4u; p.H_kv = 2u; p.S_q = 16u; p.capacity = 32u;
            p.scale_bits = 0x3D800000u; p.flags = (1u << 2) | (1u << 10);
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_KEY_COMPRESS_APPEND: {
            uint64_t raw_b = 4u * 64u * eb, cache_b = 32u * 64u * eb;
            ins[0] = make_binding(0u, 0u, raw_b, 4096u);
            ins[1] = make_binding(1u, 0u, cache_b, 16384u);
            ins[2] = make_binding(2u, 0u, cache_b, 16384u);
            outs[0] = make_binding(10u, 0u, cache_b, 16384u);
            outs[1] = make_binding(11u, 0u, cache_b, 16384u);
            *out_num_in = 3u; *out_num_out = 2u; *out_ncmd = 3u;
            cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 1u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, cache_b, 1);
            cmds[1] = make_copy_cmd(DFM_M4_SPACE_IN, 2u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, cache_b, 1);
            cmds[2].kernel_id = base_kid; cmds[2].kernel_inplace = 0xFFFFu;
            cmds[2].nargs = 5u; cmds[2].params_len = sizeof(M4KeyCompressAppendParams);
            cmds[2].alias_a = 0xFFu; cmds[2].alias_b = 0xFFu;
            cmds[2].grid[0] = 4u; cmds[2].grid[1] = 1u; cmds[2].grid[2] = 1u;
            cmds[2].tg[0] = 32u; cmds[2].tg[1] = 1u; cmds[2].tg[2] = 1u;
            cmds[2].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, raw_b);
            cmds[2].args[1] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[2].args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[2].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, cache_b);
            cmds[2].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, cache_b);
            M4KeyCompressAppendParams p;
            memset(&p, 0, sizeof(p));
            p.B = 1u; p.T = 4u; p.D = 64u; p.compress_ratio = 4u; p.capacity = 32u;
            memcpy(cmds[2].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_BLOCK_SCORE_RELU:
        case M4_FAM_TOPK_SELECT_LARGE_F32: {
            uint16_t sc_kid = (bm.family == M4_FAM_BLOCK_SCORE_RELU) ? base_kid : DFM_M4_K_BLOCK_SCORE_RELU_BF16;
            uint64_t sc_eb = (uint64_t)dfm_m4_kernel_meta(sc_kid).elem_bytes;
            uint64_t q_b = 2u * 4u * 64u * sc_eb, bc_b = 32u * 64u * sc_eb;
            uint64_t sc_b = 2u * 8u * 4u, sel_b = 2u * 12u * 4u;
            ins[0] = make_binding(0u, 0u, q_b, 8192u);
            ins[1] = make_binding(1u, 0u, bc_b, 16384u);
            outs[0] = make_binding(10u, 0u, sel_b, 4096u);
            *scr = make_binding(30u, 0u, sc_b, 4096u);
            *out_scr_ptr = scr; *out_scr_bytes = sc_b;
            *out_num_in = 2u; *out_num_out = 1u; *out_ncmd = 2u;

            cmds[0].kernel_id = sc_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 5u; cmds[0].params_len = sizeof(M4BlockScoreReluParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 2u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, q_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, bc_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, sc_b);
            M4BlockScoreReluParams bp;
            memset(&bp, 0, sizeof(bp));
            bp.B = 1u; bp.T = 2u; bp.H_idx = 4u; bp.D_idx = 64u; bp.compress_ratio = 4u;
            bp.block_topk = 2u; bp.budget = 8u; bp.capacity = 32u; bp.max_blocks = 8u;
            memcpy(cmds[0].params, &bp, sizeof(bp));

            cmds[1].kernel_id = DFM_M4_K_TOPK_SELECT_LARGE_F32; cmds[1].kernel_inplace = 0xFFFFu;
            cmds[1].nargs = 3u; cmds[1].params_len = sizeof(M4TopkSelectLargeParams);
            cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
            cmds[1].grid[0] = 2u; cmds[1].grid[1] = 1u; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 256u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, sc_b);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, sel_b);
            M4TopkSelectLargeParams tp;
            memset(&tp, 0, sizeof(tp));
            tp.B = 1u; tp.T = 2u; tp.compress_ratio = 4u; tp.block_topk = 2u;
            tp.budget = 8u; tp.capacity = 32u; tp.max_blocks = 8u;
            memcpy(cmds[1].params, &tp, sizeof(tp));
            break;
        }
        case M4_FAM_QMM_W4_GEMV_SHORTK8_GMIX: {
            uint32_t g_n = 64u, g_k = 128u, g_g = 4u, g_rows = g_g * g_n;
            ins[0] = make_binding(0u, 0u, (4u + g_k) * 2u, 4096u);
            ins[1] = make_binding(1u, 0u, g_rows * (g_k / 8u) * 4u, 65536u);
            ins[2] = make_binding(2u, 0u, g_rows * (g_k / 64u) * 2u, 4096u);
            ins[3] = make_binding(3u, 0u, g_rows * (g_k / 64u) * 2u, 4096u);
            ins[4] = make_binding(4u, 0u, g_rows * 2u, 4096u);
            outs[0] = make_binding(10u, 0u, g_n * 2u, 4096u);
            *out_num_in = 5u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 6u; cmds[0].params_len = sizeof(M4QmmShortkGmixParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = g_n / 4u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, (4u + g_k) * 2u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, g_rows * (g_k / 8u) * 4u);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, g_rows * (g_k / 64u) * 2u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, g_rows * (g_k / 64u) * 2u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, g_rows * 2u);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, g_n * 2u);
            M4QmmShortkGmixParams p;
            memset(&p, 0, sizeof(p));
            p.N_out = g_n; p.K = g_k; p.G = g_g; p.x_off = 4u; p.has_bias = 1u; p.flags = 7u;
            p.pro_div_bits = 0x40800000u; p.out_div_bits = 0x40800000u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_QMM_NAX_GMIX: {
            uint32_t g_m = 32u, g_d = 64u, g_k = 128u, g_g = 4u, g_rows = g_g * g_d;
            uint32_t k_words = (g_k * (uint32_t)m.aux0) / 32u;
            ins[0] = make_binding(0u, 0u, (uint64_t)g_m * g_k * 2u, 65536u);
            ins[1] = make_binding(1u, 0u, (uint64_t)g_rows * k_words * 4u, 262144u);
            ins[2] = make_binding(2u, 0u, (uint64_t)g_rows * (g_k / 64u) * 2u, 8192u);
            ins[3] = make_binding(3u, 0u, (uint64_t)g_rows * (g_k / 64u) * 2u, 8192u);
            ins[4] = make_binding(4u, 0u, (uint64_t)g_m * g_rows * 2u, 65536u);
            outs[0] = make_binding(10u, 0u, (uint64_t)g_m * g_d * 2u, 16384u);
            *out_num_in = 5u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 6u; cmds[0].params_len = sizeof(M4QmmNaxGmixParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(g_d, 64u);
            cmds[0].grid[1] = (uint32_t)dfm_m4_ceil_div_u64(g_m, 32u);
            cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, (uint64_t)g_m * g_k * 2u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, (uint64_t)g_rows * k_words * 4u);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, (uint64_t)g_rows * (g_k / 64u) * 2u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, (uint64_t)g_rows * (g_k / 64u) * 2u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, (uint64_t)g_m * g_rows * 2u);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, (uint64_t)g_m * g_d * 2u);
            M4QmmNaxGmixParams p;
            memset(&p, 0, sizeof(p));
            p.M = g_m; p.D = g_d; p.K = g_k; p.G = g_g;
            p.has_bias = 1u; p.flags = 3u; p.out_div_bits = 0x40800000u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GATED_GROUP_MEAN: {
            uint64_t in_b = 2u * 4u * 64u * eb, o_b = 2u * 64u * eb;
            ins[0] = make_binding(0u, 0u, in_b, 4096u);
            ins[1] = make_binding(1u, 0u, in_b, 4096u);
            outs[0] = make_binding(10u, 0u, o_b, 4096u);
            *out_num_in = 2u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 3u; cmds[0].params_len = sizeof(M4GatedGroupMeanParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 2u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, in_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, in_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, o_b);
            M4GatedGroupMeanParams p;
            memset(&p, 0, sizeof(p));
            p.M = 2u; p.G = 4u; p.D = 64u; p.flags = 3u; p.out_div_bits = 0x40800000u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_BCAST_GATED_ADD: {
            uint64_t bg_b = 2u * 4u * 64u * eb, src_b = 2u * 64u * eb, sc_b = 2u * 12u * eb;
            ins[0] = make_binding(0u, 0u, bg_b, 4096u);
            ins[1] = make_binding(1u, 0u, src_b, 4096u);
            ins[2] = make_binding(2u, 0u, sc_b, 4096u);
            outs[0] = want_inpl ? ins[0] : make_binding(10u, 0u, bg_b, 4096u);
            *out_num_in = 3u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 4u; cmds[0].params_len = sizeof(M4BcastGatedAddParams);
            cmds[0].alias_a = want_inpl ? 0u : 0xFFu; cmds[0].alias_b = want_inpl ? 3u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 2u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, bg_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, src_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, sc_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_OUT, want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE, 0u, 0u, bg_b);
            M4BcastGatedAddParams p;
            memset(&p, 0, sizeof(p));
            p.M = 2u; p.G = 4u; p.D = 64u; p.s_stride = 12u; p.s_off = 8u;
            p.act_mode = 1u; p.scale_div_bits = 0x40800000u; p.scale_mul_bits = 0x40000000u; p.flags = 1u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_QMM_W4_STAGED64_PART:
        case M4_FAM_SPLITK_REDUCE: {
            int is_f32 = (base_kid == DFM_M4_K_SPLITK_REDUCE_F32);
            int is_f16 = (base_kid == DFM_M4_K_QMM_W4_NAX_STAGED64_PART_F16 ||
                          base_kid == DFM_M4_K_SPLITK_REDUCE_F16);
            uint16_t part_kid = is_f16 ? DFM_M4_K_QMM_W4_NAX_STAGED64_PART_F16 : DFM_M4_K_QMM_W4_NAX_STAGED64_PART_BF16;
            uint16_t red_kid = is_f32 ? DFM_M4_K_SPLITK_REDUCE_F32 : (is_f16 ? DFM_M4_K_SPLITK_REDUCE_F16 : DFM_M4_K_SPLITK_REDUCE_BF16);
            uint16_t red_inpl = is_f32 ? DFM_M4_K_SPLITK_REDUCE_F32_INPLACE : (is_f16 ? DFM_M4_K_SPLITK_REDUCE_F16_INPLACE : DFM_M4_K_SPLITK_REDUCE_BF16_INPLACE);
            uint32_t sk_m = 64u, sk_n = 64u, sk_k = 128u, sk = 2u;
            uint64_t out_eb = is_f32 ? 4u : 2u;
            uint64_t part_b = (uint64_t)sk * sk_m * sk_n * 4u, out_b = (uint64_t)sk_m * sk_n * out_eb;
            ins[0] = make_binding(0u, 0u, (uint64_t)sk_m * sk_k * 2u, 32768u);
            ins[1] = make_binding(1u, 0u, (uint64_t)sk_n * (sk_k / 8u) * 4u, 32768u);
            ins[2] = make_binding(2u, 0u, (uint64_t)sk_n * (sk_k / 64u) * 2u, 4096u);
            ins[3] = make_binding(3u, 0u, (uint64_t)sk_n * (sk_k / 64u) * 2u, 4096u);
            ins[4] = make_binding(4u, 0u, out_b, 32768u);
            outs[0] = want_inpl ? ins[4] : make_binding(10u, 0u, out_b, 32768u);
            *scr = make_binding(30u, 0u, part_b, 65536u);
            *out_scr_ptr = scr; *out_scr_bytes = part_b;
            *out_num_in = 5u; *out_num_out = 1u; *out_ncmd = 2u;

            cmds[0].kernel_id = part_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 5u; cmds[0].params_len = sizeof(M4QmmParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = sk;
            cmds[0].tg[0] = 32u; cmds[0].tg[1] = 4u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, (uint64_t)sk_m * sk_k * 2u);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, (uint64_t)sk_n * (sk_k / 8u) * 4u);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, (uint64_t)sk_n * (sk_k / 64u) * 2u);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, (uint64_t)sk_n * (sk_k / 64u) * 2u);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, part_b);
            M4QmmParams qp;
            memset(&qp, 0, sizeof(qp));
            qp.M = sk_m; qp.N = sk_n; qp.K = sk_k; qp.group_size = 64u; qp.has_bias = 1u; qp.pad0 = sk;
            memcpy(cmds[0].params, &qp, sizeof(qp));

            cmds[1].kernel_id = red_kid;
            cmds[1].kernel_inplace = want_inpl ? red_inpl : 0xFFFFu;
            cmds[1].nargs = 3u; cmds[1].params_len = sizeof(M4SplitkReduceParams);
            cmds[1].alias_a = want_inpl ? 1u : 0xFFu; cmds[1].alias_b = want_inpl ? 2u : 0xFFu;
            cmds[1].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            cmds[1].grid[0] = 4u; cmds[1].grid[1] = 1u; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 256u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, part_b);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, out_b);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_OUT, want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE, 0u, 0u, out_b);
            M4SplitkReduceParams sp;
            memset(&sp, 0, sizeof(sp));
            sp.total_elems = sk_m * sk_n; sp.split_k = sk; sp.epilogue = 1u;
            memcpy(cmds[1].params, &sp, sizeof(sp));
            break;
        }
        case M4_FAM_GEMM_SPLITK_PART: {
            uint32_t sk_m = 64u, sk_n = 68u, sk_k = 128u, sk = 2u;
            uint64_t a_b = (uint64_t)sk_m * sk_k * eb;
            uint64_t b_b = (uint64_t)sk_k * sk_n * 2u;
            uint64_t part_b = (uint64_t)sk * sk_m * sk_n * 4u;
            ins[0] = make_binding(0u, 0u, a_b, 65536u);
            ins[1] = make_binding(1u, 0u, b_b, 65536u);
            outs[0] = make_binding(10u, 0u, part_b, 65536u);
            *out_num_in = 2u; *out_num_out = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 3u; cmds[0].params_len = sizeof(M4GemmParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(sk_n, bm.aux1);
            cmds[0].grid[1] = (uint32_t)dfm_m4_ceil_div_u64(sk_m, bm.aux0);
            cmds[0].grid[2] = sk;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, a_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, b_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, part_b);
            M4GemmParams gp;
            memset(&gp, 0, sizeof(gp));
            gp.M = sk_m; gp.N = sk_n; gp.K = sk_k; gp.epilogue = sk; gp.batch_count = 1u;
            memcpy(cmds[0].params, &gp, sizeof(gp));
            break;
        }
        case M4_FAM_GDN_PRECOMPUTE: {
            uint32_t b = 1u, t = 32u, hk = 2u, hv = 4u, dk = 128u, dv = 32u, nc = 2u;
            uint64_t qk_b = (uint64_t)b * t * hk * dk * 2u;
            uint64_t g_b  = (uint64_t)b * t * hv * 2u;
            uint64_t al_b = (uint64_t)hv * 4u;
            uint64_t dt_b = (uint64_t)hv * 2u;
            uint64_t kq_b = (uint64_t)b * hk * nc * 8192u;
            uint64_t tm_b = (uint64_t)b * hv * nc * 2560u;
            ins[0] = make_binding(0u, 0u, qk_b, 65536u);
            ins[1] = make_binding(1u, 0u, qk_b, 65536u);
            ins[2] = make_binding(2u, 0u, g_b,  4096u);
            ins[3] = make_binding(3u, 0u, g_b,  4096u);
            ins[4] = make_binding(4u, 0u, al_b, 4096u);
            ins[5] = make_binding(5u, 0u, dt_b, 4096u);
            outs[0] = make_binding(10u, 0u, kq_b, 65536u);
            outs[1] = make_binding(11u, 0u, tm_b, 65536u);
            *out_num_in = 6u; *out_num_out = 2u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 8u; cmds[0].params_len = sizeof(M4GatedDeltaParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = nc; cmds[0].grid[1] = b * hk; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qk_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, qk_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, g_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, g_b);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, al_b);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, dt_b);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, kq_b);
            cmds[0].args[7] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, tm_b);
            M4GatedDeltaParams gp;
            memset(&gp, 0, sizeof(gp));
            gp.b = b; gp.t = t; gp.hk = hk; gp.hv = hv; gp.dk = dk; gp.dv = dv;
            gp.flags = 1u | 2u | 4u | 16u;
            gp.qk_rms_eps_bits = 0x320637BDu;
            gp.q_scale_bits = 0x3C000000u;
            gp.k_scale_bits = 0x3DB504F3u;
            memcpy(cmds[0].params, &gp, sizeof(gp));
            break;
        }
        case M4_FAM_GDN_SCAN: {
            uint32_t b = 1u, t = 32u, hk = 2u, hv = 4u, dk = 128u, dv = 32u, nc = 2u;
            uint64_t kq_b = (uint64_t)b * hk * nc * 8192u;
            uint64_t tm_b = (uint64_t)b * hv * nc * 2560u;
            uint64_t v_b  = (uint64_t)b * t * hv * dv * 2u;
            uint64_t st_b = (uint64_t)b * hv * dv * dk * 4u;
            ins[0] = make_binding(0u, 0u, kq_b, 65536u);
            ins[1] = make_binding(1u, 0u, tm_b, 65536u);
            ins[2] = make_binding(2u, 0u, v_b,  16384u);
            ins[3] = make_binding(3u, 0u, st_b, 131072u);
            outs[0] = make_binding(10u, 0u, st_b, 131072u);
            outs[1] = make_binding(11u, 0u, v_b,  16384u);
            *out_num_in = 4u; *out_num_out = 2u;
            *out_ncmd = 2u;
            cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 3u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, st_b, 1);
            cmds[1].kernel_id = base_kid; cmds[1].kernel_inplace = 0xFFFFu;
            cmds[1].nargs = 5u; cmds[1].params_len = sizeof(M4GatedDeltaParams);
            cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
            cmds[1].grid[0] = dv / 16u; cmds[1].grid[1] = b * hv; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 64u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, kq_b);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, tm_b);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, v_b);
            cmds[1].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, st_b);
            cmds[1].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, v_b);
            M4GatedDeltaParams gp;
            memset(&gp, 0, sizeof(gp));
            gp.b = b; gp.t = t; gp.hk = hk; gp.hv = hv; gp.dk = dk; gp.dv = dv;
            memcpy(cmds[1].params, &gp, sizeof(gp));
            break;
        }
        case M4_FAM_BCAST_GATED_ADD_RMS_NORM: {
            uint64_t bg_b = 2u * 4u * 64u * eb, src_b = 2u * 64u * eb;
            uint64_t sc_b = 2u * 12u * eb, g_b = 4u * 64u * eb;
            ins[0] = make_binding(0u, 0u, bg_b, 4096u);
            ins[1] = make_binding(1u, 0u, src_b, 4096u);
            ins[2] = make_binding(2u, 0u, sc_b, 4096u);
            ins[3] = make_binding(3u, 0u, g_b, 4096u);
            outs[0] = want_inpl ? ins[0] : make_binding(10u, 0u, bg_b, 4096u);
            outs[1] = make_binding(11u, 0u, bg_b, 4096u);
            *out_num_in = 4u; *out_num_out = 2u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 6u; cmds[0].params_len = sizeof(M4BcastGatedAddRmsNormParams);
            cmds[0].alias_a = want_inpl ? 0u : 0xFFu; cmds[0].alias_b = want_inpl ? 4u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            cmds[0].grid[0] = 8u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, bg_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, src_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, sc_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, g_b);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_OUT, want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE, 0u, 0u, bg_b);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, bg_b);
            M4BcastGatedAddRmsNormParams p;
            memset(&p, 0, sizeof(p));
            p.M = 2u; p.G = 4u; p.D = 64u; p.s_stride = 12u; p.s_off = 8u;
            p.act_mode = 1u; p.scale_div_bits = 0x40800000u; p.scale_mul_bits = 0x40000000u;
            p.gamma_groups = 4u; p.eps_bits = 0x358637BDu; p.denom_bits = 0x42800000u;
            p.flags = 3u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GATED_DELTA_STEP_NORM: {
            uint64_t qk_b = 1u * 2u * 128u * eb;
            uint64_t vy_b = 1u * 4u * 64u * eb;
            uint64_t ab_b = 1u * 4u * eb;
            uint64_t hv_b = 4u * eb;
            uint64_t gam_b = 64u * eb;
            uint64_t st_b = 1u * 4u * 64u * 128u * 4u;
            ins[0] = make_binding(0u, 0u, qk_b, 8192u);
            ins[1] = make_binding(1u, 0u, qk_b, 8192u);
            ins[2] = make_binding(2u, 0u, vy_b, 8192u);
            ins[3] = make_binding(3u, 0u, ab_b, 4096u);
            ins[4] = make_binding(4u, 0u, ab_b, 4096u);
            ins[5] = make_binding(5u, 0u, hv_b, 4096u);
            ins[6] = make_binding(6u, 0u, hv_b, 4096u);
            ins[7] = make_binding(7u, 0u, gam_b, 4096u);
            ins[8] = make_binding(8u, 0u, vy_b, 8192u);
            ins[9] = make_binding(9u, 0u, st_b, 262144u);
            outs[0] = make_binding(10u, 0u, vy_b, 8192u);
            outs[1] = make_binding(11u, 0u, st_b, 262144u);
            *out_num_in = 10u; *out_num_out = 2u; *out_ncmd = 2u;
            cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 9u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, st_b, 1);
            cmds[1].kernel_id = base_kid; cmds[1].kernel_inplace = 0xFFFFu;
            cmds[1].nargs = 11u; cmds[1].params_len = sizeof(M4GatedDeltaNormParams);
            cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
            cmds[1].grid[0] = 1u; cmds[1].grid[1] = 4u; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 256u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qk_b);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, qk_b);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, vy_b);
            cmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, ab_b);
            cmds[1].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, ab_b);
            cmds[1].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, hv_b);
            cmds[1].args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, hv_b);
            cmds[1].args[7] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 7u, 0u, gam_b);
            cmds[1].args[8] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 8u, 0u, vy_b);
            cmds[1].args[9] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, st_b);
            cmds[1].args[10] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, vy_b);
            M4GatedDeltaNormParams p;
            memset(&p, 0, sizeof(p));
            p.b = 1u; p.hk = 2u; p.hv = 4u; p.dk = 128u; p.dv = 64u;
            p.gd_flags = 1u | 2u | 4u;
            p.qk_rms_eps_bits = 0x320637BDu; p.q_scale_bits = 0x3C000000u; p.k_scale_bits = 0x3DB50000u;
            p.gamma_groups = 1u; p.norm_flags = 1u | 2u | 8u; p.gate_act = 2u;
            p.norm_eps_bits = 0x358637BDu; p.norm_denom_bits = 0x42800000u;
            memcpy(cmds[1].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_QMM_W4_GEMV_G64_NARROW: {
            uint32_t N = 12u, K = 1024u;
            uint64_t x_b = (uint64_t)K * eb;
            uint64_t w_b = (uint64_t)N * (K / 8u) * 4u;
            uint64_t s_b = (uint64_t)N * (K / 64u) * eb;
            uint64_t o_b = (uint64_t)N * eb;
            ins[0] = make_binding(0u, 0u, x_b, 8192u);
            ins[1] = make_binding(1u, 0u, w_b, 32768u);
            ins[2] = make_binding(2u, 0u, s_b, 4096u);
            ins[3] = make_binding(3u, 0u, s_b, 4096u);
            outs[0] = make_binding(4u, 0u, o_b, 4096u);
            *out_num_in = 4u; *out_num_out = 1u; *out_ncmd = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 6u; cmds[0].params_len = sizeof(M4QmmParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = N; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, s_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, s_b);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, o_b);
            M4QmmParams p;
            memset(&p, 0, sizeof(p));
            p.M = 1u; p.N = N; p.K = K; p.group_size = 64u; p.has_bias = 1u; p.epilogue = 0u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_QMM_W4_GEMV_G64_SWIGLU_AUX: {
            uint32_t Nm = 16u, Na = 2u, K = 256u, wr = 32u;
            uint64_t x_b = (uint64_t)K * eb;
            uint64_t wm_b = (uint64_t)wr * (K / 8u) * 4u;
            uint64_t sm_b = (uint64_t)wr * (K / 64u) * eb;
            uint64_t wa_b = (uint64_t)Na * (K / 8u) * 4u;
            uint64_t sa_b = (uint64_t)Na * (K / 64u) * eb;
            uint64_t om_b = (uint64_t)Nm * eb;
            uint64_t oa_b = (uint64_t)Na * eb;
            ins[0] = make_binding(0u, 0u, x_b, 4096u);
            ins[1] = make_binding(1u, 0u, wm_b, 16384u);
            ins[2] = make_binding(2u, 0u, sm_b, 4096u);
            ins[3] = make_binding(3u, 0u, sm_b, 4096u);
            ins[4] = make_binding(4u, 0u, wa_b, 4096u);
            ins[5] = make_binding(5u, 0u, sa_b, 4096u);
            ins[6] = make_binding(6u, 0u, sa_b, 4096u);
            outs[0] = make_binding(7u, 0u, om_b, 4096u);
            outs[1] = make_binding(8u, 0u, oa_b, 4096u);
            *out_num_in = 7u; *out_num_out = 2u; *out_ncmd = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 9u; cmds[0].params_len = sizeof(M4QmmSwigluAuxParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = Nm + Na; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, wm_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, sm_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, sm_b);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, wa_b);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, sa_b);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, sa_b);
            cmds[0].args[7] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, om_b);
            cmds[0].args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, oa_b);
            M4QmmSwigluAuxParams p;
            memset(&p, 0, sizeof(p));
            p.N_main = Nm; p.N_aux = Na; p.K = K; p.w_rows = wr;
            p.gate_off = 0u; p.up_off = Nm; p.flags = 2u | 4u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_KV_COMPACT_PATH: {
            uint32_t B = 1u, H_kv = 2u, C = 32u, D = 128u, max_tree = 8u;
            uint64_t kv_b = (uint64_t)B * H_kv * C * D * eb;
            uint64_t path_b = (uint64_t)max_tree * 4u;
            ins[0] = make_binding(0u, 0u, kv_b, 65536u);
            ins[1] = make_binding(1u, 0u, kv_b, 65536u);
            ins[2] = make_binding(2u, 0u, path_b, 4096u);
            ins[3] = make_binding(3u, 0u, 8u, 4096u);
            ins[4] = make_binding(4u, 0u, 4u, 4096u);
            outs[0] = make_binding(10u, 0u, kv_b, 65536u);
            outs[1] = make_binding(11u, 0u, kv_b, 65536u);
            *out_num_in = 5u; *out_num_out = 2u; *out_ncmd = 3u;
            cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, kv_b, 1);
            cmds[1] = make_copy_cmd(DFM_M4_SPACE_IN, 1u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, kv_b, 1);
            cmds[2].kernel_id = base_kid; cmds[2].kernel_inplace = 0xFFFFu;
            cmds[2].nargs = 5u; cmds[2].params_len = sizeof(M4KvCompactPathParams);
            cmds[2].alias_a = 0xFFu; cmds[2].alias_b = 0xFFu;
            cmds[2].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(D, 128u);
            cmds[2].grid[1] = B * H_kv * 2u;
            cmds[2].grid[2] = 1u;
            cmds[2].tg[0] = 128u; cmds[2].tg[1] = 1u; cmds[2].tg[2] = 1u;
            cmds[2].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 8u);
            cmds[2].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, path_b);
            cmds[2].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 4u);
            cmds[2].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, kv_b);
            cmds[2].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, kv_b);
            M4KvCompactPathParams p;
            memset(&p, 0, sizeof(p));
            p.B = B; p.H_kv = H_kv; p.capacity = C; p.D = D; p.max_tree = max_tree;
            p.flags = (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5);
            memcpy(cmds[2].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GATED_DELTA_VERIFY_TREE: {
            uint32_t B = 1u, M = 4u, Hk = 2u, Hv = 4u, Dk = 128u, Dv = 16u;
            uint64_t qk_b = (uint64_t)B * M * Hk * Dk * eb;
            uint64_t vy_b = (uint64_t)B * M * Hv * Dv * eb;
            uint64_t ab_b = (uint64_t)B * M * Hv * eb;
            uint64_t hv_b = (uint64_t)Hv * eb;
            uint64_t par_b = (uint64_t)M * 4u;
            uint64_t st_b = (uint64_t)B * Hv * Dv * Dk * 4u;
            uint64_t dt_b = (uint64_t)B * M * Hv * Dv * 4u;
            uint64_t gt_b = (uint64_t)B * M * Hv * 4u;
            ins[0] = make_binding(0u, 0u, qk_b, 16384u);
            ins[1] = make_binding(1u, 0u, qk_b, 16384u);
            ins[2] = make_binding(2u, 0u, vy_b, 8192u);
            ins[3] = make_binding(3u, 0u, ab_b, 4096u);
            ins[4] = make_binding(4u, 0u, ab_b, 4096u);
            ins[5] = make_binding(5u, 0u, hv_b, 4096u);
            ins[6] = make_binding(6u, 0u, hv_b, 4096u);
            ins[7] = make_binding(7u, 0u, par_b, 4096u);
            ins[8] = make_binding(8u, 0u, st_b, 65536u);
            outs[0] = make_binding(10u, 0u, vy_b, 8192u);
            outs[1] = make_binding(11u, 0u, dt_b, 8192u);
            outs[2] = make_binding(12u, 0u, qk_b, 16384u);
            outs[3] = make_binding(13u, 0u, gt_b, 4096u);
            *out_num_in = 9u; *out_num_out = 4u; *out_ncmd = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 13u; cmds[0].params_len = sizeof(M4GatedDeltaVerifyTreeParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(Dv, (Dk == 128u && M <= 16u) ? 32u : 4u);
            cmds[0].grid[1] = B * Hv; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qk_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, qk_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, vy_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, ab_b);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, ab_b);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, hv_b);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, hv_b);
            cmds[0].args[7] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 7u, 0u, par_b);
            cmds[0].args[8] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 8u, 0u, st_b);
            cmds[0].args[9] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, vy_b);
            cmds[0].args[10] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, dt_b);
            cmds[0].args[11] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 2u, 0u, qk_b);
            cmds[0].args[12] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 3u, 0u, gt_b);
            M4GatedDeltaVerifyTreeParams p;
            memset(&p, 0, sizeof(p));
            p.b = B; p.m = M; p.hk = Hk; p.hv = Hv; p.dk = Dk; p.dv = Dv;
            p.flags = 1u | 2u | 4u;
            p.qk_rms_eps_bits = 0x320637BDu;
            p.q_scale_bits = 0x3C000000u;
            p.k_scale_bits = 0x3DB50000u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GATED_DELTA_COMMIT_PATH: {
            uint32_t B = 1u, M = 4u, Hk = 2u, Hv = 4u, Dk = 128u, Dv = 16u, max_acc = 4u;
            uint64_t kt_b = (uint64_t)B * M * Hk * Dk * eb;
            uint64_t dt_b = (uint64_t)B * M * Hv * Dv * 4u;
            uint64_t gt_b = (uint64_t)B * M * Hv * 4u;
            uint64_t pb_b = ((uint64_t)max_acc + 1u) * 4u;
            uint64_t st_b = (uint64_t)B * Hv * Dv * Dk * 4u;
            ins[0] = make_binding(0u, 0u, kt_b, 16384u);
            ins[1] = make_binding(1u, 0u, dt_b, 8192u);
            ins[2] = make_binding(2u, 0u, gt_b, 4096u);
            ins[3] = make_binding(3u, 0u, pb_b, 4096u);
            ins[4] = make_binding(4u, 0u, st_b, 65536u);
            outs[0] = make_binding(10u, 0u, st_b, 65536u);
            *out_num_in = 5u; *out_num_out = 1u; *out_ncmd = 2u;
            cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 4u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, st_b, 1);
            cmds[1].kernel_id = base_kid; cmds[1].kernel_inplace = 0xFFFFu;
            cmds[1].nargs = 5u; cmds[1].params_len = sizeof(M4GatedDeltaCommitPathParams);
            cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
            cmds[1].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(Dv, 4u);
            cmds[1].grid[1] = B * Hv; cmds[1].grid[2] = 1u;
            cmds[1].tg[0] = 128u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
            cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, kt_b);
            cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, dt_b);
            cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, gt_b);
            cmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, pb_b);
            cmds[1].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, st_b);
            M4GatedDeltaCommitPathParams p;
            memset(&p, 0, sizeof(p));
            p.b = B; p.m = M; p.hk = Hk; p.hv = Hv; p.dk = Dk; p.dv = Dv; p.max_accept = max_acc;
            memcpy(cmds[1].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_QMM_W3_GEMV:
        case M4_FAM_QMM_W6_GEMV:
        case M4_FAM_QMM_W3_NAX:
        case M4_FAM_QMM_W6_NAX: {
            int is_gemv = (bm.family == M4_FAM_QMM_W3_GEMV || bm.family == M4_FAM_QMM_W6_GEMV);
            uint32_t bits = (bm.family == M4_FAM_QMM_W3_GEMV || bm.family == M4_FAM_QMM_W3_NAX) ? 3u : 6u;
            uint32_t M = is_gemv ? 2u : 64u;
            uint32_t N = 64u, K = 64u, gs = 64u;
            uint64_t x_b = (uint64_t)M * K * eb;
            uint64_t w_b = (uint64_t)N * ((K * bits) / 32u) * 4u;
            uint64_t s_b = (uint64_t)N * (K / gs) * eb;
            uint64_t o_b = (uint64_t)M * N * eb;
            ins[0] = make_binding(0u, 0u, x_b, 65536u);
            ins[1] = make_binding(1u, 0u, w_b, 65536u);
            ins[2] = make_binding(2u, 0u, s_b, 4096u);
            ins[3] = make_binding(3u, 0u, s_b, 4096u);
            ins[4] = make_binding(4u, 0u, o_b, 65536u);
            outs[0] = want_inpl ? ins[4] : make_binding(10u, 0u, o_b, 65536u);
            *out_num_in = 5u; *out_num_out = 1u; *out_ncmd = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 6u;
            cmds[0].params_len = sizeof(M4QmmParams);
            cmds[0].alias_a = want_inpl ? 4u : 0xFFu;
            cmds[0].alias_b = want_inpl ? 5u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            if (is_gemv) {
                cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, 4u);
                cmds[0].grid[1] = 1u;
            } else {
                cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, bm.aux1);
                cmds[0].grid[1] = (uint32_t)dfm_m4_ceil_div_u64(M, bm.aux0);
            }
            cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, s_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, s_b);
            cmds[0].args[4] = want_inpl
                ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, o_b)
                : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[5] = make_arg(
                DFM_M4_SPACE_OUT,
                want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE,
                0u, 0u, o_b
            );
            M4QmmParams p;
            memset(&p, 0, sizeof(p));
            p.M = M; p.N = N; p.K = K; p.group_size = gs; p.has_bias = 1u;
            p.epilogue = want_inpl ? 1u : 0u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_QMM_MXFP4_GEMV:
        case M4_FAM_QMM_MXFP4_NAX:
        case M4_FAM_QMM_MXFP4_HW_F16: {
            uint32_t M = (bm.family == M4_FAM_QMM_MXFP4_GEMV) ? 4u : 64u;
            uint32_t N = 64u, K = 64u;
            uint64_t x_b = (uint64_t)M * K * eb;
            uint64_t w_b = (uint64_t)N * (K / 8u) * 4u;
            uint64_t s_b = (uint64_t)N * (K / 32u);
            uint64_t o_b = (uint64_t)M * N * eb;
            ins[0] = make_binding(0u, 0u, x_b, 65536u);
            ins[1] = make_binding(1u, 0u, w_b, 65536u);
            ins[2] = make_binding(2u, 0u, s_b, 4096u);
            ins[3] = make_binding(3u, 0u, o_b, 65536u);
            outs[0] = want_inpl ? ins[3] : make_binding(10u, 0u, o_b, 65536u);
            *out_num_in = 4u; *out_num_out = 1u; *out_ncmd = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 5u;
            cmds[0].params_len = sizeof(M4QmmParams);
            cmds[0].alias_a = want_inpl ? 3u : 0xFFu;
            cmds[0].alias_b = want_inpl ? 4u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            if (bm.family == M4_FAM_QMM_MXFP4_GEMV) {
                cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, 4u);
                cmds[0].grid[1] = 1u;
            } else {
                cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, bm.aux1);
                cmds[0].grid[1] = (uint32_t)dfm_m4_ceil_div_u64(M, bm.aux0);
            }
            cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, s_b);
            cmds[0].args[3] = want_inpl
                ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, o_b)
                : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[4] = make_arg(
                DFM_M4_SPACE_OUT,
                want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE,
                0u, 0u, o_b
            );
            M4QmmParams p;
            memset(&p, 0, sizeof(p));
            p.M = M; p.N = N; p.K = K; p.group_size = 32u; p.has_bias = 0u;
            p.epilogue = want_inpl ? 1u : 0u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_QUANT_DEQUANT_MXFP4: {
            uint32_t rows = 16u, k_in = 64u;
            uint64_t w_b = (uint64_t)rows * (k_in / 8u) * 4u;
            uint64_t s_b = (uint64_t)rows * (k_in / 32u);
            uint64_t d_b = (uint64_t)rows * k_in * eb;
            ins[0] = make_binding(0u, 0u, w_b, 4096u);
            ins[1] = make_binding(1u, 0u, s_b, 4096u);
            outs[0] = make_binding(10u, 0u, d_b, 8192u);
            *out_num_in = 2u; *out_num_out = 1u; *out_ncmd = 1u;
            cmds[0].kernel_id = base_kid; cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 3u; cmds[0].params_len = sizeof(M4QuantDequantParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64((uint64_t)rows * (k_in / 16u), 256u);
            cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, w_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, s_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, d_b);
            M4QuantDequantParams p;
            memset(&p, 0, sizeof(p));
            p.rows = rows; p.k_in = k_in; p.bits = 4u; p.group_size = 32u; p.has_bias = 0u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_HADAMARD32: {
            uint32_t nb = 12u;
            uint64_t x_b = (uint64_t)nb * 32u * eb;
            ins[0] = make_binding(0u, 0u, x_b, 4096u);
            outs[0] = want_inpl ? ins[0] : make_binding(10u, 0u, x_b, 4096u);
            *out_num_in = 1u; *out_num_out = 1u; *out_ncmd = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 2u; cmds[0].params_len = sizeof(M4Hadamard32Params);
            cmds[0].alias_a = want_inpl ? 0u : 0xFFu;
            cmds[0].alias_b = want_inpl ? 1u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(nb, 4u);
            cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(
                DFM_M4_SPACE_OUT,
                want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE,
                0u, 0u, x_b
            );
            M4Hadamard32Params p;
            memset(&p, 0, sizeof(p));
            p.num_blocks = nb;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GEMM: {
            uint32_t M = 64u, N = 128u, K = 64u, batch = 1u;
            uint64_t eb = bm.elem_bytes;
            uint64_t a_b = (uint64_t)M * K * eb;
            uint64_t b_b = (uint64_t)K * N * eb;
            uint64_t o_b = (uint64_t)M * N * eb;
            ins[0] = make_binding(0u, 0u, a_b, 65536u);
            ins[1] = make_binding(1u, 0u, b_b, 65536u);
            ins[2] = make_binding(2u, 0u, o_b, 65536u);
            outs[0] = want_inpl ? ins[2] : make_binding(10u, 0u, o_b, 65536u);
            *out_num_in = 3u; *out_num_out = 1u; *out_ncmd = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 4u;
            cmds[0].params_len = sizeof(M4GemmParams);
            cmds[0].alias_a = want_inpl ? 2u : 0xFFu;
            cmds[0].alias_b = want_inpl ? 3u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, bm.aux1);
            cmds[0].grid[1] = (uint32_t)dfm_m4_ceil_div_u64(M, bm.aux0);
            cmds[0].grid[2] = batch;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, a_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, b_b);
            cmds[0].args[2] = want_inpl
                ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, o_b)
                : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[3] = make_arg(
                DFM_M4_SPACE_OUT,
                want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE,
                0u, 0u, o_b
            );
            M4GemmParams p;
            memset(&p, 0, sizeof(p));
            p.M = M; p.N = N; p.K = K;
            p.epilogue = want_inpl ? 1u : 0u;
            p.batch_count = batch;
            p.a_batch_stride = M * K;
            p.b_batch_stride = K * N;
            p.out_batch_stride = M * N;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_GEMM_V2_FP8:
        case M4_FAM_GEMM_V2_INT8:
        case M4_FAM_QMM_INT8_SUBBYTE:
        case M4_FAM_GEMM_V2_FP8_PERSIST: {
            uint32_t M = 64u, N = 128u, K = 64u, batch = 1u;
            uint32_t out_dt = (bm.family == M4_FAM_GEMM_V2_FP8 || bm.family == M4_FAM_GEMM_V2_FP8_PERSIST) ? 2u : 3u;
            uint64_t o_eb = (out_dt >= 2u) ? 4u : 2u;
            uint64_t a_b = (uint64_t)M * K;
            uint64_t b_b = (bm.family == M4_FAM_QMM_INT8_SUBBYTE)
                ? ((uint64_t)N * (K / ((bm.aux1 == 4u) ? 2u : 4u)))
                : ((uint64_t)K * N);
            uint64_t o_b = (uint64_t)M * N * o_eb;
            ins[0] = make_binding(0u, 0u, a_b, 65536u);
            ins[1] = make_binding(1u, 0u, b_b, 65536u);
            ins[2] = make_binding(2u, 0u, o_b, 65536u);
            outs[0] = want_inpl ? ins[2] : make_binding(10u, 0u, o_b, 65536u);
            *out_num_in = 3u; *out_num_out = 1u; *out_ncmd = 1u;
            cmds[0].kernel_id = base_kid;
            cmds[0].kernel_inplace = want_inpl ? kid : 0xFFFFu;
            cmds[0].nargs = 4u;
            cmds[0].params_len = sizeof(M4GemmV2Params);
            cmds[0].alias_a = want_inpl ? 2u : 0xFFu;
            cmds[0].alias_b = want_inpl ? 3u : 0xFFu;
            cmds[0].cmd_flags = want_inpl ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL : 0u;
            if (bm.family == M4_FAM_GEMM_V2_FP8_PERSIST) {
                cmds[0].grid[0] = 16u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            } else {
                cmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, bm.aux0);
                cmds[0].grid[1] = (uint32_t)dfm_m4_ceil_div_u64(M, 64u);
                cmds[0].grid[2] = batch;
            }
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, a_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, b_b);
            cmds[0].args[2] = want_inpl
                ? make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, o_b)
                : make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
            cmds[0].args[3] = make_arg(
                DFM_M4_SPACE_OUT,
                want_inpl ? (DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_WRITE,
                0u, 0u, o_b
            );
            M4GemmV2Params p;
            memset(&p, 0, sizeof(p));
            p.M = M; p.N = N; p.K = K; p.out_dtype = out_dt;
            p.epilogue = want_inpl ? 1u : 0u;
            p.batch_count = batch;
            p.a_batch_stride = M * K;
            p.b_batch_stride = (uint32_t)b_b;
            p.out_batch_stride = M * N;
            p.persist_tgs = (bm.family == M4_FAM_GEMM_V2_FP8_PERSIST) ? 16u : 0u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_PREFAULT_PAGES: {
            uint64_t np = 4u;
            uint64_t buf_b = (np - 1u) * 16384u + 1u;
            ins[0] = make_binding(0u, 0u, buf_b, 65536u);
            outs[0] = make_binding(10u, 0u, 4u, 64u);
            *out_num_in = 1u; *out_num_out = 1u; *out_ncmd = 1u;
            cmds[0].kernel_id = kid;
            cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 2u;
            cmds[0].params_len = sizeof(M4PrefaultPagesParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, buf_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 4u);
            M4PrefaultPagesParams p;
            memset(&p, 0, sizeof(p));
            p.num_pages = np;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_QMM_TO_Q2_G64_MSE: {
            uint32_t N = 16u, K = 128u;
            uint64_t ng = K / 64u;
            uint64_t kw = (bm.aux0 == 6u) ? ((K * 6u) / 32u) : (K / 8u);
            uint64_t w_b = (uint64_t)N * kw * 4u;
            uint64_t sb_b = (uint64_t)N * ng * 2u;
            uint64_t w2_b = (uint64_t)N * ng * 16u;
            uint64_t sb2_b = (uint64_t)N * ng * 4u;
            ins[0] = make_binding(0u, 0u, w_b, 65536u);
            ins[1] = make_binding(1u, 0u, sb_b, 65536u);
            ins[2] = make_binding(2u, 0u, sb_b, 65536u);
            outs[0] = make_binding(10u, 0u, w2_b, 65536u);
            outs[1] = make_binding(11u, 0u, sb2_b, 65536u);
            *out_num_in = 3u; *out_num_out = 2u; *out_ncmd = 1u;
            cmds[0].kernel_id = kid;
            cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 5u;
            cmds[0].params_len = sizeof(M4Q2ShortlistParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = (N + 1u) / 2u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 64u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, w_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, sb_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, sb_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, w2_b);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, sb2_b);
            M4Q2ShortlistParams p;
            memset(&p, 0, sizeof(p));
            p.N = N; p.K = K;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_Q2_G64_PASS1_TOP2: {
            uint32_t N = 256u, K = 128u, rpsg = 32u;
            uint32_t gx = (uint32_t)dfm_m4_ceil_div_u64(N, (uint64_t)rpsg * 4u);
            uint32_t nc = gx * 8u;
            uint64_t ng = K / 64u;
            uint64_t x_b = (uint64_t)K * 2u;
            uint64_t w2_b = (uint64_t)N * ng * 16u;
            uint64_t sb2_b = (uint64_t)N * ng * 4u;
            uint64_t c_b = (uint64_t)nc * 4u;
            ins[0] = make_binding(0u, 0u, x_b, 65536u);
            ins[1] = make_binding(1u, 0u, w2_b, 65536u);
            ins[2] = make_binding(2u, 0u, sb2_b, 65536u);
            outs[0] = make_binding(10u, 0u, c_b, 65536u);
            outs[1] = make_binding(11u, 0u, c_b, 65536u);
            *out_num_in = 3u; *out_num_out = 2u; *out_ncmd = 1u;
            cmds[0].kernel_id = kid;
            cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 5u;
            cmds[0].params_len = sizeof(M4Q2ShortlistParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = gx; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 128u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w2_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, sb2_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, c_b);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, c_b);
            M4Q2ShortlistParams p;
            memset(&p, 0, sizeof(p));
            p.N = N; p.K = K; p.rows_per_sg = rpsg; p.num_cands = nc;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        case M4_FAM_Q2_PASS2_RERANK: {
            uint32_t N = 256u, K = 128u, nc = 16u;
            uint64_t ng = K / 64u;
            uint64_t kw = (bm.aux0 == 6u) ? ((K * 6u) / 32u) : (K / 8u);
            uint64_t x_b = (uint64_t)K * 2u;
            uint64_t w_b = (uint64_t)N * kw * 4u;
            uint64_t sb_b = (uint64_t)N * ng * 2u;
            uint64_t c_b = (uint64_t)nc * 4u;
            ins[0] = make_binding(0u, 0u, x_b, 65536u);
            ins[1] = make_binding(1u, 0u, w_b, 65536u);
            ins[2] = make_binding(2u, 0u, sb_b, 65536u);
            ins[3] = make_binding(3u, 0u, sb_b, 65536u);
            ins[4] = make_binding(4u, 0u, c_b, 65536u);
            ins[5] = make_binding(5u, 0u, c_b, 65536u);
            outs[0] = make_binding(10u, 0u, 8u, 64u);
            *out_num_in = 6u; *out_num_out = 1u; *out_ncmd = 1u;
            cmds[0].kernel_id = kid;
            cmds[0].kernel_inplace = 0xFFFFu;
            cmds[0].nargs = 7u;
            cmds[0].params_len = sizeof(M4Q2ShortlistParams);
            cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
            cmds[0].grid[0] = 1u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
            cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
            cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
            cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
            cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, sb_b);
            cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, sb_b);
            cmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, c_b);
            cmds[0].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, c_b);
            cmds[0].args[6] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 8u);
            M4Q2ShortlistParams p;
            memset(&p, 0, sizeof(p));
            p.N = N; p.K = K; p.top_k = 64u; p.num_cands = nc; p.flags = 3u;
            memcpy(cmds[0].params, &p, sizeof(p));
            break;
        }
        default:
            CHECK(0);
            break;
    }
}

static void populate_family_params(DfmM4Cmd *c, const M4KernelMeta *m) {
    c->nargs = m->nargs;
    c->params_len = m->params_len;
    c->kernel_inplace = (rng_u32(3u) == 0u) ? m->inplace_partner : 0xFFFFu;
    c->alias_a = (c->kernel_inplace != 0xFFFFu) ? m->alias_a : 0xFFu;
    c->alias_b = (c->kernel_inplace != 0xFFFFu) ? m->alias_b : 0xFFu;
    c->cmd_flags = (c->kernel_inplace != 0xFFFFu && rng_u32(2u) == 0u)
        ? DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL
        : 0u;
    c->reserved = 0u;
    c->tg[0] = (m->family == M4_FAM_QMM_W4_STAGED64) ? 32u :
               (m->family == M4_FAM_QMM_W4_GEMV_G64 || m->family == M4_FAM_ARG_REDUCE_FINAL) ? 64u :
               (m->family == M4_FAM_RMS_NORM || m->family == M4_FAM_GATHER_1D ||
                m->family == M4_FAM_ARG_REDUCE || m->family == M4_FAM_ARG_REDUCE_PART ||
                m->family == M4_FAM_CAUSAL_DEPTHWISE_CONV1D ||
                m->family == M4_FAM_RMS_NORM_EX) ? 256u : 128u;
    c->tg[1] = (m->family == M4_FAM_QMM_W4_STAGED64) ? 4u : 1u;
    c->tg[2] = 1u;
    c->grid[0] = 1u + rng_u32(8u);
    c->grid[1] = 1u + rng_u32(4u);
    c->grid[2] = 1u;

    for (uint8_t a = 0; a < m->nargs; a++) {
        int is_wr = ((m->write_mask & (uint16_t)(1u << a)) != 0u);
        uint32_t pick = rng_u32(10u);
        uint8_t sp = is_wr
            ? ((pick < 7u) ? DFM_M4_SPACE_OUT : DFM_M4_SPACE_SCRATCH)
            : ((pick < 6u) ? DFM_M4_SPACE_IN : ((pick < 8u) ? DFM_M4_SPACE_SCRATCH : DFM_M4_SPACE_NULL));
        uint8_t fl = is_wr ? (uint8_t)(DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_READ;
        uint16_t slot = (sp == DFM_M4_SPACE_NULL || sp == DFM_M4_SPACE_SCRATCH) ? 0u : (uint16_t)rng_u32(6u);
        uint64_t off = (sp == DFM_M4_SPACE_NULL) ? 0u : (uint64_t)(rng_u32(8u) * 16u);
        uint64_t len = (sp == DFM_M4_SPACE_NULL) ? 0u : (uint64_t)(64u + rng_u32(4096u));
        c->args[a] = make_arg(sp, fl, slot, off, len);
    }

    /* Seed structured family params with edge values to penetrate deep validator checks. */
    uint32_t edge_vals[12] = { 0u, 1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, UINT32_MAX, (uint32_t)INT32_MAX };
    for (size_t i = 0; i < DFM_M4_MAX_PARAMS / 4u; i++) {
        uint32_t w = (rng_u32(3u) == 0u) ? edge_vals[rng_u32(12u)] : (uint32_t)rng_next();
        memcpy(c->params + i * 4u, &w, sizeof(w));
    }
    if (m->family == M4_FAM_QMM_W4_GEMV || m->family == M4_FAM_QMM_W8_GEMV ||
        m->family == M4_FAM_QMM_W3_GEMV || m->family == M4_FAM_QMM_W6_GEMV ||
        m->family == M4_FAM_QMM_W4_NAX || m->family == M4_FAM_QMM_W8_NAX ||
        m->family == M4_FAM_QMM_W3_NAX || m->family == M4_FAM_QMM_W6_NAX ||
        m->family == M4_FAM_QMM_W4_STAGED64 || m->family == M4_FAM_QMM_W4_GEMV_G64 ||
        m->family == M4_FAM_QMM_W4_GEMV_G64X2 || m->family == M4_FAM_QMM_W4_GEMV_SHORTK8 ||
        m->family == M4_FAM_QMM_W4_GEMV_SHORTK16) {
        M4QmmParams p;
        memset(&p, 0, sizeof(p));
        uint32_t gs_opts[3] = { 32u, 64u, 128u };
        int is_g64_gemv = (m->family == M4_FAM_QMM_W4_GEMV_G64 ||
                           m->family == M4_FAM_QMM_W4_GEMV_G64X2 ||
                           m->family == M4_FAM_QMM_W4_GEMV_SHORTK8 ||
                           m->family == M4_FAM_QMM_W4_GEMV_SHORTK16);
        p.M = is_g64_gemv ? 1u : (1u + rng_u32(16u));
        p.N = (1u + rng_u32(4u)) * 64u;
        p.K = (1u + rng_u32(4u)) * 64u;
        p.group_size = (m->family == M4_FAM_QMM_W4_STAGED64 || is_g64_gemv)
            ? 64u : gs_opts[rng_u32(3u)];
        p.has_bias = rng_u32(2u);
        p.epilogue = rng_u32(3u);
        if (is_g64_gemv) {
            uint64_t rpt = 2u;
            if (m->family == M4_FAM_QMM_W4_GEMV_SHORTK8) rpt = 16u;
            else if (m->family == M4_FAM_QMM_W4_GEMV_SHORTK16) rpt = 8u;
            c->tg[0] = (m->family == M4_FAM_QMM_W4_GEMV_G64) ? 64u : 128u;
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, rpt);
            c->grid[1] = 1u;
        }
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QMM_W4_GEMV_G64_FUSED) {
        M4QmmFusedParams p;
        memset(&p, 0, sizeof(p));
        int has_rms = (m->aux0 == 0u || m->aux0 == 2u);
        int has_swiglu = (m->aux0 == 1u || m->aux0 == 2u);
        uint64_t rpt = (m->aux0 == 0u) ? 2u : 1u;
        p.N = 1u + rng_u32(128u);
        p.K = (1u + rng_u32(has_rms ? 64u : 96u)) * 64u;
        p.w_rows = has_swiglu ? (p.N * 2u + rng_u32(8u)) : p.N;
        p.has_bias = has_rms ? 1u : rng_u32(2u);
        p.gate_off = has_swiglu ? (rng_u32(2u) ? 0u : p.N) : 0u;
        p.up_off = has_swiglu ? (p.gate_off == 0u ? p.N : 0u) : 0u;
        p.flags = (uint32_t)((has_swiglu ? rng_u32(2u) : 0u) | (has_rms ? 2u : 0u));
        p.denom_bits = has_rms ? 0x43000000u : 0u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, rpt);
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_SLICE_ND) {
        M4SliceNdParams p;
        memset(&p, 0, sizeof(p));
        p.ndim = 1u + rng_u32(6u);
        uint32_t ebs[4] = { 1u, 2u, 4u, 8u };
        p.elem_bytes = ebs[rng_u32(4u)];
        uint32_t prod = 1u;
        for (uint32_t d = 0; d < p.ndim; d++) {
            p.out_shape[d] = 1u + rng_u32(4u);
            p.in_strides[d] = 1u + rng_u32(16u);
            p.starts[d] = rng_u32(4u);
            prod *= p.out_shape[d];
        }
        p.total_elems = prod;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(prod, c->tg[0]);
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_PUT_SLICE_ND) {
        M4PutSliceNdParams p;
        memset(&p, 0, sizeof(p));
        p.ndim = 1u + rng_u32(6u);
        uint32_t ebs[4] = { 1u, 2u, 4u, 8u };
        p.elem_bytes = ebs[rng_u32(4u)];
        p.dyn_axis = (rng_u32(2u) == 0u) ? 0xFFu : rng_u32(p.ndim);
        p.dyn_max = rng_u32(8u);
        p.dyn_is_s32 = rng_u32(2u);
        uint32_t prod = 1u;
        for (uint32_t d = 0; d < p.ndim; d++) {
            p.src_shape[d] = 1u + rng_u32(4u);
            p.dst_strides[d] = rng_u32(32u);
            p.starts[d] = rng_u32(4u);
            prod *= p.src_shape[d];
        }
        p.total_elems = prod;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(prod, c->tg[0]);
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QKV_POST) {
        M4QkvPostParams p;
        memset(&p, 0, sizeof(p));
        p.half_d = 1u + rng_u32(64u);
        p.q_rows = rng_u32(16u);
        p.kv_rows = rng_u32(16u);
        p.flags = (uint32_t)rng_next() & 0x1FFFu;
        p.S = 1u + rng_u32(4u);
        p.H_q = 1u + rng_u32(8u);
        p.H_kv = 1u + rng_u32(4u);
        p.k_seq_dim = rng_u32(4u);
        p.q_slice_stride = rng_u32(2u) ? 0u : (uint32_t)(p.half_d * 4u);
        p.q_slice_heads = 1u + rng_u32(2u);
        p.dyn_stride = rng_u32(64u);
        p.dyn_max_start = rng_u32(16u);
        uint64_t tot = (uint64_t)p.q_rows + (uint64_t)p.kv_rows * 2u;
        c->grid[0] = (tot > 0u) ? (uint32_t)dfm_m4_ceil_div_u64(tot, 4u) : 1u;
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_CAUSAL_DEPTHWISE_CONV1D) {
        M4Conv1dDwParams p;
        memset(&p, 0, sizeof(p));
        p.b = 1u + rng_u32(3u);
        p.t = 1u + rng_u32(8u);
        p.c = 1u + rng_u32(64u);
        uint32_t mode = rng_u32(4u);
        if (mode == 3u) {
            p.flags = 32u;
            p.state_rows = 1u + rng_u32(12u);
            p.max_accept = 1u + rng_u32(16u);
        } else {
            p.ksz = 1u + rng_u32(8u);
            p.dil = 1u + rng_u32(4u);
            p.state_rows = (p.ksz - 1u) * p.dil;
            p.flags = (mode == 2u) ? (16u | rng_u32(4u)) : rng_u32(16u);
        }
        c->tg[0] = 256u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64((uint64_t)p.b * p.c, 256u);
        c->grid[1] = (mode == 0u && rng_u32(2u) == 0u) ? (1u + rng_u32(4u)) : 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_RMS_NORM_EX) {
        M4RmsNormExParams p;
        memset(&p, 0, sizeof(p));
        uint32_t gsz_opts[4] = { 16u, 64u, 128u, 256u };
        p.rows = 1u + rng_u32(4u);
        p.group_size = gsz_opts[rng_u32(4u)];
        uint32_t ng = 1u + rng_u32(4u);
        p.cols = p.group_size * ng;
        p.flags = rng_u32(64u);
        p.gamma_groups = ((p.flags & 1u) != 0u) ? (rng_u32(2u) ? 1u : ng) : 0u;
        p.gate_act = rng_u32(4u);
        p.eps_bits = 0x358637BDu;
        p.denom_bits = 0x42800000u;
        c->tg[0] = (p.group_size <= 128u) ? 32u : 256u;
        c->grid[0] = p.rows * ng;
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATED_DELTA_STEP) {
        M4GatedDeltaParams p;
        memset(&p, 0, sizeof(p));
        uint32_t dks[3] = { 32u, 64u, 128u };
        p.b = 1u + rng_u32(2u);
        p.t = 1u + rng_u32(4u);
        p.hk = 1u + rng_u32(2u);
        p.hv = p.hk * (1u + rng_u32(2u));
        p.dk = dks[rng_u32(3u)];
        p.dv = (1u + rng_u32(2u)) * 8u;
        p.flags = rng_u32(128u);
        if (m->aux0 != 0u) p.flags |= 64u; else p.flags &= ~64u;
        if ((p.flags & 1u) != 0u) {
            p.qk_rms_eps_bits = 0x358637BDu;
            p.q_scale_bits = 0x3C000000u;
            p.k_scale_bits = 0x3DB50000u;
        }
        int packed = (p.flags & 64u) != 0u;
        c->tg[0] = 128u;
        c->grid[0] = packed ? (uint32_t)dfm_m4_ceil_div_u64(p.dv, 32u) : (uint32_t)dfm_m4_ceil_div_u64(p.dv, 4u);
        c->grid[1] = p.b * p.hv;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QUANT_GATHER_W4) {
        M4QuantGatherW4Params p;
        memset(&p, 0, sizeof(p));
        uint32_t gs_opts[3] = { 32u, 64u, 128u };
        p.n_tok = 1u + rng_u32(4u);
        p.group_size = gs_opts[rng_u32(3u)];
        p.dim = p.group_size * (1u + rng_u32(3u));
        p.idx_dtype = rng_u32(3u);
        p.flags = rng_u32(8u);
        if ((p.flags & 1u) == 0u) {
            p.n_tables = 1u;
            p.n_arenas = 0u;
            p.table_rows[0] = rng_u32(16u);
        } else {
            p.n_tables = 1u + rng_u32(16u);
            p.n_arenas = (uint32_t)dfm_m4_ceil_div_u64(p.n_tables, 2u);
            for (uint32_t ti = 0u; ti < p.n_tables; ti++) {
                p.table_rows[ti] = rng_u32(12u);
            }
        }
        c->tg[0] = ((p.dim / 8u) <= 32u) ? 32u : 256u;
        c->grid[0] = p.n_tables;
        c->grid[1] = p.n_tok;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_TOP_K_NORM) {
        M4TopKParams p;
        memset(&p, 0, sizeof(p));
        p.rows = 1u + rng_u32(8u);
        p.cols = (rng_u32(2u) == 0u) ? (1u + rng_u32(256u)) : (257u + rng_u32(512u));
        uint32_t kmax = (p.cols < 32u) ? p.cols : 32u;
        p.k = 1u + rng_u32(kmax);
        p.norm_mode = rng_u32(3u);
        p.val_dtype = rng_u32(3u);
        p.idx_dtype = rng_u32(2u);
        if (p.cols <= 256u) {
            c->tg[0] = (p.rows == 1u) ? 32u : 128u;
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.rows, c->tg[0] / 32u);
        } else {
            c->tg[0] = 256u;
            c->grid[0] = p.rows;
        }
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_BF16_GEMV_F32 || m->family == M4_FAM_BF16_GEMM_F32) {
        M4GemmMixedParams p;
        memset(&p, 0, sizeof(p));
        p.M = (m->family == M4_FAM_BF16_GEMV_F32) ? (1u + rng_u32(8u)) : (1u + rng_u32(64u));
        p.N = 1u + rng_u32(64u);
        p.K = rng_u32(65u);
        p.flags = rng_u32(32u);
        if (m->family == M4_FAM_BF16_GEMV_F32) p.flags |= 2u;
        p.batch_count = 1u + rng_u32(2u);
        p.a_batch_stride = p.M * p.K;
        p.b_batch_stride = p.K * p.N;
        p.out_batch_stride = p.M * p.N;
        if (m->family == M4_FAM_BF16_GEMV_F32) {
            c->tg[0] = 64u;
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, 2u);
            c->grid[1] = 1u;
        } else {
            c->tg[0] = 128u;
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, 32u);
            c->grid[1] = (uint32_t)dfm_m4_ceil_div_u64(p.M, 32u);
        }
        c->grid[2] = p.batch_count;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_WEIGHTED_COMBINE) {
        M4WeightedCombineParams p;
        memset(&p, 0, sizeof(p));
        p.m_outer = 1u + rng_u32(8u);
        p.k = rng_u32(16u);
        p.d = 1u + rng_u32(128u);
        p.x_dtype = rng_u32(3u);
        p.w_dtype = rng_u32(3u);
        p.res_dtype = rng_u32(3u);
        p.epilogue = m->is_inplace ? 2u : rng_u32(2u);
        if (m->is_inplace) p.res_dtype = m->aux0;
        if (p.epilogue != 0u && rng_u32(2u) == 0u) {
            uint32_t rg_m = 1u + rng_u32(2u);
            p.res_gate_flags = rg_m | (rng_u32(2u) << 2) | (rng_u32(3u) << 3) | (rng_u32(2u) << 5);
        }
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(dfm_m4_ceil_div_u64(p.d, 4u), 128u);
        c->grid[1] = p.m_outer;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATHER_QMM_DEC) {
        M4GatherQmmDecParams p;
        memset(&p, 0, sizeof(p));
        uint32_t lpr_opts[3] = { 8u, 16u, 32u };
        p.pairs = 1u + rng_u32(16u);
        p.E = 1u + rng_u32(8u);
        p.N = 1u + rng_u32(64u);
        p.K = (1u + rng_u32(4u)) * 64u;
        p.x_mode = rng_u32(3u);
        p.t_dim = (p.x_mode == 0u) ? (1u + rng_u32(4u)) : 1u;
        p.m_lhs = (p.x_mode == 0u) ? (uint32_t)dfm_m4_ceil_div_u64(p.pairs, p.t_dim) : p.pairs;
        p.has_bias = rng_u32(2u);
        p.rhs_idx_is_s32 = rng_u32(2u);
        p.lhs_idx_is_s32 = rng_u32(2u);
        p.lanes_per_row = lpr_opts[rng_u32(3u)];
        uint32_t gs_opts[3] = { 32u, 64u, 128u };
        p.pad0 = (m->aux1 == 4u) ? 0u : gs_opts[rng_u32(3u)];
        if (m->aux1 != 4u && p.pad0 == 128u) p.K = (1u + rng_u32(2u)) * 128u;
        c->tg[0] = rng_u32(2u) ? 128u : 64u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, c->tg[0] / p.lanes_per_row);
        c->grid[1] = p.pairs;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATHER_QMM_GLU) {
        M4GatherQmmGluParams p;
        memset(&p, 0, sizeof(p));
        uint32_t lpr_opts[3] = { 8u, 16u, 32u };
        p.M = 1u + rng_u32(4u);
        p.K_top = 1u + rng_u32(4u);
        p.E = 1u + rng_u32(8u);
        p.N = 1u + rng_u32(32u);
        p.K = (1u + rng_u32(4u)) * 64u;
        p.is_paired = rng_u32(2u);
        p.w_rows = p.is_paired ? p.N : (p.N * 2u);
        p.gate_off = 0u;
        p.up_off = p.is_paired ? 0u : p.N;
        p.has_bias = rng_u32(2u);
        p.idx_is_s32 = rng_u32(2u);
        p.flags = rng_u32(2u);
        p.lanes_per_row = lpr_opts[rng_u32(3u)];
        uint32_t gs_opts[3] = { 32u, 64u, 128u };
        p.pad0 = (m->aux1 == 4u) ? 0u : gs_opts[rng_u32(3u)];
        if (m->aux1 != 4u && p.pad0 == 128u) p.K = (1u + rng_u32(2u)) * 128u;
        c->tg[0] = rng_u32(2u) ? 128u : 64u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, c->tg[0] / p.lanes_per_row);
        c->grid[1] = p.M * p.K_top;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATHER_QMM_COMBINE) {
        M4GatherQmmCombineParams p;
        memset(&p, 0, sizeof(p));
        uint32_t lpr_opts[3] = { 8u, 16u, 32u };
        p.M = 1u + rng_u32(4u);
        p.K_top = 1u + rng_u32(4u);
        p.E = 1u + rng_u32(8u);
        p.N = 1u + rng_u32(32u);
        p.K = (1u + rng_u32(4u)) * 64u;
        p.has_bias = rng_u32(2u);
        if (m->aux1 != 4u) {
            uint32_t gc = rng_u32(3u);
            p.has_bias |= (gc << 1);
            if (gc == 2u) p.K = (1u + rng_u32(2u)) * 128u;
        }
        p.idx_is_s32 = rng_u32(2u);
        p.w_dtype = rng_u32(3u);
        p.res_dtype = rng_u32(3u);
        p.epilogue = m->is_inplace ? 2u : rng_u32(2u);
        if (m->is_inplace) p.res_dtype = m->aux0;
        if (p.epilogue != 0u && rng_u32(2u) == 0u) {
            uint32_t rg_m = 1u + rng_u32(2u);
            p.res_gate_flags = rg_m | (rng_u32(2u) << 2) | (rng_u32(3u) << 3) | (rng_u32(2u) << 5);
        }
        p.lanes_per_row = lpr_opts[rng_u32(3u)];
        c->tg[0] = rng_u32(2u) ? 128u : 64u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, c->tg[0] / p.lanes_per_row);
        c->grid[1] = p.M;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATHER_QMM_COMBINE_SHARED) {
        M4GatherQmmCombineSharedParams p;
        memset(&p, 0, sizeof(p));
        uint32_t lpr_opts[3] = { 8u, 16u, 32u };
        p.M = 1u + rng_u32(4u);
        p.K_top = 1u + rng_u32(4u);
        p.E = 1u + rng_u32(8u);
        p.N = 1u + rng_u32(32u);
        p.K = (1u + rng_u32(4u)) * 64u;
        p.K_sh = (1u + rng_u32(4u)) * 64u;
        uint32_t has_hc = m->is_inplace ? 1u : rng_u32(2u);
        p.flags = rng_u32(2u) | (rng_u32(2u) << 1) | (rng_u32(2u) << 2) | (has_hc << 3);
        if (m->aux1 != 4u) {
            uint32_t rgc = rng_u32(3u);
            uint32_t shbc = rng_u32(4u);
            uint32_t shgc = rng_u32(3u);
            p.flags |= (rgc << 5) | (shbc << 7) | (shgc << 9);
            if (rgc == 2u) p.K = (1u + rng_u32(2u)) * 128u;
            if (shgc == 2u) p.K_sh = (1u + rng_u32(2u)) * 128u;
        }
        if (has_hc) {
            p.flags |= (rng_u32(2u) << 4);
            p.hc_G = 1u + rng_u32(8u);
            p.hc_s_off = rng_u32(4u);
            p.hc_s_stride = p.hc_s_off + p.hc_G + rng_u32(4u);
            p.hc_act_mode = rng_u32(2u);
            if (p.hc_act_mode == 1u) {
                p.hc_sdiv_bits = 0x40800000u; /* 4.0f */
                p.hc_smul_bits = 0x40000000u; /* 2.0f */
            }
        }
        p.w_dtype = rng_u32(3u);
        if (rng_u32(2u) == 0u) {
            uint32_t rg_m = 1u + rng_u32(2u);
            p.res_gate_flags = rg_m | (rng_u32(2u) << 2) | (rng_u32(3u) << 3) | (rng_u32(2u) << 5);
        }
        p.lanes_per_row = lpr_opts[rng_u32(3u)];
        c->tg[0] = rng_u32(2u) ? 128u : 64u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, c->tg[0] / p.lanes_per_row);
        c->grid[1] = p.M;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_MOE_ROUTE_PLAN) {
        M4MoeRoutePlanParams p;
        memset(&p, 0, sizeof(p));
        p.pairs = 1u + rng_u32(128u);
        p.E = 1u + rng_u32(64u);
        p.bm = (rng_u32(2u) == 0u) ? 16u : 32u;
        p.max_tiles = (p.pairs / p.bm) + p.E + 1u;
        p.idx_is_s32 = rng_u32(2u);
        c->tg[0] = 256u;
        c->grid[0] = 1u;
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATHER_QMM_EXPERT) {
        M4GatherQmmExpertParams p;
        memset(&p, 0, sizeof(p));
        p.pairs = 1u + rng_u32(128u);
        p.E = 1u + rng_u32(16u);
        p.N = 1u + rng_u32(128u);
        p.K = (1u + rng_u32(4u)) * 64u;
        p.x_mode = rng_u32(3u);
        p.t_dim = (p.x_mode == 0u) ? (1u + rng_u32(4u)) : 1u;
        p.m_lhs = (p.x_mode == 0u) ? (uint32_t)dfm_m4_ceil_div_u64(p.pairs, p.t_dim) : p.pairs;
        p.has_bias = rng_u32(2u);
        p.lhs_idx_is_s32 = rng_u32(2u);
        p.bm = (rng_u32(2u) == 0u) ? 16u : 32u;
        p.max_tiles = (p.pairs / p.bm) + p.E + 1u;
        uint32_t gs_opts[3] = { 32u, 64u, 128u };
        p.pad0 = (m->aux1 == 4u) ? 0u : gs_opts[rng_u32(3u)];
        if (m->aux1 != 4u && p.pad0 == 128u) p.K = (1u + rng_u32(2u)) * 128u;
        c->tg[0] = 128u;
        c->grid[0] = p.max_tiles;
        c->grid[1] = (uint32_t)dfm_m4_ceil_div_u64(p.N, 64u);
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATHER_QMM_EXPERT_GLU) {
        M4GatherQmmExpertGluParams p;
        memset(&p, 0, sizeof(p));
        p.M = 1u + rng_u32(32u);
        p.K_top = 1u + rng_u32(8u);
        p.E = 1u + rng_u32(16u);
        p.N = 1u + rng_u32(96u);
        p.K = (1u + rng_u32(4u)) * 64u;
        p.is_paired = rng_u32(2u);
        p.w_rows = p.is_paired ? p.N : (p.N * 2u);
        p.gate_off = 0u;
        p.up_off = p.is_paired ? 0u : p.N;
        p.has_bias = rng_u32(2u);
        p.bm = (rng_u32(2u) == 0u) ? 16u : 32u;
        p.flags = rng_u32(8u);
        if (p.bm == 16u && (p.flags & 4u) != 0u && rng_u32(2u) == 0u) p.flags |= 8u;
        p.max_tiles = ((p.M * p.K_top) / p.bm) + p.E + 1u;
        c->tg[0] = 128u;
        c->grid[0] = p.max_tiles;
        c->grid[1] = (uint32_t)dfm_m4_ceil_div_u64(p.N, ((p.flags & 8u) != 0u) ? 64u : 32u);
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QKV_POST_EX) {
        M4QkvPostExParams p;
        memset(&p, 0, sizeof(p));
        p.B = 1u + rng_u32(2u);
        p.T = 1u + rng_u32(4u);
        p.H_kv = 1u + rng_u32(2u);
        p.H_q = p.H_kv * (1u + rng_u32(4u));
        uint32_t ds[4] = { 32u, 64u, 128u, 256u };
        p.D = ds[rng_u32(4u)];
        p.rotary_dim = (rng_u32(3u) == 0u) ? 0u : (p.D / 2u);
        p.capacity = p.T + rng_u32(16u);
        p.pos_static = rng_u32(p.capacity - p.T + 1u);
        p.flags = rng_u32(0x4000u);
        int has_gate = (p.flags & (1u << 6)) != 0u;
        p.q_head_stride = has_gate ? (p.D * 2u) : p.D;
        p.q_tok_stride = p.H_q * p.q_head_stride;
        p.k_tok_stride = p.H_kv * p.D;
        p.v_tok_stride = p.H_kv * p.D;
        p.q_eps_bits = 0x358637BDu;
        p.k_eps_bits = 0x358637BDu;
        p.log2_theta_bits = 0x41B9D3A6u;
        p.rope_scale_bits = 0x3F800000u;
        uint64_t tot = (uint64_t)p.B * p.T * (p.H_q + 2u * p.H_kv);
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(tot, 4u);
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_FLASH_DECODE_GQA || m->family == M4_FAM_FLASH_DECODE_GQA_COMBINE) {
        M4FlashDecodeGqaParams p;
        memset(&p, 0, sizeof(p));
        p.B = 1u + rng_u32(2u);
        p.H_kv = 1u + rng_u32(2u);
        p.H_q = p.H_kv * (1u + rng_u32(8u));
        p.S_q = 1u + rng_u32(4u);
        p.capacity = 4u + rng_u32(64u);
        uint32_t ds[3] = { 64u, 128u, 256u };
        p.D = ds[rng_u32(3u)];
        p.num_splits = (m->family == M4_FAM_FLASH_DECODE_GQA_COMBINE) ? (2u + rng_u32(8u)) : (1u + rng_u32(8u));
        p.flags = rng_u32(0x2000u);
        if ((p.flags & (1u << 5)) != 0u) {
            p.flags &= ~((1u << 8) | (1u << 9) | (1u << 12));
            p.sel_len = 1u + rng_u32(32u);
        }
        p.scale_bits = 0x3D800000u;
        c->tg[0] = 128u;
        if (m->family == M4_FAM_FLASH_DECODE_GQA) {
            c->grid[0] = p.B * p.H_kv * p.S_q;
            c->grid[1] = p.num_splits;
        } else {
            c->grid[0] = p.B * p.H_q * p.S_q;
            c->grid[1] = 1u;
        }
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_FLASH_PREFILL_D256) {
        M4FlashPrefillD256Params p;
        memset(&p, 0, sizeof(p));
        p.B = 1u + rng_u32(2u);
        p.H_kv = 1u + rng_u32(2u);
        p.H_q = p.H_kv * (1u + rng_u32(8u));
        p.S_q = 1u + rng_u32(32u);
        p.capacity = p.S_q + rng_u32(32u);
        p.flags = rng_u32(0x1000u);
        if ((p.flags & (1u << 5)) != 0u) {
            p.flags &= ~((1u << 8) | (1u << 9));
            p.sel_len = 1u + rng_u32(32u);
            c->grid[0] = p.S_q;
            c->grid[1] = p.B * p.H_kv;
        } else {
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.S_q, 16u);
            c->grid[1] = p.B * p.H_q;
        }
        p.scale_bits = 0x3D800000u;
        c->tg[0] = 128u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_KEY_COMPRESS_APPEND) {
        M4KeyCompressAppendParams p;
        memset(&p, 0, sizeof(p));
        p.B = 1u + rng_u32(2u);
        p.T = 1u + rng_u32(4u);
        p.D = 32u * (1u + rng_u32(4u));
        p.rotary_dim = 16u * rng_u32(3u);
        if (p.rotary_dim > p.D) p.rotary_dim = p.D;
        p.compress_ratio = 1u + rng_u32(8u);
        p.capacity = p.T + rng_u32(32u);
        p.flags = rng_u32(0x100u);
        if ((p.flags & 1u) == 0u) p.flags &= ~6u;
        if ((p.flags & 2u) == 0u) p.flags &= ~4u;
        if ((p.flags & 8u) == 0u) p.flags &= ~(16u | 128u);
        p.eps_bits = 0x358637BDu;
        p.log2_theta_bits = 0x41B9D3A6u;
        p.rope_scale_bits = 0x3F800000u;
        c->tg[0] = 32u;
        c->grid[0] = p.B * p.T;
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_BLOCK_SCORE_RELU) {
        M4BlockScoreReluParams p;
        memset(&p, 0, sizeof(p));
        p.B = 1u + rng_u32(2u);
        p.T = 1u + rng_u32(4u);
        p.H_idx = 1u + rng_u32(4u);
        p.D_idx = 32u * (1u + rng_u32(4u));
        p.rotary_dim = 16u * rng_u32(3u);
        if (p.rotary_dim > p.D_idx) p.rotary_dim = p.D_idx;
        p.compress_ratio = 1u + rng_u32(8u);
        p.block_topk = 1u + rng_u32(16u);
        p.budget = p.block_topk * p.compress_ratio;
        p.capacity = p.compress_ratio * (2u + rng_u32(32u));
        p.max_blocks = p.capacity / p.compress_ratio;
        p.flags = rng_u32(0x80u);
        if ((p.flags & 1u) == 0u) p.flags &= ~6u;
        if ((p.flags & 2u) == 0u) p.flags &= ~4u;
        if ((p.flags & 8u) == 0u) p.flags &= ~16u;
        p.eps_bits = 0x358637BDu;
        p.log2_theta_bits = 0x41B9D3A6u;
        p.rope_scale_bits = 0x3F800000u;
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.max_blocks, 32u);
        c->grid[1] = p.B * p.T;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_TOPK_SELECT_LARGE_F32) {
        M4TopkSelectLargeParams p;
        memset(&p, 0, sizeof(p));
        p.B = 1u + rng_u32(2u);
        p.T = 1u + rng_u32(4u);
        p.compress_ratio = 1u + rng_u32(8u);
        p.block_topk = 1u + rng_u32(16u);
        p.budget = p.block_topk * p.compress_ratio;
        p.capacity = p.compress_ratio * (2u + rng_u32(32u));
        p.max_blocks = p.capacity / p.compress_ratio;
        p.flags = rng_u32(4u);
        if ((p.flags & 1u) == 0u) p.flags &= ~2u;
        c->tg[0] = 256u;
        c->grid[0] = p.B * p.T;
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QMM_W4_GEMV_SHORTK8_GMIX) {
        M4QmmShortkGmixParams p;
        memset(&p, 0, sizeof(p));
        p.N_out = 1u + rng_u32(128u);
        p.K = (1u + rng_u32(4u)) * 64u;
        p.G = 1u + rng_u32(8u);
        p.x_off = rng_u32(16u);
        p.has_bias = rng_u32(2u);
        p.flags = rng_u32(8u);
        p.pro_div_bits = (p.flags & 1u) ? 0x40800000u : 0u;
        p.out_div_bits = (p.flags & 2u) ? 0x40800000u : 0u;
        uint64_t cpt = (p.G == 4u) ? 4u : 16u;
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N_out, cpt);
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QMM_NAX_GMIX) {
        M4QmmNaxGmixParams p;
        memset(&p, 0, sizeof(p));
        p.M = 1u + rng_u32(96u);
        p.D = 1u + rng_u32(192u);
        p.K = (1u + rng_u32(4u)) * 64u;
        p.G = 1u + rng_u32(8u);
        p.has_bias = rng_u32(2u);
        p.flags = rng_u32(4u);
        p.out_div_bits = (p.flags & 2u) ? 0x40800000u : 0u;
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.D, 64u);
        c->grid[1] = (uint32_t)dfm_m4_ceil_div_u64(p.M, 32u);
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATED_GROUP_MEAN) {
        M4GatedGroupMeanParams p;
        memset(&p, 0, sizeof(p));
        p.M = 1u + rng_u32(8u);
        p.G = 1u + rng_u32(8u);
        p.D = 1u + rng_u32(128u);
        p.flags = rng_u32(4u);
        p.out_div_bits = (p.flags & 2u) ? 0x40800000u : 0u;
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(dfm_m4_ceil_div_u64(p.D, 4u), 128u);
        c->grid[1] = p.M;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_BCAST_GATED_ADD) {
        M4BcastGatedAddParams p;
        memset(&p, 0, sizeof(p));
        p.M = 1u + rng_u32(8u);
        p.G = 1u + rng_u32(8u);
        p.D = 1u + rng_u32(128u);
        p.s_off = rng_u32(16u);
        p.s_stride = p.s_off + p.G + rng_u32(8u);
        p.act_mode = rng_u32(2u);
        p.scale_div_bits = p.act_mode ? 0x40800000u : 0u;
        p.scale_mul_bits = p.act_mode ? 0x40000000u : 0u;
        p.flags = rng_u32(2u);
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(dfm_m4_ceil_div_u64(p.D, 4u), 128u);
        c->grid[1] = p.M;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QMM_W4_STAGED64_PART) {
        M4QmmParams p;
        memset(&p, 0, sizeof(p));
        p.M = 1u + rng_u32(128u);
        p.N = 1u + rng_u32(260u);
        p.K = (2u + rng_u32(8u)) * 64u;
        p.group_size = 64u;
        p.has_bias = 1u;
        p.epilogue = 0u;
        p.pad0 = 2u + rng_u32(7u);
        c->tg[0] = 32u; c->tg[1] = 4u; c->tg[2] = 1u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, 64u);
        c->grid[1] = (uint32_t)dfm_m4_ceil_div_u64(p.M, 64u);
        c->grid[2] = p.pad0;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GEMM_SPLITK_PART) {
        M4GemmParams p;
        memset(&p, 0, sizeof(p));
        p.M = 1u + rng_u32(128u);
        p.N = 1u + rng_u32(256u);
        p.K = 1u + rng_u32(512u);
        p.epilogue = 2u + rng_u32(7u);
        p.batch_count = 1u;
        c->tg[0] = 128u; c->tg[1] = 1u; c->tg[2] = 1u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, m->aux1);
        c->grid[1] = (uint32_t)dfm_m4_ceil_div_u64(p.M, m->aux0);
        c->grid[2] = p.epilogue;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GDN_PRECOMPUTE) {
        M4GatedDeltaParams p;
        memset(&p, 0, sizeof(p));
        p.b = 1u + rng_u32(2u);
        p.t = 16u + rng_u32(48u);
        p.hk = 1u + rng_u32(2u);
        p.hv = p.hk * (1u + rng_u32(2u));
        p.dk = 128u;
        p.dv = (1u + rng_u32(4u)) * 16u;
        p.flags = 1u | 2u | 4u | 16u;
        p.qk_rms_eps_bits = 0x320637BDu;
        p.q_scale_bits = 0x3C000000u;
        p.k_scale_bits = 0x3DB504F3u;
        c->tg[0] = 128u; c->tg[1] = 1u; c->tg[2] = 1u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.t, 16u);
        c->grid[1] = p.b * p.hk;
        c->grid[2] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GDN_SCAN) {
        M4GatedDeltaParams p;
        memset(&p, 0, sizeof(p));
        p.b = 1u + rng_u32(2u);
        p.t = 16u + rng_u32(48u);
        p.hk = 1u + rng_u32(2u);
        p.hv = p.hk * (1u + rng_u32(2u));
        p.dk = 128u;
        p.dv = (1u + rng_u32(4u)) * 16u;
        c->tg[0] = 64u; c->tg[1] = 1u; c->tg[2] = 1u;
        c->grid[0] = p.dv / 16u;
        c->grid[1] = p.b * p.hv;
        c->grid[2] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_SPLITK_REDUCE) {
        M4SplitkReduceParams p;
        memset(&p, 0, sizeof(p));
        p.total_elems = 1u + rng_u32(512u);
        p.split_k = 2u + rng_u32(7u);
        p.epilogue = m->is_inplace ? 2u : rng_u32(2u);
        c->tg[0] = 256u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(dfm_m4_ceil_div_u64(p.total_elems, 4u), 256u);
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_BCAST_GATED_ADD_RMS_NORM) {
        M4BcastGatedAddRmsNormParams p;
        memset(&p, 0, sizeof(p));
        p.M = 1u + rng_u32(4u);
        p.G = 1u + rng_u32(8u);
        p.D = 1u + rng_u32(128u);
        p.s_off = rng_u32(16u);
        p.s_stride = p.s_off + p.G + rng_u32(8u);
        p.act_mode = rng_u32(2u);
        p.scale_div_bits = p.act_mode ? 0x40800000u : 0u;
        p.scale_mul_bits = p.act_mode ? 0x40000000u : 0u;
        uint32_t has_g = rng_u32(2u);
        p.gamma_groups = has_g ? (rng_u32(2u) ? 1u : p.G) : 0u;
        p.eps_bits = 0x358637BDu;
        p.denom_bits = 0x42800000u;
        p.gamma_shift_bits = 0u;
        p.flags = rng_u32(2u) | (has_g << 1) | (rng_u32(4u) << 2);
        c->tg[0] = 256u;
        c->grid[0] = p.M * p.G;
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATED_DELTA_STEP_NORM) {
        M4GatedDeltaNormParams p;
        memset(&p, 0, sizeof(p));
        p.b = 1u + rng_u32(2u);
        p.hk = 1u + rng_u32(2u);
        p.hv = p.hk * (1u + rng_u32(2u));
        p.dk = 32u * (1u + rng_u32(4u));
        p.dv = 1u + rng_u32(128u);
        p.gd_flags = rng_u32(32u);
        if ((p.gd_flags & 4u) && (p.gd_flags & 8u)) p.gd_flags &= ~8u;
        if (!(p.gd_flags & 2u)) p.gd_flags &= ~16u;
        if (p.gd_flags & 1u) {
            p.qk_rms_eps_bits = 0x320637BDu; p.q_scale_bits = 0x3C000000u; p.k_scale_bits = 0x3DB50000u;
        }
        uint32_t has_g = rng_u32(2u);
        p.gate_act = rng_u32(4u);
        p.gamma_groups = has_g ? (rng_u32(2u) ? 1u : p.hv) : 0u;
        p.norm_flags = (has_g ? (1u | (rng_u32(4u) << 1)) : 0u) | ((p.gate_act != 0u) ? (rng_u32(2u) << 3) : 0u);
        p.norm_eps_bits = 0x358637BDu;
        p.norm_denom_bits = 0x42800000u;
        c->tg[0] = (p.dv >= 64u) ? 256u : 128u;
        c->grid[0] = 1u;
        c->grid[1] = p.b * p.hv;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QMM_W4_GEMV_G64_NARROW) {
        M4QmmParams p;
        memset(&p, 0, sizeof(p));
        p.M = 1u; p.N = 1u + rng_u32(32u); p.K = 256u * (1u + rng_u32(4u));
        p.group_size = 64u; p.has_bias = rng_u32(2u); p.epilogue = 0u;
        c->tg[0] = 256u; c->grid[0] = p.N; c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QMM_W4_GEMV_G64_SWIGLU_AUX) {
        M4QmmSwigluAuxParams p;
        memset(&p, 0, sizeof(p));
        p.N_main = 1u + rng_u32(16u);
        p.N_aux = 1u + rng_u32(16u);
        p.K = 64u * (1u + rng_u32(4u));
        p.w_rows = 2u * p.N_main;
        p.gate_off = 0u; p.up_off = p.N_main;
        p.flags = rng_u32(8u);
        c->tg[0] = 128u; c->grid[0] = p.N_main + p.N_aux; c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_KV_COMPACT_PATH) {
        M4KvCompactPathParams p;
        memset(&p, 0, sizeof(p));
        p.B = 1u + rng_u32(2u);
        p.H_kv = 1u + rng_u32(4u);
        p.capacity = 16u + rng_u32(32u);
        p.D = 1u + rng_u32(256u);
        p.max_tree = 1u + rng_u32(32u);
        p.pos_static = rng_u32(p.capacity);
        p.accept_static = rng_u32(p.max_tree + 1u);
        p.flags = rng_u32(256u);
        if (!(p.flags & (1u << 2))) p.flags &= ~(1u << 3);
        if (!(p.flags & (1u << 4))) p.flags &= ~(1u << 5);
        if ((p.flags & (1u << 6)) && (p.flags & (1u << 7))) p.flags &= ~(1u << 7);
        int has_v = (p.flags & (1u << 1)) != 0u;
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.D, 128u);
        c->grid[1] = p.B * p.H_kv * (has_v ? 2u : 1u);
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATED_DELTA_VERIFY_TREE) {
        M4GatedDeltaVerifyTreeParams p;
        memset(&p, 0, sizeof(p));
        uint32_t dks[3] = { 32u, 64u, 128u };
        p.b = 1u + rng_u32(2u);
        p.m = 1u + rng_u32(16u);
        p.hk = 1u + rng_u32(2u);
        p.hv = p.hk * (1u + rng_u32(2u));
        p.dk = dks[rng_u32(3u)];
        p.dv = 1u + rng_u32(32u);
        p.flags = rng_u32(32u);
        if ((p.flags & 4u) && (p.flags & 8u)) p.flags &= ~8u;
        if (!(p.flags & 2u)) p.flags &= ~16u;
        if (p.flags & 1u) {
            p.qk_rms_eps_bits = 0x358637BDu;
            p.q_scale_bits = 0x3C000000u;
            p.k_scale_bits = 0x3DB50000u;
        }
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.dv, (p.dk == 128u && p.m <= 16u) ? 32u : 4u);
        c->grid[1] = p.b * p.hv;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GATED_DELTA_COMMIT_PATH) {
        M4GatedDeltaCommitPathParams p;
        memset(&p, 0, sizeof(p));
        uint32_t dks[3] = { 32u, 64u, 128u };
        p.b = 1u + rng_u32(2u);
        p.m = 1u + rng_u32(16u);
        p.hk = 1u + rng_u32(2u);
        p.hv = p.hk * (1u + rng_u32(2u));
        p.dk = dks[rng_u32(3u)];
        p.dv = 1u + rng_u32(32u);
        p.max_accept = 1u + rng_u32(16u);
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.dv, 4u);
        c->grid[1] = p.b * p.hv;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QMM_MXFP4_GEMV ||
               m->family == M4_FAM_QMM_MXFP4_NAX ||
               m->family == M4_FAM_QMM_MXFP4_HW_F16) {
        M4QmmParams p;
        memset(&p, 0, sizeof(p));
        p.M = (m->family == M4_FAM_QMM_MXFP4_GEMV) ? (1u + rng_u32(8u)) : (1u + rng_u32(96u));
        p.N = 1u + rng_u32(96u);
        p.K = (1u + rng_u32(4u)) * 32u;
        p.group_size = 32u;
        p.has_bias = 0u;
        p.epilogue = (c->kernel_inplace != 0xFFFFu) ? 1u : rng_u32(2u);
        c->tg[0] = 128u;
        if (m->family == M4_FAM_QMM_MXFP4_GEMV) {
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, 4u);
            c->grid[1] = 1u;
        } else {
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, m->aux1);
            c->grid[1] = (uint32_t)dfm_m4_ceil_div_u64(p.M, m->aux0);
        }
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QUANT_DEQUANT_MXFP4) {
        M4QuantDequantParams p;
        memset(&p, 0, sizeof(p));
        p.rows = 1u + rng_u32(32u);
        p.k_in = (1u + rng_u32(4u)) * 32u;
        p.bits = 4u;
        p.group_size = 32u;
        p.has_bias = 0u;
        c->tg[0] = 256u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64((uint64_t)p.rows * (p.k_in / 16u), 256u);
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_HADAMARD32) {
        M4Hadamard32Params p;
        memset(&p, 0, sizeof(p));
        p.num_blocks = 1u + rng_u32(64u);
        c->tg[0] = 128u;
        c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.num_blocks, 4u);
        c->grid[1] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_GEMM_V2_FP8 ||
               m->family == M4_FAM_GEMM_V2_INT8 ||
               m->family == M4_FAM_QMM_INT8_SUBBYTE ||
               m->family == M4_FAM_GEMM_V2_FP8_PERSIST) {
        M4GemmV2Params p;
        memset(&p, 0, sizeof(p));
        p.M = 16u + rng_u32(96u);
        p.N = (m->aux1 == 0u) ? ((1u + rng_u32(4u)) * 32u) : (1u + rng_u32(96u));
        p.K = (1u + rng_u32(4u)) * 32u;
        p.out_dtype = (m->family == M4_FAM_GEMM_V2_FP8 || m->family == M4_FAM_GEMM_V2_FP8_PERSIST)
            ? rng_u32(3u) : 3u;
        p.epilogue = (m->family == M4_FAM_GEMM_V2_FP8_PERSIST)
            ? 0u : ((c->kernel_inplace != 0xFFFFu) ? 1u : rng_u32(2u));
        p.batch_count = 1u + rng_u32(2u);
        p.a_batch_stride = p.M * p.K;
        if (m->family == M4_FAM_QMM_INT8_SUBBYTE) {
            uint32_t k_div = (m->aux1 == 4u) ? 2u : 4u;
            p.b_batch_stride = (p.N * (p.K / k_div) + 15u) & ~15u;
        } else {
            p.b_batch_stride = p.K * p.N;
        }
        p.out_batch_stride = p.M * p.N;
        c->tg[0] = 128u;
        if (m->family == M4_FAM_GEMM_V2_FP8_PERSIST) {
            p.persist_tgs = 1u + rng_u32(96u);
            c->grid[0] = p.persist_tgs;
            c->grid[1] = 1u;
            c->grid[2] = 1u;
        } else {
            p.persist_tgs = 0u;
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, 64u);
            c->grid[1] = (uint32_t)dfm_m4_ceil_div_u64(p.M, 64u);
            c->grid[2] = p.batch_count;
        }
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_PREFAULT_PAGES) {
        M4PrefaultPagesParams p;
        memset(&p, 0, sizeof(p));
        p.num_pages = 1u + rng_u32(8u);
        c->tg[0] = 32u * (1u + rng_u32(8u));
        c->grid[0] = 1u + rng_u32(8u);
        c->grid[1] = 1u;
        c->grid[2] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_QMM_TO_Q2_G64_MSE ||
               m->family == M4_FAM_Q2_G64_PASS1_TOP2 ||
               m->family == M4_FAM_Q2_PASS2_RERANK) {
        M4Q2ShortlistParams p;
        memset(&p, 0, sizeof(p));
        p.N = 1u + rng_u32(256u);
        p.K = (1u + rng_u32(4u)) * 64u;
        if (m->family == M4_FAM_QMM_TO_Q2_G64_MSE) {
            c->tg[0] = 64u;
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, 2u);
        } else if (m->family == M4_FAM_Q2_G64_PASS1_TOP2) {
            p.rows_per_sg = 1u + rng_u32(64u);
            c->tg[0] = 128u;
            c->grid[0] = (uint32_t)dfm_m4_ceil_div_u64(p.N, (uint64_t)p.rows_per_sg * 4u);
            p.num_cands = c->grid[0] * 8u;
        } else {
            p.top_k = 1u + rng_u32(128u);
            p.num_cands = 8u * (1u + rng_u32(16u));
            p.flags = rng_u32(4u);
            c->tg[0] = 256u;
            c->grid[0] = 1u;
        }
        c->grid[1] = 1u;
        c->grid[2] = 1u;
        memcpy(c->params, &p, sizeof(p));
    } else if (m->family == M4_FAM_TOP_K_RADIX_ZERO ||
               m->family == M4_FAM_TOP_K_RADIX_HIST ||
               m->family == M4_FAM_TOP_K_RADIX_COMPACT ||
               m->family == M4_FAM_TOP_K_RADIX_SORT) {
        M4TopKRadixParams p;
        memset(&p, 0, sizeof(p));
        p.rows = 1u + rng_u32(2u);
        p.k = 1u + rng_u32(64u);
        p.cols = p.k + rng_u32(2048u);
        p.splits = 1u + rng_u32(64u);
        p.in_dtype = rng_u32(3u);
        p.norm_mode = rng_u32(3u);
        p.val_dtype = rng_u32(3u);
        p.idx_dtype = rng_u32(2u);
        uint32_t min_cap = p.splits * p.k;
        if (min_cap < 512u) min_cap = 512u;
        p.cand_cap = min_cap + rng_u32(4096u - min_cap + 1u);
        c->tg[0] = 256u;
        c->tg[1] = 1u;
        c->tg[2] = 1u;
        if (m->family == M4_FAM_TOP_K_RADIX_ZERO) {
            c->grid[0] = p.rows * 8u;
            c->grid[1] = 1u;
        } else if (m->family == M4_FAM_TOP_K_RADIX_HIST ||
                   m->family == M4_FAM_TOP_K_RADIX_COMPACT) {
            c->grid[0] = p.splits;
            c->grid[1] = p.rows;
        } else {
            c->grid[0] = p.rows;
            c->grid[1] = 1u;
        }
        c->grid[2] = 1u;
        for (uint8_t a = 0; a < m->nargs; a++) {
            if (c->args[a].space != DFM_M4_SPACE_NULL) {
                c->args[a].length = (uint64_t)(64u + rng_u32(24576u));
            }
        }
        memcpy(c->params, &p, sizeof(p));
    }
}

static DfmM4JitKernelDesc gen_random_valid_jit_desc(uint32_t seed_tag) {
    static const uint8_t ebs[4] = { 1u, 2u, 4u, 8u };
    uint8_t eb = ebs[rng_u32(4u)];
    uint8_t ndyn = (uint8_t)rng_u32(3u);
    uint8_t dw[2] = { 0u, 1u };
    uint8_t plen = (uint8_t)((2u + rng_u32(4u)) * 4u);
    uint64_t ce = 1u + (uint64_t)rng_u32(8u);
    uint16_t flags = (uint16_t)(DFM_M4_JIT_F_GRID_STRIDE | (rng_u32(2u) ? DFM_M4_JIT_F_IDX32 : 0u));
    DfmM4JitKernelDesc d = make_jit_binary_desc(ce, eb, ndyn, dw, plen, flags, seed_tag | 1u, (int)rng_u32(2u));
    if (rng_u32(2u) == 0u) {
        d.tg_multiple = 32u;
        d.tg_max = (uint16_t)(32u * (1u + rng_u32(16u)));
    }
    return d;
}

static void test_fuzz_malformed_pod_20000(void) {
    enum { FUZZ_ITERS = 20000 };
    uint8_t plan_buf[sizeof(DfmM4PlanHdr) + 8u * sizeof(DfmM4Cmd)];
    DfmM4BufBinding ins[16];
    DfmM4BufBinding outs[8];
    DfmM4BufBinding scr;
    DfmM4JitKernelDesc jit_descs[4];
    DfmM4JitView jit_views[4];
    DfmM4Ctx ctx;
    uint32_t ok_cnt = 0u, bounds_cnt = 0u, unsup_cnt = 0u, enc_cnt = 0u;
    uint32_t jit_ok_cnt = 0u, desc_reject_cnt = 0u, m3_ext_seq = 0u;
    uint32_t radix_mode2_hits[4] = { 0u, 0u, 0u, 0u };
    uint32_t ok_by_kid[DFM_M4_KERNEL_COUNT];
    memset(ok_by_kid, 0, sizeof(ok_by_kid));

    /* Verify structured radix Top-K fuzz seeds pass deep parameter validation for all 4 families. */
    {
        static const uint16_t radix_kids[4] = {
            DFM_M4_K_TOP_K_RADIX_ZERO,
            DFM_M4_K_TOP_K_RADIX_HIST,
            DFM_M4_K_TOP_K_RADIX_COMPACT,
            DFM_M4_K_TOP_K_RADIX_SORT
        };
        init_fake_ctx(&ctx);
        for (uint32_t ri = 0u; ri < 4u; ri++) {
            M4KernelMeta rm = dfm_m4_kernel_meta(radix_kids[ri]);
            for (uint32_t trial = 0u; trial < 8u; trial++) {
                DfmM4Cmd rc_cmd;
                memset(&rc_cmd, 0, sizeof(rc_cmd));
                rc_cmd.kernel_id = radix_kids[ri];
                populate_family_params(&rc_cmd, &rm);
                CHECK(rc_cmd.tg[0] == 256u && rc_cmd.tg[1] == 1u && rc_cmd.tg[2] == 1u);
                DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
                memset(rargs, 0, sizeof(rargs));
                for (uint8_t a = 0u; a < rm.nargs; a++) {
                    rargs[a].mtl_buf = &g_fake_buf_objs[a];
                    rargs[a].abs_offset = 0u;
                    rargs[a].rel_offset = 0u;
                    rargs[a].length = 131072u;
                    rargs[a].is_null = 0u;
                    rargs[a].slot = a;
                    rargs[a].space = ((rm.write_mask & (uint16_t)(1u << a)) != 0u)
                        ? DFM_M4_SPACE_OUT : DFM_M4_SPACE_IN;
                    rargs[a].flags = ((rm.write_mask & (uint16_t)(1u << a)) != 0u)
                        ? (uint8_t)(DFM_M4_ARG_READ | DFM_M4_ARG_WRITE) : DFM_M4_ARG_READ;
                }
                uint16_t eff_r = 0u, eff_w = 0u, full_w = 0u;
                uint64_t rbytes[DFM_M4_MAX_ARGS], wbytes[DFM_M4_MAX_ARGS];
                CHECK(dfm_m4_validate_kernel_params(
                    &ctx, &rm, &rc_cmd, 256u, rargs, &eff_r, &eff_w, &full_w, rbytes, wbytes
                ) == DFM_M4_OK);
            }
        }
    }

    for (uint32_t it = 0; it < FUZZ_ITERS; it++) {
        init_fake_ctx(&ctx);
        /* Occasionally disable a random PSO or tighten max_tg_threads */
        if (rng_u32(8u) == 0u) {
            ctx.psos[rng_u32(DFM_M4_KERNEL_COUNT)] = NULL;
        }
        if (rng_u32(8u) == 0u) {
            uint32_t k_idx = rng_u32(DFM_M4_KERNEL_COUNT);
            uint32_t tg_lim = rng_u32(512u);
            ctx.max_tg_threads[k_idx] = tg_lim;
        }

        uint32_t num_in = rng_u32(8u);
        uint32_t num_out = rng_u32(6u);
        for (uint32_t i = 0; i < num_in; i++) {
            uint32_t obj = rng_u32(12u);
            uint64_t cap = (rng_u32(10u) == 0u) ? 0u : (uint64_t)(64u + rng_u32(65536u));
            uint64_t boff = (cap > 0u && rng_u32(3u) == 0u) ? (uint64_t)(rng_u32(64u) * 8u) : 0u;
            uint64_t len = (rng_u32(12u) == 0u) ? 0u : (uint64_t)(rng_u32(32768u));
            ins[i] = make_binding(obj, boff, len, cap);
            if (rng_u32(16u) == 0u) ins[i].mtl_buf = NULL;
            if (rng_u32(16u) == 0u) ins[i].supported = 0u;
        }
        for (uint32_t j = 0; j < num_out; j++) {
            /* Sometimes donate from an input binding to exercise aliasing & liveness */
            if (num_in > 0u && rng_u32(3u) == 0u) {
                outs[j] = ins[rng_u32(num_in)];
            } else {
                uint32_t obj = 12u + rng_u32(12u);
                uint64_t cap = (rng_u32(10u) == 0u) ? 0u : (uint64_t)(64u + rng_u32(65536u));
                uint64_t boff = (cap > 0u && rng_u32(3u) == 0u) ? (uint64_t)(rng_u32(64u) * 8u) : 0u;
                uint64_t len = (rng_u32(12u) == 0u) ? 0u : (uint64_t)(rng_u32(32768u));
                outs[j] = make_binding(obj, boff, len, cap);
                if (rng_u32(16u) == 0u) outs[j].mtl_buf = NULL;
                if (rng_u32(16u) == 0u) outs[j].supported = 0u;
            }
        }
        scr = make_binding(30u, 0u, (uint64_t)rng_u32(65536u), 65536u);
        if (rng_u32(10u) == 0u) scr.supported = 0u;
        const DfmM4BufBinding *scr_ptr = (rng_u32(6u) == 0u) ? NULL : &scr;

        uint32_t num_jit = 0u;
        const DfmM4JitView *jit_ptr = NULL;
        uint32_t mode = it % 6u;
        size_t plen = 0u;

        if (mode == 0u) {
            /* Pure random bytes & arbitrary plan_len */
            plen = (size_t)rng_u32((uint32_t)sizeof(plan_buf));
            fill_random_bytes(plan_buf, plen);
        } else if (mode == 1u) {
            /* Valid header framing, completely random command payloads */
            uint32_t ncmd = rng_u32(6u);
            DfmM4Cmd cmds[6];
            fill_random_bytes((uint8_t *)cmds, sizeof(cmds));
            for (uint32_t c = 0; c < ncmd; c++) {
                if (rng_u32(2u) == 0u) cmds[c].kernel_id = (uint16_t)rng_u32(DFM_M4_KERNEL_COUNT + 5u);
                if (rng_u32(2u) == 0u) cmds[c].reserved = 0u;
            }
            uint64_t sb = (rng_u32(2u) == 0u) ? 0u : (uint64_t)rng_u32(32768u);
            plen = pack_plan(plan_buf, sizeof(plan_buf), cmds, ncmd, sb, rng_u32(4u));
        } else if (mode == 2u) {
            /* Family-structured commands spanning all built-in opcodes + random mutations */
            uint32_t ncmd = 1u + rng_u32(5u);
            DfmM4Cmd cmds[5];
            memset(cmds, 0, sizeof(cmds));
            for (uint32_t c = 0; c < ncmd; c++) {
                uint16_t kid = (uint16_t)rng_u32(DFM_M4_KERNEL_COUNT);
                M4KernelMeta m = dfm_m4_kernel_meta(kid);
                cmds[c].kernel_id = kid;
                populate_family_params(&cmds[c], &m);
                if (kid >= DFM_M4_K_TOP_K_RADIX_ZERO && kid <= DFM_M4_K_TOP_K_RADIX_SORT) {
                    radix_mode2_hits[kid - DFM_M4_K_TOP_K_RADIX_ZERO]++;
                }
            }
            uint64_t sb = (rng_u32(2u) == 0u) ? 0u : (uint64_t)rng_u32(32768u);
            plen = pack_plan(plan_buf, sizeof(plan_buf), cmds, ncmd, sb, rng_u32(2u));
            /* Apply 0..3 random byte flips inside command payloads */
            uint32_t flips = rng_u32(4u);
            for (uint32_t f = 0; f < flips && plen > sizeof(DfmM4PlanHdr); f++) {
                size_t pos = sizeof(DfmM4PlanHdr) + (size_t)rng_u32((uint32_t)(plen - sizeof(DfmM4PlanHdr)));
                plan_buf[pos] ^= (uint8_t)(1u << rng_u32(8u));
            }
        } else if (mode == 3u) {
            /* Mutated valid 1-3 command built-in plans covering legacy AND all extended opcodes 111..198 */
            DfmM4Cmd cmds[3];
            uint32_t ncmd = 1u;
            uint64_t plan_scr_bytes = 0u;
            uint32_t m3_idx = it / 6u;
            if (m3_idx % 4u != 0u) {
                uint16_t ext_kid = (uint16_t)(111u + (m3_ext_seq++ % (DFM_M4_KERNEL_COUNT - 111u)));
                build_valid_plan_for_kid(
                    ext_kid, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &plan_scr_bytes
                );
            } else {
                uint32_t pick = rng_u32(4u);
                if (pick == 0u) {
                    cmds[0] = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, DFM_M4_K_RMS_NORM_BF16_INPLACE);
                    ins[0] = make_binding(0u, 0u, 512u, 4096u);
                    outs[0] = (rng_u32(2u) == 0u) ? ins[0] : make_binding(10u, 0u, 512u, 4096u);
                    num_in = 1u; num_out = 1u;
                } else if (pick == 1u) {
                    cmds[0] = make_elem_binary_cmd(128u, rng_u32(7u), DFM_M4_K_ELEM_BINARY_BF16, DFM_M4_K_ELEM_BINARY_BF16_INPLACE);
                    ins[0] = make_binding(0u, 0u, 256u, 4096u);
                    ins[1] = make_binding(1u, 0u, 256u, 4096u);
                    outs[0] = (rng_u32(2u) == 0u) ? ins[1] : make_binding(10u, 0u, 256u, 4096u);
                    num_in = 2u; num_out = 1u;
                } else if (pick == 2u) {
                    cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 0u, 256u, 0);
                    cmds[1] = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, 256u, 0);
                    ins[0] = make_binding(0u, 0u, 256u, 4096u);
                    outs[0] = make_binding(10u, 0u, 256u, 4096u);
                    scr = make_binding(30u, 0u, 1024u, 4096u);
                    scr_ptr = &scr;
                    plan_scr_bytes = 512u;
                    num_in = 1u; num_out = 1u;
                    ncmd = 2u;
                } else {
                    cmds[0] = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_BF16, DFM_M4_K_QMM_W4_GEMV_BF16_INPLACE,
                                           1u, 64u, 128u, 64u, 1u, rng_u32(3u));
                    ins[0] = make_binding(0u, 0u, 256u, 4096u);
                    ins[1] = make_binding(1u, 0u, 4096u, 8192u);
                    ins[2] = make_binding(2u, 0u, 256u, 4096u);
                    ins[3] = make_binding(3u, 0u, 256u, 4096u);
                    ins[4] = make_binding(4u, 0u, 128u, 4096u);
                    outs[0] = (rng_u32(2u) == 0u) ? ins[4] : make_binding(10u, 0u, 128u, 4096u);
                    num_in = 5u; num_out = 1u;
                }
            }
            plen = pack_plan(plan_buf, sizeof(plan_buf), cmds, ncmd, plan_scr_bytes, 0u);
            if (rng_u32(2u) == 0u) {
                /* Mutate 1-2 random bytes in the otherwise valid plan */
                uint32_t flips = 1u + rng_u32(2u);
                for (uint32_t f = 0; f < flips; f++) {
                    size_t pos = (size_t)rng_u32((uint32_t)plen);
                    plan_buf[pos] ^= (uint8_t)(1u << rng_u32(8u));
                }
            }
        } else if (mode == 4u) {
            /* Mixed built-in + JIT plans with dynamic footprints, scratch handoffs, donations & mutations */
            uint8_t dw0[1] = { 0u };
            uint32_t elems = 32u * (1u + rng_u32(8u));
            uint64_t nbytes = (uint64_t)elems * 4u;
            jit_descs[0] = make_jit_binary_desc(
                1u, 4u, 1u, dw0, 8u, DFM_M4_JIT_F_GRID_STRIDE | DFM_M4_JIT_F_IDX32,
                (uint32_t)(0x90000001u + it), 1
            );
            jit_descs[1] = make_jit_binary_desc(
                1u, 4u, 1u, dw0, 8u, DFM_M4_JIT_F_GRID_STRIDE,
                (uint32_t)(0x70000001u + it), 0
            );
            jit_views[0].desc = &jit_descs[0];
            jit_views[0].pso = &g_fake_jit_pso_objs[0];
            jit_views[0].pso_inplace = (rng_u32(4u) == 0u) ? NULL : &g_fake_jit_pso_inpl_objs[0];
            jit_views[0].max_tg = 256u;
            jit_views[0].max_tg_inplace = 256u;
            jit_views[1].desc = &jit_descs[1];
            jit_views[1].pso = &g_fake_jit_pso_objs[1];
            jit_views[1].pso_inplace = NULL;
            jit_views[1].max_tg = 256u;
            jit_views[1].max_tg_inplace = 0u;
            num_jit = 2u;
            jit_ptr = jit_views;

            ins[0] = make_binding(0u, 0u, nbytes, 8192u);
            ins[1] = make_binding(1u, 0u, nbytes, 8192u);
            outs[0] = (rng_u32(3u) == 0u) ? ins[0] : make_binding(10u, 0u, nbytes, 8192u);
            num_in = 2u; num_out = 1u;
            scr = make_binding(30u, 0u, 4096u, 8192u);
            scr_ptr = &scr;

            DfmM4Cmd cmds[2];
            uint32_t ncmd = 2u;
            if (rng_u32(2u) == 0u) {
                cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 0u, nbytes, 0);
                cmds[1] = make_jit_binary_cmd(0u, &jit_descs[0], elems, nbytes, 0);
                cmds[1].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, nbytes);
                plen = pack_plan(plan_buf, sizeof(plan_buf), cmds, ncmd, nbytes, 0u);
            } else {
                ncmd = 1u;
                cmds[0] = make_jit_binary_cmd(0u, &jit_descs[0], elems, nbytes, 1);
                plen = pack_plan(plan_buf, sizeof(plan_buf), cmds, ncmd, 0u, 0u);
            }
            if (rng_u32(3u) == 0u) {
                uint32_t flips = 1u + rng_u32(2u);
                for (uint32_t f = 0; f < flips; f++) {
                    size_t pos = (size_t)rng_u32((uint32_t)plen);
                    plan_buf[pos] ^= (uint8_t)(1u << rng_u32(8u));
                }
            }
        } else {
            /* Mode 5: Descriptor bit-flips tested both directly in audit and inside plan validation */
            jit_descs[0] = gen_random_valid_jit_desc((uint32_t)(0x40000001u + it));
            CHECK(dfm_m4_jit_desc_audit(&jit_descs[0]) == DFM_M4_OK);

            uint32_t n_flips = rng_u32(4u);
            uint8_t *raw_d = (uint8_t *)&jit_descs[0];
            for (uint32_t f = 0; f < n_flips; f++) {
                size_t pos = (size_t)rng_u32((uint32_t)sizeof(DfmM4JitKernelDesc));
                raw_d[pos] ^= (uint8_t)(1u << rng_u32(8u));
            }
            int32_t arc = dfm_m4_jit_desc_audit(&jit_descs[0]);
            CHECK(arc == DFM_M4_OK || arc == DFM_M4_E_BOUNDS);
            if (arc != DFM_M4_OK) desc_reject_cnt++;

            jit_views[0].desc = &jit_descs[0];
            jit_views[0].pso = &g_fake_jit_pso_objs[0];
            jit_views[0].pso_inplace = &g_fake_jit_pso_inpl_objs[0];
            jit_views[0].max_tg = 256u;
            jit_views[0].max_tg_inplace = 256u;
            num_jit = 1u;
            jit_ptr = jit_views;

            uint64_t nbytes = 4096u;
            ins[0] = make_binding(0u, 0u, nbytes, 8192u);
            ins[1] = make_binding(1u, 0u, nbytes, 8192u);
            outs[0] = make_binding(10u, 0u, nbytes, 8192u);
            num_in = 2u; num_out = 1u;
            DfmM4Cmd c = make_jit_binary_cmd(0u, &jit_descs[0], 4u, nbytes, 0);
            uint32_t d1 = 4u;
            memcpy(c.params + 4u, &d1, 4u);
            plen = pack_plan(plan_buf, sizeof(plan_buf), &c, 1u, 0u, 0u);
        }

        const DfmM4BufBinding *in_ptr = (num_in == 0u && rng_u32(2u) == 0u) ? NULL : ins;
        const DfmM4BufBinding *out_ptr = (num_out == 0u && rng_u32(2u) == 0u) ? NULL : outs;
        uint32_t active = 0u;
        DfmM4PlanHdr out_hdr;
        int has_jit = 0;
        int32_t rc = dfm_m4_validate_plan_internal(
            &ctx, plan_buf, plen, in_ptr, num_in, out_ptr, num_out, scr_ptr,
            jit_ptr, num_jit, &active, &out_hdr, &has_jit
        );
        assert_valid_rc(rc);
        if (rc == DFM_M4_OK) {
            verify_accepted_plan_oracle(
                &ctx, plan_buf, plen, in_ptr, num_in, out_ptr, num_out, scr_ptr,
                jit_ptr, num_jit, active, &out_hdr, ok_by_kid
            );
            ok_cnt++;
            if (has_jit) jit_ok_cnt++;
        } else if (rc == DFM_M4_E_BOUNDS) {
            bounds_cnt++;
        } else if (rc == DFM_M4_E_UNSUPPORTED) {
            unsup_cnt++;
        } else {
            enc_cnt++;
        }
    }

    uint32_t ext_covered = 0u;
    for (uint16_t k = 111u; k < DFM_M4_KERNEL_COUNT; k++) {
        if (ok_by_kid[k] > 0u) ext_covered++;
    }
    for (uint32_t ri = 0u; ri < 4u; ri++) {
        CHECK(radix_mode2_hits[ri] > 0u);
    }
    CHECK(ext_covered == (uint32_t)(DFM_M4_KERNEL_COUNT - 111u));
    CHECK(ok_cnt > 1000u);
    CHECK(jit_ok_cnt > 500u);
    CHECK(desc_reject_cnt > 1000u);
    CHECK(bounds_cnt > 5000u);
    CHECK(unsup_cnt > 1000u);
    printf("PASS: test_fuzz_malformed_pod_20000 (ok=%u ext_cov=%u/%u radix_m2=%u/%u/%u/%u jit_ok=%u desc_rej=%u bounds=%u unsupported=%u encode=%u)\n",
           ok_cnt, ext_covered, (uint32_t)(DFM_M4_KERNEL_COUNT - 111u),
           radix_mode2_hits[0], radix_mode2_hits[1], radix_mode2_hits[2], radix_mode2_hits[3],
           jit_ok_cnt, desc_reject_cnt, bounds_cnt, unsup_cnt, enc_cnt);
}

static void test_conv1d_and_rms_norm_ex_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 2u * sizeof(DfmM4Cmd)];

    /* 1) Causal depthwise conv1d: COPY_BYTES + CONV1D with state_rw */
    DfmM4BufBinding c_ins[5] = {
        make_binding(0u, 0u, 2u * 4u * 16u * 2u, 4096u), /* x: [2, 4, 16] bf16 = 256B */
        make_binding(1u, 0u, 16u * 4u * 2u, 4096u),      /* w: [16, 4] bf16 = 128B */
        make_binding(2u, 0u, 2u * 9u * 16u * 2u, 4096u), /* state_in: [2, 9, 16] bf16 = 576B (k=4, d=3) */
        make_binding(3u, 0u, 16u * 2u, 4096u),           /* bias: [16] bf16 = 32B */
        make_binding(4u, 0u, 2u * 4u, 4096u)             /* mask: [2, 4] u8 = 8B */
    };
    DfmM4BufBinding c_outs[2] = {
        make_binding(5u, 0u, 2u * 4u * 16u * 2u, 4096u), /* y: 256B */
        make_binding(6u, 0u, 2u * 9u * 16u * 2u, 4096u)  /* state_out: 576B */
    };
    DfmM4Cmd cmds[2];
    cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 2u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, 576u, 1);
    memset(&cmds[1], 0, sizeof(cmds[1]));
    cmds[1].kernel_id = DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_BF16;
    cmds[1].kernel_inplace = 0xFFFFu;
    cmds[1].nargs = 6u;
    cmds[1].params_len = sizeof(M4Conv1dDwParams);
    cmds[1].alias_a = 0xFFu;
    cmds[1].alias_b = 0xFFu;
    cmds[1].grid[0] = 1u; cmds[1].grid[1] = 1u; cmds[1].grid[2] = 1u;
    cmds[1].tg[0] = 256u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
    cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 256u);
    cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 128u);
    cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 32u);
    cmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 8u);
    cmds[1].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, 576u);
    cmds[1].args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 256u);
    M4Conv1dDwParams cp;
    memset(&cp, 0, sizeof(cp));
    cp.b = 2u; cp.t = 4u; cp.c = 16u; cp.ksz = 4u; cp.dil = 3u;
    cp.flags = 1u | 2u | 4u | 8u; /* silu + bias + mask + round_conv */
    cp.state_rows = 9u;
    memcpy(cmds[1].params, &cp, sizeof(cp));

    uint32_t active = 0u;
    size_t plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 5u, c_outs, 2u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 2u);

    /* Donated state_out == state_in skips COPY_BYTES (active == 1) */
    DfmM4BufBinding c_outs_don[2] = { c_outs[0], c_ins[2] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 5u, c_outs_don, 2u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 1u);

    /* Reject bad state_rows, ksz > 8, masked excessive dilation/work, non-zero pad, or ROUND_CONV without ACT_SILU */
    cp.state_rows = 8u;
    memcpy(cmds[1].params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 5u, c_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cp.state_rows = 9u;

    cp.ksz = 9u;
    cp.state_rows = 24u;
    memcpy(cmds[1].params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 5u, c_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cp.ksz = 4u;
    cp.state_rows = 9u;

    cp.dil = 1025u;
    cp.state_rows = 3075u;
    memcpy(cmds[1].params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 5u, c_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cp.dil = 3u;
    cp.state_rows = 9u;

    cp.flags = 8u; /* ROUND_CONV without ACT_SILU */
    memcpy(cmds[1].params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 5u, c_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cp.flags = 1u | 2u | 4u | 8u;

    cp.max_accept = 1u;
    memcpy(cmds[1].params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 5u, c_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cp.max_accept = 0u;

    /* Masked path rejects 2D grid[1] > 1 and non-256 tg[0] */
    cmds[1].grid[1] = 2u;
    memcpy(cmds[1].params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 5u, c_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cmds[1].grid[1] = 1u;

    /* 1a) Unmasked 2D (C, T) tiled conv1d: accept grid[1] when ceil(T/grid[1]) >= state_rows */
    {
        DfmM4BufBinding u_ins[3] = {
            make_binding(0u, 0u, 1u * 64u * 16u * 2u, 4096u), /* x: [1, 64, 16] bf16 = 2048B */
            make_binding(1u, 0u, 16u * 4u * 2u, 4096u),       /* w: [16, 4] bf16 = 128B */
            make_binding(2u, 0u, 1u * 3u * 16u * 2u, 4096u)   /* state: [1, 3, 16] bf16 = 96B */
        };
        DfmM4BufBinding u_outs[2] = {
            make_binding(10u, 0u, 2048u, 4096u),
            make_binding(11u, 0u, 96u, 4096u)
        };
        DfmM4Cmd ucmds[2];
        ucmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 2u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, 96u, 1);
        memset(&ucmds[1], 0, sizeof(ucmds[1]));
        ucmds[1].kernel_id = DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_BF16;
        ucmds[1].kernel_inplace = 0xFFFFu;
        ucmds[1].nargs = 6u; ucmds[1].params_len = sizeof(M4Conv1dDwParams);
        ucmds[1].alias_a = 0xFFu; ucmds[1].alias_b = 0xFFu;
        ucmds[1].grid[0] = 1u; ucmds[1].grid[1] = 2u; ucmds[1].grid[2] = 1u;
        ucmds[1].tg[0] = 256u; ucmds[1].tg[1] = 1u; ucmds[1].tg[2] = 1u;
        ucmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 2048u);
        ucmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 128u);
        ucmds[1].args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        ucmds[1].args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        ucmds[1].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, 96u);
        ucmds[1].args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 2048u);
        M4Conv1dDwParams up;
        memset(&up, 0, sizeof(up));
        up.b = 1u; up.t = 64u; up.c = 16u; up.ksz = 4u; up.dil = 1u;
        up.flags = 1u | 8u; /* silu + round_conv */
        up.state_rows = 3u;
        memcpy(ucmds[1].params, &up, sizeof(up));
        plen = pack_plan(plan, sizeof(plan), ucmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 3u, u_outs, 2u, NULL, &active, NULL) == DFM_M4_OK);
        CHECK(active == 2u);
        /* Boundary: grid[1] = 22 -> ceil(64/22) = 3 >= 3 OK; grid[1] = 32 -> ceil(64/32) = 2 < 3 REJECT */
        ucmds[1].grid[1] = 22u;
        plen = pack_plan(plan, sizeof(plan), ucmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 3u, u_outs, 2u, NULL, NULL, NULL) == DFM_M4_OK);
        ucmds[1].grid[1] = 32u;
        plen = pack_plan(plan, sizeof(plan), ucmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 3u, u_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        /* Reject grid[1] > T and non-{256,1,1} tg shape */
        ucmds[1].grid[1] = 65u;
        plen = pack_plan(plan, sizeof(plan), ucmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 3u, u_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        ucmds[1].grid[1] = 2u; ucmds[1].tg[0] = 128u; ucmds[1].tg[1] = 2u;
        plen = pack_plan(plan, sizeof(plan), ucmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 3u, u_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 1b) Conv1d bit 4 (tree_verify_readonly): state_rw strictly read-only in SPACE_IN */
    {
        DfmM4BufBinding t_ins[4] = {
            make_binding(0u, 0u, 1u * 8u * 16u * 2u, 4096u), /* x: [1, 8, 16] bf16 = 256B */
            make_binding(1u, 0u, 16u * 4u * 2u, 4096u),      /* w: [16, 4] bf16 = 128B */
            make_binding(2u, 0u, 1u * 9u * 16u * 2u, 4096u), /* state_ro: [1, 9, 16] bf16 = 288B */
            make_binding(3u, 0u, 8u * 4u, 4096u)             /* parents: [8] s32 = 32B */
        };
        DfmM4BufBinding t_outs[1] = { make_binding(10u, 0u, 256u, 4096u) };
        DfmM4Cmd tcmd;
        memset(&tcmd, 0, sizeof(tcmd));
        tcmd.kernel_id = DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_BF16;
        tcmd.kernel_inplace = 0xFFFFu;
        tcmd.nargs = 6u; tcmd.params_len = sizeof(M4Conv1dDwParams);
        tcmd.alias_a = 0xFFu; tcmd.alias_b = 0xFFu;
        tcmd.grid[0] = 1u; tcmd.grid[1] = 1u; tcmd.grid[2] = 1u;
        tcmd.tg[0] = 256u; tcmd.tg[1] = 1u; tcmd.tg[2] = 1u;
        tcmd.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 256u);
        tcmd.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 128u);
        tcmd.args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        tcmd.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 32u);
        tcmd.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 288u);
        tcmd.args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 256u);
        M4Conv1dDwParams tp;
        memset(&tp, 0, sizeof(tp));
        tp.b = 1u; tp.t = 8u; tp.c = 16u; tp.ksz = 4u; tp.dil = 3u;
        tp.flags = 1u | 8u | 16u; /* silu + round_conv + tree_verify_readonly */
        tp.state_rows = 9u;
        memcpy(tcmd.params, &tp, sizeof(tp));
        plen = pack_plan(plan, sizeof(plan), &tcmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, t_ins, 4u, t_outs, 1u, NULL, &active, NULL) == DFM_M4_OK);
        CHECK(active == 1u);
        /* Reject T > 32, conflict with HAS_MASK, or non-zero max_accept */
        tp.t = 33u; memcpy(tcmd.params, &tp, sizeof(tp));
        plen = pack_plan(plan, sizeof(plan), &tcmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, t_ins, 4u, t_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        tp.t = 8u; tp.flags |= 4u; memcpy(tcmd.params, &tp, sizeof(tp));
        plen = pack_plan(plan, sizeof(plan), &tcmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, t_ins, 4u, t_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 1c) Conv1d bit 5 (commit_path_only): partial RW donated state_rw */
    {
        DfmM4BufBinding p_ins[3] = {
            make_binding(0u, 0u, 1u * 8u * 16u * 2u, 4096u), /* x: 256B */
            make_binding(1u, 0u, 1u * 9u * 16u * 2u, 4096u), /* state: 288B */
            make_binding(2u, 0u, 9u * 4u, 4096u)             /* path_with_len: [1+8] s32 = 36B */
        };
        DfmM4BufBinding p_outs_don[1] = { p_ins[1] };
        DfmM4BufBinding p_outs_sep[1] = { make_binding(10u, 0u, 288u, 4096u) };
        DfmM4Cmd pcmds[2];
        pcmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 1u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, 288u, 1);
        memset(&pcmds[1], 0, sizeof(pcmds[1]));
        pcmds[1].kernel_id = DFM_M4_K_CAUSAL_DEPTHWISE_CONV1D_BF16;
        pcmds[1].kernel_inplace = 0xFFFFu;
        pcmds[1].nargs = 6u; pcmds[1].params_len = sizeof(M4Conv1dDwParams);
        pcmds[1].alias_a = 0xFFu; pcmds[1].alias_b = 0xFFu;
        pcmds[1].grid[0] = 1u; pcmds[1].grid[1] = 1u; pcmds[1].grid[2] = 1u;
        pcmds[1].tg[0] = 256u; pcmds[1].tg[1] = 1u; pcmds[1].tg[2] = 1u;
        pcmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 256u);
        pcmds[1].args[1] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        pcmds[1].args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        pcmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 36u);
        pcmds[1].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, 288u);
        pcmds[1].args[5] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        M4Conv1dDwParams pp;
        memset(&pp, 0, sizeof(pp));
        pp.b = 1u; pp.t = 8u; pp.c = 16u; pp.flags = 32u; pp.state_rows = 9u; pp.max_accept = 8u;
        memcpy(pcmds[1].params, &pp, sizeof(pp));
        plen = pack_plan(plan, sizeof(plan), pcmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, p_ins, 3u, p_outs_don, 1u, NULL, &active, NULL) == DFM_M4_OK);
        CHECK(active == 1u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, p_ins, 3u, p_outs_sep, 1u, NULL, &active, NULL) == DFM_M4_OK);
        CHECK(active == 2u);
        /* Reject missing preceding COPY_BYTES on non-donated output */
        plen = pack_plan(plan, sizeof(plan), &pcmds[1], 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, p_ins, 3u, p_outs_sep, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        /* Reject max_accept == 0 or > 32 or extra flag bits */
        pp.max_accept = 33u; memcpy(pcmds[1].params, &pp, sizeof(pp));
        plen = pack_plan(plan, sizeof(plan), pcmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, p_ins, 3u, p_outs_don, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        pp.max_accept = 8u; pp.flags = 33u; memcpy(pcmds[1].params, &pp, sizeof(pp));
        plen = pack_plan(plan, sizeof(plan), pcmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, p_ins, 3u, p_outs_don, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 2) Extended RMSNorm (grouped + gated + preadd + inplace) */
    DfmM4BufBinding r_ins[4] = {
        make_binding(0u, 0u, 2u * 512u * 2u, 4096u), /* x: [2, 512] bf16 = 2048B */
        make_binding(1u, 0u, 512u * 2u, 4096u),      /* gamma: [512] = 1024B */
        make_binding(2u, 0u, 2u * 512u * 2u, 4096u), /* gate: 2048B */
        make_binding(3u, 0u, 2u * 512u * 2u, 4096u)  /* residual: 2048B */
    };
    DfmM4BufBinding r_outs[1] = { make_binding(4u, 0u, 2u * 512u * 2u, 4096u) };
    DfmM4Cmd rc;
    memset(&rc, 0, sizeof(rc));
    rc.kernel_id = DFM_M4_K_RMS_NORM_EX_BF16;
    rc.kernel_inplace = DFM_M4_K_RMS_NORM_EX_BF16_INPLACE;
    rc.nargs = 5u;
    rc.params_len = sizeof(M4RmsNormExParams);
    rc.alias_a = 0u;
    rc.alias_b = 4u;
    rc.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
    rc.grid[0] = 8u; rc.grid[1] = 1u; rc.grid[2] = 1u; /* 2 rows * 4 groups of 128 */
    rc.tg[0] = 32u; rc.tg[1] = 1u; rc.tg[2] = 1u;
    rc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 2048u);
    rc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 1024u);
    rc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 2048u);
    rc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 2048u);
    rc.args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, 2048u);
    M4RmsNormExParams rp;
    memset(&rp, 0, sizeof(rp));
    rp.rows = 2u; rp.cols = 512u; rp.group_size = 128u; rp.gamma_groups = 4u;
    rp.flags = 1u | 2u | 8u | 32u;
    rp.gate_act = 1u;
    rp.eps_bits = 0x358637BDu;   /* 1e-6f */
    rp.denom_bits = 0x43000000u; /* 128.0f */
    memcpy(rc.params, &rp, sizeof(rp));

    plen = pack_plan(plan, sizeof(plan), &rc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* In-place donated x -> out promotes cleanly */
    DfmM4BufBinding r_outs_don[1] = { r_ins[0] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins, 4u, r_outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject cols % group_size != 0, bad eps (-1.0f), wrong tg (256 for gsz=128), non-zero pad */
    rp.group_size = 100u;
    memcpy(rc.params, &rp, sizeof(rp));
    plen = pack_plan(plan, sizeof(plan), &rc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    rp.group_size = 128u;

    rp.eps_bits = 0xBF800000u;
    memcpy(rc.params, &rp, sizeof(rp));
    plen = pack_plan(plan, sizeof(plan), &rc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    rp.eps_bits = 0x358637BDu;

    rp.pad2 = 1u;
    memcpy(rc.params, &rp, sizeof(rp));
    plen = pack_plan(plan, sizeof(plan), &rc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    rp.pad2 = 0u;
    memcpy(rc.params, &rp, sizeof(rp));
    rc.tg[0] = 256u;
    plen = pack_plan(plan, sizeof(plan), &rc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Strided gate input on RmsNormEx: accept valid (gate_row_stride, gate_off) and reject OOB/misconfigured */
    {
        DfmM4BufBinding r_ins_str[4] = {
            r_ins[0],
            r_ins[1],
            make_binding(2u, 0u, 2u * 768u * 2u, 4096u), /* gate: [2, 768] bf16 = 3072B */
            r_ins[3]
        };
        DfmM4Cmd rcs = rc;
        rcs.tg[0] = 32u;
        rcs.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 2u * 768u * 2u);
        M4RmsNormExParams rps = rp;
        rps.gate_row_stride = 768u;
        rps.gate_off = 256u;
        memcpy(rcs.params, &rps, sizeof(rps));
        plen = pack_plan(plan, sizeof(plan), &rcs, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins_str, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Reject gate_off + cols > gate_row_stride */
        rps.gate_off = 257u;
        memcpy(rcs.params, &rps, sizeof(rps));
        plen = pack_plan(plan, sizeof(plan), &rcs, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins_str, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* Reject gate_row_stride == 0 with non-zero gate_off */
        rps.gate_row_stride = 0u; rps.gate_off = 16u;
        memcpy(rcs.params, &rps, sizeof(rps));
        plen = pack_plan(plan, sizeof(plan), &rcs, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins_str, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* Reject buffer too small for rows * gate_row_stride * eb */
        rps.gate_row_stride = 768u; rps.gate_off = 256u;
        memcpy(rcs.params, &rps, sizeof(rps));
        rcs.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 2048u);
        plen = pack_plan(plan, sizeof(plan), &rcs, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* Reject non-zero gate_row_stride when gate_act == 0 */
        rps.gate_act = 0u; rps.flags &= ~32u;
        memcpy(rcs.params, &rps, sizeof(rps));
        rcs.args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        plen = pack_plan(plan, sizeof(plan), &rcs, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, r_ins, 4u, r_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    printf("PASS: test_conv1d_and_rms_norm_ex_validation\n");
}

static void test_gated_delta_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 2u * sizeof(DfmM4Cmd)];

    /* B=1, T=2, Hk=2, Hv=4, Dk=128, Dv=16, bf16, packed + from_ab + normalize_qk */
    uint64_t qk_b = 1u * 2u * 2u * 128u * 2u;   /* 1024 */
    uint64_t vy_b = 1u * 2u * 4u * 16u * 2u;    /* 256 */
    uint64_t ab_b = 1u * 2u * 4u * 2u;          /* 16 */
    uint64_t hv_b = 4u * 2u;                    /* 8 */
    uint64_t st_b = 1u * 4u * 16u * 128u * 4u;  /* 32768 */

    DfmM4BufBinding ins[8] = {
        make_binding(0u, 0u, qk_b, 4096u),
        make_binding(1u, 0u, qk_b, 4096u),
        make_binding(2u, 0u, vy_b, 4096u),
        make_binding(3u, 0u, ab_b, 4096u),
        make_binding(4u, 0u, ab_b, 4096u),
        make_binding(5u, 0u, hv_b, 4096u),
        make_binding(6u, 0u, hv_b, 4096u),
        make_binding(7u, 0u, st_b, 65536u)
    };
    DfmM4BufBinding outs[2] = {
        make_binding(8u, 0u, vy_b, 4096u),
        make_binding(9u, 0u, st_b, 65536u)
    };
    DfmM4Cmd cmds[2];
    cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 7u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, st_b, 1);
    memset(&cmds[1], 0, sizeof(cmds[1]));
    cmds[1].kernel_id = DFM_M4_K_GATED_DELTA_PACKED_BF16;
    cmds[1].kernel_inplace = 0xFFFFu;
    cmds[1].nargs = 10u;
    cmds[1].params_len = sizeof(M4GatedDeltaParams);
    cmds[1].alias_a = 0xFFu;
    cmds[1].alias_b = 0xFFu;
    cmds[1].grid[0] = 1u; cmds[1].grid[1] = 4u; cmds[1].grid[2] = 1u;
    cmds[1].tg[0] = 128u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
    cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qk_b);
    cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, qk_b);
    cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, vy_b);
    cmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, ab_b);
    cmds[1].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, ab_b);
    cmds[1].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, hv_b);
    cmds[1].args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, hv_b);
    cmds[1].args[7] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    cmds[1].args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, st_b);
    cmds[1].args[9] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, vy_b);
    M4GatedDeltaParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.b = 1u; gp.t = 2u; gp.hk = 2u; gp.hv = 4u; gp.dk = 128u; gp.dv = 16u;
    gp.flags = 1u | 2u | 4u | 64u; /* norm_qk + decay_from_a + beta_from_b + packed */
    gp.qk_rms_eps_bits = 0x320637BDu;
    gp.q_scale_bits = 0x3C000000u;
    gp.k_scale_bits = 0x3DB50000u;
    memcpy(cmds[1].params, &gp, sizeof(gp));

    uint32_t active = 0u;
    size_t plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 8u, outs, 2u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 2u);

    /* Donated state_out == state_in skips COPY_BYTES (active == 1) */
    DfmM4BufBinding outs_don[2] = { outs[0], ins[7] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 8u, outs_don, 2u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 1u);

    /* Packed launch geometry bounds: reject stale tg=64 and mismatched grid[0] for Dv=128, T=64 */
    {
        uint64_t qk64 = 1u * 64u * 2u * 128u * 2u;
        uint64_t vy64 = 1u * 64u * 4u * 128u * 2u;
        uint64_t ab64 = 1u * 64u * 4u * 2u;
        uint64_t st64 = 1u * 4u * 128u * 128u * 4u;
        DfmM4BufBinding ins64[8] = {
            make_binding(0u, 0u, qk64, 65536u),
            make_binding(1u, 0u, qk64, 65536u),
            make_binding(2u, 0u, vy64, 131072u),
            make_binding(3u, 0u, ab64, 4096u),
            make_binding(4u, 0u, ab64, 4096u),
            make_binding(5u, 0u, hv_b, 4096u),
            make_binding(6u, 0u, hv_b, 4096u),
            make_binding(7u, 0u, st64, 524288u)
        };
        DfmM4BufBinding outs64[2] = {
            make_binding(8u, 0u, vy64, 131072u),
            make_binding(9u, 0u, st64, 524288u)
        };
        DfmM4Cmd cmds64[2];
        cmds64[0] = make_copy_cmd(DFM_M4_SPACE_IN, 7u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, st64, 1);
        cmds64[1] = cmds[1];
        cmds64[1].grid[0] = 4u;
        cmds64[1].tg[0] = 128u;
        cmds64[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qk64);
        cmds64[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, qk64);
        cmds64[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, vy64);
        cmds64[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, ab64);
        cmds64[1].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, ab64);
        cmds64[1].args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, st64);
        cmds64[1].args[9] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, vy64);
        M4GatedDeltaParams gp64 = gp;
        gp64.t = 64u;
        gp64.dv = 128u;
        memcpy(cmds64[1].params, &gp64, sizeof(gp64));
        plen = pack_plan(plan, sizeof(plan), cmds64, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins64, 8u, outs64, 2u, NULL, &active, NULL) == DFM_M4_OK);
        cmds64[1].tg[0] = 64u;
        plen = pack_plan(plan, sizeof(plan), cmds64, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins64, 8u, outs64, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        cmds64[1].tg[0] = 128u;
        cmds64[1].grid[0] = 8u;
        plen = pack_plan(plan, sizeof(plan), cmds64, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins64, 8u, outs64, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* Reject Hv % Hk != 0, packed with Dk=64, packed with mask, beta_from_b + beta_is_f32, non-zero pad */
    gp.hv = 3u;
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 8u, outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    gp.hv = 4u;

    gp.dk = 64u;
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 8u, outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    gp.dk = 128u;

    gp.flags |= 32u; /* packed with mask must be rejected */
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 8u, outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    gp.flags &= ~32u;

    gp.flags |= 8u; /* beta_from_b + beta_is_f32 conflict */
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 8u, outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    gp.flags &= ~8u;

    /* Reject strided offset/stride OOB and accept valid shared packed buffers for q/k/v and a/b */
    gp.q_off = 1u; /* q_tok_stride == 0 with non-zero q_off must fail */
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 8u, outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    gp.q_off = 0u;

    {
        /* Packed q|k|v buffer ([1, 2, 576] bf16) and a|b buffer ([1, 2, 16] bf16) */
        uint64_t qkv_b = 1u * 2u * 576u * 2u; /* 2304B: q[0..256), k[256..512), v[512..576) */
        uint64_t proj_b = 1u * 2u * 16u * 2u; /* 64B: a[8..12), b[12..16) */
        DfmM4BufBinding sins[8];
        memcpy(sins, ins, sizeof(ins));
        sins[0] = make_binding(0u, 0u, qkv_b, 4096u);
        sins[1] = sins[0];
        sins[2] = sins[0];
        sins[3] = make_binding(3u, 0u, proj_b, 4096u);
        sins[4] = sins[3];
        DfmM4Cmd scmds[2] = { cmds[0], cmds[1] };
        scmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qkv_b);
        scmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qkv_b);
        scmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qkv_b);
        scmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, proj_b);
        scmds[1].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, proj_b);
        M4GatedDeltaParams sgp = gp;
        sgp.q_tok_stride = 576u; sgp.q_off = 0u;
        sgp.k_tok_stride = 576u; sgp.k_off = 256u;
        sgp.v_tok_stride = 576u; sgp.v_off = 512u;
        sgp.g_tok_stride = 16u;  sgp.g_off = 8u;
        sgp.beta_tok_stride = 16u; sgp.beta_off = 12u;
        memcpy(scmds[1].params, &sgp, sizeof(sgp));
        plen = pack_plan(plan, sizeof(plan), scmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, sins, 8u, outs, 2u, NULL, &active, NULL) == DFM_M4_OK);

        /* Reject v_off + hv*dv > v_tok_stride */
        sgp.v_off = 513u;
        memcpy(scmds[1].params, &sgp, sizeof(sgp));
        plen = pack_plan(plan, sizeof(plan), scmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, sins, 8u, outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        sgp.v_off = 512u;

        /* Reject undersized buffer for strided q */
        memcpy(scmds[1].params, &sgp, sizeof(sgp));
        scmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, qk_b);
        plen = pack_plan(plan, sizeof(plan), scmds, 2u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, sins, 8u, outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* Two-pass factorized GDN precompute + scan validation (scratch wiring + bounds) */
    {
        uint32_t tb = 1u, tt = 33u, thk = 2u, thv = 4u, tdk = 128u, tdv = 32u, tnc = 3u;
        uint64_t t_qk_b = (uint64_t)tb * tt * thk * tdk * 2u;
        uint64_t t_v_b  = (uint64_t)tb * tt * thv * tdv * 2u;
        uint64_t t_g_b  = (uint64_t)tb * tt * thv * 2u;
        uint64_t t_al_b = (uint64_t)thv * 4u;
        uint64_t t_dt_b = (uint64_t)thv * 2u;
        uint64_t t_st_b = (uint64_t)tb * thv * tdv * tdk * 4u;
        uint64_t t_kq_b = (uint64_t)tb * thk * tnc * 8192u;
        uint64_t t_tm_b = (uint64_t)tb * thv * tnc * 2560u;
        uint64_t t_scr_b = t_kq_b + t_tm_b;

        DfmM4BufBinding tins[8] = {
            make_binding(0u, 0u, t_qk_b, 65536u),
            make_binding(1u, 0u, t_qk_b, 65536u),
            make_binding(2u, 0u, t_v_b,  32768u),
            make_binding(3u, 0u, t_g_b,  4096u),
            make_binding(4u, 0u, t_g_b,  4096u),
            make_binding(5u, 0u, t_al_b, 4096u),
            make_binding(6u, 0u, t_dt_b, 4096u),
            make_binding(7u, 0u, t_st_b, 131072u)
        };
        DfmM4BufBinding touts[2] = {
            make_binding(10u, 0u, t_st_b, 131072u),
            make_binding(11u, 0u, t_v_b,  32768u)
        };
        DfmM4BufBinding tscr = make_binding(20u, 0u, t_scr_b, 131072u);

        DfmM4Cmd tcmds[3];
        memset(tcmds, 0, sizeof(tcmds));
        tcmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 7u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, t_st_b, 1);

        tcmds[1].kernel_id = DFM_M4_K_GDN_PRECOMPUTE_BF16;
        tcmds[1].kernel_inplace = 0xFFFFu;
        tcmds[1].nargs = 8u; tcmds[1].params_len = sizeof(M4GatedDeltaParams);
        tcmds[1].alias_a = 0xFFu; tcmds[1].alias_b = 0xFFu;
        tcmds[1].grid[0] = tnc; tcmds[1].grid[1] = tb * thk; tcmds[1].grid[2] = 1u;
        tcmds[1].tg[0] = 128u; tcmds[1].tg[1] = 1u; tcmds[1].tg[2] = 1u;
        tcmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, t_qk_b);
        tcmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, t_qk_b);
        tcmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, t_g_b);
        tcmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, t_g_b);
        tcmds[1].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, t_al_b);
        tcmds[1].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, t_dt_b);
        tcmds[1].args[6] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, t_kq_b);
        tcmds[1].args[7] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, t_kq_b, t_tm_b);
        M4GatedDeltaParams p1p;
        memset(&p1p, 0, sizeof(p1p));
        p1p.b = tb; p1p.t = tt; p1p.hk = thk; p1p.hv = thv; p1p.dk = tdk; p1p.dv = tdv;
        p1p.flags = 1u | 2u | 4u | 16u;
        p1p.qk_rms_eps_bits = 0x320637BDu;
        p1p.q_scale_bits = 0x3C000000u;
        p1p.k_scale_bits = 0x3DB504F3u;
        memcpy(tcmds[1].params, &p1p, sizeof(p1p));

        tcmds[2].kernel_id = DFM_M4_K_GDN_SCAN_BF16;
        tcmds[2].kernel_inplace = 0xFFFFu;
        tcmds[2].nargs = 5u; tcmds[2].params_len = sizeof(M4GatedDeltaParams);
        tcmds[2].alias_a = 0xFFu; tcmds[2].alias_b = 0xFFu;
        tcmds[2].grid[0] = tdv / 16u; tcmds[2].grid[1] = tb * thv; tcmds[2].grid[2] = 1u;
        tcmds[2].tg[0] = 64u; tcmds[2].tg[1] = 1u; tcmds[2].tg[2] = 1u;
        tcmds[2].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, t_kq_b);
        tcmds[2].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, t_kq_b, t_tm_b);
        tcmds[2].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, t_v_b);
        tcmds[2].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, t_st_b);
        tcmds[2].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, t_v_b);
        M4GatedDeltaParams p2p;
        memset(&p2p, 0, sizeof(p2p));
        p2p.b = tb; p2p.t = tt; p2p.hk = thk; p2p.hv = thv; p2p.dk = tdk; p2p.dv = tdv;
        memcpy(tcmds[2].params, &p2p, sizeof(p2p));

        uint8_t tplan[sizeof(DfmM4PlanHdr) + 3u * sizeof(DfmM4Cmd)];
        size_t tplen = pack_plan(tplan, sizeof(tplan), tcmds, 3u, t_scr_b, 0u);
        uint32_t tact = 0u;
        CHECK(validate_plan_no_jit(&ctx, tplan, tplen, tins, 8u, touts, 2u, &tscr, &tact, NULL) == DFM_M4_OK);
        CHECK(tact == 3u);

        /* Donated state skips COPY_BYTES cleanly */
        DfmM4BufBinding touts_don[2] = { tins[7], touts[1] };
        CHECK(validate_plan_no_jit(&ctx, tplan, tplen, tins, 8u, touts_don, 2u, &tscr, &tact, NULL) == DFM_M4_OK);
        CHECK(tact == 2u);

        /* Reject scan reading uninitialized scratch without precompute */
        DfmM4Cmd scan_only[2] = { tcmds[0], tcmds[2] };
        tplen = pack_plan(tplan, sizeof(tplan), scan_only, 2u, t_scr_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, tplan, tplen, tins, 8u, touts, 2u, &tscr, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* Reject precompute with non-zero v_tok_stride, t < 16, or mask flag */
        p1p.v_tok_stride = 128u;
        memcpy(tcmds[1].params, &p1p, sizeof(p1p));
        tplen = pack_plan(tplan, sizeof(tplan), tcmds, 3u, t_scr_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, tplan, tplen, tins, 8u, touts, 2u, &tscr, NULL, NULL) == DFM_M4_E_BOUNDS);
        p1p.v_tok_stride = 0u; p1p.flags |= 32u;
        memcpy(tcmds[1].params, &p1p, sizeof(p1p));
        tplen = pack_plan(tplan, sizeof(tplan), tcmds, 3u, t_scr_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, tplan, tplen, tins, 8u, touts, 2u, &tscr, NULL, NULL) == DFM_M4_E_BOUNDS);
        p1p.flags &= ~32u;
        memcpy(tcmds[1].params, &p1p, sizeof(p1p));

        /* Reject scan with non-zero flags, wrong tg (128), or dv % 16 != 0 */
        p2p.flags = 1u;
        memcpy(tcmds[2].params, &p2p, sizeof(p2p));
        tplen = pack_plan(tplan, sizeof(tplan), tcmds, 3u, t_scr_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, tplan, tplen, tins, 8u, touts, 2u, &tscr, NULL, NULL) == DFM_M4_E_BOUNDS);
        p2p.flags = 0u;
        memcpy(tcmds[2].params, &p2p, sizeof(p2p));
        tcmds[2].tg[0] = 128u;
        tplen = pack_plan(tplan, sizeof(tplan), tcmds, 3u, t_scr_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, tplan, tplen, tins, 8u, touts, 2u, &tscr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* Fused T=1 gated_delta_step_norm bounds & state donation */
    {
        DfmM4Cmd gdn_cmds[3];
        DfmM4BufBinding gdn_ins[12], gdn_outs[8], gdn_scr;
        const DfmM4BufBinding *gdn_scr_ptr = NULL;
        uint32_t gdn_ncmd = 0u, gdn_nin = 0u, gdn_nout = 0u;
        uint64_t gdn_scr_bytes = 0u;
        build_valid_plan_for_kid(
            DFM_M4_K_GATED_DELTA_STEP_NORM_BF16, gdn_cmds, &gdn_ncmd,
            gdn_ins, &gdn_nin, gdn_outs, &gdn_nout, &gdn_scr, &gdn_scr_ptr, &gdn_scr_bytes
        );
        plen = pack_plan(plan, sizeof(plan), gdn_cmds, gdn_ncmd, gdn_scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gdn_ins, gdn_nin, gdn_outs, gdn_nout, NULL, NULL, NULL) == DFM_M4_OK);
        /* Donated rec_state skips COPY_BYTES cleanly */
        gdn_outs[1] = gdn_ins[9];
        uint32_t act = 0u;
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gdn_ins, gdn_nin, gdn_outs, gdn_nout, NULL, &act, NULL) == DFM_M4_OK);
        CHECK(act == 1u);
        /* Reject dv > 256, wrong tg size, invalid gamma_groups, and non-zero pad0 */
        M4GatedDeltaNormParams np;
        memcpy(&np, gdn_cmds[1].params, sizeof(np));
        np.dv = 257u;
        memcpy(gdn_cmds[1].params, &np, sizeof(np));
        plen = pack_plan(plan, sizeof(plan), gdn_cmds, gdn_ncmd, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gdn_ins, gdn_nin, gdn_outs, gdn_nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        np.dv = 64u; np.gamma_groups = 2u; /* != 1 and != hv(4) */
        memcpy(gdn_cmds[1].params, &np, sizeof(np));
        plen = pack_plan(plan, sizeof(plan), gdn_cmds, gdn_ncmd, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gdn_ins, gdn_nin, gdn_outs, gdn_nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        np.gamma_groups = 1u; np.pad0 = 1u;
        memcpy(gdn_cmds[1].params, &np, sizeof(np));
        plen = pack_plan(plan, sizeof(plan), gdn_cmds, gdn_ncmd, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gdn_ins, gdn_nin, gdn_outs, gdn_nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        np.pad0 = 0u;
        np.gate_tok_stride = 0u; np.gate_off = 4u; /* stride==0 with off!=0 must fail */
        memcpy(gdn_cmds[1].params, &np, sizeof(np));
        plen = pack_plan(plan, sizeof(plan), gdn_cmds, gdn_ncmd, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gdn_ins, gdn_nin, gdn_outs, gdn_nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        np.gate_off = 0u;
        memcpy(gdn_cmds[1].params, &np, sizeof(np));
        gdn_cmds[1].tg[0] = 128u; /* dv=64 requires tg=256 */
        plen = pack_plan(plan, sizeof(plan), gdn_cmds, gdn_ncmd, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gdn_ins, gdn_nin, gdn_outs, gdn_nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    printf("PASS: test_gated_delta_validation\n");
}

static void test_shortk_and_quant_gather_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];

    /* 1) Short-K 8L/row (N=32, K=256) and Short-K 16L/row (N=32, K=512) */
    uint16_t kids[2] = {
        DFM_M4_K_QMM_W4_GEMV_SHORTK8_BF16,
        DFM_M4_K_QMM_W4_GEMV_SHORTK16_BF16
    };
    uint32_t ns[2] = { 32u, 32u };
    uint32_t ks[2] = { 256u, 512u };
    uint32_t gxs[2] = { 2u, 4u };
    for (int i = 0; i < 2; i++) {
        uint64_t x_b = (uint64_t)ks[i] * 2u;
        uint64_t w_b = (uint64_t)ns[i] * (ks[i] / 8u) * 4u;
        uint64_t sb_b = (uint64_t)ns[i] * (ks[i] / 64u) * 2u;
        uint64_t o_b = (uint64_t)ns[i] * 2u;
        DfmM4BufBinding q_ins[5] = {
            make_binding(0u, 0u, x_b, 8192u),
            make_binding(1u, 0u, w_b, 65536u),
            make_binding(2u, 0u, sb_b, 8192u),
            make_binding(3u, 0u, sb_b, 8192u),
            make_binding(4u, 0u, o_b, 4096u)
        };
        DfmM4BufBinding q_outs[1] = { make_binding(5u, 0u, o_b, 4096u) };
        DfmM4Cmd qc = make_qmm_cmd(kids[i], (uint16_t)(kids[i] + 1u), 1u, ns[i], ks[i], 64u, 1u, 1u);
        qc.grid[0] = gxs[i]; qc.grid[1] = 1u; qc.grid[2] = 1u;
        qc.tg[0] = 128u; qc.tg[1] = 1u; qc.tg[2] = 1u;
        size_t plen = pack_plan(plan, sizeof(plan), &qc, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 5u, q_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Donated res == out promotes to INPLACE variant cleanly */
        DfmM4BufBinding q_outs_don[1] = { q_ins[4] };
        CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 5u, q_outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Reject wrong grid, unaligned x, M > 1, and non-zero pad0/pad1 */
        qc.grid[0] = gxs[i] + 1u;
        plen = pack_plan(plan, sizeof(plan), &qc, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 5u, q_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        qc.grid[0] = gxs[i];

        q_ins[0] = make_binding(0u, 2u, x_b, 8192u);
        plen = pack_plan(plan, sizeof(plan), &qc, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 5u, q_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        q_ins[0] = make_binding(0u, 0u, x_b, 8192u);

        M4QmmParams qp_bad;
        memcpy(&qp_bad, qc.params, sizeof(qp_bad));
        qp_bad.M = 2u;
        memcpy(qc.params, &qp_bad, sizeof(qp_bad));
        plen = pack_plan(plan, sizeof(plan), &qc, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 5u, q_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        qp_bad.M = 1u;
        qp_bad.pad0 = 1u;
        memcpy(qc.params, &qp_bad, sizeof(qp_bad));
        plen = pack_plan(plan, sizeof(plan), &qc, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 5u, q_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        qp_bad.pad0 = 0u;
        qp_bad.pad1 = 1u;
        memcpy(qc.params, &qp_bad, sizeof(qp_bad));
        plen = pack_plan(plan, sizeof(plan), &qc, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 5u, q_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 2) Single-table QUANT_GATHER_W4 (bf16, dim=128, group=64, 16 rows, 3 tokens) */
    DfmM4BufBinding g_ins[4] = {
        make_binding(0u, 0u, 3u * 4u, 4096u),           /* ids: [3] s32 = 12B */
        make_binding(1u, 0u, 16u * 16u * 4u, 4096u),    /* w: [16, 16] u32 = 1024B */
        make_binding(2u, 0u, 16u * 2u * 2u, 4096u),     /* s: [16, 2] bf16 = 64B */
        make_binding(3u, 0u, 16u * 2u * 2u, 4096u)      /* b: [16, 2] bf16 = 64B */
    };
    DfmM4BufBinding g_outs[1] = { make_binding(4u, 0u, 3u * 128u * 2u, 4096u) };
    DfmM4Cmd gc;
    memset(&gc, 0, sizeof(gc));
    gc.kernel_id = DFM_M4_K_QUANT_GATHER_W4_BF16;
    gc.kernel_inplace = 0xFFFFu;
    gc.nargs = 10u;
    gc.params_len = sizeof(M4QuantGatherW4Params);
    gc.alias_a = 0xFFu;
    gc.alias_b = 0xFFu;
    gc.grid[0] = 1u; gc.grid[1] = 3u; gc.grid[2] = 1u;
    gc.tg[0] = 32u; gc.tg[1] = 1u; gc.tg[2] = 1u;
    gc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 12u);
    gc.args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 768u);
    gc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 1024u);
    gc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 64u);
    gc.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 64u);
    for (uint8_t a = 5u; a < 10u; a++) {
        gc.args[a] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    }
    M4QuantGatherW4Params qp;
    memset(&qp, 0, sizeof(qp));
    qp.n_tok = 3u; qp.dim = 128u; qp.group_size = 64u;
    qp.n_tables = 1u; qp.n_arenas = 0u; qp.idx_dtype = 0u; qp.flags = 2u; /* has_bias */
    qp.table_rows[0] = 16u;
    memcpy(gc.params, &qp, sizeof(qp));

    size_t plen = pack_plan(plan, sizeof(plan), &gc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, g_ins, 4u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject non-zero trailing table_rows, bad idx_dtype, or pad0 != 0 */
    qp.table_rows[1] = 1u;
    memcpy(gc.params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), &gc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, g_ins, 4u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.table_rows[1] = 0u;

    qp.idx_dtype = 3u;
    memcpy(gc.params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), &gc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, g_ins, 4u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.idx_dtype = 0u;

    /* 3) Multi-table paired arena QUANT_GATHER_W4 (3 tables in 2 arenas: rows 5, 7, 3; dim=128) */
    /* Arena 0: r0=5 -> w0=320, s0@320(20->352), b0@352(20->384); r1=7 -> w1@384(448->832), s1@832(28->864), b1@864(28)=892 */
    /* Arena 1: r2=3 -> w2=192, s2@192(12->208), b2@208(12)=220 */
    DfmM4BufBinding a_ins[3] = {
        make_binding(0u, 0u, 2u * 3u * 4u, 4096u), /* ids: [2, 3] s32 = 24B */
        make_binding(1u, 0u, 892u, 4096u),         /* arena0 */
        make_binding(2u, 0u, 220u, 4096u)          /* arena1 */
    };
    DfmM4BufBinding a_outs[1] = { make_binding(3u, 0u, 2u * 3u * 128u * 2u, 4096u) };
    memset(&gc, 0, sizeof(gc));
    gc.kernel_id = DFM_M4_K_QUANT_GATHER_W4_BF16;
    gc.kernel_inplace = 0xFFFFu;
    gc.nargs = 10u;
    gc.params_len = sizeof(M4QuantGatherW4Params);
    gc.alias_a = 0xFFu;
    gc.alias_b = 0xFFu;
    gc.grid[0] = 3u; gc.grid[1] = 2u; gc.grid[2] = 1u;
    gc.tg[0] = 32u; gc.tg[1] = 1u; gc.tg[2] = 1u;
    gc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 24u);
    gc.args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 1536u);
    gc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 892u);
    gc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 220u);
    for (uint8_t a = 4u; a < 10u; a++) {
        gc.args[a] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    }
    memset(&qp, 0, sizeof(qp));
    qp.n_tok = 2u; qp.dim = 128u; qp.group_size = 64u;
    qp.n_tables = 3u; qp.n_arenas = 2u; qp.idx_dtype = 0u; qp.flags = 1u | 2u | 4u;
    qp.table_rows[0] = 5u; qp.table_rows[1] = 7u; qp.table_rows[2] = 3u;
    memcpy(gc.params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), &gc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, a_ins, 3u, a_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject 1-byte-too-short arena0 (891 < 892) */
    a_ins[1] = make_binding(1u, 0u, 891u, 4096u);
    gc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 891u);
    plen = pack_plan(plan, sizeof(plan), &gc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, a_ins, 3u, a_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_shortk_and_quant_gather_validation\n");
}

static void test_topk_mixed_gemm_and_weighted_combine_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];

    /* 1) TOP_K_NORM: warp path (M=1, cols=256, k=8, softmax, s32) + block path (cols=300, k=32, sum, s64) */
    DfmM4BufBinding tk_ins[1] = { make_binding(0u, 0u, 256u * 4u, 4096u) };
    DfmM4BufBinding tk_outs[2] = {
        make_binding(1u, 0u, 8u * 4u, 4096u),
        make_binding(2u, 0u, 8u * 4u, 4096u)
    };
    DfmM4Cmd tk;
    memset(&tk, 0, sizeof(tk));
    tk.kernel_id = DFM_M4_K_TOP_K_NORM_F32;
    tk.kernel_inplace = 0xFFFFu;
    tk.nargs = 3u;
    tk.params_len = sizeof(M4TopKParams);
    tk.alias_a = 0xFFu;
    tk.alias_b = 0xFFu;
    tk.grid[0] = 1u; tk.grid[1] = 1u; tk.grid[2] = 1u;
    tk.tg[0] = 32u; tk.tg[1] = 1u; tk.tg[2] = 1u;
    tk.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 1024u);
    tk.args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 32u);
    tk.args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, 32u);
    M4TopKParams tp;
    memset(&tp, 0, sizeof(tp));
    tp.rows = 1u; tp.cols = 256u; tp.k = 8u; tp.norm_mode = 1u; tp.val_dtype = 2u; tp.idx_dtype = 0u;
    memcpy(tk.params, &tp, sizeof(tp));
    size_t plen = pack_plan(plan, sizeof(plan), &tk, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, tk_ins, 1u, tk_outs, 2u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject k > 32, k > cols, wrong tg, pad0 != 0 */
    tp.k = 33u;
    memcpy(tk.params, &tp, sizeof(tp));
    plen = pack_plan(plan, sizeof(plan), &tk, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, tk_ins, 1u, tk_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    tp.k = 8u;
    tp.pad0 = 1u;
    memcpy(tk.params, &tp, sizeof(tp));
    plen = pack_plan(plan, sizeof(plan), &tk, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, tk_ins, 1u, tk_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2) BF16_GEMV_F32 & BF16_GEMM_F32 */
    DfmM4BufBinding gm_ins[2] = {
        make_binding(0u, 0u, 1u * 64u * 4u, 4096u),   /* x: [1, 64] f32 = 256B */
        make_binding(1u, 0u, 16u * 64u * 2u, 4096u)   /* w: [16, 64] bf16 = 2048B */
    };
    DfmM4BufBinding gm_outs[1] = { make_binding(2u, 0u, 1u * 16u * 4u, 4096u) };
    DfmM4Cmd gm;
    memset(&gm, 0, sizeof(gm));
    gm.kernel_id = DFM_M4_K_BF16_GEMV_F32;
    gm.kernel_inplace = 0xFFFFu;
    gm.nargs = 4u;
    gm.params_len = sizeof(M4GemmMixedParams);
    gm.alias_a = 0xFFu;
    gm.alias_b = 0xFFu;
    gm.grid[0] = 8u; gm.grid[1] = 1u; gm.grid[2] = 1u;
    gm.tg[0] = 64u; gm.tg[1] = 1u; gm.tg[2] = 1u;
    gm.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 256u);
    gm.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 2048u);
    gm.args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    gm.args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 64u);
    M4GemmMixedParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.M = 1u; gp.N = 16u; gp.K = 64u; gp.flags = 1u | 2u; gp.batch_count = 1u;
    gp.a_batch_stride = 64u; gp.b_batch_stride = 1024u; gp.out_batch_stride = 16u;
    memcpy(gm.params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), &gm, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, gm_ins, 2u, gm_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject trans_b == 0 on GEMV, M > 8 on GEMV */
    gp.flags = 1u;
    memcpy(gm.params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), &gm, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, gm_ins, 2u, gm_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    gp.flags = 1u | 2u;
    gp.M = 9u;
    memcpy(gm.params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), &gm, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, gm_ins, 2u, gm_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 3) WEIGHTED_COMBINE (bf16 out, f32 weights, bf16 res + donated in-place + optional res_gate) */
    DfmM4BufBinding wc_ins[4] = {
        make_binding(0u, 0u, 2u * 8u * 64u * 2u, 4096u), /* x: [2, 8, 64] bf16 = 2048B */
        make_binding(1u, 0u, 2u * 8u * 4u, 4096u),       /* w: [2, 8] f32 = 64B */
        make_binding(2u, 0u, 2u * 64u * 2u, 4096u),      /* res: [2, 64] bf16 = 256B */
        make_binding(4u, 0u, 2u * 2u, 4096u)             /* res_gate: [2, 1] bf16 = 4B */
    };
    DfmM4BufBinding wc_outs[1] = { make_binding(3u, 0u, 2u * 64u * 2u, 4096u) };
    DfmM4Cmd wc;
    memset(&wc, 0, sizeof(wc));
    wc.kernel_id = DFM_M4_K_WEIGHTED_COMBINE_BF16;
    wc.kernel_inplace = DFM_M4_K_WEIGHTED_COMBINE_BF16_INPLACE;
    wc.nargs = 5u;
    wc.params_len = sizeof(M4WeightedCombineParams);
    wc.alias_a = 2u;
    wc.alias_b = 3u;
    wc.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
    wc.grid[0] = 1u; wc.grid[1] = 2u; wc.grid[2] = 1u;
    wc.tg[0] = 128u; wc.tg[1] = 1u; wc.tg[2] = 1u;
    wc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 2048u);
    wc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 64u);
    wc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 256u);
    wc.args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, 256u);
    wc.args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    M4WeightedCombineParams wp;
    memset(&wp, 0, sizeof(wp));
    wp.m_outer = 2u; wp.k = 8u; wp.d = 64u;
    wp.x_dtype = 0u; wp.w_dtype = 2u; wp.res_dtype = 0u; wp.epilogue = 1u;
    memcpy(wc.params, &wp, sizeof(wp));
    plen = pack_plan(plan, sizeof(plan), &wc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, wc_ins, 4u, wc_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Donated res == out promotes cleanly to INPLACE */
    DfmM4BufBinding wc_outs_don[1] = { wc_ins[2] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, wc_ins, 4u, wc_outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Broadcast sigmoid_mul res_gate (bf16, round=1) succeeds both out-of-place & in-place */
    wc.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 4u);
    wp.res_gate_flags = 2u | (1u << 2) | (0u << 3) | (1u << 5);
    memcpy(wc.params, &wp, sizeof(wp));
    plen = pack_plan(plan, sizeof(plan), &wc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, wc_ins, 4u, wc_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, wc_ins, 4u, wc_outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject reserved res_gate_flags bits and rg_mode == 3 */
    wp.res_gate_flags = 0x80u;
    memcpy(wc.params, &wp, sizeof(wp));
    plen = pack_plan(plan, sizeof(plan), &wc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, wc_ins, 4u, wc_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    wp.res_gate_flags = 3u;
    memcpy(wc.params, &wp, sizeof(wp));
    plen = pack_plan(plan, sizeof(plan), &wc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, wc_ins, 4u, wc_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    wp.res_gate_flags = 0u;
    wc.args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);

    /* Reject mismatched res_dtype when kernel_inplace is set */
    wp.res_dtype = 2u;
    memcpy(wc.params, &wp, sizeof(wp));
    plen = pack_plan(plan, sizeof(plan), &wc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, wc_ins, 4u, wc_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_topk_mixed_gemm_and_weighted_combine_validation\n");
}

static void test_moe_decode_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];

    /* 1) GATHER_QMM_W4G64_DEC (E=4, pairs=2, N=16, K=64, affine, broadcast_t) */
    DfmM4BufBinding d_ins[5] = {
        make_binding(0u, 0u, 1u * 64u * 2u, 4096u),          /* x: [1, 64] bf16 = 128B */
        make_binding(1u, 0u, 4u * 16u * 8u * 4u, 8192u),     /* w: [4, 16, 8] u32 = 2048B */
        make_binding(2u, 0u, 4u * 16u * 1u * 2u, 4096u),     /* s: [4, 16, 1] bf16 = 128B */
        make_binding(3u, 0u, 4u * 16u * 1u * 2u, 4096u),     /* b: [4, 16, 1] bf16 = 128B */
        make_binding(4u, 0u, 2u * 4u, 4096u)                 /* rhs_idx: [2] s32 = 8B */
    };
    DfmM4BufBinding d_outs[1] = { make_binding(5u, 0u, 2u * 16u * 2u, 4096u) };
    DfmM4Cmd dc;
    memset(&dc, 0, sizeof(dc));
    dc.kernel_id = DFM_M4_K_GATHER_QMM_W4G64_DEC_BF16;
    dc.kernel_inplace = 0xFFFFu;
    dc.nargs = 7u;
    dc.params_len = sizeof(M4GatherQmmDecParams);
    dc.alias_a = 0xFFu; dc.alias_b = 0xFFu;
    dc.grid[0] = 1u; dc.grid[1] = 2u; dc.grid[2] = 1u;
    dc.tg[0] = 128u; dc.tg[1] = 1u; dc.tg[2] = 1u;
    dc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 128u);
    dc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 2048u);
    dc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 128u);
    dc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 128u);
    dc.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 8u);
    dc.args[5] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    dc.args[6] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 64u);
    M4GatherQmmDecParams dp;
    memset(&dp, 0, sizeof(dp));
    dp.pairs = 2u; dp.E = 4u; dp.N = 16u; dp.K = 64u; dp.m_lhs = 1u; dp.t_dim = 2u;
    dp.x_mode = 0u; dp.has_bias = 1u; dp.rhs_idx_is_s32 = 1u; dp.lanes_per_row = 8u;
    memcpy(dc.params, &dp, sizeof(dp));
    size_t plen = pack_plan(plan, sizeof(plan), &dc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, d_ins, 5u, d_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject bad lanes_per_row, K % 64 != 0, t_dim == 0 in broadcast_t */
    dp.lanes_per_row = 12u;
    memcpy(dc.params, &dp, sizeof(dp));
    plen = pack_plan(plan, sizeof(plan), &dc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, d_ins, 5u, d_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    dp.lanes_per_row = 8u;
    dp.t_dim = 0u;
    memcpy(dc.params, &dp, sizeof(dp));
    plen = pack_plan(plan, sizeof(plan), &dc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, d_ins, 5u, d_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2) GATHER_QMM_W4G64_GLU (paired, M=2, K_top=2, E=4, N=8, K=64) */
    DfmM4BufBinding g_ins[8] = {
        make_binding(0u, 0u, 2u * 64u * 2u, 4096u),
        make_binding(1u, 0u, 4u * 8u * 8u * 4u, 8192u),
        make_binding(2u, 0u, 4u * 8u * 1u * 2u, 4096u),
        make_binding(3u, 0u, 4u * 8u * 1u * 2u, 4096u),
        make_binding(4u, 0u, 4u * 8u * 8u * 4u, 8192u),
        make_binding(5u, 0u, 4u * 8u * 1u * 2u, 4096u),
        make_binding(6u, 0u, 4u * 8u * 1u * 2u, 4096u),
        make_binding(7u, 0u, 4u * 4u, 4096u)
    };
    DfmM4BufBinding g_outs[1] = { make_binding(8u, 0u, 4u * 8u * 2u, 4096u) };
    DfmM4Cmd gc;
    memset(&gc, 0, sizeof(gc));
    gc.kernel_id = DFM_M4_K_GATHER_QMM_W4G64_GLU_BF16;
    gc.kernel_inplace = 0xFFFFu;
    gc.nargs = 9u;
    gc.params_len = sizeof(M4GatherQmmGluParams);
    gc.alias_a = 0xFFu; gc.alias_b = 0xFFu;
    gc.grid[0] = 1u; gc.grid[1] = 4u; gc.grid[2] = 1u;
    gc.tg[0] = 128u; gc.tg[1] = 1u; gc.tg[2] = 1u;
    gc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 256u);
    gc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 1024u);
    gc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 64u);
    gc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 64u);
    gc.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 1024u);
    gc.args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, 64u);
    gc.args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, 64u);
    gc.args[7] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 7u, 0u, 16u);
    gc.args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 64u);
    M4GatherQmmGluParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.M = 2u; gp.K_top = 2u; gp.E = 4u; gp.N = 8u; gp.K = 64u; gp.w_rows = 8u;
    gp.has_bias = 1u; gp.is_paired = 1u; gp.idx_is_s32 = 1u; gp.lanes_per_row = 16u;
    memcpy(gc.params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), &gc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, g_ins, 8u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject M > 8 and paired non-zero up_off */
    gp.M = 9u;
    memcpy(gc.params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), &gc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, g_ins, 8u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    gp.M = 2u; gp.up_off = 1u;
    memcpy(gc.params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), &gc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, g_ins, 8u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 3) GATHER_QMM_W4G64_COMBINE (with donated residual -> INPLACE + optional res_gate) */
    DfmM4BufBinding c_ins[8] = {
        make_binding(0u, 0u, 2u * 2u * 64u * 2u, 4096u),   /* mid */
        make_binding(1u, 0u, 4u * 16u * 8u * 4u, 8192u),   /* down_w */
        make_binding(2u, 0u, 4u * 16u * 1u * 2u, 4096u),   /* down_s */
        make_binding(3u, 0u, 4u * 16u * 1u * 2u, 4096u),   /* down_b */
        make_binding(4u, 0u, 4u * 4u, 4096u),              /* idx */
        make_binding(5u, 0u, 4u * 4u, 4096u),              /* w_route f32 */
        make_binding(6u, 0u, 2u * 16u * 2u, 4096u),        /* res bf16 */
        make_binding(8u, 0u, 2u * 2u, 4096u)               /* res_gate [2, 1] bf16 */
    };
    DfmM4BufBinding c_outs[1] = { make_binding(7u, 0u, 2u * 16u * 2u, 4096u) };
    DfmM4Cmd cc;
    memset(&cc, 0, sizeof(cc));
    cc.kernel_id = DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16;
    cc.kernel_inplace = DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16_INPLACE;
    cc.nargs = 9u;
    cc.params_len = sizeof(M4GatherQmmCombineParams);
    cc.alias_a = 6u; cc.alias_b = 7u;
    cc.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
    cc.grid[0] = 2u; cc.grid[1] = 2u; cc.grid[2] = 1u;
    cc.tg[0] = 128u; cc.tg[1] = 1u; cc.tg[2] = 1u;
    cc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 512u);
    cc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 2048u);
    cc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 128u);
    cc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 128u);
    cc.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 16u);
    cc.args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, 16u);
    cc.args[6] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 6u, 0u, 64u);
    cc.args[7] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, 64u);
    cc.args[8] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    M4GatherQmmCombineParams cp;
    memset(&cp, 0, sizeof(cp));
    cp.M = 2u; cp.K_top = 2u; cp.E = 4u; cp.N = 16u; cp.K = 64u;
    cp.has_bias = 1u; cp.idx_is_s32 = 1u; cp.w_dtype = 2u; cp.res_dtype = 0u;
    cp.epilogue = 1u; cp.lanes_per_row = 16u;
    memcpy(cc.params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), &cc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 8u, c_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Donated res == out promotes to INPLACE */
    DfmM4BufBinding c_outs_don[1] = { c_ins[6] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 8u, c_outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Broadcast sigmoid_mul res_gate succeeds both out-of-place and in-place */
    cc.args[8] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 7u, 0u, 4u);
    cp.res_gate_flags = 2u | (1u << 2) | (0u << 3) | (1u << 5);
    memcpy(cc.params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), &cc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 8u, c_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 8u, c_outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject res_gate without epilogue */
    cp.epilogue = 0u;
    cc.kernel_inplace = 0xFFFFu; cc.alias_a = 0xFFu; cc.alias_b = 0xFFu; cc.cmd_flags = 0u;
    memcpy(cc.params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), &cc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 8u, c_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cp.epilogue = 1u; cp.res_gate_flags = 0u;
    cc.kernel_inplace = DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16_INPLACE;
    cc.alias_a = 6u; cc.alias_b = 7u; cc.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
    cc.args[8] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);

    /* Reject mismatched res_dtype with kernel_inplace */
    cp.res_dtype = 2u;
    memcpy(cc.params, &cp, sizeof(cp));
    plen = pack_plan(plan, sizeof(plan), &cc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, c_ins, 8u, c_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject unused flags/pad/scalar_b_bits on ELEM_BINARY */
    DfmM4BufBinding eb_ins[2] = {
        make_binding(0u, 0u, 256u, 4096u),
        make_binding(1u, 0u, 256u, 4096u)
    };
    DfmM4BufBinding eb_outs[1] = { make_binding(2u, 0u, 256u, 4096u) };
    DfmM4Cmd eb_cmd = make_elem_binary_cmd(128u, 6u, DFM_M4_K_ELEM_BINARY_BF16, DFM_M4_K_ELEM_BINARY_BF16_INPLACE);
    plen = pack_plan(plan, sizeof(plan), &eb_cmd, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, eb_ins, 2u, eb_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    M4ElemBinaryParams ebp;
    memcpy(&ebp, eb_cmd.params, sizeof(ebp));
    ebp.flags = 2u;
    memcpy(eb_cmd.params, &ebp, sizeof(ebp));
    plen = pack_plan(plan, sizeof(plan), &eb_cmd, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, eb_ins, 2u, eb_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ebp.flags = 0u;
    ebp.pad0 = 1u;
    memcpy(eb_cmd.params, &ebp, sizeof(ebp));
    plen = pack_plan(plan, sizeof(plan), &eb_cmd, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, eb_ins, 2u, eb_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ebp.pad0 = 0u;
    ebp.scalar_b_bits = 0x3F800000u; /* non-zero scalar_b_bits without flags bit 0 */
    memcpy(eb_cmd.params, &ebp, sizeof(ebp));
    plen = pack_plan(plan, sizeof(plan), &eb_cmd, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, eb_ins, 2u, eb_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_moe_decode_validation\n");
}

static void test_moe_prefill_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 2u * sizeof(DfmM4Cmd)];

    /* Two-command shared-scratch plan: MOE_ROUTE_PLAN -> GATHER_QMM_W4G64_EXPERT_BF16 */
    uint32_t pairs = 128u, E = 8u, N = 96u, K = 64u, bm = 32u;
    uint32_t max_tiles = (pairs / bm) + E + 1u; /* 4 + 8 + 1 = 13 */
    uint64_t sp_bytes = (uint64_t)pairs * 4u;        /* 512B */
    uint64_t td_off = 512u;
    uint64_t td_bytes = (uint64_t)max_tiles * 16u;   /* 208B */
    uint64_t nt_off = 768u;
    uint64_t scr_bytes = 1024u;

    DfmM4BufBinding ins[5] = {
        make_binding(0u, 0u, 16u * K * 2u, 4096u),            /* x: [16, 64] bf16 */
        make_binding(1u, 0u, E * N * (K / 8u) * 4u, 65536u),  /* w */
        make_binding(2u, 0u, E * N * (K / 64u) * 2u, 4096u),  /* s */
        make_binding(3u, 0u, E * N * (K / 64u) * 2u, 4096u),  /* b */
        make_binding(4u, 0u, pairs * 4u, 4096u)               /* rhs_idx s32 */
    };
    DfmM4BufBinding outs[1] = { make_binding(5u, 0u, pairs * N * 2u, 65536u) };
    DfmM4BufBinding scr = make_binding(6u, 0u, scr_bytes, 4096u);

    DfmM4Cmd cmds[2];
    memset(cmds, 0, sizeof(cmds));

    /* Cmd 0: MOE_ROUTE_PLAN */
    cmds[0].kernel_id = DFM_M4_K_MOE_ROUTE_PLAN;
    cmds[0].kernel_inplace = 0xFFFFu;
    cmds[0].nargs = 4u;
    cmds[0].params_len = sizeof(M4MoeRoutePlanParams);
    cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
    cmds[0].grid[0] = 1u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
    cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
    cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, pairs * 4u);
    cmds[0].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, sp_bytes);
    cmds[0].args[2] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, td_off, td_bytes);
    cmds[0].args[3] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, nt_off, 4u);
    M4MoeRoutePlanParams rp;
    memset(&rp, 0, sizeof(rp));
    rp.pairs = pairs; rp.E = E; rp.bm = bm; rp.max_tiles = max_tiles; rp.idx_is_s32 = 1u;
    memcpy(cmds[0].params, &rp, sizeof(rp));

    /* Cmd 1: GATHER_QMM_W4G64_EXPERT_BF16 */
    cmds[1].kernel_id = DFM_M4_K_GATHER_QMM_W4G64_EXPERT_BF16;
    cmds[1].kernel_inplace = 0xFFFFu;
    cmds[1].nargs = 9u;
    cmds[1].params_len = sizeof(M4GatherQmmExpertParams);
    cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
    cmds[1].grid[0] = max_tiles; cmds[1].grid[1] = 2u; cmds[1].grid[2] = 1u;
    cmds[1].tg[0] = 128u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
    cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 16u * K * 2u);
    cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, E * N * (K / 8u) * 4u);
    cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, E * N * (K / 64u) * 2u);
    cmds[1].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, E * N * (K / 64u) * 2u);
    cmds[1].args[4] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, sp_bytes);
    cmds[1].args[5] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, td_off, td_bytes);
    cmds[1].args[6] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, nt_off, 4u);
    cmds[1].args[7] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    cmds[1].args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, pairs * N * 2u);
    M4GatherQmmExpertParams ep;
    memset(&ep, 0, sizeof(ep));
    ep.pairs = pairs; ep.E = E; ep.N = N; ep.K = K; ep.m_lhs = 16u; ep.t_dim = 8u;
    ep.x_mode = 0u; ep.has_bias = 1u; ep.bm = bm; ep.max_tiles = max_tiles;
    memcpy(cmds[1].params, &ep, sizeof(ep));

    size_t plen = pack_plan(plan, sizeof(plan), cmds, 2u, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, &scr, NULL, NULL) == DFM_M4_OK);

    /* Reject uninitialized routing scratch (EXPERT alone without ROUTE_PLAN) */
    plen = pack_plan(plan, sizeof(plan), &cmds[1], 1u, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject E > 1024 and wrong max_tiles in MOE_ROUTE_PLAN */
    rp.E = 1025u;
    memcpy(cmds[0].params, &rp, sizeof(rp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);
    rp.E = E; rp.max_tiles = max_tiles - 1u;
    memcpy(cmds[0].params, &rp, sizeof(rp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);
    rp.max_tiles = max_tiles;
    memcpy(cmds[0].params, &rp, sizeof(rp));

    /* Reject EXPERT with crafted max_tiles = 1 even after valid MOE_ROUTE_PLAN */
    ep.max_tiles = 1u;
    cmds[1].grid[0] = 1u;
    cmds[1].args[5].length = 16u;
    memcpy(cmds[1].params, &ep, sizeof(ep));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);
    ep.max_tiles = max_tiles;
    cmds[1].grid[0] = max_tiles;
    cmds[1].args[5].length = td_bytes;
    memcpy(cmds[1].params, &ep, sizeof(ep));

    /* Accept valid bm = 16 plan and reject mismatched/unsupported bm and swapped grid */
    {
        uint32_t bm16 = 16u;
        uint32_t mt16 = (pairs / bm16) + E + 1u; /* 8 + 8 + 1 = 17 */
        uint64_t td16_b = (uint64_t)mt16 * 16u;  /* 272B */
        uint64_t nt16_off = 1024u;
        uint64_t scr16_b = 1280u;
        DfmM4BufBinding scr16 = make_binding(6u, 0u, scr16_b, 4096u);
        DfmM4Cmd c16[2];
        memcpy(c16, cmds, sizeof(c16));
        c16[0].args[2] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, td_off, td16_b);
        c16[0].args[3] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, nt16_off, 4u);
        M4MoeRoutePlanParams rp16 = rp;
        rp16.bm = bm16; rp16.max_tiles = mt16;
        memcpy(c16[0].params, &rp16, sizeof(rp16));
        c16[1].grid[0] = mt16; c16[1].grid[1] = 2u;
        c16[1].args[5] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, td_off, td16_b);
        c16[1].args[6] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, nt16_off, 4u);
        M4GatherQmmExpertParams ep16 = ep;
        ep16.bm = bm16; ep16.max_tiles = mt16;
        memcpy(c16[1].params, &ep16, sizeof(ep16));
        plen = pack_plan(plan, sizeof(plan), c16, 2u, scr16_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, &scr16, NULL, NULL) == DFM_M4_OK);

        /* Reject swapped grid (grid_n, max_tiles) */
        c16[1].grid[0] = 2u; c16[1].grid[1] = mt16;
        plen = pack_plan(plan, sizeof(plan), c16, 2u, scr16_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, &scr16, NULL, NULL) == DFM_M4_E_BOUNDS);
        c16[1].grid[0] = mt16; c16[1].grid[1] = 2u;

        /* Reject invalid bm (e.g. bm = 8) */
        rp16.bm = 8u;
        memcpy(c16[0].params, &rp16, sizeof(rp16));
        plen = pack_plan(plan, sizeof(plan), c16, 2u, scr16_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, &scr16, NULL, NULL) == DFM_M4_E_BOUNDS);
        rp16.bm = bm16;
        memcpy(c16[0].params, &rp16, sizeof(rp16));

        /* Reject mismatched bm between MOE_ROUTE_PLAN (16) and EXPERT (32) */
        ep16.bm = 32u;
        memcpy(c16[1].params, &ep16, sizeof(ep16));
        plen = pack_plan(plan, sizeof(plan), c16, 2u, scr16_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs, 1u, &scr16, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* Reject EXPERT reading untrusted scratch initialized via COPY_BYTES (no matching MOE_ROUTE_PLAN) */
    uint8_t plan3[sizeof(DfmM4PlanHdr) + 3u * sizeof(DfmM4Cmd)];
    DfmM4Cmd bogus[2];
    bogus[0] = make_copy_cmd(DFM_M4_SPACE_IN, 1u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 0u, scr_bytes, 0);
    bogus[1] = cmds[1];
    plen = pack_plan(plan3, sizeof(plan3), bogus, 2u, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan3, plen, ins, 5u, outs, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject EXPERT when an intervening write clobbers MOE_ROUTE_PLAN num_tiles scratch */
    DfmM4Cmd clobber[3];
    clobber[0] = cmds[0];
    clobber[1] = make_copy_cmd(DFM_M4_SPACE_IN, 4u, 0u, DFM_M4_SPACE_SCRATCH, 0u, nt_off, 4u, 0);
    clobber[2] = cmds[1];
    plen = pack_plan(plan3, sizeof(plan3), clobber, 3u, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan3, plen, ins, 5u, outs, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_moe_prefill_validation\n");
}

static void test_qkv_post_ex_and_flash_gqa_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 3u * sizeof(DfmM4Cmd)];

    /* 1) QKV_POST_EX (merged packed projection, interleaved gate, Q+K norm, partial RoPE, dynamic pos, donated KV cache) */
    uint32_t B = 1u, T = 2u, H_q = 4u, H_kv = 2u, D = 64u, cap = 16u;
    uint32_t proj_dim = H_q * 2u * D + H_kv * D + H_kv * D; /* 768 */
    uint64_t proj_b = (uint64_t)B * T * proj_dim * 2u;
    uint64_t q_out_b = (uint64_t)B * H_q * T * D * 2u;
    uint64_t kv_b = (uint64_t)B * H_kv * cap * D * 2u;
    uint64_t gam_b = (uint64_t)D * 2u;

    DfmM4BufBinding q_ins[6] = {
        make_binding(0u, 0u, proj_b, 8192u),   /* 0: packed proj */
        make_binding(1u, 0u, gam_b, 4096u),    /* 1: q_gam */
        make_binding(2u, 0u, gam_b, 4096u),    /* 2: k_gam */
        make_binding(3u, 0u, 8u, 4096u),       /* 3: pos s64 */
        make_binding(4u, 0u, kv_b, 16384u),    /* 4: k_cache_in */
        make_binding(5u, 0u, kv_b, 16384u)     /* 5: v_cache_in */
    };
    DfmM4BufBinding q_outs[4] = {
        make_binding(10u, 0u, q_out_b, 8192u), /* 0: q_out */
        make_binding(11u, 0u, q_out_b, 8192u), /* 1: gate_out */
        make_binding(12u, 0u, kv_b, 16384u),   /* 2: k_cache_out */
        make_binding(13u, 0u, kv_b, 16384u)    /* 3: v_cache_out */
    };

    DfmM4Cmd qcmds[3];
    qcmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 4u, 0u, DFM_M4_SPACE_OUT, 2u, 0u, kv_b, 1);
    qcmds[1] = make_copy_cmd(DFM_M4_SPACE_IN, 5u, 0u, DFM_M4_SPACE_OUT, 3u, 0u, kv_b, 1);
    memset(&qcmds[2], 0, sizeof(qcmds[2]));
    qcmds[2].kernel_id = DFM_M4_K_QKV_POST_EX_BF16;
    qcmds[2].kernel_inplace = 0xFFFFu;
    qcmds[2].nargs = 10u;
    qcmds[2].params_len = sizeof(M4QkvPostExParams);
    qcmds[2].alias_a = 0xFFu; qcmds[2].alias_b = 0xFFu;
    qcmds[2].grid[0] = (uint32_t)dfm_m4_ceil_div_u64((uint64_t)B * T * (H_q + 2u * H_kv), 4u);
    qcmds[2].grid[1] = 1u; qcmds[2].grid[2] = 1u;
    qcmds[2].tg[0] = 128u; qcmds[2].tg[1] = 1u; qcmds[2].tg[2] = 1u;
    qcmds[2].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, proj_b);
    qcmds[2].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, proj_b);
    qcmds[2].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, proj_b);
    qcmds[2].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, gam_b);
    qcmds[2].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, gam_b);
    qcmds[2].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 8u);
    qcmds[2].args[6] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, q_out_b);
    qcmds[2].args[7] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, q_out_b);
    qcmds[2].args[8] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 2u, 0u, kv_b);
    qcmds[2].args[9] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 3u, 0u, kv_b);

    M4QkvPostExParams qp;
    memset(&qp, 0, sizeof(qp));
    qp.B = B; qp.T = T; qp.H_q = H_q; qp.H_kv = H_kv; qp.D = D; qp.rotary_dim = 32u;
    qp.capacity = cap;
    qp.q_tok_stride = proj_dim; qp.q_off = 0u; qp.q_head_stride = 2u * D;
    qp.k_tok_stride = proj_dim; qp.k_off = H_q * 2u * D;
    qp.v_tok_stride = proj_dim; qp.v_off = H_q * 2u * D + H_kv * D;
    qp.flags = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) |
               (1u << 6) | (1u << 9);
    qp.q_eps_bits = 0x358637BDu; qp.k_eps_bits = 0x358637BDu;
    qp.log2_theta_bits = 0x41B9D3A6u; qp.rope_scale_bits = 0x3F800000u;
    memcpy(qcmds[2].params, &qp, sizeof(qp));

    uint32_t active = 0u;
    size_t plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 3u);

    /* Donated KV caches skip both COPY_BYTES -> active == 1 */
    DfmM4BufBinding q_outs_don[4] = { q_outs[0], q_outs[1], q_ins[4], q_ins[5] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs_don, 4u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 1u);

    /* Without preceding COPY_BYTES, partial-write KV caches leave outputs undefined -> BOUNDS */
    plen = pack_plan(plan, sizeof(plan), &qcmds[2], 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject odd rotary_dim, q_head_stride < 2*D with gate, non-zero pad, and dynamic capacity < T */
    qp.rotary_dim = 31u;
    memcpy(qcmds[2].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.rotary_dim = 32u;
    qp.q_head_stride = D;
    memcpy(qcmds[2].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.q_head_stride = 2u * D;
    qp.pad0 = 1u;
    memcpy(qcmds[2].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.pad0 = 0u;
    qp.pad1 = 1u;
    memcpy(qcmds[2].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.pad1 = 0u;
    qp.capacity = T - 1u;
    memcpy(qcmds[2].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.capacity = cap;
    memcpy(qcmds[2].params, &qp, sizeof(qp));

    /* Accept pos_tree_depths (bit 13) with {1 + T} pos_buf (s64 and s32), reject undersized or without pos_buf */
    qp.flags |= (1u << 13);
    memcpy(qcmds[2].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    q_ins[3].logical_len = (uint64_t)(1u + T) * 8u;
    qcmds[2].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, (uint64_t)(1u + T) * 8u);
    plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_OK);
    qp.flags |= (1u << 10); /* s32 */
    q_ins[3].logical_len = (uint64_t)(1u + T) * 4u;
    qcmds[2].args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, (uint64_t)(1u + T) * 4u);
    memcpy(qcmds[2].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_OK);
    qp.flags &= ~((1u << 9) | (1u << 10)); /* pos_tree_depths without has_pos_buf -> BOUNDS */
    memcpy(qcmds[2].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), qcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, q_ins, 6u, q_outs, 4u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2) FLASH_DECODE_GQA + FLASH_DECODE_GQA_COMBINE (2 splits, sparse + gate) */
    uint32_t fd_D = 256u, fd_Hq = 16u, fd_Hkv = 2u, fd_Sq = 1u, fd_C = 64u, fd_sel = 16u, splits = 2u;
    uint64_t fd_q_b = (uint64_t)fd_Hq * fd_Sq * fd_D * 2u;
    uint64_t fd_kv_b = (uint64_t)fd_Hkv * fd_C * fd_D * 2u;
    uint64_t fd_sel_b = (uint64_t)fd_Sq * fd_sel * 4u;
    uint64_t po_b = (uint64_t)fd_Hq * fd_Sq * splits * fd_D * 4u;
    uint64_t pml_b = (uint64_t)fd_Hq * fd_Sq * splits * 2u * 4u;
    uint64_t po_stride = (po_b + 255u) & ~255ULL;
    uint64_t scr_b = po_stride + ((pml_b + 255u) & ~255ULL);

    DfmM4BufBinding f_ins[6] = {
        make_binding(0u, 0u, fd_q_b, 16384u),
        make_binding(1u, 0u, fd_kv_b, 131072u),
        make_binding(2u, 0u, fd_kv_b, 131072u),
        make_binding(3u, 0u, 8u, 4096u),
        make_binding(4u, 0u, fd_sel_b, 4096u),
        make_binding(5u, 0u, fd_q_b, 16384u)
    };
    DfmM4BufBinding f_outs[1] = { make_binding(10u, 0u, fd_q_b, 16384u) };
    DfmM4BufBinding f_scr = make_binding(20u, 0u, scr_b, 131072u);

    DfmM4Cmd fcmds[2];
    memset(fcmds, 0, sizeof(fcmds));
    fcmds[0].kernel_id = DFM_M4_K_FLASH_DECODE_GQA_BF16;
    fcmds[0].kernel_inplace = 0xFFFFu;
    fcmds[0].nargs = 9u;
    fcmds[0].params_len = sizeof(M4FlashDecodeGqaParams);
    fcmds[0].alias_a = 0xFFu; fcmds[0].alias_b = 0xFFu;
    fcmds[0].grid[0] = fd_Hkv * fd_Sq; fcmds[0].grid[1] = splits; fcmds[0].grid[2] = 1u;
    fcmds[0].tg[0] = 128u; fcmds[0].tg[1] = 1u; fcmds[0].tg[2] = 1u;
    fcmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, fd_q_b);
    fcmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, fd_kv_b);
    fcmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, fd_kv_b);
    fcmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 8u);
    fcmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, fd_sel_b);
    fcmds[0].args[5] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    fcmds[0].args[6] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, po_b);
    fcmds[0].args[7] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, po_stride, pml_b);
    fcmds[0].args[8] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);

    fcmds[1].kernel_id = DFM_M4_K_FLASH_DECODE_GQA_COMBINE_BF16;
    fcmds[1].kernel_inplace = 0xFFFFu;
    fcmds[1].nargs = 4u;
    fcmds[1].params_len = sizeof(M4FlashDecodeGqaParams);
    fcmds[1].alias_a = 0xFFu; fcmds[1].alias_b = 0xFFu;
    fcmds[1].grid[0] = fd_Hq * fd_Sq; fcmds[1].grid[1] = 1u; fcmds[1].grid[2] = 1u;
    fcmds[1].tg[0] = 128u; fcmds[1].tg[1] = 1u; fcmds[1].tg[2] = 1u;
    fcmds[1].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, po_b);
    fcmds[1].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, po_stride, pml_b);
    fcmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, fd_q_b);
    fcmds[1].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, fd_q_b);

    M4FlashDecodeGqaParams fp;
    memset(&fp, 0, sizeof(fp));
    fp.B = 1u; fp.H_q = fd_Hq; fp.H_kv = fd_Hkv; fp.S_q = fd_Sq; fp.capacity = fd_C;
    fp.D = fd_D; fp.num_splits = splits; fp.sel_len = fd_sel; fp.scale_bits = 0x3D800000u;
    fp.flags = (1u << 2) | (1u << 3) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 10);
    memcpy(fcmds[0].params, &fp, sizeof(fp));
    memcpy(fcmds[1].params, &fp, sizeof(fp));

    plen = pack_plan(plan, sizeof(plan), fcmds, 2u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 6u, f_outs, 1u, &f_scr, NULL, NULL) == DFM_M4_OK);

    /* Reject G > 16 and sparse+mask conflict */
    fp.H_q = 34u;
    memcpy(fcmds[0].params, &fp, sizeof(fp));
    plen = pack_plan(plan, sizeof(plan), fcmds, 2u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 6u, f_outs, 1u, &f_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
    fp.H_q = fd_Hq;
    fp.flags |= (1u << 8);
    memcpy(fcmds[0].params, &fp, sizeof(fp));
    plen = pack_plan(plan, sizeof(plan), fcmds, 2u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 6u, f_outs, 1u, &f_scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Accept tree_mask_u32 (bit 12) across split+combine, reject S_q > 32, missing pos, or sparse/mask conflict */
    fp.sel_len = 0u;
    fp.flags = (1u << 3) | (1u << 6) | (1u << 7) | (1u << 10) | (1u << 11) | (1u << 12);
    fcmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, (uint64_t)fd_Sq * 4u);
    memcpy(fcmds[0].params, &fp, sizeof(fp));
    memcpy(fcmds[1].params, &fp, sizeof(fp));
    plen = pack_plan(plan, sizeof(plan), fcmds, 2u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 6u, f_outs, 1u, &f_scr, NULL, NULL) == DFM_M4_OK);
    /* Static pos (has_vis_pos without has_pos_buf) accepted */
    fp.flags = (1u << 6) | (1u << 7) | (1u << 10) | (1u << 11) | (1u << 12);
    fcmds[0].args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    memcpy(fcmds[0].params, &fp, sizeof(fp));
    memcpy(fcmds[1].params, &fp, sizeof(fp));
    plen = pack_plan(plan, sizeof(plan), fcmds, 2u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 6u, f_outs, 1u, &f_scr, NULL, NULL) == DFM_M4_OK);
    /* Reject tree_mask_u32 without has_pos_buf or has_vis_pos */
    fp.flags &= ~(1u << 11);
    memcpy(fcmds[0].params, &fp, sizeof(fp));
    plen = pack_plan(plan, sizeof(plan), fcmds, 2u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 6u, f_outs, 1u, &f_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
    /* Reject tree_mask_u32 with undersized mask buffer or S_q > 32 */
    fp.flags |= (1u << 11);
    fcmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 2u);
    memcpy(fcmds[0].params, &fp, sizeof(fp));
    plen = pack_plan(plan, sizeof(plan), fcmds, 2u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 6u, f_outs, 1u, &f_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
    fcmds[0].args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 33u * 4u);
    fp.S_q = 33u;
    fcmds[0].grid[0] = fd_Hkv * 33u;
    memcpy(fcmds[0].params, &fp, sizeof(fp));
    plen = pack_plan(plan, sizeof(plan), fcmds, 2u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, f_ins, 6u, f_outs, 1u, &f_scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 3) FLASH_PREFILL_D256 (dense causal + sparse GQA-packed) */
    uint32_t pf_Sq = 32u;
    uint64_t pf_q_b = (uint64_t)fd_Hq * pf_Sq * fd_D * 2u;
    uint64_t pf_sel_b = (uint64_t)pf_Sq * fd_sel * 4u;
    DfmM4BufBinding p_ins[6] = {
        make_binding(0u, 0u, pf_q_b, 524288u),
        make_binding(1u, 0u, fd_kv_b, 131072u),
        make_binding(2u, 0u, fd_kv_b, 131072u),
        make_binding(3u, 0u, 8u, 4096u),
        make_binding(4u, 0u, pf_sel_b, 8192u),
        make_binding(5u, 0u, pf_q_b, 524288u)
    };
    DfmM4BufBinding p_outs[1] = { make_binding(10u, 0u, pf_q_b, 524288u) };
    DfmM4Cmd pc;
    memset(&pc, 0, sizeof(pc));
    pc.kernel_id = DFM_M4_K_FLASH_PREFILL_D256_BF16;
    pc.kernel_inplace = 0xFFFFu;
    pc.nargs = 7u;
    pc.params_len = sizeof(M4FlashPrefillD256Params);
    pc.alias_a = 0xFFu; pc.alias_b = 0xFFu;
    pc.grid[0] = 2u; pc.grid[1] = fd_Hq; pc.grid[2] = 1u;
    pc.tg[0] = 128u; pc.tg[1] = 1u; pc.tg[2] = 1u;
    pc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, pf_q_b);
    pc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, fd_kv_b);
    pc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, fd_kv_b);
    pc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 8u);
    pc.args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    pc.args[5] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 5u, 0u, pf_q_b);
    pc.args[6] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, pf_q_b);
    M4FlashPrefillD256Params pp;
    memset(&pp, 0, sizeof(pp));
    pp.B = 1u; pp.H_q = fd_Hq; pp.H_kv = fd_Hkv; pp.S_q = pf_Sq; pp.capacity = fd_C;
    pp.scale_bits = 0x3D800000u;
    pp.flags = (1u << 2) | (1u << 3) | (1u << 6) | (1u << 7) | (1u << 10);
    memcpy(pc.params, &pp, sizeof(pp));
    plen = pack_plan(plan, sizeof(plan), &pc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, p_ins, 6u, p_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Sparse prefill requires grid = {S_q, B * H_kv, 1} and sel_len > 0 */
    pp.flags |= (1u << 5);
    pp.sel_len = fd_sel;
    pc.grid[0] = pf_Sq; pc.grid[1] = fd_Hkv;
    pc.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, pf_sel_b);
    memcpy(pc.params, &pp, sizeof(pp));
    plen = pack_plan(plan, sizeof(plan), &pc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, p_ins, 6u, p_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject dense grid on sparse mode */
    pc.grid[0] = 2u; pc.grid[1] = fd_Hq;
    plen = pack_plan(plan, sizeof(plan), &pc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, p_ins, 6u, p_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_qkv_post_ex_and_flash_gqa_validation\n");
}

static void test_key_compress_and_block_sparse_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 3u * sizeof(DfmM4Cmd)];

    /* 1) KEY_COMPRESS_APPEND (2 COPY_BYTES + KEY_COMPRESS_APPEND_BF16, donated & refused) */
    uint32_t B = 1u, T = 4u, D = 128u, r = 4u, cap = 64u;
    uint64_t raw_b = (uint64_t)B * T * D * 2u;
    uint64_t gam_b = (uint64_t)D * 2u;
    uint64_t cache_b = (uint64_t)B * cap * D * 2u;

    DfmM4BufBinding k_ins[5] = {
        make_binding(0u, 0u, raw_b, 4096u),
        make_binding(1u, 0u, gam_b, 4096u),
        make_binding(2u, 0u, 8u, 4096u),
        make_binding(3u, 0u, cache_b, 32768u),
        make_binding(4u, 0u, cache_b, 32768u)
    };
    DfmM4BufBinding k_outs[2] = {
        make_binding(10u, 0u, cache_b, 32768u),
        make_binding(11u, 0u, cache_b, 32768u)
    };
    DfmM4Cmd kcmds[3];
    kcmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 3u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, cache_b, 1);
    kcmds[1] = make_copy_cmd(DFM_M4_SPACE_IN, 4u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, cache_b, 1);
    memset(&kcmds[2], 0, sizeof(kcmds[2]));
    kcmds[2].kernel_id = DFM_M4_K_KEY_COMPRESS_APPEND_BF16;
    kcmds[2].kernel_inplace = 0xFFFFu;
    kcmds[2].nargs = 5u;
    kcmds[2].params_len = sizeof(M4KeyCompressAppendParams);
    kcmds[2].alias_a = 0xFFu; kcmds[2].alias_b = 0xFFu;
    kcmds[2].grid[0] = B * T; kcmds[2].grid[1] = 1u; kcmds[2].grid[2] = 1u;
    kcmds[2].tg[0] = 32u; kcmds[2].tg[1] = 1u; kcmds[2].tg[2] = 1u;
    kcmds[2].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, raw_b);
    kcmds[2].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, gam_b);
    kcmds[2].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 8u);
    kcmds[2].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, cache_b);
    kcmds[2].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, cache_b);
    M4KeyCompressAppendParams kp;
    memset(&kp, 0, sizeof(kp));
    kp.B = B; kp.T = T; kp.D = D; kp.rotary_dim = 64u; kp.compress_ratio = r; kp.capacity = cap;
    kp.flags = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3);
    kp.eps_bits = 0x358637BDu;
    kp.log2_theta_bits = 0x41B9D3A6u;
    kp.rope_scale_bits = 0x3F800000u;
    memcpy(kcmds[2].params, &kp, sizeof(kp));

    uint32_t active = 0u;
    size_t plen = pack_plan(plan, sizeof(plan), kcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs, 2u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 3u);

    /* Donated raw_cache + block_cache skip both COPY_BYTES -> active == 1 */
    DfmM4BufBinding k_outs_don[2] = { k_ins[3], k_ins[4] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs_don, 2u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 1u);

    /* Partial write without preceding COPY_BYTES leaves outputs undefined -> BOUNDS */
    plen = pack_plan(plan, sizeof(plan), &kcmds[2], 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject compress_ratio == 0, odd rotary_dim, non-zero pad */
    kp.compress_ratio = 0u;
    memcpy(kcmds[2].params, &kp, sizeof(kp));
    plen = pack_plan(plan, sizeof(plan), kcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    kp.compress_ratio = r;
    kp.rotary_dim = 63u;
    memcpy(kcmds[2].params, &kp, sizeof(kp));
    plen = pack_plan(plan, sizeof(plan), kcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    kp.rotary_dim = 64u;
    kp.pad0 = 1u;
    memcpy(kcmds[2].params, &kp, sizeof(kp));
    plen = pack_plan(plan, sizeof(plan), kcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    kp.pad0 = 0u;
    kp.pad1 = 1u;
    memcpy(kcmds[2].params, &kp, sizeof(kp));
    plen = pack_plan(plan, sizeof(plan), kcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    kp.pad1 = 0u;
    memcpy(kcmds[2].params, &kp, sizeof(kp));

    /* Accept pos_tree_depths (bit 7) on KEY_COMPRESS_APPEND with {1 + T} pos_buf, reject undersized or without pos_buf */
    kp.flags |= (1u << 7);
    memcpy(kcmds[2].params, &kp, sizeof(kp));
    plen = pack_plan(plan, sizeof(plan), kcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    k_ins[2].logical_len = (uint64_t)(1u + T) * 8u;
    kcmds[2].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, (uint64_t)(1u + T) * 8u);
    plen = pack_plan(plan, sizeof(plan), kcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs, 2u, NULL, NULL, NULL) == DFM_M4_OK);
    kp.flags &= ~(1u << 3);
    memcpy(kcmds[2].params, &kp, sizeof(kp));
    plen = pack_plan(plan, sizeof(plan), kcmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, k_ins, 5u, k_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2) BLOCK_SCORE_RELU + TOPK_SELECT_LARGE_F32 via shared scratch */
    uint32_t H_idx = 4u, K_top = 8u, max_blocks = cap / r;
    uint64_t q_b = (uint64_t)B * T * H_idx * D * 2u;
    uint64_t sc_b = (uint64_t)B * T * max_blocks * 4u;
    uint64_t sel_b = (uint64_t)B * T * (K_top + 1u) * r * 4u;

    DfmM4BufBinding s_ins[4] = {
        make_binding(0u, 0u, q_b, 8192u),
        make_binding(1u, 0u, gam_b, 4096u),
        make_binding(2u, 0u, cache_b, 32768u),
        make_binding(3u, 0u, 8u, 4096u)
    };
    DfmM4BufBinding s_outs[1] = { make_binding(10u, 0u, sel_b, 8192u) };
    DfmM4BufBinding s_scr = make_binding(20u, 0u, sc_b, 4096u);

    DfmM4Cmd scmds[2];
    memset(scmds, 0, sizeof(scmds));
    scmds[0].kernel_id = DFM_M4_K_BLOCK_SCORE_RELU_BF16;
    scmds[0].kernel_inplace = 0xFFFFu;
    scmds[0].nargs = 5u;
    scmds[0].params_len = sizeof(M4BlockScoreReluParams);
    scmds[0].alias_a = 0xFFu; scmds[0].alias_b = 0xFFu;
    scmds[0].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(max_blocks, 32u);
    scmds[0].grid[1] = B * T; scmds[0].grid[2] = 1u;
    scmds[0].tg[0] = 128u; scmds[0].tg[1] = 1u; scmds[0].tg[2] = 1u;
    scmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, q_b);
    scmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, gam_b);
    scmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, cache_b);
    scmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 8u);
    scmds[0].args[4] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, sc_b);
    M4BlockScoreReluParams bp;
    memset(&bp, 0, sizeof(bp));
    bp.B = B; bp.T = T; bp.H_idx = H_idx; bp.D_idx = D; bp.rotary_dim = 64u;
    bp.compress_ratio = r; bp.block_topk = K_top; bp.budget = K_top * r;
    bp.capacity = cap; bp.max_blocks = max_blocks;
    bp.flags = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3);
    bp.eps_bits = 0x358637BDu;
    bp.log2_theta_bits = 0x41B9D3A6u;
    bp.rope_scale_bits = 0x3F800000u;
    memcpy(scmds[0].params, &bp, sizeof(bp));

    scmds[1].kernel_id = DFM_M4_K_TOPK_SELECT_LARGE_F32;
    scmds[1].kernel_inplace = 0xFFFFu;
    scmds[1].nargs = 3u;
    scmds[1].params_len = sizeof(M4TopkSelectLargeParams);
    scmds[1].alias_a = 0xFFu; scmds[1].alias_b = 0xFFu;
    scmds[1].grid[0] = B * T; scmds[1].grid[1] = 1u; scmds[1].grid[2] = 1u;
    scmds[1].tg[0] = 256u; scmds[1].tg[1] = 1u; scmds[1].tg[2] = 1u;
    scmds[1].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, sc_b);
    scmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 8u);
    scmds[1].args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, sel_b);
    M4TopkSelectLargeParams tp;
    memset(&tp, 0, sizeof(tp));
    tp.B = B; tp.T = T; tp.compress_ratio = r; tp.block_topk = K_top; tp.budget = K_top * r;
    tp.capacity = cap; tp.max_blocks = max_blocks; tp.flags = 1u;
    memcpy(scmds[1].params, &tp, sizeof(tp));

    plen = pack_plan(plan, sizeof(plan), scmds, 2u, sc_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, s_ins, 4u, s_outs, 1u, &s_scr, NULL, NULL) == DFM_M4_OK);

    /* Reject TOPK_SELECT alone reading uninitialized scores scratch */
    plen = pack_plan(plan, sizeof(plan), &scmds[1], 1u, sc_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, s_ins, 4u, s_outs, 1u, &s_scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject H_idx > 16 and mismatched max_blocks */
    bp.H_idx = 17u;
    memcpy(scmds[0].params, &bp, sizeof(bp));
    plen = pack_plan(plan, sizeof(plan), scmds, 2u, sc_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, s_ins, 4u, s_outs, 1u, &s_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
    bp.H_idx = H_idx;
    bp.max_blocks = max_blocks - 1u;
    memcpy(scmds[0].params, &bp, sizeof(bp));
    plen = pack_plan(plan, sizeof(plan), scmds, 2u, sc_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, s_ins, 4u, s_outs, 1u, &s_scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_key_compress_and_block_sparse_validation\n");
}

static void test_group_mix_bcast_add_and_splitk_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 2u * sizeof(DfmM4Cmd)];

    /* 1) ELEM_UNARY op == 10 (scaled SiLU) */
    DfmM4BufBinding u_ins[1] = { make_binding(0u, 0u, 256u * 2u, 4096u) };
    DfmM4BufBinding u_outs[1] = { make_binding(1u, 0u, 256u * 2u, 4096u) };
    DfmM4Cmd uc;
    memset(&uc, 0, sizeof(uc));
    uc.kernel_id = DFM_M4_K_ELEM_UNARY_BF16;
    uc.kernel_inplace = DFM_M4_K_ELEM_UNARY_BF16_INPLACE;
    uc.nargs = 2u;
    uc.params_len = sizeof(M4ElemUnaryParams);
    uc.alias_a = 0u; uc.alias_b = 1u;
    uc.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
    uc.grid[0] = 1u; uc.grid[1] = 1u; uc.grid[2] = 1u;
    uc.tg[0] = 256u; uc.tg[1] = 1u; uc.tg[2] = 1u;
    uc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 512u);
    uc.args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, 512u);
    M4ElemUnaryParams up;
    memset(&up, 0, sizeof(up));
    up.total_elems = 256u; up.op = 10u; up.pad0 = 0x40800000u; /* 4.0f */
    memcpy(uc.params, &up, sizeof(up));
    size_t plen = pack_plan(plan, sizeof(plan), &uc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 1u, u_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    up.pad0 = 0u; /* div == 0 rejected */
    memcpy(uc.params, &up, sizeof(up));
    plen = pack_plan(plan, sizeof(plan), &uc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 1u, u_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    up.op = 2u; up.pad0 = 0x40800000u; /* pad0 must be 0 when op < 10 */
    memcpy(uc.params, &up, sizeof(up));
    plen = pack_plan(plan, sizeof(plan), &uc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 1u, u_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    /* F16 op 10 rejects F32 divisors that underflow to half(0) or overflow to half(inf) */
    uc.kernel_id = DFM_M4_K_ELEM_UNARY_F16;
    uc.kernel_inplace = DFM_M4_K_ELEM_UNARY_F16_INPLACE;
    up.op = 10u; up.pad0 = 0x30800000u; /* 2^-30 -> half(0) */
    memcpy(uc.params, &up, sizeof(up));
    plen = pack_plan(plan, sizeof(plan), &uc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 1u, u_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    up.pad0 = 0x47C35000u; /* 100000.0f -> half(inf) */
    memcpy(uc.params, &up, sizeof(up));
    plen = pack_plan(plan, sizeof(plan), &uc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 1u, u_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    up.pad0 = 0x38800000u; /* 2^-14 (min positive normal F16) accepted */
    memcpy(uc.params, &up, sizeof(up));
    plen = pack_plan(plan, sizeof(plan), &uc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, u_ins, 1u, u_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* 2) QMM_W4_GEMV_SHORTK8_GMIX (G=4 fast SG path, N_out=64, K=128, pro_silu + out_mean) */
    uint32_t g_n = 64u, g_k = 128u, g_g = 4u, g_rows = g_g * g_n;
    DfmM4BufBinding gm_ins[5] = {
        make_binding(0u, 0u, (4u + g_k) * 2u, 4096u),
        make_binding(1u, 0u, g_rows * (g_k / 8u) * 4u, 65536u),
        make_binding(2u, 0u, g_rows * (g_k / 64u) * 2u, 4096u),
        make_binding(3u, 0u, g_rows * (g_k / 64u) * 2u, 4096u),
        make_binding(4u, 0u, g_rows * 2u, 4096u)
    };
    DfmM4BufBinding gm_outs[1] = { make_binding(5u, 0u, g_n * 2u, 4096u) };
    DfmM4Cmd gmc;
    memset(&gmc, 0, sizeof(gmc));
    gmc.kernel_id = DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_BF16;
    gmc.kernel_inplace = 0xFFFFu;
    gmc.nargs = 6u;
    gmc.params_len = sizeof(M4QmmShortkGmixParams);
    gmc.alias_a = 0xFFu; gmc.alias_b = 0xFFu;
    gmc.grid[0] = g_n / 4u; gmc.grid[1] = 1u; gmc.grid[2] = 1u;
    gmc.tg[0] = 128u; gmc.tg[1] = 1u; gmc.tg[2] = 1u;
    gmc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, (4u + g_k) * 2u);
    gmc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, g_rows * (g_k / 8u) * 4u);
    gmc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, g_rows * (g_k / 64u) * 2u);
    gmc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, g_rows * (g_k / 64u) * 2u);
    gmc.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, g_rows * 2u);
    gmc.args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, g_n * 2u);
    M4QmmShortkGmixParams gmp;
    memset(&gmp, 0, sizeof(gmp));
    gmp.N_out = g_n; gmp.K = g_k; gmp.G = g_g; gmp.x_off = 4u;
    gmp.has_bias = 1u; gmp.flags = 7u;
    gmp.pro_div_bits = 0x40800000u; gmp.out_div_bits = 0x40800000u;
    memcpy(gmc.params, &gmp, sizeof(gmp));
    plen = pack_plan(plan, sizeof(plan), &gmc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, gm_ins, 5u, gm_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    gmp.K = 320u; /* > 256 rejected */
    memcpy(gmc.params, &gmp, sizeof(gmp));
    plen = pack_plan(plan, sizeof(plan), &gmc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, gm_ins, 5u, gm_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    gmp.K = g_k; gmp.G = 9u; /* > 8 rejected */
    memcpy(gmc.params, &gmp, sizeof(gmp));
    plen = pack_plan(plan, sizeof(plan), &gmc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, gm_ins, 5u, gm_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    /* F16 SHORTK8_GMIX rejects sub-F16 divisors */
    gmc.kernel_id = DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_F16;
    gmp.G = g_g; gmp.pro_div_bits = 0x30800000u;
    memcpy(gmc.params, &gmp, sizeof(gmp));
    plen = pack_plan(plan, sizeof(plan), &gmc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, gm_ins, 5u, gm_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    gmp.pro_div_bits = 0x40800000u; gmp.out_div_bits = 0x00800000u;
    memcpy(gmc.params, &gmp, sizeof(gmp));
    plen = pack_plan(plan, sizeof(plan), &gmc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, gm_ins, 5u, gm_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2b) QMM_NAX_GMIX (W4 & W8, bf16 & f16, alignment + bounds + F16 divisor guards) */
    uint32_t nm = 35u, nd = 67u, nk = 64u, ng = 4u, nrows = ng * nd;
    DfmM4BufBinding ng_ins[5] = {
        make_binding(0u, 0u, (uint64_t)nm * nk * 2u, 16384u),
        make_binding(1u, 0u, (uint64_t)nrows * (nk / 4u) * 4u, 65536u),
        make_binding(2u, 0u, (uint64_t)nrows * 2u, 4096u),
        make_binding(3u, 0u, (uint64_t)nrows * 2u, 4096u),
        make_binding(4u, 0u, (uint64_t)nm * nrows * 2u, 65536u)
    };
    DfmM4BufBinding ng_outs[1] = { make_binding(5u, 0u, (uint64_t)nm * nd * 2u, 16384u) };
    DfmM4Cmd ngc;
    memset(&ngc, 0, sizeof(ngc));
    ngc.kernel_id = DFM_M4_K_QMM_W4G64_NAX_GMIX_BF16;
    ngc.kernel_inplace = 0xFFFFu;
    ngc.nargs = 6u;
    ngc.params_len = sizeof(M4QmmNaxGmixParams);
    ngc.alias_a = 0xFFu; ngc.alias_b = 0xFFu;
    ngc.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(nd, 64u);
    ngc.grid[1] = (uint32_t)dfm_m4_ceil_div_u64(nm, 32u);
    ngc.grid[2] = 1u;
    ngc.tg[0] = 128u; ngc.tg[1] = 1u; ngc.tg[2] = 1u;
    ngc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, (uint64_t)nm * nk * 2u);
    ngc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, (uint64_t)nrows * (nk / 8u) * 4u);
    ngc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, (uint64_t)nrows * 2u);
    ngc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, (uint64_t)nrows * 2u);
    ngc.args[4] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, (uint64_t)nm * nrows * 2u);
    ngc.args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, (uint64_t)nm * nd * 2u);
    M4QmmNaxGmixParams ngp;
    memset(&ngp, 0, sizeof(ngp));
    ngp.M = nm; ngp.D = nd; ngp.K = nk; ngp.G = ng;
    ngp.has_bias = 1u; ngp.flags = 3u; ngp.out_div_bits = 0x40800000u;
    memcpy(ngc.params, &ngp, sizeof(ngp));
    plen = pack_plan(plan, sizeof(plan), &ngc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ng_ins, 5u, ng_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* W8 requires 2x packed weight bytes; W4-sized w buffer rejected, W8-sized accepted */
    ngc.kernel_id = DFM_M4_K_QMM_W8G64_NAX_GMIX_F16;
    plen = pack_plan(plan, sizeof(plan), &ngc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ng_ins, 5u, ng_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ngc.args[1].length = (uint64_t)nrows * (nk / 4u) * 4u;
    plen = pack_plan(plan, sizeof(plan), &ngc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ng_ins, 5u, ng_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Unaligned X (4B) or W (8B) and sub-F16 out_div rejected */
    ngc.args[0].offset = 4u;
    plen = pack_plan(plan, sizeof(plan), &ngc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ng_ins, 5u, ng_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ngc.args[0].offset = 0u;
    ngc.args[1].offset = 8u;
    plen = pack_plan(plan, sizeof(plan), &ngc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ng_ins, 5u, ng_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ngc.args[1].offset = 0u;
    ngp.out_div_bits = 0x30800000u;
    memcpy(ngc.params, &ngp, sizeof(ngp));
    plen = pack_plan(plan, sizeof(plan), &ngc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ng_ins, 5u, ng_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ngp.out_div_bits = 0x40800000u;
    ngp.G = 9u;
    memcpy(ngc.params, &ngp, sizeof(ngp));
    plen = pack_plan(plan, sizeof(plan), &ngc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ng_ins, 5u, ng_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 3) GATED_GROUP_MEAN */
    DfmM4BufBinding ggm_ins[2] = {
        make_binding(0u, 0u, 2u * 4u * 64u * 2u, 4096u),
        make_binding(1u, 0u, 2u * 4u * 64u * 2u, 4096u)
    };
    DfmM4BufBinding ggm_outs[1] = { make_binding(2u, 0u, 2u * 64u * 2u, 4096u) };
    DfmM4Cmd ggmc;
    memset(&ggmc, 0, sizeof(ggmc));
    ggmc.kernel_id = DFM_M4_K_GATED_GROUP_MEAN_BF16;
    ggmc.kernel_inplace = 0xFFFFu;
    ggmc.nargs = 3u;
    ggmc.params_len = sizeof(M4GatedGroupMeanParams);
    ggmc.alias_a = 0xFFu; ggmc.alias_b = 0xFFu;
    ggmc.grid[0] = 1u; ggmc.grid[1] = 2u; ggmc.grid[2] = 1u;
    ggmc.tg[0] = 128u; ggmc.tg[1] = 1u; ggmc.tg[2] = 1u;
    ggmc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 1024u);
    ggmc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 1024u);
    ggmc.args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, 256u);
    M4GatedGroupMeanParams ggmp;
    memset(&ggmp, 0, sizeof(ggmp));
    ggmp.M = 2u; ggmp.G = 4u; ggmp.D = 64u; ggmp.flags = 3u; ggmp.out_div_bits = 0x40800000u;
    memcpy(ggmc.params, &ggmp, sizeof(ggmp));
    plen = pack_plan(plan, sizeof(plan), &ggmc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ggm_ins, 2u, ggm_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);
    /* F16 GATED_GROUP_MEAN rejects sub-F16 divisor */
    ggmc.kernel_id = DFM_M4_K_GATED_GROUP_MEAN_F16;
    ggmp.out_div_bits = 0x30800000u;
    memcpy(ggmc.params, &ggmp, sizeof(ggmp));
    plen = pack_plan(plan, sizeof(plan), &ggmc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ggm_ins, 2u, ggm_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 4) BCAST_GATED_ADD (out-of-place + donated in-place) */
    DfmM4BufBinding bga_ins[3] = {
        make_binding(0u, 0u, 2u * 4u * 64u * 2u, 4096u), /* base */
        make_binding(1u, 0u, 2u * 64u * 2u, 4096u),      /* src */
        make_binding(2u, 0u, 2u * 12u * 2u, 4096u)       /* scales (stride=12, off=8, G=4) */
    };
    DfmM4BufBinding bga_outs[1] = { make_binding(3u, 0u, 2u * 4u * 64u * 2u, 4096u) };
    DfmM4Cmd bgac;
    memset(&bgac, 0, sizeof(bgac));
    bgac.kernel_id = DFM_M4_K_BCAST_GATED_ADD_BF16;
    bgac.kernel_inplace = DFM_M4_K_BCAST_GATED_ADD_BF16_INPLACE;
    bgac.nargs = 4u;
    bgac.params_len = sizeof(M4BcastGatedAddParams);
    bgac.alias_a = 0u; bgac.alias_b = 3u;
    bgac.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
    bgac.grid[0] = 1u; bgac.grid[1] = 2u; bgac.grid[2] = 1u;
    bgac.tg[0] = 128u; bgac.tg[1] = 1u; bgac.tg[2] = 1u;
    bgac.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 1024u);
    bgac.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 256u);
    bgac.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 48u);
    bgac.args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, 1024u);
    M4BcastGatedAddParams bgap;
    memset(&bgap, 0, sizeof(bgap));
    bgap.M = 2u; bgap.G = 4u; bgap.D = 64u; bgap.s_stride = 12u; bgap.s_off = 8u;
    bgap.act_mode = 1u; bgap.scale_div_bits = 0x40800000u; bgap.scale_mul_bits = 0x40000000u; bgap.flags = 1u;
    memcpy(bgac.params, &bgap, sizeof(bgap));
    plen = pack_plan(plan, sizeof(plan), &bgac, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bga_ins, 3u, bga_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);
    DfmM4BufBinding bga_outs_don[1] = { bga_ins[0] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bga_ins, 3u, bga_outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    bgap.s_off = 9u; /* 9 + 4 > 12 rejected */
    memcpy(bgac.params, &bgap, sizeof(bgap));
    plen = pack_plan(plan, sizeof(plan), &bgac, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bga_ins, 3u, bga_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    /* F16 BCAST_GATED_ADD rejects sub-F16 scale_div and out-of-range F16 scale_mul */
    bgac.kernel_id = DFM_M4_K_BCAST_GATED_ADD_F16;
    bgac.kernel_inplace = DFM_M4_K_BCAST_GATED_ADD_F16_INPLACE;
    bgap.s_off = 8u; bgap.scale_div_bits = 0x30800000u;
    memcpy(bgac.params, &bgap, sizeof(bgap));
    plen = pack_plan(plan, sizeof(plan), &bgac, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bga_ins, 3u, bga_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    bgap.scale_div_bits = 0x40800000u; bgap.scale_mul_bits = 0x47C35000u;
    memcpy(bgac.params, &bgap, sizeof(bgap));
    plen = pack_plan(plan, sizeof(plan), &bgac, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bga_ins, 3u, bga_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    /* F16 BCAST_GATED_ADD with round_act=0 keeps f32 scale_div/scale_mul range */
    bgap.flags = 0u; bgap.scale_div_bits = 0x322BCC77u; /* 1.0e-8f */ bgap.scale_mul_bits = 0x45001000u; /* 2049.0f */
    memcpy(bgac.params, &bgap, sizeof(bgap));
    plen = pack_plan(plan, sizeof(plan), &bgac, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bga_ins, 3u, bga_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* 5) STAGED64 non-64-multiple N (N=260) + Split-K STAGED64_PART + SPLITK_REDUCE */
    uint32_t sk_m = 64u, sk_n = 260u, sk_k = 256u, sk = 4u;
    uint64_t part_b = (uint64_t)sk * sk_m * sk_n * 4u;
    uint64_t out_b = (uint64_t)sk_m * sk_n * 2u;
    DfmM4BufBinding sk_ins[5] = {
        make_binding(0u, 0u, (uint64_t)sk_m * sk_k * 2u, 65536u),
        make_binding(1u, 0u, (uint64_t)sk_n * (sk_k / 8u) * 4u, 65536u),
        make_binding(2u, 0u, (uint64_t)sk_n * (sk_k / 64u) * 2u, 8192u),
        make_binding(3u, 0u, (uint64_t)sk_n * (sk_k / 64u) * 2u, 8192u),
        make_binding(4u, 0u, out_b, 65536u)
    };
    DfmM4BufBinding sk_outs[1] = { make_binding(5u, 0u, out_b, 65536u) };
    DfmM4BufBinding sk_scr = make_binding(6u, 0u, part_b, 524288u);

    DfmM4Cmd st_non64 = make_qmm_cmd(DFM_M4_K_QMM_W4_NAX_STAGED64_BF16, 0xFFFFu, sk_m, sk_n, sk_k, 64u, 1u, 0u);
    plen = pack_plan(plan, sizeof(plan), &st_non64, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, sk_ins, 5u, sk_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    DfmM4Cmd sk_cmds[2];
    memset(sk_cmds, 0, sizeof(sk_cmds));
    sk_cmds[0].kernel_id = DFM_M4_K_QMM_W4_NAX_STAGED64_PART_BF16;
    sk_cmds[0].kernel_inplace = 0xFFFFu;
    sk_cmds[0].nargs = 5u;
    sk_cmds[0].params_len = sizeof(M4QmmParams);
    sk_cmds[0].alias_a = 0xFFu; sk_cmds[0].alias_b = 0xFFu;
    sk_cmds[0].grid[0] = 5u; sk_cmds[0].grid[1] = 1u; sk_cmds[0].grid[2] = sk;
    sk_cmds[0].tg[0] = 32u; sk_cmds[0].tg[1] = 4u; sk_cmds[0].tg[2] = 1u;
    sk_cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, (uint64_t)sk_m * sk_k * 2u);
    sk_cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, (uint64_t)sk_n * (sk_k / 8u) * 4u);
    sk_cmds[0].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, (uint64_t)sk_n * (sk_k / 64u) * 2u);
    sk_cmds[0].args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, (uint64_t)sk_n * (sk_k / 64u) * 2u);
    sk_cmds[0].args[4] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, part_b);
    M4QmmParams skp;
    memset(&skp, 0, sizeof(skp));
    skp.M = sk_m; skp.N = sk_n; skp.K = sk_k; skp.group_size = 64u; skp.has_bias = 1u; skp.pad0 = sk;
    memcpy(sk_cmds[0].params, &skp, sizeof(skp));

    sk_cmds[1].kernel_id = DFM_M4_K_SPLITK_REDUCE_BF16;
    sk_cmds[1].kernel_inplace = DFM_M4_K_SPLITK_REDUCE_BF16_INPLACE;
    sk_cmds[1].nargs = 3u;
    sk_cmds[1].params_len = sizeof(M4SplitkReduceParams);
    sk_cmds[1].alias_a = 1u; sk_cmds[1].alias_b = 2u;
    sk_cmds[1].cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
    sk_cmds[1].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(dfm_m4_ceil_div_u64(sk_m * sk_n, 4u), 256u);
    sk_cmds[1].grid[1] = 1u; sk_cmds[1].grid[2] = 1u;
    sk_cmds[1].tg[0] = 256u; sk_cmds[1].tg[1] = 1u; sk_cmds[1].tg[2] = 1u;
    sk_cmds[1].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, part_b);
    sk_cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, out_b);
    sk_cmds[1].args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, out_b);
    M4SplitkReduceParams srp;
    memset(&srp, 0, sizeof(srp));
    srp.total_elems = sk_m * sk_n; srp.split_k = sk; srp.epilogue = 1u;
    memcpy(sk_cmds[1].params, &srp, sizeof(srp));

    plen = pack_plan(plan, sizeof(plan), sk_cmds, 2u, part_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, sk_ins, 5u, sk_outs, 1u, &sk_scr, NULL, NULL) == DFM_M4_OK);
    DfmM4BufBinding sk_outs_don[1] = { sk_ins[4] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, sk_ins, 5u, sk_outs_don, 1u, &sk_scr, NULL, NULL) == DFM_M4_OK);

    /* Reject uninitialized partial scratch (SPLITK_REDUCE alone) and split_k == 1 */
    plen = pack_plan(plan, sizeof(plan), &sk_cmds[1], 1u, part_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, sk_ins, 5u, sk_outs, 1u, &sk_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
    skp.pad0 = 1u;
    sk_cmds[0].grid[2] = 1u;
    memcpy(sk_cmds[0].params, &skp, sizeof(skp));
    plen = pack_plan(plan, sizeof(plan), sk_cmds, 2u, part_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, sk_ins, 5u, sk_outs, 1u, &sk_scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 5b) Dense/Mixed GEMM Split-K partial + SPLITK_REDUCE_F32 (out-of-place, donated, bounds guards) */
    {
        uint32_t gsk_m = 64u, gsk_n = 68u, gsk_k = 2048u, gsk_sk = 4u;
        uint64_t gsk_a_b = (uint64_t)gsk_m * gsk_k * 2u;
        uint64_t gsk_b_b = (uint64_t)gsk_k * gsk_n * 2u;
        uint64_t gsk_part_b = (uint64_t)gsk_sk * gsk_m * gsk_n * 4u;
        uint64_t gsk_out_b = (uint64_t)gsk_m * gsk_n * 4u;
        DfmM4BufBinding gsk_ins[3] = {
            make_binding(0u, 0u, gsk_a_b, 524288u),
            make_binding(1u, 0u, gsk_b_b, 524288u),
            make_binding(2u, 0u, gsk_out_b, 65536u)
        };
        DfmM4BufBinding gsk_outs[1] = { make_binding(3u, 0u, gsk_out_b, 65536u) };
        DfmM4BufBinding gsk_scr = make_binding(4u, 0u, gsk_part_b, 262144u);

        DfmM4Cmd gsk_cmds[2];
        memset(gsk_cmds, 0, sizeof(gsk_cmds));
        gsk_cmds[0].kernel_id = DFM_M4_K_GEMM_NT_BF16_PART;
        gsk_cmds[0].kernel_inplace = 0xFFFFu;
        gsk_cmds[0].nargs = 3u;
        gsk_cmds[0].params_len = sizeof(M4GemmParams);
        gsk_cmds[0].alias_a = 0xFFu; gsk_cmds[0].alias_b = 0xFFu;
        gsk_cmds[0].grid[0] = 2u; gsk_cmds[0].grid[1] = 1u; gsk_cmds[0].grid[2] = gsk_sk;
        gsk_cmds[0].tg[0] = 128u; gsk_cmds[0].tg[1] = 1u; gsk_cmds[0].tg[2] = 1u;
        gsk_cmds[0].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, gsk_a_b);
        gsk_cmds[0].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, gsk_b_b);
        gsk_cmds[0].args[2] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, 0u, gsk_part_b);
        M4GemmParams gskp;
        memset(&gskp, 0, sizeof(gskp));
        gskp.M = gsk_m; gskp.N = gsk_n; gskp.K = gsk_k; gskp.epilogue = gsk_sk; gskp.batch_count = 1u;
        memcpy(gsk_cmds[0].params, &gskp, sizeof(gskp));

        gsk_cmds[1].kernel_id = DFM_M4_K_SPLITK_REDUCE_F32;
        gsk_cmds[1].kernel_inplace = DFM_M4_K_SPLITK_REDUCE_F32_INPLACE;
        gsk_cmds[1].nargs = 3u;
        gsk_cmds[1].params_len = sizeof(M4SplitkReduceParams);
        gsk_cmds[1].alias_a = 1u; gsk_cmds[1].alias_b = 2u;
        gsk_cmds[1].cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
        gsk_cmds[1].grid[0] = (uint32_t)dfm_m4_ceil_div_u64(dfm_m4_ceil_div_u64(gsk_m * gsk_n, 4u), 256u);
        gsk_cmds[1].grid[1] = 1u; gsk_cmds[1].grid[2] = 1u;
        gsk_cmds[1].tg[0] = 256u; gsk_cmds[1].tg[1] = 1u; gsk_cmds[1].tg[2] = 1u;
        gsk_cmds[1].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, 0u, gsk_part_b);
        gsk_cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, gsk_out_b);
        gsk_cmds[1].args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, gsk_out_b);
        M4SplitkReduceParams gsrp;
        memset(&gsrp, 0, sizeof(gsrp));
        gsrp.total_elems = gsk_m * gsk_n; gsrp.split_k = gsk_sk; gsrp.epilogue = 1u;
        memcpy(gsk_cmds[1].params, &gsrp, sizeof(gsrp));

        plen = pack_plan(plan, sizeof(plan), gsk_cmds, 2u, gsk_part_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gsk_ins, 3u, gsk_outs, 1u, &gsk_scr, NULL, NULL) == DFM_M4_OK);
        DfmM4BufBinding gsk_outs_don[1] = { gsk_ins[2] };
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gsk_ins, 3u, gsk_outs_don, 1u, &gsk_scr, NULL, NULL) == DFM_M4_OK);

        /* Reject uninitialized scratch for SPLITK_REDUCE_F32 alone */
        plen = pack_plan(plan, sizeof(plan), &gsk_cmds[1], 1u, gsk_part_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gsk_ins, 3u, gsk_outs, 1u, &gsk_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
        /* Reject batch_count != 1, non-zero batch stride, split_k == 1, split_k == 33, and bad grid */
        gskp.batch_count = 2u;
        memcpy(gsk_cmds[0].params, &gskp, sizeof(gskp));
        plen = pack_plan(plan, sizeof(plan), gsk_cmds, 2u, gsk_part_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gsk_ins, 3u, gsk_outs, 1u, &gsk_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
        gskp.batch_count = 1u; gskp.a_batch_stride = 64u;
        memcpy(gsk_cmds[0].params, &gskp, sizeof(gskp));
        plen = pack_plan(plan, sizeof(plan), gsk_cmds, 2u, gsk_part_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gsk_ins, 3u, gsk_outs, 1u, &gsk_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
        gskp.a_batch_stride = 0u; gskp.epilogue = 1u; gsk_cmds[0].grid[2] = 1u;
        memcpy(gsk_cmds[0].params, &gskp, sizeof(gskp));
        plen = pack_plan(plan, sizeof(plan), gsk_cmds, 2u, gsk_part_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gsk_ins, 3u, gsk_outs, 1u, &gsk_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
        gskp.epilogue = 33u; gsk_cmds[0].grid[2] = 33u;
        memcpy(gsk_cmds[0].params, &gskp, sizeof(gskp));
        plen = pack_plan(plan, sizeof(plan), gsk_cmds, 2u, gsk_part_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, gsk_ins, 3u, gsk_outs, 1u, &gsk_scr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 6) BCAST_GATED_ADD_RMS_NORM (out-of-place + donated in-place + invalid bounds) */
    DfmM4BufBinding bgn_ins[4] = {
        make_binding(0u, 0u, 2u * 4u * 64u * 2u, 4096u), /* base */
        make_binding(1u, 0u, 2u * 64u * 2u, 4096u),      /* src */
        make_binding(2u, 0u, 2u * 12u * 2u, 4096u),      /* scales */
        make_binding(3u, 0u, 4u * 64u * 2u, 4096u)       /* gamma (full: G*D) */
    };
    DfmM4BufBinding bgn_outs[2] = {
        make_binding(4u, 0u, 2u * 4u * 64u * 2u, 4096u), /* h_out */
        make_binding(5u, 0u, 2u * 4u * 64u * 2u, 4096u)  /* norm_out */
    };
    DfmM4Cmd bgnc;
    memset(&bgnc, 0, sizeof(bgnc));
    bgnc.kernel_id = DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16;
    bgnc.kernel_inplace = DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16_INPLACE;
    bgnc.nargs = 6u;
    bgnc.params_len = sizeof(M4BcastGatedAddRmsNormParams);
    bgnc.alias_a = 0u; bgnc.alias_b = 4u;
    bgnc.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
    bgnc.grid[0] = 8u; bgnc.grid[1] = 1u; bgnc.grid[2] = 1u;
    bgnc.tg[0] = 256u; bgnc.tg[1] = 1u; bgnc.tg[2] = 1u;
    bgnc.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, 1024u);
    bgnc.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, 256u);
    bgnc.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, 48u);
    bgnc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 512u);
    bgnc.args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, 1024u);
    bgnc.args[5] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, 1024u);
    M4BcastGatedAddRmsNormParams bgnp;
    memset(&bgnp, 0, sizeof(bgnp));
    bgnp.M = 2u; bgnp.G = 4u; bgnp.D = 64u; bgnp.s_stride = 12u; bgnp.s_off = 8u;
    bgnp.act_mode = 1u; bgnp.scale_div_bits = 0x40800000u; bgnp.scale_mul_bits = 0x40000000u;
    bgnp.gamma_groups = 4u; bgnp.eps_bits = 0x358637BDu; bgnp.denom_bits = 0x42800000u;
    bgnp.flags = 3u;
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_OK);
    DfmM4BufBinding bgn_outs_don[2] = { bgn_ins[0], bgn_outs[1] };
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs_don, 2u, NULL, NULL, NULL) == DFM_M4_OK);
    /* Per-group gamma (gamma_groups == 1) and no gamma (has_gamma == 0) */
    bgnp.gamma_groups = 1u;
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_OK);
    bgnp.gamma_groups = 0u; bgnp.flags = 1u;
    bgnc.args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_OK);
    /* Reject invalid gamma_groups (2 != 1 and 2 != G) and invalid flags bit 4 */
    bgnp.gamma_groups = 2u; bgnp.flags = 3u;
    bgnc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 512u);
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    bgnp.gamma_groups = 4u; bgnp.flags = 0x13u;
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    /* Reject negative eps_bits, orphan gamma flags/shift when !has_gamma, and F16 divisor underflow/overflow */
    bgnp.flags = 3u; bgnp.eps_bits = 0xBF800000u; /* -1.0f */
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    bgnp.eps_bits = 0x358637BDu;
    bgnp.gamma_groups = 0u; bgnp.flags = 1u | 4u; /* cbg without has_gamma */
    bgnc.args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    bgnp.flags = 1u; bgnp.gamma_shift_bits = 0x3F800000u; /* shift without has_gamma */
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    bgnp.gamma_shift_bits = 0u; bgnp.gamma_groups = 4u; bgnp.flags = 3u;
    bgnc.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 512u);
    bgnc.kernel_id = DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16;
    bgnc.kernel_inplace = DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_F16_INPLACE;
    bgnp.scale_div_bits = 0x30800000u; /* 2^-30 -> half(0) */
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    bgnp.scale_div_bits = 0x40800000u; bgnp.scale_mul_bits = 0x47C35000u; /* 1e5 -> half(inf) */
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    /* F16 BCAST_GATED_ADD_RMS_NORM with round_act=0 keeps f32 scale_div/scale_mul range */
    bgnp.flags = 2u; bgnp.scale_div_bits = 0x322BCC77u; /* 1.0e-8f */ bgnp.scale_mul_bits = 0x45001000u; /* 2049.0f */
    memcpy(bgnc.params, &bgnp, sizeof(bgnp));
    plen = pack_plan(plan, sizeof(plan), &bgnc, 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, bgn_ins, 4u, bgn_outs, 2u, NULL, NULL, NULL) == DFM_M4_OK);

    printf("PASS: test_group_mix_bcast_add_and_splitk_validation\n");
}

static void test_all_extended_opcodes_accept_and_unsupported(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 3u * sizeof(DfmM4Cmd)];
    DfmM4Cmd cmds[3];
    DfmM4BufBinding ins[16];
    DfmM4BufBinding outs[8];
    DfmM4BufBinding scr;

    for (uint16_t kid = 111u; kid < DFM_M4_KERNEL_COUNT; kid++) {
        uint32_t ncmd = 0u, num_in = 0u, num_out = 0u;
        const DfmM4BufBinding *scr_ptr = NULL;
        uint64_t scr_bytes = 0u;
        build_valid_plan_for_kid(
            kid, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes
        );
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        uint32_t active = 0u;
        DfmM4PlanHdr hdr;
        int has_jit = 0;
        CHECK(dfm_m4_validate_plan_internal(
            &ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, 0u,
            &active, &hdr, &has_jit
        ) == DFM_M4_OK);

        uint32_t seen[DFM_M4_KERNEL_COUNT];
        memset(seen, 0, sizeof(seen));
        verify_accepted_plan_oracle(
            &ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, 0u, active, &hdr, seen
        );
        CHECK(seen[kid] >= 1u);

        void *saved_pso = ctx.psos[kid];
        ctx.psos[kid] = NULL;
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_UNSUPPORTED);
        ctx.psos[kid] = saved_pso;
    }

    printf("PASS: test_all_extended_opcodes_accept_and_unsupported (%u/%u opcodes)\n",
           (uint32_t)(DFM_M4_KERNEL_COUNT - 111u), (uint32_t)(DFM_M4_KERNEL_COUNT - 111u));
}

static void test_overflow_and_flag_guards(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 3u * sizeof(DfmM4Cmd)];
    DfmM4Cmd cmds[3];
    DfmM4BufBinding ins[16];
    DfmM4BufBinding outs[8];
    DfmM4BufBinding scr;
    uint32_t ncmd = 0u, num_in = 0u, num_out = 0u;
    const DfmM4BufBinding *scr_ptr = NULL;
    uint64_t scr_bytes = 0u;

    /* 1) RMS_NORM_EX group_size > INT32_MAX */
    build_valid_plan_for_kid(DFM_M4_K_RMS_NORM_EX_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4RmsNormExParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.group_size = 0xFFFFFF01u; p.cols = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 2) TOP_K_NORM rows > INT32_MAX */
    build_valid_plan_for_kid(DFM_M4_K_TOP_K_NORM_F32, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4TopKParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.rows = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 3) BF16_GEMV_F32 N > INT32_MAX and K > INT32_MAX */
    build_valid_plan_for_kid(DFM_M4_K_BF16_GEMV_F32, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4GemmMixedParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.K = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
        p.K = 64u; p.N = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 4) WEIGHTED_COMBINE m_outer/d > INT32_MAX + res_gate_flags round_acc bit 6 */
    build_valid_plan_for_kid(DFM_M4_K_WEIGHTED_COMBINE_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4WeightedCombineParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.res_gate_flags = 0x40u; /* round_acc valid when epilogue == 1 */
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_OK);

        p.res_gate_flags = 0x80u; /* unknown high bit rejected */
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.res_gate_flags = 0x40u; p.epilogue = 0u; /* round_acc requires epilogue != 0 */
        cmds[0].args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.res_gate_flags = 0u; p.m_outer = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 5) GATHER_QMM_GLU flags bit 1 (round_step) accept, bit 2 reject */
    build_valid_plan_for_kid(DFM_M4_K_GATHER_QMM_W4G64_GLU_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4GatherQmmGluParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.flags = 2u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_OK);

        p.flags = 4u;
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 6) GATHER_QMM_COMBINE res_gate_flags round_acc bit 6 accept / bit 7 reject */
    build_valid_plan_for_kid(DFM_M4_K_GATHER_QMM_W4G64_COMBINE_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4GatherQmmCombineParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.res_gate_flags = 0x40u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_OK);

        p.res_gate_flags = 0x80u;
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 7) MOE_ROUTE_PLAN & GATHER_QMM_EXPERT UINT32_MAX / > INT32_MAX bounds */
    build_valid_plan_for_kid(DFM_M4_K_GATHER_QMM_W4G64_EXPERT_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4MoeRoutePlanParams rp;
        memcpy(&rp, cmds[0].params, sizeof(rp));
        rp.pairs = 0xFFFFFF01u;
        memcpy(cmds[0].params, &rp, sizeof(rp));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }
    build_valid_plan_for_kid(DFM_M4_K_GATHER_QMM_W4G64_EXPERT_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4GatherQmmExpertParams ep;
        memcpy(&ep, cmds[1].params, sizeof(ep));
        ep.K = 0xFFFFFF00u;
        memcpy(cmds[1].params, &ep, sizeof(ep));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 8) FLASH_PREFILL_D256 sparse sel_len > INT32_MAX & FLASH_DECODE_GQA capacity/sel_len > INT32_MAX */
    build_valid_plan_for_kid(DFM_M4_K_FLASH_PREFILL_D256_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4FlashPrefillD256Params p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.flags = (p.flags & ~(1u << 8)) | (1u << 5); /* sparse (bit 5), not masked */
        p.sel_len = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }
    build_valid_plan_for_kid(DFM_M4_K_FLASH_DECODE_GQA_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4FlashDecodeGqaParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.capacity = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }
    build_valid_plan_for_kid(DFM_M4_K_FLASH_DECODE_GQA_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4FlashDecodeGqaParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.flags = (p.flags & ~(1u << 8)) | (1u << 5); /* sparse (bit 5) */
        p.sel_len = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 9) GATED_GROUP_MEAN, BCAST_GATED_ADD, BCAST_GATED_ADD_RMS_NORM > INT32_MAX + SPLITK_REDUCE tg[1] != 1 */
    build_valid_plan_for_kid(DFM_M4_K_GATED_GROUP_MEAN_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4GatedGroupMeanParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.M = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }
    build_valid_plan_for_kid(DFM_M4_K_BCAST_GATED_ADD_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4BcastGatedAddParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.M = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }
    build_valid_plan_for_kid(DFM_M4_K_BCAST_GATED_ADD_RMS_NORM_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4BcastGatedAddRmsNormParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.D = 0xFFFFFF01u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }
    build_valid_plan_for_kid(DFM_M4_K_SPLITK_REDUCE_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        cmds[1].tg[1] = 2u;
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 10) NARROW W4 GEMV (N > 32, K % 256 != 0, epilogue != 0) & SWIGLU_AUX (N_aux > 16, bad flags, OOB up_off) */
    build_valid_plan_for_kid(DFM_M4_K_QMM_W4_GEMV_G64_NARROW_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4QmmParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.N = 33u; cmds[0].grid[0] = 33u;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.N = 12u; cmds[0].grid[0] = 12u; p.K = 128u;
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.K = 1024u; p.epilogue = 1u;
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }
    build_valid_plan_for_kid(DFM_M4_K_QMM_W4_GEMV_G64_SWIGLU_AUX_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    {
        M4QmmSwigluAuxParams p;
        memcpy(&p, cmds[0].params, sizeof(p));
        p.N_aux = 17u; cmds[0].grid[0] = p.N_main + p.N_aux;
        memcpy(cmds[0].params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.N_aux = 2u; cmds[0].grid[0] = p.N_main + p.N_aux; p.flags = 8u;
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.flags = 6u; p.up_off = p.w_rows;
        memcpy(cmds[0].params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 11) Small-M 32x64 W4 NAX BN=16 / BN=32 grid bounds & alignment guards */
    for (int t = 0; t < 2; t++) {
        uint16_t kid = (t == 0) ? DFM_M4_K_QMM_W4_NAX_32X64_BF16 : DFM_M4_K_QMM_W4_NAX_32X64_F16;
        uint16_t kid_inpl = (uint16_t)(kid + 1u);
        DfmM4BufBinding qins[5] = {
            make_binding(1u, 0u, 32u * 128u * 2u, 65536u),
            make_binding(2u, 0u, 131u * 16u * 4u, 65536u),
            make_binding(3u, 0u, 131u * 4u * 2u, 65536u),
            make_binding(4u, 0u, 131u * 4u * 2u, 65536u),
            make_binding(5u, 0u, 32u * 131u * 2u, 65536u)
        };
        DfmM4BufBinding qouts[1] = { make_binding(6u, 0u, 32u * 131u * 2u, 65536u) };

        /* M=8, N=131, K=128 with BN=16 (grid.x = ceil(131/16) = 9) accepted */
        qouts[0].logical_len = 8u * 131u * 2u;
        DfmM4Cmd c16 = make_qmm_cmd(kid, kid_inpl, 8u, 131u, 128u, 64u, 1u, 1u);
        c16.grid[0] = 9u;
        size_t plen = pack_plan(plan, sizeof(plan), &c16, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, qins, 5u, qouts, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Symmetric (has_bias=0) M=16, N=131, K=128 with BN=16 accepted */
        qouts[0].logical_len = 16u * 131u * 2u;
        DfmM4Cmd c16_sym = make_qmm_cmd(kid, 0xFFFFu, 16u, 131u, 128u, 64u, 0u, 0u);
        c16_sym.grid[0] = 9u;
        plen = pack_plan(plan, sizeof(plan), &c16_sym, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, qins, 5u, qouts, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Misaligned X (4B offset) rejected on BN=16 */
        qins[0].base_offset = 4u;
        CHECK(validate_plan_no_jit(&ctx, plan, plen, qins, 5u, qouts, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        qins[0].base_offset = 0u;

        /* M=17 with BN=16 rejected */
        qouts[0].logical_len = 17u * 131u * 2u;
        DfmM4Cmd c16_m17 = make_qmm_cmd(kid, 0xFFFFu, 17u, 131u, 128u, 64u, 1u, 0u);
        c16_m17.grid[0] = 9u;
        plen = pack_plan(plan, sizeof(plan), &c16_m17, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, qins, 5u, qouts, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* M=17..32 with BN=32 (grid.x = ceil(131/32) = 5) accepted */
        qouts[0].logical_len = 29u * 131u * 2u;
        DfmM4Cmd c32 = make_qmm_cmd(kid, 0xFFFFu, 29u, 131u, 128u, 64u, 1u, 0u);
        c32.grid[0] = 5u;
        plen = pack_plan(plan, sizeof(plan), &c32, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, qins, 5u, qouts, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* M=33 with BN=32 rejected */
        qins[0].logical_len = 33u * 128u * 2u;
        qouts[0].logical_len = 33u * 131u * 2u;
        DfmM4Cmd c32_m33 = make_qmm_cmd(kid, 0xFFFFu, 33u, 131u, 128u, 64u, 1u, 0u);
        c32_m33.grid[0] = 5u;
        plen = pack_plan(plan, sizeof(plan), &c32_m33, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, qins, 5u, qouts, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* group_size=32 with BN=16 rejected */
        qouts[0].logical_len = 8u * 131u * 2u;
        DfmM4Cmd c16_g32 = make_qmm_cmd(kid, 0xFFFFu, 8u, 131u, 128u, 32u, 1u, 0u);
        c16_g32.grid[0] = 9u;
        plen = pack_plan(plan, sizeof(plan), &c16_g32, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, qins, 5u, qouts, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* Non-32x64 (64x64) with BN=16 rejected */
        DfmM4Cmd c64_bad = make_qmm_cmd(DFM_M4_K_QMM_W4_NAX_64X64_BF16, 0xFFFFu, 8u, 131u, 128u, 64u, 1u, 0u);
        c64_bad.grid[0] = 9u;
        plen = pack_plan(plan, sizeof(plan), &c64_bad, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, qins, 5u, qouts, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    printf("PASS: test_overflow_and_flag_guards\n");
}

static void test_kv_compact_path_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 4u * sizeof(DfmM4Cmd)];
    uint32_t B = 1u, H_kv = 2u, C = 64u, D = 256u, max_tree = 16u;
    uint64_t kv_b = (uint64_t)B * H_kv * C * D * 2u;

    /* Dual-cache donated in-place with dynamic s64 pos + s32 accept_len + u32 path */
    DfmM4BufBinding ins[5] = {
        make_binding(0u, 0u, kv_b, 262144u),
        make_binding(1u, 0u, kv_b, 262144u),
        make_binding(2u, 0u, (uint64_t)max_tree * 8u, 4096u),
        make_binding(3u, 0u, 8u, 4096u),
        make_binding(4u, 0u, 4u, 4096u)
    };
    DfmM4BufBinding outs_don[2] = { ins[0], ins[1] };
    DfmM4BufBinding outs_sep[2] = {
        make_binding(10u, 0u, kv_b, 262144u),
        make_binding(11u, 0u, kv_b, 262144u)
    };

    DfmM4Cmd cmds[3];
    memset(cmds, 0, sizeof(cmds));
    cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, kv_b, 1);
    cmds[1] = make_copy_cmd(DFM_M4_SPACE_IN, 1u, 0u, DFM_M4_SPACE_OUT, 1u, 0u, kv_b, 1);
    cmds[2].kernel_id = DFM_M4_K_KV_COMPACT_PATH_BF16;
    cmds[2].kernel_inplace = 0xFFFFu;
    cmds[2].nargs = 5u;
    cmds[2].params_len = sizeof(M4KvCompactPathParams);
    cmds[2].alias_a = 0xFFu; cmds[2].alias_b = 0xFFu;
    cmds[2].grid[0] = 2u; cmds[2].grid[1] = 4u; cmds[2].grid[2] = 1u;
    cmds[2].tg[0] = 128u; cmds[2].tg[1] = 1u; cmds[2].tg[2] = 1u;
    cmds[2].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, 8u);
    cmds[2].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, (uint64_t)max_tree * 4u);
    cmds[2].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 4u, 0u, 4u);
    cmds[2].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, kv_b);
    cmds[2].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 1u, 0u, kv_b);

    M4KvCompactPathParams p;
    memset(&p, 0, sizeof(p));
    p.B = B; p.H_kv = H_kv; p.capacity = C; p.D = D; p.max_tree = max_tree;
    p.flags = (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5) | (1u << 6);
    memcpy(cmds[2].params, &p, sizeof(p));

    size_t plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    uint32_t active = 0u;
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_don, 2u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 1u); /* Both donated COPY_BYTES skipped! */
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_sep, 2u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 3u);

    /* Reject missing preceding COPY_BYTES on non-donated output (out_readable == 0) */
    plen = pack_plan(plan, sizeof(plan), &cmds[2], 1u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_sep, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject k_cache == v_cache aliasing */
    DfmM4BufBinding outs_alias[2] = { ins[0], ins[0] };
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_alias, 2u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* Reject max_tree == 0 or max_tree > 32 */
    p.max_tree = 0u;
    memcpy(cmds[2].params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_don, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    p.max_tree = 33u;
    memcpy(cmds[2].params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_don, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    p.max_tree = max_tree;

    /* Reject mutually exclusive PATH_IS_U32 | PATH_IS_S64 */
    p.flags = (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7);
    memcpy(cmds[2].params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_don, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject s64 path with undersized 4*max_tree buffer; accept with 8*max_tree */
    p.flags = (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5) | (1u << 7);
    memcpy(cmds[2].params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_don, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cmds[2].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, (uint64_t)max_tree * 8u);
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_don, 2u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Reject POS_IS_S32 without HAS_POS_BUF, LEN_IS_S32 without HAS_LEN_BUF, reserved bit 8 */
    p.flags = (1u << 1) | (1u << 3);
    memcpy(cmds[2].params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_don, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    p.flags = (1u << 1) | (1u << 5);
    memcpy(cmds[2].params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_don, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    p.flags = (1u << 1) | (1u << 8);
    memcpy(cmds[2].params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 5u, outs_don, 2u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Single-tensor mode (HAS_V_CACHE == 0, v_cache == NULL, static pos & len, gy = B * H_kv) */
    DfmM4Cmd scmds[2];
    scmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, kv_b, 1);
    scmds[1] = cmds[2];
    scmds[1].grid[1] = B * H_kv;
    scmds[1].args[0] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    scmds[1].args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    scmds[1].args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    p.flags = (1u << 0) | (1u << 7); /* BSHD, no V, static pos & len, s64 path */
    p.pos_static = 16u; p.accept_static = 5u;
    memcpy(scmds[1].params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), scmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 3u, outs_don, 1u, NULL, &active, NULL) == DFM_M4_OK);
    CHECK(active == 1u);

    /* Wrong grid.y for single-tensor mode rejected */
    scmds[1].grid[1] = B * H_kv * 2u;
    plen = pack_plan(plan, sizeof(plan), scmds, 2u, 0u, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 3u, outs_don, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_kv_compact_path_validation\n");
}

static void test_gated_delta_tree_verify_and_commit_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 4u * sizeof(DfmM4Cmd)];

    /* 1) GatedDeltaVerifyTree: strictly read-only state_ro in SPACE_IN, 4 full outputs */
    {
        DfmM4Cmd vcmds[3];
        DfmM4BufBinding vins[12], vouts[8], vscr;
        const DfmM4BufBinding *vscr_ptr = NULL;
        uint32_t ncmd = 0u, nin = 0u, nout = 0u;
        uint64_t scr_b = 0u;
        build_valid_plan_for_kid(
            DFM_M4_K_GATED_DELTA_VERIFY_TREE_BF16, vcmds, &ncmd,
            vins, &nin, vouts, &nout, &vscr, &vscr_ptr, &scr_b
        );
        uint32_t active = 0u;
        size_t plen = pack_plan(plan, sizeof(plan), vcmds, ncmd, scr_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, vins, nin, vouts, nout, NULL, &active, NULL) == DFM_M4_OK);
        CHECK(active == 1u);

        M4GatedDeltaVerifyTreeParams vp;
        memcpy(&vp, vcmds[0].params, sizeof(vp));
        /* Reject M == 0, M > 32, Hv % Hk != 0, Dk not multiple of 32, reserved flag bit 5 */
        vp.m = 0u; memcpy(vcmds[0].params, &vp, sizeof(vp));
        plen = pack_plan(plan, sizeof(plan), vcmds, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, vins, nin, vouts, nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        vp.m = 33u; memcpy(vcmds[0].params, &vp, sizeof(vp));
        plen = pack_plan(plan, sizeof(plan), vcmds, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, vins, nin, vouts, nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        vp.m = 4u; vp.hv = 3u; memcpy(vcmds[0].params, &vp, sizeof(vp));
        plen = pack_plan(plan, sizeof(plan), vcmds, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, vins, nin, vouts, nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        vp.hv = 4u; vp.flags |= 32u; memcpy(vcmds[0].params, &vp, sizeof(vp));
        plen = pack_plan(plan, sizeof(plan), vcmds, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, vins, nin, vouts, nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        /* Reject invalid strided q_off without q_tok_stride */
        vp.flags &= ~32u; vp.q_off = 4u; memcpy(vcmds[0].params, &vp, sizeof(vp));
        plen = pack_plan(plan, sizeof(plan), vcmds, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, vins, nin, vouts, nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 2) GatedDeltaCommitPath: partial RW donated state_rw, requires COPY_BYTES when non-donated */
    {
        DfmM4Cmd ccmds[3];
        DfmM4BufBinding cins[12], couts[8], cscr;
        const DfmM4BufBinding *cscr_ptr = NULL;
        uint32_t ncmd = 0u, nin = 0u, nout = 0u;
        uint64_t scr_b = 0u;
        build_valid_plan_for_kid(
            DFM_M4_K_GATED_DELTA_COMMIT_PATH_BF16, ccmds, &ncmd,
            cins, &nin, couts, &nout, &cscr, &cscr_ptr, &scr_b
        );
        uint32_t active = 0u;
        size_t plen = pack_plan(plan, sizeof(plan), ccmds, ncmd, scr_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, cins, nin, couts, nout, NULL, &active, NULL) == DFM_M4_OK);
        CHECK(active == 2u);
        /* Donated state_rw skips COPY_BYTES (active == 1) */
        DfmM4BufBinding couts_don[1] = { cins[4] };
        CHECK(validate_plan_no_jit(&ctx, plan, plen, cins, nin, couts_don, 1u, NULL, &active, NULL) == DFM_M4_OK);
        CHECK(active == 1u);
        /* Missing preceding COPY_BYTES on non-donated output rejected */
        plen = pack_plan(plan, sizeof(plan), &ccmds[1], 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, cins, nin, couts, nout, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        /* Reject max_accept == 0, max_accept > 32, M > 32, non-zero pad0 */
        M4GatedDeltaCommitPathParams cp;
        memcpy(&cp, ccmds[1].params, sizeof(cp));
        cp.max_accept = 0u; memcpy(ccmds[1].params, &cp, sizeof(cp));
        plen = pack_plan(plan, sizeof(plan), ccmds, ncmd, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, cins, nin, couts_don, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        cp.max_accept = 33u; memcpy(ccmds[1].params, &cp, sizeof(cp));
        plen = pack_plan(plan, sizeof(plan), ccmds, ncmd, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, cins, nin, couts_don, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        cp.max_accept = 4u; cp.pad0 = 1u; memcpy(ccmds[1].params, &cp, sizeof(cp));
        plen = pack_plan(plan, sizeof(plan), ccmds, ncmd, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, cins, nin, couts_don, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    printf("PASS: test_gated_delta_tree_verify_and_commit_validation\n");
}

static void test_moe_expert_glu_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[4096];

    DfmM4Cmd cmds[3];
    DfmM4BufBinding ins[12], outs[8], scr;
    const DfmM4BufBinding *scr_ptr = NULL;
    uint32_t ncmd = 0u, nin = 0u, nout = 0u;
    uint64_t scr_b = 0u;

    build_valid_plan_for_kid(
        DFM_M4_K_GATHER_QMM_W4G64_EXPERT_GLU_BF16, cmds, &ncmd,
        ins, &nin, outs, &nout, &scr, &scr_ptr, &scr_b
    );
    uint32_t active = 0u;
    size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, &active, NULL) == DFM_M4_OK);
    CHECK(active == 2u);

    /* Reject missing preceding MOE_ROUTE_PLAN (unproven tile descriptors -> unsound full_wmask) */
    plen = pack_plan(plan, sizeof(plan), &cmds[1], 1u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject mismatched bm / max_tiles against route plan */
    M4GatherQmmExpertGluParams gp;
    memcpy(&gp, cmds[1].params, sizeof(gp));
    gp.bm = 16u;
    gp.max_tiles = (gp.M * gp.K_top) / 16u + gp.E + 1u;
    cmds[1].grid[0] = gp.max_tiles;
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Restore valid plan, then reject bad grid.y, reserved flag bit 2, and paired non-zero gate_off */
    build_valid_plan_for_kid(
        DFM_M4_K_GATHER_QMM_W4G64_EXPERT_GLU_F16, cmds, &ncmd,
        ins, &nin, outs, &nout, &scr, &scr_ptr, &scr_b
    );
    cmds[1].grid[1] = 1u; /* N=64 requires ceil_div(64,32)=2 */
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    cmds[1].grid[1] = 2u;

    memcpy(&gp, cmds[1].params, sizeof(gp));
    /* Accept skip_gemv (bit 2) at bm=32 with BN=32 grid.y */
    gp.flags = 4u;
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, &active, NULL) == DFM_M4_OK);

    /* Reject nax_1x4 (bit 3) at bm=32, or without skip_gemv, or reserved bit 4 */
    gp.flags = 12u;
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    gp.flags = 16u;
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Accept nax_1x4 (bit 3 | bit 2) at bm=16 with BN=64 grid.y=1, reject BN=32 grid.y=2 or missing bit 2 */
    {
        DfmM4Cmd c16[3];
        memcpy(c16, cmds, sizeof(c16));
        M4MoeRoutePlanParams rp16;
        memcpy(&rp16, c16[0].params, sizeof(rp16));
        rp16.bm = 16u;
        rp16.max_tiles = rp16.pairs / 16u + rp16.E + 1u;
        memcpy(c16[0].params, &rp16, sizeof(rp16));
        uint64_t sp_len = (uint64_t)rp16.pairs * 4u;
        uint64_t sp_st = (sp_len + 255u) & ~255u;
        uint64_t td_len = (uint64_t)rp16.max_tiles * 16u;
        uint64_t td_st = (td_len + 255u) & ~255u;
        uint64_t scr16_b = sp_st + td_st + 256u;
        DfmM4BufBinding scr16 = make_binding(30u, 0u, scr16_b, scr16_b);
        c16[0].args[2] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, sp_st, td_len);
        c16[0].args[3] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, sp_st + td_st, 4u);
        c16[1].args[8] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, sp_st, td_len);
        c16[1].args[9] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, sp_st + td_st, 4u);
        M4GatherQmmExpertGluParams gp16;
        memcpy(&gp16, cmds[1].params, sizeof(gp16));
        gp16.bm = 16u;
        gp16.max_tiles = rp16.max_tiles;
        gp16.flags = 14u; /* round_step | skip_gemv | nax_1x4_bn64 */
        c16[1].grid[0] = gp16.max_tiles;
        c16[1].grid[1] = 1u; /* N=64 -> ceil_div(64, 64) = 1 */
        memcpy(c16[1].params, &gp16, sizeof(gp16));
        plen = pack_plan(plan, sizeof(plan), c16, ncmd, scr16_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, &scr16, &active, NULL) == DFM_M4_OK);

        c16[1].grid[1] = 2u; /* wrong grid.y for nax_1x4_bn64 */
        plen = pack_plan(plan, sizeof(plan), c16, ncmd, scr16_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, &scr16, NULL, NULL) == DFM_M4_E_BOUNDS);

        c16[1].grid[1] = 1u;
        gp16.flags = 10u; /* nax_1x4 without skip_gemv */
        memcpy(c16[1].params, &gp16, sizeof(gp16));
        plen = pack_plan(plan, sizeof(plan), c16, ncmd, scr16_b, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, &scr16, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    gp.flags = 2u; gp.gate_off = 1u;
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Stacked (is_paired=0) symmetric (has_bias=0) valid plan with up_off=N */
    gp.is_paired = 0u; gp.has_bias = 0u; gp.w_rows = gp.N * 2u; gp.gate_off = 0u; gp.up_off = gp.N;
    memcpy(cmds[1].params, &gp, sizeof(gp));
    ins[1] = make_binding(1u, 0u, (uint64_t)gp.E * gp.w_rows * (gp.K / 8u) * 4u, 131072u);
    ins[2] = make_binding(2u, 0u, (uint64_t)gp.E * gp.w_rows * (gp.K / 64u) * 2u, 8192u);
    cmds[1].args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, ins[1].logical_len);
    cmds[1].args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, ins[2].logical_len);
    cmds[1].args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    cmds[1].args[4] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    cmds[1].args[5] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    cmds[1].args[6] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, &active, NULL) == DFM_M4_OK);
    CHECK(active == 2u);

    /* Reject OOB stacked up_off + N > w_rows */
    gp.up_off = gp.N + 1u;
    memcpy(cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, nin, outs, nout, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_moe_expert_glu_validation\n");
}

static void test_top_k_radix_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint32_t rows = 2u, cols = 4096u, k = 64u, splits = 8u, cand_cap = 512u;
    uint64_t in_b = (uint64_t)rows * cols * 2u;
    uint64_t hist_b = (uint64_t)rows * 2048u * 4u;
    uint64_t cnt_b = (uint64_t)rows * 4u;
    uint64_t cand_b = (uint64_t)rows * cand_cap * 4u;
    uint64_t val_b = (uint64_t)rows * k * 2u;
    uint64_t idx_b = (uint64_t)rows * k * 4u;
    uint64_t hist_off = 0u;
    uint64_t cnt_off = (hist_b + 255u) & ~255ULL;
    uint64_t cv_off = cnt_off + ((cnt_b + 255u) & ~255ULL);
    uint64_t ci_off = cv_off + ((cand_b + 255u) & ~255ULL);
    uint64_t scr_b = ci_off + ((cand_b + 255u) & ~255ULL);

    DfmM4BufBinding ins[1] = { make_binding(0u, 0u, in_b, 32768u) };
    DfmM4BufBinding outs[2] = { make_binding(10u, 0u, val_b, 4096u), make_binding(11u, 0u, idx_b, 4096u) };
    DfmM4BufBinding scr = make_binding(20u, 0u, scr_b, scr_b + 4096u);

    M4TopKRadixParams p;
    memset(&p, 0, sizeof(p));
    p.rows = rows; p.cols = cols; p.k = k; p.splits = splits;
    p.in_dtype = 0u; p.norm_mode = 1u; p.val_dtype = 2u; p.idx_dtype = 0u;
    p.cand_cap = cand_cap;
    outs[0] = make_binding(10u, 0u, (uint64_t)rows * k * 4u, 4096u);

    DfmM4Cmd cmds[4];
    memset(cmds, 0, sizeof(cmds));
    cmds[0].kernel_id = DFM_M4_K_TOP_K_RADIX_ZERO; cmds[0].kernel_inplace = 0xFFFFu;
    cmds[0].nargs = 2u; cmds[0].params_len = sizeof(p);
    cmds[0].alias_a = 0xFFu; cmds[0].alias_b = 0xFFu;
    cmds[0].grid[0] = rows * 8u; cmds[0].grid[1] = 1u; cmds[0].grid[2] = 1u;
    cmds[0].tg[0] = 256u; cmds[0].tg[1] = 1u; cmds[0].tg[2] = 1u;
    cmds[0].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, hist_off, hist_b);
    cmds[0].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, cnt_off, cnt_b);
    memcpy(cmds[0].params, &p, sizeof(p));

    cmds[1].kernel_id = DFM_M4_K_TOP_K_RADIX_HIST; cmds[1].kernel_inplace = 0xFFFFu;
    cmds[1].nargs = 2u; cmds[1].params_len = sizeof(p);
    cmds[1].alias_a = 0xFFu; cmds[1].alias_b = 0xFFu;
    cmds[1].grid[0] = splits; cmds[1].grid[1] = rows; cmds[1].grid[2] = 1u;
    cmds[1].tg[0] = 256u; cmds[1].tg[1] = 1u; cmds[1].tg[2] = 1u;
    cmds[1].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, in_b);
    cmds[1].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, hist_off, hist_b);
    memcpy(cmds[1].params, &p, sizeof(p));

    cmds[2].kernel_id = DFM_M4_K_TOP_K_RADIX_COMPACT; cmds[2].kernel_inplace = 0xFFFFu;
    cmds[2].nargs = 5u; cmds[2].params_len = sizeof(p);
    cmds[2].alias_a = 0xFFu; cmds[2].alias_b = 0xFFu;
    cmds[2].grid[0] = splits; cmds[2].grid[1] = rows; cmds[2].grid[2] = 1u;
    cmds[2].tg[0] = 256u; cmds[2].tg[1] = 1u; cmds[2].tg[2] = 1u;
    cmds[2].args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, in_b);
    cmds[2].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, hist_off, hist_b);
    cmds[2].args[2] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, cv_off, cand_b);
    cmds[2].args[3] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_WRITE, 0u, ci_off, cand_b);
    cmds[2].args[4] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, cnt_off, cnt_b);
    memcpy(cmds[2].params, &p, sizeof(p));

    cmds[3].kernel_id = DFM_M4_K_TOP_K_RADIX_SORT; cmds[3].kernel_inplace = 0xFFFFu;
    cmds[3].nargs = 5u; cmds[3].params_len = sizeof(p);
    cmds[3].alias_a = 0xFFu; cmds[3].alias_b = 0xFFu;
    cmds[3].grid[0] = rows; cmds[3].grid[1] = 1u; cmds[3].grid[2] = 1u;
    cmds[3].tg[0] = 256u; cmds[3].tg[1] = 1u; cmds[3].tg[2] = 1u;
    cmds[3].args[0] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, cv_off, cand_b);
    cmds[3].args[1] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, ci_off, cand_b);
    cmds[3].args[2] = make_arg(DFM_M4_SPACE_SCRATCH, DFM_M4_ARG_READ, 0u, cnt_off, cnt_b);
    cmds[3].args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, (uint64_t)rows * k * 4u);
    cmds[3].args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 1u, 0u, idx_b);
    memcpy(cmds[3].params, &p, sizeof(p));

    uint8_t plan[sizeof(DfmM4PlanHdr) + 4u * sizeof(DfmM4Cmd)];
    uint32_t active = 0u;
    size_t plen = pack_plan(plan, sizeof(plan), cmds, 4u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 2u, &scr, &active, NULL) == DFM_M4_OK);
    CHECK(active == 4u);

    /* Reject reading uninitialized scratch hist when ZERO stage is omitted */
    plen = pack_plan(plan, sizeof(plan), cmds + 1, 3u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 2u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject k > 64 */
    M4TopKRadixParams bad_p = p;
    bad_p.k = 65u;
    memcpy(cmds[0].params, &bad_p, sizeof(bad_p));
    plen = pack_plan(plan, sizeof(plan), cmds, 4u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 2u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Reject cand_cap < splits * k */
    bad_p = p;
    bad_p.splits = 16u;
    bad_p.cand_cap = 512u;
    memcpy(cmds[0].params, &bad_p, sizeof(bad_p));
    plen = pack_plan(plan, sizeof(plan), cmds, 4u, scr_b, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 2u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_top_k_radix_validation\n");
}

static void test_mxfp4_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];

    /* 1) QMM_MXFP4_GEMV (BF16, F16, F32): out-of-place, residual, and donated in-place */
    const uint16_t gemv_kids[3] = {
        DFM_M4_K_QMM_MXFP4_GEMV_BF16,
        DFM_M4_K_QMM_MXFP4_GEMV_F16,
        DFM_M4_K_QMM_MXFP4_GEMV_F32
    };
    const uint16_t gemv_inpl[3] = {
        DFM_M4_K_QMM_MXFP4_GEMV_BF16_INPLACE,
        DFM_M4_K_QMM_MXFP4_GEMV_F16_INPLACE,
        DFM_M4_K_QMM_MXFP4_GEMV_F32_INPLACE
    };
    const uint64_t gemv_eb[3] = { 2u, 2u, 4u };

    for (int t = 0; t < 3; t++) {
        uint64_t eb = gemv_eb[t];
        uint32_t M = 4u, N = 16u, K = 64u;
        uint64_t x_b = (uint64_t)M * K * eb;
        uint64_t w_b = (uint64_t)N * (K / 8u) * 4u;
        uint64_t s_b = (uint64_t)N * (K / 32u);
        uint64_t o_b = (uint64_t)M * N * eb;

        DfmM4BufBinding ins[4] = {
            make_binding(0u, 0u, x_b, 4096u),
            make_binding(1u, 0u, w_b, 4096u),
            make_binding(2u, 0u, s_b, 4096u),
            make_binding(3u, 0u, o_b, 4096u)
        };
        DfmM4BufBinding outs[1] = { make_binding(4u, 0u, o_b, 4096u) };

        DfmM4Cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kernel_id = gemv_kids[t];
        cmd.kernel_inplace = 0xFFFFu;
        cmd.nargs = 5u;
        cmd.params_len = sizeof(M4QmmParams);
        cmd.alias_a = 0xFFu;
        cmd.alias_b = 0xFFu;
        cmd.grid[0] = 4u; cmd.grid[1] = 1u; cmd.grid[2] = 1u;
        cmd.tg[0] = 128u; cmd.tg[1] = 1u; cmd.tg[2] = 1u;
        cmd.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
        cmd.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
        cmd.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, s_b);
        cmd.args[3] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        cmd.args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, o_b);

        M4QmmParams p;
        memset(&p, 0, sizeof(p));
        p.M = M; p.N = N; p.K = K; p.group_size = 32u; p.has_bias = 0u; p.epilogue = 0u;
        memcpy(cmd.params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* With residual + inplace partner (out-of-place and donated res == out) */
        cmd.kernel_inplace = gemv_inpl[t];
        cmd.alias_a = 3u; cmd.alias_b = 4u;
        cmd.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
        cmd.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, o_b);
        cmd.args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, o_b);
        p.epilogue = 1u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        DfmM4BufBinding outs_don[1] = { ins[3] };
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Reject epilogue == 0 with kernel_inplace set */
        p.epilogue = 0u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs_don, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* Reject bad group_size, has_bias, K % 32 != 0, M > 8, unaligned w_packed */
        p.epilogue = 1u; p.group_size = 64u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.group_size = 32u; p.has_bias = 1u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.has_bias = 0u; p.K = 48u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.K = 64u; p.M = 9u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.M = 4u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        DfmM4BufBinding bad_w[4] = { ins[0], make_binding(1u, 4u, w_b, 4096u), ins[2], ins[3] };
        CHECK(validate_plan_no_jit(&ctx, plan, plen, bad_w, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 2) QMM_MXFP4_NAX (BF16 64x64, F16 64x64, F32 32x32): out-of-place, residual, and donated in-place */
    const uint16_t nax_kids[3] = {
        DFM_M4_K_QMM_MXFP4_NAX_BF16,
        DFM_M4_K_QMM_MXFP4_NAX_F16,
        DFM_M4_K_QMM_MXFP4_NAX_F32
    };
    const uint16_t nax_inpl[3] = {
        DFM_M4_K_QMM_MXFP4_NAX_BF16_INPLACE,
        DFM_M4_K_QMM_MXFP4_NAX_F16_INPLACE,
        DFM_M4_K_QMM_MXFP4_NAX_F32_INPLACE
    };
    const uint32_t nax_tile[3] = { 64u, 64u, 32u };

    for (int t = 0; t < 3; t++) {
        uint64_t eb = gemv_eb[t];
        uint32_t tile = nax_tile[t];
        uint32_t M = 70u, N = 80u, K = 64u;
        uint64_t x_b = (uint64_t)M * K * eb;
        uint64_t w_b = (uint64_t)N * (K / 8u) * 4u;
        uint64_t s_b = (uint64_t)N * (K / 32u);
        uint64_t o_b = (uint64_t)M * N * eb;

        DfmM4BufBinding ins[4] = {
            make_binding(0u, 0u, x_b, 65536u),
            make_binding(1u, 0u, w_b, 65536u),
            make_binding(2u, 0u, s_b, 4096u),
            make_binding(3u, 0u, o_b, 65536u)
        };
        DfmM4BufBinding outs[1] = { make_binding(4u, 0u, o_b, 65536u) };

        DfmM4Cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kernel_id = nax_kids[t];
        cmd.kernel_inplace = nax_inpl[t];
        cmd.nargs = 5u;
        cmd.params_len = sizeof(M4QmmParams);
        cmd.alias_a = 3u; cmd.alias_b = 4u;
        cmd.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
        cmd.grid[0] = (N + tile - 1u) / tile;
        cmd.grid[1] = (M + tile - 1u) / tile;
        cmd.grid[2] = 1u;
        cmd.tg[0] = 128u; cmd.tg[1] = 1u; cmd.tg[2] = 1u;
        cmd.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
        cmd.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
        cmd.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, s_b);
        cmd.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, o_b);
        cmd.args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, o_b);

        M4QmmParams p;
        memset(&p, 0, sizeof(p));
        p.M = M; p.N = N; p.K = K; p.group_size = 32u; p.has_bias = 0u; p.epilogue = 1u;
        memcpy(cmd.params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        DfmM4BufBinding outs_don[1] = { ins[3] };
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Reject wrong grid */
        cmd.grid[0] += 1u;
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 2b) Metal 4.1 QMM_MXFP4_HW_F16 (64x64 tensor_blockwise): out-of-place, residual, donated, K==0 rejection */
    {
        uint32_t M = 70u, N = 80u, K = 64u;
        uint64_t x_b = (uint64_t)M * K * 2u;
        uint64_t w_b = (uint64_t)N * (K / 8u) * 4u;
        uint64_t s_b = (uint64_t)N * (K / 32u);
        uint64_t o_b = (uint64_t)M * N * 2u;

        DfmM4BufBinding ins[4] = {
            make_binding(0u, 0u, x_b, 65536u),
            make_binding(1u, 0u, w_b, 65536u),
            make_binding(2u, 0u, s_b, 4096u),
            make_binding(3u, 0u, o_b, 65536u)
        };
        DfmM4BufBinding outs[1] = { make_binding(4u, 0u, o_b, 65536u) };

        DfmM4Cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kernel_id = DFM_M4_K_QMM_MXFP4_HW_F16;
        cmd.kernel_inplace = DFM_M4_K_QMM_MXFP4_HW_F16_INPLACE;
        cmd.nargs = 5u;
        cmd.params_len = sizeof(M4QmmParams);
        cmd.alias_a = 3u; cmd.alias_b = 4u;
        cmd.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
        cmd.grid[0] = (N + 63u) / 64u;
        cmd.grid[1] = (M + 63u) / 64u;
        cmd.grid[2] = 1u;
        cmd.tg[0] = 128u; cmd.tg[1] = 1u; cmd.tg[2] = 1u;
        cmd.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
        cmd.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, w_b);
        cmd.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, s_b);
        cmd.args[3] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 3u, 0u, o_b);
        cmd.args[4] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, o_b);

        M4QmmParams p;
        memset(&p, 0, sizeof(p));
        p.M = M; p.N = N; p.K = K; p.group_size = 32u; p.has_bias = 0u; p.epilogue = 1u;
        memcpy(cmd.params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        DfmM4BufBinding outs_don[1] = { ins[3] };
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Reject K == 0 and K % 32 != 0 for hardware tensor_blockwise */
        p.K = 0u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.K = 48u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* Reject unaligned weight offset */
        p.K = K;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        DfmM4BufBinding bad_w[4] = { ins[0], make_binding(1u, 8u, w_b, 65536u), ins[2], ins[3] };
        CHECK(validate_plan_no_jit(&ctx, plan, plen, bad_w, 4u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 3) QUANT_DEQUANT_MXFP4 (BF16, F16, F32) */
    const uint16_t dq_kids[3] = {
        DFM_M4_K_QUANT_DEQUANT_MXFP4_BF16,
        DFM_M4_K_QUANT_DEQUANT_MXFP4_F16,
        DFM_M4_K_QUANT_DEQUANT_MXFP4_F32
    };
    for (int t = 0; t < 3; t++) {
        uint64_t eb = gemv_eb[t];
        uint32_t rows = 16u, k_in = 64u;
        uint64_t w_b = (uint64_t)rows * (k_in / 8u) * 4u;
        uint64_t s_b = (uint64_t)rows * (k_in / 32u);
        uint64_t d_b = (uint64_t)rows * k_in * eb;

        DfmM4BufBinding ins[2] = {
            make_binding(0u, 0u, w_b, 4096u),
            make_binding(1u, 0u, s_b, 4096u)
        };
        DfmM4BufBinding outs[1] = { make_binding(2u, 0u, d_b, 8192u) };

        DfmM4Cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kernel_id = dq_kids[t];
        cmd.kernel_inplace = 0xFFFFu;
        cmd.nargs = 3u;
        cmd.params_len = sizeof(M4QuantDequantParams);
        cmd.alias_a = 0xFFu; cmd.alias_b = 0xFFu;
        cmd.grid[0] = 1u; cmd.grid[1] = 1u; cmd.grid[2] = 1u;
        cmd.tg[0] = 256u; cmd.tg[1] = 1u; cmd.tg[2] = 1u;
        cmd.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, w_b);
        cmd.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, s_b);
        cmd.args[2] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, d_b);

        M4QuantDequantParams p;
        memset(&p, 0, sizeof(p));
        p.rows = rows; p.k_in = k_in; p.bits = 4u; p.group_size = 32u; p.has_bias = 0u;
        memcpy(cmd.params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Reject bits != 4, group_size != 32, has_bias != 0, k_in % 32 != 0 */
        p.bits = 8u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.bits = 4u; p.group_size = 64u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.group_size = 32u; p.has_bias = 1u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.has_bias = 0u; p.k_in = 16u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 4) HADAMARD32 (BF16, F16, F32, out-of-place and donated in-place) */
    const uint16_t h32_kids[3][2] = {
        { DFM_M4_K_HADAMARD32_BF16, DFM_M4_K_HADAMARD32_BF16_INPLACE },
        { DFM_M4_K_HADAMARD32_F16,  DFM_M4_K_HADAMARD32_F16_INPLACE  },
        { DFM_M4_K_HADAMARD32_F32,  DFM_M4_K_HADAMARD32_F32_INPLACE  }
    };
    for (int t = 0; t < 3; t++) {
        uint64_t eb = gemv_eb[t];
        uint32_t nb = 17u;
        uint64_t x_b = (uint64_t)nb * 32u * eb;
        DfmM4BufBinding ins[1] = { make_binding(0u, 0u, x_b, 8192u) };
        DfmM4BufBinding outs[1] = { make_binding(1u, 0u, x_b, 8192u) };

        DfmM4Cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kernel_id = h32_kids[t][0];
        cmd.kernel_inplace = h32_kids[t][1];
        cmd.nargs = 2u;
        cmd.params_len = sizeof(M4Hadamard32Params);
        cmd.alias_a = 0u; cmd.alias_b = 1u;
        cmd.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
        cmd.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(nb, 4u);
        cmd.grid[1] = 1u; cmd.grid[2] = 1u;
        cmd.tg[0] = 128u; cmd.tg[1] = 1u; cmd.tg[2] = 1u;
        cmd.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, x_b);
        cmd.args[1] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, x_b);

        M4Hadamard32Params p;
        memset(&p, 0, sizeof(p));
        p.num_blocks = nb;
        memcpy(cmd.params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Donated in-place aliasing */
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, ins, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Reject num_blocks == 0, non-zero pad, wrong tg_total, wrong grid, short buffer */
        p.num_blocks = 0u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.num_blocks = nb; p.pad0 = 1u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        p.pad0 = 0u;
        memcpy(cmd.params, &p, sizeof(p));
        cmd.tg[0] = 64u;
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        cmd.tg[0] = 128u; cmd.grid[0] = 1u;
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        cmd.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(nb, 4u);
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        DfmM4BufBinding short_out[1] = { make_binding(1u, 0u, x_b - eb, 8192u) };
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 1u, short_out, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    printf("PASS: test_mxfp4_validation\n");
}

static void test_gemm_v2_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];

    /* 1) FP8 E4M3 & E5M2 (NT + NN, bf16/f16/f32, batched, residual + donated inplace) */
    const uint16_t fp8_kids[4] = {
        DFM_M4_K_GEMM_FP8_E4M3_NT,
        DFM_M4_K_GEMM_FP8_E4M3_NN,
        DFM_M4_K_GEMM_FP8_E5M2_NT,
        DFM_M4_K_GEMM_FP8_E5M2_NN
    };
    const uint16_t fp8_inpl[4] = {
        DFM_M4_K_GEMM_FP8_E4M3_NT_INPLACE,
        DFM_M4_K_GEMM_FP8_E4M3_NN_INPLACE,
        DFM_M4_K_GEMM_FP8_E5M2_NT_INPLACE,
        DFM_M4_K_GEMM_FP8_E5M2_NN_INPLACE
    };

    for (int i = 0; i < 4; i++) {
        int is_nn = (i & 1) != 0;
        uint32_t M = 70u, N = is_nn ? 96u : 70u, K = 64u, B = 2u;
        for (uint32_t dt = 0u; dt <= 2u; dt++) {
            uint64_t o_eb = (dt == 2u) ? 4u : 2u;
            uint64_t a_b = (uint64_t)B * M * K;
            uint64_t b_b = (uint64_t)B * K * N;
            uint64_t o_b = (uint64_t)B * M * N * o_eb;

            DfmM4BufBinding ins[3] = {
                make_binding(0u, 0u, a_b, 131072u),
                make_binding(1u, 0u, b_b, 131072u),
                make_binding(2u, 0u, o_b, 131072u)
            };
            DfmM4BufBinding outs[1] = { make_binding(3u, 0u, o_b, 131072u) };

            DfmM4Cmd cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.kernel_id = fp8_kids[i];
            cmd.kernel_inplace = fp8_inpl[i];
            cmd.nargs = 4u;
            cmd.params_len = sizeof(M4GemmV2Params);
            cmd.alias_a = 2u; cmd.alias_b = 3u;
            cmd.cmd_flags = DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL;
            cmd.grid[0] = (N + 63u) / 64u;
            cmd.grid[1] = (M + 63u) / 64u;
            cmd.grid[2] = B;
            cmd.tg[0] = 128u; cmd.tg[1] = 1u; cmd.tg[2] = 1u;
            cmd.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, a_b);
            cmd.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, b_b);
            cmd.args[2] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 2u, 0u, o_b);
            cmd.args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_READ | DFM_M4_ARG_WRITE, 0u, 0u, o_b);

            M4GemmV2Params p;
            memset(&p, 0, sizeof(p));
            p.M = M; p.N = N; p.K = K; p.out_dtype = dt; p.epilogue = 1u;
            p.batch_count = B;
            p.a_batch_stride = M * K;
            p.b_batch_stride = K * N;
            p.out_batch_stride = M * N;
            memcpy(cmd.params, &p, sizeof(p));
            size_t plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
            CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 3u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

            DfmM4BufBinding outs_don[1] = { ins[2] };
            CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 3u, outs_don, 1u, NULL, NULL, NULL) == DFM_M4_OK);

            /* Reject out_dtype == 3 (s32) for FP8 */
            p.out_dtype = 3u;
            memcpy(cmd.params, &p, sizeof(p));
            plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
            CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 3u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

            /* Reject K % 32 != 0 */
            p.out_dtype = dt; p.K = 48u;
            memcpy(cmd.params, &p, sizeof(p));
            plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
            CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 3u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

            /* Reject NN N % 32 != 0 */
            if (is_nn) {
                p.K = K; p.N = 80u;
                cmd.grid[0] = (p.N + 63u) / 64u;
                memcpy(cmd.params, &p, sizeof(p));
                plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
                CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 3u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
                p.N = N; cmd.grid[0] = (N + 63u) / 64u;
            }

            /* Reject unaligned 16B A/B binding */
            p.K = K;
            memcpy(cmd.params, &p, sizeof(p));
            plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
            DfmM4BufBinding bad_a[3] = { make_binding(0u, 8u, a_b, 131072u), ins[1], ins[2] };
            CHECK(validate_plan_no_jit(&ctx, plan, plen, bad_a, 3u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        }
    }

    /* 2) INT8 x INT8 -> INT32 (NT & NN) + INT8 x {W4, W2} -> INT32 */
    const uint16_t int_kids[4] = {
        DFM_M4_K_GEMM_INT8_NT,
        DFM_M4_K_GEMM_INT8_NN,
        DFM_M4_K_QMM_INT8_W4_NAX,
        DFM_M4_K_QMM_INT8_W2_NAX
    };
    for (int i = 0; i < 4; i++) {
        uint32_t M = 32u, N = 64u, K = 64u;
        uint64_t a_b = (uint64_t)M * K;
        uint64_t b_b = (i == 2) ? ((uint64_t)N * (K / 2u))
                     : ((i == 3) ? ((uint64_t)N * (K / 4u)) : ((uint64_t)K * N));
        uint64_t o_b = (uint64_t)M * N * 4u;

        DfmM4BufBinding ins[2] = {
            make_binding(0u, 0u, a_b, 65536u),
            make_binding(1u, 0u, b_b, 65536u)
        };
        DfmM4BufBinding outs[1] = { make_binding(3u, 0u, o_b, 65536u) };

        DfmM4Cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kernel_id = int_kids[i];
        cmd.kernel_inplace = 0xFFFFu;
        cmd.nargs = 4u;
        cmd.params_len = sizeof(M4GemmV2Params);
        cmd.alias_a = 0xFFu; cmd.alias_b = 0xFFu;
        cmd.grid[0] = 1u; cmd.grid[1] = 1u; cmd.grid[2] = 1u;
        cmd.tg[0] = 128u; cmd.tg[1] = 1u; cmd.tg[2] = 1u;
        cmd.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, a_b);
        cmd.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, b_b);
        cmd.args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        cmd.args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, o_b);

        M4GemmV2Params p;
        memset(&p, 0, sizeof(p));
        p.M = M; p.N = N; p.K = K; p.out_dtype = 3u; p.epilogue = 0u;
        p.batch_count = 1u; p.a_batch_stride = M * K; p.b_batch_stride = (uint32_t)b_b; p.out_batch_stride = M * N;
        memcpy(cmd.params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Reject non-s32 out_dtype for INT8/sub-byte */
        p.out_dtype = 2u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    /* 3) Persistent-TG FP8 E4M3 NT: bounds on persist_tgs and persistent_tg_128 */
    {
        uint32_t M = 128u, N = 128u, K = 64u;
        uint64_t a_b = (uint64_t)M * K;
        uint64_t b_b = (uint64_t)N * K;
        uint64_t o_b = (uint64_t)M * N * 4u;
        DfmM4BufBinding ins[2] = {
            make_binding(0u, 0u, a_b, 65536u),
            make_binding(1u, 0u, b_b, 65536u)
        };
        DfmM4BufBinding outs[1] = { make_binding(3u, 0u, o_b, 65536u) };

        DfmM4Cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.kernel_id = DFM_M4_K_GEMM_FP8_E4M3_NT_PERSIST;
        cmd.kernel_inplace = 0xFFFFu;
        cmd.nargs = 4u;
        cmd.params_len = sizeof(M4GemmV2Params);
        cmd.alias_a = 0xFFu; cmd.alias_b = 0xFFu;
        cmd.grid[0] = 96u; cmd.grid[1] = 1u; cmd.grid[2] = 1u;
        cmd.tg[0] = 128u; cmd.tg[1] = 1u; cmd.tg[2] = 1u;
        cmd.args[0] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 0u, 0u, a_b);
        cmd.args[1] = make_arg(DFM_M4_SPACE_IN, DFM_M4_ARG_READ, 1u, 0u, b_b);
        cmd.args[2] = make_arg(DFM_M4_SPACE_NULL, DFM_M4_ARG_READ, 0u, 0u, 0u);
        cmd.args[3] = make_arg(DFM_M4_SPACE_OUT, DFM_M4_ARG_WRITE, 0u, 0u, o_b);

        M4GemmV2Params p;
        memset(&p, 0, sizeof(p));
        p.M = M; p.N = N; p.K = K; p.out_dtype = 2u; p.epilogue = 0u;
        p.batch_count = 1u; p.a_batch_stride = M * K; p.b_batch_stride = N * K; p.out_batch_stride = M * N;
        p.persist_tgs = 96u;
        memcpy(cmd.params, &p, sizeof(p));
        size_t plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

        /* Reject persist_tgs > ctx.persistent_tg_128 */
        p.persist_tgs = 97u; cmd.grid[0] = 97u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* Reject persist_tgs == 0 */
        p.persist_tgs = 0u; cmd.grid[0] = 1u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

        /* Reject when ctx.persistent_tg_128 == 0 (e.g. Apple10) */
        p.persist_tgs = 16u; cmd.grid[0] = 16u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        ctx.persistent_tg_128 = 0u;
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
        ctx.persistent_tg_128 = 96u;

        /* Reject epilogue != 0 for persistent kernel */
        p.epilogue = 1u;
        memcpy(cmd.params, &p, sizeof(p));
        plen = pack_plan(plan, sizeof(plan), &cmd, 1u, 0u, 0u);
        CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, 2u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    }

    printf("PASS: test_gemm_v2_validation\n");
}

static void test_lm_head_shortlist_and_prefault_validation(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + 3u * sizeof(DfmM4Cmd)];
    DfmM4Cmd cmds[3];
    DfmM4BufBinding ins[16];
    DfmM4BufBinding outs[8];
    DfmM4BufBinding scr;
    const DfmM4BufBinding *scr_ptr = NULL;
    uint32_t ncmd = 0u, num_in = 0u, num_out = 0u;
    uint64_t scr_bytes = 0u;

    /* 1) PrefaultPages: reject num_pages == 0, non-zero pad, short buffer */
    build_valid_plan_for_kid(DFM_M4_K_PREFAULT_PAGES, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    size_t plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_OK);
    M4PrefaultPagesParams pp;
    memcpy(&pp, cmds[0].params, sizeof(pp));
    pp.num_pages = 0u;
    memcpy(cmds[0].params, &pp, sizeof(pp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    pp.num_pages = 4u; pp.pad0 = 1u;
    memcpy(cmds[0].params, &pp, sizeof(pp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2) QMM -> Q2_g64_mse: reject K % 64 != 0, bad tg, unaligned w2_out */
    build_valid_plan_for_kid(DFM_M4_K_Q6G64_TO_Q2G64_MSE_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    M4Q2ShortlistParams qp;
    memcpy(&qp, cmds[0].params, sizeof(qp));
    qp.K = 96u;
    memcpy(cmds[0].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 3) Pass 1: reject num_cands != grid_x * 8, rows_per_sg == 0, rows_per_sg > 128 */
    build_valid_plan_for_kid(DFM_M4_K_Q2_G64_PASS1_TOP2_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    memcpy(&qp, cmds[0].params, sizeof(qp));
    qp.num_cands += 1u;
    memcpy(cmds[0].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.num_cands -= 1u; qp.rows_per_sg = 129u;
    memcpy(cmds[0].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 4) Pass 2: reject top_k == 0, top_k > 128, invalid flags bit 2, 4-byte out with s64 flag */
    build_valid_plan_for_kid(DFM_M4_K_Q2_PASS2_RERANK_W6G64_BF16, cmds, &ncmd, ins, &num_in, outs, &num_out, &scr, &scr_ptr, &scr_bytes);
    memcpy(&qp, cmds[0].params, sizeof(qp));
    qp.top_k = 129u;
    memcpy(cmds[0].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.top_k = 64u; qp.flags = 4u;
    memcpy(cmds[0].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);
    qp.flags = 1u;
    cmds[0].args[6].length = 4u;
    outs[0] = make_binding(10u, 0u, 4u, 64u);
    memcpy(cmds[0].params, &qp, sizeof(qp));
    plen = pack_plan(plan, sizeof(plan), cmds, ncmd, scr_bytes, 0u);
    CHECK(validate_plan_no_jit(&ctx, plan, plen, ins, num_in, outs, num_out, scr_ptr, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_lm_head_shortlist_and_prefault_validation\n");
}

int main(void) {
    test_kernel_metadata_table();
    test_unknown_kernel_and_family_rejection();
    test_null_and_header_guards();
    test_grid_alignment_and_bounds();
    test_scratch_and_range_set_growth();
    test_qkv_post_validation();
    test_out_defined_donation_liveness_and_aliasing();
    test_intra_arg_write_races();
    test_jit_desc_audit();
    test_jit_plan_validation();
    test_conv1d_and_rms_norm_ex_validation();
    test_gated_delta_validation();
    test_shortk_and_quant_gather_validation();
    test_topk_mixed_gemm_and_weighted_combine_validation();
    test_moe_decode_validation();
    test_moe_prefill_validation();
    test_qkv_post_ex_and_flash_gqa_validation();
    test_key_compress_and_block_sparse_validation();
    test_group_mix_bcast_add_and_splitk_validation();
    test_overflow_and_flag_guards();
    test_kv_compact_path_validation();
    test_gated_delta_tree_verify_and_commit_validation();
    test_moe_expert_glu_validation();
    test_top_k_radix_validation();
    test_mxfp4_validation();
    test_gemm_v2_validation();
    test_lm_head_shortlist_and_prefault_validation();
    test_all_extended_opcodes_accept_and_unsupported();
    test_fuzz_malformed_pod_20000();
    printf("ALL METAL 4 PURE-C VALIDATOR & 20K FUZZ TESTS PASSED\n");
    return 0;
}
