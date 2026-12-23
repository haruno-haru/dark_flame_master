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

/* Distinct non-NULL sentinel handles representing synthetic MTLBuffer objects. */
static uint8_t g_fake_null_buf_obj;
static uint8_t g_fake_pso_objs[DFM_M4_KERNEL_COUNT];
static uint8_t g_fake_buf_objs[128];

static void init_fake_ctx(DfmM4Ctx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->null_buf = &g_fake_null_buf_obj;
    ctx->fast_nax_ok = 1;
    ctx->staged_w4_ok = 1;
    ctx->prefill_nax_ok = 1;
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
    if (meta.family == M4_FAM_QMM_W4_GEMV_G64) {
        c.tg[0] = 64u; c.tg[1] = 1u; c.tg[2] = 1u;
        c.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, 2u); c.grid[1] = 1u; c.grid[2] = 1u;
    } else if (meta.family == M4_FAM_QMM_W4_GEMV || meta.family == M4_FAM_QMM_W8_GEMV) {
        uint64_t rpt = (M == 1u && meta.family == M4_FAM_QMM_W8_GEMV) ? 8u : 4u;
        c.tg[0] = 128u; c.tg[1] = 1u; c.tg[2] = 1u;
        c.grid[0] = (uint32_t)dfm_m4_ceil_div_u64(N, rpt); c.grid[1] = 1u; c.grid[2] = 1u;
    } else if (meta.family == M4_FAM_QMM_W4_STAGED64) {
        c.tg[0] = 32u; c.tg[1] = 4u; c.tg[2] = 1u;
        c.grid[0] = N / 64u; c.grid[1] = (uint32_t)dfm_m4_ceil_div_u64(M, 64u); c.grid[2] = 1u;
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

/* ---------------- Unit Tests ---------------- */

static void test_kernel_metadata_table(void) {
    for (uint32_t i = 0; i < DFM_M4_KERNEL_COUNT; i++) {
        CHECK(kKernelNames[i] != NULL);
        CHECK(strncmp(kKernelNames[i], "dfm_m4_", 7) == 0);
        for (uint32_t j = i + 1u; j < DFM_M4_KERNEL_COUNT; j++) {
            CHECK(strcmp(kKernelNames[i], kKernelNames[j]) != 0);
        }
        M4KernelMeta m = dfm_m4_kernel_meta((uint16_t)i);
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
    printf("PASS: test_kernel_metadata_table\n");
}

static void test_null_and_header_guards(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);
    uint8_t plan[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];
    DfmM4Cmd c = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, 0xFFFFu);
    size_t plen = pack_plan(plan, sizeof(plan), &c, 1u, 0u, 0u);
    DfmM4BufBinding ins[1] = { make_binding(0u, 0u, 512u, 4096u) };
    DfmM4BufBinding outs[1] = { make_binding(1u, 0u, 512u, 4096u) };

    CHECK(dfm_m4_validate_plan_internal(NULL, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(dfm_m4_validate_plan_internal(&ctx, NULL, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, sizeof(DfmM4PlanHdr) - 1u, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, NULL, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, NULL, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen - 1u, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Corrupt magic, abi, flags */
    DfmM4PlanHdr hdr;
    memcpy(&hdr, plan, sizeof(hdr));
    hdr.magic ^= 1u;
    memcpy(plan, &hdr, sizeof(hdr));
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    hdr.magic = DFM_M4_PLAN_MAGIC;
    hdr.plan_abi = DFM_M4_PLAN_ABI + 1u;
    memcpy(plan, &hdr, sizeof(hdr));
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    hdr.plan_abi = DFM_M4_PLAN_ABI;
    hdr.flags = 2u;
    memcpy(plan, &hdr, sizeof(hdr));
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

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
    CHECK(dfm_m4_validate_plan_internal(&ctx, over_plan, over_len, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    free(over_plan);

    /* Valid baseline */
    hdr.ncmd = 1u;
    memcpy(plan, &hdr, sizeof(hdr));
    uint32_t active = 0u;
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, &active, NULL) == DFM_M4_OK);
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
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Misaligned X (offset 4, needs 8B) */
    ins[0].base_offset = 4u;
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ins[0].base_offset = 0u;

    /* Misaligned W (offset 8, needs 16B) */
    ins[1].base_offset = 8u;
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ins[1].base_offset = 0u;

    /* Wrong grid[0] */
    c.grid[0] = 31u;
    plen = pack_plan(plan, sizeof(plan), &c, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    c.grid[0] = 32u;

    /* Non-1 tg[1] on non-staged64 kernel */
    c.tg[0] = 32u; c.tg[1] = 2u;
    plen = pack_plan(plan, sizeof(plan), &c, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    c.tg[0] = 64u; c.tg[1] = 1u;

    /* Physical mtl_cap overflow on slab sub-binding */
    ins[0].base_offset = 4000u; /* 4000 + 256 > 4096 */
    plen = pack_plan(plan, sizeof(plan), &c, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ins[0].base_offset = 0u;

    /* Unsupported binding -> UNSUPPORTED */
    ins[0].supported = 0u;
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);
    ins[0].supported = 1u;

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
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, st_ins, 5u, st_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Product 32*4*1 = 128 exceeds max_tg_threads = 64 even though each axis <= 64 */
    ctx.max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] = 64u;
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, st_ins, 5u, st_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    ctx.max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] = 1024u;

    st.tg[0] = 128u; st.tg[1] = 1u;
    plen = pack_plan(plan, sizeof(plan), &st, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, st_ins, 5u, st_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    st.tg[0] = 32u; st.tg[1] = 4u;

    /* Disabled PSO (e.g. lane self-test failed) -> UNSUPPORTED */
    ctx.psos[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] = NULL;
    plen = pack_plan(plan, sizeof(plan), &st, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, st_ins, 5u, st_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);
    ctx.psos[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] = &g_fake_pso_objs[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16];

    /* 3) Epilogue == 2 and in-place contracts (use donated output to isolate epilogue checks) */
    DfmM4BufBinding don_out[1] = { ins[4] };
    DfmM4Cmd ok_ip_ep2 = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_BF16_INPLACE, 0xFFFFu, 1u, 64u, 128u, 64u, 1u, 2u);
    plen = pack_plan(plan, sizeof(plan), &ok_ip_ep2, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Same epilogue==2 inplace on NON-donated output fails because out[0] is unreadable */
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    DfmM4Cmd bad_ep2 = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_BF16, 0xFFFFu, 1u, 64u, 128u, 64u, 1u, 2u);
    plen = pack_plan(plan, sizeof(plan), &bad_ep2, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* In-place kernel with epilogue==0 on donated output isolates the epilogue-zero guard */
    DfmM4Cmd bad_ip_ep0 = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_BF16_INPLACE, 0xFFFFu, 1u, 64u, 128u, 64u, 1u, 0u);
    plen = pack_plan(plan, sizeof(plan), &bad_ip_ep0, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    DfmM4Cmd bad_ep0_partner = make_qmm_cmd(DFM_M4_K_QMM_W4_GEMV_BF16, DFM_M4_K_QMM_W4_GEMV_BF16_INPLACE, 1u, 64u, 128u, 64u, 1u, 0u);
    plen = pack_plan(plan, sizeof(plan), &bad_ep0_partner, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 5u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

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
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 2) Valid 3-command adjacent scratch write + merge round trip ([0,64) + [64,128) -> [0,128)) */
    DfmM4Cmd cmds[3];
    cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 0u, 64u, 0);
    cmds[1] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 64u, DFM_M4_SPACE_SCRATCH, 0u, 64u, 64u, 0);
    cmds[2] = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, 128u, 0);
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 128u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, &scr, NULL, NULL) == DFM_M4_OK);

    /* 3) Missing or undersized scratch binding on an otherwise valid plan -> BOUNDS.
     * Use commands touching only [0, 64) with hdr.scratch_bytes = 128 so small_scr (64 B)
     * satisfies every per-arg offset check and isolates the header scratch-size guard. */
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    DfmM4BufBinding out64[1] = { make_binding(1u, 0u, 64u, 4096u) };
    DfmM4Cmd scr64_cmds[2];
    scr64_cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 0u, 64u, 0);
    scr64_cmds[1] = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 0u, DFM_M4_SPACE_OUT, 0u, 0u, 64u, 0);
    size_t scr64_len = pack_plan(plan, sizeof(plan), scr64_cmds, 2u, 128u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, scr64_len, ins, 1u, out64, 1u, &scr, NULL, NULL) == DFM_M4_OK);
    DfmM4BufBinding small_scr = make_binding(2u, 0u, 64u, 64u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, scr64_len, ins, 1u, out64, 1u, &small_scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Restore 3-command plan for overlap checks */
    plen = pack_plan(plan, sizeof(plan), cmds, 3u, 128u, 0u);

    /* 4) Scratch overlapping input or output -> UNSUPPORTED */
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, &ins[0], NULL, NULL) == DFM_M4_E_UNSUPPORTED);
    DfmM4BufBinding ov_out = make_binding(1u, 0u, 512u, 4096u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, outs, 1u, &ov_out, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 5) Writing and reading initialized [128, 192) beyond hdr.scratch_bytes (128) even when
     * scr.logical_len (8192) is larger -> BOUNDS; passes with hdr.scratch_bytes = 192 to isolate clamp. */
    DfmM4Cmd clamp_cmds[2];
    clamp_cmds[0] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, 128u, 64u, 0);
    clamp_cmds[1] = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 128u, DFM_M4_SPACE_OUT, 0u, 0u, 64u, 0);
    size_t clamp_ok_len = pack_plan(plan, sizeof(plan), clamp_cmds, 2u, 192u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, clamp_ok_len, ins, 1u, out64, 1u, &scr, NULL, NULL) == DFM_M4_OK);
    size_t clamp_bad_len = pack_plan(plan, sizeof(plan), clamp_cmds, 2u, 128u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, clamp_bad_len, ins, 1u, out64, 1u, &scr, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* 6) Force M4RangeSet heap expansion (> 64 disjoint ranges) + clean free */
    DfmM4Cmd many[72];
    for (uint32_t i = 0; i < 70u; i++) {
        /* Disjoint 16B slices at offset i*32 -> 70 distinct ranges in M4RangeSet */
        many[i] = make_copy_cmd(DFM_M4_SPACE_IN, 0u, 0u, DFM_M4_SPACE_SCRATCH, 0u, (uint64_t)i * 32u, 16u, 0);
    }
    many[70] = make_copy_cmd(DFM_M4_SPACE_SCRATCH, 0u, 69u * 32u, DFM_M4_SPACE_OUT, 0u, 0u, 16u, 0);
    DfmM4BufBinding out16[1] = { make_binding(1u, 0u, 16u, 4096u) };
    plen = pack_plan(plan, sizeof(plan), many, 71u, 4096u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 1u, out16, 1u, &scr, NULL, NULL) == DFM_M4_OK);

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
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan3, plen, ins_full, 8u, outs, 3u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Short k_cache arg length on QKV_POST only (COPY_BYTES passes cleanly) -> BOUNDS */
    cmds[2].args[6].length = outs[1].logical_len - 2u;
    plen = pack_plan(plan3, sizeof(plan3), cmds, 3u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan3, plen, ins_full, 8u, outs, 3u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    cmds[2].args[6].length = outs[1].logical_len;

    /* Invalid slice stride < slice_heads * dim -> BOUNDS */
    p.q_slice_stride = 32u;
    p.q_slice_heads = 2u;
    memcpy(cmds[2].params, &p, sizeof(p));
    plen = pack_plan(plan3, sizeof(plan3), cmds, 3u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan3, plen, ins_full, 8u, outs, 3u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Without preceding copy on outputs 1&2 -> out_defined[1]==0 -> BOUNDS */
    p.q_slice_stride = 0u; p.q_slice_heads = 0u;
    memcpy(qkv.params, &p, sizeof(p));
    plen = pack_plan(plan, sizeof(plan), &qkv, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ins, 6u, outs, 3u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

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
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, NULL, 0u, out_nonempty, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, NULL, 0u, out_empty, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* 2) Valid donated in-place RMSNorm */
    DfmM4BufBinding don_in[1] = { make_binding(0u, 0u, 512u, 4096u) };
    DfmM4BufBinding don_out[1] = { don_in[0] };
    DfmM4Cmd c_rms = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, DFM_M4_K_RMS_NORM_BF16_INPLACE);
    plen = pack_plan(plan, sizeof(plan), &c_rms, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, don_in, 1u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* 3) Donation liveness violation: cmd 0 overwrites donated in[0] via out[0], cmd 1 reads in[0] */
    DfmM4BufBinding two_outs[2] = { don_in[0], make_binding(2u, 0u, 512u, 4096u) };
    DfmM4Cmd cmds[2];
    cmds[0] = c_rms;
    cmds[1] = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, 0xFFFFu);
    cmds[1].args[2].slot = 1u; /* writes out[1], reads overwritten in[0] */
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, don_in, 1u, two_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 4) Donation liveness via inpl_src_arg: cmd 0 overwrites in[0], cmd 1 aliases in[0] -> out[0] again */
    cmds[1] = c_rms;
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, don_in, 1u, don_out, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 5) Commutative ELEM_BINARY donated-b swap (add ok, sub rejected) */
    DfmM4BufBinding bin_ins[2] = {
        make_binding(0u, 0u, 256u, 4096u),
        make_binding(1u, 0u, 256u, 4096u)
    };
    DfmM4BufBinding bin_out_b[1] = { bin_ins[1] }; /* out == b, a != out */
    DfmM4Cmd add_cmd = make_elem_binary_cmd(128u, 0u, DFM_M4_K_ELEM_BINARY_BF16, DFM_M4_K_ELEM_BINARY_BF16_INPLACE);
    plen = pack_plan(plan, sizeof(plan), &add_cmd, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, bin_ins, 2u, bin_out_b, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    DfmM4Cmd sub_cmd = make_elem_binary_cmd(128u, 1u, DFM_M4_K_ELEM_BINARY_BF16, DFM_M4_K_ELEM_BINARY_BF16_INPLACE);
    plen = pack_plan(plan, sizeof(plan), &sub_cmd, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, bin_ins, 2u, bin_out_b, 1u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 6) Overlapping distinct output buffers -> UNSUPPORTED */
    DfmM4BufBinding ov_outs[2] = {
        make_binding(3u, 0u, 256u, 4096u),
        make_binding(3u, 128u, 256u, 4096u)
    };
    plen = pack_plan(plan, sizeof(plan), &add_cmd, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, bin_ins, 2u, ov_outs, 2u, NULL, NULL, NULL) == DFM_M4_E_UNSUPPORTED);

    /* 7) Writing to SPACE_IN or missing ARG_WRITE flag (512B baseline passes first) -> BOUNDS */
    DfmM4BufBinding out_512[1] = { make_binding(4u, 0u, 512u, 4096u) };
    DfmM4Cmd bad_wr = make_rms_norm_cmd(4u, 64u, DFM_M4_K_RMS_NORM_BF16, 0xFFFFu);
    plen = pack_plan(plan, sizeof(plan), &bad_wr, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, don_in, 1u, out_512, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    bad_wr.args[2].flags = DFM_M4_ARG_READ;
    plen = pack_plan(plan, sizeof(plan), &bad_wr, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, don_in, 1u, out_512, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    bad_wr.args[2].flags = DFM_M4_ARG_WRITE;
    bad_wr.args[2].space = DFM_M4_SPACE_IN;
    plen = pack_plan(plan, sizeof(plan), &bad_wr, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, don_in, 1u, out_512, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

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
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, g_ins, 2u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    gp.out_batch_stride = 128u; /* < M*N = 256 -> race! */
    memcpy(g_cmds[1].params, &gp, sizeof(gp));
    plen = pack_plan(plan, sizeof(plan), g_cmds, 2u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, g_ins, 2u, g_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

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
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ps_ins, 2u, ps_outs, 1u, NULL, NULL, NULL) == DFM_M4_OK);

    /* Without preceding COPY_BYTES, PUT_SLICE_ND alone does not define output -> BOUNDS */
    plen = pack_plan(plan, sizeof(plan), &ps, 1u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ps_ins, 2u, ps_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Overlapping strides {2, 1} on {4, 4} -> intra-arg write race -> BOUNDS */
    psp.dst_strides[0] = 2u;
    memcpy(cmds[1].params, &psp, sizeof(psp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ps_ins, 2u, ps_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    /* Zero stride on active axis -> BOUNDS */
    psp.dst_strides[0] = 0u;
    memcpy(cmds[1].params, &psp, sizeof(psp));
    plen = pack_plan(plan, sizeof(plan), cmds, 2u, 0u, 0u);
    CHECK(dfm_m4_validate_plan_internal(&ctx, plan, plen, ps_ins, 2u, ps_outs, 1u, NULL, NULL, NULL) == DFM_M4_E_BOUNDS);

    printf("PASS: test_intra_arg_write_races\n");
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
    uint32_t active,
    const DfmM4PlanHdr *hdr
) {
    CHECK(hdr->magic == DFM_M4_PLAN_MAGIC);
    CHECK(hdr->plan_abi == DFM_M4_PLAN_ABI);
    CHECK(hdr->ncmd <= DFM_M4_MAX_CMDS);
    CHECK(plen == sizeof(DfmM4PlanHdr) + (size_t)hdr->ncmd * sizeof(DfmM4Cmd));
    CHECK(active <= hdr->ncmd);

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
        CHECK(cmd.kernel_id < DFM_M4_KERNEL_COUNT);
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
        oracle_active++;
    }

    CHECK(oracle_active == active);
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
                m->family == M4_FAM_ARG_REDUCE || m->family == M4_FAM_ARG_REDUCE_PART) ? 256u : 128u;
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
        m->family == M4_FAM_QMM_W4_NAX || m->family == M4_FAM_QMM_W8_NAX ||
        m->family == M4_FAM_QMM_W4_STAGED64 || m->family == M4_FAM_QMM_W4_GEMV_G64) {
        M4QmmParams p;
        memset(&p, 0, sizeof(p));
        uint32_t gs_opts[3] = { 32u, 64u, 128u };
        p.M = (m->family == M4_FAM_QMM_W4_GEMV_G64) ? 1u : (1u + rng_u32(16u));
        p.N = (1u + rng_u32(4u)) * 64u;
        p.K = (1u + rng_u32(4u)) * 64u;
        p.group_size = (m->family == M4_FAM_QMM_W4_STAGED64 || m->family == M4_FAM_QMM_W4_GEMV_G64)
            ? 64u : gs_opts[rng_u32(3u)];
        p.has_bias = rng_u32(2u);
        p.epilogue = rng_u32(3u);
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
    }
}

static void test_fuzz_malformed_pod_20000(void) {
    enum { FUZZ_ITERS = 20000 };
    uint8_t plan_buf[sizeof(DfmM4PlanHdr) + 8u * sizeof(DfmM4Cmd)];
    DfmM4BufBinding ins[8];
    DfmM4BufBinding outs[8];
    DfmM4BufBinding scr;
    DfmM4Ctx ctx;
    uint32_t ok_cnt = 0u, bounds_cnt = 0u, unsup_cnt = 0u, enc_cnt = 0u;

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

        uint32_t mode = it % 4u;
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
            /* Family-structured commands spanning all 101 opcodes + random mutations */
            uint32_t ncmd = 1u + rng_u32(5u);
            DfmM4Cmd cmds[5];
            memset(cmds, 0, sizeof(cmds));
            for (uint32_t c = 0; c < ncmd; c++) {
                uint16_t kid = (uint16_t)rng_u32(DFM_M4_KERNEL_COUNT);
                M4KernelMeta m = dfm_m4_kernel_meta(kid);
                cmds[c].kernel_id = kid;
                populate_family_params(&cmds[c], &m);
            }
            uint64_t sb = (rng_u32(2u) == 0u) ? 0u : (uint64_t)rng_u32(32768u);
            plen = pack_plan(plan_buf, sizeof(plan_buf), cmds, ncmd, sb, rng_u32(2u));
            /* Apply 0..3 random byte flips inside command payloads */
            uint32_t flips = rng_u32(4u);
            for (uint32_t f = 0; f < flips && plen > sizeof(DfmM4PlanHdr); f++) {
                size_t pos = sizeof(DfmM4PlanHdr) + (size_t)rng_u32((uint32_t)(plen - sizeof(DfmM4PlanHdr)));
                plan_buf[pos] ^= (uint8_t)(1u << rng_u32(8u));
            }
        } else {
            /* Mutated valid 1-2 command plans (high acceptance + deep boundary mutations) */
            uint32_t pick = rng_u32(4u);
            DfmM4Cmd cmds[2];
            uint32_t ncmd = 1u;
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
            plen = pack_plan(plan_buf, sizeof(plan_buf), cmds, ncmd, (ncmd == 2u) ? 512u : 0u, 0u);
            if (rng_u32(2u) == 0u) {
                /* Mutate 1-2 random bytes in the otherwise valid plan */
                uint32_t flips = 1u + rng_u32(2u);
                for (uint32_t f = 0; f < flips; f++) {
                    size_t pos = (size_t)rng_u32((uint32_t)plen);
                    plan_buf[pos] ^= (uint8_t)(1u << rng_u32(8u));
                }
            }
        }

        const DfmM4BufBinding *in_ptr = (num_in == 0u && rng_u32(2u) == 0u) ? NULL : ins;
        const DfmM4BufBinding *out_ptr = (num_out == 0u && rng_u32(2u) == 0u) ? NULL : outs;
        uint32_t active = 0u;
        DfmM4PlanHdr out_hdr;
        int32_t rc = dfm_m4_validate_plan_internal(
            &ctx, plan_buf, plen, in_ptr, num_in, out_ptr, num_out, scr_ptr, &active, &out_hdr
        );
        assert_valid_rc(rc);
        if (rc == DFM_M4_OK) {
            verify_accepted_plan_oracle(
                &ctx, plan_buf, plen, in_ptr, num_in, out_ptr, num_out, scr_ptr, active, &out_hdr
            );
            ok_cnt++;
        } else if (rc == DFM_M4_E_BOUNDS) {
            bounds_cnt++;
        } else if (rc == DFM_M4_E_UNSUPPORTED) {
            unsup_cnt++;
        } else {
            enc_cnt++;
        }
    }

    CHECK(ok_cnt > 500u);
    CHECK(bounds_cnt > 5000u);
    CHECK(unsup_cnt > 100u);
    printf("PASS: test_fuzz_malformed_pod_20000 (ok=%u bounds=%u unsupported=%u encode=%u)\n",
           ok_cnt, bounds_cnt, unsup_cnt, enc_cnt);
}

int main(void) {
    test_kernel_metadata_table();
    test_null_and_header_guards();
    test_grid_alignment_and_bounds();
    test_scratch_and_range_set_growth();
    test_qkv_post_validation();
    test_out_defined_donation_liveness_and_aliasing();
    test_intra_arg_write_races();
    test_fuzz_malformed_pod_20000();
    printf("ALL METAL 4 PURE-C VALIDATOR & 20K FUZZ TESTS PASSED\n");
    return 0;
}
