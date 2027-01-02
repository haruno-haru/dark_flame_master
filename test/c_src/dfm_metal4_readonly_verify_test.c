/*
 * Standalone pure-C11 GPU-free sanitizer unit test for the Metal 4 read-only
 * GPU input span verifier (c_src/metal4_bridge/readonly_verify.inc).
 *
 * Compiles with strict -std=c11 -Wall -Wextra -Werror on macOS and Linux
 * without Objective-C or Metal.framework dependencies.
 *
 * Run via: make test-c-validate
 */
#ifdef NDEBUG
#error "dfm_metal4_readonly_verify_test.c must be compiled without NDEBUG"
#endif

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

#define DFM_M4_READONLY_VERIFY_INCLUDED 1
#include "c_src/metal4_bridge/readonly_verify.inc"
#undef DFM_M4_READONLY_VERIFY_INCLUDED

typedef struct {
    uint8_t *data;
    uint64_t len;
    int is_private;
} FakeBuf;

static uint8_t g_fake_null_buf_obj;
static uint8_t g_fake_pso_objs[DFM_M4_KERNEL_COUNT];
static uint8_t g_fake_jit_pso_obj;

static void init_fake_ctx(DfmM4Ctx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->null_buf = &g_fake_null_buf_obj;
    for (uint32_t i = 0u; i < DFM_M4_KERNEL_COUNT; i++) {
        ctx->psos[i] = &g_fake_pso_objs[i];
        ctx->max_tg_threads[i] = 1024u;
    }
}

static const uint8_t *fake_resolve_contents(
    const void *mtl_buf,
    uint64_t *out_buf_len,
    void *user_ctx
) {
    (void)user_ctx;
    if (out_buf_len) *out_buf_len = 0u;
    if (mtl_buf == NULL || mtl_buf == &g_fake_null_buf_obj) return NULL;
    const FakeBuf *fb = (const FakeBuf *)mtl_buf;
    if (fb->is_private || fb->data == NULL) return NULL;
    if (out_buf_len) *out_buf_len = fb->len;
    return fb->data;
}

static void fill_pattern(uint8_t *buf, size_t len, uint32_t seed) {
    uint32_t x = seed ? seed : 0x12345678u;
    for (size_t i = 0u; i < len; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        buf[i] = (uint8_t)(x & 0xFFu);
    }
}

static DfmM4BufBinding bind_fake(FakeBuf *fb, uint64_t off, uint64_t len) {
    DfmM4BufBinding b;
    memset(&b, 0, sizeof(b));
    b.mtl_buf = fb;
    b.base_offset = off;
    b.logical_len = len;
    b.mtl_cap = fb ? fb->len : 0u;
    b.supported = 1u;
    return b;
}

static void test_hash_determinism_and_bit_sensitivity(void) {
    static const size_t lengths[] = {
        0u, 1u, 2u, 3u, 4u, 7u, 8u, 15u, 16u, 17u, 31u, 32u, 47u, 48u, 49u, 64u, 127u, 128u, 1025u
    };
    uint8_t buf[1025];
    fill_pattern(buf, sizeof(buf), 0xA5A55A5Au);

    /* Empty slice hash is deterministic and does not dereference pointer. */
    uint64_t h0_a = dfm_m4_ro_hash_bytes(NULL, 0u);
    uint64_t h0_b = dfm_m4_ro_hash_bytes(buf, 0u);
    CHECK(h0_a == h0_b);

    for (size_t li = 0u; li < sizeof(lengths) / sizeof(lengths[0]); li++) {
        size_t len = lengths[li];
        if (len == 0u) continue;
        uint64_t base = dfm_m4_ro_hash_bytes(buf, len);
        CHECK(base == dfm_m4_ro_hash_bytes(buf, len));

        /* Flip single bit at start, middle, and end. */
        size_t probes[3] = { 0u, len / 2u, len - 1u };
        for (int p = 0; p < 3; p++) {
            size_t idx = probes[p];
            buf[idx] ^= 0x01u;
            uint64_t mut = dfm_m4_ro_hash_bytes(buf, len);
            CHECK(mut != base);
            buf[idx] ^= 0x01u;
        }
    }
}

static void test_disjoint_buffers_and_mutation_catch(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);

    uint8_t in_mem[256], out_mem[256];
    fill_pattern(in_mem, sizeof(in_mem), 11u);
    fill_pattern(out_mem, sizeof(out_mem), 22u);
    FakeBuf fb_in = { in_mem, sizeof(in_mem), 0 };
    FakeBuf fb_out = { out_mem, sizeof(out_mem), 0 };

    DfmM4BufBinding inputs[1] = { bind_fake(&fb_in, 0u, 256u) };
    DfmM4BufBinding outputs[1] = { bind_fake(&fb_out, 0u, 256u) };
    DfmM4PlanHdr hdr = { DFM_M4_PLAN_MAGIC, DFM_M4_PLAN_ABI, 0u, 0u, 0u };

    DfmM4RoSnapshot snap;
    dfm_m4_ro_snapshot_init(&snap);
    CHECK(dfm_m4_ro_snapshot_plan(
              &snap, &ctx, &hdr, NULL,
              inputs, 1u, outputs, 1u, NULL,
              NULL, 0u, fake_resolve_contents, NULL) == DFM_M4_OK);
    CHECK(snap.count == 1u);
    CHECK(snap.spans[0].input_slot == 0u);
    CHECK(snap.spans[0].abs_offset == 0u);
    CHECK(snap.spans[0].length == 256u);

    /* Mutating output buffer must pass cleanly. */
    out_mem[0] ^= 0xFFu;
    out_mem[255] ^= 0xAAu;
    DfmM4RoMismatch mm;
    CHECK(dfm_m4_ro_verify_after(&snap, &mm) == DFM_M4_OK);

    /* Flipping a single byte in read-only input must be detected. */
    in_mem[137] ^= 0x04u;
    memset(&mm, 0, sizeof(mm));
    CHECK(dfm_m4_ro_verify_after(&snap, &mm) == DFM_M4_E_READONLY_MUTATED);
    CHECK(mm.input_slot == 0u);
    CHECK(mm.abs_offset == 0u);
    CHECK(mm.length == 256u);
    CHECK(mm.hash_before != mm.hash_after);

    /* Restoring byte returns DFM_M4_OK. */
    in_mem[137] ^= 0x04u;
    CHECK(dfm_m4_ro_verify_after(&snap, &mm) == DFM_M4_OK);

    dfm_m4_ro_snapshot_destroy(&snap);
}

static void test_slab_suballocation_and_multi_hole_subtraction(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);

    uint8_t slab_mem[4096];
    fill_pattern(slab_mem, sizeof(slab_mem), 33u);
    FakeBuf fb_slab = { slab_mem, sizeof(slab_mem), 0 };

    /*
     * Single input covering [0, 4096) on fb_slab, overlapped by unsorted,
     * overlapping, and adjacent writable output slices:
     *   [2560, 3072), [800, 1280), [512, 1024), [1280, 1536)
     * Coalesced writes: [512, 1536) and [2560, 3072)
     * Surviving read-only spans: [0, 512), [1536, 2560), [3072, 4096).
     */
    DfmM4BufBinding inputs[2] = {
        bind_fake(&fb_slab, 0u, 4096u),
        /* Donated input completely covered by coalesced write [512, 1536). */
        bind_fake(&fb_slab, 600u, 400u)
    };
    DfmM4BufBinding outputs[4] = {
        bind_fake(&fb_slab, 2560u, 512u),
        bind_fake(&fb_slab, 800u, 480u),
        bind_fake(&fb_slab, 512u, 512u),
        bind_fake(&fb_slab, 1280u, 256u)
    };
    DfmM4PlanHdr hdr = { DFM_M4_PLAN_MAGIC, DFM_M4_PLAN_ABI, 0u, 0u, 0u };

    DfmM4RoSnapshot snap;
    dfm_m4_ro_snapshot_init(&snap);
    CHECK(dfm_m4_ro_snapshot_plan(
              &snap, &ctx, &hdr, NULL,
              inputs, 2u, outputs, 4u, NULL,
              NULL, 0u, fake_resolve_contents, NULL) == DFM_M4_OK);

    CHECK(snap.count == 3u);
    CHECK(snap.spans[0].abs_offset == 0u && snap.spans[0].length == 512u);
    CHECK(snap.spans[1].abs_offset == 1536u && snap.spans[1].length == 1024u);
    CHECK(snap.spans[2].abs_offset == 3072u && snap.spans[2].length == 1024u);

    /* Writing anywhere inside the two writable holes must NOT trigger false positives. */
    memset(slab_mem + 512u, 0xEE, 1024u);
    memset(slab_mem + 2560u, 0xDD, 512u);
    CHECK(dfm_m4_ro_verify_after(&snap, NULL) == DFM_M4_OK);

    /* Mutating 1 byte in each surviving span must be caught with exact span coordinates. */
    const uint64_t mut_offsets[3] = { 511u, 1536u, 4095u };
    const uint64_t exp_off[3] = { 0u, 1536u, 3072u };
    const uint64_t exp_len[3] = { 512u, 1024u, 1024u };
    for (int i = 0; i < 3; i++) {
        slab_mem[mut_offsets[i]] ^= 0x80u;
        DfmM4RoMismatch mm;
        memset(&mm, 0, sizeof(mm));
        CHECK(dfm_m4_ro_verify_after(&snap, &mm) == DFM_M4_E_READONLY_MUTATED);
        CHECK(mm.input_slot == 0u);
        CHECK(mm.abs_offset == exp_off[i]);
        CHECK(mm.length == exp_len[i]);
        slab_mem[mut_offsets[i]] ^= 0x80u;
        CHECK(dfm_m4_ro_verify_after(&snap, NULL) == DFM_M4_OK);
    }

    dfm_m4_ro_snapshot_destroy(&snap);
}

static void test_edge_subtraction_private_and_empty_buffers(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);

    uint8_t left_mem[512], right_mem[512], priv_mem[512];
    fill_pattern(left_mem, sizeof(left_mem), 44u);
    fill_pattern(right_mem, sizeof(right_mem), 55u);
    fill_pattern(priv_mem, sizeof(priv_mem), 66u);
    FakeBuf fb_left = { left_mem, sizeof(left_mem), 0 };
    FakeBuf fb_right = { right_mem, sizeof(right_mem), 0 };
    FakeBuf fb_priv = { priv_mem, sizeof(priv_mem), 1 }; /* private -> contents NULL */

    DfmM4BufBinding inputs[5];
    memset(inputs, 0, sizeof(inputs));
    inputs[0] = bind_fake(&fb_left, 128u, 256u);  /* [128, 384), left edge [0, 200) written -> [200, 384) */
    inputs[1] = bind_fake(&fb_right, 128u, 256u); /* [128, 384), right edge [300, 512) written -> [128, 300) */
    inputs[2] = bind_fake(&fb_priv, 0u, 512u);    /* private -> skipped */
    inputs[3].supported = 1u;                     /* zero-byte empty input -> skipped */
    inputs[4] = bind_fake(&fb_left, 128u, 256u);  /* exact duplicate of slot 0 -> deduplicated */

    DfmM4BufBinding outputs[2] = {
        bind_fake(&fb_left, 0u, 200u),
        bind_fake(&fb_right, 300u, 212u)
    };
    DfmM4PlanHdr hdr = { DFM_M4_PLAN_MAGIC, DFM_M4_PLAN_ABI, 0u, 0u, 0u };

    DfmM4RoSnapshot snap;
    dfm_m4_ro_snapshot_init(&snap);
    CHECK(dfm_m4_ro_snapshot_plan(
              &snap, &ctx, &hdr, NULL,
              inputs, 5u, outputs, 2u, NULL,
              NULL, 0u, fake_resolve_contents, NULL) == DFM_M4_OK);

    CHECK(snap.count == 2u);
    CHECK(snap.spans[0].input_slot == 0u && snap.spans[0].abs_offset == 200u && snap.spans[0].length == 184u);
    CHECK(snap.spans[1].input_slot == 1u && snap.spans[1].abs_offset == 128u && snap.spans[1].length == 172u);

    /* Mutating private buffer and written edges passes cleanly. */
    memset(priv_mem, 0xCC, sizeof(priv_mem));
    memset(left_mem, 0x11, 200u);
    memset(right_mem + 300u, 0x22, 212u);
    CHECK(dfm_m4_ro_verify_after(&snap, NULL) == DFM_M4_OK);

    /* Mutating surviving right-edge input triggers mismatch on slot 1. */
    right_mem[299] ^= 0x01u;
    DfmM4RoMismatch mm;
    CHECK(dfm_m4_ro_verify_after(&snap, &mm) == DFM_M4_E_READONLY_MUTATED);
    CHECK(mm.input_slot == 1u);
    CHECK(mm.abs_offset == 128u);
    CHECK(mm.length == 172u);

    dfm_m4_ro_snapshot_destroy(&snap);
}

static void test_command_write_mask_and_jit_extraction(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);

    uint8_t shared_mem[1024], ro_mem[256];
    fill_pattern(shared_mem, sizeof(shared_mem), 77u);
    fill_pattern(ro_mem, sizeof(ro_mem), 88u);
    FakeBuf fb_shared = { shared_mem, sizeof(shared_mem), 0 };
    FakeBuf fb_ro = { ro_mem, sizeof(ro_mem), 0 };

    /*
     * Built-in command (PUT_SLICE_ND writes arg 0) + JIT command (writes arg 1)
     * writing sub-slices of fb_shared via command write masks even when outputs[]
     * is empty, verifying command-level write tracking.
     */
    DfmM4BufBinding inputs[2] = {
        bind_fake(&fb_shared, 0u, 1024u),
        bind_fake(&fb_ro, 0u, 256u)
    };
    DfmM4BufBinding scratch = bind_fake(&fb_shared, 256u, 128u);

    DfmM4JitKernelDesc jdesc;
    memset(&jdesc, 0, sizeof(jdesc));
    jdesc.desc_abi = DFM_M4_JIT_DESC_ABI;
    jdesc.nargs = 2u;
    jdesc.params_len = 4u;
    jdesc.alias_a = 0xFFu;
    jdesc.alias_b = 0xFFu;
    jdesc.read_mask = 1u;
    jdesc.write_mask = 2u;
    jdesc.full_write_mask = 2u;
    jdesc.tg_multiple = 32u;
    jdesc.tg_max = 256u;
    jdesc.key_tag = 0xCAFEBABEu;
    DfmM4JitView jview = { &jdesc, &g_fake_jit_pso_obj, NULL, 256u, 0u };

    DfmM4Cmd cmds[2];
    memset(cmds, 0, sizeof(cmds));

    /* Cmd 0: PUT_SLICE_ND writing [512, 640) via scratch/in arg 0 */
    cmds[0].kernel_id = DFM_M4_K_PUT_SLICE_ND;
    cmds[0].kernel_inplace = 0xFFFFu;
    cmds[0].nargs = 3u;
    cmds[0].alias_a = 0xFFu;
    cmds[0].alias_b = 0xFFu;
    cmds[0].args[0].space = DFM_M4_SPACE_IN;
    cmds[0].args[0].flags = DFM_M4_ARG_READ | DFM_M4_ARG_WRITE;
    cmds[0].args[0].slot = 0u;
    cmds[0].args[0].offset = 512u;
    cmds[0].args[0].length = 128u;
    cmds[0].args[1].space = DFM_M4_SPACE_IN;
    cmds[0].args[1].flags = DFM_M4_ARG_READ;
    cmds[0].args[1].slot = 1u;
    cmds[0].args[1].offset = 0u;
    cmds[0].args[1].length = 128u;
    cmds[0].args[2].space = DFM_M4_SPACE_NULL;

    /* Cmd 1: JIT kernel writing [768, 896) via arg 1 */
    cmds[1].kernel_id = DFM_M4_JIT_BASE;
    cmds[1].kernel_inplace = 0xFFFFu;
    cmds[1].nargs = 2u;
    cmds[1].params_len = 4u;
    cmds[1].alias_a = 0xFFu;
    cmds[1].alias_b = 0xFFu;
    cmds[1].reserved = jdesc.key_tag;
    cmds[1].args[0].space = DFM_M4_SPACE_IN;
    cmds[1].args[0].flags = DFM_M4_ARG_READ;
    cmds[1].args[0].slot = 1u;
    cmds[1].args[0].offset = 0u;
    cmds[1].args[0].length = 128u;
    cmds[1].args[1].space = DFM_M4_SPACE_IN;
    cmds[1].args[1].flags = DFM_M4_ARG_WRITE;
    cmds[1].args[1].slot = 0u;
    cmds[1].args[1].offset = 768u;
    cmds[1].args[1].length = 128u;

    DfmM4PlanHdr hdr = { DFM_M4_PLAN_MAGIC, DFM_M4_PLAN_ABI, 2u, 0u, 128u };
    DfmM4RoSnapshot snap;
    dfm_m4_ro_snapshot_init(&snap);
    CHECK(dfm_m4_ro_snapshot_plan(
              &snap, &ctx, &hdr, (const uint8_t *)cmds,
              inputs, 2u, NULL, 0u, &scratch,
              &jview, 1u, fake_resolve_contents, NULL) == DFM_M4_OK);

    /*
     * fb_shared writable holes: [256, 384) (scratch), [512, 640) (PUT_SLICE_ND), [768, 896) (JIT).
     * Surviving spans on fb_shared: [0, 256), [384, 512), [640, 768), [896, 1024), plus fb_ro [0, 256).
     */
    CHECK(snap.count == 5u);
    CHECK(snap.spans[0].abs_offset == 0u && snap.spans[0].length == 256u);
    CHECK(snap.spans[1].abs_offset == 384u && snap.spans[1].length == 128u);
    CHECK(snap.spans[2].abs_offset == 640u && snap.spans[2].length == 128u);
    CHECK(snap.spans[3].abs_offset == 896u && snap.spans[3].length == 128u);
    CHECK(snap.spans[4].input_slot == 1u && snap.spans[4].abs_offset == 0u && snap.spans[4].length == 256u);

    memset(shared_mem + 256u, 0x33, 128u);
    memset(shared_mem + 512u, 0x44, 128u);
    memset(shared_mem + 768u, 0x55, 128u);
    CHECK(dfm_m4_ro_verify_after(&snap, NULL) == DFM_M4_OK);

    ro_mem[42] ^= 0x02u;
    DfmM4RoMismatch mm;
    CHECK(dfm_m4_ro_verify_after(&snap, &mm) == DFM_M4_E_READONLY_MUTATED);
    CHECK(mm.input_slot == 1u);

    dfm_m4_ro_snapshot_destroy(&snap);
}

static void test_heap_growth_beyond_stack_limits(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);

    /* 200 alternating read-only / writable 16-byte slices -> forces heap growth of both vecs. */
    const uint32_t n_pairs = 200u;
    const size_t total_bytes = (size_t)n_pairs * 32u;
    uint8_t *big_mem = (uint8_t *)malloc(total_bytes);
    CHECK(big_mem != NULL);
    fill_pattern(big_mem, total_bytes, 99u);
    FakeBuf fb_big = { big_mem, total_bytes, 0 };

    DfmM4BufBinding input = bind_fake(&fb_big, 0u, total_bytes);
    DfmM4BufBinding *outputs = (DfmM4BufBinding *)calloc(n_pairs, sizeof(DfmM4BufBinding));
    CHECK(outputs != NULL);
    for (uint32_t i = 0u; i < n_pairs; i++) {
        /* Insert in reverse order to exercise qsort + dynamic growth. */
        uint32_t rev = n_pairs - 1u - i;
        outputs[i] = bind_fake(&fb_big, (uint64_t)rev * 32u + 16u, 16u);
    }

    DfmM4PlanHdr hdr = { DFM_M4_PLAN_MAGIC, DFM_M4_PLAN_ABI, 0u, 0u, 0u };
    DfmM4RoSnapshot snap;
    dfm_m4_ro_snapshot_init(&snap);
    CHECK(dfm_m4_ro_snapshot_plan(
              &snap, &ctx, &hdr, NULL,
              &input, 1u, outputs, n_pairs, NULL,
              NULL, 0u, fake_resolve_contents, NULL) == DFM_M4_OK);

    CHECK(snap.count == n_pairs);
    CHECK(snap.spans != snap.stack_spans);

    /* Mutate all 200 writable odd 16-byte slots: must pass. */
    for (uint32_t i = 0u; i < n_pairs; i++) {
        memset(big_mem + (size_t)i * 32u + 16u, 0xAB, 16u);
    }
    CHECK(dfm_m4_ro_verify_after(&snap, NULL) == DFM_M4_OK);

    /* Mutate 1 byte in the last surviving read-only even slot: must fail. */
    uint64_t last_even_off = (uint64_t)(n_pairs - 1u) * 32u;
    big_mem[last_even_off + 7u] ^= 0x10u;
    DfmM4RoMismatch mm;
    CHECK(dfm_m4_ro_verify_after(&snap, &mm) == DFM_M4_E_READONLY_MUTATED);
    CHECK(mm.input_slot == 0u);
    CHECK(mm.abs_offset == last_even_off);
    CHECK(mm.length == 16u);

    dfm_m4_ro_snapshot_destroy(&snap);
    free(outputs);
    free(big_mem);
}

static void test_validated_plan_integration(void) {
    DfmM4Ctx ctx;
    init_fake_ctx(&ctx);

    uint8_t in_mem[256], out_mem[256];
    fill_pattern(in_mem, sizeof(in_mem), 101u);
    fill_pattern(out_mem, sizeof(out_mem), 202u);
    FakeBuf fb_in = { in_mem, sizeof(in_mem), 0 };
    FakeBuf fb_out = { out_mem, sizeof(out_mem), 0 };

    DfmM4BufBinding inputs[1] = { bind_fake(&fb_in, 0u, 256u) };
    DfmM4BufBinding outputs[1] = { bind_fake(&fb_out, 0u, 256u) };

    DfmM4Cmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.kernel_id = DFM_M4_K_COPY_BYTES;
    cmd.kernel_inplace = 0xFFFFu;
    cmd.nargs = 2u;
    cmd.params_len = sizeof(M4CopyBytesParams);
    cmd.alias_a = 0u;
    cmd.alias_b = 1u;
    cmd.cmd_flags = DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF;
    cmd.grid[0] = 1u; cmd.grid[1] = 1u; cmd.grid[2] = 1u;
    cmd.tg[0] = 64u; cmd.tg[1] = 1u; cmd.tg[2] = 1u;
    cmd.args[0].space = DFM_M4_SPACE_IN;
    cmd.args[0].flags = DFM_M4_ARG_READ;
    cmd.args[0].slot = 0u;
    cmd.args[0].offset = 0u;
    cmd.args[0].length = 256u;
    cmd.args[1].space = DFM_M4_SPACE_OUT;
    cmd.args[1].flags = DFM_M4_ARG_WRITE;
    cmd.args[1].slot = 0u;
    cmd.args[1].offset = 0u;
    cmd.args[1].length = 256u;
    M4CopyBytesParams cp = { 256u };
    memcpy(cmd.params, &cp, sizeof(cp));

    uint8_t plan_buf[sizeof(DfmM4PlanHdr) + sizeof(DfmM4Cmd)];
    DfmM4PlanHdr hdr = { DFM_M4_PLAN_MAGIC, DFM_M4_PLAN_ABI, 1u, 0u, 0u };
    memcpy(plan_buf, &hdr, sizeof(hdr));
    memcpy(plan_buf + sizeof(hdr), &cmd, sizeof(cmd));

    uint32_t active_cmds = 0u;
    DfmM4PlanHdr parsed_hdr;
    CHECK(dfm_m4_validate_plan_internal(
              &ctx, plan_buf, sizeof(plan_buf),
              inputs, 1u, outputs, 1u, NULL,
              NULL, 0u, &active_cmds, &parsed_hdr, NULL) == DFM_M4_OK);
    CHECK(active_cmds == 1u);

    DfmM4RoSnapshot snap;
    dfm_m4_ro_snapshot_init(&snap);
    CHECK(dfm_m4_ro_snapshot_plan(
              &snap, &ctx, &parsed_hdr, plan_buf + sizeof(DfmM4PlanHdr),
              inputs, 1u, outputs, 1u, NULL,
              NULL, 0u, fake_resolve_contents, NULL) == DFM_M4_OK);
    CHECK(snap.count == 1u);
    memcpy(out_mem, in_mem, sizeof(out_mem));
    CHECK(dfm_m4_ro_verify_after(&snap, NULL) == DFM_M4_OK);
    dfm_m4_ro_snapshot_destroy(&snap);
}

int main(void) {
    test_hash_determinism_and_bit_sensitivity();
    test_disjoint_buffers_and_mutation_catch();
    test_slab_suballocation_and_multi_hole_subtraction();
    test_edge_subtraction_private_and_empty_buffers();
    test_command_write_mask_and_jit_extraction();
    test_heap_growth_beyond_stack_limits();
    test_validated_plan_integration();
    printf("dfm_metal4_readonly_verify_test: ALL PASSED\n");
    return 0;
}
