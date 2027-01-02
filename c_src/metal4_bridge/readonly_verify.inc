/*
 * Pure-C11 debug/CI read-only GPU input span hash verifier (DFM_M4_VERIFY_READONLY=1).
 *
 * Included by c_src/dfm_metal4_bridge.m (single-TU static inlining with zero
 * overhead when disabled) and by pure-C11 sanitizer tests without Objective-C
 * or Metal.framework dependencies.
 *
 * Design:
 *   1. Collect every writable physical byte span (mtl_buf, [lo, hi)) across all
 *      output bindings, scratch bindings, and every command's authoritative write
 *      arguments (after in-place / skip-if-same-buf binding preparation).
 *   2. Sort and coalesce writable spans per underlying MTLBuffer.
 *   3. For each shared-storage input binding (resolved via callback; private or
 *      NULL-contents buffers are skipped cleanly), subtract all overlapping
 *      writable spans on the same MTLBuffer so sub-allocated slab slices and
 *      partially aliased inputs verify only their truly read-only byte ranges.
 *   4. Hash each surviving read-only span before GPU submission and re-hash
 *      after synchronous GPU completion; any mismatch returns
 *      DFM_M4_E_READONLY_MUTATED with exact span diagnostics.
 */
#ifndef DFM_M4_READONLY_VERIFY_INCLUDED
#error "Include only from c_src/dfm_metal4_bridge.m or pure-C readonly verifier tests"
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DFM_M4_RO_STACK_WRITES 128u
#define DFM_M4_RO_STACK_SPANS  64u

typedef const uint8_t *(*DfmM4RoResolveContentsFn)(
    const void *mtl_buf,
    uint64_t *out_buf_len,
    void *user_ctx
);

typedef struct {
    const void *mtl_buf;
    uint64_t lo;
    uint64_t hi;
} DfmM4RoRange;

typedef struct {
    const void *mtl_buf;
    const uint8_t *host_base;
    uint64_t abs_offset;
    uint64_t length;
    uint64_t hash_before;
    uint32_t input_slot;
} DfmM4RoSpan;

typedef struct {
    DfmM4RoSpan *spans;
    size_t count;
    size_t cap;
    DfmM4RoSpan stack_spans[DFM_M4_RO_STACK_SPANS];
} DfmM4RoSnapshot;

typedef struct {
    uint32_t input_slot;
    uint64_t abs_offset;
    uint64_t length;
    uint64_t hash_before;
    uint64_t hash_after;
} DfmM4RoMismatch;

/* ---- Fast 64-bit Wyhash-style byte hasher (UB-free unaligned memcpy reads) ---- */

static inline uint64_t dfm_m4_ro_read_u64(const uint8_t *p) {
    uint64_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t dfm_m4_ro_read_u32(const uint8_t *p) {
    uint32_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return (uint64_t)v;
}

static inline void dfm_m4_ro_wymum(uint64_t a, uint64_t b, uint64_t *out_lo, uint64_t *out_hi) {
#if defined(__SIZEOF_INT128__)
    __uint128_t r = (__uint128_t)a * (__uint128_t)b;
    *out_lo = (uint64_t)r;
    *out_hi = (uint64_t)(r >> 64);
#else
    uint64_t a_lo = (uint32_t)a;
    uint64_t a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b;
    uint64_t b_hi = b >> 32;
    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;
    uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
    *out_lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    *out_hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
#endif
}

static inline uint64_t dfm_m4_ro_wymix(uint64_t a, uint64_t b) {
    uint64_t lo = 0u, hi = 0u;
    dfm_m4_ro_wymum(a, b, &lo, &hi);
    return lo ^ hi;
}

static uint64_t dfm_m4_ro_hash_bytes(const uint8_t *data, size_t len) {
    static const uint64_t s0 = 0x2d358dccaa6c78a5ULL;
    static const uint64_t s1 = 0x8bb84b93962eacc9ULL;
    static const uint64_t s2 = 0x4b33a62ed433d4a3ULL;
    static const uint64_t s3 = 0x4d5a2da51de1aa47ULL;

    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ dfm_m4_ro_wymix(s0, (uint64_t)len);
    uint64_t a = 0u, b = 0u;

    if (len <= 16u) {
        if (len >= 4u) {
            a = (dfm_m4_ro_read_u32(data) << 32) |
                dfm_m4_ro_read_u32(data + ((len >> 3) << 2));
            b = (dfm_m4_ro_read_u32(data + len - 4u) << 32) |
                dfm_m4_ro_read_u32(data + len - 4u - ((len >> 3) << 2));
        } else if (len > 0u) {
            a = ((uint64_t)data[0] << 16) |
                ((uint64_t)data[len >> 1] << 8) |
                (uint64_t)data[len - 1u];
            b = 0u;
        }
    } else {
        size_t rem = len;
        const uint8_t *p = data;
        if (rem > 48u) {
            uint64_t see1 = seed;
            uint64_t see2 = seed;
            while (rem > 48u) {
                seed = dfm_m4_ro_wymix(dfm_m4_ro_read_u64(p) ^ s1, dfm_m4_ro_read_u64(p + 8u) ^ seed);
                see1 = dfm_m4_ro_wymix(dfm_m4_ro_read_u64(p + 16u) ^ s2, dfm_m4_ro_read_u64(p + 24u) ^ see1);
                see2 = dfm_m4_ro_wymix(dfm_m4_ro_read_u64(p + 32u) ^ s3, dfm_m4_ro_read_u64(p + 40u) ^ see2);
                p += 48u;
                rem -= 48u;
            }
            seed ^= see1 ^ see2;
        }
        while (rem > 16u) {
            seed = dfm_m4_ro_wymix(dfm_m4_ro_read_u64(p) ^ s1, dfm_m4_ro_read_u64(p + 8u) ^ seed);
            p += 16u;
            rem -= 16u;
        }
        a = dfm_m4_ro_read_u64(data + len - 16u);
        b = dfm_m4_ro_read_u64(data + len - 8u);
    }

    uint64_t lo = 0u, hi = 0u;
    dfm_m4_ro_wymum(a ^ s1, b ^ seed, &lo, &hi);
    return dfm_m4_ro_wymix(lo ^ s0 ^ (uint64_t)len, hi ^ s1);
}

/* ---- Snapshot & Writable Range Set Helpers ---- */

static void dfm_m4_ro_snapshot_init(DfmM4RoSnapshot *snap) {
    snap->spans = snap->stack_spans;
    snap->count = 0u;
    snap->cap = DFM_M4_RO_STACK_SPANS;
}

static void dfm_m4_ro_snapshot_destroy(DfmM4RoSnapshot *snap) {
    if (snap->spans != snap->stack_spans) {
        free(snap->spans);
    }
    snap->spans = snap->stack_spans;
    snap->count = 0u;
    snap->cap = DFM_M4_RO_STACK_SPANS;
}

static int dfm_m4_ro_snapshot_push(
    DfmM4RoSnapshot *snap,
    const void *mtl_buf,
    const uint8_t *host_base,
    uint64_t abs_offset,
    uint64_t length,
    uint32_t input_slot
) {
    if (length == 0u || host_base == NULL) return 1;
    if (snap->count == snap->cap) {
        size_t new_cap = snap->cap * 2u;
        if (new_cap < snap->cap || new_cap > SIZE_MAX / sizeof(DfmM4RoSpan)) {
            return 0;
        }
        DfmM4RoSpan *nb = (DfmM4RoSpan *)malloc(new_cap * sizeof(DfmM4RoSpan));
        if (!nb) return 0;
        memcpy(nb, snap->spans, snap->count * sizeof(DfmM4RoSpan));
        if (snap->spans != snap->stack_spans) {
            free(snap->spans);
        }
        snap->spans = nb;
        snap->cap = new_cap;
    }
    DfmM4RoSpan *dst = &snap->spans[snap->count++];
    dst->mtl_buf = mtl_buf;
    dst->host_base = host_base;
    dst->abs_offset = abs_offset;
    dst->length = length;
    dst->hash_before = dfm_m4_ro_hash_bytes(host_base + abs_offset, (size_t)length);
    dst->input_slot = input_slot;
    return 1;
}

typedef struct {
    DfmM4RoRange *items;
    size_t count;
    size_t cap;
    DfmM4RoRange stack_items[DFM_M4_RO_STACK_WRITES];
} DfmM4RoWriteVec;

static void dfm_m4_ro_wvec_init(DfmM4RoWriteVec *wv) {
    wv->items = wv->stack_items;
    wv->count = 0u;
    wv->cap = DFM_M4_RO_STACK_WRITES;
}

static void dfm_m4_ro_wvec_destroy(DfmM4RoWriteVec *wv) {
    if (wv->items != wv->stack_items) {
        free(wv->items);
    }
    wv->items = wv->stack_items;
    wv->count = 0u;
    wv->cap = DFM_M4_RO_STACK_WRITES;
}

static int dfm_m4_ro_wvec_add(
    DfmM4RoWriteVec *wv,
    const void *null_buf,
    const void *mtl_buf,
    uint64_t offset,
    uint64_t length
) {
    if (mtl_buf == NULL || mtl_buf == null_buf || length == 0u) {
        return 1;
    }
    uint64_t end = 0u;
    if (!dfm_m4_add_u64(offset, length, &end)) {
        end = UINT64_MAX;
    }
    if (offset >= end) {
        return 1;
    }
    if (wv->count == wv->cap) {
        size_t new_cap = wv->cap * 2u;
        if (new_cap < wv->cap || new_cap > SIZE_MAX / sizeof(DfmM4RoRange)) {
            return 0;
        }
        DfmM4RoRange *nb = (DfmM4RoRange *)malloc(new_cap * sizeof(DfmM4RoRange));
        if (!nb) return 0;
        memcpy(nb, wv->items, wv->count * sizeof(DfmM4RoRange));
        if (wv->items != wv->stack_items) {
            free(wv->items);
        }
        wv->items = nb;
        wv->cap = new_cap;
    }
    wv->items[wv->count].mtl_buf = mtl_buf;
    wv->items[wv->count].lo = offset;
    wv->items[wv->count].hi = end;
    wv->count++;
    return 1;
}

static int dfm_m4_ro_range_cmp(const void *pa, const void *pb) {
    const DfmM4RoRange *a = (const DfmM4RoRange *)pa;
    const DfmM4RoRange *b = (const DfmM4RoRange *)pb;
    uintptr_t ua = (uintptr_t)a->mtl_buf;
    uintptr_t ub = (uintptr_t)b->mtl_buf;
    if (ua < ub) return -1;
    if (ua > ub) return 1;
    if (a->lo < b->lo) return -1;
    if (a->lo > b->lo) return 1;
    if (a->hi < b->hi) return -1;
    if (a->hi > b->hi) return 1;
    return 0;
}

static void dfm_m4_ro_wvec_sort_coalesce(DfmM4RoWriteVec *wv) {
    if (wv->count <= 1u) return;
    qsort(wv->items, wv->count, sizeof(DfmM4RoRange), dfm_m4_ro_range_cmp);
    size_t merged = 0u;
    for (size_t i = 0u; i < wv->count; i++) {
        if (merged > 0u &&
            wv->items[merged - 1u].mtl_buf == wv->items[i].mtl_buf &&
            wv->items[i].lo <= wv->items[merged - 1u].hi) {
            if (wv->items[i].hi > wv->items[merged - 1u].hi) {
                wv->items[merged - 1u].hi = wv->items[i].hi;
            }
        } else {
            wv->items[merged++] = wv->items[i];
        }
    }
    wv->count = merged;
}

static size_t dfm_m4_ro_wvec_lower_bound(const DfmM4RoWriteVec *wv, const void *mtl_buf) {
    uintptr_t target = (uintptr_t)mtl_buf;
    size_t lo = 0u, hi = wv->count;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if ((uintptr_t)wv->items[mid].mtl_buf < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/*
 * Subtract sorted, coalesced writable intervals on mtl_buf from input span [in_lo, in_hi)
 * and hash every surviving read-only sub-span into snap.
 */
static int dfm_m4_ro_subtract_and_hash(
    DfmM4RoSnapshot *snap,
    const DfmM4RoWriteVec *writes,
    const void *mtl_buf,
    const uint8_t *host_base,
    uint64_t in_lo,
    uint64_t in_hi,
    uint32_t input_slot
) {
    if (in_lo >= in_hi || host_base == NULL) return 1;
    uint64_t cur_lo = in_lo;
    if (writes->count > 0u) {
        size_t idx = dfm_m4_ro_wvec_lower_bound(writes, mtl_buf);
        while (idx < writes->count && writes->items[idx].mtl_buf == mtl_buf) {
            uint64_t w_lo = writes->items[idx].lo;
            uint64_t w_hi = writes->items[idx].hi;
            idx++;
            if (w_hi <= cur_lo) continue;
            if (w_lo >= in_hi) break;
            if (w_lo > cur_lo) {
                if (!dfm_m4_ro_snapshot_push(
                        snap, mtl_buf, host_base, cur_lo, w_lo - cur_lo, input_slot)) {
                    return 0;
                }
            }
            if (w_hi > cur_lo) {
                cur_lo = w_hi;
            }
            if (cur_lo >= in_hi) break;
        }
    }
    if (cur_lo < in_hi) {
        if (!dfm_m4_ro_snapshot_push(
                snap, mtl_buf, host_base, cur_lo, in_hi - cur_lo, input_slot)) {
            return 0;
        }
    }
    return 1;
}

/*
 * Build a pre-execution hash snapshot of all truly read-only shared input spans
 * for a validated Metal 4 plan.
 */
static int32_t dfm_m4_ro_snapshot_plan(
    DfmM4RoSnapshot *snap,
    const DfmM4Ctx *ctx,
    const DfmM4PlanHdr *hdr,
    const uint8_t *cmd_bytes,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *eff_scratch,
    const DfmM4JitView *jit_kernels,
    uint32_t num_jit_kernels,
    DfmM4RoResolveContentsFn resolve_contents,
    void *resolve_ctx
) {
    if (!snap || !ctx || !hdr || !resolve_contents) {
        return DFM_M4_E_BOUNDS;
    }

    DfmM4RoWriteVec writes;
    dfm_m4_ro_wvec_init(&writes);

    /* 1. Every output binding (including donated / in-place outputs) is writable. */
    for (uint32_t j = 0u; j < num_outputs; j++) {
        if (!outputs[j].supported) continue;
        if (!dfm_m4_ro_wvec_add(
                &writes, ctx->null_buf, outputs[j].mtl_buf,
                outputs[j].base_offset, outputs[j].logical_len)) {
            dfm_m4_ro_wvec_destroy(&writes);
            return DFM_M4_E_ENCODE;
        }
    }

    /* 2. Scratch arena is writable. */
    if (eff_scratch != NULL && eff_scratch->supported) {
        if (!dfm_m4_ro_wvec_add(
                &writes, ctx->null_buf, eff_scratch->mtl_buf,
                eff_scratch->base_offset, eff_scratch->logical_len)) {
            dfm_m4_ro_wvec_destroy(&writes);
            return DFM_M4_E_ENCODE;
        }
    }

    /* 3. Inspect every command's authoritative write arguments in the plan. */
    for (uint32_t ci = 0u; ci < hdr->ncmd; ci++) {
        DfmM4Cmd cmd;
        memcpy(&cmd, cmd_bytes + (size_t)ci * sizeof(DfmM4Cmd), sizeof(cmd));

        DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
        if (cmd.nargs > DFM_M4_MAX_ARGS) {
            dfm_m4_ro_wvec_destroy(&writes);
            return DFM_M4_E_BOUNDS;
        }
        for (uint8_t a = 0u; a < cmd.nargs; a++) {
            int32_t arg_rc = dfm_m4_resolve_arg(
                ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, eff_scratch, &rargs[a]
            );
            if (arg_rc != DFM_M4_OK) {
                dfm_m4_ro_wvec_destroy(&writes);
                return arg_rc;
            }
        }

        uint16_t write_mask = 0u;
        if (cmd.kernel_id >= DFM_M4_JIT_BASE) {
            uint32_t j = (uint32_t)cmd.kernel_id - DFM_M4_JIT_BASE;
            if (j >= num_jit_kernels || jit_kernels == NULL || jit_kernels[j].desc == NULL) {
                dfm_m4_ro_wvec_destroy(&writes);
                return DFM_M4_E_BOUNDS;
            }
            int use_inplace = 0;
            void *pso_ptr = NULL;
            uint32_t eff_max_tg = 0u;
            int32_t prep_rc = dfm_m4_prepare_jit_bindings(
                ctx, &cmd, &jit_kernels[j], rargs, &use_inplace, &pso_ptr, &eff_max_tg, NULL
            );
            if (prep_rc != DFM_M4_OK) {
                dfm_m4_ro_wvec_destroy(&writes);
                return prep_rc;
            }
            write_mask = jit_kernels[j].desc->write_mask;
        } else {
            if (cmd.kernel_id >= DFM_M4_KERNEL_COUNT) {
                dfm_m4_ro_wvec_destroy(&writes);
                return DFM_M4_E_BOUNDS;
            }
            M4KernelMeta base_meta = dfm_m4_kernel_meta(cmd.kernel_id);
            uint16_t eff_kernel = cmd.kernel_id;
            int skip = 0;
            int32_t prep_rc = dfm_m4_prepare_cmd_bindings(
                ctx, &cmd, &base_meta, rargs, &eff_kernel, &skip, NULL
            );
            if (prep_rc != DFM_M4_OK) {
                dfm_m4_ro_wvec_destroy(&writes);
                return prep_rc;
            }
            if (skip) continue;
            M4KernelMeta eff_meta = dfm_m4_kernel_meta(eff_kernel);
            write_mask = eff_meta.write_mask;
        }

        for (uint8_t a = 0u; a < cmd.nargs; a++) {
            int is_write = (((write_mask & (uint16_t)(1u << a)) != 0u) ||
                            ((cmd.args[a].flags & DFM_M4_ARG_WRITE) != 0u));
            if (!is_write || rargs[a].is_null) continue;
            if (!dfm_m4_ro_wvec_add(
                    &writes, ctx->null_buf, rargs[a].mtl_buf,
                    rargs[a].abs_offset, rargs[a].length)) {
                dfm_m4_ro_wvec_destroy(&writes);
                return DFM_M4_E_ENCODE;
            }
        }
    }

    dfm_m4_ro_wvec_sort_coalesce(&writes);

    /* 4. Subtract writable ranges from every shared-storage input binding and hash. */
    for (uint32_t i = 0u; i < num_inputs; i++) {
        const DfmM4BufBinding *in = &inputs[i];
        if (!in->supported || in->mtl_buf == NULL ||
            in->mtl_buf == ctx->null_buf || in->logical_len == 0u) {
            continue;
        }

        /* Skip exact duplicate input bindings already snapshotted at an earlier slot. */
        int dup = 0;
        for (uint32_t k = 0u; k < i; k++) {
            if (inputs[k].supported &&
                inputs[k].mtl_buf == in->mtl_buf &&
                inputs[k].base_offset == in->base_offset &&
                inputs[k].logical_len == in->logical_len) {
                dup = 1;
                break;
            }
        }
        if (dup) continue;

        uint64_t buf_len = 0u;
        const uint8_t *host_base = resolve_contents(in->mtl_buf, &buf_len, resolve_ctx);
        if (host_base == NULL || buf_len == 0u) {
            continue;
        }
        if (in->base_offset >= buf_len) {
            continue;
        }
        uint64_t in_hi = 0u;
        if (!dfm_m4_add_u64(in->base_offset, in->logical_len, &in_hi) || in_hi > buf_len) {
            in_hi = buf_len;
        }
        if (in->base_offset >= in_hi) {
            continue;
        }

        if (!dfm_m4_ro_subtract_and_hash(
                snap, &writes, in->mtl_buf, host_base, in->base_offset, in_hi, i)) {
            dfm_m4_ro_wvec_destroy(&writes);
            return DFM_M4_E_ENCODE;
        }
    }

    dfm_m4_ro_wvec_destroy(&writes);
    return DFM_M4_OK;
}

/*
 * Re-hash every recorded read-only input span after GPU completion.
 * Returns DFM_M4_OK if all spans are unchanged, or DFM_M4_E_READONLY_MUTATED
 * with details of the first mutated span populated in out_mismatch.
 */
static int32_t dfm_m4_ro_verify_after(
    const DfmM4RoSnapshot *snap,
    DfmM4RoMismatch *out_mismatch
) {
    if (!snap) return DFM_M4_OK;
    for (size_t i = 0u; i < snap->count; i++) {
        const DfmM4RoSpan *sp = &snap->spans[i];
        uint64_t hash_after = dfm_m4_ro_hash_bytes(sp->host_base + sp->abs_offset, (size_t)sp->length);
        if (hash_after != sp->hash_before) {
            if (out_mismatch) {
                out_mismatch->input_slot = sp->input_slot;
                out_mismatch->abs_offset = sp->abs_offset;
                out_mismatch->length = sp->length;
                out_mismatch->hash_before = sp->hash_before;
                out_mismatch->hash_after = hash_after;
            }
            return DFM_M4_E_READONLY_MUTATED;
        }
    }
    return DFM_M4_OK;
}
