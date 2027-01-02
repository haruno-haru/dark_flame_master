#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <dlfcn.h>
#include <errno.h>
#include <erl_nif.h>
#include <fcntl.h>
#include <limits.h>
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <pthread/qos.h>
#elif defined(__linux__)
#include <elf.h>
#include <link.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(IORING_OFF_SQ_RING)
#define DFM_TT_HAS_IO_URING 1
#endif
#endif
#endif
#if defined(__GLIBC__)
#include <gnu/libc-version.h>
#endif
#endif
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "dfm_metal4_bridge.h"

#define DFM_NIF_SINGLE_TU 1

#include "nif/m4_shim.inc"
#include "nif/config.inc"
#include "nif/atoms.inc"
#include "nif/state.inc"
#include "nif/term.inc"
#include "nif/loader.inc"
#include "nif/gpu_sync.inc"
#include "nif/gpu_pool.inc"
#include "nif/gpu_backing.inc"
#include "nif/gpu_stream.inc"
#include "nif/lifecycle.inc"
#include "nif/runtime_lock.inc"
#include "nif/cpu_affinity.inc"
#include "nif/gpu_init.inc"
#include "nif/cpu_exec.inc"
#include "nif/dlpack_core.inc"
#include "nif/gpu_exec_invoke.inc"
#include "nif/gpu_exec_m4.inc"
#include "nif/gpu_exec_job.inc"
#include "nif/nif_gpu_buf.inc"
#include "nif/nif_gpu_file_loader.inc"
#include "nif/tiered_table.inc"
#include "nif/tiered_slab.inc"
#include "nif/tiered_async.inc"
#include "nif/nif_gpu_invoke.inc"
#include "nif/nif_gpu_m4.inc"
#include "nif/nif_gpu_jit.inc"
#include "nif/nif_pointer.inc"
#include "nif/nif_dlpack.inc"
#include "nif/test_teardown.inc"

#undef DFM_NIF_SINGLE_TU

/* ---------------- NIF Registration Table ---------------- */

static ErlNifFunc nif_funcs[] = {
    {"geteuid", 0, nif_geteuid, 0},
    {"mkdir_private", 1, nif_mkdir_private, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"libc_abi", 0, nif_libc_abi, 0},
    {"standalone_shared_lib", 1, nif_standalone_shared_lib, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"lock_and_preload_runtime", 2, nif_lock_and_preload_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"runtime_open", 1, nif_runtime_open, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"cpu_init_runtime", 2, nif_cpu_init_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_device_count", 1, nif_gpu_device_count, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_device_info_async", 3, nif_gpu_device_info_async, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_init_runtime", 3, nif_gpu_init_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"load_kernel", 3, nif_load_kernel, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"cpu_invoke", 8, nif_cpu_invoke, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_load_kernel_async", 3, nif_gpu_load_kernel_async, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_from_binary_async", 3, nif_gpu_from_binary_async, 0},
    {"gpu_from_binary_dirty_cpu", 3, nif_gpu_from_binary_dirty_cpu, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_from_binary_persistent_async", 3, nif_gpu_from_binary_persistent_async, 0},
    {"gpu_from_binary_persistent_dirty_cpu", 3, nif_gpu_from_binary_persistent_dirty_cpu, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_buf_from_file_ranges_dirty_io", 5, nif_gpu_buf_from_file_ranges_dirty_io, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_to_binary_async", 3, nif_gpu_to_binary_async, 0},
    {"gpu_alias", 1, nif_gpu_alias, 0},
    {"gpu_deallocate", 1, nif_gpu_deallocate, 0},
    {"gpu_invoke_async", 9, nif_gpu_invoke_async, 0},
    {"gpu_exec_metal4_async", 10, nif_gpu_exec_metal4_async, 0},
    {"gpu_jit_compile", 5, nif_gpu_jit_compile, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_reset_metal4_stream_async", 3, nif_gpu_reset_metal4_stream_async, 0},
    {"gpu_event_create", 1, nif_gpu_event_create, 0},
    {"gpu_event_signal", 2, nif_gpu_event_signal, 0},
    {"gpu_event_value", 1, nif_gpu_event_value, 0},
    {"gpu_stream_wait_event_async", 5, nif_gpu_stream_wait_event_async, 0},
    {"gpu_prefault_buffers_async", 4, nif_gpu_prefault_buffers_async, 0},
    {"gpu_metal4_bridge_info", 0, nif_gpu_metal4_bridge_info, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_sync_to_seq_async", 4, nif_gpu_sync_to_seq_async, 0},
    {"gpu_clear_cache_async", 3, nif_gpu_clear_cache_async, 0},
    {"gpu_reset_peak_memory", 1, nif_gpu_reset_peak_memory, 0},
    {"gpu_set_limits_async", 4, nif_gpu_set_limits_async, 0},
    {"gpu_set_residency_cap", 2, nif_gpu_set_residency_cap, 0},
    {"gpu_set_scratch_cap_async", 3, nif_gpu_set_scratch_cap_async, 0},
    {"gpu_counters", 1, nif_gpu_counters, 0},
    {"gpu_memory_info_async", 2, nif_gpu_memory_info_async, 0},
    {"gpu_stream_count", 1, nif_gpu_stream_count, 0},
    {"gpu_max_streams", 1, nif_gpu_max_streams, 0},
    {"gpu_get_stream", 2, nif_gpu_get_stream, 0},
    {"gpu_create_stream", 1, nif_gpu_create_stream, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_sync_stream_async", 2, nif_gpu_sync_stream_async, 0},
    {"gpu_is_unified", 1, nif_gpu_is_unified, 0},
    {"gpu_supports_host_wrap", 1, nif_gpu_supports_host_wrap, 0},
    {"gpu_to_pointer_async", 3, nif_gpu_to_pointer_async, 0},
    {"gpu_from_pointer_async", 6, nif_gpu_from_pointer_async, 0},
    {"gpu_set_pinned_staging", 3, nif_gpu_set_pinned_staging, 0},
    {"dlpack_from_cpu_binary", 5, nif_dlpack_from_cpu_binary, 0},
    {"dlpack_from_gpu_async", 7, nif_dlpack_from_gpu_async, 0},
    {"dlpack_capsule_address", 1, nif_dlpack_capsule_address, 0},
    {"dlpack_capsule_take", 1, nif_dlpack_capsule_take, 0},
    {"dlpack_capsule_mark_consumed", 1, nif_dlpack_capsule_mark_consumed, 0},
    {"dlpack_capsule_consumed", 1, nif_dlpack_capsule_consumed, 0},
    {"dlpack_inspect", 2, nif_dlpack_inspect, 0},
    {"dlpack_import_cpu", 3, nif_dlpack_import_cpu, 0},
    {"dlpack_import_cpu_strided", 3, nif_dlpack_import_cpu_strided, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"dlpack_claim_copy_strided_cpu", 2, nif_dlpack_claim_copy_strided_cpu, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"dlpack_finish_claimed", 3, nif_dlpack_finish_claimed, 0},
    {"dlpack_import_gpu_async", 6, nif_dlpack_import_gpu_async, 0},
    {"tiered_table_open", 3, nif_tiered_table_open, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"tiered_table_gather_rows", 4, nif_tiered_table_gather_rows, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"tiered_table_gather_slabs", 6, nif_tiered_table_gather_slabs, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"tiered_table_prefetch_rows", 4, nif_tiered_table_prefetch_rows, 0},
    {"tiered_table_prefetch_pages", 2, nif_tiered_table_prefetch_pages, 0},
    {"tiered_table_prefetch_slabs", 6, nif_tiered_table_prefetch_slabs, 0},
    {"tiered_table_classify_slabs", 4, nif_tiered_table_classify_slabs, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"tiered_table_gather_slabs_gpu_async", 7, nif_tiered_table_gather_slabs_gpu_async, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"tiered_table_async_done", 1, nif_tiered_table_async_done, 0},
    {"tiered_table_async_wait", 1, nif_tiered_table_async_wait, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"tiered_table_stats", 1, nif_tiered_table_stats, 0},
    {"tiered_table_close", 1, nif_tiered_table_close, ERL_NIF_DIRTY_JOB_IO_BOUND}
};

#if !defined(DFM_NIF_TEST_HARNESS) && !defined(STATIC_ERLANG_NIF) && (defined(__GNUC__) || defined(__clang__))
__attribute__((visibility("default"))) ErlNifEntry *nif_init(void);
#endif
ERL_NIF_INIT(Elixir.DarkFlameMaster.NIF, nif_funcs, on_load, NULL, on_upgrade, NULL)
