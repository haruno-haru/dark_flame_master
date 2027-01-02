/*
 * Native Apple Metal 4 compute bridge (Objective-C ARC, zero ObjC classes).
 *
 * Supports two execution API paths selected via DFM_M4_API:
 *   - Metal 4 (4, default on macOS 27+, opt-in via DFM_M4_API=4 on macOS 26):
 *     native MTL4CommandQueue + MTL4CommandAllocator + MTL4CommandBuffer +
 *     MTL4ComputeCommandEncoder + MTL4ArgumentTable + explicit stage barriers +
 *     MTLResidencySet + MTLSharedEvent completion tracking
 *     (c_src/metal4_bridge/mtl4_queue.inc).
 *   - Metal 3 (3, default on macOS 26, opt-out via DFM_M4_API=3 on macOS 27+):
 *     classic MTLCommandQueue + MTLCommandBuffer + MTLComputeCommandEncoder
 *     (MTLDispatchTypeConcurrent with physical-interval buffer hazard barriers,
 *     or MTLDispatchTypeSerial when DFM_M4_CONCURRENT=0).
 *
 * Safe under RTLD_NODELETE and NIF hot upgrades:
 *   - ZERO Objective-C class definitions
 *   - Every C export wrapped in @autoreleasepool {}
 *   - All retained Foundation/Metal handles bridged via CFBridgingRetain / CFRelease
 *   - Telemetry counters live in caller-owned DfmM4Counters (shared across upgrades)
 *
 * Note: DFM_METAL4=0 and DFM_M4_API={3,4} are checked via process-level getenv()
 * at probe/context creation.
 */

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/getsect.h>
#include <mach-o/loader.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "dfm_metal4_bridge.h"

#define DFM_M4_RING_CAP              4u
#define DFM_M4_MAX_INFLIGHT_CBS      4u
#define DFM_M4_MAX_DISPATCHES_PER_CB 512u
#define DFM_M4_HAZARD_CAP            256u
#define DFM_M4_APPLE10_FAMILY        ((MTLGPUFamily)1010)
#define DFM_M4_APPLE11_FAMILY        ((MTLGPUFamily)1011)
#define DFM_M4_RESIDENCY_HEARTBEAT_NS 100000000ULL /* 100 ms */

typedef struct DfmM4Residency {
    void *set;                                      /* CFBridgingRetain(id<MTLResidencySet>) */
    pthread_mutex_t lock;
    _Atomic int dirty;
    _Atomic uint64_t count;
    _Atomic uint64_t bytes;
    _Atomic uint64_t cap_bytes;                     /* 0 = unlimited */
    _Atomic uint64_t overflow_count;
    _Atomic uint64_t last_renew_ns;
} DfmM4Residency;


#define DFM_M4_VALIDATE_INCLUDED 1
#include "dfm_metal4_plan_validate.inc"
#undef DFM_M4_VALIDATE_INCLUDED

#define DFM_M4_READONLY_VERIFY_INCLUDED 1
#include "metal4_bridge/readonly_verify.inc"
#undef DFM_M4_READONLY_VERIFY_INCLUDED

typedef struct {
    const void *buf;
    uint64_t lo;
    uint64_t hi;
} DfmM4HazardRange;

struct DfmM4QueueState;

struct DfmM4Stream {
    DfmM4Ctx *ctx;
    void *queue;                                    /* CFBridgingRetain(id<MTLCommandQueue>) */
    void *open_cb;                                  /* CFBridgingRetain(id<MTLCommandBuffer>) */
    void *open_enc;                                 /* CFBridgingRetain(id<MTLComputeCommandEncoder> or MTL4) */
    struct DfmM4QueueState *m4_q;                   /* Non-NULL when using native MTL4CommandQueue (API=4) */
    int open_concurrent;                            /* 0=serial, 1=resource barriers, 2=buffer-scope barriers */
    uint32_t open_dispatches;
    uint64_t open_min_seq;
    uint64_t open_max_seq;
    uint32_t hazard_read_count;
    uint32_t hazard_write_count;
    DfmM4HazardRange hazard_reads[DFM_M4_HAZARD_CAP];
    DfmM4HazardRange hazard_writes[DFM_M4_HAZARD_CAP];
    CFMutableSetRef open_jit_hold;                  /* Retains JIT PSOs encoded into open_cb */
    void *inflight[DFM_M4_RING_CAP];                /* CFBridgingRetain(id<MTLCommandBuffer>) */
    CFMutableSetRef inflight_jit_hold[DFM_M4_RING_CAP];
    uint64_t inflight_min_seq[DFM_M4_RING_CAP];
    uint64_t inflight_max_seq[DFM_M4_RING_CAP];
    uint32_t inflight_head;
    uint32_t inflight_count;
    uint64_t last_retired_seq;                      /* Physically finished on GPU (ok or error) */
    uint64_t last_valid_seq;                        /* Proven error-free completion watermark */
    uint64_t first_failed_seq;                      /* 0 if healthy, else sticky earliest failed seq */
};

static pthread_once_t g_m4_probe_once = PTHREAD_ONCE_INIT;
static int g_m4_probe_available = 0;
static int g_m4_probe_apple10 = 0;
static int g_m4_probe_apple11 = 0;
static int g_m4_probe_metal41_ok = 0;
static uint32_t g_m4_probe_persistent_tg_128 = 0;
static uint32_t g_m4_probe_gpu_core_count = 0;
static int g_m4_probe_jit_ok = 0;
static uint32_t g_m4_probe_jit_lang = 0;
static uint32_t g_m4_probe_api_version = 0;
static int g_m4_probe_shader_validation = 0;
static uint64_t g_m4_probe_metallib_bytes = 0;
static uint64_t g_m4_probe_registry_id = 0;
static char g_m4_probe_dev_name[128] = {0};
static char g_m4_probe_gpu_arch[64] = {0};
static char g_m4_probe_os_build[32] = {0};
static char g_m4_probe_reason[128] = {0};

static inline uint16_t dfm_f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float dfm_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t dfm_f32_to_f16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 128) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp >= -14) {
        uint32_t m_round = mant + 0x0FFFu + ((mant >> 13) & 1u);
        if (m_round & 0x800000u) {
            m_round = 0;
            exp += 1;
            if (exp > 15) return (uint16_t)(sign | 0x7C00u);
        }
        return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | (m_round >> 13));
    }
    if (exp >= -24) {
        uint32_t shift = (uint32_t)(-14 - exp);
        uint32_t full_m = 0x800000u | mant;
        uint32_t half_ulp = 1u << (shift + 12u);
        uint32_t rem = full_m & ((1u << (shift + 13u)) - 1u);
        uint32_t sub = full_m >> (shift + 13u);
        if (rem > half_ulp || (rem == half_ulp && (sub & 1u))) sub++;
        return (uint16_t)(sign | sub);
    }
    return (uint16_t)sign;
}

static inline float dfm_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int dfm_m4_env_disabled(void) {
    const char *env = getenv("DFM_METAL4");
    return (env != NULL && strcmp(env, "0") == 0);
}

static int dfm_m4_env_verify_readonly(void) {
    const char *env = getenv("DFM_M4_VERIFY_READONLY");
    return (env != NULL && strcmp(env, "1") == 0) ? 1 : 0;
}

static const uint8_t *dfm_m4_ro_mtl_contents(
    const void *mtl_buf,
    uint64_t *out_buf_len,
    void *user_ctx
) {
    (void)user_ctx;
    if (out_buf_len) *out_buf_len = 0u;
    if (mtl_buf == NULL) return NULL;
    __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
    if ([buf storageMode] != MTLStorageModeShared) return NULL;
    const void *ptr = [buf contents];
    if (ptr == NULL) return NULL;
    if (out_buf_len) *out_buf_len = (uint64_t)[buf length];
    return (const uint8_t *)ptr;
}

static int32_t dfm_m4_ro_check_and_log(const DfmM4RoSnapshot *snap) {
    DfmM4RoMismatch mm;
    memset(&mm, 0, sizeof(mm));
    int32_t rc = dfm_m4_ro_verify_after(snap, &mm);
    if (rc == DFM_M4_E_READONLY_MUTATED) {
        fprintf(
            stderr,
            "[dfm_m4_verify_readonly] read-only input span mutated: slot=%u, offset=%llu, len=%llu, before=0x%016llx, after=0x%016llx\n",
            (unsigned)mm.input_slot,
            (unsigned long long)mm.abs_offset,
            (unsigned long long)mm.length,
            (unsigned long long)mm.hash_before,
            (unsigned long long)mm.hash_after
        );
        fflush(stderr);
    }
    return rc;
}

/* Returns -1 for automatic per-plan mode, 0 for forced serial, 1/2 for forced concurrent. */
static int dfm_m4_concurrent_env_override(void) {
    const char *env = getenv("DFM_M4_CONCURRENT");
    if (env != NULL) {
        if (strcmp(env, "0") == 0) return 0;
        if (strcmp(env, "1") == 0) return 1;
        if (strcmp(env, "2") == 0) return 2;
    }
    return -1;
}

static inline void dfm_m4_hazard_add_unique_buf(
    const void **list,
    uint32_t *count,
    uint32_t cap,
    const void *buf
) {
    for (uint32_t i = 0u; i < *count; i++) {
        if (list[i] == buf) return;
    }
    if (*count < cap) {
        list[(*count)++] = buf;
    }
}

static inline uint32_t dfm_m4_hazard_prune_bufs(
    DfmM4HazardRange *list,
    uint32_t count,
    const void *const *bufs,
    uint32_t nbufs
) {
    uint32_t dst = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        int matched = 0;
        for (uint32_t j = 0u; j < nbufs; j++) {
            if (list[i].buf == bufs[j]) {
                matched = 1;
                break;
            }
        }
        if (!matched) {
            list[dst++] = list[i];
        }
    }
    return dst;
}

static inline int dfm_m4_hazard_overlaps_list(
    const DfmM4HazardRange *list,
    uint32_t count,
    const void *buf,
    uint64_t lo,
    uint64_t hi
) {
    for (uint32_t i = 0u; i < count; i++) {
        if (list[i].buf == buf && list[i].lo < hi && lo < list[i].hi) {
            return 1;
        }
    }
    return 0;
}

#define DFM_M4_BRIDGE_TU 1
#include "metal4_bridge/mtl4_queue.inc"
#undef DFM_M4_BRIDGE_TU

static inline int dfm_m4_stream_has_open_cb(const DfmM4Stream *st) {
    if (!st) return 0;
    return (st->m4_q != NULL) ? (st->m4_q->open_slot_idx >= 0) : (st->open_cb != NULL);
}

static const uint8_t *dfm_m4_find_embedded_metallib(unsigned long *out_size) {
    if (out_size) *out_size = 0;
    Dl_info info;
    if (!dladdr((const void *)dfm_m4_find_embedded_metallib, &info) || info.dli_fbase == NULL) {
        return NULL;
    }
    unsigned long sec_size = 0;
    const uint8_t *sec_data = getsectiondata(
        (const struct mach_header_64 *)info.dli_fbase,
        "__DATA",
        "__dfm_m4lib",
        &sec_size
    );
    if (sec_data == NULL || sec_size == 0) {
        return NULL;
    }
    if (out_size) *out_size = sec_size;
    return sec_data;
}

static const uint8_t *dfm_m4_find_embedded_metallib41(unsigned long *out_size) {
    if (out_size) *out_size = 0;
    Dl_info info;
    if (!dladdr((const void *)dfm_m4_find_embedded_metallib41, &info) || info.dli_fbase == NULL) {
        return NULL;
    }
    unsigned long sec_size = 0;
    const uint8_t *sec_data = getsectiondata(
        (const struct mach_header_64 *)info.dli_fbase,
        "__DATA",
        "__dfm_m41lib",
        &sec_size
    );
    if (sec_data == NULL || sec_size == 0) {
        return NULL;
    }
    if (out_size) *out_size = sec_size;
    return sec_data;
}

static uint32_t dfm_m4_read_gpu_core_count(id<MTLDevice> dev) {
    if (dev == nil) return 0u;
    uint64_t reg_id = dev.registryID;
    if (reg_id == 0u) return 0u;
    CFMutableDictionaryRef matching = IORegistryEntryIDMatching(reg_id);
    if (matching == NULL) return 0u;
    mach_port_t main_port = 0;
    if (@available(macOS 12.0, *)) {
        main_port = kIOMainPortDefault;
    }
    io_service_t svc = IOServiceGetMatchingService(main_port, matching);
    if (svc == IO_OBJECT_NULL) return 0u;
    CFTypeRef prop = IORegistryEntryCreateCFProperty(
        svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0
    );
    IOObjectRelease(svc);
    uint32_t core_count = 0u;
    if (prop != NULL) {
        if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
            int64_t val = 0;
            if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt64Type, &val) &&
                val > 0 && val <= (int64_t)UINT32_MAX) {
                core_count = (uint32_t)val;
            }
        }
        CFRelease(prop);
    }
    return core_count;
}

static uint32_t dfm_m4_probe_persistent_tg_128(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLLibrary> lib41) {
    if (dev == nil) return 0u;
#if defined(__MAC_27_0)
    if (@available(macOS 27.0, *)) {
        id<MTLFunction> fn = (lib41 != nil)
            ? [lib41 newFunctionWithName:@"dfm_m4_gemm_fp8_e4m3_nt_persist"]
            : nil;
        if (fn == nil && lib != nil) {
            fn = [lib newFunctionWithName:@"dfm_m4_gemm_nt_bf16"];
        }
        if (fn == nil) return 0u;
        MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
        cpd.computeFunction = fn;
        cpd.optimizeForPersistentKernel = YES;
        cpd.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel;
        cpd.contentionRelief = MTLContentionReliefNone;
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:cpd
                                                                             options:0
                                                                          reflection:nil
                                                                               error:&err];
        if (pso == nil) return 0u;
        NSUInteger rec = [pso recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return (rec > (NSUInteger)UINT32_MAX) ? UINT32_MAX : (uint32_t)rec;
    }
#endif
    return 0u;
}

static int dfm_m4_load_metallib41(id<MTLDevice> dev, uint32_t jit_lang, id<MTLLibrary> *out_lib41) {
    if (out_lib41) *out_lib41 = nil;
    if (dev == nil || jit_lang < 410u) return 0;
    uint32_t expected_m41 = DFM_M4_M41_KERNEL_COUNT;
    unsigned long lib41_sz = 0;
    const uint8_t *lib41_ptr = dfm_m4_find_embedded_metallib41(&lib41_sz);
    if (lib41_ptr == NULL || lib41_sz == 0) {
        return (expected_m41 == 0u) ? 1 : 0;
    }
    dispatch_data_t data41 = dispatch_data_create(
        lib41_ptr, (size_t)lib41_sz, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT
    );
    if (data41 == nil) return 0;
    NSError *err = nil;
    id<MTLLibrary> lib41 = [dev newLibraryWithData:data41 error:&err];
    if (lib41 == nil) return 0;
    NSArray<NSString *> *fnNames = [lib41 functionNames];
    if (fnNames == nil || [fnNames count] != expected_m41) {
        return 0;
    }
    if (out_lib41) *out_lib41 = lib41;
    return 1;
}

static void dfm_m4_read_os_build(char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    size_t sz = cap - 1u;
    if (sysctlbyname("kern.osversion", out, &sz, NULL, 0) == 0 && sz < cap) {
        out[sz] = '\0';
    } else {
        out[0] = '\0';
    }
}

static void dfm_m4_read_gpu_arch(id<MTLDevice> dev, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (dev == nil) return;
    if (@available(macOS 14.0, *)) {
        MTLArchitecture *arch = dev.architecture;
        if (arch != nil && arch.name != nil) {
            snprintf(out, cap, "%s", arch.name.UTF8String);
        }
    }
}

static uint32_t dfm_m4_detect_jit_lang(void) {
#if defined(__MAC_27_0)
    if (@available(macOS 27.0, *)) {
        return 410u;
    }
#endif
    return 400u;
}

static int dfm_m4_detect_shader_validation(id<MTLDevice> dev) {
    const char *env = getenv("MTL_SHADER_VALIDATION");
    if (env != NULL && env[0] != '\0' && strcmp(env, "0") != 0) {
        return 1;
    }
    if (dev != nil) {
        NSString *cls_name = NSStringFromClass([dev class]);
        if (cls_name != nil && [cls_name hasPrefix:@"MTLGPUDebug"]) {
            return 1;
        }
    }
    return 0;
}

static int dfm_m4_probe_device_caps(
    const char *expected_device_name,
    id<MTLDevice> *out_dev,
    char *reason_buf,
    size_t reason_cap,
    int *out_apple10,
    uint64_t *out_lib_bytes
) {
    if (out_dev) *out_dev = nil;
    if (out_apple10) *out_apple10 = 0;
    if (out_lib_bytes) *out_lib_bytes = 0;

    if (!@available(macOS 26.0, *)) {
        snprintf(reason_buf, reason_cap, "requires macOS 26.0 or newer");
        return 0;
    }

    unsigned long lib_sz = 0;
    const uint8_t *lib_ptr = dfm_m4_find_embedded_metallib(&lib_sz);
    if (lib_ptr == NULL || lib_sz == 0) {
        snprintf(reason_buf, reason_cap, "embedded __DATA,__dfm_m4lib section missing");
        return 0;
    }
    if (out_lib_bytes) *out_lib_bytes = (uint64_t)lib_sz;

    NSArray<id<MTLDevice>> *all_devs = MTLCopyAllDevices();
    id<MTLDevice> sys_dev = MTLCreateSystemDefaultDevice();
    id<MTLDevice> dev = nil;

    if (expected_device_name != NULL && expected_device_name[0] != '\0') {
        id<MTLDevice> best_unified = nil;
        id<MTLDevice> first_match = nil;
        if (all_devs != nil) {
            NSUInteger count = [all_devs count];
            for (NSUInteger i = 0; i < count; i++) {
                id<MTLDevice> cand = [all_devs objectAtIndex:i];
                if (cand == nil || cand.name == nil) continue;
                if (strcmp(cand.name.UTF8String, expected_device_name) != 0) continue;
                if (first_match == nil) first_match = cand;
                if (cand.hasUnifiedMemory) {
                    if (best_unified == nil) best_unified = cand;
                    if ([cand supportsFamily:DFM_M4_APPLE10_FAMILY]) {
                        dev = cand;
                        break;
                    }
                }
            }
        }
        if (dev == nil && sys_dev != nil && sys_dev.name != nil &&
            strcmp(sys_dev.name.UTF8String, expected_device_name) == 0) {
            dev = sys_dev;
        }
        if (dev == nil) dev = (best_unified != nil) ? best_unified : first_match;
        if (dev == nil) {
            snprintf(reason_buf, reason_cap, "Metal device name mismatch");
            return 0;
        }
    } else {
        if (sys_dev != nil && sys_dev.hasUnifiedMemory &&
            [sys_dev supportsFamily:DFM_M4_APPLE10_FAMILY]) {
            dev = sys_dev;
        } else if (all_devs != nil) {
            NSUInteger count = [all_devs count];
            for (NSUInteger i = 0; i < count; i++) {
                id<MTLDevice> cand = [all_devs objectAtIndex:i];
                if (cand != nil && cand.hasUnifiedMemory &&
                    [cand supportsFamily:DFM_M4_APPLE10_FAMILY]) {
                    dev = cand;
                    break;
                }
            }
            if (dev == nil) {
                dev = (sys_dev != nil) ? sys_dev : (count > 0 ? [all_devs objectAtIndex:0] : nil);
            }
        } else {
            dev = sys_dev;
        }
        if (dev == nil) {
            snprintf(reason_buf, reason_cap, "no Metal device available");
            return 0;
        }
    }

    if (out_dev) *out_dev = dev;
    if (!dev.hasUnifiedMemory) {
        snprintf(reason_buf, reason_cap, "Metal device lacks unified memory");
        return 0;
    }
    BOOL has_apple10 = [dev supportsFamily:DFM_M4_APPLE10_FAMILY];
    if (out_apple10) *out_apple10 = has_apple10 ? 1 : 0;
    if (!has_apple10) {
        snprintf(reason_buf, reason_cap, "Metal device lacks MTLGPUFamilyApple10");
        return 0;
    }

    snprintf(reason_buf, reason_cap, "ok");
    return 1;
}

static void dfm_m4_run_global_probe(void) {
    @autoreleasepool {
        dfm_m4_read_os_build(g_m4_probe_os_build, sizeof(g_m4_probe_os_build));
        id<MTLDevice> dev = nil;
        int apple10 = 0;
        uint64_t lib_bytes = 0;
        int ok = dfm_m4_probe_device_caps(
            NULL, &dev, g_m4_probe_reason, sizeof(g_m4_probe_reason), &apple10, &lib_bytes
        );
        g_m4_probe_apple10 = apple10;
        g_m4_probe_metallib_bytes = lib_bytes;
        g_m4_probe_shader_validation = dfm_m4_detect_shader_validation(dev);
        if (dev != nil) {
            g_m4_probe_registry_id = dev.registryID;
            g_m4_probe_apple11 = [dev supportsFamily:DFM_M4_APPLE11_FAMILY] ? 1 : 0;
            g_m4_probe_gpu_core_count = dfm_m4_read_gpu_core_count(dev);
            dfm_m4_read_gpu_arch(dev, g_m4_probe_gpu_arch, sizeof(g_m4_probe_gpu_arch));
            if (dev.name != nil) {
                snprintf(g_m4_probe_dev_name, sizeof(g_m4_probe_dev_name), "%s", dev.name.UTF8String);
            } else {
                g_m4_probe_dev_name[0] = '\0';
            }
        } else {
            g_m4_probe_dev_name[0] = '\0';
            g_m4_probe_gpu_arch[0] = '\0';
            g_m4_probe_registry_id = 0u;
            g_m4_probe_apple11 = 0;
            g_m4_probe_gpu_core_count = 0u;
        }
        if (ok && dev != nil) {
            unsigned long lib_sz = 0;
            const uint8_t *lib_ptr = dfm_m4_find_embedded_metallib(&lib_sz);
            if (lib_ptr != NULL && lib_sz > 0) {
                dispatch_data_t data = dispatch_data_create(
                    lib_ptr, (size_t)lib_sz, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT
                );
                NSError *err = nil;
                id<MTLLibrary> lib = (data != nil) ? [dev newLibraryWithData:data error:&err] : nil;
                if (lib != nil) {
                    g_m4_probe_available = 1;
                    g_m4_probe_jit_ok = 1;
                    g_m4_probe_jit_lang = dfm_m4_detect_jit_lang();
                    id<MTLLibrary> lib41 = nil;
                    g_m4_probe_metal41_ok = dfm_m4_load_metallib41(dev, g_m4_probe_jit_lang, &lib41);
                    g_m4_probe_persistent_tg_128 = dfm_m4_probe_persistent_tg_128(dev, lib, lib41);
                    g_m4_probe_api_version =
                        (dfm_m4_env_api_version() == DFM_M4_API_METAL4 && dfm_m4_probe_mtl4_api(dev))
                            ? DFM_M4_API_METAL4
                            : DFM_M4_API_METAL3;
                    snprintf(g_m4_probe_reason, sizeof(g_m4_probe_reason), "ready");
                } else {
                    g_m4_probe_available = 0;
                    g_m4_probe_jit_ok = 0;
                    g_m4_probe_jit_lang = 0u;
                    g_m4_probe_metal41_ok = 0;
                    g_m4_probe_persistent_tg_128 = 0u;
                    g_m4_probe_api_version = 0u;
                    snprintf(
                        g_m4_probe_reason, sizeof(g_m4_probe_reason),
                        "newLibraryWithData failed: %s",
                        err != nil ? err.localizedDescription.UTF8String : "unknown"
                    );
                }
            }
        }
    }
}

void dfm_m4_global_info(const DfmM4Counters *counters, DfmM4Info *out_info) {
    if (!out_info) return;
    memset(out_info, 0, sizeof(*out_info));
    (void)pthread_once(&g_m4_probe_once, dfm_m4_run_global_probe);

    int disabled = dfm_m4_env_disabled();
    out_info->compiled = 1;
    out_info->available = g_m4_probe_available;
    out_info->enabled = (g_m4_probe_available && !disabled) ? 1 : 0;
    out_info->apple10_nax = g_m4_probe_apple10;
    out_info->context_ready = 0;
    out_info->fast_nax_ok = 0;
    out_info->staged_w4_ok = 0;
    out_info->prefill_nax_ok = 0;
    out_info->jit_ok = (g_m4_probe_jit_ok && !disabled) ? 1 : 0;
    out_info->jit_lang = g_m4_probe_jit_lang;
    out_info->bridge_abi = DFM_M4_BRIDGE_ABI;
    out_info->kernel_count = DFM_M4_KERNEL_COUNT;
    out_info->metallib_bytes = g_m4_probe_metallib_bytes;
    out_info->registry_id = g_m4_probe_registry_id;
    out_info->shader_validation = (uint8_t)(g_m4_probe_shader_validation ? 1u : 0u);
    out_info->api_version = (g_m4_probe_available && !disabled) ? g_m4_probe_api_version : 0u;
    out_info->apple11 = g_m4_probe_apple11;
    out_info->metal41_ok = (g_m4_probe_metal41_ok && !disabled) ? 1 : 0;
    out_info->persistent_tg_128 = (g_m4_probe_available && !disabled) ? g_m4_probe_persistent_tg_128 : 0u;
    out_info->gpu_core_count = g_m4_probe_gpu_core_count;
    if (counters != NULL) {
        out_info->exec_count = atomic_load_explicit(&counters->exec_count, memory_order_relaxed);
        out_info->fallback_count = atomic_load_explicit(&counters->fallback_count, memory_order_relaxed);
        out_info->dispatch_count = atomic_load_explicit(&counters->dispatch_count, memory_order_relaxed);
        out_info->cb_commit_count = atomic_load_explicit(&counters->cb_commit_count, memory_order_relaxed);
        out_info->queue_switch_count = atomic_load_explicit(&counters->queue_switch_count, memory_order_relaxed);
        out_info->gpu_time_ns = atomic_load_explicit(&counters->gpu_time_ns, memory_order_relaxed);
        out_info->host_encode_ns = atomic_load_explicit(&counters->host_encode_ns, memory_order_relaxed);
        out_info->jit_compile_count = atomic_load_explicit(&counters->jit_compile_count, memory_order_relaxed);
        out_info->jit_compile_error = atomic_load_explicit(&counters->jit_compile_error, memory_order_relaxed);
        out_info->jit_compile_ns = atomic_load_explicit(&counters->jit_compile_ns, memory_order_relaxed);
        out_info->jit_archive_hit = atomic_load_explicit(&counters->jit_archive_hit, memory_order_relaxed);
        out_info->jit_archive_miss = atomic_load_explicit(&counters->jit_archive_miss, memory_order_relaxed);
        out_info->jit_archive_store_fail = atomic_load_explicit(&counters->jit_archive_store_fail, memory_order_relaxed);
        out_info->jit_dispatch_count = atomic_load_explicit(&counters->jit_dispatch_count, memory_order_relaxed);
        out_info->jit_live_kernels = atomic_load_explicit(&counters->jit_live_kernels, memory_order_relaxed);
        out_info->concurrent_exec_count = atomic_load_explicit(&counters->concurrent_exec_count, memory_order_relaxed);
        out_info->concurrent_barrier_count = atomic_load_explicit(&counters->concurrent_barrier_count, memory_order_relaxed);
        out_info->residency_count = atomic_load_explicit(&counters->residency_count, memory_order_relaxed);
        out_info->residency_renewals = atomic_load_explicit(&counters->residency_renewals, memory_order_relaxed);
    }
    snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", g_m4_probe_dev_name);
    snprintf(out_info->gpu_arch, sizeof(out_info->gpu_arch), "%s", g_m4_probe_gpu_arch);
    snprintf(out_info->os_build, sizeof(out_info->os_build), "%s", g_m4_probe_os_build);
    if (disabled) {
        snprintf(out_info->reason, sizeof(out_info->reason), "disabled via DFM_METAL4=0");
    } else {
        snprintf(out_info->reason, sizeof(out_info->reason), "%s", g_m4_probe_reason);
    }
}

/*
 * One-time deterministic GPU known-answer self-test verifying cooperative-tensor
 * lane mapping across staged64 W4 NAX (bf16 & f16) and reg32 FlashPrefill
 * (D=64 & D=128, bf16 & f16) with non-repeating column patterns and tight
 * tolerances. Disables only the failing kernel family if a future GPU or
 * Metal toolchain alters lane layout.
 */
static void dfm_m4_run_lane_self_test(DfmM4Ctx *ctx, id<MTLDevice> dev) {
    int staged64_ok = 0;
    int reg32_fa_ok = 0;

    int can_run_staged =
        (ctx->max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16_INPLACE] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_F16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_QMM_W4_NAX_STAGED64_F16_INPLACE] >= 128u);
    int can_run_fa =
        (ctx->max_tg_threads[DFM_M4_K_FLASH_PREFILL_D64_BF16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_FLASH_PREFILL_D128_BF16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_FLASH_PREFILL_D64_F16] >= 128u &&
         ctx->max_tg_threads[DFM_M4_K_FLASH_PREFILL_D128_F16] >= 128u);

    @autoreleasepool {
        if (!can_run_staged && !can_run_fa) {
            goto disable_failed;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = (q != nil) ? [q commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = (cb != nil)
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial]
            : nil;
        if (enc == nil) {
            goto disable_failed;
        }

        __unsafe_unretained id<MTLBuffer> nbuf = (__bridge id<MTLBuffer>)ctx->null_buf;

        /* Self-test 1: staged64 W4 NAX (bf16 + f16, M=16, N=64, K=64, non-repeating columns) */
        const uint32_t st_M = 16u, st_N = 64u, st_K = 64u;
        id<MTLBuffer> bx_bf = nil, bw = nil, bs_bf = nil, bb_bf = nil, bo_bf = nil;
        id<MTLBuffer> bx_f16 = nil, bs_f16 = nil, bb_f16 = nil, bo_f16 = nil;
        if (can_run_staged) {
            bx_bf  = [dev newBufferWithLength:st_M * st_K * 2u options:MTLResourceStorageModeShared];
            bx_f16 = [dev newBufferWithLength:st_M * st_K * 2u options:MTLResourceStorageModeShared];
            bw     = [dev newBufferWithLength:st_N * (st_K / 8u) * 4u options:MTLResourceStorageModeShared];
            bs_bf  = [dev newBufferWithLength:st_N * 2u options:MTLResourceStorageModeShared];
            bb_bf  = [dev newBufferWithLength:st_N * 2u options:MTLResourceStorageModeShared];
            bo_bf  = [dev newBufferWithLength:st_M * st_N * 2u options:MTLResourceStorageModeShared];
            bs_f16 = [dev newBufferWithLength:st_N * 2u options:MTLResourceStorageModeShared];
            bb_f16 = [dev newBufferWithLength:st_N * 2u options:MTLResourceStorageModeShared];
            bo_f16 = [dev newBufferWithLength:st_M * st_N * 2u options:MTLResourceStorageModeShared];
            if (!bx_bf || !bx_f16 || !bw || !bs_bf || !bb_bf || !bo_bf ||
                !bs_f16 || !bb_f16 || !bo_f16) {
                can_run_staged = 0;
            }
        }

        /* Self-test 2: reg32 FlashPrefill D=64 & D=128 (bf16 + f16, S_q=16, S_kv=32) */
        const uint32_t fa_Sq = 16u, fa_Skv = 32u;
        const uint32_t fa_dims[2] = { 64u, 128u };
        id<MTLBuffer> fq_bf[2] = { nil, nil }, fk_bf[2] = { nil, nil }, fv_bf[2] = { nil, nil }, fo_bf[2] = { nil, nil };
        id<MTLBuffer> fq_f16[2] = { nil, nil }, fk_f16[2] = { nil, nil }, fv_f16[2] = { nil, nil }, fo_f16[2] = { nil, nil };
        if (can_run_fa) {
            for (int di = 0; di < 2; di++) {
                uint32_t D = fa_dims[di];
                fq_bf[di]  = [dev newBufferWithLength:fa_Sq * D * 2u options:MTLResourceStorageModeShared];
                fk_bf[di]  = [dev newBufferWithLength:fa_Skv * D * 2u options:MTLResourceStorageModeShared];
                fv_bf[di]  = [dev newBufferWithLength:fa_Skv * D * 2u options:MTLResourceStorageModeShared];
                fo_bf[di]  = [dev newBufferWithLength:fa_Sq * D * 2u options:MTLResourceStorageModeShared];
                fq_f16[di] = [dev newBufferWithLength:fa_Sq * D * 2u options:MTLResourceStorageModeShared];
                fk_f16[di] = [dev newBufferWithLength:fa_Skv * D * 2u options:MTLResourceStorageModeShared];
                fv_f16[di] = [dev newBufferWithLength:fa_Skv * D * 2u options:MTLResourceStorageModeShared];
                fo_f16[di] = [dev newBufferWithLength:fa_Sq * D * 2u options:MTLResourceStorageModeShared];
                if (!fq_bf[di] || !fk_bf[di] || !fv_bf[di] || !fo_bf[di] ||
                    !fq_f16[di] || !fk_f16[di] || !fv_f16[di] || !fo_f16[di]) {
                    can_run_fa = 0;
                    break;
                }
            }
        }

        if (!can_run_staged && !can_run_fa) {
            [enc endEncoding];
            goto disable_failed;
        }

        if (can_run_staged) {
            uint16_t *xp_bf = (uint16_t *)[bx_bf contents];
            uint16_t *xp_f16 = (uint16_t *)[bx_f16 contents];
            uint32_t *wp = (uint32_t *)[bw contents];
            uint16_t *sp_bf = (uint16_t *)[bs_bf contents];
            uint16_t *bp_bf = (uint16_t *)[bb_bf contents];
            uint16_t *sp_f16 = (uint16_t *)[bs_f16 contents];
            uint16_t *bp_f16 = (uint16_t *)[bb_f16 contents];
            memset([bo_bf contents], 0, st_M * st_N * 2u);
            memset([bo_f16 contents], 0, st_M * st_N * 2u);

            for (uint32_t m = 0; m < st_M; m++) {
                for (uint32_t k = 0; k < st_K; k++) {
                    int v = (int)((m * 11u + k * 5u + (m >> 3)) % 13u) - 6;
                    float fv_val = (float)v * 0.125f;
                    xp_bf[m * st_K + k] = dfm_f32_to_bf16(fv_val);
                    xp_f16[m * st_K + k] = dfm_f32_to_f16(fv_val);
                }
            }
            for (uint32_t n = 0; n < st_N; n++) {
                float sc_val = 0.125f + 0.0078125f * (float)((n * 11u + 3u) % 37u);
                float bi_val = -1.5f + 0.03125f * (float)n;
                sp_bf[n] = dfm_f32_to_bf16(sc_val);
                bp_bf[n] = dfm_f32_to_bf16(bi_val);
                sp_f16[n] = dfm_f32_to_f16(sc_val);
                bp_f16[n] = dfm_f32_to_f16(bi_val);
                for (uint32_t w = 0; w < st_K / 8u; w++) {
                    uint32_t pack = 0;
                    for (uint32_t j = 0; j < 8u; j++) {
                        uint32_t k = w * 8u + j;
                        uint32_t nib = (n * 13u + k * 7u + (n >> 4) * 3u + 1u) % 15u;
                        pack |= (nib << (j * 4u));
                    }
                    wp[n * (st_K / 8u) + w] = pack;
                }
            }

            M4QmmParams qp_st = { st_M, st_N, st_K, 64u, 1u, 0u, 0u, 0u };
            __unsafe_unretained id<MTLComputePipelineState> pso_st_bf =
                (__bridge id<MTLComputePipelineState>)ctx->psos[DFM_M4_K_QMM_W4_NAX_STAGED64_BF16];
            [enc setComputePipelineState:pso_st_bf];
            [enc setBuffer:bx_bf offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bs_bf offset:0 atIndex:2];
            [enc setBuffer:bb_bf offset:0 atIndex:3];
            [enc setBuffer:nbuf offset:0 atIndex:4];
            [enc setBuffer:bo_bf offset:0 atIndex:5];
            [enc setBytes:&qp_st length:sizeof(qp_st) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            __unsafe_unretained id<MTLComputePipelineState> pso_st_f16 =
                (__bridge id<MTLComputePipelineState>)ctx->psos[DFM_M4_K_QMM_W4_NAX_STAGED64_F16];
            [enc setComputePipelineState:pso_st_f16];
            [enc setBuffer:bx_f16 offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bs_f16 offset:0 atIndex:2];
            [enc setBuffer:bb_f16 offset:0 atIndex:3];
            [enc setBuffer:nbuf offset:0 atIndex:4];
            [enc setBuffer:bo_f16 offset:0 atIndex:5];
            [enc setBytes:&qp_st length:sizeof(qp_st) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }

        if (can_run_fa) {
            float fa_scale = 0.375f;
            uint32_t fa_scale_bits = 0;
            memcpy(&fa_scale_bits, &fa_scale, sizeof(fa_scale_bits));
            M4FlashPrefillParams fp_st = { 1u, 1u, 1u, fa_Sq, fa_Skv, fa_scale_bits, 0u, 0u };
            const uint32_t bf_kids[2] = { DFM_M4_K_FLASH_PREFILL_D64_BF16, DFM_M4_K_FLASH_PREFILL_D128_BF16 };
            const uint32_t f16_kids[2] = { DFM_M4_K_FLASH_PREFILL_D64_F16, DFM_M4_K_FLASH_PREFILL_D128_F16 };

            for (int di = 0; di < 2; di++) {
                uint32_t D = fa_dims[di];
                uint16_t *qp_bf = (uint16_t *)[fq_bf[di] contents];
                uint16_t *kp_bf = (uint16_t *)[fk_bf[di] contents];
                uint16_t *vp_bf = (uint16_t *)[fv_bf[di] contents];
                uint16_t *qp_f16 = (uint16_t *)[fq_f16[di] contents];
                uint16_t *kp_f16 = (uint16_t *)[fk_f16[di] contents];
                uint16_t *vp_f16 = (uint16_t *)[fv_f16[di] contents];
                memset(qp_bf, 0, fa_Sq * D * 2u);
                memset(kp_bf, 0, fa_Skv * D * 2u);
                memset([fo_bf[di] contents], 0, fa_Sq * D * 2u);
                memset(qp_f16, 0, fa_Sq * D * 2u);
                memset(kp_f16, 0, fa_Skv * D * 2u);
                memset([fo_f16[di] contents], 0, fa_Sq * D * 2u);

                for (uint32_t r = 0; r < fa_Sq; r++) {
                    uint32_t ks = (r * 5u + 3u) % fa_Skv;
                    qp_bf[r * D + ks] = dfm_f32_to_bf16(8.0f);
                    qp_f16[r * D + ks] = dfm_f32_to_f16(8.0f);
                }
                for (uint32_t k = 0; k < fa_Skv; k++) {
                    kp_bf[k * D + k] = dfm_f32_to_bf16(8.0f);
                    kp_f16[k * D + k] = dfm_f32_to_f16(8.0f);
                    for (uint32_t d = 0; d < D; d++) {
                        /* Exact multiples of 0.25 in [-8.0, 7.5], prime-strided across (k, d). */
                        float v_exact = -8.0f + 0.25f * (float)((k * 17u + d * 29u + 7u) % 63u);
                        vp_bf[k * D + d] = dfm_f32_to_bf16(v_exact);
                        vp_f16[k * D + d] = dfm_f32_to_f16(v_exact);
                    }
                }

                __unsafe_unretained id<MTLComputePipelineState> pso_bf =
                    (__bridge id<MTLComputePipelineState>)ctx->psos[bf_kids[di]];
                [enc setComputePipelineState:pso_bf];
                [enc setBuffer:fq_bf[di] offset:0 atIndex:0];
                [enc setBuffer:fk_bf[di] offset:0 atIndex:1];
                [enc setBuffer:fv_bf[di] offset:0 atIndex:2];
                [enc setBuffer:nbuf offset:0 atIndex:3];
                [enc setBuffer:fo_bf[di] offset:0 atIndex:4];
                [enc setBytes:&fp_st length:sizeof(fp_st) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                __unsafe_unretained id<MTLComputePipelineState> pso_f16 =
                    (__bridge id<MTLComputePipelineState>)ctx->psos[f16_kids[di]];
                [enc setComputePipelineState:pso_f16];
                [enc setBuffer:fq_f16[di] offset:0 atIndex:0];
                [enc setBuffer:fk_f16[di] offset:0 atIndex:1];
                [enc setBuffer:fv_f16[di] offset:0 atIndex:2];
                [enc setBuffer:nbuf offset:0 atIndex:3];
                [enc setBuffer:fo_f16[di] offset:0 atIndex:4];
                [enc setBytes:&fp_st length:sizeof(fp_st) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] == MTLCommandBufferStatusCompleted) {
            if (can_run_staged) {
                const uint16_t *xp_bf = (const uint16_t *)[bx_bf contents];
                const uint16_t *sp_bf = (const uint16_t *)[bs_bf contents];
                const uint16_t *bp_bf = (const uint16_t *)[bb_bf contents];
                const uint16_t *op_bf = (const uint16_t *)[bo_bf contents];
                const uint16_t *xp_f16 = (const uint16_t *)[bx_f16 contents];
                const uint16_t *sp_f16 = (const uint16_t *)[bs_f16 contents];
                const uint16_t *bp_f16 = (const uint16_t *)[bb_f16 contents];
                const uint16_t *op_f16 = (const uint16_t *)[bo_f16 contents];
                staged64_ok = 1;
                for (uint32_t m = 0; m < st_M && staged64_ok; m++) {
                    for (uint32_t n = 0; n < st_N; n++) {
                        float sc_b = dfm_bf16_to_f32(sp_bf[n]);
                        float bi_b = dfm_bf16_to_f32(bp_bf[n]);
                        float sc_h = dfm_f16_to_f32(sp_f16[n]);
                        float bi_h = dfm_f16_to_f32(bp_f16[n]);
                        float acc_b = 0.0f, acc_h = 0.0f;
                        for (uint32_t k = 0; k < st_K; k++) {
                            uint32_t nib = (n * 13u + k * 7u + (n >> 4) * 3u + 1u) % 15u;
                            float wv_b = dfm_bf16_to_f32(dfm_f32_to_bf16((float)nib * sc_b + bi_b));
                            float wv_h = dfm_f16_to_f32(dfm_f32_to_f16((float)nib * sc_h + bi_h));
                            acc_b += dfm_bf16_to_f32(xp_bf[m * st_K + k]) * wv_b;
                            acc_h += dfm_f16_to_f32(xp_f16[m * st_K + k]) * wv_h;
                        }
                        float got_b = dfm_bf16_to_f32(op_bf[m * st_N + n]);
                        float got_h = dfm_f16_to_f32(op_f16[m * st_N + n]);
                        float tol_b = fmaxf(0.0625f, fabsf(acc_b) * 0.01f);
                        float tol_h = fmaxf(0.015625f, fabsf(acc_h) * 0.002f);
                        if (!isfinite(got_b) || fabsf(got_b - acc_b) > tol_b ||
                            !isfinite(got_h) || fabsf(got_h - acc_h) > tol_h) {
                            staged64_ok = 0;
                            break;
                        }
                    }
                }
            }

            if (can_run_fa) {
                reg32_fa_ok = 1;
                for (int di = 0; di < 2 && reg32_fa_ok; di++) {
                    uint32_t D = fa_dims[di];
                    const uint16_t *vp_bf = (const uint16_t *)[fv_bf[di] contents];
                    const uint16_t *fop_bf = (const uint16_t *)[fo_bf[di] contents];
                    const uint16_t *vp_f16 = (const uint16_t *)[fv_f16[di] contents];
                    const uint16_t *fop_f16 = (const uint16_t *)[fo_f16[di] contents];
                    for (uint32_t r = 0; r < fa_Sq && reg32_fa_ok; r++) {
                        uint32_t ks = (r * 5u + 3u) % fa_Skv;
                        for (uint32_t d = 0; d < D; d++) {
                            float want_b = dfm_bf16_to_f32(vp_bf[ks * D + d]);
                            float got_b = dfm_bf16_to_f32(fop_bf[r * D + d]);
                            float want_h = dfm_f16_to_f32(vp_f16[ks * D + d]);
                            float got_h = dfm_f16_to_f32(fop_f16[r * D + d]);
                            if (!isfinite(got_b) || fabsf(got_b - want_b) > 0.01f ||
                                !isfinite(got_h) || fabsf(got_h - want_h) > 0.01f) {
                                reg32_fa_ok = 0;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

disable_failed:
    if (!staged64_ok) {
        for (uint32_t k = DFM_M4_K_QMM_W4_NAX_STAGED64_BF16;
             k <= DFM_M4_K_QMM_W4_NAX_STAGED64_F16_INPLACE;
             k++) {
            if (ctx->psos[k] != NULL) {
                CFRelease(ctx->psos[k]);
                ctx->psos[k] = NULL;
            }
        }
        for (uint32_t k = DFM_M4_K_QMM_W4_NAX_STAGED64_PART_BF16;
             k <= DFM_M4_K_QMM_W4_NAX_STAGED64_PART_F16;
             k++) {
            if (ctx->psos[k] != NULL) {
                CFRelease(ctx->psos[k]);
                ctx->psos[k] = NULL;
            }
        }
        for (uint32_t k = DFM_M4_K_GATHER_QMM_W4G64_EXPERT_BF16;
             k <= DFM_M4_K_GATHER_QMM_W4G64_EXPERT_F16;
             k++) {
            if (ctx->psos[k] != NULL) {
                CFRelease(ctx->psos[k]);
                ctx->psos[k] = NULL;
            }
        }
    }
    if (!reg32_fa_ok) {
        for (uint32_t k = DFM_M4_K_FLASH_PREFILL_D64_BF16;
             k <= DFM_M4_K_FLASH_PREFILL_D128_F16;
             k++) {
            if (ctx->psos[k] != NULL) {
                CFRelease(ctx->psos[k]);
                ctx->psos[k] = NULL;
            }
        }
        for (uint32_t k = DFM_M4_K_FLASH_PREFILL_D256_BF16;
             k <= DFM_M4_K_FLASH_PREFILL_D256_F16;
             k++) {
            if (ctx->psos[k] != NULL) {
                CFRelease(ctx->psos[k]);
                ctx->psos[k] = NULL;
            }
        }
    }
    ctx->staged_w4_ok = staged64_ok;
    ctx->prefill_nax_ok = reg32_fa_ok;
    ctx->fast_nax_ok = (staged64_ok && reg32_fa_ok) ? 1 : 0;
}

DfmM4Ctx *dfm_m4_ctx_create(
    const char *expected_device_name,
    DfmM4Counters *counters,
    char *err_reason,
    size_t err_reason_cap
) {
    if (err_reason && err_reason_cap > 0) err_reason[0] = '\0';
    @autoreleasepool {
        if (dfm_m4_env_disabled()) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "disabled via DFM_METAL4=0");
            }
            return NULL;
        }
        id<MTLDevice> dev = nil;
        int apple10 = 0;
        uint64_t lib_bytes = 0;
        char reason[128] = {0};
        if (!dfm_m4_probe_device_caps(expected_device_name, &dev, reason, sizeof(reason), &apple10, &lib_bytes) ||
            dev == nil) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "%s", reason);
            }
            return NULL;
        }
        const char *dev_name_c = (dev.name != nil) ? dev.name.UTF8String : "";
        unsigned long lib_sz = 0;
        const uint8_t *lib_ptr = dfm_m4_find_embedded_metallib(&lib_sz);
        if (lib_ptr == NULL || lib_sz == 0) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "embedded metallib missing");
            }
            return NULL;
        }
        dispatch_data_t data = dispatch_data_create(
            lib_ptr, (size_t)lib_sz, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT
        );
        if (data == nil) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "dispatch_data_create failed");
            }
            return NULL;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithData:data error:&err];
        if (lib == nil) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "newLibraryWithData failed: %s",
                         err != nil ? err.localizedDescription.UTF8String : "unknown");
            }
            return NULL;
        }
        id<MTLBuffer> null_buf = [dev newBufferWithLength:DFM_M4_NULL_BUF_BYTES
                                                  options:MTLResourceStorageModeShared];
        if (null_buf == nil) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "null scratch buffer allocation failed");
            }
            return NULL;
        }
        memset([null_buf contents], 0, DFM_M4_NULL_BUF_BYTES);
        id<MTLBuffer> prefault_sink = [dev newBufferWithLength:16384u
                                                       options:MTLResourceStorageModeShared];
        if (prefault_sink == nil) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "prefault sink buffer allocation failed");
            }
            return NULL;
        }
        memset([prefault_sink contents], 0, 16384u);

        DfmM4Ctx *ctx = (DfmM4Ctx *)calloc(1, sizeof(DfmM4Ctx));
        if (!ctx) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap, "out of memory");
            }
            return NULL;
        }
        ctx->device = (void *)CFBridgingRetain(dev);
        ctx->library = (void *)CFBridgingRetain(lib);
        ctx->null_buf = (void *)CFBridgingRetain(null_buf);
        ctx->null_gpu_addr = (uint64_t)[null_buf gpuAddress];
        ctx->prefault_sink = (void *)CFBridgingRetain(prefault_sink);
        ctx->prefault_sink_gpu_addr = (uint64_t)[prefault_sink gpuAddress];
        ctx->metallib_bytes = (uint64_t)lib_sz;
        ctx->counters = counters;
        ctx->jit_ok = 1;
        ctx->jit_lang = dfm_m4_detect_jit_lang();
        ctx->apple11 = [dev supportsFamily:DFM_M4_APPLE11_FAMILY] ? 1 : 0;
        ctx->gpu_core_count = dfm_m4_read_gpu_core_count(dev);
        id<MTLLibrary> lib41 = nil;
        ctx->metal41_ok = dfm_m4_load_metallib41(dev, ctx->jit_lang, &lib41);
        if (lib41 != nil) {
            ctx->library41 = (void *)CFBridgingRetain(lib41);
        }
        ctx->persistent_tg_128 = 0u;
        ctx->api_version =
            (dfm_m4_env_api_version() == DFM_M4_API_METAL4 && dfm_m4_probe_mtl4_api(dev))
                ? DFM_M4_API_METAL4
                : DFM_M4_API_METAL3;
        ctx->shader_validation = dfm_m4_detect_shader_validation(dev);
        ctx->verify_readonly = dfm_m4_env_verify_readonly();
        ctx->registry_id = dev.registryID;
        snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", dev_name_c);
        dfm_m4_read_gpu_arch(dev, ctx->gpu_arch, sizeof(ctx->gpu_arch));
        dfm_m4_read_os_build(ctx->os_build, sizeof(ctx->os_build));

        NSArray<NSString *> *libFnNames = [lib functionNames];
        if (libFnNames == nil || [libFnNames count] != DFM_M4_BASE_KERNEL_COUNT) {
            if (err_reason && err_reason_cap > 0) {
                snprintf(err_reason, err_reason_cap,
                         "shader library kernel count mismatch: got %lu expected %u",
                         (unsigned long)(libFnNames != nil ? [libFnNames count] : 0u),
                         (unsigned)DFM_M4_BASE_KERNEL_COUNT);
            }
            dfm_m4_ctx_destroy(ctx);
            return NULL;
        }

        for (uint32_t i = 0; i < DFM_M4_KERNEL_COUNT; i++) {
            if (i >= DFM_M4_M41_KERNEL_BASE && i < DFM_M4_M41_KERNEL_END) {
                continue;
            }
            NSString *fnName = [NSString stringWithUTF8String:kKernelNames[i]];
            id<MTLFunction> fn = (fnName != nil) ? [lib newFunctionWithName:fnName] : nil;
            if (fn == nil) {
                if (err_reason && err_reason_cap > 0) {
                    snprintf(err_reason, err_reason_cap, "missing shader function: %s", kKernelNames[i]);
                }
                dfm_m4_ctx_destroy(ctx);
                return NULL;
            }
            NSError *psoErr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&psoErr];
            if (pso == nil) {
                if (err_reason && err_reason_cap > 0) {
                    snprintf(err_reason, err_reason_cap, "pipeline creation failed (%s): %s",
                             kKernelNames[i],
                             psoErr != nil ? psoErr.localizedDescription.UTF8String : "unknown");
                }
                dfm_m4_ctx_destroy(ctx);
                return NULL;
            }
            NSUInteger static_tg_mem = [pso staticThreadgroupMemoryLength];
            if (!ctx->shader_validation &&
                (static_tg_mem > 32768u || static_tg_mem > [dev maxThreadgroupMemoryLength])) {
                if (err_reason && err_reason_cap > 0) {
                    snprintf(err_reason, err_reason_cap,
                             "static threadgroup memory exceeds limit (%s): %lu bytes",
                             kKernelNames[i],
                             (unsigned long)static_tg_mem);
                }
                dfm_m4_ctx_destroy(ctx);
                return NULL;
            }
            ctx->psos[i] = (void *)CFBridgingRetain(pso);
            NSUInteger max_t = [pso maxTotalThreadsPerThreadgroup];
            ctx->max_tg_threads[i] = (max_t > 1024u) ? 1024u : (uint32_t)max_t;
        }

        /* Optional Metal 4.1 shader library (__DATA,__dfm_m41lib, kernels 290..318). */
        if (ctx->metal41_ok && lib41 != nil && DFM_M4_M41_KERNEL_COUNT > 0u) {
#if defined(__MAC_27_0)
            if (@available(macOS 27.0, *)) {
                int all_m41_ok = 1;
                for (uint32_t i = DFM_M4_M41_KERNEL_BASE; i < DFM_M4_M41_KERNEL_END; i++) {
                    NSString *fnName = [NSString stringWithUTF8String:kKernelNames[i]];
                    id<MTLFunction> fn = (fnName != nil) ? [lib41 newFunctionWithName:fnName] : nil;
                    if (fn == nil) {
                        all_m41_ok = 0;
                        break;
                    }
                    NSError *psoErr = nil;
                    id<MTLComputePipelineState> pso = nil;
                    if (i == DFM_M4_K_GEMM_FP8_E4M3_NT_PERSIST) {
                        MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
                        cpd.computeFunction = fn;
                        cpd.optimizeForPersistentKernel = YES;
                        cpd.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel;
                        cpd.contentionRelief = MTLContentionReliefNone;
                        pso = [dev newComputePipelineStateWithDescriptor:cpd
                                                                 options:0
                                                              reflection:nil
                                                                   error:&psoErr];
                    } else {
                        pso = [dev newComputePipelineStateWithFunction:fn error:&psoErr];
                    }
                    if (pso == nil) {
                        all_m41_ok = 0;
                        break;
                    }
                    NSUInteger static_tg_mem = [pso staticThreadgroupMemoryLength];
                    if (!ctx->shader_validation &&
                        (static_tg_mem > 32768u || static_tg_mem > [dev maxThreadgroupMemoryLength])) {
                        all_m41_ok = 0;
                        break;
                    }
                    ctx->psos[i] = (void *)CFBridgingRetain(pso);
                    NSUInteger max_t = [pso maxTotalThreadsPerThreadgroup];
                    ctx->max_tg_threads[i] = (max_t > 1024u) ? 1024u : (uint32_t)max_t;
                    if (i == DFM_M4_K_GEMM_FP8_E4M3_NT_PERSIST) {
                        NSUInteger rec = [pso recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        ctx->persistent_tg_128 = (rec > (NSUInteger)UINT32_MAX) ? UINT32_MAX : (uint32_t)rec;
                    }
                }
                if (!all_m41_ok) {
                    for (uint32_t i = DFM_M4_M41_KERNEL_BASE; i < DFM_M4_M41_KERNEL_END; i++) {
                        if (ctx->psos[i] != NULL) {
                            CFRelease(ctx->psos[i]);
                            ctx->psos[i] = NULL;
                        }
                        ctx->max_tg_threads[i] = 0u;
                    }
                    ctx->metal41_ok = 0;
                    ctx->persistent_tg_128 = dfm_m4_probe_persistent_tg_128(dev, lib, nil);
                }
            } else {
                ctx->metal41_ok = 0;
                ctx->persistent_tg_128 = 0u;
            }
#else
            ctx->metal41_ok = 0;
            ctx->persistent_tg_128 = 0u;
#endif
        } else if (DFM_M4_M41_KERNEL_COUNT > 0u) {
            ctx->metal41_ok = 0;
            ctx->persistent_tg_128 = dfm_m4_probe_persistent_tg_128(dev, lib, nil);
        }

        dfm_m4_run_lane_self_test(ctx, dev);
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = 256u;
            NSError *rerr = nil;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset != nil) {
                DfmM4Residency *res = (DfmM4Residency *)calloc(1, sizeof(DfmM4Residency));
                if (res != NULL) {
                    if (pthread_mutex_init(&res->lock, NULL) == 0) {
                        [rset requestResidency];
                        res->set = (void *)CFBridgingRetain(rset);
                        atomic_init(&res->dirty, 0);
                        atomic_init(&res->count, 0u);
                        atomic_init(&res->bytes, 0u);
                        atomic_init(&res->cap_bytes, 0u);
                        atomic_init(&res->overflow_count, 0u);
                        atomic_init(&res->last_renew_ns, clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
                        ctx->residency = res;
                        if (ctx->counters) {
                            atomic_store_explicit(&ctx->counters->residency_count, 0u, memory_order_relaxed);
                        }
                    } else {
                        free(res);
                    }
                }
            }
        }
        if (err_reason && err_reason_cap > 0) {
            const char *st_msg = "ready";
            if (!ctx->staged_w4_ok && !ctx->prefill_nax_ok) {
                st_msg = "ready (generic NAX fallback)";
            } else if (!ctx->staged_w4_ok) {
                st_msg = "ready (staged W4 disabled)";
            } else if (!ctx->prefill_nax_ok) {
                st_msg = "ready (prefill NAX disabled)";
            }
            snprintf(err_reason, err_reason_cap, "%s", st_msg);
        }
        return ctx;
    }
}

int dfm_m4_ctx_fast_nax_ok(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->fast_nax_ok : 0;
}

int dfm_m4_ctx_staged_w4_ok(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->staged_w4_ok : 0;
}

int dfm_m4_ctx_prefill_nax_ok(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->prefill_nax_ok : 0;
}

int dfm_m4_ctx_jit_ok(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->jit_ok : 0;
}

uint32_t dfm_m4_ctx_jit_lang(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->jit_lang : 0u;
}

int dfm_m4_ctx_shader_validation(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->shader_validation : 0;
}

uint32_t dfm_m4_ctx_api_version(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->api_version : 0u;
}

int dfm_m4_ctx_apple11(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->apple11 : 0;
}

int dfm_m4_ctx_metal41_ok(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->metal41_ok : 0;
}

uint32_t dfm_m4_ctx_persistent_tg_128(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->persistent_tg_128 : 0u;
}

uint32_t dfm_m4_ctx_gpu_core_count(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->gpu_core_count : 0u;
}

void dfm_m4_ctx_identity(
    const DfmM4Ctx *ctx,
    uint64_t *out_registry_id,
    char *out_device_name,
    size_t device_name_cap,
    char *out_gpu_arch,
    size_t gpu_arch_cap,
    char *out_os_build,
    size_t os_build_cap
) {
    if (out_registry_id) *out_registry_id = (ctx != NULL) ? ctx->registry_id : 0u;
    if (out_device_name && device_name_cap > 0) {
        snprintf(out_device_name, device_name_cap, "%s", (ctx != NULL) ? ctx->device_name : "");
    }
    if (out_gpu_arch && gpu_arch_cap > 0) {
        snprintf(out_gpu_arch, gpu_arch_cap, "%s", (ctx != NULL) ? ctx->gpu_arch : "");
    }
    if (out_os_build && os_build_cap > 0) {
        snprintf(out_os_build, os_build_cap, "%s", (ctx != NULL) ? ctx->os_build : "");
    }
}

const void *dfm_m4_ctx_device_ptr(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? ctx->device : NULL;
}

void dfm_m4_jit_release(void *pso) {
    if (pso == NULL) return;
    @autoreleasepool {
        CFRelease(pso);
    }
}

int32_t dfm_m4_jit_compile(
    DfmM4Ctx *ctx,
    const char *src,
    size_t src_len,
    const char *entry,
    const char *entry_inplace,
    const DfmM4JitKernelDesc *desc,
    const char *archive_read_path,
    const char *archive_write_path,
    const char *archive_tmp_path,
    void **out_pso,
    void **out_pso_inplace,
    DfmM4JitCompileInfo *out_info,
    char *err,
    size_t err_cap
) {
    if (out_pso) *out_pso = NULL;
    if (out_pso_inplace) *out_pso_inplace = NULL;
    if (out_info) memset(out_info, 0, sizeof(*out_info));
    if (err && err_cap > 0) err[0] = '\0';

    if (!ctx || !ctx->device || !ctx->jit_ok) {
        if (err && err_cap > 0) snprintf(err, err_cap, "Metal 4 context unavailable");
        return DFM_M4_E_UNSUPPORTED;
    }
    if (!src || src_len == 0 || !entry || entry[0] == '\0' || !desc || !out_pso) {
        if (err && err_cap > 0) snprintf(err, err_cap, "invalid JIT compile arguments");
        return DFM_M4_E_BOUNDS;
    }
    if (dfm_m4_jit_desc_audit(desc) != DFM_M4_OK) {
        if (err && err_cap > 0) snprintf(err, err_cap, "invalid kernel descriptor");
        return DFM_M4_E_BOUNDS;
    }
    int has_inplace = (entry_inplace != NULL && entry_inplace[0] != '\0');
    if (has_inplace) {
        if (!out_pso_inplace || out_pso_inplace == out_pso ||
            desc->alias_a == 0xFFu || desc->alias_b == 0xFFu) {
            if (err && err_cap > 0) {
                snprintf(err, err_cap, "in-place entry requires distinct output and alias pair in descriptor");
            }
            return DFM_M4_E_BOUNDS;
        }
    }
    if (archive_tmp_path != NULL && archive_tmp_path[0] != '\0') {
        if ((archive_write_path != NULL && archive_write_path[0] != '\0' &&
             strcmp(archive_write_path, archive_tmp_path) == 0) ||
            (archive_read_path != NULL && archive_read_path[0] != '\0' &&
             strcmp(archive_read_path, archive_tmp_path) == 0)) {
            if (err && err_cap > 0) {
                snprintf(err, err_cap, "archive_tmp_path must differ from archive path");
            }
            return DFM_M4_E_BOUNDS;
        }
    }

    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);

            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            uint32_t lang_ver = 400u;
#if defined(__MAC_27_0)
            if (@available(macOS 27.0, *)) {
                opts.languageVersion = MTLLanguageVersion4_1;
                lang_ver = 410u;
            } else
#endif
            {
                opts.languageVersion = MTLLanguageVersion4_0;
                lang_ver = 400u;
            }
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            opts.libraryType = MTLLibraryTypeExecutable;
            opts.optimizationLevel = MTLLibraryOptimizationLevelDefault;
            opts.preserveInvariance = NO;
            opts.enableLogging = NO;
            opts.maxTotalThreadsPerThreadgroup = (NSUInteger)desc->tg_max;

            NSString *ns_src = [[NSString alloc] initWithBytes:src
                                                        length:src_len
                                                      encoding:NSUTF8StringEncoding];
            if (ns_src == nil) {
                if (ctx->counters) {
                    atomic_fetch_add_explicit(&ctx->counters->jit_compile_error, 1, memory_order_relaxed);
                }
                if (err && err_cap > 0) snprintf(err, err_cap, "MSL source is not valid UTF-8");
                return DFM_M4_E_ENCODE;
            }

            __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
            NSError *ns_err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:&ns_err];
            uint64_t t_lib = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (lib == nil) {
                if (ctx->counters) {
                    atomic_fetch_add_explicit(&ctx->counters->jit_compile_error, 1, memory_order_relaxed);
                }
                if (err && err_cap > 0) {
                    snprintf(err, err_cap, "MSL compile failed: %s",
                             ns_err != nil ? ns_err.localizedDescription.UTF8String : "unknown");
                }
                int is_perm = (ns_err != nil &&
                               [ns_err.domain isEqualToString:MTLLibraryErrorDomain] &&
                               (ns_err.code == MTLLibraryErrorCompileFailure ||
                                ns_err.code == MTLLibraryErrorUnsupported));
                return is_perm ? DFM_M4_E_ENCODE : DFM_M4_E_GPU;
            }

            NSString *ns_entry = [NSString stringWithUTF8String:entry];
            id<MTLFunction> fn = (ns_entry != nil) ? [lib newFunctionWithName:ns_entry] : nil;
            if (fn == nil) {
                if (ctx->counters) {
                    atomic_fetch_add_explicit(&ctx->counters->jit_compile_error, 1, memory_order_relaxed);
                }
                if (err && err_cap > 0) snprintf(err, err_cap, "missing MSL entry function: %s", entry);
                return DFM_M4_E_ENCODE;
            }

            id<MTLFunction> fn_ip = nil;
            if (has_inplace) {
                NSString *ns_entry_ip = [NSString stringWithUTF8String:entry_inplace];
                fn_ip = (ns_entry_ip != nil) ? [lib newFunctionWithName:ns_entry_ip] : nil;
                if (fn_ip == nil) {
                    if (ctx->counters) {
                        atomic_fetch_add_explicit(&ctx->counters->jit_compile_error, 1, memory_order_relaxed);
                    }
                    if (err && err_cap > 0) {
                        snprintf(err, err_cap, "missing MSL in-place entry function: %s", entry_inplace);
                    }
                    return DFM_M4_E_ENCODE;
                }
            }

            MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
            cpd.computeFunction = fn;
            cpd.maxTotalThreadsPerThreadgroup = (NSUInteger)desc->tg_max;
            cpd.threadGroupSizeIsMultipleOfThreadExecutionWidth = (desc->tg_multiple == 32u) ? YES : NO;

            MTLComputePipelineDescriptor *cpd_ip = nil;
            if (has_inplace) {
                cpd_ip = [[MTLComputePipelineDescriptor alloc] init];
                cpd_ip.computeFunction = fn_ip;
                cpd_ip.maxTotalThreadsPerThreadgroup = (NSUInteger)desc->tg_max;
                cpd_ip.threadGroupSizeIsMultipleOfThreadExecutionWidth =
                    (desc->tg_multiple == 32u) ? YES : NO;
            }

            /* MTLGPUDebugDevice crashes inside newBinaryArchiveWithDescriptor: on normal archives. */
            int try_read_archive = (!ctx->shader_validation &&
                                    archive_read_path != NULL && archive_read_path[0] != '\0');
            int can_store = (!ctx->shader_validation &&
                             archive_write_path != NULL && archive_write_path[0] != '\0' &&
                             archive_tmp_path != NULL && archive_tmp_path[0] != '\0');
            int use_archive = (try_read_archive || can_store);
            uint32_t archive_status = 0u;
            id<MTLComputePipelineState> pso = nil;
            id<MTLComputePipelineState> pso_ip = nil;
            id<MTLBinaryArchive> out_ba = nil;
            BOOL added = NO;

            if (try_read_archive) {
                struct stat st;
                if (stat(archive_read_path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
                    access(archive_read_path, R_OK) == 0) {
                    NSString *arch_ns = [NSString stringWithUTF8String:archive_read_path];
                    NSURL *arch_url = (arch_ns != nil) ? [NSURL fileURLWithPath:arch_ns] : nil;
                    if (arch_url != nil) {
                        MTLBinaryArchiveDescriptor *bad = [[MTLBinaryArchiveDescriptor alloc] init];
                        bad.url = arch_url;
                        NSError *arch_err = nil;
                        id<MTLBinaryArchive> ba = [dev newBinaryArchiveWithDescriptor:bad error:&arch_err];
                        if (ba != nil) {
                            NSArray<id<MTLBinaryArchive>> *ba_arr = [NSArray arrayWithObject:ba];
                            cpd.binaryArchives = ba_arr;
                            NSError *hit_err = nil;
                            id<MTLComputePipelineState> hit_pso =
                                [dev newComputePipelineStateWithDescriptor:cpd
                                                                   options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                reflection:nil
                                                                     error:&hit_err];
                            if (hit_pso != nil) {
                                if (!has_inplace) {
                                    pso = hit_pso;
                                    archive_status = 1u;
                                } else {
                                    cpd_ip.binaryArchives = ba_arr;
                                    NSError *hit_ip_err = nil;
                                    id<MTLComputePipelineState> hit_pso_ip =
                                        [dev newComputePipelineStateWithDescriptor:cpd_ip
                                                                           options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                        reflection:nil
                                                                             error:&hit_ip_err];
                                    if (hit_pso_ip != nil) {
                                        pso = hit_pso;
                                        pso_ip = hit_pso_ip;
                                        archive_status = 1u;
                                    }
                                }
                            }
                            cpd.binaryArchives = nil;
                            if (cpd_ip != nil) cpd_ip.binaryArchives = nil;
                        }
                    }
                }
            }

            if (pso == nil) {
                if (use_archive && ctx->counters) {
                    atomic_fetch_add_explicit(&ctx->counters->jit_archive_miss, 1, memory_order_relaxed);
                }
                NSError *pso_err = nil;
                if (can_store) {
                    MTLBinaryArchiveDescriptor *empty_bad = [[MTLBinaryArchiveDescriptor alloc] init];
                    empty_bad.url = nil;
                    NSError *ba_err = nil;
                    out_ba = [dev newBinaryArchiveWithDescriptor:empty_bad error:&ba_err];
                    if (out_ba != nil) {
                        added = [out_ba addComputePipelineFunctionsWithDescriptor:cpd error:&ba_err];
                        if (added && has_inplace) {
                            added = [out_ba addComputePipelineFunctionsWithDescriptor:cpd_ip error:&ba_err];
                        }
                    }
                    if (added) {
                        NSArray<id<MTLBinaryArchive>> *ba_arr = [NSArray arrayWithObject:out_ba];
                        cpd.binaryArchives = ba_arr;
                        pso = [dev newComputePipelineStateWithDescriptor:cpd
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&pso_err];
                        if (pso != nil && has_inplace) {
                            cpd_ip.binaryArchives = ba_arr;
                            pso_ip = [dev newComputePipelineStateWithDescriptor:cpd_ip
                                                                        options:MTLPipelineOptionNone
                                                                     reflection:nil
                                                                          error:&pso_err];
                        }
                        cpd.binaryArchives = nil;
                        if (cpd_ip != nil) cpd_ip.binaryArchives = nil;
                    } else {
                        pso = [dev newComputePipelineStateWithDescriptor:cpd
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&pso_err];
                        if (pso != nil && has_inplace) {
                            pso_ip = [dev newComputePipelineStateWithDescriptor:cpd_ip
                                                                        options:MTLPipelineOptionNone
                                                                     reflection:nil
                                                                          error:&pso_err];
                        }
                    }
                } else {
                    pso = [dev newComputePipelineStateWithDescriptor:cpd
                                                             options:MTLPipelineOptionNone
                                                          reflection:nil
                                                               error:&pso_err];
                    if (pso != nil && has_inplace) {
                        pso_ip = [dev newComputePipelineStateWithDescriptor:cpd_ip
                                                                    options:MTLPipelineOptionNone
                                                                 reflection:nil
                                                                      error:&pso_err];
                    }
                }
                if (pso == nil || (has_inplace && pso_ip == nil)) {
                    if (ctx->counters) {
                        atomic_fetch_add_explicit(&ctx->counters->jit_compile_error, 1, memory_order_relaxed);
                    }
                    if (err && err_cap > 0) {
                        snprintf(err, err_cap, "PSO creation failed: %s",
                                 pso_err != nil ? pso_err.localizedDescription.UTF8String : "unknown");
                    }
                    return DFM_M4_E_GPU;
                }
            }

            /* Validate hardware threadgroup bounds BEFORE persisting any archive to disk. */
            NSUInteger hw_max = [pso maxTotalThreadsPerThreadgroup];
            if (hw_max < (NSUInteger)desc->tg_multiple) {
                if (ctx->counters) {
                    atomic_fetch_add_explicit(&ctx->counters->jit_compile_error, 1, memory_order_relaxed);
                }
                if (err && err_cap > 0) {
                    snprintf(err, err_cap, "PSO maxTotalThreadsPerThreadgroup (%lu) < tg_multiple (%u)",
                             (unsigned long)hw_max, (unsigned)desc->tg_multiple);
                }
                return DFM_M4_E_ENCODE;
            }
            uint32_t max_tg = (hw_max > (NSUInteger)desc->tg_max) ? (uint32_t)desc->tg_max : (uint32_t)hw_max;

            uint32_t max_tg_ip = 0u;
            if (has_inplace) {
                NSUInteger hw_max_ip = [pso_ip maxTotalThreadsPerThreadgroup];
                if (hw_max_ip < (NSUInteger)desc->tg_multiple) {
                    if (ctx->counters) {
                        atomic_fetch_add_explicit(&ctx->counters->jit_compile_error, 1, memory_order_relaxed);
                    }
                    if (err && err_cap > 0) {
                        snprintf(err, err_cap, "in-place PSO maxTotalThreadsPerThreadgroup (%lu) < tg_multiple (%u)",
                                 (unsigned long)hw_max_ip, (unsigned)desc->tg_multiple);
                    }
                    return DFM_M4_E_ENCODE;
                }
                max_tg_ip = (hw_max_ip > (NSUInteger)desc->tg_max)
                    ? (uint32_t)desc->tg_max
                    : (uint32_t)hw_max_ip;
            }

            if (archive_status == 0u && use_archive) {
                if (can_store) {
                    int stored = 0;
                    if (added && out_ba != nil) {
                        NSString *tmp_ns = [NSString stringWithUTF8String:archive_tmp_path];
                        NSURL *tmp_url = (tmp_ns != nil) ? [NSURL fileURLWithPath:tmp_ns] : nil;
                        NSError *ser_err = nil;
                        if (tmp_url != nil && [out_ba serializeToURL:tmp_url error:&ser_err]) {
                            int fd = open(archive_tmp_path, O_RDONLY);
                            int synced = 0;
                            if (fd >= 0) {
                                synced = (fcntl(fd, F_FULLFSYNC) == 0 || fsync(fd) == 0);
                                (void)close(fd);
                            }
                            if (synced && rename(archive_tmp_path, archive_write_path) == 0) {
                                stored = 1;
                            } else {
                                (void)unlink(archive_tmp_path);
                            }
                        } else {
                            (void)unlink(archive_tmp_path);
                        }
                    }
                    if (stored) {
                        archive_status = 2u;
                    } else {
                        archive_status = 3u;
                        if (ctx->counters) {
                            atomic_fetch_add_explicit(
                                &ctx->counters->jit_archive_store_fail, 1, memory_order_relaxed
                            );
                        }
                    }
                } else {
                    archive_status = 3u;
                }
            }

            uint64_t t_end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (ctx->counters) {
                if (archive_status == 1u) {
                    atomic_fetch_add_explicit(&ctx->counters->jit_archive_hit, 1, memory_order_relaxed);
                }
                atomic_fetch_add_explicit(&ctx->counters->jit_compile_count, 1, memory_order_relaxed);
                if (t_end > t0) {
                    atomic_fetch_add_explicit(&ctx->counters->jit_compile_ns, t_end - t0, memory_order_relaxed);
                }
                atomic_fetch_add_explicit(&ctx->counters->jit_live_kernels, 1, memory_order_relaxed);
            }
            if (out_info) {
                out_info->archive = archive_status;
                out_info->lang_version = lang_ver;
                out_info->lib_ns = (t_lib > t0) ? (t_lib - t0) : 0u;
                out_info->pso_ns = (t_end > t_lib) ? (t_end - t_lib) : 0u;
                out_info->max_tg = max_tg;
                out_info->max_tg_inplace = max_tg_ip;
            }
            *out_pso = (void *)CFBridgingRetain(pso);
            if (has_inplace) {
                *out_pso_inplace = (void *)CFBridgingRetain(pso_ip);
            }
            return DFM_M4_OK;
        } else {
            if (err && err_cap > 0) snprintf(err, err_cap, "requires macOS 26.0 or newer");
            return DFM_M4_E_UNSUPPORTED;
        }
    }
}

void dfm_m4_ctx_destroy(DfmM4Ctx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->residency != NULL) {
            DfmM4Residency *r = (DfmM4Residency *)ctx->residency;
            ctx->residency = NULL;
            if (@available(macOS 15.0, *)) {
                if (r->set != NULL) {
                    __unsafe_unretained id<MTLResidencySet> rset =
                        (__bridge id<MTLResidencySet>)r->set;
                    [rset endResidency];
                    CFRelease(r->set);
                    r->set = NULL;
                }
            }
            if (ctx->counters) {
                atomic_store_explicit(&ctx->counters->residency_count, 0u, memory_order_relaxed);
            }
            pthread_mutex_destroy(&r->lock);
            free(r);
        }
        for (uint32_t i = 0; i < DFM_M4_KERNEL_COUNT; i++) {
            if (ctx->psos[i] != NULL) {
                CFRelease(ctx->psos[i]);
                ctx->psos[i] = NULL;
            }
        }
        if (ctx->prefault_sink != NULL) {
            CFRelease(ctx->prefault_sink);
            ctx->prefault_sink = NULL;
        }
        if (ctx->null_buf != NULL) {
            CFRelease(ctx->null_buf);
            ctx->null_buf = NULL;
        }
        if (ctx->library41 != NULL) {
            CFRelease(ctx->library41);
            ctx->library41 = NULL;
        }
        if (ctx->library != NULL) {
            CFRelease(ctx->library);
            ctx->library = NULL;
        }
        if (ctx->device != NULL) {
            CFRelease(ctx->device);
            ctx->device = NULL;
        }
        free(ctx);
    }
}

void *dfm_m4_wrap_host(DfmM4Ctx *ctx, void *ptr, size_t length) {
    if (!ctx || !ctx->device || !ptr || length == 0) {
        return NULL;
    }
    @autoreleasepool {
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        MTLResourceOptions opts = (ctx->api_version == DFM_M4_API_METAL4)
            ? (MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
            : MTLResourceStorageModeShared;
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                                   length:length
                                                  options:opts
                                              deallocator:nil];
        if (buf == nil) {
            return NULL;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

void dfm_m4_unwrap_buf(void *mtl_buf) {
    if (mtl_buf == NULL || mtl_buf == DFM_M4_NOWRAP) {
        return;
    }
    @autoreleasepool {
        CFRelease(mtl_buf);
    }
}

int dfm_m4_residency_add(DfmM4Ctx *ctx, void *mtl_buf) {
    if (!ctx || !ctx->residency || mtl_buf == NULL || mtl_buf == DFM_M4_NOWRAP) {
        return 0;
    }
    DfmM4Residency *r = (DfmM4Residency *)ctx->residency;
    int added = 0;
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&r->lock);
        if (r->set != NULL) {
            @autoreleasepool {
                __unsafe_unretained id<MTLResidencySet> rset =
                    (__bridge id<MTLResidencySet>)r->set;
                __unsafe_unretained id<MTLBuffer> buf =
                    (__bridge id<MTLBuffer>)mtl_buf;
                if ([rset containsAllocation:buf]) {
                    added = 1;
                } else {
                    uint64_t buf_len = (uint64_t)[buf length];
                    uint64_t cap = atomic_load_explicit(&r->cap_bytes, memory_order_relaxed);
                    uint64_t cur_bytes = atomic_load_explicit(&r->bytes, memory_order_relaxed);
                    if (cap > 0u && (buf_len > cap || cur_bytes > cap - buf_len)) {
                        atomic_fetch_add_explicit(&r->overflow_count, 1u, memory_order_relaxed);
                        added = 0;
                    } else {
                        [rset addAllocation:buf];
                        uint64_t new_cnt =
                            atomic_fetch_add_explicit(&r->count, 1u, memory_order_relaxed) + 1u;
                        uint64_t new_bytes = cur_bytes + buf_len;
                        atomic_store_explicit(&r->bytes, new_bytes, memory_order_relaxed);
                        atomic_store_explicit(&r->dirty, 1, memory_order_release);
                        if (ctx->counters) {
                            atomic_store_explicit(
                                &ctx->counters->residency_count, new_cnt, memory_order_relaxed
                            );
                        }
                        added = 1;
                    }
                }
            }
        }
        pthread_mutex_unlock(&r->lock);
    }
    return added;
}

void dfm_m4_residency_remove(DfmM4Ctx *ctx, void *mtl_buf) {
    if (!ctx || !ctx->residency || mtl_buf == NULL || mtl_buf == DFM_M4_NOWRAP) {
        return;
    }
    DfmM4Residency *r = (DfmM4Residency *)ctx->residency;
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&r->lock);
        if (r->set != NULL) {
            @autoreleasepool {
                __unsafe_unretained id<MTLResidencySet> rset =
                    (__bridge id<MTLResidencySet>)r->set;
                __unsafe_unretained id<MTLBuffer> buf =
                    (__bridge id<MTLBuffer>)mtl_buf;
                if ([rset containsAllocation:buf]) {
                    uint64_t buf_len = (uint64_t)[buf length];
                    [rset removeAllocation:buf];
                    [rset commit];
                    atomic_store_explicit(&r->dirty, 0, memory_order_release);
                    uint64_t prev = atomic_load_explicit(&r->count, memory_order_relaxed);
                    uint64_t new_cnt = (prev > 0u) ? (prev - 1u) : 0u;
                    atomic_store_explicit(&r->count, new_cnt, memory_order_relaxed);
                    uint64_t prev_bytes = atomic_load_explicit(&r->bytes, memory_order_relaxed);
                    uint64_t new_bytes = (prev_bytes >= buf_len) ? (prev_bytes - buf_len) : 0u;
                    atomic_store_explicit(&r->bytes, new_bytes, memory_order_relaxed);
                    if (ctx->counters) {
                        atomic_store_explicit(
                            &ctx->counters->residency_count, new_cnt, memory_order_relaxed
                        );
                    }
                }
            }
        }
        pthread_mutex_unlock(&r->lock);
    }
}

void dfm_m4_residency_set_cap(DfmM4Ctx *ctx, uint64_t cap_bytes) {
    if (!ctx || !ctx->residency) {
        return;
    }
    DfmM4Residency *r = (DfmM4Residency *)ctx->residency;
    pthread_mutex_lock(&r->lock);
    atomic_store_explicit(&r->cap_bytes, cap_bytes, memory_order_relaxed);
    pthread_mutex_unlock(&r->lock);
}

void dfm_m4_residency_stats(
    const DfmM4Ctx *ctx,
    uint64_t *out_bytes,
    uint64_t *out_cap_bytes,
    uint64_t *out_overflow_count
) {
    uint64_t b = 0u, cap = 0u, ov = 0u;
    if (ctx != NULL && ctx->residency != NULL) {
        const DfmM4Residency *r = (const DfmM4Residency *)ctx->residency;
        b = atomic_load_explicit(&r->bytes, memory_order_relaxed);
        cap = atomic_load_explicit(&r->cap_bytes, memory_order_relaxed);
        ov = atomic_load_explicit(&r->overflow_count, memory_order_relaxed);
    }
    if (out_bytes) *out_bytes = b;
    if (out_cap_bytes) *out_cap_bytes = cap;
    if (out_overflow_count) *out_overflow_count = ov;
}

static void dfm_m4_residency_heartbeat(DfmM4Ctx *ctx, uint64_t now_ns) {
    if (!ctx || !ctx->residency) return;
    DfmM4Residency *r = (DfmM4Residency *)ctx->residency;
    int dirty = atomic_load_explicit(&r->dirty, memory_order_acquire);
    if (!dirty) {
        uint64_t cnt = atomic_load_explicit(&r->count, memory_order_relaxed);
        if (cnt == 0u) return;
        uint64_t last = atomic_load_explicit(&r->last_renew_ns, memory_order_relaxed);
        if (now_ns >= last && (now_ns - last) < DFM_M4_RESIDENCY_HEARTBEAT_NS) {
            return;
        }
    }
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&r->lock);
        if (r->set != NULL) {
            int cur_dirty = atomic_load_explicit(&r->dirty, memory_order_relaxed);
            uint64_t cur_cnt = atomic_load_explicit(&r->count, memory_order_relaxed);
            uint64_t cur_last = atomic_load_explicit(&r->last_renew_ns, memory_order_relaxed);
            int expired = (cur_cnt > 0u &&
                           (now_ns < cur_last ||
                            (now_ns - cur_last) >= DFM_M4_RESIDENCY_HEARTBEAT_NS));
            if (cur_dirty || expired) {
                @autoreleasepool {
                    __unsafe_unretained id<MTLResidencySet> rset =
                        (__bridge id<MTLResidencySet>)r->set;
                    if (cur_dirty) {
                        [rset commit];
                        atomic_store_explicit(&r->dirty, 0, memory_order_release);
                    }
                    [rset requestResidency];
                    atomic_store_explicit(&r->last_renew_ns, now_ns, memory_order_relaxed);
                    if (ctx->counters) {
                        atomic_fetch_add_explicit(
                            &ctx->counters->residency_renewals, 1u, memory_order_relaxed
                        );
                    }
                }
            }
        }
        pthread_mutex_unlock(&r->lock);
    }
}

void *dfm_m4_alloc_buf(DfmM4Ctx *ctx, size_t length) {
    if (!ctx || !ctx->device || length == 0) {
        return NULL;
    }
    @autoreleasepool {
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        MTLResourceOptions opts = (ctx->api_version == DFM_M4_API_METAL4)
            ? (MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
            : MTLResourceStorageModeShared;
        id<MTLBuffer> buf = [dev newBufferWithLength:length
                                             options:opts];
        if (buf == nil) {
            return NULL;
        }
        return (void *)CFBridgingRetain(buf);
    }
}

DfmM4Stream *dfm_m4_stream_create(DfmM4Ctx *ctx) {
    if (!ctx || !ctx->device) {
        return NULL;
    }
    @autoreleasepool {
        DfmM4Stream *st = (DfmM4Stream *)calloc(1, sizeof(DfmM4Stream));
        if (!st) {
            return NULL;
        }
        st->ctx = ctx;
        if (ctx->api_version == DFM_M4_API_METAL4) {
            struct DfmM4QueueState *q4 = dfm_m4_q4_create(ctx);
            if (!q4) {
                free(st);
                return NULL;
            }
            st->m4_q = q4;
            return st;
        }
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            free(st);
            return NULL;
        }
        if (ctx->residency != NULL) {
            if (@available(macOS 15.0, *)) {
                DfmM4Residency *r = (DfmM4Residency *)ctx->residency;
                pthread_mutex_lock(&r->lock);
                if (r->set != NULL) {
                    __unsafe_unretained id<MTLResidencySet> rset =
                        (__bridge id<MTLResidencySet>)r->set;
                    [q addResidencySet:rset];
                }
                pthread_mutex_unlock(&r->lock);
            }
        }
        st->queue = (void *)CFBridgingRetain(q);
        return st;
    }
}

static void dfm_m4_wait_oldest_inflight(DfmM4Stream *st) {
    if (st->inflight_count == 0) return;
    if (st->m4_q != NULL) {
        dfm_m4_q4_wait_oldest_inflight(st);
        return;
    }
    uint32_t idx = st->inflight_head;
    void *cb_ptr = st->inflight[idx];
    CFMutableSetRef jit_hold = st->inflight_jit_hold[idx];
    uint64_t cb_min_seq = st->inflight_min_seq[idx];
    uint64_t cb_max_seq = st->inflight_max_seq[idx];
    st->inflight[idx] = NULL;
    st->inflight_jit_hold[idx] = NULL;
    st->inflight_min_seq[idx] = 0;
    st->inflight_max_seq[idx] = 0;
    st->inflight_head = (idx + 1u) % DFM_M4_RING_CAP;
    st->inflight_count--;
    if (cb_ptr != NULL) {
        __unsafe_unretained id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        [cb waitUntilCompleted];
        if (cb_max_seq > st->last_retired_seq) {
            st->last_retired_seq = cb_max_seq;
        }
        if ([cb status] == MTLCommandBufferStatusError) {
            uint64_t fseq = (cb_min_seq > 0) ? cb_min_seq : 1u;
            if (st->first_failed_seq == 0 || fseq < st->first_failed_seq) {
                st->first_failed_seq = fseq;
            }
        } else {
            if (st->first_failed_seq == 0 && cb_max_seq > st->last_valid_seq) {
                st->last_valid_seq = cb_max_seq;
            }
            CFTimeInterval t_start = [cb GPUStartTime];
            CFTimeInterval t_end = [cb GPUEndTime];
            if (t_end > t_start && t_start > 0.0 && st->ctx && st->ctx->counters) {
                uint64_t ns = (uint64_t)((t_end - t_start) * 1.0e9);
                atomic_fetch_add_explicit(&st->ctx->counters->gpu_time_ns, ns, memory_order_relaxed);
            }
        }
        CFRelease(cb_ptr);
    }
    if (jit_hold != NULL) {
        CFRelease(jit_hold);
    }
}

int32_t dfm_m4_stream_flush(DfmM4Stream *st, uint64_t *out_completed_seq) {
    if (out_completed_seq) *out_completed_seq = 0;
    if (!st) return DFM_M4_OK;
    @autoreleasepool {
        if (st->m4_q != NULL) {
            return dfm_m4_q4_flush(st, out_completed_seq);
        }
        if (st->open_enc != NULL) {
            __unsafe_unretained id<MTLComputeCommandEncoder> enc =
                (__bridge id<MTLComputeCommandEncoder>)st->open_enc;
            [enc endEncoding];
            CFRelease(st->open_enc);
            st->open_enc = NULL;
        }
        st->open_concurrent = 0;
        st->hazard_read_count = 0u;
        st->hazard_write_count = 0u;
        if (st->open_cb != NULL) {
            while (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                dfm_m4_wait_oldest_inflight(st);
            }
            __unsafe_unretained id<MTLCommandBuffer> cb =
                (__bridge id<MTLCommandBuffer>)st->open_cb;
            [cb commit];
            uint32_t slot = (st->inflight_head + st->inflight_count) % DFM_M4_RING_CAP;
            st->inflight[slot] = st->open_cb;
            st->inflight_jit_hold[slot] = st->open_jit_hold;
            st->inflight_min_seq[slot] = st->open_min_seq;
            st->inflight_max_seq[slot] = st->open_max_seq;
            st->inflight_count++;
            st->open_cb = NULL;
            st->open_jit_hold = NULL;
            st->open_dispatches = 0;
            st->open_min_seq = 0;
            st->open_max_seq = 0;
            if (st->ctx && st->ctx->counters) {
                atomic_fetch_add_explicit(&st->ctx->counters->cb_commit_count, 1, memory_order_relaxed);
            }
        } else if (st->open_jit_hold != NULL) {
            CFRelease(st->open_jit_hold);
            st->open_jit_hold = NULL;
        }
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return (st->first_failed_seq != 0) ? DFM_M4_E_GPU : DFM_M4_OK;
    }
}

int32_t dfm_m4_stream_wait_seq(
    DfmM4Stream *st,
    uint64_t target_seq,
    uint64_t *out_completed_seq,
    int *out_all_idle
) {
    if (out_completed_seq) *out_completed_seq = 0;
    if (out_all_idle) *out_all_idle = 1;
    if (!st) return DFM_M4_OK;
    @autoreleasepool {
        if (target_seq == 0) {
            int32_t rc = dfm_m4_stream_sync(st, out_completed_seq);
            if (out_all_idle) {
                *out_all_idle = (!dfm_m4_stream_has_open_cb(st) && st->inflight_count == 0 && st->first_failed_seq == 0) ? 1 : 0;
            }
            return rc;
        }

        if (st->last_retired_seq < target_seq) {
            uint64_t max_inflight_seq = st->last_retired_seq;
            for (uint32_t i = 0; i < st->inflight_count; i++) {
                uint32_t slot = (st->inflight_head + i) % DFM_M4_RING_CAP;
                if (st->inflight_max_seq[slot] > max_inflight_seq) {
                    max_inflight_seq = st->inflight_max_seq[slot];
                }
            }
            if (max_inflight_seq < target_seq && dfm_m4_stream_has_open_cb(st)) {
                (void)dfm_m4_stream_flush(st, NULL);
            }
            while (st->inflight_count > 0 && st->last_retired_seq < target_seq) {
                dfm_m4_wait_oldest_inflight(st);
            }
        }

        if (st->inflight_count == 0 && !dfm_m4_stream_has_open_cb(st)) {
            st->inflight_head = 0;
        }
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        /* Never clear first_failed_seq and never report all_idle when poisoned. */
        int poisoned = (st->first_failed_seq != 0 && target_seq >= st->first_failed_seq);
        if (out_all_idle) {
            *out_all_idle = (!poisoned && st->first_failed_seq == 0 &&
                             !dfm_m4_stream_has_open_cb(st) && st->inflight_count == 0) ? 1 : 0;
        }
        return poisoned ? DFM_M4_E_GPU : DFM_M4_OK;
    }
}

int32_t dfm_m4_stream_sync(DfmM4Stream *st, uint64_t *out_completed_seq) {
    if (out_completed_seq) *out_completed_seq = 0;
    if (!st) return DFM_M4_OK;
    @autoreleasepool {
        (void)dfm_m4_stream_flush(st, NULL);
        while (st->inflight_count > 0) {
            dfm_m4_wait_oldest_inflight(st);
        }
        if (st->open_jit_hold != NULL) {
            CFRelease(st->open_jit_hold);
            st->open_jit_hold = NULL;
        }
        for (uint32_t i = 0; i < DFM_M4_RING_CAP; i++) {
            if (st->inflight_jit_hold[i] != NULL) {
                CFRelease(st->inflight_jit_hold[i]);
                st->inflight_jit_hold[i] = NULL;
            }
        }
        st->inflight_head = 0;
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return (st->first_failed_seq != 0) ? DFM_M4_E_GPU : DFM_M4_OK;
    }
}

uint64_t dfm_m4_stream_retired_seq(const DfmM4Stream *st) {
    return st ? st->last_retired_seq : 0u;
}

int32_t dfm_m4_stream_reset(DfmM4Stream *st, uint64_t reset_seq) {
    if (!st || !st->ctx || !st->ctx->device) {
        return DFM_M4_E_BOUNDS;
    }
    @autoreleasepool {
        (void)dfm_m4_stream_flush(st, NULL);
        while (st->inflight_count > 0) {
            dfm_m4_wait_oldest_inflight(st);
        }
        if (st->open_jit_hold != NULL) {
            CFRelease(st->open_jit_hold);
            st->open_jit_hold = NULL;
        }
        for (uint32_t i = 0; i < DFM_M4_RING_CAP; i++) {
            if (st->inflight_jit_hold[i] != NULL) {
                CFRelease(st->inflight_jit_hold[i]);
                st->inflight_jit_hold[i] = NULL;
            }
        }
        st->inflight_head = 0;
        if (st->m4_q != NULL) {
            return dfm_m4_q4_reset(st, reset_seq);
        }
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)st->ctx->device;
        id<MTLCommandQueue> new_q = [dev newCommandQueue];
        if (new_q == nil) {
            return DFM_M4_E_ENCODE;
        }
        if (st->ctx->residency != NULL) {
            if (@available(macOS 15.0, *)) {
                DfmM4Residency *r = (DfmM4Residency *)st->ctx->residency;
                pthread_mutex_lock(&r->lock);
                if (r->set != NULL) {
                    __unsafe_unretained id<MTLResidencySet> rset =
                        (__bridge id<MTLResidencySet>)r->set;
                    [new_q addResidencySet:rset];
                    if (st->m4_q != NULL) {
            if (st->open_enc != NULL) {
                if (@available(macOS 26.0, *)) {
                    __unsafe_unretained id<MTL4ComputeCommandEncoder> enc =
                        (__bridge id<MTL4ComputeCommandEncoder>)st->open_enc;
                    [enc endEncoding];
                }
                CFRelease(st->open_enc);
                st->open_enc = NULL;
            }
            dfm_m4_q4_destroy_state(st->ctx, st->m4_q);
            st->m4_q = NULL;
        }
        if (st->queue != NULL) {
                        __unsafe_unretained id<MTLCommandQueue> old_q =
                            (__bridge id<MTLCommandQueue>)st->queue;
                        [old_q removeResidencySet:rset];
                    }
                }
                pthread_mutex_unlock(&r->lock);
            }
        }
        if (st->m4_q != NULL) {
            if (st->open_enc != NULL) {
                if (@available(macOS 26.0, *)) {
                    __unsafe_unretained id<MTL4ComputeCommandEncoder> enc =
                        (__bridge id<MTL4ComputeCommandEncoder>)st->open_enc;
                    [enc endEncoding];
                }
                CFRelease(st->open_enc);
                st->open_enc = NULL;
            }
            dfm_m4_q4_destroy_state(st->ctx, st->m4_q);
            st->m4_q = NULL;
        }
        if (st->queue != NULL) {
            CFRelease(st->queue);
        }
        st->queue = (void *)CFBridgingRetain(new_q);
        st->first_failed_seq = 0u;
        if (reset_seq > st->last_retired_seq) st->last_retired_seq = reset_seq;
        if (reset_seq > st->last_valid_seq) st->last_valid_seq = reset_seq;
        return DFM_M4_OK;
    }
}

void dfm_m4_stream_destroy(DfmM4Stream *st) {
    if (!st) return;
    @autoreleasepool {
        (void)dfm_m4_stream_sync(st, NULL);
        if (st->open_jit_hold != NULL) {
            CFRelease(st->open_jit_hold);
            st->open_jit_hold = NULL;
        }
        for (uint32_t i = 0; i < DFM_M4_RING_CAP; i++) {
            if (st->inflight_jit_hold[i] != NULL) {
                CFRelease(st->inflight_jit_hold[i]);
                st->inflight_jit_hold[i] = NULL;
            }
        }
        if (st->m4_q != NULL) {
            if (st->open_enc != NULL) {
                if (@available(macOS 26.0, *)) {
                    __unsafe_unretained id<MTL4ComputeCommandEncoder> enc =
                        (__bridge id<MTL4ComputeCommandEncoder>)st->open_enc;
                    [enc endEncoding];
                }
                CFRelease(st->open_enc);
                st->open_enc = NULL;
            }
            dfm_m4_q4_destroy_state(st->ctx, st->m4_q);
            st->m4_q = NULL;
        }
        if (st->queue != NULL) {
            if (st->ctx != NULL && st->ctx->residency != NULL) {
                if (@available(macOS 15.0, *)) {
                    DfmM4Residency *r = (DfmM4Residency *)st->ctx->residency;
                    pthread_mutex_lock(&r->lock);
                    if (r->set != NULL) {
                        __unsafe_unretained id<MTLCommandQueue> q =
                            (__bridge id<MTLCommandQueue>)st->queue;
                        __unsafe_unretained id<MTLResidencySet> rset =
                            (__bridge id<MTLResidencySet>)r->set;
                        [q removeResidencySet:rset];
                    }
                    pthread_mutex_unlock(&r->lock);
                }
            }
            CFRelease(st->queue);
            st->queue = NULL;
        }
        free(st);
    }
}

int32_t dfm_m4_validate_plan(
    const DfmM4Ctx *ctx,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    const DfmM4JitView *jit_kernels,
    uint32_t num_jit_kernels
) {
    return dfm_m4_validate_plan_internal(
        ctx, plan_data, plan_len, inputs, num_inputs, outputs, num_outputs, scratch,
        jit_kernels, num_jit_kernels, NULL, NULL, NULL
    );
}

int32_t dfm_m4_stream_exec(
    DfmM4Stream *st,
    const uint8_t *plan_data,
    size_t plan_len,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *scratch,
    const DfmM4JitView *jit_kernels,
    uint32_t num_jit_kernels,
    uint64_t exec_seq,
    int do_sync,
    int *out_did_encode,
    uint64_t *out_completed_seq
) {
    if (out_did_encode) *out_did_encode = 0;
    if (out_completed_seq) *out_completed_seq = st ? st->last_valid_seq : 0u;
    if (!st || !st->ctx) {
        return DFM_M4_E_BOUNDS;
    }

    uint64_t enc_t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t wait_ns = 0;

    DfmM4Ctx *ctx = st->ctx;
    DfmM4PlanHdr hdr;
    uint32_t active_cmds = 0;
    int has_jit = 0;

    /*
     * Pass 1: Pre-encode validation of ALL commands, shader access footprints, and output coverage.
     * Any UNSUPPORTED or BOUNDS error aborts cleanly with ZERO Metal state mutated.
     */
    int32_t vrc = dfm_m4_validate_plan_internal(
        ctx, plan_data, plan_len, inputs, num_inputs, outputs, num_outputs, scratch,
        jit_kernels, num_jit_kernels, &active_cmds, &hdr, &has_jit
    );
    if (vrc != DFM_M4_OK) {
        return vrc;
    }

    /* Refuse new work on a stream that already suffered a fatal GPU fault (before encoding). */
    if (st->first_failed_seq != 0u) {
        return DFM_M4_E_GPU;
    }

    DfmM4BufBinding eff_scratch;
    memset(&eff_scratch, 0, sizeof(eff_scratch));
    if (scratch != NULL) {
        eff_scratch = *scratch;
        if (eff_scratch.logical_len > hdr.scratch_bytes) {
            eff_scratch.logical_len = hdr.scratch_bytes;
        }
    }

    const uint8_t *cmd_bytes = plan_data + sizeof(DfmM4PlanHdr);

    /*
     * Pass 2: Encode validated commands into the stream's persistent encoder.
     */
    @autoreleasepool {
        if (active_cmds == 0) {
            if (out_did_encode) *out_did_encode = 1;
            if (ctx->counters) {
                atomic_fetch_add_explicit(&ctx->counters->exec_count, 1, memory_order_relaxed);
            }
            if (dfm_m4_stream_has_open_cb(st)) {
                if (st->open_min_seq == 0 || exec_seq < st->open_min_seq) st->open_min_seq = exec_seq;
                if (exec_seq > st->open_max_seq) st->open_max_seq = exec_seq;
            } else if (st->inflight_count > 0) {
                uint32_t last_slot = (st->inflight_head + st->inflight_count - 1u) % DFM_M4_RING_CAP;
                if (exec_seq > st->inflight_max_seq[last_slot]) {
                    st->inflight_max_seq[last_slot] = exec_seq;
                }
            } else if (st->first_failed_seq == 0) {
                if (exec_seq > st->last_retired_seq) st->last_retired_seq = exec_seq;
                if (exec_seq > st->last_valid_seq) st->last_valid_seq = exec_seq;
            }
            if (do_sync) {
                return dfm_m4_stream_sync(st, out_completed_seq);
            }
            if ((hdr.flags & DFM_M4_PLAN_FLAG_FLUSH) != 0) {
                return dfm_m4_stream_flush(st, out_completed_seq);
            }
            if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
            return DFM_M4_OK;
        }

        dfm_m4_residency_heartbeat(ctx, enc_t0);

        int verify_ro = __builtin_expect(ctx->verify_readonly, 0) ? 1 : 0;
        int eff_do_sync = verify_ro ? 1 : do_sync;
        DfmM4RoSnapshot ro_snap;
        if (__builtin_expect(verify_ro, 0)) {
            uint64_t wt0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            int32_t pre_sync_rc = dfm_m4_stream_sync(st, out_completed_seq);
            uint64_t wt1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (wt1 > wt0) wait_ns += (wt1 - wt0);
            if (pre_sync_rc != DFM_M4_OK) {
                return pre_sync_rc;
            }
            dfm_m4_ro_snapshot_init(&ro_snap);
            int32_t snap_rc = dfm_m4_ro_snapshot_plan(
                &ro_snap, ctx, &hdr, cmd_bytes,
                inputs, num_inputs, outputs, num_outputs, &eff_scratch,
                jit_kernels, num_jit_kernels,
                dfm_m4_ro_mtl_contents, NULL
            );
            if (snap_rc != DFM_M4_OK) {
                dfm_m4_ro_snapshot_destroy(&ro_snap);
                return snap_rc;
            }
        }

        int32_t exec_rc = DFM_M4_OK;

        if (dfm_m4_stream_has_open_cb(st) &&
            st->open_dispatches > 0 &&
            st->open_dispatches + active_cmds > DFM_M4_MAX_DISPATCHES_PER_CB) {
            uint64_t wt0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            int32_t frc = dfm_m4_stream_flush(st, out_completed_seq);
            uint64_t wt1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (wt1 > wt0) wait_ns += (wt1 - wt0);
            if (frc != DFM_M4_OK) {
                exec_rc = frc;
                goto finish_exec;
            }
        }

        int env_conc = dfm_m4_concurrent_env_override();
        int want_conc = (env_conc >= 0)
            ? env_conc
            : (((hdr.flags & DFM_M4_PLAN_FLAG_CONCURRENT) != 0u) ? 1 : 0);

        if (st->m4_q != NULL) {
            exec_rc = dfm_m4_q4_exec_encode(
                st, &hdr, cmd_bytes, active_cmds, has_jit, want_conc,
                inputs, num_inputs, outputs, num_outputs, &eff_scratch,
                jit_kernels, num_jit_kernels, exec_seq, eff_do_sync, enc_t0, &wait_ns,
                out_did_encode, out_completed_seq
            );
            goto finish_exec;
        }

        /* Allocate worker-private PSO hold set strictly BEFORE opening CB or setting out_did_encode. */
        CFMutableSetRef new_jit_hold = NULL;
        if (has_jit && st->open_jit_hold == NULL) {
            new_jit_hold = CFSetCreateMutable(kCFAllocatorDefault, 0, &kCFTypeSetCallBacks);
            if (new_jit_hold == NULL) {
                exec_rc = DFM_M4_E_ENCODE;
                goto finish_exec;
            }
        }

        if (st->open_cb == NULL) {
            if (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                uint64_t wt0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                while (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                    dfm_m4_wait_oldest_inflight(st);
                }
                uint64_t wt1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                if (wt1 > wt0) wait_ns += (wt1 - wt0);
                if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
            }
            if (st->first_failed_seq != 0u) {
                if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                exec_rc = DFM_M4_E_GPU;
                goto finish_exec;
            }
            __unsafe_unretained id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (cb == nil) {
                if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                exec_rc = DFM_M4_E_ENCODE;
                goto finish_exec;
            }
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:(want_conc != 0
                    ? MTLDispatchTypeConcurrent
                    : MTLDispatchTypeSerial)];
            if (enc == nil) {
                if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                exec_rc = DFM_M4_E_ENCODE;
                goto finish_exec;
            }
            st->open_cb = (void *)CFBridgingRetain(cb);
            st->open_enc = (void *)CFBridgingRetain(enc);
            st->open_concurrent = want_conc;
            st->open_dispatches = 0;
            st->open_min_seq = 0;
            st->open_max_seq = 0;
            st->hazard_read_count = 0u;
            st->hazard_write_count = 0u;
        } else if (st->open_enc == NULL || st->open_concurrent != want_conc) {
            /* Switch encoder dispatch mode seamlessly on the same command buffer (implicit barrier). */
            if (st->open_enc != NULL) {
                __unsafe_unretained id<MTLComputeCommandEncoder> prev_enc =
                    (__bridge id<MTLComputeCommandEncoder>)st->open_enc;
                [prev_enc endEncoding];
                CFRelease(st->open_enc);
                st->open_enc = NULL;
            }
            __unsafe_unretained id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)st->open_cb;
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:(want_conc != 0
                    ? MTLDispatchTypeConcurrent
                    : MTLDispatchTypeSerial)];
            if (enc == nil) {
                if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                (void)dfm_m4_stream_flush(st, out_completed_seq);
                exec_rc = DFM_M4_E_ENCODE;
                goto finish_exec;
            }
            st->open_enc = (void *)CFBridgingRetain(enc);
            st->open_concurrent = want_conc;
            st->hazard_read_count = 0u;
            st->hazard_write_count = 0u;
        }

        if (new_jit_hold != NULL) {
            st->open_jit_hold = new_jit_hold;
        }

        /* Point of no return: encoder is open and commands for this job are being encoded. */
        if (out_did_encode) *out_did_encode = 1;

        __unsafe_unretained id<MTLComputeCommandEncoder> enc =
            (__bridge id<MTLComputeCommandEncoder>)st->open_enc;
        void *last_pso_ptr = NULL;
        uint64_t jit_dispatches = 0u;
        uint64_t concurrent_barriers = 0u;

        for (uint32_t ci = 0; ci < hdr.ncmd; ci++) {
            DfmM4Cmd cmd;
            memcpy(&cmd, cmd_bytes + (size_t)ci * sizeof(DfmM4Cmd), sizeof(cmd));

            DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
            for (uint8_t a = 0; a < cmd.nargs; a++) {
                int32_t arg_rc = dfm_m4_resolve_arg(
                    ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, &eff_scratch, &rargs[a]
                );
                assert(arg_rc == DFM_M4_OK);
                (void)arg_rc;
            }

            void *pso_ptr = NULL;
            uint16_t write_mask = 0u;
            if (cmd.kernel_id >= DFM_M4_JIT_BASE) {
                uint32_t j = (uint32_t)cmd.kernel_id - DFM_M4_JIT_BASE;
                assert(j < num_jit_kernels);
                int use_inplace = 0;
                uint32_t eff_max_tg = 0u;
                int32_t prep_rc = dfm_m4_prepare_jit_bindings(
                    ctx, &cmd, &jit_kernels[j], rargs, &use_inplace, &pso_ptr, &eff_max_tg, NULL
                );
                assert(prep_rc == DFM_M4_OK && pso_ptr != NULL);
                (void)prep_rc;
                write_mask = jit_kernels[j].desc->write_mask;
                CFSetAddValue(st->open_jit_hold, pso_ptr);
                jit_dispatches++;
            } else {
                M4KernelMeta base_meta = dfm_m4_kernel_meta(cmd.kernel_id);
                uint16_t eff_kernel = cmd.kernel_id;
                int skip = 0;
                int32_t prep_rc = dfm_m4_prepare_cmd_bindings(
                    ctx, &cmd, &base_meta, rargs, &eff_kernel, &skip, NULL
                );
                assert(prep_rc == DFM_M4_OK);
                (void)prep_rc;
                if (skip) continue;
                M4KernelMeta eff_meta = dfm_m4_kernel_meta(eff_kernel);
                write_mask = eff_meta.write_mask;
                pso_ptr = ctx->psos[eff_kernel];
            }

            if (st->open_concurrent != 0) {
                DfmM4HazardRange cmd_reads[DFM_M4_MAX_ARGS];
                DfmM4HazardRange cmd_writes[DFM_M4_MAX_ARGS];
                const void *barrier_bufs[DFM_M4_MAX_ARGS];
                uint32_t n_reads = 0u;
                uint32_t n_writes = 0u;
                uint32_t n_barrier = 0u;

                for (uint8_t a = 0; a < cmd.nargs; a++) {
                    if (rargs[a].is_null || rargs[a].mtl_buf == NULL ||
                        rargs[a].mtl_buf == ctx->null_buf || rargs[a].length == 0u) {
                        continue;
                    }
                    const void *buf = rargs[a].mtl_buf;
                    uint64_t lo = rargs[a].abs_offset;
                    uint64_t hi = lo + rargs[a].length;
                    int is_write = (((write_mask & (uint16_t)(1u << a)) != 0u) &&
                                    ((cmd.args[a].flags & DFM_M4_ARG_WRITE) != 0u));
                    if (is_write) {
                        if (dfm_m4_hazard_overlaps_list(st->hazard_writes, st->hazard_write_count, buf, lo, hi) ||
                            dfm_m4_hazard_overlaps_list(st->hazard_reads, st->hazard_read_count, buf, lo, hi)) {
                            dfm_m4_hazard_add_unique_buf(barrier_bufs, &n_barrier, DFM_M4_MAX_ARGS, buf);
                        }
                        cmd_writes[n_writes].buf = buf;
                        cmd_writes[n_writes].lo = lo;
                        cmd_writes[n_writes].hi = hi;
                        n_writes++;
                    } else {
                        if (dfm_m4_hazard_overlaps_list(st->hazard_writes, st->hazard_write_count, buf, lo, hi)) {
                            dfm_m4_hazard_add_unique_buf(barrier_bufs, &n_barrier, DFM_M4_MAX_ARGS, buf);
                        }
                        cmd_reads[n_reads].buf = buf;
                        cmd_reads[n_reads].lo = lo;
                        cmd_reads[n_reads].hi = hi;
                        n_reads++;
                    }
                }

                int cap_overflow =
                    (st->hazard_read_count + n_reads > DFM_M4_HAZARD_CAP ||
                     st->hazard_write_count + n_writes > DFM_M4_HAZARD_CAP);

                if (cap_overflow || (st->open_concurrent == 2 && n_barrier > 0u)) {
                    if (st->hazard_read_count > 0u || st->hazard_write_count > 0u) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        concurrent_barriers++;
                        st->hazard_read_count = 0u;
                        st->hazard_write_count = 0u;
                    }
                } else if (n_barrier > 0u) {
                    __unsafe_unretained id<MTLResource> res[DFM_M4_MAX_ARGS];
                    for (uint32_t b = 0u; b < n_barrier; b++) {
                        res[b] = (__bridge id<MTLResource>)barrier_bufs[b];
                    }
                    [enc memoryBarrierWithResources:res count:(NSUInteger)n_barrier];
                    concurrent_barriers++;
                    st->hazard_read_count = dfm_m4_hazard_prune_bufs(
                        st->hazard_reads, st->hazard_read_count, barrier_bufs, n_barrier
                    );
                    st->hazard_write_count = dfm_m4_hazard_prune_bufs(
                        st->hazard_writes, st->hazard_write_count, barrier_bufs, n_barrier
                    );
                    if (st->hazard_read_count + n_reads > DFM_M4_HAZARD_CAP ||
                        st->hazard_write_count + n_writes > DFM_M4_HAZARD_CAP) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        concurrent_barriers++;
                        st->hazard_read_count = 0u;
                        st->hazard_write_count = 0u;
                    }
                }

                for (uint32_t r = 0u; r < n_reads; r++) {
                    st->hazard_reads[st->hazard_read_count++] = cmd_reads[r];
                }
                for (uint32_t w = 0u; w < n_writes; w++) {
                    st->hazard_writes[st->hazard_write_count++] = cmd_writes[w];
                }
            }

            if (pso_ptr != last_pso_ptr) {
                __unsafe_unretained id<MTLComputePipelineState> pso =
                    (__bridge id<MTLComputePipelineState>)pso_ptr;
                [enc setComputePipelineState:pso];
                last_pso_ptr = pso_ptr;
            }
            for (uint8_t a = 0; a < cmd.nargs; a++) {
                __unsafe_unretained id<MTLBuffer> buf = (__bridge id<MTLBuffer>)rargs[a].mtl_buf;
                [enc setBuffer:buf offset:(NSUInteger)rargs[a].abs_offset atIndex:(NSUInteger)a];
            }
            if (cmd.params_len > 0) {
                [enc setBytes:cmd.params length:(NSUInteger)cmd.params_len atIndex:(NSUInteger)cmd.nargs];
            }
            [enc dispatchThreadgroups:MTLSizeMake(cmd.grid[0], cmd.grid[1], cmd.grid[2])
                threadsPerThreadgroup:MTLSizeMake(cmd.tg[0], cmd.tg[1], cmd.tg[2])];
            st->open_dispatches++;
        }

        if (st->open_min_seq == 0 || exec_seq < st->open_min_seq) {
            st->open_min_seq = exec_seq;
        }
        if (exec_seq > st->open_max_seq) {
            st->open_max_seq = exec_seq;
        }
        if (ctx->counters) {
            atomic_fetch_add_explicit(&ctx->counters->exec_count, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->counters->dispatch_count, (uint64_t)active_cmds, memory_order_relaxed);
            if (jit_dispatches > 0u) {
                atomic_fetch_add_explicit(&ctx->counters->jit_dispatch_count, jit_dispatches, memory_order_relaxed);
            }
            if (st->open_concurrent != 0) {
                atomic_fetch_add_explicit(&ctx->counters->concurrent_exec_count, 1, memory_order_relaxed);
            }
            if (concurrent_barriers > 0u) {
                atomic_fetch_add_explicit(&ctx->counters->concurrent_barrier_count, concurrent_barriers, memory_order_relaxed);
            }
            uint64_t enc_t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (enc_t1 > enc_t0 + wait_ns) {
                atomic_fetch_add_explicit(&ctx->counters->host_encode_ns, (enc_t1 - enc_t0) - wait_ns, memory_order_relaxed);
            }
        }

        if (eff_do_sync) {
            exec_rc = dfm_m4_stream_sync(st, out_completed_seq);
        } else if ((hdr.flags & DFM_M4_PLAN_FLAG_FLUSH) != 0 ||
                   st->open_dispatches >= DFM_M4_MAX_DISPATCHES_PER_CB) {
            exec_rc = dfm_m4_stream_flush(st, out_completed_seq);
        } else {
            if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
            exec_rc = DFM_M4_OK;
        }

    finish_exec:
        if (__builtin_expect(verify_ro, 0)) {
            if (exec_rc == DFM_M4_OK) {
                exec_rc = dfm_m4_ro_check_and_log(&ro_snap);
            }
            dfm_m4_ro_snapshot_destroy(&ro_snap);
        }
        return exec_rc;
    }
}

void *dfm_m4_event_create(DfmM4Ctx *ctx) {
    if (!ctx || !ctx->device) return NULL;
    @autoreleasepool {
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) return NULL;
        return (void *)CFBridgingRetain(ev);
    }
}

void dfm_m4_event_destroy(void *mtl_event) {
    if (mtl_event == NULL) return;
    @autoreleasepool {
        CFRelease(mtl_event);
    }
}

void dfm_m4_event_signal_host(void *mtl_event, uint64_t value) {
    if (mtl_event == NULL) return;
    @autoreleasepool {
        __unsafe_unretained id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)mtl_event;
        ev.signaledValue = value;
    }
}

uint64_t dfm_m4_event_signaled_value(void *mtl_event) {
    if (mtl_event == NULL) return 0u;
    @autoreleasepool {
        __unsafe_unretained id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)mtl_event;
        return ev.signaledValue;
    }
}

int32_t dfm_m4_stream_wait_event(
    DfmM4Stream *st,
    void *mtl_event,
    uint64_t value,
    uint64_t *out_completed_seq
) {
    if (out_completed_seq) *out_completed_seq = st ? st->last_valid_seq : 0u;
    if (!st || !mtl_event) return DFM_M4_E_BOUNDS;
    if (st->first_failed_seq != 0u) return DFM_M4_E_GPU;
    @autoreleasepool {
        if (st->m4_q != NULL) {
            return dfm_m4_q4_wait_event(st, mtl_event, value, out_completed_seq);
        }
        if (st->open_cb != NULL) {
            int32_t frc = dfm_m4_stream_flush(st, out_completed_seq);
            if (frc != DFM_M4_OK) {
                return frc;
            }
        }
        while (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
            dfm_m4_wait_oldest_inflight(st);
        }
        if (st->first_failed_seq != 0u) {
            if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
            return DFM_M4_E_GPU;
        }
        __unsafe_unretained id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (cb == nil) {
            return DFM_M4_E_ENCODE;
        }
        __unsafe_unretained id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)mtl_event;
        [cb encodeWaitForEvent:ev value:value];
        st->open_cb = (void *)CFBridgingRetain(cb);
        st->open_enc = NULL;
        st->open_concurrent = 0;
        st->open_dispatches = 0u;
        st->open_min_seq = 0u;
        st->open_max_seq = 0u;
        st->hazard_read_count = 0u;
        st->hazard_write_count = 0u;
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return DFM_M4_OK;
    }
}

int32_t dfm_m4_prefault_buffers(
    DfmM4Stream *st,
    const DfmM4BufBinding *bufs,
    uint32_t num_bufs,
    uint64_t *out_pages,
    uint64_t *out_bytes,
    uint64_t *out_completed_seq
) {
    if (out_pages) *out_pages = 0u;
    if (out_bytes) *out_bytes = 0u;
    if (out_completed_seq) *out_completed_seq = st ? st->last_valid_seq : 0u;
    if (num_bufs == 0u) return DFM_M4_OK;
    if (!st || !bufs) return DFM_M4_E_BOUNDS;
    if (st->first_failed_seq != 0u) return DFM_M4_E_GPU;
    DfmM4Ctx *ctx = st->ctx;
    if (!ctx || !ctx->prefault_sink || ctx->psos[DFM_M4_K_PREFAULT_PAGES] == NULL) {
        return DFM_M4_E_UNSUPPORTED;
    }

    @autoreleasepool {
        dfm_m4_residency_heartbeat(ctx, clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
        if (st->m4_q != NULL) {
            return dfm_m4_q4_prefault_buffers(
                st, bufs, num_bufs, out_pages, out_bytes, out_completed_seq
            );
        }
        if (st->open_cb != NULL) {
            int32_t frc = dfm_m4_stream_flush(st, out_completed_seq);
            if (frc != DFM_M4_OK) return frc;
        }
        while (st->inflight_count > 0u) {
            dfm_m4_wait_oldest_inflight(st);
        }
        if (st->first_failed_seq != 0u) {
            if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
            return DFM_M4_E_GPU;
        }

        __unsafe_unretained id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
        __unsafe_unretained id<MTLBuffer> sink = (__bridge id<MTLBuffer>)ctx->prefault_sink;
        __unsafe_unretained id<MTLComputePipelineState> pso =
            (__bridge id<MTLComputePipelineState>)ctx->psos[DFM_M4_K_PREFAULT_PAGES];

        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (cb == nil) return DFM_M4_E_ENCODE;
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        if (enc == nil) return DFM_M4_E_ENCODE;

        [enc setComputePipelineState:pso];
        uint64_t total_pages = 0u;
        uint64_t total_bytes = 0u;
        uint32_t dispatched = 0u;

        for (uint32_t i = 0u; i < num_bufs; i++) {
            const DfmM4BufBinding *b = &bufs[i];
            if (!b->supported || b->mtl_buf == NULL || b->logical_len == 0u) continue;
            if (b->base_offset >= b->mtl_cap) continue;
            uint64_t avail = b->mtl_cap - b->base_offset;
            uint64_t span = (b->logical_len < avail) ? b->logical_len : avail;
            if (span == 0u) continue;

            uint64_t np = (span + 16383u) / 16384u;
            M4PrefaultPagesParams pp;
            pp.num_pages = np;
            pp.pad0 = 0u;
            pp.pad1 = 0u;
            __unsafe_unretained id<MTLBuffer> mbuf = (__bridge id<MTLBuffer>)b->mtl_buf;
            [enc setBuffer:mbuf offset:(NSUInteger)b->base_offset atIndex:0u];
            [enc setBuffer:sink offset:0u atIndex:1u];
            [enc setBytes:&pp length:sizeof(pp) atIndex:2u];
            uint64_t gx = dfm_m4_ceil_div_u64(np, 256u);
            if (gx > 256u) gx = 256u;
            if (gx == 0u) gx = 1u;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)gx, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            total_pages += np;
            total_bytes += span;
            dispatched++;
        }

        [enc endEncoding];
        if (dispatched > 0u) {
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                st->first_failed_seq = st->last_valid_seq + 1u;
                if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
                return DFM_M4_E_GPU;
            }
        }
        if (out_pages) *out_pages = total_pages;
        if (out_bytes) *out_bytes = total_bytes;
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return DFM_M4_OK;
    }
}
