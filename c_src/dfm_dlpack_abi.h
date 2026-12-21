#ifndef DFM_DLPACK_ABI_H
#define DFM_DLPACK_ABI_H

#include <stddef.h>
#include <stdint.h>

/* ---------------- Official DLPack v0.8 / v1.0 C ABI ---------------- */

typedef enum {
    kDLCPU = 1,
    kDLCUDA = 2,
    kDLCUDAHost = 3,
    kDLOpenCL = 4,
    kDLVulkan = 7,
    kDLMetal = 8,
    kDLVPI = 9,
    kDLROCM = 10,
    kDLROCMHost = 11,
    kDLExtDev = 12,
    kDLCUDAManaged = 13,
    kDLOneAPI = 14,
    kDLWebGPU = 15,
    kDLHexagon = 16,
    kDLMAIA = 17
} DLDeviceType;

typedef struct {
    int32_t device_type;
    int32_t device_id;
} DLDevice;

typedef enum {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
    kDLOpaqueHandle = 3U,
    kDLBfloat = 4U,
    kDLComplex = 5U,
    kDLBool = 6U,
    kDLFloat8_e3m4 = 7U,
    kDLFloat8_e4m3 = 8U,
    kDLFloat8_e4m3b11fnuz = 9U,
    kDLFloat8_e4m3fn = 10U,
    kDLFloat8_e4m3fnuz = 11U,
    kDLFloat8_e5m2 = 12U,
    kDLFloat8_e5m2fnuz = 13U,
    kDLFloat8_e8m0fnu = 14U
} DLDataTypeCode;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensor *self);
} DLManagedTensor;

typedef struct {
    uint32_t major;
    uint32_t minor;
} DLPackVersion;

#define DLPACK_FLAG_BITMASK_READ_ONLY (1ULL << 0ULL)
#define DLPACK_FLAG_BITMASK_IS_COPIED (1ULL << 1ULL)

typedef struct DLManagedTensorVersioned {
    DLPackVersion version;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensorVersioned *self);
    uint64_t flags;
    DLTensor dl_tensor;
} DLManagedTensorVersioned;

/* Official DLPack C ABI layout pins. */
_Static_assert(sizeof(DLDevice) == 8, "DLDevice ABI size mismatch");
_Static_assert(sizeof(DLDataType) == 4, "DLDataType ABI size mismatch");
_Static_assert(sizeof(DLPackVersion) == 8, "DLPackVersion ABI size mismatch");
#if UINTPTR_MAX == UINT64_MAX
_Static_assert(sizeof(DLTensor) == 48, "DLTensor 64-bit ABI size mismatch");
_Static_assert(offsetof(DLTensor, data) == 0, "DLTensor.data offset mismatch");
_Static_assert(offsetof(DLTensor, device) == 8, "DLTensor.device offset mismatch");
_Static_assert(offsetof(DLTensor, ndim) == 16, "DLTensor.ndim offset mismatch");
_Static_assert(offsetof(DLTensor, dtype) == 20, "DLTensor.dtype offset mismatch");
_Static_assert(offsetof(DLTensor, shape) == 24, "DLTensor.shape offset mismatch");
_Static_assert(offsetof(DLTensor, strides) == 32, "DLTensor.strides offset mismatch");
_Static_assert(offsetof(DLTensor, byte_offset) == 40, "DLTensor.byte_offset offset mismatch");
_Static_assert(sizeof(DLManagedTensor) == 64, "DLManagedTensor 64-bit ABI size mismatch");
_Static_assert(offsetof(DLManagedTensor, manager_ctx) == 48, "DLManagedTensor.manager_ctx offset mismatch");
_Static_assert(offsetof(DLManagedTensor, deleter) == 56, "DLManagedTensor.deleter offset mismatch");
_Static_assert(sizeof(DLManagedTensorVersioned) == 80, "DLManagedTensorVersioned 64-bit ABI size mismatch");
_Static_assert(offsetof(DLManagedTensorVersioned, version) == 0, "DLManagedTensorVersioned.version offset mismatch");
_Static_assert(offsetof(DLManagedTensorVersioned, manager_ctx) == 8, "DLManagedTensorVersioned.manager_ctx offset mismatch");
_Static_assert(offsetof(DLManagedTensorVersioned, deleter) == 16, "DLManagedTensorVersioned.deleter offset mismatch");
_Static_assert(offsetof(DLManagedTensorVersioned, flags) == 24, "DLManagedTensorVersioned.flags offset mismatch");
_Static_assert(offsetof(DLManagedTensorVersioned, dl_tensor) == 32, "DLManagedTensorVersioned.dl_tensor offset mismatch");
#endif

#endif /* DFM_DLPACK_ABI_H */
