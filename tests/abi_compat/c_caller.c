#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint64_t raw;
} KolvBufHeader;

typedef struct {
    KolvBufHeader header;
    size_t len;
    size_t cap;
} KolvCowBuf;

typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);

typedef struct {
    KolvBufHeader header;
    uint8_t *data;
    size_t len;
    KolvForeignDeleter deleter;
    void *deleter_ctx;
} KolvForeignBuf;

typedef struct {
    uint64_t tag;
    void *ctx;
} KolvHandlerFrame;

typedef struct ArrowSchema {
    const char *format;
    const char *name;
    const char *metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema **children;
    struct ArrowSchema *dictionary;
    void (*release)(struct ArrowSchema *);
    void *private_data;
} ArrowSchema;

typedef struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    void (*release)(struct ArrowArray *);
    void *private_data;
} ArrowArray;

typedef struct {
    ArrowArray array;
    int64_t device_id;
    int32_t device_type;
    void *sync_event;
    int64_t reserved[3];
} ArrowDeviceArray;

typedef struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream *, struct ArrowSchema *);
    int (*get_next)(struct ArrowArrayStream *, struct ArrowArray *);
    const char *(*get_last_error)(struct ArrowArrayStream *);
    void (*release)(struct ArrowArrayStream *);
    void *private_data;
} ArrowArrayStream;

typedef struct {
    int32_t device_type;
    int32_t device_id;
} DLDevice;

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
    void (*deleter)(struct DLManagedTensor *);
} DLManagedTensor;

typedef struct {
    uint32_t major;
    uint32_t minor;
} DLPackVersion;

typedef struct DLManagedTensorVersioned {
    DLPackVersion version;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensorVersioned *);
    uint64_t flags;
    DLTensor dl_tensor;
} DLManagedTensorVersioned;

typedef struct {
    KolvBufHeader header;
    int64_t a;
    int64_t b;
    int64_t c;
} KolvTripleSlot;

/* Compile-time ABI layout assertions matching docs/abi.md v1.0.0 on 64-bit targets */
_Static_assert(sizeof(KolvBufHeader) == 8, "BufHeader must be 8 bytes");
_Static_assert(_Alignof(KolvBufHeader) == 8, "BufHeader align must be 8");
_Static_assert(sizeof(KolvCowBuf) == 24, "CowBuf must be 24 bytes");
_Static_assert(_Alignof(KolvCowBuf) == 8, "CowBuf align must be 8");
_Static_assert(offsetof(KolvCowBuf, len) == 8, "CowBuf.len offset");
_Static_assert(offsetof(KolvCowBuf, cap) == 16, "CowBuf.cap offset");
_Static_assert(sizeof(KolvForeignBuf) == 40, "ForeignBuf must be 40 bytes");
_Static_assert(_Alignof(KolvForeignBuf) == 8, "ForeignBuf align must be 8");
_Static_assert(offsetof(KolvForeignBuf, data) == 8, "ForeignBuf.data offset");
_Static_assert(offsetof(KolvForeignBuf, len) == 16, "ForeignBuf.len offset");
_Static_assert(offsetof(KolvForeignBuf, deleter) == 24, "ForeignBuf.deleter offset");
_Static_assert(offsetof(KolvForeignBuf, deleter_ctx) == 32, "ForeignBuf.deleter_ctx offset");
_Static_assert(sizeof(KolvHandlerFrame) == 16, "HandlerFrame must be 16 bytes");
_Static_assert(sizeof(ArrowSchema) == 72, "ArrowSchema must be 72 bytes");
_Static_assert(sizeof(ArrowArray) == 80, "ArrowArray must be 80 bytes");
_Static_assert(sizeof(ArrowDeviceArray) == 128, "ArrowDeviceArray must be 128 bytes");
_Static_assert(sizeof(ArrowArrayStream) == 40, "ArrowArrayStream must be 40 bytes");
_Static_assert(sizeof(DLDevice) == 8, "DLDevice must be 8 bytes");
_Static_assert(sizeof(DLDataType) == 4, "DLDataType must be 4 bytes");
_Static_assert(sizeof(DLTensor) == 48, "DLTensor must be 48 bytes");
_Static_assert(sizeof(DLManagedTensor) == 64, "DLManagedTensor must be 64 bytes");
_Static_assert(sizeof(DLPackVersion) == 8, "DLPackVersion must be 8 bytes");
_Static_assert(sizeof(DLManagedTensorVersioned) == 80, "DLManagedTensorVersioned must be 80 bytes");

/* Runtime core C-ABI symbols */
extern void *kolv_alloc(size_t size, size_t align);
extern void kolv_free(void *ptr, size_t size, size_t align);
extern size_t kolv_alloc_count(void);
extern void kolv_reset_alloc_count(void);
extern void kolv_rc_inc_local(KolvBufHeader *hdr);
extern bool kolv_rc_dec_local(KolvBufHeader *hdr);
extern void kolv_rc_inc_atomic(KolvBufHeader *hdr);
extern bool kolv_rc_dec_atomic(KolvBufHeader *hdr);
extern KolvCowBuf *kolv_cow_alloc(size_t cap, size_t elem_size, size_t elem_align, uint8_t kind);
extern KolvCowBuf *kolv_cow_detach_if_shared(
    KolvCowBuf *buf,
    size_t elem_size,
    size_t elem_align,
    void *copy_fn
);
extern void kolv_cow_free(KolvCowBuf *buf, size_t elem_size, size_t elem_align);
extern KolvForeignBuf *kolv_foreign_buf_new(
    uint8_t *data,
    size_t len,
    KolvForeignDeleter deleter,
    void *deleter_ctx
);
extern void kolv_foreign_buf_retain(KolvForeignBuf *buf);
extern void kolv_foreign_buf_release(KolvForeignBuf *buf);

#ifdef KOLV_TEST_SCHED
extern void *kolv_capsule_raw_new(size_t payload_size, size_t payload_align);
extern void *kolv_capsule_raw_lock(void *cap, size_t payload_align);
extern void kolv_capsule_raw_unlock(void *cap);
extern void kolv_capsule_raw_free(void *cap, size_t payload_align);
extern void kolv_handler_push(uint64_t tag, void *ctx);
extern bool kolv_handler_pop(uint64_t expected_tag);
extern void *kolv_handler_lookup(uint64_t tag);
#endif

/* Kolv-compiled module ABI symbols */
extern int64_t abi_add_mul(int64_t a, int64_t b);
extern double abi_fma_scalar(double a, double b, double c);
extern void abi_vec_scale(void *dst, void *src, int64_t n, double scale);
extern void abi_make_triple(int64_t x, KolvTripleSlot *out_triple);
extern void *abi_build_tree(int64_t depth, int64_t val);
extern void *abi_mirror_tree(void *tree);
extern int64_t abi_leftmost(void *tree);
extern int64_t abi_rightmost(void *tree);

static size_t g_foreign_freed = 0;

static void test_foreign_deleter(void *ctx, uint8_t *data, size_t len) {
    (void)ctx;
    (void)len;
    g_foreign_freed += 1;
    free(data);
}

static void free_kolv_tree(uint8_t *node) {
    if (!node) return;
    int64_t tag = *(int64_t *)(node + 8);
    if (tag == 1) {
        uint8_t *left = *(uint8_t **)(node + 16);
        uint8_t *right = *(uint8_t **)(node + 24);
        free_kolv_tree(left);
        free_kolv_tree(right);
    }
    kolv_free(node, 32, 8);
}

int main(void) {
    if (abi_add_mul(6, 7) != (6 + 7) * 3) {
        fprintf(stderr, "abi_add_mul failed\n");
        return 1;
    }
    if (fabs(abi_fma_scalar(2.5, 4.0, 1.5) - 11.5) > 1e-12) {
        fprintf(stderr, "abi_fma_scalar failed\n");
        return 2;
    }

    /* Zero-copy ForeignBuf -> Slice[F64] */
    const int64_t n = 8;
    double *src = (double *)calloc((size_t)n, sizeof(double));
    double *dst = (double *)calloc((size_t)n, sizeof(double));
    if (!src || !dst) return 3;
    for (int64_t i = 0; i < n; ++i) {
        src[i] = (double)(i + 1);
    }
    KolvForeignBuf *fsrc = kolv_foreign_buf_new((uint8_t *)src, (size_t)n, test_foreign_deleter, NULL);
    KolvForeignBuf *fdst = kolv_foreign_buf_new((uint8_t *)dst, (size_t)n, test_foreign_deleter, NULL);
    if (!fsrc || !fdst) return 4;

    kolv_reset_alloc_count();
    abi_vec_scale(fdst, fsrc, n, 2.5);
    if (kolv_alloc_count() != 0) {
        fprintf(stderr, "abi_vec_scale allocated unexpectedly: %zu\n", kolv_alloc_count());
        return 5;
    }
    for (int64_t i = 0; i < n; ++i) {
        if (fabs(dst[i] - (double)(i + 1) * 2.5) > 1e-12) {
            fprintf(stderr, "abi_vec_scale mismatch at %lld\n", (long long)i);
            return 6;
        }
    }
    kolv_foreign_buf_retain(fsrc);
    kolv_foreign_buf_release(fsrc);
    if (g_foreign_freed != 0) return 7;
    kolv_foreign_buf_release(fsrc);
    kolv_foreign_buf_release(fdst);
    if (g_foreign_freed != 2) return 8;

    /* CowBuf uniqueness fast path and rc == 2 copy-detach */
    KolvCowBuf *cow = kolv_cow_alloc(4, sizeof(double), _Alignof(double), 0);
    if (!cow) return 9;
    cow->len = 2;
    double *cow_data = (double *)((uint8_t *)cow + sizeof(KolvCowBuf));
    cow_data[0] = 3.0;
    cow_data[1] = 4.0;
    kolv_reset_alloc_count();
    KolvCowBuf *same = kolv_cow_detach_if_shared(cow, sizeof(double), _Alignof(double), NULL);
    if (same != cow || kolv_alloc_count() != 0) {
        fprintf(stderr, "unique cow fast-path failed\n");
        return 10;
    }
    kolv_rc_inc_local(&cow->header);
    KolvCowBuf *detached = kolv_cow_detach_if_shared(cow, sizeof(double), _Alignof(double), NULL);
    if (!detached || detached == cow || kolv_alloc_count() != 1) {
        fprintf(stderr, "shared cow detach failed\n");
        return 11;
    }
    if ((cow->header.raw & ((1ULL << 56) - 1ULL)) != 1ULL) return 12;
    if ((detached->header.raw & ((1ULL << 56) - 1ULL)) != 1ULL) return 13;
    kolv_cow_free(cow, sizeof(double), _Alignof(double));
    kolv_cow_free(detached, sizeof(double), _Alignof(double));

    /* DPS large struct return (> 16 bytes) */
    KolvTripleSlot slot;
    slot.header.raw = (3ULL << 62) | 1ULL;
    slot.a = 0;
    slot.b = 0;
    slot.c = 0;
    abi_make_triple(10, &slot);
    if (slot.a != 10 || slot.b != 20 || slot.c != 35) {
        fprintf(stderr, "DPS triple mismatch: (%lld, %lld, %lld)\n",
                (long long)slot.a, (long long)slot.b, (long long)slot.c);
        return 14;
    }

    /* @fip Tree build + mirror with zero fresh heap allocations */
    void *tree = abi_build_tree(3, 1);
    int64_t left0 = abi_leftmost(tree);
    int64_t right0 = abi_rightmost(tree);
    if (left0 == right0) return 15;
    kolv_reset_alloc_count();
    void *mirrored = abi_mirror_tree(tree);
    if (kolv_alloc_count() != 0) {
        fprintf(stderr, "@fip abi_mirror_tree allocated %zu times\n", kolv_alloc_count());
        return 16;
    }
    if (abi_leftmost(mirrored) != right0 || abi_rightmost(mirrored) != left0) {
        fprintf(stderr, "mirrored tree mismatch\n");
        return 17;
    }
    free_kolv_tree((uint8_t *)mirrored);

    /* Atomic RC C-ABI check */
    KolvBufHeader ahdr = { .raw = (1ULL << 62) | 1ULL };
    kolv_rc_inc_atomic(&ahdr);
    if (kolv_rc_dec_atomic(&ahdr)) return 18;
    if (!kolv_rc_dec_atomic(&ahdr)) return 19;

#ifdef KOLV_TEST_SCHED
    void *cap = kolv_capsule_raw_new(sizeof(int64_t), _Alignof(int64_t));
    if (!cap) return 20;
    int64_t *payload = (int64_t *)kolv_capsule_raw_lock(cap, _Alignof(int64_t));
    *payload = 777;
    kolv_capsule_raw_unlock(cap);
    payload = (int64_t *)kolv_capsule_raw_lock(cap, _Alignof(int64_t));
    if (*payload != 777) return 21;
    kolv_capsule_raw_unlock(cap);
    kolv_capsule_raw_free(cap, _Alignof(int64_t));

    int64_t hval = 99;
    kolv_handler_push(42, &hval);
    if (kolv_handler_lookup(42) != &hval) return 22;
    if (!kolv_handler_pop(42)) return 23;
#endif

    return 0;
}
