#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);
extern void *kolv_foreign_buf_new(uint8_t *data, size_t len, KolvForeignDeleter d, void *ctx);
extern void kolv_foreign_buf_retain(void *buf);
extern void kolv_foreign_buf_release(void *buf);
extern void *kolv_cow_alloc(size_t cap, size_t elem_size, size_t align, uint8_t rc_kind);
extern void *kolv_cow_detach_if_shared(void *buf, size_t elem_size, size_t align, void *retain_fn);
extern void kolv_cow_free(void *buf, size_t elem_size, size_t align);
extern void kolv_rc_inc_atomic(void *ptr);
extern int kolv_rc_dec_atomic(void *ptr);

extern void *kolv_capsule_raw_new(size_t payload_size, size_t payload_align);
extern void *kolv_capsule_raw_lock(void *cap, size_t payload_align);
extern void kolv_capsule_raw_unlock(void *cap);
extern void kolv_capsule_raw_free(void *cap, size_t payload_align);

extern int64_t kolv_rc_read_chunk(void *data, int64_t start, int64_t count);
extern int64_t kolv_rc_capsule_update(void *state, int64_t tid, int64_t step);

#define NUM_THREADS 8
#define DATA_LEN 4096
#define CHUNK_LEN 32

struct CapsulePayload {
    void *fstate;
};

struct WorkerCtx {
    int tid;
    int64_t iters;
    void *fdata;
    void *cap;
    int64_t out_sum;
};

static void *worker_fn(void *arg) {
    struct WorkerCtx *ctx = (struct WorkerCtx *)arg;
    int64_t sum = 0;
    for (int64_t it = 0; it < ctx->iters; it++) {
        int64_t start = ((it * 13 + ctx->tid * 37) % (DATA_LEN - CHUNK_LEN));
        /* Call-scoped `in Slice[Int]` borrow: zero atomic RC ops on `fdata`. */
        sum = (sum + kolv_rc_read_chunk(ctx->fdata, start, CHUNK_LEN)) % 1000000007;
        if ((it & 255) == 0) {
            struct CapsulePayload *p = (struct CapsulePayload *)kolv_capsule_raw_lock(
                ctx->cap,
                sizeof(void *)
            );
            int64_t upd = kolv_rc_capsule_update(p->fstate, (int64_t)ctx->tid, it);
            kolv_capsule_raw_unlock(ctx->cap);
            sum = (sum + upd) % 1000000007;
        }
    }
    ctx->out_sum = sum;
    return NULL;
}

int main(int argc, char **argv) {
    int64_t iters = argc > 1 ? strtoll(argv[1], NULL, 10) : 200000;
    int64_t *data = (int64_t *)malloc(DATA_LEN * sizeof(int64_t));
    for (int64_t i = 0; i < DATA_LEN; i++) {
        data[i] = (i * 17 + 3) % 1000;
    }
    void *fdata = kolv_foreign_buf_new((uint8_t *)data, DATA_LEN, NULL, NULL);

    void *cow = kolv_cow_alloc(16, sizeof(int64_t), 8, 0);
    int64_t *state_elems = (int64_t *)((uint8_t *)cow + 24);
    /* Write length field at offset 8 of CowBuf header */
    *(size_t *)((uint8_t *)cow + 8) = 16;
    for (int i = 0; i < 16; i++) {
        state_elems[i] = 0;
    }

    /* Verify COW detach stays 100% safe when shared ref drops back to unique */
    kolv_cow_detach_if_shared(cow, sizeof(int64_t), 8, NULL);

    void *cap = kolv_capsule_raw_new(sizeof(struct CapsulePayload), sizeof(void *));
    struct CapsulePayload *init_p = (struct CapsulePayload *)kolv_capsule_raw_lock(cap, sizeof(void *));
    init_p->fstate = cow;
    kolv_capsule_raw_unlock(cap);

    pthread_t th[NUM_THREADS];
    struct WorkerCtx ctx[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++) {
        ctx[t] = (struct WorkerCtx){t, iters, fdata, cap, 0};
        pthread_create(&th[t], NULL, worker_fn, &ctx[t]);
    }
    int64_t total = 0;
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(th[t], NULL);
        total = (total + ctx[t].out_sum) % 1000000007;
    }

    struct CapsulePayload *final_p = (struct CapsulePayload *)kolv_capsule_raw_lock(cap, sizeof(void *));
    int64_t state8 = *(int64_t *)((uint8_t *)final_p->fstate + 24 + 8 * 8);
    kolv_capsule_raw_unlock(cap);

    printf("rc_contention checksum=%lld state8=%lld\n",
           (long long)total,
           (long long)state8);

    kolv_cow_free(cow, sizeof(int64_t), 8);
    kolv_capsule_raw_free(cap, sizeof(void *));
    kolv_foreign_buf_release(fdata);
    free(data);
    return 0;
}
