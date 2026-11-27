#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define NUM_THREADS 8
#define DATA_LEN 4096
#define CHUNK_LEN 32

struct SharedBuf {
    _Atomic int64_t rc;
    int64_t *data;
    int64_t len;
};

static inline void shared_retain(struct SharedBuf *b) {
    atomic_fetch_add_explicit(&b->rc, 1, memory_order_relaxed);
}

static inline void shared_release(struct SharedBuf *b) {
    atomic_fetch_sub_explicit(&b->rc, 1, memory_order_release);
}

static int64_t read_chunk_rc(struct SharedBuf *b, int64_t start, int64_t count) {
    shared_retain(b);
    int64_t acc = 0;
    for (int64_t i = 0; i < count; i++) {
        acc += b->data[start + i];
    }
    shared_release(b);
    return acc;
}

struct WorkerCtx {
    int tid;
    int64_t iters;
    struct SharedBuf *buf;
    pthread_mutex_t *mu;
    int64_t *state;
    int64_t out_sum;
};

static void *worker_fn(void *arg) {
    struct WorkerCtx *ctx = (struct WorkerCtx *)arg;
    int64_t sum = 0;
    for (int64_t it = 0; it < ctx->iters; it++) {
        int64_t start = ((it * 13 + ctx->tid * 37) % (DATA_LEN - CHUNK_LEN));
        sum = (sum + read_chunk_rc(ctx->buf, start, CHUNK_LEN)) % 1000000007;
        if ((it & 255) == 0) {
            pthread_mutex_lock(ctx->mu);
            int64_t prev = ctx->state[ctx->tid];
            int64_t next = (prev * 131 + it * 17 + ctx->tid + 1) % 1000000007;
            ctx->state[ctx->tid] = next;
            ctx->state[8] = (ctx->state[8] + next) % 1000000007;
            pthread_mutex_unlock(ctx->mu);
            sum = (sum + next) % 1000000007;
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
    struct SharedBuf buf = {.rc = 1, .data = data, .len = DATA_LEN};
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    int64_t state[16] = {0};

    pthread_t th[NUM_THREADS];
    struct WorkerCtx ctx[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++) {
        ctx[t] = (struct WorkerCtx){t, iters, &buf, &mu, state, 0};
        pthread_create(&th[t], NULL, worker_fn, &ctx[t]);
    }
    int64_t total = 0;
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(th[t], NULL);
        total = (total + ctx[t].out_sum) % 1000000007;
    }
    printf("rc_contention checksum=%lld state8=%lld\n",
           (long long)total,
           (long long)state[8]);
    free(data);
    return 0;
}
