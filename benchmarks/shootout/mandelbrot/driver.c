#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);
extern void *kolv_foreign_buf_new(uint8_t *data, size_t len, KolvForeignDeleter d, void *ctx);
extern void kolv_foreign_buf_release(void *buf);

extern void kolv_mandelbrot_rows(int64_t n, int64_t start_y, int64_t end_y, void *out);
extern int64_t kolv_pbm_digest(void *out, int64_t total_bytes);
extern int64_t kolv_pbm_ones(void *out, int64_t total_bytes);

#define NUM_THREADS 4

struct WorkerCtx {
    int64_t n;
    int64_t start_y;
    int64_t end_y;
    void *fout;
};

static void *worker_fn(void *arg) {
    struct WorkerCtx *ctx = (struct WorkerCtx *)arg;
    kolv_mandelbrot_rows(ctx->n, ctx->start_y, ctx->end_y, ctx->fout);
    return NULL;
}

int main(int argc, char **argv) {
    int64_t n = argc > 1 ? strtoll(argv[1], NULL, 10) : 2000;
    int64_t row_bytes = (n + 7) / 8;
    int64_t total_bytes = row_bytes * n;
    uint8_t *buf = (uint8_t *)calloc((size_t)total_bytes, 1);
    void *fout = kolv_foreign_buf_new(buf, (size_t)total_bytes, NULL, NULL);

    pthread_t th[NUM_THREADS];
    struct WorkerCtx ctx[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++) {
        ctx[t] = (struct WorkerCtx){
            n,
            (n * t) / NUM_THREADS,
            (n * (t + 1)) / NUM_THREADS,
            fout,
        };
        pthread_create(&th[t], NULL, worker_fn, &ctx[t]);
    }
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(th[t], NULL);
    }

    int64_t digest = kolv_pbm_digest(fout, total_bytes);
    int64_t ones = kolv_pbm_ones(fout, total_bytes);
    printf("P4 %lld %lld digest=%lld ones=%lld\n",
           (long long)n,
           (long long)n,
           (long long)digest,
           (long long)ones);

    kolv_foreign_buf_release(fout);
    free(buf);
    return 0;
}
