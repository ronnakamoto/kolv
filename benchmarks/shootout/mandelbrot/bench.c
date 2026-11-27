#pragma STDC FP_CONTRACT OFF
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define NUM_THREADS 4

struct WorkerCtx {
    int64_t n;
    int64_t start_y;
    int64_t end_y;
    uint8_t *out;
};

static void *worker_fn(void *arg) {
    struct WorkerCtx *ctx = (struct WorkerCtx *)arg;
    int64_t n = ctx->n;
    int64_t row_bytes = (n + 7) / 8;
    double inv_n = 2.0 / (double)n;
    for (int64_t y = ctx->start_y; y < ctx->end_y; y++) {
        double ci = (double)y * inv_n - 1.0;
        int64_t byte_acc = 0;
        int64_t bit_num = 0;
        int64_t byte_idx = y * row_bytes;
        for (int64_t x = 0; x < n; x++) {
            double cr = (double)x * inv_n - 1.5;
            double zr = 0.0, zi = 0.0, tr = 0.0, ti = 0.0;
            for (int iter = 0; iter < 50; iter++) {
                if (tr + ti > 4.0) {
                    break;
                }
                zi = 2.0 * zr * zi + ci;
                zr = tr - ti + cr;
                tr = zr * zr;
                ti = zi * zi;
            }
            byte_acc = (byte_acc << 1) | (tr + ti <= 4.0 ? 1 : 0);
            bit_num++;
            if (bit_num == 8) {
                ctx->out[byte_idx++] = (uint8_t)byte_acc;
                byte_acc = 0;
                bit_num = 0;
            }
        }
        if (bit_num > 0) {
            ctx->out[byte_idx] = (uint8_t)(byte_acc << (8 - bit_num));
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    int64_t n = argc > 1 ? strtoll(argv[1], NULL, 10) : 2000;
    int64_t row_bytes = (n + 7) / 8;
    int64_t total_bytes = row_bytes * n;
    uint8_t *buf = (uint8_t *)calloc((size_t)total_bytes, 1);

    pthread_t th[NUM_THREADS];
    struct WorkerCtx ctx[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++) {
        ctx[t] = (struct WorkerCtx){
            n,
            (n * t) / NUM_THREADS,
            (n * (t + 1)) / NUM_THREADS,
            buf,
        };
        pthread_create(&th[t], NULL, worker_fn, &ctx[t]);
    }
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(th[t], NULL);
    }

    int64_t digest = 0;
    int64_t ones = 0;
    for (int64_t i = 0; i < total_bytes; i++) {
        digest = (digest * 131 + (int64_t)buf[i]) % 2147483647;
        for (int b = 0; b < 8; b++) {
            ones += (buf[i] >> b) & 1;
        }
    }
    printf("P4 %lld %lld digest=%lld ones=%lld\n",
           (long long)n,
           (long long)n,
           (long long)digest,
           (long long)ones);
    free(buf);
    return 0;
}
