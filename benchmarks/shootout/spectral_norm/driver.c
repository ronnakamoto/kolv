#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);
extern void *kolv_foreign_buf_new(uint8_t *data, size_t len, KolvForeignDeleter d, void *ctx);
extern void kolv_foreign_buf_release(void *buf);

extern void kolv_spectral_av(int64_t n, int64_t start_i, int64_t end_i, void *v, void *out);
extern void kolv_spectral_atv(int64_t n, int64_t start_i, int64_t end_i, void *v, void *out);
extern double kolv_spectral_norm_reduce(int64_t n, void *u, void *v);

#define NUM_THREADS 4

struct Barrier {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int count;
    int trip;
    int gen;
};

static void barrier_init(struct Barrier *b, int count) {
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
    b->trip = 0;
    b->gen = 0;
}

static void barrier_wait(struct Barrier *b) {
    pthread_mutex_lock(&b->mu);
    int g = b->gen;
    b->trip++;
    if (b->trip == b->count) {
        b->trip = 0;
        b->gen++;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (g == b->gen) {
            pthread_cond_wait(&b->cv, &b->mu);
        }
    }
    pthread_mutex_unlock(&b->mu);
}

struct WorkerCtx {
    int tid;
    int64_t n;
    void *fu;
    void *fv;
    void *ftmp;
    struct Barrier *bar;
};

static void *worker_fn(void *arg) {
    struct WorkerCtx *ctx = (struct WorkerCtx *)arg;
    int64_t start = (ctx->n * ctx->tid) / NUM_THREADS;
    int64_t end = (ctx->n * (ctx->tid + 1)) / NUM_THREADS;
    for (int it = 0; it < 10; it++) {
        kolv_spectral_av(ctx->n, start, end, ctx->fu, ctx->ftmp);
        barrier_wait(ctx->bar);
        kolv_spectral_atv(ctx->n, start, end, ctx->ftmp, ctx->fv);
        barrier_wait(ctx->bar);
        kolv_spectral_av(ctx->n, start, end, ctx->fv, ctx->ftmp);
        barrier_wait(ctx->bar);
        kolv_spectral_atv(ctx->n, start, end, ctx->ftmp, ctx->fu);
        barrier_wait(ctx->bar);
    }
    return NULL;
}

int main(int argc, char **argv) {
    int64_t n = argc > 1 ? strtoll(argv[1], NULL, 10) : 1000;
    double *u = (double *)malloc((size_t)n * sizeof(double));
    double *v = (double *)calloc((size_t)n, sizeof(double));
    double *tmp = (double *)calloc((size_t)n, sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        u[i] = 1.0;
    }

    void *fu = kolv_foreign_buf_new((uint8_t *)u, (size_t)n, NULL, NULL);
    void *fv = kolv_foreign_buf_new((uint8_t *)v, (size_t)n, NULL, NULL);
    void *ftmp = kolv_foreign_buf_new((uint8_t *)tmp, (size_t)n, NULL, NULL);

    struct Barrier bar;
    barrier_init(&bar, NUM_THREADS);
    pthread_t th[NUM_THREADS];
    struct WorkerCtx ctx[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++) {
        ctx[t] = (struct WorkerCtx){t, n, fu, fv, ftmp, &bar};
        pthread_create(&th[t], NULL, worker_fn, &ctx[t]);
    }
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(th[t], NULL);
    }

    printf("%.9f\n", kolv_spectral_norm_reduce(n, fu, fv));

    kolv_foreign_buf_release(fu);
    kolv_foreign_buf_release(fv);
    kolv_foreign_buf_release(ftmp);
    free(u);
    free(v);
    free(tmp);
    return 0;
}
