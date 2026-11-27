#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define NUM_THREADS 4

static double eval_a(int64_t i, int64_t j) {
    int64_t ij = i + j;
    return 1.0 / (double)((ij * (ij + 1)) / 2 + i + 1);
}

static void eval_av(int64_t n, int64_t start_i, int64_t end_i, const double *v, double *out) {
    for (int64_t i = start_i; i < end_i; i++) {
        double sum = 0.0;
        for (int64_t j = 0; j < n; j++) {
            sum += eval_a(i, j) * v[j];
        }
        out[i] = sum;
    }
}

static void eval_atv(int64_t n, int64_t start_i, int64_t end_i, const double *v, double *out) {
    for (int64_t i = start_i; i < end_i; i++) {
        double sum = 0.0;
        for (int64_t j = 0; j < n; j++) {
            sum += eval_a(j, i) * v[j];
        }
        out[i] = sum;
    }
}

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
    double *u;
    double *v;
    double *tmp;
    struct Barrier *bar;
};

static void *worker_fn(void *arg) {
    struct WorkerCtx *ctx = (struct WorkerCtx *)arg;
    int64_t start = (ctx->n * ctx->tid) / NUM_THREADS;
    int64_t end = (ctx->n * (ctx->tid + 1)) / NUM_THREADS;
    for (int it = 0; it < 10; it++) {
        eval_av(ctx->n, start, end, ctx->u, ctx->tmp);
        barrier_wait(ctx->bar);
        eval_atv(ctx->n, start, end, ctx->tmp, ctx->v);
        barrier_wait(ctx->bar);
        eval_av(ctx->n, start, end, ctx->v, ctx->tmp);
        barrier_wait(ctx->bar);
        eval_atv(ctx->n, start, end, ctx->tmp, ctx->u);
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

    struct Barrier bar;
    barrier_init(&bar, NUM_THREADS);
    pthread_t th[NUM_THREADS];
    struct WorkerCtx ctx[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++) {
        ctx[t] = (struct WorkerCtx){t, n, u, v, tmp, &bar};
        pthread_create(&th[t], NULL, worker_fn, &ctx[t]);
    }
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(th[t], NULL);
    }

    double v_bv = 0.0, vv = 0.0;
    for (int64_t i = 0; i < n; i++) {
        v_bv += u[i] * v[i];
        vv += v[i] * v[i];
    }
    printf("%.9f\n", sqrt(v_bv / vv));
    free(u);
    free(v);
    free(tmp);
    return 0;
}
