#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);

extern void *kolv_foreign_buf_new(
    uint8_t *data,
    size_t len,
    KolvForeignDeleter deleter,
    void *deleter_ctx
);
extern void kolv_foreign_buf_release(void *buf);
extern size_t kolv_alloc_count(void);
extern void kolv_reset_alloc_count(void);
extern void matmul(void *a, void *b, void *c, int64_t n);

static size_t g_deleter_calls = 0;

static void count_free_deleter(void *ctx, uint8_t *data, size_t len) {
    (void)ctx;
    (void)len;
    g_deleter_calls += 1;
    free(data);
}

int main(void) {
    const int64_t n = 32;
    const size_t total = (size_t)(n * n);
    double *a = (double *)calloc(total, sizeof(double));
    double *b = (double *)calloc(total, sizeof(double));
    double *c = (double *)calloc(total, sizeof(double));
    if (!a || !b || !c) {
        fprintf(stderr, "oom allocating test buffers\n");
        return 1;
    }

    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            a[i * n + j] = (double)((i + j) % 7) + 0.5;
            b[i * n + j] = (double)((i * 3 + j) % 5) - 1.25;
        }
    }

    void *fa = kolv_foreign_buf_new((uint8_t *)a, total, count_free_deleter, NULL);
    void *fb = kolv_foreign_buf_new((uint8_t *)b, total, count_free_deleter, NULL);
    void *fc = kolv_foreign_buf_new((uint8_t *)c, total, count_free_deleter, NULL);
    if (!fa || !fb || !fc) {
        fprintf(stderr, "kolv_foreign_buf_new failed\n");
        return 2;
    }

    kolv_reset_alloc_count();
    matmul(fa, fb, fc, n);
    if (kolv_alloc_count() != 0) {
        fprintf(stderr, "expected 0 allocations during matmul, got %zu\n", kolv_alloc_count());
        return 3;
    }

    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double expected = 0.0;
            for (int64_t k = 0; k < n; ++k) {
                expected += a[i * n + k] * b[k * n + j];
            }
            if (fabs(c[i * n + j] - expected) > 1e-9) {
                fprintf(stderr, "mismatch at (%lld, %lld): got %f want %f\n",
                        (long long)i, (long long)j, c[i * n + j], expected);
                return 4;
            }
        }
    }

    kolv_foreign_buf_release(fa);
    kolv_foreign_buf_release(fb);
    kolv_foreign_buf_release(fc);

    if (g_deleter_calls != 3) {
        fprintf(stderr, "expected 3 deleter calls, got %zu\n", g_deleter_calls);
        return 5;
    }
    return 0;
}
