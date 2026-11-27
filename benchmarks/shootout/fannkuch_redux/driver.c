#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);
extern void *kolv_foreign_buf_new(uint8_t *data, size_t len, KolvForeignDeleter d, void *ctx);
extern void kolv_foreign_buf_release(void *buf);
extern void kolv_fannkuch_run(int64_t n, void *perm, void *perm1, void *count, void *out_stats);

int main(int argc, char **argv) {
    int64_t n = argc > 1 ? strtoll(argv[1], NULL, 10) : 10;
    if (n < 1 || n > 16) {
        return 1;
    }

    int64_t perm[16] = {0};
    int64_t perm1[16] = {0};
    int64_t count[16] = {0};
    int64_t stats[2] = {0, 0};

    void *fperm = kolv_foreign_buf_new((uint8_t *)perm, (size_t)n, NULL, NULL);
    void *fperm1 = kolv_foreign_buf_new((uint8_t *)perm1, (size_t)n, NULL, NULL);
    void *fcount = kolv_foreign_buf_new((uint8_t *)count, (size_t)n, NULL, NULL);
    void *fstats = kolv_foreign_buf_new((uint8_t *)stats, 2, NULL, NULL);

    kolv_fannkuch_run(n, fperm, fperm1, fcount, fstats);
    printf("%lld\nPfannkuchen(%lld) = %lld\n",
           (long long)stats[0],
           (long long)n,
           (long long)stats[1]);

    kolv_foreign_buf_release(fperm);
    kolv_foreign_buf_release(fperm1);
    kolv_foreign_buf_release(fcount);
    kolv_foreign_buf_release(fstats);
    return 0;
}
