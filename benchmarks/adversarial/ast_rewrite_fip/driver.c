#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern size_t kolv_alloc_count(void);
extern void kolv_reset_alloc_count(void);

extern void *kolv_expr_build(int64_t depth, int64_t seed);
extern void *kolv_expr_rewrite(void *e);
extern int64_t kolv_expr_eval(void *e);
extern void kolv_expr_free(void *e);

int main(int argc, char **argv) {
    int64_t depth = argc > 1 ? strtoll(argv[1], NULL, 10) : 18;
    int64_t passes = argc > 2 ? strtoll(argv[2], NULL, 10) : 20;

    void *root = kolv_expr_build(depth, 17);

    kolv_reset_alloc_count();
    for (int64_t p = 0; p < passes; p++) {
        root = kolv_expr_rewrite(root);
    }
    size_t inner_allocs = kolv_alloc_count();

    if (getenv("KOLV_REPORT_ALLOCS") != NULL) {
        fprintf(stderr, "KOLV_INNER_ALLOCS=%zu\n", inner_allocs);
    }
    if (inner_allocs != 0) {
        fprintf(stderr, "FAIL: ast_rewrite_fip inner_allocs=%zu\n", inner_allocs);
        return 2;
    }

    int64_t checksum = kolv_expr_eval(root);
    printf("ast_rewrite_fip depth=%lld passes=%lld checksum=%lld\n",
           (long long)depth,
           (long long)passes,
           (long long)checksum);

    kolv_expr_free(root);
    return 0;
}
