#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);
extern void *kolv_foreign_buf_new(uint8_t *data, size_t len, KolvForeignDeleter d, void *ctx);
extern void kolv_foreign_buf_release(void *buf);
extern size_t kolv_alloc_count(void);
extern void kolv_reset_alloc_count(void);

extern void kolv_graph_init(int64_t n, void *edge0, void *edge1);
extern double kolv_pagerank_passes(
    int64_t n,
    int64_t passes,
    void *edge0,
    void *edge1,
    void *pr_cur,
    void *pr_next
);
extern void kolv_tarjan_scc(
    int64_t n,
    void *edge0,
    void *edge1,
    void *idx,
    void *low,
    void *on_stack,
    void *dfs_u,
    void *dfs_state,
    void *scc_stack,
    void *out_stats
);

int main(int argc, char **argv) {
    int64_t n = argc > 1 ? strtoll(argv[1], NULL, 10) : 1000000;
    size_t un = (size_t)n;

    int64_t *edge0 = (int64_t *)malloc(un * sizeof(int64_t));
    int64_t *edge1 = (int64_t *)malloc(un * sizeof(int64_t));
    double *pr_cur = (double *)malloc(un * sizeof(double));
    double *pr_next = (double *)malloc(un * sizeof(double));
    int64_t *idx = (int64_t *)malloc(un * sizeof(int64_t));
    int64_t *low = (int64_t *)malloc(un * sizeof(int64_t));
    int64_t *on_stack = (int64_t *)malloc(un * sizeof(int64_t));
    int64_t *dfs_u = (int64_t *)malloc(un * sizeof(int64_t));
    int64_t *dfs_state = (int64_t *)malloc(un * sizeof(int64_t));
    int64_t *scc_stack = (int64_t *)malloc(un * sizeof(int64_t));
    int64_t stats[2] = {0, 0};

    void *fe0 = kolv_foreign_buf_new((uint8_t *)edge0, un, NULL, NULL);
    void *fe1 = kolv_foreign_buf_new((uint8_t *)edge1, un, NULL, NULL);
    void *fpr0 = kolv_foreign_buf_new((uint8_t *)pr_cur, un, NULL, NULL);
    void *fpr1 = kolv_foreign_buf_new((uint8_t *)pr_next, un, NULL, NULL);
    void *fidx = kolv_foreign_buf_new((uint8_t *)idx, un, NULL, NULL);
    void *flow = kolv_foreign_buf_new((uint8_t *)low, un, NULL, NULL);
    void *fos = kolv_foreign_buf_new((uint8_t *)on_stack, un, NULL, NULL);
    void *fdu = kolv_foreign_buf_new((uint8_t *)dfs_u, un, NULL, NULL);
    void *fds = kolv_foreign_buf_new((uint8_t *)dfs_state, un, NULL, NULL);
    void *fss = kolv_foreign_buf_new((uint8_t *)scc_stack, un, NULL, NULL);
    void *fstats = kolv_foreign_buf_new((uint8_t *)stats, 2, NULL, NULL);

    kolv_reset_alloc_count();
    kolv_graph_init(n, fe0, fe1);
    double pr_sum = kolv_pagerank_passes(n, 5, fe0, fe1, fpr0, fpr1);
    kolv_tarjan_scc(n, fe0, fe1, fidx, flow, fos, fdu, fds, fss, fstats);
    size_t inner_allocs = kolv_alloc_count();

    if (getenv("KOLV_REPORT_ALLOCS") != NULL) {
        fprintf(stderr, "KOLV_INNER_ALLOCS=%zu\n", inner_allocs);
    }
    if (inner_allocs != 0) {
        fprintf(stderr, "FAIL: deep_graph_arena inner_allocs=%zu\n", inner_allocs);
        return 2;
    }

    printf("deep_graph_arena n=%lld scc=%lld max_scc=%lld pr_sum=%.9f\n",
           (long long)n,
           (long long)stats[0],
           (long long)stats[1],
           pr_sum);

    kolv_foreign_buf_release(fe0);
    kolv_foreign_buf_release(fe1);
    kolv_foreign_buf_release(fpr0);
    kolv_foreign_buf_release(fpr1);
    kolv_foreign_buf_release(fidx);
    kolv_foreign_buf_release(flow);
    kolv_foreign_buf_release(fos);
    kolv_foreign_buf_release(fdu);
    kolv_foreign_buf_release(fds);
    kolv_foreign_buf_release(fss);
    kolv_foreign_buf_release(fstats);
    free(edge0);
    free(edge1);
    free(pr_cur);
    free(pr_next);
    free(idx);
    free(low);
    free(on_stack);
    free(dfs_u);
    free(dfs_state);
    free(scc_stack);
    return 0;
}
