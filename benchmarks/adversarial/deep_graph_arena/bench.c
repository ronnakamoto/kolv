#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void graph_init(int64_t n, int64_t *edge0, int64_t *edge1) {
    for (int64_t u = 0; u < n; u++) {
        int64_t pos = u % 100000;
        edge0[u] = pos < 99999 ? u + 1 : u;
        if ((u % 50) == 0) {
            edge1[u] = pos >= 37 ? u - 37 : u;
        } else if ((u % 1000) == 500) {
            edge1[u] = pos >= 400 ? u - 400 : u;
        } else {
            edge1[u] = u;
        }
    }
}

static double pagerank_passes(
    int64_t n,
    int64_t passes,
    const int64_t *edge0,
    const int64_t *edge1,
    double *pr_cur,
    double *pr_next
) {
    double init_val = 1.0 / (double)n;
    double base = 0.15 / (double)n;
    for (int64_t i = 0; i < n; i++) {
        pr_cur[i] = init_val;
    }
    for (int64_t p = 0; p < passes; p++) {
        for (int64_t i = 0; i < n; i++) {
            pr_next[i] = base;
        }
        for (int64_t u = 0; u < n; u++) {
            double contrib = 0.425 * pr_cur[u];
            pr_next[edge0[u]] += contrib;
            pr_next[edge1[u]] += contrib;
        }
        for (int64_t i = 0; i < n; i++) {
            pr_cur[i] = pr_next[i];
        }
    }
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        sum += pr_cur[i];
    }
    return sum;
}

static void tarjan_scc(
    int64_t n,
    const int64_t *edge0,
    const int64_t *edge1,
    int64_t *idx,
    int64_t *low,
    int64_t *on_stack,
    int64_t *dfs_u,
    int64_t *dfs_state,
    int64_t *scc_stack,
    int64_t *out_stats
) {
    for (int64_t i = 0; i < n; i++) {
        idx[i] = -1;
        low[i] = 0;
        on_stack[i] = 0;
    }
    int64_t timer = 0, scc_count = 0, max_scc = 0, scc_sp = 0;

    for (int64_t root = 0; root < n; root++) {
        if (idx[root] != -1) {
            continue;
        }
        idx[root] = timer;
        low[root] = timer;
        timer++;
        on_stack[root] = 1;
        scc_stack[scc_sp++] = root;
        dfs_u[0] = root;
        dfs_state[0] = 0;
        int64_t dfs_sp = 1;

        while (dfs_sp > 0) {
            int64_t top = dfs_sp - 1;
            int64_t u = dfs_u[top];
            int64_t st = dfs_state[top];

            if (st == 0) {
                int64_t v0 = edge0[u];
                if (idx[v0] == -1) {
                    dfs_state[top] = 1;
                    idx[v0] = timer;
                    low[v0] = timer;
                    timer++;
                    on_stack[v0] = 1;
                    scc_stack[scc_sp++] = v0;
                    dfs_u[dfs_sp] = v0;
                    dfs_state[dfs_sp] = 0;
                    dfs_sp++;
                } else {
                    if (on_stack[v0] && idx[v0] < low[u]) {
                        low[u] = idx[v0];
                    }
                    dfs_state[top] = 2;
                }
            } else if (st == 1) {
                int64_t v0 = edge0[u];
                if (low[v0] < low[u]) {
                    low[u] = low[v0];
                }
                dfs_state[top] = 2;
            } else if (st == 2) {
                int64_t v1 = edge1[u];
                if (idx[v1] == -1) {
                    dfs_state[top] = 3;
                    idx[v1] = timer;
                    low[v1] = timer;
                    timer++;
                    on_stack[v1] = 1;
                    scc_stack[scc_sp++] = v1;
                    dfs_u[dfs_sp] = v1;
                    dfs_state[dfs_sp] = 0;
                    dfs_sp++;
                } else {
                    if (on_stack[v1] && idx[v1] < low[u]) {
                        low[u] = idx[v1];
                    }
                    dfs_state[top] = 4;
                }
            } else if (st == 3) {
                int64_t v1 = edge1[u];
                if (low[v1] < low[u]) {
                    low[u] = low[v1];
                }
                dfs_state[top] = 4;
            } else {
                if (low[u] == idx[u]) {
                    int64_t comp_size = 0;
                    for (;;) {
                        int64_t w = scc_stack[--scc_sp];
                        on_stack[w] = 0;
                        comp_size++;
                        if (w == u) {
                            break;
                        }
                    }
                    scc_count++;
                    if (comp_size > max_scc) {
                        max_scc = comp_size;
                    }
                }
                dfs_sp--;
            }
        }
    }
    out_stats[0] = scc_count;
    out_stats[1] = max_scc;
}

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

    graph_init(n, edge0, edge1);
    double pr_sum = pagerank_passes(n, 5, edge0, edge1, pr_cur, pr_next);
    tarjan_scc(n, edge0, edge1, idx, low, on_stack, dfs_u, dfs_state, scc_stack, stats);

    printf("deep_graph_arena n=%lld scc=%lld max_scc=%lld pr_sum=%.9f\n",
           (long long)n,
           (long long)stats[0],
           (long long)stats[1],
           pr_sum);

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
