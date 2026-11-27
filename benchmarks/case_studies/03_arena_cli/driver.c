#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern void *kolv_foreign_buf_new(uint8_t *data, size_t len, void (*deleter)(void *, uint8_t *, size_t), void *ctx);
extern void kolv_foreign_buf_release(void *buf);
extern size_t kolv_alloc_count(void);
extern size_t kolv_free_count(void);

extern int64_t arena_cycle_walk(void *next_ids, void *gens, int64_t n, int64_t expected_gen, int64_t steps);
extern int64_t run_fip_batch(int64_t depth, int64_t repeats, int64_t mirror_rounds);

int main(int argc, char **argv) {
    int64_t nodes = argc > 1 ? strtoll(argv[1], NULL, 10) : 50000;
    int64_t walk_steps = argc > 2 ? strtoll(argv[2], NULL, 10) : 500000;
    int64_t depth = argc > 3 ? strtoll(argv[3], NULL, 10) : 13;
    int64_t repeats = argc > 4 ? strtoll(argv[4], NULL, 10) : 16;

    int64_t *next_ids = (int64_t *)malloc((size_t)nodes * sizeof(int64_t));
    int64_t *gens = (int64_t *)malloc((size_t)nodes * sizeof(int64_t));
    if (!next_ids || !gens) return 1;

    for (int64_t i = 0; i < nodes; ++i) {
        next_ids[i] = (i + 7919) % nodes;
        gens[i] = 42;
    }

    void *next_buf = kolv_foreign_buf_new((uint8_t *)next_ids, (size_t)nodes, NULL, NULL);
    void *gen_buf = kolv_foreign_buf_new((uint8_t *)gens, (size_t)nodes, NULL, NULL);
    int64_t walk_sum = arena_cycle_walk(next_buf, gen_buf, nodes, 42, walk_steps);
    int64_t fip_sum = run_fip_batch(depth, repeats, 8);

    kolv_foreign_buf_release(gen_buf);
    kolv_foreign_buf_release(next_buf);
    free(gens);
    free(next_ids);

    size_t live = kolv_alloc_count() - kolv_free_count();
    printf("walk=%lld fip=%lld live=%zu\n", (long long)walk_sum, (long long)fip_sum, live);
    return live == 0 ? 0 : 2;
}
