#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern void *kolv_build_tree(int64_t depth);
extern int64_t kolv_check_tree(void *t);
extern void kolv_free_tree(void *t);
extern int64_t kolv_bt_stretch(int64_t stretch_depth);
extern int64_t kolv_bt_depth_loop(int64_t depth, int64_t iterations);

int main(int argc, char **argv) {
    int64_t min_depth = 4;
    int64_t max_depth = argc > 1 ? strtoll(argv[1], NULL, 10) : 16;
    if (max_depth < min_depth + 2) {
        max_depth = min_depth + 2;
    }

    int64_t stretch_depth = max_depth + 1;
    printf("stretch tree of depth %lld\t check: %lld\n",
           (long long)stretch_depth,
           (long long)kolv_bt_stretch(stretch_depth));

    void *long_lived = kolv_build_tree(max_depth);

    for (int64_t depth = min_depth; depth <= max_depth; depth += 2) {
        int64_t iterations = (int64_t)1 << (max_depth - depth + min_depth);
        int64_t check = kolv_bt_depth_loop(depth, iterations);
        printf("%lld\t trees of depth %lld\t check: %lld\n",
               (long long)iterations,
               (long long)depth,
               (long long)check);
    }

    printf("long lived tree of depth %lld\t check: %lld\n",
           (long long)max_depth,
           (long long)kolv_check_tree(long_lived));
    kolv_free_tree(long_lived);
    return 0;
}
