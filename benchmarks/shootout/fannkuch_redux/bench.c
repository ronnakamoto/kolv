#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void fannkuch_run(int64_t n, int64_t *perm, int64_t *perm1, int64_t *count, int64_t *out_stats) {
    for (int64_t i = 0; i < n; i++) {
        perm1[i] = i;
    }

    int64_t max_flips = 0;
    int64_t checksum = 0;
    int64_t perm_count = 0;
    int64_t r = n;

    for (;;) {
        while (r != 1) {
            count[r - 1] = r;
            r--;
        }
        for (int64_t i = 0; i < n; i++) {
            perm[i] = perm1[i];
        }
        int64_t flips = 0;
        int64_t k = perm[0];
        while (k != 0) {
            int64_t k2 = (k + 1) / 2;
            for (int64_t i = 0; i < k2; i++) {
                int64_t tmp = perm[i];
                perm[i] = perm[k - i];
                perm[k - i] = tmp;
            }
            flips++;
            k = perm[0];
        }
        if (flips > max_flips) {
            max_flips = flips;
        }
        if ((perm_count % 2) == 0) {
            checksum += flips;
        } else {
            checksum -= flips;
        }
        for (;;) {
            if (r == n) {
                out_stats[0] = checksum;
                out_stats[1] = max_flips;
                return;
            }
            int64_t perm0 = perm1[0];
            int64_t i = 0;
            while (i < r) {
                int64_t j = i + 1;
                perm1[i] = perm1[j];
                i = j;
            }
            perm1[r] = perm0;
            count[r]--;
            if (count[r] > 0) {
                break;
            }
            r++;
        }
        perm_count++;
    }
}

int main(int argc, char **argv) {
    int64_t n = argc > 1 ? strtoll(argv[1], NULL, 10) : 10;
    if (n < 1 || n > 16) {
        return 1;
    }
    int64_t perm[16] = {0};
    int64_t perm1[16] = {0};
    int64_t count[16] = {0};
    int64_t stats[2] = {0, 0};
    fannkuch_run(n, perm, perm1, count, stats);
    printf("%lld\nPfannkuchen(%lld) = %lld\n",
           (long long)stats[0],
           (long long)n,
           (long long)stats[1]);
    return 0;
}
