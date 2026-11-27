#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void generate_seq(int64_t n, uint8_t *seq) {
    int64_t seed = 42;
    for (int64_t i = 0; i < n; i++) {
        seed = (seed * 3877 + 29573) % 139968;
        if (seed < 42404) {
            seq[i] = 0;
        } else if (seed < 70116) {
            seq[i] = 1;
        } else if (seed < 97766) {
            seq[i] = 2;
        } else {
            seq[i] = 3;
        }
    }
}

static inline uint64_t hash_slot(uint64_t stored, uint64_t cap_mask) {
    uint64_t x = stored ^ (stored >> 17);
    uint64_t h = (x & 0x0FFFFFFFULL) * 2654435761ULL;
    return (h ^ (h >> 8)) & cap_mask;
}

static void count_k(int64_t n, int k, int64_t cap, const uint8_t *seq, uint64_t *keys, int64_t *counts) {
    uint64_t cap_mask = (uint64_t)cap - 1ULL;
    uint64_t key_mask = (1ULL << (2 * k)) - 1ULL;
    uint64_t key = 0;
    for (int i = 0; i < k - 1; i++) {
        key = (key << 2) | seq[i];
    }
    for (int64_t i = k - 1; i < n; i++) {
        key = ((key << 2) & key_mask) | seq[i];
        uint64_t stored = key + 1ULL;
        uint64_t slot = hash_slot(stored, cap_mask);
        for (;;) {
            uint64_t cur = keys[slot];
            if (cur == stored) {
                counts[slot]++;
                break;
            }
            if (cur == 0) {
                keys[slot] = stored;
                counts[slot] = 1;
                break;
            }
            slot = (slot + 1ULL) & cap_mask;
        }
    }
}

static int64_t lookup_k(int64_t cap, uint64_t encoded, const uint64_t *keys, const int64_t *counts) {
    uint64_t cap_mask = (uint64_t)cap - 1ULL;
    uint64_t stored = encoded + 1ULL;
    uint64_t slot = hash_slot(stored, cap_mask);
    for (;;) {
        uint64_t cur = keys[slot];
        if (cur == stored) {
            return counts[slot];
        }
        if (cur == 0) {
            return 0;
        }
        slot = (slot + 1ULL) & cap_mask;
    }
}

struct FreqEntry {
    int code;
    int64_t count;
    char label[4];
};

static int cmp_entry(const void *a, const void *b) {
    const struct FreqEntry *ea = (const struct FreqEntry *)a;
    const struct FreqEntry *eb = (const struct FreqEntry *)b;
    if (eb->count != ea->count) {
        return eb->count > ea->count ? 1 : -1;
    }
    return ea->code - eb->code;
}

static uint64_t encode_str(const char *s) {
    uint64_t code = 0;
    for (int i = 0; s[i] != '\0'; i++) {
        uint64_t v = s[i] == 'A' ? 0 : s[i] == 'C' ? 1 : s[i] == 'G' ? 2 : 3;
        code = (code << 2) | v;
    }
    return code;
}

int main(int argc, char **argv) {
    int64_t n = argc > 1 ? strtoll(argv[1], NULL, 10) : 500000;
    int64_t cap = 1048576;

    uint8_t *seq = (uint8_t *)malloc((size_t)n);
    uint64_t *keys = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
    int64_t *counts = (int64_t *)calloc((size_t)cap, sizeof(int64_t));

    generate_seq(n, seq);
    const char bases[4] = {'A', 'C', 'G', 'T'};

    count_k(n, 1, 16, seq, keys, counts);
    struct FreqEntry e1[4];
    for (int i = 0; i < 4; i++) {
        e1[i].code = i;
        e1[i].count = lookup_k(16, (uint64_t)i, keys, counts);
        e1[i].label[0] = bases[i];
        e1[i].label[1] = '\0';
    }
    qsort(e1, 4, sizeof(e1[0]), cmp_entry);
    for (int i = 0; i < 4; i++) {
        printf("%s %.3f\n", e1[i].label, 100.0 * (double)e1[i].count / (double)n);
    }
    printf("\n");

    memset(keys, 0, 32 * sizeof(uint64_t));
    memset(counts, 0, 32 * sizeof(int64_t));
    count_k(n, 2, 32, seq, keys, counts);
    struct FreqEntry e2[16];
    for (int i = 0; i < 16; i++) {
        e2[i].code = i;
        e2[i].count = lookup_k(32, (uint64_t)i, keys, counts);
        e2[i].label[0] = bases[(i >> 2) & 3];
        e2[i].label[1] = bases[i & 3];
        e2[i].label[2] = '\0';
    }
    qsort(e2, 16, sizeof(e2[0]), cmp_entry);
    for (int i = 0; i < 16; i++) {
        printf("%s %.3f\n", e2[i].label, 100.0 * (double)e2[i].count / (double)(n - 1));
    }
    printf("\n");

    const char *queries[5] = {
        "GGT",
        "GGTA",
        "GGTATT",
        "GGTATTTTAATT",
        "GGTATTTTAATTTATAGT",
    };
    const int qlen[5] = {3, 4, 6, 12, 18};
    for (int q = 0; q < 5; q++) {
        memset(keys, 0, (size_t)cap * sizeof(uint64_t));
        memset(counts, 0, (size_t)cap * sizeof(int64_t));
        count_k(n, qlen[q], cap, seq, keys, counts);
        int64_t cnt = lookup_k(cap, encode_str(queries[q]), keys, counts);
        printf("%lld\t%s\n", (long long)cnt, queries[q]);
    }

    free(seq);
    free(keys);
    free(counts);
    return 0;
}
