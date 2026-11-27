#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*KolvForeignDeleter)(void *ctx, uint8_t *data, size_t len);
extern void *kolv_foreign_buf_new(uint8_t *data, size_t len, KolvForeignDeleter d, void *ctx);
extern void kolv_foreign_buf_release(void *buf);

extern void kolv_knuc_generate(int64_t n, void *seq);
extern void kolv_knuc_clear(int64_t cap, void *keys, void *counts);
extern void kolv_knuc_count_k(int64_t n, int64_t k, int64_t cap, void *seq, void *keys, void *counts);
extern int64_t kolv_knuc_lookup(int64_t cap, int64_t encoded, void *keys, void *counts);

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

static int64_t encode_str(const char *s) {
    int64_t code = 0;
    for (int i = 0; s[i] != '\0'; i++) {
        int v = s[i] == 'A' ? 0 : s[i] == 'C' ? 1 : s[i] == 'G' ? 2 : 3;
        code = (code << 2) | v;
    }
    return code;
}

int main(int argc, char **argv) {
    int64_t n = argc > 1 ? strtoll(argv[1], NULL, 10) : 500000;
    int64_t cap = 1048576;

    uint8_t *seq = (uint8_t *)malloc((size_t)n);
    int64_t *keys = (int64_t *)calloc((size_t)cap, sizeof(int64_t));
    int64_t *counts = (int64_t *)calloc((size_t)cap, sizeof(int64_t));

    void *fseq = kolv_foreign_buf_new(seq, (size_t)n, NULL, NULL);
    void *fkeys = kolv_foreign_buf_new((uint8_t *)keys, (size_t)cap, NULL, NULL);
    void *fcounts = kolv_foreign_buf_new((uint8_t *)counts, (size_t)cap, NULL, NULL);

    kolv_knuc_generate(n, fseq);

    const char bases[4] = {'A', 'C', 'G', 'T'};

    kolv_knuc_count_k(n, 1, 16, fseq, fkeys, fcounts);
    struct FreqEntry e1[4];
    for (int i = 0; i < 4; i++) {
        e1[i].code = i;
        e1[i].count = kolv_knuc_lookup(16, i, fkeys, fcounts);
        e1[i].label[0] = bases[i];
        e1[i].label[1] = '\0';
    }
    qsort(e1, 4, sizeof(e1[0]), cmp_entry);
    for (int i = 0; i < 4; i++) {
        printf("%s %.3f\n", e1[i].label, 100.0 * (double)e1[i].count / (double)n);
    }
    printf("\n");

    kolv_knuc_clear(32, fkeys, fcounts);
    kolv_knuc_count_k(n, 2, 32, fseq, fkeys, fcounts);
    struct FreqEntry e2[16];
    for (int i = 0; i < 16; i++) {
        e2[i].code = i;
        e2[i].count = kolv_knuc_lookup(32, i, fkeys, fcounts);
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
        kolv_knuc_clear(cap, fkeys, fcounts);
        kolv_knuc_count_k(n, qlen[q], cap, fseq, fkeys, fcounts);
        int64_t cnt = kolv_knuc_lookup(cap, encode_str(queries[q]), fkeys, fcounts);
        printf("%lld\t%s\n", (long long)cnt, queries[q]);
    }

    kolv_foreign_buf_release(fseq);
    kolv_foreign_buf_release(fkeys);
    kolv_foreign_buf_release(fcounts);
    free(seq);
    free(keys);
    free(counts);
    return 0;
}
