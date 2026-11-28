#include <assert.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

struct Vec2 {
    float x;
    float y;
};

struct PodQuad {
    struct Vec2 pos;
    float w;
    float h;
    uint32_t rgba;
    uint8_t flags;
};

_Static_assert(sizeof(struct Vec2) == 8, "Vec2 size");
_Static_assert(alignof(struct Vec2) == 4, "Vec2 align");
_Static_assert(sizeof(struct PodQuad) == 24, "PodQuad size");
_Static_assert(alignof(struct PodQuad) == 4, "PodQuad align");
_Static_assert(offsetof(struct PodQuad, pos) == 0, "PodQuad.pos offset");
_Static_assert(offsetof(struct PodQuad, w) == 8, "PodQuad.w offset");
_Static_assert(offsetof(struct PodQuad, h) == 12, "PodQuad.h offset");
_Static_assert(offsetof(struct PodQuad, rgba) == 16, "PodQuad.rgba offset");
_Static_assert(offsetof(struct PodQuad, flags) == 20, "PodQuad.flags offset");

struct KolvCowBufHeader {
    uint64_t header;
    int64_t len;
    int64_t cap;
};

void c_host_make_quad(float x, float y, float w, float h, struct PodQuad *out) {
    out->pos.x = x;
    out->pos.y = y;
    out->w = w;
    out->h = h;
    out->rgba = 16u;
    out->flags = 7u;
}

double c_host_quad_sum(const void *slice_ptr) {
    const struct KolvCowBufHeader *hdr = (const struct KolvCowBufHeader *)slice_ptr;
    const struct PodQuad *quads = (const struct PodQuad *)((const char *)slice_ptr + 24);
    double total = 0.0;
    for (int64_t i = 0; i < hdr->len; i++) {
        total += (double)quads[i].pos.x + (double)quads[i].w + (double)quads[i].h;
        total += (double)quads[i].flags;
    }
    return total;
}

int32_t c_host_apply_cb(int32_t x, int32_t (*cb)(int32_t)) {
    return cb(x) + cb(x + 1);
}

extern int64_t kolv_run_gui_wo00(int32_t seed);

int main(void) {
    int64_t got = kolv_run_gui_wo00(5);
    if (got != 340) {
        fprintf(stderr, "unexpected kolv_run_gui_wo00 result: %lld (expected 340)\n", (long long)got);
        return 1;
    }
    return 0;
}
