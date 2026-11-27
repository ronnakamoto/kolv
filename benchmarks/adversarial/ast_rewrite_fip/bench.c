#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum ExprTag { EXPR_LIT = 0, EXPR_ADD = 1, EXPR_MUL = 2 };

typedef struct Expr {
    int64_t tag;
    int64_t val;
    struct Expr *left;
    struct Expr *right;
} Expr;

static Expr *build_expr(int64_t depth, int64_t seed) {
    Expr *e = (Expr *)malloc(sizeof(Expr));
    if (depth <= 0) {
        e->tag = EXPR_LIT;
        e->val = (seed % 97) + 1;
        e->left = NULL;
        e->right = NULL;
        return e;
    }
    int64_t s1 = (seed * 3 + 1) % 1009;
    int64_t s2 = (seed * 5 + 2) % 1009;
    e->tag = (depth % 2) == 0 ? EXPR_ADD : EXPR_MUL;
    e->val = 0;
    e->left = build_expr(depth - 1, s1);
    e->right = build_expr(depth - 1, s2);
    return e;
}

static Expr *rewrite_expr(Expr *e) {
    Expr *out = (Expr *)malloc(sizeof(Expr));
    if (e->tag == EXPR_LIT) {
        out->tag = EXPR_LIT;
        out->val = (e->val + 1) % 1000;
        out->left = NULL;
        out->right = NULL;
    } else if (e->tag == EXPR_ADD) {
        out->tag = EXPR_MUL;
        out->val = 0;
        out->left = rewrite_expr(e->right);
        out->right = rewrite_expr(e->left);
    } else {
        out->tag = EXPR_ADD;
        out->val = 0;
        out->left = rewrite_expr(e->right);
        out->right = rewrite_expr(e->left);
    }
    free(e);
    return out;
}

static int64_t eval_expr(const Expr *e) {
    if (e->tag == EXPR_LIT) {
        return e->val;
    }
    int64_t l = eval_expr(e->left);
    int64_t r = eval_expr(e->right);
    if (e->tag == EXPR_ADD) {
        return (l + r) % 1000000007;
    }
    return (l * r) % 1000000007;
}

static void free_expr(Expr *e) {
    if (e->tag != EXPR_LIT) {
        free_expr(e->left);
        free_expr(e->right);
    }
    free(e);
}

int main(int argc, char **argv) {
    int64_t depth = argc > 1 ? strtoll(argv[1], NULL, 10) : 18;
    int64_t passes = argc > 2 ? strtoll(argv[2], NULL, 10) : 20;

    Expr *root = build_expr(depth, 17);
    for (int64_t p = 0; p < passes; p++) {
        root = rewrite_expr(root);
    }
    int64_t checksum = eval_expr(root);
    printf("ast_rewrite_fip depth=%lld passes=%lld checksum=%lld\n",
           (long long)depth,
           (long long)passes,
           (long long)checksum);
    free_expr(root);
    return 0;
}
