#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct TreeNode {
    struct TreeNode *left;
    struct TreeNode *right;
} TreeNode;

static TreeNode *new_node(TreeNode *left, TreeNode *right) {
    TreeNode *n = (TreeNode *)malloc(sizeof(TreeNode));
    n->left = left;
    n->right = right;
    return n;
}

static TreeNode *build_tree(int64_t depth) {
    if (depth <= 0) {
        return new_node(NULL, NULL);
    }
    return new_node(build_tree(depth - 1), build_tree(depth - 1));
}

static int64_t check_tree(const TreeNode *n) {
    if (n->left == NULL) {
        return 1;
    }
    return 1 + check_tree(n->left) + check_tree(n->right);
}

static void free_tree(TreeNode *n) {
    if (n->left != NULL) {
        free_tree(n->left);
        free_tree(n->right);
    }
    free(n);
}

int main(int argc, char **argv) {
    int64_t min_depth = 4;
    int64_t max_depth = argc > 1 ? strtoll(argv[1], NULL, 10) : 16;
    if (max_depth < min_depth + 2) {
        max_depth = min_depth + 2;
    }

    int64_t stretch_depth = max_depth + 1;
    TreeNode *stretch = build_tree(stretch_depth);
    printf("stretch tree of depth %lld\t check: %lld\n",
           (long long)stretch_depth,
           (long long)check_tree(stretch));
    free_tree(stretch);

    TreeNode *long_lived = build_tree(max_depth);
    for (int64_t depth = min_depth; depth <= max_depth; depth += 2) {
        int64_t iterations = (int64_t)1 << (max_depth - depth + min_depth);
        int64_t check = 0;
        for (int64_t i = 0; i < iterations; i++) {
            TreeNode *t = build_tree(depth);
            check += check_tree(t);
            free_tree(t);
        }
        printf("%lld\t trees of depth %lld\t check: %lld\n",
               (long long)iterations,
               (long long)depth,
               (long long)check);
    }

    printf("long lived tree of depth %lld\t check: %lld\n",
           (long long)max_depth,
           (long long)check_tree(long_lived));
    free_tree(long_lived);
    return 0;
}
