#!/usr/bin/env python3
from __future__ import annotations

import sys


def build_tree(depth: int, seed: int):
    if depth <= 0:
        return seed
    return [build_tree(depth - 1, seed * 2 + 1), build_tree(depth - 1, seed * 2 + 2)]


def mirror_in_place(t) -> None:
    if isinstance(t, list):
        t[0], t[1] = t[1], t[0]
        mirror_in_place(t[0])
        mirror_in_place(t[1])


def tree_checksum(t, depth: int) -> int:
    if isinstance(t, list):
        return (depth + 1) + tree_checksum(t[0], depth + 1) * 3 - tree_checksum(t[1], depth + 1)
    return t + depth


def arena_cycle_walk(next_ids: list[int], gens: list[int], expected_gen: int, steps: int) -> int:
    n = len(next_ids)
    cur = 0
    acc = 0
    for _ in range(steps):
        if gens[cur] != expected_gen:
            return -1
        acc += cur
        cur = next_ids[cur]
        if cur >= n:
            cur = 0
    return acc


def main() -> None:
    nodes = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    walk_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 500_000
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 13
    repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 16

    next_ids = [(i + 7919) % nodes for i in range(nodes)]
    gens = [42] * nodes
    walk_sum = arena_cycle_walk(next_ids, gens, 42, walk_steps)

    fip_sum = 0
    for r in range(repeats):
        t = build_tree(depth, r + 1)
        for _ in range(8):
            mirror_in_place(t)
        fip_sum += tree_checksum(t, 0)

    print(f"walk={walk_sum} fip={fip_sum} live=0")


if __name__ == "__main__":
    main()
