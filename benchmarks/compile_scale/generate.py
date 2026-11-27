#!/usr/bin/env python3
"""Deterministic synthetic workspace generator for Kolv compile-time scaling benchmarks."""

import argparse
from pathlib import Path


PRELUDE_SRC = """enum Tree:
    Leaf(Int)
    Node(Tree, Tree)

struct MetricBlock:
    id: Int
    samples: Int
    total: Int

fn combine_samples(a: Int, b: Int) -> Int:
    return a + b * 2
"""


def build_module_source(mod_idx: int, target_lines: int) -> str:
    lines: list[str] = [
        f"# Synthetic benchmark module mod_{mod_idx:03}",
        f"struct State{mod_idx}:",
        "    count: Int",
        "    accum: Int",
        "    flag: Int",
        "",
    ]
    fn_idx = 0
    while len(lines) < target_lines:
        if fn_idx % 4 == 0:
            lines.extend([
                f"fn work_{mod_idx}_{fn_idx}(n: Int) -> Int:",
                "    var acc = 0",
                "    for i in 0..n:",
                "        acc += combine_samples(i, 1)",
                "    return acc",
                "",
            ])
        elif fn_idx % 4 == 1:
            lines.extend([
                "@fip",
                f"fn mirror_{mod_idx}_{fn_idx}(take t: Tree) -> Tree:",
                "    match t:",
                "        Leaf(v) => Leaf(v)",
                f"        Node(l, r) => Node(mirror_{mod_idx}_{fn_idx}(take r), mirror_{mod_idx}_{fn_idx}(take l))",
                "",
            ])
        elif fn_idx % 4 == 2:
            lines.extend([
                f"fn make_state_{mod_idx}_{fn_idx}(x: Int) -> State{mod_idx}:",
                f"    return State{mod_idx}(count: x, accum: x + 1, flag: 1)",
                "",
            ])
        else:
            lines.extend([
                f"fn bump_cap_{mod_idx}_{fn_idx}(c: in Shared[Capsule[Map[Str, Int]]], k: in Str) -> Int:",
                "    return c.lock(|m: inout Map[Str, Int]|",
                "        let v = m.entry(k, default: 0) + 1",
                "        m[k] = v",
                "        return v",
                "    )",
                "",
            ])
        fn_idx += 1
    return "\n".join(lines) + "\n"


def generate_workspace(total_loc: int, out_dir: Path) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prelude_path = out_dir / "000_prelude.kolv"
    prelude_path.write_text(PRELUDE_SRC, encoding="utf-8")

    num_modules = max(1, min(200, (total_loc + 499) // 500))
    lines_per_mod = max(40, total_loc // num_modules)
    actual_lines = len(PRELUDE_SRC.splitlines())

    for idx in range(num_modules):
        src = build_module_source(idx, lines_per_mod)
        mod_path = out_dir / f"mod_{idx:03}.kolv"
        mod_path.write_text(src, encoding="utf-8")
        actual_lines += len(src.splitlines())

    return num_modules + 1, actual_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Kolv workspace")
    parser.add_argument("--loc", type=int, default=100000, help="Approximate target LOC")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    files, loc = generate_workspace(args.loc, args.out)
    print(f"Generated {files} Kolv files ({loc} lines) in {args.out}")


if __name__ == "__main__":
    main()
