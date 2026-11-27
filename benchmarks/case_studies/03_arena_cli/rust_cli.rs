use std::env;

enum Tree {
    Leaf(i64),
    Node(Box<Tree>, Box<Tree>),
}

fn build_tree(depth: i64, seed: i64) -> Tree {
    if depth <= 0 {
        Tree::Leaf(seed)
    } else {
        Tree::Node(
            Box::new(build_tree(depth - 1, seed * 2 + 1)),
            Box::new(build_tree(depth - 1, seed * 2 + 2)),
        )
    }
}

fn mirror_in_place(t: &mut Tree) {
    if let Tree::Node(l, r) = t {
        std::mem::swap(l, r);
        mirror_in_place(l);
        mirror_in_place(r);
    }
}

fn tree_checksum(t: &Tree, depth: i64) -> i64 {
    match t {
        Tree::Leaf(v) => v + depth,
        Tree::Node(l, r) => (depth + 1) + tree_checksum(l, depth + 1) * 3 - tree_checksum(r, depth + 1),
    }
}

fn arena_cycle_walk(next_ids: &[i64], gens: &[i64], expected_gen: i64, steps: i64) -> i64 {
    let n = next_ids.len();
    let mut cur: usize = 0;
    let mut acc: i64 = 0;
    for _ in 0..steps {
        if gens[cur] != expected_gen {
            return -1;
        }
        acc += cur as i64;
        cur = next_ids[cur] as usize;
        if cur >= n {
            cur = 0;
        }
    }
    acc
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let nodes: i64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(50_000);
    let walk_steps: i64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(500_000);
    let depth: i64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(13);
    let repeats: i64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);

    let mut next_ids = Vec::with_capacity(nodes as usize);
    let mut gens = Vec::with_capacity(nodes as usize);
    for i in 0..nodes {
        next_ids.push((i + 7919) % nodes);
        gens.push(42);
    }

    let walk_sum = arena_cycle_walk(&next_ids, &gens, 42, walk_steps);
    let mut fip_sum: i64 = 0;
    for round in 0..repeats {
        let mut t = build_tree(depth, round + 1);
        for _ in 0..8 {
            mirror_in_place(&mut t);
        }
        fip_sum += tree_checksum(&t, 0);
    }

    println!("walk={walk_sum} fip={fip_sum} live=0");
}
