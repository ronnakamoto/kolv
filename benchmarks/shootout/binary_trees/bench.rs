enum Tree {
    Leaf(i64),
    Node(Box<Tree>, Box<Tree>),
}

fn build_tree(depth: i64) -> Box<Tree> {
    if depth <= 0 {
        Box::new(Tree::Leaf(0))
    } else {
        Box::new(Tree::Node(build_tree(depth - 1), build_tree(depth - 1)))
    }
}

fn check_tree(t: &Tree) -> i64 {
    match t {
        Tree::Leaf(_) => 1,
        Tree::Node(l, r) => 1 + check_tree(l) + check_tree(r),
    }
}

fn main() {
    let min_depth: i64 = 4;
    let raw_max: i64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let max_depth = raw_max.max(min_depth + 2);

    let stretch_depth = max_depth + 1;
    let stretch = build_tree(stretch_depth);
    println!("stretch tree of depth {stretch_depth}\t check: {}", check_tree(&stretch));
    drop(stretch);

    let long_lived = build_tree(max_depth);
    let mut depth = min_depth;
    while depth <= max_depth {
        let iterations = 1_i64 << (max_depth - depth + min_depth);
        let mut check = 0_i64;
        for _ in 0..iterations {
            let t = build_tree(depth);
            check += check_tree(&t);
        }
        println!("{iterations}\t trees of depth {depth}\t check: {check}");
        depth += 2;
    }

    println!("long lived tree of depth {max_depth}\t check: {}", check_tree(&long_lived));
}
