enum Expr {
    Lit(i64),
    Add(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
}

fn build_expr(depth: i64, seed: i64) -> Expr {
    if depth <= 0 {
        return Expr::Lit((seed % 97) + 1);
    }
    let s1 = (seed * 3 + 1) % 1009;
    let s2 = (seed * 5 + 2) % 1009;
    if depth % 2 == 0 {
        Expr::Add(
            Box::new(build_expr(depth - 1, s1)),
            Box::new(build_expr(depth - 1, s2)),
        )
    } else {
        Expr::Mul(
            Box::new(build_expr(depth - 1, s1)),
            Box::new(build_expr(depth - 1, s2)),
        )
    }
}

fn rewrite_expr(e: Expr) -> Expr {
    match e {
        Expr::Lit(v) => Expr::Lit((v + 1) % 1000),
        Expr::Add(l, r) => Expr::Mul(Box::new(rewrite_expr(*r)), Box::new(rewrite_expr(*l))),
        Expr::Mul(l, r) => Expr::Add(Box::new(rewrite_expr(*r)), Box::new(rewrite_expr(*l))),
    }
}

fn eval_expr(e: &Expr) -> i64 {
    match e {
        Expr::Lit(v) => *v,
        Expr::Add(l, r) => (eval_expr(l) + eval_expr(r)) % 1_000_000_007,
        Expr::Mul(l, r) => (eval_expr(l) * eval_expr(r)) % 1_000_000_007,
    }
}

fn main() {
    let depth: i64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(18);
    let passes: i64 = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);

    let mut root = build_expr(depth, 17);
    for _ in 0..passes {
        root = rewrite_expr(root);
    }
    let checksum = eval_expr(&root);
    println!("ast_rewrite_fip depth={depth} passes={passes} checksum={checksum}");
}
