fn graph_init(n: usize, edge0: &mut [usize], edge1: &mut [usize]) {
    for u in 0..n {
        let pos = u % 100_000;
        edge0[u] = if pos < 99_999 { u + 1 } else { u };
        edge1[u] = if u % 50 == 0 {
            if pos >= 37 { u - 37 } else { u }
        } else if u % 1000 == 500 {
            if pos >= 400 { u - 400 } else { u }
        } else {
            u
        };
    }
}

fn pagerank_passes(
    n: usize,
    passes: usize,
    edge0: &[usize],
    edge1: &[usize],
    pr_cur: &mut [f64],
    pr_next: &mut [f64],
) -> f64 {
    let init_val = 1.0 / (n as f64);
    let base = 0.15 / (n as f64);
    pr_cur.fill(init_val);
    for _ in 0..passes {
        pr_next.fill(base);
        for u in 0..n {
            let contrib = 0.425 * pr_cur[u];
            pr_next[edge0[u]] += contrib;
            pr_next[edge1[u]] += contrib;
        }
        pr_cur.copy_from_slice(pr_next);
    }
    pr_cur.iter().sum()
}

fn tarjan_scc(n: usize, edge0: &[usize], edge1: &[usize]) -> (i64, i64) {
    let mut idx = vec![-1_i64; n];
    let mut low = vec![0_i64; n];
    let mut on_stack = vec![0_u8; n];
    let mut dfs_u = vec![0_usize; n];
    let mut dfs_state = vec![0_u8; n];
    let mut scc_stack = vec![0_usize; n];

    let mut timer = 0_i64;
    let mut scc_count = 0_i64;
    let mut max_scc = 0_i64;
    let mut scc_sp = 0_usize;

    for root in 0..n {
        if idx[root] != -1 {
            continue;
        }
        idx[root] = timer;
        low[root] = timer;
        timer += 1;
        on_stack[root] = 1;
        scc_stack[scc_sp] = root;
        scc_sp += 1;
        dfs_u[0] = root;
        dfs_state[0] = 0;
        let mut dfs_sp = 1_usize;

        while dfs_sp > 0 {
            let top = dfs_sp - 1;
            let u = dfs_u[top];
            match dfs_state[top] {
                0 => {
                    let v0 = edge0[u];
                    if idx[v0] == -1 {
                        dfs_state[top] = 1;
                        idx[v0] = timer;
                        low[v0] = timer;
                        timer += 1;
                        on_stack[v0] = 1;
                        scc_stack[scc_sp] = v0;
                        scc_sp += 1;
                        dfs_u[dfs_sp] = v0;
                        dfs_state[dfs_sp] = 0;
                        dfs_sp += 1;
                    } else {
                        if on_stack[v0] != 0 && idx[v0] < low[u] {
                            low[u] = idx[v0];
                        }
                        dfs_state[top] = 2;
                    }
                }
                1 => {
                    let v0 = edge0[u];
                    if low[v0] < low[u] {
                        low[u] = low[v0];
                    }
                    dfs_state[top] = 2;
                }
                2 => {
                    let v1 = edge1[u];
                    if idx[v1] == -1 {
                        dfs_state[top] = 3;
                        idx[v1] = timer;
                        low[v1] = timer;
                        timer += 1;
                        on_stack[v1] = 1;
                        scc_stack[scc_sp] = v1;
                        scc_sp += 1;
                        dfs_u[dfs_sp] = v1;
                        dfs_state[dfs_sp] = 0;
                        dfs_sp += 1;
                    } else {
                        if on_stack[v1] != 0 && idx[v1] < low[u] {
                            low[u] = idx[v1];
                        }
                        dfs_state[top] = 4;
                    }
                }
                3 => {
                    let v1 = edge1[u];
                    if low[v1] < low[u] {
                        low[u] = low[v1];
                    }
                    dfs_state[top] = 4;
                }
                _ => {
                    if low[u] == idx[u] {
                        let mut comp_size = 0_i64;
                        loop {
                            scc_sp -= 1;
                            let w = scc_stack[scc_sp];
                            on_stack[w] = 0;
                            comp_size += 1;
                            if w == u {
                                break;
                            }
                        }
                        scc_count += 1;
                        if comp_size > max_scc {
                            max_scc = comp_size;
                        }
                    }
                    dfs_sp -= 1;
                }
            }
        }
    }
    (scc_count, max_scc)
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_000_000);
    let mut edge0 = vec![0_usize; n];
    let mut edge1 = vec![0_usize; n];
    let mut pr_cur = vec![0.0_f64; n];
    let mut pr_next = vec![0.0_f64; n];

    graph_init(n, &mut edge0, &mut edge1);
    let pr_sum = pagerank_passes(n, 5, &edge0, &edge1, &mut pr_cur, &mut pr_next);
    let (scc_count, max_scc) = tarjan_scc(n, &edge0, &edge1);
    println!("deep_graph_arena n={n} scc={scc_count} max_scc={max_scc} pr_sum={pr_sum:.9}");
}
