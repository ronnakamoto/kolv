const NUM_THREADS: usize = 4;

#[inline(always)]
fn eval_a(i: usize, j: usize) -> f64 {
    let ij = i + j;
    1.0 / ((ij * (ij + 1)) / 2 + i + 1) as f64
}

fn par_eval_av(n: usize, v: &[f64], out: &mut [f64]) {
    let chunk = (n + NUM_THREADS - 1) / NUM_THREADS;
    std::thread::scope(|s| {
        for (tid, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let start = tid * chunk;
            s.spawn(move || {
                for (off, slot) in out_chunk.iter_mut().enumerate() {
                    let i = start + off;
                    let mut sum = 0.0;
                    for j in 0..n {
                        sum += eval_a(i, j) * v[j];
                    }
                    *slot = sum;
                }
            });
        }
    });
}

fn par_eval_atv(n: usize, v: &[f64], out: &mut [f64]) {
    let chunk = (n + NUM_THREADS - 1) / NUM_THREADS;
    std::thread::scope(|s| {
        for (tid, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let start = tid * chunk;
            s.spawn(move || {
                for (off, slot) in out_chunk.iter_mut().enumerate() {
                    let i = start + off;
                    let mut sum = 0.0;
                    for j in 0..n {
                        sum += eval_a(j, i) * v[j];
                    }
                    *slot = sum;
                }
            });
        }
    });
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000);
    let mut u = vec![1.0_f64; n];
    let mut v = vec![0.0_f64; n];
    let mut tmp = vec![0.0_f64; n];

    for _ in 0..10 {
        par_eval_av(n, &u, &mut tmp);
        par_eval_atv(n, &tmp, &mut v);
        par_eval_av(n, &v, &mut tmp);
        par_eval_atv(n, &tmp, &mut u);
    }

    let mut v_bv = 0.0;
    let mut vv = 0.0;
    for i in 0..n {
        v_bv += u[i] * v[i];
        vv += v[i] * v[i];
    }
    println!("{:.9}", (v_bv / vv).sqrt());
}
