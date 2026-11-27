use std::sync::{Arc, Mutex};

const NUM_THREADS: usize = 8;
const DATA_LEN: usize = 4096;
const CHUNK_LEN: usize = 32;
const MOD: i64 = 1_000_000_007;

fn read_chunk_arc(shared: Arc<Vec<i64>>, start: usize, count: usize) -> i64 {
    let mut acc = 0_i64;
    for i in 0..count {
        acc += shared[start + i];
    }
    acc
}

fn main() {
    let iters: i64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);
    let data: Arc<Vec<i64>> = Arc::new((0..DATA_LEN as i64).map(|i| (i * 17 + 3) % 1000).collect());
    let state = Arc::new(Mutex::new([0_i64; 16]));

    let mut sums = vec![0_i64; NUM_THREADS];
    std::thread::scope(|s| {
        for (tid, out) in sums.iter_mut().enumerate() {
            let data_ref = &data;
            let state_ref = &state;
            s.spawn(move || {
                let mut sum = 0_i64;
                for it in 0..iters {
                    let start = ((it * 13 + (tid as i64) * 37) % (DATA_LEN - CHUNK_LEN) as i64) as usize;
                    sum = (sum + read_chunk_arc(Arc::clone(data_ref), start, CHUNK_LEN)) % MOD;
                    if (it & 255) == 0 {
                        let next = {
                            let mut guard = state_ref.lock().unwrap();
                            let prev = guard[tid];
                            let n = (prev * 131 + it * 17 + (tid as i64) + 1) % MOD;
                            guard[tid] = n;
                            guard[8] = (guard[8] + n) % MOD;
                            n
                        };
                        sum = (sum + next) % MOD;
                    }
                }
                *out = sum;
            });
        }
    });

    let mut total = 0_i64;
    for v in sums {
        total = (total + v) % MOD;
    }
    let state8 = state.lock().unwrap()[8];
    println!("rc_contention checksum={total} state8={state8}");
}
