const NUM_THREADS: usize = 4;

fn mandelbrot_rows(n: usize, start_y: usize, end_y: usize, out: &mut [u8], row_bytes: usize) {
    let inv_n = 2.0 / (n as f64);
    for y in start_y..end_y {
        let ci = (y as f64) * inv_n - 1.0;
        let mut byte_acc: usize = 0;
        let mut bit_num: usize = 0;
        let mut byte_idx = (y - start_y) * row_bytes;
        for x in 0..n {
            let cr = (x as f64) * inv_n - 1.5;
            let mut zr = 0.0_f64;
            let mut zi = 0.0_f64;
            let mut tr = 0.0_f64;
            let mut ti = 0.0_f64;
            for _ in 0..50 {
                if tr + ti > 4.0 {
                    break;
                }
                zi = 2.0 * zr * zi + ci;
                zr = tr - ti + cr;
                tr = zr * zr;
                ti = zi * zi;
            }
            byte_acc = (byte_acc << 1) | usize::from(tr + ti <= 4.0);
            bit_num += 1;
            if bit_num == 8 {
                out[byte_idx] = byte_acc as u8;
                byte_idx += 1;
                byte_acc = 0;
                bit_num = 0;
            }
        }
        if bit_num > 0 {
            out[byte_idx] = (byte_acc << (8 - bit_num)) as u8;
        }
    }
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000);
    let row_bytes = (n + 7) / 8;
    let mut buf = vec![0u8; row_bytes * n];
    let rows_per_thread = n / NUM_THREADS;

    let mut rest = &mut buf[..];
    std::thread::scope(|s| {
        for t in 0..NUM_THREADS {
            let start_y = (n * t) / NUM_THREADS;
            let end_y = (n * (t + 1)) / NUM_THREADS;
            let chunk_bytes = (end_y - start_y) * row_bytes;
            let (slice, rem) = rest.split_at_mut(chunk_bytes);
            rest = rem;
            s.spawn(move || {
                let _ = rows_per_thread;
                mandelbrot_rows(n, start_y, end_y, slice, row_bytes);
            });
        }
    });

    let mut digest: i64 = 0;
    let mut ones: i64 = 0;
    for &b in &buf {
        digest = (digest * 131 + i64::from(b)) % 2_147_483_647;
        ones += i64::from(b.count_ones());
    }
    println!("P4 {n} {n} digest={digest} ones={ones}");
}
