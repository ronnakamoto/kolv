#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_dlpack_norm_stats(data: *const f64, n: i64) -> f64 {
    if n <= 0 || data.is_null() {
        return 0.0;
    }
    let s = unsafe { core::slice::from_raw_parts(data, n as usize) };
    let mut acc = 0.0_f64;
    for &v in s {
        acc += v * v;
    }
    acc
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_normalize_and_smooth(
    src: *const f64,
    dst: *mut f64,
    n: i64,
    mean: f64,
    inv_std: f64,
) {
    if n <= 4 || src.is_null() || dst.is_null() {
        return;
    }
    let len = n as usize;
    let s = unsafe { core::slice::from_raw_parts(src, len) };
    let out = unsafe { core::slice::from_raw_parts_mut(dst, len) };
    for i in 2..(len - 2) {
        let a = (s[i - 2] - mean) * inv_std;
        let b = (s[i - 1] - mean) * inv_std;
        let c = (s[i] - mean) * inv_std;
        let d = (s[i + 1] - mean) * inv_std;
        let e = (s[i + 2] - mean) * inv_std;
        out[i] = 0.1 * a + 0.2 * b + 0.4 * c + 0.2 * d + 0.1 * e;
    }
}
