#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_arrow_etl_batch(
    price: *const f64,
    qty: *const f64,
    disc: *const f64,
    n: i64,
    min_price: f64,
) -> f64 {
    if n <= 0 || price.is_null() || qty.is_null() || disc.is_null() {
        return 0.0;
    }
    let len = n as usize;
    let p_slice = unsafe { core::slice::from_raw_parts(price, len) };
    let q_slice = unsafe { core::slice::from_raw_parts(qty, len) };
    let d_slice = unsafe { core::slice::from_raw_parts(disc, len) };
    let mut total = 0.0_f64;
    for i in 0..len {
        let p = p_slice[i];
        if p >= min_price {
            total += p * q_slice[i] * (1.0 - d_slice[i]);
        }
    }
    total
}
