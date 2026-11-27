//! Opt-in concurrency scheduler, `Capsule[T]`, `Shared[T]`, `BoundedChannel[T]`, and handler stacks.

pub mod capsule;
pub mod handler;
pub mod http_client;
pub mod pool;

pub use capsule::{
    Capsule, RawCapsule, Shared, kolv_capsule_raw_free, kolv_capsule_raw_lock,
    kolv_capsule_raw_new, kolv_capsule_raw_unlock,
};
pub use handler::{
    HandlerFrame, HandlerGuard, active_handler_depth, kolv_handler_lookup, kolv_handler_pop,
    kolv_handler_push,
};
pub use http_client::{HttpError, HttpRequest, HttpResponse, active_http_sockets, http_execute};
pub use pool::{BoundedChannel, JoinHandle, ScopeHandle, parallel_scope};

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::c_void;
    use kolv_rt_core::{RcKind, cow_data_ptr, kolv_cow_alloc, kolv_cow_free};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn parallel_scope_borrows_parent_slices_with_zero_atomic_rc() {
        let xs: Vec<f64> = (1..=1000).map(f64::from).collect();
        let ys: Vec<f64> = vec![2.0; 1000];

        let total = parallel_scope(|s| {
            let chunk = 125;
            let mut handles = Vec::new();
            for t in 0..8 {
                let start = t * chunk;
                let end = start + chunk;
                let x_sub = &xs[start..end];
                let y_sub = &ys[start..end];
                handles.push(s.fork(move || {
                    x_sub
                        .iter()
                        .zip(y_sub.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                }));
            }
            handles.into_iter().map(JoinHandle::join).sum::<f64>()
        });

        let expected: f64 = xs.iter().zip(ys.iter()).map(|(a, b)| a * b).sum();
        assert!((total - expected).abs() < 1e-6);
    }

    #[test]
    fn multithreaded_capsule_cow_detach_stress() {
        #[derive(Clone, Copy)]
        struct SendCowPtr(*mut kolv_rt_core::CowBuf);
        // SAFETY: Pointer refers to atomic-RC thread-safe shared CowBuf.
        unsafe impl Send for SendCowPtr {}
        // SAFETY: Sync for read/retain access via Capsule lock + atomic RC.
        unsafe impl Sync for SendCowPtr {}

        // Construct a shared COW buffer retained inside a Capsule alongside concurrent updates.
        let elem_size = core::mem::size_of::<u64>();
        let elem_align = core::mem::align_of::<u64>();
        let init_buf = kolv_cow_alloc(4, elem_size, elem_align, RcKind::SharedAtomic as u8);
        assert!(!init_buf.is_null());
        // SAFETY: `init_buf` holds space for 4 `u64` items.
        unsafe {
            #[allow(clippy::cast_ptr_alignment)]
            cow_data_ptr(init_buf, elem_align).cast::<u64>().write(42);
            (*init_buf).len = 1;
        }

        let shared_cap = Shared::new(Capsule::new((
            HashMap::<usize, u64>::new(),
            SendCowPtr(init_buf),
        )));

        parallel_scope(|s| {
            for tid in 0..8usize {
                let cap = Shared::clone(&shared_cap);
                s.fork(move || {
                    for iter in 0..50usize {
                        let copied_ptr = cap.get().lock(|(map, buf)| {
                            *map.entry(tid).or_insert(0) += 1;
                            let ptr = buf.0;
                            // Increment shared handle because capsule continues retaining `ptr`.
                            // SAFETY: `ptr` lives inside locked capsule until lock drops.
                            unsafe { (*ptr).header.inc_atomic() };
                            ptr
                        });
                        // Caller detaches outside lock (rc > 1 -> private clone, 0 mutation of capsule buffer).
                        // SAFETY: `copied_ptr` is retained (`rc >= 2`).
                        let owned = unsafe {
                            Capsule::<()>::detach_cow_return(
                                copied_ptr, elem_size, elem_align, None,
                            )
                        };
                        assert_ne!(owned, copied_ptr);
                        // SAFETY: Detached buffer is unique to this thread; mutate and drop cleanly.
                        unsafe {
                            #[allow(clippy::cast_ptr_alignment)]
                            let d = cow_data_ptr(owned, elem_align).cast::<u64>();
                            assert_eq!(d.read(), 42);
                            d.write(42 + iter as u64);
                            kolv_cow_free(owned, elem_size, elem_align);
                        }
                    }
                });
            }
        });

        let final_map_len = shared_cap.get().lock(|(map, buf)| {
            // SAFETY: Cleanup original capsule-retained buffer cleanly.
            unsafe { kolv_cow_free(buf.0, elem_size, elem_align) };
            map.len()
        });
        assert_eq!(final_map_len, 8);
    }

    #[test]
    fn bounded_channel_mpmc_and_handler_nesting() {
        let ch = BoundedChannel::new(4);
        let received_sum = AtomicUsize::new(0);

        parallel_scope(|s| {
            let p1 = ch.clone();
            let p2 = ch.clone();
            let h1 = s.fork(move || {
                for i in 1..=25 {
                    assert!(p1.send(i));
                }
            });
            let h2 = s.fork(move || {
                for i in 26..=50 {
                    assert!(p2.send(i));
                }
            });

            let c = ch.clone();
            let sum_ref = &received_sum;
            let hc = s.fork(move || {
                while let Some(v) = c.recv() {
                    sum_ref.fetch_add(v, Ordering::Relaxed);
                }
            });

            h1.join();
            h2.join();
            ch.close();
            hc.join();
        });
        assert_eq!(received_sum.load(Ordering::SeqCst), 1275);

        let mut x1 = 10u64;
        let mut x2 = 20u64;
        assert_eq!(active_handler_depth(), 0);
        {
            let _g1 = HandlerGuard::enter(1, (&raw mut x1).cast::<c_void>());
            assert_eq!(kolv_handler_lookup(1), (&raw mut x1).cast::<c_void>());
            {
                let _g2 = HandlerGuard::enter(2, (&raw mut x2).cast::<c_void>());
                assert_eq!(active_handler_depth(), 2);
                assert_eq!(kolv_handler_lookup(2), (&raw mut x2).cast::<c_void>());
            }
            assert_eq!(active_handler_depth(), 1);
            assert!(kolv_handler_lookup(2).is_null());
        }
        assert_eq!(active_handler_depth(), 0);
    }
}
