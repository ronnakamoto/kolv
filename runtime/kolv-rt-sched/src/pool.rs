//! Opt-in structured fork-join (`parallel_scope`) and bounded MPMC `BoundedChannel<T>`.

use std::collections::VecDeque;
use std::sync::Arc;
use std::thread::{self, ScopedJoinHandle};

use parking_lot::{Condvar, Mutex};

/// Scoped task handle whose parent thread parks before the scope exits.
pub struct ScopeHandle<'scope, 'env> {
    scope: &'scope thread::Scope<'scope, 'env>,
}

impl<T> core::fmt::Debug for JoinHandle<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JoinHandle").finish_non_exhaustive()
    }
}

impl core::fmt::Debug for ScopeHandle<'_, '_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ScopeHandle").finish_non_exhaustive()
    }
}

/// Handle returned by [`ScopeHandle::fork`].
pub struct JoinHandle<'scope, T> {
    inner: ScopedJoinHandle<'scope, T>,
}

impl<'scope, 'env: 'scope> ScopeHandle<'scope, 'env> {
    /// Spawns a structured child task allowed to borrow read-only parent slices with zero RC traffic.
    pub fn fork<F, R>(&self, work: F) -> JoinHandle<'scope, R>
    where
        F: FnOnce() -> R + Send + 'scope,
        R: Send + 'scope,
    {
        JoinHandle {
            inner: self.scope.spawn(work),
        }
    }
}

impl<T> JoinHandle<'_, T> {
    /// Waits for the forked child task and returns its result.
    pub fn join(self) -> T {
        self.inner
            .join()
            .unwrap_or_else(|_| panic!("parallel.scope child task panicked"))
    }
}

/// Runs `f` with a structured scope that strictly joins all forked tasks before returning.
pub fn parallel_scope<'env, F, R>(f: F) -> R
where
    F: for<'scope> FnOnce(&ScopeHandle<'scope, 'env>) -> R,
{
    thread::scope(|s| {
        let handle = ScopeHandle { scope: s };
        f(&handle)
    })
}

#[derive(Debug)]
struct ChannelInner<T> {
    queue: VecDeque<T>,
    closed: bool,
}

/// Bounded multi-producer/multi-consumer synchronization channel.
#[derive(Debug, Clone)]
pub struct BoundedChannel<T> {
    capacity: usize,
    inner: Arc<(Mutex<ChannelInner<T>>, Condvar, Condvar)>,
}

impl<T> BoundedChannel<T> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            inner: Arc::new((
                Mutex::new(ChannelInner {
                    queue: VecDeque::with_capacity(capacity.max(1)),
                    closed: false,
                }),
                Condvar::new(),
                Condvar::new(),
            )),
        }
    }

    /// Sends `val`, blocking while full. Returns `false` if closed.
    pub fn send(&self, val: T) -> bool {
        let (lock, not_full, not_empty) = &*self.inner;
        let mut guard = lock.lock();
        while guard.queue.len() >= self.capacity && !guard.closed {
            not_full.wait(&mut guard);
        }
        if guard.closed {
            return false;
        }
        guard.queue.push_back(val);
        not_empty.notify_one();
        true
    }

    /// Receives the next value, blocking while empty; returns `None` once closed and drained.
    pub fn recv(&self) -> Option<T> {
        let (lock, not_full, not_empty) = &*self.inner;
        let mut guard = lock.lock();
        while guard.queue.is_empty() && !guard.closed {
            not_empty.wait(&mut guard);
        }
        let item = guard.queue.pop_front();
        if item.is_some() {
            not_full.notify_one();
        }
        item
    }

    /// Closes the channel, waking all blocked senders and receivers.
    pub fn close(&self) {
        let (lock, not_full, not_empty) = &*self.inner;
        let mut guard = lock.lock();
        guard.closed = true;
        not_full.notify_all();
        not_empty.notify_all();
    }
}
