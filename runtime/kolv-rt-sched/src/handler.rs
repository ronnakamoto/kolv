//! Thread-local stack-discipline lexical capability handler frames (`with` / `parallel.scope`).

use core::cell::RefCell;
use core::ffi::c_void;

/// One active lexical capability binding pinned to the current thread's call stack.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandlerFrame {
    pub tag: u64,
    pub ctx: *mut c_void,
}

thread_local! {
    static HANDLER_STACK: RefCell<Vec<HandlerFrame>> = const { RefCell::new(Vec::new()) };
}

/// RAII lexical guard pushing a capability frame on entry and popping on scope exit/unwind.
#[derive(Debug)]
pub struct HandlerGuard {
    tag: u64,
}

impl HandlerGuard {
    pub fn enter(tag: u64, ctx: *mut c_void) -> Self {
        kolv_handler_push(tag, ctx);
        Self { tag }
    }

    pub fn tag(&self) -> u64 {
        self.tag
    }
}

impl Drop for HandlerGuard {
    fn drop(&mut self) {
        let popped = kolv_handler_pop(self.tag);
        debug_assert!(
            popped,
            "unbalanced lexical handler pop for tag {}",
            self.tag
        );
    }
}

/// Pushes a lexical capability frame `(tag, ctx)` onto the active task stack.
#[unsafe(no_mangle)]
pub extern "C" fn kolv_handler_push(tag: u64, ctx: *mut c_void) {
    HANDLER_STACK.with(|stack| stack.borrow_mut().push(HandlerFrame { tag, ctx }));
}

/// Pops the top capability frame verifying LIFO nesting matches `expected_tag`.
#[unsafe(no_mangle)]
pub extern "C" fn kolv_handler_pop(expected_tag: u64) -> bool {
    HANDLER_STACK.with(|stack| {
        let mut s = stack.borrow_mut();
        match s.pop() {
            Some(frame) if frame.tag == expected_tag => true,
            Some(frame) => {
                s.push(frame);
                false
            }
            None => false,
        }
    })
}

/// Looks up the innermost lexical capability pointer for `tag`.
#[unsafe(no_mangle)]
pub extern "C" fn kolv_handler_lookup(tag: u64) -> *mut c_void {
    HANDLER_STACK.with(|stack| {
        stack
            .borrow()
            .iter()
            .rev()
            .find(|f| f.tag == tag)
            .map_or(core::ptr::null_mut(), |f| f.ctx)
    })
}

pub fn active_handler_depth() -> usize {
    HANDLER_STACK.with(|s| s.borrow().len())
}
