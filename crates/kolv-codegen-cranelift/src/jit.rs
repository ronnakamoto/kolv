//! Cranelift JIT compilation and typed native execution for `kolv run`, REPL, and tests.

use std::cell::RefCell;
use std::fmt;
use std::fmt::Write as _;

use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, default_libcall_names};
use kolv_mir::MirModule;
use kolv_rt_core::mem::{kolv_alloc, kolv_alloc_count, kolv_free, kolv_reset_alloc_count};
use kolv_rt_core::{
    kolv_cow_alloc, kolv_cow_detach_if_shared, kolv_cow_free, kolv_rc_dec_atomic,
    kolv_rc_dec_local, kolv_rc_inc_atomic, kolv_rc_inc_local,
};
use kolv_rt_sched::{
    kolv_capsule_raw_free, kolv_capsule_raw_lock, kolv_capsule_raw_new, kolv_capsule_raw_unlock,
    kolv_handler_lookup, kolv_handler_pop, kolv_handler_push,
};
use kolv_types::Ty;
use rustc_hash::FxHashMap;

use crate::CodegenError;
use crate::abi::is_void_return;
use crate::lower::lower_mir_module;

/// Typed scalar value returned by zero-argument entrypoints under [`JitEngine::call_main`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JitResult {
    Int(i64),
    Float(f64),
    Bool(bool),
    Unit,
}

impl fmt::Display for JitResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::Unit => f.write_str("()"),
        }
    }
}

/// JIT-compiled Kolv module owning executable code memory until dropped.
pub struct JitEngine {
    module: JITModule,
    fn_ids: FxHashMap<String, FuncId>,
    fn_metas: FxHashMap<String, (usize, Ty, bool)>,
}

impl fmt::Debug for JitEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JitEngine")
            .field("fn_count", &self.fn_ids.len())
            .finish_non_exhaustive()
    }
}

impl JitEngine {
    /// Compiles and links `mir` into host memory alongside runtime C-ABI symbols.
    pub fn compile(mir: &MirModule) -> Result<Self, CodegenError> {
        Self::compile_with_symbols(mir, &[])
    }

    /// Compiles and links `mir` into host memory with additional host FFI symbols.
    pub fn compile_with_symbols(
        mir: &MirModule,
        extra_syms: &[(&str, *const u8)],
    ) -> Result<Self, CodegenError> {
        let mut builder =
            JITBuilder::with_flags(&[("opt_level", "speed")], default_libcall_names())?;
        register_runtime_symbols(&mut builder);
        builder.symbols(extra_syms.iter().copied());

        let mut module = JITModule::new(builder);
        let (mut fn_ids, _) = lower_mir_module(&mut module, mir, false)?;
        module.finalize_definitions()?;

        let mut fn_metas = FxHashMap::default();
        for f in &mir.functions {
            let meta = (f.params.len(), f.ret_ty.clone(), is_void_return(f));
            fn_metas.insert(f.name.clone(), meta.clone());
            if let Some(sym) = &f.export_symbol {
                if let Some(&fid) = fn_ids.get(&f.name) {
                    fn_ids.insert(sym.clone(), fid);
                }
                fn_metas.insert(sym.clone(), meta);
            }
        }

        Ok(Self {
            module,
            fn_ids,
            fn_metas,
        })
    }

    /// Returns the finalized host machine code address for `name`.
    pub fn fn_ptr(&self, name: &str) -> Result<*const u8, CodegenError> {
        let &fid = self
            .fn_ids
            .get(name)
            .ok_or_else(|| CodegenError::MissingSymbol(name.to_owned()))?;
        Ok(self.module.get_finalized_function(fid))
    }

    pub fn call_i64_0(&self, name: &str) -> Result<i64, CodegenError> {
        self.expect_arity(name, 0)?;
        let ptr = self.fn_ptr(name)?;
        // SAFETY: Signature arity was verified against MIR metadata and memory is finalized.
        let func: unsafe extern "C" fn() -> i64 = unsafe { std::mem::transmute(ptr) };
        // SAFETY: Callee follows host C ABI returning one `I64` scalar/pointer.
        Ok(unsafe { func() })
    }

    pub fn call_i64_1(&self, name: &str, a0: i64) -> Result<i64, CodegenError> {
        self.expect_arity(name, 1)?;
        let ptr = self.fn_ptr(name)?;
        // SAFETY: Signature arity was verified against MIR metadata and memory is finalized.
        let func: unsafe extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        // SAFETY: Callee expects 1 pointer/integer argument and returns `I64`.
        Ok(unsafe { func(a0) })
    }

    pub fn call_i64_2(&self, name: &str, a0: i64, a1: i64) -> Result<i64, CodegenError> {
        self.expect_arity(name, 2)?;
        let ptr = self.fn_ptr(name)?;
        // SAFETY: Signature arity was verified against MIR metadata and memory is finalized.
        let func: unsafe extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        // SAFETY: Callee expects 2 pointer/integer arguments and returns `I64`.
        Ok(unsafe { func(a0, a1) })
    }

    /// Invokes a 1-arg `(in Slice[U8]) -> Int` JIT function over a zero-copy foreign buffer view
    /// and returns `(result, alloc_count)`.
    pub fn call_slice_i64_with_allocs(
        &self,
        name: &str,
        bytes: &[u8],
    ) -> Result<(i64, usize), CodegenError> {
        let mut owned = bytes.to_vec();
        let data_ptr = if owned.is_empty() {
            core::ptr::null_mut()
        } else {
            owned.as_mut_ptr()
        };
        let buf = kolv_rt_core::foreign::kolv_foreign_buf_new(
            data_ptr,
            owned.len(),
            None,
            core::ptr::null_mut(),
        );
        if buf.is_null() {
            return Err(CodegenError::Lower(
                "kolv_foreign_buf_new returned null".to_owned(),
            ));
        }
        kolv_rt_core::mem::kolv_reset_alloc_count();
        #[allow(clippy::cast_possible_wrap)]
        let arg = buf as usize as i64;
        let res = self.call_i64_1(name, arg);
        let allocs = kolv_rt_core::mem::kolv_alloc_count();
        // SAFETY: `buf` was allocated by `kolv_foreign_buf_new` above and is released once after call returns.
        unsafe { kolv_rt_core::foreign::kolv_foreign_buf_release(buf) };
        drop(owned);
        res.map(|v| (v, allocs))
    }

    pub fn call_f64_0(&self, name: &str) -> Result<f64, CodegenError> {
        self.expect_arity(name, 0)?;
        let ptr = self.fn_ptr(name)?;
        // SAFETY: Signature arity was verified against MIR metadata and memory is finalized.
        let func: unsafe extern "C" fn() -> f64 = unsafe { std::mem::transmute(ptr) };
        // SAFETY: Callee returns `F64`.
        Ok(unsafe { func() })
    }

    pub fn call_void_0(&self, name: &str) -> Result<(), CodegenError> {
        self.expect_arity(name, 0)?;
        let ptr = self.fn_ptr(name)?;
        // SAFETY: Signature arity was verified against MIR metadata and memory is finalized.
        let func: unsafe extern "C" fn() = unsafe { std::mem::transmute(ptr) };
        // SAFETY: Zero-arg void function.
        unsafe { func() };
        Ok(())
    }

    pub fn call_void_4(
        &self,
        name: &str,
        a0: i64,
        a1: i64,
        a2: i64,
        a3: i64,
    ) -> Result<(), CodegenError> {
        self.expect_arity(name, 4)?;
        let ptr = self.fn_ptr(name)?;
        // SAFETY: Signature arity was verified against MIR metadata and memory is finalized.
        let func: unsafe extern "C" fn(i64, i64, i64, i64) = unsafe { std::mem::transmute(ptr) };
        // SAFETY: Callee expects 4 register arguments and returns void.
        unsafe { func(a0, a1, a2, a3) };
        Ok(())
    }

    /// Invokes a zero-argument entrypoint and decodes its scalar or unit result.
    pub fn call_main(&self, name: &str) -> Result<JitResult, CodegenError> {
        let (arity, ret_ty, void_ret) = self
            .fn_metas
            .get(name)
            .ok_or_else(|| CodegenError::MissingSymbol(name.to_owned()))?
            .clone();
        if arity != 0 {
            return Err(CodegenError::Lower(format!(
                "`{name}` expects {arity} args; expected zero-argument entrypoint"
            )));
        }
        if void_ret {
            self.call_void_0(name)?;
            return Ok(JitResult::Unit);
        }
        match ret_ty {
            Ty::F64 => Ok(JitResult::Float(self.call_f64_0(name)?)),
            Ty::Bool => Ok(JitResult::Bool(self.call_i64_0(name)? != 0)),
            _ => Ok(JitResult::Int(self.call_i64_0(name)?)),
        }
    }

    fn expect_arity(&self, name: &str, expected: usize) -> Result<(), CodegenError> {
        let Some(&(arity, _, _)) = self.fn_metas.get(name) else {
            return Err(CodegenError::MissingSymbol(name.to_owned()));
        };
        if arity != expected {
            return Err(CodegenError::Lower(format!(
                "`{name}` expects {arity} arguments, called with {expected}"
            )));
        }
        Ok(())
    }
}

fn register_runtime_symbols(builder: &mut JITBuilder) {
    builder.symbols([
        ("kolv_alloc", kolv_alloc as *const u8),
        ("kolv_free", kolv_free as *const u8),
        ("kolv_rc_inc_local", kolv_rc_inc_local as *const u8),
        ("kolv_rc_dec_local", kolv_rc_dec_local as *const u8),
        ("kolv_rc_inc_atomic", kolv_rc_inc_atomic as *const u8),
        ("kolv_rc_dec_atomic", kolv_rc_dec_atomic as *const u8),
        ("kolv_cow_alloc", kolv_cow_alloc as *const u8),
        (
            "kolv_cow_detach_if_shared",
            kolv_cow_detach_if_shared as *const u8,
        ),
        ("kolv_cow_free", kolv_cow_free as *const u8),
        ("kolv_handler_push", kolv_handler_push as *const u8),
        ("kolv_handler_pop", kolv_handler_pop as *const u8),
        ("kolv_handler_lookup", kolv_handler_lookup as *const u8),
        ("kolv_capsule_raw_new", kolv_capsule_raw_new as *const u8),
        ("kolv_capsule_raw_lock", kolv_capsule_raw_lock as *const u8),
        (
            "kolv_capsule_raw_unlock",
            kolv_capsule_raw_unlock as *const u8,
        ),
        ("kolv_capsule_raw_free", kolv_capsule_raw_free as *const u8),
        ("kolv_alloc_count", kolv_alloc_count as *const u8),
        (
            "kolv_reset_alloc_count",
            kolv_reset_alloc_count as *const u8,
        ),
        ("kolv_rt_assert_eq_int", kolv_rt_assert_eq_int as *const u8),
        ("kolv_rt_assert_true", kolv_rt_assert_true as *const u8),
        ("kolv_rt_println", kolv_rt_println as *const u8),
        ("kolv_rt_cli_argc", kolv_rt_cli_argc as *const u8),
        ("kolv_rt_cli_arg_eq", kolv_rt_cli_arg_eq as *const u8),
    ]);
}

#[derive(Default)]
struct JitRunContext {
    cli_args: Vec<String>,
    stdout_buf: String,
    capture_stdout: bool,
    test_failure: Option<String>,
}

thread_local! {
    static JIT_RUN_CTX: RefCell<JitRunContext> = RefCell::new(JitRunContext::default());
}

/// Sets CLI arguments visible to `cli_argc()` and `cli_arg_eq()` on the current thread.
pub fn set_cli_args(args: Vec<String>) {
    JIT_RUN_CTX.with(|ctx| {
        ctx.borrow_mut().cli_args = args;
    });
}

/// Resets thread-local stdout capture and failure status before executing a JIT function/test.
pub fn begin_run_capture(capture_stdout: bool) {
    JIT_RUN_CTX.with(|ctx| {
        let mut guard = ctx.borrow_mut();
        guard.stdout_buf.clear();
        guard.capture_stdout = capture_stdout;
        guard.test_failure = None;
    });
}

/// Drains captured stdout lines emitted via `println(...)` on the current thread.
pub fn take_captured_stdout() -> String {
    JIT_RUN_CTX.with(|ctx| std::mem::take(&mut ctx.borrow_mut().stdout_buf))
}

/// Drains the first recorded `assert_*` failure message on the current thread, if any.
pub fn take_test_failure() -> Option<String> {
    JIT_RUN_CTX.with(|ctx| ctx.borrow_mut().test_failure.take())
}

fn read_kolv_str(ptr: *const u8) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: Caller passes a live `CowBuf` or `ForeignBuf` header aligned to 8 bytes.
    let (data_ptr, len) = unsafe {
        #[allow(clippy::cast_ptr_alignment)]
        let hdr = ptr.cast::<u64>().read();
        let is_foreign = (hdr >> 56) & 1 != 0;
        if is_foreign {
            #[allow(clippy::cast_ptr_alignment)]
            let d = ptr.add(8).cast::<*const u8>().read();
            #[allow(clippy::cast_ptr_alignment)]
            let l = ptr.add(16).cast::<usize>().read();
            (d, l)
        } else {
            #[allow(clippy::cast_ptr_alignment)]
            let l = ptr.add(8).cast::<usize>().read();
            (ptr.add(24), l)
        }
    };
    if data_ptr.is_null() || len == 0 {
        return String::new();
    }
    let clamped = len.min(16 * 1024 * 1024);
    // SAFETY: `data_ptr` points to `clamped` readable UTF-8 bytes in the buffer.
    let bytes = unsafe { std::slice::from_raw_parts(data_ptr, clamped) };
    String::from_utf8_lossy(bytes).into_owned()
}

extern "C" fn kolv_rt_println(msg_ptr: *const u8) {
    let text = read_kolv_str(msg_ptr);
    JIT_RUN_CTX.with(|ctx| {
        let mut guard = ctx.borrow_mut();
        if guard.capture_stdout {
            guard.stdout_buf.push_str(&text);
            guard.stdout_buf.push('\n');
        } else {
            println!("{text}");
        }
    });
}

extern "C" fn kolv_rt_assert_eq_int(actual: i64, expected: i64) {
    if actual != expected {
        JIT_RUN_CTX.with(|ctx| {
            let mut guard = ctx.borrow_mut();
            if guard.test_failure.is_none() {
                let mut msg = String::new();
                let _ = write!(msg, "assertion failed: expected {expected}, got {actual}");
                guard.test_failure = Some(msg);
            }
        });
    }
}

extern "C" fn kolv_rt_assert_true(cond: i64) {
    if cond == 0 {
        JIT_RUN_CTX.with(|ctx| {
            let mut guard = ctx.borrow_mut();
            if guard.test_failure.is_none() {
                guard.test_failure = Some("assertion failed: condition was false".to_owned());
            }
        });
    }
}

extern "C" fn kolv_rt_cli_argc() -> i64 {
    JIT_RUN_CTX.with(|ctx| i64::try_from(ctx.borrow().cli_args.len()).unwrap_or(0))
}

extern "C" fn kolv_rt_cli_arg_eq(idx: i64, expected_ptr: *const u8) -> i64 {
    let expected = read_kolv_str(expected_ptr);
    let matches = usize::try_from(idx).is_ok_and(|i| {
        JIT_RUN_CTX.with(|ctx| ctx.borrow().cli_args.get(i).is_some_and(|a| a == &expected))
    });
    i64::from(matches)
}
