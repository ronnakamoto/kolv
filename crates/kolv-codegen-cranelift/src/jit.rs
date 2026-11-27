//! Cranelift JIT compilation and typed native execution for `kolv run`, REPL, and tests.

use std::fmt;

use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, default_libcall_names};
use kolv_mir::MirModule;
use kolv_rt_core::mem::{kolv_alloc, kolv_free};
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
        let mut builder =
            JITBuilder::with_flags(&[("opt_level", "speed")], default_libcall_names())?;
        register_runtime_symbols(&mut builder);

        let mut module = JITModule::new(builder);
        let (fn_ids, _) = lower_mir_module(&mut module, mir, false)?;
        module.finalize_definitions()?;

        let fn_metas = mir
            .functions
            .iter()
            .map(|f| {
                (
                    f.name.clone(),
                    (f.params.len(), f.ret_ty.clone(), is_void_return(f)),
                )
            })
            .collect();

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
    ]);
}
