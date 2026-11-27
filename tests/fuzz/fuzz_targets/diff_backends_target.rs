#![no_main]

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::{JitEngine, emit_aot_object};
use kolv_codegen_llvm::{
    BackendMode, WasmOptions, WasmTarget, emit_release_artifact, emit_wasm_artifact,
};
use kolv_diag::Severity;
use kolv_hir::lower_source;
use kolv_mir::{lower_and_optimize_mir, verify_mir_module};
use kolv_span::FileId;
use kolv_types::typecheck_hir;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let seed = data
        .iter()
        .fold(0i64, |a, &b| a.wrapping_mul(31).wrapping_add(i64::from(b)))
        % 100;
    let src = format!(
        "fn main() -> Int:\n    var acc: Int = {seed}\n    for i in 0..8:\n        acc += i * 3\n    return acc\n"
    );
    let hir = lower_source(FileId(1), &src);
    let types = typecheck_hir(&hir.module, &[]);
    let safety = check_module_safety(&hir.module, &types);
    if hir
        .diagnostics
        .iter()
        .chain(types.diagnostics.iter())
        .chain(safety.diagnostics.iter())
        .any(|d| d.severity == Severity::Error)
    {
        return;
    }
    let mir = lower_and_optimize_mir(&hir.module, &[], &types, &safety);
    verify_mir_module(&mir).expect("MIR verify");
    let _jit = JitEngine::compile(&mir).expect("JIT");
    let _aot = emit_aot_object("fuzz_diff", &mir).expect("AOT");
    let _llvm = emit_release_artifact("fuzz_diff", &mir, BackendMode::LlvmRelease, false, false)
        .expect("LLVM");
    let _wasm = emit_wasm_artifact(
        "fuzz_diff",
        &mir,
        WasmOptions {
            target: WasmTarget::CoreWasm32,
            stack_switching: false,
        },
    )
    .expect("WASM");
});
