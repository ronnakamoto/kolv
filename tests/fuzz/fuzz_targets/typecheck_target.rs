#![no_main]

use kolv_cap::check_module_safety;
use kolv_codegen_llvm::{emit_llvm_ir, tpde_subset_check};
use kolv_diag::Severity;
use kolv_hir::lower_source;
use kolv_mir::{lower_and_optimize_mir, verify_mir_module};
use kolv_span::FileId;
use kolv_types::typecheck_hir;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let src = String::from_utf8_lossy(data);
    let fid = FileId(1);
    let hir = lower_source(fid, &src);
    let types = typecheck_hir(&hir.module, &[]);
    let safety = check_module_safety(&hir.module, &types);
    let clean = hir
        .diagnostics
        .iter()
        .chain(types.diagnostics.iter())
        .chain(safety.diagnostics.iter())
        .all(|d| d.severity != Severity::Error);
    if clean {
        let mir = lower_and_optimize_mir(&hir.module, &[], &types, &safety);
        verify_mir_module(&mir).expect("MIR verify");
        let ir = emit_llvm_ir("fuzz_tc", &mir, None).expect("LLVM IR");
        tpde_subset_check(&ir).expect("TPDE check");
    }
});
