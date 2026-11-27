//! LLVM + ThinLTO release backend, TPDE-legal IR verifier, and WASM/WIT Component backend.

pub mod attributes;
pub mod lower;
pub mod release;
pub mod tpde_check;
pub mod wasm;
pub mod wit;

use kolv_cap::check_module_safety;
use kolv_diag::Severity;
use kolv_hir::lower_source;
use kolv_mir::{MirModule, lower_and_optimize_mir};
use kolv_span::FileId;
use kolv_types::typecheck_hir;
use thiserror::Error;

pub use lower::emit_llvm_ir;
pub use release::{
    BackendMode, ReleaseArtifact, compile_llvm_ir_to_asm, compile_llvm_ir_to_object,
    emit_release_artifact, emit_thinlto_bitcode_only, link_thinlto_objects,
};
pub use tpde_check::{TpdeViolation, tpde_subset_check};
pub use wasm::{WasmArtifact, WasmOptions, WasmTarget, emit_wasm_artifact};
pub use wit::generate_wit;

/// Errors raised during LLVM IR lowering, TPDE subset verification, release linking, or WASM codegen.
#[derive(Debug, Error)]
pub enum LlvmCodegenError {
    #[error("frontend errors in source:\n{0}")]
    Frontend(String),
    #[error("MIR lowering error: {0}")]
    Lower(String),
    #[error("TPDE subset verification failed:\n{0}")]
    TpdeSubset(String),
    #[error("unsupported target/platform: {0}")]
    UnsupportedPlatform(String),
    #[error("LLVM/Clang toolchain error: {0}")]
    Toolchain(String),
    #[error("WebAssembly/WIT backend error: {0}")]
    Wasm(String),
}

/// Parses, typechecks, verifies safety, and lowers `source` to optimized SSA MIR.
pub fn compile_source_to_mir(file: FileId, source: &str) -> Result<MirModule, LlvmCodegenError> {
    let lowered = lower_source(file, source);
    let types = typecheck_hir(&lowered.module, &[]);
    let safety = check_module_safety(&lowered.module, &types);

    let mut errs = Vec::new();
    for d in lowered
        .diagnostics
        .iter()
        .chain(types.diagnostics.iter())
        .chain(safety.diagnostics.iter())
    {
        if d.severity == Severity::Error {
            errs.push(format!("[{}] {}", d.code, d.message));
        }
    }
    if !errs.is_empty() {
        return Err(LlvmCodegenError::Frontend(errs.join("\n")));
    }

    Ok(lower_and_optimize_mir(
        &lowered.module,
        &[],
        &types,
        &safety,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kolv_codegen_cranelift::JitEngine;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    fn tpde_subset_verifier_passes_stdlib_and_m1_and_rejects_illegal_ir() {
        let illegal = concat!(
            "define void @bad() {\n",
            "  %v = add <17 x i64> zeroinitializer, zeroinitializer\n",
            "  %w = add i129 0, 1\n",
            "  %p = call ptr @llvm.coro.begin(token none, ptr null)\n",
            "  %s = add <vscale x 4 x i32> zeroinitializer, zeroinitializer\n",
            "  %o = load i64, i64* null\n",
            "  indirectbr ptr null, []\n",
            "  ret void\n",
            "}\n",
        );
        let errs = tpde_subset_check(illegal).expect_err("must reject illegal IR");
        assert!(errs.len() >= 6, "{errs:?}");

        let root = workspace_root();
        let mut checked = 0usize;
        for dir in ["stdlib", "tests/m1_stress"] {
            let mut stack = vec![root.join(dir)];
            while let Some(p) = stack.pop() {
                for entry in fs::read_dir(&p).expect("read_dir") {
                    let path = entry.expect("entry").path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path.extension().and_then(|e| e.to_str()) == Some("kolv") {
                        let src = fs::read_to_string(&path).expect("read kolv");
                        let mir =
                            compile_source_to_mir(FileId(10 + checked as u32), &src).expect("mir");
                        let ir = emit_llvm_ir("check", &mir, None).expect("ir");
                        tpde_subset_check(&ir).unwrap_or_else(|v| {
                            panic!("TPDE check failed on {}:\n{v:?}\n{ir}", path.display());
                        });
                        checked += 1;
                    }
                }
            }
        }
        assert!(
            checked >= 10,
            "expected >=10 stdlib+stress files, got {checked}"
        );
    }

    #[test]
    fn noalias_attributes_enable_llvm_simd_vectorization() {
        let src = concat!(
            "fn vec_fma(a: in Slice[F64], b: in Slice[F64], c: inout Slice[F64], n: Int):\n",
            "    for i in 0..n:\n",
            "        c[i] = a[i] * b[i] + c[i]\n",
        );
        let mir = compile_source_to_mir(FileId(50), src).expect("mir");
        let artifact =
            emit_release_artifact("noalias_simd", &mir, BackendMode::LlvmRelease, false, true)
                .expect("release artifact");
        assert!(
            artifact.llvm_ir.contains("readonly nofree align 8")
                && artifact.llvm_ir.contains("noalias nofree align 8"),
            "{}",
            artifact.llvm_ir
        );
        let asm = artifact.asm_text.expect("asm");
        let has_simd = asm.contains(".2d")
            || asm.contains(".4s")
            || asm.contains("mulpd")
            || asm.contains("vmulpd")
            || asm.contains("fmul\tv")
            || asm.contains("fmla");
        assert!(has_simd, "expected SIMD vector ops in asm:\n{asm}");
    }

    #[test]
    fn thinlto_links_c_harness_strictly_with_rt_core() {
        let root = workspace_root();
        let src = fs::read_to_string(root.join("tests/m1_stress/05_c_buffer.kolv")).expect("read");
        let mir = compile_source_to_mir(FileId(51), &src).expect("mir");
        let artifact =
            emit_release_artifact("c_buf_lto", &mir, BackendMode::LlvmRelease, true, false)
                .expect("release");
        let bc = artifact.thinlto_bitcode.expect("thinlto bitcode");
        assert!(
            !artifact.llvm_ir.contains("kolv_handler")
                && !artifact.llvm_ir.contains("kolv_capsule"),
            "{}",
            artifact.llvm_ir
        );

        let lib_a = root.join("target/debug/libkolv_rt_core.a");
        if !lib_a.exists() {
            let status = Command::new("cargo")
                .current_dir(&root)
                .args(["build", "-p", "kolv-rt-core"])
                .status()
                .expect("cargo build kolv-rt-core");
            assert!(status.success());
        }

        let work = std::env::temp_dir().join(format!("kolv_llvm_lto_{}", std::process::id()));
        let _ = fs::remove_dir_all(&work);
        fs::create_dir_all(&work).expect("mkdir");
        let bc_path = work.join("05_c_buffer.bc.o");
        let bin_path = work.join("matmul_thinlto");
        fs::write(&bc_path, &bc).expect("write bc");
        let c_src = root.join("tests/m1_stress/05_c_buffer.c");
        link_thinlto_objects(&[&bc_path], &[&c_src, &lib_a], &bin_path).expect("link");
        let out = Command::new(&bin_path).output().expect("exec");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let _ = fs::remove_dir_all(&work);
    }

    #[test]
    fn wasm32_wasip2_component_and_cross_backend_parity() {
        let src = concat!(
            "fn fib(n: Int) -> Int:\n",
            "    if n < 2:\n",
            "        return n\n",
            "    return fib(n - 1) + fib(n - 2)\n\n",
            "fn sum_squares(n: Int) -> Int:\n",
            "    var acc: Int = 0\n",
            "    for i in 1..n:\n",
            "        acc += i * i\n",
            "    return acc\n\n",
            "fn run_all() -> Int:\n",
            "    return fib(15) + sum_squares(12)\n",
        );
        let mir = compile_source_to_mir(FileId(52), src).expect("mir");
        let expected = 610 + 506; // fib(15)=610, sum(1^2..11^2)=506

        // 1. Cranelift JIT parity
        let jit = JitEngine::compile(&mir).expect("jit");
        assert_eq!(jit.call_i64_0("run_all").expect("jit run_all"), expected);

        // 2. LLVM -O3 native parity
        let rel = emit_release_artifact("parity", &mir, BackendMode::LlvmRelease, false, false)
            .expect("llvm release");
        let work = std::env::temp_dir().join(format!("kolv_parity_{}", std::process::id()));
        let _ = fs::remove_dir_all(&work);
        fs::create_dir_all(&work).expect("mkdir");
        let obj = work.join("parity.o");
        let driver = work.join("driver.c");
        let bin = work.join("parity_bin");
        fs::write(&obj, &rel.object_bytes).expect("write obj");
        fs::write(
            &driver,
            "#include <stdint.h>\nextern int64_t run_all(void);\nint main(void) { return run_all() == 1116 ? 0 : 1; }\n",
        )
        .expect("write driver");
        let link = Command::new("cc")
            .args([&driver, &obj, &PathBuf::from("-o"), &bin])
            .output()
            .expect("cc");
        assert!(
            link.status.success(),
            "{}",
            String::from_utf8_lossy(&link.stderr)
        );
        assert!(Command::new(&bin).status().expect("run").success());

        // 3. Core WASM executed via Node.js parity
        let core_wasm = emit_wasm_artifact(
            "parity_pkg",
            &mir,
            WasmOptions {
                target: WasmTarget::CoreWasm32,
                stack_switching: true,
            },
        )
        .expect("core wasm");
        let wasm_path = work.join("parity.wasm");
        fs::write(&wasm_path, &core_wasm.wasm_bytes).expect("write wasm");
        let node_out = Command::new("node")
            .args([
                "-e",
                    &format!(
                        "const fs=require('fs');const m=new WebAssembly.Module(fs.readFileSync({wasm_path:?}));const i=new WebAssembly.Instance(m);console.log(i.exports.run_all().toString());",
                    ),
            ])
            .output()
            .expect("node wasm");
        assert!(
            node_out.status.success(),
            "{}",
            String::from_utf8_lossy(&node_out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&node_out.stdout).trim(), "1116");
        let _ = fs::remove_dir_all(&work);

        // 4. wasm32-wasip2 Component Model + stack switching section check
        let comp = emit_wasm_artifact(
            "wasm_component",
            &mir,
            WasmOptions {
                target: WasmTarget::WasiP2Component,
                stack_switching: true,
            },
        )
        .expect("wasip2 component");
        assert!(comp.is_component);
        assert!(comp.stack_switching_enabled);
        assert!(
            comp.wit_text
                .contains("export sum-squares: func(n: s64) -> s64;")
        );
    }

    #[test]
    fn intrinsics_compile_and_pass_tpde_check() {
        let src = concat!(
            "enum Cell:\n",
            "    Empty\n",
            "    Pair(Cell, Cell)\n\n",
            "fn compute(n: Int, mask: Int) -> F64:\n",
            "    let shifted = bit_shl(n, 2)\n",
            "    let masked = bit_and(bit_or(shifted, 1), mask)\n",
            "    let f = masked.to_f64()\n",
            "    let r = sqrt(f)\n",
            "    let back = r.to_int()\n",
            "    return back.to_f64() + r\n\n",
            "fn drop_pair(take c: Cell):\n",
            "    free_cell(take c)\n",
        );
        let mir = compile_source_to_mir(FileId(55), src).expect("mir");
        let ir = emit_llvm_ir("intrinsics_check", &mir, None).expect("ir");
        tpde_subset_check(&ir).expect("tpde legal");
        assert!(ir.contains("@llvm.sqrt.f64"), "{ir}");
        assert!(ir.contains("sitofp i64"), "{ir}");
        assert!(ir.contains("fptosi double"), "{ir}");
        assert!(ir.contains("@kolv_free"), "{ir}");
        let bc = emit_thinlto_bitcode_only("intrinsics_check", &mir).expect("bc");
        assert_ne!(bc.len(), 0);
    }

    #[test]
    fn wasm32_lowers_float_and_bit_intrinsics() {
        let src = concat!(
            "fn calc(n: Int) -> Int:\n",
            "    let m = bit_and(bit_or(bit_shl(n, 2), 3), 255)\n",
            "    let f = m.to_f64()\n",
            "    let r = sqrt(f * f)\n",
            "    return bit_xor(r.to_int(), 1)\n",
        );
        let mir = compile_source_to_mir(FileId(56), src).expect("mir");
        let wasm = emit_wasm_artifact(
            "intrinsics_wasm",
            &mir,
            WasmOptions {
                target: WasmTarget::CoreWasm32,
                stack_switching: false,
            },
        )
        .expect("core wasm32 validates float and bit intrinsics");
        assert!(wasm.wasm_bytes.starts_with(b"\0asm\x01\0\0\0"));
    }

    #[test]
    fn slice_header_hoist_and_tree_borrows_alias_scopes() {
        let src = concat!(
            "fn scale_pair(a: in Slice[F64], b: in Slice[F64], out: inout Slice[F64], n: Int):\n",
            "    for i in 0..n:\n",
            "        out[i] = a[i] + b[i]\n",
        );
        let mir = compile_source_to_mir(FileId(57), src).expect("mir");
        let ir = emit_llvm_ir("slice_scopes", &mir, None).expect("ir");
        tpde_subset_check(&ir).expect("tpde legal");
        assert!(ir.contains("kolv_slice_domain"), "{ir}");
        assert!(ir.contains("!alias.scope"), "{ir}");
        assert!(ir.contains("!noalias"), "{ir}");

        // Verify `a` and `b` (both `in`) share no mutual !noalias list entry, whereas `out` (`inout`) excludes both.
        let p0_scope = ir
            .lines()
            .find(|l| l.contains("kolv_slice_p0"))
            .and_then(|l| l.split('=').next())
            .map(str::trim)
            .expect("p0 scope");
        let p1_scope = ir
            .lines()
            .find(|l| l.contains("kolv_slice_p1"))
            .and_then(|l| l.split('=').next())
            .map(str::trim)
            .expect("p1 scope");
        let p2_scope = ir
            .lines()
            .find(|l| l.contains("kolv_slice_p2"))
            .and_then(|l| l.split('=').next())
            .map(str::trim)
            .expect("p2 scope");
        let mut checked_in_noalias = false;
        let mut checked_out_noalias = false;
        for line in ir.lines() {
            if let Some((_, rhs)) = line.split_once("!alias.scope ")
                && let Some((scope_id, after)) = rhs.split_once(", !noalias ")
            {
                let sc_def = ir
                    .lines()
                    .find(|l| l.starts_with(&format!("{} =", scope_id.trim())))
                    .expect("scope md");
                let na_def = ir
                    .lines()
                    .find(|l| l.starts_with(&format!("{} =", after.trim())))
                    .expect("noalias md");
                if sc_def.contains(p0_scope) || sc_def.contains(p1_scope) {
                    checked_in_noalias = true;
                    assert!(na_def.contains(p2_scope), "{na_def}");
                    assert!(
                        !na_def.contains(p0_scope) && !na_def.contains(p1_scope),
                        "two `in` slices must not exclude each other: {na_def}"
                    );
                } else if sc_def.contains(p2_scope) && line.contains("store double") {
                    checked_out_noalias = true;
                    assert!(
                        na_def.contains(p0_scope) && na_def.contains(p1_scope),
                        "`inout` slice must exclude both `in` slices: {na_def}"
                    );
                }
            }
        }
        assert!(checked_in_noalias && checked_out_noalias, "{ir}");
        let obj = crate::release::compile_llvm_ir_to_object(&ir, "-O3", false).expect("clang -O3");
        assert_ne!(obj.len(), 0);
    }
}
