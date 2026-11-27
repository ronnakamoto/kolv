//! LLVM + ThinLTO release compilation pipeline and target platform guards.

use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use kolv_mir::MirModule;

use crate::LlvmCodegenError;
use crate::lower::emit_llvm_ir;
use crate::tpde_check::tpde_subset_check;

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Codegen backend variant inside `kolv-codegen-llvm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendMode {
    LlvmRelease,
    TpdeLinux,
}

/// Output produced by LLVM IR lowering and host Clang/LLVM compilation.
#[derive(Debug, Clone)]
pub struct ReleaseArtifact {
    pub llvm_ir: String,
    pub asm_text: Option<String>,
    pub object_bytes: Vec<u8>,
    pub thinlto_bitcode: Option<Vec<u8>>,
}

/// Emits TPDE-verified LLVM IR, native object code, optional ThinLTO bitcode, and optional assembly.
pub fn emit_release_artifact(
    module_name: &str,
    mir: &MirModule,
    mode: BackendMode,
    emit_thinlto_bc: bool,
    emit_asm: bool,
) -> Result<ReleaseArtifact, LlvmCodegenError> {
    if mode == BackendMode::TpdeLinux && !cfg!(target_os = "linux") {
        return Err(LlvmCodegenError::UnsupportedPlatform(
            "--backend=tpde targets Linux ELF (`x86_64-unknown-linux-gnu` / `aarch64-unknown-linux-gnu`); use `--backend=cranelift` on macOS/Windows dev hosts"
                .to_owned(),
        ));
    }

    let llvm_ir = emit_llvm_ir(module_name, mir, None)?;
    if let Err(violations) = tpde_subset_check(&llvm_ir) {
        let msgs: Vec<String> = violations.iter().map(ToString::to_string).collect();
        return Err(LlvmCodegenError::TpdeSubset(msgs.join("\n")));
    }

    let opt = if mode == BackendMode::TpdeLinux {
        "-O0"
    } else {
        "-O3"
    };
    let object_bytes = compile_llvm_ir_to_object(&llvm_ir, opt, false)?;
    let thinlto_bitcode = if emit_thinlto_bc {
        Some(compile_llvm_ir_to_object(&llvm_ir, opt, true)?)
    } else {
        None
    };
    let asm_text = if emit_asm {
        Some(compile_llvm_ir_to_asm(&llvm_ir, opt)?)
    } else {
        None
    };

    Ok(ReleaseArtifact {
        llvm_ir,
        asm_text,
        object_bytes,
        thinlto_bitcode,
    })
}

/// Emits TPDE-verified LLVM IR and compiles directly to a single ThinLTO bitcode object (`-O3 -flto=thin`).
pub fn emit_thinlto_bitcode_only(
    module_name: &str,
    mir: &MirModule,
) -> Result<Vec<u8>, LlvmCodegenError> {
    let llvm_ir = emit_llvm_ir(module_name, mir, None)?;
    if let Err(violations) = tpde_subset_check(&llvm_ir) {
        let msgs: Vec<String> = violations.iter().map(ToString::to_string).collect();
        return Err(LlvmCodegenError::TpdeSubset(msgs.join("\n")));
    }
    compile_llvm_ir_to_object(&llvm_ir, "-O3", true)
}

/// Compiles textual LLVM IR via host `clang` to a native object file or ThinLTO bitcode object.
pub fn compile_llvm_ir_to_object(
    llvm_ir: &str,
    opt_flag: &str,
    thin_lto: bool,
) -> Result<Vec<u8>, LlvmCodegenError> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let obj_path = std::env::temp_dir().join(format!(
        "kolv_llvm_{}_{seq}.{}",
        std::process::id(),
        if thin_lto { "bc.o" } else { "o" }
    ));

    let mut args = vec!["-x", "ir", opt_flag];
    if thin_lto {
        args.push("-flto=thin");
    }
    args.push("-c");
    args.push("-");
    args.push("-o");

    let mut child = Command::new("clang")
        .args(&args)
        .arg(&obj_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| LlvmCodegenError::Toolchain(format!("failed spawning clang: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(llvm_ir.as_bytes())
            .map_err(|e| LlvmCodegenError::Toolchain(format!("failed writing IR to clang: {e}")))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| LlvmCodegenError::Toolchain(format!("waiting on clang failed: {e}")))?;
    if !output.status.success() {
        let _ = fs::remove_file(&obj_path);
        return Err(LlvmCodegenError::Toolchain(format!(
            "clang object compilation failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    let bytes = fs::read(&obj_path)
        .map_err(|e| LlvmCodegenError::Toolchain(format!("reading compiled object: {e}")))?;
    let _ = fs::remove_file(&obj_path);
    Ok(bytes)
}

/// Compiles textual LLVM IR via host `clang -S` returning native assembly text.
pub fn compile_llvm_ir_to_asm(llvm_ir: &str, opt_flag: &str) -> Result<String, LlvmCodegenError> {
    let mut child = Command::new("clang")
        .args(["-x", "ir", opt_flag, "-S", "-", "-o", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| LlvmCodegenError::Toolchain(format!("failed spawning clang: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(llvm_ir.as_bytes())
            .map_err(|e| LlvmCodegenError::Toolchain(format!("writing IR to clang -S: {e}")))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| LlvmCodegenError::Toolchain(format!("waiting on clang -S failed: {e}")))?;
    if !output.status.success() {
        return Err(LlvmCodegenError::Toolchain(format!(
            "clang assembly emission failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Links multiple ThinLTO bitcode objects alongside C/runtime libraries into one native binary.
pub fn link_thinlto_objects(
    bitcode_objs: &[&Path],
    extra_inputs: &[&Path],
    out_bin: &Path,
) -> Result<(), LlvmCodegenError> {
    let mut cmd = Command::new("clang");
    cmd.args(["-O3", "-flto=thin"]);
    if cfg!(target_os = "linux") {
        cmd.arg("-fuse-ld=lld");
    }
    for p in bitcode_objs {
        cmd.arg(p);
    }
    for p in extra_inputs {
        cmd.arg(p);
    }
    cmd.args(["-lm", "-o"]).arg(out_bin);

    let out = cmd
        .output()
        .map_err(|e| LlvmCodegenError::Toolchain(format!("failed invoking ThinLTO linker: {e}")))?;
    if !out.status.success() {
        return Err(LlvmCodegenError::Toolchain(format!(
            "ThinLTO link failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(())
}
