//! Command execution logic backing `kolv build`, `check`, `fmt`, `explain`, `clean`, and `test`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::{JitEngine, JitResult, emit_aot_object};
use kolv_codegen_llvm::{
    BackendMode, WasmOptions, WasmTarget, emit_release_artifact, emit_wasm_artifact,
};
use kolv_diag::{Diagnostic, DiagnosticRenderer, JsonRenderer, Severity, TerminalRenderer};
use kolv_explain::{explain_source, render_json as render_explain_json, render_text};
use kolv_fmt::format_source;
use kolv_hir::{HirModule, ModuleInterface, lower_source};
use kolv_ksum::{CguCache, KSUM_ABI_VERSION, build_ksum, stable_hash};
use kolv_mir::{ExplainStats, ExternalFnSummary, MirModule, lower_and_optimize_mir_with_summaries};
use kolv_span::{FileId, SourceMap};
use kolv_types::typecheck_hir;

/// Summary output returned by CLI commands for programmatic verification.
#[derive(Debug, Default)]
pub struct CliOutcome {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Collects `.kolv` source files deterministically from files or directories.
pub fn collect_kolv_files(paths: &[PathBuf]) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in paths {
        collect_one(p, &mut files)?;
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn collect_one(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if path.is_file() {
        if path.extension().and_then(|s| s.to_str()) == Some("kolv") {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path)?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect();
        entries.sort();
        for entry in entries {
            if entry.file_name().and_then(|s| s.to_str()) == Some(".kolv")
                || entry.file_name().and_then(|s| s.to_str()) == Some("target")
            {
                continue;
            }
            collect_one(&entry, out)?;
        }
    }
    Ok(())
}

pub fn run_fmt(paths: &[PathBuf], check_only: bool) -> CliOutcome {
    let Ok(files) = collect_kolv_files(paths) else {
        return CliOutcome {
            exit_code: 1,
            stderr: "failed to enumerate input files\n".to_owned(),
            ..CliOutcome::default()
        };
    };
    let mut out = CliOutcome::default();
    for (idx, file) in files.iter().enumerate() {
        let Ok(src) = fs::read_to_string(file) else {
            out.exit_code = 1;
            let _ = writeln!(out.stderr, "cannot read {}", file.display());
            continue;
        };
        let fid = FileId(idx as u32);
        match format_source(fid, &src) {
            Ok(formatted) if formatted == src => {}
            Ok(formatted) if check_only => {
                let _ = formatted;
                out.exit_code = 1;
                let _ = writeln!(out.stdout, "would reformat {}", file.display());
            }
            Ok(formatted) => {
                if let Err(err) = fs::write(file, formatted) {
                    out.exit_code = 1;
                    let _ = writeln!(out.stderr, "cannot write {}: {err}", file.display());
                } else {
                    let _ = writeln!(out.stdout, "formatted {}", file.display());
                }
            }
            Err(err) => {
                out.exit_code = 1;
                let _ = writeln!(out.stderr, "{}: {err}", file.display());
            }
        }
    }
    out
}

pub fn run_check(paths: &[PathBuf], json_mode: bool) -> CliOutcome {
    let Ok(files) = collect_kolv_files(paths) else {
        return CliOutcome {
            exit_code: 1,
            stderr: "failed to enumerate input files\n".to_owned(),
            ..CliOutcome::default()
        };
    };
    let mut sm = SourceMap::new();
    let mut all_diags: Vec<Diagnostic> = Vec::new();
    let mut prelude_iface: Option<ModuleInterface> = None;

    for file in &files {
        let Ok(src) = fs::read_to_string(file) else {
            return CliOutcome {
                exit_code: 1,
                stderr: format!("cannot read {}\n", file.display()),
                ..CliOutcome::default()
            };
        };
        let fid = sm.add_file(file.display().to_string(), src.clone());
        let lowered = lower_source(fid, &src);
        let imports: Vec<&ModuleInterface> = prelude_iface.iter().collect();
        let types = typecheck_hir(&lowered.module, &imports);
        let safety = check_module_safety(&lowered.module, &types);

        if is_prelude_name(file) {
            prelude_iface = Some(lowered.module.interface());
        }

        all_diags.extend(lowered.diagnostics);
        all_diags.extend(types.diagnostics);
        all_diags.extend(safety.diagnostics);
    }

    let has_err = all_diags.iter().any(|d| d.severity == Severity::Error);
    let rendered = render_diagnostics(&sm, &all_diags, json_mode);
    CliOutcome {
        exit_code: i32::from(has_err),
        stdout: if json_mode {
            rendered.clone()
        } else {
            String::new()
        },
        stderr: if json_mode { String::new() } else { rendered },
    }
}

pub fn run_explain(file: &Path, fn_filter: Option<&str>, json_mode: bool) -> CliOutcome {
    let Ok(src) = fs::read_to_string(file) else {
        return CliOutcome {
            exit_code: 1,
            stderr: format!("cannot read {}\n", file.display()),
            ..CliOutcome::default()
        };
    };
    let rep = explain_source(&file.display().to_string(), &src, fn_filter);
    let stdout = if json_mode {
        render_explain_json(&rep)
    } else {
        render_text(&rep)
    };
    CliOutcome {
        exit_code: 0,
        stdout,
        stderr: String::new(),
    }
}

/// Build configuration options shared across dev, release, and WebAssembly targets.
#[derive(Debug, Clone, Copy)]
pub struct BuildOptions<'a> {
    pub emit: &'a str,
    pub cache_dir: Option<&'a Path>,
    pub explain_cache: bool,
    pub out_path: Option<&'a Path>,
    pub release: bool,
    pub backend: &'a str,
    pub target: &'a str,
    pub wasm_stack_switching: bool,
}

impl Default for BuildOptions<'_> {
    fn default() -> Self {
        Self {
            emit: "ksum",
            cache_dir: None,
            explain_cache: false,
            out_path: None,
            release: false,
            backend: "cranelift",
            target: "host",
            wasm_stack_switching: false,
        }
    }
}

#[cfg(test)]
pub fn run_build(
    target: &Path,
    emit: &str,
    cache_dir: Option<&Path>,
    explain_cache: bool,
    out_path: Option<&Path>,
) -> CliOutcome {
    run_build_with_options(
        target,
        &BuildOptions {
            emit,
            cache_dir,
            explain_cache,
            out_path,
            ..BuildOptions::default()
        },
    )
}

/// Compiles or caches `target` using explicit backend, profile, and WASM options.
pub fn run_build_with_options(target: &Path, opts: &BuildOptions<'_>) -> CliOutcome {
    let Ok(files) = collect_kolv_files(&[target.to_path_buf()]) else {
        return CliOutcome {
            exit_code: 1,
            stderr: format!("failed to inspect build target {}\n", target.display()),
            ..CliOutcome::default()
        };
    };
    let root_dir = if target.is_dir() {
        target
    } else {
        target.parent().unwrap_or_else(|| Path::new("."))
    };
    let default_cache = root_dir.join(format!(".kolv/cache/{}/{}", opts.target, opts.backend));
    let cache = CguCache::new(opts.cache_dir.unwrap_or(&default_cache), 128 * 1024 * 1024);
    let profile = if opts.release { "release" } else { "dev" };
    let allow_cache_hit = opts.emit == "ksum"
        && !opts.release
        && opts.backend == "cranelift"
        && opts.target == "host";

    let mut sm = SourceMap::new();
    let mut dep_ifaces: Vec<ModuleInterface> = Vec::new();
    let mut dep_summaries: Vec<ExternalFnSummary> = Vec::new();
    let mut dep_hashes: Vec<(String, u64)> = Vec::new();
    let mut all_diags: Vec<Diagnostic> = Vec::new();
    let mut stdout = String::new();
    let mut stderr = String::new();

    for file in &files {
        let Ok(src) = fs::read_to_string(file) else {
            return CliOutcome {
                exit_code: 1,
                stderr: format!("cannot read {}\n", file.display()),
                ..CliOutcome::default()
            };
        };
        let mod_name = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("module")
            .to_owned();
        let fid = sm.add_file(file.display().to_string(), src.clone());
        let lowered = lower_source(fid, &src);
        let iface = lowered.module.interface();
        let iface_hash = stable_hash(&iface);

        // Include interface + own HIR hash so private edits miss only for that CGU
        // while dependents depend strictly on exported interface & summary hashes.
        let own_mir_hash = stable_hash(&(&lowered.module.functions.len(), iface_hash, &src));
        let fp =
            CguCache::compute_cgu_fingerprint(KSUM_ABI_VERSION, profile, own_mir_hash, &dep_hashes);
        let (cached, trace) = cache.lookup_ksum(&mod_name, fp);
        if opts.explain_cache {
            let _ = writeln!(
                stdout,
                "[cache] {}: fp={:016x} hit={} ({})",
                trace.module, trace.fingerprint, trace.hit, trace.reason
            );
        }

        let (summary_hash, ext_added) = if allow_cache_hit && let Some(ksum) = cached {
            let ext = ksum.to_external_summaries();
            let sh = ksum.header.summary_hash;
            (sh, ext)
        } else {
            compile_and_cache_module(
                file,
                &mod_name,
                &src,
                &lowered.module,
                &dep_ifaces,
                &dep_summaries,
                fp,
                &cache,
                opts,
                &mut stdout,
                &mut stderr,
                &mut all_diags,
            )
        };

        all_diags.extend(lowered.diagnostics);
        if is_prelude_name(file) {
            dep_ifaces.push(iface);
            dep_hashes.push((mod_name, summary_hash));
            dep_summaries.extend(ext_added);
        }
    }

    let has_err = all_diags.iter().any(|d| d.severity == Severity::Error) || !stderr.is_empty();
    let diag_str = render_diagnostics(&sm, &all_diags, false);
    stderr.push_str(&diag_str);
    CliOutcome {
        exit_code: i32::from(has_err),
        stdout,
        stderr,
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_and_cache_module(
    source_path: &Path,
    mod_name: &str,
    src: &str,
    hir: &HirModule,
    dep_ifaces: &[ModuleInterface],
    dep_summaries: &[ExternalFnSummary],
    fp: u64,
    cache: &CguCache,
    opts: &BuildOptions<'_>,
    stdout: &mut String,
    stderr: &mut String,
    all_diags: &mut Vec<Diagnostic>,
) -> (u64, Vec<ExternalFnSummary>) {
    let iface_refs: Vec<&ModuleInterface> = dep_ifaces.iter().collect();
    let types = typecheck_hir(hir, &iface_refs);
    let safety = check_module_safety(hir, &types);
    let mir =
        lower_and_optimize_mir_with_summaries(hir, &iface_refs, &types, &safety, dep_summaries);
    let stats = ExplainStats::collect(&mir);

    emit_backend_artifact(source_path, mod_name, &mir, opts, stdout, stderr);

    let ksum = build_ksum(mod_name, src, hir, &types, &safety, &mir, &stats);
    let summary_hash = ksum.header.summary_hash;
    let ext = ksum.to_external_summaries();

    if let Err(err_diag) = cache.store_ksum(mod_name, fp, &ksum) {
        all_diags.push(*err_diag);
    }

    all_diags.extend(types.diagnostics);
    all_diags.extend(safety.diagnostics);
    (summary_hash, ext)
}

fn emit_backend_artifact(
    source_path: &Path,
    mod_name: &str,
    mir: &MirModule,
    opts: &BuildOptions<'_>,
    stdout: &mut String,
    stderr: &mut String,
) {
    if opts.emit == "mir" {
        emit_text_output(opts.out_path, &mir.dump(), stdout, stderr);
    } else if opts.emit == "clif" {
        match emit_aot_object(mod_name, mir) {
            Ok(artifact) => emit_text_output(opts.out_path, &artifact.clif_ir, stdout, stderr),
            Err(err) => {
                let _ = writeln!(stderr, "cranelift codegen error in {mod_name}: {err}");
            }
        }
    } else if matches!(opts.emit, "wasm" | "wit") || opts.target.starts_with("wasm32") {
        emit_wasm_target(source_path, mod_name, mir, opts, stdout, stderr);
    } else if opts.release
        || matches!(opts.backend, "llvm" | "tpde")
        || matches!(opts.emit, "llvm-ir" | "bc" | "asm")
    {
        emit_llvm_or_tpde_target(source_path, mod_name, mir, opts, stdout, stderr);
    } else if opts.emit == "obj" {
        match emit_aot_object(mod_name, mir) {
            Ok(artifact) => write_binary_output(
                source_path,
                opts.out_path,
                "o",
                &artifact.object_bytes,
                stdout,
                stderr,
            ),
            Err(err) => {
                let _ = writeln!(stderr, "cranelift codegen error in {mod_name}: {err}");
            }
        }
    }
}

fn emit_wasm_target(
    source_path: &Path,
    mod_name: &str,
    mir: &MirModule,
    opts: &BuildOptions<'_>,
    stdout: &mut String,
    stderr: &mut String,
) {
    let target = if opts.target == "wasm32-unknown-unknown" {
        WasmTarget::CoreWasm32
    } else {
        WasmTarget::WasiP2Component
    };
    let wasm_opts = WasmOptions {
        target,
        stack_switching: opts.wasm_stack_switching,
    };
    match emit_wasm_artifact(mod_name, mir, wasm_opts) {
        Ok(artifact) => {
            if opts.emit == "wit" {
                emit_text_output(opts.out_path, &artifact.wit_text, stdout, stderr);
            } else if opts.emit == "wasm" {
                write_binary_output(
                    source_path,
                    opts.out_path,
                    "wasm",
                    &artifact.wasm_bytes,
                    stdout,
                    stderr,
                );
            }
        }
        Err(err) => {
            let _ = writeln!(stderr, "wasm codegen error in {mod_name}: {err}");
        }
    }
}

fn emit_llvm_or_tpde_target(
    source_path: &Path,
    mod_name: &str,
    mir: &MirModule,
    opts: &BuildOptions<'_>,
    stdout: &mut String,
    stderr: &mut String,
) {
    let mode = if opts.backend == "tpde" {
        BackendMode::TpdeLinux
    } else {
        BackendMode::LlvmRelease
    };
    let want_bc = opts.emit == "bc";
    let want_asm = opts.emit == "asm";
    match emit_release_artifact(mod_name, mir, mode, want_bc, want_asm) {
        Ok(artifact) => match opts.emit {
            "llvm-ir" => emit_text_output(opts.out_path, &artifact.llvm_ir, stdout, stderr),
            "asm" => {
                if let Some(asm) = &artifact.asm_text {
                    emit_text_output(opts.out_path, asm, stdout, stderr);
                }
            }
            "bc" => {
                if let Some(bc) = &artifact.thinlto_bitcode {
                    write_binary_output(source_path, opts.out_path, "bc", bc, stdout, stderr);
                }
            }
            "obj" => write_binary_output(
                source_path,
                opts.out_path,
                "o",
                &artifact.object_bytes,
                stdout,
                stderr,
            ),
            _ => {}
        },
        Err(err) => {
            let _ = writeln!(stderr, "llvm/tpde codegen error in {mod_name}: {err}");
        }
    }
}

fn emit_text_output(out_path: Option<&Path>, text: &str, stdout: &mut String, stderr: &mut String) {
    if let Some(dest) = out_path {
        if let Err(err) = fs::write(dest, text) {
            let _ = writeln!(stderr, "failed writing {}: {err}", dest.display());
        } else {
            let _ = writeln!(stdout, "emitted {} ({} bytes)", dest.display(), text.len());
        }
    } else {
        stdout.push_str(text);
    }
}

fn write_binary_output(
    source_path: &Path,
    out_path: Option<&Path>,
    default_ext: &str,
    bytes: &[u8],
    stdout: &mut String,
    stderr: &mut String,
) {
    let dest = out_path.map_or_else(
        || source_path.with_extension(default_ext),
        Path::to_path_buf,
    );
    if let Err(err) = fs::write(&dest, bytes) {
        let _ = writeln!(stderr, "failed writing {}: {err}", dest.display());
    } else {
        let _ = writeln!(stdout, "emitted {} ({} bytes)", dest.display(), bytes.len());
    }
}

/// JIT-compiles `file` and invokes `fn_name` (defaulting to `"main"`).
pub fn run_file(file: &Path, fn_name: Option<&str>) -> CliOutcome {
    let Ok(src) = fs::read_to_string(file) else {
        return CliOutcome {
            exit_code: 1,
            stderr: format!("cannot read {}\n", file.display()),
            ..CliOutcome::default()
        };
    };
    let mut sm = SourceMap::new();
    let fid = sm.add_file(file.display().to_string(), src.clone());
    let lowered = lower_source(fid, &src);
    let types = typecheck_hir(&lowered.module, &[]);
    let safety = check_module_safety(&lowered.module, &types);

    let mut all_diags = lowered.diagnostics;
    all_diags.extend(types.diagnostics.clone());
    all_diags.extend(safety.diagnostics.clone());
    if all_diags.iter().any(|d| d.severity == Severity::Error) {
        return CliOutcome {
            exit_code: 1,
            stdout: String::new(),
            stderr: render_diagnostics(&sm, &all_diags, false),
        };
    }

    let mir = lower_and_optimize_mir_with_summaries(&lowered.module, &[], &types, &safety, &[]);
    let entry = fn_name.unwrap_or("main");
    let jit = match JitEngine::compile(&mir) {
        Ok(engine) => engine,
        Err(err) => {
            return CliOutcome {
                exit_code: 1,
                stderr: format!("JIT compile failed: {err}\n"),
                ..CliOutcome::default()
            };
        }
    };
    match jit.call_main(entry) {
        Ok(JitResult::Unit) => CliOutcome::default(),
        Ok(val) => CliOutcome {
            exit_code: 0,
            stdout: format!("{val}\n"),
            stderr: String::new(),
        },
        Err(err) => CliOutcome {
            exit_code: 1,
            stderr: format!("execution failed: {err}\n"),
            ..CliOutcome::default()
        },
    }
}

pub fn run_clean(cache_dir: &Path) -> CliOutcome {
    let cache = CguCache::new(cache_dir, 0);
    match cache.clean() {
        Ok(n) => CliOutcome {
            exit_code: 0,
            stdout: format!("removed {n} cached `.ksum` artifacts\n"),
            stderr: String::new(),
        },
        Err(err) => CliOutcome {
            exit_code: 1,
            stdout: String::new(),
            stderr: format!("clean failed: {err}\n"),
        },
    }
}

fn is_prelude_name(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.contains("prelude"))
}

fn render_diagnostics(sm: &SourceMap, diags: &[Diagnostic], json_mode: bool) -> String {
    if diags.is_empty() {
        return String::new();
    }
    let renderer: &dyn DiagnosticRenderer = if json_mode {
        &JsonRenderer::new(true)
    } else {
        &TerminalRenderer::new(false)
    };
    let mut out = String::new();
    for diag in diags {
        out.push_str(&renderer.render(diag, sm));
    }
    out
}
