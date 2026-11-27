//! Command execution logic backing `kolv build`, `check`, `fmt`, `explain`, `clean`, and `test`.

use std::fmt::Write as _;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::{JitEngine, JitResult, emit_aot_object};
use kolv_codegen_llvm::{
    BackendMode, WasmOptions, WasmTarget, emit_release_artifact, emit_thinlto_bitcode_only,
    emit_wasm_artifact,
};
use kolv_diag::{Diagnostic, DiagnosticRenderer, JsonRenderer, Severity, TerminalRenderer};
use kolv_explain::{explain_source, render_json as render_explain_json, render_text};
use kolv_fmt::format_source;
use kolv_hir::{ModuleInterface, lower_source};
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

    let (preludes, leaves): (Vec<&PathBuf>, Vec<&PathBuf>) =
        files.iter().partition(|f| is_prelude_name(f));

    let mut dep_ifaces: Vec<ModuleInterface> = Vec::new();
    let mut dep_summaries: Vec<ExternalFnSummary> = Vec::new();
    let mut dep_hashes: Vec<(String, u64)> = Vec::new();
    let mut stdout = String::new();
    let mut stderr = String::new();
    let mut has_err = false;

    for file in preludes {
        let out = process_single_file_build(
            file,
            &dep_ifaces,
            &dep_summaries,
            &dep_hashes,
            &cache,
            opts,
            true,
            files.len() > 1,
        );
        stdout.push_str(&out.stdout);
        stderr.push_str(&out.stderr);
        has_err |= out.has_err;
        if let Some((iface, sh, ext)) = out.exported {
            dep_ifaces.push(iface);
            dep_hashes.push((out.mod_name, sh));
            dep_summaries.extend(ext);
        }
    }

    if !leaves.is_empty() {
        let multi_file = files.len() > 1;
        let workers = std::thread::available_parallelism()
            .map_or(4, NonZeroUsize::get)
            .min(leaves.len());
        let next_idx = AtomicUsize::new(0);
        let mut results: Vec<Option<SingleBuildOut>> = (0..leaves.len()).map(|_| None).collect();
        let result_slots = std::sync::Mutex::new(&mut results);

        std::thread::scope(|scope| {
            let (dep_if, dep_sum, dep_h, cache_ref) =
                (&dep_ifaces, &dep_summaries, &dep_hashes, &cache);
            let (next_ref, slots_ref, leaves_slice) = (&next_idx, &result_slots, leaves.as_slice());

            for _ in 0..workers {
                scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let i = next_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= leaves_slice.len() {
                            break;
                        }
                        let out = process_single_file_build(
                            leaves_slice[i],
                            dep_if,
                            dep_sum,
                            dep_h,
                            cache_ref,
                            opts,
                            false,
                            multi_file,
                        );
                        local.push((i, out));
                    }
                    if let Ok(mut guard) = slots_ref.lock() {
                        for (i, out) in local {
                            guard[i] = Some(out);
                        }
                    }
                });
            }
        });

        for out in results.into_iter().flatten() {
            stdout.push_str(&out.stdout);
            stderr.push_str(&out.stderr);
            has_err |= out.has_err;
        }
    }

    CliOutcome {
        exit_code: i32::from(has_err || !stderr.is_empty()),
        stdout,
        stderr,
    }
}

struct SingleBuildOut {
    mod_name: String,
    stdout: String,
    stderr: String,
    has_err: bool,
    exported: Option<(ModuleInterface, u64, Vec<ExternalFnSummary>)>,
}

#[allow(clippy::too_many_arguments)]
fn process_single_file_build(
    file: &Path,
    dep_ifaces: &[ModuleInterface],
    dep_summaries: &[ExternalFnSummary],
    dep_hashes: &[(String, u64)],
    cache: &CguCache,
    opts: &BuildOptions<'_>,
    want_export: bool,
    multi_file: bool,
) -> SingleBuildOut {
    let mod_name = file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("module")
        .to_owned();
    let Ok(src) = fs::read_to_string(file) else {
        return SingleBuildOut {
            mod_name,
            stdout: String::new(),
            stderr: format!("cannot read {}\n", file.display()),
            has_err: true,
            exported: None,
        };
    };

    let profile = if opts.release { "release" } else { "dev" };
    let cache_tag = format!("{profile}_{}_{}", opts.target, opts.backend);
    let src_hash = stable_hash(&src);
    let fp = CguCache::compute_cgu_fingerprint(KSUM_ABI_VERSION, &cache_tag, src_hash, dep_hashes);

    let mut stdout = String::new();
    let mut stderr = String::new();
    let (cached, trace) = cache.lookup_ksum(&mod_name, fp);
    if opts.explain_cache {
        let _ = writeln!(
            stdout,
            "[cache] {}: fp={:016x} hit={} ({})",
            trace.module, trace.fingerprint, trace.hit, trace.reason
        );
    }

    if let Some(out) = try_serve_cached_build(
        file,
        &mod_name,
        fp,
        cached.as_ref(),
        cache,
        opts,
        want_export,
        multi_file,
        &mut stdout,
        &mut stderr,
    ) {
        return out;
    }

    let mut sm = SourceMap::new();
    let fid = sm.add_file(file.display().to_string(), src.clone());
    let lowered = lower_source(fid, &src);
    let iface = lowered.module.interface();

    let iface_refs: Vec<&ModuleInterface> = dep_ifaces.iter().collect();
    let types = typecheck_hir(&lowered.module, &iface_refs);
    let safety = check_module_safety(&lowered.module, &types);
    let mir = lower_and_optimize_mir_with_summaries(
        &lowered.module,
        &iface_refs,
        &types,
        &safety,
        dep_summaries,
    );
    let stats = ExplainStats::collect(&mir);

    emit_and_cache_artifact(
        file,
        &mod_name,
        fp,
        cache,
        &mir,
        opts,
        &mut stdout,
        &mut stderr,
    );

    let ksum = build_ksum(
        &mod_name,
        &src,
        &lowered.module,
        &types,
        &safety,
        &mir,
        &stats,
    );
    let summary_hash = ksum.header.summary_hash;
    let ext = ksum.to_external_summaries();

    let mut all_diags = lowered.diagnostics;
    all_diags.extend(types.diagnostics);
    all_diags.extend(safety.diagnostics);
    if let Err(err_diag) = cache.store_ksum(&mod_name, fp, &ksum) {
        all_diags.push(*err_diag);
    }

    let has_err = all_diags.iter().any(|d| d.severity == Severity::Error);
    stderr.push_str(&render_diagnostics(&sm, &all_diags, false));

    SingleBuildOut {
        mod_name,
        stdout,
        stderr,
        has_err,
        exported: want_export.then_some((iface, summary_hash, ext)),
    }
}

#[allow(clippy::too_many_arguments)]
fn try_serve_cached_build(
    file: &Path,
    mod_name: &str,
    fp: u64,
    cached: Option<&kolv_ksum::KsumFile>,
    cache: &CguCache,
    opts: &BuildOptions<'_>,
    want_export: bool,
    multi_file: bool,
    stdout: &mut String,
    stderr: &mut String,
) -> Option<SingleBuildOut> {
    if want_export || opts.target != "host" || opts.backend == "tpde" {
        return None;
    }
    let ksum = cached?;
    match opts.emit {
        "ksum" => Some(SingleBuildOut {
            mod_name: mod_name.to_owned(),
            stdout: stdout.clone(),
            stderr: stderr.clone(),
            has_err: false,
            exported: None,
        }),
        "obj" | "bc" => {
            let ext = if opts.emit == "bc" { "bc" } else { "o" };
            let dest = opts
                .out_path
                .map_or_else(|| file.with_extension(ext), Path::to_path_buf);
            if multi_file && dest.exists() && opts.out_path.is_none() {
                let _ = writeln!(stdout, "cached {}", dest.display());
                return Some(SingleBuildOut {
                    mod_name: mod_name.to_owned(),
                    stdout: stdout.clone(),
                    stderr: stderr.clone(),
                    has_err: false,
                    exported: None,
                });
            }
            let bytes = cache.lookup_artifact(mod_name, fp, ext)?;
            write_binary_output(file, opts.out_path, ext, &bytes, stdout, stderr);
            let _ = ksum;
            Some(SingleBuildOut {
                mod_name: mod_name.to_owned(),
                stdout: stdout.clone(),
                stderr: stderr.clone(),
                has_err: !stderr.is_empty(),
                exported: None,
            })
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_and_cache_artifact(
    source_path: &Path,
    mod_name: &str,
    fp: u64,
    cache: &CguCache,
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
        emit_llvm_or_tpde_target(
            EmitUnit {
                source_path,
                mod_name,
                fp,
                cache,
            },
            mir,
            opts,
            stdout,
            stderr,
        );
    } else if opts.emit == "obj" {
        match emit_aot_object(mod_name, mir) {
            Ok(artifact) => {
                let _ = cache.store_artifact(mod_name, fp, "o", &artifact.object_bytes);
                write_binary_output(
                    source_path,
                    opts.out_path,
                    "o",
                    &artifact.object_bytes,
                    stdout,
                    stderr,
                );
            }
            Err(err) => {
                let _ = writeln!(stderr, "cranelift codegen error in {mod_name}: {err}");
            }
        }
    }
}

#[derive(Clone, Copy)]
struct EmitUnit<'a> {
    source_path: &'a Path,
    mod_name: &'a str,
    fp: u64,
    cache: &'a CguCache,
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
    unit: EmitUnit<'_>,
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
    if opts.emit == "bc" && mode == BackendMode::LlvmRelease {
        match emit_thinlto_bitcode_only(unit.mod_name, mir) {
            Ok(bc) => {
                let _ = unit.cache.store_artifact(unit.mod_name, unit.fp, "bc", &bc);
                write_binary_output(unit.source_path, opts.out_path, "bc", &bc, stdout, stderr);
            }
            Err(err) => {
                let _ = writeln!(
                    stderr,
                    "llvm/tpde codegen error in {}: {err}",
                    unit.mod_name
                );
            }
        }
        return;
    }

    let want_bc = opts.emit == "bc";
    let want_asm = opts.emit == "asm";
    match emit_release_artifact(unit.mod_name, mir, mode, want_bc, want_asm) {
        Ok(artifact) => match opts.emit {
            "llvm-ir" => emit_text_output(opts.out_path, &artifact.llvm_ir, stdout, stderr),
            "asm" => {
                if let Some(asm) = &artifact.asm_text {
                    emit_text_output(opts.out_path, asm, stdout, stderr);
                }
            }
            "bc" => {
                if let Some(bc) = &artifact.thinlto_bitcode {
                    let _ = unit.cache.store_artifact(unit.mod_name, unit.fp, "bc", bc);
                    write_binary_output(unit.source_path, opts.out_path, "bc", bc, stdout, stderr);
                }
            }
            "obj" => {
                let _ =
                    unit.cache
                        .store_artifact(unit.mod_name, unit.fp, "o", &artifact.object_bytes);
                write_binary_output(
                    unit.source_path,
                    opts.out_path,
                    "o",
                    &artifact.object_bytes,
                    stdout,
                    stderr,
                );
            }
            _ => {}
        },
        Err(err) => {
            let _ = writeln!(
                stderr,
                "llvm/tpde codegen error in {}: {err}",
                unit.mod_name
            );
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
