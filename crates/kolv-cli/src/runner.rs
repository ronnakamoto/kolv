//! Command execution logic backing `kolv build`, `check`, `fmt`, `explain`, `clean`, and `test`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use kolv_cap::check_module_safety;
use kolv_diag::{Diagnostic, DiagnosticRenderer, JsonRenderer, Severity, TerminalRenderer};
use kolv_explain::{explain_source, render_json as render_explain_json, render_text};
use kolv_fmt::format_source;
use kolv_hir::{HirModule, ModuleInterface, lower_source};
use kolv_ksum::{CguCache, KSUM_ABI_VERSION, build_ksum, stable_hash};
use kolv_mir::{ExplainStats, ExternalFnSummary, lower_and_optimize_mir_with_summaries};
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

pub fn run_build(
    target: &Path,
    emit: &str,
    cache_dir: Option<&Path>,
    explain_cache: bool,
) -> CliOutcome {
    let Ok(files) = collect_kolv_files(&[target.to_path_buf()]) else {
        return CliOutcome {
            exit_code: 1,
            stderr: format!("failed to inspect build target {}\n", target.display()),
            ..CliOutcome::default()
        };
    };
    let default_cache = if target.is_dir() {
        target.join(".kolv/cache/host/cranelift")
    } else {
        target
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(".kolv/cache/host/cranelift")
    };
    let cache = CguCache::new(cache_dir.unwrap_or(&default_cache), 128 * 1024 * 1024);

    let mut sm = SourceMap::new();
    let mut dep_ifaces: Vec<ModuleInterface> = Vec::new();
    let mut dep_summaries: Vec<ExternalFnSummary> = Vec::new();
    let mut dep_hashes: Vec<(String, u64)> = Vec::new();
    let mut all_diags: Vec<Diagnostic> = Vec::new();
    let mut stdout = String::new();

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
            CguCache::compute_cgu_fingerprint(KSUM_ABI_VERSION, "dev", own_mir_hash, &dep_hashes);
        let (cached, trace) = cache.lookup_ksum(&mod_name, fp);
        if explain_cache {
            let _ = writeln!(
                stdout,
                "[cache] {}: fp={:016x} hit={} ({})",
                trace.module, trace.fingerprint, trace.hit, trace.reason
            );
        }

        let (summary_hash, ext_added) = if let Some(ksum) = cached {
            let ext = ksum.to_external_summaries();
            let sh = ksum.header.summary_hash;
            (sh, ext)
        } else {
            compile_and_cache_module(
                &mod_name,
                &src,
                &lowered.module,
                &dep_ifaces,
                &dep_summaries,
                fp,
                &cache,
                emit,
                &mut stdout,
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

    let has_err = all_diags.iter().any(|d| d.severity == Severity::Error);
    let stderr = render_diagnostics(&sm, &all_diags, false);
    CliOutcome {
        exit_code: i32::from(has_err),
        stdout,
        stderr,
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_and_cache_module(
    mod_name: &str,
    src: &str,
    hir: &HirModule,
    dep_ifaces: &[ModuleInterface],
    dep_summaries: &[ExternalFnSummary],
    fp: u64,
    cache: &CguCache,
    emit: &str,
    stdout: &mut String,
    all_diags: &mut Vec<Diagnostic>,
) -> (u64, Vec<ExternalFnSummary>) {
    let iface_refs: Vec<&ModuleInterface> = dep_ifaces.iter().collect();
    let types = typecheck_hir(hir, &iface_refs);
    let safety = check_module_safety(hir, &types);
    let mir =
        lower_and_optimize_mir_with_summaries(hir, &iface_refs, &types, &safety, dep_summaries);
    let stats = ExplainStats::collect(&mir);

    if emit == "mir" {
        stdout.push_str(&mir.dump());
    }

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
