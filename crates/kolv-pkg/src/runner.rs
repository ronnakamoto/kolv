//! Parallel DAG workspace builder and isolated `kolv test` runner.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use kolv_cap::{CapCheckResult, check_module_safety};
use kolv_codegen_cranelift::{JitEngine, JitResult, emit_aot_object, jit};
use kolv_codegen_llvm::emit_thinlto_bitcode_only;
use kolv_diag::Severity;
use kolv_hir::{HirModule, ModuleInterface, lower_source};
use kolv_ksum::{CguCache, KSUM_ABI_VERSION, build_ksum, stable_hash};
use kolv_mir::{ExplainStats, ExternalFnSummary, MirModule, lower_and_optimize_mir_with_summaries};
use kolv_span::{FileId, SourceMap};
use kolv_types::{TypecheckResult, typecheck_hir};
use rustc_hash::FxHashMap;
use serde::Serialize;

use crate::PkgError;
use crate::manifest::RuntimeLinkMode;
use crate::resolver::{PackageNode, resolve_workspace};

/// Build parameters controlling backend profile and `.ksum`/CGU cache location.
#[derive(Debug, Clone)]
pub struct PkgBuildOptions {
    pub release: bool,
    pub emit: String,
    pub cache_dir: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
}

impl Default for PkgBuildOptions {
    fn default() -> Self {
        Self {
            release: false,
            emit: "obj".to_owned(),
            cache_dir: None,
            out_dir: None,
        }
    }
}

/// Summary report returned after parallel workspace compilation.
#[derive(Debug, Clone, Default)]
pub struct PkgBuildReport {
    pub packages_built: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub emitted_paths: Vec<PathBuf>,
    pub link_modes: BTreeMap<String, RuntimeLinkMode>,
}

/// Exported compilation products passed from upstream to downstream workspace crates.
#[derive(Debug, Clone, Default)]
struct BuiltPkgExports {
    ifaces: Vec<ModuleInterface>,
    summaries: Vec<ExternalFnSummary>,
    hashes: Vec<(String, u64)>,
}

type PkgJobResult = Result<(String, BuiltPkgExports, PkgStats), PkgError>;

/// Compiles every workspace layer in topological order, parallelizing independent packages cleanly.
pub fn build_workspace(
    manifest_or_dir: &Path,
    opts: &PkgBuildOptions,
) -> Result<PkgBuildReport, PkgError> {
    let graph = resolve_workspace(manifest_or_dir)?;
    let default_cache = graph.root.join(if opts.release {
        ".kolv/cache/host/llvm"
    } else {
        ".kolv/cache/host/cranelift"
    });
    let cache_dir = opts.cache_dir.as_deref().unwrap_or(&default_cache);
    let cache = Arc::new(CguCache::new(cache_dir, 128 * 1024 * 1024));
    let out_dir = opts
        .out_dir
        .clone()
        .unwrap_or_else(|| graph.root.join("target/kolv"));
    fs::create_dir_all(&out_dir)?;

    let mut report = PkgBuildReport::default();
    let mut exports_by_pkg: BTreeMap<String, BuiltPkgExports> = BTreeMap::new();

    for layer in &graph.layers {
        let mut layer_jobs = Vec::with_capacity(layer.len());
        for pkg_name in layer {
            let node = graph
                .packages
                .get(pkg_name)
                .ok_or_else(|| PkgError::Build(format!("missing package `{pkg_name}`")))?;
            let upstream = collect_upstream_exports(&node.direct_deps, &exports_by_pkg);
            layer_jobs.push((node, upstream));
        }

        let results: Mutex<Vec<PkgJobResult>> = Mutex::new(Vec::with_capacity(layer_jobs.len()));
        std::thread::scope(|s| {
            let cache_ref = Arc::clone(&cache);
            for (node, upstream) in layer_jobs {
                let c = Arc::clone(&cache_ref);
                let out_ref = &out_dir;
                let res_ref = &results;
                s.spawn(move || {
                    let r = build_single_package(node, &upstream, &c, out_ref, opts);
                    if let Ok(mut guard) = res_ref.lock() {
                        guard.push(r);
                    }
                });
            }
        });

        let done = results
            .into_inner()
            .map_err(|_| PkgError::Build("worker mutex poisoned".to_owned()))?;
        for res in done {
            let (pkg_name, exp, stats) = res?;
            report.packages_built += 1;
            report.cache_hits += stats.hits;
            report.cache_misses += stats.misses;
            report.emitted_paths.extend(stats.emitted);
            if let Some(node) = graph.packages.get(&pkg_name) {
                report.link_modes.insert(pkg_name.clone(), node.link_mode);
            }
            exports_by_pkg.insert(pkg_name, exp);
        }
    }

    Ok(report)
}

#[derive(Default)]
struct PkgStats {
    hits: usize,
    misses: usize,
    emitted: Vec<PathBuf>,
}

fn collect_upstream_exports(
    deps: &[String],
    exports_by_pkg: &BTreeMap<String, BuiltPkgExports>,
) -> BuiltPkgExports {
    let mut combined = BuiltPkgExports::default();
    for dep in deps {
        if let Some(exp) = exports_by_pkg.get(dep) {
            combined.ifaces.extend(exp.ifaces.iter().cloned());
            combined.summaries.extend(exp.summaries.iter().cloned());
            combined.hashes.extend(exp.hashes.iter().cloned());
        }
    }
    combined
}

fn record_exported_unit(
    unit_name: String,
    iface: ModuleInterface,
    ext: &[ExternalFnSummary],
    summary_hash: u64,
    exports: &mut BuiltPkgExports,
    dep_ctx: &mut BuiltPkgExports,
) {
    exports.ifaces.push(iface.clone());
    exports.summaries.extend(ext.iter().cloned());
    exports.hashes.push((unit_name.clone(), summary_hash));
    dep_ctx.ifaces.push(iface);
    dep_ctx.summaries.extend(ext.iter().cloned());
    dep_ctx.hashes.push((unit_name, summary_hash));
}

fn build_single_package(
    node: &PackageNode,
    upstream: &BuiltPkgExports,
    cache: &CguCache,
    out_dir: &Path,
    opts: &PkgBuildOptions,
) -> Result<(String, BuiltPkgExports, PkgStats), PkgError> {
    let mut exports = BuiltPkgExports::default();
    let mut stats = PkgStats::default();
    let mut dep_ctx = upstream.clone();
    let profile = if opts.release { "release" } else { "dev" };
    let ext = if opts.release { "bc" } else { "o" };

    for (idx, file) in node.source_files.iter().enumerate() {
        let src = fs::read_to_string(file)?;
        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("module");
        let unit_name = format!("{}__{stem}", node.name.replace('-', "_"));
        let fp = CguCache::compute_cgu_fingerprint(
            KSUM_ABI_VERSION,
            profile,
            stable_hash(&src),
            &dep_ctx.hashes,
        );
        let (cached, _) = cache.lookup_ksum(&unit_name, fp);
        let out_file = out_dir.join(format!("{unit_name}.{ext}"));

        if let Some(ksum) = cached
            && let Some(bytes) = cache.lookup_artifact(&unit_name, fp, ext)
        {
            fs::write(&out_file, bytes)?;
            stats.hits += 1;
            stats.emitted.push(out_file);
            let iface = lower_source(FileId(100 + idx as u32), &src)
                .module
                .interface();
            let ext_summaries = ksum.to_external_summaries();
            record_exported_unit(
                unit_name,
                iface,
                &ext_summaries,
                ksum.header.summary_hash,
                &mut exports,
                &mut dep_ctx,
            );
            continue;
        }

        let dep_iface_refs: Vec<&ModuleInterface> = dep_ctx.ifaces.iter().collect();
        let unit = compile_checked_source(
            FileId(100 + idx as u32),
            &src,
            file,
            &dep_iface_refs,
            &dep_ctx.summaries,
        )?;
        let bytes = if opts.release || opts.emit == "bc" {
            emit_thinlto_bitcode_only(&unit_name, &unit.mir)
                .map_err(|e| PkgError::Build(format!("{}: {e}", file.display())))?
        } else {
            emit_aot_object(&unit_name, &unit.mir)
                .map_err(|e| PkgError::Build(format!("{}: {e}", file.display())))?
                .object_bytes
        };

        let explain = ExplainStats::collect(&unit.mir);
        let ksum = build_ksum(
            &unit_name,
            &src,
            &unit.hir,
            &unit.types,
            &unit.safety,
            &unit.mir,
            &explain,
        );
        let _ = cache.store_ksum(&unit_name, fp, &ksum);
        let _ = cache.store_artifact(&unit_name, fp, ext, &bytes);
        fs::write(&out_file, bytes)?;
        stats.misses += 1;
        stats.emitted.push(out_file);

        let iface = unit.hir.interface();
        let ext_summaries = ksum.to_external_summaries();
        record_exported_unit(
            unit_name,
            iface,
            &ext_summaries,
            ksum.header.summary_hash,
            &mut exports,
            &mut dep_ctx,
        );
    }

    Ok((node.name.clone(), exports, stats))
}

struct CompiledUnit {
    hir: HirModule,
    mir: MirModule,
    types: TypecheckResult,
    safety: CapCheckResult,
}

fn compile_checked_source(
    fid: FileId,
    src: &str,
    path: &Path,
    iface_refs: &[&ModuleInterface],
    dep_summaries: &[ExternalFnSummary],
) -> Result<CompiledUnit, PkgError> {
    let mut sm = SourceMap::new();
    let _ = sm.add_file(path.display().to_string(), src.to_owned());
    let lowered = lower_source(fid, src);
    let types = typecheck_hir(&lowered.module, iface_refs);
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
        return Err(PkgError::Build(format!(
            "{}:\n{}",
            path.display(),
            errs.join("\n")
        )));
    }
    let mir = lower_and_optimize_mir_with_summaries(
        &lowered.module,
        iface_refs,
        &types,
        &safety,
        dep_summaries,
    );
    Ok(CompiledUnit {
        hir: lowered.module,
        mir,
        types,
        safety,
    })
}

/// Outcome of a single discovered `@test` or `test_*` function execution.
#[derive(Debug, Clone, Serialize)]
pub struct TestCaseResult {
    pub file: String,
    pub fn_name: String,
    pub passed: bool,
    pub duration_ms: f64,
    pub stdout: String,
    pub error: Option<String>,
}

/// Aggregate result across all discovered Kolv unit tests.
#[derive(Debug, Clone, Serialize, Default)]
pub struct TestSuiteReport {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub results: Vec<TestCaseResult>,
}

impl TestSuiteReport {
    /// Renders concise, developer-friendly test results and failure diffs.
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        for r in &self.results {
            let status = if r.passed { "ok" } else { "FAILED" };
            let _ = writeln!(
                out,
                "test {}::{} ... {status} ({:.1}ms)",
                r.file, r.fn_name, r.duration_ms
            );
            if !r.passed {
                if let Some(err) = &r.error {
                    let _ = writeln!(out, "  error: {err}");
                }
                if !r.stdout.is_empty() {
                    let _ = writeln!(out, "  stdout: {}", r.stdout.trim_end());
                }
            }
        }
        let _ = writeln!(
            out,
            "\ntest result: {}. {} passed; {} failed; {} total",
            if self.failed == 0 { "ok" } else { "FAILED" },
            self.passed,
            self.failed,
            self.total
        );
        out
    }
}

#[derive(Debug, Clone)]
struct TestTask {
    file: PathBuf,
    fn_name: String,
    src: String,
    uses_global_alloc_counter: bool,
}

/// Discovers and executes all `@test` and `test_*` functions in parallel isolated JIT threads.
pub fn run_tests(paths: &[PathBuf], filter: Option<&str>) -> Result<TestSuiteReport, PkgError> {
    let files = collect_test_files(paths)?;
    let mut parallel_tasks = Vec::new();
    let mut serial_tasks = Vec::new();
    let mut compile_errors = Vec::new();

    for (idx, file) in files.iter().enumerate() {
        let src = fs::read_to_string(file)?;
        let lowered = lower_source(FileId(1000 + idx as u32), &src);
        let types = typecheck_hir(&lowered.module, &[]);
        let safety = check_module_safety(&lowered.module, &types);
        let has_err = lowered
            .diagnostics
            .iter()
            .chain(types.diagnostics.iter())
            .chain(safety.diagnostics.iter())
            .any(|d| d.severity == Severity::Error);

        let discovered: Vec<String> = lowered
            .module
            .functions
            .iter()
            .filter(|f| {
                f.body.is_some()
                    && f.params.is_empty()
                    && (f.is_test || f.name.starts_with("test_"))
            })
            .map(|f| f.name.clone())
            .collect();

        if has_err {
            compile_errors.push(TestCaseResult {
                file: file.display().to_string(),
                fn_name: "<compile>".to_owned(),
                passed: false,
                duration_ms: 0.0,
                stdout: String::new(),
                error: Some(format!("failed static checks in {}", file.display())),
            });
            continue;
        }

        let uses_alloc = src.contains("alloc_count(");
        for fn_name in discovered {
            let label = format!("{}::{fn_name}", file.display());
            if let Some(pat) = filter
                && !label.contains(pat)
            {
                continue;
            }
            let task = TestTask {
                file: file.clone(),
                fn_name,
                src: src.clone(),
                uses_global_alloc_counter: uses_alloc,
            };
            if uses_alloc {
                serial_tasks.push(task);
            } else {
                parallel_tasks.push(task);
            }
        }
    }

    let mut all_results = compile_errors;
    all_results.extend(execute_parallel_tasks(&parallel_tasks));
    for task in &serial_tasks {
        all_results.push(execute_single_task(task, None));
    }

    all_results.sort_by(|a, b| a.file.cmp(&b.file).then_with(|| a.fn_name.cmp(&b.fn_name)));
    let passed = all_results.iter().filter(|r| r.passed).count();
    let total = all_results.len();
    Ok(TestSuiteReport {
        total,
        passed,
        failed: total.saturating_sub(passed),
        results: all_results,
    })
}

fn execute_parallel_tasks(tasks: &[TestTask]) -> Vec<TestCaseResult> {
    if tasks.is_empty() {
        return Vec::new();
    }
    let workers = std::thread::available_parallelism()
        .map_or(4, NonZeroUsize::get)
        .min(tasks.len());
    let next = AtomicUsize::new(0);
    let slots: Mutex<Vec<(usize, TestCaseResult)>> = Mutex::new(Vec::with_capacity(tasks.len()));

    std::thread::scope(|s| {
        let (next_ref, slots_ref) = (&next, &slots);
        for _ in 0..workers {
            s.spawn(move || {
                let mut jit_cache: FxHashMap<PathBuf, JitEngine> = FxHashMap::default();
                let mut local = Vec::new();
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= tasks.len() {
                        break;
                    }
                    let t = &tasks[i];
                    let engine = if let Some(e) = jit_cache.get(&t.file) {
                        Some(e)
                    } else if let Ok(compiled) = compile_jit_for_file(&t.file, &t.src) {
                        jit_cache.insert(t.file.clone(), compiled);
                        jit_cache.get(&t.file)
                    } else {
                        None
                    };
                    local.push((i, execute_single_task(t, engine)));
                }
                if let Ok(mut guard) = slots_ref.lock() {
                    guard.extend(local);
                }
            });
        }
    });

    let mut indexed = slots.into_inner().unwrap_or_default();
    indexed.sort_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, res)| res).collect()
}

fn compile_jit_for_file(file: &Path, src: &str) -> Result<JitEngine, String> {
    let lowered = lower_source(FileId(2000), src);
    let types = typecheck_hir(&lowered.module, &[]);
    let safety = check_module_safety(&lowered.module, &types);
    let mir = lower_and_optimize_mir_with_summaries(&lowered.module, &[], &types, &safety, &[]);
    JitEngine::compile(&mir).map_err(|e| format!("{}: JIT compile failed: {e}", file.display()))
}

fn execute_single_task(task: &TestTask, cached_jit: Option<&JitEngine>) -> TestCaseResult {
    let start = Instant::now();
    let _ = task.uses_global_alloc_counter;
    let owned_jit;
    let jit_ref = if let Some(j) = cached_jit {
        j
    } else {
        match compile_jit_for_file(&task.file, &task.src) {
            Ok(j) => {
                owned_jit = j;
                &owned_jit
            }
            Err(err) => {
                return TestCaseResult {
                    file: task.file.display().to_string(),
                    fn_name: task.fn_name.clone(),
                    passed: false,
                    duration_ms: start.elapsed().as_secs_f64() * 1000.0,
                    stdout: String::new(),
                    error: Some(err),
                };
            }
        }
    };

    jit::begin_run_capture(true);
    let call_res = jit_ref.call_main(&task.fn_name);
    let stdout = jit::take_captured_stdout();
    let assertion_err = jit::take_test_failure();
    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    let (passed, error) = match (call_res, assertion_err) {
        (_, Some(msg)) => (false, Some(msg)),
        (Err(e), None) => (false, Some(e.to_string())),
        (Ok(JitResult::Bool(false)), None) => {
            (false, Some("test function returned `false`".to_owned()))
        }
        (Ok(_), None) => (true, None),
    };

    TestCaseResult {
        file: task.file.display().to_string(),
        fn_name: task.fn_name.clone(),
        passed,
        duration_ms,
        stdout,
        error,
    }
}

fn collect_test_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>, PkgError> {
    let mut files = Vec::new();
    for p in paths {
        if p.is_file() {
            files.push(p.clone());
        } else if p.is_dir() {
            collect_kolv_under_dir(p, &mut files)?;
        } else {
            return Err(PkgError::Test(format!(
                "test path `{}` does not exist",
                p.display()
            )));
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn collect_kolv_under_dir(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), PkgError> {
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if matches!(name, ".git" | ".kolv" | "target" | "vendor") {
            continue;
        }
        if p.is_dir() {
            collect_kolv_under_dir(&p, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some("kolv") {
            out.push(p);
        }
    }
    Ok(())
}
