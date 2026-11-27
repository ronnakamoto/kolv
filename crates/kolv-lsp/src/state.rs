//! Thread-safe workspace state backed strictly by `kolv-db` incremental queries.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kolv_cap::{CapCheckResult, CapsuleReturnKind, verify_module};
use kolv_db::{Cancelled, Database, ModuleId, SourceDatabase};
use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_explain::{ExplainReport, build_explain_report};
use kolv_hir::{ExprKind, LowerResult, lower_file};
use kolv_mir::{ExplainStats, lower_and_optimize_mir};
use kolv_span::{FileId, SourceMap};
use kolv_syntax::{ParseResult, parse_file};
use kolv_types::{TypecheckResult, typecheck_module};
use rustc_hash::{FxHashMap, FxHashSet};
use tower_lsp::lsp_types::{TextDocumentContentChangeEvent, Url};

use crate::convert::apply_content_changes;

/// Workspace file registry and `kolv-db` host shared across LSP requests.
pub struct WorkspaceState {
    db: Database,
    next_file_id: u32,
    uri_to_id: FxHashMap<Url, FileId>,
    id_to_uri: FxHashMap<FileId, Url>,
    open_docs: FxHashSet<FileId>,
    pub explain_overlay: bool,
}

impl fmt::Debug for WorkspaceState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkspaceState")
            .field("db", &self.db)
            .field("files", &self.uri_to_id.len())
            .field("open_docs", &self.open_docs.len())
            .field("explain_overlay", &self.explain_overlay)
            .finish_non_exhaustive()
    }
}

impl Default for WorkspaceState {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkspaceState {
    pub fn new() -> Self {
        Self {
            db: Database::new(),
            next_file_id: 0,
            uri_to_id: FxHashMap::default(),
            id_to_uri: FxHashMap::default(),
            open_docs: FxHashSet::default(),
            explain_overlay: true,
        }
    }

    pub fn db(&self) -> &Database {
        &self.db
    }

    pub fn set_explain_overlay(&mut self, enabled: bool) {
        self.explain_overlay = enabled;
    }

    pub fn cancel_inflight(&self) {
        self.db.cancel_token().cancel();
    }

    pub fn file_id(&self, uri: &Url) -> Option<FileId> {
        self.uri_to_id.get(uri).copied()
    }

    pub fn lookup_file(&self, fid: FileId) -> Option<(Url, Arc<str>)> {
        let uri = self.id_to_uri.get(&fid)?.clone();
        let text = self.db.source_text(fid)?;
        Some((uri, text))
    }

    pub fn all_file_ids(&self) -> Vec<FileId> {
        let mut ids: Vec<FileId> = self.id_to_uri.keys().copied().collect();
        ids.sort();
        ids
    }

    /// Recursively indexes `.kolv` files under `dir` into the incremental query database.
    pub fn load_workspace_dir(&mut self, dir: &Path) {
        let mut paths = Vec::new();
        collect_kolv_paths(dir, &mut paths);
        paths.sort();
        for path in paths {
            let Ok(abs) =
                fs::canonicalize(&path).or_else(|_| Ok::<_, std::io::Error>(path.clone()))
            else {
                continue;
            };
            if let Ok(uri) = Url::from_file_path(&abs)
                && self.file_id(&uri).is_none()
                && let Ok(text) = fs::read_to_string(&abs)
            {
                let path_str = uri.to_string();
                let fid = self.register_uri(uri);
                self.db.set_source(fid, path_str, text, ModuleId(fid.0));
            }
        }
    }

    /// Opens or updates an editor buffer inside `kolv-db`.
    pub fn open_doc(&mut self, uri: &Url, text: String) -> FileId {
        self.db.cancel_token().cancel();
        let fid = self.register_uri(uri.clone());
        self.open_docs.insert(fid);
        self.db
            .set_source(fid, uri.to_string(), text, ModuleId(fid.0));
        self.db.cancel_token().reset();
        fid
    }

    /// Applies incremental edits to `uri` in `kolv-db`, cancelling stale queries cleanly.
    pub fn change_doc(
        &mut self,
        uri: &Url,
        changes: &[TextDocumentContentChangeEvent],
    ) -> Option<FileId> {
        self.db.cancel_token().cancel();
        let fid = self.file_id(uri)?;
        let prev = self.db.source_text(fid).unwrap_or_else(|| Arc::from(""));
        let next = apply_content_changes(&prev, changes);
        self.db
            .set_source(fid, uri.to_string(), next, ModuleId(fid.0));
        self.db.cancel_token().reset();
        Some(fid)
    }

    /// Reloads disk contents when closing an overlay buffer, if present on disk.
    pub fn close_doc(&mut self, uri: &Url) {
        if let Some(fid) = self.file_id(uri) {
            self.open_docs.remove(&fid);
            if let Ok(path) = uri.to_file_path()
                && let Ok(disk_text) = fs::read_to_string(&path)
            {
                self.db
                    .set_source(fid, uri.to_string(), disk_text, ModuleId(fid.0));
            }
        }
    }

    /// Returns sibling file IDs treated as workspace imports for incremental queries.
    pub fn imports_for(&self, target: FileId) -> Vec<FileId> {
        let mut imps: Vec<FileId> = self
            .id_to_uri
            .keys()
            .copied()
            .filter(|&id| id != target)
            .collect();
        imps.sort();
        imps
    }

    pub fn parse_cached(&self, fid: FileId) -> Result<Arc<ParseResult>, Cancelled> {
        parse_file(&self.db, fid)
    }

    pub fn lower_cached(&self, fid: FileId) -> Result<Arc<LowerResult>, Cancelled> {
        lower_file(&self.db, fid)
    }

    pub fn typecheck_cached(&self, fid: FileId) -> Result<Arc<TypecheckResult>, Cancelled> {
        typecheck_module(&self.db, fid, self.imports_for(fid))
    }

    pub fn safety_cached(&self, fid: FileId) -> Result<Arc<CapCheckResult>, Cancelled> {
        verify_module(&self.db, fid, self.imports_for(fid))
    }

    /// Computes live diagnostics + `Capsule` detach teaching hints from `kolv-db`.
    pub fn analyze_diagnostics(&self, fid: FileId) -> Result<Vec<Diagnostic>, Cancelled> {
        let lowered = self.lower_cached(fid)?;
        let safety = self.safety_cached(fid)?;
        let mut out = safety.diagnostics.clone();
        append_capsule_detach_hints(&lowered, &safety, &mut out);
        Ok(out)
    }

    /// Memoizes MIR + `kolv explain` ownership/FIP summary on demand for hover/inlay overlays.
    pub fn explain_cached(&self, fid: FileId) -> Result<Arc<ExplainReport>, Cancelled> {
        let imports = self.imports_for(fid);
        let uri_str = self
            .id_to_uri
            .get(&fid)
            .map_or_else(|| "module.kolv".to_owned(), Url::to_string);
        self.db.try_memoized(
            "lsp_explain_report",
            (fid, imports),
            move |db, (id, imps)| {
                let text = db.source_text(id).unwrap_or_else(|| Arc::from(""));
                let mut sm = SourceMap::new();
                for pad in 0..id.0 {
                    let _ = sm.add_file(format!("_pad_{pad}.kolv"), "");
                }
                let _ = sm.add_file(uri_str.clone(), Arc::clone(&text));
                let Ok(lowered) = lower_file(db, id) else {
                    return ExplainReport {
                        file_path: uri_str.clone(),
                        functions: Vec::new(),
                    };
                };
                let Ok(types) = typecheck_module(db, id, imps.clone()) else {
                    return ExplainReport {
                        file_path: uri_str.clone(),
                        functions: Vec::new(),
                    };
                };
                let Ok(safety) = verify_module(db, id, imps) else {
                    return ExplainReport {
                        file_path: uri_str.clone(),
                        functions: Vec::new(),
                    };
                };
                let mir = lower_and_optimize_mir(&lowered.module, &[], &types, &safety);
                let stats = ExplainStats::collect(&mir);
                build_explain_report(&uri_str, &sm, &mir, &stats, &safety, None)
            },
        )
    }

    fn register_uri(&mut self, uri: Url) -> FileId {
        if let Some(&fid) = self.uri_to_id.get(&uri) {
            return fid;
        }
        let fid = FileId(self.next_file_id);
        self.next_file_id += 1;
        self.uri_to_id.insert(uri.clone(), fid);
        self.id_to_uri.insert(fid, uri);
        fid
    }
}

pub fn append_capsule_detach_hints(
    lowered: &LowerResult,
    safety: &CapCheckResult,
    out: &mut Vec<Diagnostic>,
) {
    for summary in safety.fn_summaries.values() {
        for &(expr_id, kind) in &summary.capsule_returns {
            if kind != CapsuleReturnKind::CowDetachRequired {
                continue;
            }
            let expr = lowered.module.expr(expr_id);
            let mut diag = Diagnostic::note(
                codes::N0601_CAPSULE_DETACH_HINT,
                "returning heap/COW value from `Capsule.lock` triggers `DetachOnReturn` shallow copy"
                    .to_owned(),
            )
            .with_primary_label(
                expr.span,
                "COW buffer may detach when escaping capsule lock",
            )
            .with_help(
                "return an unboxed scalar/copy or extract uniquely with `take`/`.remove()` to avoid COW detach",
            )
            .with_concept(ConceptTag::CapsuleDetach);

            if matches!(expr.kind, ExprKind::Path { .. }) {
                diag = diag.with_fixit(FixIt {
                    title: "extract uniquely with `take` to avoid COW detach".to_owned(),
                    edits: vec![TextEdit {
                        span: kolv_span::Span::empty(expr.span.file, expr.span.start.0),
                        replacement: "take ".to_owned(),
                    }],
                    applicability: Applicability::MaybeIncorrect,
                });
            } else {
                diag = diag.with_fixit(FixIt {
                    title: "extract uniquely with `.remove(...)` or return an unboxed scalar to avoid COW detach".to_owned(),
                    edits: vec![TextEdit {
                        span: kolv_span::Span::empty(expr.span.file, expr.span.start.0),
                        replacement: "take ".to_owned(),
                    }],
                    applicability: Applicability::HasPlaceholders,
                });
            }
            out.push(diag);
        }
    }
}

fn collect_kolv_paths(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if path.is_dir() {
            if !matches!(name, ".git" | "target" | ".kolv" | "node_modules") {
                collect_kolv_paths(&path, out);
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("kolv") {
            out.push(path);
        }
    }
}
