//! Thread-safe incremental red-green query database with early-cutoff validation.

use std::any::Any;
use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use kolv_span::FileId;
use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHasher};
use thiserror::Error;

/// Monotonically increasing input revision counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Revision(pub u64);

/// Logical module handle within a workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModuleId(pub u32);

/// Key uniquely identifying a memoized query invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QueryKey {
    pub query: &'static str,
    pub arg_hash: u64,
}

/// Cooperative cancellation signal checked before/during incremental queries.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    flag: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    pub fn reset(&self) {
        self.flag.store(false, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }
}

/// Error returned when an active query observes cancellation.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
#[error("incremental query cancelled")]
pub struct Cancelled;

/// Observability events emitted by [`Database`] for incremental diagnostics and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryEvent {
    DidSetInput { file: FileId, revision: Revision },
    WillExecute { query: &'static str, arg_hash: u64 },
    ValidatedMemoized { query: &'static str, arg_hash: u64 },
}

/// Global compiler settings input.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompilerSettings {
    pub target_triple: String,
    pub release: bool,
}

impl Default for CompilerSettings {
    fn default() -> Self {
        Self {
            target_triple: "host".to_owned(),
            release: false,
        }
    }
}

/// Source file input tracked per revision.
#[derive(Debug, Clone)]
pub struct SourceInput {
    pub file_id: FileId,
    pub path: String,
    pub text: Arc<str>,
    pub module_id: ModuleId,
    pub revision: Revision,
}

#[derive(Debug, Clone)]
enum RecordedDep {
    Input(FileId, Revision),
    Settings(Revision),
    Query(QueryKey, Revision),
}

type RevalidateFn = Arc<dyn Fn(&Database) -> Revision + Send + Sync>;

#[derive(Clone)]
struct MemoEntry {
    value: Arc<dyn Any + Send + Sync>,
    fingerprint: u64,
    deps: Vec<RecordedDep>,
    verified_at: Revision,
    changed_at: Revision,
    revalidate: RevalidateFn,
}

thread_local! {
    static DEP_STACK: RefCell<Vec<Vec<RecordedDep>>> = const { RefCell::new(Vec::new()) };
}

fn push_dep_frame() {
    DEP_STACK.with(|stack| stack.borrow_mut().push(Vec::new()));
}

fn pop_dep_frame() -> Vec<RecordedDep> {
    DEP_STACK.with(|stack| stack.borrow_mut().pop().unwrap_or_default())
}

fn record_dep(dep: RecordedDep) {
    DEP_STACK.with(|stack| {
        if let Some(top) = stack.borrow_mut().last_mut() {
            top.push(dep);
        }
    });
}

fn hash_value<T: Hash>(val: &T) -> u64 {
    let mut h = FxHasher::default();
    val.hash(&mut h);
    h.finish()
}

/// Abstract query interface implemented by the Kolv compiler database.
pub trait SourceDatabase: Send + Sync {
    fn revision(&self) -> Revision;
    fn source_text(&self, file_id: FileId) -> Option<Arc<str>>;
    fn source_path(&self, file_id: FileId) -> Option<String>;
    fn module_of(&self, file_id: FileId) -> Option<ModuleId>;
    fn settings(&self) -> CompilerSettings;
    fn cancel_token(&self) -> &CancellationToken;
}

struct InnerState {
    revision: Revision,
    settings_revision: Revision,
    settings: CompilerSettings,
    inputs: FxHashMap<FileId, SourceInput>,
    ordered_files: Vec<FileId>,
    memos: FxHashMap<QueryKey, MemoEntry>,
    events: Vec<QueryEvent>,
    record_events: bool,
}

/// Thread-safe incremental query database implementing red-green memoization with early cutoff.
pub struct Database {
    state: RwLock<InnerState>,
    cancel_token: CancellationToken,
}

impl std::fmt::Debug for Database {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.state.read();
        f.debug_struct("Database")
            .field("revision", &guard.revision)
            .field("files", &guard.inputs.len())
            .field("memos", &guard.memos.len())
            .field("cancel_token", &self.cancel_token)
            .finish()
    }
}

impl Default for Database {
    fn default() -> Self {
        Self::new()
    }
}

impl Database {
    pub fn new() -> Self {
        Self {
            state: RwLock::new(InnerState {
                revision: Revision(1),
                settings_revision: Revision(1),
                settings: CompilerSettings::default(),
                inputs: FxHashMap::default(),
                ordered_files: Vec::new(),
                memos: FxHashMap::default(),
                events: Vec::new(),
                record_events: false,
            }),
            cancel_token: CancellationToken::new(),
        }
    }

    pub fn enable_event_log(&self, enabled: bool) {
        self.state.write().record_events = enabled;
    }

    pub fn take_events(&self) -> Vec<QueryEvent> {
        std::mem::take(&mut self.state.write().events)
    }

    /// Inserts or updates a source file input, bumping the database revision if text/path changed.
    pub fn set_source(
        &self,
        file_id: FileId,
        path: impl Into<String>,
        text: impl Into<Arc<str>>,
        module_id: ModuleId,
    ) {
        let path = path.into();
        let text: Arc<str> = text.into();
        let mut guard = self.state.write();

        if let Some(existing) = guard.inputs.get(&file_id)
            && existing.path == path
            && existing.text.as_ref() == text.as_ref()
            && existing.module_id == module_id
        {
            return;
        }

        let next_rev = Revision(guard.revision.0 + 1);
        guard.revision = next_rev;
        if !guard.inputs.contains_key(&file_id) {
            guard.ordered_files.push(file_id);
        }
        guard.inputs.insert(
            file_id,
            SourceInput {
                file_id,
                path,
                text,
                module_id,
                revision: next_rev,
            },
        );
        if guard.record_events {
            guard.events.push(QueryEvent::DidSetInput {
                file: file_id,
                revision: next_rev,
            });
        }
    }

    pub fn set_settings(&self, settings: CompilerSettings) {
        let mut guard = self.state.write();
        if guard.settings == settings {
            return;
        }
        let next_rev = Revision(guard.revision.0 + 1);
        guard.revision = next_rev;
        guard.settings_revision = next_rev;
        guard.settings = settings;
    }

    pub fn all_files(&self) -> Vec<FileId> {
        self.state.read().ordered_files.clone()
    }

    /// Executes or returns a cached result for `(query_name, arg)` using red-green validation.
    ///
    /// If dependencies changed, the query re-runs and computes its output fingerprint; if the
    /// fingerprint matches the previous result, `changed_at` stays unchanged (early cutoff),
    /// preventing downstream queries from re-executing.
    pub fn try_memoized<K, V, F>(
        &self,
        query_name: &'static str,
        arg: K,
        compute: F,
    ) -> Result<Arc<V>, Cancelled>
    where
        K: Hash + Clone + Send + Sync + 'static,
        V: Hash + Send + Sync + 'static,
        F: Fn(&Self, K) -> V + Send + Sync + 'static,
    {
        if self.cancel_token.is_cancelled() {
            return Err(Cancelled);
        }

        let arg_hash = hash_value(&arg);
        let key = QueryKey {
            query: query_name,
            arg_hash,
        };
        let compute = Arc::new(compute);
        let revalidate_compute = Arc::clone(&compute);
        let revalidate_arg = arg.clone();
        let revalidate: RevalidateFn = Arc::new(move |db| {
            let _ = db.memoized_internal(query_name, &revalidate_arg, &*revalidate_compute);
            db.state
                .read()
                .memos
                .get(&QueryKey {
                    query: query_name,
                    arg_hash,
                })
                .map_or(Revision(0), |entry| entry.changed_at)
        });

        let (value_any, changed_at) =
            self.memoized_internal_with_reval(key, &arg, &*compute, revalidate);
        record_dep(RecordedDep::Query(key, changed_at));

        let typed = value_any
            .downcast::<V>()
            .unwrap_or_else(|_| unreachable!("query `{query_name}` type mismatch"));
        Ok(typed)
    }

    fn memoized_internal<K, V, F>(&self, query_name: &'static str, arg: &K, compute: &F) -> Revision
    where
        K: Hash + Clone + Send + Sync + 'static,
        V: Hash + Send + Sync + 'static,
        F: Fn(&Self, K) -> V + Send + Sync + 'static,
    {
        let key = QueryKey {
            query: query_name,
            arg_hash: hash_value(arg),
        };
        let entry = self.state.read().memos.get(&key).cloned();
        let Some(existing) = entry else {
            return Revision(0);
        };
        let revalidate = existing.revalidate;
        let (_, changed_at) = self.memoized_internal_with_reval(key, arg, compute, revalidate);
        changed_at
    }

    fn memoized_internal_with_reval<K, V, F>(
        &self,
        key: QueryKey,
        arg: &K,
        compute: &F,
        revalidate: RevalidateFn,
    ) -> (Arc<dyn Any + Send + Sync>, Revision)
    where
        K: Hash + Clone,
        V: Hash + Send + Sync + 'static,
        F: Fn(&Self, K) -> V,
    {
        let (current_rev, existing_opt) = {
            let guard = self.state.read();
            (guard.revision, guard.memos.get(&key).cloned())
        };

        if let Some(existing) = existing_opt {
            if existing.verified_at == current_rev {
                return (existing.value, existing.changed_at);
            }

            if self.deps_still_valid(&existing.deps) {
                let mut guard = self.state.write();
                if let Some(entry) = guard.memos.get_mut(&key) {
                    entry.verified_at = current_rev;
                }
                if guard.record_events {
                    guard.events.push(QueryEvent::ValidatedMemoized {
                        query: key.query,
                        arg_hash: key.arg_hash,
                    });
                }
                return (existing.value, existing.changed_at);
            }

            return self.execute_and_store(
                key,
                arg,
                compute,
                revalidate,
                current_rev,
                Some((existing.fingerprint, existing.changed_at)),
            );
        }

        self.execute_and_store(key, arg, compute, revalidate, current_rev, None)
    }

    fn deps_still_valid(&self, deps: &[RecordedDep]) -> bool {
        for dep in deps {
            match dep {
                RecordedDep::Input(fid, old_rev) => {
                    let current = self
                        .state
                        .read()
                        .inputs
                        .get(fid)
                        .map_or(Revision(0), |i| i.revision);
                    if current != *old_rev {
                        return false;
                    }
                }
                RecordedDep::Settings(old_rev) => {
                    let current = self.state.read().settings_revision;
                    if current != *old_rev {
                        return false;
                    }
                }
                RecordedDep::Query(dep_key, old_changed_at) => {
                    let reval = {
                        let guard = self.state.read();
                        guard
                            .memos
                            .get(dep_key)
                            .map(|m| (m.verified_at, m.changed_at, m.revalidate.clone()))
                    };
                    let Some((verified_at, changed_at, reval_fn)) = reval else {
                        return false;
                    };
                    let current_rev = self.state.read().revision;
                    let observed_changed = if verified_at == current_rev {
                        changed_at
                    } else {
                        reval_fn(self)
                    };
                    if observed_changed != *old_changed_at {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn execute_and_store<K, V, F>(
        &self,
        key: QueryKey,
        arg: &K,
        compute: &F,
        revalidate: RevalidateFn,
        current_rev: Revision,
        previous: Option<(u64, Revision)>,
    ) -> (Arc<dyn Any + Send + Sync>, Revision)
    where
        K: Hash + Clone,
        V: Hash + Send + Sync + 'static,
        F: Fn(&Self, K) -> V,
    {
        {
            let mut guard = self.state.write();
            if guard.record_events {
                guard.events.push(QueryEvent::WillExecute {
                    query: key.query,
                    arg_hash: key.arg_hash,
                });
            }
        }

        push_dep_frame();
        let val = compute(self, arg.clone());
        let deps = pop_dep_frame();
        let fingerprint = hash_value(&val);

        let changed_at = match previous {
            Some((old_fp, old_changed)) if old_fp == fingerprint => old_changed,
            _ => current_rev,
        };

        let boxed: Arc<dyn Any + Send + Sync> = Arc::new(val);
        let entry = MemoEntry {
            value: Arc::clone(&boxed),
            fingerprint,
            deps,
            verified_at: current_rev,
            changed_at,
            revalidate,
        };
        self.state.write().memos.insert(key, entry);
        (boxed, changed_at)
    }
}

impl SourceDatabase for Database {
    fn revision(&self) -> Revision {
        self.state.read().revision
    }

    fn source_text(&self, file_id: FileId) -> Option<Arc<str>> {
        let guard = self.state.read();
        let input = guard.inputs.get(&file_id)?;
        record_dep(RecordedDep::Input(file_id, input.revision));
        Some(Arc::clone(&input.text))
    }

    fn source_path(&self, file_id: FileId) -> Option<String> {
        let guard = self.state.read();
        let input = guard.inputs.get(&file_id)?;
        record_dep(RecordedDep::Input(file_id, input.revision));
        Some(input.path.clone())
    }

    fn module_of(&self, file_id: FileId) -> Option<ModuleId> {
        let guard = self.state.read();
        let input = guard.inputs.get(&file_id)?;
        record_dep(RecordedDep::Input(file_id, input.revision));
        Some(input.module_id)
    }

    fn settings(&self) -> CompilerSettings {
        let guard = self.state.read();
        record_dep(RecordedDep::Settings(guard.settings_revision));
        guard.settings.clone()
    }

    fn cancel_token(&self) -> &CancellationToken {
        &self.cancel_token
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extract_sig(db: &Database, fid: FileId) -> String {
        let text = db.source_text(fid).expect("file exists");
        text.lines().next().unwrap_or("").to_owned()
    }

    fn typecheck_downstream(db: &Database, (target, dep): (FileId, FileId)) -> String {
        let dep_sig = db
            .try_memoized("extract_sig", dep, extract_sig)
            .expect("not cancelled");
        let own = db.source_text(target).expect("file exists");
        format!("{dep_sig} :: {}", own.len())
    }

    #[test]
    fn unrelated_file_edit_reuses_memo() {
        let db = Database::new();
        db.enable_event_log(true);
        let f1 = FileId(0);
        let f2 = FileId(1);
        db.set_source(f1, "a.kolv", "fn a() -> Int:\n    return 1\n", ModuleId(0));
        db.set_source(f2, "b.kolv", "fn b() -> Int:\n    return 2\n", ModuleId(1));

        let r1 = db.try_memoized("extract_sig", f1, extract_sig).expect("ok");
        assert_eq!(&*r1, "fn a() -> Int:");
        let _ = db.take_events();

        // Modify unrelated f2.
        db.set_source(f2, "b.kolv", "fn b() -> Int:\n    return 99\n", ModuleId(1));
        let r2 = db.try_memoized("extract_sig", f1, extract_sig).expect("ok");
        assert_eq!(&*r2, "fn a() -> Int:");

        let events = db.take_events();
        assert!(
            !events.iter().any(|e| matches!(
                e,
                QueryEvent::WillExecute {
                    query: "extract_sig",
                    ..
                }
            )),
            "unrelated file change must not re-execute query: {events:?}"
        );
    }

    #[test]
    fn early_cutoff_skips_downstream_reexecution() {
        let db = Database::new();
        db.enable_event_log(true);
        let dep = FileId(0);
        let target = FileId(1);

        db.set_source(
            dep,
            "dep.kolv",
            "fn helper() -> Int:\n    return 1\n",
            ModuleId(0),
        );
        db.set_source(
            target,
            "app.kolv",
            "fn main() -> Int:\n    return helper()\n",
            ModuleId(1),
        );

        let out1 = db
            .try_memoized("typecheck_downstream", (target, dep), typecheck_downstream)
            .expect("ok");
        assert_eq!(&*out1, "fn helper() -> Int: :: 38");
        let _ = db.take_events();

        // Change dep's body WITHOUT changing its signature line.
        db.set_source(
            dep,
            "dep.kolv",
            "fn helper() -> Int:\n    return 1 + 41\n",
            ModuleId(0),
        );

        let out2 = db
            .try_memoized("typecheck_downstream", (target, dep), typecheck_downstream)
            .expect("ok");
        assert_eq!(&*out2, "fn helper() -> Int: :: 38");

        let events = db.take_events();
        assert!(
            events.iter().any(|e| matches!(
                e,
                QueryEvent::WillExecute {
                    query: "extract_sig",
                    ..
                }
            )),
            "upstream signature extractor must re-run"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                QueryEvent::ValidatedMemoized {
                    query: "typecheck_downstream",
                    ..
                }
            )),
            "downstream query must validate via early cutoff without re-running: {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(
                e,
                QueryEvent::WillExecute {
                    query: "typecheck_downstream",
                    ..
                }
            )),
            "downstream query must NOT execute after early cutoff: {events:?}"
        );
    }

    #[test]
    fn cancellation_aborts_cleanly() {
        let db = Database::new();
        let fid = FileId(0);
        db.set_source(fid, "a.kolv", "fn a():\n    return 1\n", ModuleId(0));
        db.cancel_token().cancel();

        let err = db
            .try_memoized("extract_sig", fid, extract_sig)
            .expect_err("must cancel");
        assert_eq!(err, Cancelled);

        db.cancel_token().reset();
        assert!(db.try_memoized("extract_sig", fid, extract_sig).is_ok());
    }
}
