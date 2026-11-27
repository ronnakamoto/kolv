//! Per-function static safety, capture, `@fip`, and `Capsule` return summaries.

use kolv_hir::ExprId;
use kolv_span::Span;
use kolv_syntax::PassMode;
use rustc_hash::FxHashMap;

use crate::place::DisjointIndexCheck;

/// Classification of values crossing out of `Capsule[T].lock(|m: inout T| ...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CapsuleReturnKind {
    /// Unboxed primitive/struct or `Shared[V]` — crosses thread boundary with zero copy.
    ZeroCopy,
    /// Removed/moved out uniquely via `take` / `m.remove(k)` — crosses zero copy.
    TakeExtract,
    /// Copied COW container/struct potentially retained inside capsule — requires `detach_if_shared`.
    CowDetachRequired,
}

/// Verified constructor reuse site inside a `@fip` or Perceus-eligible function.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FipReuseSite {
    pub ctor_name: String,
    pub expr: ExprId,
    pub span: Span,
}

/// Complete static safety & summary metadata emitted by `kolv-cap` per function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnSafetySummary {
    pub fn_name: String,
    pub param_modes: Vec<PassMode>,
    pub reads_only: bool,
    pub fip_verified: bool,
    pub reuse_sites: Vec<FipReuseSite>,
    pub capsule_returns: Vec<(ExprId, CapsuleReturnKind)>,
    pub disjoint_index_checks: Vec<DisjointIndexCheck>,
    pub verified_arena_views: Vec<ExprId>,
    pub bundle_call_modes: FxHashMap<ExprId, PassMode>,
}

impl std::hash::Hash for FnSafetySummary {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.fn_name.hash(state);
        self.param_modes.hash(state);
        self.reads_only.hash(state);
        self.fip_verified.hash(state);
        self.reuse_sites.hash(state);
        self.capsule_returns.hash(state);
        self.disjoint_index_checks.hash(state);
        self.verified_arena_views.hash(state);
        self.bundle_call_modes.len().hash(state);
    }
}
