//! Provenance statistics powering `kolv explain` (WO-07) and `.ksum` incremental summaries (WO-08).

use kolv_span::Span;
use serde::{Deserialize, Serialize};

use crate::ir::{InstKind, MirFn, MirModule, PassTag, Terminator};

/// Single notable lowering or optimization decision recorded with source provenance.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExplainSite {
    pub fn_name: String,
    pub pass: String,
    pub note: String,
    pub span: Span,
}

/// Per-function MIR optimization and memory-management counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FnExplainStats {
    pub fn_name: String,
    pub is_fip: bool,
    pub uses_dps: bool,
    pub uses_trmc: bool,
    pub rc_inc_local: usize,
    pub rc_dec_local: usize,
    pub rc_inc_atomic: usize,
    pub rc_dec_atomic: usize,
    pub reuse_sites: usize,
    pub fresh_allocs: usize,
    pub cow_checks: usize,
    pub detach_if_shared: usize,
    pub dps_writes: usize,
    pub arena_views: usize,
    pub disjoint_checks: usize,
    pub defer_edges: usize,
    pub dyn_calls: usize,
}

impl FnExplainStats {
    pub const fn total_rc_ops(&self) -> usize {
        self.rc_inc_local + self.rc_dec_local + self.rc_inc_atomic + self.rc_dec_atomic
    }
}

/// Module-wide provenance & RC/allocation telemetry collected after Perceus & DPS/TRMC lowering.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExplainStats {
    pub functions: Vec<FnExplainStats>,
    pub sites: Vec<ExplainSite>,
}

impl ExplainStats {
    /// Collects deterministic optimization & provenance statistics across all functions in `module`.
    pub fn collect(module: &MirModule) -> Self {
        let mut functions = Vec::with_capacity(module.functions.len());
        let mut sites = Vec::new();
        for f in &module.functions {
            functions.push(collect_fn_stats(f, &module.repr_c_structs, &mut sites));
        }
        Self { functions, sites }
    }

    pub fn get_fn(&self, name: &str) -> Option<&FnExplainStats> {
        self.functions.iter().find(|f| f.fn_name == name)
    }

    pub fn total_rc_ops(&self) -> usize {
        self.functions
            .iter()
            .map(FnExplainStats::total_rc_ops)
            .sum()
    }
}

fn collect_fn_stats(
    f: &MirFn,
    repr_c_structs: &rustc_hash::FxHashSet<String>,
    sites: &mut Vec<ExplainSite>,
) -> FnExplainStats {
    let mut s = FnExplainStats {
        fn_name: f.name.clone(),
        is_fip: f.is_fip,
        uses_dps: f.uses_dps,
        uses_trmc: f.uses_trmc,
        ..FnExplainStats::default()
    };

    for bb in &f.blocks {
        if matches!(bb.term, Terminator::DeferEdge { .. }) {
            s.defer_edges += 1;
        }
        for inst in &bb.insts {
            match &inst.kind {
                InstKind::RcIncLocal(_) => s.rc_inc_local += 1,
                InstKind::RcDecLocal(_) => s.rc_dec_local += 1,
                InstKind::RcIncAtomic(_) => s.rc_inc_atomic += 1,
                InstKind::RcDecAtomic(_) => s.rc_dec_atomic += 1,
                InstKind::Reuse { .. } => s.reuse_sites += 1,
                InstKind::AllocStruct { name, .. } if !repr_c_structs.contains(name) => {
                    s.fresh_allocs += 1;
                }
                InstKind::AllocEnum { .. } => s.fresh_allocs += 1,
                InstKind::CowEnsureUnique { .. } => s.cow_checks += 1,
                InstKind::DetachIfShared { .. } => s.detach_if_shared += 1,
                InstKind::DestWrite { .. } => s.dps_writes += 1,
                InstKind::ArenaViewEnter { .. } => s.arena_views += 1,
                InstKind::DisjointIndexCheck { .. } => s.disjoint_checks += 1,
                InstKind::CallDynTrait { .. } => s.dyn_calls += 1,
                _ => {}
            }
            if matches!(
                inst.origin.pass,
                PassTag::Mono
                    | PassTag::Dps
                    | PassTag::Trmc
                    | PassTag::Lobster
                    | PassTag::Perceus
                    | PassTag::Capsule
                    | PassTag::Arena
                    | PassTag::Defer
            ) {
                sites.push(ExplainSite {
                    fn_name: f.name.clone(),
                    pass: inst.origin.pass.to_string(),
                    note: inst.origin.note.clone(),
                    span: inst.span,
                });
            }
        }
    }
    s
}
