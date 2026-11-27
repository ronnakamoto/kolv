//! `.ksum` summary construction capturing exported interfaces and Perceus interprocedural summaries.

use std::hash::{Hash, Hasher};

use blake2::{Blake2s256, Digest};
use kolv_cap::CapCheckResult;
use kolv_hir::HirModule;
use kolv_mir::{ExplainStats, ExternalFnSummary, MirModule, ParamOwnership};
use kolv_types::TypecheckResult;
use rustc_hash::FxHasher;
use serde::{Deserialize, Serialize};

pub const KSUM_MAGIC: [u8; 4] = *b"KSUM";
pub const KSUM_FORMAT_VERSION: u16 = 1;
pub const KSUM_ABI_VERSION: u16 = 1;

const INLINE_MIR_INST_LIMIT: usize = 40;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KsumHeader {
    pub magic: [u8; 4],
    pub format_version: u16,
    pub abi_version: u16,
    pub source_digest: [u8; 32],
    pub interface_hash: u64,
    pub summary_hash: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportedTypeKind {
    Struct,
    Enum,
    Trait,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExportedType {
    pub name: String,
    pub kind: ExportedTypeKind,
    pub members: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExportedFnSig {
    pub name: String,
    pub params: Vec<(String, ParamOwnership, String)>,
    pub ret_ty: String,
    pub is_fip: bool,
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BorrowEscapeSummary {
    pub fn_name: String,
    pub param_ownerships: Vec<ParamOwnership>,
    pub reads_only: bool,
    pub drops_last_use: bool,
    pub returns_fresh_unique: bool,
    pub capsule_detach_required: bool,
    pub is_fip: bool,
    pub is_trmc: bool,
    pub uses_dps: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InlineMirBody {
    pub fn_name: String,
    pub inst_count: usize,
    pub dump: String,
}

/// Complete compact binary module summary ensuring O(module) typechecking + cross-module RC elision.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KsumFile {
    pub module_name: String,
    pub header: KsumHeader,
    pub exported_types: Vec<ExportedType>,
    pub exported_fns: Vec<ExportedFnSig>,
    pub summaries: Vec<BorrowEscapeSummary>,
    pub inline_mir: Vec<InlineMirBody>,
}

impl KsumFile {
    pub fn to_external_summaries(&self) -> Vec<ExternalFnSummary> {
        self.summaries
            .iter()
            .map(|s| ExternalFnSummary {
                fn_name: s.fn_name.clone(),
                param_ownerships: s.param_ownerships.clone(),
                reads_only: s.reads_only,
                returns_fresh_unique: s.returns_fresh_unique,
                capsule_detach_required: s.capsule_detach_required,
                is_fip: s.is_fip,
                uses_trmc: s.is_trmc,
                uses_dps: s.uses_dps,
            })
            .collect()
    }
}

/// Builds a deterministic `.ksum` summary from verified HIR, types, safety, and MIR outputs.
pub fn build_ksum(
    module_name: &str,
    source: &str,
    hir: &HirModule,
    types: &TypecheckResult,
    safety: &CapCheckResult,
    mir: &MirModule,
    stats: &ExplainStats,
) -> KsumFile {
    let iface = hir.interface();
    let interface_hash = stable_hash(&iface);

    let mut hasher = Blake2s256::new();
    hasher.update(source.as_bytes());
    let source_digest: [u8; 32] = hasher.finalize().into();

    let exported_types = collect_exported_types(hir);
    let exported_fns = collect_exported_fns(hir, types);
    let summaries = collect_summaries(safety, mir, stats);
    let inline_mir = collect_inline_mir(mir);
    let summary_hash = stable_hash(&summaries);

    KsumFile {
        module_name: module_name.to_owned(),
        header: KsumHeader {
            magic: KSUM_MAGIC,
            format_version: KSUM_FORMAT_VERSION,
            abi_version: KSUM_ABI_VERSION,
            source_digest,
            interface_hash,
            summary_hash,
        },
        exported_types,
        exported_fns,
        summaries,
        inline_mir,
    }
}

fn collect_exported_types(hir: &HirModule) -> Vec<ExportedType> {
    let mut out = Vec::new();
    for st in &hir.structs {
        out.push(ExportedType {
            name: st.name.clone(),
            kind: ExportedTypeKind::Struct,
            members: st.fields.iter().map(|f| f.name.clone()).collect(),
        });
    }
    for en in &hir.enums {
        out.push(ExportedType {
            name: en.name.clone(),
            kind: ExportedTypeKind::Enum,
            members: en.variants.iter().map(|v| v.name.clone()).collect(),
        });
    }
    for tr in &hir.traits {
        out.push(ExportedType {
            name: tr.name.clone(),
            kind: ExportedTypeKind::Trait,
            members: tr
                .methods
                .iter()
                .filter_map(|id| hir.functions.get(id.0 as usize).map(|f| f.name.clone()))
                .collect(),
        });
    }
    out
}

fn collect_exported_fns(hir: &HirModule, types: &TypecheckResult) -> Vec<ExportedFnSig> {
    hir.functions
        .iter()
        .map(|f| {
            let sig = types.fn_sigs.get(&f.name);
            let params = f
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let ty_s = sig
                        .and_then(|s| s.params.get(i))
                        .map_or_else(|| "_".to_owned(), |(_, _, t)| t.to_string());
                    (p.name.clone(), ParamOwnership::from(p.mode), ty_s)
                })
                .collect();
            let ret_ty = sig.map_or_else(|| "()".to_owned(), |s| s.ret.to_string());
            ExportedFnSig {
                name: f.name.clone(),
                params,
                ret_ty,
                is_fip: f.is_fip,
            }
        })
        .collect()
}

fn collect_summaries(
    safety: &CapCheckResult,
    mir: &MirModule,
    stats: &ExplainStats,
) -> Vec<BorrowEscapeSummary> {
    let mut out = Vec::new();
    for mf in &mir.functions {
        let cap_sum = safety.fn_summaries.get(&mf.name);
        let f_stats = stats.get_fn(&mf.name);
        let ownerships: Vec<ParamOwnership> = mf.params.iter().map(|p| p.ownership).collect();
        let reads_only = ownerships
            .iter()
            .all(|o| matches!(o, ParamOwnership::BorrowIn));
        let capsule_detach_required = f_stats.is_some_and(|s| s.detach_if_shared > 0);
        let drops_last_use = f_stats.is_some_and(|s| s.rc_dec_local > 0);
        let returns_fresh_unique = cap_sum.is_some_and(|c| c.fip_verified) || mf.uses_trmc;

        out.push(BorrowEscapeSummary {
            fn_name: mf.name.clone(),
            param_ownerships: ownerships,
            reads_only,
            drops_last_use,
            returns_fresh_unique,
            capsule_detach_required,
            is_fip: mf.is_fip,
            is_trmc: mf.uses_trmc,
            uses_dps: mf.uses_dps,
        });
    }
    out
}

fn collect_inline_mir(mir: &MirModule) -> Vec<InlineMirBody> {
    let mut out = Vec::new();
    for mf in &mir.functions {
        let inst_count: usize = mf.blocks.iter().map(|b| b.insts.len()).sum();
        if inst_count <= INLINE_MIR_INST_LIMIT || !mf.generic_params.is_empty() {
            out.push(InlineMirBody {
                fn_name: mf.name.clone(),
                inst_count,
                dump: mf.dump(),
            });
        }
    }
    out
}

pub fn stable_hash<T: Hash>(value: &T) -> u64 {
    let mut h = FxHasher::default();
    value.hash(&mut h);
    h.finish()
}
