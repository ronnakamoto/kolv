//! Human-readable `kolv explain` report data model and formatter.

use std::fmt::Write as _;

use kolv_cap::CapCheckResult;
use kolv_mir::{ExplainStats, MirFn, MirModule, ParamOwnership, c_struct_layout, layout_of};
use kolv_span::{LineCol, SourceMap};
use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

/// Representation classification for one function parameter.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ParamRepr {
    pub name: String,
    pub repr: String,
}

/// Source-mapped optimization / RC / safety event site.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExplainLineSite {
    pub line: u32,
    pub col: u32,
    pub pass: String,
    pub note: String,
}

/// Complete explanation summary for one compiled Kolv function.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FnExplainReport {
    pub fn_name: String,
    pub params: Vec<ParamRepr>,
    pub return_repr: String,
    pub is_fip: bool,
    pub fip_status: String,
    pub uses_dps: bool,
    pub uses_trmc: bool,
    pub rc_ops: usize,
    pub reuse_sites: usize,
    pub fresh_allocs: usize,
    pub cow_checks: usize,
    pub detach_if_shared: usize,
    pub arena_views: usize,
    pub defer_edges: usize,
    pub sites: Vec<ExplainLineSite>,
}

/// Module-level `kolv explain` report.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExplainReport {
    pub file_path: String,
    pub functions: Vec<FnExplainReport>,
}

/// Builds an [`ExplainReport`] directly from lowered MIR, provenance stats, and safety summaries.
pub fn build_explain_report(
    file_path: &str,
    source_map: &SourceMap,
    mir: &MirModule,
    stats: &ExplainStats,
    safety: &CapCheckResult,
    fn_filter: Option<&str>,
) -> ExplainReport {
    let mut functions = Vec::new();
    for mf in &mir.functions {
        if let Some(target) = fn_filter
            && mf.name != target
        {
            continue;
        }
        functions.push(build_fn_report(source_map, mir, mf, stats, safety));
    }
    ExplainReport {
        file_path: file_path.to_owned(),
        functions,
    }
}

fn build_fn_report(
    source_map: &SourceMap,
    mir: &MirModule,
    mf: &MirFn,
    stats: &ExplainStats,
    safety: &CapCheckResult,
) -> FnExplainReport {
    let params = mf
        .params
        .iter()
        .map(|p| ParamRepr {
            name: p.name.clone(),
            repr: format_param_repr(p.ownership, &p.ty, &mir.structs, &mir.repr_c_structs),
        })
        .collect();

    let return_repr = if mf.uses_dps {
        if let Some(sname) = ty_head_name(&mf.ret_ty)
            && let Some(c) = c_struct_layout(sname, &mir.structs, &mir.repr_c_structs)
        {
            format!(
                "DpsOutSlot @repr(C) {} ({}B, align {})",
                mf.ret_ty, c.size, c.align
            )
        } else if let Some(last_p) = mf.params.last()
            && last_p.ownership == ParamOwnership::DestOut
            && let Some(sname) = ty_head_name(&last_p.ty)
            && let Some(c) = c_struct_layout(sname, &mir.structs, &mir.repr_c_structs)
        {
            format!(
                "DpsOutSlot @repr(C) {} ({}B, align {})",
                last_p.ty, c.size, c.align
            )
        } else {
            "DpsOutSlot".to_owned()
        }
    } else if mf.ret_ty.is_unboxed_scalar() {
        format!("Unboxed {}", mf.ret_ty)
    } else {
        mf.ret_ty.to_string()
    };

    let f_stats = stats.get_fn(&mf.name).cloned().unwrap_or_default();
    let cap_sum = safety.fn_summaries.get(&mf.name);
    let fip_status = if mf.is_fip {
        if f_stats.fresh_allocs == 0 && cap_sum.is_none_or(|c| c.fip_verified) {
            format!(
                "PASS: 0 fresh heap allocations, {} reuse token(s)",
                f_stats.reuse_sites
            )
        } else {
            format!(
                "FAIL: {} un-reused fresh heap allocation(s)",
                f_stats.fresh_allocs
            )
        }
    } else {
        "not-annotated".to_owned()
    };

    let sites = stats
        .sites
        .iter()
        .filter(|s| s.fn_name == mf.name)
        .map(|s| {
            let lc = source_map
                .line_col(s.span.file, s.span.start)
                .unwrap_or(LineCol { line: 1, col: 1 });
            ExplainLineSite {
                line: lc.line,
                col: lc.col,
                pass: s.pass.clone(),
                note: s.note.clone(),
            }
        })
        .collect();

    FnExplainReport {
        fn_name: mf.name.clone(),
        params,
        return_repr,
        is_fip: mf.is_fip,
        fip_status,
        uses_dps: mf.uses_dps,
        uses_trmc: mf.uses_trmc,
        rc_ops: f_stats.total_rc_ops(),
        reuse_sites: f_stats.reuse_sites,
        fresh_allocs: f_stats.fresh_allocs,
        cow_checks: f_stats.cow_checks,
        detach_if_shared: f_stats.detach_if_shared,
        arena_views: f_stats.arena_views,
        defer_edges: f_stats.defer_edges,
        sites,
    }
}

fn ty_head_name(ty: &Ty) -> Option<&str> {
    match ty {
        Ty::Named { name, .. } => Some(name.as_str()),
        _ => None,
    }
}

fn format_param_repr(
    ownership: ParamOwnership,
    ty: &Ty,
    structs: &FxHashMap<String, Vec<(String, Ty)>>,
    repr_c_structs: &FxHashSet<String>,
) -> String {
    if let Some(sname) = ty_head_name(ty)
        && let Some(c) = c_struct_layout(sname, structs, repr_c_structs)
    {
        return match ownership {
            ParamOwnership::BorrowIn => {
                format!("@repr(C) POD {ty} ({}B, align {}) (in)", c.size, c.align)
            }
            ParamOwnership::BorrowInout => format!(
                "@repr(C) POD MutPtr {ty} ({}B, align {}) (inout)",
                c.size, c.align
            ),
            ParamOwnership::OwnedTake => format!(
                "@repr(C) POD Moved {ty} ({}B, align {}) (take)",
                c.size, c.align
            ),
            ParamOwnership::DestOut => {
                format!("DpsOutSlot @repr(C) {ty} ({}B, align {})", c.size, c.align)
            }
        };
    }
    let layout = layout_of(ty, structs);
    match ownership {
        ParamOwnership::BorrowIn => {
            if !layout.needs_rc && layout.size <= 16 {
                format!("Unboxed {ty} (in)")
            } else {
                format!("BorrowedPtr {ty} (in)")
            }
        }
        ParamOwnership::BorrowInout => format!("MutPtr {ty} (inout)"),
        ParamOwnership::OwnedTake => format!("Moved {ty} (take)"),
        ParamOwnership::DestOut => format!("DpsOutSlot {ty}"),
    }
}

/// Renders an [`ExplainReport`] as human-readable terminal text.
pub fn render_text(report: &ExplainReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "=== kolv explain: {} ===", report.file_path);
    for f in &report.functions {
        let params: Vec<String> = f
            .params
            .iter()
            .map(|p| format!("{}: {}", p.name, p.repr))
            .collect();
        let _ = writeln!(
            out,
            "\nfn {}({}) -> {}",
            f.fn_name,
            params.join(", "),
            f.return_repr
        );
        let _ = writeln!(
            out,
            "  RC ops: {} | Fresh allocs: {} | Reuse sites: {} | COW checks: {} | Capsule detach: {}",
            f.rc_ops, f.fresh_allocs, f.reuse_sites, f.cow_checks, f.detach_if_shared
        );
        let _ = writeln!(
            out,
            "  DPS: {} | TRMC: {} | Arena views: {} | Defer edges: {} | @fip: {}",
            f.uses_dps, f.uses_trmc, f.arena_views, f.defer_edges, f.fip_status
        );
        for site in &f.sites {
            let _ = writeln!(
                out,
                "    L{}:{} [{}] {}",
                site.line, site.col, site.pass, site.note
            );
        }
    }
    out
}
