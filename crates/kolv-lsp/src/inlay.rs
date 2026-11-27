//! LSP Inlay hints: inferred local types, call-site modes, `@fip` reuse, and `Capsule` detach.

use kolv_cap::CapsuleReturnKind;
use kolv_db::Cancelled;
use kolv_hir::{ExprKind, HirFn, HirModule, PatKind, StmtKind, UnaryOp};
use kolv_span::{ByteOffset, FileId};
use kolv_syntax::PassMode;
use kolv_types::{Ty, TypecheckResult};
use tower_lsp::lsp_types::{InlayHint, InlayHintKind, InlayHintLabel, Position, Range};

use crate::convert::offset_to_position;
use crate::state::WorkspaceState;

/// Computes inlay hints for `uri` within `range` directly from `kolv-db`.
pub fn inlay_hints(
    state: &WorkspaceState,
    uri: &tower_lsp::lsp_types::Url,
    range: Range,
) -> Result<Vec<InlayHint>, Cancelled> {
    let Some(fid) = state.file_id(uri) else {
        return Ok(Vec::new());
    };
    let Some((_, text)) = state.lookup_file(fid) else {
        return Ok(Vec::new());
    };
    let lowered = state.lower_cached(fid)?;
    let types = state.typecheck_cached(fid)?;
    let safety = state.safety_cached(fid)?;

    let mut hints = Vec::new();
    collect_let_type_hints(&text, fid, &lowered.module, &types, &mut hints);
    collect_call_mode_hints(&text, fid, &lowered.module, &types, &mut hints);

    if state.explain_overlay {
        collect_fip_and_capsule_hints(state, &text, fid, &lowered.module, &safety, &mut hints)?;
    }

    hints.retain(|h| pos_in_range(h.position, range));
    hints.sort_by_key(|h| (h.position.line, h.position.character));
    Ok(hints)
}

fn collect_let_type_hints(
    text: &str,
    fid: FileId,
    module: &HirModule,
    types: &TypecheckResult,
    out: &mut Vec<InlayHint>,
) {
    for stmt in &module.stmts {
        let StmtKind::Let { pat, ty: None, .. } = &stmt.kind else {
            continue;
        };
        let pat_node = module.pat(*pat);
        if pat_node.span.file != fid {
            continue;
        }
        let PatKind::Bind { local, .. } = pat_node.kind else {
            continue;
        };
        let Some(ty) = types.local_types.get(local.0 as usize) else {
            continue;
        };
        if *ty == Ty::Error || matches!(ty, Ty::Infer(_)) {
            continue;
        }
        out.push(make_hint(
            offset_to_position(text, pat_node.span.end),
            format!(": {ty}"),
            Some(InlayHintKind::TYPE),
        ));
    }
}

fn collect_call_mode_hints(
    text: &str,
    fid: FileId,
    module: &HirModule,
    types: &TypecheckResult,
    out: &mut Vec<InlayHint>,
) {
    for expr in &module.exprs {
        if expr.span.file != fid {
            continue;
        }
        let ExprKind::Call { callee, args } = &expr.kind else {
            continue;
        };
        let Some(modes) = resolve_call_modes(module, types, *callee) else {
            continue;
        };
        for (arg, mode) in args.iter().zip(modes.iter()) {
            let label = match mode {
                PassMode::Inout if !arg.explicit_inout => Some("inout "),
                PassMode::Take
                    if !matches!(
                        module.expr(arg.expr).kind,
                        ExprKind::Unary {
                            op: UnaryOp::Take,
                            ..
                        }
                    ) =>
                {
                    Some("take ")
                }
                _ => None,
            };
            if let Some(prefix) = label {
                out.push(make_hint(
                    offset_to_position(text, arg.span.start),
                    prefix.to_owned(),
                    Some(InlayHintKind::PARAMETER),
                ));
            }
        }
    }
}

fn collect_fip_and_capsule_hints(
    state: &WorkspaceState,
    text: &str,
    fid: FileId,
    module: &HirModule,
    safety: &kolv_cap::CapCheckResult,
    out: &mut Vec<InlayHint>,
) -> Result<(), Cancelled> {
    let report = state.explain_cached(fid)?;
    for func in &module.functions {
        if func.span.file != fid {
            continue;
        }
        if let Some(sum) = safety.fn_summaries.get(&func.name) {
            if func.is_fip {
                for site in &sum.reuse_sites {
                    out.push(make_hint(
                        offset_to_position(text, site.span.end),
                        " /* @fip reuse */".to_owned(),
                        None,
                    ));
                }
                if let Some(frep) = report.functions.iter().find(|r| r.fn_name == func.name) {
                    let pos = header_line_end_position(text, func);
                    let status = if frep.fresh_allocs == 0 {
                        format!(
                            " /* @fip verified: {} reuse, {} RC ops */",
                            frep.reuse_sites, frep.rc_ops
                        )
                    } else {
                        format!(" /* @fip fail: {} allocs */", frep.fresh_allocs)
                    };
                    out.push(make_hint(pos, status, None));
                }
            }
            for &(eid, kind) in &sum.capsule_returns {
                if kind == CapsuleReturnKind::CowDetachRequired {
                    let espan = module.expr(eid).span;
                    if espan.file == fid {
                        out.push(make_hint(
                            offset_to_position(text, espan.end),
                            " /* DetachOnReturn (COW copy) */".to_owned(),
                            None,
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn header_line_end_position(text: &str, func: &HirFn) -> Position {
    let start = func.span.start.as_usize().min(text.len());
    let rest = &text[start..];
    let header_end = rest.find(':').map_or(start, |rel| start + rel + 1);
    offset_to_position(text, ByteOffset(header_end as u32))
}

fn resolve_call_modes(
    module: &HirModule,
    types: &TypecheckResult,
    callee: kolv_hir::ExprId,
) -> Option<Vec<PassMode>> {
    if let ExprKind::Path { name, local: None } = &module.expr(callee).kind
        && let Some(sig) = types.fn_sigs.get(name)
    {
        return Some(sig.params.iter().map(|(_, m, _)| *m).collect());
    }
    if let Some(Ty::Fn { params, .. }) = types.expr_types.get(callee.0 as usize) {
        return Some(params.iter().map(|(m, _)| *m).collect());
    }
    None
}

fn make_hint(position: Position, label: String, kind: Option<InlayHintKind>) -> InlayHint {
    InlayHint {
        position,
        label: InlayHintLabel::String(label),
        kind,
        text_edits: None,
        tooltip: None,
        padding_left: None,
        padding_right: None,
        data: None,
    }
}

fn pos_in_range(pos: Position, range: Range) -> bool {
    let after_start = pos.line > range.start.line
        || (pos.line == range.start.line && pos.character >= range.start.character);
    let before_end = pos.line < range.end.line
        || (pos.line == range.end.line && pos.character <= range.end.character);
    after_start && before_end
}
