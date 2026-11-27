//! Method Bundle access-mode resolver (`in` vs `inout` vs `take`).

use kolv_diag::{ConceptTag, Diagnostic, codes};
use kolv_hir::{ExprId, ExprKind, HirModule, StmtKind, UnaryOp};
use kolv_syntax::PassMode;
use kolv_types::TypecheckResult;
use rustc_hash::{FxHashMap, FxHashSet};

/// Resolves the active [`PassMode`] for every bundle call/index expression in a module.
pub fn resolve_bundle_modes(
    module: &HirModule,
    types: &TypecheckResult,
    diagnostics: &mut Vec<Diagnostic>,
) -> FxHashMap<ExprId, PassMode> {
    let mut take_exprs = FxHashSet::default();
    let mut inout_exprs = FxHashSet::default();

    for stmt in &module.stmts {
        if let StmtKind::Assign { target, .. } = stmt.kind {
            mark_receiver_chain(module, target, &mut inout_exprs);
        }
    }

    for expr in &module.exprs {
        match &expr.kind {
            ExprKind::Unary {
                op: UnaryOp::Take,
                expr: inner,
            } => {
                take_exprs.insert(*inner);
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Field { base, name } = &module.expr(*callee).kind
                    && is_mutating_method(name)
                {
                    inout_exprs.insert(expr.id);
                    mark_receiver_chain(module, *base, &mut inout_exprs);
                }
                if let Some(sig) = callee_sig_modes(module, types, *callee) {
                    for (arg, mode) in args.iter().zip(sig.iter()) {
                        match mode {
                            PassMode::Inout => {
                                mark_receiver_chain(module, arg.expr, &mut inout_exprs);
                            }
                            PassMode::Take => {
                                take_exprs.insert(arg.expr);
                            }
                            PassMode::In => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut resolved = FxHashMap::default();
    for expr in &module.exprs {
        let is_bundle_site = matches!(&expr.kind, ExprKind::Index { .. })
            || matches!(
                &expr.kind,
                ExprKind::Call { callee, .. }
                    if matches!(
                        &module.expr(*callee).kind,
                        ExprKind::Field { name, .. }
                            if matches!(
                                name.as_str(),
                                "at" | "entry" | "get" | "push" | "pop" | "insert" | "remove" | "clear" | "sort"
                            )
                    )
            );
        if !is_bundle_site {
            continue;
        }

        // Skip generic type constructor `Map[Str, Int]` pseudo-index nodes.
        if let ExprKind::Index { base, .. } = &expr.kind
            && let ExprKind::Path { local: None, .. } = &module.expr(*base).kind
        {
            continue;
        }

        let mode = if take_exprs.contains(&expr.id) {
            PassMode::Take
        } else if inout_exprs.contains(&expr.id) {
            PassMode::Inout
        } else {
            PassMode::In
        };

        // Check bundle arm existence if a user-declared bundle matches.
        for bd in &module.bundles {
            if let ExprKind::Call { callee, .. } = &expr.kind
                && let ExprKind::Field { base, name } = &module.expr(*callee).kind
                && *name == bd.method_name
                && matches_bundle_target(&types.expr_types[base.0 as usize], &bd.target_ty)
                && !bd.arms.iter().any(|arm| arm.mode == mode)
            {
                diagnostics.push(
                    Diagnostic::error(
                        codes::E0301_MISSING_BUNDLE_MODE,
                        format!(
                            "bundle `{}` does not provide a `{mode:?}` arm",
                            bd.method_name
                        ),
                    )
                    .with_primary_label(expr.span, format!("requires `{mode:?}` access here"))
                    .with_concept(ConceptTag::BorrowMode),
                );
            }
        }

        resolved.insert(expr.id, mode);
    }

    resolved
}

fn mark_receiver_chain(module: &HirModule, mut expr_id: ExprId, out: &mut FxHashSet<ExprId>) {
    loop {
        out.insert(expr_id);
        match &module.expr(expr_id).kind {
            ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => expr_id = *base,
            ExprKind::Call { callee, .. } => {
                if let ExprKind::Field { base, .. } = &module.expr(*callee).kind {
                    expr_id = *base;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
}

fn is_mutating_method(name: &str) -> bool {
    matches!(
        name,
        "push" | "pop" | "insert" | "remove" | "entry" | "clear" | "sort" | "write_all" | "flush"
    )
}

fn callee_sig_modes(
    module: &HirModule,
    types: &TypecheckResult,
    callee: ExprId,
) -> Option<Vec<PassMode>> {
    if let ExprKind::Path { name, local: None } = &module.expr(callee).kind
        && let Some(sig) = types.fn_sigs.get(name)
    {
        return Some(sig.params.iter().map(|(_, m, _)| *m).collect());
    }
    if let kolv_types::Ty::Fn { params, .. } = &types.expr_types[callee.0 as usize] {
        return Some(params.iter().map(|(m, _)| *m).collect());
    }
    None
}

fn matches_bundle_target(ty: &kolv_types::Ty, target: &kolv_hir::TypeExpr) -> bool {
    match (ty, target) {
        (kolv_types::Ty::Named { name, .. }, kolv_hir::TypeExpr::Named { path, .. }) => {
            path.last().is_some_and(|p| p == name)
        }
        _ => false,
    }
}
