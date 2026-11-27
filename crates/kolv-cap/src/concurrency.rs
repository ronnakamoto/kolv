//! Structured concurrency data-race verification and `Capsule[T]` COW-detach classification.

use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_hir::{ExprId, ExprKind, HirModule, LocalId, PatKind, StmtId, StmtKind, UnaryOp};
use kolv_span::Span;
use kolv_syntax::PassMode;
use kolv_types::{Ty, TypecheckResult};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::summary::CapsuleReturnKind;

/// Checks `parallel.scope` race-freedom and classifies `Capsule[T].lock` returns per function.
pub fn check_concurrency_and_capsules(
    module: &HirModule,
    types: &TypecheckResult,
    diagnostics: &mut Vec<Diagnostic>,
) -> FxHashMap<String, Vec<(ExprId, CapsuleReturnKind)>> {
    let mut out = FxHashMap::default();
    for func in &module.functions {
        let mut capsule_returns = Vec::new();
        if let Some(body) = &func.body {
            scan_stmts(module, types, body, &mut capsule_returns, diagnostics);
        }
        out.insert(func.name.clone(), capsule_returns);
    }
    out
}

fn scan_stmts(
    module: &HirModule,
    types: &TypecheckResult,
    stmts: &[StmtId],
    capsule_returns: &mut Vec<(ExprId, CapsuleReturnKind)>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for &sid in stmts {
        match &module.stmt(sid).kind {
            StmtKind::Let { init, .. } => {
                scan_expr(module, types, *init, capsule_returns, diagnostics);
            }
            StmtKind::With { init, body, .. } => {
                scan_expr(module, types, *init, capsule_returns, diagnostics);
                scan_stmts(module, types, body, capsule_returns, diagnostics);
            }
            StmtKind::Defer { expr } | StmtKind::Expr { expr } => {
                scan_expr(module, types, *expr, capsule_returns, diagnostics);
            }
            StmtKind::Return { expr: Some(e) } => {
                scan_expr(module, types, *e, capsule_returns, diagnostics);
            }
            StmtKind::For { iter, body, .. } => {
                scan_expr(module, types, *iter, capsule_returns, diagnostics);
                scan_stmts(module, types, body, capsule_returns, diagnostics);
            }
            StmtKind::While { cond, body } => {
                scan_expr(module, types, *cond, capsule_returns, diagnostics);
                scan_stmts(module, types, body, capsule_returns, diagnostics);
            }
            StmtKind::Assign { target, value, .. } => {
                scan_expr(module, types, *target, capsule_returns, diagnostics);
                scan_expr(module, types, *value, capsule_returns, diagnostics);
            }
            StmtKind::Return { expr: None } | StmtKind::Break | StmtKind::Continue => {}
        }
    }
}

fn scan_expr(
    module: &HirModule,
    types: &TypecheckResult,
    id: ExprId,
    capsule_returns: &mut Vec<(ExprId, CapsuleReturnKind)>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let expr = module.expr(id);
    match &expr.kind {
        ExprKind::Call { callee, args } => {
            scan_call_expr(module, types, *callee, args, capsule_returns, diagnostics);
        }
        ExprKind::Unary { expr: inner, .. } | ExprKind::Try(inner) => {
            scan_expr(module, types, *inner, capsule_returns, diagnostics);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            scan_expr(module, types, *lhs, capsule_returns, diagnostics);
            scan_expr(module, types, *rhs, capsule_returns, diagnostics);
        }
        ExprKind::Field { base, .. } => {
            scan_expr(module, types, *base, capsule_returns, diagnostics);
        }
        ExprKind::Index { base, args } => {
            scan_expr(module, types, *base, capsule_returns, diagnostics);
            for &a in args {
                scan_expr(module, types, a, capsule_returns, diagnostics);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for &e in es {
                scan_expr(module, types, e, capsule_returns, diagnostics);
            }
        }
        ExprKind::Closure {
            body_stmts,
            body_expr,
            ..
        } => {
            scan_stmts(module, types, body_stmts, capsule_returns, diagnostics);
            if let Some(be) = body_expr {
                scan_expr(module, types, *be, capsule_returns, diagnostics);
            }
        }
        ExprKind::If {
            cond,
            then_stmts,
            elifs,
            else_stmts,
        } => {
            scan_expr(module, types, *cond, capsule_returns, diagnostics);
            scan_stmts(module, types, then_stmts, capsule_returns, diagnostics);
            for (ec, eblk) in elifs {
                scan_expr(module, types, *ec, capsule_returns, diagnostics);
                scan_stmts(module, types, eblk, capsule_returns, diagnostics);
            }
            if let Some(eb) = else_stmts {
                scan_stmts(module, types, eb, capsule_returns, diagnostics);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            scan_expr(module, types, *scrutinee, capsule_returns, diagnostics);
            for arm in arms {
                scan_stmts(module, types, &arm.body_stmts, capsule_returns, diagnostics);
                if let Some(be) = arm.body_expr {
                    scan_expr(module, types, be, capsule_returns, diagnostics);
                }
            }
        }
        ExprKind::Range { start, end, .. } => {
            if let Some(s) = start {
                scan_expr(module, types, *s, capsule_returns, diagnostics);
            }
            if let Some(e) = end {
                scan_expr(module, types, *e, capsule_returns, diagnostics);
            }
        }
        ExprKind::Literal { .. } | ExprKind::Path { .. } | ExprKind::Error => {}
    }
}

fn scan_call_expr(
    module: &HirModule,
    types: &TypecheckResult,
    callee: ExprId,
    args: &[kolv_hir::CallArg],
    capsule_returns: &mut Vec<(ExprId, CapsuleReturnKind)>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if is_parallel_scope_call(module, callee)
        && let Some(arg0) = args.first()
        && let ExprKind::Closure {
            body_stmts,
            body_expr,
            ..
        } = &module.expr(arg0.expr).kind
    {
        check_parallel_scope_forks(module, types, body_stmts, *body_expr, diagnostics);
    }

    if is_capsule_lock_call(module, types, callee)
        && let Some(arg0) = args.first()
        && let ExprKind::Closure {
            params,
            body_stmts,
            body_expr,
        } = &module.expr(arg0.expr).kind
    {
        let capsule_param = params.first().map(|p| p.local);
        classify_capsule_lock_returns(
            module,
            types,
            capsule_param,
            body_stmts,
            *body_expr,
            capsule_returns,
            diagnostics,
        );
    }

    scan_expr(module, types, callee, capsule_returns, diagnostics);
    for a in args {
        scan_expr(module, types, a.expr, capsule_returns, diagnostics);
    }
}

fn check_parallel_scope_forks(
    module: &HirModule,
    types: &TypecheckResult,
    stmts: &[StmtId],
    tail: Option<ExprId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut fork_closures = Vec::new();
    collect_fork_closures(module, types, stmts, tail, &mut fork_closures);

    for closure_id in fork_closures {
        let ExprKind::Closure {
            params,
            body_stmts,
            body_expr,
        } = &module.expr(closure_id).kind
        else {
            continue;
        };
        let mut bound: FxHashSet<LocalId> = params.iter().map(|p| p.local).collect();
        let mut captures = Vec::new();
        collect_captures_mut_flag(module, body_stmts, *body_expr, &mut bound, &mut captures);

        for (lid, span, mutated) in captures {
            let info = module.local(lid);
            let ty = types.local_types.get(lid.0 as usize);
            let is_shared = matches!(ty, Some(Ty::Named { name, .. }) if name == "Shared");
            if mutated && !is_shared {
                diagnostics.push(
                    Diagnostic::error(
                        codes::E0601_CONCURRENT_ALIAS_MUT,
                        format!(
                            "cannot mutably capture `{}` inside `parallel.scope` fork",
                            info.name
                        ),
                    )
                    .with_primary_label(span, "mutable capture across parallel tasks risks data race")
                    .with_note("share immutable data via `in` borrow, wrap mutable shared state in `Shared[Capsule[T]]`, or move unique data with `take`")
                    .with_help("move ownership into one task with `take` or synchronize shared mutable state via `Shared[Capsule[T]]`")
                    .with_concept(ConceptTag::CapsuleDetach)
                    .with_fixit(FixIt {
                        title: format!(
                            "transfer unique ownership of `{}` with `take` or wrap in `Shared[Capsule[...]]`",
                            info.name
                        ),
                        edits: vec![TextEdit {
                            span: Span::empty(span.file, span.start.0),
                            replacement: "take ".to_owned(),
                        }],
                        applicability: Applicability::HasPlaceholders,
                    }),
                );
            } else if info.param_mode == Some(PassMode::Inout) && !is_shared {
                diagnostics.push(
                    Diagnostic::error(
                        codes::E0601_CONCURRENT_ALIAS_MUT,
                        format!(
                            "cannot borrow `inout` binding `{}` inside `parallel.scope` fork",
                            info.name
                        ),
                    )
                    .with_primary_label(
                        span,
                        "`inout` exclusive borrow cannot be shared across parallel tasks",
                    )
                    .with_help("replace `inout` parameter with `in Shared[Capsule[T]]` to share mutable state safely across `parallel.scope` forks")
                    .with_concept(ConceptTag::CapsuleDetach)
                    .with_fixit(FixIt {
                        title: format!(
                            "replace `inout` on `{}` with `in Shared[Capsule[...]]`",
                            info.name
                        ),
                        edits: vec![TextEdit {
                            span: info.span,
                            replacement: format!("{}: in Shared[Capsule[...]]", info.name),
                        }],
                        applicability: Applicability::HasPlaceholders,
                    }),
                );
            }
        }
    }
}

fn classify_capsule_lock_returns(
    module: &HirModule,
    types: &TypecheckResult,
    capsule_param: Option<LocalId>,
    stmts: &[StmtId],
    tail: Option<ExprId>,
    out: &mut Vec<(ExprId, CapsuleReturnKind)>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut ret_exprs = Vec::new();
    collect_return_exprs(module, stmts, tail, &mut ret_exprs);

    for rid in ret_exprs {
        // Returning the whole `inout` capsule interior directly is forbidden.
        if let Some(cp) = capsule_param
            && let ExprKind::Path {
                local: Some(lid), ..
            } = &module.expr(rid).kind
            && *lid == cp
        {
            diagnostics.push(
                Diagnostic::error(
                    codes::E0303_ESCAPING_BORROW,
                    "cannot return interior `inout` capsule reference from `lock`",
                )
                .with_primary_label(
                    module.expr(rid).span,
                    "would escape the capsule's synchronization lock",
                )
                .with_concept(ConceptTag::CapsuleDetach)
                .with_fixit(FixIt {
                    title: "return a copied scalar/field or extract uniquely instead of returning the `inout` capsule handle".to_owned(),
                    edits: vec![TextEdit {
                        span: Span::empty(module.expr(rid).span.file, module.expr(rid).span.start.0),
                        replacement: "take ".to_owned(),
                    }],
                    applicability: Applicability::HasPlaceholders,
                }),
            );
            continue;
        }

        let ty = types
            .expr_types
            .get(rid.0 as usize)
            .cloned()
            .unwrap_or(Ty::Error);
        let kind = classify_return_expr(module, rid, &ty);
        out.push((rid, kind));
    }
}

fn classify_return_expr(module: &HirModule, eid: ExprId, ty: &Ty) -> CapsuleReturnKind {
    if ty.is_unboxed_scalar() || matches!(ty, Ty::Named { name, .. } if name == "Shared") {
        return CapsuleReturnKind::ZeroCopy;
    }
    match &module.expr(eid).kind {
        ExprKind::Unary {
            op: UnaryOp::Take, ..
        } => CapsuleReturnKind::TakeExtract,
        ExprKind::Call { callee, .. } if matches!(&module.expr(*callee).kind, ExprKind::Field { name, .. } if name == "remove") => {
            CapsuleReturnKind::TakeExtract
        }
        _ => CapsuleReturnKind::CowDetachRequired,
    }
}

fn collect_return_exprs(
    module: &HirModule,
    stmts: &[StmtId],
    tail: Option<ExprId>,
    out: &mut Vec<ExprId>,
) {
    for (idx, &sid) in stmts.iter().enumerate() {
        let is_last = idx + 1 == stmts.len() && tail.is_none();
        match &module.stmt(sid).kind {
            StmtKind::Return { expr: Some(e) } => out.push(*e),
            StmtKind::Expr { expr } if is_last => out.push(*expr),
            StmtKind::With { body, .. }
            | StmtKind::For { body, .. }
            | StmtKind::While { body, .. } => collect_return_exprs(module, body, None, out),
            _ => {}
        }
    }
    if let Some(t) = tail {
        out.push(t);
    }
}

fn is_parallel_scope_call(module: &HirModule, callee: ExprId) -> bool {
    matches!(
        &module.expr(callee).kind,
        ExprKind::Field { base, name }
            if name == "scope"
            && matches!(&module.expr(*base).kind, ExprKind::Path { name: pn, .. } if pn == "parallel")
    )
}

fn is_capsule_lock_call(module: &HirModule, types: &TypecheckResult, callee: ExprId) -> bool {
    if let ExprKind::Field { base, name } = &module.expr(callee).kind
        && name == "lock"
    {
        return matches!(
            types.expr_types.get(base.0 as usize),
            Some(Ty::Named { name: tname, .. }) if tname == "Shared" || tname == "Capsule"
        );
    }
    false
}

fn collect_fork_closures(
    module: &HirModule,
    types: &TypecheckResult,
    stmts: &[StmtId],
    tail: Option<ExprId>,
    out: &mut Vec<ExprId>,
) {
    for &sid in stmts {
        match &module.stmt(sid).kind {
            StmtKind::Let { init, .. } => collect_fork_expr(module, types, *init, out),
            StmtKind::Expr { expr }
            | StmtKind::Defer { expr }
            | StmtKind::Return { expr: Some(expr) } => {
                collect_fork_expr(module, types, *expr, out);
            }
            StmtKind::With { init, body, .. } => {
                collect_fork_expr(module, types, *init, out);
                collect_fork_closures(module, types, body, None, out);
            }
            _ => {}
        }
    }
    if let Some(t) = tail {
        collect_fork_expr(module, types, t, out);
    }
}

fn collect_fork_expr(
    module: &HirModule,
    types: &TypecheckResult,
    id: ExprId,
    out: &mut Vec<ExprId>,
) {
    match &module.expr(id).kind {
        ExprKind::Call { callee, args } => {
            if let ExprKind::Field { base, name } = &module.expr(*callee).kind
                && name == "fork"
                && matches!(
                    types.expr_types.get(base.0 as usize),
                    Some(Ty::Named { name: tn, .. }) if tn == "Scope"
                )
                && let Some(arg0) = args.first()
            {
                out.push(arg0.expr);
            }
            collect_fork_expr(module, types, *callee, out);
            for a in args {
                collect_fork_expr(module, types, a.expr, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_fork_expr(module, types, *lhs, out);
            collect_fork_expr(module, types, *rhs, out);
        }
        ExprKind::Unary { expr, .. } | ExprKind::Try(expr) => {
            collect_fork_expr(module, types, *expr, out);
        }
        ExprKind::Field { base, .. } => collect_fork_expr(module, types, *base, out),
        _ => {}
    }
}

fn collect_captures_mut_flag(
    module: &HirModule,
    stmts: &[StmtId],
    tail: Option<ExprId>,
    bound: &mut FxHashSet<LocalId>,
    out: &mut Vec<(LocalId, Span, bool)>,
) {
    for &sid in stmts {
        match &module.stmt(sid).kind {
            StmtKind::Let { pat, init, .. } => {
                collect_expr_mut(module, *init, bound, false, out);
                bind_pat(module, *pat, bound);
            }
            StmtKind::Assign { target, value, .. } => {
                collect_expr_mut(module, *target, bound, true, out);
                collect_expr_mut(module, *value, bound, false, out);
            }
            StmtKind::Expr { expr }
            | StmtKind::Defer { expr }
            | StmtKind::Return { expr: Some(expr) } => {
                collect_expr_mut(module, *expr, bound, false, out);
            }
            _ => {}
        }
    }
    if let Some(t) = tail {
        collect_expr_mut(module, t, bound, false, out);
    }
}

fn collect_expr_mut(
    module: &HirModule,
    id: ExprId,
    bound: &mut FxHashSet<LocalId>,
    mutated: bool,
    out: &mut Vec<(LocalId, Span, bool)>,
) {
    let expr = module.expr(id);
    match &expr.kind {
        ExprKind::Path {
            local: Some(lid), ..
        } => {
            if !bound.contains(lid) {
                out.push((*lid, expr.span, mutated));
            }
        }
        ExprKind::Call { callee, args } => {
            if let ExprKind::Field { base, name } = &module.expr(*callee).kind
                && matches!(
                    name.as_str(),
                    "push" | "pop" | "insert" | "remove" | "entry"
                )
            {
                collect_expr_mut(module, *base, bound, true, out);
            } else {
                collect_expr_mut(module, *callee, bound, false, out);
            }
            for a in args {
                collect_expr_mut(module, a.expr, bound, false, out);
            }
        }
        ExprKind::Field { base, .. } => collect_expr_mut(module, *base, bound, mutated, out),
        ExprKind::Index { base, args } => {
            collect_expr_mut(module, *base, bound, mutated, out);
            for &a in args {
                collect_expr_mut(module, a, bound, false, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_mut(module, *lhs, bound, false, out);
            collect_expr_mut(module, *rhs, bound, false, out);
        }
        ExprKind::Unary { expr: inner, .. } | ExprKind::Try(inner) => {
            collect_expr_mut(module, *inner, bound, mutated, out);
        }
        _ => {}
    }
}

fn bind_pat(module: &HirModule, pat_id: kolv_hir::PatId, bound: &mut FxHashSet<LocalId>) {
    match &module.pat(pat_id).kind {
        PatKind::Bind { local, .. } => {
            bound.insert(*local);
        }
        PatKind::Constructor { args, .. } | PatKind::Tuple(args) => {
            for &a in args {
                bind_pat(module, a, bound);
            }
        }
        _ => {}
    }
}
