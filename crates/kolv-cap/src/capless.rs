//! System Capless capture checking and single-shot lexical handler discipline.

use kolv_diag::{ConceptTag, Diagnostic, codes};
use kolv_hir::{ExprId, ExprKind, HirFn, HirModule, LocalId, PatKind, StmtId, StmtKind};
use kolv_syntax::PassMode;
use kolv_types::{Ty, TypecheckResult};
use rustc_hash::FxHashSet;

/// Checks non-escaping vs `esc fn` closure captures and lexical `with`/`parallel.scope` handlers.
pub fn check_captures_and_handlers(
    module: &HirModule,
    types: &TypecheckResult,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for func in &module.functions {
        check_fn(module, types, func, diagnostics);
    }
}

fn check_fn(
    module: &HirModule,
    types: &TypecheckResult,
    func: &HirFn,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let Some(body) = &func.body else {
        return;
    };
    CapWalk {
        module,
        types,
        handler_locals: FxHashSet::default(),
        diagnostics,
    }
    .walk_stmts(body, false);
}

struct CapWalk<'a> {
    module: &'a HirModule,
    types: &'a TypecheckResult,
    handler_locals: FxHashSet<LocalId>,
    diagnostics: &'a mut Vec<Diagnostic>,
}

impl CapWalk<'_> {
    fn walk_stmts(&mut self, stmts: &[StmtId], inside_fork: bool) {
        for &sid in stmts {
            let stmt = self.module.stmt(sid);
            match &stmt.kind {
                StmtKind::Let { init, .. }
                | StmtKind::Defer { expr: init }
                | StmtKind::Expr { expr: init } => self.walk_expr(*init, inside_fork),
                StmtKind::With { pat, init, body } => {
                    self.walk_expr(*init, inside_fork);
                    let mut local_handlers = Vec::new();
                    collect_pat_locals(self.module, *pat, &mut local_handlers);
                    self.handler_locals.extend(local_handlers.iter().copied());
                    self.walk_stmts(body, inside_fork);
                    for lid in local_handlers {
                        self.handler_locals.remove(&lid);
                    }
                }
                StmtKind::Return { expr } => {
                    if let Some(eid) = *expr {
                        self.walk_return_expr(eid, inside_fork);
                    }
                }
                StmtKind::For {
                    iter: head, body, ..
                }
                | StmtKind::While { cond: head, body } => {
                    self.walk_expr(*head, inside_fork);
                    self.walk_stmts(body, inside_fork);
                }
                StmtKind::Assign { target, value, .. } => {
                    if let ExprKind::Path {
                        name,
                        local: Some(lid),
                    } = &self.module.expr(*value).kind
                        && self.handler_locals.contains(lid)
                    {
                        self.diagnostics.push(
                            Diagnostic::error(
                                codes::E0405_ESCAPING_HANDLER,
                                format!(
                                    "lexical capability handle `{name}` cannot be stored in an outer variable"
                                ),
                            )
                            .with_primary_label(
                                stmt.span,
                                "cannot escape `with` or `parallel.scope`",
                            )
                            .with_concept(ConceptTag::ResourceCleanup),
                        );
                    }
                    self.walk_expr(*target, inside_fork);
                    self.walk_expr(*value, inside_fork);
                }
                StmtKind::Break | StmtKind::Continue => {}
            }
        }
    }

    fn walk_return_expr(&mut self, eid: ExprId, inside_fork: bool) {
        if let ExprKind::Path {
            name,
            local: Some(lid),
        } = &self.module.expr(eid).kind
            && self.handler_locals.contains(lid)
        {
            self.diagnostics.push(
                Diagnostic::error(
                    codes::E0405_ESCAPING_HANDLER,
                    format!("lexical capability handle `{name}` cannot be returned from its scope"),
                )
                .with_primary_label(
                    self.module.expr(eid).span,
                    "capability handle escapes lexical block",
                )
                .with_concept(ConceptTag::ResourceCleanup),
            );
        }
        self.walk_expr(eid, inside_fork);
    }

    fn walk_expr(&mut self, id: ExprId, inside_fork: bool) {
        let expr = self.module.expr(id);
        match &expr.kind {
            ExprKind::Path {
                name,
                local: Some(lid),
            } if inside_fork && self.handler_locals.contains(lid) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0405_ESCAPING_HANDLER,
                        format!(
                            "lexical capability handle `{name}` cannot be captured across forked tasks"
                        ),
                    )
                    .with_primary_label(
                        expr.span,
                        "single-shot capability handle stays bound to its scope",
                    )
                    .with_concept(ConceptTag::ResourceCleanup),
                );
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Try(inner)
            | ExprKind::Field { base: inner, .. } => self.walk_expr(*inner, inside_fork),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.walk_expr(*lhs, inside_fork);
                self.walk_expr(*rhs, inside_fork);
            }
            ExprKind::Range { start, end, .. } => {
                if let Some(s) = start {
                    self.walk_expr(*s, inside_fork);
                }
                if let Some(e) = end {
                    self.walk_expr(*e, inside_fork);
                }
            }
            ExprKind::Index { base, args } => {
                self.walk_expr(*base, inside_fork);
                for &a in args {
                    self.walk_expr(a, inside_fork);
                }
            }
            ExprKind::Tuple(elems) | ExprKind::List(elems) => {
                for &e in elems {
                    self.walk_expr(e, inside_fork);
                }
            }
            ExprKind::Call { callee, args } => self.walk_call(*callee, args, inside_fork),
            ExprKind::Closure {
                params,
                body_stmts,
                body_expr,
            } => self.walk_closure(id, params, body_stmts, *body_expr, inside_fork),
            ExprKind::If {
                cond,
                then_stmts,
                elifs,
                else_stmts,
            } => {
                self.walk_expr(*cond, inside_fork);
                self.walk_stmts(then_stmts, inside_fork);
                for (ec, eblk) in elifs {
                    self.walk_expr(*ec, inside_fork);
                    self.walk_stmts(eblk, inside_fork);
                }
                if let Some(eb) = else_stmts {
                    self.walk_stmts(eb, inside_fork);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.walk_expr(*scrutinee, inside_fork);
                for arm in arms {
                    self.walk_stmts(&arm.body_stmts, inside_fork);
                    if let Some(be) = arm.body_expr {
                        self.walk_expr(be, inside_fork);
                    }
                }
            }
            ExprKind::Literal { .. } | ExprKind::Path { .. } | ExprKind::Error => {}
        }
    }

    fn walk_call(&mut self, callee: ExprId, args: &[kolv_hir::CallArg], inside_fork: bool) {
        // Track `parallel.scope(|s| ...)` parameter `s` as a lexical capability handle.
        let is_parallel_scope = matches!(
            &self.module.expr(callee).kind,
            ExprKind::Field { base, name }
                if name == "scope"
                && matches!(&self.module.expr(*base).kind, ExprKind::Path { name: pn, .. } if pn == "parallel")
        );
        let is_scope_fork = matches!(
            &self.module.expr(callee).kind,
            ExprKind::Field { base, name }
                if name == "fork"
                && matches!(
                    self.types.expr_types.get(base.0 as usize),
                    Some(Ty::Named { name: tname, .. }) if tname == "Scope"
                )
        );

        self.walk_expr(callee, inside_fork);
        for arg in args {
            if is_parallel_scope
                && let ExprKind::Closure {
                    params,
                    body_stmts,
                    body_expr,
                } = &self.module.expr(arg.expr).kind
            {
                let scope_locals: Vec<LocalId> = params.iter().map(|p| p.local).collect();
                self.handler_locals.extend(scope_locals.iter().copied());
                self.walk_stmts(body_stmts, inside_fork);
                if let Some(be) = body_expr {
                    self.walk_expr(*be, inside_fork);
                }
                for lid in scope_locals {
                    self.handler_locals.remove(&lid);
                }
                continue;
            }
            self.walk_expr(arg.expr, inside_fork || is_scope_fork);
        }
    }

    fn walk_closure(
        &mut self,
        id: ExprId,
        params: &[kolv_hir::ClosureParam],
        body_stmts: &[StmtId],
        body_expr: Option<ExprId>,
        inside_fork: bool,
    ) {
        let is_esc = matches!(
            self.types.expr_types.get(id.0 as usize),
            Some(Ty::Fn { is_esc: true, .. })
        );
        let mut own_locals: FxHashSet<LocalId> = params.iter().map(|p| p.local).collect();
        let mut captures = Vec::new();
        collect_free_captures(
            self.module,
            body_stmts,
            body_expr,
            &mut own_locals,
            &mut captures,
        );

        if is_esc {
            for (cap_id, cap_span, mutated) in captures {
                let info = self.module.local(cap_id);
                let borrows_param = matches!(info.param_mode, Some(PassMode::In | PassMode::Inout));
                if self.handler_locals.contains(&cap_id) {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0405_ESCAPING_HANDLER,
                            format!(
                                "lexical capability handle `{}` cannot be captured by `esc fn`",
                                info.name
                            ),
                        )
                        .with_primary_label(cap_span, "single-shot handler cannot escape")
                        .with_concept(ConceptTag::ResourceCleanup),
                    );
                } else if borrows_param || mutated {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0401_ESCAPING_CLOSURE_BORROW,
                            format!(
                                "escaping closure `esc fn` cannot capture borrowed or mutated local `{}`",
                                info.name
                            ),
                        )
                        .with_primary_label(cap_span, "captured by borrow/mutation inside `esc fn`")
                        .with_note("`esc fn` closures capture by value (`copy` or `take`) only — eliminating reference cycles")
                        .with_concept(ConceptTag::BorrowMode),
                    );
                }
            }
        }

        self.walk_stmts(body_stmts, inside_fork);
        if let Some(be) = body_expr {
            self.walk_expr(be, inside_fork);
        }
    }
}

fn collect_free_captures(
    module: &HirModule,
    stmts: &[StmtId],
    tail: Option<ExprId>,
    bound: &mut FxHashSet<LocalId>,
    out: &mut Vec<(LocalId, kolv_span::Span, bool)>,
) {
    for &sid in stmts {
        let stmt = module.stmt(sid);
        match &stmt.kind {
            StmtKind::Let { pat, init, .. } => {
                collect_expr_captures(module, *init, bound, false, out);
                let mut locals = Vec::new();
                collect_pat_locals(module, *pat, &mut locals);
                bound.extend(locals);
            }
            StmtKind::With { pat, init, body } => {
                collect_expr_captures(module, *init, bound, false, out);
                let mut locals = Vec::new();
                collect_pat_locals(module, *pat, &mut locals);
                bound.extend(locals);
                collect_free_captures(module, body, None, bound, out);
            }
            StmtKind::Defer { expr } | StmtKind::Expr { expr } => {
                collect_expr_captures(module, *expr, bound, false, out);
            }
            StmtKind::Return { expr: Some(e) } => {
                collect_expr_captures(module, *e, bound, false, out);
            }
            StmtKind::Assign { target, value, .. } => {
                collect_expr_captures(module, *target, bound, true, out);
                collect_expr_captures(module, *value, bound, false, out);
            }
            StmtKind::For { pat, iter, body } => {
                collect_expr_captures(module, *iter, bound, false, out);
                let mut locals = Vec::new();
                collect_pat_locals(module, *pat, &mut locals);
                bound.extend(locals);
                collect_free_captures(module, body, None, bound, out);
            }
            StmtKind::While { cond, body } => {
                collect_expr_captures(module, *cond, bound, false, out);
                collect_free_captures(module, body, None, bound, out);
            }
            StmtKind::Return { expr: None } | StmtKind::Break | StmtKind::Continue => {}
        }
    }
    if let Some(e) = tail {
        collect_expr_captures(module, e, bound, false, out);
    }
}

fn collect_expr_captures(
    module: &HirModule,
    id: ExprId,
    bound: &mut FxHashSet<LocalId>,
    mutated: bool,
    out: &mut Vec<(LocalId, kolv_span::Span, bool)>,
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
        ExprKind::Unary { expr: inner, .. } | ExprKind::Try(inner) => {
            collect_expr_captures(module, *inner, bound, mutated, out);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_captures(module, *lhs, bound, false, out);
            collect_expr_captures(module, *rhs, bound, false, out);
        }
        ExprKind::Range { start, end, .. } => {
            if let Some(s) = start {
                collect_expr_captures(module, *s, bound, false, out);
            }
            if let Some(e) = end {
                collect_expr_captures(module, *e, bound, false, out);
            }
        }
        ExprKind::Field { base, .. } => {
            collect_expr_captures(module, *base, bound, mutated, out);
        }
        ExprKind::Index { base, args } => {
            collect_expr_captures(module, *base, bound, mutated, out);
            for &a in args {
                collect_expr_captures(module, a, bound, false, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for &e in es {
                collect_expr_captures(module, e, bound, false, out);
            }
        }
        ExprKind::Call { callee, args } => {
            if let ExprKind::Field { base, name } = &module.expr(*callee).kind
                && matches!(
                    name.as_str(),
                    "push" | "pop" | "insert" | "remove" | "entry" | "clear"
                )
            {
                collect_expr_captures(module, *base, bound, true, out);
            } else {
                collect_expr_captures(module, *callee, bound, false, out);
            }
            for a in args {
                collect_expr_captures(module, a.expr, bound, a.explicit_inout, out);
            }
        }
        ExprKind::Closure {
            params,
            body_stmts,
            body_expr,
        } => {
            let mut sub_bound = bound.clone();
            for p in params {
                sub_bound.insert(p.local);
            }
            collect_free_captures(module, body_stmts, *body_expr, &mut sub_bound, out);
        }
        ExprKind::If {
            cond,
            then_stmts,
            elifs,
            else_stmts,
        } => {
            collect_expr_captures(module, *cond, bound, false, out);
            collect_free_captures(module, then_stmts, None, bound, out);
            for (ec, eblk) in elifs {
                collect_expr_captures(module, *ec, bound, false, out);
                collect_free_captures(module, eblk, None, bound, out);
            }
            if let Some(eb) = else_stmts {
                collect_free_captures(module, eb, None, bound, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_expr_captures(module, *scrutinee, bound, false, out);
            for arm in arms {
                let mut locals = Vec::new();
                collect_pat_locals(module, arm.pat, &mut locals);
                let mut sub = bound.clone();
                sub.extend(locals);
                collect_free_captures(module, &arm.body_stmts, arm.body_expr, &mut sub, out);
            }
        }
        ExprKind::Literal { .. } | ExprKind::Path { .. } | ExprKind::Error => {}
    }
}

fn collect_pat_locals(module: &HirModule, pat_id: kolv_hir::PatId, out: &mut Vec<LocalId>) {
    match &module.pat(pat_id).kind {
        PatKind::Bind { local, .. } => out.push(*local),
        PatKind::Constructor { args, .. } | PatKind::Tuple(args) => {
            for &a in args {
                collect_pat_locals(module, a, out);
            }
        }
        _ => {}
    }
}
