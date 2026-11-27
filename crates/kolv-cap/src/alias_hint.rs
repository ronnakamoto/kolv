//! Teaching hints for value-copy vs. Python-style alias mutations (`N0301`).

use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_hir::{ExprId, ExprKind, HirFn, HirModule, LocalId, PatKind, StmtId, StmtKind, UnaryOp};
use kolv_span::Span;
use kolv_syntax::PassMode;
use kolv_types::{Ty, TypecheckResult};
use rustc_hash::FxHashMap;

#[derive(Debug, Clone, Copy)]
struct AliasCopyEntry {
    orig: LocalId,
    let_span: Span,
    copy_mutated: bool,
}

/// Emits `N0301` teaching notes when a copied variable is mutated and the untouched original is read.
pub fn check_value_copy_alias_hints(
    module: &HirModule,
    types: &TypecheckResult,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for func in &module.functions {
        check_fn_aliases(module, types, func, diagnostics);
    }
}

fn check_fn_aliases(
    module: &HirModule,
    types: &TypecheckResult,
    func: &HirFn,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let Some(body) = &func.body else {
        return;
    };
    let mut tracker = AliasTracker {
        module,
        types,
        diagnostics,
        aliases: FxHashMap::default(),
    };
    tracker.scan_stmts(body);
}

struct AliasTracker<'a> {
    module: &'a HirModule,
    types: &'a TypecheckResult,
    diagnostics: &'a mut Vec<Diagnostic>,
    aliases: FxHashMap<LocalId, AliasCopyEntry>,
}

impl AliasTracker<'_> {
    fn scan_stmts(&mut self, stmts: &[StmtId]) {
        for &sid in stmts {
            let stmt = self.module.stmt(sid);
            match &stmt.kind {
                StmtKind::Let { pat, init, .. } => {
                    self.scan_expr(*init);
                    if let PatKind::Bind {
                        local: copy_lid, ..
                    } = self.module.pat(*pat).kind
                        && let ExprKind::Path {
                            local: Some(orig_lid),
                            ..
                        } = self.module.expr(*init).kind
                        && copy_lid != orig_lid
                        && self.is_copy_tracked_ty(copy_lid)
                    {
                        self.aliases.insert(
                            copy_lid,
                            AliasCopyEntry {
                                orig: orig_lid,
                                let_span: stmt.span,
                                copy_mutated: false,
                            },
                        );
                    }
                }
                StmtKind::Assign { target, value, .. } => {
                    self.scan_expr(*value);
                    if let Some(root) = root_local_of(self.module, *target) {
                        self.mark_mutated(root);
                    }
                }
                StmtKind::With { init, body, .. }
                | StmtKind::For {
                    iter: init, body, ..
                } => {
                    self.scan_expr(*init);
                    self.scan_stmts(body);
                }
                StmtKind::While { cond, body } => {
                    self.scan_expr(*cond);
                    self.scan_stmts(body);
                }
                StmtKind::Defer { expr } | StmtKind::Expr { expr } => self.scan_expr(*expr),
                StmtKind::Return { expr: Some(e) } => self.scan_expr(*e),
                StmtKind::Return { expr: None } | StmtKind::Break | StmtKind::Continue => {}
            }
        }
    }

    fn scan_expr(&mut self, id: ExprId) {
        let expr = self.module.expr(id);
        match &expr.kind {
            ExprKind::Path {
                local: Some(lid), ..
            } => self.report_if_read_unmodified_orig(*lid, expr.span),
            ExprKind::Unary {
                op: UnaryOp::Neg | UnaryOp::Not,
                expr: inner,
            }
            | ExprKind::Try(inner) => self.scan_expr(*inner),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.scan_expr(*lhs);
                self.scan_expr(*rhs);
            }
            ExprKind::Range { start, end, .. } => {
                if let Some(s) = start {
                    self.scan_expr(*s);
                }
                if let Some(e) = end {
                    self.scan_expr(*e);
                }
            }
            ExprKind::Field { base, .. } => self.scan_expr(*base),
            ExprKind::Index { base, args } => {
                self.scan_expr(*base);
                for &a in args {
                    self.scan_expr(a);
                }
            }
            ExprKind::Tuple(es) | ExprKind::List(es) => {
                for &e in es {
                    self.scan_expr(e);
                }
            }
            ExprKind::Call { callee, args } => self.scan_call(*callee, args),
            ExprKind::If {
                cond,
                then_stmts,
                elifs,
                else_stmts,
            } => {
                self.scan_expr(*cond);
                self.scan_stmts(then_stmts);
                for (ec, eb) in elifs {
                    self.scan_expr(*ec);
                    self.scan_stmts(eb);
                }
                if let Some(eb) = else_stmts {
                    self.scan_stmts(eb);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.scan_expr(*scrutinee);
                for arm in arms {
                    self.scan_stmts(&arm.body_stmts);
                    if let Some(be) = arm.body_expr {
                        self.scan_expr(be);
                    }
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Take, ..
            }
            | ExprKind::Closure { .. }
            | ExprKind::Literal { .. }
            | ExprKind::Path { .. }
            | ExprKind::Error => {}
        }
    }

    fn scan_call(&mut self, callee: ExprId, args: &[kolv_hir::CallArg]) {
        if let ExprKind::Field { base, name } = &self.module.expr(callee).kind {
            if is_mutating_method(name) {
                if let Some(root) = root_local_of(self.module, *base) {
                    self.mark_mutated(root);
                }
            } else {
                self.scan_expr(*base);
            }
            for a in args {
                self.scan_expr(a.expr);
            }
            return;
        }

        let modes = self.resolve_param_modes(callee);
        for (idx, a) in args.iter().enumerate() {
            if modes.get(idx).copied() == Some(PassMode::Inout) {
                if let Some(root) = root_local_of(self.module, a.expr) {
                    self.mark_mutated(root);
                }
            } else {
                self.scan_expr(a.expr);
            }
        }
    }

    fn resolve_param_modes(&self, callee: ExprId) -> Vec<PassMode> {
        if let ExprKind::Path { name, local: None } = &self.module.expr(callee).kind
            && let Some(sig) = self.types.fn_sigs.get(name)
        {
            return sig.params.iter().map(|(_, m, _)| *m).collect();
        }
        if let Some(Ty::Fn { params, .. }) = self.types.expr_types.get(callee.0 as usize) {
            return params.iter().map(|(m, _)| *m).collect();
        }
        Vec::new()
    }

    fn is_copy_tracked_ty(&self, lid: LocalId) -> bool {
        let Some(ty) = self.types.local_types.get(lid.0 as usize) else {
            return false;
        };
        if ty.is_unboxed_scalar() || *ty == Ty::Error || matches!(ty, Ty::Infer(_)) {
            return false;
        }
        !matches!(
            ty,
            Ty::Named { name, .. } if matches!(name.as_str(), "Shared" | "Arena" | "Scope" | "Id")
        )
    }

    fn mark_mutated(&mut self, lid: LocalId) {
        if let Some(entry) = self.aliases.get_mut(&lid) {
            entry.copy_mutated = true;
        }
        self.aliases.retain(|_, e| e.orig != lid);
    }

    fn report_if_read_unmodified_orig(&mut self, orig_lid: LocalId, read_span: Span) {
        let found = self
            .aliases
            .iter()
            .find(|(_, entry)| entry.orig == orig_lid && entry.copy_mutated)
            .map(|(copy_lid, entry)| (*copy_lid, *entry));
        let Some((copy_lid, entry)) = found else {
            return;
        };
        self.aliases.remove(&copy_lid);
        let orig_name = &self.module.local(orig_lid).name;
        let copy_name = &self.module.local(copy_lid).name;
        self.diagnostics.push(
            Diagnostic::note(
                codes::N0301_VALUE_COPY_HINT,
                format!(
                    "`{copy_name}` is an independent value copy of `{orig_name}`; mutating `{copy_name}` does not modify `{orig_name}`"
                ),
            )
            .with_primary_label(
                read_span,
                format!("reading unmodified `{orig_name}` here"),
            )
            .with_secondary_label(
                entry.let_span,
                format!("`{copy_name}` copied `{orig_name}` by value here (no shared alias)"),
            )
            .with_help("in Kolv, bindings follow Mutable Value Semantics; mutate the original binding directly with `var`/`inout` or read the updated copy")
            .with_concept(ConceptTag::ValueSemanticsAlias)
            .with_fixit(FixIt {
                title: format!("read mutated copy `{copy_name}` instead of `{orig_name}`"),
                edits: vec![TextEdit {
                    span: read_span,
                    replacement: copy_name.clone(),
                }],
                applicability: Applicability::MaybeIncorrect,
            }),
        );
    }
}

fn root_local_of(module: &HirModule, id: ExprId) -> Option<LocalId> {
    match &module.expr(id).kind {
        ExprKind::Path { local, .. } => *local,
        ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => root_local_of(module, *base),
        _ => None,
    }
}

fn is_mutating_method(name: &str) -> bool {
    matches!(
        name,
        "push" | "pop" | "insert" | "remove" | "entry" | "clear" | "sort" | "write_all" | "flush"
    )
}
