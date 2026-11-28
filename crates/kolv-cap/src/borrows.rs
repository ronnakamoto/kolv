//! Second-class borrow escape check, Tree-Borrows exclusivity, and `take` move tracking.

use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_hir::{
    ExprId, ExprKind, HirFn, HirModule, LocalId, PatKind, StmtId, StmtKind, TypeExpr, UnaryOp,
};
use kolv_span::Span;
use kolv_syntax::PassMode;
use kolv_types::TypecheckResult;
use rustc_hash::FxHashMap;

use crate::place::{DisjointIndexCheck, Disjointness, Place, compare_places, extract_place};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoveState {
    Live,
    Moved(Span),
}

#[derive(Debug)]
pub struct BorrowCheckOut {
    pub disjoint_checks: Vec<DisjointIndexCheck>,
    pub verified_arena_views: Vec<ExprId>,
}

/// Checks second-class borrow non-escape, call-site exclusivity, `take` moves, and arena views.
pub fn check_borrows(
    module: &HirModule,
    types: &TypecheckResult,
    diagnostics: &mut Vec<Diagnostic>,
) -> FxHashMap<String, BorrowCheckOut> {
    // 1. Structural check: `in`/`inout` cannot appear in struct fields, enum payloads, or fn return types.
    for st in &module.structs {
        for field in &st.fields {
            reject_mode_in_storage(&field.ty, "struct field", diagnostics);
        }
    }
    for en in &module.enums {
        for var in &en.variants {
            for fty in &var.fields {
                reject_mode_in_storage(fty, "enum variant", diagnostics);
            }
        }
    }
    for func in &module.functions {
        if let Some(ret) = &func.ret_ty {
            reject_mode_in_storage(ret, "function return type", diagnostics);
        }
    }

    // 2. Per-function flow check.
    let mut results = FxHashMap::default();
    for func in &module.functions {
        let mut checker = FnBorrowChecker {
            module,
            types,
            diagnostics,
            states: FxHashMap::default(),
            disjoint_checks: Vec::new(),
            verified_arena_views: Vec::new(),
        };
        checker.check_fn(func);
        results.insert(
            func.name.clone(),
            BorrowCheckOut {
                disjoint_checks: checker.disjoint_checks,
                verified_arena_views: checker.verified_arena_views,
            },
        );
    }
    results
}

fn reject_mode_in_storage(ty: &TypeExpr, ctx: &str, diagnostics: &mut Vec<Diagnostic>) {
    match ty {
        TypeExpr::Mode { mode, inner, span } if matches!(mode, PassMode::In | PassMode::Inout) => {
            let prefix_span = kolv_span::Span::new(span.file, span.start.0, inner.span().start.0);
            diagnostics.push(
                Diagnostic::error(
                    codes::E0303_ESCAPING_BORROW,
                    format!("second-class `{mode:?}` borrow cannot appear in {ctx}"),
                )
                .with_primary_label(
                    *span,
                    "borrows are second-class and cannot escape call scopes",
                )
                .with_note("second-class borrows (`in`/`inout`) only live for one call scope; return an owned value, move with `take`, or store an `Id[T]` handle")
                .with_concept(ConceptTag::BorrowMode)
                .with_fixit(FixIt {
                    title: "return/store owned value instead of second-class borrow".to_owned(),
                    edits: vec![TextEdit {
                        span: prefix_span,
                        replacement: String::new(),
                    }],
                    applicability: Applicability::MachineApplicable,
                }),
            );
        }
        TypeExpr::Named { args, .. } => {
            for a in args {
                reject_mode_in_storage(a, ctx, diagnostics);
            }
        }
        TypeExpr::Tuple { elems, .. } => {
            for e in elems {
                reject_mode_in_storage(e, ctx, diagnostics);
            }
        }
        _ => {}
    }
}

struct FnBorrowChecker<'a> {
    module: &'a HirModule,
    types: &'a TypecheckResult,
    diagnostics: &'a mut Vec<Diagnostic>,
    states: FxHashMap<LocalId, MoveState>,
    disjoint_checks: Vec<DisjointIndexCheck>,
    verified_arena_views: Vec<ExprId>,
}

impl FnBorrowChecker<'_> {
    fn check_fn(&mut self, func: &HirFn) {
        for p in &func.params {
            self.states.insert(p.local, MoveState::Live);
        }
        if let Some(body) = &func.body {
            self.check_stmts(body);
        }
    }

    fn check_stmts(&mut self, stmts: &[StmtId]) {
        for &sid in stmts {
            self.check_stmt(sid);
        }
    }

    fn check_stmt(&mut self, sid: StmtId) {
        let stmt = self.module.stmt(sid).clone();
        match stmt.kind {
            StmtKind::Let { pat, init, .. } => {
                self.check_expr(init);
                self.mark_pat_live(pat);
            }
            StmtKind::With { pat, init, body } => {
                self.check_expr(init);
                self.mark_pat_live(pat);
                self.check_stmts(&body);
            }
            StmtKind::Defer { expr } | StmtKind::Expr { expr } => self.check_expr(expr),
            StmtKind::Return { expr } => {
                if let Some(e) = expr {
                    self.check_expr(e);
                }
            }
            StmtKind::Break | StmtKind::Continue => {}
            StmtKind::For { pat, iter, body } => {
                self.check_expr(iter);
                self.mark_pat_live(pat);
                self.check_stmts(&body);
            }
            StmtKind::While { cond, body } => {
                self.check_expr(cond);
                self.check_stmts(&body);
            }
            StmtKind::Assign { target, value, .. } => {
                self.check_expr(value);
                if let Some(p) = extract_place(self.module, target)
                    && p.projs.is_empty()
                {
                    // Direct re-assignment restores a moved variable to Live.
                    self.states.insert(p.root, MoveState::Live);
                } else {
                    self.check_expr(target);
                }
            }
        }
    }

    fn check_expr(&mut self, id: ExprId) {
        let expr = self.module.expr(id).clone();
        match expr.kind {
            ExprKind::Path {
                name,
                local: Some(lid),
            } => {
                if let Some(MoveState::Moved(moved_span)) = self.states.get(&lid).copied() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0304_USE_AFTER_TAKE,
                            format!("use of moved value `{name}` after `take`"),
                        )
                        .with_primary_label(expr.span, "value used after ownership was moved")
                        .with_secondary_label(moved_span, "ownership moved out here")
                        .with_help(
                            "borrow the value with `in` or copy by value instead of moving ownership with `take`",
                        )
                        .with_concept(ConceptTag::BorrowMode)
                        .with_fixit(FixIt {
                            title: format!("remove `take` move on `{name}` to pass by borrow/copy"),
                            edits: vec![TextEdit {
                                span: moved_span,
                                replacement: name.clone(),
                            }],
                            applicability: Applicability::MaybeIncorrect,
                        }),
                    );
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Take,
                expr: inner,
            } => {
                self.check_expr(inner);
                if let Some(p) = extract_place(self.module, inner)
                    && p.projs.is_empty()
                {
                    self.consume_local(p.root, expr.span);
                }
            }
            ExprKind::Unary { expr: inner, .. } | ExprKind::Try(inner) => self.check_expr(inner),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.check_expr(lhs);
                self.check_expr(rhs);
            }
            ExprKind::Range { start, end, .. } => {
                if let Some(s) = start {
                    self.check_expr(s);
                }
                if let Some(e) = end {
                    self.check_expr(e);
                }
            }
            ExprKind::Field { base, .. } => self.check_expr(base),
            ExprKind::Index { base, args } => {
                self.check_expr(base);
                for a in args {
                    self.check_expr(a);
                }
            }
            ExprKind::Tuple(elems) | ExprKind::List(elems) => {
                for e in elems {
                    self.check_expr(e);
                }
            }
            ExprKind::Call { callee, args } => {
                self.check_call(id, callee, &args, expr.span);
            }
            ExprKind::Closure {
                params,
                body_stmts,
                body_expr,
            } => {
                for p in params {
                    self.states.insert(p.local, MoveState::Live);
                }
                self.check_stmts(&body_stmts);
                if let Some(be) = body_expr {
                    self.check_expr(be);
                }
            }
            ExprKind::If {
                cond,
                then_stmts,
                elifs,
                else_stmts,
            } => self.check_if(cond, &then_stmts, &elifs, else_stmts.as_deref()),
            ExprKind::Match { scrutinee, arms } => self.check_match(scrutinee, &arms),
            ExprKind::Literal { .. } | ExprKind::Path { .. } | ExprKind::Error => {}
        }
    }

    fn check_if(
        &mut self,
        cond: ExprId,
        then_stmts: &[StmtId],
        elifs: &[(ExprId, Vec<StmtId>)],
        else_stmts: Option<&[StmtId]>,
    ) {
        self.check_expr(cond);
        let base = self.states.clone();
        self.check_stmts(then_stmts);
        let mut joined = self.states.clone();

        for (ec, eblk) in elifs {
            self.states.clone_from(&base);
            self.check_expr(*ec);
            self.check_stmts(eblk);
            merge_move_states(&mut joined, &self.states);
        }
        if let Some(eb) = else_stmts {
            self.states = base;
            self.check_stmts(eb);
            merge_move_states(&mut joined, &self.states);
        } else {
            merge_move_states(&mut joined, &base);
        }
        self.states = joined;
    }

    fn check_match(&mut self, scrutinee: ExprId, arms: &[kolv_hir::MatchArm]) {
        // Destructuring a `take` parameter consumes the outer handle cleanly via match arm bindings.
        let is_take_scrut = matches!(
            &self.module.expr(scrutinee).kind,
            ExprKind::Path { local: Some(lid), .. }
                if self.module.local(*lid).param_mode == Some(PassMode::Take)
        );
        self.check_expr(scrutinee);
        let base = self.states.clone();
        let mut joined = self.states.clone();
        for (i, arm) in arms.iter().enumerate() {
            self.states.clone_from(&base);
            self.mark_pat_live(arm.pat);
            self.check_stmts(&arm.body_stmts);
            if let Some(be) = arm.body_expr {
                self.check_expr(be);
            }
            if i == 0 {
                joined.clone_from(&self.states);
            } else {
                merge_move_states(&mut joined, &self.states);
            }
        }
        let _ = is_take_scrut;
        self.states = joined;
    }

    fn check_call(
        &mut self,
        call_id: ExprId,
        callee: ExprId,
        args: &[kolv_hir::CallArg],
        span: Span,
    ) {
        // Track verified `arena.view` / `arena.for_each` calls.
        if let ExprKind::Field { base, name } = &self.module.expr(callee).kind
            && matches!(name.as_str(), "view" | "for_each")
            && matches!(
                self.types.expr_types.get(base.0 as usize),
                Some(kolv_types::Ty::Named { name: tname, .. }) if tname == "Arena"
            )
        {
            self.verified_arena_views.push(call_id);
        }

        self.check_expr(callee);
        for arg in args {
            self.check_expr(arg.expr);
        }

        let modes = self.resolve_param_modes(callee);
        let param_map = self.types.call_arg_params.get(&call_id);
        let mut arg_places: Vec<(PassMode, Place, Span)> = Vec::new();

        for (idx, arg) in args.iter().enumerate() {
            let pidx = param_map.and_then(|m| m.get(idx).copied()).unwrap_or(idx);
            let mode = modes.get(pidx).copied().unwrap_or(PassMode::In);
            let arg_span = self.module.expr(arg.expr).span;
            if mode == PassMode::Inout
                && let Some(place) = extract_place(self.module, arg.expr)
            {
                let info = self.module.local(place.root);
                if !info.is_mut {
                    let mut diag = Diagnostic::error(
                        codes::E0302_MISSING_INOUT,
                        format!("cannot pass immutable binding `{}` as `inout`", info.name),
                    )
                    .with_primary_label(
                        arg_span,
                        "`inout` argument must be mutable (`var` or `inout`)",
                    )
                    .with_concept(ConceptTag::BorrowMode);
                    if let Some(kw_span) = info.decl_kw_span {
                        let fix = if info.is_param {
                            FixIt {
                                title: format!("change parameter `{}` to `inout`", info.name),
                                edits: vec![TextEdit {
                                    span: kw_span,
                                    replacement: if kw_span.is_empty() {
                                        "inout ".to_owned()
                                    } else {
                                        "inout".to_owned()
                                    },
                                }],
                                applicability: Applicability::MachineApplicable,
                            }
                        } else {
                            FixIt {
                                title: format!("make `{}` mutable (`var`)", info.name),
                                edits: vec![TextEdit {
                                    span: kw_span,
                                    replacement: "var".to_owned(),
                                }],
                                applicability: Applicability::MachineApplicable,
                            }
                        };
                        diag = diag.with_fixit(fix);
                    }
                    self.diagnostics.push(diag);
                }
            }
            if mode == PassMode::Take
                && !matches!(
                    self.module.expr(arg.expr).kind,
                    ExprKind::Unary {
                        op: UnaryOp::Take,
                        ..
                    }
                )
                && let Some(place) = extract_place(self.module, arg.expr)
                && place.projs.is_empty()
            {
                let is_unboxed = self
                    .types
                    .local_types
                    .get(place.root.0 as usize)
                    .is_some_and(|ty| is_unboxed_or_pod(ty, &self.types.repr_c_structs));
                if !is_unboxed {
                    self.consume_local(place.root, arg_span);
                }
            }
            if let Some(place) = extract_place(self.module, arg.expr) {
                arg_places.push((mode, place, arg_span));
            }
        }

        self.check_pairwise_exclusivity(&arg_places, span);
    }

    fn check_pairwise_exclusivity(&mut self, arg_places: &[(PassMode, Place, Span)], span: Span) {
        // Pairwise Tree-Borrows exclusivity check across arguments of the same call.
        for i in 0..arg_places.len() {
            for j in (i + 1)..arg_places.len() {
                let (m1, p1, s1) = &arg_places[i];
                let (m2, p2, s2) = &arg_places[j];
                if *m1 != PassMode::Inout && *m2 != PassMode::Inout {
                    continue;
                }
                match compare_places(self.module, p1, p2) {
                    Disjointness::Disjoint => {}
                    Disjointness::DynamicIndexCheck { root, idx_a, idx_b } => {
                        self.disjoint_checks.push(DisjointIndexCheck {
                            root,
                            idx_a,
                            idx_b,
                            span,
                        });
                    }
                    Disjointness::Overlapping => {
                        let root_name = &self.module.local(p1.root).name;
                        self.diagnostics.push(
                            Diagnostic::error(
                                codes::E0305_OVERLAPPING_BORROW,
                                format!(
                                    "cannot mutably borrow `{root_name}` multiple times in one call"
                                ),
                            )
                            .with_primary_label(*s2, "second overlapping borrow")
                            .with_secondary_label(*s1, "first borrow here")
                            .with_concept(ConceptTag::BorrowMode),
                        );
                    }
                }
            }
        }
    }

    fn resolve_param_modes(&self, callee: ExprId) -> Vec<PassMode> {
        match &self.module.expr(callee).kind {
            ExprKind::Path { name, local: None } => {
                if let Some(sig) = self.types.fn_sigs.get(name) {
                    return sig.params.iter().map(|(_, m, _)| *m).collect();
                }
            }
            ExprKind::Field { base, name } => {
                if let Some(kolv_types::Ty::Named {
                    name: self_name, ..
                }) = self.types.expr_types.get(base.0 as usize)
                    && let Some(sig) = self
                        .types
                        .impl_methods
                        .get(&(self_name.clone(), name.clone()))
                {
                    return sig.params.iter().skip(1).map(|(_, m, _)| *m).collect();
                }
            }
            _ => {}
        }
        if let Some(kolv_types::Ty::Fn { params, .. }) =
            self.types.expr_types.get(callee.0 as usize)
        {
            return params.iter().map(|(m, _)| *m).collect();
        }
        Vec::new()
    }

    fn consume_local(&mut self, lid: LocalId, span: Span) {
        if let Some(MoveState::Moved(prev)) = self.states.get(&lid).copied() {
            let name = &self.module.local(lid).name;
            self.diagnostics.push(
                Diagnostic::error(
                    codes::E0304_USE_AFTER_TAKE,
                    format!("cannot `take` `{name}`: value was already moved"),
                )
                .with_primary_label(span, "second `take` move here")
                .with_secondary_label(prev, "previously moved here")
                .with_concept(ConceptTag::BorrowMode),
            );
        } else {
            self.states.insert(lid, MoveState::Moved(span));
        }
    }

    fn mark_pat_live(&mut self, pat_id: kolv_hir::PatId) {
        match &self.module.pat(pat_id).kind {
            PatKind::Bind { local, .. } => {
                self.states.insert(*local, MoveState::Live);
            }
            PatKind::Constructor { args, .. } | PatKind::Tuple(args) => {
                for &a in args {
                    self.mark_pat_live(a);
                }
            }
            _ => {}
        }
    }
}

fn merge_move_states(
    acc: &mut FxHashMap<LocalId, MoveState>,
    branch: &FxHashMap<LocalId, MoveState>,
) {
    for (lid, bstate) in branch {
        if let MoveState::Moved(span) = bstate {
            acc.entry(*lid)
                .and_modify(|cur| {
                    if matches!(cur, MoveState::Live) {
                        *cur = MoveState::Moved(*span);
                    }
                })
                .or_insert(MoveState::Moved(*span));
        }
    }
}

fn is_unboxed_or_pod(ty: &kolv_types::Ty, repr_c: &rustc_hash::FxHashSet<String>) -> bool {
    ty.is_unboxed_scalar()
        || matches!(ty, kolv_types::Ty::Named { name, .. } if repr_c.contains(name))
}
