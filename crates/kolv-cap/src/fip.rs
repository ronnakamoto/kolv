//! Static `@fip` ("Fully In-Place") linear reuse-credit verifier.

use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_hir::{ExprId, ExprKind, HirFn, HirModule, LocalId, PatKind, StmtId, StmtKind};
use kolv_syntax::PassMode;
use kolv_types::{Ty, TypecheckResult};
use rustc_hash::FxHashMap;

use crate::summary::FipReuseSite;

#[derive(Debug)]
pub struct FipCheckOut {
    pub verified: bool,
    pub reuse_sites: Vec<FipReuseSite>,
}

/// Verifies every `@fip`-annotated function performs zero net fresh heap allocations.
pub fn verify_fip_functions(
    module: &HirModule,
    types: &TypecheckResult,
    diagnostics: &mut Vec<Diagnostic>,
) -> FxHashMap<String, FipCheckOut> {
    let mut out = FxHashMap::default();
    for func in &module.functions {
        if !func.is_fip {
            out.insert(
                func.name.clone(),
                FipCheckOut {
                    verified: false,
                    reuse_sites: Vec::new(),
                },
            );
            continue;
        }
        let res = verify_single_fip(module, types, func, diagnostics);
        out.insert(func.name.clone(), res);
    }
    out
}

fn verify_single_fip(
    module: &HirModule,
    types: &TypecheckResult,
    func: &HirFn,
    diagnostics: &mut Vec<Diagnostic>,
) -> FipCheckOut {
    let Some(body) = &func.body else {
        return FipCheckOut {
            verified: false,
            reuse_sites: Vec::new(),
        };
    };

    let mut reuse_sites = Vec::new();
    let initial_credits = 0usize;
    let err_before = diagnostics.len();

    verify_stmts(
        module,
        types,
        body,
        initial_credits,
        &FxHashMap::default(),
        &mut reuse_sites,
        diagnostics,
    );

    FipCheckOut {
        verified: diagnostics.len() == err_before,
        reuse_sites,
    }
}

fn verify_stmts(
    module: &HirModule,
    types: &TypecheckResult,
    stmts: &[StmtId],
    credits: usize,
    extra_aliases: &FxHashMap<LocalId, (kolv_span::Span, kolv_span::Span)>,
    reuse_sites: &mut Vec<FipReuseSite>,
    diagnostics: &mut Vec<Diagnostic>,
) -> usize {
    let mut cur_credits = credits;
    let mut aliases = extra_aliases.clone();

    for &sid in stmts {
        let stmt_span = module.stmt(sid).span;
        match &module.stmt(sid).kind {
            StmtKind::Let { pat, init, .. } => {
                cur_credits = verify_expr(
                    module,
                    types,
                    *init,
                    cur_credits,
                    &aliases,
                    reuse_sites,
                    diagnostics,
                );
                // Binding an un-taken variable creates a retaining alias unless unboxed.
                if let ExprKind::Path {
                    local: Some(src_lid),
                    ..
                } = &module.expr(*init).kind
                {
                    let is_scalar = types
                        .local_types
                        .get(src_lid.0 as usize)
                        .is_some_and(|ty| is_unboxed_or_pod(ty, &types.repr_c_structs));
                    if !is_scalar && let PatKind::Bind { .. } = module.pat(*pat).kind {
                        aliases.insert(*src_lid, (module.expr(*init).span, stmt_span));
                    }
                }
            }
            StmtKind::Return { expr: Some(e) }
            | StmtKind::Expr { expr: e }
            | StmtKind::Assign { value: e, .. }
            | StmtKind::Defer { expr: e } => {
                cur_credits = verify_expr(
                    module,
                    types,
                    *e,
                    cur_credits,
                    &aliases,
                    reuse_sites,
                    diagnostics,
                );
            }
            StmtKind::With {
                init: head, body, ..
            }
            | StmtKind::For {
                iter: head, body, ..
            }
            | StmtKind::While { cond: head, body } => {
                cur_credits = verify_expr(
                    module,
                    types,
                    *head,
                    cur_credits,
                    &aliases,
                    reuse_sites,
                    diagnostics,
                );
                cur_credits = verify_stmts(
                    module,
                    types,
                    body,
                    cur_credits,
                    &aliases,
                    reuse_sites,
                    diagnostics,
                );
            }
            StmtKind::Return { expr: None } | StmtKind::Break | StmtKind::Continue => {}
        }
    }
    cur_credits
}

fn verify_expr(
    module: &HirModule,
    types: &TypecheckResult,
    id: ExprId,
    credits: usize,
    aliases: &FxHashMap<LocalId, (kolv_span::Span, kolv_span::Span)>,
    reuse_sites: &mut Vec<FipReuseSite>,
    diagnostics: &mut Vec<Diagnostic>,
) -> usize {
    let expr = module.expr(id);
    match &expr.kind {
        ExprKind::Match { scrutinee, arms } => verify_match(
            module,
            types,
            expr.span,
            *scrutinee,
            arms,
            credits,
            aliases,
            reuse_sites,
            diagnostics,
        ),
        ExprKind::Call { callee, args } => verify_call(
            module,
            types,
            id,
            expr.span,
            *callee,
            args,
            credits,
            aliases,
            reuse_sites,
            diagnostics,
        ),
        ExprKind::List(elems) if !elems.is_empty() => {
            diagnostics.push(
                Diagnostic::error(
                    codes::E0501_FIP_ALLOCATION,
                    "`@fip` function cannot allocate a new list literal",
                )
                .with_primary_label(expr.span, "heap allocation inside `@fip`")
                .with_concept(ConceptTag::FipAllocation),
            );
            credits
        }
        ExprKind::Unary { expr: inner, .. } | ExprKind::Try(inner) => verify_expr(
            module,
            types,
            *inner,
            credits,
            aliases,
            reuse_sites,
            diagnostics,
        ),
        ExprKind::Binary { lhs, rhs, .. } => {
            let c = verify_expr(
                module,
                types,
                *lhs,
                credits,
                aliases,
                reuse_sites,
                diagnostics,
            );
            verify_expr(module, types, *rhs, c, aliases, reuse_sites, diagnostics)
        }
        ExprKind::If {
            cond,
            then_stmts,
            elifs,
            else_stmts,
        } => {
            let c = verify_expr(
                module,
                types,
                *cond,
                credits,
                aliases,
                reuse_sites,
                diagnostics,
            );
            let _ = verify_stmts(
                module,
                types,
                then_stmts,
                c,
                aliases,
                reuse_sites,
                diagnostics,
            );
            for (ec, eblk) in elifs {
                let c2 = verify_expr(module, types, *ec, c, aliases, reuse_sites, diagnostics);
                let _ = verify_stmts(module, types, eblk, c2, aliases, reuse_sites, diagnostics);
            }
            if let Some(eb) = else_stmts {
                let _ = verify_stmts(module, types, eb, c, aliases, reuse_sites, diagnostics);
            }
            c
        }
        _ => credits,
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_match(
    module: &HirModule,
    types: &TypecheckResult,
    span: kolv_span::Span,
    scrutinee: ExprId,
    arms: &[kolv_hir::MatchArm],
    credits: usize,
    aliases: &FxHashMap<LocalId, (kolv_span::Span, kolv_span::Span)>,
    reuse_sites: &mut Vec<FipReuseSite>,
    diagnostics: &mut Vec<Diagnostic>,
) -> usize {
    let scrut_local = match &module.expr(scrutinee).kind {
        ExprKind::Path { local, .. } => *local,
        _ => None,
    };
    let is_unique_take = scrut_local.is_some_and(|lid| {
        module.local(lid).param_mode == Some(PassMode::Take) && !aliases.contains_key(&lid)
    });

    if let Some(lid) = scrut_local
        && let Some((alias_span, alias_stmt_span)) = aliases.get(&lid)
    {
        diagnostics.push(
            Diagnostic::error(
                codes::E0501_FIP_ALLOCATION,
                format!(
                    "`@fip` cannot reuse `{}` because an alias retains a reference",
                    module.local(lid).name
                ),
            )
            .with_primary_label(span, "cannot obtain unique reuse token here")
            .with_secondary_label(*alias_span, "retaining alias created here")
            .with_help("remove the retaining alias or pass ownership with `take` so Perceus can reuse the allocation in place")
            .with_concept(ConceptTag::FipAllocation)
            .with_fixit(FixIt {
                title: "remove retaining alias binding".to_owned(),
                edits: vec![TextEdit {
                    span: *alias_stmt_span,
                    replacement: String::new(),
                }],
                applicability: Applicability::MaybeIncorrect,
            }),
        );
    }

    for arm in arms {
        let arm_credits =
            if is_unique_take && matches!(module.pat(arm.pat).kind, PatKind::Constructor { .. }) {
                credits + 1
            } else {
                credits
            };
        let after_stmts = verify_stmts(
            module,
            types,
            &arm.body_stmts,
            arm_credits,
            aliases,
            reuse_sites,
            diagnostics,
        );
        if let Some(be) = arm.body_expr {
            let _ = verify_expr(
                module,
                types,
                be,
                after_stmts,
                aliases,
                reuse_sites,
                diagnostics,
            );
        }
    }
    credits
}

#[allow(clippy::too_many_arguments)]
fn verify_call(
    module: &HirModule,
    types: &TypecheckResult,
    id: ExprId,
    span: kolv_span::Span,
    callee: ExprId,
    args: &[kolv_hir::CallArg],
    mut credits: usize,
    aliases: &FxHashMap<LocalId, (kolv_span::Span, kolv_span::Span)>,
    reuse_sites: &mut Vec<FipReuseSite>,
    diagnostics: &mut Vec<Diagnostic>,
) -> usize {
    for a in args {
        credits = verify_expr(
            module,
            types,
            a.expr,
            credits,
            aliases,
            reuse_sites,
            diagnostics,
        );
    }
    if let ExprKind::Path { name, local: None } = &module.expr(callee).kind {
        if types.repr_c_structs.contains(name) {
            return credits;
        }
        let is_enum_ctor = types.enum_ctors.contains(name);
        if is_enum_ctor {
            if credits > 0 {
                credits -= 1;
                reuse_sites.push(FipReuseSite {
                    ctor_name: name.clone(),
                    expr: id,
                    span,
                });
            } else {
                diagnostics.push(
                    Diagnostic::error(
                        codes::E0501_FIP_ALLOCATION,
                        format!(
                            "`@fip` function allocates fresh `{name}` without a matching reuse credit"
                        ),
                    )
                    .with_primary_label(
                        span,
                        "heap allocation disallowed in `@fip` without unique `take` reuse",
                    )
                    .with_note(
                        "destructure a unique `take` input via `match` so Perceus can reuse its heap frame",
                    )
                    .with_concept(ConceptTag::FipAllocation),
                );
            }
        } else if let Some(sig) = types.fn_sigs.get(name)
            && !sig.is_fip
            && sig.ret != Ty::Unit
            && !is_unboxed_or_pod(&sig.ret, &types.repr_c_structs)
            && !matches!(name.as_str(), "todo")
        {
            diagnostics.push(
                Diagnostic::error(
                    codes::E0501_FIP_ALLOCATION,
                    format!("`@fip` function cannot call non-`@fip` allocating function `{name}`"),
                )
                .with_primary_label(span, "callee is not `@fip`-verified")
                .with_concept(ConceptTag::FipAllocation),
            );
        }
    } else if let ExprKind::Field { name, .. } = &module.expr(callee).kind
        && matches!(name.as_str(), "new" | "insert")
    {
        diagnostics.push(
            Diagnostic::error(
                codes::E0501_FIP_ALLOCATION,
                format!("`@fip` function cannot invoke heap-allocating `.{name}()`"),
            )
            .with_primary_label(span, "fresh heap allocation inside `@fip`")
            .with_concept(ConceptTag::FipAllocation),
        );
    }
    credits
}

fn is_unboxed_or_pod(ty: &Ty, repr_c: &rustc_hash::FxHashSet<String>) -> bool {
    ty.is_unboxed_scalar() || matches!(ty, Ty::Named { name, .. } if repr_c.contains(name))
}
