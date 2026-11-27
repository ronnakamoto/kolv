//! Access-path extraction and Tree-Borrows-style disjointness analysis.

use kolv_hir::{ExprId, ExprKind, HirModule, Literal, LocalId};
use kolv_span::Span;

/// Projection step from a root binding along fields or indices.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PlaceProj {
    Field(String),
    IndexConst(i64),
    IndexExpr(ExprId),
}

/// Canonical memory place rooted at a local binding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Place {
    pub root: LocalId,
    pub projs: Vec<PlaceProj>,
}

/// Disjointness classification between two simultaneously accessed places.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Disjointness {
    Disjoint,
    Overlapping,
    DynamicIndexCheck {
        root: LocalId,
        idx_a: ExprId,
        idx_b: ExprId,
    },
}

/// Recorded runtime disjointness assertion needed for `swap(inout a[i], inout a[j])`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DisjointIndexCheck {
    pub root: LocalId,
    pub idx_a: ExprId,
    pub idx_b: ExprId,
    pub span: Span,
}

/// Extracts a [`Place`] when `expr_id` names a local variable or projection chain off one.
pub fn extract_place(module: &HirModule, expr_id: ExprId) -> Option<Place> {
    let mut projs = Vec::new();
    let mut cur = expr_id;
    loop {
        match &module.expr(cur).kind {
            ExprKind::Path {
                local: Some(root), ..
            } => {
                projs.reverse();
                return Some(Place { root: *root, projs });
            }
            ExprKind::Unary {
                op: kolv_hir::UnaryOp::Take,
                expr,
            } => {
                cur = *expr;
            }
            ExprKind::Field { base, name } => {
                projs.push(PlaceProj::Field(name.clone()));
                cur = *base;
            }
            ExprKind::Index { base, args } => {
                if let Some(&arg0) = args.first() {
                    if let ExprKind::Literal {
                        lit: Literal::Int(n),
                        ..
                    } = &module.expr(arg0).kind
                    {
                        projs.push(PlaceProj::IndexConst(*n));
                    } else {
                        projs.push(PlaceProj::IndexExpr(arg0));
                    }
                }
                cur = *base;
            }
            _ => return None,
        }
    }
}

/// Compares two places under Tree-Borrows path disjointness rules.
pub fn compare_places(module: &HirModule, a: &Place, b: &Place) -> Disjointness {
    if a.root != b.root {
        return Disjointness::Disjoint;
    }

    let common = a.projs.len().min(b.projs.len());
    for i in 0..common {
        match (&a.projs[i], &b.projs[i]) {
            (PlaceProj::Field(fa), PlaceProj::Field(fb)) => {
                if fa != fb {
                    return Disjointness::Disjoint;
                }
            }
            (PlaceProj::IndexConst(ca), PlaceProj::IndexConst(cb)) => {
                if ca != cb {
                    return Disjointness::Disjoint;
                }
            }
            (PlaceProj::IndexExpr(ea), PlaceProj::IndexExpr(eb)) => {
                if !same_simple_place(module, *ea, *eb) {
                    return Disjointness::DynamicIndexCheck {
                        root: a.root,
                        idx_a: *ea,
                        idx_b: *eb,
                    };
                }
            }
            (PlaceProj::IndexConst(_), PlaceProj::IndexExpr(_))
            | (PlaceProj::IndexExpr(_), PlaceProj::IndexConst(_)) => {
                // Dynamic vs constant index requires runtime bounds/index guard if not statically provable.
                if let (PlaceProj::IndexExpr(e), _) | (_, PlaceProj::IndexExpr(e)) =
                    (&a.projs[i], &b.projs[i])
                {
                    return Disjointness::DynamicIndexCheck {
                        root: a.root,
                        idx_a: *e,
                        idx_b: *e,
                    };
                }
            }
            _ => return Disjointness::Overlapping,
        }
    }
    Disjointness::Overlapping
}

fn same_simple_place(module: &HirModule, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    match (&module.expr(a).kind, &module.expr(b).kind) {
        (
            ExprKind::Path {
                local: Some(la), ..
            },
            ExprKind::Path {
                local: Some(lb), ..
            },
        ) => la == lb,
        _ => false,
    }
}
