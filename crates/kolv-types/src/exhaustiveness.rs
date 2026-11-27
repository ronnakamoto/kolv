//! Maranget-style pattern matrix exhaustiveness and reachability checking.

use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_hir::{HirModule, Literal, MatchArm, PatId, PatKind};
use kolv_span::Span;
use rustc_hash::FxHashMap;

use crate::ty::Ty;

/// Known ADT constructors mapped by type name.
#[derive(Debug, Default)]
pub struct EnumDefMap {
    pub enums: FxHashMap<String, Vec<VariantShape>>,
}

#[derive(Debug, Clone)]
pub struct VariantShape {
    pub name: String,
    pub arity: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Pat {
    Wild,
    Ctor { name: String, args: Vec<Pat> },
    Lit(LitKey),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LitKey {
    Bool(bool),
    Int(i64),
    Str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Witness {
    Wild,
    Ctor { name: String, args: Vec<Witness> },
    Bool(bool),
}

impl Witness {
    fn format(&self) -> String {
        match self {
            Self::Wild => "_".to_owned(),
            Self::Bool(b) => b.to_string(),
            Self::Ctor { name, args } if name == "__tuple" => {
                let parts: Vec<String> = args.iter().map(Self::format).collect();
                format!("({})", parts.join(", "))
            }
            Self::Ctor { name, args } if args.is_empty() => name.clone(),
            Self::Ctor { name, args } => {
                let parts: Vec<String> = args.iter().map(Self::format).collect();
                format!("{name}({})", parts.join(", "))
            }
        }
    }
}

/// Checks every arm of a `match` expression for reachability (`W0201`) and exhaustiveness (`E0212`).
pub fn check_match_exhaustiveness(
    module: &HirModule,
    enums: &EnumDefMap,
    scrutinee_ty: &Ty,
    arms: &[MatchArm],
    match_span: Span,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut matrix: Vec<Vec<Pat>> = Vec::new();
    let types = vec![scrutinee_ty.clone()];

    for arm in arms {
        let pat = lower_pat(module, arm.pat);
        let row = vec![pat];
        if !is_useful(&matrix, &row, &types, enums) {
            diagnostics.push(
                Diagnostic::warning(codes::W0201_UNREACHABLE_ARM, "unreachable match arm")
                    .with_primary_label(arm.span, "already covered by earlier patterns")
                    .with_concept(ConceptTag::TypeBoundary),
            );
        }
        matrix.push(row);
    }

    if let Some(missing) = find_witness(&matrix, &types, enums) {
        let rendered = missing.format();
        let insert_pos = arms.last().map_or(match_span.end, |a| a.span.end);
        diagnostics.push(
            Diagnostic::error(
                codes::E0212_NON_EXHAUSTIVE_MATCH,
                format!("non-exhaustive `match`: pattern `{rendered}` is not covered"),
            )
            .with_primary_label(match_span, format!("missing arm for `{rendered}`"))
            .with_concept(ConceptTag::TypeBoundary)
            .with_fixit(FixIt {
                title: format!("add missing arm `{rendered} => ...`"),
                edits: vec![TextEdit {
                    span: Span::empty(match_span.file, insert_pos.0),
                    replacement: format!("\n        {rendered} => todo!()"),
                }],
                applicability: Applicability::HasPlaceholders,
            }),
        );
    }
}

fn lower_pat(module: &HirModule, id: PatId) -> Pat {
    match &module.pat(id).kind {
        PatKind::Wildcard | PatKind::Bind { .. } | PatKind::Error => Pat::Wild,
        PatKind::Constructor { name, args } => Pat::Ctor {
            name: name.clone(),
            args: args.iter().map(|&a| lower_pat(module, a)).collect(),
        },
        PatKind::Tuple(elems) => Pat::Ctor {
            name: "__tuple".to_owned(),
            args: elems.iter().map(|&e| lower_pat(module, e)).collect(),
        },
        PatKind::Literal(lit) => match lit {
            Literal::Bool(b) => Pat::Lit(LitKey::Bool(*b)),
            Literal::Int(i) => Pat::Lit(LitKey::Int(*i)),
            Literal::Str | Literal::FloatBits(_) => Pat::Lit(LitKey::Str),
        },
        PatKind::Range { .. } => Pat::Lit(LitKey::Str),
    }
}

fn constructors_for(ty: &Ty, enums: &EnumDefMap) -> Option<Vec<(String, Vec<Ty>)>> {
    match ty {
        Ty::Bool => Some(vec![
            ("true".to_owned(), Vec::new()),
            ("false".to_owned(), Vec::new()),
        ]),
        Ty::Tuple(elems) => Some(vec![("__tuple".to_owned(), elems.clone())]),
        Ty::Named { name, args } => {
            if name == "Option" {
                let inner = args.first().cloned().unwrap_or(Ty::Error);
                return Some(vec![
                    ("Some".to_owned(), vec![inner]),
                    ("None".to_owned(), Vec::new()),
                ]);
            }
            if name == "Result" {
                let ok_ty = args.first().cloned().unwrap_or(Ty::Error);
                let err_ty = args.get(1).cloned().unwrap_or(Ty::Error);
                return Some(vec![
                    ("Ok".to_owned(), vec![ok_ty]),
                    ("Err".to_owned(), vec![err_ty]),
                ]);
            }
            enums.enums.get(name).map(|variants| {
                variants
                    .iter()
                    .map(|v| (v.name.clone(), vec![Ty::Int; v.arity]))
                    .collect()
            })
        }
        _ => None,
    }
}

fn is_useful(matrix: &[Vec<Pat>], row: &[Pat], types: &[Ty], enums: &EnumDefMap) -> bool {
    if row.is_empty() {
        return matrix.is_empty();
    }
    if matrix.is_empty() {
        return true;
    }

    let first_ty = &types[0];
    let rest_tys = &types[1..];
    match &row[0] {
        Pat::Ctor { name, args } => {
            let sub_tys = ctor_arg_tys(first_ty, name, args.len(), enums);
            let mut spec_matrix = Vec::new();
            for mrow in matrix {
                if let Some(expanded) = specialize_row(mrow, name, args.len()) {
                    spec_matrix.push(expanded);
                }
            }
            let mut new_row = args.clone();
            new_row.extend_from_slice(&row[1..]);
            let mut new_tys = sub_tys;
            new_tys.extend_from_slice(rest_tys);
            is_useful(&spec_matrix, &new_row, &new_tys, enums)
        }
        Pat::Lit(lit) => {
            if *first_ty == Ty::Bool
                && let LitKey::Bool(b) = lit
            {
                let cname = b.to_string();
                let mut spec_matrix = Vec::new();
                for mrow in matrix {
                    if let Some(expanded) = specialize_row(mrow, &cname, 0) {
                        spec_matrix.push(expanded);
                    }
                }
                return is_useful(&spec_matrix, &row[1..], rest_tys, enums);
            }
            let mut spec_matrix = Vec::new();
            for mrow in matrix {
                match &mrow[0] {
                    Pat::Lit(l) if l == lit => spec_matrix.push(mrow[1..].to_vec()),
                    Pat::Wild => spec_matrix.push(mrow[1..].to_vec()),
                    _ => {}
                }
            }
            is_useful(&spec_matrix, &row[1..], rest_tys, enums)
        }
        Pat::Wild => {
            if let Some(ctors) = constructors_for(first_ty, enums) {
                let mut present = Vec::new();
                for mrow in matrix {
                    match &mrow[0] {
                        Pat::Ctor { name, .. } if !present.contains(name) => {
                            present.push(name.clone());
                        }
                        Pat::Lit(LitKey::Bool(b)) => {
                            let s = b.to_string();
                            if !present.contains(&s) {
                                present.push(s);
                            }
                        }
                        _ => {}
                    }
                }
                if present.len() == ctors.len() {
                    return ctors.iter().any(|(cname, arg_tys)| {
                        let mut spec_matrix = Vec::new();
                        for mrow in matrix {
                            if let Some(expanded) = specialize_row(mrow, cname, arg_tys.len()) {
                                spec_matrix.push(expanded);
                            }
                        }
                        let mut new_row = vec![Pat::Wild; arg_tys.len()];
                        new_row.extend_from_slice(&row[1..]);
                        let mut new_tys = arg_tys.clone();
                        new_tys.extend_from_slice(rest_tys);
                        is_useful(&spec_matrix, &new_row, &new_tys, enums)
                    });
                }
            }
            let default_matrix: Vec<Vec<Pat>> = matrix
                .iter()
                .filter(|mrow| matches!(mrow[0], Pat::Wild))
                .map(|mrow| mrow[1..].to_vec())
                .collect();
            is_useful(&default_matrix, &row[1..], rest_tys, enums)
        }
    }
}

fn find_witness(matrix: &[Vec<Pat>], types: &[Ty], enums: &EnumDefMap) -> Option<Witness> {
    if types.is_empty() {
        return matrix.is_empty().then_some(Witness::Wild);
    }
    if matrix.is_empty() {
        return Some(default_witness(&types[0], enums));
    }

    let first_ty = &types[0];
    let rest_tys = &types[1..];
    if let Some(ctors) = constructors_for(first_ty, enums) {
        let mut present = Vec::new();
        for mrow in matrix {
            match &mrow[0] {
                Pat::Ctor { name, .. } if !present.contains(name) => present.push(name.clone()),
                Pat::Lit(LitKey::Bool(b)) => {
                    let s = b.to_string();
                    if !present.contains(&s) {
                        present.push(s);
                    }
                }
                _ => {}
            }
        }
        if present.len() == ctors.len() {
            for (cname, arg_tys) in ctors {
                let mut spec_matrix = Vec::new();
                for mrow in matrix {
                    if let Some(expanded) = specialize_row(mrow, &cname, arg_tys.len()) {
                        spec_matrix.push(expanded);
                    }
                }
                let mut sub_tys = arg_tys.clone();
                sub_tys.extend_from_slice(rest_tys);
                if find_witness(&spec_matrix, &sub_tys, enums).is_some() {
                    if *first_ty == Ty::Bool {
                        return Some(Witness::Bool(cname == "true"));
                    }
                    return Some(Witness::Ctor {
                        name: cname,
                        args: vec![Witness::Wild; arg_tys.len()],
                    });
                }
            }
            return None;
        }
        // Check if a wildcard row covers everything else.
        let has_wild = matrix.iter().any(|r| matches!(r[0], Pat::Wild));
        if has_wild {
            let default_matrix: Vec<Vec<Pat>> = matrix
                .iter()
                .filter(|r| matches!(r[0], Pat::Wild))
                .map(|r| r[1..].to_vec())
                .collect();
            return find_witness(&default_matrix, rest_tys, enums)
                .map(|_| default_witness(first_ty, enums));
        }
        for (cname, arg_tys) in ctors {
            if !present.contains(&cname) {
                if *first_ty == Ty::Bool {
                    return Some(Witness::Bool(cname == "true"));
                }
                return Some(Witness::Ctor {
                    name: cname,
                    args: vec![Witness::Wild; arg_tys.len()],
                });
            }
        }
        None
    } else {
        let default_matrix: Vec<Vec<Pat>> = matrix
            .iter()
            .filter(|r| matches!(r[0], Pat::Wild))
            .map(|r| r[1..].to_vec())
            .collect();
        find_witness(&default_matrix, rest_tys, enums).map(|_| Witness::Wild)
    }
}

fn default_witness(ty: &Ty, enums: &EnumDefMap) -> Witness {
    if *ty == Ty::Bool {
        return Witness::Bool(false);
    }
    if let Some(ctors) = constructors_for(ty, enums)
        && let Some((name, args)) = ctors.into_iter().next()
    {
        return Witness::Ctor {
            name,
            args: vec![Witness::Wild; args.len()],
        };
    }
    Witness::Wild
}

fn ctor_arg_tys(ty: &Ty, cname: &str, arity: usize, enums: &EnumDefMap) -> Vec<Ty> {
    if let Some(ctors) = constructors_for(ty, enums)
        && let Some((_, arg_tys)) = ctors.into_iter().find(|(n, _)| n == cname)
        && arg_tys.len() == arity
    {
        return arg_tys;
    }
    vec![Ty::Int; arity]
}

fn specialize_row(row: &[Pat], ctor: &str, arity: usize) -> Option<Vec<Pat>> {
    match &row[0] {
        Pat::Ctor { name, args } if name == ctor && args.len() == arity => {
            let mut out = args.clone();
            out.extend_from_slice(&row[1..]);
            Some(out)
        }
        Pat::Lit(LitKey::Bool(b)) if ctor == if *b { "true" } else { "false" } && arity == 0 => {
            Some(row[1..].to_vec())
        }
        Pat::Wild => {
            let mut out = vec![Pat::Wild; arity];
            out.extend_from_slice(&row[1..]);
            Some(out)
        }
        _ => None,
    }
}
