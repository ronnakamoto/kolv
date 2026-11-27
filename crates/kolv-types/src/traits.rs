//! Trait declaration validation and implementation coherence checking.

use kolv_diag::{ConceptTag, Diagnostic, codes};
use kolv_hir::{HirModule, ModuleInterface, TypeExpr};
use kolv_syntax::PassMode;
use rustc_hash::{FxHashMap, FxHashSet};

/// Verified trait signature table across the current module and its imports.
#[derive(Debug, Default, Clone)]
pub struct TraitRegistry {
    pub traits: FxHashMap<String, Vec<TraitMethodSig>>,
    pub impls: FxHashSet<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitMethodSig {
    pub name: String,
    pub params: Vec<(PassMode, String)>,
    pub ret: String,
}

pub fn check_traits_and_coherence(
    module: &HirModule,
    imports: &[&ModuleInterface],
    diagnostics: &mut Vec<Diagnostic>,
) -> TraitRegistry {
    let mut reg = TraitRegistry::default();

    for imp in imports {
        for (tr, methods) in &imp.traits {
            let sigs = methods
                .iter()
                .map(|m| TraitMethodSig {
                    name: m.name.clone(),
                    params: m
                        .params
                        .iter()
                        .map(|(n, mode, ty)| {
                            (*mode, ty.as_ref().map_or_else(|| n.clone(), type_expr_key))
                        })
                        .collect(),
                    ret: m
                        .ret_ty
                        .as_ref()
                        .map_or_else(|| "()".to_owned(), type_expr_key),
                })
                .collect();
            reg.traits.insert(tr.name.clone(), sigs);
        }
    }

    for tr in &module.traits {
        let sigs = tr
            .methods
            .iter()
            .filter_map(|fid| module.functions.get(fid.0 as usize))
            .map(|f| TraitMethodSig {
                name: f.name.clone(),
                params: f
                    .params
                    .iter()
                    .map(|p| {
                        (
                            p.mode,
                            p.ty.as_ref().map_or_else(|| p.name.clone(), type_expr_key),
                        )
                    })
                    .collect(),
                ret: f
                    .ret_ty
                    .as_ref()
                    .map_or_else(|| "()".to_owned(), type_expr_key),
            })
            .collect();
        reg.traits.insert(tr.name.clone(), sigs);
    }

    for im in &module.impls {
        verify_impl_block(module, &mut reg, im, diagnostics);
    }

    reg
}

fn verify_impl_block(
    module: &HirModule,
    reg: &mut TraitRegistry,
    im: &kolv_hir::HirImpl,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let Some(trait_ty) = &im.trait_ty else {
        return;
    };
    let trait_name = type_expr_head(trait_ty);
    let self_name = type_expr_head(&im.self_ty);

    if !reg.impls.insert((trait_name.clone(), self_name.clone())) {
        diagnostics.push(
            Diagnostic::error(
                codes::E0215_TRAIT_COHERENCE,
                format!("conflicting `impl {trait_name} for {self_name}`"),
            )
            .with_primary_label(im.span, "duplicate trait implementation")
            .with_concept(ConceptTag::TypeBoundary),
        );
        return;
    }

    let Some(req_methods) = reg.traits.get(&trait_name).cloned() else {
        diagnostics.push(
            Diagnostic::error(
                codes::E0215_TRAIT_COHERENCE,
                format!("unknown trait `{trait_name}` in `impl`"),
            )
            .with_primary_label(trait_ty.span(), "trait not found in scope")
            .with_concept(ConceptTag::TypeBoundary),
        );
        return;
    };

    let impl_methods: FxHashMap<&str, _> = im
        .methods
        .iter()
        .filter_map(|fid| module.functions.get(fid.0 as usize))
        .map(|f| (f.name.as_str(), f))
        .collect();

    for req in &req_methods {
        let Some(found) = impl_methods.get(req.name.as_str()) else {
            diagnostics.push(
                Diagnostic::error(
                    codes::E0215_TRAIT_COHERENCE,
                    format!(
                        "missing method `{}` in `impl {trait_name} for {self_name}`",
                        req.name
                    ),
                )
                .with_primary_label(im.span, format!("implement `{}` here", req.name))
                .with_concept(ConceptTag::TypeBoundary),
            );
            continue;
        };
        if found.params.len() != req.params.len() {
            diagnostics.push(
                Diagnostic::error(
                    codes::E0215_TRAIT_COHERENCE,
                    format!(
                        "method `{}` parameter count mismatch: trait requires {}, impl has {}",
                        req.name,
                        req.params.len(),
                        found.params.len()
                    ),
                )
                .with_primary_label(found.span, "signature does not match trait")
                .with_concept(ConceptTag::TypeBoundary),
            );
            continue;
        }
        for ((req_mode, _), fp) in req.params.iter().zip(found.params.iter()) {
            if *req_mode != fp.mode {
                diagnostics.push(
                    Diagnostic::error(
                        codes::E0215_TRAIT_COHERENCE,
                        format!(
                            "method `{}` parameter `{}` passing mode mismatch: expected `{req_mode:?}`, found `{:?}`",
                            req.name, fp.name, fp.mode
                        ),
                    )
                    .with_primary_label(fp.span, "passing mode must match trait")
                    .with_concept(ConceptTag::BorrowMode),
                );
            }
        }
    }
}

fn type_expr_head(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Named { path, .. } => path.last().cloned().unwrap_or_default(),
        TypeExpr::DynTrait { name, .. } => name.clone(),
        TypeExpr::Unit(_) => "()".to_owned(),
        _ => "<type>".to_owned(),
    }
}

fn type_expr_key(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Named { path, args, .. } => {
            let base = path.join(".");
            if args.is_empty() {
                base
            } else {
                let inner: Vec<String> = args.iter().map(type_expr_key).collect();
                format!("{base}[{}]", inner.join(", "))
            }
        }
        TypeExpr::Unit(_) => "()".to_owned(),
        _ => "<ty>".to_owned(),
    }
}
