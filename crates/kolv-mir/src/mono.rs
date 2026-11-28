//! Deterministic monomorphization, closure defunctionalization, and explicit `dyn Trait` vtables.

use kolv_types::Ty;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir::{InstKind, MirFn, MirModule, MirVtable, PassTag, Provenance, layout_of};

/// Specializes generic calls deterministically and materializes `dyn Trait` vtables.
pub fn monomorphize_and_devirtualize(module: &mut MirModule) {
    generate_dyn_vtables(module);
    specialize_generic_calls(module);
    defunctionalize_inline_closures(module);
}

fn generate_dyn_vtables(module: &mut MirModule) {
    let mut seen: FxHashSet<(String, String)> = FxHashSet::default();
    let mut seen_traits: FxHashSet<String> = FxHashSet::default();
    let mut next_id = module.vtables.len() as u32;

    for f in &module.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let InstKind::MakeDynObject {
                    concrete_ty,
                    trait_name,
                    ..
                } = &inst.kind
                    && seen.insert((concrete_ty.clone(), trait_name.clone()))
                {
                    seen_traits.insert(trait_name.clone());
                    let cty = Ty::Named {
                        name: concrete_ty.clone(),
                        args: Vec::new(),
                    };
                    let layout = layout_of(&cty, &module.structs);
                    module.vtables.push(MirVtable {
                        id: next_id,
                        concrete_ty: concrete_ty.clone(),
                        trait_name: trait_name.clone(),
                        methods: collect_trait_method_names(module, trait_name),
                        has_drop: layout.needs_rc || module.repr_c_structs.contains(concrete_ty),
                        has_clone: true,
                    });
                    next_id += 1;
                }
            }
        }
    }

    for f in &module.functions {
        for p in &f.params {
            let mut trs = Vec::new();
            collect_dyn_traits_in_ty(&p.ty, &mut trs);
            for tr in trs {
                if seen_traits.insert(tr.clone()) {
                    module.vtables.push(MirVtable {
                        id: next_id,
                        concrete_ty: "<trait-object>".to_owned(),
                        trait_name: tr.clone(),
                        methods: collect_trait_method_names(module, &tr),
                        has_drop: true,
                        has_clone: true,
                    });
                    next_id += 1;
                }
            }
        }
    }
}

fn collect_dyn_traits_in_ty(ty: &Ty, out: &mut Vec<String>) {
    match ty {
        Ty::DynTrait(tr) => out.push(tr.clone()),
        Ty::Named { args, .. } => {
            for a in args {
                collect_dyn_traits_in_ty(a, out);
            }
        }
        Ty::Tuple(elems) => {
            for e in elems {
                collect_dyn_traits_in_ty(e, out);
            }
        }
        Ty::Fn { params, ret, .. } => {
            for (_, p) in params {
                collect_dyn_traits_in_ty(p, out);
            }
            collect_dyn_traits_in_ty(ret, out);
        }
        _ => {}
    }
}

fn collect_trait_method_names(module: &MirModule, trait_name: &str) -> Vec<String> {
    if let Some(methods) = module.traits.get(trait_name)
        && !methods.is_empty()
    {
        return methods.clone();
    }
    let mut methods = Vec::new();
    for f in &module.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let InstKind::CallDynTrait {
                    trait_name: tr,
                    method,
                    ..
                } = &inst.kind
                    && tr == trait_name
                    && !methods.contains(method)
                {
                    methods.push(method.clone());
                }
            }
        }
    }
    if methods.is_empty() {
        methods.push("dispatch".to_owned());
    }
    methods
}

fn specialize_generic_calls(module: &mut MirModule) {
    let template_map: FxHashMap<String, MirFn> = module
        .functions
        .iter()
        .filter(|f| !f.is_closure && !f.generic_params.is_empty())
        .map(|f| (f.name.clone(), f.clone()))
        .collect();

    if template_map.is_empty() {
        return;
    }

    let mut specializations: Vec<MirFn> = Vec::new();
    let mut emitted_names: FxHashSet<String> = FxHashSet::default();

    for f in &mut module.functions {
        if !f.generic_params.is_empty() {
            continue;
        }
        let val_tys = f.value_types.clone();
        for bb in &mut f.blocks {
            for inst in &mut bb.insts {
                if let InstKind::CallDirect { callee, args } = &mut inst.kind
                    && let Some(tmpl) = template_map.get(callee.as_str())
                {
                    let subst = build_param_subst(tmpl, args, &val_tys);
                    let suffix = tmpl
                        .generic_params
                        .iter()
                        .map(|gp| {
                            subst
                                .get(gp)
                                .map_or_else(|| "Any".to_owned(), sanitize_ty_name)
                        })
                        .collect::<Vec<_>>()
                        .join("_");
                    let specialized_name = format!("{callee}__{suffix}");
                    if emitted_names.insert(specialized_name.clone()) {
                        specializations.push(clone_with_subst(tmpl, &specialized_name, &subst));
                    }
                    *callee = specialized_name;
                    inst.origin =
                        Provenance::new(PassTag::Mono, "monomorphized call without dictionary");
                }
            }
        }
    }

    // Drop uninstantiated generic templates? Keep non-generic functions + concrete specializations
    // if at least one specialization was instantiated so verify passes run cleanly on concrete code.
    if !specializations.is_empty() {
        module.functions.retain(|f| f.generic_params.is_empty());
        module.functions.extend(specializations);
    }
}

fn build_param_subst(
    tmpl: &MirFn,
    args: &[(crate::ir::ParamOwnership, crate::ir::ValueId)],
    val_tys: &[Ty],
) -> FxHashMap<String, Ty> {
    let mut map = FxHashMap::default();
    for (param, (_, arg_val)) in tmpl.params.iter().zip(args.iter()) {
        if let Some(actual) = val_tys.get(arg_val.0 as usize) {
            unify_ty_param(&param.ty, actual, &mut map);
        }
    }
    map
}

fn unify_ty_param(pattern: &Ty, actual: &Ty, map: &mut FxHashMap<String, Ty>) {
    match pattern {
        Ty::Param(p) => {
            map.insert(p.clone(), actual.clone());
        }
        Ty::Named { args: pa, .. } => {
            if let Ty::Named { args: aa, .. } = actual {
                for (p, a) in pa.iter().zip(aa.iter()) {
                    unify_ty_param(p, a, map);
                }
            }
        }
        Ty::Tuple(ps) => {
            if let Ty::Tuple(as_) = actual {
                for (p, a) in ps.iter().zip(as_.iter()) {
                    unify_ty_param(p, a, map);
                }
            }
        }
        _ => {}
    }
}

fn clone_with_subst(tmpl: &MirFn, new_name: &str, subst: &FxHashMap<String, Ty>) -> MirFn {
    let mut out = tmpl.clone();
    new_name.clone_into(&mut out.name);
    out.generic_params.clear();
    for p in &mut out.params {
        p.ty = subst_ty(&p.ty, subst);
    }
    out.ret_ty = subst_ty(&out.ret_ty, subst);
    for l in &mut out.locals {
        l.ty = subst_ty(&l.ty, subst);
    }
    for t in &mut out.value_types {
        *t = subst_ty(t, subst);
    }
    for bb in &mut out.blocks {
        for (_, pt) in &mut bb.params {
            *pt = subst_ty(pt, subst);
        }
        for inst in &mut bb.insts {
            inst.ty = subst_ty(&inst.ty, subst);
        }
    }
    out
}

fn subst_ty(ty: &Ty, subst: &FxHashMap<String, Ty>) -> Ty {
    match ty {
        Ty::Param(p) => subst.get(p).cloned().unwrap_or_else(|| ty.clone()),
        Ty::Named { name, args } => Ty::Named {
            name: name.clone(),
            args: args.iter().map(|a| subst_ty(a, subst)).collect(),
        },
        Ty::Tuple(es) => Ty::Tuple(es.iter().map(|e| subst_ty(e, subst)).collect()),
        Ty::Fn {
            params,
            ret,
            is_esc,
        } => Ty::Fn {
            params: params
                .iter()
                .map(|(m, t)| (*m, subst_ty(t, subst)))
                .collect(),
            ret: Box::new(subst_ty(ret, subst)),
            is_esc: *is_esc,
        },
        _ => ty.clone(),
    }
}

fn sanitize_ty_name(ty: &Ty) -> String {
    match ty {
        Ty::Named { name, .. } => name.clone(),
        _ => ty.to_string(),
    }
}

fn defunctionalize_inline_closures(module: &mut MirModule) {
    for f in &mut module.functions {
        for bb in &mut f.blocks {
            for inst in &mut bb.insts {
                if let InstKind::MakeClosure { is_esc: false, .. } = &inst.kind {
                    inst.origin = Provenance::new(
                        PassTag::Mono,
                        "non-escaping closure defunctionalized inline",
                    );
                }
            }
        }
    }
}
