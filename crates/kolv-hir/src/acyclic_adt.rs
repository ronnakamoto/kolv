//! Static acyclicity enforcement for value-semantic `struct` definitions.

use kolv_diag::{ConceptTag, Diagnostic, codes};
use rustc_hash::FxHashMap;

use crate::hir::{HirModule, TypeExpr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Visiting,
    Done,
}

/// Verifies that no `struct` directly or mutually contains itself by unboxed value.
///
/// Heap-indirected collections (`Vec[Id[Node]]`, `Map`, `Arena[Node]`) and boxed
/// algebraic `enum` ASTs are permitted because they preserve finite stack size and
/// acyclic Perceus invariants.
pub fn check_acyclic_structs(module: &HirModule, diagnostics: &mut Vec<Diagnostic>) {
    let mut name_to_idx: FxHashMap<&str, usize> = FxHashMap::default();
    for (idx, s) in module.structs.iter().enumerate() {
        name_to_idx.insert(s.name.as_str(), idx);
    }

    let mut state: FxHashMap<usize, VisitState> = FxHashMap::default();
    for idx in 0..module.structs.len() {
        if !state.contains_key(&idx) {
            dfs(idx, module, &name_to_idx, &mut state, diagnostics);
        }
    }
}

fn dfs(
    idx: usize,
    module: &HirModule,
    name_to_idx: &FxHashMap<&str, usize>,
    state: &mut FxHashMap<usize, VisitState>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    state.insert(idx, VisitState::Visiting);
    let st = &module.structs[idx];

    for field in &st.fields {
        let mut refs = Vec::new();
        collect_direct_value_structs(&field.ty, &mut refs);
        for target in refs {
            let Some(&dep_idx) = name_to_idx.get(target.as_str()) else {
                continue;
            };
            match state.get(&dep_idx) {
                Some(VisitState::Visiting) => {
                    diagnostics.push(
                        Diagnostic::error(
                            codes::E0205_CYCLIC_ADT,
                            format!(
                                "recursive value struct `{}` has infinite size and breaks value acyclicity",
                                st.name
                            ),
                        )
                        .with_primary_label(
                            field.span,
                            format!("field `{}` contains `{target}` directly by value", field.name),
                        )
                        .with_note(
                            "value structs cannot form cycles; use `Arena[Node]` + `Id[Node]` for graphs or a recursive `enum` for trees",
                        )
                        .with_help(format!(
                            "store nodes in an `Arena[{target}]` and reference them via `Id[{target}]`"
                        ))
                        .with_concept(ConceptTag::ArenaHandle)
                        .with_fixit(kolv_diag::FixIt {
                            title: format!(
                                "replace direct recursive field with arena handle `Id[{target}]`"
                            ),
                            edits: vec![kolv_diag::TextEdit {
                                span: field.ty.span(),
                                replacement: format!("Id[{target}]"),
                            }],
                            applicability: kolv_diag::Applicability::MachineApplicable,
                        }),
                    );
                }
                None => dfs(dep_idx, module, name_to_idx, state, diagnostics),
                Some(VisitState::Done) => {}
            }
        }
    }

    state.insert(idx, VisitState::Done);
}

fn collect_direct_value_structs(ty: &TypeExpr, out: &mut Vec<String>) {
    match ty {
        TypeExpr::Named { path, args, .. } => {
            if let Some(head) = path.last() {
                // Heap-backed containers/handles break unboxed structural recursion.
                if matches!(
                    head.as_str(),
                    "Vec"
                        | "Map"
                        | "Arena"
                        | "Id"
                        | "Shared"
                        | "Capsule"
                        | "Slice"
                        | "ArrowArrayView"
                        | "ArrowDeviceArray"
                        | "ArrowStream"
                        | "DlPackTensor"
                        | "Option"
                        | "Result"
                ) {
                    return;
                }
                out.push(head.clone());
            }
            for arg in args {
                collect_direct_value_structs(arg, out);
            }
        }
        TypeExpr::Tuple { elems, .. } => {
            for e in elems {
                collect_direct_value_structs(e, out);
            }
        }
        TypeExpr::Mode { inner, .. } => collect_direct_value_structs(inner, out),
        TypeExpr::Fn { .. }
        | TypeExpr::DynTrait { .. }
        | TypeExpr::Unit(_)
        | TypeExpr::Error(_) => {}
    }
}
