//! Bidirectional local type inference with enforced boundary signatures.

use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_hir::{
    AssignOp, BinaryOp, ExprId, ExprKind, FnId, FnSigSummary, HirFn, HirModule, Literal,
    ModuleInterface, PatId, PatKind, StmtId, StmtKind, TypeExpr, UnaryOp,
};
use kolv_span::Span;
use kolv_syntax::PassMode;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::exhaustiveness::{EnumDefMap, VariantShape, check_match_exhaustiveness};
use crate::traits::TraitRegistry;
use crate::ty::Ty;
use crate::unify::InferTable;

/// Exported or local function signature used during type checking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnSig {
    pub generic_params: Vec<String>,
    pub params: Vec<(String, PassMode, Ty)>,
    pub required_params: usize,
    pub default_exprs: Vec<Option<ExprId>>,
    pub extern_symbol: Option<String>,
    pub export_symbol: Option<String>,
    pub ret: Ty,
    pub is_fip: bool,
}

#[derive(Debug, Clone)]
pub struct BundleSig {
    pub target_name: String,
    pub method_name: String,
    pub arms: Vec<(PassMode, Ty)>,
}

/// Type environment constructed from core prelude + imports + current module interfaces.
#[derive(Debug)]
pub struct TypeChecker<'a> {
    pub module: &'a HirModule,
    pub table: InferTable,
    pub expr_types: Vec<Ty>,
    pub local_types: Vec<Ty>,
    pub fn_sigs: FxHashMap<String, FnSig>,
    pub impl_methods: FxHashMap<(String, String), FnSig>,
    pub structs: FxHashMap<String, Vec<(String, Ty)>>,
    pub repr_c_structs: FxHashSet<String>,
    pub enums: EnumDefMap,
    pub ctor_to_enum: FxHashMap<String, (String, Vec<String>, Vec<Ty>)>,
    pub bundles: FxHashMap<(String, String), BundleSig>,
    pub traits: TraitRegistry,
    pub call_arg_params: FxHashMap<ExprId, Vec<usize>>,
    pub diagnostics: Vec<Diagnostic>,
    impl_fn_self: FxHashMap<FnId, Ty>,
    trait_fn_ids: FxHashSet<FnId>,
    current_ret: Option<Ty>,
    current_saw_try: bool,
}

impl<'a> TypeChecker<'a> {
    pub fn new(module: &'a HirModule, imports: &[&ModuleInterface], traits: TraitRegistry) -> Self {
        let mut tc = Self {
            module,
            table: InferTable::new(),
            expr_types: vec![Ty::Error; module.exprs.len()],
            local_types: vec![Ty::Error; module.locals.len()],
            fn_sigs: FxHashMap::default(),
            impl_methods: FxHashMap::default(),
            structs: FxHashMap::default(),
            repr_c_structs: FxHashSet::default(),
            enums: EnumDefMap::default(),
            ctor_to_enum: FxHashMap::default(),
            bundles: FxHashMap::default(),
            traits,
            call_arg_params: FxHashMap::default(),
            diagnostics: Vec::new(),
            impl_fn_self: FxHashMap::default(),
            trait_fn_ids: FxHashSet::default(),
            current_ret: None,
            current_saw_try: false,
        };

        tc.register_prelude();
        for imp in imports {
            tc.predeclare_interface(imp);
        }
        tc.predeclare_module_items();
        for imp in imports {
            tc.register_interface(imp);
        }
        tc.register_module_items();
        tc
    }

    pub fn run(&mut self) {
        // Typecheck top-level bindings.
        for tb in &self.module.top_bindings {
            let expected = tb.ty.as_ref().map(|t| self.resolve_type_expr(t, &[]));
            let actual = if let Some(exp) = &expected {
                self.check_expr(tb.init, exp)
            } else {
                self.synth_expr(tb.init)
            };
            let resolved = self.table.finalize(&actual);
            if let Some(slot) = self.local_types.get_mut(tb.local.0 as usize) {
                *slot = resolved.clone();
            }
            self.bind_pattern_type(tb.pat, &resolved);
        }

        // Typecheck every function body against its declared boundary signature.
        for func in &self.module.functions {
            self.check_fn(func);
        }

        self.validate_repr_c_structs();
        self.validate_ffi_signatures();

        // Finalize any lingering inference variables across expression/local tables.
        for idx in 0..self.expr_types.len() {
            let t = self.expr_types[idx].clone();
            self.expr_types[idx] = self.table.finalize(&t);
        }
        for idx in 0..self.local_types.len() {
            let t = self.local_types[idx].clone();
            self.local_types[idx] = self.table.finalize(&t);
        }
    }

    fn register_prelude(&mut self) {
        // Built-in Option[T] and Result[T, E] constructors.
        self.enums.enums.insert(
            "Option".to_owned(),
            vec![
                VariantShape {
                    name: "Some".to_owned(),
                    arity: 1,
                },
                VariantShape {
                    name: "None".to_owned(),
                    arity: 0,
                },
            ],
        );
        self.ctor_to_enum.insert(
            "Some".to_owned(),
            (
                "Option".to_owned(),
                vec!["T".to_owned()],
                vec![Ty::Param("T".to_owned())],
            ),
        );
        self.ctor_to_enum.insert(
            "None".to_owned(),
            ("Option".to_owned(), vec!["T".to_owned()], Vec::new()),
        );

        self.enums.enums.insert(
            "Result".to_owned(),
            vec![
                VariantShape {
                    name: "Ok".to_owned(),
                    arity: 1,
                },
                VariantShape {
                    name: "Err".to_owned(),
                    arity: 1,
                },
            ],
        );
        self.ctor_to_enum.insert(
            "Ok".to_owned(),
            (
                "Result".to_owned(),
                vec!["T".to_owned(), "E".to_owned()],
                vec![Ty::Param("T".to_owned())],
            ),
        );
        self.ctor_to_enum.insert(
            "Err".to_owned(),
            (
                "Result".to_owned(),
                vec!["T".to_owned(), "E".to_owned()],
                vec![Ty::Param("E".to_owned())],
            ),
        );

        // Built-in core bundle definitions matching stdlib foundations.
        for container in [
            "Vec",
            "Map",
            "Arena",
            "Slice",
            "ArrowArrayView",
            "ArrowDeviceArray",
            "ArrowStream",
            "DlPackTensor",
        ] {
            self.bundles.insert(
                (container.to_owned(), "at".to_owned()),
                BundleSig {
                    target_name: container.to_owned(),
                    method_name: "at".to_owned(),
                    arms: vec![
                        (PassMode::In, Ty::Param("T".to_owned())),
                        (PassMode::Inout, Ty::Param("T".to_owned())),
                        (PassMode::Take, Ty::Param("T".to_owned())),
                    ],
                },
            );
        }

        // Core utility functions / placeholders (todo!, parallel, File, math/bitwise intrinsics).
        self.register_intrinsics();
    }

    fn register_intrinsics(&mut self) {
        fn simple_sig(params: Vec<(String, PassMode, Ty)>, ret: Ty, is_fip: bool) -> FnSig {
            let required_params = params.len();
            FnSig {
                generic_params: Vec::new(),
                default_exprs: vec![None; required_params],
                extern_symbol: None,
                export_symbol: None,
                params,
                required_params,
                ret,
                is_fip,
            }
        }

        self.fn_sigs.insert(
            "todo".to_owned(),
            FnSig {
                generic_params: vec!["T".to_owned()],
                params: Vec::new(),
                required_params: 0,
                default_exprs: Vec::new(),
                extern_symbol: None,
                export_symbol: None,
                ret: Ty::Param("T".to_owned()),
                is_fip: false,
            },
        );
        self.fn_sigs.insert(
            "sqrt".to_owned(),
            simple_sig(vec![("x".to_owned(), PassMode::In, Ty::F64)], Ty::F64, true),
        );
        for bw in ["bit_shl", "bit_shr", "bit_and", "bit_or", "bit_xor"] {
            self.fn_sigs.insert(
                bw.to_owned(),
                simple_sig(
                    vec![
                        ("a".to_owned(), PassMode::In, Ty::Int),
                        ("b".to_owned(), PassMode::In, Ty::Int),
                    ],
                    Ty::Int,
                    true,
                ),
            );
        }
        self.fn_sigs.insert(
            "free_cell".to_owned(),
            FnSig {
                generic_params: vec!["T".to_owned()],
                params: vec![("x".to_owned(), PassMode::Take, Ty::Param("T".to_owned()))],
                required_params: 1,
                default_exprs: vec![None],
                extern_symbol: None,
                export_symbol: None,
                ret: Ty::Unit,
                is_fip: false,
            },
        );
        for (name, params, ret, is_fip) in [
            ("alloc_count", Vec::new(), Ty::Int, true),
            ("reset_alloc_count", Vec::new(), Ty::Unit, true),
            ("cli_argc", Vec::new(), Ty::Int, false),
            (
                "assert_eq_int",
                vec![
                    ("actual".to_owned(), PassMode::In, Ty::Int),
                    ("expected".to_owned(), PassMode::In, Ty::Int),
                ],
                Ty::Unit,
                false,
            ),
            (
                "assert_true",
                vec![("cond".to_owned(), PassMode::In, Ty::Bool)],
                Ty::Unit,
                false,
            ),
            (
                "println",
                vec![("msg".to_owned(), PassMode::In, Ty::Str)],
                Ty::Unit,
                false,
            ),
            (
                "cli_arg_eq",
                vec![
                    ("idx".to_owned(), PassMode::In, Ty::Int),
                    ("expected".to_owned(), PassMode::In, Ty::Str),
                ],
                Ty::Bool,
                false,
            ),
        ] {
            self.fn_sigs
                .insert(name.to_owned(), simple_sig(params, ret, is_fip));
        }
    }

    fn predeclare_interface(&mut self, iface: &ModuleInterface) {
        for st in &iface.structs {
            self.structs.entry(st.name.clone()).or_default();
        }
        for en in &iface.enums {
            self.enums.enums.entry(en.name.clone()).or_default();
        }
    }

    fn predeclare_module_items(&mut self) {
        for st in &self.module.structs {
            self.structs.entry(st.name.clone()).or_default();
        }
        for en in &self.module.enums {
            self.enums.enums.entry(en.name.clone()).or_default();
        }
    }

    fn register_interface(&mut self, iface: &ModuleInterface) {
        for st in &iface.structs {
            if st.is_repr_c {
                self.repr_c_structs.insert(st.name.clone());
            }
            let fields = st
                .fields
                .iter()
                .map(|f| (f.name.clone(), self.resolve_type_expr(&f.ty, &[])))
                .collect();
            self.structs.insert(st.name.clone(), fields);
        }
        for en in &iface.enums {
            self.register_enum(en);
        }
        for bd in &iface.bundles {
            self.register_bundle(bd);
        }
        for sig in &iface.functions {
            self.register_fn_sig(sig);
        }
        for (name, ty_opt) in &iface.top_bindings {
            if let Some(t) = ty_opt {
                let resolved = self.resolve_type_expr(t, &[]);
                self.fn_sigs.insert(
                    name.clone(),
                    FnSig {
                        generic_params: Vec::new(),
                        params: Vec::new(),
                        required_params: 0,
                        default_exprs: Vec::new(),
                        extern_symbol: None,
                        export_symbol: None,
                        ret: resolved,
                        is_fip: false,
                    },
                );
            }
        }
    }

    fn register_module_items(&mut self) {
        for tr in &self.module.traits {
            for &fid in &tr.methods {
                self.trait_fn_ids.insert(fid);
            }
        }
        for st in &self.module.structs {
            if st.is_repr_c {
                self.repr_c_structs.insert(st.name.clone());
            }
            let gps: Vec<String> = st.generic_params.iter().map(|g| g.name.clone()).collect();
            let fields = st
                .fields
                .iter()
                .map(|f| (f.name.clone(), self.resolve_type_expr(&f.ty, &gps)))
                .collect();
            self.structs.insert(st.name.clone(), fields);
        }
        for en in &self.module.enums {
            self.register_enum(en);
        }
        for bd in &self.module.bundles {
            self.register_bundle(bd);
        }
        for im in &self.module.impls {
            let gps: Vec<String> = im.generic_params.iter().map(|g| g.name.clone()).collect();
            let self_ty = self.resolve_type_expr(&im.self_ty, &gps);
            for &fid in &im.methods {
                self.impl_fn_self.insert(fid, self_ty.clone());
            }
        }
        for f in &self.module.functions {
            if self.trait_fn_ids.contains(&f.id) {
                continue;
            }
            let gps: Vec<String> = f.generic_params.iter().map(|g| g.name.clone()).collect();
            let impl_self_ty = self.impl_fn_self.get(&f.id).cloned();
            let params: Vec<(String, PassMode, Ty)> = f
                .params
                .iter()
                .map(|p| {
                    let ty = if let Some(st) = &impl_self_ty
                        && p.name == "self"
                        && p.ty.is_none()
                    {
                        st.clone()
                    } else {
                        p.ty.as_ref()
                            .map_or(Ty::Error, |t| self.resolve_type_expr(t, &gps))
                    };
                    (p.name.clone(), p.mode, ty)
                })
                .collect();
            let default_exprs: Vec<Option<ExprId>> =
                f.params.iter().map(|p| p.default_val).collect();
            let required_params = f
                .params
                .iter()
                .take_while(|p| p.default_val.is_none())
                .count();
            let ret = f
                .ret_ty
                .as_ref()
                .map_or(Ty::Unit, |t| self.resolve_type_expr(t, &gps));
            let sig = FnSig {
                generic_params: gps,
                params,
                required_params,
                default_exprs,
                extern_symbol: f.extern_symbol.clone(),
                export_symbol: f.export_symbol.clone(),
                ret,
                is_fip: f.is_fip,
            };
            if let Some(Ty::Named {
                name: self_name, ..
            }) = impl_self_ty
            {
                self.impl_methods.insert((self_name, f.name.clone()), sig);
            } else {
                self.fn_sigs.insert(f.name.clone(), sig);
            }
        }
    }

    fn register_enum(&mut self, en: &kolv_hir::HirEnum) {
        let gps: Vec<String> = en.generic_params.iter().map(|g| g.name.clone()).collect();
        let shapes = en
            .variants
            .iter()
            .map(|v| VariantShape {
                name: v.name.clone(),
                arity: v.fields.len(),
            })
            .collect();
        self.enums.enums.insert(en.name.clone(), shapes);
        for v in &en.variants {
            let field_tys: Vec<Ty> = v
                .fields
                .iter()
                .map(|t| self.resolve_type_expr(t, &gps))
                .collect();
            self.ctor_to_enum
                .insert(v.name.clone(), (en.name.clone(), gps.clone(), field_tys));
        }
    }

    fn register_bundle(&mut self, bd: &kolv_hir::HirBundle) {
        let mut gps = Vec::new();
        let target_name = match &bd.target_ty {
            TypeExpr::Named { path, args, .. } => {
                for a in args {
                    if let TypeExpr::Named {
                        path: ap,
                        args: inner,
                        ..
                    } = a
                        && inner.is_empty()
                        && ap.len() == 1
                    {
                        gps.push(ap[0].clone());
                    }
                }
                path.last().cloned().unwrap_or_default()
            }
            _ => "<anon>".to_owned(),
        };
        if gps.is_empty() {
            gps.push("T".to_owned());
        }
        let arms = bd
            .arms
            .iter()
            .map(|a| (a.mode, self.resolve_type_expr(&a.ret_ty, &gps)))
            .collect();
        self.bundles.insert(
            (target_name.clone(), bd.method_name.clone()),
            BundleSig {
                target_name,
                method_name: bd.method_name.clone(),
                arms,
            },
        );
    }

    fn register_fn_sig(&mut self, sig: &FnSigSummary) {
        let gps: Vec<String> = sig.generic_params.iter().map(|g| g.name.clone()).collect();
        let params: Vec<(String, PassMode, Ty)> = sig
            .params
            .iter()
            .map(|(n, m, ty_opt)| {
                let ty = ty_opt
                    .as_ref()
                    .map_or(Ty::Error, |t| self.resolve_type_expr(t, &gps));
                (n.clone(), *m, ty)
            })
            .collect();
        let default_exprs = vec![None; params.len()];
        let ret = sig
            .ret_ty
            .as_ref()
            .map_or(Ty::Unit, |t| self.resolve_type_expr(t, &gps));
        self.fn_sigs.insert(
            sig.name.clone(),
            FnSig {
                generic_params: gps,
                params,
                required_params: sig.required_params,
                default_exprs,
                extern_symbol: sig.extern_symbol.clone(),
                export_symbol: sig.export_symbol.clone(),
                ret,
                is_fip: sig.is_fip,
            },
        );
    }

    fn resolve_type_expr(&mut self, te: &TypeExpr, generic_params: &[String]) -> Ty {
        match te {
            TypeExpr::Unit(_) => Ty::Unit,
            TypeExpr::Error(_) => Ty::Error,
            TypeExpr::DynTrait { name, .. } => Ty::DynTrait(name.clone()),
            TypeExpr::Mode { inner, .. } => self.resolve_type_expr(inner, generic_params),
            TypeExpr::Tuple { elems, .. } => Ty::Tuple(
                elems
                    .iter()
                    .map(|e| self.resolve_type_expr(e, generic_params))
                    .collect(),
            ),
            TypeExpr::Fn {
                params,
                ret,
                is_esc,
                ..
            } => Ty::Fn {
                params: params
                    .iter()
                    .map(|(m, t)| (*m, self.resolve_type_expr(t, generic_params)))
                    .collect(),
                ret: Box::new(self.resolve_type_expr(ret, generic_params)),
                is_esc: *is_esc,
            },
            TypeExpr::Named { path, args, span } => {
                let head = path.last().map_or("", String::as_str);
                if args.is_empty() && generic_params.iter().any(|g| g == head) {
                    return Ty::Param(head.to_owned());
                }
                match head {
                    "Int" => Ty::Int,
                    "U8" => Ty::U8,
                    "U16" => Ty::U16,
                    "U32" => Ty::U32,
                    "U64" => Ty::U64,
                    "I8" => Ty::I8,
                    "I16" => Ty::I16,
                    "I32" => Ty::I32,
                    "I64" => Ty::I64,
                    "F32" => Ty::F32,
                    "F64" => Ty::F64,
                    "Bool" => Ty::Bool,
                    "Str" => Ty::Str,
                    _ => {
                        let resolved_args: Vec<Ty> = args
                            .iter()
                            .map(|a| self.resolve_type_expr(a, generic_params))
                            .collect();
                        if !self.is_known_named_type(head) {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    codes::E0204_UNKNOWN_TYPE,
                                    format!("unknown type `{head}`"),
                                )
                                .with_primary_label(*span, "type not found in scope")
                                .with_concept(ConceptTag::TypeBoundary),
                            );
                            return Ty::Error;
                        }
                        Ty::Named {
                            name: head.to_owned(),
                            args: resolved_args,
                        }
                    }
                }
            }
        }
    }

    fn is_zero_copy_view_name(name: &str) -> bool {
        matches!(
            name,
            "Slice" | "ArrowArrayView" | "ArrowDeviceArray" | "ArrowStream" | "DlPackTensor"
        )
    }

    fn is_known_named_type(&self, name: &str) -> bool {
        Self::is_zero_copy_view_name(name)
            || matches!(
                name,
                "Vec"
                    | "Map"
                    | "Arena"
                    | "Id"
                    | "RawPtr"
                    | "ArenaView"
                    | "Shared"
                    | "Capsule"
                    | "Scope"
                    | "Task"
                    | "Channel"
                    | "Option"
                    | "Result"
                    | "File"
                    | "IoError"
                    | "Canvas"
                    | "Self"
            )
            || self.structs.contains_key(name)
            || self.enums.enums.contains_key(name)
    }

    fn check_fn(&mut self, func: &HirFn) {
        if self.trait_fn_ids.contains(&func.id) {
            return;
        }
        let gps: Vec<String> = func.generic_params.iter().map(|g| g.name.clone()).collect();
        let impl_self_ty = self.impl_fn_self.get(&func.id).cloned();
        let mut saw_default = false;
        for p in &func.params {
            let pty = if let Some(st) = &impl_self_ty
                && p.name == "self"
                && p.ty.is_none()
            {
                st.clone()
            } else {
                p.ty.as_ref()
                    .map_or(Ty::Error, |t| self.resolve_type_expr(t, &gps))
            };
            if let Some(slot) = self.local_types.get_mut(p.local.0 as usize) {
                *slot = pty.clone();
            }
            if let Some(def_eid) = p.default_val {
                saw_default = true;
                let _ = self.check_expr(def_eid, &pty);
            } else if saw_default {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0232_INVALID_DEFAULT_PARAM,
                        format!(
                            "required parameter `{}` cannot follow a parameter with a default value",
                            p.name
                        ),
                    )
                    .with_primary_label(p.span, "missing `= default` after earlier default parameter")
                    .with_concept(ConceptTag::TypeBoundary),
                );
            }
        }

        let Some(body) = &func.body else {
            return;
        };
        let ret_ty = func
            .ret_ty
            .as_ref()
            .map_or(Ty::Unit, |t| self.resolve_type_expr(t, &gps));
        self.current_ret = Some(ret_ty.clone());
        self.current_saw_try = false;

        let tail_ty = self.check_block(body);
        if ret_ty != Ty::Unit && !block_ends_in_return(self.module, body) {
            let allows_result_unit = self.current_saw_try
                && tail_ty == Ty::Unit
                && matches!(&ret_ty, Ty::Named { name, args } if name == "Result" && args.first() == Some(&Ty::Unit));
            if !allows_result_unit && tail_ty != Ty::Error {
                self.table
                    .unify(&ret_ty, &tail_ty, func.span, &mut self.diagnostics);
            }
        }

        self.current_ret = None;
    }

    fn check_block(&mut self, stmts: &[StmtId]) -> Ty {
        let mut last_ty = Ty::Unit;
        for (idx, &sid) in stmts.iter().enumerate() {
            let is_last = idx + 1 == stmts.len();
            last_ty = self.check_stmt(sid, is_last);
        }
        last_ty
    }

    fn check_stmt(&mut self, sid: StmtId, is_last: bool) -> Ty {
        let stmt = self.module.stmt(sid).clone();
        match stmt.kind {
            StmtKind::Let {
                pat,
                is_mut: _,
                ty,
                init,
            } => {
                let init_ty = if let Some(te) = ty {
                    let exp = self.resolve_type_expr(&te, &[]);
                    self.check_expr(init, &exp)
                } else {
                    self.synth_expr(init)
                };
                self.bind_pattern_type(pat, &init_ty);
                Ty::Unit
            }
            StmtKind::With { pat, init, body } => {
                let init_ty = self.synth_expr(init);
                self.bind_pattern_type(pat, &init_ty);
                self.check_block(&body)
            }
            StmtKind::Defer { expr } => {
                let _ = self.synth_expr(expr);
                Ty::Unit
            }
            StmtKind::Return { expr } => {
                let ret_ty = self.current_ret.clone().unwrap_or(Ty::Unit);
                if let Some(eid) = expr {
                    let _ = self.check_expr(eid, &ret_ty);
                } else {
                    self.table
                        .unify(&ret_ty, &Ty::Unit, stmt.span, &mut self.diagnostics);
                }
                Ty::Unit
            }
            StmtKind::Break | StmtKind::Continue => Ty::Unit,
            StmtKind::For { pat, iter, body } => {
                let iter_ty = self.synth_expr(iter);
                let elem_ty = self.elem_type_of_iter(&iter_ty);
                self.bind_pattern_type(pat, &elem_ty);
                let _ = self.check_block(&body);
                Ty::Unit
            }
            StmtKind::While { cond, body } => {
                let _ = self.check_expr(cond, &Ty::Bool);
                let _ = self.check_block(&body);
                Ty::Unit
            }
            StmtKind::Assign { op, target, value } => {
                self.check_target_mutability(target, stmt.span);
                let lhs_ty = self.synth_expr(target);
                let rhs_ty = self.check_expr(value, &lhs_ty);
                if op != AssignOp::Assign {
                    let resolved = self.table.resolve(&lhs_ty);
                    if resolved != Ty::Error && !resolved.is_numeric() {
                        self.diagnostics.push(
                            Diagnostic::error(
                                codes::E0203_TYPE_MISMATCH,
                                format!(
                                    "compound assignment requires numeric type, found `{resolved}`"
                                ),
                            )
                            .with_primary_label(stmt.span, "non-numeric target"),
                        );
                    }
                }
                let _ = rhs_ty;
                Ty::Unit
            }
            StmtKind::Expr { expr } => {
                let ty = self.synth_expr(expr);
                if is_last { ty } else { Ty::Unit }
            }
        }
    }

    fn check_target_mutability(&mut self, expr_id: ExprId, span: Span) {
        let root_local = expr_root_local(self.module, expr_id);
        if let Some(lid) = root_local {
            let info = self.module.local(lid);
            if !info.is_mut {
                let fix = info.decl_kw_span.map(|kw_span| {
                    if info.is_param {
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
                            title: format!("change `let {}` to `var {}`", info.name, info.name),
                            edits: vec![TextEdit {
                                span: kw_span,
                                replacement: "var".to_owned(),
                            }],
                            applicability: Applicability::MachineApplicable,
                        }
                    }
                });
                let mut diag = Diagnostic::error(
                    codes::E0210_IMMUTABLE_BINDING,
                    format!("cannot mutate immutable `let` binding `{}`", info.name),
                )
                .with_primary_label(
                    span,
                    "assignment requires a mutable `var` or `inout` binding",
                )
                .with_secondary_label(info.span, format!("`{}` is immutable here", info.name))
                .with_concept(ConceptTag::ValueSemanticsAlias);
                if let Some(f) = fix {
                    diag = diag.with_fixit(f);
                }
                self.diagnostics.push(diag);
            }
        }
    }

    fn elem_type_of_iter(&mut self, iter_ty: &Ty) -> Ty {
        match self.table.resolve(iter_ty) {
            Ty::Named { name, args } if name == "Range" => {
                args.into_iter().next().unwrap_or(Ty::Int)
            }
            Ty::Named { name, args }
                if name == "Vec" || name == "ArenaView" || Self::is_zero_copy_view_name(&name) =>
            {
                args.into_iter()
                    .next()
                    .unwrap_or_else(|| self.table.fresh())
            }
            Ty::Error => Ty::Error,
            _ => self.table.fresh(),
        }
    }

    fn bind_pattern_type(&mut self, pat_id: PatId, ty: &Ty) {
        let pat = self.module.pat(pat_id).clone();
        match pat.kind {
            PatKind::Bind { local, .. } => {
                if let Some(slot) = self.local_types.get_mut(local.0 as usize) {
                    *slot = ty.clone();
                }
            }
            PatKind::Tuple(elems) => {
                if let Ty::Tuple(etys) = self.table.resolve(ty) {
                    for (p, t) in elems.into_iter().zip(etys.iter()) {
                        self.bind_pattern_type(p, t);
                    }
                }
            }
            PatKind::Constructor { name, args } => {
                if let Some((enum_name, gps, field_tys)) = self.ctor_to_enum.get(&name).cloned() {
                    let subst = self.build_ctor_subst(&enum_name, &gps, ty);
                    for (arg_pat, fty) in args.into_iter().zip(field_tys.iter()) {
                        let resolved = substitute_params(fty, &subst);
                        self.bind_pattern_type(arg_pat, &resolved);
                    }
                }
            }
            _ => {}
        }
    }

    fn check_expr(&mut self, id: ExprId, expected: &Ty) -> Ty {
        let exp = self.table.resolve(expected);
        let actual = self.synth_expr_with_hint(id, Some(&exp));
        let act_res = self.table.resolve(&actual);
        let span = self.module.expr(id).span;
        if let Ty::DynTrait(tr) = &exp
            && let Ty::Named { name: concrete, .. } = &act_res
            && self.traits.impls.contains(&(tr.clone(), concrete.clone()))
        {
            return exp;
        }
        self.table
            .unify(&exp, &act_res, span, &mut self.diagnostics);
        let res = self.table.resolve(&act_res);
        self.expr_types[id.0 as usize] = res.clone();
        res
    }

    fn synth_expr(&mut self, id: ExprId) -> Ty {
        let ty = self.synth_expr_with_hint(id, None);
        self.expr_types[id.0 as usize] = ty.clone();
        ty
    }

    fn synth_expr_with_hint(&mut self, id: ExprId, hint: Option<&Ty>) -> Ty {
        let expr = self.module.expr(id).clone();
        let span = expr.span;
        let ty = match expr.kind {
            ExprKind::Error => Ty::Error,
            ExprKind::Literal { lit, .. } => self.synth_literal(lit, hint, span),
            ExprKind::Path { name, local } => self.synth_path(&name, local, span),
            ExprKind::Unary { op, expr: inner } => self.synth_unary(op, inner, span),
            ExprKind::Binary { op, lhs, rhs } => self.synth_binary(op, lhs, rhs, span),
            ExprKind::Range { start, end, .. } => self.synth_range(start, end),
            ExprKind::Call { callee, args } => self.synth_call(id, callee, &args, hint, span),
            ExprKind::Field { base, name } => {
                let base_ty = self.synth_expr(base);
                self.synth_field(&base_ty, &name, span)
            }
            ExprKind::Index { base, args } => self.synth_index(base, &args, span),
            ExprKind::Try(inner) => self.synth_try(inner, span),
            ExprKind::Tuple(elems) => {
                if elems.is_empty() {
                    Ty::Unit
                } else {
                    Ty::Tuple(elems.iter().map(|&e| self.synth_expr(e)).collect())
                }
            }
            ExprKind::List(elems) => self.synth_list(&elems, hint),
            ExprKind::Closure {
                params,
                body_stmts,
                body_expr,
            } => self.synth_closure(&params, &body_stmts, body_expr, hint),
            ExprKind::If {
                cond,
                then_stmts,
                elifs,
                else_stmts,
            } => self.synth_if(cond, &then_stmts, &elifs, else_stmts.as_deref(), span),
            ExprKind::Match { scrutinee, arms } => self.synth_match(scrutinee, &arms, hint, span),
        };
        self.expr_types[id.0 as usize] = ty.clone();
        ty
    }

    fn synth_literal(&mut self, lit: Literal, hint: Option<&Ty>, span: Span) -> Ty {
        match lit {
            Literal::Int(_) => match hint {
                Some(h) if h.is_integer() => h.clone(),
                _ => self.table.fresh_int_literal(span),
            },
            Literal::FloatBits(_) => match hint {
                Some(h) if h.is_float() => h.clone(),
                _ => self.table.fresh_float_literal(span),
            },
            Literal::Bool(_) => Ty::Bool,
            Literal::Str => Ty::Str,
        }
    }

    fn synth_path(&mut self, name: &str, local: Option<kolv_hir::LocalId>, span: Span) -> Ty {
        if let Some(lid) = local {
            return self
                .local_types
                .get(lid.0 as usize)
                .cloned()
                .unwrap_or(Ty::Error);
        }
        if let Some(sig) = self.fn_sigs.get(name).cloned() {
            let subst = fresh_subst(&sig.generic_params, &mut self.table);
            return Ty::Fn {
                params: sig
                    .params
                    .into_iter()
                    .map(|(_, m, t)| (m, substitute_params(&t, &subst)))
                    .collect(),
                ret: Box::new(substitute_params(&sig.ret, &subst)),
                is_esc: false,
            };
        }
        if let Some((enum_name, gps, field_tys)) = self.ctor_to_enum.get(name).cloned() {
            let subst = fresh_subst(&gps, &mut self.table);
            let ret = Ty::Named {
                name: enum_name,
                args: gps.iter().map(|g| subst[g].clone()).collect(),
            };
            return if field_tys.is_empty() {
                ret
            } else {
                Ty::Fn {
                    params: field_tys
                        .iter()
                        .map(|t| (PassMode::Take, substitute_params(t, &subst)))
                        .collect(),
                    ret: Box::new(ret),
                    is_esc: false,
                }
            };
        }
        if matches!(
            name,
            "Vec" | "Map" | "Arena" | "Shared" | "Capsule" | "File" | "parallel"
        ) {
            return Ty::Named {
                name: name.to_owned(),
                args: Vec::new(),
            };
        }
        self.diagnostics.push(
            Diagnostic::error(
                codes::E0202_UNKNOWN_IDENT,
                format!("cannot find `{name}` in scope"),
            )
            .with_primary_label(span, "not declared in this scope")
            .with_concept(ConceptTag::TypeBoundary),
        );
        Ty::Error
    }

    fn synth_unary(&mut self, op: UnaryOp, inner: ExprId, span: Span) -> Ty {
        match op {
            UnaryOp::Neg => {
                let t = self.synth_expr(inner);
                let r = self.table.resolve(&t);
                if r != Ty::Error && !matches!(r, Ty::Infer(_)) && !r.is_numeric() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0203_TYPE_MISMATCH,
                            "unary `-` requires numeric operand",
                        )
                        .with_primary_label(span, format!("found `{r}`")),
                    );
                }
                r
            }
            UnaryOp::Not => self.check_expr(inner, &Ty::Bool),
            UnaryOp::Take => self.synth_expr(inner),
        }
    }

    fn synth_binary(&mut self, op: BinaryOp, lhs: ExprId, rhs: ExprId, span: Span) -> Ty {
        let lt = self.synth_expr(lhs);
        let rt = self.check_expr(rhs, &lt);
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem => rt,
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => Ty::Bool,
            BinaryOp::And | BinaryOp::Or => {
                self.table
                    .unify(&Ty::Bool, &lt, span, &mut self.diagnostics);
                Ty::Bool
            }
        }
    }

    fn synth_range(&mut self, start: Option<ExprId>, end: Option<ExprId>) -> Ty {
        let elem = match (start, end) {
            (Some(s), Some(e)) => {
                let st = self.synth_expr(s);
                self.check_expr(e, &st)
            }
            (Some(s), None) => self.synth_expr(s),
            (None, Some(e)) => self.synth_expr(e),
            (None, None) => Ty::Int,
        };
        Ty::Named {
            name: "Range".to_owned(),
            args: vec![elem],
        }
    }

    fn synth_try(&mut self, inner: ExprId, span: Span) -> Ty {
        self.current_saw_try = true;
        let inner_ty = self.synth_expr(inner);
        match self.table.resolve(&inner_ty) {
            Ty::Named { name, args } if name == "Result" && args.len() == 2 => {
                if let Some(Ty::Named {
                    name: rn,
                    args: rargs,
                }) = &self.current_ret
                    && rn == "Result"
                    && rargs.len() == 2
                {
                    self.table
                        .unify(&rargs[1], &args[1], span, &mut self.diagnostics);
                }
                args[0].clone()
            }
            Ty::Named { name, args } if name == "Option" && !args.is_empty() => args[0].clone(),
            Ty::Error => Ty::Error,
            other => {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0220_INVALID_TRY,
                        format!("`?` requires `Result[T, E]` or `Option[T]`, found `{other}`"),
                    )
                    .with_primary_label(span, "cannot apply `?` to this type")
                    .with_concept(ConceptTag::ResourceCleanup),
                );
                Ty::Error
            }
        }
    }

    fn synth_list(&mut self, elems: &[ExprId], hint: Option<&Ty>) -> Ty {
        let elem_hint = match hint {
            Some(Ty::Named { name, args }) if name == "Vec" => args.first(),
            _ => None,
        };
        let elem_ty = if let Some(&first) = elems.first() {
            let first_ty = if let Some(eh) = elem_hint {
                self.check_expr(first, eh)
            } else {
                self.synth_expr(first)
            };
            for &rest in &elems[1..] {
                let _ = self.check_expr(rest, &first_ty);
            }
            first_ty
        } else {
            elem_hint.cloned().unwrap_or_else(|| self.table.fresh())
        };
        Ty::Named {
            name: "Vec".to_owned(),
            args: vec![elem_ty],
        }
    }

    fn synth_closure(
        &mut self,
        params: &[kolv_hir::ClosureParam],
        body_stmts: &[StmtId],
        body_expr: Option<ExprId>,
        hint: Option<&Ty>,
    ) -> Ty {
        let hint_params = match hint {
            Some(Ty::Fn { params: hp, .. }) => Some(hp.clone()),
            _ => None,
        };
        let hint_ret = match hint {
            Some(Ty::Fn { ret, .. }) => Some((**ret).clone()),
            _ => None,
        };

        let mut resolved_params = Vec::with_capacity(params.len());
        for (i, cp) in params.iter().enumerate() {
            let pty = if let Some(te) = &cp.ty {
                self.resolve_type_expr(te, &[])
            } else if let Some(hp) = &hint_params
                && let Some((_, hty)) = hp.get(i)
            {
                self.table.resolve(hty)
            } else {
                self.table.fresh()
            };
            if let Some(slot) = self.local_types.get_mut(cp.local.0 as usize) {
                *slot = pty.clone();
            }
            resolved_params.push((cp.mode, pty));
        }

        let prev_ret = self.current_ret.clone();
        self.current_ret.clone_from(&hint_ret);
        let body_ty = if !body_stmts.is_empty() && body_expr.is_none() {
            self.check_block(body_stmts)
        } else {
            let _ = self.check_block(body_stmts);
            if let Some(be) = body_expr {
                if let Some(hr) = &hint_ret {
                    self.check_expr(be, hr)
                } else {
                    self.synth_expr(be)
                }
            } else {
                Ty::Unit
            }
        };
        let final_ret = if body_stmts.is_empty() || body_expr.is_some() {
            body_ty
        } else if let Some(hr) = hint_ret {
            hr
        } else {
            body_ty
        };
        self.current_ret = prev_ret;

        Ty::Fn {
            params: resolved_params,
            ret: Box::new(final_ret),
            is_esc: matches!(hint, Some(Ty::Fn { is_esc: true, .. })),
        }
    }

    fn synth_if(
        &mut self,
        cond: ExprId,
        then_stmts: &[StmtId],
        elifs: &[(ExprId, Vec<StmtId>)],
        else_stmts: Option<&[StmtId]>,
        span: Span,
    ) -> Ty {
        let _ = self.check_expr(cond, &Ty::Bool);
        let then_ty = self.check_block(then_stmts);
        for (ec, eblk) in elifs {
            let _ = self.check_expr(*ec, &Ty::Bool);
            let et = self.check_block(eblk);
            self.table.unify(&then_ty, &et, span, &mut self.diagnostics);
        }
        if let Some(eb) = else_stmts {
            let et = self.check_block(eb);
            self.table.unify(&then_ty, &et, span, &mut self.diagnostics);
            then_ty
        } else {
            Ty::Unit
        }
    }

    fn synth_match(
        &mut self,
        scrutinee: ExprId,
        arms: &[kolv_hir::MatchArm],
        hint: Option<&Ty>,
        span: Span,
    ) -> Ty {
        let scr_ty = self.synth_expr(scrutinee);
        let resolved_scr = self.table.resolve(&scr_ty);
        check_match_exhaustiveness(
            self.module,
            &self.enums,
            &resolved_scr,
            arms,
            span,
            &mut self.diagnostics,
        );
        let mut result_ty = hint.cloned().unwrap_or_else(|| self.table.fresh());
        for (idx, arm) in arms.iter().enumerate() {
            self.bind_pattern_type(arm.pat, &resolved_scr);
            let arm_ty = if let Some(be) = arm.body_expr {
                if idx == 0 && hint.is_none() {
                    self.synth_expr(be)
                } else {
                    self.check_expr(be, &result_ty)
                }
            } else if idx == 0 && hint.is_none() {
                self.check_block(&arm.body_stmts)
            } else {
                let bt = self.check_block(&arm.body_stmts);
                self.table
                    .unify(&result_ty, &bt, arm.span, &mut self.diagnostics);
                bt
            };
            if idx == 0 && hint.is_none() {
                result_ty = arm_ty;
            }
        }
        result_ty
    }

    fn synth_call(
        &mut self,
        call_id: ExprId,
        callee_id: ExprId,
        args: &[kolv_hir::CallArg],
        hint: Option<&Ty>,
        span: Span,
    ) -> Ty {
        // Struct constructor call `Node(label: "A", edges: ...)`
        if let ExprKind::Path { name, local: None } = &self.module.expr(callee_id).kind
            && let Some(fields) = self.structs.get(name).cloned()
        {
            for (idx, arg) in args.iter().enumerate() {
                let expected_field = if let Some(lbl) = &arg.label {
                    fields
                        .iter()
                        .find(|(fnm, _)| fnm == lbl)
                        .map(|(_, t)| t.clone())
                } else {
                    fields.get(idx).map(|(_, t)| t.clone())
                };
                if let Some(fty) = expected_field {
                    let _ = self.check_expr(arg.expr, &fty);
                } else {
                    let _ = self.synth_expr(arg.expr);
                }
            }
            let st_ty = Ty::Named {
                name: name.clone(),
                args: Vec::new(),
            };
            self.expr_types[callee_id.0 as usize] = st_ty.clone();
            return st_ty;
        }

        // Method/static call: `receiver.method(args...)`
        if let ExprKind::Field { base, name: method } = self.module.expr(callee_id).kind.clone() {
            let base_ty = self.synth_expr(base);
            if let Some(ret) =
                self.synth_method_call(call_id, base, &base_ty, &method, args, hint, span)
            {
                self.expr_types[callee_id.0 as usize] = Ty::Fn {
                    params: Vec::new(),
                    ret: Box::new(ret.clone()),
                    is_esc: false,
                };
                return ret;
            }
        }

        // Direct named function call (supports named/default parameters and records call mapping).
        if let ExprKind::Path { name, local: None } = &self.module.expr(callee_id).kind
            && let Some(sig) = self.fn_sigs.get(name).cloned()
        {
            let allow_extra = name == "todo";
            let (ret_ty, inst_params) =
                self.check_call_with_sig(call_id, &sig, 0, allow_extra, args, span);
            self.expr_types[callee_id.0 as usize] = Ty::Fn {
                params: inst_params,
                ret: Box::new(ret_ty.clone()),
                is_esc: false,
            };
            return ret_ty;
        }

        let callee_ty = self.synth_expr(callee_id);
        match self.table.resolve(&callee_ty) {
            Ty::Fn { params, ret, .. } => {
                if params.len() != args.len() && !params.is_empty() {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0203_TYPE_MISMATCH,
                            format!(
                                "expected {} argument(s), found {}",
                                params.len(),
                                args.len()
                            ),
                        )
                        .with_primary_label(span, "argument count mismatch"),
                    );
                }
                for (arg, (_, pty)) in args.iter().zip(params.iter()) {
                    let _ = self.check_expr(arg.expr, pty);
                }
                for arg in args.iter().skip(params.len()) {
                    let _ = self.synth_expr(arg.expr);
                }
                *ret
            }
            Ty::Error => {
                for arg in args {
                    let _ = self.synth_expr(arg.expr);
                }
                Ty::Error
            }
            other => {
                for arg in args {
                    let _ = self.synth_expr(arg.expr);
                }
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0203_TYPE_MISMATCH,
                        format!("cannot call non-function type `{other}`"),
                    )
                    .with_primary_label(span, "not callable"),
                );
                Ty::Error
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn check_call_with_sig(
        &mut self,
        call_id: ExprId,
        sig: &FnSig,
        skip_params: usize,
        allow_extra_when_empty: bool,
        args: &[kolv_hir::CallArg],
        span: Span,
    ) -> (Ty, Vec<(PassMode, Ty)>) {
        let subst = fresh_subst(&sig.generic_params, &mut self.table);
        let eff_start = skip_params.min(sig.params.len());
        let eff_params = &sig.params[eff_start..];
        let def_start = skip_params.min(sig.default_exprs.len());
        let eff_defaults = &sig.default_exprs[def_start..];
        let inst_params: Vec<(PassMode, Ty)> = eff_params
            .iter()
            .map(|(_, m, t)| (*m, substitute_params(t, &subst)))
            .collect();

        let mut assigned: Vec<Option<usize>> = vec![None; eff_params.len()];
        let mut mapping: Vec<usize> = Vec::with_capacity(args.len());
        let mut saw_label = false;

        for (arg_idx, arg) in args.iter().enumerate() {
            if let Some(lbl) = &arg.label {
                saw_label = true;
                if let Some(pidx) = eff_params.iter().position(|(pname, _, _)| pname == lbl) {
                    if assigned[pidx].is_some() {
                        self.diagnostics.push(
                            Diagnostic::error(
                                codes::E0232_INVALID_DEFAULT_PARAM,
                                format!("duplicate argument for parameter `{lbl}`"),
                            )
                            .with_primary_label(arg.span, "parameter already specified")
                            .with_concept(ConceptTag::TypeBoundary),
                        );
                        let _ = self.synth_expr(arg.expr);
                    } else {
                        assigned[pidx] = Some(arg_idx);
                        mapping.push(pidx);
                        let expected = substitute_params(&eff_params[pidx].2, &subst);
                        let _ = self.check_expr(arg.expr, &expected);
                    }
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0232_INVALID_DEFAULT_PARAM,
                            format!("unknown parameter label `{lbl}`"),
                        )
                        .with_primary_label(arg.span, "no parameter with this name")
                        .with_concept(ConceptTag::TypeBoundary),
                    );
                    let _ = self.synth_expr(arg.expr);
                }
            } else {
                if saw_label {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0232_INVALID_DEFAULT_PARAM,
                            "positional argument cannot follow a labeled argument",
                        )
                        .with_primary_label(
                            arg.span,
                            "add parameter label or move before labeled args",
                        )
                        .with_concept(ConceptTag::TypeBoundary),
                    );
                }
                let pidx = arg_idx;
                if pidx < eff_params.len() && assigned[pidx].is_none() {
                    assigned[pidx] = Some(arg_idx);
                    mapping.push(pidx);
                    let expected = substitute_params(&eff_params[pidx].2, &subst);
                    let _ = self.check_expr(arg.expr, &expected);
                } else {
                    let _ = self.synth_expr(arg.expr);
                }
            }
        }

        let skip_arity = eff_params.is_empty() && allow_extra_when_empty;
        if !skip_arity {
            if args.len() > eff_params.len() {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0203_TYPE_MISMATCH,
                        format!(
                            "expected at most {} argument(s), found {}",
                            eff_params.len(),
                            args.len()
                        ),
                    )
                    .with_primary_label(span, "too many arguments"),
                );
            }
            for (pidx, slot) in assigned.iter().enumerate() {
                if slot.is_none() && eff_defaults.get(pidx).copied().flatten().is_none() {
                    let pname = &eff_params[pidx].0;
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0203_TYPE_MISMATCH,
                            format!("missing required argument `{pname}`"),
                        )
                        .with_primary_label(
                            span,
                            format!("required parameter `{pname}` not supplied"),
                        ),
                    );
                }
            }
        }

        self.call_arg_params.insert(call_id, mapping);
        (substitute_params(&sig.ret, &subst), inst_params)
    }

    #[allow(clippy::too_many_arguments)]
    fn synth_method_call(
        &mut self,
        call_id: ExprId,
        base_expr: ExprId,
        base_ty: &Ty,
        method: &str,
        args: &[kolv_hir::CallArg],
        hint: Option<&Ty>,
        span: Span,
    ) -> Option<Ty> {
        let resolved = self.table.resolve(base_ty);
        if resolved == Ty::Str {
            return match method {
                "len" => Some(Ty::Int),
                "as_bytes" => Some(Ty::Named {
                    name: "Slice".to_owned(),
                    args: vec![Ty::U8],
                }),
                _ => None,
            };
        }
        if resolved.is_numeric() {
            let conv = match method {
                "to_f64" | "sqrt" => Some(Ty::F64),
                "to_f32" => Some(Ty::F32),
                "to_int" | "to_i64" => Some(Ty::Int),
                "to_i32" => Some(Ty::I32),
                "to_u64" => Some(Ty::U64),
                "to_u8" => Some(Ty::U8),
                _ => None,
            };
            if conv.is_some() {
                return conv;
            }
        }
        if let Ty::DynTrait(tr) = &resolved {
            if let Some(methods) = self.traits.traits.get(tr).cloned()
                && let Some(msig) = methods.iter().find(|m| m.name == method)
            {
                for (arg, (_, pkey)) in args.iter().zip(msig.params.iter().skip(1)) {
                    let pty = Self::resolve_trait_type_key(pkey);
                    let _ = self.check_expr(arg.expr, &pty);
                }
                for arg in args.iter().skip(msig.params.len().saturating_sub(1)) {
                    let _ = self.synth_expr(arg.expr);
                }
                return Some(Self::resolve_trait_type_key(&msig.ret));
            }
            return None;
        }
        if let Ty::Named { name, args: targs } = resolved {
            if let Some(ty) =
                self.synth_collection_method(base_expr, &name, &targs, method, args, hint, span)
            {
                return Some(ty);
            }
            if let Some(ty) = self.synth_runtime_method(&name, &targs, method, args, hint) {
                return Some(ty);
            }
            if let Some(sig) = self
                .impl_methods
                .get(&(name.clone(), method.to_owned()))
                .cloned()
            {
                let (ret_ty, _) = self.check_call_with_sig(call_id, &sig, 1, false, args, span);
                return Some(ret_ty);
            }
        }

        // Fall back to top-level method/function signature lookup for user types.
        if let Some(sig) = self.fn_sigs.get(method).cloned() {
            let (ret_ty, _) = self.check_call_with_sig(call_id, &sig, 1, false, args, span);
            return Some(ret_ty);
        }

        None
    }

    fn resolve_trait_type_key(key: &str) -> Ty {
        let trimmed = key.trim();
        match trimmed {
            "()" => Ty::Unit,
            "Int" => Ty::Int,
            "U8" => Ty::U8,
            "U16" => Ty::U16,
            "U32" => Ty::U32,
            "U64" => Ty::U64,
            "I8" => Ty::I8,
            "I16" => Ty::I16,
            "I32" => Ty::I32,
            "I64" => Ty::I64,
            "F32" => Ty::F32,
            "F64" => Ty::F64,
            "Bool" => Ty::Bool,
            "Str" => Ty::Str,
            "<ty>" => Ty::Error,
            _ => {
                if let Some(lbr) = trimmed.find('[')
                    && let Some(rbr) = trimmed.rfind(']')
                {
                    let base = trimmed[..lbr].trim().to_owned();
                    let inner = &trimmed[lbr + 1..rbr];
                    let args = inner.split(',').map(Self::resolve_trait_type_key).collect();
                    Ty::Named { name: base, args }
                } else {
                    Ty::Named {
                        name: trimmed.to_owned(),
                        args: Vec::new(),
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn synth_collection_method(
        &mut self,
        base_expr: ExprId,
        name: &str,
        targs: &[Ty],
        method: &str,
        args: &[kolv_hir::CallArg],
        hint: Option<&Ty>,
        span: Span,
    ) -> Option<Ty> {
        match (name, method) {
            ("Vec", "new") => {
                let elem = targs
                    .first()
                    .cloned()
                    .or_else(|| match hint {
                        Some(Ty::Named { name: hn, args: ha }) if hn == "Vec" => {
                            ha.first().cloned()
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| self.table.fresh());
                Some(Ty::Named {
                    name: "Vec".to_owned(),
                    args: vec![elem],
                })
            }
            ("Vec", "push") => {
                self.check_target_mutability(base_expr, span);
                let elem = targs.first().cloned().unwrap_or_else(|| self.table.fresh());
                if let Some(a) = args.first() {
                    let _ = self.check_expr(a.expr, &elem);
                }
                Some(Ty::Unit)
            }
            ("Vec", "as_slice") => {
                let elem = targs.first().cloned().unwrap_or_else(|| self.table.fresh());
                Some(Ty::Named {
                    name: "Slice".to_owned(),
                    args: vec![elem],
                })
            }
            (n, "len") if n == "Vec" || Self::is_zero_copy_view_name(n) => Some(Ty::Int),
            ("Map", "new") => {
                let k = targs.first().cloned().unwrap_or_else(|| self.table.fresh());
                let v = targs.get(1).cloned().unwrap_or_else(|| self.table.fresh());
                Some(Ty::Named {
                    name: "Map".to_owned(),
                    args: vec![k, v],
                })
            }
            ("Map", "entry") => {
                self.check_target_mutability(base_expr, span);
                let k = targs.first().cloned().unwrap_or_else(|| self.table.fresh());
                let v = targs.get(1).cloned().unwrap_or_else(|| self.table.fresh());
                for arg in args {
                    if arg.label.as_deref() == Some("default") {
                        let _ = self.check_expr(arg.expr, &v);
                    } else {
                        let _ = self.check_expr(arg.expr, &k);
                    }
                }
                Some(v)
            }
            ("Arena", "insert") => {
                self.check_target_mutability(base_expr, span);
                let elem = targs.first().cloned().unwrap_or_else(|| self.table.fresh());
                if let Some(a) = args.first() {
                    let _ = self.check_expr(a.expr, &elem);
                }
                Some(Ty::Named {
                    name: "Id".to_owned(),
                    args: vec![elem],
                })
            }
            ("Arena", "view") => {
                let elem = targs.first().cloned().unwrap_or_else(|| self.table.fresh());
                let out = hint.cloned().unwrap_or_else(|| self.table.fresh());
                let cb_ty = Ty::Fn {
                    params: vec![(
                        PassMode::In,
                        Ty::Named {
                            name: "ArenaView".to_owned(),
                            args: vec![elem],
                        },
                    )],
                    ret: Box::new(out.clone()),
                    is_esc: false,
                };
                if let Some(a) = args.first() {
                    let _ = self.check_expr(a.expr, &cb_ty);
                }
                Some(out)
            }
            ("ArenaView", "fold") => {
                let elem = targs.first().cloned().unwrap_or_else(|| self.table.fresh());
                let acc_ty = match args.first() {
                    Some(a) => self.synth_expr(a.expr),
                    None => self.table.fresh(),
                };
                let cb_ty = Ty::Fn {
                    params: vec![(PassMode::In, acc_ty.clone()), (PassMode::In, elem)],
                    ret: Box::new(acc_ty.clone()),
                    is_esc: false,
                };
                if let Some(cb) = args.get(1) {
                    let _ = self.check_expr(cb.expr, &cb_ty);
                }
                Some(acc_ty)
            }
            _ => None,
        }
    }

    fn synth_runtime_method(
        &mut self,
        name: &str,
        targs: &[Ty],
        method: &str,
        args: &[kolv_hir::CallArg],
        hint: Option<&Ty>,
    ) -> Option<Ty> {
        if name == "File" {
            return self.synth_file_method(method, args);
        }
        match (name, method) {
            ("parallel", "scope") => {
                let out = hint.cloned().unwrap_or_else(|| self.table.fresh());
                let cb_ty = Ty::Fn {
                    params: vec![(
                        PassMode::In,
                        Ty::Named {
                            name: "Scope".to_owned(),
                            args: Vec::new(),
                        },
                    )],
                    ret: Box::new(out.clone()),
                    is_esc: false,
                };
                if let Some(a) = args.first() {
                    let _ = self.check_expr(a.expr, &cb_ty);
                }
                Some(out)
            }
            ("Scope", "fork") => {
                let out = self.table.fresh();
                let cb_ty = Ty::Fn {
                    params: Vec::new(),
                    ret: Box::new(out.clone()),
                    is_esc: false,
                };
                if let Some(a) = args.first()
                    && let Ty::Fn { ret, .. } = self.check_expr(a.expr, &cb_ty)
                {
                    return Some(Ty::Named {
                        name: "Task".to_owned(),
                        args: vec![*ret],
                    });
                }
                Some(Ty::Named {
                    name: "Task".to_owned(),
                    args: vec![out],
                })
            }
            ("Task", "join") => Some(targs.first().cloned().unwrap_or_else(|| self.table.fresh())),
            ("Capsule" | "Shared", "new") => {
                let inner = match args.first() {
                    Some(a) => self.synth_expr(a.expr),
                    None => self.table.fresh(),
                };
                Some(Ty::Named {
                    name: name.to_owned(),
                    args: vec![inner],
                })
            }
            ("Shared", "lock") => {
                let Some(Ty::Named {
                    name: cap_name,
                    args: cap_args,
                }) = targs.first()
                else {
                    return None;
                };
                if cap_name != "Capsule" {
                    return None;
                }
                let inner = cap_args
                    .first()
                    .cloned()
                    .unwrap_or_else(|| self.table.fresh());
                let out = hint.cloned().unwrap_or_else(|| self.table.fresh());
                let cb_ty = Ty::Fn {
                    params: vec![(PassMode::Inout, inner)],
                    ret: Box::new(out.clone()),
                    is_esc: false,
                };
                if let Some(a) = args.first() {
                    let _ = self.check_expr(a.expr, &cb_ty);
                }
                Some(out)
            }
            _ => None,
        }
    }

    fn synth_file_method(&mut self, method: &str, args: &[kolv_hir::CallArg]) -> Option<Ty> {
        let io_result = |ok_ty: Ty| Ty::Named {
            name: "Result".to_owned(),
            args: vec![
                ok_ty,
                Ty::Named {
                    name: "IoError".to_owned(),
                    args: Vec::new(),
                },
            ],
        };
        match method {
            "create" => {
                if let Some(a) = args.first() {
                    let _ = self.check_expr(a.expr, &Ty::Str);
                }
                Some(io_result(Ty::Named {
                    name: "File".to_owned(),
                    args: Vec::new(),
                }))
            }
            "flush" => Some(io_result(Ty::Unit)),
            "write_all" => {
                if let Some(a) = args.first() {
                    let _ = self.check_expr(
                        a.expr,
                        &Ty::Named {
                            name: "Slice".to_owned(),
                            args: vec![Ty::U8],
                        },
                    );
                }
                Some(io_result(Ty::Unit))
            }
            _ => None,
        }
    }

    fn synth_field(&mut self, base_ty: &Ty, field: &str, span: Span) -> Ty {
        let resolved = self.table.resolve(base_ty);
        match &resolved {
            Ty::Named { name, .. } => {
                if let Some(fields) = self.structs.get(name)
                    && let Some((_, fty)) = fields.iter().find(|(fnm, _)| fnm == field)
                {
                    return fty.clone();
                }
                // Static methods handled in `synth_call`; return placeholder Fn/Named.
                if Self::is_zero_copy_view_name(name.as_str())
                    || matches!(
                        name.as_str(),
                        "Vec"
                            | "Map"
                            | "Arena"
                            | "Shared"
                            | "Capsule"
                            | "File"
                            | "parallel"
                            | "Scope"
                            | "Task"
                            | "ArenaView"
                    )
                {
                    return self.table.fresh();
                }
            }
            Ty::Error | Ty::Infer(_) => return self.table.fresh(),
            _ => {}
        }
        self.diagnostics.push(
            Diagnostic::error(
                codes::E0202_UNKNOWN_IDENT,
                format!("no field `{field}` on type `{resolved}`"),
            )
            .with_primary_label(span, "unknown field"),
        );
        Ty::Error
    }

    fn synth_index(&mut self, base: ExprId, args: &[ExprId], span: Span) -> Ty {
        // Recognize generic type constructor syntax like `Map[Str, Int].new()`.
        if let ExprKind::Path { name, local: None } = &self.module.expr(base).kind
            && self.is_known_named_type(name)
        {
            let type_args: Vec<Ty> = args
                .iter()
                .map(|&aid| self.eval_type_arg_expr(aid))
                .collect();
            let constructed = Ty::Named {
                name: name.clone(),
                args: type_args,
            };
            self.expr_types[base.0 as usize] = constructed.clone();
            return constructed;
        }

        let base_ty = self.synth_expr(base);
        let arg_tys: Vec<Ty> = args.iter().map(|&a| self.synth_expr(a)).collect();
        let is_range = arg_tys
            .first()
            .is_some_and(|t| matches!(t, Ty::Named { name, .. } if name == "Range"));

        match self.table.resolve(&base_ty) {
            Ty::Named { name, args: targs }
                if name == "Vec" || Self::is_zero_copy_view_name(&name) =>
            {
                let elem = targs
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| self.table.fresh());
                if is_range {
                    Ty::Named {
                        name: "Slice".to_owned(),
                        args: vec![elem],
                    }
                } else {
                    elem
                }
            }
            Ty::Named { name, args: targs } if name == "Arena" => {
                let elem = targs
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| self.table.fresh());
                if let Some(arg0) = arg_tys.first() {
                    let expected_id = Ty::Named {
                        name: "Id".to_owned(),
                        args: vec![elem.clone()],
                    };
                    self.table
                        .unify(&expected_id, arg0, span, &mut self.diagnostics);
                }
                elem
            }
            Ty::Named { name, args: targs } if name == "Map" => {
                let k = targs.first().cloned().unwrap_or_else(|| self.table.fresh());
                let v = targs.get(1).cloned().unwrap_or_else(|| self.table.fresh());
                if let Some(arg0) = arg_tys.first() {
                    self.table.unify(&k, arg0, span, &mut self.diagnostics);
                }
                v
            }
            Ty::Error => Ty::Error,
            other => {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0203_TYPE_MISMATCH,
                        format!("cannot index into type `{other}`"),
                    )
                    .with_primary_label(span, "type does not support indexing"),
                );
                Ty::Error
            }
        }
    }

    fn eval_type_arg_expr(&mut self, eid: ExprId) -> Ty {
        let expr = self.module.expr(eid).clone();
        match expr.kind {
            ExprKind::Path { name, .. } => match name.as_str() {
                "Int" => Ty::Int,
                "I8" => Ty::I8,
                "I16" => Ty::I16,
                "I32" => Ty::I32,
                "I64" => Ty::I64,
                "U8" => Ty::U8,
                "U16" => Ty::U16,
                "U32" => Ty::U32,
                "U64" => Ty::U64,
                "F32" => Ty::F32,
                "F64" => Ty::F64,
                "Bool" => Ty::Bool,
                "Str" => Ty::Str,
                "RawPtr" => Ty::Named {
                    name: "RawPtr".to_owned(),
                    args: Vec::new(),
                },
                _ => Ty::Named {
                    name,
                    args: Vec::new(),
                },
            },
            ExprKind::Index { base, args } => {
                if let ExprKind::Path { name, .. } = &self.module.expr(base).kind {
                    Ty::Named {
                        name: name.clone(),
                        args: args.iter().map(|&a| self.eval_type_arg_expr(a)).collect(),
                    }
                } else {
                    Ty::Error
                }
            }
            _ => Ty::Error,
        }
    }

    fn build_ctor_subst(
        &mut self,
        enum_name: &str,
        gps: &[String],
        scrutinee_ty: &Ty,
    ) -> FxHashMap<String, Ty> {
        let mut map = FxHashMap::default();
        if let Ty::Named { name, args } = scrutinee_ty
            && name == enum_name
        {
            for (g, a) in gps.iter().zip(args.iter()) {
                map.insert(g.clone(), a.clone());
            }
        }
        for g in gps {
            map.entry(g.clone()).or_insert_with(|| self.table.fresh());
        }
        map
    }

    fn is_pod_ty(&self, ty: &Ty, visiting: &mut FxHashSet<String>) -> bool {
        match ty {
            Ty::Error
            | Ty::Int
            | Ty::U8
            | Ty::U16
            | Ty::U32
            | Ty::U64
            | Ty::I8
            | Ty::I16
            | Ty::I32
            | Ty::I64
            | Ty::F32
            | Ty::F64
            | Ty::Bool => true,
            Ty::Named { name, .. } if matches!(name.as_str(), "Id" | "RawPtr") => true,
            Ty::Named { name, args } if args.is_empty() && self.repr_c_structs.contains(name) => {
                if !visiting.insert(name.clone()) {
                    return false;
                }
                let ok = self
                    .structs
                    .get(name)
                    .is_some_and(|fs| fs.iter().all(|(_, ft)| self.is_pod_ty(ft, visiting)));
                visiting.remove(name);
                ok
            }
            _ => false,
        }
    }

    fn validate_repr_c_structs(&mut self) {
        let structs = self.module.structs.clone();
        for st in &structs {
            if !st.is_repr_c {
                continue;
            }
            if !st.generic_params.is_empty() {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0231_NON_POD_REPR_C,
                        format!(
                            "`@repr(C)` struct `{}` cannot have generic parameters",
                            st.name
                        ),
                    )
                    .with_primary_label(st.span, "remove generic parameters from `@repr(C)` struct")
                    .with_concept(ConceptTag::TypeBoundary),
                );
            }
            let Some(field_tys) = self.structs.get(&st.name).cloned() else {
                continue;
            };
            let mut visiting = FxHashSet::default();
            visiting.insert(st.name.clone());
            for (hir_f, (_, fty)) in st.fields.iter().zip(field_tys.iter()) {
                if !self.is_pod_ty(fty, &mut visiting) {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0231_NON_POD_REPR_C,
                            format!(
                                "`@repr(C)` struct `{}` field `{}` has non-POD type `{fty}`",
                                st.name, hir_f.name
                            ),
                        )
                        .with_primary_label(
                            hir_f.span,
                            "only scalars, `RawPtr`, `Id`, and `@repr(C)` structs are allowed",
                        )
                        .with_concept(ConceptTag::TypeBoundary),
                    );
                }
            }
        }
    }

    fn is_ffi_ty(&self, ty: &Ty, allow_unit: bool) -> bool {
        match ty {
            Ty::Unit => allow_unit,
            Ty::Error
            | Ty::Int
            | Ty::U8
            | Ty::U16
            | Ty::U32
            | Ty::U64
            | Ty::I8
            | Ty::I16
            | Ty::I32
            | Ty::I64
            | Ty::F32
            | Ty::F64
            | Ty::Bool => true,
            Ty::Named { name, .. }
                if matches!(
                    name.as_str(),
                    "Id" | "RawPtr"
                        | "Slice"
                        | "ArrowArrayView"
                        | "ArrowDeviceArray"
                        | "ArrowStream"
                        | "DlPackTensor"
                ) =>
            {
                true
            }
            Ty::Named { name, args } if args.is_empty() && self.repr_c_structs.contains(name) => {
                true
            }
            Ty::Fn {
                params,
                ret,
                is_esc: false,
            } => params.iter().all(|(_, p)| self.is_ffi_ty(p, false)) && self.is_ffi_ty(ret, true),
            _ => false,
        }
    }

    fn validate_ffi_signatures(&mut self) {
        let functions = self.module.functions.clone();
        for func in &functions {
            if func.extern_symbol.is_none() && func.export_symbol.is_none() {
                continue;
            }
            if func.extern_symbol.is_some() && func.export_symbol.is_some() {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0230_INVALID_FFI_TYPE,
                        format!(
                            "function `{}` cannot have both `@extern` and `@export`",
                            func.name
                        ),
                    )
                    .with_primary_label(func.span, "conflicting FFI attributes")
                    .with_concept(ConceptTag::TypeBoundary),
                );
            }
            if !func.generic_params.is_empty() {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0230_INVALID_FFI_TYPE,
                        format!(
                            "FFI function `{}` cannot declare generic type parameters",
                            func.name
                        ),
                    )
                    .with_primary_label(func.span, "remove generic parameters for C ABI")
                    .with_concept(ConceptTag::TypeBoundary),
                );
            }
            let Some(sig) = self.fn_sigs.get(&func.name).cloned() else {
                continue;
            };
            for (hir_p, (_, _, pty)) in func.params.iter().zip(sig.params.iter()) {
                if !self.is_ffi_ty(pty, false) {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0230_INVALID_FFI_TYPE,
                            format!(
                                "FFI parameter `{}` has non-C-ABI type `{pty}`",
                                hir_p.name
                            ),
                        )
                        .with_primary_label(
                            hir_p.span,
                            "use FFI-safe scalar, `RawPtr`, `Slice`, `@repr(C)` struct, or `fn` pointer",
                        )
                        .with_concept(ConceptTag::TypeBoundary),
                    );
                }
            }
            if !self.is_ffi_ty(&sig.ret, true) {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0230_INVALID_FFI_TYPE,
                        format!(
                            "FFI function `{}` has non-C-ABI return type `{}`",
                            func.name, sig.ret
                        ),
                    )
                    .with_primary_label(func.span, "return type is not FFI-safe")
                    .with_concept(ConceptTag::TypeBoundary),
                );
            }
        }
    }
}

fn fresh_subst(gps: &[String], table: &mut InferTable) -> FxHashMap<String, Ty> {
    let mut map = FxHashMap::default();
    for g in gps {
        map.insert(g.clone(), table.fresh());
    }
    map
}

fn substitute_params(ty: &Ty, subst: &FxHashMap<String, Ty>) -> Ty {
    match ty {
        Ty::Param(name) => subst
            .get(name)
            .cloned()
            .unwrap_or_else(|| Ty::Param(name.clone())),
        Ty::Named { name, args } => Ty::Named {
            name: name.clone(),
            args: args.iter().map(|a| substitute_params(a, subst)).collect(),
        },
        Ty::Tuple(elems) => Ty::Tuple(elems.iter().map(|e| substitute_params(e, subst)).collect()),
        Ty::Fn {
            params,
            ret,
            is_esc,
        } => Ty::Fn {
            params: params
                .iter()
                .map(|(m, t)| (*m, substitute_params(t, subst)))
                .collect(),
            ret: Box::new(substitute_params(ret, subst)),
            is_esc: *is_esc,
        },
        other => other.clone(),
    }
}

fn expr_root_local(module: &HirModule, id: ExprId) -> Option<kolv_hir::LocalId> {
    match &module.expr(id).kind {
        ExprKind::Path { local, .. } => *local,
        ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => {
            expr_root_local(module, *base)
        }
        _ => None,
    }
}

fn block_ends_in_return(module: &HirModule, stmts: &[StmtId]) -> bool {
    let Some(&last) = stmts.last() else {
        return false;
    };
    matches!(module.stmt(last).kind, StmtKind::Return { .. })
}
