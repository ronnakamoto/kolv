//! Bidirectional local type inference, trait coherence, and match exhaustiveness checking.

pub mod bidir;
pub mod exhaustiveness;
pub mod traits;
pub mod ty;
pub mod unify;

use std::sync::Arc;

use kolv_db::{Cancelled, Database};
use kolv_diag::Diagnostic;
use kolv_hir::{HirModule, ModuleInterface, lower_file, lower_source, module_interface};
use kolv_span::FileId;
use rustc_hash::{FxHashMap, FxHashSet};

pub use bidir::{BundleSig, FnSig, TypeChecker};
pub use traits::{TraitMethodSig, TraitRegistry, check_traits_and_coherence};
pub use ty::Ty;

/// Complete typechecking output for one module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypecheckResult {
    pub expr_types: Vec<Ty>,
    pub local_types: Vec<Ty>,
    pub fn_sigs: FxHashMap<String, FnSig>,
    pub impl_methods: FxHashMap<(String, String), FnSig>,
    pub repr_c_structs: FxHashSet<String>,
    pub traits: FxHashMap<String, Vec<TraitMethodSig>>,
    pub trait_impls: FxHashSet<(String, String)>,
    pub call_arg_params: FxHashMap<kolv_hir::ExprId, Vec<usize>>,
    pub enum_ctors: FxHashSet<String>,
    pub diagnostics: Vec<Diagnostic>,
}

impl std::hash::Hash for TypecheckResult {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.expr_types.hash(state);
        self.local_types.hash(state);
        self.enum_ctors.len().hash(state);
        self.impl_methods.len().hash(state);
        self.repr_c_structs.len().hash(state);
        self.trait_impls.len().hash(state);
        self.call_arg_params.len().hash(state);
        self.diagnostics.len().hash(state);
        for d in &self.diagnostics {
            d.code.hash(state);
            d.message.hash(state);
        }
    }
}

/// Typechecks an already lowered [`HirModule`] against zero or more imported [`ModuleInterface`]s.
pub fn typecheck_hir(module: &HirModule, imports: &[&ModuleInterface]) -> TypecheckResult {
    let mut diagnostics = Vec::new();
    let traits = check_traits_and_coherence(module, imports, &mut diagnostics);
    let mut tc = TypeChecker::new(module, imports, traits);
    tc.run();
    diagnostics.extend(tc.diagnostics);

    TypecheckResult {
        expr_types: tc.expr_types,
        local_types: tc.local_types,
        fn_sigs: tc.fn_sigs,
        impl_methods: tc.impl_methods,
        repr_c_structs: tc.repr_c_structs,
        traits: tc.traits.traits,
        trait_impls: tc.traits.impls,
        call_arg_params: tc.call_arg_params,
        enum_ctors: tc.ctor_to_enum.keys().cloned().collect(),
        diagnostics,
    }
}

/// Standalone single-file typechecker helper.
pub fn typecheck_source(file: FileId, source: &str) -> TypecheckResult {
    let lowered = lower_source(file, source);
    let mut out = typecheck_hir(&lowered.module, &[]);
    let mut diags = lowered.diagnostics;
    diags.extend(out.diagnostics);
    out.diagnostics = diags;
    out
}

/// Incremental Salsa-memoized module typecheck depending only on [`module_interface`] for imports.
pub fn typecheck_module(
    db: &Database,
    file: FileId,
    imports: Vec<FileId>,
) -> Result<Arc<TypecheckResult>, Cancelled> {
    db.try_memoized("typecheck_module", (file, imports), |db, (fid, imps)| {
        let Ok(lowered) = lower_file(db, fid) else {
            return TypecheckResult {
                expr_types: Vec::new(),
                local_types: Vec::new(),
                fn_sigs: FxHashMap::default(),
                impl_methods: FxHashMap::default(),
                repr_c_structs: FxHashSet::default(),
                traits: FxHashMap::default(),
                trait_impls: FxHashSet::default(),
                call_arg_params: FxHashMap::default(),
                enum_ctors: FxHashSet::default(),
                diagnostics: Vec::new(),
            };
        };
        let mut iface_arcs = Vec::with_capacity(imps.len());
        for dep in imps {
            if let Ok(iface) = module_interface(db, dep) {
                iface_arcs.push(iface);
            }
        }
        let iface_refs: Vec<&ModuleInterface> = iface_arcs.iter().map(Arc::as_ref).collect();
        let mut res = typecheck_hir(&lowered.module, &iface_refs);
        let mut diags = lowered.diagnostics.clone();
        diags.extend(res.diagnostics);
        res.diagnostics = diags;
        res
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kolv_db::{ModuleId, QueryEvent};
    use kolv_diag::codes;
    use std::time::Instant;

    #[test]
    fn typechecks_all_plan_v3_programs_with_shared_workspace_prelude() {
        let db = Database::new();
        let prelude = FileId(10);
        let f_fib = FileId(0);
        let f_bundle = FileId(1);
        let f_arena = FileId(2);
        let f_parallel = FileId(3);

        db.set_source(
            prelude,
            "workspace_prelude.kolv",
            include_str!("../../../tests/ui/types/workspace_prelude.kolv"),
            ModuleId(10),
        );
        db.set_source(
            f_fib,
            "01_fib.kolv",
            include_str!("../../../tests/ui/parser/01_fib.kolv"),
            ModuleId(0),
        );
        db.set_source(
            f_bundle,
            "02_bundle_matmul.kolv",
            include_str!("../../../tests/ui/parser/02_bundle_matmul.kolv"),
            ModuleId(1),
        );
        db.set_source(
            f_arena,
            "03_arena_with.kolv",
            include_str!("../../../tests/ui/parser/03_arena_with.kolv"),
            ModuleId(2),
        );
        db.set_source(
            f_parallel,
            "04_parallel_capsule.kolv",
            include_str!("../../../tests/ui/parser/04_parallel_capsule.kolv"),
            ModuleId(3),
        );

        for (name, fid, deps) in [
            ("fib", f_fib, vec![]),
            ("bundle_matmul", f_bundle, vec![prelude]),
            ("arena_with", f_arena, vec![]),
            ("parallel_capsule", f_parallel, vec![prelude]),
        ] {
            let res = typecheck_module(&db, fid, deps).expect("not cancelled");
            assert!(
                res.diagnostics.is_empty(),
                "{name} produced type diagnostics: {:?}",
                res.diagnostics
            );
        }
    }

    #[test]
    fn salsa_early_cutoff_skips_downstream_typecheck_on_body_edit() {
        let db = Database::new();
        db.enable_event_log(true);
        let dep = FileId(0);
        let app = FileId(1);

        db.set_source(
            dep,
            "dep.kolv",
            "fn helper(x: Int) -> Int:\n    return x + 1\n",
            ModuleId(0),
        );
        db.set_source(
            app,
            "app.kolv",
            "fn main() -> Int:\n    return helper(10)\n",
            ModuleId(1),
        );

        let r1 = typecheck_module(&db, app, vec![dep]).expect("ok");
        assert!(r1.diagnostics.is_empty(), "{:?}", r1.diagnostics);
        let _ = db.take_events();

        // Edit body of dep without changing signature.
        db.set_source(
            dep,
            "dep.kolv",
            "fn helper(x: Int) -> Int:\n    let t = x * 3\n    return t - 1\n",
            ModuleId(0),
        );

        let r2 = typecheck_module(&db, app, vec![dep]).expect("ok");
        assert!(r2.diagnostics.is_empty(), "{:?}", r2.diagnostics);

        let events = db.take_events();
        assert!(
            events.iter().any(|e| matches!(
                e,
                QueryEvent::ValidatedMemoized {
                    query: "typecheck_module",
                    ..
                }
            )),
            "expected ValidatedMemoized for app: {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(
                e,
                QueryEvent::WillExecute {
                    query: "typecheck_module",
                    ..
                }
            )),
            "downstream typecheck_module must NOT re-execute: {events:?}"
        );
    }

    #[test]
    fn rejects_implicit_coercion_let_mutation_and_non_exhaustive_match() {
        let bad_coerce = "fn mix(x: Int) -> F64:\n    return x\n";
        let r1 = typecheck_source(FileId(0), bad_coerce);
        assert!(
            r1.diagnostics
                .iter()
                .any(|d| d.code == codes::E0203_TYPE_MISMATCH && !d.fixits.is_empty())
        );

        let bad_let = "fn mut_let():\n    let xs = Vec[Int].new()\n    xs.push(1)\n";
        let r2 = typecheck_source(FileId(1), bad_let);
        assert!(
            r2.diagnostics
                .iter()
                .any(|d| d.code == codes::E0210_IMMUTABLE_BINDING && !d.fixits.is_empty())
        );

        let bad_match = "enum Color:\n    Red\n    Green\n    Blue\n\nfn code(c: Color) -> Int:\n    match c:\n        Red => 1\n        Green => 2\n";
        let r3 = typecheck_source(FileId(2), bad_match);
        assert!(
            r3.diagnostics
                .iter()
                .any(|d| d.code == codes::E0212_NON_EXHAUSTIVE_MATCH && d.message.contains("Blue"))
        );
    }

    #[test]
    fn rejects_duplicate_trait_impl_and_invalid_try() {
        let bad_trait = "trait Show:\n    fn show(in self) -> Str\n\nstruct A:\n    x: Int\n\nimpl Show for A:\n    fn show(in self) -> Str:\n        return \"a\"\n\nimpl Show for A:\n    fn show(in self) -> Str:\n        return \"b\"\n";
        let r1 = typecheck_source(FileId(0), bad_trait);
        assert!(
            r1.diagnostics
                .iter()
                .any(|d| d.code == codes::E0215_TRAIT_COHERENCE)
        );

        let bad_try = "fn bad() -> Int:\n    return 5?\n";
        let r2 = typecheck_source(FileId(1), bad_try);
        assert!(
            r2.diagnostics
                .iter()
                .any(|d| d.code == codes::E0220_INVALID_TRY)
        );
    }

    #[test]
    fn deeply_nested_expressions_typecheck_in_linear_time() {
        let mut expr = "1".to_owned();
        for _ in 0..35 {
            expr = format!("({expr} + 1)");
        }
        let src = format!("fn deep() -> Int:\n    return {expr}\n");
        let t0 = Instant::now();
        let res = typecheck_source(FileId(0), &src);
        let elapsed = t0.elapsed();
        assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
        assert!(
            elapsed.as_millis() < 50,
            "nested inference took too long: {elapsed:?}"
        );
    }

    #[test]
    fn fixits_for_let_mutation_coercion_try_and_match_roundtrip() {
        let mut_let = "fn mut_let():\n    let xs = Vec[Int].new()\n    xs.push(1)\n";
        let r1 = typecheck_source(FileId(0), mut_let);
        let d1 = r1
            .diagnostics
            .iter()
            .find(|d| d.code == codes::E0210_IMMUTABLE_BINDING)
            .expect("E0210");
        let fixed1 = kolv_diag::apply_edits(mut_let, &d1.fixits[0].edits).expect("apply let->var");
        assert!(fixed1.contains("var xs ="), "{fixed1}");
        assert_eq!(typecheck_source(FileId(0), &fixed1).diagnostics.len(), 0);

        let bad_coerce = "fn mix(x: Int) -> F64:\n    return x\n";
        let r2 = typecheck_source(FileId(1), bad_coerce);
        let d2 = r2
            .diagnostics
            .iter()
            .find(|d| d.code == codes::E0203_TYPE_MISMATCH)
            .expect("E0203");
        let fixed2 =
            kolv_diag::apply_edits(bad_coerce, &d2.fixits[0].edits).expect("apply .to_f64()");
        assert!(fixed2.contains("x.to_f64()"), "{fixed2}");
        assert_eq!(typecheck_source(FileId(1), &fixed2).diagnostics.len(), 0);

        let missing_try = "fn inner() -> Result[Int, Str]:\n    return Ok(1)\n\nfn caller() -> Result[Int, Str]:\n    let v: Int = inner()\n    return Ok(v)\n";
        let r3 = typecheck_source(FileId(2), missing_try);
        let d3 = r3
            .diagnostics
            .iter()
            .find(|d| d.code == codes::E0220_INVALID_TRY)
            .expect("E0220");
        let fixed3 = kolv_diag::apply_edits(missing_try, &d3.fixits[0].edits).expect("apply ?");
        assert!(fixed3.contains("inner()?"), "{fixed3}");
        assert!(
            typecheck_source(FileId(2), &fixed3).diagnostics.is_empty(),
            "{:?}",
            typecheck_source(FileId(2), &fixed3).diagnostics
        );

        let bad_match = "enum Color:\n    Red\n    Green\n    Blue\n\nfn code(c: Color) -> Int:\n    match c:\n        Red => 1\n        Green => 2\n";
        let r4 = typecheck_source(FileId(3), bad_match);
        let d4 = r4
            .diagnostics
            .iter()
            .find(|d| d.code == codes::E0212_NON_EXHAUSTIVE_MATCH)
            .expect("E0212");
        let fixed4 =
            kolv_diag::apply_edits(bad_match, &d4.fixits[0].edits).expect("apply match arm");
        assert!(fixed4.contains("Blue => todo()"), "{fixed4}");
        assert!(
            typecheck_source(FileId(3), &fixed4).diagnostics.is_empty(),
            "{:?}",
            typecheck_source(FileId(3), &fixed4).diagnostics
        );
    }

    #[test]
    fn gui_wo00_ffi_repr_c_defaults_and_dyn_trait() {
        let good = r#"
@repr(C)
struct Vec2:
    x: F32
    y: F32

@repr(C)
struct PodQuad:
    pos: Vec2
    w: F32
    h: F32
    rgba: U32
    flags: U8

@extern("c_add_scaled")
fn c_add_scaled(a: Int, b: I32, scale: F32) -> Int

@export("kolv_quad_w")
fn quad_w(q: in PodQuad, bias: F32 = 1.0) -> F32:
    return q.w + bias

trait Drawable:
    fn area(self) -> Int

struct Rect:
    w: Int
    h: Int

impl Drawable for Rect:
    fn area(self) -> Int:
        return self.w * self.h

fn use_dyn(d: in dyn Drawable) -> Int:
    return d.area()

fn main() -> F32:
    let q = PodQuad(pos: Vec2(x: 1.0, y: 2.0), w: 3.0, h: 4.0, rgba: 255, flags: 1)
    let a = quad_w(q)
    let b = quad_w(q, bias: 2.0)
    let r = Rect(w: 3, h: 4)
    let d: dyn Drawable = r
    let _ = use_dyn(d)
    let _ = use_dyn(r)
    return a + b
"#;
        let res = typecheck_source(FileId(10), good);
        assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
        assert!(res.repr_c_structs.contains("PodQuad"));
        assert!(res.traits.contains_key("Drawable"));

        let bad_pod = "@repr(C)\nstruct BadPod:\n    name: Str\n";
        assert!(
            typecheck_source(FileId(11), bad_pod)
                .diagnostics
                .iter()
                .any(|d| d.code == codes::E0231_NON_POD_REPR_C)
        );

        let bad_ffi = "@extern(\"c_bad\")\nfn c_bad(s: in Str) -> Int\n";
        assert!(
            typecheck_source(FileId(12), bad_ffi)
                .diagnostics
                .iter()
                .any(|d| d.code == codes::E0230_INVALID_FFI_TYPE)
        );

        let bad_ffi_esc =
            "@export(\"c_cb\")\nfn c_cb(cb: esc fn(Int) -> Int) -> Int:\n    return cb(1)\n";
        assert!(
            typecheck_source(FileId(13), bad_ffi_esc)
                .diagnostics
                .iter()
                .any(|d| d.code == codes::E0230_INVALID_FFI_TYPE)
        );

        let bad_def_order = "fn f(a: Int = 1, b: Int) -> Int:\n    return a + b\n";
        assert!(
            typecheck_source(FileId(14), bad_def_order)
                .diagnostics
                .iter()
                .any(|d| d.code == codes::E0232_INVALID_DEFAULT_PARAM)
        );

        let bad_label = "fn g(a: Int = 1, b: Int = 2) -> Int:\n    return a + b\n\nfn main() -> Int:\n    return g(nope: 3)\n";
        assert!(
            typecheck_source(FileId(15), bad_label)
                .diagnostics
                .iter()
                .any(|d| d.code == codes::E0232_INVALID_DEFAULT_PARAM)
        );

        let bad_pos_after_lbl = "fn g(a: Int = 1, b: Int = 2) -> Int:\n    return a + b\n\nfn main() -> Int:\n    return g(b: 2, 1)\n";
        assert!(
            typecheck_source(FileId(16), bad_pos_after_lbl)
                .diagnostics
                .iter()
                .any(|d| d.code == codes::E0232_INVALID_DEFAULT_PARAM)
        );
    }
}
