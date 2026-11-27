//! Static safety verification: second-class borrows, System Capless, `Capsule`, and `@fip`.

pub mod alias_hint;
pub mod borrows;
pub mod bundle_mode;
pub mod capless;
pub mod concurrency;
pub mod fip;
pub mod place;
pub mod summary;

use std::sync::Arc;

use kolv_db::{Cancelled, Database};
use kolv_diag::Diagnostic;
use kolv_hir::{ExprId, HirModule, lower_file, lower_source};
use kolv_span::FileId;
use kolv_syntax::PassMode;
use kolv_types::{TypecheckResult, typecheck_hir, typecheck_module};
use rustc_hash::FxHashMap;

pub use place::{DisjointIndexCheck, Disjointness, Place, PlaceProj};
pub use summary::{CapsuleReturnKind, FipReuseSite, FnSafetySummary};

/// Complete static safety verification output for one module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapCheckResult {
    pub bundle_modes: FxHashMap<ExprId, PassMode>,
    pub fn_summaries: FxHashMap<String, FnSafetySummary>,
    pub diagnostics: Vec<Diagnostic>,
}

impl std::hash::Hash for CapCheckResult {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.bundle_modes.len().hash(state);
        self.fn_summaries.len().hash(state);
        self.diagnostics.len().hash(state);
        for d in &self.diagnostics {
            d.code.hash(state);
            d.message.hash(state);
        }
    }
}

/// Runs all `kolv-cap` analyses on a lowered and typechecked module.
pub fn check_module_safety(module: &HirModule, types: &TypecheckResult) -> CapCheckResult {
    let mut diagnostics = Vec::new();
    let bundle_modes = bundle_mode::resolve_bundle_modes(module, types, &mut diagnostics);
    let borrow_map = borrows::check_borrows(module, types, &mut diagnostics);
    alias_hint::check_value_copy_alias_hints(module, types, &mut diagnostics);
    capless::check_captures_and_handlers(module, types, &mut diagnostics);
    let capsule_map = concurrency::check_concurrency_and_capsules(module, types, &mut diagnostics);
    let fip_map = fip::verify_fip_functions(module, types, &mut diagnostics);

    let mut fn_summaries = FxHashMap::default();
    for func in &module.functions {
        let param_modes: Vec<PassMode> = func.params.iter().map(|p| p.mode).collect();
        let reads_only = param_modes.iter().all(|m| *m == PassMode::In);
        let borrow_info = borrow_map.get(&func.name);
        let fip_info = fip_map.get(&func.name);
        let capsule_returns = capsule_map.get(&func.name).cloned().unwrap_or_default();

        fn_summaries.insert(
            func.name.clone(),
            FnSafetySummary {
                fn_name: func.name.clone(),
                param_modes,
                reads_only,
                fip_verified: fip_info.is_some_and(|f| f.verified),
                reuse_sites: fip_info.map(|f| f.reuse_sites.clone()).unwrap_or_default(),
                capsule_returns,
                disjoint_index_checks: borrow_info
                    .map(|b| b.disjoint_checks.clone())
                    .unwrap_or_default(),
                verified_arena_views: borrow_info
                    .map(|b| b.verified_arena_views.clone())
                    .unwrap_or_default(),
                bundle_call_modes: bundle_modes.clone(),
            },
        );
    }

    CapCheckResult {
        bundle_modes,
        fn_summaries,
        diagnostics,
    }
}

/// Standalone helper checking syntax + HIR + types + safety in one call.
pub fn verify_source(file: FileId, source: &str) -> CapCheckResult {
    let lowered = lower_source(file, source);
    let typed = typecheck_hir(&lowered.module, &[]);
    let mut out = check_module_safety(&lowered.module, &typed);

    let mut all = lowered.diagnostics;
    all.extend(typed.diagnostics);
    all.extend(out.diagnostics);
    out.diagnostics = all;
    out
}

/// Incremental Salsa-memoized safety check query.
pub fn verify_module(
    db: &Database,
    file: FileId,
    imports: Vec<FileId>,
) -> Result<Arc<CapCheckResult>, Cancelled> {
    db.try_memoized("verify_module", (file, imports), |db, (fid, imps)| {
        let Ok(lowered) = lower_file(db, fid) else {
            return CapCheckResult {
                bundle_modes: FxHashMap::default(),
                fn_summaries: FxHashMap::default(),
                diagnostics: Vec::new(),
            };
        };
        let Ok(typed) = typecheck_module(db, fid, imps) else {
            return CapCheckResult {
                bundle_modes: FxHashMap::default(),
                fn_summaries: FxHashMap::default(),
                diagnostics: Vec::new(),
            };
        };
        let mut out = check_module_safety(&lowered.module, &typed);
        let mut all = typed.diagnostics.clone();
        all.extend(out.diagnostics);
        out.diagnostics = all;
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kolv_db::ModuleId;
    use kolv_diag::codes;

    #[test]
    fn verifies_all_plan_v3_programs_zero_safety_errors() {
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

        let fib_res = verify_module(&db, f_fib, vec![]).expect("ok");
        assert!(fib_res.diagnostics.is_empty(), "{:?}", fib_res.diagnostics);
        assert!(fib_res.fn_summaries["fib"].reads_only);

        let b_res = verify_module(&db, f_bundle, vec![prelude]).expect("ok");
        assert!(b_res.diagnostics.is_empty(), "{:?}", b_res.diagnostics);
        let mirror = &b_res.fn_summaries["mirror"];
        assert!(mirror.fip_verified);
        assert_eq!(mirror.reuse_sites.len(), 2);

        let a_res = verify_module(&db, f_arena, vec![]).expect("ok");
        assert!(a_res.diagnostics.is_empty(), "{:?}", a_res.diagnostics);
        assert_ne!(a_res.fn_summaries["total_degree"].verified_arena_views, []);

        let p_res = verify_module(&db, f_parallel, vec![prelude]).expect("ok");
        assert!(p_res.diagnostics.is_empty(), "{:?}", p_res.diagnostics);
        let rec = &p_res.fn_summaries["record_hit"];
        assert_eq!(rec.capsule_returns.len(), 1);
        assert_eq!(rec.capsule_returns[0].1, CapsuleReturnKind::ZeroCopy);
    }

    #[test]
    fn detects_borrow_escape_overlapping_mut_and_disjoint_indices() {
        let escape = "fn leak(x: in Int) -> in Int:\n    return x\n";
        let r1 = verify_source(FileId(0), escape);
        assert!(
            r1.diagnostics
                .iter()
                .any(|d| d.code == codes::E0303_ESCAPING_BORROW)
        );

        let overlap = "fn swap_pair(a: inout Int, b: inout Int):\n    return\n\nfn bad(x: inout Int):\n    swap_pair(x, x)\n";
        let r2 = verify_source(FileId(1), overlap);
        assert!(
            r2.diagnostics
                .iter()
                .any(|d| d.code == codes::E0305_OVERLAPPING_BORROW)
        );

        let disjoint_idx = "fn swap_elem(a: inout F64, b: inout F64):\n    return\n\nfn ok(arr: inout Slice[F64], i: Int, j: Int):\n    swap_elem(arr[i], arr[j])\n";
        let r3 = verify_source(FileId(2), disjoint_idx);
        assert!(r3.diagnostics.is_empty(), "{:?}", r3.diagnostics);
        assert_eq!(r3.fn_summaries["ok"].disjoint_index_checks.len(), 1);
    }

    #[test]
    fn detects_use_after_take_escaping_closure_and_escaping_handler() {
        let use_after_take = "enum Box:\n    Val(Int)\n\nfn eat(take b: Box):\n    return\n\nfn bad(take x: Box):\n    eat(take x)\n    eat(take x)\n";
        let r1 = verify_source(FileId(0), use_after_take);
        assert!(
            r1.diagnostics
                .iter()
                .any(|d| d.code == codes::E0304_USE_AFTER_TAKE)
        );

        let esc_closure = "fn register(cb: esc fn() -> Int):\n    return\n\nfn bad(x: in Int):\n    register(|| x + 1)\n";
        let r2 = verify_source(FileId(1), esc_closure);
        assert!(
            r2.diagnostics
                .iter()
                .any(|d| d.code == codes::E0401_ESCAPING_CLOSURE_BORROW)
        );

        let esc_handler =
            "fn bad() -> Scope:\n    return parallel.scope(|s|\n        return s\n    )\n";
        let r3 = verify_source(FileId(2), esc_handler);
        assert!(
            r3.diagnostics
                .iter()
                .any(|d| d.code == codes::E0405_ESCAPING_HANDLER)
        );
    }

    #[test]
    fn detects_concurrent_mut_capture_capsule_detach_and_fip_violation() {
        let race = "fn bad():\n    var acc = Vec[Int].new()\n    parallel.scope(|s|\n        let t = s.fork(|| acc.push(1))\n    )\n";
        let r1 = verify_source(FileId(0), race);
        assert!(
            r1.diagnostics
                .iter()
                .any(|d| d.code == codes::E0601_CONCURRENT_ALIAS_MUT)
        );

        let detach_src = "fn pop_str(c: in Shared[Capsule[Map[Str, Str]]], k: in Str) -> Str:\n    return c.lock(|m: inout Map[Str, Str]|\n        return m[k]\n    )\n";
        let r2 = verify_source(FileId(1), detach_src);
        assert!(r2.diagnostics.is_empty(), "{:?}", r2.diagnostics);
        assert_eq!(
            r2.fn_summaries["pop_str"].capsule_returns[0].1,
            CapsuleReturnKind::CowDetachRequired
        );

        let fip_alias = "enum Tree:\n    Leaf(Int)\n    Node(Tree, Tree)\n\n@fip\nfn bad_mirror(take tree: Tree) -> Tree:\n    let saved = tree\n    match tree:\n        Leaf(v) => Leaf(v)\n        Node(l, r) => Node(l, r)\n";
        let r3 = verify_source(FileId(2), fip_alias);
        assert!(
            r3.diagnostics
                .iter()
                .any(|d| d.code == codes::E0501_FIP_ALLOCATION)
        );
    }

    #[test]
    fn verifies_safety_ui_fixture_disjoint_swap_and_capsule() {
        let src = include_str!("../../../tests/ui/safety/disjoint_swap_and_capsule.kolv");
        let res = verify_source(FileId(20), src);
        assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);
        assert_eq!(
            res.fn_summaries["reorder_pair"].disjoint_index_checks.len(),
            1
        );
        assert_eq!(
            res.fn_summaries["bump_counter"].capsule_returns,
            vec![(
                res.fn_summaries["bump_counter"].capsule_returns[0].0,
                CapsuleReturnKind::ZeroCopy
            )]
        );
    }

    #[test]
    fn fixits_for_inout_escape_fip_and_value_copy_hint() {
        let missing_inout =
            "fn bump(x: inout Int):\n    return\n\nfn caller(y: in Int):\n    bump(y)\n";
        let r1 = verify_source(FileId(30), missing_inout);
        let d1 = r1
            .diagnostics
            .iter()
            .find(|d| d.code == codes::E0302_MISSING_INOUT)
            .expect("E0302");
        let fixed1 =
            kolv_diag::apply_edits(missing_inout, &d1.fixits[0].edits).expect("apply inout");
        assert!(fixed1.contains("caller(y: inout Int)"), "{fixed1}");
        assert_eq!(verify_source(FileId(30), &fixed1).diagnostics.len(), 0);

        let esc = "fn leak(x: in Int) -> in Int:\n    return x\n";
        let r2 = verify_source(FileId(31), esc);
        let d2 = r2
            .diagnostics
            .iter()
            .find(|d| d.code == codes::E0303_ESCAPING_BORROW)
            .expect("E0303");
        let fixed2 = kolv_diag::apply_edits(esc, &d2.fixits[0].edits).expect("apply owned ret");
        assert!(fixed2.contains("-> Int:"), "{fixed2}");
        assert_eq!(verify_source(FileId(31), &fixed2).diagnostics.len(), 0);

        let fip_alias = "enum Tree:\n    Leaf(Int)\n    Node(Tree, Tree)\n\n@fip\nfn bad_mirror(take tree: Tree) -> Tree:\n    let saved = tree\n    match tree:\n        Leaf(v) => Leaf(v)\n        Node(l, r) => Node(l, r)\n";
        let r3 = verify_source(FileId(32), fip_alias);
        let d3 = r3
            .diagnostics
            .iter()
            .find(|d| d.code == codes::E0501_FIP_ALLOCATION)
            .expect("E0501");
        assert!(
            d3.labels
                .iter()
                .any(|l| l.message.contains("retaining alias"))
        );
        let fixed3 =
            kolv_diag::apply_edits(fip_alias, &d3.fixits[0].edits).expect("apply remove alias");
        assert_eq!(verify_source(FileId(32), &fixed3).diagnostics.len(), 0);

        let py_copy = "fn py_habit() -> Int:\n    var a = [1, 2]\n    var b = a\n    b.push(3)\n    return a.len()\n";
        let r4 = verify_source(FileId(33), py_copy);
        assert!(
            r4.diagnostics
                .iter()
                .any(|d| d.code == codes::N0301_VALUE_COPY_HINT),
            "{:?}",
            r4.diagnostics
        );
    }
}
