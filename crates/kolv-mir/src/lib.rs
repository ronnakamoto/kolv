//! Kolv Mid-level IR (MIR), monomorphization, DPS/TRMC, Lobster/Perceus RC, and verifier.

pub mod dps_trmc;
pub mod ir;
pub mod lower;
pub mod mono;
pub mod perceus;
pub mod stats;
pub mod verify;

use std::sync::Arc;

use kolv_cap::{CapCheckResult, check_module_safety, verify_module};
use kolv_db::{Cancelled, Database};
use kolv_diag::Diagnostic;
use kolv_hir::{HirModule, ModuleInterface, lower_file, lower_source, module_interface};
use kolv_span::FileId;
use kolv_types::{TypecheckResult, typecheck_hir, typecheck_module};

pub use ir::{
    BlockId, CFieldLayout, CStructLayout, ExternalFnSummary, InstKind, Layout, LocalKind,
    LocalSlot, LocalSlotInfo, MirBlock, MirExternFn, MirFn, MirInst, MirModule, MirParam,
    MirVtable, ParamOwnership, PassTag, Provenance, Terminator, ValueId, c_struct_layout,
    layout_of, local_kind_of,
};
pub use stats::{ExplainSite, ExplainStats, FnExplainStats};
pub use verify::{MirVerifyError, verify_module as verify_mir_module};

/// Output of full MIR lowering, optimization, verification, and provenance extraction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MirCompileResult {
    pub module: MirModule,
    pub stats: ExplainStats,
    pub diagnostics: Vec<Diagnostic>,
}

/// Lowers checked HIR through monomorphization, DPS/TRMC, and Lobster/Perceus passes.
pub fn lower_and_optimize_mir(
    hir: &HirModule,
    imports: &[&ModuleInterface],
    types: &TypecheckResult,
    safety: &CapCheckResult,
) -> MirModule {
    lower_and_optimize_mir_with_summaries(hir, imports, types, safety, &[])
}

/// Lowers checked HIR using imported `.ksum` callee summaries for cross-module RC elision.
pub fn lower_and_optimize_mir_with_summaries(
    hir: &HirModule,
    imports: &[&ModuleInterface],
    types: &TypecheckResult,
    safety: &CapCheckResult,
    external_summaries: &[ExternalFnSummary],
) -> MirModule {
    let mut mir = lower::lower_hir_to_mir(hir, imports, types, safety);
    mono::monomorphize_and_devirtualize(&mut mir);
    dps_trmc::run_dps_and_trmc(&mut mir);
    perceus::run_lobster_and_perceus_with_summaries(&mut mir, external_summaries);

    #[cfg(debug_assertions)]
    if let Err(errs) = verify::verify_module(&mir) {
        panic!("MIR structural verification invariant failed: {errs:?}");
    }

    mir
}

/// Standalone single-file helper running syntax -> HIR -> types -> safety -> optimized MIR.
pub fn compile_mir_source(file: FileId, source: &str) -> MirCompileResult {
    let lowered = lower_source(file, source);
    let typed = typecheck_hir(&lowered.module, &[]);
    let safety = check_module_safety(&lowered.module, &typed);

    let mut diagnostics = lowered.diagnostics;
    diagnostics.extend(typed.diagnostics.clone());
    diagnostics.extend(safety.diagnostics.clone());

    let module = lower_and_optimize_mir(&lowered.module, &[], &typed, &safety);
    let stats = ExplainStats::collect(&module);

    MirCompileResult {
        module,
        stats,
        diagnostics,
    }
}

/// Incremental Salsa-memoized MIR lowering query.
pub fn mir_module(
    db: &Database,
    file: FileId,
    imports: Vec<FileId>,
) -> Result<Arc<MirCompileResult>, Cancelled> {
    db.try_memoized("mir_module", (file, imports), |db, (fid, imps)| {
        let Ok(lowered) = lower_file(db, fid) else {
            return empty_compile_result(Vec::new());
        };
        let Ok(typed) = typecheck_module(db, fid, imps.clone()) else {
            return empty_compile_result(lowered.diagnostics.clone());
        };
        let Ok(safety) = verify_module(db, fid, imps.clone()) else {
            return empty_compile_result(typed.diagnostics.clone());
        };

        let mut iface_arcs = Vec::with_capacity(imps.len());
        for dep in imps {
            if let Ok(iface) = module_interface(db, dep) {
                iface_arcs.push(iface);
            }
        }
        let iface_refs: Vec<&ModuleInterface> = iface_arcs.iter().map(Arc::as_ref).collect();

        let module = lower_and_optimize_mir(&lowered.module, &iface_refs, &typed, &safety);
        let stats = ExplainStats::collect(&module);

        let mut diagnostics = lowered.diagnostics.clone();
        diagnostics.extend(typed.diagnostics.clone());
        diagnostics.extend(safety.diagnostics.clone());

        MirCompileResult {
            module,
            stats,
            diagnostics,
        }
    })
}

fn empty_compile_result(diagnostics: Vec<Diagnostic>) -> MirCompileResult {
    MirCompileResult {
        module: MirModule {
            structs: rustc_hash::FxHashMap::default(),
            repr_c_structs: rustc_hash::FxHashSet::default(),
            enums: rustc_hash::FxHashMap::default(),
            strings: Vec::new(),
            traits: rustc_hash::FxHashMap::default(),
            vtables: Vec::new(),
            extern_fns: Vec::new(),
            functions: Vec::new(),
        },
        stats: ExplainStats::default(),
        diagnostics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kolv_db::ModuleId;

    #[test]
    fn golden_mir_invariants_across_all_plan_programs() {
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

        let fib_mir = mir_module(&db, f_fib, vec![]).expect("ok");
        assert!(fib_mir.diagnostics.is_empty(), "{:?}", fib_mir.diagnostics);
        let fib_stats = fib_mir.stats.get_fn("fib").expect("fib stats");
        assert_eq!(fib_stats.total_rc_ops(), 0);
        assert_eq!(fib_stats.fresh_allocs, 0);

        let b_mir = mir_module(&db, f_bundle, vec![prelude]).expect("ok");
        assert!(b_mir.diagnostics.is_empty(), "{:?}", b_mir.diagnostics);

        let matmul_stats = b_mir.stats.get_fn("matmul").expect("matmul stats");
        assert_eq!(matmul_stats.total_rc_ops(), 0);
        assert_eq!(matmul_stats.fresh_allocs, 0);

        let append_stats = b_mir.stats.get_fn("append_metric").expect("append stats");
        assert_eq!(append_stats.cow_checks, 0);

        let mirror_stats = b_mir.stats.get_fn("mirror").expect("mirror stats");
        assert!(mirror_stats.uses_trmc, "mirror should be TRMC-lowered");
        assert!(mirror_stats.reuse_sites >= 2, "{mirror_stats:?}");
        assert_eq!(mirror_stats.fresh_allocs, 0);
        let mirror_dump = b_mir
            .module
            .functions
            .iter()
            .find(|f| f.name == "mirror")
            .expect("mirror fn")
            .dump();
        assert!(mirror_dump.contains("[trmc"), "{mirror_dump}");
        assert!(mirror_dump.contains("perceus.reset"), "{mirror_dump}");
        assert!(mirror_dump.contains("perceus.reuse"), "{mirror_dump}");
        assert!(mirror_dump.contains("dps.write"), "{mirror_dump}");
        assert!(!mirror_dump.contains("alloc.enum"), "{mirror_dump}");

        let a_mir = mir_module(&db, f_arena, vec![]).expect("ok");
        assert!(a_mir.diagnostics.is_empty(), "{:?}", a_mir.diagnostics);
        assert!(
            a_mir
                .module
                .vtables
                .iter()
                .any(|vt| vt.trait_name == "Drawable"),
            "expected dyn Drawable vtable in {:?}",
            a_mir.module.vtables
        );
        assert!(
            a_mir
                .stats
                .get_fn("total_degree")
                .expect("total_degree")
                .arena_views
                >= 1
        );
        assert!(
            a_mir
                .stats
                .get_fn("write_record")
                .expect("write_record")
                .defer_edges
                >= 1
        );

        let p_mir = mir_module(&db, f_parallel, vec![prelude]).expect("ok");
        assert!(p_mir.diagnostics.is_empty(), "{:?}", p_mir.diagnostics);
        let hit_stats = p_mir.stats.get_fn("record_hit").expect("record_hit");
        assert_eq!(hit_stats.detach_if_shared, 0);
    }

    #[test]
    fn dyn_trait_dispatch_and_vtable_generation_passes_verifier() {
        use kolv_span::Span;
        use kolv_types::Ty;

        let span = Span::empty(FileId(30), 0);
        let concrete_ty = Ty::Named {
            name: "Circle".to_owned(),
            args: Vec::new(),
        };
        let dyn_ty = Ty::DynTrait("Drawable".to_owned());
        let mut mir = MirModule {
            structs: rustc_hash::FxHashMap::from_iter([(
                "Circle".to_owned(),
                vec![("r".to_owned(), Ty::F64)],
            )]),
            repr_c_structs: rustc_hash::FxHashSet::default(),
            enums: rustc_hash::FxHashMap::default(),
            strings: Vec::new(),
            traits: rustc_hash::FxHashMap::default(),
            vtables: Vec::new(),
            extern_fns: Vec::new(),
            functions: vec![MirFn {
                name: "draw_circle".to_owned(),
                export_symbol: None,
                is_closure: false,
                closure_capture_tys: Vec::new(),
                generic_params: Vec::new(),
                params: Vec::new(),
                ret_ty: Ty::Unit,
                is_fip: false,
                uses_dps: false,
                uses_trmc: false,
                locals: Vec::new(),
                value_types: vec![Ty::F64, concrete_ty.clone(), dyn_ty.clone(), Ty::Unit],
                blocks: vec![MirBlock {
                    id: BlockId(0),
                    label: "entry".to_owned(),
                    params: Vec::new(),
                    insts: vec![
                        MirInst {
                            result: Some(ValueId(0)),
                            ty: Ty::F64,
                            kind: InstKind::ConstFloat(1.0f64.to_bits()),
                            span,
                            origin: Provenance::new(PassTag::Lowering, "radius"),
                        },
                        MirInst {
                            result: Some(ValueId(1)),
                            ty: concrete_ty,
                            kind: InstKind::AllocStruct {
                                name: "Circle".to_owned(),
                                fields: vec![("r".to_owned(), ValueId(0))],
                            },
                            span,
                            origin: Provenance::new(PassTag::Lowering, "circle"),
                        },
                        MirInst {
                            result: Some(ValueId(2)),
                            ty: dyn_ty,
                            kind: InstKind::MakeDynObject {
                                concrete_ty: "Circle".to_owned(),
                                trait_name: "Drawable".to_owned(),
                                value: ValueId(1),
                            },
                            span,
                            origin: Provenance::new(PassTag::Lowering, "coerce dyn"),
                        },
                        MirInst {
                            result: Some(ValueId(3)),
                            ty: Ty::Unit,
                            kind: InstKind::CallDynTrait {
                                trait_name: "Drawable".to_owned(),
                                method: "draw".to_owned(),
                                receiver: ValueId(2),
                                args: Vec::new(),
                            },
                            span,
                            origin: Provenance::new(PassTag::Lowering, "dynamic call"),
                        },
                    ],
                    term: Terminator::Return(None),
                    is_defer_cleanup: false,
                }],
                entry: BlockId(0),
                capsule_exit_meta: Vec::new(),
            }],
        };

        mono::monomorphize_and_devirtualize(&mut mir);
        dps_trmc::run_dps_and_trmc(&mut mir);
        perceus::run_lobster_and_perceus(&mut mir);
        verify_mir_module(&mir).expect("verified MIR");

        assert_eq!(mir.vtables.len(), 1);
        assert_eq!(mir.vtables[0].concrete_ty, "Circle");
        assert_eq!(mir.vtables[0].trait_name, "Drawable");
        assert_eq!(mir.vtables[0].methods, vec!["draw".to_owned()]);
        let stats = ExplainStats::collect(&mir);
        assert_eq!(
            stats.get_fn("draw_circle").expect("draw_circle").dyn_calls,
            1
        );
    }

    #[test]
    fn dps_monomorphization_and_capsule_detach_golden_checks() {
        let src = include_str!("../../../tests/ui/mir/dps_trmc_capsule.kolv");
        let res = compile_mir_source(FileId(25), src);
        assert!(res.diagnostics.is_empty(), "{:?}", res.diagnostics);

        let meta_stats = res.stats.get_fn("make_meta").expect("make_meta");
        assert!(meta_stats.uses_dps, "struct > 16B should lower via DPS");
        assert_eq!(
            meta_stats.fresh_allocs, 0,
            "DPS struct return should not heap-allocate"
        );
        assert_eq!(meta_stats.dps_writes, 3);

        // Monomorphized specialization replaces generic template cleanly.
        assert!(
            res.module
                .functions
                .iter()
                .any(|f| f.name.starts_with("generic_id__")),
            "expected monomorphized function in {}",
            res.module.dump()
        );

        // Copied Str from Capsule.lock inserts DetachIfShared; removed Option[Str] does not.
        assert_eq!(
            res.stats
                .get_fn("pop_owned_str")
                .expect("pop")
                .detach_if_shared,
            1
        );
        assert_eq!(
            res.stats
                .get_fn("remove_owned_str")
                .expect("remove")
                .detach_if_shared,
            0
        );
    }

    #[test]
    fn structural_verifier_property_test_across_120_mixed_programs() {
        for idx in 0..120u32 {
            let threshold = (idx % 7) + 2;
            let prog = match idx % 4 {
                0 => format!(
                    "fn compute_{idx}(n: Int) -> Int:\n    var acc = 0\n    for i in 0..n:\n        if i < {threshold}:\n            acc += i * 2\n        else:\n            acc += 1\n    return acc\n"
                ),
                1 => format!(
                    "struct Pair{idx}:\n    a: Int\n    b: Int\n    c: Int\n\nfn mk_{idx}(x: Int) -> Pair{idx}:\n    return Pair{idx}(a: x, b: x + 1, c: x + {threshold})\n"
                ),
                2 => format!(
                    "enum Node{idx}:\n    Tip(Int)\n    Branch(Node{idx}, Node{idx})\n\n@fip\nfn flip_{idx}(take t: Node{idx}) -> Node{idx}:\n    match t:\n        Tip(v) => Tip(v + {threshold})\n        Branch(l, r) => Branch(flip_{idx}(take r), flip_{idx}(take l))\n"
                ),
                _ => format!(
                    "fn guarded_{idx}(cap: in Shared[Capsule[Map[Str, Str]]], k: in Str) -> Str:\n    return cap.lock(|m: inout Map[Str, Str]|\n        return m[k]\n    )\n"
                ),
            };
            let out = compile_mir_source(FileId(100 + idx), &prog);
            assert!(
                out.diagnostics.is_empty(),
                "program {idx} diagnostics: {:?}\nsource:\n{prog}",
                out.diagnostics
            );
            verify_mir_module(&out.module).unwrap_or_else(|e| {
                panic!(
                    "program {idx} failed MIR verifier: {e:?}\n{}",
                    out.module.dump()
                )
            });
        }
    }

    #[test]
    fn temporary_match_scrutinee_is_not_dropped_before_switch_tag() {
        let src = "fn parse_pos(n: Int) -> Result[Int, Str]:\n    if n < 0:\n        return Err(\"neg\")\n    return Ok(n * 2)\n\nfn main() -> Int:\n    match parse_pos(21):\n        Ok(v) => v\n        Err(_e) => -1\n";
        let out = compile_mir_source(FileId(199), src);
        assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
        verify_mir_module(&out.module).expect("valid MIR");

        let main_fn = out
            .module
            .functions
            .iter()
            .find(|f| f.name == "main")
            .expect("main fn");
        let switch_bb = main_fn
            .blocks
            .iter()
            .find(|b| matches!(b.term, Terminator::SwitchTag { .. }))
            .expect("SwitchTag block");
        assert!(
            !switch_bb
                .insts
                .iter()
                .any(|i| matches!(i.kind, InstKind::RcDecLocal(_))),
            "SwitchTag block must not drop scrutinee before switching: {}",
            main_fn.dump()
        );
        let Terminator::SwitchTag { arms, .. } = &switch_bb.term else {
            unreachable!();
        };
        for (_, arm_bb) in arms {
            let arm = &main_fn.blocks[arm_bb.0 as usize];
            let proj_idx = arm
                .insts
                .iter()
                .position(|i| matches!(i.kind, InstKind::FieldProj { .. }))
                .expect("FieldProj in match arm");
            let dec_idx = arm
                .insts
                .iter()
                .position(|i| matches!(i.kind, InstKind::RcDecLocal(_)))
                .expect("post-use RcDecLocal in match arm");
            assert!(
                dec_idx > proj_idx,
                "scrutinee RcDecLocal must follow FieldProj in arm {}: {}",
                arm.label,
                main_fn.dump()
            );
        }
    }

    #[test]
    fn owned_tree_local_after_fip_take_emits_single_return_drop() {
        let src = "enum Tree:\n    Leaf(Int)\n    Node(Tree, Tree)\n\n@fip\nfn mirror(take t: Tree) -> Tree:\n    match t:\n        Leaf(v) => Leaf(v)\n        Node(l, r) => Node(mirror(take r), mirror(take l))\n\nfn left_val(t: in Tree) -> Int:\n    match t:\n        Leaf(v) => v\n        Node(l, _r) => left_val(l)\n\nfn main() -> Int:\n    let t = Node(Node(Leaf(1), Leaf(2)), Node(Leaf(3), Leaf(4)))\n    let m = mirror(take t)\n    return left_val(m)\n";
        let out = compile_mir_source(FileId(200), src);
        assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
        verify_mir_module(&out.module).expect("valid MIR");

        let main_fn = out
            .module
            .functions
            .iter()
            .find(|f| f.name == "main")
            .expect("main fn");
        let main_stats = out.stats.get_fn("main").expect("main stats");
        assert_eq!(
            main_stats.rc_dec_local,
            1,
            "expected exactly one scope drop for `m` (not consumed `t`):\n{}",
            main_fn.dump()
        );
    }
}
