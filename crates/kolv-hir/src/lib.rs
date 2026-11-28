//! High-Level Intermediate Representation (HIR), Method Bundle resolution, and acyclicity verification.

pub mod acyclic_adt;
pub mod bundle;
pub mod hir;
pub mod lower;

use std::sync::Arc;

use kolv_db::{Cancelled, Database};
use kolv_diag::Diagnostic;
use kolv_span::FileId;
use kolv_syntax::parse_file;

pub use bundle::BundleEntry;
pub use hir::{
    AssignOp, BinaryOp, BundleId, CallArg, ClosureParam, EnumId, ExprId, ExprKind, FnId,
    FnSigSummary, HirBundle, HirBundleArm, HirEnum, HirEnumVariant, HirExpr, HirFn,
    HirGenericParam, HirImpl, HirImport, HirModule, HirParam, HirPat, HirStmt, HirStruct,
    HirStructField, HirTopBinding, HirTrait, ImplId, Literal, LocalId, LocalInfo, MatchArm,
    ModuleInterface, PatId, PatKind, StmtId, StmtKind, StructId, TraitId, TypeExpr, UnaryOp,
};

/// Result of lowering a CST module into HIR.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LowerResult {
    pub module: HirModule,
    pub diagnostics: Vec<Diagnostic>,
}

/// Lowers `file` into HIR via incremental query memoization.
pub fn lower_file(db: &Database, file: FileId) -> Result<Arc<LowerResult>, Cancelled> {
    db.try_memoized("lower_file", file, |db, fid| {
        let Ok(parsed) = parse_file(db, fid) else {
            return LowerResult {
                module: empty_module(),
                diagnostics: Vec::new(),
            };
        };
        let root = parsed.syntax(fid);
        let out = lower::lower_cst(&root);
        let mut diagnostics = parsed.diagnostics.clone();
        diagnostics.extend(out.diagnostics);
        LowerResult {
            module: out.module,
            diagnostics,
        }
    })
}

/// Extracts only exported signatures from `file`, cutting off downstream invalidation on body edits.
pub fn module_interface(db: &Database, file: FileId) -> Result<Arc<ModuleInterface>, Cancelled> {
    db.try_memoized("module_interface", file, |db, fid| {
        let Ok(lowered) = lower_file(db, fid) else {
            return empty_module().interface();
        };
        lowered.module.interface()
    })
}

/// Direct non-DB lowering helper for standalone tests and tools.
pub fn lower_source(file: FileId, source: &str) -> LowerResult {
    let parsed = kolv_syntax::parse(file, source);
    let root = parsed.syntax(file);
    let out = lower::lower_cst(&root);
    let mut diagnostics = parsed.diagnostics;
    diagnostics.extend(out.diagnostics);
    LowerResult {
        module: out.module,
        diagnostics,
    }
}

fn empty_module() -> HirModule {
    HirModule {
        imports: Vec::new(),
        structs: Vec::new(),
        enums: Vec::new(),
        traits: Vec::new(),
        impls: Vec::new(),
        bundles: Vec::new(),
        functions: Vec::new(),
        top_bindings: Vec::new(),
        locals: Vec::new(),
        exprs: Vec::new(),
        stmts: Vec::new(),
        pats: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kolv_db::{ModuleId, QueryEvent};
    use kolv_diag::codes;

    #[test]
    fn lowers_all_plan_fixtures_cleanly() {
        let samples = [
            include_str!("../../../tests/ui/parser/01_fib.kolv"),
            include_str!("../../../tests/ui/parser/02_bundle_matmul.kolv"),
            include_str!("../../../tests/ui/parser/03_arena_with.kolv"),
            include_str!("../../../tests/ui/parser/04_parallel_capsule.kolv"),
            include_str!("../../../tests/ui/parser/05_ffi_repr_c_defaults.kolv"),
        ];
        for (idx, src) in samples.iter().enumerate() {
            let res = lower_source(FileId(idx as u32), src);
            assert!(
                res.diagnostics.is_empty(),
                "fixture {idx} diagnostics: {:?}",
                res.diagnostics
            );
        }
    }

    #[test]
    fn rejects_cyclic_value_struct_and_allows_arena_or_enum() {
        let cyclic = "struct BadNode:\n    val: Int\n    next: BadNode\n";
        let res = lower_source(FileId(0), cyclic);
        assert!(
            res.diagnostics
                .iter()
                .any(|d| d.code == codes::E0205_CYCLIC_ADT)
        );

        let ok = "struct GoodNode:\n    edges: Vec[Id[GoodNode]]\n\nenum Tree:\n    Leaf(Int)\n    Node(Tree, Tree)\n";
        let res_ok = lower_source(FileId(1), ok);
        assert!(res_ok.diagnostics.is_empty(), "{:?}", res_ok.diagnostics);

        let diag = res
            .diagnostics
            .iter()
            .find(|d| d.code == codes::E0205_CYCLIC_ADT)
            .expect("cyclic diag");
        assert_ne!(diag.fixits.len(), 0);
        let fixed = kolv_diag::apply_edits(cyclic, &diag.fixits[0].edits).expect("apply");
        assert!(fixed.contains("next: Id[BadNode]"), "{fixed}");
        let res_fixed = lower_source(FileId(2), &fixed);
        assert!(
            res_fixed.diagnostics.is_empty(),
            "{:?}",
            res_fixed.diagnostics
        );
    }

    #[test]
    fn rejects_missing_boundary_param_type() {
        let src = "fn add(x, y: Int) -> Int:\n    return x + y\n";
        let res = lower_source(FileId(0), src);
        assert!(
            res.diagnostics
                .iter()
                .any(|d| d.code == codes::E0201_MISSING_BOUNDARY_TYPE)
        );
    }

    #[test]
    fn module_interface_early_cutoff_on_body_edit() {
        let db = Database::new();
        db.enable_event_log(true);
        let fid = FileId(0);
        db.set_source(
            fid,
            "lib.kolv",
            "fn scale(x: Int) -> Int:\n    return x * 2\n",
            ModuleId(0),
        );
        let iface1 = module_interface(&db, fid).expect("iface");
        let _ = db.take_events();

        // Change body only; boundary signature is unchanged.
        db.set_source(
            fid,
            "lib.kolv",
            "fn scale(x: Int) -> Int:\n    let y = x + 1\n    return y * 2\n",
            ModuleId(0),
        );
        let iface2 = module_interface(&db, fid).expect("iface");
        assert_eq!(iface1, iface2);
        let events = db.take_events();
        assert!(events.iter().any(|e| matches!(
            e,
            QueryEvent::WillExecute {
                query: "module_interface",
                ..
            }
        )));
    }
}
