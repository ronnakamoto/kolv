//! Machine- and human-readable ownership, RC, `@fip`, and COW detach reporter (`kolv explain`).

pub mod json;
pub mod report;

use kolv_cap::{CapCheckResult, check_module_safety};
use kolv_hir::lower_source;
use kolv_mir::{ExplainStats, MirModule, lower_and_optimize_mir};
use kolv_span::SourceMap;
use kolv_types::typecheck_hir;

pub use json::render_json;
pub use report::{
    ExplainLineSite, ExplainReport, FnExplainReport, ParamRepr, build_explain_report, render_text,
};

/// Explains one standalone source file end to end from source -> HIR -> types -> safety -> MIR.
pub fn explain_source(path: &str, source: &str, fn_filter: Option<&str>) -> ExplainReport {
    let mut source_map = SourceMap::new();
    let fid = source_map.add_file(path, source);
    let hir = lower_source(fid, source);
    let types = typecheck_hir(&hir.module, &[]);
    let safety = check_module_safety(&hir.module, &types);
    let mir = lower_and_optimize_mir(&hir.module, &[], &types, &safety);
    let stats = ExplainStats::collect(&mir);

    build_explain_report(path, &source_map, &mir, &stats, &safety, fn_filter)
}

/// Explains already-compiled MIR alongside precomputed safety and optimization statistics.
pub fn explain_compiled(
    file_path: &str,
    source_map: &SourceMap,
    mir: &MirModule,
    stats: &ExplainStats,
    safety: &CapCheckResult,
    fn_filter: Option<&str>,
) -> ExplainReport {
    build_explain_report(file_path, source_map, mir, stats, safety, fn_filter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explains_fib_append_metric_fip_mirror_and_capsule_detach() {
        let fib_rep = explain_source(
            "01_fib.kolv",
            include_str!("../../../tests/ui/parser/01_fib.kolv"),
            None,
        );
        assert_eq!(fib_rep.functions[0].rc_ops, 0);
        assert_eq!(fib_rep.functions[0].fresh_allocs, 0);

        let src = "\
enum Tree:
    Leaf(Int)
    Node(Tree, Tree)

fn append_metric(table: inout Map[Str, Vec[F64]], key: in Str, val: F64):
    table.entry(key, default: Vec.new()).push(val)

@fip
fn mirror(take tree: Tree) -> Tree:
    match tree:
        Leaf(v) => Leaf(v)
        Node(l, r) => Node(mirror(take r), mirror(take l))

fn pop_owned_str(c: in Shared[Capsule[Map[Str, Str]]], k: in Str) -> Str:
    return c.lock(|m: inout Map[Str, Str]|
        return m[k]
    )
";
        let rep = explain_source("mix.kolv", src, None);
        let text = render_text(&rep);
        assert!(text.contains("kolv explain: mix.kolv"), "{text}");

        let append = rep
            .functions
            .iter()
            .find(|f| f.fn_name == "append_metric")
            .expect("append");
        assert_eq!(append.cow_checks, 0);
        assert!(append.params[0].repr.contains("MutPtr"));

        let mirror = rep
            .functions
            .iter()
            .find(|f| f.fn_name == "mirror")
            .expect("mirror");
        assert!(mirror.is_fip);
        assert!(mirror.uses_trmc);
        assert!(mirror.fip_status.starts_with("PASS:"), "{mirror:?}");
        assert!(mirror.reuse_sites >= 2);
        assert_eq!(mirror.fresh_allocs, 0);

        let pop = rep
            .functions
            .iter()
            .find(|f| f.fn_name == "pop_owned_str")
            .expect("pop");
        assert_eq!(pop.detach_if_shared, 1);
        assert!(pop.sites.iter().any(|s| s.pass == "capsule" && s.line >= 1));

        let json_str = render_json(&rep);
        let round: ExplainReport = serde_json::from_str(&json_str).expect("valid json");
        assert_eq!(round, rep);
    }

    #[test]
    fn explains_repr_c_pod_struct_zero_rc_zero_alloc() {
        let src = "\
@repr(C)
struct PodQuad:
    x: F32
    y: F32
    w: F32
    h: F32
    rgba: U32
    flags: U8

fn quad_area(q: PodQuad) -> F32:
    return q.w * q.h
";
        let rep = explain_source("pod.kolv", src, None);
        let qa = rep
            .functions
            .iter()
            .find(|f| f.fn_name == "quad_area")
            .expect("quad_area");
        assert_eq!(qa.rc_ops, 0);
        assert_eq!(qa.fresh_allocs, 0);
        assert!(qa.params[0].repr.contains("@repr(C)"), "{:?}", qa.params);
    }
}
