//! Cranelift AOT object emission and native JIT execution backend for Kolv MIR.

pub mod abi;
pub mod aot;
pub mod jit;
pub mod lower;

use kolv_cap::check_module_safety;
use kolv_hir::lower_source;
use kolv_mir::{MirModule, lower_and_optimize_mir};
use kolv_span::FileId;
use kolv_types::typecheck_hir;
use thiserror::Error;

pub use aot::{AotArtifact, emit_aot_object, emit_clif_ir};
pub use jit::{JitEngine, JitResult};

/// Errors raised while lowering MIR to Cranelift IR, verifying, or linking host code.
#[derive(Debug, Error)]
pub enum CodegenError {
    #[error("frontend errors in source:\n{0}")]
    Frontend(String),
    #[error("Cranelift module error: {0}")]
    Module(Box<cranelift_module::ModuleError>),
    #[error("Cranelift verification failed: {0}")]
    Verify(String),
    #[error("MIR lowering error: {0}")]
    Lower(String),
    #[error("Cranelift backend error: {0}")]
    Backend(String),
    #[error("missing JIT symbol `{0}`")]
    MissingSymbol(String),
}

impl From<cranelift_module::ModuleError> for CodegenError {
    fn from(err: cranelift_module::ModuleError) -> Self {
        Self::Module(Box::new(err))
    }
}

/// Parses, typechecks, verifies safety, and lowers `source` to verified optimized MIR.
pub fn compile_source_to_mir(file: FileId, source: &str) -> Result<MirModule, CodegenError> {
    let lowered = lower_source(file, source);
    let types = typecheck_hir(&lowered.module, &[]);
    let safety = check_module_safety(&lowered.module, &types);

    let mut errors = Vec::new();
    for d in lowered
        .diagnostics
        .iter()
        .chain(types.diagnostics.iter())
        .chain(safety.diagnostics.iter())
    {
        if d.severity == kolv_diag::Severity::Error {
            errors.push(format!("[{}] {}", d.code, d.message));
        }
    }
    if !errors.is_empty() {
        return Err(CodegenError::Frontend(errors.join("\n")));
    }

    Ok(lower_and_optimize_mir(
        &lowered.module,
        &[],
        &types,
        &safety,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kolv_rt_core::mem::{kolv_alloc_count, kolv_reset_alloc_count};
    use std::sync::Mutex;

    static RT_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn jit_computes_recursive_fibonacci() {
        let src = "fn fib(n: Int) -> Int:\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nfn main() -> Int:\n    return fib(20)\n";
        let mir = compile_source_to_mir(FileId(1), src).expect("mir");
        let jit = JitEngine::compile(&mir).expect("jit");
        assert_eq!(jit.call_i64_0("main").expect("run"), 6765);
    }

    #[test]
    fn jit_handles_floats_and_cow_list_indexing() {
        let src = "fn dot_three() -> F64:\n    var xs: Vec[F64] = [1.5, 2.0, 4.0]\n    xs[1] = 3.0\n    var acc: F64 = 0.0\n    for i in 0..3:\n        acc += xs[i] * 2.0\n    return acc\n";
        let mir = compile_source_to_mir(FileId(2), src).expect("mir");
        let jit = JitEngine::compile(&mir).expect("jit");
        let v = jit.call_f64_0("dot_three").expect("run");
        assert!((v - 17.0).abs() < 1e-9, "got {v}");
    }

    #[test]
    fn jit_handles_dps_struct_return_and_field_projection() {
        let src = "struct Box3:\n    x: Int\n    y: Int\n    z: Int\n\nfn make_box(a: Int) -> Box3:\n    return Box3(x: a, y: a + 10, z: a * 2)\n\nfn main() -> Int:\n    let b = make_box(7)\n    return b.x + b.y + b.z\n";
        let mir = compile_source_to_mir(FileId(3), src).expect("mir");
        assert!(
            mir.functions
                .iter()
                .any(|f| f.name == "make_box" && f.uses_dps)
        );
        let jit = JitEngine::compile(&mir).expect("jit");
        assert_eq!(jit.call_i64_0("main").expect("run"), 7 + 17 + 14);
    }

    #[test]
    fn jit_fip_trmc_mirror_executes_with_zero_allocs() {
        let _guard = RT_TEST_LOCK.lock().expect("lock");
        let src = "enum Tree:\n    Leaf(Int)\n    Node(Tree, Tree)\n\nfn build(depth: Int, v: Int) -> Tree:\n    if depth <= 0:\n        return Leaf(v)\n    return Node(build(depth - 1, v * 2), build(depth - 1, v * 2 + 1))\n\n@fip\nfn mirror(take t: Tree) -> Tree:\n    match t:\n        Leaf(v) => Leaf(v)\n        Node(l, r) => Node(mirror(take r), mirror(take l))\n\nfn leftmost(t: in Tree) -> Int:\n    match t:\n        Leaf(v) => v\n        Node(l, _r) => leftmost(l)\n\nfn rightmost(t: in Tree) -> Int:\n    match t:\n        Leaf(v) => v\n        Node(_l, r) => rightmost(r)\n";
        let mir = compile_source_to_mir(FileId(4), src).expect("mir");
        let jit = JitEngine::compile(&mir).expect("jit");

        let tree = jit.call_i64_2("build", 4, 1).expect("build tree");
        let orig_left = jit.call_i64_1("leftmost", tree).expect("leftmost");
        let orig_right = jit.call_i64_1("rightmost", tree).expect("rightmost");
        assert_ne!(orig_left, orig_right);

        kolv_reset_alloc_count();
        let mirrored = jit.call_i64_1("mirror", tree).expect("mirror");
        assert_eq!(
            kolv_alloc_count(),
            0,
            "@fip mirror must allocate 0 heap objects"
        );
        assert_eq!(
            jit.call_i64_1("leftmost", mirrored).expect("m left"),
            orig_right
        );
        assert_eq!(
            jit.call_i64_1("rightmost", mirrored).expect("m right"),
            orig_left
        );
    }

    #[test]
    fn jit_owned_tree_local_after_fip_take_frees_all_nodes() {
        let _guard = RT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let src = "enum Tree:\n    Leaf(Int)\n    Node(Tree, Tree)\n\n@fip\nfn mirror(take t: Tree) -> Tree:\n    match t:\n        Leaf(v) => Leaf(v)\n        Node(l, r) => Node(mirror(take r), mirror(take l))\n\nfn left_val(t: in Tree) -> Int:\n    match t:\n        Leaf(v) => v\n        Node(l, _r) => left_val(l)\n\nfn main() -> Int:\n    let t = Node(Node(Leaf(11), Leaf(22)), Node(Leaf(33), Leaf(44)))\n    let m = mirror(take t)\n    return left_val(m)\n";
        let mir = compile_source_to_mir(FileId(6), src).expect("mir");
        let jit = JitEngine::compile(&mir).expect("jit");

        kolv_rt_core::mem::kolv_reset_alloc_count();
        assert_eq!(jit.call_i64_0("main").expect("main"), 44);
        assert_eq!(kolv_alloc_count(), 7);
        assert_eq!(kolv_rt_core::mem::kolv_free_count(), 7);
    }

    #[test]
    fn aot_emits_valid_object_and_clif_ir() {
        let src = "fn add_one(x: Int) -> Int:\n    return x + 1\n";
        let mir = compile_source_to_mir(FileId(5), src).expect("mir");
        let artifact = emit_aot_object("sample", &mir).expect("aot");
        assert_ne!(artifact.object_bytes.len(), 0);
        assert!(artifact.clif_ir.contains("function"));
        assert!(artifact.exported_fns.contains(&"add_one".to_owned()));
    }
}
