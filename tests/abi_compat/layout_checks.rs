//! Kolv v1.0.0 ABI layout, frozen `.ksum` compatibility, and C-ABI linking regression suite.

mod source_stability;

use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Once;

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::{abi as clif_abi, emit_aot_object};
use kolv_codegen_llvm::{BackendMode, attributes as llvm_abi, emit_release_artifact};
use kolv_diag::codes;
use kolv_hir::lower_source;
use kolv_ksum::{
    KSUM_ABI_VERSION, KSUM_FORMAT_VERSION, KSUM_MAGIC, build_ksum, decode_ksum, encode_ksum,
};
use kolv_mir::{
    ExplainStats, LocalKind, MirModule, layout_of, local_kind_of, lower_and_optimize_mir,
    lower_and_optimize_mir_with_summaries,
};
use kolv_rt_core::abi_interop::{
    ArrowArray, ArrowArrayStream, ArrowDeviceArray, ArrowSchema, DLDataType, DLDevice,
    DLManagedTensor, DLManagedTensorVersioned, DLPackVersion, DLTensor,
};
use kolv_rt_core::cow::cow_layout;
use kolv_rt_core::{BufHeader, CowBuf, FLAG_COW_SHARED, FLAG_FOREIGN, ForeignBuf, RC_MAX, RcKind};
use kolv_rt_sched::HandlerFrame;
use kolv_span::FileId;
use kolv_types::{Ty, typecheck_hir};
use rustc_hash::FxHashMap;

static RT_LIBS_BUILT: Once = Once::new();

const GOLDEN_KSUM_SOURCE: &str = r"struct Triple:
    a: Int
    b: Int
    c: Int

enum Tree:
    Leaf(Int)
    Node(Tree, Tree)

fn make_triple(x: Int) -> Triple:
    return Triple(a: x, b: x * 2, c: x * 3 + 5)

@fip
fn leaf_sum(t: in Tree) -> Int:
    match t:
        Leaf(v) => v
        Node(l, r) => leaf_sum(l) + leaf_sum(r)

fn vec_scale(dst: inout Slice[F64], src: in Slice[F64], n: Int, factor: F64):
    for i in 0..n:
        dst[i] = src[i] * factor
";

const ABI_CALLER_KOLV_SOURCE: &str = r"struct Triple:
    a: Int
    b: Int
    c: Int

enum Tree:
    Leaf(Int)
    Node(Tree, Tree)

fn abi_add_mul(a: Int, b: Int) -> Int:
    return (a + b) * 3

fn abi_fma_scalar(a: F64, b: F64, c: F64) -> F64:
    return a * b + c

fn abi_vec_scale(dst: inout Slice[F64], src: in Slice[F64], n: Int, scale: F64):
    for i in 0..n:
        dst[i] = src[i] * scale

fn abi_make_triple(x: Int) -> Triple:
    return Triple(a: x, b: x * 2, c: x * 3 + 5)

fn abi_build_tree(depth: Int, val: Int) -> Tree:
    if depth <= 0:
        return Leaf(val)
    return Node(abi_build_tree(depth - 1, val * 2), abi_build_tree(depth - 1, val * 2 + 1))

@fip
fn abi_mirror_tree(take t: Tree) -> Tree:
    match t:
        Leaf(v) => Leaf(v)
        Node(l, r) => Node(abi_mirror_tree(take r), abi_mirror_tree(take l))

fn abi_leftmost(t: in Tree) -> Int:
    match t:
        Leaf(v) => v
        Node(l, _r) => abi_leftmost(l)

fn abi_rightmost(t: in Tree) -> Int:
    match t:
        Leaf(v) => v
        Node(_l, r) => abi_rightmost(r)
";

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn compile_mir_clean(file_id: u32, src: &str) -> MirModule {
    let fid = FileId(file_id);
    let hir = lower_source(fid, src);
    assert!(hir.diagnostics.is_empty(), "{:?}", hir.diagnostics);
    let types = typecheck_hir(&hir.module, &[]);
    assert!(types.diagnostics.is_empty(), "{:?}", types.diagnostics);
    let safety = check_module_safety(&hir.module, &types);
    assert!(safety.diagnostics.is_empty(), "{:?}", safety.diagnostics);
    lower_and_optimize_mir(&hir.module, &[], &types, &safety)
}

fn ensure_rt_staticlibs(root: &Path) -> (PathBuf, PathBuf) {
    RT_LIBS_BUILT.call_once(|| {
        let status = Command::new("cargo")
            .current_dir(root)
            .args(["build", "-p", "kolv-rt-core", "-p", "kolv-rt-sched"])
            .status()
            .expect("cargo build runtime staticlibs");
        assert!(status.success(), "building runtime staticlibs failed");
    });
    let core = root.join("target/debug/libkolv_rt_core.a");
    let sched = root.join("target/debug/libkolv_rt_sched.a");
    assert!(core.exists(), "missing {}", core.display());
    assert!(sched.exists(), "missing {}", sched.display());
    (core, sched)
}

#[test]
fn abi_v1_runtime_and_interop_layouts_frozen() {
    assert_eq!(size_of::<BufHeader>(), 8);
    assert_eq!(align_of::<BufHeader>(), 8);
    assert_eq!(size_of::<CowBuf>(), 24);
    assert_eq!(align_of::<CowBuf>(), 8);
    assert_eq!(offset_of!(CowBuf, header), 0);
    assert_eq!(offset_of!(CowBuf, len), 8);
    assert_eq!(offset_of!(CowBuf, cap), 16);

    assert_eq!(size_of::<ForeignBuf>(), 40);
    assert_eq!(align_of::<ForeignBuf>(), 8);
    assert_eq!(offset_of!(ForeignBuf, header), 0);
    assert_eq!(offset_of!(ForeignBuf, data), 8);
    assert_eq!(offset_of!(ForeignBuf, len), 16);
    assert_eq!(offset_of!(ForeignBuf, deleter), 24);
    assert_eq!(offset_of!(ForeignBuf, deleter_ctx), 32);

    assert_eq!(size_of::<HandlerFrame>(), 16);
    assert_eq!(align_of::<HandlerFrame>(), 8);
    assert_eq!(offset_of!(HandlerFrame, tag), 0);
    assert_eq!(offset_of!(HandlerFrame, ctx), 8);

    assert_eq!(size_of::<ArrowSchema>(), 72);
    assert_eq!(size_of::<ArrowArray>(), 80);
    assert_eq!(size_of::<ArrowDeviceArray>(), 128);
    assert_eq!(offset_of!(ArrowDeviceArray, device_id), 80);
    assert_eq!(offset_of!(ArrowDeviceArray, device_type), 88);
    assert_eq!(offset_of!(ArrowDeviceArray, sync_event), 96);
    assert_eq!(size_of::<ArrowArrayStream>(), 40);

    assert_eq!(size_of::<DLDevice>(), 8);
    assert_eq!(size_of::<DLDataType>(), 4);
    assert_eq!(size_of::<DLTensor>(), 48);
    assert_eq!(size_of::<DLManagedTensor>(), 64);
    assert_eq!(size_of::<DLPackVersion>(), 8);
    assert_eq!(size_of::<DLManagedTensorVersioned>(), 80);
    assert_eq!(offset_of!(DLManagedTensorVersioned, dl_tensor), 32);

    // BufHeader bitfield encoding assertions matching docs/abi.md v1.0.0.
    assert_eq!(RC_MAX, (1u64 << 56) - 1);
    assert_eq!(FLAG_FOREIGN, 1);
    assert_eq!(FLAG_COW_SHARED, 2);
    for (idx, kind) in [
        RcKind::LocalNonAtomic,
        RcKind::SharedAtomic,
        RcKind::CapsuleMutexAtomic,
        RcKind::StaticImmortal,
    ]
    .into_iter()
    .enumerate()
    {
        let hdr = BufHeader::new(kind, FLAG_FOREIGN | FLAG_COW_SHARED, 7);
        assert_eq!(hdr.raw_bits() >> 62, idx as u64);
        assert_eq!(hdr.kind(), kind);
        assert_eq!(hdr.flags(), FLAG_FOREIGN | FLAG_COW_SHARED);
        assert_eq!(hdr.count(), 7);
    }

    assert_eq!(cow_layout(4, 1, 1), (24, 28, 8));
    assert_eq!(cow_layout(4, 8, 8), (24, 56, 8));
    assert_eq!(cow_layout(4, 16, 16), (32, 96, 16));
    assert_eq!(cow_layout(4, 32, 32), (32, 160, 32));

    verify_mir_layout_table();
    verify_codegen_layout_parity();
}

fn verify_mir_layout_table() {
    let mut structs: FxHashMap<String, Vec<(String, Ty)>> = FxHashMap::default();
    structs.insert(
        "Point2".to_owned(),
        vec![("x".to_owned(), Ty::Int), ("y".to_owned(), Ty::Int)],
    );
    structs.insert(
        "Triple".to_owned(),
        vec![
            ("a".to_owned(), Ty::Int),
            ("b".to_owned(), Ty::Int),
            ("c".to_owned(), Ty::Int),
        ],
    );
    structs.insert(
        "Node".to_owned(),
        vec![
            ("label".to_owned(), Ty::Str),
            (
                "edges".to_owned(),
                Ty::Named {
                    name: "Vec".to_owned(),
                    args: vec![Ty::Named {
                        name: "Id".to_owned(),
                        args: vec![Ty::Named {
                            name: "Node".to_owned(),
                            args: Vec::new(),
                        }],
                    }],
                },
            ),
        ],
    );

    assert_eq!(layout_of(&Ty::Unit, &structs).size, 0);
    assert_eq!(layout_of(&Ty::Bool, &structs).size, 1);
    assert_eq!(layout_of(&Ty::U8, &structs).size, 1);
    assert_eq!(layout_of(&Ty::I16, &structs).size, 2);
    assert_eq!(layout_of(&Ty::U32, &structs).size, 4);
    assert_eq!(layout_of(&Ty::F32, &structs).size, 4);
    assert_eq!(layout_of(&Ty::Int, &structs).size, 8);
    assert_eq!(layout_of(&Ty::F64, &structs).size, 8);
    assert!(!layout_of(&Ty::Int, &structs).needs_rc);
    assert_eq!(
        local_kind_of(
            &Ty::Named {
                name: "Point2".to_owned(),
                args: Vec::new()
            },
            &structs
        ),
        LocalKind::Unboxed
    );
    assert_eq!(
        local_kind_of(
            &Ty::Named {
                name: "Node".to_owned(),
                args: Vec::new()
            },
            &structs
        ),
        LocalKind::BoxedAcyclic
    );
    assert!(layout_of(&Ty::Str, &structs).is_cow);
    assert_eq!(
        local_kind_of(
            &Ty::Named {
                name: "Shared".to_owned(),
                args: vec![Ty::Int]
            },
            &structs
        ),
        LocalKind::SharedAtomic
    );
    assert_eq!(
        local_kind_of(
            &Ty::Named {
                name: "Capsule".to_owned(),
                args: vec![Ty::Int]
            },
            &structs
        ),
        LocalKind::CapsuleHandle
    );
}

fn verify_codegen_layout_parity() {
    let mir = compile_mir_clean(1, ABI_CALLER_KOLV_SOURCE);
    let clif_layouts = clif_abi::ModuleLayouts::from_mir(&mir);
    let llvm_layouts = llvm_abi::ModuleLayouts::from_mir(&mir);

    assert_eq!(clif_layouts.struct_field_count("Triple"), 3);
    assert_eq!(llvm_layouts.struct_field_count("Triple"), 3);
    for (idx, field) in ["a", "b", "c"].into_iter().enumerate() {
        let expected = 8 + i32::try_from(idx).expect("idx") * 8;
        assert_eq!(clif_layouts.struct_field_offset("Triple", field), expected);
        assert_eq!(
            llvm_layouts.struct_field_offset("Triple", field),
            i64::from(expected)
        );
    }
    assert_eq!(clif_layouts.enum_cell_size("Tree"), 32);
    assert_eq!(llvm_layouts.enum_cell_size("Tree"), 32);
    assert_eq!(clif_layouts.enum_tag("Tree", "Leaf"), 0);
    assert_eq!(llvm_layouts.enum_tag("Tree", "Leaf"), 0);
    assert_eq!(clif_layouts.enum_tag("Tree", "Node"), 1);
    assert_eq!(llvm_layouts.enum_tag("Tree", "Node"), 1);
}

#[test]
fn frozen_v1_golden_ksum_roundtrip_and_cross_module_elision() {
    let fid = FileId(10);
    let hir = lower_source(fid, GOLDEN_KSUM_SOURCE);
    assert!(hir.diagnostics.is_empty(), "{:?}", hir.diagnostics);
    let types = typecheck_hir(&hir.module, &[]);
    assert!(types.diagnostics.is_empty(), "{:?}", types.diagnostics);
    let safety = check_module_safety(&hir.module, &types);
    assert!(safety.diagnostics.is_empty(), "{:?}", safety.diagnostics);
    let mir = lower_and_optimize_mir(&hir.module, &[], &types, &safety);
    let stats = ExplainStats::collect(&mir);
    let fresh = build_ksum(
        "abi_golden_v1",
        GOLDEN_KSUM_SOURCE,
        &hir.module,
        &types,
        &safety,
        &mir,
        &stats,
    );

    if std::env::var_os("KOLV_UPDATE_GOLDEN_KSUM").is_some() {
        let golden_path = workspace_root().join("tests/abi_compat/golden.ksum");
        let bytes = encode_ksum(&fresh).expect("encode fresh golden.ksum");
        fs::write(&golden_path, bytes).expect("write golden.ksum");
    }

    let golden_bytes = include_bytes!("golden.ksum");
    assert!(golden_bytes.starts_with(&KSUM_MAGIC));
    assert_eq!(
        golden_bytes.get(4..6),
        Some(KSUM_FORMAT_VERSION.to_le_bytes().as_slice())
    );
    assert_eq!(
        golden_bytes.get(6..8),
        Some(KSUM_ABI_VERSION.to_le_bytes().as_slice())
    );

    let decoded = decode_ksum(golden_bytes).expect("decode frozen v1.0 golden.ksum");
    assert_eq!(decoded, fresh);
    assert_eq!(decoded.header.interface_hash, fresh.header.interface_hash);
    assert_eq!(decoded.header.summary_hash, fresh.header.summary_hash);

    // Verify cross-module consumption of frozen `.ksum` preserves zero-RC elision.
    let caller_src =
        "fn sum_twice(tree: in Tree) -> Int:\n    return leaf_sum(tree) + leaf_sum(tree)\n";
    let iface = hir.module.interface();
    let caller_hir = lower_source(FileId(11), caller_src);
    assert!(
        caller_hir.diagnostics.is_empty(),
        "{:?}",
        caller_hir.diagnostics
    );
    let caller_types = typecheck_hir(&caller_hir.module, &[&iface]);
    assert!(
        caller_types.diagnostics.is_empty(),
        "{:?}",
        caller_types.diagnostics
    );
    let caller_safety = check_module_safety(&caller_hir.module, &caller_types);
    let caller_lowered = lower_and_optimize_mir_with_summaries(
        &caller_hir.module,
        &[&iface],
        &caller_types,
        &caller_safety,
        &decoded.to_external_summaries(),
    );
    let caller_stats = ExplainStats::collect(&caller_lowered);
    assert_eq!(
        caller_stats
            .get_fn("sum_twice")
            .expect("sum_twice")
            .total_rc_ops(),
        0
    );

    // Reject corrupted version cleanly.
    let mut bad_abi = golden_bytes.to_vec();
    bad_abi[6..8].copy_from_slice(&99u16.to_le_bytes());
    let err = decode_ksum(&bad_abi).expect_err("must reject wrong abi version");
    assert_eq!(err.code, codes::E0801_CORRUPT_KSUM);
}

#[test]
fn precompiled_c_caller_links_cranelift_and_llvm_abi_compat() {
    let root = workspace_root();
    let (rt_core, rt_sched) = ensure_rt_staticlibs(&root);
    let c_src = root.join("tests/abi_compat/c_caller.c");

    let work = std::env::temp_dir().join(format!("kolv_abi_compat_{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("mkdir");

    let c_obj_core = work.join("c_caller_core.o");
    let c_obj_sched = work.join("c_caller_sched.o");
    compile_c_obj(&c_src, &c_obj_core, &[]);
    compile_c_obj(&c_src, &c_obj_sched, &["-DKOLV_TEST_SCHED"]);

    let mir = compile_mir_clean(20, ABI_CALLER_KOLV_SOURCE);
    let mir_stats = ExplainStats::collect(&mir);
    let triple_stats = mir_stats
        .get_fn("abi_make_triple")
        .expect("abi_make_triple stats");
    assert!(triple_stats.uses_dps, "abi_make_triple must lower via DPS");
    assert_eq!(
        triple_stats.fresh_allocs, 0,
        "DPS abi_make_triple must not heap-allocate a temporary Triple"
    );
    assert_eq!(triple_stats.dps_writes, 3);
    let clif_art = emit_aot_object("abi_caller_clif", &mir).expect("clif aot");
    let llvm_art = emit_release_artifact(
        "abi_caller_llvm",
        &mir,
        BackendMode::LlvmRelease,
        false,
        false,
    )
    .expect("llvm release");

    let clif_obj = work.join("abi_clif.o");
    let llvm_obj = work.join("abi_llvm.o");
    fs::write(&clif_obj, &clif_art.object_bytes).expect("write clif obj");
    fs::write(&llvm_obj, &llvm_art.object_bytes).expect("write llvm obj");

    assert_core_only_symbols(&clif_obj);
    assert_core_only_symbols(&llvm_obj);

    let bin_clif = work.join("abi_bin_clif");
    let bin_llvm = work.join("abi_bin_llvm");
    let bin_sched = work.join("abi_bin_sched");
    link_and_run(&[&c_obj_core, &clif_obj, &rt_core], &bin_clif, &[]);
    link_and_run(&[&c_obj_core, &llvm_obj, &rt_core], &bin_llvm, &[]);
    link_and_run(
        &[&c_obj_sched, &llvm_obj, &rt_sched, &rt_core],
        &bin_sched,
        &["-lpthread"],
    );

    // Run C+Kolv ABI boundary under Clang ASan + UBSan when supported on host.
    let bin_asan = work.join("abi_bin_asan");
    let asan_build = Command::new("clang")
        .args(["-O1", "-g", "-fsanitize=address,undefined"])
        .arg(&c_src)
        .arg(&llvm_obj)
        .arg(&rt_core)
        .args(["-lm", "-o"])
        .arg(&bin_asan)
        .output()
        .expect("clang asan");
    if asan_build.status.success() {
        let asan_run = Command::new(&bin_asan).output().expect("exec asan");
        assert!(
            asan_run.status.success(),
            "ASan/UBSan ABI compat run failed:\n{}",
            String::from_utf8_lossy(&asan_run.stderr)
        );
    }

    let _ = fs::remove_dir_all(&work);
}

fn compile_c_obj(c_src: &Path, obj_out: &Path, extra_flags: &[&str]) {
    let out = Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-c"])
        .args(extra_flags)
        .arg(c_src)
        .arg("-o")
        .arg(obj_out)
        .output()
        .expect("invoke clang -c");
    assert!(
        out.status.success(),
        "C caller compile failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_core_only_symbols(obj_path: &Path) {
    let out = Command::new("nm")
        .arg("-u")
        .arg(obj_path)
        .output()
        .expect("run nm -u");
    assert!(
        out.status.success(),
        "nm -u failed on {}",
        obj_path.display()
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        !text.contains("kolv_handler") && !text.contains("kolv_capsule"),
        "pure module object leaked scheduler symbols:\n{text}"
    );
}

fn link_and_run(inputs: &[&Path], out_bin: &Path, extra_libs: &[&str]) {
    let mut cmd = Command::new("clang");
    cmd.arg("-O2");
    for p in inputs {
        cmd.arg(p);
    }
    cmd.arg("-lm").args(extra_libs).arg("-o").arg(out_bin);
    let link = cmd.output().expect("link abi compat");
    assert!(
        link.status.success(),
        "ABI link failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let run = Command::new(out_bin).output().expect("run abi compat");
    assert!(
        run.status.success(),
        "ABI execution failed ({:?}):\n{}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
}
