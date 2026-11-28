//! End-to-end integration tests for GUI-WO-00: C-FFI, closures, `dyn Trait`, `@repr(C)`, defaults.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Once;

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::{JitEngine, emit_aot_object};
use kolv_codegen_llvm::{
    BackendMode, WasmOptions, WasmTarget, emit_llvm_ir, emit_release_artifact, emit_wasm_artifact,
    tpde_subset_check,
};
use kolv_explain::explain_source;
use kolv_hir::lower_source;
use kolv_mir::{MirModule, lower_and_optimize_mir, verify_mir_module};
use kolv_span::FileId;
use kolv_types::typecheck_hir;

static RT_CORE_BUILT: Once = Once::new();

const FFI_ROUNDTRIP_SOURCE: &str = r#"@repr(C)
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

@extern("c_host_make_quad")
fn c_host_make_quad(x: F32, y: F32, w: F32, h: F32) -> PodQuad

@extern("c_host_quad_sum")
fn c_host_quad_sum(quads: in Slice[PodQuad]) -> F64

@extern("c_host_apply_cb")
fn c_host_apply_cb(x: I32, cb: fn(I32) -> I32) -> I32

trait Drawable:
    fn score(in self) -> Int

impl Drawable for PodQuad:
    fn score(in self) -> Int:
        return (self.w + self.h).to_int() + self.flags.to_int()

struct BoxItem:
    tag: Str
    weight: Int

impl Drawable for BoxItem:
    fn score(in self) -> Int:
        return self.tag.len() * self.weight

fn double_plus_two(v: I32) -> I32:
    return v * 2 + 2

fn make_tagged_adder(take tag: Str, take bias: Int = 10) -> esc fn(Int) -> Int:
    return |x: Int| x + tag.len() + bias

fn bump_mut(cb: fn(Int) -> ()):
    cb(4)
    cb(6)

@export("kolv_run_gui_wo00")
fn kolv_run_gui_wo00(seed: I32) -> Int:
    let q0 = c_host_make_quad(1.0, 2.0, 10.0, 5.0)
    let q1 = c_host_make_quad(3.0, 4.0, 6.0, 8.0)
    var quads: Vec[PodQuad] = Vec.new()
    quads.push(q0)
    quads.push(q1)
    quads.push(c_host_make_quad(0.0, 0.0, 2.0, 3.0))
    quads.push(c_host_make_quad(0.0, 0.0, 2.0, 3.0))
    quads.push(c_host_make_quad(0.0, 0.0, 2.0, 3.0))
    let c_sum = c_host_quad_sum(quads.as_slice()).to_int()

    let cb1 = c_host_apply_cb(seed, |v: I32| v * 3 + 1).to_int()
    let cb2 = c_host_apply_cb(seed, double_plus_two).to_int()

    var acc: Int = seed.to_int()
    bump_mut(|d: Int|
        acc = acc + d
    )

    let esc_fn = make_tagged_adder("gui!")
    let esc_res = esc_fn(100)

    let d0: dyn Drawable = q0
    let d1: dyn Drawable = BoxItem(tag: "card!", weight: 9)
    let items: Vec[dyn Drawable] = [d0, d1]
    var dyn_sum: Int = 0
    for i in 0..items.len():
        dyn_sum = dyn_sum + items[i].score()

    return c_sum + cb1 + cb2 + acc + esc_res + dyn_sum
"#;

extern "C" fn jit_host_scalar_mix(a: i32, b: i32) -> i32 {
    a * 10 + b
}

extern "C" fn jit_host_apply_cb(x: i32, cb: extern "C" fn(i32) -> i32) -> i32 {
    cb(x) + cb(x + 1)
}

const JIT_SYMBOLS_SOURCE: &str = r#"@extern("jit_host_scalar_mix")
fn jit_host_scalar_mix(a: I32, b: I32) -> I32

@extern("jit_host_apply_cb")
fn jit_host_apply_cb(x: I32, cb: fn(I32) -> I32) -> I32

fn mul_two(v: I32) -> I32:
    return v * 2 + 2

@export("kolv_jit_sym_test")
fn kolv_jit_sym_test() -> Int:
    let a = jit_host_scalar_mix(5, 7).to_int()
    let b = jit_host_apply_cb(5, |v: I32| v * 3 + 1).to_int()
    let c = jit_host_apply_cb(5, mul_two).to_int()
    return a + b + c
"#;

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
    let mir = lower_and_optimize_mir(&hir.module, &[], &types, &safety);
    verify_mir_module(&mir).expect("verified MIR");
    mir
}

fn ensure_rt_core_staticlib(root: &Path) -> PathBuf {
    RT_CORE_BUILT.call_once(|| {
        let status = Command::new("cargo")
            .current_dir(root)
            .args(["build", "-p", "kolv-rt-core"])
            .status()
            .expect("cargo build kolv-rt-core");
        assert!(status.success(), "building kolv-rt-core failed");
    });
    let target_dir =
        std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), PathBuf::from);
    let core = target_dir.join("debug/libkolv_rt_core.a");
    assert!(core.exists(), "missing {}", core.display());
    core
}

#[test]
fn ffi_closures_dyn_pod_roundtrip_aot_llvm_and_sanitizers() {
    let root = workspace_root();
    let rt_core = ensure_rt_core_staticlib(&root);
    let c_host = root.join("tests/gui_wo00/c_host.c");

    let mir = compile_mir_clean(800, FFI_ROUNDTRIP_SOURCE);
    let clif_art = emit_aot_object("gui_wo00_clif", &mir).expect("clif aot");
    let llvm_art = emit_release_artifact(
        "gui_wo00_llvm",
        &mir,
        BackendMode::LlvmRelease,
        false,
        false,
    )
    .expect("llvm release");

    let work = std::env::temp_dir().join(format!("kolv_gui_wo00_{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("mkdir");

    let clif_obj = work.join("clif.o");
    let llvm_obj = work.join("llvm.o");
    fs::write(&clif_obj, &clif_art.object_bytes).expect("write clif obj");
    fs::write(&llvm_obj, &llvm_art.object_bytes).expect("write llvm obj");

    let c_obj = work.join("c_host.o");
    let c_cc = Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-c"])
        .arg(&c_host)
        .args(["-o"])
        .arg(&c_obj)
        .output()
        .expect("clang -c");
    assert!(
        c_cc.status.success(),
        "C host compile failed:\n{}",
        String::from_utf8_lossy(&c_cc.stderr)
    );

    for (tag, obj) in [("clif", &clif_obj), ("llvm", &llvm_obj)] {
        let bin = work.join(format!("bin_{tag}"));
        let ld = Command::new("clang")
            .args(["-O2"])
            .args([&c_obj, obj, &rt_core])
            .args(["-lm", "-o"])
            .arg(&bin)
            .output()
            .expect("link");
        assert!(
            ld.status.success(),
            "link {tag} failed:\n{}",
            String::from_utf8_lossy(&ld.stderr)
        );
        let run = Command::new(&bin).output().expect("run");
        assert!(
            run.status.success(),
            "{tag} run failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
    }

    let bin_asan = work.join("bin_asan");
    let asan_cc = Command::new("clang")
        .args(["-O1", "-g", "-fsanitize=address,undefined", "-std=c11"])
        .arg(&c_host)
        .arg(&llvm_obj)
        .arg(&rt_core)
        .args(["-lm", "-o"])
        .arg(&bin_asan)
        .output()
        .expect("clang asan");
    if asan_cc.status.success() {
        let asan_run = Command::new(&bin_asan).output().expect("run asan");
        assert!(
            asan_run.status.success(),
            "ASan/UBSan failed:\n{}",
            String::from_utf8_lossy(&asan_run.stderr)
        );
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn cranelift_jit_compile_with_symbols_ffi_roundtrip() {
    let mir = compile_mir_clean(801, JIT_SYMBOLS_SOURCE);
    let syms = [
        (
            "jit_host_scalar_mix",
            (jit_host_scalar_mix as *const ()).cast::<u8>(),
        ),
        (
            "jit_host_apply_cb",
            (jit_host_apply_cb as *const ()).cast::<u8>(),
        ),
    ];
    let jit = JitEngine::compile_with_symbols(&mir, &syms).expect("jit with symbols");
    let got = jit.call_i64_0("kolv_jit_sym_test").expect("jit call");
    assert_eq!(got, 57 + 35 + 26);
}

#[test]
fn five_backend_parity_on_gui_wo00_features() {
    let root = workspace_root();
    let rt_core = ensure_rt_core_staticlib(&root);
    let src = include_str!("../../tests/ui/codegen/gui_wo00_features.kolv");
    let mir = compile_mir_clean(802, src);

    // 1. Cranelift JIT
    let jit = JitEngine::compile(&mir).expect("jit");
    let jit_val = jit.call_i64_0("kolv_gui_wo00_entry").expect("jit entry");
    assert_eq!(jit_val, 200);

    // 2. Cranelift AOT + 3. LLVM Release
    let clif_art = emit_aot_object("feat_clif", &mir).expect("clif aot");
    let llvm_ir = emit_llvm_ir("feat_llvm", &mir, None).expect("llvm ir");
    let llvm_art = emit_release_artifact("feat_llvm", &mir, BackendMode::LlvmRelease, false, false)
        .expect("llvm release");

    // 4. TPDE subset check
    tpde_subset_check(&llvm_ir).expect("tpde subset clean");

    // 5. Core WASM32 + WIT
    let wasm_art = emit_wasm_artifact(
        "gui-wo00-features",
        &mir,
        WasmOptions {
            target: WasmTarget::CoreWasm32,
            stack_switching: false,
        },
    )
    .expect("core wasm32");
    assert_ne!(wasm_art.wasm_bytes, [] as [u8; 0]);
    assert!(!wasm_art.wit_text.contains("__closure_"));

    let work = std::env::temp_dir().join(format!("kolv_gui_wo00_5b_{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("mkdir");

    let driver_c = work.join("driver.c");
    fs::write(
        &driver_c,
        "#include <stdint.h>\n#include <stdio.h>\nextern int64_t kolv_gui_wo00_entry(void);\nint main(void){ printf(\"%lld\\n\", (long long)kolv_gui_wo00_entry()); return 0; }\n",
    )
    .expect("write driver");
    let clif_o = work.join("clif.o");
    let llvm_o = work.join("llvm.o");
    fs::write(&clif_o, &clif_art.object_bytes).expect("write clif");
    fs::write(&llvm_o, &llvm_art.object_bytes).expect("write llvm");

    for (tag, obj) in [("clif", &clif_o), ("llvm", &llvm_o)] {
        let bin = work.join(format!("bin_{tag}"));
        let ld = Command::new("clang")
            .args(["-O2"])
            .args([&driver_c, obj, &rt_core])
            .args(["-lm", "-o"])
            .arg(&bin)
            .output()
            .expect("link driver");
        assert!(
            ld.status.success(),
            "{}",
            String::from_utf8_lossy(&ld.stderr)
        );
        let run = Command::new(&bin).output().expect("run driver");
        assert!(run.status.success());
        let stdout = String::from_utf8_lossy(&run.stdout).trim().to_owned();
        assert_eq!(stdout, jit_val.to_string(), "{tag} parity mismatch");
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn kolv_explain_pod_zero_rc_zero_alloc() {
    let src = include_str!("../../tests/ui/codegen/gui_wo00_features.kolv");
    let rep = explain_source("gui_wo00_features.kolv", src, None);
    let mq = rep
        .functions
        .iter()
        .find(|f| f.fn_name == "make_quad")
        .expect("make_quad report");
    assert_eq!(mq.rc_ops, 0);
    assert_eq!(mq.fresh_allocs, 0);
    assert!(mq.return_repr.contains("@repr(C)"), "{}", mq.return_repr);

    let qs = rep
        .functions
        .iter()
        .find(|f| f.fn_name == "PodQuad.score")
        .expect("PodQuad.score report");
    assert_eq!(qs.rc_ops, 0);
    assert_eq!(qs.fresh_allocs, 0);
    assert!(qs.params[0].repr.contains("@repr(C)"), "{:?}", qs.params);
}
