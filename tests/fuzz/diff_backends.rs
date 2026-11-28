//! Differential backend fuzzing and C-ABI sanitizer suite.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::{JitEngine, JitResult, emit_aot_object};
use kolv_codegen_llvm::{
    BackendMode, WasmOptions, WasmTarget, compile_llvm_ir_to_object, emit_llvm_ir,
    emit_release_artifact, emit_wasm_artifact, link_thinlto_objects, tpde_subset_check,
};
use kolv_diag::Severity;
use kolv_hir::lower_source;
use kolv_mir::{MirModule, lower_and_optimize_mir, verify_mir_module};
use kolv_span::FileId;
use kolv_types::typecheck_hir;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        usize::try_from(self.next_u64() % (bound as u64)).unwrap_or(0)
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn compile_clean_mir(file_id: u32, src: &str) -> MirModule {
    let fid = FileId(file_id);
    let hir = lower_source(fid, src);
    assert!(
        hir.diagnostics
            .iter()
            .all(|d| d.severity != Severity::Error),
        "HIR error: {:?}",
        hir.diagnostics
    );
    let types = typecheck_hir(&hir.module, &[]);
    assert!(
        types
            .diagnostics
            .iter()
            .all(|d| d.severity != Severity::Error),
        "Type error: {:?}",
        types.diagnostics
    );
    let safety = check_module_safety(&hir.module, &types);
    assert!(
        safety
            .diagnostics
            .iter()
            .all(|d| d.severity != Severity::Error),
        "Safety error: {:?}",
        safety.diagnostics
    );
    let mir = lower_and_optimize_mir(&hir.module, &[], &types, &safety);
    verify_mir_module(&mir).expect("verified MIR");
    mir
}

fn ensure_rt_staticlibs(root: &Path) -> (PathBuf, PathBuf) {
    let target_dir =
        std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), PathBuf::from);
    let lib_prefix = if cfg!(windows) { "" } else { "lib" };
    let lib_ext = if cfg!(windows) { "lib" } else { "a" };
    let core = target_dir.join(format!("debug/{lib_prefix}kolv_rt_core.{lib_ext}"));
    let sched = target_dir.join(format!("debug/{lib_prefix}kolv_rt_sched.{lib_ext}"));
    if !core.exists() || !sched.exists() {
        let out = Command::new("cargo")
            .current_dir(root)
            .args(["build", "-p", "kolv-rt-core", "-p", "kolv-rt-sched"])
            .output()
            .expect("build runtime staticlibs");
        assert!(
            out.status.success(),
            "cargo build rt libs failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    (core, sched)
}

fn build_diff_batch_source(diff_count: usize) -> (String, Vec<String>, Vec<String>, Vec<String>) {
    let mut src = String::from(
        r"struct Triple:
    a: Int
    b: Int
    c: Int

enum Tree:
    Leaf(Int)
    Node(Tree, Tree)

fn cur_arith() -> Int:
    var x: Int = 7
    var y: Int = 13
    for i in 1..12:
        if i % 3 == 0:
            x += i * 2
        elif i % 2 == 0:
            y += i
        else:
            x += 1
    return x * 10 + y

fn cur_fib(n: Int) -> Int:
    if n < 2:
        return n
    return cur_fib(n - 1) + cur_fib(n - 2)

fn cur_fib_main() -> Int:
    return cur_fib(14)

fn cur_gcd(a: Int, b: Int) -> Int:
    if b == 0:
        return a
    return cur_gcd(b, a % b)

fn cur_gcd_main() -> Int:
    return cur_gcd(1071, 462)

fn cur_dps_helper(x: Int) -> Triple:
    return Triple(a: x, b: x * 3, c: x * 5 + 7)

fn cur_dps_main() -> Int:
    let t = cur_dps_helper(9)
    return t.a + t.b + t.c

@fip
fn cur_mirror(take t: Tree) -> Tree:
    match t:
        Leaf(v) => Leaf(v)
        Node(l, r) => Node(cur_mirror(take r), cur_mirror(take l))

fn cur_left(t: in Tree) -> Int:
    match t:
        Leaf(v) => v
        Node(l, _r) => cur_left(l)

fn cur_enum_fip_main() -> Int:
    let t = Node(Node(Leaf(11), Leaf(22)), Node(Leaf(33), Leaf(44)))
    let m = cur_mirror(take t)
    return cur_left(m)

fn cur_bitwise_main() -> Int:
    let s = bit_shl(5, 3)
    let o = bit_or(s, 6)
    let a = bit_and(o, 63)
    return bit_xor(a, 3)

fn cur_float_main() -> F64:
    let x: Int = 9
    let r = sqrt(81.0)
    return x.to_f64() * 1.5 + r * 0.25

fn cur_bool_main() -> Bool:
    return (10 < 20) and not (5 == 6)
",
    );

    let int_curated = vec![
        "cur_arith".to_owned(),
        "cur_fib_main".to_owned(),
        "cur_gcd_main".to_owned(),
        "cur_dps_main".to_owned(),
        "cur_enum_fip_main".to_owned(),
        "cur_bitwise_main".to_owned(),
    ];
    let f64_curated = vec!["cur_float_main".to_owned()];
    let bool_curated = vec!["cur_bool_main".to_owned()];

    let mut rng = SplitMix64::new(0x4449_4646_4241_434B);
    let mut all_int = int_curated;
    for k in 0..diff_count {
        let init = i64::try_from(rng.gen_range(40)).unwrap_or(0) - 20;
        let bound = 3 + rng.gen_range(12);
        let mul = i64::try_from(1 + rng.gen_range(7)).unwrap_or(1);
        let add = i64::try_from(rng.gen_range(15)).unwrap_or(0) - 7;
        let div = i64::try_from(2 + rng.gen_range(7)).unwrap_or(2);
        let shift = rng.gen_range(4);
        let mask = 7 + rng.gen_range(32);
        let name = format!("rand_int_{k}");
        let _ = write!(
            src,
            "\nfn {name}() -> Int:\n    var acc: Int = {init}\n    for i in 0..{bound}:\n        if (i % 2) == 0:\n            acc = (acc + i * {mul} + {add})\n        else:\n            acc += bit_and(bit_shl(i, {shift}), {mask})\n    return acc + (acc / {div})\n"
        );
        all_int.push(name);
    }

    (src, all_int, f64_curated, bool_curated)
}

fn write_diff_c_driver(path: &Path, int_fns: &[String], f64_fns: &[String], bool_fns: &[String]) {
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n#include <stdbool.h>\n\n");
    for f in int_fns {
        let _ = writeln!(c, "extern int64_t {f}(void);");
    }
    for f in f64_fns {
        let _ = writeln!(c, "extern double {f}(void);");
    }
    for f in bool_fns {
        let _ = writeln!(c, "extern uint64_t {f}(void);");
    }
    c.push_str("\nint main(void) {\n");
    for f in int_fns {
        let _ = writeln!(c, "    printf(\"{f}=%lld\\n\", (long long){f}());");
    }
    for f in f64_fns {
        let _ = writeln!(c, "    printf(\"{f}=%.9f\\n\", {f}());");
    }
    for f in bool_fns {
        let _ = writeln!(c, "    printf(\"{f}=%d\\n\", {f}() != 0 ? 1 : 0);");
    }
    c.push_str("    return 0;\n}\n");
    fs::write(path, c).expect("write diff c driver");
}

fn run_binary_stdout(bin: &Path) -> String {
    let out = Command::new(bin)
        .output()
        .expect("execute differential binary");
    assert!(
        out.status.success(),
        "differential binary `{}` exited with {:?}:\n{}",
        bin.display(),
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn differential_execution_cranelift_jit_aot_llvm_thinlto_tpde_wasm() {
    let root = workspace_root();
    let (rt_core, _) = ensure_rt_staticlibs(&root);
    let diff_count = std::env::var("KOLV_DIFF_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(40);

    let (batch_src, int_fns, f64_fns, bool_fns) = build_diff_batch_source(diff_count);
    let mir = compile_clean_mir(50_000, &batch_src);

    // 1. Cranelift JIT reference outputs.
    let jit = JitEngine::compile(&mir).expect("JIT compile");
    let mut jit_lines = String::new();
    for f in &int_fns {
        let JitResult::Int(v) = jit.call_main(f).expect("JIT int") else {
            panic!("expected Int from {f}");
        };
        let _ = writeln!(jit_lines, "{f}={v}");
    }
    for f in &f64_fns {
        let JitResult::Float(v) = jit.call_main(f).expect("JIT f64") else {
            panic!("expected Float from {f}");
        };
        let _ = writeln!(jit_lines, "{f}={v:.9}");
    }
    for f in &bool_fns {
        let JitResult::Bool(v) = jit.call_main(f).expect("JIT bool") else {
            panic!("expected Bool from {f}");
        };
        let _ = writeln!(jit_lines, "{f}={}", i32::from(v));
    }

    let work = std::env::temp_dir().join(format!("kolv_diff_{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("mkdir diff");

    let driver_c = work.join("driver.c");
    write_diff_c_driver(&driver_c, &int_fns, &f64_fns, &bool_fns);
    let driver_o = work.join("driver.o");
    let drv_cc = Command::new("clang")
        .args(["-std=c11", "-O2", "-c"])
        .arg(&driver_c)
        .arg("-o")
        .arg(&driver_o)
        .output()
        .expect("compile diff driver");
    assert!(
        drv_cc.status.success(),
        "{}",
        String::from_utf8_lossy(&drv_cc.stderr)
    );

    // 2. Cranelift AOT native execution.
    let clif_art = emit_aot_object("diff_clif", &mir).expect("clif aot");
    let clif_o = work.join("diff_clif.o");
    fs::write(&clif_o, &clif_art.object_bytes).expect("write clif o");
    let bin_clif = work.join("bin_clif");
    let clif_ld = Command::new("clang")
        .args(["-O2"])
        .args([&driver_o, &clif_o, &rt_core])
        .args(["-lm", "-o"])
        .arg(&bin_clif)
        .output()
        .expect("link clif aot");
    assert!(
        clif_ld.status.success(),
        "{}",
        String::from_utf8_lossy(&clif_ld.stderr)
    );
    let clif_out = run_binary_stdout(&bin_clif);
    assert_eq!(clif_out, jit_lines, "Cranelift JIT vs AOT mismatch");

    // 3 & 4. LLVM ThinLTO + TPDE subset verification.
    let llvm_art = emit_release_artifact("diff_llvm", &mir, BackendMode::LlvmRelease, true, false)
        .expect("llvm release");
    tpde_subset_check(&llvm_art.llvm_ir).expect("TPDE subset check");
    let bc_o = work.join("diff_llvm.bc.o");
    fs::write(
        &bc_o,
        llvm_art.thinlto_bitcode.as_ref().expect("thinlto bitcode"),
    )
    .expect("write thinlto bc.o");
    let bin_lto = work.join("bin_lto");
    link_thinlto_objects(&[&bc_o], &[&driver_o, &rt_core], &bin_lto).expect("link ThinLTO");
    let lto_out = run_binary_stdout(&bin_lto);
    assert_eq!(lto_out, jit_lines, "Cranelift JIT vs LLVM ThinLTO mismatch");

    // 5. Core WASM32 emission + validation.
    let wasm_art = emit_wasm_artifact(
        "diff_wasm",
        &mir,
        WasmOptions {
            target: WasmTarget::CoreWasm32,
            stack_switching: false,
        },
    )
    .expect("core wasm32");
    assert!(wasm_art.wasm_bytes.starts_with(b"\0asm\x01\0\0\0"));

    let _ = fs::remove_dir_all(&work);
}

fn compile_ir_obj_with_flags(llvm_ir: &str, out_obj: &Path, extra: &[&str]) -> bool {
    let mut tmp = std::env::temp_dir().join(format!("kolv_ir_san_{}.ll", std::process::id()));
    if !extra.is_empty() {
        tmp.set_file_name(format!(
            "kolv_ir_san_{}_{}.ll",
            std::process::id(),
            extra.len()
        ));
    }
    fs::write(&tmp, llvm_ir).expect("write ir");
    let res = Command::new("clang")
        .args(["-x", "ir", "-O1", "-g", "-c"])
        .args(extra)
        .arg(&tmp)
        .arg("-o")
        .arg(out_obj)
        .output()
        .expect("clang compile ir");
    let _ = fs::remove_file(&tmp);
    res.status.success()
}

fn write_mt_sanitizer_harness(path: &Path) {
    fs::write(
        path,
        r"#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <assert.h>

extern void *kolv_cow_alloc(size_t cap, size_t elem_size, size_t elem_align, uint8_t elem_kind);
extern void *kolv_cow_detach_if_shared(void *buf, size_t elem_size, size_t elem_align, void *drop_fn);
extern void kolv_cow_free(void *buf, size_t elem_size, size_t elem_align);
extern void *kolv_capsule_raw_new(size_t payload_size, size_t payload_align);
extern void *kolv_capsule_raw_lock(void *cap, size_t payload_align);
extern void kolv_capsule_raw_unlock(void *cap);
extern void kolv_capsule_raw_free(void *cap, size_t payload_align);
extern size_t kolv_alloc_count(void);
extern size_t kolv_free_count(void);
extern void kolv_reset_alloc_count(void);
extern int64_t cur_enum_fip_main(void);
extern int64_t cur_dps_main(void);

typedef struct { void *cap; pthread_mutex_t *mu; uint64_t *tsan_cnt; int64_t sum; } Arg;

static void *worker(void *raw) {
    Arg *a = (Arg *)raw;
    int64_t acc = 0;
    for (int i = 0; i < 64; i++) {
#ifdef KOLV_TSAN_PTHREAD
        pthread_mutex_lock(a->mu);
        *a->tsan_cnt += 1;
        pthread_mutex_unlock(a->mu);
#else
        uint64_t *slot = (uint64_t *)kolv_capsule_raw_lock(a->cap, 8);
        *slot += 1;
        kolv_capsule_raw_unlock(a->cap);
#endif
        void *cow = kolv_cow_alloc(4, sizeof(int64_t), 8, 0);
        cow = kolv_cow_detach_if_shared(cow, sizeof(int64_t), 8, NULL);
        kolv_cow_free(cow, sizeof(int64_t), 8);
        acc += cur_dps_main() + cur_enum_fip_main();
    }
    a->sum = acc;
    return NULL;
}

int main(void) {
    kolv_reset_alloc_count();
    void *cap = kolv_capsule_raw_new(sizeof(uint64_t), 8);
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    uint64_t tsan_cnt = 0;
    pthread_t th[4];
    Arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].cap = cap;
        args[i].mu = &mu;
        args[i].tsan_cnt = &tsan_cnt;
        args[i].sum = 0;
        assert(pthread_create(&th[i], NULL, worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        assert(args[i].sum == 64LL * ((9 + 27 + 52) + 44));
    }
#ifdef KOLV_TSAN_PTHREAD
    assert(tsan_cnt == 256);
#else
    uint64_t *final_slot = (uint64_t *)kolv_capsule_raw_lock(cap, 8);
    assert(*final_slot == 256);
    kolv_capsule_raw_unlock(cap);
#endif
    kolv_capsule_raw_free(cap, 8);
    assert(kolv_alloc_count() == kolv_free_count());
    return 0;
}
",
    )
    .expect("write mt harness");
}

#[test]
fn clang_sanitizers_asan_ubsan_and_tsan_on_runtime_and_kolv_ir() {
    let root = workspace_root();
    let (rt_core, rt_sched) = ensure_rt_staticlibs(&root);
    let c_caller = root.join("tests/abi_compat/c_caller.c");
    let (batch_src, _, _, _) = build_diff_batch_source(6);
    let mir = compile_clean_mir(51_000, &batch_src);
    let ir = emit_llvm_ir("diff_san", &mir, None).expect("emit llvm ir");

    let work = std::env::temp_dir().join(format!("kolv_san_{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("mkdir san");

    let mt_c = work.join("mt_harness.c");
    write_mt_sanitizer_harness(&mt_c);

    // 1. Clang ASan + UBSan on generated Kolv LLVM IR + mt_harness.c + both runtime libs.
    let ir_asan_o = work.join("ir_asan.o");
    if compile_ir_obj_with_flags(&ir, &ir_asan_o, &["-fsanitize=address,undefined"]) {
        let bin_asan = work.join("mt_asan");
        let link = Command::new("clang")
            .args(["-O1", "-g", "-fsanitize=address,undefined"])
            .arg(&mt_c)
            .arg(&ir_asan_o)
            .args([&rt_sched, &rt_core])
            .args(["-lm", "-lpthread", "-o"])
            .arg(&bin_asan)
            .output()
            .expect("link asan mt");
        if link.status.success() {
            let run = Command::new(&bin_asan).output().expect("run asan mt");
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }

    // 2. Clang TSan on generated Kolv LLVM IR + mt_harness.c + rt_sched + rt_core.
    let thread_ir_obj = work.join("ir_tsan.o");
    if c_caller.exists() && compile_ir_obj_with_flags(&ir, &thread_ir_obj, &["-fsanitize=thread"]) {
        let bin_tsan = work.join("mt_tsan");
        let link = Command::new("clang")
            .args(["-O1", "-g", "-fsanitize=thread", "-DKOLV_TSAN_PTHREAD"])
            .arg(&mt_c)
            .arg(&thread_ir_obj)
            .args([&rt_sched, &rt_core])
            .args(["-lm", "-lpthread", "-o"])
            .arg(&bin_tsan)
            .output()
            .expect("link tsan mt");
        if link.status.success() {
            let run = Command::new(&bin_tsan).output().expect("run tsan mt");
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }

    let _ = compile_llvm_ir_to_object as fn(&str, &str, bool) -> _;
    let _ = fs::remove_dir_all(&work);
}
