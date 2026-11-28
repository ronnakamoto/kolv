//! M1 execution, ownership, and FFI interoperability stress gates.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

use kolv_codegen_cranelift::{JitEngine, compile_source_to_mir, emit_aot_object};
use kolv_explain::explain_source;
use kolv_rt_core::mem::{kolv_alloc_count, kolv_free, kolv_free_count, kolv_reset_alloc_count};
use kolv_rt_core::{CowBuf, RcKind, cow_data_ptr, kolv_cow_alloc, kolv_cow_free};
use kolv_rt_sched::{Capsule, Shared, parallel_scope};
use kolv_span::FileId;

static ALLOC_LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone, Copy)]
struct SendCowPtr(*mut CowBuf);

// SAFETY: Managed via atomic reference counting inside `Capsule` locks.
unsafe impl Send for SendCowPtr {}
// SAFETY: Shared access synchronizes through `Capsule` and atomic header operations.
unsafe impl Sync for SendCowPtr {}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn alloc_i64_cow_buf(vals: &[i64]) -> *mut CowBuf {
    let buf = kolv_cow_alloc(vals.len().max(1), 8, 8, RcKind::LocalNonAtomic as u8);
    assert!(!buf.is_null(), "kolv_cow_alloc failed");
    // SAFETY: Newly allocated `CowBuf` has capacity >= `vals.len()` and 8-byte alignment.
    unsafe {
        (*buf).len = vals.len();
        #[allow(clippy::cast_ptr_alignment)]
        let data = cow_data_ptr(buf, 8).cast::<i64>();
        for (i, &v) in vals.iter().enumerate() {
            data.add(i).write(v);
        }
    }
    buf
}

fn free_tree_iterative(root: *mut u8) -> usize {
    let mut stack = vec![root];
    let mut visited = 0usize;
    while let Some(node) = stack.pop() {
        assert!(!node.is_null());
        visited += 1;
        // SAFETY: `Tree` cells have tag at +8 (`1` = `Node`) and children at +16, +24, all 8-byte aligned.
        #[allow(clippy::cast_ptr_alignment)]
        let tag = unsafe { node.add(8).cast::<i64>().read() };
        if tag == 1 {
            // SAFETY: `Node` variant stores two valid 8-byte aligned child pointers at +16 and +24.
            #[allow(clippy::cast_ptr_alignment)]
            let left = unsafe { node.add(16).cast::<*mut u8>().read() };
            // SAFETY: Same valid 8-byte aligned `Node` layout.
            #[allow(clippy::cast_ptr_alignment)]
            let right = unsafe { node.add(24).cast::<*mut u8>().read() };
            stack.push(left);
            stack.push(right);
        }
        // SAFETY: Every `Tree` node was allocated via `kolv_alloc(32, 8)`.
        unsafe { kolv_free(node, 32, 8) };
    }
    visited
}

#[test]
fn m1_stress_01_nested_cow_100k_zero_alloc_steady_state() {
    let _guard = ALLOC_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let src = fs::read_to_string(workspace_root().join("tests/m1_stress/01_nested_cow.kolv"))
        .expect("read 01_nested_cow");
    let mir = compile_source_to_mir(FileId(101), &src).expect("compile 01");
    let jit = JitEngine::compile(&mir).expect("jit 01");

    let row0 = alloc_i64_cow_buf(&[0, 0, 0, 0]);
    let row1 = alloc_i64_cow_buf(&[0, 0, 0, 0]);
    let row2 = alloc_i64_cow_buf(&[0, 0, 0, 0]);
    let row3 = alloc_i64_cow_buf(&[0, 0, 0, 0]);
    let outer = alloc_i64_cow_buf(&[row0 as i64, row1 as i64, row2 as i64, row3 as i64]);

    kolv_reset_alloc_count();
    let total = jit
        .call_i64_2("mutate_nested", outer as i64, 100_000)
        .expect("run mutate_nested");
    assert_eq!(total, 100_000);
    assert_eq!(
        kolv_alloc_count(),
        0,
        "steady-state COW mutations must perform 0 heap allocations"
    );

    // SAFETY: `row0..row3` and `outer` are unique local `CowBuf`s.
    unsafe {
        kolv_cow_free(row0, 8, 8);
        kolv_cow_free(row1, 8, 8);
        kolv_cow_free(row2, 8, 8);
        kolv_cow_free(row3, 8, 8);
        kolv_cow_free(outer, 8, 8);
    }
}

#[test]
fn m1_stress_02_arena_graph_50k_cyclic_traversal() {
    let _guard = ALLOC_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let src = fs::read_to_string(workspace_root().join("tests/m1_stress/02_arena_graph.kolv"))
        .expect("read 02_arena_graph");
    let explain = explain_source("02_arena_graph.kolv", &src, Some("sum_arena_nodes"));
    assert!(explain.functions[0].arena_views >= 1);

    let mir = compile_source_to_mir(FileId(102), &src).expect("compile 02");
    let jit = JitEngine::compile(&mir).expect("jit 02");

    let n: usize = 50_000;
    let n_i64 = i64::try_from(n).expect("fits i64");
    kolv_reset_alloc_count();
    let next_ids: Vec<i64> = (0..n)
        .map(|i| i64::try_from((i + 1) % n).expect("fits i64"))
        .collect();
    let gens = vec![7i64; n];
    let next_buf = alloc_i64_cow_buf(&next_ids);
    let gen_buf = alloc_i64_cow_buf(&gens);

    let ptr = jit.fn_ptr("walk_cycle_50k").expect("walk_cycle_50k");
    // SAFETY: `walk_cycle_50k` matches `(Slice, Slice, Int, Int) -> Int` C ABI signature.
    let func: unsafe extern "C" fn(i64, i64, i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
    // SAFETY: Valid `CowBuf` pointers passed by read-only borrow and `n == 50_000`.
    let sum = unsafe { func(next_buf as i64, gen_buf as i64, 7, n_i64) };
    let expected = n_i64 * (n_i64 - 1) / 2;
    assert_eq!(sum, expected);

    // SAFETY: Buffers allocated above and unused after traversal.
    unsafe {
        kolv_cow_free(next_buf, 8, 8);
        kolv_cow_free(gen_buf, 8, 8);
    }
    assert_eq!(kolv_alloc_count(), 2);
    assert_eq!(kolv_free_count(), 2);
}

#[test]
fn m1_stress_03_fip_mirror_1m_nodes_under_200ms() {
    let _guard = ALLOC_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let src = fs::read_to_string(workspace_root().join("tests/m1_stress/03_fip_mirror.kolv"))
        .expect("read 03_fip_mirror");
    let explain = explain_source("03_fip_mirror.kolv", &src, Some("mirror"));
    let st = &explain.functions[0];
    assert!(st.uses_trmc && st.reuse_sites >= 2 && st.fresh_allocs == 0);
    assert_eq!(st.rc_ops, 0);

    let mir = compile_source_to_mir(FileId(103), &src).expect("compile 03");
    let jit = JitEngine::compile(&mir).expect("jit 03");

    // Depth 19 balanced binary tree holds 2^20 - 1 = 1,048,575 nodes (> 1,000,000).
    let tree = jit.call_i64_2("build_tree", 19, 1).expect("build 1M tree");
    let orig_left = jit.call_i64_1("leftmost", tree).expect("orig_left");
    let orig_right = jit.call_i64_1("rightmost", tree).expect("orig_right");
    assert_ne!(orig_left, orig_right);

    kolv_reset_alloc_count();
    let t0 = Instant::now();
    let mirrored = jit.call_i64_1("mirror", tree).expect("mirror 1M");
    let elapsed = t0.elapsed();
    let allocs = kolv_alloc_count();
    eprintln!(
        "[m1_stress_03] 1,048,575-node @fip mirror: elapsed={:.2}ms, alloc_count={allocs}",
        elapsed.as_secs_f64() * 1000.0
    );

    assert_eq!(allocs, 0, "@fip mirror must allocate 0 nodes");
    assert!(
        elapsed.as_millis() < 200,
        "mirror exceeded 200ms budget: {elapsed:?}"
    );
    assert_eq!(
        jit.call_i64_1("leftmost", mirrored).expect("m left"),
        orig_right
    );
    assert_eq!(
        jit.call_i64_1("rightmost", mirrored).expect("m right"),
        orig_left
    );

    let freed = free_tree_iterative(mirrored as *mut u8);
    assert_eq!(freed, (1 << 20) - 1);
}

#[test]
fn m1_stress_04_capsule_parallel_8_threads() {
    let _guard = ALLOC_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let src = fs::read_to_string(workspace_root().join("tests/m1_stress/04_capsule_parallel.kolv"))
        .expect("read 04_capsule_parallel");
    let explain = explain_source("04_capsule_parallel.kolv", &src, None);
    let copy_stats = explain
        .functions
        .iter()
        .find(|f| f.fn_name == "copy_from_capsule")
        .expect("copy_from_capsule");
    let take_stats = explain
        .functions
        .iter()
        .find(|f| f.fn_name == "take_from_capsule")
        .expect("take_from_capsule");
    assert_eq!(copy_stats.detach_if_shared, 1);
    assert_eq!(take_stats.detach_if_shared, 0);

    let mir = compile_source_to_mir(FileId(104), &src).expect("compile 04");
    let jit = JitEngine::compile(&mir).expect("jit 04");
    let kernel_ptr = jit.fn_ptr("worker_kernel").expect("worker_kernel") as usize;

    let shared_buf = kolv_cow_alloc(4, 8, 8, RcKind::SharedAtomic as u8);
    assert!(!shared_buf.is_null());
    // SAFETY: Newly allocated 8-byte aligned `CowBuf` has space for 4 `i64` elements.
    unsafe {
        #[allow(clippy::cast_ptr_alignment)]
        cow_data_ptr(shared_buf, 8).cast::<i64>().write(99);
        (*shared_buf).len = 1;
    }
    let cap = Shared::new(Capsule::new((0i64, SendCowPtr(shared_buf))));

    let grand_total: i64 = parallel_scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..8i64 {
            let cap_ref = Shared::clone(&cap);
            handles.push(s.fork(move || {
                // SAFETY: Finalized JIT code lives longer than `parallel_scope` and matches `(i64, i64) -> i64`.
                let kernel: unsafe extern "C" fn(i64, i64) -> i64 =
                    unsafe { std::mem::transmute(kernel_ptr as *const u8) };
                let mut local_sum = 0i64;
                for iter in 0..500i64 {
                    // SAFETY: JIT call with scalar `(tid, iter)` arguments.
                    let val = unsafe { kernel(tid, iter) };
                    local_sum += val;
                    let shared_ptr = cap_ref.get().lock(|(acc, buf)| {
                        *acc += val;
                        // SAFETY: Protected by capsule mutex with live `SharedAtomic` header.
                        unsafe { (*buf.0).header.inc_atomic() };
                        buf.0
                    });
                    // SAFETY: Retained handle (`rc >= 2`) detaches privately outside the lock.
                    let owned = unsafe { Capsule::<()>::detach_cow_return(shared_ptr, 8, 8, None) };
                    assert_ne!(owned, shared_ptr);
                    // SAFETY: Detached buffer is private and uniquely owned.
                    unsafe { kolv_cow_free(owned, 8, 8) };
                }
                local_sum
            }));
        }
        handles
            .into_iter()
            .map(kolv_rt_sched::JoinHandle::join)
            .sum()
    });

    let cap_acc = cap.get().lock(|(acc, _)| *acc);
    assert_eq!(cap_acc, grand_total);
    // SAFETY: Capsule holds the last surviving reference to `shared_buf`.
    unsafe { kolv_cow_free(shared_buf, 8, 8) };
}

#[test]
fn m1_stress_05_c_buffer_matmul_links_core_only() {
    let root = workspace_root();
    let src = fs::read_to_string(root.join("tests/m1_stress/05_c_buffer.kolv"))
        .expect("read 05_c_buffer");
    let mir = compile_source_to_mir(FileId(105), &src).expect("compile 05");
    let artifact = emit_aot_object("05_c_buffer", &mir).expect("emit object");

    let work = std::env::temp_dir().join(format!("kolv_m1_c_buf_{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("mkdir");
    let obj_path = work.join("05_c_buffer.o");
    fs::write(&obj_path, &artifact.object_bytes).expect("write .o");

    let nm_out = Command::new("nm")
        .arg("-u")
        .arg(&obj_path)
        .output()
        .expect("run nm -u");
    assert!(nm_out.status.success(), "nm failed");
    let undefined = String::from_utf8_lossy(&nm_out.stdout);
    assert!(
        !undefined.contains("kolv_handler")
            && !undefined.contains("kolv_capsule")
            && !undefined.contains("kolv_rt_sched"),
        "pure numerical `.o` must not depend on kolv-rt-sched symbols:\n{undefined}"
    );

    let lib_a = root.join("target/debug/libkolv_rt_core.a");
    if !lib_a.exists() {
        let build = Command::new("cargo")
            .current_dir(&root)
            .args(["build", "-p", "kolv-rt-core"])
            .status()
            .expect("build kolv-rt-core");
        assert!(build.success(), "cargo build -p kolv-rt-core failed");
    }

    let bin_path = work.join("matmul_runner");
    let c_src = root.join("tests/m1_stress/05_c_buffer.c");
    let cc_out = Command::new("cc")
        .args(["-O2", "-Wall", "-Wextra"])
        .arg(&c_src)
        .arg(&obj_path)
        .arg(&lib_a)
        .args(["-lm", "-o"])
        .arg(&bin_path)
        .output()
        .expect("run cc");
    assert!(
        cc_out.status.success(),
        "C link failed:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let run_out = Command::new(&bin_path).output().expect("execute C harness");
    assert!(
        run_out.status.success(),
        "C harness failed (exit {:?}):\n{}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );
    let _ = fs::remove_dir_all(&work);
}
