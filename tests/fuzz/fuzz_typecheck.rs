//! Grammar-guided property and mutation fuzzer for HIR, typechecking, safety, MIR, and TPDE.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use kolv_cap::check_module_safety;
use kolv_codegen_llvm::{emit_llvm_ir, tpde_subset_check};
use kolv_diag::Severity;
use kolv_explain::{explain_compiled, render_text};
use kolv_hir::lower_source;
use kolv_mir::{ExplainStats, lower_and_optimize_mir, verify_mir_module};
use kolv_span::{FileId, SourceMap};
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

fn gen_int_expr(rng: &mut SplitMix64, depth: usize) -> String {
    if depth == 0 {
        return match rng.gen_range(4) {
            0 => "x".to_owned(),
            1 => "y".to_owned(),
            2 => format!("{}", rng.gen_range(25)),
            _ => format!("(-{})", 1 + rng.gen_range(12)),
        };
    }
    let lhs = gen_int_expr(rng, depth - 1);
    let rhs = gen_int_expr(rng, depth - 1);
    let op = ["+", "-", "*"][rng.gen_range(3)];
    format!("({lhs} {op} {rhs})")
}

fn generate_valid_program(rng: &mut SplitMix64, idx: usize) -> String {
    let mut s = String::new();
    match idx % 5 {
        0 => {
            let e1 = gen_int_expr(rng, 2);
            let e2 = gen_int_expr(rng, 2);
            let lim = 2 + rng.gen_range(6);
            let _ = write!(
                s,
                "fn fuzz_fn_{idx}(x: Int, y: Int) -> Int:\n    var acc: Int = {e1}\n    for i in 0..{lim}:\n        if (i % 2) == 0:\n            acc += i\n        else:\n            acc += {e2}\n    return acc\n"
            );
        }
        1 => {
            let k = 1 + rng.gen_range(10);
            let _ = write!(
                s,
                "struct Rec{idx}:\n    a: Int\n    b: Int\n    c: Int\n\nfn make_rec_{idx}(x: Int) -> Rec{idx}:\n    return Rec{idx}(a: x, b: x + {k}, c: x * 2)\n\nfn read_rec_{idx}(x: Int) -> Int:\n    let r = make_rec_{idx}(x)\n    return r.a + r.b + r.c\n"
            );
        }
        2 => {
            let bias = 1 + rng.gen_range(9);
            let _ = write!(
                s,
                "enum T_{idx}:\n    Leaf(Int)\n    Node(T_{idx}, T_{idx})\n\n@fip\nfn tweak_{idx}(take t: T_{idx}) -> T_{idx}:\n    match t:\n        Leaf(v) => Leaf(v + {bias})\n        Node(l, r) => Node(tweak_{idx}(take r), tweak_{idx}(take l))\n"
            );
        }
        3 => {
            let lim = 3 + rng.gen_range(5);
            let _ = write!(
                s,
                "fn slice_scale_{idx}(src: in Slice[F64], dst: inout Slice[F64], n: Int) -> F64:\n    var sum: F64 = 0.0\n    for i in 0..n:\n        dst[i] = src[i] * {lim}.0\n        sum += src[i]\n    return sum\n"
            );
        }
        _ => {
            let _ = write!(
                s,
                "fn cap_hit_{idx}(cap: in Shared[Capsule[Map[Str, Int]]], k: in Str) -> Int:\n    return cap.lock(|m: inout Map[Str, Int]|\n        let n = m.entry(k, default: 0) + 1\n        m[k] = n\n        return n\n    )\n"
            );
        }
    }
    s
}

fn mutate_program_semantics(rng: &mut SplitMix64, base: &str) -> String {
    let swaps = [
        ("inout ", "in "),
        ("in ", "take "),
        ("Int", "F64"),
        ("Int", "Str"),
        ("Int", "Bool"),
        ("take ", ""),
        ("@fip\n", ""),
        ("return ", "let _unused = "),
        ("Slice[F64]", "Arena[Int]"),
    ];
    let (from, to) = swaps[rng.gen_range(swaps.len())];
    base.replacen(from, to, 1)
}

fn run_pipeline_and_check_invariants(file_id: u32, name: &str, src: &str, expect_clean: bool) {
    let mut sm = SourceMap::new();
    let fid = sm.add_file(name, src);
    let hir = lower_source(fid, src);
    let types = typecheck_hir(&hir.module, &[]);
    let safety = check_module_safety(&hir.module, &types);

    let clean = hir
        .diagnostics
        .iter()
        .chain(types.diagnostics.iter())
        .chain(safety.diagnostics.iter())
        .all(|d| d.severity != Severity::Error);

    if expect_clean {
        assert!(
            clean,
            "expected valid fuzz program `{name}` to pass frontend, got HIR={:?} TYPES={:?} SAFETY={:?}\n{src}",
            hir.diagnostics, types.diagnostics, safety.diagnostics
        );
    }

    if clean {
        let mir = lower_and_optimize_mir(&hir.module, &[], &types, &safety);
        verify_mir_module(&mir)
            .unwrap_or_else(|e| panic!("MIR verifier failed on clean `{name}`: {e:?}\n{src}"));
        let stats = ExplainStats::collect(&mir);
        let rep = explain_compiled(name, &sm, &mir, &stats, &safety, None);
        let _text = render_text(&rep);
        let ir = emit_llvm_ir(name, &mir, None)
            .unwrap_or_else(|e| panic!("LLVM IR failed on `{name}`: {e}\n{src}"));
        tpde_subset_check(&ir)
            .unwrap_or_else(|v| panic!("TPDE subset failed on `{name}`: {v:?}\n{src}"));
    }
    let _ = FileId(file_id);
}

fn fuzz_budget() -> (usize, Option<Duration>) {
    let iters = std::env::var("KOLV_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(300);
    let max_secs = std::env::var("KOLV_FUZZ_SECONDS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(Duration::from_secs);
    (iters, max_secs)
}

#[test]
fn fuzz_typechecker_safety_mir_and_tpde() {
    let mut rng = SplitMix64::new(0x5459_5045_4348_454B);
    let (min_iters, time_limit) = fuzz_budget();
    let start = Instant::now();

    let mut idx = 0usize;
    loop {
        if let Some(limit) = time_limit {
            if start.elapsed() >= limit {
                break;
            }
        } else if idx >= min_iters {
            break;
        }
        let valid_src = generate_valid_program(&mut rng, idx);
        let fid_base = u32::try_from((idx % 20_000) * 2 + 1).unwrap_or(1);
        run_pipeline_and_check_invariants(fid_base, &format!("fuzz_valid_{idx}"), &valid_src, true);

        let mutated_src = mutate_program_semantics(&mut rng, &valid_src);
        run_pipeline_and_check_invariants(
            fid_base + 1,
            &format!("fuzz_mut_{idx}"),
            &mutated_src,
            false,
        );
        idx += 1;
    }
}

#[test]
fn negative_safety_corpus_always_rejected() {
    let invalid_programs: &[(&str, &str)] = &[
        ("neg_in_mut", "fn bad_mut(x: in Int):\n    x = 42\n"),
        (
            "neg_inout_alias",
            "fn bump(a: inout Int, b: inout Int):\n    a = b\n\nfn caller(x: inout Int):\n    bump(x, x)\n",
        ),
        (
            "neg_esc_borrow",
            "fn reg(cb: esc fn() -> Int) -> Int:\n    return cb()\n\nfn bad_esc(x: in Int) -> Int:\n    return reg(|| x)\n",
        ),
        (
            "neg_cyclic_struct",
            "struct LoopNode:\n    val: Int\n    next: LoopNode\n",
        ),
        (
            "neg_fip_alloc",
            "enum PairE:\n    Item(Int)\n\n@fip\nfn bad_fip(x: Int) -> PairE:\n    return Item(x)\n",
        ),
        (
            "neg_return_type_mismatch",
            "fn bad_ret() -> Int:\n    return true\n",
        ),
        (
            "neg_non_exhaustive_match",
            "enum Color:\n    Red\n    Green\n    Blue\n\nfn code(c: Color) -> Int:\n    match c:\n        Red => 1\n        Green => 2\n",
        ),
        (
            "neg_use_after_take",
            "enum Boxed:\n    Val(Int)\n\nfn consume(take b: Boxed) -> Int:\n    match b:\n        Val(v) => v\n\nfn bad_take(take b: Boxed) -> Int:\n    let x = consume(take b)\n    return x + consume(take b)\n",
        ),
    ];

    for (idx, &(name, src)) in invalid_programs.iter().enumerate() {
        let fid = FileId(u32::try_from(idx + 90_000).unwrap_or(90_000));
        let hir = lower_source(fid, src);
        let types = typecheck_hir(&hir.module, &[]);
        let safety = check_module_safety(&hir.module, &types);
        let has_err = hir
            .diagnostics
            .iter()
            .chain(types.diagnostics.iter())
            .chain(safety.diagnostics.iter())
            .any(|d| d.severity == Severity::Error);
        assert!(
            has_err,
            "invalid safety/type program `{name}` unexpectedly passed:\n{src}"
        );
    }
}
