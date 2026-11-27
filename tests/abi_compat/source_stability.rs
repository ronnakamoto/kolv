//! 100+ program Kolv v1.0.0 source-stability lock suite.

use std::fs;
use std::path::{Path, PathBuf};

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::{JitEngine, JitResult};
use kolv_codegen_llvm::{emit_llvm_ir, tpde_subset_check};
use kolv_diag::Severity;
use kolv_fmt::format_source;
use kolv_hir::lower_source;
use kolv_mir::{lower_and_optimize_mir, verify_mir_module};
use kolv_span::FileId;
use kolv_syntax::parse;
use kolv_types::typecheck_hir;

#[derive(Debug, Clone, Copy)]
enum ExpectedJit {
    Int(i64),
    Float(f64),
    Bool(bool),
}

const INLINE_STABILITY_CASES: &[(&str, &str)] = &[
    // 1..15: Primitives, bindings, control flow, loops
    (
        "s01_int_arith",
        "fn main() -> Int:\n    return (10 + 20) * 3 - 5\n",
    ),
    (
        "s02_let_var_mut",
        "fn main() -> Int:\n    let a = 7\n    var b: Int = a + 3\n    b += 5\n    return b\n",
    ),
    (
        "s03_if_elif_else",
        "fn pick(x: Int) -> Int:\n    var out: Int = 0\n    if x < 0:\n        out = -1\n    elif x == 0:\n        out = 0\n    else:\n        out = 1\n    return out\n\nfn main() -> Int:\n    return pick(-4) + pick(0) + pick(9)\n",
    ),
    (
        "s04_while_loop",
        "fn main() -> Int:\n    var i: Int = 0\n    var sum: Int = 0\n    while i < 10:\n        sum += i\n        i += 1\n    return sum\n",
    ),
    (
        "s05_for_range",
        "fn main() -> Int:\n    var acc: Int = 0\n    for i in 1..11:\n        acc += i\n    return acc\n",
    ),
    (
        "s06_for_break_continue",
        "fn main() -> Int:\n    var acc: Int = 0\n    for i in 0..20:\n        if i % 2 == 0:\n            continue\n        if i > 11:\n            break\n        acc += i\n    return acc\n",
    ),
    (
        "s07_bool_logic",
        "fn check(a: Bool, b: Bool) -> Bool:\n    return (a and not b) or (b and a)\n\nfn main() -> Bool:\n    return check(true, false)\n",
    ),
    (
        "s08_f64_ops",
        "fn main() -> F64:\n    let a = 3.5\n    let b = 2.0\n    return a * b + 1.25\n",
    ),
    (
        "s09_f64_sqrt_conv",
        "fn main() -> Int:\n    let x = sqrt(81.0)\n    return x.to_int()\n",
    ),
    (
        "s10_int_to_f64",
        "fn main() -> F64:\n    let x: Int = 12\n    return x.to_f64() / 4.0\n",
    ),
    (
        "s11_bitwise_intrinsics",
        "fn main() -> Int:\n    let s = bit_shl(3, 4)\n    let o = bit_or(s, 5)\n    let a = bit_and(o, 63)\n    let x = bit_xor(a, 1)\n    return bit_shr(x, 1)\n",
    ),
    (
        "s12_u8_u16_u32_u64",
        "fn mix(a: U8, b: U16, c: U32, d: U64) -> Int:\n    return a.to_int() + b.to_int() + c.to_int() + d.to_int()\n",
    ),
    (
        "s13_i8_i16_i32_i64",
        "fn mix(a: I8, b: I16, c: I32, d: I64) -> Int:\n    return a.to_int() + b.to_int() + c.to_int() + d.to_int()\n",
    ),
    (
        "s14_f32_scalar",
        "fn half(x: F32) -> F32:\n    return x * 0.5\n",
    ),
    ("s15_unit_return", "fn noop() -> ():\n    return\n"),
    // 16..30: Structs, tuples, DPS, methods, value semantics
    (
        "s16_small_struct",
        "struct Pt:\n    x: Int\n    y: Int\n\nfn sum_pt(p: in Pt) -> Int:\n    return p.x + p.y\n\nfn main() -> Int:\n    let p = Pt(x: 4, y: 9)\n    return sum_pt(p)\n",
    ),
    (
        "s17_dps_struct",
        "struct Box3:\n    x: Int\n    y: Int\n    z: Int\n\nfn mk(n: Int) -> Box3:\n    return Box3(x: n, y: n + 1, z: n * 2)\n\nfn main() -> Int:\n    let b = mk(5)\n    return b.x + b.y + b.z\n",
    ),
    (
        "s18_nested_struct",
        "struct Inner:\n    v: Int\n\nstruct Outer:\n    inner: Inner\n    bias: Int\n\nfn read_outer(o: in Outer) -> Int:\n    return o.inner.v + o.bias\n",
    ),
    (
        "s19_struct_inout_mut",
        "struct Counter:\n    n: Int\n\nfn inc(c: inout Counter, d: Int):\n    c.n += d\n\nfn main() -> Int:\n    var c = Counter(n: 10)\n    inc(inout c, 7)\n    return c.n\n",
    ),
    (
        "s20_tuple_val",
        "fn swap_pair(a: Int, b: Int) -> (Int, Int):\n    return (b, a)\n",
    ),
    (
        "s21_value_copy_vec",
        "fn main() -> Int:\n    var a: Vec[Int] = [1, 2, 3]\n    var b: Vec[Int] = a\n    b[0] = 99\n    return a[0] + b[0]\n",
    ),
    (
        "s22_vec_push_len",
        "fn build_len() -> Int:\n    var xs = Vec[Int].new()\n    xs.push(10)\n    xs.push(20)\n    return xs.len()\n",
    ),
    (
        "s23_vec_literal_sum",
        "fn main() -> Int:\n    let xs: Vec[Int] = [3, 6, 9, 12]\n    var acc: Int = 0\n    for i in 0..4:\n        acc += xs[i]\n    return acc\n",
    ),
    (
        "s24_map_entry",
        "fn count_hit(m: inout Map[Str, Int], k: in Str) -> Int:\n    let next = m.entry(k, default: 0) + 1\n    m[k] = next\n    return next\n",
    ),
    (
        "s25_nested_map_vec",
        "fn push_sample(t: inout Map[Str, Vec[F64]], k: in Str, v: F64):\n    t.entry(k, default: Vec.new()).push(v)\n",
    ),
    (
        "s26_slice_matmul",
        "fn scale_slice(a: in Slice[F64], out: inout Slice[F64], n: Int, k: F64):\n    for i in 0..n:\n        out[i] = a[i] * k\n",
    ),
    (
        "s27_str_as_bytes",
        "fn first_byte(s: in Str) -> Int:\n    let b = s.as_bytes()\n    if b.len() > 0:\n        return b[0].to_int()\n    return -1\n",
    ),
    (
        "s28_top_binding",
        "fn factor() -> Int:\n    return 6\n\nfn main() -> Int:\n    return 7 * factor()\n",
    ),
    (
        "s29_recursive_fib",
        "fn fib(n: Int) -> Int:\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nfn main() -> Int:\n    return fib(12)\n",
    ),
    (
        "s30_mut_shadowing",
        "fn main() -> Int:\n    let x = 3\n    let y = x + 4\n    var z: Int = y * 2\n    z -= 1\n    return z\n",
    ),
    // 31..45: Enums, exhaustive match, Option, Result, ?
    (
        "s31_unit_enum",
        "enum Dir:\n    North\n    South\n    East\n    West\n\nfn code(d: Dir) -> Int:\n    match d:\n        North => 1\n        South => 2\n        East => 3\n        West => 4\n\nfn main() -> Int:\n    return code(East) + code(North)\n",
    ),
    (
        "s32_payload_enum",
        "enum Expr:\n    Num(Int)\n    Add(Expr, Expr)\n\nfn eval(e: in Expr) -> Int:\n    match e:\n        Num(v) => v\n        Add(l, r) => eval(l) + eval(r)\n\nfn main() -> Int:\n    let e = Add(Num(11), Add(Num(22), Num(9)))\n    return eval(e)\n",
    ),
    (
        "s33_wildcard_match",
        "enum Kind:\n    A\n    B\n    C\n\nfn is_a(k: Kind) -> Bool:\n    match k:\n        A => true\n        _ => false\n\nfn main() -> Bool:\n    return is_a(A)\n",
    ),
    (
        "s34_option_some_none",
        "fn unwrap_or(opt: Option[Int], fallback: Int) -> Int:\n    match opt:\n        Some(v) => v\n        None => fallback\n\nfn main() -> Int:\n    return unwrap_or(Some(40), 0) + unwrap_or(None, 2)\n",
    ),
    (
        "s35_result_match",
        "fn parse_pos(n: Int) -> Result[Int, Str]:\n    if n < 0:\n        return Err(\"neg\")\n    return Ok(n * 2)\n\nfn main() -> Int:\n    match parse_pos(21):\n        Ok(v) => v\n        Err(_e) => -1\n",
    ),
    (
        "s36_result_try",
        "fn step1(x: Int) -> Result[Int, Str]:\n    if x == 0:\n        return Err(\"zero\")\n    return Ok(x + 10)\n\nfn step2(x: Int) -> Result[Int, Str]:\n    let a: Int = step1(x)?\n    return Ok(a * 2)\n",
    ),
    (
        "s37_enum_free_cell",
        "enum List:\n    Nil\n    Cons(Int, List)\n\nfn drop_list(take xs: List):\n    match xs:\n        Nil =>\n            free_cell(take xs)\n        Cons(_h, t) =>\n            drop_list(take t)\n            free_cell(take xs)\n",
    ),
    (
        "s38_fip_tree_mirror",
        "enum Tree:\n    Leaf(Int)\n    Node(Tree, Tree)\n\n@fip\nfn mirror(take t: Tree) -> Tree:\n    match t:\n        Leaf(v) => Leaf(v)\n        Node(l, r) => Node(mirror(take r), mirror(take l))\n\nfn left_val(t: in Tree) -> Int:\n    match t:\n        Leaf(v) => v\n        Node(l, _r) => left_val(l)\n\nfn main() -> Int:\n    let t = Node(Leaf(10), Leaf(99))\n    let m = mirror(take t)\n    return left_val(m)\n",
    ),
    (
        "s39_fip_list_inc",
        "enum IntList:\n    End\n    Link(Int, IntList)\n\n@fip\nfn inc_all(take xs: IntList) -> IntList:\n    match xs:\n        End => End\n        Link(h, t) => Link(h + 1, inc_all(take t))\n",
    ),
    (
        "s40_nested_match",
        "enum PairOpt:\n    Both(Int, Int)\n    One(Int)\n    Empty\n\nfn score(p: PairOpt) -> Int:\n    match p:\n        Both(a, b) => a * b\n        One(a) => a\n        Empty => 0\n\nfn main() -> Int:\n    return score(Both(6, 7))\n",
    ),
    (
        "s41_generic_enum",
        "enum Either[L, R]:\n    Left(L)\n    Right(R)\n\nfn unwrap_left(e: in Either[Int, Bool], def: Int) -> Int:\n    match e:\n        Left(v) => v\n        Right(_b) => def\n",
    ),
    (
        "s42_result_unit",
        "fn ok_unit() -> Result[(), Str]:\n    return Ok(())\n",
    ),
    (
        "s43_result_chain",
        "fn f1() -> Result[Int, Int]:\n    return Ok(5)\n\nfn f2() -> Result[Int, Int]:\n    let x: Int = f1()?\n    let y: Int = f1()?\n    return Ok(x + y)\n",
    ),
    (
        "s44_enum_multi_payload",
        "enum Packet:\n    Data(Int, Int, Int)\n    Ping\n\nfn sum_pkt(p: in Packet) -> Int:\n    match p:\n        Data(a, b, c) => a + b + c\n        Ping => 0\n",
    ),
    (
        "s45_match_arm_block",
        "enum Mode:\n    Fast\n    Safe\n\nfn run_mode(m: Mode) -> Int:\n    match m:\n        Fast =>\n            let a = 10\n            a * 3\n        Safe =>\n            let b = 4\n            b + 1\n",
    ),
    // 46..60: Borrows (in/inout/take), disjoint index checks, Method Bundles
    (
        "s46_in_default_mode",
        "fn add_in(a: Int, b: in Int) -> Int:\n    return a + b\n\nfn main() -> Int:\n    return add_in(19, 23)\n",
    ),
    (
        "s47_inout_swap",
        "fn swap_first_two(xs: inout Vec[Int]):\n    let t = xs[0]\n    xs[0] = xs[1]\n    xs[1] = t\n\nfn main() -> Int:\n    var xs: Vec[Int] = [3, 8]\n    swap_first_two(inout xs)\n    return xs[0] * 10 + xs[1]\n",
    ),
    (
        "s48_disjoint_slice_swap",
        "fn swap_f(a: inout F64, b: inout F64):\n    let t = a\n    a = b\n    b = t\n\nfn swap_idx(arr: inout Slice[F64], i: Int, j: Int):\n    swap_f(arr[i], arr[j])\n",
    ),
    (
        "s49_disjoint_struct_fields",
        "struct Two:\n    left: Int\n    right: Int\n\nfn bump(x: inout Int, d: Int):\n    x += d\n\nfn bump_both(p: inout Two):\n    bump(inout p.left, 2)\n    bump(inout p.right, 5)\n",
    ),
    (
        "s50_take_ownership",
        "enum Boxed:\n    Item(Int)\n\nfn consume(take b: Boxed) -> Int:\n    match b:\n        Item(v) => v\n\nfn main() -> Int:\n    let b = Item(55)\n    return consume(take b)\n",
    ),
    (
        "s51_bundle_vec",
        "bundle Bag[T].slot(i: Int):\n    in    -> in T\n    inout -> inout T\n    take  -> T\n",
    ),
    (
        "s52_bundle_use_in_inout",
        "bundle Vec[T].at(idx: Int):\n    in    -> in T\n    inout -> inout T\n    take  -> T\n\nfn read_first(xs: in Vec[Int]) -> Int:\n    return xs[0]\n\nfn bump_first(xs: inout Vec[Int]):\n    xs[0] += 1\n",
    ),
    (
        "s53_bundle_take",
        "bundle Vec[T].at(idx: Int):\n    in    -> in T\n    inout -> inout T\n    take  -> T\n\nfn take_item(take xs: Vec[Int]) -> Int:\n    return take xs[0]\n",
    ),
    (
        "s54_readonly_aliasing",
        "fn dot_self(xs: in Slice[F64], n: Int) -> F64:\n    var acc = 0.0\n    for i in 0..n:\n        acc += xs[i] * xs[i]\n    return acc\n",
    ),
    (
        "s55_borrow_proj_chain",
        "struct Inner:\n    vals: Vec[Int]\n\nstruct Holder:\n    inner: Inner\n\nfn push_inner(h: inout Holder, x: Int):\n    h.inner.vals.push(x)\n",
    ),
    // 61..75: Generics, Traits, dyn Trait, Closures, Capless, Defer/With
    (
        "s61_generic_fn_mono",
        "fn id[T](x: in T) -> T:\n    return x\n\nfn main() -> Int:\n    return id(42)\n",
    ),
    (
        "s62_generic_struct",
        "struct PairIntBool:\n    first: Int\n    second: Bool\n\nfn choose_first[A, B](a: in A, _b: in B) -> A:\n    return a\n\nfn make_pair(a: Int, b: Bool) -> PairIntBool:\n    return PairIntBool(first: choose_first(a, b), second: b)\n",
    ),
    (
        "s63_trait_impl",
        "trait Weight:\n    fn weight(in self) -> Int\n\nstruct Crate:\n    kg: Int\n\nimpl Weight for Crate:\n    fn weight(in self) -> Int:\n        return self.kg\n",
    ),
    (
        "s64_dyn_trait",
        "trait Measurable:\n    fn measure(in self) -> Int\n\nstruct Rod:\n    len: Int\n\nimpl Measurable for Rod:\n    fn measure(in self) -> Int:\n        return self.len\n\nfn total_len(items: in Vec[dyn Measurable]) -> Int:\n    return items.len()\n",
    ),
    (
        "s65_inline_closure",
        "fn apply_twice(x: Int, f: fn(Int) -> Int) -> Int:\n    return f(f(x))\n",
    ),
    (
        "s66_esc_closure",
        "fn register_cb(cb: esc fn(Int) -> Int) -> Int:\n    return cb(10)\n\nfn caller() -> Int:\n    let bias = 5\n    return register_cb(|v| v + bias)\n",
    ),
    (
        "s67_with_defer",
        "fn scoped_io(path: in Str, payload: in Slice[U8]) -> Result[(), IoError]:\n    with file = File.create(path)?:\n        defer file.flush()?\n        file.write_all(payload)?\n    return Ok(())\n",
    ),
    (
        "s68_nested_defer",
        "fn ordered_defer(a: in Str, b: in Str, data: in Slice[U8]) -> Result[(), IoError]:\n    with f1 = File.create(a)?:\n        defer f1.flush()?\n        with f2 = File.create(b)?:\n            defer f2.flush()?\n            f2.write_all(data)?\n    return Ok(())\n",
    ),
    (
        "s69_arena_cyclic_graph",
        "struct GNode:\n    val: Int\n    next: Vec[Id[GNode]]\n\nfn build_cycle(g: inout Arena[GNode]):\n    let a = g.insert(GNode(val: 1, next: Vec.new()))\n    let b = g.insert(GNode(val: 2, next: Vec.new()))\n    g[a].next.push(b)\n    g[b].next.push(a)\n\nfn sum_edges(g: in Arena[GNode]) -> Int:\n    return g.view(|v| v.fold(0, |acc, n| acc + n.next.len()))\n",
    ),
    (
        "s70_arena_for_each",
        "struct Cell:\n    weight: Int\n\nfn sum_cells(g: in Arena[Cell]) -> Int:\n    return g.view(|v| v.fold(0, |acc, c| acc + c.weight))\n",
    ),
    // 76..90: Concurrency, Capsule, Shared, Interop, @test, Alloc telemetry
    (
        "s76_parallel_scope_slices",
        "fn dot_part(a: in Slice[F64], b: in Slice[F64]) -> F64:\n    var acc = 0.0\n    for i in 0..a.len():\n        acc += a[i] * b[i]\n    return acc\n\nfn par_dot(xs: in Slice[F64], ys: in Slice[F64]) -> F64:\n    let mid = xs.len() / 2\n    return parallel.scope(|s|\n        let l = s.fork(|| dot_part(xs[..mid], ys[..mid]))\n        let r = s.fork(|| dot_part(xs[mid..], ys[mid..]))\n        l.join() + r.join()\n    )\n",
    ),
    (
        "s77_shared_capsule_scalar",
        "fn bump_hit(cap: in Shared[Capsule[Map[Str, Int]]], k: in Str) -> Int:\n    return cap.lock(|m: inout Map[Str, Int]|\n        let n = m.entry(k, default: 0) + 1\n        m[k] = n\n        return n\n    )\n",
    ),
    (
        "s78_capsule_cow_detach",
        "fn read_copy(cap: in Shared[Capsule[Map[Str, Str]]], k: in Str) -> Str:\n    return cap.lock(|m: inout Map[Str, Str]|\n        return m[k]\n    )\n",
    ),
    (
        "s79_capsule_take_return",
        "fn take_out(cap: in Shared[Capsule[Map[Str, Str]]], k: in Str) -> Str:\n    return cap.lock(|m: inout Map[Str, Str]|\n        let v = m[k]\n        return take v\n    )\n",
    ),
    (
        "s80_shared_immutable",
        "struct Config:\n    threads: Int\n\nfn get_threads(cfg: in Shared[Config]) -> Int:\n    return 4\n",
    ),
    (
        "s81_arrow_array_view",
        "fn sum_arrow(col: in ArrowArrayView[F64]) -> F64:\n    var s = 0.0\n    for i in 0..col.len():\n        s += col[i]\n    return s\n",
    ),
    (
        "s82_arrow_device_array",
        "fn sum_dev(col: in ArrowDeviceArray[F64]) -> F64:\n    var s = 0.0\n    for i in 0..col.len():\n        s += col[i]\n    return s\n",
    ),
    (
        "s83_dlpack_tensor",
        "fn scale_tensor(src: in DlPackTensor[F64], dst: inout DlPackTensor[F64], n: Int):\n    for i in 0..n:\n        dst[i] = src[i] * 2.0\n",
    ),
    (
        "s84_test_attr",
        "@test\nfn test_smoke():\n    assert_eq_int(2 + 2, 4)\n    assert_true(true)\n",
    ),
    (
        "s85_alloc_count_intrinsic",
        "fn main() -> Int:\n    reset_alloc_count()\n    let x = 10 + 20\n    return x + alloc_count()\n",
    ),
    (
        "s86_cli_intrinsics",
        "fn count_args() -> Int:\n    return cli_argc()\n",
    ),
    (
        "s87_recursion_gcd",
        "fn gcd(a: Int, b: Int) -> Int:\n    if b == 0:\n        return a\n    return gcd(b, a % b)\n\nfn main() -> Int:\n    return gcd(84, 30)\n",
    ),
    (
        "s88_collatz_steps",
        "fn collatz(n: Int) -> Int:\n    var x: Int = n\n    var steps: Int = 0\n    while x != 1:\n        if x % 2 == 0:\n            x = x / 2\n        else:\n            x = 3 * x + 1\n        steps += 1\n    return steps\n\nfn main() -> Int:\n    return collatz(27)\n",
    ),
    (
        "s89_nested_loops_prime_count",
        "fn count_primes(limit: Int) -> Int:\n    var count: Int = 0\n    for n in 2..limit:\n        var is_prime = true\n        var d: Int = 2\n        while d * d <= n:\n            if n % d == 0:\n                is_prime = false\n                break\n            d += 1\n        if is_prime:\n            count += 1\n    return count\n\nfn main() -> Int:\n    return count_primes(50)\n",
    ),
    (
        "s90_multi_fn_module",
        "fn sq(x: Int) -> Int:\n    return x * x\n\nfn cube(x: Int) -> Int:\n    return x * sq(x)\n\nfn main() -> Int:\n    return cube(4) + sq(3)\n",
    ),
];

const JIT_GOLDEN_EXPECTATIONS: &[(&str, ExpectedJit)] = &[
    ("s01_int_arith", ExpectedJit::Int(85)),
    ("s02_let_var_mut", ExpectedJit::Int(15)),
    ("s03_if_elif_else", ExpectedJit::Int(0)),
    ("s04_while_loop", ExpectedJit::Int(45)),
    ("s05_for_range", ExpectedJit::Int(55)),
    ("s06_for_break_continue", ExpectedJit::Int(36)),
    ("s07_bool_logic", ExpectedJit::Bool(true)),
    ("s08_f64_ops", ExpectedJit::Float(8.25)),
    ("s09_f64_sqrt_conv", ExpectedJit::Int(9)),
    ("s10_int_to_f64", ExpectedJit::Float(3.0)),
    ("s11_bitwise_intrinsics", ExpectedJit::Int(26)),
    ("s16_small_struct", ExpectedJit::Int(13)),
    ("s17_dps_struct", ExpectedJit::Int(21)),
    ("s19_struct_inout_mut", ExpectedJit::Int(17)),
    ("s21_value_copy_vec", ExpectedJit::Int(100)),
    ("s23_vec_literal_sum", ExpectedJit::Int(30)),
    ("s28_top_binding", ExpectedJit::Int(42)),
    ("s29_recursive_fib", ExpectedJit::Int(144)),
    ("s30_mut_shadowing", ExpectedJit::Int(13)),
    ("s31_unit_enum", ExpectedJit::Int(4)),
    ("s32_payload_enum", ExpectedJit::Int(42)),
    ("s33_wildcard_match", ExpectedJit::Bool(true)),
    ("s34_option_some_none", ExpectedJit::Int(42)),
    ("s35_result_match", ExpectedJit::Int(42)),
    ("s38_fip_tree_mirror", ExpectedJit::Int(99)),
    ("s40_nested_match", ExpectedJit::Int(42)),
    ("s47_inout_swap", ExpectedJit::Int(83)),
    ("s50_take_ownership", ExpectedJit::Int(55)),
    ("s61_generic_fn_mono", ExpectedJit::Int(42)),
    ("s85_alloc_count_intrinsic", ExpectedJit::Int(30)),
    ("s87_recursion_gcd", ExpectedJit::Int(6)),
    ("s88_collatz_steps", ExpectedJit::Int(111)),
    ("s89_nested_loops_prime_count", ExpectedJit::Int(15)),
    ("s90_multi_fn_module", ExpectedJit::Int(73)),
];

fn collect_repo_kolv_files(root: &Path) -> Vec<(String, String)> {
    let mut files = Vec::new();
    let dirs = [
        root.join("stdlib"),
        root.join("tests/m1_stress"),
        root.join("tests/ui/codegen"),
        root.join("tests/ui/mir"),
        root.join("tests/ui/safety"),
        root.join("benchmarks/shootout"),
        root.join("benchmarks/adversarial"),
        root.join("benchmarks/case_studies"),
        root.join("examples"),
    ];
    for dir in dirs {
        walk_kolv_dir(root, &dir, &mut files, false);
    }
    walk_kolv_dir(
        root,
        &root.join("docs/tutorial/exercises"),
        &mut files,
        true,
    );
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

fn walk_kolv_dir(root: &Path, dir: &Path, out: &mut Vec<(String, String)>, solutions_only: bool) {
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if p.file_name().and_then(|s| s.to_str()) != Some(".kolv") {
                    stack.push(p);
                }
            } else if p.extension().and_then(|s| s.to_str()) == Some("kolv") {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if solutions_only && !fname.ends_with("_solution.kolv") {
                    continue;
                }
                let rel = p.strip_prefix(root).unwrap_or(&p).display().to_string();
                let src = fs::read_to_string(&p).expect("read repo kolv file");
                out.push((rel, src));
            }
        }
    }
}

fn verify_one_program(file_id: u32, name: &str, src: &str) -> Result<kolv_mir::MirModule, String> {
    let fid = FileId(file_id);
    let parsed = parse(fid, src);
    if parsed.has_errors() {
        return Err(format!(
            "stability parse error in `{name}`: {:?}",
            parsed.diagnostics
        ));
    }
    if parsed.syntax(fid).text() != src {
        return Err(format!("lossless CST mismatch in `{name}`"));
    }

    let fmt1 = format_source(fid, src).map_err(|e| format!("fmt failed on `{name}`: {e}"))?;
    let fmt2 = format_source(fid, &fmt1).map_err(|e| format!("fmt2 failed on `{name}`: {e}"))?;
    if fmt1 != fmt2 {
        return Err(format!("formatter not idempotent on `{name}`"));
    }

    let hir = lower_source(fid, src);
    if !hir
        .diagnostics
        .iter()
        .all(|d| d.severity != Severity::Error)
    {
        return Err(format!("HIR error in `{name}`: {:?}", hir.diagnostics));
    }
    let types = typecheck_hir(&hir.module, &[]);
    if !types
        .diagnostics
        .iter()
        .all(|d| d.severity != Severity::Error)
    {
        return Err(format!("type error in `{name}`: {:?}", types.diagnostics));
    }
    let safety = check_module_safety(&hir.module, &types);
    if !safety
        .diagnostics
        .iter()
        .all(|d| d.severity != Severity::Error)
    {
        return Err(format!(
            "safety error in `{name}`: {:?}",
            safety.diagnostics
        ));
    }

    let mir = lower_and_optimize_mir(&hir.module, &[], &types, &safety);
    verify_mir_module(&mir).map_err(|errs| format!("MIR verifier failed on `{name}`: {errs:?}"))?;

    let ir = emit_llvm_ir(name, &mir, None)
        .map_err(|e| format!("LLVM IR emission failed on `{name}`: {e}"))?;
    tpde_subset_check(&ir).map_err(|v| format!("TPDE subset check failed on `{name}`:\n{v:?}"))?;

    Ok(mir)
}

#[test]
fn source_stability_lock_suite_over_100_programs() {
    let root = super::workspace_root();
    let repo_files = collect_repo_kolv_files(&root);
    let total = INLINE_STABILITY_CASES.len() + repo_files.len();
    assert!(
        total >= 100,
        "source stability suite must cover >= 100 programs, found {total}"
    );

    let mut jit_map = std::collections::HashMap::new();
    for &(name, expected) in JIT_GOLDEN_EXPECTATIONS {
        jit_map.insert(name, expected);
    }

    let mut failures = Vec::new();
    let mut compiled = Vec::new();
    for (idx, &(name, src)) in INLINE_STABILITY_CASES.iter().enumerate() {
        let fid = 1000 + u32::try_from(idx).expect("idx");
        match verify_one_program(fid, name, src) {
            Ok(mir) => compiled.push((name, mir)),
            Err(err) => failures.push(err),
        }
    }

    for (idx, (rel_path, src)) in repo_files.iter().enumerate() {
        let fid = 2000 + u32::try_from(idx).expect("idx");
        if let Err(err) = verify_one_program(fid, rel_path, src) {
            failures.push(err);
        }
    }

    assert!(
        failures.is_empty(),
        "stability failures ({}):\n{}",
        failures.len(),
        failures.join("\n---\n")
    );

    for (name, mir) in compiled {
        if let Some(expected) = jit_map.get(name) {
            let jit = JitEngine::compile(&mir)
                .unwrap_or_else(|e| panic!("JIT compile failed on `{name}`: {e}"));
            let actual = jit
                .call_main("main")
                .unwrap_or_else(|e| panic!("JIT run failed on `{name}`: {e}"));
            match (*expected, actual) {
                (ExpectedJit::Int(want), JitResult::Int(got)) => {
                    assert_eq!(got, want, "JIT mismatch on `{name}`");
                }
                (ExpectedJit::Bool(want), JitResult::Bool(got)) => {
                    assert_eq!(got, want, "JIT mismatch on `{name}`");
                }
                (ExpectedJit::Float(want), JitResult::Float(got)) => {
                    assert!(
                        (got - want).abs() < 1e-9,
                        "JIT float mismatch on `{name}`: got {got} want {want}"
                    );
                }
                other => panic!("JIT return variant mismatch on `{name}`: {other:?}"),
            }
        }
    }
}
