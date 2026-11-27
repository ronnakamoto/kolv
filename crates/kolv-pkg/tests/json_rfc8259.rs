use std::fs;
use std::path::Path;

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::JitEngine;
use kolv_hir::lower_source;
use kolv_mir::lower_and_optimize_mir_with_summaries;
use kolv_span::FileId;
use kolv_types::typecheck_hir;

fn compile_stdlib_jit(rel: &str) -> JitEngine {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    let src = fs::read_to_string(&path).expect("read stdlib module");
    let lowered = lower_source(FileId(400), &src);
    assert!(
        lowered.diagnostics.is_empty(),
        "lowering diagnostics in {}: {:?}",
        path.display(),
        lowered.diagnostics
    );
    let types = typecheck_hir(&lowered.module, &[]);
    let safety = check_module_safety(&lowered.module, &types);
    let mir = lower_and_optimize_mir_with_summaries(&lowered.module, &[], &types, &safety, &[]);
    JitEngine::compile(&mir).expect("compile stdlib module JIT")
}

fn verify_valid_rfc8259_vectors(jit: &JitEngine) {
    let valid_cases: &[&[u8]] = &[
        b"{}",
        b"[]",
        b"null",
        b"true",
        b"false",
        b"0",
        b"-0",
        b"42",
        b"-12345",
        b"0.125",
        b"-3.14159",
        b"1e10",
        b"1E-10",
        b"-2.5e+3",
        b"\"\"",
        b"\"hello kolv\"",
        b"\"escapes: \\\" \\\\ \\/ \\b \\f \\n \\r \\t \\u0041\"",
        b"  \t\n\r { \"a\" : [1, true, false, null, \"x\"] } \r\n ",
        b"[[[[1, 2], []], {}]]",
        b"{\"nested\":{\"k\":[0, -1, 1e0]},\"empty\":{}}",
        b"[\"unicode\", \"\\u00e9\\uD83D\\uDE00\"]",
        b"{\"a\":1,\"b\":2,\"c\":3,\"d\":[true,false]}",
    ];
    assert!(valid_cases.len() >= 20);

    for payload in valid_cases {
        let (code, allocs) = jit
            .call_slice_i64_with_allocs("json_validate_slice", payload)
            .expect("call json_validate_slice");
        let text = String::from_utf8_lossy(payload);
        assert_eq!(code, 0, "expected valid JSON for `{text}`, got {code}");
        assert_eq!(allocs, 0, "expected zero allocs for `{text}`, got {allocs}");
    }
}

fn verify_invalid_rfc8259_vectors(jit: &JitEngine) {
    let invalid_cases: &[&[u8]] = &[
        b"",
        b"   \t\n",
        b"01",
        b"-01",
        b"+1",
        b".5",
        b"1.",
        b"1e",
        b"1e+",
        b"-",
        b"[1,]",
        b"[1,,2]",
        b"{\"a\":1,}",
        b"{\"a\" 1}",
        b"{1:2}",
        b"\"unterminated",
        b"\"bad\\q\"",
        b"\"bad\\u12G4\"",
        b"\"\\u12\"",
        b"\"\x07\"",
        b"{\"a\":1} trailing",
        b"true false",
        b"tru",
        b"nul",
        b"NaN",
        b"Infinity",
        b"'single'",
    ];
    assert!(invalid_cases.len() >= 20);

    for payload in invalid_cases {
        let (code, allocs) = jit
            .call_slice_i64_with_allocs("json_validate_slice", payload)
            .expect("call json_validate_slice");
        let text = String::from_utf8_lossy(payload);
        assert!(
            code < 0,
            "expected invalid JSON error for `{text}`, got {code}"
        );
        assert_eq!(allocs, 0, "expected zero allocs for `{text}`, got {allocs}");
    }
}

#[test]
fn rfc8259_valid_and_invalid_vectors_zero_alloc() {
    let jit = compile_stdlib_jit("stdlib/json/json.kolv");
    verify_valid_rfc8259_vectors(&jit);
    verify_invalid_rfc8259_vectors(&jit);
}
