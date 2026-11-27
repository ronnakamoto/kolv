//! Integration check ensuring all foundational stdlib files parse, lower, typecheck, and verify cleanly.

use kolv_cap::verify_source;
use kolv_hir::lower_source;
use kolv_span::FileId;
use kolv_syntax::parse;

#[test]
fn all_foundational_stdlib_modules_parse_lower_typecheck_and_verify() {
    let files = [
        (
            "core/core.kolv",
            include_str!("../../../stdlib/core/core.kolv"),
        ),
        (
            "collections/str.kolv",
            include_str!("../../../stdlib/collections/str.kolv"),
        ),
        (
            "collections/vec.kolv",
            include_str!("../../../stdlib/collections/vec.kolv"),
        ),
        (
            "collections/map.kolv",
            include_str!("../../../stdlib/collections/map.kolv"),
        ),
        (
            "arena/arena.kolv",
            include_str!("../../../stdlib/arena/arena.kolv"),
        ),
        (
            "sync/shared.kolv",
            include_str!("../../../stdlib/sync/shared.kolv"),
        ),
        (
            "sync/capsule.kolv",
            include_str!("../../../stdlib/sync/capsule.kolv"),
        ),
        (
            "sync/parallel.kolv",
            include_str!("../../../stdlib/sync/parallel.kolv"),
        ),
        (
            "sync/channel.kolv",
            include_str!("../../../stdlib/sync/channel.kolv"),
        ),
        ("io/io.kolv", include_str!("../../../stdlib/io/io.kolv")),
        (
            "json/json.kolv",
            include_str!("../../../stdlib/json/json.kolv"),
        ),
        (
            "http/http.kolv",
            include_str!("../../../stdlib/http/http.kolv"),
        ),
        ("cli/cli.kolv", include_str!("../../../stdlib/cli/cli.kolv")),
        (
            "testing/testing.kolv",
            include_str!("../../../stdlib/testing/testing.kolv"),
        ),
        ("ffi/ffi.kolv", include_str!("../../../stdlib/ffi/ffi.kolv")),
        (
            "arrow_c/arrow_c.kolv",
            include_str!("../../../stdlib/arrow_c/arrow_c.kolv"),
        ),
        (
            "dlpack/dlpack.kolv",
            include_str!("../../../stdlib/dlpack/dlpack.kolv"),
        ),
    ];

    for (idx, (name, src)) in files.iter().enumerate() {
        let fid = FileId(500 + idx as u32);
        let parsed = parse(fid, src);
        assert!(
            parsed.diagnostics.is_empty(),
            "parse errors in {name}: {:?}",
            parsed.diagnostics
        );
        let lowered = lower_source(fid, src);
        assert!(
            lowered.diagnostics.is_empty(),
            "HIR errors in {name}: {:?}",
            lowered.diagnostics
        );
        let safety_res = verify_source(fid, src);
        assert!(
            safety_res.diagnostics.is_empty(),
            "type/safety errors in {name}: {:?}",
            safety_res.diagnostics
        );
    }
}
