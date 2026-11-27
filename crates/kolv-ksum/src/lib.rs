//! Binary `.ksum` incremental module summaries and content-addressed CGU caching.

pub mod cache;
pub mod codec;
pub mod summary;

pub use cache::{CacheTrace, CguCache};
pub use codec::{decode_ksum, encode_ksum};
pub use summary::{
    BorrowEscapeSummary, ExportedFnSig, ExportedType, ExportedTypeKind, InlineMirBody,
    KSUM_ABI_VERSION, KSUM_FORMAT_VERSION, KSUM_MAGIC, KsumFile, KsumHeader, build_ksum,
    stable_hash,
};

#[cfg(test)]
mod tests {
    use super::*;
    use kolv_cap::check_module_safety;
    use kolv_diag::codes;
    use kolv_hir::lower_source;
    use kolv_mir::{ExplainStats, lower_and_optimize_mir, lower_and_optimize_mir_with_summaries};
    use kolv_span::FileId;
    use kolv_types::typecheck_hir;

    fn compile_to_ksum(mod_name: &str, fid: FileId, src: &str) -> KsumFile {
        let hir = lower_source(fid, src);
        assert!(hir.diagnostics.is_empty(), "{:?}", hir.diagnostics);
        let types = typecheck_hir(&hir.module, &[]);
        assert!(types.diagnostics.is_empty(), "{:?}", types.diagnostics);
        let safety = check_module_safety(&hir.module, &types);
        assert!(safety.diagnostics.is_empty(), "{:?}", safety.diagnostics);
        let mir = lower_and_optimize_mir(&hir.module, &[], &types, &safety);
        let stats = ExplainStats::collect(&mir);
        build_ksum(mod_name, src, &hir.module, &types, &safety, &mir, &stats)
    }

    #[test]
    fn roundtrip_and_private_body_edit_preserves_interface_hash() {
        let src1 = "pub fn compute(x: Int) -> Int:\n    return x * 2\n";
        let src2 = "pub fn compute(x: Int) -> Int:\n    let y = x + 3\n    return y * 2 - 6\n";
        let k1 = compile_to_ksum("math", FileId(0), src1);
        let k2 = compile_to_ksum("math", FileId(0), src2);
        assert_eq!(k1.header.interface_hash, k2.header.interface_hash);
        assert_eq!(k1.header.summary_hash, k2.header.summary_hash);
        assert_ne!(k1.header.source_digest, k2.header.source_digest);

        let bytes = encode_ksum(&k1).expect("encode");
        let decoded = decode_ksum(&bytes).expect("decode");
        assert_eq!(k1, decoded);
    }

    #[test]
    fn rejects_corrupt_magic_versions_and_bit_flips_cleanly() {
        let k = compile_to_ksum("tiny", FileId(2), "fn id(x: Int) -> Int:\n    return x\n");
        let valid = encode_ksum(&k).expect("encode");

        // Truncated header.
        let err_short = decode_ksum(&valid[..10]).expect_err("truncated");
        assert_eq!(err_short.code, codes::E0801_CORRUPT_KSUM);

        // Corrupted magic bytes.
        let mut bad_magic = valid.clone();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert_eq!(
            decode_ksum(&bad_magic).expect_err("bad magic").code,
            codes::E0801_CORRUPT_KSUM
        );

        // Wrong format version.
        let mut bad_ver = valid.clone();
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            decode_ksum(&bad_ver).expect_err("bad version").code,
            codes::E0801_CORRUPT_KSUM
        );

        // Payload corruption / deterministic fuzz across bit offsets.
        for offset in (56..valid.len()).step_by(7) {
            let mut mutated = valid.clone();
            mutated[offset] ^= 0xFF;
            if let Err(diag) = decode_ksum(&mutated) {
                assert_eq!(diag.code, codes::E0801_CORRUPT_KSUM);
            }
        }
    }

    #[test]
    fn ksum_cross_module_fip_and_in_borrow_elide_rc() {
        let src_a = "enum Tree:\n    Leaf(Int)\n    Node(Tree, Tree)\n\n@fip\nfn leaf_sum(t: in Tree) -> Int:\n    match t:\n        Leaf(v) => v\n        Node(l, r) => leaf_sum(l) + leaf_sum(r)\n";
        let k_a = compile_to_ksum("mod_a", FileId(10), src_a);
        let encoded = encode_ksum(&k_a).expect("encode");
        let decoded_a = decode_ksum(&encoded).expect("decode");
        let ext = decoded_a.to_external_summaries();

        let src_b =
            "fn run_sum(root: in Tree) -> Int:\n    return leaf_sum(root) + leaf_sum(root)\n";
        let hir_a = lower_source(FileId(10), src_a);
        let iface_a = hir_a.module.interface();
        let hir_b = lower_source(FileId(11), src_b);
        assert!(hir_b.diagnostics.is_empty(), "{:?}", hir_b.diagnostics);
        let types_b = typecheck_hir(&hir_b.module, &[&iface_a]);
        assert!(types_b.diagnostics.is_empty(), "{:?}", types_b.diagnostics);
        let safety_b = check_module_safety(&hir_b.module, &types_b);
        assert!(
            safety_b.diagnostics.is_empty(),
            "{:?}",
            safety_b.diagnostics
        );

        let mir_b = lower_and_optimize_mir_with_summaries(
            &hir_b.module,
            &[&iface_a],
            &types_b,
            &safety_b,
            &ext,
        );
        let stats_b = ExplainStats::collect(&mir_b);
        assert_eq!(
            stats_b.get_fn("run_sum").expect("run_sum").total_rc_ops(),
            0
        );
        let dump = mir_b.functions[0].dump();
        assert!(
            dump.contains("cross-module `leaf_sum` summary elision"),
            "{dump}"
        );
    }

    #[test]
    fn cgu_cache_tracks_miss_hit_and_clean() {
        let dir = std::env::temp_dir().join(format!("kolv_ksum_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = CguCache::new(&dir, 1024 * 1024);

        let k = compile_to_ksum("unit_a", FileId(20), "fn f(x: Int) -> Int:\n    return x\n");
        let fp = CguCache::compute_cgu_fingerprint(
            KSUM_ABI_VERSION,
            "dev",
            k.header.interface_hash,
            &[("dep".to_owned(), 42)],
        );

        let (miss, trace_miss) = cache.lookup_ksum("unit_a", fp);
        assert!(miss.is_none());
        assert!(!trace_miss.hit);

        cache.store_ksum("unit_a", fp, &k).expect("store");
        let (hit, trace_hit) = cache.lookup_ksum("unit_a", fp);
        assert_eq!(hit.expect("cached ksum"), k);
        assert!(trace_hit.hit);

        assert_eq!(cache.clean().expect("clean"), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
