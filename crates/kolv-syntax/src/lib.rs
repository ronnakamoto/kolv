//! Indentation-sensitive lexer, lossless green/red CST, typed AST, and recovery parser.

pub mod ast;
pub mod green;
pub mod kind;
pub mod lexer;
pub mod parser;
pub mod red;

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use kolv_db::{Cancelled, Database, SourceDatabase};
use kolv_diag::Diagnostic;
use kolv_span::FileId;

pub use ast::{AstNode, PassMode, SourceFile};
pub use green::{GreenElement, GreenNode, GreenToken};
pub use kind::SyntaxKind;
pub use red::{SyntaxElement, SyntaxNode, SyntaxToken};

/// Result of parsing a single Kolv source file into a lossless CST and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseResult {
    pub green: Arc<GreenNode>,
    pub diagnostics: Vec<Diagnostic>,
}

impl Hash for ParseResult {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.green.hash(state);
        self.diagnostics.len().hash(state);
        for diag in &self.diagnostics {
            diag.code.hash(state);
            diag.message.hash(state);
            diag.primary_span().hash(state);
        }
    }
}

impl ParseResult {
    pub fn syntax(&self, file: FileId) -> SyntaxNode {
        SyntaxNode::new_root(Arc::clone(&self.green), file)
    }

    pub fn tree(&self, file: FileId) -> Option<SourceFile> {
        SourceFile::cast(self.syntax(file))
    }

    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == kolv_diag::Severity::Error)
    }
}

/// Parses `source` directly into a lossless CST and diagnostics.
pub fn parse(file: FileId, source: &str) -> ParseResult {
    let out = parser::parse_tokens(file, source);
    ParseResult {
        green: out.green,
        diagnostics: out.diagnostics,
    }
}

/// Incremental Salsa-memoized parse query backed by [`kolv_db::Database`].
pub fn parse_file(db: &Database, file: FileId) -> Result<Arc<ParseResult>, Cancelled> {
    db.try_memoized("parse_file", file, |db, fid| {
        let text = db.source_text(fid).unwrap_or_else(|| Arc::from(""));
        parse(fid, &text)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kolv_diag::{apply_edits, codes};
    use kolv_span::SourceMap;

    #[test]
    fn lossless_roundtrip_on_all_plan_examples() {
        let samples = [
            include_str!("../../../tests/ui/parser/01_fib.kolv"),
            include_str!("../../../tests/ui/parser/02_bundle_matmul.kolv"),
            include_str!("../../../tests/ui/parser/03_arena_with.kolv"),
            include_str!("../../../tests/ui/parser/04_parallel_capsule.kolv"),
            include_str!("../../../tests/ui/parser/05_ffi_repr_c_defaults.kolv"),
        ];

        for (i, src) in samples.iter().enumerate() {
            let fid = FileId(i as u32);
            let parsed = parse(fid, src);
            assert!(
                !parsed.has_errors(),
                "sample {i} produced parse errors: {:?}",
                parsed.diagnostics
            );
            let root = parsed.syntax(fid);
            assert_eq!(root.text(), *src, "CST roundtrip failed for sample {i}");
        }
    }

    #[test]
    fn ast_facade_extracts_fip_bundle_and_modes() {
        let src = include_str!("../../../tests/ui/parser/02_bundle_matmul.kolv");
        let fid = FileId(0);
        let parsed = parse(fid, src);
        assert!(!parsed.has_errors());

        let file = parsed.tree(fid).expect("SourceFile");
        assert_eq!(file.bundles().len(), 1);
        let bundle = &file.bundles()[0];
        assert_eq!(
            bundle.method_name().as_ref().map(SyntaxToken::text),
            Some("at")
        );
        assert_eq!(bundle.arms().len(), 3);
        assert_eq!(bundle.arms()[0].mode(), Some(PassMode::In));
        assert_eq!(bundle.arms()[1].mode(), Some(PassMode::Inout));
        assert_eq!(bundle.arms()[2].mode(), Some(PassMode::Take));

        let fns = file.functions();
        assert_eq!(fns.len(), 3);
        let matmul = &fns[1];
        assert_eq!(
            matmul.name().as_ref().map(SyntaxToken::text),
            Some("matmul")
        );
        assert_eq!(matmul.params()[0].mode(), PassMode::In);
        assert_eq!(matmul.params()[2].mode(), PassMode::Inout);

        let mirror = &fns[2];
        assert!(mirror.is_fip());
        assert_eq!(mirror.params()[0].mode(), PassMode::Take);
    }

    #[test]
    fn mixed_tabs_produces_fixit_and_lossless_recovery() {
        let mut map = SourceMap::new();
        let bad = "fn ok() -> Int:\n\treturn 42\n";
        let fid = map.add_file("tab.kolv", bad);
        let parsed = parse(fid, bad);

        assert_eq!(parsed.syntax(fid).text(), bad);
        assert_eq!(parsed.diagnostics.len(), 1);
        assert_eq!(parsed.diagnostics[0].code, codes::E0101_MIXED_INDENT);
        let fixed = apply_edits(bad, &parsed.diagnostics[0].fixits[0].edits).expect("fixit");
        assert_eq!(fixed, "fn ok() -> Int:\n    return 42\n");
        assert!(!parse(fid, &fixed).has_errors());
    }

    #[test]
    fn parse_file_memoizes_through_database() {
        let db = Database::new();
        db.enable_event_log(true);
        let f1 = FileId(0);
        let f2 = FileId(1);
        db.set_source(
            f1,
            "a.kolv",
            "fn a() -> Int:\n    return 1\n",
            kolv_db::ModuleId(0),
        );
        db.set_source(
            f2,
            "b.kolv",
            "fn b() -> Int:\n    return 2\n",
            kolv_db::ModuleId(1),
        );

        let p1 = parse_file(&db, f1).expect("parsed");
        assert!(!p1.has_errors());
        let _ = db.take_events();

        db.set_source(
            f2,
            "b.kolv",
            "fn b() -> Int:\n    return 3\n",
            kolv_db::ModuleId(1),
        );
        let p1_again = parse_file(&db, f1).expect("cached");
        assert_eq!(p1, p1_again);
        let events = db.take_events();
        assert!(!events.iter().any(|e| matches!(
            e,
            kolv_db::QueryEvent::WillExecute {
                query: "parse_file",
                ..
            }
        )));
    }

    #[test]
    fn deterministic_fuzz_never_panics_and_preserves_bytes() {
        let seeds = [
            "",
            "fn",
            "fn a(\n    x\n",
            "match x:\n  1 =>\n      \"unclosed\n\t\tbad",
            "((([[[{{{\n    \n\n# comment\n",
            "bundle X[T].get(i: Int):\n    in ->\n    take -> T\n",
        ];
        for (idx, seed) in seeds.iter().enumerate() {
            let fid = FileId(idx as u32);
            let parsed = parse(fid, seed);
            assert_eq!(parsed.syntax(fid).text(), *seed);
        }

        // Pseudo-random token perturbation loop across 500 inputs.
        let alphabet = [
            "fn ", "let ", "var ", "in ", "inout ", "take ", "match ", "if ", ":\n", "    ", "\t",
            "=> ", "-> ", "(", ")", "[", "]", "|", "\"abc\"", "# cmt\n", "\n", "x", "1",
        ];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for case in 0..500u32 {
            let mut buf = String::new();
            let len = (state % 24) + 1;
            for _ in 0..len {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let pick = alphabet[(state as usize >> 32) % alphabet.len()];
                buf.push_str(pick);
            }
            let fid = FileId(case);
            let parsed = parse(fid, &buf);
            assert_eq!(parsed.syntax(fid).text(), buf);
        }
    }

    #[test]
    fn parser_recovers_with_progress_on_malformed_newline_tokens() {
        let cases = [
            "fn f():\n    =\n",
            "fn f():\n    match x:\n        :\n",
            "pub\nfn f():\n    return 1\n",
            "fn f():\n    return g(\n|x|\n    :\n)\n",
            "struct S:\n    :\n",
            "enum E:\n    (\n",
        ];
        for (i, src) in cases.iter().enumerate() {
            let fid = FileId(900 + i as u32);
            let parsed = parse(fid, src);
            assert_eq!(parsed.syntax(fid).text(), *src);
        }
    }
}
