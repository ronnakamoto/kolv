//! Canonical lossless CST formatter (`kolv fmt`).

use kolv_span::FileId;
use kolv_syntax::{SyntaxElement, SyntaxKind, SyntaxNode, SyntaxToken, parse};
use thiserror::Error;

/// Error returned when formatting refuses to rewrite syntactically invalid code.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FormatError {
    #[error("cannot format source containing syntax errors")]
    SyntaxErrors,
}

/// Formats Kolv source text canonically while preserving every comment and semantic token.
pub fn format_source(file: FileId, source: &str) -> Result<String, FormatError> {
    let parsed = parse(file, source);
    if parsed.has_errors() {
        return Err(FormatError::SyntaxErrors);
    }
    let root = parsed.syntax(file);
    let mut formatter = Formatter::new();
    formatter.format_root(&root);
    Ok(formatter.finish())
}

struct Formatter {
    out: String,
    indent: usize,
    at_line_start: bool,
    blank_lines: usize,
    prev_tok: Option<SyntaxKind>,
    unary_context: bool,
}

impl Formatter {
    fn new() -> Self {
        Self {
            out: String::new(),
            indent: 0,
            at_line_start: true,
            blank_lines: 0,
            prev_tok: None,
            unary_context: true,
        }
    }

    fn finish(mut self) -> String {
        while self.out.ends_with('\n') {
            self.out.pop();
        }
        if !self.out.is_empty() {
            self.out.push('\n');
        }
        self.out
    }

    fn format_root(&mut self, root: &SyntaxNode) {
        let mut children = root.children_with_tokens();
        // Sort contiguous top-level import groups canonically while preserving comments attached above.
        let mut import_group: Vec<String> = Vec::new();
        let mut idx = 0usize;

        while idx < children.len() {
            match &children[idx] {
                SyntaxElement::Node(n) if n.kind() == SyntaxKind::ImportDecl => {
                    let mut sub = Formatter::new();
                    sub.format_node(n);
                    import_group.push(sub.out.trim().to_owned());
                    idx += 1;
                }
                SyntaxElement::Token(t)
                    if matches!(t.kind(), SyntaxKind::Whitespace | SyntaxKind::Newline) =>
                {
                    if !import_group.is_empty() {
                        // Look ahead to check if another ImportDecl follows immediately without blank lines.
                        let next_is_import = matches!(
                            children.get(idx + 1),
                            Some(SyntaxElement::Node(n)) if n.kind() == SyntaxKind::ImportDecl
                        );
                        if next_is_import {
                            idx += 1;
                            continue;
                        }
                        self.flush_import_group(&mut import_group);
                    }
                    self.format_token(t, SyntaxKind::SourceFile);
                    idx += 1;
                }
                el => {
                    self.flush_import_group(&mut import_group);
                    match el {
                        SyntaxElement::Node(n) => self.format_node(n),
                        SyntaxElement::Token(t) => self.format_token(t, SyntaxKind::SourceFile),
                    }
                    idx += 1;
                }
            }
        }
        self.flush_import_group(&mut import_group);
        let _ = &mut children;
    }

    fn flush_import_group(&mut self, group: &mut Vec<String>) {
        if group.is_empty() {
            return;
        }
        group.sort();
        group.dedup();
        for line in group.drain(..) {
            if !self.at_line_start {
                self.push_newline();
            }
            self.ensure_indent();
            self.out.push_str(&line);
            self.push_newline();
        }
        self.prev_tok = None;
    }

    fn format_node(&mut self, node: &SyntaxNode) {
        let kind = node.kind();
        let is_indented_body = matches!(
            kind,
            SyntaxKind::Block
                | SyntaxKind::BundleDecl
                | SyntaxKind::StructDecl
                | SyntaxKind::EnumDecl
                | SyntaxKind::TraitDecl
                | SyntaxKind::ImplBlock
                | SyntaxKind::MatchExpr
        );
        let is_closure_multiline = kind == SyntaxKind::ClosureBody
            && node
                .tokens()
                .iter()
                .any(|t| t.kind() == SyntaxKind::Newline)
            && !node
                .children()
                .iter()
                .any(|c| c.kind() == SyntaxKind::Block);

        // `Block` indents its contents; `BundleDecl`/`StructDecl`/etc. indent only after `Indent`.
        let auto_indent = kind == SyntaxKind::Block && !has_direct_indent(node);
        if auto_indent || is_closure_multiline {
            self.indent += 1;
        }

        let elements = node.children_with_tokens();
        for el in &elements {
            match el {
                SyntaxElement::Node(child) => self.format_node(child),
                SyntaxElement::Token(tok) => self.format_token(tok, kind),
            }
        }

        if auto_indent || is_closure_multiline {
            self.indent = self.indent.saturating_sub(1);
        }
        let _ = is_indented_body;
    }

    fn format_token(&mut self, tok: &SyntaxToken, parent_kind: SyntaxKind) {
        match tok.kind() {
            SyntaxKind::Whitespace | SyntaxKind::Eof => {}
            SyntaxKind::Indent => {
                self.indent += 1;
            }
            SyntaxKind::Dedent => {
                self.indent = self.indent.saturating_sub(1);
            }
            SyntaxKind::Newline => {
                if self.at_line_start {
                    // Collapse multiple blank lines to at most 1 empty line.
                    if self.blank_lines < 1 && !self.out.is_empty() {
                        self.out.push('\n');
                        self.blank_lines += 1;
                    }
                } else {
                    self.push_newline();
                    self.blank_lines = 0;
                }
            }
            SyntaxKind::Comment => {
                if self.at_line_start {
                    self.ensure_indent();
                } else {
                    self.out.push_str("  ");
                }
                self.out.push_str(tok.text().trim_end());
                self.prev_tok = Some(SyntaxKind::Comment);
                self.blank_lines = 0;
            }
            kind => {
                if self.at_line_start {
                    self.ensure_indent();
                } else if self.needs_space(self.prev_tok, kind, parent_kind) {
                    self.out.push(' ');
                }
                self.out.push_str(tok.text());
                self.at_line_start = false;
                self.blank_lines = 0;
                self.unary_context = matches!(
                    kind,
                    SyntaxKind::LParen
                        | SyntaxKind::LBracket
                        | SyntaxKind::Comma
                        | SyntaxKind::Colon
                        | SyntaxKind::Eq
                        | SyntaxKind::PlusEq
                        | SyntaxKind::MinusEq
                        | SyntaxKind::StarEq
                        | SyntaxKind::SlashEq
                        | SyntaxKind::FatArrow
                        | SyntaxKind::Arrow
                        | SyntaxKind::Plus
                        | SyntaxKind::Minus
                        | SyntaxKind::Star
                        | SyntaxKind::Slash
                        | SyntaxKind::Percent
                        | SyntaxKind::EqEq
                        | SyntaxKind::BangEq
                        | SyntaxKind::Lt
                        | SyntaxKind::LtEq
                        | SyntaxKind::Gt
                        | SyntaxKind::GtEq
                        | SyntaxKind::AndKw
                        | SyntaxKind::OrKw
                        | SyntaxKind::NotKw
                        | SyntaxKind::ReturnKw
                        | SyntaxKind::TakeKw
                        | SyntaxKind::DotDot
                        | SyntaxKind::DotDotEq
                );
                self.prev_tok = Some(kind);
            }
        }
    }

    fn ensure_indent(&mut self) {
        if self.at_line_start {
            for _ in 0..self.indent {
                self.out.push_str("    ");
            }
            self.at_line_start = false;
        }
    }

    fn push_newline(&mut self) {
        while self.out.ends_with(' ') {
            self.out.pop();
        }
        self.out.push('\n');
        self.at_line_start = true;
        self.prev_tok = None;
        self.unary_context = true;
    }

    fn needs_space(&self, prev: Option<SyntaxKind>, curr: SyntaxKind, parent: SyntaxKind) -> bool {
        let Some(prev) = prev else {
            return false;
        };

        // Never insert spaces before closing/postfix punctuation or dots.
        if matches!(
            curr,
            SyntaxKind::Comma
                | SyntaxKind::Colon
                | SyntaxKind::RParen
                | SyntaxKind::RBracket
                | SyntaxKind::RBrace
                | SyntaxKind::Question
                | SyntaxKind::Dot
                | SyntaxKind::DotDot
                | SyntaxKind::DotDotEq
        ) {
            return false;
        }

        // Never insert spaces after `.`, `@`, `(`, `[`, unary `-`/`!`, or range ops.
        if matches!(
            prev,
            SyntaxKind::Dot
                | SyntaxKind::At
                | SyntaxKind::LParen
                | SyntaxKind::LBracket
                | SyntaxKind::Bang
                | SyntaxKind::DotDot
                | SyntaxKind::DotDotEq
        ) {
            return false;
        }

        // Keep `f(x)` and `arr[i]` tight; separate `if (x)` / `return (x)` / `in (x)`.
        if curr == SyntaxKind::LParen
            && !prev.is_keyword()
            && prev != SyntaxKind::Comma
            && prev != SyntaxKind::Colon
        {
            return false;
        }
        if curr == SyntaxKind::LBracket
            && !prev.is_keyword()
            && prev != SyntaxKind::Comma
            && prev != SyntaxKind::Colon
        {
            return false;
        }

        // Pipe handling in closure parameter lists (`|x| expr` vs `|m: inout T|`).
        if parent == SyntaxKind::ClosureParamList
            && (prev == SyntaxKind::Pipe || curr == SyntaxKind::Pipe)
        {
            return false;
        }
        if prev == SyntaxKind::PipePipe {
            return true;
        }

        // Unary minus has no trailing space before its operand.
        if prev == SyntaxKind::Minus && self.unary_context {
            return false;
        }
        let _ = self.unary_context;

        true
    }
}

fn has_direct_indent(node: &SyntaxNode) -> bool {
    node.tokens().iter().any(|t| t.kind() == SyntaxKind::Indent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_plan_samples_idempotently_preserving_comments() {
        let samples = [
            include_str!("../../../tests/ui/parser/01_fib.kolv"),
            include_str!("../../../tests/ui/parser/02_bundle_matmul.kolv"),
            include_str!("../../../tests/ui/parser/03_arena_with.kolv"),
            include_str!("../../../tests/ui/parser/04_parallel_capsule.kolv"),
            include_str!("../../../tests/ui/parser/05_ffi_repr_c_defaults.kolv"),
        ];

        for (idx, src) in samples.iter().enumerate() {
            let fid = FileId(idx as u32);
            let once = format_source(fid, src).expect("valid sample formats cleanly");
            let twice = format_source(fid, &once).expect("idempotent second pass");
            assert_eq!(once, twice, "formatter is not idempotent for sample {idx}");

            // Every `#` comment string must survive formatting intact.
            for line in src.lines() {
                if let Some(pos) = line.find('#') {
                    let comment = line[pos..].trim();
                    assert!(
                        once.contains(comment),
                        "lost comment `{comment}` in sample {idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn normalizes_spacing_and_sorts_imports() {
        let messy = "import  std.vec\nimport   std.arena\n\n\n\nfn   add( x:Int,y:Int )->Int:\n    return   x+y  # sum\n";
        let formatted = format_source(FileId(0), messy).expect("formats cleanly");
        assert_eq!(
            formatted,
            "import std.arena\nimport std.vec\n\nfn add(x: Int, y: Int) -> Int:\n    return x + y  # sum\n"
        );
        assert_eq!(
            format_source(FileId(0), &formatted).expect("idempotent"),
            formatted
        );
    }

    #[test]
    fn refuses_syntax_errors() {
        let bad = "fn broken( -> :\n";
        assert_eq!(
            format_source(FileId(0), bad),
            Err(FormatError::SyntaxErrors)
        );
    }

    #[test]
    fn formats_ffi_repr_c_and_default_params_idempotently() {
        let src = "@repr( C )\nstruct PodQuad:\n    x:F32\n    y:F32\n\n@extern( \"c_add_quad\" )\nfn c_add_quad(q:in PodQuad,scale:Int = 2)->F32\n\n@export( \"kolv_cb\" )\nfn cb(val:Int = -1)->Int:\n    return val\n";
        let formatted = format_source(FileId(0), src).expect("formats ffi & defaults");
        assert_eq!(
            formatted,
            "@repr(C)\nstruct PodQuad:\n    x: F32\n    y: F32\n\n@extern(\"c_add_quad\")\nfn c_add_quad(q: in PodQuad, scale: Int = 2) -> F32\n\n@export(\"kolv_cb\")\nfn cb(val: Int = -1) -> Int:\n    return val\n"
        );
        assert_eq!(
            format_source(FileId(0), &formatted).expect("idempotent"),
            formatted
        );
    }
}
