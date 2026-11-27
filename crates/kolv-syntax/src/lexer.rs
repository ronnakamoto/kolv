//! Lossless indentation-sensitive UTF-8 lexer for Kolv.

use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_span::{FileId, Span};

use crate::kind::SyntaxKind;

/// One lexed token referencing its exact source slice (empty for synthetic `Indent`/`Dedent`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexToken {
    pub kind: SyntaxKind,
    pub start: u32,
    pub len: u32,
}

impl LexToken {
    pub fn text<'a>(&self, source: &'a str) -> &'a str {
        let s = self.start as usize;
        let e = s + self.len as usize;
        &source[s..e]
    }
}

#[derive(Debug)]
pub struct LexOutput {
    pub tokens: Vec<LexToken>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Tokenizes `source` losslessly, emitting zero-width `Indent`/`Dedent` tokens at block shifts.
pub fn lex(file: FileId, source: &str) -> LexOutput {
    let mut lexer = Lexer {
        file,
        src: source,
        bytes: source.as_bytes(),
        pos: 0,
        indent_stack: vec![0],
        delim_depth: 0,
        at_line_start: true,
        tokens: Vec::new(),
        diagnostics: Vec::new(),
    };
    lexer.run();
    LexOutput {
        tokens: lexer.tokens,
        diagnostics: lexer.diagnostics,
    }
}

struct Lexer<'a> {
    file: FileId,
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    indent_stack: Vec<u32>,
    delim_depth: u32,
    at_line_start: bool,
    tokens: Vec<LexToken>,
    diagnostics: Vec<Diagnostic>,
}

impl Lexer<'_> {
    fn run(&mut self) {
        while self.pos < self.bytes.len() {
            if self.at_line_start {
                self.consume_line_leading_indent();
                self.at_line_start = false;
                if self.pos >= self.bytes.len() {
                    break;
                }
            }

            let b = self.bytes[self.pos];
            match b {
                b'\r' => {
                    let start = self.pos;
                    self.pos += 1;
                    if self.peek() == Some(b'\n') {
                        self.pos += 1;
                    }
                    self.push_tok(SyntaxKind::Newline, start, self.pos - start);
                    self.at_line_start = true;
                }
                b'\n' => {
                    let start = self.pos;
                    self.pos += 1;
                    self.push_tok(SyntaxKind::Newline, start, 1);
                    self.at_line_start = true;
                }
                b' ' | b'\t' => {
                    let start = self.pos;
                    while matches!(self.peek(), Some(b' ' | b'\t')) {
                        self.pos += 1;
                    }
                    self.push_tok(SyntaxKind::Whitespace, start, self.pos - start);
                }
                b'#' => {
                    let start = self.pos;
                    while let Some(c) = self.peek()
                        && c != b'\n'
                        && c != b'\r'
                    {
                        self.pos += 1;
                    }
                    self.push_tok(SyntaxKind::Comment, start, self.pos - start);
                }
                b'"' => self.consume_string(),
                b'0'..=b'9' => self.consume_number(),
                _ if is_ident_start(self.src, self.pos) => self.consume_ident_or_kw(),
                _ => self.consume_punct(),
            }
        }

        // Unwind any remaining indentation levels cleanly at EOF.
        let eof_pos = self.bytes.len();
        while self.indent_stack.len() > 1 {
            self.indent_stack.pop();
            self.push_tok(SyntaxKind::Dedent, eof_pos, 0);
        }
        self.push_tok(SyntaxKind::Eof, eof_pos, 0);
    }

    fn consume_line_leading_indent(&mut self) {
        let start = self.pos;
        let mut spaces = 0u32;
        let mut saw_tab = false;
        let mut saw_space = false;

        while let Some(b) = self.peek() {
            match b {
                b' ' => {
                    saw_space = true;
                    spaces += 1;
                    self.pos += 1;
                }
                b'\t' => {
                    saw_tab = true;
                    spaces += 4;
                    self.pos += 1;
                }
                _ => break,
            }
        }

        if self.pos > start {
            self.push_tok(SyntaxKind::Whitespace, start, self.pos - start);
        }

        // Blank lines and comment-only lines never mutate indentation stack.
        let is_blank_or_comment = matches!(self.peek(), None | Some(b'\n' | b'\r' | b'#'));
        if is_blank_or_comment || self.delim_depth > 0 {
            return;
        }

        if saw_tab {
            let span = Span::new(self.file, start as u32, self.pos as u32);
            let msg = if saw_space {
                "mixed tabs and spaces in indentation"
            } else {
                "tab character used in indentation; Kolv requires 4 spaces"
            };
            let diag = Diagnostic::error(codes::E0101_MIXED_INDENT, msg)
                .with_primary_label(span, "replace tab indentation with spaces")
                .with_concept(ConceptTag::SyntaxIndentation)
                .with_fixit(FixIt {
                    title: "convert indentation tabs to 4 spaces".to_owned(),
                    edits: vec![TextEdit {
                        span,
                        replacement: " ".repeat(spaces as usize),
                    }],
                    applicability: Applicability::MachineApplicable,
                });
            self.diagnostics.push(diag);
        }

        let current_top = *self.indent_stack.last().unwrap_or(&0);
        if spaces > current_top {
            self.indent_stack.push(spaces);
            self.push_tok(SyntaxKind::Indent, self.pos, 0);
        } else if spaces < current_top {
            while self.indent_stack.last().is_some_and(|&top| top > spaces) {
                self.indent_stack.pop();
                self.push_tok(SyntaxKind::Dedent, self.pos, 0);
            }
            if self.indent_stack.last() != Some(&spaces) {
                let span = Span::new(self.file, start as u32, self.pos as u32);
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0103_INVALID_INDENT,
                        "unindent does not match any outer indentation level",
                    )
                    .with_primary_label(span, format!("unexpected indentation of {spaces} spaces"))
                    .with_concept(ConceptTag::SyntaxIndentation),
                );
            }
        }
    }

    fn consume_string(&mut self) {
        let start = self.pos;
        self.pos += 1; // opening quote
        let mut terminated = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    terminated = true;
                    break;
                }
                b'\\' => {
                    self.pos += 1;
                    if self.pos < self.bytes.len() {
                        let ch_len = utf8_char_len(self.src, self.pos);
                        self.pos += ch_len;
                    }
                }
                b'\n' | b'\r' => break,
                _ => {
                    self.pos += utf8_char_len(self.src, self.pos);
                }
            }
        }
        if !terminated {
            let span = Span::new(self.file, start as u32, self.pos as u32);
            self.diagnostics.push(
                Diagnostic::error(codes::E0102_UNCLOSED_STRING, "unterminated string literal")
                    .with_primary_label(span, "missing closing `\"`")
                    .with_concept(ConceptTag::SyntaxIndentation),
            );
        }
        self.push_tok(SyntaxKind::StringLit, start, self.pos - start);
    }

    fn consume_number(&mut self) {
        let start = self.pos;
        if self.bytes[self.pos] == b'0'
            && matches!(
                self.peek_n(1),
                Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
            )
        {
            self.pos += 2;
            while matches!(
                self.peek(),
                Some(b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F' | b'_')
            ) {
                self.pos += 1;
            }
            self.push_tok(SyntaxKind::IntLit, start, self.pos - start);
            return;
        }

        while matches!(self.peek(), Some(b'0'..=b'9' | b'_')) {
            self.pos += 1;
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') && matches!(self.peek_n(1), Some(b'0'..=b'9')) {
            is_float = true;
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9' | b'_')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9' | b'_')) {
                self.pos += 1;
            }
        }

        let kind = if is_float {
            SyntaxKind::FloatLit
        } else {
            SyntaxKind::IntLit
        };
        self.push_tok(kind, start, self.pos - start);
    }

    fn consume_ident_or_kw(&mut self) {
        let start = self.pos;
        while self.pos < self.bytes.len() && is_ident_continue(self.src, self.pos) {
            self.pos += utf8_char_len(self.src, self.pos);
        }
        let text = &self.src[start..self.pos];
        let kind = SyntaxKind::from_keyword(text).unwrap_or(SyntaxKind::Ident);
        self.push_tok(kind, start, self.pos - start);
    }

    fn consume_punct(&mut self) {
        let start = self.pos;
        let b0 = self.bytes[self.pos];
        let b1 = self.peek_n(1);
        let b2 = self.peek_n(2);

        let (kind, len) = match (b0, b1, b2) {
            (b'.', Some(b'.'), Some(b'=')) => (SyntaxKind::DotDotEq, 3),
            (b'.', Some(b'.'), _) => (SyntaxKind::DotDot, 2),
            (b'-', Some(b'>'), _) => (SyntaxKind::Arrow, 2),
            (b'=', Some(b'>'), _) => (SyntaxKind::FatArrow, 2),
            (b'=', Some(b'='), _) => (SyntaxKind::EqEq, 2),
            (b'!', Some(b'='), _) => (SyntaxKind::BangEq, 2),
            (b'<', Some(b'='), _) => (SyntaxKind::LtEq, 2),
            (b'>', Some(b'='), _) => (SyntaxKind::GtEq, 2),
            (b'+', Some(b'='), _) => (SyntaxKind::PlusEq, 2),
            (b'-', Some(b'='), _) => (SyntaxKind::MinusEq, 2),
            (b'*', Some(b'='), _) => (SyntaxKind::StarEq, 2),
            (b'/', Some(b'='), _) => (SyntaxKind::SlashEq, 2),
            (b'|', Some(b'|'), _) => (SyntaxKind::PipePipe, 2),
            (b'@', _, _) => (SyntaxKind::At, 1),
            (b'.', _, _) => (SyntaxKind::Dot, 1),
            (b':', _, _) => (SyntaxKind::Colon, 1),
            (b',', _, _) => (SyntaxKind::Comma, 1),
            (b'?', _, _) => (SyntaxKind::Question, 1),
            (b'|', _, _) => (SyntaxKind::Pipe, 1),
            (b'=', _, _) => (SyntaxKind::Eq, 1),
            (b'<', _, _) => (SyntaxKind::Lt, 1),
            (b'>', _, _) => (SyntaxKind::Gt, 1),
            (b'+', _, _) => (SyntaxKind::Plus, 1),
            (b'-', _, _) => (SyntaxKind::Minus, 1),
            (b'*', _, _) => (SyntaxKind::Star, 1),
            (b'/', _, _) => (SyntaxKind::Slash, 1),
            (b'%', _, _) => (SyntaxKind::Percent, 1),
            (b'!', _, _) => (SyntaxKind::Bang, 1),
            (b'(', _, _) => {
                self.delim_depth += 1;
                (SyntaxKind::LParen, 1)
            }
            (b')', _, _) => {
                self.delim_depth = self.delim_depth.saturating_sub(1);
                (SyntaxKind::RParen, 1)
            }
            (b'[', _, _) => {
                self.delim_depth += 1;
                (SyntaxKind::LBracket, 1)
            }
            (b']', _, _) => {
                self.delim_depth = self.delim_depth.saturating_sub(1);
                (SyntaxKind::RBracket, 1)
            }
            (b'{', _, _) => {
                self.delim_depth += 1;
                (SyntaxKind::LBrace, 1)
            }
            (b'}', _, _) => {
                self.delim_depth = self.delim_depth.saturating_sub(1);
                (SyntaxKind::RBrace, 1)
            }
            _ => {
                let ch_len = utf8_char_len(self.src, self.pos);
                let span = Span::new(self.file, start as u32, (start + ch_len) as u32);
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0104_EXPECTED_TOKEN,
                        format!(
                            "unexpected character `{}`",
                            &self.src[start..start + ch_len]
                        ),
                    )
                    .with_primary_label(span, "unrecognized token"),
                );
                (SyntaxKind::ErrorToken, ch_len)
            }
        };

        self.pos += len;
        self.push_tok(kind, start, len);
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_n(&self, n: usize) -> Option<u8> {
        self.bytes.get(self.pos + n).copied()
    }

    fn push_tok(&mut self, kind: SyntaxKind, start: usize, len: usize) {
        self.tokens.push(LexToken {
            kind,
            start: start as u32,
            len: len as u32,
        });
    }
}

fn utf8_char_len(src: &str, pos: usize) -> usize {
    src[pos..].chars().next().map_or(1, char::len_utf8)
}

fn is_ident_start(src: &str, pos: usize) -> bool {
    let Some(ch) = src[pos..].chars().next() else {
        return false;
    };
    ch == '_' || ch.is_alphabetic()
}

fn is_ident_continue(src: &str, pos: usize) -> bool {
    let Some(ch) = src[pos..].chars().next() else {
        return false;
    };
    ch == '_' || ch.is_alphanumeric()
}
