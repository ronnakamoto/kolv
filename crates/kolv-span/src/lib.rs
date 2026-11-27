//! Source positions, UTF-8 line/column indexing, and symbol interning.

use std::sync::Arc;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// Unique identifier for a source file registered in [`SourceMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FileId(pub u32);

/// Zero-based UTF-8 byte offset within a single source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ByteOffset(pub u32);

impl ByteOffset {
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Half-open byte range `[start, end)` within `file`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Span {
    pub file: FileId,
    pub start: ByteOffset,
    pub end: ByteOffset,
}

impl Span {
    pub const fn new(file: FileId, start: u32, end: u32) -> Self {
        Self {
            file,
            start: ByteOffset(start),
            end: ByteOffset(end),
        }
    }

    pub const fn empty(file: FileId, pos: u32) -> Self {
        Self::new(file, pos, pos)
    }

    pub const fn len(self) -> u32 {
        self.end.0.saturating_sub(self.start.0)
    }

    pub const fn is_empty(self) -> bool {
        self.end.0 <= self.start.0
    }

    /// Returns the smallest span covering both `self` and `other` when in the same file.
    pub fn merge(self, other: Self) -> Option<Self> {
        if self.file != other.file {
            return None;
        }
        Some(Self {
            file: self.file,
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        })
    }
}

/// Value paired with its source [`Span`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Spanned<T> {
    pub value: T,
    pub span: Span,
}

impl<T> Spanned<T> {
    pub const fn new(value: T, span: Span) -> Self {
        Self { value, span }
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Spanned<U> {
        Spanned {
            value: f(self.value),
            span: self.span,
        }
    }
}

/// 1-based line and UTF-8 scalar column coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LineCol {
    pub line: u32,
    pub col: u32,
}

/// Metadata and precomputed line-start table for one registered source file.
#[derive(Debug, Clone)]
pub struct SourceFileInfo {
    pub id: FileId,
    pub name: String,
    pub text: Arc<str>,
    line_starts: Vec<u32>,
}

impl SourceFileInfo {
    fn new(id: FileId, name: impl Into<String>, text: impl Into<Arc<str>>) -> Self {
        let text = text.into();
        let line_starts = compute_line_starts(&text);
        Self {
            id,
            name: name.into(),
            text,
            line_starts,
        }
    }

    pub fn line_count(&self) -> usize {
        self.line_starts.len()
    }

    /// Maps a UTF-8 byte offset (clamped to file length) to 1-based [`LineCol`].
    pub fn line_col(&self, offset: ByteOffset) -> LineCol {
        let clamped = offset.as_usize().min(self.text.len());
        let adjusted = clamp_to_char_boundary(&self.text, clamped);
        let line_idx = self
            .line_starts
            .partition_point(|&start| (start as usize) <= adjusted)
            .saturating_sub(1);
        let line_start = self.line_starts[line_idx] as usize;
        let col = self.text[line_start..adjusted].chars().count() as u32 + 1;
        LineCol {
            line: line_idx as u32 + 1,
            col,
        }
    }

    /// Returns the text of 1-based `line` without trailing `\r` or `\n`.
    pub fn line_text(&self, line: u32) -> Option<&str> {
        if line == 0 {
            return None;
        }
        let idx = (line - 1) as usize;
        let start = *self.line_starts.get(idx)? as usize;
        let raw_end = self
            .line_starts
            .get(idx + 1)
            .map_or(self.text.len(), |&next| next as usize);
        let mut slice = &self.text[start..raw_end];
        if let Some(stripped) = slice.strip_suffix('\n') {
            slice = stripped;
        }
        if let Some(stripped) = slice.strip_suffix('\r') {
            slice = stripped;
        }
        Some(slice)
    }

    /// Returns the byte slice covered by `[start, end)` when valid and on char boundaries.
    pub fn slice(&self, start: ByteOffset, end: ByteOffset) -> Option<&str> {
        let s = start.as_usize();
        let e = end.as_usize();
        if s <= e && e <= self.text.len() {
            self.text.get(s..e)
        } else {
            None
        }
    }
}

fn compute_line_starts(text: &str) -> Vec<u32> {
    let mut starts = vec![0];
    for (idx, byte) in text.bytes().enumerate() {
        if byte == b'\n' {
            starts.push((idx + 1) as u32);
        }
    }
    starts
}

fn clamp_to_char_boundary(text: &str, mut pos: usize) -> usize {
    while pos > 0 && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

/// Registry mapping [`FileId`]s to source contents and line/column coordinates.
#[derive(Debug, Default, Clone)]
pub struct SourceMap {
    files: Vec<SourceFileInfo>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_file(&mut self, name: impl Into<String>, text: impl Into<Arc<str>>) -> FileId {
        let id = FileId(self.files.len() as u32);
        self.files.push(SourceFileInfo::new(id, name, text));
        id
    }

    pub fn update_file(&mut self, id: FileId, text: impl Into<Arc<str>>) -> bool {
        let Some(existing) = self.files.get_mut(id.0 as usize) else {
            return false;
        };
        let name = existing.name.clone();
        *existing = SourceFileInfo::new(id, name, text);
        true
    }

    pub fn get(&self, id: FileId) -> Option<&SourceFileInfo> {
        self.files.get(id.0 as usize)
    }

    pub fn line_col(&self, file: FileId, offset: ByteOffset) -> Option<LineCol> {
        self.get(file).map(|info| info.line_col(offset))
    }

    pub fn span_lines(&self, span: Span) -> Option<(LineCol, LineCol)> {
        let info = self.get(span.file)?;
        Some((info.line_col(span.start), info.line_col(span.end)))
    }

    pub fn line_text(&self, file: FileId, line: u32) -> Option<&str> {
        self.get(file)?.line_text(line)
    }

    pub fn slice(&self, span: Span) -> Option<&str> {
        self.get(span.file)?.slice(span.start, span.end)
    }
}

/// Interned identifier handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Symbol(pub u32);

/// String interner backed by `FxHashMap` for deduplicated identifier storage.
#[derive(Debug, Default, Clone)]
pub struct Interner {
    map: FxHashMap<String, Symbol>,
    strings: Vec<String>,
}

impl Interner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, value: &str) -> Symbol {
        if let Some(&sym) = self.map.get(value) {
            return sym;
        }
        let sym = Symbol(self.strings.len() as u32);
        let owned = value.to_owned();
        self.map.insert(owned.clone(), sym);
        self.strings.push(owned);
        sym
    }

    pub fn resolve(&self, sym: Symbol) -> Option<&str> {
        self.strings.get(sym.0 as usize).map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.strings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_utf8_and_crlf_line_cols() {
        let mut map = SourceMap::new();
        // 'λ' is 2 UTF-8 bytes; CRLF ends line 1.
        let src = "let x = \"λ\"\r\nreturn x\n";
        let fid = map.add_file("test.kolv", src);

        let info = map.get(fid).expect("file must exist");
        assert_eq!(info.line_text(1), Some("let x = \"λ\""));
        assert_eq!(info.line_text(2), Some("return x"));
        assert_eq!(info.line_text(3), Some(""));
        assert_eq!(info.line_text(0), None);

        let lambda_end = "let x = \"λ".len() as u32;
        assert_eq!(
            info.line_col(ByteOffset(lambda_end)),
            LineCol { line: 1, col: 11 }
        );
        let ret_pos = "let x = \"λ\"\r\nreturn".len() as u32;
        assert_eq!(
            info.line_col(ByteOffset(ret_pos)),
            LineCol { line: 2, col: 7 }
        );

        // Out-of-bounds offset clamps to EOF cleanly.
        let eof_lc = info.line_col(ByteOffset(10_000));
        assert_eq!(eof_lc, LineCol { line: 3, col: 1 });
    }

    #[test]
    fn empty_file_and_span_merge() {
        let mut map = SourceMap::new();
        let f1 = map.add_file("empty.kolv", "");
        let f2 = map.add_file("other.kolv", "a");

        assert_eq!(
            map.line_col(f1, ByteOffset(0)),
            Some(LineCol { line: 1, col: 1 })
        );
        assert_eq!(map.line_text(f1, 1), Some(""));

        let s1 = Span::new(f1, 2, 5);
        let s2 = Span::new(f1, 0, 3);
        assert_eq!(s1.merge(s2), Some(Span::new(f1, 0, 5)));
        assert_eq!(s1.merge(Span::new(f2, 0, 1)), None);
    }

    #[test]
    fn interner_deduplicates() {
        let mut interner = Interner::new();
        let a1 = interner.intern("matmul");
        let b = interner.intern("arena");
        let a2 = interner.intern("matmul");

        assert_eq!(a1, a2);
        assert_ne!(a1, b);
        assert_eq!(interner.len(), 2);
        assert_eq!(interner.resolve(a1), Some("matmul"));
        assert_eq!(interner.resolve(b), Some("arena"));
    }
}
