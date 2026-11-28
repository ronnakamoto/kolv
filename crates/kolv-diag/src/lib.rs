//! Structured compiler diagnostics, concept tags, and machine-checkable quick-fixes.

pub mod json;
pub mod render;

use std::fmt;

use kolv_span::{SourceMap, Span};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use json::JsonRenderer;
pub use render::{DiagnosticRenderer, TerminalRenderer};

/// Diagnostic severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warning,
    Note,
    Help,
}

impl Severity {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Note => "note",
            Self::Help => "help",
        }
    }
}

/// Diagnostic code prefix matching [`Severity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CodePrefix {
    E,
    W,
    N,
}

/// Stable, machine-readable diagnostic identifier (e.g., `E0101`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ErrorCode {
    pub prefix: CodePrefix,
    pub number: u16,
}

impl ErrorCode {
    pub const fn err(number: u16) -> Self {
        Self {
            prefix: CodePrefix::E,
            number,
        }
    }

    pub const fn warn(number: u16) -> Self {
        Self {
            prefix: CodePrefix::W,
            number,
        }
    }

    pub const fn note(number: u16) -> Self {
        Self {
            prefix: CodePrefix::N,
            number,
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let p = match self.prefix {
            CodePrefix::E => 'E',
            CodePrefix::W => 'W',
            CodePrefix::N => 'N',
        };
        write!(f, "{p}{:04}", self.number)
    }
}

/// Well-known diagnostic codes partitioned by compiler phase (`01xx`..`06xx`).
pub mod codes {
    use super::ErrorCode;

    pub const E0101_MIXED_INDENT: ErrorCode = ErrorCode::err(101);
    pub const E0102_UNCLOSED_STRING: ErrorCode = ErrorCode::err(102);
    pub const E0103_INVALID_INDENT: ErrorCode = ErrorCode::err(103);
    pub const E0104_EXPECTED_TOKEN: ErrorCode = ErrorCode::err(104);
    pub const E0201_MISSING_BOUNDARY_TYPE: ErrorCode = ErrorCode::err(201);
    pub const E0202_UNKNOWN_IDENT: ErrorCode = ErrorCode::err(202);
    pub const E0203_TYPE_MISMATCH: ErrorCode = ErrorCode::err(203);
    pub const E0204_UNKNOWN_TYPE: ErrorCode = ErrorCode::err(204);
    pub const E0205_CYCLIC_ADT: ErrorCode = ErrorCode::err(205);
    pub const E0210_IMMUTABLE_BINDING: ErrorCode = ErrorCode::err(210);
    pub const E0212_NON_EXHAUSTIVE_MATCH: ErrorCode = ErrorCode::err(212);
    pub const E0215_TRAIT_COHERENCE: ErrorCode = ErrorCode::err(215);
    pub const E0220_INVALID_TRY: ErrorCode = ErrorCode::err(220);
    pub const E0230_INVALID_FFI_TYPE: ErrorCode = ErrorCode::err(230);
    pub const E0231_NON_POD_REPR_C: ErrorCode = ErrorCode::err(231);
    pub const E0232_INVALID_DEFAULT_PARAM: ErrorCode = ErrorCode::err(232);
    pub const W0201_UNREACHABLE_ARM: ErrorCode = ErrorCode::warn(201);
    pub const E0301_MISSING_BUNDLE_MODE: ErrorCode = ErrorCode::err(301);
    pub const E0302_MISSING_INOUT: ErrorCode = ErrorCode::err(302);
    pub const E0303_ESCAPING_BORROW: ErrorCode = ErrorCode::err(303);
    pub const E0304_USE_AFTER_TAKE: ErrorCode = ErrorCode::err(304);
    pub const E0305_OVERLAPPING_BORROW: ErrorCode = ErrorCode::err(305);
    pub const E0401_ESCAPING_CLOSURE_BORROW: ErrorCode = ErrorCode::err(401);
    pub const E0405_ESCAPING_HANDLER: ErrorCode = ErrorCode::err(405);
    pub const E0501_FIP_ALLOCATION: ErrorCode = ErrorCode::err(501);
    pub const E0601_CONCURRENT_ALIAS_MUT: ErrorCode = ErrorCode::err(601);
    pub const E0801_CORRUPT_KSUM: ErrorCode = ErrorCode::err(801);
    pub const N0301_VALUE_COPY_HINT: ErrorCode = ErrorCode::note(301);
    pub const N0601_CAPSULE_DETACH_HINT: ErrorCode = ErrorCode::note(601);
}

/// Learning-model concept classification used for onboarding telemetry and pedagogy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConceptTag {
    SyntaxIndentation,
    ValueSemanticsAlias,
    BorrowMode,
    ArenaHandle,
    ResourceCleanup,
    CapsuleDetach,
    FipAllocation,
    TypeBoundary,
}

/// Visual emphasis style for an annotated source span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelStyle {
    Primary,
    Secondary,
}

/// Source highlight attached to a [`Diagnostic`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Label {
    pub span: Span,
    pub message: String,
    pub style: LabelStyle,
}

/// Confidence level indicating whether an IDE/CLI may apply a [`FixIt`] automatically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Applicability {
    MachineApplicable,
    MaybeIncorrect,
    HasPlaceholders,
}

/// Atomic byte replacement inside one file.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TextEdit {
    pub span: Span,
    pub replacement: String,
}

/// Machine-checkable quick-fix edit group attached to a diagnostic.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FixIt {
    pub title: String,
    pub edits: Vec<TextEdit>,
    pub applicability: Applicability,
}

/// Structured compiler diagnostic built via fluent setters.
#[must_use]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: ErrorCode,
    pub message: String,
    pub labels: Vec<Label>,
    pub notes: Vec<String>,
    pub help: Option<String>,
    pub concept_tag: Option<ConceptTag>,
    pub fixits: Vec<FixIt>,
}

impl Diagnostic {
    pub fn new(severity: Severity, code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            severity,
            code,
            message: message.into(),
            labels: Vec::new(),
            notes: Vec::new(),
            help: None,
            concept_tag: None,
            fixits: Vec::new(),
        }
    }

    pub fn error(code: ErrorCode, message: impl Into<String>) -> Self {
        Self::new(Severity::Error, code, message)
    }

    pub fn warning(code: ErrorCode, message: impl Into<String>) -> Self {
        Self::new(Severity::Warning, code, message)
    }

    pub fn note(code: ErrorCode, message: impl Into<String>) -> Self {
        Self::new(Severity::Note, code, message)
    }

    pub fn with_primary_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(Label {
            span,
            message: message.into(),
            style: LabelStyle::Primary,
        });
        self
    }

    pub fn with_secondary_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(Label {
            span,
            message: message.into(),
            style: LabelStyle::Secondary,
        });
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    pub const fn with_concept(mut self, tag: ConceptTag) -> Self {
        self.concept_tag = Some(tag);
        self
    }

    pub fn with_fixit(mut self, fixit: FixIt) -> Self {
        self.fixits.push(fixit);
        self
    }

    pub fn primary_span(&self) -> Option<Span> {
        self.labels
            .iter()
            .find(|l| l.style == LabelStyle::Primary)
            .or_else(|| self.labels.first())
            .map(|l| l.span)
    }
}

/// Ordered collection of diagnostics accumulated during a compilation pass.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DiagnosticBag {
    items: Vec<Diagnostic>,
}

impl DiagnosticBag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, diag: Diagnostic) {
        self.items.push(diag);
    }

    pub fn extend<I: IntoIterator<Item = Diagnostic>>(&mut self, iter: I) {
        self.items.extend(iter);
    }

    pub fn has_errors(&self) -> bool {
        self.items.iter().any(|d| d.severity == Severity::Error)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn items(&self) -> &[Diagnostic] {
        &self.items
    }

    pub fn into_vec(self) -> Vec<Diagnostic> {
        self.items
    }

    pub fn render_all(&self, renderer: &dyn DiagnosticRenderer, sources: &SourceMap) -> String {
        let mut out = String::new();
        for (idx, diag) in self.items.iter().enumerate() {
            if idx > 0 {
                out.push('\n');
            }
            out.push_str(&renderer.render(diag, sources));
        }
        out
    }
}

/// Error returned when applying [`TextEdit`] patches to source text fails.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum EditError {
    #[error("edit span [{start}, {end}) out of bounds for length {len}")]
    OutOfBounds {
        start: usize,
        end: usize,
        len: usize,
    },
    #[error("overlapping edits at byte offset {offset}")]
    Overlapping { offset: usize },
    #[error("edit span [{start}, {end}) does not lie on UTF-8 char boundaries")]
    InvalidBoundary { start: usize, end: usize },
}

/// Applies non-overlapping [`TextEdit`]s cleanly to `source`.
pub fn apply_edits(source: &str, edits: &[TextEdit]) -> Result<String, EditError> {
    let mut ordered: Vec<&TextEdit> = edits.iter().collect();
    ordered.sort_by_key(|e| (e.span.start.0, e.span.end.0));

    let mut result = String::with_capacity(source.len());
    let mut cursor = 0usize;
    let len = source.len();

    for edit in ordered {
        let start = edit.span.start.as_usize();
        let end = edit.span.end.as_usize();
        if start > end || end > len {
            return Err(EditError::OutOfBounds { start, end, len });
        }
        if start < cursor {
            return Err(EditError::Overlapping { offset: start });
        }
        if !source.is_char_boundary(start) || !source.is_char_boundary(end) {
            return Err(EditError::InvalidBoundary { start, end });
        }
        result.push_str(&source[cursor..start]);
        result.push_str(&edit.replacement);
        cursor = end;
    }
    result.push_str(&source[cursor..]);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_and_fixit_edit_roundtrip() {
        let mut sources = SourceMap::new();
        let src = "let x = 1\nx = 2\n";
        let fid = sources.add_file("main.kolv", src);

        let diag = Diagnostic::error(
            codes::E0302_MISSING_INOUT,
            "cannot mutate immutable binding `x`",
        )
        .with_primary_label(Span::new(fid, 10, 15), "`x` was declared with `let`")
        .with_secondary_label(Span::new(fid, 0, 5), "declared immutable here")
        .with_note("use `var` for bindings reassigned or mutated in place")
        .with_concept(ConceptTag::ValueSemanticsAlias)
        .with_fixit(FixIt {
            title: "change `let` to `var`".to_owned(),
            edits: vec![TextEdit {
                span: Span::new(fid, 0, 3),
                replacement: "var".to_owned(),
            }],
            applicability: Applicability::MachineApplicable,
        });

        assert_eq!(diag.code.to_string(), "E0302");
        let fixed = apply_edits(src, &diag.fixits[0].edits).expect("valid edit");
        assert_eq!(fixed, "var x = 1\nx = 2\n");

        let rendered = TerminalRenderer::new(false).render(&diag, &sources);
        assert!(rendered.contains("error[E0302]"));
        assert!(rendered.contains("main.kolv:2:1"));
        assert!(rendered.contains("help: fix: change `let` to `var`"));

        let json_out = JsonRenderer::new(false).render(&diag, &sources);
        let val: serde_json::Value = serde_json::from_str(&json_out).expect("valid json");
        assert_eq!(val["code"], "E0302");
        assert_eq!(val["concept_tag"], "value_semantics_alias");
        assert_eq!(val["labels"][0]["start_line"], 2);
        assert_eq!(val["fixits"][0]["edits"][0]["replacement"], "var");
    }

    #[test]
    fn rejects_overlapping_edits() {
        let fid = kolv_span::FileId(0);
        let edits = vec![
            TextEdit {
                span: Span::new(fid, 0, 4),
                replacement: "a".to_owned(),
            },
            TextEdit {
                span: Span::new(fid, 2, 5),
                replacement: "b".to_owned(),
            },
        ];
        assert_eq!(
            apply_edits("hello world", &edits),
            Err(EditError::Overlapping { offset: 2 })
        );
    }
}
