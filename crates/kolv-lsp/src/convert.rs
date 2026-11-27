//! UTF-8/UTF-16 coordinate translation, incremental text sync, and diagnostic/FixIt mapping.

use std::collections::HashMap;
use std::sync::Arc;

use kolv_diag::{Applicability, Diagnostic as KolvDiagnostic, FixIt, LabelStyle, Severity};
use kolv_span::{ByteOffset, FileId, Span};
use tower_lsp::lsp_types::{
    CodeAction, CodeActionKind, Diagnostic, DiagnosticRelatedInformation, DiagnosticSeverity,
    Location, NumberOrString, Position, Range, TextDocumentContentChangeEvent, TextEdit, Url,
    WorkspaceEdit,
};

/// Converts a UTF-8 [`ByteOffset`] inside `text` to a 0-based LSP UTF-16 [`Position`].
pub fn offset_to_position(text: &str, offset: ByteOffset) -> Position {
    let clamped = clamp_to_char_boundary(text, offset.as_usize().min(text.len()));
    let prefix = &text[..clamped];
    let mut line = 0u32;
    let mut line_start = 0usize;
    for (idx, b) in prefix.bytes().enumerate() {
        if b == b'\n' {
            line += 1;
            line_start = idx + 1;
        }
    }
    let slice = prefix[line_start..]
        .strip_suffix('\r')
        .unwrap_or(&prefix[line_start..]);
    let character: u32 = slice.chars().map(|c| c.len_utf16() as u32).sum();
    Position::new(line, character)
}

/// Converts a 0-based LSP UTF-16 [`Position`] into a UTF-8 byte offset inside `text`.
pub fn position_to_offset(text: &str, pos: Position) -> usize {
    let mut cur_line = 0u32;
    let mut line_start = 0usize;
    for (idx, b) in text.bytes().enumerate() {
        if cur_line == pos.line {
            break;
        }
        if b == b'\n' {
            cur_line += 1;
            line_start = idx + 1;
        }
    }
    if cur_line < pos.line {
        return text.len();
    }

    let rest = &text[line_start..];
    let line_len = rest.find('\n').unwrap_or(rest.len());
    let line_slice = rest[..line_len]
        .strip_suffix('\r')
        .unwrap_or(&rest[..line_len]);

    let mut utf16_col = 0u32;
    for (byte_idx, ch) in line_slice.char_indices() {
        if utf16_col >= pos.character {
            return line_start + byte_idx;
        }
        utf16_col += ch.len_utf16() as u32;
    }
    line_start + line_slice.len()
}

/// Converts a [`Span`] inside `text` to an LSP [`Range`].
pub fn span_to_range(text: &str, span: Span) -> Range {
    Range::new(
        offset_to_position(text, span.start),
        offset_to_position(text, span.end),
    )
}

/// Applies ordered incremental or full LSP content changes to `source`.
pub fn apply_content_changes(source: &str, changes: &[TextDocumentContentChangeEvent]) -> String {
    let mut buf = source.to_owned();
    for ch in changes {
        if let Some(range) = ch.range {
            let start = position_to_offset(&buf, range.start);
            let end = position_to_offset(&buf, range.end);
            let lo = start.min(end).min(buf.len());
            let hi = start.max(end).min(buf.len());
            buf.replace_range(lo..hi, &ch.text);
        } else {
            buf.clone_from(&ch.text);
        }
    }
    buf
}

/// Maps a compiler [`KolvDiagnostic`] and its labels/notes/help into an LSP [`Diagnostic`].
pub fn to_lsp_diagnostic<F>(diag: &KolvDiagnostic, default_file: FileId, lookup: &F) -> Diagnostic
where
    F: Fn(FileId) -> Option<(Url, Arc<str>)>,
{
    let primary_span = diag
        .primary_span()
        .unwrap_or_else(|| Span::empty(default_file, 0));
    let range = lookup(primary_span.file).map_or_else(Range::default, |(_, text)| {
        span_to_range(&text, primary_span)
    });

    let severity = match diag.severity {
        Severity::Error => DiagnosticSeverity::ERROR,
        Severity::Warning => DiagnosticSeverity::WARNING,
        Severity::Note | Severity::Help => DiagnosticSeverity::INFORMATION,
    };

    let mut message = diag.message.clone();
    if let Some(primary) = diag.labels.iter().find(|l| l.style == LabelStyle::Primary)
        && !primary.message.is_empty()
    {
        message.push_str("\n  label: ");
        message.push_str(&primary.message);
    }
    for note in &diag.notes {
        message.push_str("\n  note: ");
        message.push_str(note);
    }
    if let Some(help) = &diag.help {
        message.push_str("\n  help: ");
        message.push_str(help);
    }

    let mut related = Vec::new();
    for lbl in &diag.labels {
        if lbl.style == LabelStyle::Secondary
            && let Some((uri, text)) = lookup(lbl.span.file)
        {
            related.push(DiagnosticRelatedInformation {
                location: Location::new(uri, span_to_range(&text, lbl.span)),
                message: lbl.message.clone(),
            });
        }
    }

    Diagnostic {
        range,
        severity: Some(severity),
        code: Some(NumberOrString::String(diag.code.to_string())),
        code_description: None,
        source: Some("kolv".to_owned()),
        message,
        related_information: (!related.is_empty()).then_some(related),
        tags: None,
        data: None,
    }
}

/// Converts a Kolv [`FixIt`] into a one-keystroke LSP [`CodeAction`].
pub fn fixit_to_code_action<F>(
    diag: &KolvDiagnostic,
    lsp_diag: &Diagnostic,
    fixit: &FixIt,
    lookup: &F,
) -> Option<CodeAction>
where
    F: Fn(FileId) -> Option<(Url, Arc<str>)>,
{
    let mut changes: HashMap<Url, Vec<TextEdit>> = HashMap::new();
    for edit in &fixit.edits {
        let (uri, text) = lookup(edit.span.file)?;
        changes.entry(uri).or_default().push(TextEdit {
            range: span_to_range(&text, edit.span),
            new_text: edit.replacement.clone(),
        });
    }
    if changes.is_empty() {
        return None;
    }

    Some(CodeAction {
        title: format!("[{}] {}", diag.code, fixit.title),
        kind: Some(CodeActionKind::QUICKFIX),
        diagnostics: Some(vec![lsp_diag.clone()]),
        edit: Some(WorkspaceEdit {
            changes: Some(changes),
            document_changes: None,
            change_annotations: None,
        }),
        command: None,
        is_preferred: Some(fixit.applicability == Applicability::MachineApplicable),
        disabled: None,
        data: None,
    })
}

/// Returns true when `a` and `b` share any overlap or match cursor zero-length containment.
pub fn ranges_overlap(a: Range, b: Range) -> bool {
    let a_before_b = a.end.line < b.start.line
        || (a.end.line == b.start.line && a.end.character < b.start.character);
    let b_before_a = b.end.line < a.start.line
        || (b.end.line == a.start.line && b.end.character < a.start.character);
    !(a_before_b || b_before_a)
}

fn clamp_to_char_boundary(text: &str, mut pos: usize) -> usize {
    while pos > 0 && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}
