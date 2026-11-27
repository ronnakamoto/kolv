//! Structured JSON renderer for IDE/LSP and machine diagnostic consumers.

use kolv_span::SourceMap;
use serde::{Deserialize, Serialize};

use crate::{
    Applicability, ConceptTag, Diagnostic, DiagnosticRenderer, LabelStyle, Severity, TextEdit,
};

/// Render diagnostics as JSON objects with resolved line/column coordinates.
#[derive(Debug, Clone, Copy)]
pub struct JsonRenderer {
    pub pretty: bool,
}

impl JsonRenderer {
    pub const fn new(pretty: bool) -> Self {
        Self { pretty }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct JsonLabel {
    file: String,
    start_byte: u32,
    end_byte: u32,
    start_line: u32,
    start_col: u32,
    end_line: u32,
    end_col: u32,
    message: String,
    style: LabelStyle,
}

#[derive(Debug, Serialize, Deserialize)]
struct JsonEdit {
    file: String,
    start_byte: u32,
    end_byte: u32,
    start_line: u32,
    start_col: u32,
    end_line: u32,
    end_col: u32,
    replacement: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct JsonFixIt {
    title: String,
    applicability: Applicability,
    edits: Vec<JsonEdit>,
}

#[derive(Debug, Serialize, Deserialize)]
struct JsonDiagnostic {
    severity: Severity,
    code: String,
    message: String,
    concept_tag: Option<ConceptTag>,
    labels: Vec<JsonLabel>,
    notes: Vec<String>,
    help: Option<String>,
    fixits: Vec<JsonFixIt>,
}

fn resolve_edit(edit: &TextEdit, sources: &SourceMap) -> JsonEdit {
    let (file, start_line, start_col, end_line, end_col) = match sources.get(edit.span.file) {
        Some(info) => {
            let s = info.line_col(edit.span.start);
            let e = info.line_col(edit.span.end);
            (info.name.clone(), s.line, s.col, e.line, e.col)
        }
        None => ("<unknown>".to_owned(), 0, 0, 0, 0),
    };
    JsonEdit {
        file,
        start_byte: edit.span.start.0,
        end_byte: edit.span.end.0,
        start_line,
        start_col,
        end_line,
        end_col,
        replacement: edit.replacement.clone(),
    }
}

impl DiagnosticRenderer for JsonRenderer {
    fn render(&self, diag: &Diagnostic, sources: &SourceMap) -> String {
        let labels = diag
            .labels
            .iter()
            .map(|l| {
                let (file, sl, sc, el, ec) = match sources.get(l.span.file) {
                    Some(info) => {
                        let s = info.line_col(l.span.start);
                        let e = info.line_col(l.span.end);
                        (info.name.clone(), s.line, s.col, e.line, e.col)
                    }
                    None => ("<unknown>".to_owned(), 0, 0, 0, 0),
                };
                JsonLabel {
                    file,
                    start_byte: l.span.start.0,
                    end_byte: l.span.end.0,
                    start_line: sl,
                    start_col: sc,
                    end_line: el,
                    end_col: ec,
                    message: l.message.clone(),
                    style: l.style,
                }
            })
            .collect();

        let fixits = diag
            .fixits
            .iter()
            .map(|f| JsonFixIt {
                title: f.title.clone(),
                applicability: f.applicability,
                edits: f.edits.iter().map(|e| resolve_edit(e, sources)).collect(),
            })
            .collect();

        let dto = JsonDiagnostic {
            severity: diag.severity,
            code: diag.code.to_string(),
            message: diag.message.clone(),
            concept_tag: diag.concept_tag,
            labels,
            notes: diag.notes.clone(),
            help: diag.help.clone(),
            fixits,
        };

        let serialized = if self.pretty {
            serde_json::to_string_pretty(&dto)
        } else {
            serde_json::to_string(&dto)
        };
        serialized.unwrap_or_else(|_| "{}".to_owned())
    }
}
