//! Human-readable terminal renderer for [`Diagnostic`].

use std::fmt::Write as _;

use kolv_span::{LineCol, SourceMap};

use crate::{Diagnostic, LabelStyle, Severity};

/// Rendering strategy interface separating diagnostic data from presentation format.
pub trait DiagnosticRenderer {
    fn render(&self, diag: &Diagnostic, sources: &SourceMap) -> String;
}

/// Elm/Rust-inspired terminal renderer showing source snippets, spans, and quick-fix diffs.
#[derive(Debug, Clone, Copy)]
pub struct TerminalRenderer {
    pub color: bool,
}

impl TerminalRenderer {
    pub const fn new(color: bool) -> Self {
        Self { color }
    }

    fn style_severity(self, sev: Severity) -> &'static str {
        if !self.color {
            return sev.as_str();
        }
        match sev {
            Severity::Error => "\x1b[1;31merror\x1b[0m",
            Severity::Warning => "\x1b[1;33mwarning\x1b[0m",
            Severity::Note => "\x1b[1;36mnote\x1b[0m",
            Severity::Help => "\x1b[1;32mhelp\x1b[0m",
        }
    }
}

impl DiagnosticRenderer for TerminalRenderer {
    fn render(&self, diag: &Diagnostic, sources: &SourceMap) -> String {
        let mut out = String::new();
        let sev = self.style_severity(diag.severity);
        let _ = writeln!(out, "{sev}[{}]: {}", diag.code, diag.message);

        let max_line = diag
            .labels
            .iter()
            .filter_map(|l| sources.span_lines(l.span).map(|(s, e)| s.line.max(e.line)))
            .max()
            .unwrap_or(1);
        let gutter = digits(max_line);

        for label in &diag.labels {
            let Some(info) = sources.get(label.span.file) else {
                continue;
            };
            let start_lc = info.line_col(label.span.start);
            let end_lc = info.line_col(label.span.end);
            let pad = " ".repeat(gutter);

            let _ = writeln!(
                out,
                "{pad}--> {}:{}:{}",
                info.name, start_lc.line, start_lc.col
            );
            let _ = writeln!(out, "{pad} |");

            if let Some(line_str) = info.line_text(start_lc.line) {
                let _ = writeln!(
                    out,
                    "{:>width$} | {line_str}",
                    start_lc.line,
                    width = gutter
                );
                let underline = build_underline(line_str, start_lc, end_lc, label.style);
                let _ = writeln!(out, "{pad} | {underline} {}", label.message);
            }
        }

        let pad = " ".repeat(gutter);
        for note in &diag.notes {
            let _ = writeln!(out, "{pad} = note: {note}");
        }
        if let Some(help) = &diag.help {
            let _ = writeln!(out, "{pad} = help: {help}");
        }
        for fix in &diag.fixits {
            let _ = writeln!(out, "{pad} = help: fix: {}", fix.title);
            for edit in &fix.edits {
                if let Some((lc, _)) = sources.span_lines(edit.span) {
                    let fname = sources
                        .get(edit.span.file)
                        .map_or("<unknown>", |f| f.name.as_str());
                    let _ = writeln!(
                        out,
                        "{pad}   at {fname}:{}:{}: replace with `{}`",
                        lc.line, lc.col, edit.replacement
                    );
                }
            }
        }
        out
    }
}

fn build_underline(line_str: &str, start: LineCol, end: LineCol, style: LabelStyle) -> String {
    let ch = match style {
        LabelStyle::Primary => '^',
        LabelStyle::Secondary => '-',
    };
    let line_chars = line_str.chars().count() as u32;
    let start_col = start.col.saturating_sub(1);
    let end_col = if end.line == start.line {
        end.col.saturating_sub(1).max(start_col + 1)
    } else {
        line_chars.max(start_col + 1)
    };
    let spaces = " ".repeat(start_col as usize);
    let carets = ch.to_string().repeat((end_col - start_col) as usize);
    format!("{spaces}{carets}")
}

fn digits(mut n: u32) -> usize {
    if n == 0 {
        return 1;
    }
    let mut count = 0;
    while n > 0 {
        count += 1;
        n /= 10;
    }
    count
}
