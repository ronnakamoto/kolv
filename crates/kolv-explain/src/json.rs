//! JSON serializer for structured `kolv explain --json` output.

use crate::report::ExplainReport;

/// Formats `report` as pretty-printed JSON for CI and IDE inspection.
pub fn render_json(report: &ExplainReport) -> String {
    serde_json::to_string_pretty(report).unwrap_or_else(|err| format!("{{\"error\":\"{err}\"}}"))
}
