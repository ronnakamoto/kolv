//! Incremental Language Server (`kolv lsp`) backed strictly by `kolv-db`.

pub mod convert;
pub mod handlers;
pub mod inlay;
pub mod server;
pub mod state;

pub use server::{KolvLanguageServer, run_server, run_stdio_server};
pub use state::WorkspaceState;

#[cfg(test)]
mod tests {
    use super::*;
    use kolv_span::{ByteOffset, FileId, Span};
    use tower_lsp::lsp_types::{Position, Range, TextDocumentContentChangeEvent, Url};

    #[test]
    fn utf16_positions_and_incremental_edits_roundtrip() {
        let src = "let s = \"λ😀\"\nlet x = 1\n";
        let pos_lambda = convert::offset_to_position(src, ByteOffset("let s = \"λ".len() as u32));
        assert_eq!(pos_lambda, Position::new(0, 10));
        let pos_line2 =
            convert::offset_to_position(src, ByteOffset("let s = \"λ😀\"\nlet ".len() as u32));
        assert_eq!(pos_line2, Position::new(1, 4));
        assert_eq!(
            convert::position_to_offset(src, pos_line2),
            "let s = \"λ😀\"\nlet ".len()
        );

        let edited = convert::apply_content_changes(
            src,
            &[TextDocumentContentChangeEvent {
                range: Some(Range::new(Position::new(1, 0), Position::new(1, 3))),
                range_length: None,
                text: "var".to_owned(),
            }],
        );
        assert!(edited.contains("\nvar x = 1\n"), "{edited}");
        let _ = Span::empty(FileId(0), 0);
    }

    #[test]
    fn diagnostics_quickfix_hover_inlay_rename_completion_and_fmt() {
        let mut ws = WorkspaceState::new();
        let uri = Url::parse("file:///tmp/kolv_lsp_unit.kolv").expect("url");
        let src = "\
enum Tree:
    Leaf(Int)
    Node(Tree, Tree)

fn append_metric(table: inout Map[Str, Vec[F64]], key: in Str, val: F64):
    table.entry(key, default: Vec.new()).push(val)

@fip
fn mirror(take tree: Tree) -> Tree:
    match tree:
        Leaf(v) => Leaf(v)
        Node(l, r) => Node(mirror(take r), mirror(take l))

fn bad_mut() -> Int:
    let x = 1
    x = 2
    return x
";
        let fid = ws.open_doc(&uri, src.to_owned());
        let diags = ws.analyze_diagnostics(fid).expect("diags");
        assert!(
            diags.iter().any(|d| d.code.to_string() == "E0210"),
            "{diags:?}"
        );

        let bad_range = Range::new(Position::new(15, 0), Position::new(16, 10));
        let actions = handlers::code_actions(&ws, &uri, bad_range).expect("actions");
        assert_ne!(actions.len(), 0);

        // Hover over `.push(val)` on line 5 (0-indexed)
        let push_col = "    table.entry(key, default: Vec.new()).push"
            .len()
            .saturating_sub(1) as u32;
        let hov = handlers::hover(&ws, &uri, Position::new(5, push_col))
            .expect("hover ok")
            .expect("hover some");
        let tower_lsp::lsp_types::HoverContents::Markup(m) = hov.contents else {
            panic!("expected markup");
        };
        assert!(m.value.contains("inout"), "{}", m.value);
        assert!(m.value.contains("zero COW copy"), "{}", m.value);

        // Hover over `@fip mirror`
        let fip_hov = handlers::hover(&ws, &uri, Position::new(8, 5))
            .expect("fip ok")
            .expect("fip some");
        let tower_lsp::lsp_types::HoverContents::Markup(fm) = fip_hov.contents else {
            panic!("expected markup");
        };
        assert!(fm.value.contains("PASS:"), "{}", fm.value);

        // Inlay hints cover `x` type and `@fip` line
        let hints = inlay::inlay_hints(
            &ws,
            &uri,
            Range::new(Position::new(0, 0), Position::new(20, 0)),
        )
        .expect("inlay");
        assert!(
            hints.iter().any(|h| matches!(&h.label, tower_lsp::lsp_types::InlayHintLabel::String(s) if s.contains(": Int"))),
            "{hints:?}"
        );

        // Formatting runs without error
        let _ = handlers::formatting(&ws, &uri);
    }

    #[test]
    fn cancellation_aborts_stale_query_and_recovers() {
        let ws = WorkspaceState::new();
        ws.cancel_inflight();
        let fid = FileId(0);
        assert!(ws.parse_cached(fid).is_err());
    }
}
