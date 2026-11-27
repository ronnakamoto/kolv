//! Request handlers for CodeAction, Hover, Navigation, Rename, Completion, and Formatting.

use std::collections::HashMap;
use std::fmt::Write as _;

use kolv_db::Cancelled;
use kolv_hir::{ExprId, ExprKind, HirModule, LocalId};
use kolv_span::{FileId, Span};
use kolv_syntax::{PassMode, SyntaxKind, SyntaxNode, SyntaxToken};
use kolv_types::{Ty, TypecheckResult};
use tower_lsp::lsp_types::{
    CodeActionOrCommand, CompletionItem, CompletionItemKind, CompletionResponse,
    GotoDefinitionResponse, Hover, HoverContents, Location, MarkupContent, MarkupKind, Position,
    Range, TextEdit, Url, WorkspaceEdit,
};

use crate::convert::{
    fixit_to_code_action, position_to_offset, ranges_overlap, span_to_range, to_lsp_diagnostic,
};
use crate::state::WorkspaceState;

/// Returns quick-fix `CodeAction`s backed by compiler `FixIt`s overlapping `range`.
pub fn code_actions(
    state: &WorkspaceState,
    uri: &Url,
    range: Range,
) -> Result<Vec<CodeActionOrCommand>, Cancelled> {
    let Some(fid) = state.file_id(uri) else {
        return Ok(Vec::new());
    };
    let diags = state.analyze_diagnostics(fid)?;
    let mut actions = Vec::new();
    for diag in &diags {
        let lsp_diag = to_lsp_diagnostic(diag, fid, &|id| state.lookup_file(id));
        if !ranges_overlap(lsp_diag.range, range) {
            continue;
        }
        for fix in &diag.fixits {
            if let Some(ca) =
                fixit_to_code_action(diag, &lsp_diag, fix, &|id| state.lookup_file(id))
            {
                actions.push(CodeActionOrCommand::CodeAction(ca));
            }
        }
    }
    Ok(actions)
}

/// Returns type, Method Bundle mode, and `@fip`/`RC` explain hover details at `pos`.
pub fn hover(state: &WorkspaceState, uri: &Url, pos: Position) -> Result<Option<Hover>, Cancelled> {
    let Some(fid) = state.file_id(uri) else {
        return Ok(None);
    };
    let Some((_, text)) = state.lookup_file(fid) else {
        return Ok(None);
    };
    let parsed = state.parse_cached(fid)?;
    let lowered = state.lower_cached(fid)?;
    let types = state.typecheck_cached(fid)?;
    let safety = state.safety_cached(fid)?;

    let offset = position_to_offset(&text, pos) as u32;
    let tok = token_at_offset(&parsed.syntax(fid), offset);
    let mut md = String::new();

    if let Some((expr_id, mode)) =
        innermost_bundle_site(fid, offset, &lowered.module, &safety.bundle_modes)
    {
        format_bundle_hover(&text, &lowered.module, &types, expr_id, mode, &mut md);
    }

    if md.is_empty()
        && let Some(t) = &tok
        && t.kind() == SyntaxKind::Ident
    {
        let fn_name = target_fn_name_at(fid, offset, t, &lowered.module);
        if let Some(fname) = fn_name {
            format_fn_hover(state, fid, &lowered.module, &types, &fname, &mut md)?;
        }
    }

    if md.is_empty()
        && let Some(lid) = local_at_offset(fid, offset, &lowered.module)
    {
        format_local_hover(&lowered.module, &types, lid, &mut md);
    }

    if md.is_empty()
        && let Some(expr_id) = smallest_expr_at(fid, offset, &lowered.module)
        && let Some(ty) = types.expr_types.get(expr_id.0 as usize)
        && *ty != Ty::Error
    {
        let _ = writeln!(md, "```kolv\n{ty}\n```");
    }

    if md.is_empty() {
        return Ok(None);
    }
    Ok(Some(Hover {
        contents: HoverContents::Markup(MarkupContent {
            kind: MarkupKind::Markdown,
            value: md,
        }),
        range: tok.map(|t| span_to_range(&text, t.span())),
    }))
}

/// Resolves go-to-definition for locals, parameters, and workspace-wide top-level declarations.
pub fn goto_definition(
    state: &WorkspaceState,
    uri: &Url,
    pos: Position,
) -> Result<Option<GotoDefinitionResponse>, Cancelled> {
    let Some(fid) = state.file_id(uri) else {
        return Ok(None);
    };
    let Some((doc_uri, text)) = state.lookup_file(fid) else {
        return Ok(None);
    };
    let parsed = state.parse_cached(fid)?;
    let lowered = state.lower_cached(fid)?;
    let offset = position_to_offset(&text, pos) as u32;

    if let Some(lid) = local_at_offset(fid, offset, &lowered.module) {
        let def_span = lowered.module.local(lid).span;
        let range = span_to_range(&text, def_span);
        return Ok(Some(GotoDefinitionResponse::Scalar(Location::new(
            doc_uri, range,
        ))));
    }

    let Some(tok) = token_at_offset(&parsed.syntax(fid), offset) else {
        return Ok(None);
    };
    if tok.kind() != SyntaxKind::Ident {
        return Ok(None);
    }
    let target_name = tok.text();
    for wid in state.all_file_ids() {
        let Ok(wlowered) = state.lower_cached(wid) else {
            continue;
        };
        let Ok(wparsed) = state.parse_cached(wid) else {
            continue;
        };
        if let Some((wuri, wtext)) = state.lookup_file(wid)
            && let Some(span) =
                find_top_decl_span(&wparsed.syntax(wid), &wlowered.module, target_name)
        {
            return Ok(Some(GotoDefinitionResponse::Scalar(Location::new(
                wuri,
                span_to_range(&wtext, span),
            ))));
        }
    }
    Ok(None)
}

/// Finds all same-file local or cross-file top-level references for the symbol at `pos`.
pub fn references(
    state: &WorkspaceState,
    uri: &Url,
    pos: Position,
    include_decl: bool,
) -> Result<Option<Vec<Location>>, Cancelled> {
    let Some(fid) = state.file_id(uri) else {
        return Ok(None);
    };
    let Some((_, text)) = state.lookup_file(fid) else {
        return Ok(None);
    };
    let parsed = state.parse_cached(fid)?;
    let lowered = state.lower_cached(fid)?;
    let offset = position_to_offset(&text, pos) as u32;

    if let Some(lid) = local_at_offset(fid, offset, &lowered.module) {
        let mut locs = Vec::new();
        for span in
            collect_local_ident_spans(&parsed.syntax(fid), &lowered.module, lid, include_decl)
        {
            locs.push(Location::new(uri.clone(), span_to_range(&text, span)));
        }
        return Ok((!locs.is_empty()).then_some(locs));
    }

    let Some(tok) = token_at_offset(&parsed.syntax(fid), offset) else {
        return Ok(None);
    };
    if tok.kind() != SyntaxKind::Ident {
        return Ok(None);
    }
    let name = tok.text();
    let mut locs = Vec::new();
    for wid in state.all_file_ids() {
        let Ok(wparsed) = state.parse_cached(wid) else {
            continue;
        };
        if let Some((wuri, wtext)) = state.lookup_file(wid) {
            for span in collect_top_symbol_ident_spans(&wparsed.syntax(wid), name, include_decl) {
                locs.push(Location::new(wuri.clone(), span_to_range(&wtext, span)));
            }
        }
    }
    Ok((!locs.is_empty()).then_some(locs))
}

/// CST-preserving cross-workspace rename for locals or top-level definitions.
pub fn rename(
    state: &WorkspaceState,
    uri: &Url,
    pos: Position,
    new_name: &str,
) -> Result<Result<Option<WorkspaceEdit>, &'static str>, Cancelled> {
    if !is_valid_kolv_ident(new_name) {
        return Ok(Err("invalid Kolv identifier for rename"));
    }
    let Some(fid) = state.file_id(uri) else {
        return Ok(Ok(None));
    };
    let Some((_, text)) = state.lookup_file(fid) else {
        return Ok(Ok(None));
    };
    let parsed = state.parse_cached(fid)?;
    let lowered = state.lower_cached(fid)?;
    let offset = position_to_offset(&text, pos) as u32;

    let mut changes: HashMap<Url, Vec<TextEdit>> = HashMap::new();
    if let Some(lid) = local_at_offset(fid, offset, &lowered.module) {
        let spans = collect_local_ident_spans(&parsed.syntax(fid), &lowered.module, lid, true);
        let edits: Vec<TextEdit> = spans
            .into_iter()
            .map(|s| TextEdit::new(span_to_range(&text, s), new_name.to_owned()))
            .collect();
        if !edits.is_empty() {
            changes.insert(uri.clone(), edits);
        }
    } else if let Some(tok) = token_at_offset(&parsed.syntax(fid), offset)
        && tok.kind() == SyntaxKind::Ident
    {
        let old_name = tok.text();
        for wid in state.all_file_ids() {
            let Ok(wparsed) = state.parse_cached(wid) else {
                continue;
            };
            if let Some((wuri, wtext)) = state.lookup_file(wid) {
                let edits: Vec<TextEdit> =
                    collect_top_symbol_ident_spans(&wparsed.syntax(wid), old_name, true)
                        .into_iter()
                        .map(|s| TextEdit::new(span_to_range(&wtext, s), new_name.to_owned()))
                        .collect();
                if !edits.is_empty() {
                    changes.insert(wuri, edits);
                }
            }
        }
    }

    if changes.is_empty() {
        return Ok(Ok(None));
    }
    Ok(Ok(Some(WorkspaceEdit {
        changes: Some(changes),
        document_changes: None,
        change_annotations: None,
    })))
}

/// Provides Method Bundle dot completions, enum variant arms, and in-scope symbols.
pub fn completion(
    state: &WorkspaceState,
    uri: &Url,
    pos: Position,
) -> Result<Option<CompletionResponse>, Cancelled> {
    let Some(fid) = state.file_id(uri) else {
        return Ok(None);
    };
    let Some((_, text)) = state.lookup_file(fid) else {
        return Ok(None);
    };
    let lowered = state.lower_cached(fid)?;
    let types = state.typecheck_cached(fid)?;
    let offset = position_to_offset(&text, pos);
    let prefix = &text[..offset.min(text.len())];

    let mut items = Vec::new();
    if let Some(before_dot) = prefix.trim_end().strip_suffix('.') {
        let recv_off = before_dot.len().saturating_sub(1) as u32;
        if let Some(eid) = smallest_expr_at(fid, recv_off, &lowered.module)
            && let Some(ty) = types.expr_types.get(eid.0 as usize)
        {
            collect_member_completions(&lowered.module, ty, &mut items);
        }
    }

    if items.is_empty() {
        collect_scope_completions(state, &lowered.module, &mut items);
    }

    Ok((!items.is_empty()).then_some(CompletionResponse::Array(items)))
}

/// Formats `uri` using the canonical `kolv-fmt` CST formatter.
pub fn formatting(state: &WorkspaceState, uri: &Url) -> Option<Vec<TextEdit>> {
    let fid = state.file_id(uri)?;
    let (_, text) = state.lookup_file(fid)?;
    let formatted = kolv_fmt::format_source(fid, &text).ok()?;
    if formatted == text.as_ref() {
        return None;
    }
    let full = Span::new(fid, 0, text.len() as u32);
    Some(vec![TextEdit::new(span_to_range(&text, full), formatted)])
}

fn format_bundle_hover(
    text: &str,
    module: &HirModule,
    types: &TypecheckResult,
    expr_id: ExprId,
    mode: PassMode,
    md: &mut String,
) {
    let expr = module.expr(expr_id);
    let snippet =
        &text[expr.span.start.as_usize().min(text.len())..expr.span.end.as_usize().min(text.len())];
    let mode_str = mode_name(mode);
    let ty = types
        .expr_types
        .get(expr_id.0 as usize)
        .map_or_else(|| "?".to_owned(), ToString::to_string);
    let _ = writeln!(md, "```kolv\n{snippet}: {ty}\n```");
    let _ = writeln!(md, "**Method Bundle mode:** `{mode_str}`");
    if mode == PassMode::Inout {
        let _ = writeln!(
            md,
            "In-place mutable projection (`zero COW copy` on unique buffer)."
        );
    }
}

fn format_fn_hover(
    state: &WorkspaceState,
    fid: FileId,
    module: &HirModule,
    types: &TypecheckResult,
    fn_name: &str,
    md: &mut String,
) -> Result<(), Cancelled> {
    if let Some(sig) = types.fn_sigs.get(fn_name) {
        let ps: Vec<String> = sig
            .params
            .iter()
            .map(|(n, m, t)| format!("{n}: {} {t}", mode_name(*m)))
            .collect();
        let fip_tag = if sig.is_fip { "@fip " } else { "" };
        let _ = writeln!(
            md,
            "```kolv\n{fip_tag}fn {fn_name}({}) -> {}\n```",
            ps.join(", "),
            sig.ret
        );
    } else if let Some(hf) = module.functions.iter().find(|f| f.name == fn_name) {
        let _ = writeln!(md, "```kolv\nfn {}()\n```", hf.name);
    }

    if state.explain_overlay {
        let report = state.explain_cached(fid)?;
        if let Some(frep) = report.functions.iter().find(|f| f.fn_name == fn_name) {
            let _ = writeln!(md, "**@fip:** `{}`", frep.fip_status);
            let _ = writeln!(
                md,
                "**Ownership / Perf:** `RC ops: {}` | `Fresh allocs: {}` | `Reuse sites: {}` | `DPS: {}` | `TRMC: {}`",
                frep.rc_ops, frep.fresh_allocs, frep.reuse_sites, frep.uses_dps, frep.uses_trmc
            );
        }
    }
    Ok(())
}

fn format_local_hover(module: &HirModule, types: &TypecheckResult, lid: LocalId, md: &mut String) {
    let info = module.local(lid);
    let ty = types
        .local_types
        .get(lid.0 as usize)
        .map_or_else(|| "?".to_owned(), ToString::to_string);
    let kw = if info.is_param {
        mode_name(info.param_mode.unwrap_or(PassMode::In))
    } else if info.is_mut {
        "var"
    } else {
        "let"
    };
    let _ = writeln!(md, "```kolv\n{kw} {}: {ty}\n```", info.name);
}

fn innermost_bundle_site(
    fid: FileId,
    offset: u32,
    module: &HirModule,
    modes: &rustc_hash::FxHashMap<ExprId, PassMode>,
) -> Option<(ExprId, PassMode)> {
    modes
        .iter()
        .filter_map(|(&eid, &mode)| {
            let sp = module.expr(eid).span;
            span_contains(sp, fid, offset).then_some((sp.len(), eid, mode))
        })
        .min_by_key(|(len, _, _)| *len)
        .map(|(_, eid, mode)| (eid, mode))
}

fn target_fn_name_at(
    fid: FileId,
    offset: u32,
    tok: &SyntaxToken,
    module: &HirModule,
) -> Option<String> {
    if let Some(parent) = tok.parent()
        && matches!(parent.kind(), SyntaxKind::FnDecl | SyntaxKind::FieldExpr)
        && module.functions.iter().any(|f| f.name == tok.text())
    {
        return Some(tok.text().to_owned());
    }
    for expr in &module.exprs {
        if expr.span.file == fid
            && span_contains(expr.span, fid, offset)
            && let ExprKind::Path { name, local: None } = &expr.kind
            && module.functions.iter().any(|f| f.name == *name)
        {
            return Some(name.clone());
        }
    }
    None
}

fn local_at_offset(fid: FileId, offset: u32, module: &HirModule) -> Option<LocalId> {
    if let Some(eid) = smallest_expr_at(fid, offset, module)
        && let ExprKind::Path {
            local: Some(lid), ..
        } = &module.expr(eid).kind
    {
        return Some(*lid);
    }
    for info in &module.locals {
        if span_contains(info.span, fid, offset) {
            return Some(info.id);
        }
    }
    None
}

fn smallest_expr_at(fid: FileId, offset: u32, module: &HirModule) -> Option<ExprId> {
    module
        .exprs
        .iter()
        .filter(|e| span_contains(e.span, fid, offset))
        .min_by_key(|e| e.span.len())
        .map(|e| e.id)
}

fn find_top_decl_span(root: &SyntaxNode, module: &HirModule, name: &str) -> Option<Span> {
    for node in root.children() {
        let matches = matches!(
            node.kind(),
            SyntaxKind::FnDecl
                | SyntaxKind::StructDecl
                | SyntaxKind::EnumDecl
                | SyntaxKind::TraitDecl
        ) && first_ident(&node).is_some_and(|t| t.text() == name);
        if matches {
            return first_ident(&node).map(|t| t.span());
        }
        if node.kind() == SyntaxKind::EnumDecl {
            for var in node.children() {
                if var.kind() == SyntaxKind::EnumVariant
                    && let Some(id) = first_ident(&var)
                    && id.text() == name
                {
                    return Some(id.span());
                }
            }
        }
    }
    let _ = module;
    None
}

fn collect_local_ident_spans(
    root: &SyntaxNode,
    module: &HirModule,
    lid: LocalId,
    include_decl: bool,
) -> Vec<Span> {
    let mut out = Vec::new();
    let info = module.local(lid);
    if include_decl {
        if let Some(tok) = find_ident_inside_span(root, info.span, &info.name) {
            out.push(tok.span());
        } else {
            out.push(info.span);
        }
    }
    for expr in &module.exprs {
        if let ExprKind::Path {
            local: Some(found), ..
        } = expr.kind
            && found == lid
            && !out.contains(&expr.span)
        {
            out.push(expr.span);
        }
    }
    out.sort_by_key(|s| (s.start.0, s.end.0));
    out
}

fn collect_top_symbol_ident_spans(root: &SyntaxNode, name: &str, include_decl: bool) -> Vec<Span> {
    let mut spans = Vec::new();
    walk_tokens(root, &mut |tok| {
        if tok.kind() != SyntaxKind::Ident || tok.text() != name {
            return;
        }
        let Some(parent) = tok.parent() else {
            return;
        };
        let is_decl = matches!(
            parent.kind(),
            SyntaxKind::FnDecl
                | SyntaxKind::StructDecl
                | SyntaxKind::EnumDecl
                | SyntaxKind::TraitDecl
                | SyntaxKind::EnumVariant
        ) && first_ident(parent).is_some_and(|t| t.span() == tok.span());
        if is_decl {
            if include_decl {
                spans.push(tok.span());
            }
        } else if matches!(parent.kind(), SyntaxKind::PathExpr | SyntaxKind::NamedType) {
            spans.push(tok.span());
        }
    });
    spans.sort_by_key(|s| (s.start.0, s.end.0));
    spans.dedup();
    spans
}

fn collect_member_completions(module: &HirModule, ty: &Ty, out: &mut Vec<CompletionItem>) {
    let members: &[(&str, &str)] = match ty {
        Ty::Named { name, .. } if name == "Vec" => &[
            ("push", "fn(inout self, val: T)"),
            ("pop", "fn(inout self) -> Option[T]"),
            ("len", "fn(in self) -> Int"),
            ("at", "bundle: in | inout | take"),
        ],
        Ty::Named { name, .. } if name == "Map" => &[
            ("entry", "fn(inout self, key: K, default: V) -> inout V"),
            ("insert", "fn(inout self, key: K, val: V)"),
            ("remove", "fn(inout self, key: K) -> Option[V]"),
            ("get", "fn(in self, key: K) -> Option[V]"),
        ],
        Ty::Named { name, .. } if name == "Arena" => &[
            ("insert", "fn(inout self, val: T) -> Id[T]"),
            ("view", "fn(in self, f: fn(in ArenaView[T]) -> R) -> R"),
            ("get", "fn(in self, id: Id[T]) -> T"),
        ],
        Ty::Named { name, .. } if name == "Shared" || name == "Capsule" => {
            &[("lock", "fn(in self, f: fn(inout T) -> R) -> R")]
        }
        _ => &[],
    };
    for (label, detail) in members {
        out.push(CompletionItem {
            label: (*label).to_owned(),
            kind: Some(CompletionItemKind::METHOD),
            detail: Some((*detail).to_owned()),
            ..CompletionItem::default()
        });
    }
    if let Ty::Named { name, .. } = ty
        && let Some(st) = module.structs.iter().find(|s| s.name == *name)
    {
        for f in &st.fields {
            out.push(CompletionItem {
                label: f.name.clone(),
                kind: Some(CompletionItemKind::FIELD),
                ..CompletionItem::default()
            });
        }
    }
    for bd in &module.bundles {
        let arms: Vec<String> = bd
            .arms
            .iter()
            .map(|a| mode_name(a.mode).to_owned())
            .collect();
        out.push(CompletionItem {
            label: bd.method_name.clone(),
            kind: Some(CompletionItemKind::METHOD),
            detail: Some(format!("bundle ({})", arms.join(" | "))),
            ..CompletionItem::default()
        });
    }
}

fn collect_scope_completions(
    state: &WorkspaceState,
    module: &HirModule,
    out: &mut Vec<CompletionItem>,
) {
    let mut seen = rustc_hash::FxHashSet::default();
    for loc in &module.locals {
        if !loc.name.starts_with('_') && seen.insert(loc.name.clone()) {
            out.push(CompletionItem {
                label: loc.name.clone(),
                kind: Some(CompletionItemKind::VARIABLE),
                ..CompletionItem::default()
            });
        }
    }
    for en in &module.enums {
        for var in &en.variants {
            if seen.insert(var.name.clone()) {
                out.push(CompletionItem {
                    label: var.name.clone(),
                    kind: Some(CompletionItemKind::ENUM_MEMBER),
                    detail: Some(en.name.clone()),
                    ..CompletionItem::default()
                });
            }
        }
    }
    for wid in state.all_file_ids() {
        let Ok(wmod) = state.lower_cached(wid) else {
            continue;
        };
        for f in &wmod.module.functions {
            if !f.name.contains("::") && seen.insert(f.name.clone()) {
                out.push(CompletionItem {
                    label: f.name.clone(),
                    kind: Some(CompletionItemKind::FUNCTION),
                    ..CompletionItem::default()
                });
            }
        }
    }
}

fn token_at_offset(root: &SyntaxNode, offset: u32) -> Option<SyntaxToken> {
    let mut candidate = None;
    walk_tokens(root, &mut |tok| {
        if tok.kind().is_non_semantic() {
            return;
        }
        let sp = tok.span();
        if (sp.start.0 <= offset && offset < sp.end.0)
            || (candidate.is_none() && tok.kind() == SyntaxKind::Ident && sp.end.0 == offset)
        {
            candidate = Some(tok.clone());
        }
    });
    candidate
}

fn find_ident_inside_span(root: &SyntaxNode, span: Span, name: &str) -> Option<SyntaxToken> {
    let mut found = None;
    walk_tokens(root, &mut |tok| {
        if found.is_none()
            && tok.kind() == SyntaxKind::Ident
            && tok.text() == name
            && tok.span().start.0 >= span.start.0
            && tok.span().end.0 <= span.end.0
        {
            found = Some(tok.clone());
        }
    });
    found
}

fn first_ident(node: &SyntaxNode) -> Option<SyntaxToken> {
    node.tokens()
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
}

fn walk_tokens(node: &SyntaxNode, visit: &mut impl FnMut(&SyntaxToken)) {
    for child in node.children_with_tokens() {
        match child {
            kolv_syntax::SyntaxElement::Token(t) => visit(&t),
            kolv_syntax::SyntaxElement::Node(n) => walk_tokens(&n, visit),
        }
    }
}

fn span_contains(sp: Span, fid: FileId, offset: u32) -> bool {
    sp.file == fid && sp.start.0 <= offset && offset <= sp.end.0
}

const fn mode_name(mode: PassMode) -> &'static str {
    match mode {
        PassMode::In => "in",
        PassMode::Inout => "inout",
        PassMode::Take => "take",
    }
}

fn is_valid_kolv_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && SyntaxKind::from_keyword(name).is_none()
}
