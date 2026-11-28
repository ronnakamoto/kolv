//! Event-sourced recursive-descent + Pratt parser with panic-mode recovery.

use kolv_diag::{ConceptTag, Diagnostic, codes};
use kolv_span::{FileId, Span};

use crate::green::{GreenElement, GreenNode, GreenToken};
use crate::kind::SyntaxKind;
use crate::lexer::{LexToken, lex};

use std::sync::Arc;

#[derive(Debug)]
enum Event {
    StartNode {
        kind: SyntaxKind,
        forward_parent: Option<usize>,
    },
    Token {
        raw_idx: usize,
    },
    FinishNode,
    Tombstone,
}

#[derive(Debug, Clone, Copy)]
struct Marker {
    pos: usize,
}

#[derive(Debug, Clone, Copy)]
struct CompletedMarker {
    pos: usize,
}

impl Marker {
    fn complete(self, p: &mut Parser<'_>, kind: SyntaxKind) -> CompletedMarker {
        if let Some(Event::StartNode { kind: slot, .. }) = p.events.get_mut(self.pos) {
            *slot = kind;
        }
        p.events.push(Event::FinishNode);
        CompletedMarker { pos: self.pos }
    }

    fn abandon(self, p: &mut Parser<'_>) {
        if self.pos == p.events.len() - 1 {
            p.events.pop();
        } else if let Some(slot) = p.events.get_mut(self.pos) {
            *slot = Event::Tombstone;
        }
    }
}

impl CompletedMarker {
    fn precede(self, p: &mut Parser<'_>) -> Marker {
        let new_pos = p.events.len();
        p.events.push(Event::StartNode {
            kind: SyntaxKind::ErrorNode,
            forward_parent: None,
        });
        if let Some(Event::StartNode { forward_parent, .. }) = p.events.get_mut(self.pos) {
            *forward_parent = Some(new_pos - self.pos);
        }
        Marker { pos: new_pos }
    }
}

pub(crate) struct ParseOutput {
    pub green: Arc<GreenNode>,
    pub diagnostics: Vec<Diagnostic>,
}

pub(crate) fn parse_tokens(file: FileId, source: &str) -> ParseOutput {
    let lexed = lex(file, source);
    let mut sem_indices = Vec::with_capacity(lexed.tokens.len());
    for (idx, tok) in lexed.tokens.iter().enumerate() {
        if !tok.kind.is_trivia() {
            sem_indices.push(idx);
        }
    }

    let mut parser = Parser {
        file,
        src: source,
        raw: &lexed.tokens,
        sem: &sem_indices,
        sem_pos: 0,
        raw_cursor: 0,
        events: Vec::with_capacity(lexed.tokens.len() * 2),
        diagnostics: lexed.diagnostics,
    };

    parser.parse_source_file();
    let green = parser.build_green_tree();
    ParseOutput {
        green,
        diagnostics: parser.diagnostics,
    }
}

struct Parser<'a> {
    file: FileId,
    src: &'a str,
    raw: &'a [LexToken],
    sem: &'a [usize],
    sem_pos: usize,
    raw_cursor: usize,
    events: Vec<Event>,
    diagnostics: Vec<Diagnostic>,
}

impl Parser<'_> {
    fn current(&self) -> SyntaxKind {
        self.nth(0)
    }

    fn nth(&self, offset: usize) -> SyntaxKind {
        self.sem
            .get(self.sem_pos + offset)
            .map_or(SyntaxKind::Eof, |&raw_idx| self.raw[raw_idx].kind)
    }

    fn current_span(&self) -> Span {
        self.sem.get(self.sem_pos).map_or_else(
            || Span::empty(self.file, self.src.len() as u32),
            |&raw_idx| {
                let t = &self.raw[raw_idx];
                Span::new(self.file, t.start, t.start + t.len)
            },
        )
    }

    fn current_text(&self) -> &str {
        self.sem
            .get(self.sem_pos)
            .map_or("", |&raw_idx| self.raw[raw_idx].text(self.src))
    }

    fn at(&self, kind: SyntaxKind) -> bool {
        self.current() == kind
    }

    fn has_newline_before_current(&self) -> bool {
        let Some(&next_raw) = self.sem.get(self.sem_pos) else {
            return true;
        };
        self.raw[self.raw_cursor..next_raw]
            .iter()
            .any(|t| t.kind == SyntaxKind::Newline)
    }

    fn start_raw(&mut self) -> Marker {
        let pos = self.events.len();
        self.events.push(Event::StartNode {
            kind: SyntaxKind::ErrorNode,
            forward_parent: None,
        });
        Marker { pos }
    }

    fn start(&mut self) -> Marker {
        self.flush_trivia_before_current();
        let pos = self.events.len();
        self.events.push(Event::StartNode {
            kind: SyntaxKind::ErrorNode,
            forward_parent: None,
        });
        Marker { pos }
    }

    fn flush_trivia_before_current(&mut self) {
        let target = self
            .sem
            .get(self.sem_pos)
            .copied()
            .unwrap_or_else(|| self.raw.len().saturating_sub(1));
        while self.raw_cursor < target {
            self.events.push(Event::Token {
                raw_idx: self.raw_cursor,
            });
            self.raw_cursor += 1;
        }
    }

    fn bump(&mut self) {
        if self.sem_pos >= self.sem.len() {
            return;
        }
        self.flush_trivia_before_current();
        let raw_idx = self.sem[self.sem_pos];
        if raw_idx >= self.raw_cursor {
            while self.raw_cursor <= raw_idx {
                self.events.push(Event::Token {
                    raw_idx: self.raw_cursor,
                });
                self.raw_cursor += 1;
            }
        }
        self.sem_pos += 1;
    }

    fn eat(&mut self, kind: SyntaxKind) -> bool {
        if self.at(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: SyntaxKind, msg: &str) -> bool {
        if self.eat(kind) {
            return true;
        }
        let span = self.current_span();
        self.diagnostics.push(
            Diagnostic::error(codes::E0104_EXPECTED_TOKEN, msg)
                .with_primary_label(span, format!("found `{}`", self.current_text_or_eof()))
                .with_concept(ConceptTag::SyntaxIndentation),
        );
        false
    }

    fn current_text_or_eof(&self) -> &str {
        match self.current() {
            SyntaxKind::Eof => "<eof>",
            SyntaxKind::Indent => "<indent>",
            SyntaxKind::Dedent => "<dedent>",
            _ => self.current_text(),
        }
    }

    fn build_green_tree(&self) -> Arc<GreenNode> {
        let mut stack: Vec<(SyntaxKind, Vec<GreenElement>)> = Vec::new();
        let mut skip_start = vec![false; self.events.len()];
        let mut idx = 0usize;
        while idx < self.events.len() {
            match &self.events[idx] {
                Event::Tombstone => {}
                Event::StartNode {
                    kind,
                    forward_parent,
                } => {
                    if skip_start[idx] {
                        idx += 1;
                        continue;
                    }
                    if *forward_parent == Some(0) || forward_parent.is_none() {
                        stack.push((*kind, Vec::new()));
                    } else {
                        // Follow forward_parent chain to push outermost parent first and mark consumed.
                        let mut kinds = vec![*kind];
                        let mut cur = idx;
                        while let Some(Event::StartNode {
                            forward_parent: Some(delta),
                            ..
                        }) = self.events.get(cur)
                        {
                            cur += *delta;
                            if cur < skip_start.len() {
                                skip_start[cur] = true;
                            }
                            if let Some(Event::StartNode { kind: pk, .. }) = self.events.get(cur) {
                                kinds.push(*pk);
                            } else {
                                break;
                            }
                        }
                        for k in kinds.into_iter().rev() {
                            stack.push((k, Vec::new()));
                        }
                    }
                }
                Event::Token { raw_idx } => {
                    let tok = &self.raw[*raw_idx];
                    let text = tok.text(self.src);
                    let green_tok = GreenElement::Token(GreenToken::new(tok.kind, text));
                    if let Some((_, children)) = stack.last_mut() {
                        children.push(green_tok);
                    }
                }
                Event::FinishNode => {
                    if let Some((kind, children)) = stack.pop() {
                        let node = GreenNode::new(kind, children);
                        if let Some((_, parent_children)) = stack.last_mut() {
                            parent_children.push(GreenElement::Node(node));
                        } else {
                            return node;
                        }
                    }
                }
            }
            idx += 1;
        }
        GreenNode::new(SyntaxKind::SourceFile, Vec::new())
    }

    // --- Grammar Rules ---

    fn parse_source_file(&mut self) {
        let m = self.start_raw();
        while !self.at(SyntaxKind::Eof) {
            let before = self.sem_pos;
            while self.eat(SyntaxKind::Dedent) || self.eat(SyntaxKind::Indent) {}
            if self.at(SyntaxKind::Eof) {
                break;
            }
            self.parse_top_level_item();
            if self.sem_pos == before && !self.at(SyntaxKind::Eof) {
                self.bump();
            }
        }
        // Flush trailing trivia and EOF token before closing SourceFile.
        while self.raw_cursor < self.raw.len() {
            self.events.push(Event::Token {
                raw_idx: self.raw_cursor,
            });
            self.raw_cursor += 1;
        }
        m.complete(self, SyntaxKind::SourceFile);
    }

    fn parse_top_level_item(&mut self) {
        let m = self.start();
        let mut is_extern = false;
        while self.at(SyntaxKind::At) {
            if self.parse_attribute().as_deref() == Some("extern") {
                is_extern = true;
            }
        }
        let _ = self.eat(SyntaxKind::PubKw);

        match self.current() {
            SyntaxKind::ImportKw => {
                self.parse_import_inner(m);
            }
            SyntaxKind::FnKw => {
                self.parse_fn_inner(m, !is_extern);
            }
            SyntaxKind::BundleKw => {
                self.parse_bundle_inner(m);
            }
            SyntaxKind::StructKw => {
                self.parse_struct_inner(m);
            }
            SyntaxKind::EnumKw => {
                self.parse_enum_inner(m);
            }
            SyntaxKind::TraitKw => {
                self.parse_trait_inner(m);
            }
            SyntaxKind::ImplKw => {
                self.parse_impl_inner(m);
            }
            SyntaxKind::LetKw | SyntaxKind::VarKw => {
                m.abandon(self);
                self.parse_let_or_var_stmt();
            }
            _ => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0104_EXPECTED_TOKEN,
                        "expected top-level declaration (`fn`, `bundle`, `struct`, `enum`, `trait`, `impl`, `import`, `let`, or `var`)",
                    )
                    .with_primary_label(span, format!("unexpected `{}`", self.current_text_or_eof()))
                    .with_concept(ConceptTag::SyntaxIndentation),
                );
                self.recover_to_top_level();
                m.complete(self, SyntaxKind::ErrorNode);
            }
        }
    }

    fn recover_to_top_level(&mut self) {
        let mut first = true;
        while !self.at(SyntaxKind::Eof) {
            if !first
                && self.has_newline_before_current()
                && matches!(
                    self.current(),
                    SyntaxKind::FnKw
                        | SyntaxKind::BundleKw
                        | SyntaxKind::StructKw
                        | SyntaxKind::EnumKw
                        | SyntaxKind::TraitKw
                        | SyntaxKind::ImplKw
                        | SyntaxKind::ImportKw
                        | SyntaxKind::PubKw
                        | SyntaxKind::At
                )
            {
                break;
            }
            first = false;
            self.bump();
        }
    }

    fn parse_attribute(&mut self) -> Option<String> {
        let m = self.start();
        self.bump(); // @
        let attr_name = self
            .at(SyntaxKind::Ident)
            .then(|| self.current_text().to_owned());
        let _ = self.expect(SyntaxKind::Ident, "expected attribute name after `@`");
        if self.at(SyntaxKind::LParen) {
            self.parse_arg_list();
        }
        m.complete(self, SyntaxKind::Attribute);
        attr_name
    }

    fn parse_import_inner(&mut self, m: Marker) {
        self.bump(); // import
        self.expect(SyntaxKind::Ident, "expected module path after `import`");
        while self.eat(SyntaxKind::Dot) {
            if self.at(SyntaxKind::LBracket) {
                self.bump();
                while !self.at(SyntaxKind::RBracket) && !self.at(SyntaxKind::Eof) {
                    let _ = self.expect(SyntaxKind::Ident, "expected imported symbol");
                    if !self.eat(SyntaxKind::Comma) {
                        break;
                    }
                }
                self.expect(SyntaxKind::RBracket, "expected `]`");
                break;
            }
            self.expect(SyntaxKind::Ident, "expected identifier after `.`");
        }
        m.complete(self, SyntaxKind::ImportDecl);
    }

    fn parse_fn_inner(&mut self, m: Marker, require_body: bool) {
        self.bump(); // fn
        self.expect(SyntaxKind::Ident, "expected function name");
        if self.at(SyntaxKind::LBracket) {
            self.parse_generic_params();
        }
        self.parse_param_list();
        if self.eat(SyntaxKind::Arrow) {
            self.parse_type_ref();
        }
        if self.eat(SyntaxKind::Colon) {
            self.parse_block();
        } else if require_body {
            self.expect(SyntaxKind::Colon, "expected `:` before function body");
        }
        m.complete(self, SyntaxKind::FnDecl);
    }

    fn parse_generic_params(&mut self) {
        let m = self.start();
        self.bump(); // [
        while !self.at(SyntaxKind::RBracket) && !self.at(SyntaxKind::Eof) {
            let gm = self.start();
            self.expect(SyntaxKind::Ident, "expected generic parameter name");
            if self.eat(SyntaxKind::Colon) {
                self.parse_type_ref();
                while self.eat(SyntaxKind::Plus) {
                    self.parse_type_ref();
                }
            }
            gm.complete(self, SyntaxKind::GenericParam);
            if !self.eat(SyntaxKind::Comma) {
                break;
            }
        }
        self.expect(
            SyntaxKind::RBracket,
            "expected `]` after generic parameters",
        );
        m.complete(self, SyntaxKind::GenericParamList);
    }

    fn parse_param_list(&mut self) {
        let m = self.start();
        self.expect(SyntaxKind::LParen, "expected `(` for parameter list");
        while !self.at(SyntaxKind::RParen) && !self.at(SyntaxKind::Eof) {
            let pm = self.start();
            self.eat_param_mode();
            self.expect(SyntaxKind::Ident, "expected parameter name");
            if self.eat(SyntaxKind::Colon) {
                self.eat_param_mode();
                self.parse_type_ref();
            }
            if self.eat(SyntaxKind::Eq) {
                self.parse_expr();
            }
            pm.complete(self, SyntaxKind::Param);
            if !self.eat(SyntaxKind::Comma) {
                break;
            }
        }
        self.expect(SyntaxKind::RParen, "expected `)` after parameter list");
        m.complete(self, SyntaxKind::ParamList);
    }

    fn eat_param_mode(&mut self) {
        if matches!(
            self.current(),
            SyntaxKind::InKw | SyntaxKind::InoutKw | SyntaxKind::TakeKw
        ) {
            let mm = self.start();
            self.bump();
            mm.complete(self, SyntaxKind::ParamMode);
        }
    }

    fn parse_bundle_inner(&mut self, m: Marker) {
        self.bump(); // bundle
        self.parse_type_ref(); // e.g., Vec[T]
        self.expect(SyntaxKind::Dot, "expected `.` before bundle method name");
        self.expect(SyntaxKind::Ident, "expected bundle method name");
        self.parse_param_list();
        self.expect(SyntaxKind::Colon, "expected `:` before bundle arms");
        if self.eat(SyntaxKind::Indent) {
            while !self.at(SyntaxKind::Dedent) && !self.at(SyntaxKind::Eof) {
                let am = self.start();
                if matches!(
                    self.current(),
                    SyntaxKind::InKw | SyntaxKind::InoutKw | SyntaxKind::TakeKw
                ) {
                    self.eat_param_mode();
                    self.expect(SyntaxKind::Arrow, "expected `->` in bundle arm");
                    self.parse_type_ref();
                    am.complete(self, SyntaxKind::BundleArm);
                } else {
                    let span = self.current_span();
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0104_EXPECTED_TOKEN,
                            "expected `in`, `inout`, or `take` arm inside `bundle`",
                        )
                        .with_primary_label(span, "expected bundle arm mode"),
                    );
                    self.bump();
                    am.complete(self, SyntaxKind::ErrorNode);
                }
            }
            let _ = self.eat(SyntaxKind::Dedent);
        }
        m.complete(self, SyntaxKind::BundleDecl);
    }

    fn parse_struct_inner(&mut self, m: Marker) {
        self.bump(); // struct
        self.expect(SyntaxKind::Ident, "expected struct name");
        if self.at(SyntaxKind::LBracket) {
            self.parse_generic_params();
        }
        self.expect(SyntaxKind::Colon, "expected `:` before struct fields");
        if self.eat(SyntaxKind::Indent) {
            while !self.at(SyntaxKind::Dedent) && !self.at(SyntaxKind::Eof) {
                let before = self.sem_pos;
                let fm = self.start();
                let _ = self.eat(SyntaxKind::PubKw);
                if self.expect(SyntaxKind::Ident, "expected field name") {
                    self.expect(SyntaxKind::Colon, "expected `:` after field name");
                    self.parse_type_ref();
                    fm.complete(self, SyntaxKind::FieldDecl);
                } else {
                    self.recover_line();
                    fm.complete(self, SyntaxKind::ErrorNode);
                }
                if self.sem_pos == before
                    && !self.at(SyntaxKind::Dedent)
                    && !self.at(SyntaxKind::Eof)
                {
                    self.bump();
                }
            }
            let _ = self.eat(SyntaxKind::Dedent);
        }
        m.complete(self, SyntaxKind::StructDecl);
    }

    fn parse_enum_inner(&mut self, m: Marker) {
        self.bump(); // enum
        self.expect(SyntaxKind::Ident, "expected enum name");
        if self.at(SyntaxKind::LBracket) {
            self.parse_generic_params();
        }
        self.expect(SyntaxKind::Colon, "expected `:` before enum variants");
        if self.eat(SyntaxKind::Indent) {
            while !self.at(SyntaxKind::Dedent) && !self.at(SyntaxKind::Eof) {
                let before = self.sem_pos;
                let vm = self.start();
                if self.expect(SyntaxKind::Ident, "expected enum variant name") {
                    if self.eat(SyntaxKind::LParen) {
                        while !self.at(SyntaxKind::RParen) && !self.at(SyntaxKind::Eof) {
                            if self.at(SyntaxKind::Ident) && self.nth(1) == SyntaxKind::Colon {
                                self.bump();
                                self.bump();
                            }
                            self.parse_type_ref();
                            if !self.eat(SyntaxKind::Comma) {
                                break;
                            }
                        }
                        self.expect(SyntaxKind::RParen, "expected `)`");
                    }
                    vm.complete(self, SyntaxKind::EnumVariant);
                } else {
                    self.recover_line();
                    vm.complete(self, SyntaxKind::ErrorNode);
                }
                if self.sem_pos == before
                    && !self.at(SyntaxKind::Dedent)
                    && !self.at(SyntaxKind::Eof)
                {
                    self.bump();
                }
            }
            let _ = self.eat(SyntaxKind::Dedent);
        }
        m.complete(self, SyntaxKind::EnumDecl);
    }

    fn parse_trait_inner(&mut self, m: Marker) {
        self.bump(); // trait
        self.expect(SyntaxKind::Ident, "expected trait name");
        if self.at(SyntaxKind::LBracket) {
            self.parse_generic_params();
        }
        self.expect(SyntaxKind::Colon, "expected `:` before trait body");
        if self.eat(SyntaxKind::Indent) {
            while !self.at(SyntaxKind::Dedent) && !self.at(SyntaxKind::Eof) {
                let before = self.sem_pos;
                let fm = self.start();
                while self.at(SyntaxKind::At) {
                    self.parse_attribute();
                }
                if self.at(SyntaxKind::FnKw) {
                    self.parse_fn_inner(fm, false);
                } else {
                    self.recover_line();
                    fm.complete(self, SyntaxKind::ErrorNode);
                }
                if self.sem_pos == before
                    && !self.at(SyntaxKind::Dedent)
                    && !self.at(SyntaxKind::Eof)
                {
                    self.bump();
                }
            }
            let _ = self.eat(SyntaxKind::Dedent);
        }
        m.complete(self, SyntaxKind::TraitDecl);
    }

    fn parse_impl_inner(&mut self, m: Marker) {
        self.bump(); // impl
        if self.at(SyntaxKind::LBracket) {
            self.parse_generic_params();
        }
        self.parse_type_ref();
        if self.eat(SyntaxKind::ForKw) {
            self.parse_type_ref();
        }
        self.expect(SyntaxKind::Colon, "expected `:` before impl body");
        if self.eat(SyntaxKind::Indent) {
            while !self.at(SyntaxKind::Dedent) && !self.at(SyntaxKind::Eof) {
                let before = self.sem_pos;
                let fm = self.start();
                while self.at(SyntaxKind::At) {
                    self.parse_attribute();
                }
                let _ = self.eat(SyntaxKind::PubKw);
                if self.at(SyntaxKind::FnKw) {
                    self.parse_fn_inner(fm, true);
                } else if self.at(SyntaxKind::BundleKw) {
                    self.parse_bundle_inner(fm);
                } else {
                    self.recover_line();
                    fm.complete(self, SyntaxKind::ErrorNode);
                }
                if self.sem_pos == before
                    && !self.at(SyntaxKind::Dedent)
                    && !self.at(SyntaxKind::Eof)
                {
                    self.bump();
                }
            }
            let _ = self.eat(SyntaxKind::Dedent);
        }
        m.complete(self, SyntaxKind::ImplBlock);
    }

    fn parse_block(&mut self) {
        let m = self.start();
        if self.eat(SyntaxKind::Indent) {
            while !self.at(SyntaxKind::Dedent) && !self.at(SyntaxKind::Eof) {
                let before = self.sem_pos;
                self.parse_stmt();
                if self.sem_pos == before
                    && !self.at(SyntaxKind::Dedent)
                    && !self.at(SyntaxKind::Eof)
                {
                    self.bump();
                }
            }
            // Complete Block BEFORE eating Dedent so trailing comments/blank lines
            // stay outside the block at enclosing scope.
            m.complete(self, SyntaxKind::Block);
            let _ = self.eat(SyntaxKind::Dedent);
        } else {
            // Single-line suite after `:`
            self.parse_stmt();
            m.complete(self, SyntaxKind::Block);
        }
    }

    fn parse_stmt(&mut self) {
        match self.current() {
            SyntaxKind::LetKw | SyntaxKind::VarKw => self.parse_let_or_var_stmt(),
            SyntaxKind::WithKw => self.parse_with_stmt(),
            SyntaxKind::DeferKw => self.parse_defer_stmt(),
            SyntaxKind::ReturnKw => self.parse_return_stmt(),
            SyntaxKind::BreakKw => {
                let m = self.start();
                self.bump();
                m.complete(self, SyntaxKind::BreakStmt);
            }
            SyntaxKind::ContinueKw => {
                let m = self.start();
                self.bump();
                m.complete(self, SyntaxKind::ContinueStmt);
            }
            SyntaxKind::ForKw => self.parse_for_stmt(),
            SyntaxKind::WhileKw => self.parse_while_stmt(),
            SyntaxKind::IfKw => {
                let m = self.start();
                self.parse_if_expr();
                m.complete(self, SyntaxKind::ExprStmt);
            }
            SyntaxKind::MatchKw => {
                let m = self.start();
                self.parse_match_expr();
                m.complete(self, SyntaxKind::ExprStmt);
            }
            _ => self.parse_expr_or_assign_stmt(),
        }
    }

    fn parse_let_or_var_stmt(&mut self) {
        let m = self.start();
        let kind = if self.at(SyntaxKind::LetKw) {
            SyntaxKind::LetStmt
        } else {
            SyntaxKind::VarStmt
        };
        self.bump();
        self.parse_pattern();
        if self.eat(SyntaxKind::Colon) {
            self.parse_type_ref();
        }
        self.expect(SyntaxKind::Eq, "expected `=` in binding");
        self.parse_expr();
        m.complete(self, kind);
    }

    fn parse_with_stmt(&mut self) {
        let m = self.start();
        self.bump(); // with
        self.parse_pattern();
        self.expect(SyntaxKind::Eq, "expected `=` in `with` binding");
        self.parse_expr();
        self.expect(SyntaxKind::Colon, "expected `:` before `with` block");
        self.parse_block();
        m.complete(self, SyntaxKind::WithStmt);
    }

    fn parse_defer_stmt(&mut self) {
        let m = self.start();
        self.bump(); // defer
        self.parse_expr();
        m.complete(self, SyntaxKind::DeferStmt);
    }

    fn parse_return_stmt(&mut self) {
        let m = self.start();
        self.bump(); // return
        if !self.has_newline_before_current()
            && !matches!(
                self.current(),
                SyntaxKind::Dedent | SyntaxKind::RParen | SyntaxKind::Eof
            )
        {
            self.parse_expr();
        }
        m.complete(self, SyntaxKind::ReturnStmt);
    }

    fn parse_for_stmt(&mut self) {
        let m = self.start();
        self.bump(); // for
        self.parse_pattern();
        self.expect(SyntaxKind::InKw, "expected `in` in `for` loop");
        self.parse_expr();
        self.expect(SyntaxKind::Colon, "expected `:` before loop body");
        self.parse_block();
        m.complete(self, SyntaxKind::ForStmt);
    }

    fn parse_while_stmt(&mut self) {
        let m = self.start();
        self.bump(); // while
        self.parse_expr();
        self.expect(SyntaxKind::Colon, "expected `:` before loop body");
        self.parse_block();
        m.complete(self, SyntaxKind::WhileStmt);
    }

    fn parse_expr_or_assign_stmt(&mut self) {
        let m = self.start();
        let before = self.sem_pos;
        self.parse_expr();
        if self.sem_pos == before {
            // Nothing parsed in expression position; advance one bad token to avoid infinite loop.
            let span = self.current_span();
            self.diagnostics.push(
                Diagnostic::error(
                    codes::E0104_EXPECTED_TOKEN,
                    format!(
                        "unexpected token `{}` in statement",
                        self.current_text_or_eof()
                    ),
                )
                .with_primary_label(span, "expected statement or expression"),
            );
            self.recover_line();
            m.complete(self, SyntaxKind::ErrorNode);
            return;
        }
        if matches!(
            self.current(),
            SyntaxKind::Eq
                | SyntaxKind::PlusEq
                | SyntaxKind::MinusEq
                | SyntaxKind::StarEq
                | SyntaxKind::SlashEq
        ) {
            self.bump();
            self.parse_expr();
            m.complete(self, SyntaxKind::AssignStmt);
        } else {
            m.complete(self, SyntaxKind::ExprStmt);
        }
    }

    fn recover_line(&mut self) {
        let mut first = true;
        while !self.at(SyntaxKind::Eof) && !self.at(SyntaxKind::Dedent) {
            if !first && self.has_newline_before_current() {
                break;
            }
            first = false;
            self.bump();
        }
    }

    // --- Expressions ---

    fn parse_expr(&mut self) -> Option<CompletedMarker> {
        self.parse_expr_bp(0)
    }

    fn parse_expr_bp(&mut self, min_bp: u8) -> Option<CompletedMarker> {
        let mut lhs = self.parse_prefix_or_atom()?;

        loop {
            // Do not cross newline into a postfix or infix op unless inside brackets/parens on explicit continuation,
            // except note inside multi-line closures statements end at newline.
            if self.has_newline_before_current() {
                break;
            }

            // Postfix operators
            match self.current() {
                SyntaxKind::LParen => {
                    let m = lhs.precede(self);
                    self.parse_arg_list();
                    lhs = m.complete(self, SyntaxKind::CallExpr);
                    continue;
                }
                SyntaxKind::Dot => {
                    let m = lhs.precede(self);
                    self.bump(); // .
                    self.expect(SyntaxKind::Ident, "expected field or method name after `.`");
                    lhs = m.complete(self, SyntaxKind::FieldExpr);
                    continue;
                }
                SyntaxKind::LBracket => {
                    let m = lhs.precede(self);
                    self.bump(); // [
                    while !self.at(SyntaxKind::RBracket) && !self.at(SyntaxKind::Eof) {
                        self.parse_expr();
                        if !self.eat(SyntaxKind::Comma) {
                            break;
                        }
                    }
                    self.expect(SyntaxKind::RBracket, "expected `]`");
                    lhs = m.complete(self, SyntaxKind::IndexExpr);
                    continue;
                }
                SyntaxKind::Question => {
                    let m = lhs.precede(self);
                    self.bump();
                    lhs = m.complete(self, SyntaxKind::TryExpr);
                    continue;
                }
                SyntaxKind::DotDot | SyntaxKind::DotDotEq if min_bp <= 3 => {
                    let m = lhs.precede(self);
                    self.bump();
                    if self.can_start_expr() && !self.has_newline_before_current() {
                        self.parse_expr_bp(4);
                    }
                    lhs = m.complete(self, SyntaxKind::RangeExpr);
                    continue;
                }
                _ => {}
            }

            let Some((l_bp, r_bp)) = infix_binding_power(self.current()) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            let m = lhs.precede(self);
            self.bump(); // operator
            self.parse_expr_bp(r_bp);
            lhs = m.complete(self, SyntaxKind::BinaryExpr);
        }

        Some(lhs)
    }

    fn can_start_expr(&self) -> bool {
        matches!(
            self.current(),
            SyntaxKind::Ident
                | SyntaxKind::IntLit
                | SyntaxKind::FloatLit
                | SyntaxKind::StringLit
                | SyntaxKind::TrueKw
                | SyntaxKind::FalseKw
                | SyntaxKind::LParen
                | SyntaxKind::LBracket
                | SyntaxKind::Minus
                | SyntaxKind::Bang
                | SyntaxKind::NotKw
                | SyntaxKind::TakeKw
                | SyntaxKind::Pipe
                | SyntaxKind::PipePipe
                | SyntaxKind::DotDot
                | SyntaxKind::DotDotEq
                | SyntaxKind::IfKw
                | SyntaxKind::MatchKw
        )
    }

    fn parse_prefix_or_atom(&mut self) -> Option<CompletedMarker> {
        match self.current() {
            SyntaxKind::IntLit
            | SyntaxKind::FloatLit
            | SyntaxKind::StringLit
            | SyntaxKind::TrueKw
            | SyntaxKind::FalseKw => {
                let m = self.start();
                self.bump();
                Some(m.complete(self, SyntaxKind::LiteralExpr))
            }
            SyntaxKind::Ident => {
                let m = self.start();
                self.bump();
                Some(m.complete(self, SyntaxKind::PathExpr))
            }
            SyntaxKind::Minus | SyntaxKind::Bang | SyntaxKind::NotKw | SyntaxKind::TakeKw => {
                let m = self.start();
                self.bump();
                self.parse_expr_bp(11);
                Some(m.complete(self, SyntaxKind::PrefixExpr))
            }
            SyntaxKind::DotDot | SyntaxKind::DotDotEq => {
                let m = self.start();
                self.bump();
                if self.can_start_expr() && !self.has_newline_before_current() {
                    self.parse_expr_bp(4);
                }
                Some(m.complete(self, SyntaxKind::RangeExpr))
            }
            SyntaxKind::Pipe | SyntaxKind::PipePipe => Some(self.parse_closure_expr()),
            SyntaxKind::IfKw => Some(self.parse_if_expr()),
            SyntaxKind::MatchKw => Some(self.parse_match_expr()),
            SyntaxKind::LParen => {
                let m = self.start();
                self.bump(); // (
                if self.eat(SyntaxKind::RParen) {
                    return Some(m.complete(self, SyntaxKind::TupleExpr));
                }
                self.parse_expr();
                if self.eat(SyntaxKind::Comma) {
                    while !self.at(SyntaxKind::RParen) && !self.at(SyntaxKind::Eof) {
                        self.parse_expr();
                        if !self.eat(SyntaxKind::Comma) {
                            break;
                        }
                    }
                    self.expect(SyntaxKind::RParen, "expected `)`");
                    Some(m.complete(self, SyntaxKind::TupleExpr))
                } else {
                    self.expect(SyntaxKind::RParen, "expected `)`");
                    Some(m.complete(self, SyntaxKind::ParenExpr))
                }
            }
            SyntaxKind::LBracket => {
                let m = self.start();
                self.bump(); // [
                while !self.at(SyntaxKind::RBracket) && !self.at(SyntaxKind::Eof) {
                    self.parse_expr();
                    if !self.eat(SyntaxKind::Comma) {
                        break;
                    }
                }
                self.expect(SyntaxKind::RBracket, "expected `]`");
                Some(m.complete(self, SyntaxKind::ListExpr))
            }
            _ => None,
        }
    }

    fn parse_arg_list(&mut self) {
        let m = self.start();
        self.bump(); // (
        while !self.at(SyntaxKind::RParen) && !self.at(SyntaxKind::Eof) {
            let am = self.start();
            if self.at(SyntaxKind::Ident) && self.nth(1) == SyntaxKind::Colon {
                self.bump(); // named label
                self.bump(); // :
            }
            if self.at(SyntaxKind::InoutKw) {
                self.bump(); // optional explicit call-site `inout` marker
            }
            self.parse_expr();
            am.complete(self, SyntaxKind::Arg);
            if !self.eat(SyntaxKind::Comma) {
                break;
            }
        }
        self.expect(SyntaxKind::RParen, "expected `)` after arguments");
        m.complete(self, SyntaxKind::ArgList);
    }

    fn parse_closure_expr(&mut self) -> CompletedMarker {
        let m = self.start();
        let pm = self.start();
        if self.eat(SyntaxKind::PipePipe) {
            // empty param list `||`
        } else {
            self.bump(); // |
            while !self.at(SyntaxKind::Pipe) && !self.at(SyntaxKind::Eof) {
                let param = self.start();
                self.eat_param_mode();
                self.expect(SyntaxKind::Ident, "expected closure parameter name");
                if self.eat(SyntaxKind::Colon) {
                    self.eat_param_mode();
                    self.parse_type_ref();
                }
                param.complete(self, SyntaxKind::Param);
                if !self.eat(SyntaxKind::Comma) {
                    break;
                }
            }
            self.expect(SyntaxKind::Pipe, "expected `|` closing closure parameters");
        }
        pm.complete(self, SyntaxKind::ClosureParamList);

        let has_nl = self.has_newline_before_current();
        let bm = self.start_raw();
        if self.at(SyntaxKind::Indent) {
            self.parse_block();
        } else if has_nl {
            // Multi-line closure body inside enclosing `(...)` / `[...]`: parse statements until delimiter.
            while !matches!(
                self.current(),
                SyntaxKind::RParen
                    | SyntaxKind::Comma
                    | SyntaxKind::RBracket
                    | SyntaxKind::RBrace
                    | SyntaxKind::Dedent
                    | SyntaxKind::Eof
            ) {
                let before = self.sem_pos;
                self.parse_stmt();
                if self.sem_pos == before {
                    self.bump();
                }
            }
        } else {
            self.parse_expr();
        }
        bm.complete(self, SyntaxKind::ClosureBody);
        m.complete(self, SyntaxKind::ClosureExpr)
    }

    fn parse_if_expr(&mut self) -> CompletedMarker {
        let m = self.start();
        self.bump(); // if
        self.parse_expr();
        self.expect(SyntaxKind::Colon, "expected `:` after `if` condition");
        self.parse_block();
        while self.at(SyntaxKind::ElifKw) {
            let em = self.start();
            self.bump();
            self.parse_expr();
            self.expect(SyntaxKind::Colon, "expected `:` after `elif` condition");
            self.parse_block();
            em.complete(self, SyntaxKind::ElifBranch);
        }
        if self.at(SyntaxKind::ElseKw) {
            let em = self.start();
            self.bump();
            self.expect(SyntaxKind::Colon, "expected `:` after `else`");
            self.parse_block();
            em.complete(self, SyntaxKind::ElseBranch);
        }
        m.complete(self, SyntaxKind::IfExpr)
    }

    fn parse_match_expr(&mut self) -> CompletedMarker {
        let m = self.start();
        self.bump(); // match
        self.parse_expr();
        self.expect(SyntaxKind::Colon, "expected `:` before `match` arms");
        if self.eat(SyntaxKind::Indent) {
            while !self.at(SyntaxKind::Dedent) && !self.at(SyntaxKind::Eof) {
                let before = self.sem_pos;
                let am = self.start();
                self.parse_pattern();
                self.expect(SyntaxKind::FatArrow, "expected `=>` after match pattern");
                if self.at(SyntaxKind::Indent) {
                    self.parse_block();
                } else {
                    self.parse_expr();
                }
                if self.sem_pos == before
                    && !self.at(SyntaxKind::Dedent)
                    && !self.at(SyntaxKind::Eof)
                {
                    self.recover_line();
                    am.complete(self, SyntaxKind::ErrorNode);
                } else {
                    am.complete(self, SyntaxKind::MatchArm);
                }
            }
            let _ = self.eat(SyntaxKind::Dedent);
        }
        m.complete(self, SyntaxKind::MatchExpr)
    }

    // --- Types & Patterns ---

    fn parse_type_ref(&mut self) {
        let m = self.start();
        match self.current() {
            SyntaxKind::InKw | SyntaxKind::InoutKw | SyntaxKind::TakeKw => {
                let mm = self.start();
                self.bump();
                mm.complete(self, SyntaxKind::ParamMode);
                self.parse_type_ref();
                m.complete(self, SyntaxKind::ModeType);
            }
            SyntaxKind::DynKw => {
                self.bump();
                self.parse_type_ref();
                m.complete(self, SyntaxKind::DynTraitType);
            }
            SyntaxKind::EscKw | SyntaxKind::FnKw => {
                let _ = self.eat(SyntaxKind::EscKw);
                self.expect(SyntaxKind::FnKw, "expected `fn` in function type");
                self.expect(SyntaxKind::LParen, "expected `(` in function type");
                while !self.at(SyntaxKind::RParen) && !self.at(SyntaxKind::Eof) {
                    self.parse_type_ref();
                    if !self.eat(SyntaxKind::Comma) {
                        break;
                    }
                }
                self.expect(SyntaxKind::RParen, "expected `)` in function type");
                if self.eat(SyntaxKind::Arrow) {
                    self.parse_type_ref();
                }
                m.complete(self, SyntaxKind::FnType);
            }
            SyntaxKind::LParen => {
                self.bump();
                while !self.at(SyntaxKind::RParen) && !self.at(SyntaxKind::Eof) {
                    self.parse_type_ref();
                    if !self.eat(SyntaxKind::Comma) {
                        break;
                    }
                }
                self.expect(SyntaxKind::RParen, "expected `)` in tuple/unit type");
                m.complete(self, SyntaxKind::TupleType);
            }
            SyntaxKind::Ident => {
                self.bump();
                while self.eat(SyntaxKind::Dot) {
                    self.expect(SyntaxKind::Ident, "expected type path segment");
                }
                if self.at(SyntaxKind::LBracket) {
                    let gm = self.start();
                    self.bump();
                    while !self.at(SyntaxKind::RBracket) && !self.at(SyntaxKind::Eof) {
                        self.parse_type_ref();
                        if !self.eat(SyntaxKind::Comma) {
                            break;
                        }
                    }
                    self.expect(SyntaxKind::RBracket, "expected `]` in type arguments");
                    gm.complete(self, SyntaxKind::GenericArgList);
                }
                m.complete(self, SyntaxKind::NamedType);
            }
            _ => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(codes::E0104_EXPECTED_TOKEN, "expected type annotation")
                        .with_primary_label(
                            span,
                            format!("found `{}`", self.current_text_or_eof()),
                        ),
                );
                m.complete(self, SyntaxKind::ErrorNode);
            }
        }
    }

    fn parse_pattern(&mut self) {
        let m = self.start();
        match self.current() {
            SyntaxKind::Ident => {
                self.bump();
                if self.eat(SyntaxKind::LParen) {
                    while !self.at(SyntaxKind::RParen) && !self.at(SyntaxKind::Eof) {
                        self.parse_pattern();
                        if !self.eat(SyntaxKind::Comma) {
                            break;
                        }
                    }
                    self.expect(SyntaxKind::RParen, "expected `)` in constructor pattern");
                }
                m.complete(self, SyntaxKind::Pattern);
            }
            SyntaxKind::LParen => {
                self.bump();
                while !self.at(SyntaxKind::RParen) && !self.at(SyntaxKind::Eof) {
                    self.parse_pattern();
                    if !self.eat(SyntaxKind::Comma) {
                        break;
                    }
                }
                self.expect(SyntaxKind::RParen, "expected `)` in tuple pattern");
                m.complete(self, SyntaxKind::Pattern);
            }
            SyntaxKind::IntLit
            | SyntaxKind::StringLit
            | SyntaxKind::TrueKw
            | SyntaxKind::FalseKw => {
                self.bump();
                if matches!(self.current(), SyntaxKind::DotDot | SyntaxKind::DotDotEq) {
                    self.bump();
                    self.parse_pattern();
                }
                m.complete(self, SyntaxKind::Pattern);
            }
            _ => {
                let span = self.current_span();
                self.diagnostics.push(
                    Diagnostic::error(codes::E0104_EXPECTED_TOKEN, "expected pattern")
                        .with_primary_label(
                            span,
                            format!("found `{}`", self.current_text_or_eof()),
                        ),
                );
                m.complete(self, SyntaxKind::ErrorNode);
            }
        }
    }
}

fn infix_binding_power(kind: SyntaxKind) -> Option<(u8, u8)> {
    Some(match kind {
        SyntaxKind::OrKw => (1, 2),
        SyntaxKind::AndKw => (3, 4),
        SyntaxKind::EqEq
        | SyntaxKind::BangEq
        | SyntaxKind::Lt
        | SyntaxKind::LtEq
        | SyntaxKind::Gt
        | SyntaxKind::GtEq => (5, 6),
        SyntaxKind::Plus | SyntaxKind::Minus => (7, 8),
        SyntaxKind::Star | SyntaxKind::Slash | SyntaxKind::Percent => (9, 10),
        _ => return None,
    })
}
