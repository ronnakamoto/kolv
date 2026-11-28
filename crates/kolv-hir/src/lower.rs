//! Lossless CST -> HIR lowering and lexical name resolution.

use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_span::Span;
use kolv_syntax::{PassMode, SyntaxElement, SyntaxKind, SyntaxNode, SyntaxToken};
use rustc_hash::FxHashMap;

use crate::acyclic_adt::check_acyclic_structs;
use crate::bundle::validate_bundles;
use crate::hir::{
    AssignOp, BinaryOp, BundleId, CallArg, ClosureParam, EnumId, ExprId, ExprKind, FnId, HirBundle,
    HirBundleArm, HirEnum, HirEnumVariant, HirExpr, HirFn, HirGenericParam, HirImpl, HirImport,
    HirModule, HirParam, HirPat, HirStmt, HirStruct, HirStructField, HirTopBinding, HirTrait,
    ImplId, Literal, LocalId, LocalInfo, MatchArm, PatId, PatKind, StmtId, StmtKind, StructId,
    TraitId, TypeExpr, UnaryOp,
};

pub(crate) struct LowerOutput {
    pub module: HirModule,
    pub diagnostics: Vec<Diagnostic>,
}

pub(crate) fn lower_cst(root: &SyntaxNode) -> LowerOutput {
    let mut ctx = LowerCtx {
        module: HirModule {
            imports: Vec::new(),
            structs: Vec::new(),
            enums: Vec::new(),
            traits: Vec::new(),
            impls: Vec::new(),
            bundles: Vec::new(),
            functions: Vec::new(),
            top_bindings: Vec::new(),
            locals: Vec::new(),
            exprs: Vec::new(),
            stmts: Vec::new(),
            pats: Vec::new(),
        },
        scopes: vec![FxHashMap::default()],
        diagnostics: Vec::new(),
    };

    ctx.lower_source_file(root);
    let _ = validate_bundles(&ctx.module, &mut ctx.diagnostics);
    check_acyclic_structs(&ctx.module, &mut ctx.diagnostics);

    LowerOutput {
        module: ctx.module,
        diagnostics: ctx.diagnostics,
    }
}

struct LowerCtx {
    module: HirModule,
    scopes: Vec<FxHashMap<String, LocalId>>,
    diagnostics: Vec<Diagnostic>,
}

impl LowerCtx {
    fn push_scope(&mut self) {
        self.scopes.push(FxHashMap::default());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn bind_local(
        &mut self,
        name: String,
        is_mut: bool,
        is_param: bool,
        param_mode: Option<PassMode>,
        decl_kw_span: Option<Span>,
        span: Span,
    ) -> LocalId {
        let id = LocalId(self.module.locals.len() as u32);
        self.module.locals.push(LocalInfo {
            id,
            name: name.clone(),
            is_mut,
            is_param,
            param_mode,
            decl_kw_span,
            span,
        });
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, id);
        }
        id
    }

    fn lookup_local(&self, name: &str) -> Option<LocalId> {
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.get(name) {
                return Some(id);
            }
        }
        None
    }

    fn alloc_expr(&mut self, kind: ExprKind, span: Span) -> ExprId {
        let id = ExprId(self.module.exprs.len() as u32);
        self.module.exprs.push(HirExpr { id, kind, span });
        id
    }

    fn alloc_stmt(&mut self, kind: StmtKind, span: Span) -> StmtId {
        let id = StmtId(self.module.stmts.len() as u32);
        self.module.stmts.push(HirStmt { id, kind, span });
        id
    }

    fn alloc_pat(&mut self, kind: PatKind, span: Span) -> PatId {
        let id = PatId(self.module.pats.len() as u32);
        self.module.pats.push(HirPat { id, kind, span });
        id
    }

    fn lower_first_expr(&mut self, node: &SyntaxNode, fallback_span: Span) -> ExprId {
        match node.children().into_iter().find(|c| is_expr_node(c.kind())) {
            Some(e) => self.lower_expr(&e),
            None => self.alloc_expr(ExprKind::Error, fallback_span),
        }
    }

    fn lower_opt_expr(&mut self, opt: Option<&SyntaxNode>, fallback_span: Span) -> ExprId {
        match opt {
            Some(e) => self.lower_expr(e),
            None => self.alloc_expr(ExprKind::Error, fallback_span),
        }
    }

    fn lower_opt_pat(
        &mut self,
        node: &SyntaxNode,
        is_mut: bool,
        decl_kw_span: Option<Span>,
        fallback_span: Span,
    ) -> PatId {
        match find_child(node, SyntaxKind::Pattern) {
            Some(p) => self.lower_pat(&p, is_mut, decl_kw_span),
            None => self.alloc_pat(PatKind::Error, fallback_span),
        }
    }

    fn lower_source_file(&mut self, root: &SyntaxNode) {
        for child in root.children() {
            match child.kind() {
                SyntaxKind::ImportDecl => {
                    let imp = lower_import(&child);
                    self.module.imports.push(imp);
                }
                SyntaxKind::StructDecl => {
                    let st = self.lower_struct(&child);
                    self.module.structs.push(st);
                }
                SyntaxKind::EnumDecl => {
                    let en = self.lower_enum(&child);
                    self.module.enums.push(en);
                }
                SyntaxKind::TraitDecl => {
                    let tr = self.lower_trait(&child);
                    self.module.traits.push(tr);
                }
                SyntaxKind::ImplBlock => {
                    let _ = self.lower_impl(&child);
                }
                SyntaxKind::BundleDecl => {
                    let bd = self.lower_bundle(&child);
                    self.module.bundles.push(bd);
                }
                SyntaxKind::FnDecl => {
                    let _ = self.lower_fn(&child, false, true);
                }
                SyntaxKind::LetStmt | SyntaxKind::VarStmt => {
                    let is_mut = child.kind() == SyntaxKind::VarStmt;
                    let (pat, ty, init) = self.lower_let_parts(&child);
                    let local = match self.module.pat(pat).kind {
                        PatKind::Bind { local, .. } => local,
                        _ => self.bind_local(
                            "_top".to_owned(),
                            is_mut,
                            false,
                            None,
                            None,
                            child.span(),
                        ),
                    };
                    self.module.top_bindings.push(HirTopBinding {
                        local,
                        pat,
                        is_mut,
                        ty,
                        init,
                        span: child.span(),
                    });
                }
                _ => {}
            }
        }
    }

    fn lower_generic_params(node: &SyntaxNode) -> Vec<HirGenericParam> {
        let Some(glist) = find_child(node, SyntaxKind::GenericParamList) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for gp in glist.children() {
            if gp.kind() != SyntaxKind::GenericParam {
                continue;
            }
            let name = first_ident(&gp).map_or_else(|| "T".to_owned(), |t| t.text().to_owned());
            let bounds = gp
                .children()
                .into_iter()
                .filter(|c| is_type_node(c.kind()))
                .filter_map(|c| match lower_type_ref(&c) {
                    TypeExpr::Named { mut path, .. } => path.pop(),
                    _ => None,
                })
                .collect();
            out.push(HirGenericParam {
                name,
                bounds,
                span: gp.span(),
            });
        }
        out
    }

    fn lower_struct(&mut self, node: &SyntaxNode) -> HirStruct {
        let id = StructId(self.module.structs.len() as u32);
        let name = first_ident(node).map_or_else(|| "<struct>".to_owned(), |t| t.text().to_owned());
        let is_pub = has_token(node, SyntaxKind::PubKw);
        let mut is_repr_c = false;
        if let Some(repr_attr) = find_attr(node, "repr") {
            if extract_attr_ident_arg(&repr_attr).as_deref() == Some("C") {
                is_repr_c = true;
            } else {
                self.diagnostics.push(
                    Diagnostic::error(
                        codes::E0231_NON_POD_REPR_C,
                        format!("unsupported `@repr` layout on struct `{name}`; only `@repr(C)` is supported"),
                    )
                    .with_primary_label(repr_attr.span(), "expected `@repr(C)`")
                    .with_concept(ConceptTag::TypeBoundary),
                );
            }
        }
        let generic_params = Self::lower_generic_params(node);

        let mut fields = Vec::new();
        for child in node.children() {
            if child.kind() != SyntaxKind::FieldDecl {
                continue;
            }
            let fname = first_ident(&child).map_or_else(|| "_".to_owned(), |t| t.text().to_owned());
            let fpub = has_token(&child, SyntaxKind::PubKw);
            let fty = find_type_child(&child)
                .map_or_else(|| TypeExpr::Error(child.span()), |t| lower_type_ref(&t));
            fields.push(HirStructField {
                name: fname,
                is_pub: fpub,
                ty: fty,
                span: child.span(),
            });
        }

        HirStruct {
            id,
            name,
            is_pub,
            is_repr_c,
            generic_params,
            fields,
            span: node.span(),
        }
    }

    fn lower_enum(&mut self, node: &SyntaxNode) -> HirEnum {
        let id = EnumId(self.module.enums.len() as u32);
        let name = first_ident(node).map_or_else(|| "<enum>".to_owned(), |t| t.text().to_owned());
        let is_pub = has_token(node, SyntaxKind::PubKw);
        let generic_params = Self::lower_generic_params(node);

        let mut variants = Vec::new();
        for child in node.children() {
            if child.kind() != SyntaxKind::EnumVariant {
                continue;
            }
            let vname = first_ident(&child).map_or_else(|| "_".to_owned(), |t| t.text().to_owned());
            let fields = child
                .children()
                .into_iter()
                .filter(|c| is_type_node(c.kind()))
                .map(|t| lower_type_ref(&t))
                .collect();
            variants.push(HirEnumVariant {
                name: vname,
                fields,
                span: child.span(),
            });
        }

        HirEnum {
            id,
            name,
            is_pub,
            generic_params,
            variants,
            span: node.span(),
        }
    }

    fn lower_trait(&mut self, node: &SyntaxNode) -> HirTrait {
        let id = TraitId(self.module.traits.len() as u32);
        let name = first_ident(node).map_or_else(|| "<trait>".to_owned(), |t| t.text().to_owned());
        let is_pub = has_token(node, SyntaxKind::PubKw);
        let generic_params = Self::lower_generic_params(node);
        let mut methods = Vec::new();
        for child in node.children() {
            if child.kind() == SyntaxKind::FnDecl {
                let fid = self.lower_fn(&child, true, false);
                methods.push(fid);
            }
        }
        HirTrait {
            id,
            name,
            is_pub,
            generic_params,
            methods,
            span: node.span(),
        }
    }

    fn lower_impl(&mut self, node: &SyntaxNode) -> ImplId {
        let id = ImplId(self.module.impls.len() as u32);
        let generic_params = Self::lower_generic_params(node);
        let type_nodes: Vec<SyntaxNode> = node
            .children()
            .into_iter()
            .filter(|c| is_type_node(c.kind()))
            .collect();
        let (trait_ty, self_ty) = match type_nodes.as_slice() {
            [t, s, ..] => (Some(lower_type_ref(t)), lower_type_ref(s)),
            [s] => (None, lower_type_ref(s)),
            [] => (None, TypeExpr::Error(node.span())),
        };
        let mut methods = Vec::new();
        for child in node.children() {
            if child.kind() == SyntaxKind::FnDecl {
                let fid = self.lower_fn(&child, true, true);
                methods.push(fid);
            } else if child.kind() == SyntaxKind::BundleDecl {
                let bd = self.lower_bundle(&child);
                self.module.bundles.push(bd);
            }
        }
        let im = HirImpl {
            id,
            generic_params,
            trait_ty,
            self_ty,
            methods,
            span: node.span(),
        };
        self.module.impls.push(im);
        id
    }

    fn lower_bundle(&mut self, node: &SyntaxNode) -> HirBundle {
        let id = BundleId(self.module.bundles.len() as u32);
        let target_ty = find_type_child(node)
            .map_or_else(|| TypeExpr::Error(node.span()), |t| lower_type_ref(&t));
        let method_name =
            first_ident(node).map_or_else(|| "<bundle>".to_owned(), |t| t.text().to_owned());

        self.push_scope();
        let params = self.lower_param_list(node, true);
        self.pop_scope();

        let mut arms = Vec::new();
        for child in node.children() {
            if child.kind() != SyntaxKind::BundleArm {
                continue;
            }
            let mode = extract_param_mode(&child).unwrap_or(PassMode::In);
            let ret_ty = find_type_child(&child)
                .map_or_else(|| TypeExpr::Error(child.span()), |t| lower_type_ref(&t));
            arms.push(HirBundleArm {
                mode,
                ret_ty,
                span: child.span(),
            });
        }

        HirBundle {
            id,
            target_ty,
            method_name,
            params,
            arms,
            span: node.span(),
        }
    }

    fn lower_fn(&mut self, node: &SyntaxNode, allow_self: bool, enforce_boundary: bool) -> FnId {
        let id = FnId(self.module.functions.len() as u32);
        let name = first_ident(node).map_or_else(|| "<fn>".to_owned(), |t| t.text().to_owned());
        let is_pub = has_token(node, SyntaxKind::PubKw);
        let is_fip = has_attr(node, "fip");
        let is_test = has_attr(node, "test");
        let is_py_export = has_attr(node, "py_export");
        let extern_symbol = find_attr(node, "extern")
            .map(|attr| extract_attr_string_arg(&attr).unwrap_or_else(|| name.clone()));
        let export_symbol = find_attr(node, "export")
            .map(|attr| extract_attr_string_arg(&attr).unwrap_or_else(|| name.clone()));
        let generic_params = Self::lower_generic_params(node);

        self.push_scope();
        let params = self.lower_param_list(node, allow_self);
        if enforce_boundary {
            for p in &params {
                if p.ty.is_none() && !(allow_self && p.name == "self") {
                    self.diagnostics.push(
                        Diagnostic::error(
                            codes::E0201_MISSING_BOUNDARY_TYPE,
                            format!(
                                "function `{name}` parameter `{}` requires an explicit type annotation",
                                p.name
                            ),
                        )
                        .with_primary_label(p.span, "missing `: Type` annotation at function boundary")
                        .with_note("function signatures are enforced at module boundaries for O(module) typechecking")
                        .with_help("annotate function parameters explicitly with `name: Type`")
                        .with_concept(ConceptTag::TypeBoundary)
                        .with_fixit(FixIt {
                            title: format!("add explicit type annotation to `{}`", p.name),
                            edits: vec![TextEdit {
                                span: Span::empty(p.span.file, p.span.end.0),
                                replacement: ": Int".to_owned(),
                            }],
                            applicability: Applicability::HasPlaceholders,
                        }),
                    );
                }
            }
        }
        let ret_ty = find_type_child(node).map(|t| lower_type_ref(&t));
        let body = find_child(node, SyntaxKind::Block).map(|blk| self.lower_block(&blk));
        self.pop_scope();

        if extern_symbol.is_some() && body.is_some() {
            self.diagnostics.push(
                Diagnostic::error(
                    codes::E0230_INVALID_FFI_TYPE,
                    format!("`@extern` function `{name}` cannot have a Kolv body"),
                )
                .with_primary_label(node.span(), "remove body from `@extern` declaration")
                .with_concept(ConceptTag::TypeBoundary),
            );
        }

        self.module.functions.push(HirFn {
            id,
            name,
            is_pub,
            is_fip,
            is_test,
            is_py_export,
            extern_symbol,
            export_symbol,
            generic_params,
            params,
            ret_ty,
            body,
            span: node.span(),
        });
        id
    }

    fn lower_param_list(&mut self, parent: &SyntaxNode, _allow_self: bool) -> Vec<HirParam> {
        let Some(plist) = find_child(parent, SyntaxKind::ParamList) else {
            return Vec::new();
        };
        let mut params = Vec::new();
        for child in plist.children() {
            if child.kind() != SyntaxKind::Param {
                continue;
            }
            let pname = first_ident(&child).map_or_else(|| "_".to_owned(), |t| t.text().to_owned());
            let mode = extract_param_mode(&child).unwrap_or(PassMode::In);
            let ty = find_type_child(&child).map(|t| lower_type_ref(&t));
            let default_val = child
                .children()
                .into_iter()
                .find(|c| is_expr_node(c.kind()))
                .map(|e| self.lower_expr(&e));
            let kw_span = find_child(&child, SyntaxKind::ParamMode)
                .map(|m| m.span())
                .or_else(|| {
                    find_type_child(&child).map(|t| Span::empty(t.span().file, t.span().start.0))
                });
            let is_mut = mode == PassMode::Inout || mode == PassMode::Take;
            let local = self.bind_local(
                pname.clone(),
                is_mut,
                true,
                Some(mode),
                kw_span,
                child.span(),
            );
            params.push(HirParam {
                local,
                name: pname,
                mode,
                ty,
                default_val,
                span: child.span(),
            });
        }
        params
    }

    fn lower_block(&mut self, block: &SyntaxNode) -> Vec<StmtId> {
        self.push_scope();
        let mut stmts = Vec::new();
        for child in block.children() {
            stmts.push(self.lower_stmt(&child));
        }
        self.pop_scope();
        stmts
    }

    fn lower_stmt(&mut self, node: &SyntaxNode) -> StmtId {
        let span = node.span();
        match node.kind() {
            SyntaxKind::LetStmt | SyntaxKind::VarStmt => {
                let is_mut = node.kind() == SyntaxKind::VarStmt;
                let (pat, ty, init) = self.lower_let_parts(node);
                self.alloc_stmt(
                    StmtKind::Let {
                        pat,
                        is_mut,
                        ty,
                        init,
                    },
                    span,
                )
            }
            SyntaxKind::WithStmt => {
                let pat = self.lower_opt_pat(node, false, None, span);
                let init = self.lower_first_expr(node, span);
                let body =
                    find_child(node, SyntaxKind::Block).map_or_default(|b| self.lower_block(&b));
                self.alloc_stmt(StmtKind::With { pat, init, body }, span)
            }
            SyntaxKind::DeferStmt => {
                let expr = self.lower_first_expr(node, span);
                self.alloc_stmt(StmtKind::Defer { expr }, span)
            }
            SyntaxKind::ReturnStmt => {
                let expr = node
                    .children()
                    .into_iter()
                    .find(|c| is_expr_node(c.kind()))
                    .map(|e| self.lower_expr(&e));
                self.alloc_stmt(StmtKind::Return { expr }, span)
            }
            SyntaxKind::BreakStmt => self.alloc_stmt(StmtKind::Break, span),
            SyntaxKind::ContinueStmt => self.alloc_stmt(StmtKind::Continue, span),
            SyntaxKind::ForStmt => {
                self.push_scope();
                let pat = self.lower_opt_pat(node, false, None, span);
                let iter = self.lower_first_expr(node, span);
                let body =
                    find_child(node, SyntaxKind::Block).map_or_default(|b| self.lower_block(&b));
                self.pop_scope();
                self.alloc_stmt(StmtKind::For { pat, iter, body }, span)
            }
            SyntaxKind::WhileStmt => {
                let cond = self.lower_first_expr(node, span);
                let body =
                    find_child(node, SyntaxKind::Block).map_or_default(|b| self.lower_block(&b));
                self.alloc_stmt(StmtKind::While { cond, body }, span)
            }
            SyntaxKind::AssignStmt => {
                let exprs: Vec<SyntaxNode> = node
                    .children()
                    .into_iter()
                    .filter(|c| is_expr_node(c.kind()))
                    .collect();
                let target = self.lower_opt_expr(exprs.first(), span);
                let value = self.lower_opt_expr(exprs.get(1), span);
                let op = node
                    .tokens()
                    .into_iter()
                    .find_map(|t| match t.kind() {
                        SyntaxKind::Eq => Some(AssignOp::Assign),
                        SyntaxKind::PlusEq => Some(AssignOp::AddAssign),
                        SyntaxKind::MinusEq => Some(AssignOp::SubAssign),
                        SyntaxKind::StarEq => Some(AssignOp::MulAssign),
                        SyntaxKind::SlashEq => Some(AssignOp::DivAssign),
                        _ => None,
                    })
                    .unwrap_or(AssignOp::Assign);
                self.alloc_stmt(StmtKind::Assign { op, target, value }, span)
            }
            SyntaxKind::ExprStmt => {
                let expr = self.lower_first_expr(node, span);
                self.alloc_stmt(StmtKind::Expr { expr }, span)
            }
            _ => {
                let expr = self.alloc_expr(ExprKind::Error, span);
                self.alloc_stmt(StmtKind::Expr { expr }, span)
            }
        }
    }

    fn lower_let_parts(&mut self, node: &SyntaxNode) -> (PatId, Option<TypeExpr>, ExprId) {
        let is_mut = node.kind() == SyntaxKind::VarStmt;
        let kw_span = find_token_span(node, SyntaxKind::LetKw)
            .or_else(|| find_token_span(node, SyntaxKind::VarKw));
        let span = node.span();
        // Lower init before binding pattern so RHS cannot reference itself prematurely.
        let init = self.lower_first_expr(node, span);
        let ty = find_type_child(node).map(|t| lower_type_ref(&t));
        let pat = self.lower_opt_pat(node, is_mut, kw_span, span);
        (pat, ty, init)
    }

    fn lower_expr(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span();
        match node.kind() {
            SyntaxKind::LiteralExpr => self.lower_literal_expr(node, span),
            SyntaxKind::PathExpr => {
                let name =
                    first_ident(node).map_or_else(|| "_".to_owned(), |t| t.text().to_owned());
                let local = self.lookup_local(&name);
                self.alloc_expr(ExprKind::Path { name, local }, span)
            }
            SyntaxKind::PrefixExpr => {
                let op = node
                    .tokens()
                    .into_iter()
                    .find_map(|t| match t.kind() {
                        SyntaxKind::Minus => Some(UnaryOp::Neg),
                        SyntaxKind::Bang | SyntaxKind::NotKw => Some(UnaryOp::Not),
                        SyntaxKind::TakeKw => Some(UnaryOp::Take),
                        _ => None,
                    })
                    .unwrap_or(UnaryOp::Neg);
                let expr = self.lower_first_expr(node, span);
                self.alloc_expr(ExprKind::Unary { op, expr }, span)
            }
            SyntaxKind::BinaryExpr => self.lower_binary_expr(node, span),
            SyntaxKind::RangeExpr => self.lower_range_expr(node, span),
            SyntaxKind::CallExpr => self.lower_call_expr(node, span),
            SyntaxKind::FieldExpr => {
                let base = self.lower_first_expr(node, span);
                let name =
                    first_ident(node).map_or_else(|| "_".to_owned(), |t| t.text().to_owned());
                self.alloc_expr(ExprKind::Field { base, name }, span)
            }
            SyntaxKind::IndexExpr => self.lower_index_expr(node, span),
            SyntaxKind::TryExpr => {
                let inner = self.lower_first_expr(node, span);
                self.alloc_expr(ExprKind::Try(inner), span)
            }
            SyntaxKind::ParenExpr => self.lower_first_expr(node, span),
            SyntaxKind::TupleExpr | SyntaxKind::ListExpr => {
                let elems = node
                    .children()
                    .into_iter()
                    .filter(|c| is_expr_node(c.kind()))
                    .map(|e| self.lower_expr(&e))
                    .collect();
                let kind = if node.kind() == SyntaxKind::TupleExpr {
                    ExprKind::Tuple(elems)
                } else {
                    ExprKind::List(elems)
                };
                self.alloc_expr(kind, span)
            }
            SyntaxKind::ClosureExpr => self.lower_closure_expr(node, span),
            SyntaxKind::IfExpr => self.lower_if_expr(node, span),
            SyntaxKind::MatchExpr => self.lower_match_expr(node, span),
            _ => self.alloc_expr(ExprKind::Error, span),
        }
    }

    fn lower_literal_expr(&mut self, node: &SyntaxNode, span: Span) -> ExprId {
        let tok = node.tokens().into_iter().next();
        let (lit, raw) = match tok {
            Some(t) => match t.kind() {
                SyntaxKind::IntLit => {
                    let clean = t.text().replace('_', "");
                    let val = parse_int_literal(&clean).unwrap_or(0);
                    (Literal::Int(val), t.text().to_owned())
                }
                SyntaxKind::FloatLit => {
                    let clean = t.text().replace('_', "");
                    let val = clean.parse::<f64>().unwrap_or(0.0);
                    (Literal::FloatBits(val.to_bits()), t.text().to_owned())
                }
                SyntaxKind::TrueKw => (Literal::Bool(true), "true".to_owned()),
                SyntaxKind::FalseKw => (Literal::Bool(false), "false".to_owned()),
                SyntaxKind::StringLit => (Literal::Str, t.text().to_owned()),
                _ => (Literal::Int(0), t.text().to_owned()),
            },
            None => (Literal::Int(0), String::new()),
        };
        self.alloc_expr(ExprKind::Literal { lit, raw }, span)
    }

    fn lower_binary_expr(&mut self, node: &SyntaxNode, span: Span) -> ExprId {
        let exprs: Vec<SyntaxNode> = node
            .children()
            .into_iter()
            .filter(|c| is_expr_node(c.kind()))
            .collect();
        let lhs = self.lower_opt_expr(exprs.first(), span);
        let rhs = self.lower_opt_expr(exprs.get(1), span);
        let op = node
            .tokens()
            .into_iter()
            .find_map(|t| match t.kind() {
                SyntaxKind::Plus => Some(BinaryOp::Add),
                SyntaxKind::Minus => Some(BinaryOp::Sub),
                SyntaxKind::Star => Some(BinaryOp::Mul),
                SyntaxKind::Slash => Some(BinaryOp::Div),
                SyntaxKind::Percent => Some(BinaryOp::Rem),
                SyntaxKind::EqEq => Some(BinaryOp::Eq),
                SyntaxKind::BangEq => Some(BinaryOp::Ne),
                SyntaxKind::Lt => Some(BinaryOp::Lt),
                SyntaxKind::LtEq => Some(BinaryOp::Le),
                SyntaxKind::Gt => Some(BinaryOp::Gt),
                SyntaxKind::GtEq => Some(BinaryOp::Ge),
                SyntaxKind::AndKw => Some(BinaryOp::And),
                SyntaxKind::OrKw => Some(BinaryOp::Or),
                _ => None,
            })
            .unwrap_or(BinaryOp::Add);
        self.alloc_expr(ExprKind::Binary { op, lhs, rhs }, span)
    }

    fn lower_range_expr(&mut self, node: &SyntaxNode, span: Span) -> ExprId {
        let mut start = None;
        let mut end = None;
        let mut inclusive = false;
        let mut seen_op = false;
        for el in node.children_with_tokens() {
            match el {
                SyntaxElement::Token(t)
                    if matches!(t.kind(), SyntaxKind::DotDot | SyntaxKind::DotDotEq) =>
                {
                    inclusive = t.kind() == SyntaxKind::DotDotEq;
                    seen_op = true;
                }
                SyntaxElement::Node(n) if is_expr_node(n.kind()) => {
                    let eid = self.lower_expr(&n);
                    if seen_op {
                        end = Some(eid);
                    } else {
                        start = Some(eid);
                    }
                }
                _ => {}
            }
        }
        self.alloc_expr(
            ExprKind::Range {
                start,
                end,
                inclusive,
            },
            span,
        )
    }

    fn lower_call_expr(&mut self, node: &SyntaxNode, span: Span) -> ExprId {
        let callee = self.lower_first_expr(node, span);
        let mut args = Vec::new();
        if let Some(alist) = find_child(node, SyntaxKind::ArgList) {
            for arg_node in alist.children() {
                if arg_node.kind() != SyntaxKind::Arg {
                    continue;
                }
                let has_colon = has_token(&arg_node, SyntaxKind::Colon);
                let label = if has_colon {
                    first_ident(&arg_node).map(|t| t.text().to_owned())
                } else {
                    None
                };
                let expr = self.lower_first_expr(&arg_node, arg_node.span());
                let explicit_inout = has_token(&arg_node, SyntaxKind::InoutKw);
                args.push(CallArg {
                    label,
                    explicit_inout,
                    expr,
                    span: arg_node.span(),
                });
            }
        }
        self.alloc_expr(ExprKind::Call { callee, args }, span)
    }

    fn lower_index_expr(&mut self, node: &SyntaxNode, span: Span) -> ExprId {
        let mut exprs: Vec<SyntaxNode> = node
            .children()
            .into_iter()
            .filter(|c| is_expr_node(c.kind()))
            .collect();
        let base = if exprs.is_empty() {
            self.alloc_expr(ExprKind::Error, span)
        } else {
            let first = exprs.remove(0);
            self.lower_expr(&first)
        };
        let args = exprs.iter().map(|e| self.lower_expr(e)).collect();
        self.alloc_expr(ExprKind::Index { base, args }, span)
    }

    fn lower_closure_expr(&mut self, node: &SyntaxNode, span: Span) -> ExprId {
        self.push_scope();
        let mut params = Vec::new();
        if let Some(plist) = find_child(node, SyntaxKind::ClosureParamList) {
            for pnode in plist.children() {
                if pnode.kind() != SyntaxKind::Param {
                    continue;
                }
                let pname =
                    first_ident(&pnode).map_or_else(|| "_".to_owned(), |t| t.text().to_owned());
                let mode = extract_param_mode(&pnode).unwrap_or(PassMode::In);
                let ty = find_type_child(&pnode).map(|t| lower_type_ref(&t));
                let kw_span = find_child(&pnode, SyntaxKind::ParamMode)
                    .map(|m| m.span())
                    .or_else(|| {
                        find_type_child(&pnode)
                            .map(|t| Span::empty(t.span().file, t.span().start.0))
                    });
                let is_mut = mode == PassMode::Inout || mode == PassMode::Take;
                let local = self.bind_local(
                    pname.clone(),
                    is_mut,
                    true,
                    Some(mode),
                    kw_span,
                    pnode.span(),
                );
                params.push(ClosureParam {
                    local,
                    name: pname,
                    mode,
                    ty,
                    span: pnode.span(),
                });
            }
        }
        let mut body_stmts = Vec::new();
        let mut body_expr = None;
        if let Some(bnode) = find_child(node, SyntaxKind::ClosureBody) {
            if let Some(blk) = find_child(&bnode, SyntaxKind::Block) {
                body_stmts = self.lower_block(&blk);
            } else {
                for child in bnode.children() {
                    if is_expr_node(child.kind()) {
                        body_expr = Some(self.lower_expr(&child));
                    } else {
                        body_stmts.push(self.lower_stmt(&child));
                    }
                }
            }
        }
        self.pop_scope();
        self.alloc_expr(
            ExprKind::Closure {
                params,
                body_stmts,
                body_expr,
            },
            span,
        )
    }

    fn lower_if_expr(&mut self, node: &SyntaxNode, span: Span) -> ExprId {
        let cond = self.lower_first_expr(node, span);
        let then_stmts =
            find_child(node, SyntaxKind::Block).map_or_default(|b| self.lower_block(&b));
        let mut elifs = Vec::new();
        for eb in node.children() {
            if eb.kind() != SyntaxKind::ElifBranch {
                continue;
            }
            let ec = self.lower_first_expr(&eb, eb.span());
            let eblk = find_child(&eb, SyntaxKind::Block).map_or_default(|b| self.lower_block(&b));
            elifs.push((ec, eblk));
        }
        let else_stmts = find_child(node, SyntaxKind::ElseBranch)
            .and_then(|eb| find_child(&eb, SyntaxKind::Block))
            .map(|b| self.lower_block(&b));
        self.alloc_expr(
            ExprKind::If {
                cond,
                then_stmts,
                elifs,
                else_stmts,
            },
            span,
        )
    }

    fn lower_match_expr(&mut self, node: &SyntaxNode, span: Span) -> ExprId {
        let scrutinee = self.lower_first_expr(node, span);
        let mut arms = Vec::new();
        for arm in node.children() {
            if arm.kind() != SyntaxKind::MatchArm {
                continue;
            }
            self.push_scope();
            let pat = self.lower_opt_pat(&arm, false, None, arm.span());
            let mut body_stmts = Vec::new();
            let mut body_expr = None;
            if let Some(blk) = find_child(&arm, SyntaxKind::Block) {
                body_stmts = self.lower_block(&blk);
            } else if let Some(expr) = arm.children().into_iter().find(|c| is_expr_node(c.kind())) {
                body_expr = Some(self.lower_expr(&expr));
            }
            self.pop_scope();
            arms.push(MatchArm {
                pat,
                body_stmts,
                body_expr,
                span: arm.span(),
            });
        }
        self.alloc_expr(ExprKind::Match { scrutinee, arms }, span)
    }

    fn lower_pat(&mut self, node: &SyntaxNode, is_mut: bool, decl_kw_span: Option<Span>) -> PatId {
        let span = node.span();
        let child_pats: Vec<SyntaxNode> = node
            .children()
            .into_iter()
            .filter(|c| c.kind() == SyntaxKind::Pattern)
            .collect();

        if has_token(node, SyntaxKind::DotDot) || has_token(node, SyntaxKind::DotDotEq) {
            let inclusive = has_token(node, SyntaxKind::DotDotEq);
            let start = token_literal(node).unwrap_or(Literal::Int(0));
            let end = child_pats
                .first()
                .and_then(token_literal)
                .unwrap_or(Literal::Int(0));
            return self.alloc_pat(
                PatKind::Range {
                    start,
                    end,
                    inclusive,
                },
                span,
            );
        }

        if let Some(tok) = first_ident(node) {
            let name = tok.text().to_owned();
            if name == "_" {
                return self.alloc_pat(PatKind::Wildcard, span);
            }
            let has_parens = has_token(node, SyntaxKind::LParen);
            let is_ctor = has_parens
                || matches!(name.as_str(), "None" | "Some" | "Ok" | "Err")
                || name.chars().next().is_some_and(char::is_uppercase);
            if is_ctor {
                let args = child_pats
                    .iter()
                    .map(|cp| self.lower_pat(cp, is_mut, None))
                    .collect();
                return self.alloc_pat(PatKind::Constructor { name, args }, span);
            }
            let local = self.bind_local(name.clone(), is_mut, false, None, decl_kw_span, span);
            return self.alloc_pat(PatKind::Bind { name, local }, span);
        }

        if has_token(node, SyntaxKind::LParen) {
            let elems = child_pats
                .iter()
                .map(|cp| self.lower_pat(cp, is_mut, None))
                .collect();
            return self.alloc_pat(PatKind::Tuple(elems), span);
        }

        if let Some(lit) = token_literal(node) {
            return self.alloc_pat(PatKind::Literal(lit), span);
        }

        self.alloc_pat(PatKind::Error, span)
    }
}

fn lower_import(node: &SyntaxNode) -> HirImport {
    let mut path = Vec::new();
    let mut items = Vec::new();
    let mut in_brackets = false;
    for el in node.children_with_tokens() {
        if let Some(tok) = el.as_token() {
            match tok.kind() {
                SyntaxKind::LBracket => in_brackets = true,
                SyntaxKind::RBracket => in_brackets = false,
                SyntaxKind::Ident => {
                    if in_brackets {
                        items.push(tok.text().to_owned());
                    } else {
                        path.push(tok.text().to_owned());
                    }
                }
                _ => {}
            }
        }
    }
    HirImport {
        path,
        items,
        span: node.span(),
    }
}

fn lower_type_ref(node: &SyntaxNode) -> TypeExpr {
    let span = node.span();
    match node.kind() {
        SyntaxKind::ModeType => {
            let mode = extract_param_mode(node).unwrap_or(PassMode::In);
            let inner =
                find_type_child(node).map_or_else(|| TypeExpr::Error(span), |t| lower_type_ref(&t));
            TypeExpr::Mode {
                mode,
                inner: Box::new(inner),
                span,
            }
        }
        SyntaxKind::DynTraitType => {
            let name = find_type_child(node)
                .and_then(|t| first_ident(&t).map(|id| id.text().to_owned()))
                .unwrap_or_else(|| "<trait>".to_owned());
            TypeExpr::DynTrait { name, span }
        }
        SyntaxKind::FnType => {
            let is_esc = has_token(node, SyntaxKind::EscKw);
            let mut types: Vec<TypeExpr> = node
                .children()
                .into_iter()
                .filter(|c| is_type_node(c.kind()))
                .map(|t| lower_type_ref(&t))
                .collect();
            let ret = if has_token(node, SyntaxKind::Arrow) && !types.is_empty() {
                types.pop().unwrap_or(TypeExpr::Unit(span))
            } else {
                TypeExpr::Unit(span)
            };
            let params = types
                .into_iter()
                .map(|t| match t {
                    TypeExpr::Mode { mode, inner, .. } => (mode, *inner),
                    other => (PassMode::In, other),
                })
                .collect();
            TypeExpr::Fn {
                params,
                ret: Box::new(ret),
                is_esc,
                span,
            }
        }
        SyntaxKind::TupleType => {
            let elems: Vec<TypeExpr> = node
                .children()
                .into_iter()
                .filter(|c| is_type_node(c.kind()))
                .map(|t| lower_type_ref(&t))
                .collect();
            if elems.is_empty() {
                TypeExpr::Unit(span)
            } else {
                TypeExpr::Tuple { elems, span }
            }
        }
        SyntaxKind::NamedType => {
            let path: Vec<String> = node
                .tokens()
                .into_iter()
                .filter(|t| t.kind() == SyntaxKind::Ident)
                .map(|t| t.text().to_owned())
                .collect();
            let args = find_child(node, SyntaxKind::GenericArgList).map_or_default(|gl| {
                gl.children()
                    .into_iter()
                    .filter(|c| is_type_node(c.kind()))
                    .map(|t| lower_type_ref(&t))
                    .collect()
            });
            TypeExpr::Named { path, args, span }
        }
        _ => TypeExpr::Error(span),
    }
}

fn find_child(node: &SyntaxNode, kind: SyntaxKind) -> Option<SyntaxNode> {
    node.children().into_iter().find(|c| c.kind() == kind)
}

fn find_type_child(node: &SyntaxNode) -> Option<SyntaxNode> {
    node.children().into_iter().find(|c| is_type_node(c.kind()))
}

fn first_ident(node: &SyntaxNode) -> Option<SyntaxToken> {
    node.tokens()
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
}

fn has_token(node: &SyntaxNode, kind: SyntaxKind) -> bool {
    node.tokens().into_iter().any(|t| t.kind() == kind)
}

fn find_token_span(node: &SyntaxNode, kind: SyntaxKind) -> Option<Span> {
    node.tokens()
        .into_iter()
        .find(|t| t.kind() == kind)
        .map(|t| t.span())
}

fn find_attr(node: &SyntaxNode, attr_name: &str) -> Option<SyntaxNode> {
    node.children().into_iter().find(|c| {
        c.kind() == SyntaxKind::Attribute && first_ident(c).is_some_and(|t| t.text() == attr_name)
    })
}

fn has_attr(node: &SyntaxNode, attr_name: &str) -> bool {
    find_attr(node, attr_name).is_some()
}

fn extract_attr_string_arg(attr: &SyntaxNode) -> Option<String> {
    let arg_list = find_child(attr, SyntaxKind::ArgList)?;
    for arg in arg_list.children() {
        for expr in arg.children() {
            if let Some(tok) = expr
                .tokens()
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::StringLit)
            {
                let raw = tok.text();
                let inner = raw
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .unwrap_or(raw);
                return Some(inner.to_owned());
            }
        }
    }
    None
}

fn extract_attr_ident_arg(attr: &SyntaxNode) -> Option<String> {
    let arg_list = find_child(attr, SyntaxKind::ArgList)?;
    for arg in arg_list.children() {
        for expr in arg.children() {
            if let Some(tok) = first_ident(&expr) {
                return Some(tok.text().to_owned());
            }
        }
    }
    None
}

fn extract_param_mode(node: &SyntaxNode) -> Option<PassMode> {
    let pm = find_child(node, SyntaxKind::ParamMode)?;
    pm.tokens().into_iter().find_map(|t| match t.kind() {
        SyntaxKind::InKw => Some(PassMode::In),
        SyntaxKind::InoutKw => Some(PassMode::Inout),
        SyntaxKind::TakeKw => Some(PassMode::Take),
        _ => None,
    })
}

fn token_literal(node: &SyntaxNode) -> Option<Literal> {
    node.tokens().into_iter().find_map(|t| match t.kind() {
        SyntaxKind::IntLit => parse_int_literal(&t.text().replace('_', "")).map(Literal::Int),
        SyntaxKind::TrueKw => Some(Literal::Bool(true)),
        SyntaxKind::FalseKw => Some(Literal::Bool(false)),
        SyntaxKind::StringLit => Some(Literal::Str),
        _ => None,
    })
}

fn parse_int_literal(clean: &str) -> Option<i64> {
    if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = clean
        .strip_prefix("0b")
        .or_else(|| clean.strip_prefix("0B"))
    {
        i64::from_str_radix(bin, 2).ok()
    } else if let Some(oct) = clean
        .strip_prefix("0o")
        .or_else(|| clean.strip_prefix("0O"))
    {
        i64::from_str_radix(oct, 8).ok()
    } else {
        clean.parse::<i64>().ok()
    }
}

const fn is_type_node(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::NamedType
            | SyntaxKind::TupleType
            | SyntaxKind::FnType
            | SyntaxKind::DynTraitType
            | SyntaxKind::ModeType
            | SyntaxKind::ErrorNode
    )
}

const fn is_expr_node(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::LiteralExpr
            | SyntaxKind::PathExpr
            | SyntaxKind::PrefixExpr
            | SyntaxKind::BinaryExpr
            | SyntaxKind::RangeExpr
            | SyntaxKind::CallExpr
            | SyntaxKind::FieldExpr
            | SyntaxKind::IndexExpr
            | SyntaxKind::TryExpr
            | SyntaxKind::ParenExpr
            | SyntaxKind::TupleExpr
            | SyntaxKind::ListExpr
            | SyntaxKind::ClosureExpr
            | SyntaxKind::IfExpr
            | SyntaxKind::MatchExpr
    )
}
