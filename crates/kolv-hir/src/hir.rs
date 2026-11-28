//! Arena-allocated High-Level Intermediate Representation (HIR) for Kolv.

use kolv_span::Span;
use kolv_syntax::PassMode;

macro_rules! arena_id {
    ($name:ident) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);
    };
}

arena_id!(FnId);
arena_id!(StructId);
arena_id!(EnumId);
arena_id!(TraitId);
arena_id!(BundleId);
arena_id!(ImplId);
arena_id!(LocalId);
arena_id!(ExprId);
arena_id!(StmtId);
arena_id!(PatId);

/// Syntactic type expression lowered into HIR prior to full type resolution.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TypeExpr {
    Named {
        path: Vec<String>,
        args: Vec<TypeExpr>,
        span: Span,
    },
    Tuple {
        elems: Vec<TypeExpr>,
        span: Span,
    },
    Fn {
        params: Vec<(PassMode, TypeExpr)>,
        ret: Box<TypeExpr>,
        is_esc: bool,
        span: Span,
    },
    DynTrait {
        name: String,
        span: Span,
    },
    Mode {
        mode: PassMode,
        inner: Box<TypeExpr>,
        span: Span,
    },
    Unit(Span),
    Error(Span),
}

impl TypeExpr {
    pub const fn span(&self) -> Span {
        match self {
            Self::Named { span, .. }
            | Self::Tuple { span, .. }
            | Self::Fn { span, .. }
            | Self::DynTrait { span, .. }
            | Self::Mode { span, .. }
            | Self::Unit(span)
            | Self::Error(span) => *span,
        }
    }
}

/// Generic parameter declaration `[T: Bound1 + Bound2]`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirGenericParam {
    pub name: String,
    pub bounds: Vec<String>,
    pub span: Span,
}

/// Top-level `import` path.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirImport {
    pub path: Vec<String>,
    pub items: Vec<String>,
    pub span: Span,
}

/// One resolved local variable, parameter, or closure capture binding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LocalInfo {
    pub id: LocalId,
    pub name: String,
    pub is_mut: bool,
    pub is_param: bool,
    pub param_mode: Option<PassMode>,
    pub decl_kw_span: Option<Span>,
    pub span: Span,
}

/// Function parameter in HIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirParam {
    pub local: LocalId,
    pub name: String,
    pub mode: PassMode,
    pub ty: Option<TypeExpr>,
    pub default_val: Option<ExprId>,
    pub span: Span,
}

impl std::hash::Hash for HirParam {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.local.hash(state);
        self.name.hash(state);
        self.mode.hash(state);
        self.ty.hash(state);
        self.span.hash(state);
        if let Some(dv) = self.default_val {
            dv.hash(state);
        }
    }
}

/// Top-level or trait/impl function declaration.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirFn {
    pub id: FnId,
    pub name: String,
    pub is_pub: bool,
    pub is_fip: bool,
    pub is_test: bool,
    pub is_py_export: bool,
    pub extern_symbol: Option<String>,
    pub export_symbol: Option<String>,
    pub generic_params: Vec<HirGenericParam>,
    pub params: Vec<HirParam>,
    pub ret_ty: Option<TypeExpr>,
    pub body: Option<Vec<StmtId>>,
    pub span: Span,
}

/// One arm of a Hylo-style Method Bundle (`in -> ...`, `inout -> ...`, `take -> ...`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirBundleArm {
    pub mode: PassMode,
    pub ret_ty: TypeExpr,
    pub span: Span,
}

/// Method bundle grouping access-mode variants under one logical identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirBundle {
    pub id: BundleId,
    pub target_ty: TypeExpr,
    pub method_name: String,
    pub params: Vec<HirParam>,
    pub arms: Vec<HirBundleArm>,
    pub span: Span,
}

/// Value-semantic struct declaration.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirStructField {
    pub name: String,
    pub is_pub: bool,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirStruct {
    pub id: StructId,
    pub name: String,
    pub is_pub: bool,
    pub is_repr_c: bool,
    pub generic_params: Vec<HirGenericParam>,
    pub fields: Vec<HirStructField>,
    pub span: Span,
}

impl std::hash::Hash for HirStruct {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        self.name.hash(state);
        self.is_pub.hash(state);
        self.generic_params.hash(state);
        self.fields.hash(state);
        self.span.hash(state);
        if self.is_repr_c {
            true.hash(state);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirEnumVariant {
    pub name: String,
    pub fields: Vec<TypeExpr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirEnum {
    pub id: EnumId,
    pub name: String,
    pub is_pub: bool,
    pub generic_params: Vec<HirGenericParam>,
    pub variants: Vec<HirEnumVariant>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirTrait {
    pub id: TraitId,
    pub name: String,
    pub is_pub: bool,
    pub generic_params: Vec<HirGenericParam>,
    pub methods: Vec<FnId>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirImpl {
    pub id: ImplId,
    pub generic_params: Vec<HirGenericParam>,
    pub trait_ty: Option<TypeExpr>,
    pub self_ty: TypeExpr,
    pub methods: Vec<FnId>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirTopBinding {
    pub local: LocalId,
    pub pat: PatId,
    pub is_mut: bool,
    pub ty: Option<TypeExpr>,
    pub init: ExprId,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Literal {
    Int(i64),
    FloatBits(u64),
    Bool(bool),
    Str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Not,
    Take,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CallArg {
    pub label: Option<String>,
    pub explicit_inout: bool,
    pub expr: ExprId,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ClosureParam {
    pub local: LocalId,
    pub name: String,
    pub mode: PassMode,
    pub ty: Option<TypeExpr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MatchArm {
    pub pat: PatId,
    pub body_stmts: Vec<StmtId>,
    pub body_expr: Option<ExprId>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirExpr {
    pub id: ExprId,
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExprKind {
    Literal {
        lit: Literal,
        raw: String,
    },
    Path {
        name: String,
        local: Option<LocalId>,
    },
    Unary {
        op: UnaryOp,
        expr: ExprId,
    },
    Binary {
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    },
    Range {
        start: Option<ExprId>,
        end: Option<ExprId>,
        inclusive: bool,
    },
    Call {
        callee: ExprId,
        args: Vec<CallArg>,
    },
    Field {
        base: ExprId,
        name: String,
    },
    Index {
        base: ExprId,
        args: Vec<ExprId>,
    },
    Try(ExprId),
    Tuple(Vec<ExprId>),
    List(Vec<ExprId>),
    Closure {
        params: Vec<ClosureParam>,
        body_stmts: Vec<StmtId>,
        body_expr: Option<ExprId>,
    },
    If {
        cond: ExprId,
        then_stmts: Vec<StmtId>,
        elifs: Vec<(ExprId, Vec<StmtId>)>,
        else_stmts: Option<Vec<StmtId>>,
    },
    Match {
        scrutinee: ExprId,
        arms: Vec<MatchArm>,
    },
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirStmt {
    pub id: StmtId,
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum StmtKind {
    Let {
        pat: PatId,
        is_mut: bool,
        ty: Option<TypeExpr>,
        init: ExprId,
    },
    With {
        pat: PatId,
        init: ExprId,
        body: Vec<StmtId>,
    },
    Defer {
        expr: ExprId,
    },
    Return {
        expr: Option<ExprId>,
    },
    Break,
    Continue,
    For {
        pat: PatId,
        iter: ExprId,
        body: Vec<StmtId>,
    },
    While {
        cond: ExprId,
        body: Vec<StmtId>,
    },
    Assign {
        op: AssignOp,
        target: ExprId,
        value: ExprId,
    },
    Expr {
        expr: ExprId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirPat {
    pub id: PatId,
    pub kind: PatKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PatKind {
    Wildcard,
    Bind {
        name: String,
        local: LocalId,
    },
    Constructor {
        name: String,
        args: Vec<PatId>,
    },
    Tuple(Vec<PatId>),
    Literal(Literal),
    Range {
        start: Literal,
        end: Literal,
        inclusive: bool,
    },
    Error,
}

/// Body-stripped exported module signature for `O(module)` separate compilation and Salsa cutoff.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModuleInterface {
    pub imports: Vec<HirImport>,
    pub structs: Vec<HirStruct>,
    pub enums: Vec<HirEnum>,
    pub traits: Vec<(HirTrait, Vec<FnSigSummary>)>,
    pub bundles: Vec<HirBundle>,
    pub functions: Vec<FnSigSummary>,
    pub top_bindings: Vec<(String, Option<TypeExpr>)>,
}

/// Exported signature of one function (body excluded for early-cutoff memoization).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnSigSummary {
    pub name: String,
    pub is_pub: bool,
    pub is_fip: bool,
    pub extern_symbol: Option<String>,
    pub export_symbol: Option<String>,
    pub generic_params: Vec<HirGenericParam>,
    pub params: Vec<(String, PassMode, Option<TypeExpr>)>,
    pub required_params: usize,
    pub ret_ty: Option<TypeExpr>,
    pub span: Span,
}

impl std::hash::Hash for FnSigSummary {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.name.hash(state);
        self.is_pub.hash(state);
        self.is_fip.hash(state);
        self.generic_params.hash(state);
        self.params.hash(state);
        self.ret_ty.hash(state);
        self.span.hash(state);
        if self.extern_symbol.is_some() {
            self.extern_symbol.hash(state);
        }
        if self.export_symbol.is_some() {
            self.export_symbol.hash(state);
        }
        if self.required_params != self.params.len() {
            self.required_params.hash(state);
        }
    }
}

/// Complete arena-indexed HIR module lowered from one source file.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirModule {
    pub imports: Vec<HirImport>,
    pub structs: Vec<HirStruct>,
    pub enums: Vec<HirEnum>,
    pub traits: Vec<HirTrait>,
    pub impls: Vec<HirImpl>,
    pub bundles: Vec<HirBundle>,
    pub functions: Vec<HirFn>,
    pub top_bindings: Vec<HirTopBinding>,
    pub locals: Vec<LocalInfo>,
    pub exprs: Vec<HirExpr>,
    pub stmts: Vec<HirStmt>,
    pub pats: Vec<HirPat>,
}

impl HirModule {
    pub fn expr(&self, id: ExprId) -> &HirExpr {
        &self.exprs[id.0 as usize]
    }

    pub fn stmt(&self, id: StmtId) -> &HirStmt {
        &self.stmts[id.0 as usize]
    }

    pub fn pat(&self, id: PatId) -> &HirPat {
        &self.pats[id.0 as usize]
    }

    pub fn local(&self, id: LocalId) -> &LocalInfo {
        &self.locals[id.0 as usize]
    }

    /// Extracts the body-free [`ModuleInterface`] preserving early-cutoff stability.
    pub fn interface(&self) -> ModuleInterface {
        let mut trait_fn_set = std::collections::HashSet::new();
        for t in &self.traits {
            for &fid in &t.methods {
                trait_fn_set.insert(fid);
            }
        }
        let mut impl_fn_set = std::collections::HashSet::new();
        for im in &self.impls {
            for &fid in &im.methods {
                impl_fn_set.insert(fid);
            }
        }

        let traits = self
            .traits
            .iter()
            .enumerate()
            .map(|(idx, t)| {
                let sigs = t
                    .methods
                    .iter()
                    .filter_map(|id| self.functions.get(id.0 as usize).map(strip_fn_sig))
                    .collect();
                (strip_trait(TraitId(idx as u32), t), sigs)
            })
            .collect();

        let functions = self
            .functions
            .iter()
            .filter(|f| !trait_fn_set.contains(&f.id) && !impl_fn_set.contains(&f.id))
            .map(strip_fn_sig)
            .collect();

        let top_bindings = self
            .top_bindings
            .iter()
            .filter_map(|tb| {
                let name = self.locals.get(tb.local.0 as usize)?.name.clone();
                Some((name, tb.ty.as_ref().map(strip_type_expr)))
            })
            .collect();

        ModuleInterface {
            imports: self.imports.iter().map(strip_import).collect(),
            structs: self
                .structs
                .iter()
                .enumerate()
                .map(|(idx, s)| strip_struct(StructId(idx as u32), s))
                .collect(),
            enums: self
                .enums
                .iter()
                .enumerate()
                .map(|(idx, e)| strip_enum(EnumId(idx as u32), e))
                .collect(),
            traits,
            bundles: self
                .bundles
                .iter()
                .enumerate()
                .map(|(idx, b)| strip_bundle(BundleId(idx as u32), b))
                .collect(),
            functions,
            top_bindings,
        }
    }
}

const fn zero_span(span: Span) -> Span {
    Span::empty(span.file, 0)
}

fn strip_type_expr(ty: &TypeExpr) -> TypeExpr {
    match ty {
        TypeExpr::Named { path, args, span } => TypeExpr::Named {
            path: path.clone(),
            args: args.iter().map(strip_type_expr).collect(),
            span: zero_span(*span),
        },
        TypeExpr::Tuple { elems, span } => TypeExpr::Tuple {
            elems: elems.iter().map(strip_type_expr).collect(),
            span: zero_span(*span),
        },
        TypeExpr::Fn {
            params,
            ret,
            is_esc,
            span,
        } => TypeExpr::Fn {
            params: params
                .iter()
                .map(|(m, t)| (*m, strip_type_expr(t)))
                .collect(),
            ret: Box::new(strip_type_expr(ret)),
            is_esc: *is_esc,
            span: zero_span(*span),
        },
        TypeExpr::DynTrait { name, span } => TypeExpr::DynTrait {
            name: name.clone(),
            span: zero_span(*span),
        },
        TypeExpr::Mode { mode, inner, span } => TypeExpr::Mode {
            mode: *mode,
            inner: Box::new(strip_type_expr(inner)),
            span: zero_span(*span),
        },
        TypeExpr::Unit(span) => TypeExpr::Unit(zero_span(*span)),
        TypeExpr::Error(span) => TypeExpr::Error(zero_span(*span)),
    }
}

fn strip_generic_param(gp: &HirGenericParam) -> HirGenericParam {
    HirGenericParam {
        name: gp.name.clone(),
        bounds: gp.bounds.clone(),
        span: zero_span(gp.span),
    }
}

fn strip_param(idx: u32, p: &HirParam) -> HirParam {
    HirParam {
        local: LocalId(idx),
        name: p.name.clone(),
        mode: p.mode,
        ty: p.ty.as_ref().map(strip_type_expr),
        default_val: None,
        span: zero_span(p.span),
    }
}

fn strip_fn_sig(f: &HirFn) -> FnSigSummary {
    let required_params = f
        .params
        .iter()
        .take_while(|p| p.default_val.is_none())
        .count();
    FnSigSummary {
        name: f.name.clone(),
        is_pub: f.is_pub,
        is_fip: f.is_fip,
        extern_symbol: f.extern_symbol.clone(),
        export_symbol: f.export_symbol.clone(),
        generic_params: f.generic_params.iter().map(strip_generic_param).collect(),
        params: f
            .params
            .iter()
            .map(|p| (p.name.clone(), p.mode, p.ty.as_ref().map(strip_type_expr)))
            .collect(),
        required_params,
        ret_ty: f.ret_ty.as_ref().map(strip_type_expr),
        span: zero_span(f.span),
    }
}

fn strip_import(imp: &HirImport) -> HirImport {
    HirImport {
        path: imp.path.clone(),
        items: imp.items.clone(),
        span: zero_span(imp.span),
    }
}

fn strip_struct(id: StructId, s: &HirStruct) -> HirStruct {
    HirStruct {
        id,
        name: s.name.clone(),
        is_pub: s.is_pub,
        is_repr_c: s.is_repr_c,
        generic_params: s.generic_params.iter().map(strip_generic_param).collect(),
        fields: s
            .fields
            .iter()
            .map(|f| HirStructField {
                name: f.name.clone(),
                is_pub: f.is_pub,
                ty: strip_type_expr(&f.ty),
                span: zero_span(f.span),
            })
            .collect(),
        span: zero_span(s.span),
    }
}

fn strip_enum(id: EnumId, e: &HirEnum) -> HirEnum {
    HirEnum {
        id,
        name: e.name.clone(),
        is_pub: e.is_pub,
        generic_params: e.generic_params.iter().map(strip_generic_param).collect(),
        variants: e
            .variants
            .iter()
            .map(|v| HirEnumVariant {
                name: v.name.clone(),
                fields: v.fields.iter().map(strip_type_expr).collect(),
                span: zero_span(v.span),
            })
            .collect(),
        span: zero_span(e.span),
    }
}

fn strip_trait(id: TraitId, t: &HirTrait) -> HirTrait {
    HirTrait {
        id,
        name: t.name.clone(),
        is_pub: t.is_pub,
        generic_params: t.generic_params.iter().map(strip_generic_param).collect(),
        methods: Vec::new(),
        span: zero_span(t.span),
    }
}

fn strip_bundle(id: BundleId, b: &HirBundle) -> HirBundle {
    HirBundle {
        id,
        target_ty: strip_type_expr(&b.target_ty),
        method_name: b.method_name.clone(),
        params: b
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| strip_param(i as u32, p))
            .collect(),
        arms: b
            .arms
            .iter()
            .map(|a| HirBundleArm {
                mode: a.mode,
                ret_ty: strip_type_expr(&a.ret_ty),
                span: zero_span(a.span),
            })
            .collect(),
        span: zero_span(b.span),
    }
}
