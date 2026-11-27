//! Typed AST wrapper facade over lossless [`SyntaxNode`] cursors.

use kolv_span::Span;

use crate::kind::SyntaxKind;
use crate::red::{SyntaxNode, SyntaxToken};

/// Trait implemented by typed AST node wrappers over CST nodes.
pub trait AstNode: Sized {
    fn can_cast(kind: SyntaxKind) -> bool;
    fn cast(syntax: SyntaxNode) -> Option<Self>;
    fn syntax(&self) -> &SyntaxNode;

    fn span(&self) -> Span {
        self.syntax().span()
    }
}

/// Parameter passing mode declared on a parameter, bundle arm, or type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PassMode {
    In,
    Inout,
    Take,
}

macro_rules! ast_node {
    ($name:ident, $kind:ident) => {
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct $name {
            syntax: SyntaxNode,
        }

        impl AstNode for $name {
            fn can_cast(kind: SyntaxKind) -> bool {
                kind == SyntaxKind::$kind
            }

            fn cast(syntax: SyntaxNode) -> Option<Self> {
                Self::can_cast(syntax.kind()).then_some(Self { syntax })
            }

            fn syntax(&self) -> &SyntaxNode {
                &self.syntax
            }
        }
    };
}

ast_node!(SourceFile, SourceFile);
ast_node!(ImportDecl, ImportDecl);
ast_node!(Attribute, Attribute);
ast_node!(FnDecl, FnDecl);
ast_node!(ParamList, ParamList);
ast_node!(Param, Param);
ast_node!(ParamMode, ParamMode);
ast_node!(BundleDecl, BundleDecl);
ast_node!(BundleArm, BundleArm);
ast_node!(StructDecl, StructDecl);
ast_node!(FieldDecl, FieldDecl);
ast_node!(EnumDecl, EnumDecl);
ast_node!(EnumVariant, EnumVariant);
ast_node!(TraitDecl, TraitDecl);
ast_node!(ImplBlock, ImplBlock);
ast_node!(Block, Block);
ast_node!(LetStmt, LetStmt);
ast_node!(VarStmt, VarStmt);
ast_node!(WithStmt, WithStmt);
ast_node!(DeferStmt, DeferStmt);
ast_node!(MatchExpr, MatchExpr);
ast_node!(ClosureExpr, ClosureExpr);

impl SourceFile {
    pub fn functions(&self) -> Vec<FnDecl> {
        children_of(&self.syntax)
    }

    pub fn bundles(&self) -> Vec<BundleDecl> {
        children_of(&self.syntax)
    }

    pub fn structs(&self) -> Vec<StructDecl> {
        children_of(&self.syntax)
    }

    pub fn enums(&self) -> Vec<EnumDecl> {
        children_of(&self.syntax)
    }

    pub fn imports(&self) -> Vec<ImportDecl> {
        children_of(&self.syntax)
    }
}

impl Attribute {
    pub fn name(&self) -> Option<SyntaxToken> {
        first_ident(&self.syntax)
    }
}

impl FnDecl {
    pub fn name(&self) -> Option<SyntaxToken> {
        first_ident(&self.syntax)
    }

    pub fn attributes(&self) -> Vec<Attribute> {
        children_of(&self.syntax)
    }

    pub fn is_fip(&self) -> bool {
        self.attributes()
            .into_iter()
            .any(|attr| attr.name().is_some_and(|t| t.text() == "fip"))
    }

    pub fn is_test(&self) -> bool {
        self.attributes()
            .into_iter()
            .any(|attr| attr.name().is_some_and(|t| t.text() == "test"))
    }

    pub fn is_py_export(&self) -> bool {
        self.attributes()
            .into_iter()
            .any(|attr| attr.name().is_some_and(|t| t.text() == "py_export"))
    }

    pub fn is_pub(&self) -> bool {
        self.syntax
            .tokens()
            .into_iter()
            .any(|t| t.kind() == SyntaxKind::PubKw)
    }

    pub fn params(&self) -> Vec<Param> {
        children_of::<ParamList>(&self.syntax)
            .into_iter()
            .flat_map(|pl| children_of(&pl.syntax))
            .collect()
    }

    pub fn body(&self) -> Option<Block> {
        children_of(&self.syntax).into_iter().next()
    }
}

impl Param {
    pub fn name(&self) -> Option<SyntaxToken> {
        first_ident(&self.syntax)
    }

    pub fn mode(&self) -> PassMode {
        children_of::<ParamMode>(&self.syntax)
            .into_iter()
            .next()
            .and_then(|pm| pm.mode())
            .unwrap_or(PassMode::In)
    }
}

impl ParamMode {
    pub fn mode(&self) -> Option<PassMode> {
        self.syntax
            .tokens()
            .into_iter()
            .find_map(|tok| match tok.kind() {
                SyntaxKind::InKw => Some(PassMode::In),
                SyntaxKind::InoutKw => Some(PassMode::Inout),
                SyntaxKind::TakeKw => Some(PassMode::Take),
                _ => None,
            })
    }
}

impl BundleDecl {
    pub fn method_name(&self) -> Option<SyntaxToken> {
        first_ident(&self.syntax)
    }

    pub fn arms(&self) -> Vec<BundleArm> {
        children_of(&self.syntax)
    }
}

impl BundleArm {
    pub fn mode(&self) -> Option<PassMode> {
        children_of::<ParamMode>(&self.syntax)
            .into_iter()
            .next()
            .and_then(|pm| pm.mode())
    }
}

impl StructDecl {
    pub fn name(&self) -> Option<SyntaxToken> {
        first_ident(&self.syntax)
    }

    pub fn fields(&self) -> Vec<FieldDecl> {
        children_of(&self.syntax)
    }
}

impl EnumDecl {
    pub fn name(&self) -> Option<SyntaxToken> {
        first_ident(&self.syntax)
    }

    pub fn variants(&self) -> Vec<EnumVariant> {
        children_of(&self.syntax)
    }
}

fn children_of<N: AstNode>(node: &SyntaxNode) -> Vec<N> {
    node.children().into_iter().filter_map(N::cast).collect()
}

fn first_ident(node: &SyntaxNode) -> Option<SyntaxToken> {
    node.tokens()
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
}
