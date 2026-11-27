//! Immutable green tree nodes storing exact byte text losslessly.

use std::sync::Arc;

use crate::kind::SyntaxKind;

/// Immutable leaf token in the green tree.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GreenToken {
    pub kind: SyntaxKind,
    pub text: Box<str>,
}

impl GreenToken {
    pub fn new(kind: SyntaxKind, text: impl Into<Box<str>>) -> Self {
        Self {
            kind,
            text: text.into(),
        }
    }

    pub fn text_len(&self) -> u32 {
        self.text.len() as u32
    }
}

/// Child element of a [`GreenNode`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GreenElement {
    Node(Arc<GreenNode>),
    Token(GreenToken),
}

impl GreenElement {
    pub fn kind(&self) -> SyntaxKind {
        match self {
            Self::Node(n) => n.kind,
            Self::Token(t) => t.kind,
        }
    }

    pub fn text_len(&self) -> u32 {
        match self {
            Self::Node(n) => n.text_len,
            Self::Token(t) => t.text_len(),
        }
    }

    pub fn write_text(&self, out: &mut String) {
        match self {
            Self::Node(n) => n.write_text(out),
            Self::Token(t) => out.push_str(&t.text),
        }
    }
}

/// Immutable composite CST node storing exact byte length and ordered children.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GreenNode {
    pub kind: SyntaxKind,
    pub text_len: u32,
    pub children: Box<[GreenElement]>,
}

impl GreenNode {
    pub fn new(kind: SyntaxKind, children: Vec<GreenElement>) -> Arc<Self> {
        let text_len: u32 = children.iter().map(GreenElement::text_len).sum();
        Arc::new(Self {
            kind,
            text_len,
            children: children.into_boxed_slice(),
        })
    }

    pub fn write_text(&self, out: &mut String) {
        for child in &self.children {
            child.write_text(out);
        }
    }

    pub fn text(&self) -> String {
        let mut s = String::with_capacity(self.text_len as usize);
        self.write_text(&mut s);
        s
    }
}
