//! Red-tree cursor facade providing spans, parent pointers, and typed traversal.

use std::sync::Arc;

use kolv_span::{FileId, Span};

use crate::green::{GreenElement, GreenNode, GreenToken};
use crate::kind::SyntaxKind;

/// Owned cursor over a [`GreenNode`] carrying byte offset and parent links.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxNode {
    green: Arc<GreenNode>,
    file: FileId,
    offset: u32,
    parent: Option<Arc<SyntaxNode>>,
}

/// Cursor over a single leaf [`GreenToken`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxToken {
    green: GreenToken,
    file: FileId,
    offset: u32,
    parent: Option<Arc<SyntaxNode>>,
}

/// Child element returned by red-tree traversal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyntaxElement {
    Node(SyntaxNode),
    Token(SyntaxToken),
}

impl SyntaxElement {
    pub fn kind(&self) -> SyntaxKind {
        match self {
            Self::Node(n) => n.kind(),
            Self::Token(t) => t.kind(),
        }
    }

    pub fn span(&self) -> Span {
        match self {
            Self::Node(n) => n.span(),
            Self::Token(t) => t.span(),
        }
    }

    pub fn as_node(&self) -> Option<&SyntaxNode> {
        match self {
            Self::Node(n) => Some(n),
            Self::Token(_) => None,
        }
    }

    pub fn as_token(&self) -> Option<&SyntaxToken> {
        match self {
            Self::Token(t) => Some(t),
            Self::Node(_) => None,
        }
    }
}

impl SyntaxNode {
    pub fn new_root(green: Arc<GreenNode>, file: FileId) -> Self {
        Self {
            green,
            file,
            offset: 0,
            parent: None,
        }
    }

    pub fn kind(&self) -> SyntaxKind {
        self.green.kind
    }

    pub fn file(&self) -> FileId {
        self.file
    }

    pub fn span(&self) -> Span {
        Span::new(self.file, self.offset, self.offset + self.green.text_len)
    }

    pub fn text(&self) -> String {
        self.green.text()
    }

    pub fn green(&self) -> &Arc<GreenNode> {
        &self.green
    }

    pub fn parent(&self) -> Option<&SyntaxNode> {
        self.parent.as_deref()
    }

    pub fn children_with_tokens(&self) -> Vec<SyntaxElement> {
        let mut cursor = self.offset;
        let parent_arc = Arc::new(self.clone());
        let mut out = Vec::with_capacity(self.green.children.len());
        for child in &self.green.children {
            let len = child.text_len();
            match child {
                GreenElement::Node(n) => {
                    out.push(SyntaxElement::Node(SyntaxNode {
                        green: Arc::clone(n),
                        file: self.file,
                        offset: cursor,
                        parent: Some(Arc::clone(&parent_arc)),
                    }));
                }
                GreenElement::Token(t) => {
                    out.push(SyntaxElement::Token(SyntaxToken {
                        green: t.clone(),
                        file: self.file,
                        offset: cursor,
                        parent: Some(Arc::clone(&parent_arc)),
                    }));
                }
            }
            cursor += len;
        }
        out
    }

    pub fn children(&self) -> Vec<Self> {
        self.children_with_tokens()
            .into_iter()
            .filter_map(|e| match e {
                SyntaxElement::Node(n) => Some(n),
                SyntaxElement::Token(_) => None,
            })
            .collect()
    }

    pub fn tokens(&self) -> Vec<SyntaxToken> {
        self.children_with_tokens()
            .into_iter()
            .filter_map(|e| match e {
                SyntaxElement::Token(t) => Some(t),
                SyntaxElement::Node(_) => None,
            })
            .collect()
    }

    pub fn first_token(&self) -> Option<SyntaxToken> {
        for el in self.children_with_tokens() {
            match el {
                SyntaxElement::Token(t) => return Some(t),
                SyntaxElement::Node(n) => {
                    if let Some(t) = n.first_token() {
                        return Some(t);
                    }
                }
            }
        }
        None
    }

    pub fn last_token(&self) -> Option<SyntaxToken> {
        for el in self.children_with_tokens().into_iter().rev() {
            match el {
                SyntaxElement::Token(t) => return Some(t),
                SyntaxElement::Node(n) => {
                    if let Some(t) = n.last_token() {
                        return Some(t);
                    }
                }
            }
        }
        None
    }
}

impl SyntaxToken {
    pub fn kind(&self) -> SyntaxKind {
        self.green.kind
    }

    pub fn text(&self) -> &str {
        &self.green.text
    }

    pub fn span(&self) -> Span {
        Span::new(self.file, self.offset, self.offset + self.green.text_len())
    }

    pub fn parent(&self) -> Option<&SyntaxNode> {
        self.parent.as_deref()
    }
}
