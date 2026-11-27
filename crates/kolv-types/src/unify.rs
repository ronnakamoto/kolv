//! Path-compressing union-find type inference table without implicit coercions.

use kolv_diag::{Applicability, ConceptTag, Diagnostic, FixIt, TextEdit, codes};
use kolv_span::Span;
use rustc_hash::FxHashMap;

use crate::ty::Ty;

/// Union-find unifier resolving [`Ty::Infer`] variables in near-constant time.
#[derive(Debug, Default)]
pub struct InferTable {
    vars: Vec<Option<Ty>>,
    int_literals: FxHashMap<u32, Span>,
    float_literals: FxHashMap<u32, Span>,
}

impl InferTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn fresh(&mut self) -> Ty {
        let id = self.vars.len() as u32;
        self.vars.push(None);
        Ty::Infer(id)
    }

    pub fn fresh_int_literal(&mut self, span: Span) -> Ty {
        let id = self.vars.len() as u32;
        self.vars.push(None);
        self.int_literals.insert(id, span);
        Ty::Infer(id)
    }

    pub fn fresh_float_literal(&mut self, span: Span) -> Ty {
        let id = self.vars.len() as u32;
        self.vars.push(None);
        self.float_literals.insert(id, span);
        Ty::Infer(id)
    }

    pub fn resolve(&mut self, ty: &Ty) -> Ty {
        match ty {
            Ty::Infer(id) => {
                let idx = *id as usize;
                if let Some(bound) = self.vars.get(idx).and_then(Clone::clone) {
                    let resolved = self.resolve(&bound);
                    if let Some(slot) = self.vars.get_mut(idx) {
                        *slot = Some(resolved.clone());
                    }
                    resolved
                } else {
                    Ty::Infer(*id)
                }
            }
            Ty::Named { name, args } => Ty::Named {
                name: name.clone(),
                args: args.iter().map(|a| self.resolve(a)).collect(),
            },
            Ty::Tuple(elems) => Ty::Tuple(elems.iter().map(|e| self.resolve(e)).collect()),
            Ty::Fn {
                params,
                ret,
                is_esc,
            } => Ty::Fn {
                params: params.iter().map(|(m, t)| (*m, self.resolve(t))).collect(),
                ret: Box::new(self.resolve(ret)),
                is_esc: *is_esc,
            },
            other => other.clone(),
        }
    }

    /// Defaults unconstrained literal inference variables at function end (`Int` / `F64`).
    pub fn finalize(&mut self, ty: &Ty) -> Ty {
        let resolved = self.resolve(ty);
        match resolved {
            Ty::Infer(id) => {
                if self.float_literals.contains_key(&id) {
                    let _ = self.bind_var(id, Ty::F64);
                    Ty::F64
                } else if self.int_literals.contains_key(&id) {
                    let _ = self.bind_var(id, Ty::Int);
                    Ty::Int
                } else {
                    Ty::Infer(id)
                }
            }
            Ty::Named { name, args } => Ty::Named {
                name,
                args: args.iter().map(|a| self.finalize(a)).collect(),
            },
            Ty::Tuple(elems) => Ty::Tuple(elems.iter().map(|e| self.finalize(e)).collect()),
            Ty::Fn {
                params,
                ret,
                is_esc,
            } => Ty::Fn {
                params: params
                    .into_iter()
                    .map(|(m, t)| (m, self.finalize(&t)))
                    .collect(),
                ret: Box::new(self.finalize(&ret)),
                is_esc,
            },
            other => other,
        }
    }

    pub fn unify(
        &mut self,
        expected: &Ty,
        actual: &Ty,
        span: Span,
        diagnostics: &mut Vec<Diagnostic>,
    ) {
        let lhs = self.resolve(expected);
        let rhs = self.resolve(actual);

        if lhs == rhs || lhs == Ty::Error || rhs == Ty::Error {
            return;
        }

        match (lhs, rhs) {
            (Ty::Infer(a), Ty::Infer(b)) if a == b => {}
            (Ty::Infer(id), other) => {
                if self.int_literals.contains_key(&id)
                    && !other.is_integer()
                    && !matches!(other, Ty::Infer(_))
                {
                    let lit_span = self.int_literals[&id];
                    self.emit_mismatch_wrap(&other, &Ty::Int, lit_span, diagnostics);
                    return;
                }
                if self.float_literals.contains_key(&id)
                    && !other.is_float()
                    && !matches!(other, Ty::Infer(_))
                {
                    let lit_span = self.float_literals[&id];
                    self.emit_mismatch_wrap(&other, &Ty::F64, lit_span, diagnostics);
                    return;
                }
                if !self.occurs(id, &other) {
                    self.bind_var(id, other);
                }
            }
            (other, Ty::Infer(id)) => {
                if self.int_literals.contains_key(&id) && !other.is_integer() {
                    let lit_span = self.int_literals[&id];
                    self.emit_mismatch_wrap(&other, &Ty::Int, lit_span, diagnostics);
                    return;
                }
                if self.float_literals.contains_key(&id) && !other.is_float() {
                    let lit_span = self.float_literals[&id];
                    self.emit_mismatch_wrap(&other, &Ty::F64, lit_span, diagnostics);
                    return;
                }
                if !self.occurs(id, &other) {
                    self.bind_var(id, other);
                }
            }
            (Ty::Named { name: n1, args: a1 }, Ty::Named { name: n2, args: a2 })
                if n1 == n2 && a1.len() == a2.len() =>
            {
                for (x, y) in a1.iter().zip(a2.iter()) {
                    self.unify(x, y, span, diagnostics);
                }
            }
            (Ty::Tuple(t1), Ty::Tuple(t2)) if t1.len() == t2.len() => {
                for (x, y) in t1.iter().zip(t2.iter()) {
                    self.unify(x, y, span, diagnostics);
                }
            }
            (
                Ty::Fn {
                    params: p1,
                    ret: r1,
                    is_esc: e1,
                },
                Ty::Fn {
                    params: p2,
                    ret: r2,
                    is_esc: e2,
                },
            ) if p1.len() == p2.len() && e1 == e2 => {
                for ((m1, t1), (m2, t2)) in p1.iter().zip(p2.iter()) {
                    if m1 != m2 {
                        diagnostics.push(
                            Diagnostic::error(
                                codes::E0203_TYPE_MISMATCH,
                                format!("closure parameter mode mismatch: expected `{m1:?}`, found `{m2:?}`"),
                            )
                            .with_primary_label(span, "incompatible passing mode")
                            .with_concept(ConceptTag::BorrowMode),
                        );
                    }
                    self.unify(t1, t2, span, diagnostics);
                }
                self.unify(&r1, &r2, span, diagnostics);
            }
            (exp, act) => {
                emit_mismatch(&exp, &act, span, diagnostics);
            }
        }
    }

    fn emit_mismatch_wrap(
        &self,
        expected: &Ty,
        actual: &Ty,
        span: Span,
        diagnostics: &mut Vec<Diagnostic>,
    ) {
        let _ = self;
        emit_mismatch(expected, actual, span, diagnostics);
    }

    fn bind_var(&mut self, id: u32, ty: Ty) -> bool {
        if let Some(slot) = self.vars.get_mut(id as usize) {
            *slot = Some(ty);
            true
        } else {
            false
        }
    }

    fn occurs(&mut self, id: u32, ty: &Ty) -> bool {
        match self.resolve(ty) {
            Ty::Infer(other) => other == id,
            Ty::Named { args, .. } => args.iter().any(|a| self.occurs(id, a)),
            Ty::Tuple(elems) => elems.iter().any(|e| self.occurs(id, e)),
            Ty::Fn { params, ret, .. } => {
                params.iter().any(|(_, t)| self.occurs(id, t)) || self.occurs(id, &ret)
            }
            _ => false,
        }
    }
}

fn emit_mismatch(expected: &Ty, actual: &Ty, span: Span, diagnostics: &mut Vec<Diagnostic>) {
    if let Ty::Named { name, args } = actual
        && (name == "Result" || name == "Option")
        && args.first() == Some(expected)
    {
        diagnostics.push(
            Diagnostic::error(
                codes::E0220_INVALID_TRY,
                format!("unhandled `{actual}` value: expected `{expected}`; add `?` to propagate"),
            )
            .with_primary_label(span, "missing `?` propagation operator")
            .with_note("use `?` to propagate `Err`/`None` or `match` explicitly")
            .with_concept(ConceptTag::ResourceCleanup)
            .with_fixit(FixIt {
                title: "propagate with `?`".to_owned(),
                edits: vec![TextEdit {
                    span: Span::empty(span.file, span.end.0),
                    replacement: "?".to_owned(),
                }],
                applicability: Applicability::MachineApplicable,
            }),
        );
        return;
    }

    let mut diag = Diagnostic::error(
        codes::E0203_TYPE_MISMATCH,
        format!("type mismatch: expected `{expected}`, found `{actual}`"),
    )
    .with_primary_label(span, format!("expected `{expected}`, found `{actual}`"))
    .with_concept(ConceptTag::TypeBoundary);

    // Offer explicit conversion quick-fix instead of silent coercion.
    if (expected.is_float() && actual.is_integer()) || (expected.is_integer() && actual.is_float())
    {
        let conv = expected.to_string().to_lowercase();
        diag = diag
            .with_note("Kolv forbids implicit numeric coercions")
            .with_fixit(FixIt {
                title: format!("convert explicitly with `.to_{conv}()`"),
                edits: vec![TextEdit {
                    span: Span::empty(span.file, span.end.0),
                    replacement: format!(".to_{conv}()"),
                }],
                applicability: Applicability::MachineApplicable,
            });
    }
    diagnostics.push(diag);
}
