//! Canonical Kolv type representation and formatting.

use std::fmt;

use kolv_syntax::PassMode;

/// Internal semantic type representation (passing modes are strictly separated).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Ty {
    Int,
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    Bool,
    Str,
    Unit,
    Named {
        name: String,
        args: Vec<Ty>,
    },
    Tuple(Vec<Ty>),
    Fn {
        params: Vec<(PassMode, Ty)>,
        ret: Box<Ty>,
        is_esc: bool,
    },
    DynTrait(String),
    Param(String),
    Infer(u32),
    Error,
}

impl Ty {
    pub fn is_numeric(&self) -> bool {
        self.is_integer() || self.is_float()
    }

    pub const fn is_integer(&self) -> bool {
        matches!(
            self,
            Self::Int
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
        )
    }

    pub const fn is_float(&self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub fn is_cow_container(&self) -> bool {
        matches!(self, Self::Str)
            || matches!(
                self,
                Self::Named { name, .. } if matches!(name.as_str(), "Vec" | "Map" | "Str")
            )
    }

    pub fn is_unboxed_scalar(&self) -> bool {
        matches!(
            self,
            Self::Int
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::F32
                | Self::F64
                | Self::Bool
                | Self::Unit
        ) || matches!(self, Self::Named { name, .. } if matches!(name.as_str(), "Id" | "RawPtr"))
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int => write!(f, "Int"),
            Self::U8 => write!(f, "U8"),
            Self::U16 => write!(f, "U16"),
            Self::U32 => write!(f, "U32"),
            Self::U64 => write!(f, "U64"),
            Self::I8 => write!(f, "I8"),
            Self::I16 => write!(f, "I16"),
            Self::I32 => write!(f, "I32"),
            Self::I64 => write!(f, "I64"),
            Self::F32 => write!(f, "F32"),
            Self::F64 => write!(f, "F64"),
            Self::Bool => write!(f, "Bool"),
            Self::Str => write!(f, "Str"),
            Self::Unit => write!(f, "()"),
            Self::Named { name, args } => {
                write!(f, "{name}")?;
                if !args.is_empty() {
                    write!(f, "[")?;
                    for (i, a) in args.iter().enumerate() {
                        if i > 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "{a}")?;
                    }
                    write!(f, "]")?;
                }
                Ok(())
            }
            Self::Tuple(elems) => {
                write!(f, "(")?;
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{e}")?;
                }
                write!(f, ")")
            }
            Self::Fn {
                params,
                ret,
                is_esc,
            } => {
                if *is_esc {
                    write!(f, "esc ")?;
                }
                write!(f, "fn(")?;
                for (i, (mode, ty)) in params.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    match mode {
                        PassMode::In => write!(f, "{ty}")?,
                        PassMode::Inout => write!(f, "inout {ty}")?,
                        PassMode::Take => write!(f, "take {ty}")?,
                    }
                }
                write!(f, ") -> {ret}")
            }
            Self::DynTrait(tr) => write!(f, "dyn {tr}"),
            Self::Param(name) => write!(f, "{name}"),
            Self::Infer(id) => write!(f, "?{id}"),
            Self::Error => write!(f, "<error>"),
        }
    }
}
