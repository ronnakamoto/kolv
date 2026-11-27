//! Extracts Python-exportable function, struct, and enum metadata from verified HIR & types.

use kolv_cap::check_module_safety;
use kolv_diag::Severity;
use kolv_hir::{HirFn, lower_source};
use kolv_pkg::{Manifest, RuntimeLinkMode, classify_runtime_link_mode};
use kolv_span::{FileId, SourceMap};
use kolv_syntax::PassMode;
use kolv_types::{Ty, TypecheckResult, typecheck_hir};

use crate::BindgenError;

/// Primitive unboxed scalar types bridged directly across the CPython ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarKind {
    Int,
    I64,
    I32,
    U8,
    F64,
    F32,
    Bool,
}

impl ScalarKind {
    /// C type name used in generated extension shims.
    pub const fn c_type(self) -> &'static str {
        match self {
            Self::Int | Self::I64 | Self::Bool => "int64_t",
            Self::I32 => "int32_t",
            Self::U8 => "uint8_t",
            Self::F64 => "double",
            Self::F32 => "float",
        }
    }

    /// Expected element stride in bytes inside zero-copy contiguous buffers.
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Int | Self::I64 | Self::F64 | Self::Bool => 8,
            Self::I32 | Self::F32 => 4,
            Self::U8 => 1,
        }
    }

    /// PEP 3118 / NumPy `struct` format characters accepted for `Py_buffer`.
    pub const fn buffer_format_hint(self) -> &'static str {
        match self {
            Self::Int | Self::I64 => "q/l",
            Self::I32 => "i",
            Self::U8 => "B",
            Self::F64 => "d",
            Self::F32 => "f",
            Self::Bool => "?",
        }
    }

    /// DLPack `(code, bits)` expectations matching `dlpack/dlpack.h`.
    pub const fn dlpack_code_bits(self) -> (u8, u8) {
        match self {
            Self::Int | Self::I64 => (0, 64),
            Self::I32 => (0, 32),
            Self::U8 => (1, 8),
            Self::F64 => (2, 64),
            Self::F32 => (2, 32),
            Self::Bool => (6, 8),
        }
    }

    /// Python PEP 484 type hint for stub generation.
    pub const fn py_type_hint(self) -> &'static str {
        match self {
            Self::Int | Self::I64 | Self::I32 | Self::U8 => "int",
            Self::F64 | Self::F32 => "float",
            Self::Bool => "bool",
        }
    }
}

/// High-level Python-bridgeable type representation mapped from Kolv [`Ty`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PyType {
    Unit,
    Scalar(ScalarKind),
    Str,
    Vec(Box<Self>),
    Option(Box<Self>),
    Result(Box<Self>, Box<Self>),
    Slice(ScalarKind),
    ArrowArrayView(ScalarKind),
    ArrowDeviceArray(ScalarKind),
    ArrowStream(ScalarKind),
    DlPackTensor(ScalarKind),
    Opaque(String),
}

impl PyType {
    /// Returns true if the parameter crosses C ABI using a `ForeignBuf` pointer.
    pub const fn is_zero_copy_view(&self) -> bool {
        matches!(
            self,
            Self::Slice(_)
                | Self::ArrowArrayView(_)
                | Self::ArrowDeviceArray(_)
                | Self::ArrowStream(_)
                | Self::DlPackTensor(_)
        )
    }
}

/// Extracted parameter specification for an exported Python function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyParam {
    pub name: String,
    pub mode: PassMode,
    pub ty: PyType,
}

/// Exported Kolv function signature ready for shim & stub generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyFnSpec {
    pub name: String,
    pub params: Vec<PyParam>,
    pub ret_ty: PyType,
    pub is_fip: bool,
}

/// Exported Kolv struct metadata surfaced in `.pyi` type stubs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyStructSpec {
    pub name: String,
    pub fields: Vec<(String, PyType)>,
}

/// Exported Kolv enum metadata surfaced in `.pyi` type stubs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyEnumSpec {
    pub name: String,
    pub variants: Vec<String>,
}

/// Complete inspected Python extension module specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyModuleSpec {
    pub module_name: String,
    pub functions: Vec<PyFnSpec>,
    pub structs: Vec<PyStructSpec>,
    pub enums: Vec<PyEnumSpec>,
    pub link_mode: RuntimeLinkMode,
}

/// Inspects `source` through HIR, bidirectional types, and safety checks to extract
/// exported Python bindings plus minimal runtime link classification.
pub fn inspect_module(module_name: &str, source: &str) -> Result<PyModuleSpec, BindgenError> {
    let mut sm = SourceMap::new();
    let fid = sm.add_file(format!("{module_name}.kolv"), source);
    let lowered = lower_source(FileId(fid.0), source);
    let types = typecheck_hir(&lowered.module, &[]);
    let safety = check_module_safety(&lowered.module, &types);

    let mut errs = Vec::new();
    for d in lowered
        .diagnostics
        .iter()
        .chain(types.diagnostics.iter())
        .chain(safety.diagnostics.iter())
    {
        if d.severity == Severity::Error {
            errs.push(format!("[{}] {}", d.code, d.message));
        }
    }
    if !errs.is_empty() {
        return Err(BindgenError::Frontend(errs.join("\n")));
    }

    let has_explicit_exports = lowered
        .module
        .functions
        .iter()
        .any(|f| f.body.is_some() && (f.is_py_export || f.is_pub));

    let functions = lowered
        .module
        .functions
        .iter()
        .filter(|f| {
            f.body.is_some() && !f.is_test && (!has_explicit_exports || f.is_py_export || f.is_pub)
        })
        .map(|f| extract_fn_spec(f, &types))
        .collect::<Result<Vec<_>, _>>()?;

    let structs = lowered
        .module
        .structs
        .iter()
        .filter(|s| !has_explicit_exports || s.is_pub)
        .map(|s| PyStructSpec {
            name: s.name.clone(),
            fields: s
                .fields
                .iter()
                .map(|fld| (fld.name.clone(), PyType::Opaque(format!("{:?}", fld.ty))))
                .collect(),
        })
        .collect();

    let enums = lowered
        .module
        .enums
        .iter()
        .filter(|e| !has_explicit_exports || e.is_pub)
        .map(|e| PyEnumSpec {
            name: e.name.clone(),
            variants: e.variants.iter().map(|v| v.name.clone()).collect(),
        })
        .collect();

    let link_mode = classify_runtime_link_mode(&Manifest::default(), &[source]);
    Ok(PyModuleSpec {
        module_name: module_name.to_owned(),
        functions,
        structs,
        enums,
        link_mode,
    })
}

fn extract_fn_spec(func: &HirFn, types: &TypecheckResult) -> Result<PyFnSpec, BindgenError> {
    let Some(sig) = types.fn_sigs.get(&func.name) else {
        return Err(BindgenError::Unsupported(format!(
            "missing resolved type signature for `{}`",
            func.name
        )));
    };
    if !func.generic_params.is_empty() {
        return Err(BindgenError::Unsupported(format!(
            "cannot directly export generic function `{}` to Python",
            func.name
        )));
    }
    let mut params = Vec::with_capacity(func.params.len());
    for (idx, p) in func.params.iter().enumerate() {
        let ty = sig
            .params
            .get(idx)
            .map_or(&Ty::Error, |(_, _, resolved)| resolved);
        let mapped = map_ty(ty)?;
        params.push(PyParam {
            name: p.name.clone(),
            mode: p.mode,
            ty: mapped,
        });
    }
    let ret_ty = map_ty(&sig.ret)?;
    Ok(PyFnSpec {
        name: func.name.clone(),
        params,
        ret_ty,
        is_fip: func.is_fip,
    })
}

fn map_ty(ty: &Ty) -> Result<PyType, BindgenError> {
    match ty {
        Ty::Unit => Ok(PyType::Unit),
        Ty::Int => Ok(PyType::Scalar(ScalarKind::Int)),
        Ty::I64 => Ok(PyType::Scalar(ScalarKind::I64)),
        Ty::I32 => Ok(PyType::Scalar(ScalarKind::I32)),
        Ty::U8 => Ok(PyType::Scalar(ScalarKind::U8)),
        Ty::F64 => Ok(PyType::Scalar(ScalarKind::F64)),
        Ty::F32 => Ok(PyType::Scalar(ScalarKind::F32)),
        Ty::Bool => Ok(PyType::Scalar(ScalarKind::Bool)),
        Ty::Str => Ok(PyType::Str),
        Ty::Named { name, args } => match name.as_str() {
            "Vec" => {
                let inner = args.first().ok_or_else(|| {
                    BindgenError::Unsupported("`Vec` missing element type argument".to_owned())
                })?;
                Ok(PyType::Vec(Box::new(map_ty(inner)?)))
            }
            "Option" => {
                let inner = args.first().ok_or_else(|| {
                    BindgenError::Unsupported("`Option` missing type argument".to_owned())
                })?;
                Ok(PyType::Option(Box::new(map_ty(inner)?)))
            }
            "Result" => {
                let ok = args.first().ok_or_else(|| {
                    BindgenError::Unsupported("`Result` missing Ok type argument".to_owned())
                })?;
                let err = args.get(1).ok_or_else(|| {
                    BindgenError::Unsupported("`Result` missing Err type argument".to_owned())
                })?;
                Ok(PyType::Result(
                    Box::new(map_ty(ok)?),
                    Box::new(map_ty(err)?),
                ))
            }
            "Slice" | "ArrowArrayView" | "ArrowDeviceArray" | "ArrowStream" | "DlPackTensor" => {
                let elem = args.first().ok_or_else(|| {
                    BindgenError::Unsupported(format!("`{name}` missing element type argument"))
                })?;
                let scalar = match map_ty(elem)? {
                    PyType::Scalar(s) => s,
                    other => {
                        return Err(BindgenError::Unsupported(format!(
                            "`{name}` element must be scalar, got {other:?}"
                        )));
                    }
                };
                match name.as_str() {
                    "Slice" => Ok(PyType::Slice(scalar)),
                    "ArrowArrayView" => Ok(PyType::ArrowArrayView(scalar)),
                    "ArrowDeviceArray" => Ok(PyType::ArrowDeviceArray(scalar)),
                    "ArrowStream" => Ok(PyType::ArrowStream(scalar)),
                    _ => Ok(PyType::DlPackTensor(scalar)),
                }
            }
            other => Ok(PyType::Opaque(other.to_owned())),
        },
        other => Err(BindgenError::Unsupported(format!(
            "unsupported exported Python type `{other}`"
        ))),
    }
}
