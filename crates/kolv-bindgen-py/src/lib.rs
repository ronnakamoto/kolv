//! Python C-API binding generator (`kolv bind python`), PEP 703 free-threaded wheels,
//! and zero-copy Apache Arrow / DLPack interoperability.

pub mod emit_c;
pub mod inspect;
pub mod pyi;
pub mod wheel;

use thiserror::Error;

pub use emit_c::emit_cpython_shim;
pub use inspect::{
    PyEnumSpec, PyFnSpec, PyModuleSpec, PyParam, PyStructSpec, PyType, ScalarKind, inspect_module,
};
pub use pyi::emit_pyi_stubs;
pub use wheel::{
    BindgenArtifact, BindgenOptions, PythonEnv, build_python_extension, probe_python_env,
};

/// Errors produced during metadata inspection, shim emission, native compilation, or packaging.
#[derive(Debug, Error)]
pub enum BindgenError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("frontend error:\n{0}")]
    Frontend(String),
    #[error("code generation error: {0}")]
    Codegen(String),
    #[error("Python toolchain error: {0}")]
    PythonToolchain(String),
    #[error("unsupported binding construct: {0}")]
    Unsupported(String),
}
