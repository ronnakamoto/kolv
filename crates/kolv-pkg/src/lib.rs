//! Deterministic package manager, lockfile, DAG scheduler, and parallel test runner for Kolv.

pub mod lockfile;
pub mod manifest;
pub mod resolver;
pub mod runner;

use thiserror::Error;

pub use lockfile::{LockedPackage, Lockfile, compute_dir_checksum, sha256_hex, vendor_workspace};
pub use manifest::{
    BinTarget, DepSpec, LibTarget, Manifest, PackageMeta, RuntimeLinkMode, WorkspaceMeta,
    classify_runtime_link_mode,
};
pub use resolver::{
    PackageNode, SemVer, VersionReq, WorkspaceGraph, add_dependency_to_manifest, resolve_workspace,
    scaffold_new_package,
};
pub use runner::{
    PkgBuildOptions, PkgBuildReport, TestCaseResult, TestSuiteReport, build_workspace, run_tests,
};

/// Errors returned cleanly during manifest parsing, resolution, vendoring, building, or testing.
#[derive(Debug, Error)]
pub enum PkgError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("manifest error: {0}")]
    Manifest(String),
    #[error("lockfile error: {0}")]
    Lockfile(String),
    #[error("dependency resolution error: {0}")]
    Resolve(String),
    #[error("build error: {0}")]
    Build(String),
    #[error("test execution error: {0}")]
    Test(String),
}
