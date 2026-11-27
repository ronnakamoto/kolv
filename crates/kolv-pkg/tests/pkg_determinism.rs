use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use kolv_pkg::{
    DepSpec, Lockfile, PkgBuildOptions, RuntimeLinkMode, add_dependency_to_manifest,
    build_workspace, compute_dir_checksum, resolve_workspace, run_tests, scaffold_new_package,
    sha256_hex, vendor_workspace,
};

static DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kolv_pkg_test_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test directory");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_file(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, body).expect("write fixture file");
}

fn build_fixture_workspace(root: &Path) {
    write_file(
        &root.join("kolv.toml"),
        "[workspace]\nmembers = [\"core_lib\", \"util_lib\", \"app_bin\", \"io_svc\"]\n",
    );

    write_file(
        &root.join("core_lib/kolv.toml"),
        "[package]\nname = \"core_lib\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[lib]\nname = \"core_lib\"\npath = \"src/lib.kolv\"\n",
    );
    write_file(
        &root.join("core_lib/src/lib.kolv"),
        "fn double_it(x: Int) -> Int:\n    return x * 2\n\n@test\nfn test_core_double():\n    assert_eq_int(double_it(21), 42)\n",
    );

    write_file(
        &root.join("util_lib/kolv.toml"),
        "[package]\nname = \"util_lib\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[lib]\nname = \"util_lib\"\npath = \"src/lib.kolv\"\n\n[dependencies]\ncore_lib = { path = \"../core_lib\", version = \"^0.1\" }\n",
    );
    write_file(
        &root.join("util_lib/src/lib.kolv"),
        "fn triple_plus_one(x: Int) -> Int:\n    return x * 3 + 1\n",
    );

    write_file(
        &root.join("app_bin/kolv.toml"),
        "[package]\nname = \"app_bin\"\nversion = \"0.2.0\"\nedition = \"2026\"\n\n[[bin]]\nname = \"app_bin\"\npath = \"src/main.kolv\"\n\n[dependencies]\ncore_lib = { path = \"../core_lib\", version = \"^0.1\" }\nutil_lib = { path = \"../util_lib\", version = \"^0.1\" }\n",
    );
    write_file(
        &root.join("app_bin/src/main.kolv"),
        "fn main() -> Int:\n    return double_it(10) + triple_plus_one(7)\n",
    );

    write_file(
        &root.join("io_svc/kolv.toml"),
        "[package]\nname = \"io_svc\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[lib]\nname = \"io_svc\"\npath = \"src/lib.kolv\"\n",
    );
    write_file(
        &root.join("io_svc/src/lib.kolv"),
        "fn write_log(path: in Str, bytes: in Slice[U8]) -> Result[(), IoError]:\n    with file = File.create(path)?:\n        defer file.flush()?\n        file.write_all(bytes)?\n    return Ok(())\n",
    );
}

#[test]
fn sha256_matches_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn deterministic_lockfile_dag_layers_and_link_mode() {
    let ws_a = TempDir::new("ws_a");
    let ws_b = TempDir::new("ws_b");
    build_fixture_workspace(ws_a.path());
    build_fixture_workspace(ws_b.path());

    let graph_a = resolve_workspace(ws_a.path()).expect("resolve ws_a");
    let graph_b = resolve_workspace(ws_b.path()).expect("resolve ws_b");

    let rendered_a = graph_a.lockfile.render();
    let rendered_b = graph_b.lockfile.render();
    assert_eq!(rendered_a, rendered_b, "lockfiles must be byte-identical");

    let reparsed = Lockfile::parse(&rendered_a).expect("parse lockfile");
    assert_eq!(reparsed, graph_a.lockfile);

    let layer_of = |name: &str| {
        graph_a
            .layers
            .iter()
            .position(|layer| layer.iter().any(|p| p == name))
            .expect("package present in DAG")
    };
    assert!(layer_of("core_lib") < layer_of("util_lib"));
    assert!(layer_of("util_lib") < layer_of("app_bin"));

    assert_eq!(
        graph_a.packages["core_lib"].link_mode,
        RuntimeLinkMode::ZeroRuntime
    );
    assert_eq!(
        graph_a.packages["util_lib"].link_mode,
        RuntimeLinkMode::ZeroRuntime
    );
    assert_eq!(
        graph_a.packages["app_bin"].link_mode,
        RuntimeLinkMode::ZeroRuntime
    );
    assert_eq!(
        graph_a.packages["io_svc"].link_mode,
        RuntimeLinkMode::SchedRuntime
    );
}

#[test]
fn offline_vendoring_and_parallel_cached_workspace_build() {
    let ws = TempDir::new("vendor_build");
    build_fixture_workspace(ws.path());
    let graph = resolve_workspace(ws.path()).expect("resolve workspace");

    let offline = TempDir::new("offline");
    let vendor_dir = offline.path().join("vendor");
    let vendored_paths = vendor_workspace(&graph, &vendor_dir).expect("vendor workspace");
    assert_eq!(vendored_paths.len(), graph.packages.len());

    let core_vendor = vendor_dir.join("core_lib-0.1.0");
    assert_eq!(
        compute_dir_checksum(&core_vendor).expect("vendor checksum"),
        graph.packages["core_lib"].checksum
    );

    write_file(
        &offline.path().join("kolv.toml"),
        "[package]\nname = \"offline_app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[[bin]]\nname = \"offline_app\"\npath = \"src/main.kolv\"\n\n[dependencies]\ncore_lib = { version = \"^0.1\" }\n",
    );
    write_file(
        &offline.path().join("src/main.kolv"),
        "fn main() -> Int:\n    return double_it(5)\n",
    );

    let resolved_offline = resolve_workspace(offline.path()).expect("resolve offline from vendor");
    assert!(resolved_offline.packages.contains_key("core_lib"));

    let cache_dir = TempDir::new("cgu_cache");
    let out_cold = TempDir::new("out_cold");
    let opts_cold = PkgBuildOptions {
        release: false,
        emit: "obj".to_owned(),
        cache_dir: Some(cache_dir.path().to_path_buf()),
        out_dir: Some(out_cold.path().to_path_buf()),
    };
    let cold_report = build_workspace(offline.path(), &opts_cold).expect("cold build");
    assert_eq!(cold_report.packages_built, 2);
    assert_eq!(cold_report.cache_hits, 0);
    assert_eq!(cold_report.cache_misses, 2);

    let out_warm = TempDir::new("out_warm");
    let opts_warm = PkgBuildOptions {
        release: false,
        emit: "obj".to_owned(),
        cache_dir: Some(cache_dir.path().to_path_buf()),
        out_dir: Some(out_warm.path().to_path_buf()),
    };
    let warm_report = build_workspace(offline.path(), &opts_warm).expect("warm build");
    assert_eq!(warm_report.packages_built, 2);
    assert_eq!(warm_report.cache_hits, 2);
    assert_eq!(warm_report.cache_misses, 0);
}

#[test]
fn scaffold_add_dependency_and_run_test_suite() {
    let root = TempDir::new("scaffold");
    let lib_dir = scaffold_new_package(root.path(), "math_lib", true).expect("scaffold lib");
    let bin_dir = scaffold_new_package(root.path(), "demo_app", false).expect("scaffold bin");

    add_dependency_to_manifest(
        &bin_dir.join("kolv.toml"),
        "math_lib",
        DepSpec {
            path: Some("../math_lib".to_owned()),
            version: Some("^0.1".to_owned()),
            ..DepSpec::default()
        },
    )
    .expect("add dependency");

    let graph = resolve_workspace(&bin_dir).expect("resolve scaffolded bin");
    assert!(graph.packages.contains_key("math_lib"));
    assert!(graph.packages.contains_key("demo_app"));

    let pass_report = run_tests(&[lib_dir, bin_dir.clone()], None).expect("run scaffolded tests");
    assert_eq!(pass_report.total, 2);
    assert_eq!(pass_report.passed, 2);
    assert_eq!(pass_report.failed, 0);

    write_file(
        &bin_dir.join("src/failing_check.kolv"),
        "@test\nfn test_expected_failure():\n    assert_eq_int(1, 2)\n",
    );
    let fail_report =
        run_tests(&[bin_dir], Some("expected_failure")).expect("run filtered failure");
    assert_eq!(fail_report.total, 1);
    assert_eq!(fail_report.passed, 0);
    assert_eq!(fail_report.failed, 1);
}
