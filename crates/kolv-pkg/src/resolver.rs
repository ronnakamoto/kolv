//! SemVer parsing, workspace/dependency resolution, deterministic DAG layering, and scaffolding.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::PkgError;
use crate::lockfile::{LockedPackage, Lockfile, compute_dir_checksum};
use crate::manifest::{
    BinTarget, DepSpec, LibTarget, Manifest, PackageMeta, RuntimeLinkMode,
    classify_runtime_link_mode,
};

/// Parsed `MAJOR.MINOR.PATCH` semantic version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl SemVer {
    pub fn parse(raw: &str) -> Result<Self, PkgError> {
        let core = raw.trim().split('-').next().unwrap_or(raw.trim());
        let parts: Vec<&str> = core.split('.').collect();
        if parts.is_empty() || parts.len() > 3 {
            return Err(PkgError::Resolve(format!("invalid semver `{raw}`")));
        }
        let major = parts[0]
            .parse::<u64>()
            .map_err(|_| PkgError::Resolve(format!("invalid semver major `{raw}`")))?;
        let minor = parts
            .get(1)
            .map_or(Ok(0), |s| s.parse::<u64>())
            .map_err(|_| PkgError::Resolve(format!("invalid semver minor `{raw}`")))?;
        let patch = parts
            .get(2)
            .map_or(Ok(0), |s| s.parse::<u64>())
            .map_err(|_| PkgError::Resolve(format!("invalid semver patch `{raw}`")))?;
        Ok(Self {
            major,
            minor,
            patch,
        })
    }
}

/// Version constraint supporting `^`, `~`, `=`, `>=`, `<=`, `>`, `<`, `*`, and comma-joined clauses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionReq {
    raw: String,
    clauses: Vec<String>,
}

impl VersionReq {
    pub fn parse(raw: &str) -> Self {
        let clauses = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        Self {
            raw: raw.trim().to_owned(),
            clauses,
        }
    }

    pub fn matches(&self, v: &SemVer) -> Result<bool, PkgError> {
        for clause in &self.clauses {
            if !match_single_clause(clause, v)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn raw(&self) -> &str {
        &self.raw
    }
}

fn match_single_clause(clause: &str, v: &SemVer) -> Result<bool, PkgError> {
    if clause == "*" {
        return Ok(true);
    }
    if let Some(rest) = clause.strip_prefix(">=") {
        return Ok(*v >= SemVer::parse(rest)?);
    }
    if let Some(rest) = clause.strip_prefix("<=") {
        return Ok(*v <= SemVer::parse(rest)?);
    }
    if let Some(rest) = clause.strip_prefix('>') {
        return Ok(*v > SemVer::parse(rest)?);
    }
    if let Some(rest) = clause.strip_prefix('<') {
        return Ok(*v < SemVer::parse(rest)?);
    }
    if let Some(rest) = clause.strip_prefix('=') {
        return Ok(*v == SemVer::parse(rest)?);
    }
    if let Some(rest) = clause.strip_prefix('~') {
        let req = SemVer::parse(rest)?;
        return Ok(*v >= req && v.major == req.major && v.minor == req.minor);
    }
    let clean = clause.strip_prefix('^').unwrap_or(clause);
    let req = SemVer::parse(clean)?;
    if *v < req {
        return Ok(false);
    }
    if req.major > 0 {
        Ok(v.major == req.major)
    } else if req.minor > 0 {
        Ok(v.major == 0 && v.minor == req.minor)
    } else {
        Ok(v.major == 0 && v.minor == 0 && v.patch == req.patch)
    }
}

/// One resolved package node within the build dependency graph.
#[derive(Debug, Clone)]
pub struct PackageNode {
    pub name: String,
    pub version: String,
    pub root: PathBuf,
    pub manifest: Manifest,
    pub source_files: Vec<PathBuf>,
    pub checksum: String,
    pub source_id: String,
    pub direct_deps: Vec<String>,
    pub link_mode: RuntimeLinkMode,
}

/// Topologically layered dependency DAG and deterministic lockfile for a package/workspace.
#[derive(Debug, Clone)]
pub struct WorkspaceGraph {
    pub root: PathBuf,
    pub packages: BTreeMap<String, PackageNode>,
    pub layers: Vec<Vec<String>>,
    pub lockfile: Lockfile,
}

/// Resolves a package or `[workspace]` manifest into deterministic DAG layers and `Lockfile`.
pub fn resolve_workspace(manifest_or_dir: &Path) -> Result<WorkspaceGraph, PkgError> {
    let manifest_path = if manifest_or_dir.is_dir() {
        manifest_or_dir.join("kolv.toml")
    } else {
        manifest_or_dir.to_path_buf()
    };
    let root_dir = manifest_path
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let root_text = fs::read_to_string(&manifest_path)?;
    let root_manifest = Manifest::parse(&root_text)?;

    let mut queue = Vec::new();
    if let Some(ws) = &root_manifest.workspace {
        for member in &ws.members {
            queue.push((root_dir.join(member), format!("path+{member}")));
        }
    }
    if root_manifest.package.is_some() {
        queue.push((root_dir.clone(), "path+.".to_owned()));
    }

    let mut packages = BTreeMap::new();
    let vendor_dir = root_dir.join("vendor");

    while let Some((pkg_dir, src_id)) = queue.pop() {
        let canon = fs::canonicalize(&pkg_dir).unwrap_or(pkg_dir);
        let mpath = canon.join("kolv.toml");
        let text = fs::read_to_string(&mpath)?;
        let manifest = Manifest::parse(&text)?;
        let pkg_meta = manifest
            .package
            .as_ref()
            .ok_or_else(|| PkgError::Resolve(format!("{} missing `[package]`", mpath.display())))?;
        if packages.contains_key(&pkg_meta.name) {
            continue;
        }
        let node = build_package_node(&canon, manifest, src_id)?;
        for (dep_name, spec) in &node.manifest.dependencies {
            let dep_path = locate_dependency(&canon, &vendor_dir, dep_name, spec)?;
            let dep_meta = read_pkg_meta(&dep_path)?;
            if let Some(req_str) = &spec.version {
                let req = VersionReq::parse(req_str);
                let found = SemVer::parse(&dep_meta.version)?;
                if !req.matches(&found)? {
                    return Err(PkgError::Resolve(format!(
                        "`{}` depends on `{dep_name}` `{req_str}`, found `{}`",
                        node.name, dep_meta.version
                    )));
                }
            }
            let dep_src = if let Some(p) = &spec.path {
                format!("path+{p}")
            } else if let Some(g) = &spec.git {
                let tag_or_rev = spec
                    .rev
                    .as_deref()
                    .or(spec.tag.as_deref())
                    .unwrap_or("HEAD");
                format!("git+{g}#{tag_or_rev}")
            } else {
                format!("registry+kolv/{dep_name}@{}", dep_meta.version)
            };
            queue.push((dep_path, dep_src));
        }
        packages.insert(node.name.clone(), node);
    }

    let layers = topo_layers(&packages)?;
    let lockfile = build_lockfile(&packages);
    Ok(WorkspaceGraph {
        root: fs::canonicalize(&root_dir).unwrap_or(root_dir),
        packages,
        layers,
        lockfile,
    })
}

/// Scaffolds a fresh Kolv package (`--lib` or binary) ready to build and test.
pub fn scaffold_new_package(
    parent_dir: &Path,
    name: &str,
    is_lib: bool,
) -> Result<PathBuf, PkgError> {
    if name.trim().is_empty() {
        return Err(PkgError::Manifest(
            "package name cannot be empty".to_owned(),
        ));
    }
    let pkg_dir = parent_dir.join(name);
    let src_dir = pkg_dir.join("src");
    fs::create_dir_all(&src_dir)?;

    let manifest = if is_lib {
        Manifest {
            package: Some(PackageMeta {
                name: name.to_owned(),
                ..PackageMeta::default()
            }),
            lib: Some(LibTarget {
                name: name.replace('-', "_"),
                path: "src/lib.kolv".to_owned(),
            }),
            ..Manifest::default()
        }
    } else {
        Manifest {
            package: Some(PackageMeta {
                name: name.to_owned(),
                ..PackageMeta::default()
            }),
            bins: vec![BinTarget {
                name: name.to_owned(),
                path: "src/main.kolv".to_owned(),
            }],
            ..Manifest::default()
        }
    };
    fs::write(pkg_dir.join("kolv.toml"), manifest.render())?;
    fs::write(pkg_dir.join(".gitignore"), "/.kolv\n/target\n")?;

    let src_body = if is_lib {
        "fn add(a: Int, b: Int) -> Int:\n    return a + b\n\n@test\nfn test_add():\n    assert_eq_int(add(2, 3), 5)\n"
    } else {
        "fn greet_sum(x: Int) -> Int:\n    return x + 1\n\nfn main() -> Int:\n    println(\"hello from kolv\")\n    return greet_sum(41)\n\n@test\nfn test_greet_sum():\n    assert_eq_int(greet_sum(41), 42)\n"
    };
    let entry = if is_lib {
        "src/lib.kolv"
    } else {
        "src/main.kolv"
    };
    fs::write(pkg_dir.join(entry), src_body)?;
    Ok(pkg_dir)
}

/// Inserts or updates a dependency entry cleanly in an existing `kolv.toml`.
pub fn add_dependency_to_manifest(
    manifest_path: &Path,
    dep_name: &str,
    spec: DepSpec,
) -> Result<(), PkgError> {
    let raw = fs::read_to_string(manifest_path)?;
    let mut manifest = Manifest::parse(&raw)?;
    manifest.dependencies.insert(dep_name.to_owned(), spec);
    fs::write(manifest_path, manifest.render())?;
    Ok(())
}

fn build_package_node(
    pkg_dir: &Path,
    manifest: Manifest,
    source_id: String,
) -> Result<PackageNode, PkgError> {
    let pkg = manifest
        .package
        .as_ref()
        .ok_or_else(|| PkgError::Resolve("missing `[package]` metadata".to_owned()))?;
    let mut source_files = Vec::new();
    collect_kolv_sources(pkg_dir, &mut source_files)?;
    source_files.sort();
    let contents: Vec<String> = source_files
        .iter()
        .map(fs::read_to_string)
        .collect::<Result<_, _>>()?;
    let refs: Vec<&str> = contents.iter().map(String::as_str).collect();
    let link_mode = classify_runtime_link_mode(&manifest, &refs);
    let checksum = compute_dir_checksum(pkg_dir)?;
    let direct_deps = manifest.dependencies.keys().cloned().collect();
    Ok(PackageNode {
        name: pkg.name.clone(),
        version: pkg.version.clone(),
        root: pkg_dir.to_path_buf(),
        manifest,
        source_files,
        checksum,
        source_id,
        direct_deps,
        link_mode,
    })
}

fn collect_kolv_sources(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), PkgError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if matches!(name.as_str(), ".git" | ".kolv" | "target" | "vendor") {
            continue;
        }
        if p.is_dir() {
            collect_kolv_sources(&p, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some("kolv") {
            out.push(p);
        }
    }
    Ok(())
}

fn locate_dependency(
    pkg_dir: &Path,
    vendor_dir: &Path,
    dep_name: &str,
    spec: &DepSpec,
) -> Result<PathBuf, PkgError> {
    if let Some(rel) = &spec.path {
        let p = pkg_dir.join(rel);
        if p.join("kolv.toml").exists() {
            return Ok(p);
        }
        return Err(PkgError::Resolve(format!(
            "path dependency `{dep_name}` not found at {}",
            p.display()
        )));
    }
    if vendor_dir.is_dir() {
        let mut matches = Vec::new();
        for entry in fs::read_dir(vendor_dir)? {
            let p = entry?.path();
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if p.is_dir()
                && (fname == dep_name || fname.starts_with(&format!("{dep_name}-")))
                && p.join("kolv.toml").exists()
            {
                matches.push(p);
            }
        }
        matches.sort();
        if let Some(found) = matches.pop() {
            return Ok(found);
        }
    }
    Err(PkgError::Resolve(format!(
        "unresolved dependency `{dep_name}`; specify `path = \"...\"` or vendor into {}",
        vendor_dir.display()
    )))
}

fn read_pkg_meta(pkg_dir: &Path) -> Result<PackageMeta, PkgError> {
    let text = fs::read_to_string(pkg_dir.join("kolv.toml"))?;
    let manifest = Manifest::parse(&text)?;
    manifest.package.ok_or_else(|| {
        PkgError::Resolve(format!(
            "{} missing `[package]` section",
            pkg_dir.join("kolv.toml").display()
        ))
    })
}

fn topo_layers(packages: &BTreeMap<String, PackageNode>) -> Result<Vec<Vec<String>>, PkgError> {
    let mut indegree: BTreeMap<String, usize> = BTreeMap::new();
    let mut rev_edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, node) in packages {
        indegree.insert(name.clone(), node.direct_deps.len());
        for dep in &node.direct_deps {
            rev_edges.entry(dep.clone()).or_default().push(name.clone());
        }
    }

    let mut ready: BTreeSet<String> = indegree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(name, _)| name.clone())
        .collect();
    let mut layers = Vec::new();
    let mut visited = 0usize;

    while !ready.is_empty() {
        let cur_layer: Vec<String> = ready.iter().cloned().collect();
        ready.clear();
        for pkg_name in &cur_layer {
            visited += 1;
            if let Some(dependents) = rev_edges.get(pkg_name) {
                for d in dependents {
                    if let Some(deg) = indegree.get_mut(d) {
                        *deg -= 1;
                        if *deg == 0 {
                            ready.insert(d.clone());
                        }
                    }
                }
            }
        }
        layers.push(cur_layer);
    }

    if visited != packages.len() {
        return Err(PkgError::Resolve(
            "cyclic package dependency detected in workspace".to_owned(),
        ));
    }
    Ok(layers)
}

fn build_lockfile(packages: &BTreeMap<String, PackageNode>) -> Lockfile {
    let mut locked = BTreeMap::new();
    for (name, node) in packages {
        locked.insert(
            name.clone(),
            LockedPackage {
                name: node.name.clone(),
                version: node.version.clone(),
                source: node.source_id.clone(),
                checksum: node.checksum.clone(),
                dependencies: node.direct_deps.clone(),
            },
        );
    }
    Lockfile {
        version: 1,
        packages: locked,
    }
}
