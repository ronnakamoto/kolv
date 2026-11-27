//! Parsing, canonical serialization, and pure-compute vs. runtime classification for `kolv.toml`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use kolv_hir::lower_source;
use kolv_span::FileId;

use crate::PkgError;

/// Links `kolv-rt-sched` only when I/O, HTTP, or `sync.parallel` concurrency is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RuntimeLinkMode {
    ZeroRuntime,
    SchedRuntime,
}

/// Package metadata header (`[package]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageMeta {
    pub name: String,
    pub version: String,
    pub edition: String,
    pub license: String,
}

impl Default for PackageMeta {
    fn default() -> Self {
        Self {
            name: String::new(),
            version: "0.1.0".to_owned(),
            edition: "2026".to_owned(),
            license: "MIT OR Apache-2.0".to_owned(),
        }
    }
}

/// Multi-crate workspace member declarations (`[workspace]`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WorkspaceMeta {
    pub members: Vec<String>,
}

/// Library compilation target (`[lib]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibTarget {
    pub name: String,
    pub path: String,
}

/// Binary compilation target (`[[bin]]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinTarget {
    pub name: String,
    pub path: String,
}

/// Dependency constraint from version, local path, or git repository/tag/rev.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DepSpec {
    pub version: Option<String>,
    pub path: Option<String>,
    pub git: Option<String>,
    pub tag: Option<String>,
    pub rev: Option<String>,
    pub features: Vec<String>,
    pub optional: bool,
}

/// Parsed representation of `kolv.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Manifest {
    pub package: Option<PackageMeta>,
    pub workspace: Option<WorkspaceMeta>,
    pub lib: Option<LibTarget>,
    pub bins: Vec<BinTarget>,
    pub dependencies: BTreeMap<String, DepSpec>,
    pub features: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Section {
    Root,
    Package,
    Workspace,
    Lib,
    Bin,
    Dependencies,
    Features,
}

impl Manifest {
    /// Parses a `kolv.toml` string with explicit validation of sections and values.
    pub fn parse(src: &str) -> Result<Self, PkgError> {
        let mut out = Self::default();
        let mut section = Section::Root;
        let mut current_bin: Option<BinTarget> = None;

        for (idx, raw_line) in src.lines().enumerate() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') {
                flush_bin(&mut out, &mut current_bin);
                section = parse_section_header(line, idx + 1, &mut out, &mut current_bin)?;
                continue;
            }
            let (key, val) = split_key_value(line, idx + 1)?;
            apply_entry(&section, key, val, idx + 1, &mut out, current_bin.as_mut())?;
        }
        flush_bin(&mut out, &mut current_bin);

        if out.package.is_none() && out.workspace.is_none() {
            return Err(PkgError::Manifest(
                "manifest must define `[package]` or `[workspace]`".to_owned(),
            ));
        }
        if let Some(pkg) = &out.package
            && pkg.name.is_empty()
        {
            return Err(PkgError::Manifest(
                "`[package]` requires non-empty `name`".to_owned(),
            ));
        }
        Ok(out)
    }

    /// Serializes `self` into deterministic, canonically ordered TOML text.
    pub fn render(&self) -> String {
        let mut out = String::new();
        if let Some(pkg) = &self.package {
            out.push_str("[package]\n");
            let _ = writeln!(out, "name = {}", quote_toml(&pkg.name));
            let _ = writeln!(out, "version = {}", quote_toml(&pkg.version));
            let _ = writeln!(out, "edition = {}", quote_toml(&pkg.edition));
            if !pkg.license.is_empty() {
                let _ = writeln!(out, "license = {}", quote_toml(&pkg.license));
            }
        }
        if let Some(ws) = &self.workspace {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[workspace]\n");
            let items: Vec<String> = ws.members.iter().map(|m| quote_toml(m)).collect();
            let _ = writeln!(out, "members = [{}]", items.join(", "));
        }
        if let Some(lib) = &self.lib {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[lib]\n");
            let _ = writeln!(out, "name = {}", quote_toml(&lib.name));
            let _ = writeln!(out, "path = {}", quote_toml(&lib.path));
        }
        for bin in &self.bins {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[[bin]]\n");
            let _ = writeln!(out, "name = {}", quote_toml(&bin.name));
            let _ = writeln!(out, "path = {}", quote_toml(&bin.path));
        }
        if !self.dependencies.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[dependencies]\n");
            for (dep, spec) in &self.dependencies {
                let _ = writeln!(out, "{dep} = {}", render_dep_spec(spec));
            }
        }
        if !self.features.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[features]\n");
            for (feat, enabled) in &self.features {
                let items: Vec<String> = enabled.iter().map(|s| quote_toml(s)).collect();
                let _ = writeln!(out, "{feat} = [{}]", items.join(", "));
            }
        }
        out
    }
}

/// Determines whether a package requires `kolv-rt-sched` or stays compatible with zero-runtime targets.
pub fn classify_runtime_link_mode(manifest: &Manifest, sources: &[&str]) -> RuntimeLinkMode {
    for dep_name in manifest.dependencies.keys() {
        if matches!(dep_name.as_str(), "io" | "http" | "kolv-io" | "kolv-http") {
            return RuntimeLinkMode::SchedRuntime;
        }
    }
    for (idx, src) in sources.iter().enumerate() {
        let lowered = lower_source(FileId(idx as u32 + 1), src);
        for imp in &lowered.module.imports {
            let joined = imp.path.join(".");
            if imp
                .path
                .first()
                .is_some_and(|head| matches!(head.as_str(), "io" | "http"))
                || joined.starts_with("sync.parallel")
                || imp.items.iter().any(|it| it == "parallel")
            {
                return RuntimeLinkMode::SchedRuntime;
            }
        }
        if src.contains("parallel.scope(") || src.contains("File.create(") {
            return RuntimeLinkMode::SchedRuntime;
        }
    }
    RuntimeLinkMode::ZeroRuntime
}

fn flush_bin(out: &mut Manifest, current: &mut Option<BinTarget>) {
    if let Some(bin) = current.take() {
        out.bins.push(bin);
    }
}

fn parse_section_header(
    line: &str,
    line_no: usize,
    out: &mut Manifest,
    current_bin: &mut Option<BinTarget>,
) -> Result<Section, PkgError> {
    if line == "[[bin]]" {
        *current_bin = Some(BinTarget {
            name: String::new(),
            path: "src/main.kolv".to_owned(),
        });
        return Ok(Section::Bin);
    }
    let inner = line
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .map(str::trim)
        .ok_or_else(|| PkgError::Manifest(format!("line {line_no}: malformed header `{line}`")))?;
    match inner {
        "package" => {
            if out.package.is_none() {
                out.package = Some(PackageMeta::default());
            }
            Ok(Section::Package)
        }
        "workspace" => {
            if out.workspace.is_none() {
                out.workspace = Some(WorkspaceMeta::default());
            }
            Ok(Section::Workspace)
        }
        "lib" => {
            if out.lib.is_none() {
                out.lib = Some(LibTarget {
                    name: String::new(),
                    path: "src/lib.kolv".to_owned(),
                });
            }
            Ok(Section::Lib)
        }
        "dependencies" => Ok(Section::Dependencies),
        "features" => Ok(Section::Features),
        other => Err(PkgError::Manifest(format!(
            "line {line_no}: unknown section `[{other}]`"
        ))),
    }
}

fn apply_entry(
    section: &Section,
    key: &str,
    val: &str,
    line_no: usize,
    out: &mut Manifest,
    current_bin: Option<&mut BinTarget>,
) -> Result<(), PkgError> {
    match section {
        Section::Root => Err(PkgError::Manifest(format!(
            "line {line_no}: key `{key}` outside section"
        ))),
        Section::Package => {
            let pkg = out
                .package
                .as_mut()
                .ok_or_else(|| PkgError::Manifest("missing [package]".to_owned()))?;
            let s = parse_toml_string(val, line_no)?;
            match key {
                "name" => pkg.name = s,
                "version" => pkg.version = s,
                "edition" => pkg.edition = s,
                "license" => pkg.license = s,
                _ => {
                    return Err(PkgError::Manifest(format!(
                        "line {line_no}: unknown `[package]` field `{key}`"
                    )));
                }
            }
            Ok(())
        }
        Section::Workspace => {
            let ws = out
                .workspace
                .as_mut()
                .ok_or_else(|| PkgError::Manifest("missing [workspace]".to_owned()))?;
            if key == "members" {
                ws.members = parse_string_array(val, line_no)?;
                Ok(())
            } else {
                Err(PkgError::Manifest(format!(
                    "line {line_no}: unknown `[workspace]` field `{key}`"
                )))
            }
        }
        Section::Lib => {
            let lib = out
                .lib
                .as_mut()
                .ok_or_else(|| PkgError::Manifest("missing [lib]".to_owned()))?;
            let s = parse_toml_string(val, line_no)?;
            match key {
                "name" => lib.name = s,
                "path" => lib.path = s,
                _ => {
                    return Err(PkgError::Manifest(format!(
                        "line {line_no}: unknown `[lib]` field `{key}`"
                    )));
                }
            }
            Ok(())
        }
        Section::Bin => {
            let bin = current_bin
                .ok_or_else(|| PkgError::Manifest("missing [[bin]] block".to_owned()))?;
            let s = parse_toml_string(val, line_no)?;
            match key {
                "name" => bin.name = s,
                "path" => bin.path = s,
                _ => {
                    return Err(PkgError::Manifest(format!(
                        "line {line_no}: unknown `[[bin]]` field `{key}`"
                    )));
                }
            }
            Ok(())
        }
        Section::Dependencies => {
            out.dependencies
                .insert(key.to_owned(), parse_dep_spec(val, line_no)?);
            Ok(())
        }
        Section::Features => {
            out.features
                .insert(key.to_owned(), parse_string_array(val, line_no)?);
            Ok(())
        }
    }
}

fn parse_dep_spec(val: &str, line_no: usize) -> Result<DepSpec, PkgError> {
    let trimmed = val.trim();
    if trimmed.starts_with('"') {
        return Ok(DepSpec {
            version: Some(parse_toml_string(trimmed, line_no)?),
            ..DepSpec::default()
        });
    }
    let body = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| {
            PkgError::Manifest(format!(
                "line {line_no}: expected version string or inline table `{trimmed}`"
            ))
        })?;
    let mut spec = DepSpec::default();
    for part in split_top_level_commas(body) {
        let entry = part.trim();
        if entry.is_empty() {
            continue;
        }
        let (k, v) = split_key_value(entry, line_no)?;
        match k {
            "version" => spec.version = Some(parse_toml_string(v, line_no)?),
            "path" => spec.path = Some(parse_toml_string(v, line_no)?),
            "git" => spec.git = Some(parse_toml_string(v, line_no)?),
            "tag" => spec.tag = Some(parse_toml_string(v, line_no)?),
            "rev" => spec.rev = Some(parse_toml_string(v, line_no)?),
            "features" => spec.features = parse_string_array(v, line_no)?,
            "optional" => spec.optional = parse_toml_bool(v, line_no)?,
            other => {
                return Err(PkgError::Manifest(format!(
                    "line {line_no}: unknown dependency field `{other}`"
                )));
            }
        }
    }
    Ok(spec)
}

fn render_dep_spec(spec: &DepSpec) -> String {
    let mut fields = Vec::new();
    if let Some(v) = &spec.version {
        fields.push(format!("version = {}", quote_toml(v)));
    }
    if let Some(p) = &spec.path {
        fields.push(format!("path = {}", quote_toml(p)));
    }
    if let Some(g) = &spec.git {
        fields.push(format!("git = {}", quote_toml(g)));
    }
    if let Some(t) = &spec.tag {
        fields.push(format!("tag = {}", quote_toml(t)));
    }
    if let Some(r) = &spec.rev {
        fields.push(format!("rev = {}", quote_toml(r)));
    }
    if !spec.features.is_empty() {
        let fs: Vec<String> = spec.features.iter().map(|s| quote_toml(s)).collect();
        fields.push(format!("features = [{}]", fs.join(", ")));
    }
    if spec.optional {
        fields.push("optional = true".to_owned());
    }
    if fields.len() == 1 && spec.version.is_some() {
        return quote_toml(spec.version.as_deref().unwrap_or_default());
    }
    format!("{{ {} }}", fields.join(", "))
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
        } else if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return &line[..idx];
        }
    }
    line
}

fn split_key_value(s: &str, line_no: usize) -> Result<(&str, &str), PkgError> {
    let Some((k, v)) = s.split_once('=') else {
        return Err(PkgError::Manifest(format!(
            "line {line_no}: expected `key = value` in `{s}`"
        )));
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(PkgError::Manifest(format!("line {line_no}: empty key")));
    }
    Ok((key, v.trim()))
}

fn parse_toml_string(val: &str, line_no: usize) -> Result<String, PkgError> {
    let inner = val
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| {
            PkgError::Manifest(format!("line {line_no}: expected quoted string in `{val}`"))
        })?;
    Ok(inner.replace("\\\"", "\"").replace("\\\\", "\\"))
}

fn parse_toml_bool(val: &str, line_no: usize) -> Result<bool, PkgError> {
    match val.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(PkgError::Manifest(format!(
            "line {line_no}: expected boolean, got `{other}`"
        ))),
    }
}

fn parse_string_array(val: &str, line_no: usize) -> Result<Vec<String>, PkgError> {
    let inner = val
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| PkgError::Manifest(format!("line {line_no}: expected array in `{val}`")))?;
    let mut items = Vec::new();
    for part in split_top_level_commas(inner) {
        let p = part.trim();
        if !p.is_empty() {
            items.push(parse_toml_string(p, line_no)?);
        }
    }
    Ok(items)
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut bracket_depth = 0usize;
    let mut escaped = false;

    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '[' if !in_quotes => bracket_depth += 1,
            ']' if !in_quotes && bracket_depth > 0 => bracket_depth -= 1,
            ',' if !in_quotes && bracket_depth == 0 => {
                out.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

fn quote_toml(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}
