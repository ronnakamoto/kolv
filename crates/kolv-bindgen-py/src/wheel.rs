//! Native CPython extension compilation, static runtime linking, and PEP 427 `.whl` packaging.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use kolv_codegen_cranelift::emit_aot_object;
use kolv_codegen_llvm::{BackendMode, compile_source_to_mir, emit_release_artifact};
use kolv_pkg::{RuntimeLinkMode, sha256_hex};
use kolv_span::FileId;

use crate::BindgenError;
use crate::emit_c::emit_cpython_shim;
use crate::inspect::{PyModuleSpec, inspect_module};
use crate::pyi::emit_pyi_stubs;

static BUILD_SEQ: AtomicU64 = AtomicU64::new(0);

/// Detected target Python interpreter environment and wheel compatibility tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonEnv {
    pub python_exe: PathBuf,
    pub version: String,
    pub py_tag: String,
    pub abi_tag: String,
    pub plat_tag: String,
    pub ext_suffix: String,
    pub include_dir: PathBuf,
    pub gil_disabled: bool,
}

/// Configuration options for `kolv bind python`.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct BindgenOptions {
    pub module_name: Option<String>,
    pub version: String,
    pub out_dir: PathBuf,
    pub release: bool,
    pub editable: bool,
    pub install: bool,
    pub python_exe: Option<PathBuf>,
    pub emit_c_shim: bool,
}

impl Default for BindgenOptions {
    fn default() -> Self {
        Self {
            module_name: None,
            version: "0.1.0".to_owned(),
            out_dir: PathBuf::from("dist"),
            release: false,
            editable: false,
            install: false,
            python_exe: None,
            emit_c_shim: false,
        }
    }
}

/// Build outputs produced by [`build_python_extension`].
#[derive(Debug, Clone)]
pub struct BindgenArtifact {
    pub module_name: String,
    pub wheel_path: Option<PathBuf>,
    pub extension_path: PathBuf,
    pub pyi_path: PathBuf,
    pub c_shim_path: Option<PathBuf>,
    pub link_mode: RuntimeLinkMode,
    pub gil_disabled: bool,
    pub py_tag: String,
    pub abi_tag: String,
    pub plat_tag: String,
}

/// Probes the target Python interpreter for C-API headers, `EXT_SUFFIX`, and PEP 703 flags.
pub fn probe_python_env(python_exe: Option<&Path>) -> Result<PythonEnv, BindgenError> {
    let exe = python_exe.map_or_else(|| PathBuf::from("python3"), Path::to_path_buf);
    let script = concat!(
        "import sys, sysconfig\n",
        "print(sys.executable)\n",
        "print(f'{sys.version_info.major}.{sys.version_info.minor}')\n",
        "print(f'cp{sys.version_info.major}{sys.version_info.minor}')\n",
        "print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')\n",
        "print(sysconfig.get_path('include') or '')\n",
        "print(str(sysconfig.get_config_var('Py_GIL_DISABLED') or 0))\n",
        "print(sysconfig.get_platform().replace('-', '_').replace('.', '_'))\n",
    );
    let output = Command::new(&exe)
        .arg("-c")
        .arg(script)
        .output()
        .map_err(|e| {
            BindgenError::PythonToolchain(format!("failed running {}: {e}", exe.display()))
        })?;
    if !output.status.success() {
        return Err(BindgenError::PythonToolchain(format!(
            "python probe failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    if lines.len() < 7 {
        return Err(BindgenError::PythonToolchain(format!(
            "unexpected python probe output: {text}"
        )));
    }
    let py_tag = lines[2].to_owned();
    let gil_disabled = lines[5] == "1" || lines[5].eq_ignore_ascii_case("true");
    let abi_tag = if gil_disabled {
        format!("{py_tag}t")
    } else {
        py_tag.clone()
    };
    Ok(PythonEnv {
        python_exe: PathBuf::from(lines[0]),
        version: lines[1].to_owned(),
        py_tag,
        abi_tag,
        plat_tag: normalize_platform_tag(lines[6]),
        ext_suffix: lines[3].to_owned(),
        include_dir: PathBuf::from(lines[4]),
        gil_disabled,
    })
}

fn normalize_platform_tag(raw: &str) -> String {
    if cfg!(target_os = "macos") && raw.contains("arm64") {
        // Accept standard macOS arm64 platform tags produced by sysconfig.
        return raw.to_owned();
    }
    if cfg!(target_os = "linux") && raw == "linux_x86_64" {
        return "manylinux_2_17_x86_64".to_owned();
    }
    if cfg!(target_os = "linux") && raw == "linux_aarch64" {
        return "manylinux_2_17_aarch64".to_owned();
    }
    raw.to_owned()
}

/// Compiles `source_path`, links the CPython extension shim, writes `.pyi` stubs, and packages a `.whl`.
pub fn build_python_extension(
    source_path: &Path,
    opts: &BindgenOptions,
) -> Result<BindgenArtifact, BindgenError> {
    let source = fs::read_to_string(source_path)?;
    let module_name = opts.module_name.clone().unwrap_or_else(|| {
        let stem = source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("kolv_ext");
        normalize_module_name(stem)
    });

    let env = probe_python_env(opts.python_exe.as_deref())?;
    let spec = inspect_module(&module_name, &source)?;
    let shim_src = emit_cpython_shim(&spec);
    let pyi_src = emit_pyi_stubs(&spec);

    let obj_bytes = compile_kolv_object(&module_name, &source, opts.release)?;
    let workspace = find_workspace_root(source_path)?;
    let need_sched = spec.link_mode == RuntimeLinkMode::SchedRuntime;
    let rt_libs = locate_or_build_runtime_libs(&workspace, opts.release, need_sched)?;

    fs::create_dir_all(&opts.out_dir)?;
    let seq = BUILD_SEQ.fetch_add(1, Ordering::Relaxed);
    let work_dir = std::env::temp_dir().join(format!("kolv_bind_py_{}_{seq}", std::process::id()));
    fs::create_dir_all(&work_dir)?;

    let res = build_in_work_dir(
        source_path,
        &work_dir,
        &module_name,
        &spec,
        &shim_src,
        &pyi_src,
        &obj_bytes,
        &rt_libs,
        &env,
        opts,
    );
    let _ = fs::remove_dir_all(&work_dir);
    res
}

#[allow(clippy::too_many_arguments)]
fn build_in_work_dir(
    source_path: &Path,
    work_dir: &Path,
    module_name: &str,
    spec: &PyModuleSpec,
    shim_src: &str,
    pyi_src: &str,
    obj_bytes: &[u8],
    rt_libs: &[PathBuf],
    env: &PythonEnv,
    opts: &BindgenOptions,
) -> Result<BindgenArtifact, BindgenError> {
    let obj_path = work_dir.join(format!("{module_name}.o"));
    let c_path = work_dir.join(format!("{module_name}_shim.c"));
    let ext_filename = format!("{module_name}{}", env.ext_suffix);
    let so_path = opts.out_dir.join(&ext_filename);

    fs::write(&obj_path, obj_bytes)?;
    fs::write(&c_path, shim_src)?;

    link_extension_module(&obj_path, &c_path, rt_libs, env, &so_path, opts.release)?;

    let pyi_path = opts.out_dir.join(format!("{module_name}.pyi"));
    fs::write(&pyi_path, pyi_src)?;

    let c_shim_path = if opts.emit_c_shim {
        let p = opts.out_dir.join(format!("{module_name}_shim.c"));
        fs::write(&p, shim_src)?;
        Some(p)
    } else {
        None
    };

    if opts.editable
        && let Some(parent) = source_path.parent()
    {
        fs::copy(&so_path, parent.join(&ext_filename))?;
        fs::write(parent.join(format!("{module_name}.pyi")), pyi_src)?;
    }

    let so_bytes = fs::read(&so_path)?;
    let wheel_name = format!(
        "{}-{}-{}-{}-{}.whl",
        module_name, opts.version, env.py_tag, env.abi_tag, env.plat_tag
    );
    let wheel_path = opts.out_dir.join(wheel_name);
    write_pep427_wheel(
        &wheel_path,
        module_name,
        &opts.version,
        &ext_filename,
        &so_bytes,
        pyi_src.as_bytes(),
        env,
    )?;

    if opts.install {
        pip_install_wheel(&env.python_exe, &wheel_path)?;
    }

    Ok(BindgenArtifact {
        module_name: module_name.to_owned(),
        wheel_path: Some(wheel_path),
        extension_path: so_path,
        pyi_path,
        c_shim_path,
        link_mode: spec.link_mode,
        gil_disabled: env.gil_disabled,
        py_tag: env.py_tag.clone(),
        abi_tag: env.abi_tag.clone(),
        plat_tag: env.plat_tag.clone(),
    })
}

fn compile_kolv_object(
    module_name: &str,
    source: &str,
    release: bool,
) -> Result<Vec<u8>, BindgenError> {
    let mir = compile_source_to_mir(FileId(0), source)
        .map_err(|e| BindgenError::Codegen(e.to_string()))?;
    if release {
        let rel = emit_release_artifact(module_name, &mir, BackendMode::LlvmRelease, false, false)
            .map_err(|e| BindgenError::Codegen(e.to_string()))?;
        Ok(rel.object_bytes)
    } else {
        let aot =
            emit_aot_object(module_name, &mir).map_err(|e| BindgenError::Codegen(e.to_string()))?;
        Ok(aot.object_bytes)
    }
}

fn link_extension_module(
    obj_path: &Path,
    c_path: &Path,
    rt_libs: &[PathBuf],
    env: &PythonEnv,
    out_so: &Path,
    release: bool,
) -> Result<(), BindgenError> {
    let cc = std::env::var("CC").unwrap_or_else(|_| "clang".to_owned());
    let mut cmd = Command::new(&cc);
    cmd.arg(if release { "-O3" } else { "-O2" })
        .arg("-std=c99")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-I")
        .arg(&env.include_dir);

    if env.gil_disabled {
        cmd.arg("-DPy_GIL_DISABLED=1");
    }

    if cfg!(target_os = "macos") {
        cmd.arg("-bundle").arg("-undefined").arg("dynamic_lookup");
    } else {
        cmd.arg("-shared").arg("-fPIC");
    }

    cmd.arg(c_path).arg(obj_path);
    for lib in rt_libs {
        cmd.arg(lib);
    }
    cmd.arg("-o").arg(out_so);

    let output = cmd
        .output()
        .map_err(|e| BindgenError::Codegen(format!("failed invoking linker `{cc}`: {e}")))?;
    if !output.status.success() {
        return Err(BindgenError::Codegen(format!(
            "extension link failed ({cc}):\n{}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(())
}

fn locate_or_build_runtime_libs(
    workspace_root: &Path,
    release: bool,
    need_sched: bool,
) -> Result<Vec<PathBuf>, BindgenError> {
    let core = find_or_build_staticlib(workspace_root, "kolv-rt-core", "kolv_rt_core", release)?;
    if !need_sched {
        return Ok(vec![core]);
    }
    let sched = find_or_build_staticlib(workspace_root, "kolv-rt-sched", "kolv_rt_sched", release)?;
    Ok(vec![sched, core])
}

fn find_or_build_staticlib(
    workspace_root: &Path,
    pkg_name: &str,
    lib_stem: &str,
    release: bool,
) -> Result<PathBuf, BindgenError> {
    let profile = if release { "release" } else { "debug" };
    let fname = format!("lib{lib_stem}.a");
    let candidates = [
        workspace_root.join("target").join(profile).join(&fname),
        workspace_root
            .join("target")
            .join("bindgen-rt")
            .join(profile)
            .join(&fname),
        workspace_root.join("target").join("debug").join(&fname),
        workspace_root.join("target").join("release").join(&fname),
    ];
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }

    let rt_target = workspace_root.join("target").join("bindgen-rt");
    let manifest = workspace_root.join("Cargo.toml");
    let mut cmd = Command::new("cargo");
    cmd.arg("build")
        .arg("--manifest-path")
        .arg(&manifest)
        .arg("-p")
        .arg(pkg_name)
        .arg("--target-dir")
        .arg(&rt_target);
    if release {
        cmd.arg("--release");
    }
    let out = cmd.output().map_err(|e| {
        BindgenError::Codegen(format!("failed running cargo build for {pkg_name}: {e}"))
    })?;
    if !out.status.success() {
        return Err(BindgenError::Codegen(format!(
            "building runtime staticlib `{pkg_name}` failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let built = rt_target.join(profile).join(&fname);
    if !built.is_file() {
        return Err(BindgenError::Codegen(format!(
            "runtime staticlib missing after build: {}",
            built.display()
        )));
    }
    Ok(built)
}

fn find_workspace_root(start: &Path) -> Result<PathBuf, BindgenError> {
    let mut seeds = Vec::new();
    if let Ok(abs) = fs::canonicalize(start) {
        seeds.push(abs);
    }
    if let Ok(cwd) = std::env::current_dir() {
        seeds.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        seeds.push(exe);
    }
    if let Some(dir) = option_env!("CARGO_MANIFEST_DIR") {
        seeds.push(PathBuf::from(dir));
    }

    for seed in seeds {
        let mut cur = if seed.is_file() {
            seed.parent().map(Path::to_path_buf)
        } else {
            Some(seed)
        };
        while let Some(dir) = cur {
            if dir.join("Cargo.toml").is_file()
                && dir.join("runtime/kolv-rt-core/Cargo.toml").is_file()
            {
                return Ok(dir);
            }
            cur = dir.parent().map(Path::to_path_buf);
        }
    }
    Err(BindgenError::Codegen(
        "could not locate kolv workspace root (runtime/kolv-rt-core/Cargo.toml)".to_owned(),
    ))
}

fn pip_install_wheel(python_exe: &Path, wheel_path: &Path) -> Result<(), BindgenError> {
    let output = Command::new(python_exe)
        .args([
            "-m",
            "pip",
            "install",
            "--force-reinstall",
            "--no-deps",
            "--no-index",
        ])
        .arg(wheel_path)
        .output()
        .map_err(|e| BindgenError::PythonToolchain(format!("failed running pip install: {e}")))?;
    if !output.status.success() {
        return Err(BindgenError::PythonToolchain(format!(
            "pip install failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(())
}

fn normalize_module_name(stem: &str) -> String {
    let mut out = String::with_capacity(stem.len());
    for (idx, ch) in stem.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if idx == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "kolv_ext".to_owned()
    } else {
        out
    }
}

fn write_pep427_wheel(
    wheel_path: &Path,
    module_name: &str,
    version: &str,
    ext_filename: &str,
    ext_bytes: &[u8],
    pyi_bytes: &[u8],
    env: &PythonEnv,
) -> Result<(), BindgenError> {
    let dist_info = format!("{module_name}-{version}.dist-info");
    let tag = format!("{}-{}-{}", env.py_tag, env.abi_tag, env.plat_tag);
    let metadata = format!(
        "Metadata-Version: 2.1\nName: {module_name}\nVersion: {version}\nSummary: Native Kolv extension module\n"
    );
    let wheel_meta = format!(
        "Wheel-Version: 1.0\nGenerator: kolv-bindgen-py (0.1.0)\nRoot-Is-Purelib: false\nTag: {tag}\n"
    );
    let top_level = format!("{module_name}\n");
    let pyi_filename = format!("{module_name}.pyi");

    let mut entries: Vec<(String, Vec<u8>, u32)> = vec![
        (ext_filename.to_owned(), ext_bytes.to_vec(), 0o10_0755),
        (pyi_filename, pyi_bytes.to_vec(), 0o10_0644),
        (
            format!("{dist_info}/METADATA"),
            metadata.into_bytes(),
            0o10_0644,
        ),
        (
            format!("{dist_info}/WHEEL"),
            wheel_meta.into_bytes(),
            0o10_0644,
        ),
        (
            format!("{dist_info}/top_level.txt"),
            top_level.into_bytes(),
            0o10_0644,
        ),
    ];

    let record_name = format!("{dist_info}/RECORD");
    let mut record = String::new();
    for (name, data, _) in &entries {
        let digest = sha256_base64url(data);
        let _ = writeln!(record, "{name},sha256={digest},{}", data.len());
    }
    let _ = writeln!(record, "{record_name},,");
    entries.push((record_name, record.into_bytes(), 0o10_0644));

    let zip_bytes = encode_deterministic_zip(&entries)?;
    fs::write(wheel_path, zip_bytes)?;
    Ok(())
}

fn encode_deterministic_zip(entries: &[(String, Vec<u8>, u32)]) -> Result<Vec<u8>, BindgenError> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for (name, data, mode) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| BindgenError::Codegen("zip entry path too long".to_owned()))?;
        let data_len = u32::try_from(data.len())
            .map_err(|_| BindgenError::Codegen("zip entry exceeds 4 GiB limit".to_owned()))?;
        let offset = u32::try_from(out.len())
            .map_err(|_| BindgenError::Codegen("zip archive exceeds 4 GiB limit".to_owned()))?;
        let crc = crc32_ieee(data);

        // Local file header (STORE, deterministic 1980-01-01 timestamp)
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0x0021u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&((3u16 << 8) | 0x0014_u16).to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0x0021u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&data_len.to_le_bytes());
        central.extend_from_slice(&data_len.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&(*mode << 16).to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = u32::try_from(out.len())
        .map_err(|_| BindgenError::Codegen("zip central directory offset overflow".to_owned()))?;
    let cd_size = u32::try_from(central.len())
        .map_err(|_| BindgenError::Codegen("zip central directory size overflow".to_owned()))?;
    let count = u16::try_from(entries.len())
        .map_err(|_| BindgenError::Codegen("too many wheel entries".to_owned()))?;

    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    Ok(out)
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

fn sha256_base64url(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let hex = sha256_hex(data);
    let raw: Vec<u8> = hex
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .filter_map(|pair| {
            std::str::from_utf8(pair)
                .ok()
                .and_then(|s| u8::from_str_radix(s, 16).ok())
        })
        .collect();
    let mut out = String::with_capacity(44);
    let mut i = 0;
    while i < raw.len() {
        let b0 = usize::from(raw[i]);
        let b1 = raw.get(i + 1).copied().map(usize::from);
        let b2 = raw.get(i + 2).copied().map(usize::from);
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1.unwrap_or(0) >> 4)] as char);
        if let Some(v1) = b1 {
            out.push(TABLE[((v1 & 0x0f) << 2) | (b2.unwrap_or(0) >> 6)] as char);
            if let Some(v2) = b2 {
                out.push(TABLE[v2 & 0x3f] as char);
            }
        }
        i += 3;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspects_exports_stubs_and_minimal_link_mode() {
        let src = r"
@py_export
fn dot_sum(xs: in Slice[F64], n: Int) -> F64:
    var s: F64 = 0.0
    for i in 0..n:
        s += xs[i]
    return s
";
        let spec = inspect_module("math_ext", src).expect("inspect");
        assert_eq!(spec.link_mode, RuntimeLinkMode::ZeroRuntime);
        assert_eq!(spec.functions.len(), 1);
        let shim = emit_cpython_shim(&spec);
        assert!(shim.contains("Py_MOD_GIL_NOT_USED"));
        assert!(shim.contains("pywrap_dot_sum"));
        let pyi = emit_pyi_stubs(&spec);
        assert!(pyi.contains("def dot_sum(xs: Buffer, n: int) -> float: ..."));
    }

    #[test]
    fn builds_importable_wheel_and_verifies_zip() {
        let dir = std::env::temp_dir().join(format!("kolv_py_whl_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src_dir = dir.join("src");
        let out_dir = dir.join("dist");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        let kolv_path = src_dir.join("mini_math.kolv");
        fs::write(
            &kolv_path,
            concat!(
                "@py_export\n",
                "fn add_mul(a: Int, b: Int) -> Int:\n",
                "    return a + b * 2\n",
            ),
        )
        .expect("write kolv");

        let artifact = build_python_extension(
            &kolv_path,
            &BindgenOptions {
                module_name: Some("mini_math".to_owned()),
                version: "0.1.0".to_owned(),
                out_dir: out_dir.clone(),
                release: false,
                editable: false,
                install: false,
                python_exe: None,
                emit_c_shim: true,
            },
        )
        .expect("build wheel");

        assert_eq!(artifact.link_mode, RuntimeLinkMode::ZeroRuntime);
        let whl = artifact.wheel_path.expect("wheel path");
        assert!(whl.is_file());
        assert!(artifact.pyi_path.is_file());

        let check = Command::new("python3")
            .arg("-c")
            .arg(format!(
                concat!(
                    "import sys, zipfile\n",
                    "with zipfile.ZipFile(r'{whl}') as z:\n",
                    "    assert z.testzip() is None\n",
                    "sys.path.insert(0, r'{out}')\n",
                    "import mini_math\n",
                    "assert mini_math.add_mul(3, 5) == 13\n",
                    "assert mini_math.__kolv_runtime_mode__ == 'zero_runtime'\n",
                ),
                whl = whl.display(),
                out = out_dir.display(),
            ))
            .output()
            .expect("run python3");
        let _ = fs::remove_dir_all(&dir);
        assert!(
            check.status.success(),
            "python check failed: {}",
            String::from_utf8_lossy(&check.stderr)
        );
    }
}
