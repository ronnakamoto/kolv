//! `kolv bind` CLI subcommand wiring (Python wheels, `.pyi` stubs, and free-threaded C-API extensions).

use std::fmt::Write as _;
use std::path::PathBuf;

use clap::{Arg, ArgAction, ArgMatches, Command};
use kolv_bindgen_py::{BindgenOptions, build_python_extension};
use kolv_pkg::RuntimeLinkMode;

use crate::runner::CliOutcome;

/// Constructs the `kolv bind` subcommand tree.
pub fn bind_subcommand() -> Command {
    Command::new("bind")
        .about("Generate native language bindings from Kolv source modules")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(
            Command::new("python")
                .about("Compile a CPython 3.12+ / PEP 703 free-threaded wheel and `.pyi` stubs")
                .arg(
                    Arg::new("input")
                        .required(true)
                        .help("Path to Kolv source file (`.kolv`)"),
                )
                .arg(
                    Arg::new("name")
                        .long("name")
                        .help("Override exported Python extension module name"),
                )
                .arg(
                    Arg::new("version")
                        .long("version")
                        .default_value("0.1.0")
                        .help("Wheel distribution version"),
                )
                .arg(
                    Arg::new("out")
                        .long("out")
                        .default_value("dist")
                        .help("Output directory for `.whl`, native extension, and `.pyi` stubs"),
                )
                .arg(
                    Arg::new("release")
                        .long("release")
                        .action(ArgAction::SetTrue)
                        .help("Compile Kolv kernels through LLVM `-O3` release backend"),
                )
                .arg(
                    Arg::new("editable")
                        .long("editable")
                        .action(ArgAction::SetTrue)
                        .help("Also copy compiled extension + `.pyi` alongside source file"),
                )
                .arg(
                    Arg::new("install")
                        .long("install")
                        .action(ArgAction::SetTrue)
                        .help("Install built wheel into the target Python environment via `pip`"),
                )
                .arg(
                    Arg::new("python")
                        .long("python")
                        .help("Path to target Python interpreter (default: `python3`)"),
                )
                .arg(
                    Arg::new("emit-c-shim")
                        .long("emit-c-shim")
                        .action(ArgAction::SetTrue)
                        .help("Keep generated C99 CPython shim alongside wheel outputs"),
                ),
        )
}

/// Dispatches parsed `kolv bind` arguments and returns a structured CLI outcome.
pub fn run_bind_matches(matches: &ArgMatches) -> CliOutcome {
    match matches.subcommand() {
        Some(("python", sub)) => run_bind_python(sub),
        _ => CliOutcome {
            exit_code: 1,
            stdout: String::new(),
            stderr: "error: unsupported `kolv bind` target\n".to_owned(),
        },
    }
}

fn run_bind_python(matches: &ArgMatches) -> CliOutcome {
    let input = matches
        .get_one::<String>("input")
        .map(PathBuf::from)
        .unwrap_or_default();
    let opts = BindgenOptions {
        module_name: matches.get_one::<String>("name").cloned(),
        version: matches
            .get_one::<String>("version")
            .cloned()
            .unwrap_or_else(|| "0.1.0".to_owned()),
        out_dir: matches
            .get_one::<String>("out")
            .map_or_else(|| PathBuf::from("dist"), PathBuf::from),
        release: matches.get_flag("release"),
        editable: matches.get_flag("editable"),
        install: matches.get_flag("install"),
        python_exe: matches.get_one::<String>("python").map(PathBuf::from),
        emit_c_shim: matches.get_flag("emit-c-shim"),
    };

    match build_python_extension(&input, &opts) {
        Ok(art) => {
            let mode = match art.link_mode {
                RuntimeLinkMode::ZeroRuntime => "zero_runtime (kolv-rt-core only)",
                RuntimeLinkMode::SchedRuntime => "sched_runtime (kolv-rt-sched + kolv-rt-core)",
            };
            let mut stdout = String::new();
            let _ = writeln!(
                stdout,
                "kolv bind python: built module `{}`",
                art.module_name
            );
            let _ = writeln!(stdout, "  extension: {}", art.extension_path.display());
            let _ = writeln!(stdout, "  stubs:     {}", art.pyi_path.display());
            if let Some(whl) = &art.wheel_path {
                let _ = writeln!(stdout, "  wheel:     {}", whl.display());
            }
            if let Some(c) = &art.c_shim_path {
                let _ = writeln!(stdout, "  c-shim:    {}", c.display());
            }
            let _ = writeln!(stdout, "  runtime:   {mode}");
            let _ = writeln!(
                stdout,
                "  python:    {}-{}-{} (free-threaded={})",
                art.py_tag, art.abi_tag, art.plat_tag, art.gil_disabled
            );
            CliOutcome {
                exit_code: 0,
                stdout,
                stderr: String::new(),
            }
        }
        Err(err) => CliOutcome {
            exit_code: 1,
            stdout: String::new(),
            stderr: format!("kolv bind python failed: {err}\n"),
        },
    }
}
