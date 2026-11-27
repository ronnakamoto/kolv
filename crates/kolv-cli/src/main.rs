//! Kolv compiler command-line entrypoint.

mod bind;
mod learn;
mod repl;
mod runner;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Arg, ArgAction, Command};

fn cli() -> Command {
    Command::new("kolv")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Kolv programming language compiler and toolchain")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(
            Command::new("fmt")
                .about("Format Kolv source files")
                .arg(
                    Arg::new("check")
                        .long("check")
                        .action(ArgAction::SetTrue)
                        .help("Verify formatting without writing changes"),
                )
                .arg(
                    Arg::new("paths")
                        .num_args(1..)
                        .required(true)
                        .value_parser(clap::value_parser!(PathBuf)),
                ),
        )
        .subcommand(
            Command::new("check")
                .about("Typecheck and verify static safety invariants")
                .arg(Arg::new("json").long("json").action(ArgAction::SetTrue))
                .arg(
                    Arg::new("paths")
                        .num_args(1..)
                        .required(true)
                        .value_parser(clap::value_parser!(PathBuf)),
                ),
        )
        .subcommand(
            Command::new("explain")
                .about("Explain ownership, RC, @fip, DPS/TRMC, and COW detach decisions")
                .arg(Arg::new("json").long("json").action(ArgAction::SetTrue))
                .arg(Arg::new("fn").long("fn").value_name("NAME"))
                .arg(
                    Arg::new("file")
                        .required(true)
                        .value_parser(clap::value_parser!(PathBuf)),
                ),
        )
        .subcommand(build_subcommand())
        .subcommand(
            Command::new("run")
                .about("JIT-compile and run a Kolv source file natively via Cranelift")
                .arg(Arg::new("fn").long("fn").value_name("NAME"))
                .arg(
                    Arg::new("file")
                        .required(true)
                        .value_parser(clap::value_parser!(PathBuf)),
                )
                .arg(
                    Arg::new("args")
                        .num_args(0..)
                        .trailing_var_arg(true)
                        .allow_hyphen_values(true),
                ),
        )
        .subcommand(runner::new_subcommand())
        .subcommand(runner::add_subcommand())
        .subcommand(runner::pkg_subcommand())
        .subcommand(bind::bind_subcommand())
        .subcommand(learn::learn_subcommand())
        .subcommand(Command::new("repl").about("Launch the interactive Kolv JIT REPL"))
        .subcommand(
            Command::new("lsp").about("Start the Kolv Language Server over stdio (JSON-RPC)"),
        )
        .subcommand(
            Command::new("clean")
                .about("Remove cached `.ksum` / CGU build artifacts")
                .arg(
                    Arg::new("cache-dir")
                        .long("cache-dir")
                        .default_value(".kolv/cache/host/cranelift")
                        .value_parser(clap::value_parser!(PathBuf)),
                ),
        )
        .subcommand(runner::test_subcommand())
}

fn build_subcommand() -> Command {
    Command::new("build")
        .about("Lower, verify, and emit Cranelift, LLVM/ThinLTO, TPDE, or WebAssembly outputs")
        .arg(
            Arg::new("emit")
                .long("emit")
                .default_value("ksum")
                .value_parser([
                    "mir", "ksum", "clif", "llvm-ir", "bc", "obj", "asm", "wasm", "wit",
                ]),
        )
        .arg(
            Arg::new("release")
                .long("release")
                .action(ArgAction::SetTrue)
                .help("Compile with the LLVM -O3 release pipeline"),
        )
        .arg(
            Arg::new("backend")
                .long("backend")
                .default_value("cranelift")
                .value_parser(["cranelift", "llvm", "tpde"])
                .help("Select native codegen backend"),
        )
        .arg(
            Arg::new("target")
                .long("target")
                .default_value("host")
                .value_parser(["host", "wasm32-unknown-unknown", "wasm32-wasip2"])
                .help("Target triple for native or WebAssembly compilation"),
        )
        .arg(
            Arg::new("wasm-stack-switching")
                .long("wasm-stack-switching")
                .action(ArgAction::SetTrue)
                .help("Emit WebAssembly stack-switching metadata for delimited continuations"),
        )
        .arg(
            Arg::new("out")
                .short('o')
                .long("out")
                .value_name("FILE")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("cache-dir")
                .long("cache-dir")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("explain-cache")
                .long("explain-cache")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("path")
                .required(true)
                .value_parser(clap::value_parser!(PathBuf)),
        )
}

fn main() -> ExitCode {
    let matches = cli().get_matches();
    let outcome = match matches.subcommand() {
        Some(("fmt", m)) => {
            let paths: Vec<PathBuf> = m
                .get_many::<PathBuf>("paths")
                .map_or_else(Vec::new, |vals| vals.cloned().collect());
            runner::run_fmt(&paths, m.get_flag("check"))
        }
        Some(("check", m)) => {
            let paths: Vec<PathBuf> = m
                .get_many::<PathBuf>("paths")
                .map_or_else(Vec::new, |vals| vals.cloned().collect());
            runner::run_check(
                &paths,
                m.try_get_one::<bool>("json")
                    .ok()
                    .flatten()
                    .copied()
                    .unwrap_or(false),
            )
        }
        Some(("test", m)) => runner::run_test_matches(m),
        Some(("new", m)) => runner::run_new_matches(m),
        Some(("add", m)) => runner::run_add_matches(m),
        Some(("pkg", m)) => runner::run_pkg_matches(m),
        Some(("bind", m)) => bind::run_bind_matches(m),
        Some(("learn", m)) => learn::run_learn_matches(m),
        Some(("explain", m)) => {
            let file = m
                .get_one::<PathBuf>("file")
                .map_or_else(|| std::path::Path::new(""), PathBuf::as_path);
            let fn_filter = m.get_one::<String>("fn").map(String::as_str);
            runner::run_explain(file, fn_filter, m.get_flag("json"))
        }
        Some(("build", m)) => {
            let path = m
                .get_one::<PathBuf>("path")
                .map_or_else(|| std::path::Path::new("."), PathBuf::as_path);
            let opts = runner::BuildOptions {
                emit: m.get_one::<String>("emit").map_or("ksum", String::as_str),
                cache_dir: m.get_one::<PathBuf>("cache-dir").map(PathBuf::as_path),
                explain_cache: m.get_flag("explain-cache"),
                out_path: m.get_one::<PathBuf>("out").map(PathBuf::as_path),
                release: m.get_flag("release"),
                backend: m
                    .get_one::<String>("backend")
                    .map_or("cranelift", String::as_str),
                target: m.get_one::<String>("target").map_or("host", String::as_str),
                wasm_stack_switching: m.get_flag("wasm-stack-switching"),
            };
            runner::run_build_with_options(path, &opts)
        }
        Some(("run", m)) => runner::run_file_matches(m),
        Some(("repl", _)) => repl::run_repl_stdio(),
        Some(("lsp", _)) => run_lsp_stdio(),
        Some(("clean", m)) => {
            let cache_dir = m.get_one::<PathBuf>("cache-dir").map_or_else(
                || std::path::Path::new(".kolv/cache/host/cranelift"),
                PathBuf::as_path,
            );
            runner::run_clean(cache_dir)
        }
        _ => runner::CliOutcome {
            exit_code: 2,
            ..runner::CliOutcome::default()
        },
    };

    if !outcome.stdout.is_empty() {
        print!("{}", outcome.stdout);
    }
    if !outcome.stderr.is_empty() {
        eprint!("{}", outcome.stderr);
    }
    ExitCode::from(u8::try_from(outcome.exit_code).unwrap_or(1))
}

fn run_lsp_stdio() -> runner::CliOutcome {
    match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => {
            rt.block_on(kolv_lsp::run_stdio_server());
            // Do not block process exit waiting on Tokio's background stdin reader thread.
            rt.shutdown_background();
            runner::CliOutcome {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
            }
        }
        Err(err) => runner::CliOutcome {
            exit_code: 1,
            stdout: String::new(),
            stderr: format!("failed to start async runtime for kolv lsp: {err}\n"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::runner;
    use std::path::PathBuf;

    #[test]
    fn cli_end_to_end_fmt_check_explain_build_cache_and_clean() {
        let root = std::env::temp_dir().join(format!("kolv_cli_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("mkdir");

        let file = root.join("01_sample.kolv");
        std::fs::write(&file, "fn add(x: Int, y: Int) -> Int:\n    return x + y\n").expect("write");

        let fmt_ok = runner::run_fmt(std::slice::from_ref(&file), true);
        assert_eq!(fmt_ok.exit_code, 0, "{fmt_ok:?}");

        let chk_ok = runner::run_check(std::slice::from_ref(&file), false);
        assert_eq!(chk_ok.exit_code, 0, "{}", chk_ok.stderr);

        let exp = runner::run_explain(&file, Some("add"), true);
        assert_eq!(exp.exit_code, 0);
        let val: serde_json::Value = serde_json::from_str(&exp.stdout).expect("valid json");
        assert_eq!(val["functions"][0]["fn_name"], "add");
        assert_eq!(val["functions"][0]["rc_ops"], 0);

        let cache_dir = root.join("cache");
        let cold = runner::run_build(&root, "ksum", Some(&cache_dir), true, None);
        assert_eq!(cold.exit_code, 0, "{}", cold.stderr);
        assert!(cold.stdout.contains("hit=false"), "{}", cold.stdout);

        let warm = runner::run_build(&root, "ksum", Some(&cache_dir), true, None);
        assert_eq!(warm.exit_code, 0, "{}", warm.stderr);
        assert!(warm.stdout.contains("hit=true"), "{}", warm.stdout);

        let cleaned = runner::run_clean(&cache_dir);
        assert_eq!(cleaned.exit_code, 0);
        assert!(cleaned.stdout.contains("removed 1"));

        let clif_out = runner::run_build(&file, "clif", Some(&cache_dir), false, None);
        assert_eq!(clif_out.exit_code, 0, "{}", clif_out.stderr);
        assert!(clif_out.stdout.contains("function"), "{}", clif_out.stdout);

        let obj_path = root.join("sample.o");
        let obj_out = runner::run_build(&file, "obj", Some(&cache_dir), false, Some(&obj_path));
        assert_eq!(obj_out.exit_code, 0, "{}", obj_out.stderr);
        assert!(obj_path.exists());
        assert_ne!(std::fs::metadata(&obj_path).expect("meta").len(), 0);

        let fib_file = root.join("02_fib.kolv");
        std::fs::write(
            &fib_file,
            "fn fib(n: Int) -> Int:\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nfn main() -> Int:\n    return fib(20)\n",
        )
        .expect("write fib");
        let run_ok = runner::run_file(&fib_file, None);
        assert_eq!(run_ok.exit_code, 0, "{}", run_ok.stderr);
        assert_eq!(run_ok.stdout.trim(), "6765");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn repl_session_defines_evaluates_and_explains() {
        let mut session = super::repl::ReplSession::default();
        assert_eq!(
            session
                .eval_input("fn double(x: Int) -> Int:\n    return x * 2")
                .expect("def"),
            Some("defined\n".to_owned())
        );
        assert_eq!(
            session.eval_input("double(21)").expect("eval"),
            Some("42\n".to_owned())
        );
        let explained = session
            .eval_input(":explain double")
            .expect("explain")
            .expect("some");
        assert!(explained.contains("double"), "{explained}");
        assert_eq!(session.eval_input(":q").expect("quit"), None);
    }

    #[test]
    fn clap_parser_accepts_all_subcommands() {
        let m = super::cli()
            .try_get_matches_from([
                "kolv",
                "build",
                "--release",
                "--backend=llvm",
                "--target=wasm32-wasip2",
                "--wasm-stack-switching",
                "--emit=wasm",
                "-o",
                "out.wasm",
                "src",
            ])
            .expect("parse build");
        assert_eq!(m.subcommand_name(), Some("build"));
        let tpde = super::cli()
            .try_get_matches_from(["kolv", "build", "--backend=tpde", "--emit=llvm-ir", "src"])
            .expect("parse tpde build");
        assert_eq!(tpde.subcommand_name(), Some("build"));
        for emit_flag in ["llvm-ir", "bc", "asm", "wit"] {
            let parsed = super::cli()
                .try_get_matches_from(["kolv", "build", "--emit", emit_flag, "src"])
                .expect("parse emit");
            assert_eq!(parsed.subcommand_name(), Some("build"));
        }
        let core_wasm = super::cli()
            .try_get_matches_from(["kolv", "build", "--target=wasm32-unknown-unknown", "src"])
            .expect("parse core wasm target");
        assert_eq!(core_wasm.subcommand_name(), Some("build"));
        let r = super::cli()
            .try_get_matches_from(["kolv", "run", "main.kolv"])
            .expect("parse run");
        assert_eq!(r.subcommand_name(), Some("run"));
        let repl = super::cli()
            .try_get_matches_from(["kolv", "repl"])
            .expect("parse repl");
        assert_eq!(repl.subcommand_name(), Some("repl"));
        let lsp = super::cli()
            .try_get_matches_from(["kolv", "lsp"])
            .expect("parse lsp");
        assert_eq!(lsp.subcommand_name(), Some("lsp"));
        let learn_verify = super::cli()
            .try_get_matches_from(["kolv", "learn", "verify-all", "--json"])
            .expect("parse learn verify-all");
        assert_eq!(learn_verify.subcommand_name(), Some("learn"));
        let learn_report = super::cli()
            .try_get_matches_from(["kolv", "learn", "report", "logs/"])
            .expect("parse learn report");
        assert_eq!(learn_report.subcommand_name(), Some("learn"));
        let bind_py = super::cli()
            .try_get_matches_from(["kolv", "bind", "python", "ext.kolv", "--out", "dist"])
            .expect("parse bind python");
        assert_eq!(bind_py.subcommand_name(), Some("bind"));
        let _ = PathBuf::from(".");
    }

    fn setup_codegen_test_dir(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!("kolv_cli_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("mkdir");
        let file = root.join("sample.kolv");
        let cache_dir = root.join("cache");
        std::fs::write(
            &file,
            concat!(
                "fn vec_fma(a: in Slice[F64], b: in Slice[F64], c: inout Slice[F64], n: Int):\n",
                "    for i in 0..n:\n",
                "        c[i] = a[i] * b[i] + c[i]\n\n",
                "fn add(a: Int, b: Int) -> Int:\n",
                "    return a + b\n",
            ),
        )
        .expect("write");
        (root, file, cache_dir)
    }

    #[test]
    fn build_with_release_llvm_options() {
        let (root, file, cache_dir) = setup_codegen_test_dir("llvm_release");

        let llvm_ir = runner::run_build_with_options(
            &file,
            &runner::BuildOptions {
                emit: "llvm-ir",
                cache_dir: Some(&cache_dir),
                release: true,
                ..runner::BuildOptions::default()
            },
        );
        assert_eq!(llvm_ir.exit_code, 0, "{}", llvm_ir.stderr);
        assert!(llvm_ir.stdout.contains("define "), "{}", llvm_ir.stdout);
        assert!(
            llvm_ir.stdout.contains("readonly nofree"),
            "{}",
            llvm_ir.stdout
        );

        let bc_path = root.join("sample.bc");
        let bc = runner::run_build_with_options(
            &file,
            &runner::BuildOptions {
                emit: "bc",
                cache_dir: Some(&cache_dir),
                out_path: Some(&bc_path),
                release: true,
                ..runner::BuildOptions::default()
            },
        );
        assert_eq!(bc.exit_code, 0, "{}", bc.stderr);
        assert!(bc_path.exists());
        assert_ne!(std::fs::metadata(&bc_path).expect("bc meta").len(), 0);

        let asm = runner::run_build_with_options(
            &file,
            &runner::BuildOptions {
                emit: "asm",
                cache_dir: Some(&cache_dir),
                release: true,
                ..runner::BuildOptions::default()
            },
        );
        assert_eq!(asm.exit_code, 0, "{}", asm.stderr);
        assert_ne!(asm.stdout.trim(), "");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn build_with_wasm_and_tpde_options() {
        let (root, file, cache_dir) = setup_codegen_test_dir("wasm_tpde");

        let wasm_path = root.join("sample.wasm");
        let wasm = runner::run_build_with_options(
            &file,
            &runner::BuildOptions {
                emit: "wasm",
                cache_dir: Some(&cache_dir),
                out_path: Some(&wasm_path),
                target: "wasm32-wasip2",
                wasm_stack_switching: true,
                ..runner::BuildOptions::default()
            },
        );
        assert_eq!(wasm.exit_code, 0, "{}", wasm.stderr);
        let wasm_bytes = std::fs::read(&wasm_path).expect("read wasm");
        assert!(wasm_bytes.starts_with(b"\0asm"), "invalid wasm header");

        let wit = runner::run_build_with_options(
            &file,
            &runner::BuildOptions {
                emit: "wit",
                cache_dir: Some(&cache_dir),
                target: "wasm32-wasip2",
                ..runner::BuildOptions::default()
            },
        );
        assert_eq!(wit.exit_code, 0, "{}", wit.stderr);
        assert!(wit.stdout.contains("package kolv:"), "{}", wit.stdout);

        #[cfg(not(target_os = "linux"))]
        {
            let tpde = runner::run_build_with_options(
                &file,
                &runner::BuildOptions {
                    emit: "obj",
                    cache_dir: Some(&cache_dir),
                    backend: "tpde",
                    ..runner::BuildOptions::default()
                },
            );
            assert_eq!(tpde.exit_code, 1);
            assert!(
                tpde.stderr.contains("--backend=tpde") || tpde.stderr.contains("Linux ELF"),
                "{}",
                tpde.stderr
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
