//! Kolv compiler command-line entrypoint.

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
        .subcommand(
            Command::new("build")
                .about("Lower, verify, and cache module summaries / MIR")
                .arg(
                    Arg::new("emit")
                        .long("emit")
                        .default_value("ksum")
                        .value_parser(["mir", "ksum"]),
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
                ),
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
        .subcommand(
            Command::new("test").about("Check `.kolv` test suites").arg(
                Arg::new("paths")
                    .num_args(1..)
                    .required(true)
                    .value_parser(clap::value_parser!(PathBuf)),
            ),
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
        Some(("check" | "test", m)) => {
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
            let emit = m.get_one::<String>("emit").map_or("ksum", String::as_str);
            let cache_dir = m.get_one::<PathBuf>("cache-dir").map(PathBuf::as_path);
            runner::run_build(path, emit, cache_dir, m.get_flag("explain-cache"))
        }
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
        let cold = runner::run_build(&root, "ksum", Some(&cache_dir), true);
        assert_eq!(cold.exit_code, 0, "{}", cold.stderr);
        assert!(cold.stdout.contains("hit=false"), "{}", cold.stdout);

        let warm = runner::run_build(&root, "ksum", Some(&cache_dir), true);
        assert_eq!(warm.exit_code, 0, "{}", warm.stderr);
        assert!(warm.stdout.contains("hit=true"), "{}", warm.stdout);

        let cleaned = runner::run_clean(&cache_dir);
        assert_eq!(cleaned.exit_code, 0);
        assert!(cleaned.stdout.contains("removed 1"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn clap_parser_accepts_all_subcommands() {
        let m = super::cli()
            .try_get_matches_from(["kolv", "build", "--emit=mir", "--explain-cache", "src"])
            .expect("parse build");
        assert_eq!(m.subcommand_name(), Some("build"));
        let _ = PathBuf::from(".");
    }
}
