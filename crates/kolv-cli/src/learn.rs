//! Instrumented interactive curriculum runner (`kolv learn`) and local HCI telemetry reporter.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Arg, ArgAction, ArgMatches, Command};
use kolv_db::{Database, ModuleId};
use kolv_diag::{
    ConceptTag, Diagnostic, DiagnosticRenderer, Severity, TerminalRenderer, apply_edits,
};
use kolv_pkg::run_tests;
use kolv_span::SourceMap;
use serde::{Deserialize, Serialize};

use crate::runner::CliOutcome;

#[derive(Debug, Clone, Deserialize)]
struct Curriculum {
    #[allow(dead_code)]
    version: u32,
    title: String,
    chapters: Vec<ChapterSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct ChapterSpec {
    id: String,
    title: String,
    guide_path: String,
    exercise: ExerciseSpec,
    quiz: Vec<QuizQuestion>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExerciseSpec {
    id: String,
    title: String,
    prompt: String,
    starter_path: String,
    solution_path: String,
    runnable_tests: bool,
    expected_bugs: Vec<ExpectedBugSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExpectedBugSpec {
    file: String,
    expected_code: String,
    expected_concept: String,
    expect_fixit: bool,
    expect_fixit_clears_errors: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct QuizQuestion {
    id: String,
    concept_tag: String,
    prompt: String,
    options: Vec<String>,
    correct_index: usize,
    explanation: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum TelemetryEvent {
    ExerciseAttempt {
        participant: String,
        round: String,
        chapter_id: String,
        exercise_id: String,
        passed: bool,
        elapsed_ms: u64,
        error_codes: Vec<String>,
        concept_tags: Vec<String>,
        fixit_available: bool,
        fixit_accepted: bool,
        timestamp_epoch_s: u64,
    },
    QuizSubmission {
        participant: String,
        round: String,
        chapter_id: String,
        score: usize,
        total: usize,
        concept_scores: BTreeMap<String, (usize, usize)>,
        timestamp_epoch_s: u64,
    },
}

#[derive(Debug, Deserialize)]
struct TelemetryEnvelope {
    events: Vec<TelemetryEvent>,
}

#[derive(Debug, Serialize)]
struct VerifyFailure {
    chapter: String,
    item: String,
    reason: String,
}

#[derive(Debug, Serialize)]
struct VerifyAllReport {
    chapters_verified: usize,
    solutions_verified: usize,
    runnable_tests_passed: usize,
    bug_fixtures_verified: usize,
    quiz_questions_verified: usize,
    failures: Vec<VerifyFailure>,
}

#[derive(Debug, Serialize)]
struct HotspotEntry {
    rank: usize,
    error_code: String,
    concept_tag: String,
    occurrences: usize,
    fixit_accepted: usize,
    fixit_acceptance_rate: f64,
    median_time_to_fix_s: f64,
}

#[derive(Debug, Serialize)]
struct ConceptQuizScore {
    concept_tag: String,
    correct: usize,
    total: usize,
    accuracy: f64,
}

#[derive(Debug, Serialize)]
struct RoundSummary {
    round: String,
    participants: usize,
    attempts: usize,
    error_attempts: usize,
    median_hours: f64,
    mean_quiz_accuracy: f64,
}

#[derive(Debug, Serialize)]
struct CohortReport {
    participants: usize,
    total_attempts: usize,
    total_quiz_submissions: usize,
    median_hours: f64,
    p90_hours: f64,
    mean_quiz_accuracy: f64,
    m3_time_gate_pass: bool,
    m3_quiz_gate_pass: bool,
    top_hotspots: Vec<HotspotEntry>,
    concept_quiz_scores: Vec<ConceptQuizScore>,
    rounds: Vec<RoundSummary>,
}

pub(crate) fn learn_subcommand() -> Command {
    Command::new("learn")
        .about("Interactive onboarding curriculum, exercise verifier, and local HCI telemetry")
        .subcommand_required(true)
        .arg(
            Arg::new("curriculum")
                .long("curriculum")
                .global(true)
                .value_name("FILE")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .subcommand(Command::new("list").about("List curriculum chapters, exercises, and quizzes"))
        .subcommand(check_subcommand())
        .subcommand(quiz_subcommand())
        .subcommand(
            Command::new("verify-all")
                .about("Verify all solutions, expected-error FixIt fixtures, and quiz schemas")
                .arg(Arg::new("json").long("json").action(ArgAction::SetTrue)),
        )
        .subcommand(report_subcommand())
}

fn check_subcommand() -> Command {
    Command::new("check")
        .about("Compile and test a tutorial exercise via `kolv-db` with optional local telemetry")
        .arg(Arg::new("exercise").required(true))
        .arg(
            Arg::new("file")
                .required(true)
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("log-dir")
                .long("log-dir")
                .value_name("DIR")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("participant")
                .long("participant")
                .default_value("local"),
        )
        .arg(Arg::new("round").long("round").default_value("local"))
        .arg(
            Arg::new("elapsed-ms")
                .long("elapsed-ms")
                .default_value("0")
                .value_parser(clap::value_parser!(u64)),
        )
        .arg(
            Arg::new("fixit-accepted")
                .long("fixit-accepted")
                .action(ArgAction::SetTrue),
        )
}

fn quiz_subcommand() -> Command {
    Command::new("quiz")
        .about("Run a chapter check-your-understanding ownership/value-semantics quiz")
        .arg(Arg::new("chapter").required(true))
        .arg(Arg::new("answers").long("answers").value_name("CSV"))
        .arg(
            Arg::new("log-dir")
                .long("log-dir")
                .value_name("DIR")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("participant")
                .long("participant")
                .default_value("local"),
        )
        .arg(Arg::new("round").long("round").default_value("local"))
}

fn report_subcommand() -> Command {
    Command::new("report")
        .about("Aggregate local opt-in telemetry logs into a cohort hotspot & M3 gate report")
        .arg(
            Arg::new("logs")
                .required(true)
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("format")
                .long("format")
                .default_value("markdown")
                .value_parser(["markdown", "json"]),
        )
        .arg(
            Arg::new("out")
                .short('o')
                .long("out")
                .value_name("FILE")
                .value_parser(clap::value_parser!(PathBuf)),
        )
}

pub(crate) fn run_learn_matches(matches: &ArgMatches) -> CliOutcome {
    let explicit_curr = matches
        .get_one::<PathBuf>("curriculum")
        .map(PathBuf::as_path);
    match matches.subcommand() {
        Some(("list", _)) => cmd_list(explicit_curr),
        Some(("check", m)) => cmd_check(explicit_curr, m),
        Some(("quiz", m)) => cmd_quiz(explicit_curr, m),
        Some(("verify-all", m)) => cmd_verify_all(explicit_curr, m.get_flag("json")),
        Some(("report", m)) => cmd_report(m),
        _ => err_outcome("unknown `kolv learn` subcommand\n".to_owned()),
    }
}

fn err_outcome(stderr: String) -> CliOutcome {
    CliOutcome {
        exit_code: 1,
        stdout: String::new(),
        stderr,
    }
}

fn resolve_curriculum_path(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    let local = PathBuf::from("docs/tutorial/curriculum.json");
    if local.is_file() {
        return Ok(local);
    }
    let fallback =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/tutorial/curriculum.json");
    if fallback.is_file() {
        return Ok(fallback);
    }
    Err("cannot locate `docs/tutorial/curriculum.json`; pass `--curriculum <FILE>`".to_owned())
}

fn load_curriculum(explicit: Option<&Path>) -> Result<(PathBuf, Curriculum), String> {
    let path = resolve_curriculum_path(explicit)?;
    let raw = fs::read_to_string(&path)
        .map_err(|e| format!("failed reading curriculum {}: {e}", path.display()))?;
    let parsed: Curriculum = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid curriculum JSON in {}: {e}", path.display()))?;
    Ok((path, parsed))
}

fn resolve_asset_path(curriculum_path: &Path, rel: &str) -> PathBuf {
    let root = curriculum_path
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    root.join(rel)
}

fn concept_tag_slug(tag: ConceptTag) -> &'static str {
    match tag {
        ConceptTag::SyntaxIndentation => "syntax_indentation",
        ConceptTag::ValueSemanticsAlias => "value_semantics_alias",
        ConceptTag::BorrowMode => "borrow_mode",
        ConceptTag::ArenaHandle => "arena_handle",
        ConceptTag::ResourceCleanup => "resource_cleanup",
        ConceptTag::CapsuleDetach => "capsule_detach",
        ConceptTag::FipAllocation => "fip_allocation",
        ConceptTag::TypeBoundary => "type_boundary",
    }
}

fn analyze_via_db(path_label: &str, src: &str) -> (SourceMap, Vec<Diagnostic>) {
    let mut sm = SourceMap::new();
    let fid = sm.add_file(path_label, src);
    let db = Database::new();
    db.set_source(fid, path_label, src, ModuleId(fid.0));
    let Ok(lowered) = kolv_hir::lower_file(&db, fid) else {
        return (sm, Vec::new());
    };
    let Ok(safety) = kolv_cap::verify_module(&db, fid, Vec::new()) else {
        return (sm, lowered.diagnostics.clone());
    };
    let mut diags = safety.diagnostics.clone();
    kolv_lsp::state::append_capsule_detach_hints(&lowered, &safety, &mut diags);
    (sm, diags)
}

fn cmd_list(explicit_curr: Option<&Path>) -> CliOutcome {
    let (_path, curr) = match load_curriculum(explicit_curr) {
        Ok(v) => v,
        Err(e) => return err_outcome(format!("{e}\n")),
    };
    let mut out = String::new();
    let _ = writeln!(out, "{} ({} chapters):", curr.title, curr.chapters.len());
    for ch in &curr.chapters {
        let _ = writeln!(
            out,
            "  [{}] {} — `{}`: {} ({} quiz qs, {} bug fixtures)\n      {}",
            ch.id,
            ch.title,
            ch.exercise.id,
            ch.exercise.title,
            ch.quiz.len(),
            ch.exercise.expected_bugs.len(),
            ch.exercise.prompt,
        );
    }
    CliOutcome {
        exit_code: 0,
        stdout: out,
        stderr: String::new(),
    }
}

fn cmd_check(explicit_curr: Option<&Path>, m: &ArgMatches) -> CliOutcome {
    let ex_id = m.get_one::<String>("exercise").map_or("", String::as_str);
    let file = m
        .get_one::<PathBuf>("file")
        .map_or_else(|| Path::new(""), PathBuf::as_path);
    let (_curr_path, curr) = match load_curriculum(explicit_curr) {
        Ok(v) => v,
        Err(e) => return err_outcome(format!("{e}\n")),
    };
    let Some(ch) = curr
        .chapters
        .iter()
        .find(|c| c.exercise.id == ex_id || c.id == ex_id)
    else {
        return err_outcome(format!("unknown exercise `{ex_id}`\n"));
    };
    let Ok(src) = fs::read_to_string(file) else {
        return err_outcome(format!("cannot read `{}`\n", file.display()));
    };

    let (sm, diags) = analyze_via_db(&file.display().to_string(), &src);
    let has_errors = diags.iter().any(|d| d.severity == Severity::Error);
    let rendered_diags = render_diag_list(&diags, &sm);
    let (tests_ok, test_stdout) = if !has_errors && ch.exercise.runnable_tests {
        run_exercise_tests(file)
    } else {
        (!has_errors, String::new())
    };
    let passed = !has_errors && tests_ok;

    if let Some(log_dir) = m.get_one::<PathBuf>("log-dir")
        && let Err(e) = append_attempt_log(log_dir, m, ch, passed, &diags)
    {
        return err_outcome(format!("{e}\n"));
    }

    let mut stdout = String::new();
    let _ = writeln!(
        stdout,
        "exercise {} ({}) — {}",
        ch.exercise.id,
        ch.title,
        if passed { "PASS" } else { "FAIL" }
    );
    if !test_stdout.is_empty() {
        stdout.push_str(&test_stdout);
    }
    CliOutcome {
        exit_code: i32::from(!passed),
        stdout,
        stderr: rendered_diags,
    }
}

fn render_diag_list(diags: &[Diagnostic], sm: &SourceMap) -> String {
    let renderer = TerminalRenderer::new(false);
    let mut out = String::new();
    for (idx, d) in diags.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&renderer.render(d, sm));
    }
    out
}

fn run_exercise_tests(file: &Path) -> (bool, String) {
    match run_tests(&[file.to_path_buf()], None) {
        Ok(report) => (report.failed == 0 && report.total > 0, report.format_text()),
        Err(e) => (false, format!("test runner error: {e}\n")),
    }
}

fn append_attempt_log(
    log_dir: &Path,
    m: &ArgMatches,
    ch: &ChapterSpec,
    passed: bool,
    diags: &[Diagnostic],
) -> Result<(), String> {
    let participant = m
        .get_one::<String>("participant")
        .map_or("local", String::as_str);
    let round = m.get_one::<String>("round").map_or("local", String::as_str);
    let elapsed_ms = m.get_one::<u64>("elapsed-ms").copied().unwrap_or(0);
    let fixit_accepted = m.get_flag("fixit-accepted");
    let fixit_available = diags.iter().any(|d| !d.fixits.is_empty());
    let error_codes: Vec<String> = diags.iter().map(|d| d.code.to_string()).collect();
    let concept_tags: Vec<String> = diags
        .iter()
        .filter_map(|d| d.concept_tag.map(|t| concept_tag_slug(t).to_owned()))
        .collect();

    let ev = TelemetryEvent::ExerciseAttempt {
        participant: participant.to_owned(),
        round: round.to_owned(),
        chapter_id: ch.id.clone(),
        exercise_id: ch.exercise.id.clone(),
        passed,
        elapsed_ms,
        error_codes,
        concept_tags,
        fixit_available,
        fixit_accepted,
        timestamp_epoch_s: now_epoch_s(),
    };
    write_telemetry_jsonl(log_dir, participant, &ev)
}

fn cmd_quiz(explicit_curr: Option<&Path>, m: &ArgMatches) -> CliOutcome {
    let ch_id = m.get_one::<String>("chapter").map_or("", String::as_str);
    let (_curr_path, curr) = match load_curriculum(explicit_curr) {
        Ok(v) => v,
        Err(e) => return err_outcome(format!("{e}\n")),
    };
    let Some(ch) = curr
        .chapters
        .iter()
        .find(|c| c.id == ch_id || c.exercise.id == ch_id)
    else {
        return err_outcome(format!("unknown chapter `{ch_id}`\n"));
    };

    let raw_answers = if let Some(csv) = m.get_one::<String>("answers") {
        csv.split(',')
            .map(str::trim)
            .map(|s| s.parse::<usize>().ok())
            .collect::<Vec<_>>()
    } else {
        read_answers_from_stdin(ch.quiz.len())
    };

    let mut score = 0usize;
    let mut concept_scores: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut stdout = String::new();
    let _ = writeln!(stdout, "Quiz for Chapter {} ({}):", ch.id, ch.title);
    for (idx, q) in ch.quiz.iter().enumerate() {
        let picked = raw_answers.get(idx).and_then(|v| *v);
        let correct = picked == Some(q.correct_index);
        if correct {
            score += 1;
        }
        let slot = concept_scores
            .entry(q.concept_tag.clone())
            .or_insert((0, 0));
        slot.1 += 1;
        if correct {
            slot.0 += 1;
        }
        let _ = writeln!(
            stdout,
            "  [{}] {}: {} ({})",
            if correct { "ok" } else { "miss" },
            q.id,
            q.prompt,
            q.explanation
        );
    }
    let total = ch.quiz.len();
    let _ = writeln!(stdout, "Score: {score}/{total}");

    if let Some(log_dir) = m.get_one::<PathBuf>("log-dir") {
        let participant = m
            .get_one::<String>("participant")
            .map_or("local", String::as_str);
        let round = m.get_one::<String>("round").map_or("local", String::as_str);
        let ev = TelemetryEvent::QuizSubmission {
            participant: participant.to_owned(),
            round: round.to_owned(),
            chapter_id: ch.id.clone(),
            score,
            total,
            concept_scores,
            timestamp_epoch_s: now_epoch_s(),
        };
        if let Err(e) = write_telemetry_jsonl(log_dir, participant, &ev) {
            return err_outcome(format!("{e}\n"));
        }
    }

    CliOutcome {
        exit_code: 0,
        stdout,
        stderr: String::new(),
    }
}

fn read_answers_from_stdin(expected_count: usize) -> Vec<Option<usize>> {
    let mut buf = String::new();
    let _ = io::stdin().read_to_string(&mut buf);
    let mut out: Vec<Option<usize>> = buf
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().ok())
        .collect();
    out.resize(expected_count, None);
    out
}

fn cmd_verify_all(explicit_curr: Option<&Path>, json_mode: bool) -> CliOutcome {
    let (curr_path, curr) = match load_curriculum(explicit_curr) {
        Ok(v) => v,
        Err(e) => return err_outcome(format!("{e}\n")),
    };
    let mut report = VerifyAllReport {
        chapters_verified: 0,
        solutions_verified: 0,
        runnable_tests_passed: 0,
        bug_fixtures_verified: 0,
        quiz_questions_verified: 0,
        failures: Vec::new(),
    };

    for ch in &curr.chapters {
        report.chapters_verified += 1;
        verify_chapter_assets(&curr_path, ch, &mut report);
    }

    let ok = report.failures.is_empty();
    let stdout = if json_mode {
        serde_json::to_string_pretty(&report).map_or_else(
            |e| format!("{{\"error\":\"{e}\"}}\n"),
            |mut j| {
                j.push('\n');
                j
            },
        )
    } else {
        format_verify_report_text(&report)
    };
    CliOutcome {
        exit_code: i32::from(!ok),
        stdout,
        stderr: String::new(),
    }
}

fn verify_chapter_assets(curr_path: &Path, ch: &ChapterSpec, report: &mut VerifyAllReport) {
    for (label, rel) in [
        ("guide", &ch.exercise.id),
        ("starter", &ch.exercise.starter_path),
    ] {
        let p = if label == "guide" {
            resolve_asset_path(curr_path, &ch.guide_path)
        } else {
            resolve_asset_path(curr_path, rel)
        };
        if !p.is_file() {
            report.failures.push(VerifyFailure {
                chapter: ch.id.clone(),
                item: format!("{label}: {}", p.display()),
                reason: "missing file".to_owned(),
            });
        }
    }

    let sol_path = resolve_asset_path(curr_path, &ch.exercise.solution_path);
    match fs::read_to_string(&sol_path) {
        Ok(src) => {
            let (sm, diags) = analyze_via_db(&sol_path.display().to_string(), &src);
            if diags.iter().any(|d| d.severity == Severity::Error) {
                report.failures.push(VerifyFailure {
                    chapter: ch.id.clone(),
                    item: ch.exercise.solution_path.clone(),
                    reason: render_diag_list(&diags, &sm),
                });
            } else {
                report.solutions_verified += 1;
                if ch.exercise.runnable_tests {
                    let (passed, msg) = run_exercise_tests(&sol_path);
                    if passed {
                        report.runnable_tests_passed += 1;
                    } else {
                        report.failures.push(VerifyFailure {
                            chapter: ch.id.clone(),
                            item: ch.exercise.solution_path.clone(),
                            reason: format!("solution `@test` failed: {msg}"),
                        });
                    }
                }
            }
        }
        Err(e) => report.failures.push(VerifyFailure {
            chapter: ch.id.clone(),
            item: ch.exercise.solution_path.clone(),
            reason: format!("cannot read solution: {e}"),
        }),
    }

    for bug in &ch.exercise.expected_bugs {
        verify_expected_bug(curr_path, ch, bug, report);
    }

    for q in &ch.quiz {
        if q.options.is_empty() || q.correct_index >= q.options.len() {
            report.failures.push(VerifyFailure {
                chapter: ch.id.clone(),
                item: q.id.clone(),
                reason: "invalid quiz question schema or out-of-range `correct_index`".to_owned(),
            });
        } else {
            report.quiz_questions_verified += 1;
        }
    }
}

fn verify_expected_bug(
    curr_path: &Path,
    ch: &ChapterSpec,
    bug: &ExpectedBugSpec,
    report: &mut VerifyAllReport,
) {
    let bug_path = resolve_asset_path(curr_path, &bug.file);
    let Ok(src) = fs::read_to_string(&bug_path) else {
        report.failures.push(VerifyFailure {
            chapter: ch.id.clone(),
            item: bug.file.clone(),
            reason: "cannot read expected-bug fixture".to_owned(),
        });
        return;
    };
    let (_sm, diags) = analyze_via_db(&bug_path.display().to_string(), &src);
    let Some(diag) = diags
        .iter()
        .find(|d| d.code.to_string() == bug.expected_code)
    else {
        let found: Vec<String> = diags.iter().map(|d| d.code.to_string()).collect();
        report.failures.push(VerifyFailure {
            chapter: ch.id.clone(),
            item: bug.file.clone(),
            reason: format!("expected {}, got {:?}", bug.expected_code, found),
        });
        return;
    };

    let got_concept = diag.concept_tag.map(concept_tag_slug);
    if got_concept != Some(bug.expected_concept.as_str()) {
        report.failures.push(VerifyFailure {
            chapter: ch.id.clone(),
            item: bug.file.clone(),
            reason: format!(
                "expected ConceptTag `{}`, got `{:?}`",
                bug.expected_concept, got_concept
            ),
        });
        return;
    }

    if bug.expect_fixit {
        let Some(first_fix) = diag.fixits.first() else {
            report.failures.push(VerifyFailure {
                chapter: ch.id.clone(),
                item: bug.file.clone(),
                reason: format!("diagnostic {} missing `FixIt`", bug.expected_code),
            });
            return;
        };
        let patched = match apply_edits(&src, &first_fix.edits) {
            Ok(p) => p,
            Err(e) => {
                report.failures.push(VerifyFailure {
                    chapter: ch.id.clone(),
                    item: bug.file.clone(),
                    reason: format!("FixIt edit failed to apply: {e}"),
                });
                return;
            }
        };
        if bug.expect_fixit_clears_errors {
            let (patched_sm, patched_diags) = analyze_via_db("patched.kolv", &patched);
            if patched_diags.iter().any(|d| d.severity == Severity::Error) {
                report.failures.push(VerifyFailure {
                    chapter: ch.id.clone(),
                    item: bug.file.clone(),
                    reason: format!(
                        "FixIt left errors:\n{patched}\n{}",
                        render_diag_list(&patched_diags, &patched_sm)
                    ),
                });
                return;
            }
        }
    }

    report.bug_fixtures_verified += 1;
}

fn format_verify_report_text(r: &VerifyAllReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "verified {} chapters | {} solutions ({} runnable @test) | {} bug fixtures | {} quiz questions",
        r.chapters_verified,
        r.solutions_verified,
        r.runnable_tests_passed,
        r.bug_fixtures_verified,
        r.quiz_questions_verified,
    );
    for f in &r.failures {
        let _ = writeln!(out, "FAIL [ch {}] {}: {}", f.chapter, f.item, f.reason);
    }
    out
}

fn cmd_report(m: &ArgMatches) -> CliOutcome {
    let logs = m
        .get_one::<PathBuf>("logs")
        .map_or_else(|| Path::new("."), PathBuf::as_path);
    let format = m
        .get_one::<String>("format")
        .map_or("markdown", String::as_str);
    let events = match collect_telemetry_events(logs) {
        Ok(ev) => ev,
        Err(e) => return err_outcome(format!("{e}\n")),
    };
    let report = compute_cohort_report(&events);
    let rendered = if format == "json" {
        serde_json::to_string_pretty(&report).map_or_else(
            |e| format!("{{\"error\":\"{e}\"}}\n"),
            |mut j| {
                j.push('\n');
                j
            },
        )
    } else {
        render_markdown_report(&report)
    };
    if let Some(out_path) = m.get_one::<PathBuf>("out")
        && let Err(e) = fs::write(out_path, &rendered)
    {
        return err_outcome(format!("failed writing {}: {e}\n", out_path.display()));
    }
    CliOutcome {
        exit_code: 0,
        stdout: rendered,
        stderr: String::new(),
    }
}

fn collect_telemetry_events(logs_path: &Path) -> Result<Vec<TelemetryEvent>, String> {
    if logs_path.is_file() {
        return parse_telemetry_file(logs_path);
    }
    if logs_path.is_dir() {
        let mut files = Vec::new();
        for entry in fs::read_dir(logs_path)
            .map_err(|e| format!("cannot read log dir {}: {e}", logs_path.display()))?
        {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e == "json" || e == "jsonl")
            {
                files.push(p);
            }
        }
        files.sort();
        let mut events = Vec::new();
        for f in files {
            events.extend(parse_telemetry_file(&f)?);
        }
        return Ok(events);
    }
    Err(format!(
        "telemetry path `{}` not found",
        logs_path.display()
    ))
}

fn parse_telemetry_file(path: &Path) -> Result<Vec<TelemetryEvent>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed reading telemetry file {}: {e}", path.display()))?;
    if path.extension().and_then(|s| s.to_str()) == Some("json") {
        if let Ok(env) = serde_json::from_str::<TelemetryEnvelope>(&text) {
            return Ok(env.events);
        }
        if let Ok(arr) = serde_json::from_str::<Vec<TelemetryEvent>>(&text) {
            return Ok(arr);
        }
    }
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: TelemetryEvent = serde_json::from_str(trimmed).map_err(|e| {
            format!(
                "{}:{}: invalid telemetry event: {e}",
                path.display(),
                idx + 1
            )
        })?;
        out.push(ev);
    }
    Ok(out)
}

fn ratio(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        let n = f64::from(u32::try_from(num).unwrap_or(u32::MAX));
        let d = f64::from(u32::try_from(den).unwrap_or(u32::MAX));
        n / d
    }
}

fn ms_to_hours(ms: u64) -> f64 {
    let clamped = f64::from(u32::try_from(ms / 1000).unwrap_or(u32::MAX));
    clamped / 3600.0
}

fn percentile_sorted(sorted: &[f64], num: usize, den: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (sorted.len().saturating_sub(1) * num) / den.max(1);
    sorted[idx]
}

fn median_sorted(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        f64::midpoint(sorted[mid - 1], sorted[mid])
    } else {
        sorted[mid]
    }
}

type HotspotAcc = (usize, usize, Vec<f64>);
type HotspotMap = BTreeMap<(String, String), HotspotAcc>;
type HotspotList = Vec<((String, String), HotspotAcc)>;

fn build_top_hotspots(hotspots: HotspotMap) -> Vec<HotspotEntry> {
    let mut ranked: HotspotList = hotspots.into_iter().collect();
    ranked.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(5)
        .enumerate()
        .map(|(i, ((error_code, concept_tag), (occ, acc, mut times)))| {
            times.sort_by(f64::total_cmp);
            HotspotEntry {
                rank: i + 1,
                error_code,
                concept_tag,
                occurrences: occ,
                fixit_accepted: acc,
                fixit_acceptance_rate: ratio(acc, occ),
                median_time_to_fix_s: median_sorted(&times),
            }
        })
        .collect()
}

fn build_round_summaries(
    round_devs: &BTreeMap<String, BTreeMap<String, u64>>,
    round_counts: &BTreeMap<String, (usize, usize)>,
    round_quizzes: &BTreeMap<String, Vec<f64>>,
) -> Vec<RoundSummary> {
    let all_rounds: BTreeSet<String> = round_devs
        .keys()
        .chain(round_quizzes.keys())
        .cloned()
        .collect();
    all_rounds
        .into_iter()
        .map(|r| {
            let devs = round_devs.get(&r);
            let mut r_hours: Vec<f64> = devs
                .map(|m| m.values().copied().map(ms_to_hours).collect())
                .unwrap_or_default();
            r_hours.sort_by(f64::total_cmp);
            let (attempts, error_attempts) = round_counts.get(&r).copied().unwrap_or((0, 0));
            let qlist = round_quizzes.get(&r);
            let qmean = qlist.filter(|q| !q.is_empty()).map_or(0.0, |q| {
                q.iter().sum::<f64>() / f64::from(u32::try_from(q.len()).unwrap_or(1))
            });
            RoundSummary {
                round: r,
                participants: devs.map_or(0, BTreeMap::len),
                attempts,
                error_attempts,
                median_hours: median_sorted(&r_hours),
                mean_quiz_accuracy: qmean,
            }
        })
        .collect()
}

fn compute_cohort_report(events: &[TelemetryEvent]) -> CohortReport {
    let mut dev_hours: BTreeMap<String, u64> = BTreeMap::new();
    let mut round_devs: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    let mut round_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut round_quizzes: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut hotspots: BTreeMap<(String, String), (usize, usize, Vec<f64>)> = BTreeMap::new();
    let mut concept_totals: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut quiz_accs = Vec::new();
    let mut total_attempts = 0usize;
    let mut total_quizzes = 0usize;

    for ev in events {
        match ev {
            TelemetryEvent::ExerciseAttempt {
                participant,
                round,
                passed,
                elapsed_ms,
                error_codes,
                concept_tags,
                fixit_accepted,
                ..
            } => {
                total_attempts += 1;
                *dev_hours.entry(participant.clone()).or_insert(0) += *elapsed_ms;
                *round_devs
                    .entry(round.clone())
                    .or_default()
                    .entry(participant.clone())
                    .or_insert(0) += *elapsed_ms;
                let rc = round_counts.entry(round.clone()).or_insert((0, 0));
                rc.0 += 1;
                if !*passed {
                    rc.1 += 1;
                }
                let secs = f64::from(u32::try_from(*elapsed_ms / 1000).unwrap_or(u32::MAX));
                for (idx, code) in error_codes.iter().enumerate() {
                    let tag = concept_tags
                        .get(idx)
                        .or_else(|| concept_tags.first())
                        .cloned()
                        .unwrap_or_else(|| "type_boundary".to_owned());
                    let entry = hotspots
                        .entry((code.clone(), tag))
                        .or_insert((0, 0, Vec::new()));
                    entry.0 += 1;
                    if *fixit_accepted {
                        entry.1 += 1;
                    }
                    entry.2.push(secs);
                }
            }
            TelemetryEvent::QuizSubmission {
                round,
                score,
                total,
                concept_scores,
                ..
            } => {
                total_quizzes += 1;
                let acc = ratio(*score, *total);
                quiz_accs.push(acc);
                round_quizzes.entry(round.clone()).or_default().push(acc);
                for (tag, (c, t)) in concept_scores {
                    let slot = concept_totals.entry(tag.clone()).or_insert((0, 0));
                    slot.0 += *c;
                    slot.1 += *t;
                }
            }
        }
    }

    let mut hours_vec: Vec<f64> = dev_hours.values().copied().map(ms_to_hours).collect();
    hours_vec.sort_by(f64::total_cmp);
    let median_hours = median_sorted(&hours_vec);
    let p90_hours = percentile_sorted(&hours_vec, 9, 10);
    let mean_quiz_accuracy = if quiz_accs.is_empty() {
        0.0
    } else {
        quiz_accs.iter().sum::<f64>() / f64::from(u32::try_from(quiz_accs.len()).unwrap_or(1))
    };

    let concept_quiz_scores = concept_totals
        .into_iter()
        .map(|(concept_tag, (correct, total))| ConceptQuizScore {
            concept_tag,
            correct,
            total,
            accuracy: ratio(correct, total),
        })
        .collect();

    CohortReport {
        participants: dev_hours.len(),
        total_attempts,
        total_quiz_submissions: total_quizzes,
        median_hours,
        p90_hours,
        mean_quiz_accuracy,
        m3_time_gate_pass: !dev_hours.is_empty() && median_hours < 8.0,
        m3_quiz_gate_pass: !quiz_accs.is_empty() && mean_quiz_accuracy >= 0.85,
        top_hotspots: build_top_hotspots(hotspots),
        concept_quiz_scores,
        rounds: build_round_summaries(&round_devs, &round_counts, &round_quizzes),
    }
}

fn render_markdown_report(r: &CohortReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Kolv M3 Pedagogy & HCI Telemetry Report\n");
    let _ = writeln!(
        out,
        "- **Participants:** {} (`{}` exercise attempts, `{}` quiz submissions)",
        r.participants, r.total_attempts, r.total_quiz_submissions
    );
    let _ = writeln!(
        out,
        "- **Median Time-to-Productive:** {:.2}h (P90: {:.2}h) — Gate `< 8.0h`: {}",
        r.median_hours,
        r.p90_hours,
        if r.m3_time_gate_pass { "PASS" } else { "FAIL" }
    );
    let _ = writeln!(
        out,
        "- **Ownership/Value-Semantics Inventory Accuracy:** {:.1}% — Gate `>= 85.0%`: {}\n",
        r.mean_quiz_accuracy * 100.0,
        if r.m3_quiz_gate_pass { "PASS" } else { "FAIL" }
    );
    let _ = writeln!(out, "## Top-5 Error Hotspots\n");
    let _ = writeln!(
        out,
        "| Rank | Code | ConceptTag | Count | FixIt Rate | Median Time (s) |"
    );
    let _ = writeln!(out, "|---|---|---|---|---|---|");
    for h in &r.top_hotspots {
        let _ = writeln!(
            out,
            "| {} | `{}` | `{}` | {} | {:.1}% | {:.1} |",
            h.rank,
            h.error_code,
            h.concept_tag,
            h.occurrences,
            h.fixit_acceptance_rate * 100.0,
            h.median_time_to_fix_s
        );
    }
    if !r.rounds.is_empty() {
        let _ = writeln!(out, "\n## Study Rounds\n");
        let _ = writeln!(
            out,
            "| Round | N | Attempts | Error Attempts | Median (h) | Quiz Accuracy |"
        );
        let _ = writeln!(out, "|---|---|---|---|---|---|");
        for rd in &r.rounds {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {:.2} | {:.1}% |",
                rd.round,
                rd.participants,
                rd.attempts,
                rd.error_attempts,
                rd.median_hours,
                rd.mean_quiz_accuracy * 100.0
            );
        }
    }
    out
}

fn write_telemetry_jsonl(
    log_dir: &Path,
    participant: &str,
    ev: &TelemetryEvent,
) -> Result<(), String> {
    fs::create_dir_all(log_dir)
        .map_err(|e| format!("failed creating log dir {}: {e}", log_dir.display()))?;
    let safe_name: String = participant
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let log_file = log_dir.join(format!("{safe_name}.jsonl"));
    let line = serde_json::to_string(ev).map_err(|e| e.to_string())?;
    let mut handle = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_file)
        .map_err(|e| format!("failed opening telemetry log {}: {e}", log_file.display()))?;
    writeln!(handle, "{line}").map_err(|e| format!("failed writing telemetry log: {e}"))
}

fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempLogDir(PathBuf);

    impl TempLogDir {
        fn new(label: &str) -> Self {
            let p = std::env::temp_dir()
                .join(format!("kolv_learn_unit_{label}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).expect("mkdir");
            Self(p)
        }
    }

    impl Drop for TempLogDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn learn_db_analysis_and_telemetry_roundtrip() {
        let (_sm, diags) = analyze_via_db("bad.kolv", "fn bad(x) -> Int:\n    return x\n");
        assert!(diags.iter().any(|d| d.code.to_string() == "E0201"));

        let dir = TempLogDir::new("jsonl");
        let events = vec![
            TelemetryEvent::ExerciseAttempt {
                participant: "dev01".to_owned(),
                round: "baseline".to_owned(),
                chapter_id: "01".to_owned(),
                exercise_id: "ch01".to_owned(),
                passed: false,
                elapsed_ms: 1_200_000,
                error_codes: vec!["E0210".to_owned()],
                concept_tags: vec!["value_semantics_alias".to_owned()],
                fixit_available: true,
                fixit_accepted: true,
                timestamp_epoch_s: 1_700_000_000,
            },
            TelemetryEvent::ExerciseAttempt {
                participant: "dev01".to_owned(),
                round: "baseline".to_owned(),
                chapter_id: "01".to_owned(),
                exercise_id: "ch01".to_owned(),
                passed: true,
                elapsed_ms: 600_000,
                error_codes: Vec::new(),
                concept_tags: Vec::new(),
                fixit_available: false,
                fixit_accepted: false,
                timestamp_epoch_s: 1_700_000_600,
            },
            TelemetryEvent::QuizSubmission {
                participant: "dev01".to_owned(),
                round: "baseline".to_owned(),
                chapter_id: "01".to_owned(),
                score: 9,
                total: 10,
                concept_scores: BTreeMap::from([("value_semantics_alias".to_owned(), (9, 10))]),
                timestamp_epoch_s: 1_700_001_000,
            },
        ];
        for ev in &events {
            write_telemetry_jsonl(&dir.0, "dev01", ev).expect("write log");
        }
        let loaded = collect_telemetry_events(&dir.0).expect("load logs");
        assert_eq!(loaded.len(), 3);
        let rep = compute_cohort_report(&loaded);
        assert_eq!(rep.participants, 1);
        assert!(rep.m3_time_gate_pass);
        assert!(rep.m3_quiz_gate_pass);
        assert_eq!(rep.top_hotspots[0].error_code, "E0210");
        assert_eq!(rep.top_hotspots[0].occurrences, 1);
        let md = render_markdown_report(&rep);
        assert!(md.contains("Top-5 Error Hotspots"));
    }
}
