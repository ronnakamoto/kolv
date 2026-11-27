//! End-to-end verification of `kolv learn`, interactive curriculum exercises, FixIts, and telemetry.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("kolv_pedagogy_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create pedagogy temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn kolv_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_kolv"));
    cmd.current_dir(repo_root());
    cmd
}

#[test]
fn verify_all_curriculum_exercises_fixits_and_quizzes() {
    let out = kolv_cmd()
        .args(["learn", "verify-all", "--json"])
        .output()
        .expect("run kolv learn verify-all");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "verify-all failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let parsed: Value = serde_json::from_str(&stdout).expect("parse verify-all json");
    assert_eq!(parsed["chapters_verified"], 8);
    assert_eq!(parsed["solutions_verified"], 8);
    assert_eq!(parsed["runnable_tests_passed"], 6);
    assert_eq!(parsed["bug_fixtures_verified"], 14);
    assert!(parsed["quiz_questions_verified"].as_u64().unwrap_or(0) >= 16);
    assert_eq!(
        parsed["failures"].as_array().map(Vec::len),
        Some(0),
        "{parsed}"
    );
}

#[test]
fn learn_list_check_and_quiz_log_telemetry() {
    let list_out = kolv_cmd()
        .args(["learn", "list"])
        .output()
        .expect("run kolv learn list");
    assert!(list_out.status.success());
    let list_txt = String::from_utf8_lossy(&list_out.stdout);
    for ch in [
        "[01]", "[02]", "[03]", "[04]", "[05]", "[06]", "[07]", "[08]",
    ] {
        assert!(
            list_txt.contains(ch),
            "missing chapter {ch} in:\n{list_txt}"
        );
    }

    let tmp = TempDirGuard::new("session");
    let log_dir = tmp.path().to_str().expect("utf8 path");

    let fail_check = kolv_cmd()
        .args([
            "learn",
            "check",
            "ch03",
            "docs/tutorial/exercises/ch03_bug_missing_inout.kolv",
            "--log-dir",
            log_dir,
            "--participant",
            "dev_pilot",
            "--round",
            "baseline",
            "--elapsed-ms",
            "45000",
        ])
        .output()
        .expect("run failing exercise check");
    assert!(!fail_check.status.success());
    let fail_stderr = String::from_utf8_lossy(&fail_check.stderr);
    assert!(fail_stderr.contains("E0302"), "{fail_stderr}");

    let pass_check = kolv_cmd()
        .args([
            "learn",
            "check",
            "ch03",
            "docs/tutorial/exercises/ch03_solution.kolv",
            "--log-dir",
            log_dir,
            "--participant",
            "dev_pilot",
            "--round",
            "baseline",
            "--elapsed-ms",
            "25000",
            "--fixit-accepted",
        ])
        .output()
        .expect("run passing exercise check");
    assert!(
        pass_check.status.success(),
        "{}",
        String::from_utf8_lossy(&pass_check.stderr)
    );

    let quiz_out = kolv_cmd()
        .args([
            "learn",
            "quiz",
            "02",
            "--answers",
            "1,1",
            "--log-dir",
            log_dir,
            "--participant",
            "dev_pilot",
            "--round",
            "baseline",
        ])
        .output()
        .expect("run quiz");
    assert!(quiz_out.status.success());
    let quiz_stdout = String::from_utf8_lossy(&quiz_out.stdout);
    assert!(quiz_stdout.contains("Score: 2/2"), "{quiz_stdout}");

    let logged = fs::read_to_string(tmp.path().join("dev_pilot.jsonl")).expect("read jsonl log");
    assert!(logged.contains("\"E0302\""));
    assert!(logged.contains("\"borrow_mode\""));
    assert!(logged.contains("\"quiz_submission\""));
}

#[test]
fn learn_report_aggregates_cohort_metrics() {
    let sample_json = kolv_cmd()
        .args([
            "learn",
            "report",
            "tests/pedagogy/sample_telemetry_report.json",
            "--format",
            "json",
        ])
        .output()
        .expect("run report json");
    assert!(sample_json.status.success());
    let rep: Value = serde_json::from_slice(&sample_json.stdout).expect("parse report json");
    assert_eq!(rep["participants"], 12);
    assert_eq!(rep["top_hotspots"].as_array().map(Vec::len), Some(5));
    assert_eq!(rep["m3_time_gate_pass"], true);
    assert_eq!(rep["m3_quiz_gate_pass"], true);

    let rounds = rep["rounds"].as_array().expect("rounds array");
    let baseline = rounds
        .iter()
        .find(|r| r["round"] == "baseline")
        .expect("baseline round");
    let post = rounds
        .iter()
        .find(|r| r["round"] == "post_iteration")
        .expect("post_iteration round");
    assert!(
        post["median_hours"].as_f64().unwrap_or(99.0)
            < baseline["median_hours"].as_f64().unwrap_or(0.0)
    );
    assert!(
        post["error_attempts"].as_u64().unwrap_or(99)
            < baseline["error_attempts"].as_u64().unwrap_or(0)
    );

    let sample_md = kolv_cmd()
        .args([
            "learn",
            "report",
            "tests/pedagogy/sample_telemetry_report.json",
            "--format",
            "markdown",
        ])
        .output()
        .expect("run report markdown");
    assert!(sample_md.status.success());
    let md_txt = String::from_utf8_lossy(&sample_md.stdout);
    assert!(md_txt.contains("Top-5 Error Hotspots"), "{md_txt}");
}
