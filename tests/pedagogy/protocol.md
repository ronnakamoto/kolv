# M3 Ergonomics & Onboarding Empirical Study Protocol

## 1. Study Objective

Measure whether Kolv's explicit boundary signatures, four-shift curriculum (`docs/tutorial/01_*.md`..`08_*.md`), teaching diagnostics (`ConceptTag` + `FixIt`), and `kolv explain` enable Python-experienced developers to reach independent capstone productivity in under one workday (`< 8 hours`) with high accuracy on the Value-Semantics & Borrowing Inventory (`>= 85%`).

## 2. Participant Criteria & Cohort Size

- **Sample Size:** `n = 10` to `20` external developers across two iterative cohorts (`baseline` and `post_iteration`).
- **Inclusion Criteria:** At least 1 year of regular Python development experience; little or no prior Kolv experience.
- **Consent & Telemetry Privacy:** All instrumentation (`kolv learn check --log-dir ...`, `kolv learn quiz --log-dir ...`) writes **strictly locally** into participant-designated `.jsonl` files using pseudonymous participant IDs (`p01`..`p20`). Log files are submitted only with explicit opt-in consent at study completion. Zero network calls are ever made by `kolv learn`.

## 3. Standardized Session Sequence & Timing Rubric

1. **Setup (10 min):** Verify `kolv --version`, run `kolv lsp` editor smoke check (or CLI workflow), create local consent-approved log directory.
2. **Guided Curriculum & Checkpoints (Ch 1–7):** Participants progress sequentially through Chapters 1–7 (`docs/tutorial/`), completing each starter exercise (`kolv learn check ch0N <file> --log-dir ...`) and check-your-understanding quiz (`kolv learn quiz 0N --log-dir ...`).
3. **Unassisted Capstone (`ch08`):** Participants build and test Chapter 8 (`ch08_starter.kolv`) cleanly **without instructor rescue**.
   - **Time-to-Productive Metric:** Sum of elapsed active session time (`elapsed_ms`) from Ch 1 start to passing `ch08` `@test` suite under zero heap allocation.
   - **Rescue Rule:** If a participant stalls for `> 15 min` on an environment setup failure unrelated to Kolv semantics, record an environment note; semantic stalls remain part of measured time and inform diagnostic iteration.
4. **Value-Semantics & Borrowing Inventory Assessment:** Score combined Ch 1–8 prediction & concept questions tagged by `ConceptTag` (`type_boundary`, `value_semantics_alias`, `borrow_mode`, `resource_cleanup`, `arena_handle`, `capsule_detach`, `fip_allocation`, `syntax_indentation`).

## 4. Closed-Loop Diagnostic Iteration Protocol

After completing the `"baseline"` cohort (`n >= 5`):

1. Aggregate telemetry locally:
   ```sh
   kolv learn report <logs_dir> --format markdown --out cohort_report.md
   kolv learn report <logs_dir> --format json --out cohort_report.json
   ```
2. Extract ranked **Top-5 Error Hotspots** (`ErrorCode` + `ConceptTag` frequency, `FixIt` acceptance rate, and median time-to-fix).
3. Update `kolv-diag` help text, `kolv-cap`/`kolv-types` `FixIt` applicability, and `docs/tutorial/` examples to address the Top-5 hotspots directly.
4. Execute `"post_iteration"` cohort (`n >= 5`) using the updated diagnostics cleanly separated by `--round post_iteration`.

## 5. M3 Exit Criteria

- **Time Gate:** Cohort median time-to-productive across Ch 1–8 capstone **strictly `< 8.0 hours`** without instructor rescue.
- **Comprehension Gate:** Mean score on the Value-Semantics & Borrowing Inventory **`>= 85.0%`**.
- **Hotspot Closure:** Top-5 baseline error hotspots show reduced frequency and median time-to-fix in `post_iteration`, verified reproducibly via `kolv learn verify-all`.
