//! Interactive JIT Read-Eval-Print Loop (`kolv repl`).

use std::io::{self, BufRead, Write};

use kolv_codegen_cranelift::{JitEngine, JitResult, compile_source_to_mir};
use kolv_explain::{explain_source, render_text};
use kolv_span::FileId;

use crate::runner::CliOutcome;

/// Stateful interactive Kolv JIT session accumulating declarations across inputs.
#[derive(Debug, Default)]
pub struct ReplSession {
    defs: String,
    eval_counter: u32,
}

impl ReplSession {
    /// Evaluates one complete top-level declaration, command (`:help`, `:explain`, `:reset`, `:quit`), or expression.
    ///
    /// Returns `Ok(None)` when the session should terminate (`:quit` / `:q`).
    pub fn eval_input(&mut self, raw: &str) -> Result<Option<String>, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Some(String::new()));
        }
        if matches!(trimmed, ":quit" | ":q") {
            return Ok(None);
        }
        if trimmed == ":help" {
            return Ok(Some(
                "Commands: :help, :explain <fn>, :reset, :quit (:q)\nEnter declarations (`fn`, `struct`, `enum`) or expressions to JIT-evaluate.\n"
                    .to_owned(),
            ));
        }
        if trimmed == ":reset" {
            self.defs.clear();
            self.eval_counter = 0;
            return Ok(Some("session cleared\n".to_owned()));
        }
        if let Some(target_fn) = trimmed.strip_prefix(":explain") {
            let fn_name = target_fn.trim();
            let filter = (!fn_name.is_empty()).then_some(fn_name);
            let rep = explain_source("<repl>", &self.defs, filter);
            return Ok(Some(render_text(&rep)));
        }

        if is_top_level_decl(trimmed) {
            let mut candidate = self.defs.clone();
            if !candidate.is_empty() && !candidate.ends_with('\n') {
                candidate.push('\n');
            }
            candidate.push_str(trimmed);
            candidate.push('\n');
            self.eval_counter += 1;
            let _ = compile_source_to_mir(FileId(self.eval_counter), &candidate)
                .map_err(|e| e.to_string())?;
            self.defs = candidate;
            return Ok(Some("defined\n".to_owned()));
        }

        self.eval_expr(trimmed).map(|s| Some(format!("{s}\n")))
    }

    fn eval_expr(&mut self, expr: &str) -> Result<String, String> {
        self.eval_counter += 1;
        let fid = FileId(self.eval_counter);
        let mut last_err = None;
        for ret_ty in ["Int", "F64", "Bool", "Unit"] {
            let wrapped = if ret_ty == "Unit" {
                format!("{}\nfn __kolv_repl_entry():\n    {expr}\n", self.defs)
            } else {
                format!(
                    "{}\nfn __kolv_repl_entry() -> {ret_ty}:\n    return {expr}\n",
                    self.defs
                )
            };
            match compile_source_to_mir(fid, &wrapped) {
                Ok(mir) => {
                    let jit = JitEngine::compile(&mir).map_err(|e| e.to_string())?;
                    let res = jit
                        .call_main("__kolv_repl_entry")
                        .map_err(|e| e.to_string())?;
                    return Ok(match res {
                        JitResult::Unit => "()".to_owned(),
                        other => other.to_string(),
                    });
                }
                Err(err) => last_err = Some(err.to_string()),
            }
        }
        Err(last_err.unwrap_or_else(|| "unable to evaluate expression".to_owned()))
    }
}

fn is_top_level_decl(trimmed: &str) -> bool {
    [
        "fn ", "@fip", "struct ", "enum ", "trait ", "impl ", "bundle ",
    ]
    .iter()
    .any(|kw| trimmed.starts_with(kw))
}

/// Runs an interactive REPL reading lines from standard input.
pub fn run_repl_stdio() -> CliOutcome {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut session = ReplSession::default();
    let mut pending_block = String::new();

    let _ = writeln!(
        stdout,
        "Kolv {} JIT REPL (:help for commands, empty line finishes blocks)",
        env!("CARGO_PKG_VERSION")
    );

    let mut lines = stdin.lock().lines();
    loop {
        let prompt = if pending_block.is_empty() {
            "kolv> "
        } else {
            "....> "
        };
        let _ = write!(stdout, "{prompt}");
        let _ = stdout.flush();

        let Some(Ok(line)) = lines.next() else {
            if !pending_block.trim().is_empty()
                && let Err(err) = session.eval_input(&pending_block)
            {
                let _ = writeln!(stdout, "error: {err}");
            }
            break;
        };

        if !pending_block.is_empty() {
            if line.trim().is_empty() {
                let block = std::mem::take(&mut pending_block);
                if handle_eval(&mut session, &block, &mut stdout) {
                    break;
                }
            } else {
                pending_block.push_str(&line);
                pending_block.push('\n');
            }
            continue;
        }

        if line.trim_end().ends_with(':') {
            pending_block.push_str(&line);
            pending_block.push('\n');
            continue;
        }

        if handle_eval(&mut session, &line, &mut stdout) {
            break;
        }
    }

    CliOutcome::default()
}

fn handle_eval(session: &mut ReplSession, input: &str, stdout: &mut impl Write) -> bool {
    match session.eval_input(input) {
        Ok(None) => true,
        Ok(Some(msg)) => {
            if !msg.is_empty() {
                let _ = write!(stdout, "{msg}");
            }
            false
        }
        Err(err) => {
            let _ = writeln!(stdout, "error: {err}");
            false
        }
    }
}
