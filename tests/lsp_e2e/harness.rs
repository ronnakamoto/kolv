//! End-to-end JSON-RPC stdio integration tests and incremental latency benchmark for `kolv lsp`.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

struct LspClient {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    next_id: i64,
    diag_queue: VecDeque<(String, Vec<Value>)>,
}

impl Drop for LspClient {
    fn drop(&mut self) {
        let _ = self.stdin.take();
        if let Ok(None) = self.child.try_wait() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl LspClient {
    fn spawn() -> Self {
        let bin = std::env::var_os("KOLV_LSP_BIN")
            .unwrap_or_else(|| std::ffi::OsString::from(env!("CARGO_BIN_EXE_kolv")));
        let mut child = Command::new(bin)
            .arg("lsp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn kolv lsp");
        let stdin = Some(child.stdin.take().expect("stdin"));
        let stdout = BufReader::new(child.stdout.take().expect("stdout"));
        Self {
            child,
            stdin,
            stdout,
            next_id: 1,
            diag_queue: VecDeque::new(),
        }
    }

    fn send(&mut self, msg: &Value) {
        let body = serde_json::to_string(msg).expect("serialize");
        let frame = format!("Content-Length: {}\r\n\r\n{body}", body.len());
        let stdin = self.stdin.as_mut().expect("stdin open");
        stdin.write_all(frame.as_bytes()).expect("write frame");
        stdin.flush().expect("flush");
    }

    fn read_msg(&mut self) -> Value {
        let mut content_len = None;
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).expect("read header");
            assert!(n > 0, "LSP server EOF while reading headers");
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
                content_len = rest.trim().parse::<usize>().ok();
            }
        }
        let len = content_len.expect("Content-Length header");
        let mut buf = vec![0u8; len];
        self.stdout.read_exact(&mut buf).expect("read body");
        serde_json::from_slice(&buf).expect("parse json")
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let mut msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
        });
        if let Some(obj) = msg.as_object_mut() {
            obj.insert("params".to_owned(), params);
        }
        self.send(&msg);
        loop {
            let msg = self.read_msg();
            if msg.get("id").and_then(Value::as_i64) == Some(id) {
                return msg;
            }
            self.stash_notification(&msg);
        }
    }

    fn notify(&mut self, method: &str, params: Value) {
        let mut msg = json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        if let Some(obj) = msg.as_object_mut() {
            obj.insert("params".to_owned(), params);
        }
        self.send(&msg);
    }

    fn stash_notification(&mut self, msg: &Value) {
        if msg.get("method").and_then(Value::as_str) == Some("textDocument/publishDiagnostics")
            && let Some(params) = msg.get("params")
            && let Some(uri) = params.get("uri").and_then(Value::as_str)
            && let Some(diags) = params.get("diagnostics").and_then(Value::as_array)
        {
            self.diag_queue.push_back((uri.to_owned(), diags.clone()));
        }
    }

    fn clear_diagnostics(&mut self, uri: &str) {
        self.diag_queue.retain(|(u, _)| u != uri);
    }

    fn wait_for_diagnostics(&mut self, target_uri: &str) -> Vec<Value> {
        if let Some(pos) = self.diag_queue.iter().position(|(u, _)| u == target_uri) {
            return self.diag_queue.remove(pos).expect("pos").1;
        }
        loop {
            let msg = self.read_msg();
            self.stash_notification(&msg);
            if let Some(pos) = self.diag_queue.iter().position(|(u, _)| u == target_uri) {
                return self.diag_queue.remove(pos).expect("pos").1;
            }
        }
    }

    fn initialize(&mut self, root_uri: Option<&str>) {
        let mut params = json!({
            "processId": null,
            "capabilities": {
                "textDocument": {
                    "codeAction": { "codeActionLiteralSupport": { "codeActionKind": { "valueSet": ["quickfix"] } } }
                }
            },
            "initializationOptions": { "explainOverlay": true }
        });
        if let Some(root) = root_uri {
            params["rootUri"] = json!(root);
        } else {
            params["rootUri"] = Value::Null;
        }
        let init = self.request("initialize", params);
        assert!(init["result"]["capabilities"]["hoverProvider"].is_boolean());
        self.notify("initialized", json!({}));
    }

    fn open(&mut self, uri: &str, text: &str) -> Vec<Value> {
        self.clear_diagnostics(uri);
        self.notify(
            "textDocument/didOpen",
            json!({
                "textDocument": {
                    "uri": uri,
                    "languageId": "kolv",
                    "version": 1,
                    "text": text,
                }
            }),
        );
        self.wait_for_diagnostics(uri)
    }

    fn change_full(&mut self, uri: &str, version: i64, text: &str) -> Vec<Value> {
        self.clear_diagnostics(uri);
        self.notify(
            "textDocument/didChange",
            json!({
                "textDocument": { "uri": uri, "version": version },
                "contentChanges": [{ "text": text }]
            }),
        );
        self.wait_for_diagnostics(uri)
    }

    fn shutdown(mut self) {
        let _ = self.request("shutdown", Value::Null);
        self.notify("exit", Value::Null);
        drop(self.stdin.take());
        let status = self.child.wait().expect("wait kolv lsp");
        assert!(status.success(), "kolv lsp exited non-zero: {status}");
    }
}

fn path_to_uri(p: &Path) -> String {
    let abs = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    format!("file://{}", abs.display())
}

fn lsp_pos_to_byte(text: &str, line: usize, ch_utf16: usize) -> usize {
    let mut cur_line = 0usize;
    let mut start = 0usize;
    for (i, b) in text.bytes().enumerate() {
        if cur_line == line {
            break;
        }
        if b == b'\n' {
            cur_line += 1;
            start = i + 1;
        }
    }
    let slice = &text[start..];
    let mut col = 0usize;
    for (i, c) in slice.char_indices() {
        if col >= ch_utf16 || c == '\n' {
            return start + i;
        }
        col += c.len_utf16();
    }
    start + slice.len()
}

fn apply_workspace_edits(text: &str, edits: &[Value]) -> String {
    let mut mapped: Vec<(usize, usize, String)> = edits
        .iter()
        .map(|e| {
            let sl = e["range"]["start"]["line"].as_u64().expect("sl") as usize;
            let sc = e["range"]["start"]["character"].as_u64().expect("sc") as usize;
            let el = e["range"]["end"]["line"].as_u64().expect("el") as usize;
            let ec = e["range"]["end"]["character"].as_u64().expect("ec") as usize;
            let new_text = e["newText"].as_str().expect("newText").to_owned();
            (
                lsp_pos_to_byte(text, sl, sc),
                lsp_pos_to_byte(text, el, ec),
                new_text,
            )
        })
        .collect();
    mapped.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    let mut out = text.to_owned();
    for (lo, hi, rep) in mapped {
        out.replace_range(lo..hi, &rep);
    }
    out
}

fn verify_quickfix_roundtrip(
    client: &mut LspClient,
    uri: &str,
    src: &str,
    expected_code: &str,
    version: &mut i64,
) -> String {
    let diags = client.open(uri, src);
    let diag = diags
        .iter()
        .find(|d| d["code"].as_str() == Some(expected_code))
        .unwrap_or_else(|| panic!("expected {expected_code}, got {diags:?}"));
    let actions = client.request(
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": uri },
            "range": diag["range"],
            "context": { "diagnostics": [diag] }
        }),
    );
    let edits = actions["result"]
        .as_array()
        .and_then(|arr| {
            arr.iter().find(|a| {
                a["title"]
                    .as_str()
                    .is_some_and(|t| t.contains(expected_code))
            })
        })
        .and_then(|a| a["edit"]["changes"][uri].as_array())
        .unwrap_or_else(|| panic!("expected FixIt for {expected_code}, got {actions}"));
    let fixed = apply_workspace_edits(src, edits);
    *version += 1;
    let after = client.change_full(uri, *version, &fixed);
    let errors: Vec<&Value> = after
        .iter()
        .filter(|d| d["severity"].as_u64() == Some(1))
        .collect();
    assert!(
        errors.is_empty(),
        "{expected_code} fix still had errors:\n{fixed}\n{errors:?}"
    );
    fixed
}

#[test]
fn quickfixes_for_all_four_python_to_kolv_shifts() {
    let mut client = LspClient::spawn();
    client.initialize(None);
    let mut ver = 1;

    let cases = [
        (
            "file:///tmp/qf_let.kolv",
            "fn bad_let():\n    let xs = Vec[Int].new()\n    xs.push(1)\n",
            "E0210",
        ),
        (
            "file:///tmp/qf_inout.kolv",
            "fn bump(x: inout Int):\n    return\n\nfn caller(y: in Int):\n    bump(y)\n",
            "E0302",
        ),
        (
            "file:///tmp/qf_escape.kolv",
            "fn leak(x: in Int) -> in Int:\n    return x\n",
            "E0303",
        ),
        (
            "file:///tmp/qf_cycle.kolv",
            "struct BadNode:\n    next: BadNode\n",
            "E0205",
        ),
        (
            "file:///tmp/qf_try.kolv",
            "fn f() -> Result[Int, Str]:\n    return Ok(1)\n\nfn g() -> Result[Int, Str]:\n    let x: Int = f()\n    return Ok(x)\n",
            "E0220",
        ),
        (
            "file:///tmp/qf_coerce.kolv",
            "fn mix(x: Int) -> F64:\n    return x\n",
            "E0203",
        ),
        (
            "file:///tmp/qf_match.kolv",
            "enum Color:\n    Red\n    Green\n    Blue\n\nfn code(c: Color) -> Int:\n    match c:\n        Red => 1\n        Green => 2\n",
            "E0212",
        ),
    ];

    for (uri, src, code) in cases {
        let _ = verify_quickfix_roundtrip(&mut client, uri, src, code, &mut ver);
    }

    // Shift-1 Python alias hint (N0301), Shift-4 Capsule detach hint (N0601), & @fip alias (E0501)
    let py_diags = client.open(
        "file:///tmp/py_alias.kolv",
        "fn f() -> Int:\n    var a = [1, 2]\n    var b = a\n    b.push(3)\n    return a.len()\n",
    );
    assert!(
        py_diags.iter().any(|d| d["code"].as_str() == Some("N0301")),
        "{py_diags:?}"
    );

    let cap_diags = client.open(
        "file:///tmp/cap_detach.kolv",
        "fn pop_s(c: in Shared[Capsule[Map[Str, Str]]], k: in Str) -> Str:\n    return c.lock(|m: inout Map[Str, Str]|\n        return m[k]\n    )\n",
    );
    assert!(
        cap_diags
            .iter()
            .any(|d| d["code"].as_str() == Some("N0601")),
        "{cap_diags:?}"
    );

    let fip_diags = client.open(
        "file:///tmp/fip_alias.kolv",
        "enum Tree:\n    Leaf(Int)\n    Node(Tree, Tree)\n\n@fip\nfn bad(take tree: Tree) -> Tree:\n    let saved = tree\n    match tree:\n        Leaf(v) => Leaf(v)\n        Node(l, r) => Node(l, r)\n",
    );
    let e0501 = fip_diags
        .iter()
        .find(|d| d["code"].as_str() == Some("E0501"))
        .expect("E0501");
    assert!(
        e0501["relatedInformation"]
            .as_array()
            .is_some_and(|r| !r.is_empty())
    );

    client.shutdown();
}

#[test]
fn hover_inlay_definition_references_rename_completion_and_formatting() {
    let root = std::env::temp_dir().join(format!("kolv_lsp_features_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("mkdir");
    let lib_path = root.join("lib.kolv");
    let app_path = root.join("app.kolv");
    let lib_src = "# helper module\nfn helper_scale(x: Int) -> Int:\n    return x * 2\n";
    let app_src = "\
enum Tree:
    Leaf(Int)
    Node(Tree, Tree)

fn append_metric(table: inout Map[Str, Vec[F64]], key: in Str, val: F64):
    table.entry(key, default: Vec.new()).push(val)

@fip
fn mirror(take tree: Tree) -> Tree:
    match tree:
        Leaf(v) => Leaf(v)
        Node(l, r) => Node(mirror(take r), mirror(take l))

fn compute(n: Int) -> Int:
    let out = helper_scale(n)
    return out
";
    fs::write(&lib_path, lib_src).expect("write lib");
    fs::write(&app_path, app_src).expect("write app");

    let root_uri = path_to_uri(&root);
    let lib_uri = path_to_uri(&lib_path);
    let app_uri = path_to_uri(&app_path);

    let mut client = LspClient::spawn();
    client.initialize(Some(&root_uri));
    let _ = client.open(&lib_uri, lib_src);
    let app_diags = client.open(&app_uri, app_src);
    assert!(app_diags.is_empty(), "{app_diags:?}");

    // 1. Hover over `table.entry(...).push(val)`
    let push_col = "    table.entry(key, default: Vec.new()).push".len() - 1;
    let hov_push = client.request(
        "textDocument/hover",
        json!({ "textDocument": { "uri": app_uri }, "position": { "line": 5, "character": push_col } }),
    );
    let push_md = hov_push["result"]["contents"]["value"]
        .as_str()
        .expect("push hover");
    assert!(
        push_md.contains("inout") && push_md.contains("zero COW copy"),
        "{push_md}"
    );

    // 2. Hover over `@fip mirror`
    let hov_fip = client.request(
        "textDocument/hover",
        json!({ "textDocument": { "uri": app_uri }, "position": { "line": 8, "character": 5 } }),
    );
    let fip_md = hov_fip["result"]["contents"]["value"]
        .as_str()
        .expect("fip hover");
    assert!(
        fip_md.contains("PASS:") && fip_md.contains("reuse"),
        "{fip_md}"
    );

    // 3. Inlay hints
    let hints = client.request(
        "textDocument/inlayHint",
        json!({
            "textDocument": { "uri": app_uri },
            "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 17, "character": 0 } }
        }),
    );
    let hint_labels: Vec<&str> = hints["result"]
        .as_array()
        .expect("hints")
        .iter()
        .filter_map(|h| h["label"].as_str())
        .collect();
    assert!(
        hint_labels.iter().any(|l| l.contains(": Int")),
        "{hint_labels:?}"
    );
    assert!(
        hint_labels.iter().any(|l| l.contains("@fip")),
        "{hint_labels:?}"
    );

    // 4. Go-to-def, references, rename, completion, and formatting
    verify_nav_completion_and_fmt(&mut client, &root_uri, &lib_uri, lib_src, &app_uri);

    client.shutdown();
    let _ = fs::remove_dir_all(&root);
}

fn verify_nav_completion_and_fmt(
    client: &mut LspClient,
    root_uri: &str,
    lib_uri: &str,
    lib_src: &str,
    app_uri: &str,
) {
    let def = client.request(
        "textDocument/definition",
        json!({ "textDocument": { "uri": app_uri }, "position": { "line": 14, "character": 16 } }),
    );
    assert_eq!(def["result"]["uri"].as_str(), Some(lib_uri));

    let refs = client.request(
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": 5 },
            "context": { "includeDeclaration": true }
        }),
    );
    assert!(
        refs["result"].as_array().is_some_and(|a| a.len() >= 2),
        "{refs}"
    );

    let ren = client.request(
        "textDocument/rename",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": 5 },
            "newName": "scale_twice"
        }),
    );
    let renamed_lib = apply_workspace_edits(
        lib_src,
        ren["result"]["changes"][lib_uri]
            .as_array()
            .expect("lib edits"),
    );
    assert!(
        renamed_lib.contains("# helper module\nfn scale_twice("),
        "{renamed_lib}"
    );

    let comp_uri = format!("{root_uri}/comp.kolv");
    let comp_src = "fn c(v: inout Vec[Int]):\n    v.\n";
    let _ = client.open(&comp_uri, comp_src);
    let comp = client.request(
        "textDocument/completion",
        json!({ "textDocument": { "uri": comp_uri }, "position": { "line": 1, "character": 6 } }),
    );
    let comp_labels: Vec<&str> = comp["result"]
        .as_array()
        .expect("comp items")
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        comp_labels.contains(&"push") && comp_labels.contains(&"at"),
        "{comp_labels:?}"
    );

    let fmt_uri = format!("{root_uri}/fmt.kolv");
    let ugly = "fn   f( x:Int )->Int:\n    return   x+1\n";
    let _ = client.open(&fmt_uri, ugly);
    let fmt = client.request(
        "textDocument/formatting",
        json!({ "textDocument": { "uri": fmt_uri }, "options": { "tabSize": 4, "insertSpaces": true } }),
    );
    let edits = fmt["result"].as_array().expect("fmt edits");
    let formatted = apply_workspace_edits(ugly, edits);
    assert_eq!(formatted, "fn f(x: Int) -> Int:\n    return x + 1\n");
}

#[test]
fn incremental_50_file_1000_line_p99_under_100ms() {
    let root = std::env::temp_dir().join(format!("kolv_lsp_bench_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("mkdir");

    for idx in 0..49 {
        let p = root.join(format!("mod_{idx:02}.kolv"));
        let code =
            format!("fn helper_{idx}(x: Int) -> Int:\n    let y = x + {idx}\n    return y * 2\n");
        fs::write(&p, code).expect("write helper");
    }

    let target_path = root.join("big_app.kolv");
    let mut big = String::new();
    for idx in 0..100 {
        let _ = writeln!(big, "fn compute_{idx}(a: Int, b: Int) -> Int:");
        let _ = writeln!(big, "    let s0 = a + {idx}");
        let _ = writeln!(big, "    let s1 = b * 2");
        let _ = writeln!(big, "    let s2 = s0 + s1");
        let _ = writeln!(big, "    let s3 = s2 - {idx}");
        let _ = writeln!(big, "    let s4 = s3 + helper_{}(a)", idx % 49);
        let _ = writeln!(big, "    let s5 = s4 + 1");
        let _ = writeln!(big, "    let s6 = s5 * 3");
        let _ = writeln!(big, "    let s7 = s6 - 2");
        let _ = writeln!(big, "    return s7");
    }
    assert!(
        big.lines().count() >= 1000,
        "lines: {}",
        big.lines().count()
    );
    fs::write(&target_path, &big).expect("write target");

    let root_uri = path_to_uri(&root);
    let target_uri = path_to_uri(&target_path);

    let mut client = LspClient::spawn();
    client.initialize(Some(&root_uri));
    let init_diags = client.open(&target_uri, &big);
    assert!(init_diags.is_empty(), "{init_diags:?}");

    let mut samples: Vec<Duration> = Vec::with_capacity(50);
    for iter in 0..52i64 {
        let old_line = format!(
            "    let s0 = a + {}",
            if iter == 0 { 0 } else { iter + 999 }
        );
        let new_line = format!("    let s0 = a + {}", iter + 1000);
        if let Some(pos) = big.find(&old_line) {
            big.replace_range(pos..pos + old_line.len(), &new_line);
        }
        client.clear_diagnostics(&target_uri);
        let t0 = Instant::now();
        client.notify(
            "textDocument/didChange",
            json!({
                "textDocument": { "uri": target_uri, "version": iter + 2 },
                "contentChanges": [{
                    "range": { "start": { "line": 1, "character": 0 }, "end": { "line": 1, "character": old_line.len() } },
                    "text": new_line
                }]
            }),
        );
        let diags = client.wait_for_diagnostics(&target_uri);
        let dt = t0.elapsed();
        assert!(diags.is_empty(), "iter {iter}: {diags:?}");
        if iter >= 2 {
            samples.push(dt);
        }
    }

    samples.sort();
    let median_ms = samples[samples.len() / 2].as_secs_f64() * 1000.0;
    let p99_idx = (samples.len() * 99) / 100;
    let p99_ms = samples[p99_idx].as_secs_f64() * 1000.0;
    println!("incremental_50_file_1000_line: median={median_ms:.2}ms p99={p99_ms:.2}ms");
    assert!(p99_ms < 100.0, "p99 latency exceeded 100ms: {p99_ms:.2}ms");

    client.shutdown();
    let _ = fs::remove_dir_all(&root);
}
