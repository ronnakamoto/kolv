use std::fs;
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::path::Path;
use std::thread;
use std::time::Duration;

use kolv_cap::check_module_safety;
use kolv_codegen_cranelift::JitEngine;
use kolv_hir::lower_source;
use kolv_mir::lower_and_optimize_mir_with_summaries;
use kolv_rt_sched::http_client::{HttpError, HttpRequest, active_http_sockets, http_execute};
use kolv_span::FileId;
use kolv_types::typecheck_hir;

fn spawn_mock_server(
    status_line: &str,
    extra_headers: &str,
    body: &[u8],
    delay: Duration,
) -> (u16, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback mock server");
    let port = listener.local_addr().expect("mock server addr").port();
    let status_owned = status_line.to_owned();
    let headers_owned = extra_headers.to_owned();
    let body_owned = body.to_vec();

    let handle = thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return String::new();
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut req_buf = Vec::new();
        let mut chunk = [0_u8; 1024];
        while !req_buf.windows(4).any(|w| w == b"\r\n\r\n") {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => req_buf.extend_from_slice(&chunk[..n]),
            }
        }
        let req_text = String::from_utf8_lossy(&req_buf);
        let content_len = req_text
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                if k.trim().eq_ignore_ascii_case("content-length") {
                    v.trim().parse::<usize>().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);
        if let Some(hdr_end) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let have_body = req_buf.len().saturating_sub(hdr_end + 4);
            let mut remaining = content_len.saturating_sub(have_body);
            while remaining > 0 {
                let want = remaining.min(chunk.len());
                match stream.read(&mut chunk[..want]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        req_buf.extend_from_slice(&chunk[..n]);
                        remaining -= n;
                    }
                }
            }
        }
        if !delay.is_zero() {
            thread::sleep(delay);
        }
        let head = format!(
            "{status_owned}\r\n{headers_owned}Content-Length: {}\r\nConnection: close\r\n\r\n",
            body_owned.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(&body_owned);
        let _ = stream.flush();
        String::from_utf8_lossy(&req_buf).into_owned()
    });

    (port, handle)
}

fn compile_http_stdlib_jit() -> JitEngine {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib/http/http.kolv");
    let src = fs::read_to_string(&path).expect("read stdlib/http/http.kolv");
    let lowered = lower_source(FileId(500), &src);
    let types = typecheck_hir(&lowered.module, &[]);
    let safety = check_module_safety(&lowered.module, &types);
    let mir = lower_and_optimize_mir_with_summaries(&lowered.module, &[], &types, &safety, &[]);
    JitEngine::compile(&mir).expect("compile http.kolv JIT")
}

#[test]
fn http_client_loopback_matrix_and_socket_cleanup() {
    assert_eq!(active_http_sockets(), 0);

    let (get_port, get_srv) = spawn_mock_server(
        "HTTP/1.1 200 OK",
        "X-Kolv: yes\r\nContent-Type: application/json\r\n",
        b"{\"status\":\"ok\"}",
        Duration::ZERO,
    );
    let get_resp = http_execute(&HttpRequest::get(format!(
        "http://127.0.0.1:{get_port}/ping"
    )))
    .expect("GET 200 succeeds");
    assert_eq!(get_resp.status, 200);
    assert_eq!(
        get_resp.headers.get("x-kolv").map(String::as_str),
        Some("yes")
    );
    assert_eq!(get_resp.body, b"{\"status\":\"ok\"}");
    let captured_get = get_srv.join().expect("join get server");
    assert!(captured_get.starts_with("GET /ping HTTP/1.1"));
    assert_eq!(active_http_sockets(), 0);

    let (post_port, post_srv) = spawn_mock_server(
        "HTTP/1.1 201 Created",
        "Content-Type: application/json\r\n",
        b"{\"created\":true}",
        Duration::ZERO,
    );
    let post_resp = http_execute(&HttpRequest::post(
        format!("http://127.0.0.1:{post_port}/items"),
        b"{\"item\":42}",
    ))
    .expect("POST 201 succeeds");
    assert_eq!(post_resp.status, 201);
    assert_eq!(post_resp.body, b"{\"created\":true}");
    let captured_post = post_srv.join().expect("join post server");
    assert!(captured_post.starts_with("POST /items HTTP/1.1"));
    assert!(captured_post.ends_with("{\"item\":42}"));
    assert_eq!(active_http_sockets(), 0);

    let (slow_port, slow_srv) =
        spawn_mock_server("HTTP/1.1 200 OK", "", b"late", Duration::from_millis(350));
    let mut slow_req = HttpRequest::get(format!("http://127.0.0.1:{slow_port}/slow"));
    slow_req.timeout_ms = 60;
    let slow_err = http_execute(&slow_req).expect_err("slow server must time out");
    assert!(
        matches!(slow_err, HttpError::TimedOut(_)),
        "got {slow_err:?}"
    );
    let _ = slow_srv.join();
    assert_eq!(active_http_sockets(), 0);

    let closed_listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral listener");
    let refused_port = closed_listener.local_addr().expect("addr").port();
    drop(closed_listener);
    let refused_err = http_execute(&HttpRequest::get(format!(
        "http://127.0.0.1:{refused_port}/down"
    )))
    .expect_err("refused port must fail");
    assert!(
        matches!(refused_err, HttpError::ConnectFailed(_)),
        "got {refused_err:?}"
    );
    assert_eq!(active_http_sockets(), 0);

    assert!(matches!(
        http_execute(&HttpRequest::get("not-a-url")),
        Err(HttpError::InvalidUrl(_))
    ));
    assert!(matches!(
        http_execute(&HttpRequest::get("https://127.0.0.1:443/file")),
        Err(HttpError::UnsupportedScheme(_))
    ));
    assert_eq!(active_http_sockets(), 0);

    let jit = compile_http_stdlib_jit();
    let raw_200 = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}";
    let (status, alloc_s) = jit
        .call_slice_i64_with_allocs("http_parse_status_code", raw_200)
        .expect("call http_parse_status_code");
    assert_eq!(status, 200);
    assert_eq!(alloc_s, 0);

    let (body_off, alloc_b) = jit
        .call_slice_i64_with_allocs("http_find_body_offset", raw_200)
        .expect("call http_find_body_offset");
    assert_eq!(body_off, 38);
    assert_eq!(alloc_b, 0);
}
