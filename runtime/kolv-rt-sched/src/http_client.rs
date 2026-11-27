//! Synchronous-looking HTTP/1.1 client backed by lexical `HandlerGuard` and RAII `SocketGuard`.

use core::ffi::c_void;
use core::fmt;
use std::collections::BTreeMap;
use std::io::{ErrorKind, Read as _, Write as _};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::handler::HandlerGuard;

const HTTP_HANDLER_TAG: u64 = 0x4854_5450;

static ACTIVE_HTTP_SOCKETS: AtomicUsize = AtomicUsize::new(0);

/// Returns currently open HTTP client sockets for deterministic cleanup testing.
pub fn active_http_sockets() -> usize {
    ACTIVE_HTTP_SOCKETS.load(Ordering::SeqCst)
}

/// HTTP request descriptor passed to [`http_execute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub timeout_ms: u64,
}

impl HttpRequest {
    /// Constructs a `GET` request with a default 5-second timeout.
    pub fn get(url: impl Into<String>) -> Self {
        Self {
            method: "GET".to_owned(),
            url: url.into(),
            headers: Vec::new(),
            body: Vec::new(),
            timeout_ms: 5_000,
        }
    }

    /// Constructs a `POST` request carrying an explicit byte body.
    pub fn post(url: impl Into<String>, body: impl Into<Vec<u8>>) -> Self {
        Self {
            method: "POST".to_owned(),
            url: url.into(),
            headers: Vec::new(),
            body: body.into(),
            timeout_ms: 5_000,
        }
    }
}

/// Parsed HTTP/1.1 response payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

/// Errors returned cleanly via `Result` on transport, timeout, or protocol failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HttpError {
    InvalidUrl(String),
    UnsupportedScheme(String),
    ConnectFailed(String),
    TimedOut(String),
    Io(String),
    Protocol(String),
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUrl(m) => write!(f, "invalid URL: {m}"),
            Self::UnsupportedScheme(m) => write!(f, "unsupported URL scheme: {m}"),
            Self::ConnectFailed(m) => write!(f, "connection failed: {m}"),
            Self::TimedOut(m) => write!(f, "request timed out: {m}"),
            Self::Io(m) => write!(f, "I/O error: {m}"),
            Self::Protocol(m) => write!(f, "HTTP protocol error: {m}"),
        }
    }
}

impl std::error::Error for HttpError {}

struct SocketGuard {
    stream: TcpStream,
}

impl SocketGuard {
    fn connect(addr_str: &str, timeout: Duration) -> Result<Self, HttpError> {
        let mut addrs = addr_str
            .to_socket_addrs()
            .map_err(|e| HttpError::ConnectFailed(e.to_string()))?;
        let Some(addr) = addrs.next() else {
            return Err(HttpError::ConnectFailed(format!(
                "no resolved address for `{addr_str}`"
            )));
        };
        let stream =
            TcpStream::connect_timeout(&addr, timeout).map_err(|e| classify_io(&e, true))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        ACTIVE_HTTP_SOCKETS.fetch_add(1, Ordering::SeqCst);
        Ok(Self { stream })
    }
}

impl Drop for SocketGuard {
    fn drop(&mut self) {
        let _ = self.stream.shutdown(Shutdown::Both);
        ACTIVE_HTTP_SOCKETS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Executes a synchronous HTTP/1.1 request inside a single-shot lexical `HandlerGuard`.
pub fn http_execute(req: &HttpRequest) -> Result<HttpResponse, HttpError> {
    let mut ctx_marker = req.timeout_ms;
    let _handler = HandlerGuard::enter(HTTP_HANDLER_TAG, (&raw mut ctx_marker).cast::<c_void>());

    let parsed = parse_http_url(&req.url)?;
    let timeout = Duration::from_millis(req.timeout_ms.max(1));
    let mut sock = SocketGuard::connect(&parsed.host_port, timeout)?;

    let wire = format_http_request(req, &parsed);
    sock.stream
        .write_all(wire.as_bytes())
        .map_err(|e| classify_io(&e, false))?;
    if !req.body.is_empty() {
        sock.stream
            .write_all(&req.body)
            .map_err(|e| classify_io(&e, false))?;
    }
    sock.stream.flush().map_err(|e| classify_io(&e, false))?;

    read_http_response(&mut sock.stream)
}

struct ParsedUrl {
    host_header: String,
    host_port: String,
    path_query: String,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, HttpError> {
    let Some(rest) = url.strip_prefix("http://") else {
        if url.starts_with("https://") {
            return Err(HttpError::UnsupportedScheme(
                "HTTPS requires TLS backend; use http:// for plain sockets".to_owned(),
            ));
        }
        return Err(HttpError::InvalidUrl(format!(
            "expected http:// prefix in `{url}`"
        )));
    };
    if rest.is_empty() {
        return Err(HttpError::InvalidUrl("missing host".to_owned()));
    }
    let (authority, path_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(HttpError::InvalidUrl("empty authority".to_owned()));
    }
    let host_port = if authority.contains(':') {
        authority.to_owned()
    } else {
        format!("{authority}:80")
    };
    Ok(ParsedUrl {
        host_header: authority.to_owned(),
        host_port,
        path_query: path_query.to_owned(),
    })
}

fn format_http_request(req: &HttpRequest, url: &ParsedUrl) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = write!(out, "{} {} HTTP/1.1\r\n", req.method, url.path_query);
    let _ = write!(out, "Host: {}\r\n", url.host_header);
    let _ = writeln!(out, "Connection: close\r");
    let mut has_len = false;
    for (k, v) in &req.headers {
        if k.eq_ignore_ascii_case("content-length") {
            has_len = true;
        }
        let _ = write!(out, "{k}: {v}\r\n");
    }
    if !req.body.is_empty() && !has_len {
        let _ = write!(out, "Content-Length: {}\r\n", req.body.len());
    }
    out.push_str("\r\n");
    out
}

fn read_http_response(stream: &mut TcpStream) -> Result<HttpResponse, HttpError> {
    let mut raw = Vec::new();
    let mut chunk = [0_u8; 4096];
    let mut hdr_end: Option<usize> = None;

    while hdr_end.is_none() {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| classify_io(&e, false))?;
        if n == 0 {
            return Err(HttpError::Protocol(
                "unexpected EOF before HTTP headers".to_owned(),
            ));
        }
        raw.extend_from_slice(&chunk[..n]);
        hdr_end = find_header_end(&raw);
        if raw.len() > 65_536 && hdr_end.is_none() {
            return Err(HttpError::Protocol(
                "HTTP headers exceeded 64 KiB".to_owned(),
            ));
        }
    }

    let split = hdr_end.unwrap_or(raw.len());
    let (status, reason, headers) = parse_response_headers(&raw[..split])?;
    let mut body = raw[split + 4..].to_vec();

    if let Some(cl_str) = headers.get("content-length")
        && let Ok(expected_len) = cl_str.parse::<usize>()
    {
        while body.len() < expected_len {
            let n = stream
                .read(&mut chunk)
                .map_err(|e| classify_io(&e, false))?;
            if n == 0 {
                return Err(HttpError::Protocol("truncated HTTP body".to_owned()));
            }
            body.extend_from_slice(&chunk[..n]);
        }
        body.truncate(expected_len);
    } else {
        loop {
            let n = stream
                .read(&mut chunk)
                .map_err(|e| classify_io(&e, false))?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..n]);
        }
    }

    Ok(HttpResponse {
        status,
        reason,
        headers,
        body,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_response_headers(
    head: &[u8],
) -> Result<(u16, String, BTreeMap<String, String>), HttpError> {
    let text = core::str::from_utf8(head)
        .map_err(|_| HttpError::Protocol("non-UTF8 HTTP response headers".to_owned()))?;
    let mut lines = text.split("\r\n");
    let Some(status_line) = lines.next() else {
        return Err(HttpError::Protocol("empty HTTP response".to_owned()));
    };
    let mut parts = status_line.splitn(3, ' ');
    let version = parts.next().unwrap_or("");
    let code_str = parts.next().unwrap_or("");
    let reason = parts.next().unwrap_or("").to_owned();
    if !version.starts_with("HTTP/1.") {
        return Err(HttpError::Protocol(format!("bad HTTP version `{version}`")));
    }
    let status = code_str
        .parse::<u16>()
        .map_err(|_| HttpError::Protocol(format!("invalid status code `{code_str}`")))?;

    let mut headers = BTreeMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    Ok((status, reason, headers))
}

fn classify_io(err: &std::io::Error, is_connect: bool) -> HttpError {
    if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
        HttpError::TimedOut(err.to_string())
    } else if is_connect {
        HttpError::ConnectFailed(err.to_string())
    } else {
        HttpError::Io(err.to_string())
    }
}
