//! Phase 13 (v0.4.0) integration tests: zero-dependency localhost RustXNG bridge.

use babelea::web::{
    percent_encode, RustXngClient, RustXngConfig, RustXngError, RustXngSearchRequest,
};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::Duration;

fn spawn_mock_server<F>(max_requests: usize, handler: F) -> (String, thread::JoinHandle<()>)
where
    F: Fn(&str) -> MockReply + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback mock server");
    let addr = listener.local_addr().expect("local_addr");
    let base_url = format!("http://127.0.0.1:{}", addr.port());

    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let mut req_buf = [0u8; 4096];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req_text = String::from_utf8_lossy(&req_buf[..n]);
            let request_line = req_text.lines().next().unwrap_or("");
            let target = request_line.split_whitespace().nth(1).unwrap_or("/");

            match handler(target) {
                MockReply::Raw(bytes) => {
                    let _ = stream.write_all(&bytes);
                    let _ = stream.flush();
                }
                MockReply::Stall(dur) => {
                    thread::sleep(dur);
                }
            }
        }
    });

    (base_url, handle)
}

enum MockReply {
    Raw(Vec<u8>),
    Stall(Duration),
}

fn http_ok_json(body: &str) -> MockReply {
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    MockReply::Raw(resp.into_bytes())
}

fn http_ok_chunked(chunks: &[&str]) -> MockReply {
    let mut out = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
    );
    for (idx, chunk) in chunks.iter().enumerate() {
        if idx == 0 {
            out.push_str(&format!("{:x};ext=1\r\n{}\r\n", chunk.len(), chunk));
        } else {
            out.push_str(&format!("{:x}\r\n{}\r\n", chunk.len(), chunk));
        }
    }
    out.push_str("0\r\nX-Trailer: ok\r\n\r\n");
    MockReply::Raw(out.into_bytes())
}

#[test]
fn issue89_healthz_config_and_normal_search() {
    let seen_targets = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_clone = Arc::clone(&seen_targets);

    let (base_url, handle) = spawn_mock_server(3, move |target| {
        seen_clone.lock().unwrap().push(target.to_string());
        if target == "/healthz" {
            MockReply::Raw(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".to_vec(),
            )
        } else if target == "/config" {
            http_ok_json(r#"{"version":"RustXNG 0.2.4","engines":["duckduckgo","wikipedia"]}"#)
        } else if target.starts_with("/search?") {
            http_ok_json(
                r#"{
                    "query": "rust zero dep 日本語",
                    "number_of_results": 2,
                    "results": [
                        {
                            "title": "Babelea Docs",
                            "url": "https://docs.example.org/babelea",
                            "content": "Deterministic token-space knowledge layer.",
                            "body": "Full body text from docs.",
                            "engine": "duckduckgo",
                            "engines": ["duckduckgo", "brave"],
                            "score": 4.25
                        },
                        {
                            "title": "Rust Std Net",
                            "url": "https://doc.rust-lang.org/std/net/",
                            "content": "TcpStream documentation.",
                            "engine": "wikipedia"
                        }
                    ],
                    "unresponsive_engines": [
                        ["bing", "CAPTCHA"],
                        ["google", "Suspended 24h"]
                    ]
                }"#,
            )
        } else {
            MockReply::Raw(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found"
                    .to_vec(),
            )
        }
    });

    let client = RustXngClient::new(&base_url).expect("create loopback client");

    let hz = client.healthz().expect("healthz ok");
    assert!(hz.ok);
    assert_eq!(hz.status_code, 200);
    assert_eq!(hz.body, "ok");

    let cfg = client.fetch_config().expect("config ok");
    assert_eq!(cfg.version, "RustXNG 0.2.4");
    assert_eq!(cfg.engines, vec!["duckduckgo", "wikipedia"]);

    let req = RustXngSearchRequest {
        query: "rust zero dep 日本語".to_string(),
        max_results: Some(5),
        include_domains: vec!["docs.example.org".to_string(), "doc.rust-lang.org".to_string()],
        ..RustXngSearchRequest::default()
    };
    let resp = client.search(&req).expect("search ok");
    assert_eq!(resp.query, "rust zero dep 日本語");
    assert_eq!(resp.number_of_results, 2);
    assert_eq!(resp.results.len(), 2);
    assert_eq!(resp.results[0].title, "Babelea Docs");
    assert_eq!(
        resp.results[0].body.as_deref(),
        Some("Full body text from docs.")
    );
    assert_eq!(resp.results[0].engines, vec!["duckduckgo", "brave"]);
    assert_eq!(resp.unresponsive_engines.len(), 2);
    assert_eq!(resp.unresponsive_engines[0].engine, "bing");
    assert_eq!(resp.unresponsive_engines[0].reason, "CAPTCHA");
    assert_eq!(resp.unresponsive_engines[1].engine, "google");

    handle.join().expect("server thread finished");

    let targets = seen_targets.lock().unwrap();
    assert_eq!(targets[0], "/healthz");
    assert_eq!(targets[1], "/config");
    assert!(targets[2].contains("format=json"));
    assert!(targets[2].contains(&format!("q={}", percent_encode("rust zero dep 日本語"))));
    assert!(targets[2].contains("max_results=5"));
    assert!(targets[2].contains(&format!(
        "include_domains={}",
        percent_encode("docs.example.org,doc.rust-lang.org")
    )));
}

#[test]
fn issue89_chunked_transfer_decoding() {
    let (base_url, handle) = spawn_mock_server(1, |_target| {
        http_ok_chunked(&[
            r#"{"query":"chunked","results":[{"title":"Chunked Hit","#,
            r#""url":"https://chunk.example.com/a","content":"Decoded across "#,
            r#"multiple HTTP/1.1 chunks."}],"unresponsive_engines":[]}"#,
        ])
    });

    let client = RustXngClient::new(&base_url).expect("create client");
    let resp = client
        .search(&RustXngSearchRequest::new("chunked"))
        .expect("chunked response decoded");
    assert_eq!(resp.results.len(), 1);
    assert_eq!(resp.results[0].title, "Chunked Hit");
    assert_eq!(
        resp.results[0].content,
        "Decoded across multiple HTTP/1.1 chunks."
    );
    handle.join().expect("server thread finished");
}

#[test]
fn issue89_oversized_body_rejected() {
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&counter);

    let (base_url, handle) = spawn_mock_server(2, move |_target| {
        let idx = counter_clone.fetch_add(1, Ordering::SeqCst);
        let big = "a".repeat(2048);
        if idx == 0 {
            http_ok_json(&format!(r#"{{"query":"big","results":[{{"title":"{big}"}}]}}"#))
        } else {
            http_ok_chunked(&[&big, &big])
        }
    });

    let cfg = RustXngConfig {
        base_url,
        max_response_bytes: 512,
        ..RustXngConfig::default()
    };
    let client = RustXngClient::with_config(cfg).expect("create client");

    let err1 = client
        .search(&RustXngSearchRequest::new("big-cl"))
        .expect_err("Content-Length oversized body must fail");
    assert_eq!(err1, RustXngError::ResponseTooLarge { limit: 512 });

    let err2 = client
        .search(&RustXngSearchRequest::new("big-chunked"))
        .expect_err("chunked oversized body must fail");
    assert_eq!(err2, RustXngError::ResponseTooLarge { limit: 512 });

    handle.join().expect("server thread finished");
}

#[test]
fn issue89_read_timeout_rejected() {
    let (base_url, handle) = spawn_mock_server(1, |_target| {
        MockReply::Stall(Duration::from_millis(600))
    });

    let cfg = RustXngConfig {
        base_url,
        connect_timeout: Duration::from_millis(500),
        read_timeout: Duration::from_millis(120),
        ..RustXngConfig::default()
    };
    let client = RustXngClient::with_config(cfg).expect("create client");
    let err = client
        .healthz()
        .expect_err("stalled server must trigger timeout");
    assert!(
        matches!(err, RustXngError::Timeout(_)),
        "expected Timeout, got {err:?}"
    );

    handle.join().expect("server thread finished");
}

#[test]
fn issue89_non_loopback_ssrf_rejected() {
    for forbidden in [
        "http://192.168.1.10:29483",
        "http://10.0.0.1:29483",
        "http://169.254.169.254/latest/meta-data",
        "http://example.com:29483",
        "http://[2001:db8::1]:29483",
    ] {
        let err = RustXngClient::new(forbidden)
            .expect_err(&format!("expected SSRF block for {forbidden}"));
        assert!(
            matches!(err, RustXngError::NonLoopbackForbidden { .. }),
            "expected NonLoopbackForbidden for {forbidden}, got {err:?}"
        );
    }

    let scheme_err = RustXngClient::new("https://127.0.0.1:29483")
        .expect_err("https scheme must be rejected");
    assert!(matches!(scheme_err, RustXngError::SchemeNotAllowed(_)));

    for allowed in [
        "http://127.0.0.1:29483",
        "http://[::1]:29483",
        "http://localhost:29483",
    ] {
        assert!(
            RustXngClient::new(allowed).is_ok(),
            "loopback endpoint {allowed} should be accepted"
        );
    }
}

#[test]
fn issue89_wrong_service_config_rejected() {
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&counter);

    let (base_url, handle) = spawn_mock_server(2, move |_target| {
        let idx = counter_clone.fetch_add(1, Ordering::SeqCst);
        if idx == 0 {
            http_ok_json(r#"{"version":"SearXNG 2025.12.1","engines":[]}"#)
        } else {
            http_ok_json(r#"{"service":"unrelated-daemon"}"#)
        }
    });

    let client = RustXngClient::new(&base_url).expect("create client");

    let err1 = client
        .fetch_config()
        .expect_err("non-RustXNG version must be rejected");
    assert_eq!(
        err1,
        RustXngError::WrongService {
            found_version: Some("SearXNG 2025.12.1".to_string())
        }
    );

    let err2 = client
        .fetch_config()
        .expect_err("missing version field must be rejected");
    assert_eq!(err2, RustXngError::WrongService { found_version: None });

    handle.join().expect("server thread finished");
}

#[test]
fn issue89_interim_103_skipped_and_101_rejected() {
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&counter);

    let (base_url, handle) = spawn_mock_server(2, move |_target| {
        let idx = counter_clone.fetch_add(1, Ordering::SeqCst);
        if idx == 0 {
            let body = r#"{"query":"hints","results":[{"title":"After103","url":"https://example.org/h","content":"ok"}],"unresponsive_engines":[]}"#;
            let combined = format!(
                "HTTP/1.1 103 Early Hints\r\nLink: </style.css>; rel=preload\r\n\r\nHTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            MockReply::Raw(combined.into_bytes())
        } else {
            MockReply::Raw(
                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
                    .to_vec(),
            )
        }
    });

    let client = RustXngClient::new(&base_url).expect("create client");
    let resp = client
        .search(&RustXngSearchRequest::new("hints"))
        .expect("103 Early Hints + 200 OK must succeed");
    assert_eq!(resp.results.len(), 1);
    assert_eq!(resp.results[0].title, "After103");

    let err = client
        .search(&RustXngSearchRequest::new("ws"))
        .expect_err("101 Switching Protocols must be rejected");
    assert!(
        matches!(err, RustXngError::MalformedHttp(ref m) if m.contains("101")),
        "expected MalformedHttp for 101, got {err:?}"
    );

    handle.join().expect("server thread finished");
}

#[test]
fn issue89_non_utf8_error_body_preserves_http_status() {
    let (base_url, handle) = spawn_mock_server(2, |_target| {
        // Shift_JIS-like invalid UTF-8 bytes in a 503 error page
        let mut resp = b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/html; charset=Shift_JIS\r\nContent-Length: 6\r\nConnection: close\r\n\r\n".to_vec();
        resp.extend_from_slice(&[0x82, 0xA0, 0xFF, 0xFE, 0x82, 0xA2]);
        MockReply::Raw(resp)
    });

    let client = RustXngClient::new(&base_url).expect("create client");
    let err_search = client
        .search(&RustXngSearchRequest::new("sjis"))
        .expect_err("503 search must return HttpStatus");
    assert!(
        matches!(err_search, RustXngError::HttpStatus { status: 503, .. }),
        "expected HttpStatus 503, got {err_search:?}"
    );

    let err_cfg = client
        .fetch_config()
        .expect_err("503 fetch_config must return HttpStatus");
    assert!(
        matches!(err_cfg, RustXngError::HttpStatus { status: 503, .. }),
        "expected HttpStatus 503, got {err_cfg:?}"
    );

    handle.join().expect("server thread finished");
}

#[test]
fn issue89_oversized_response_headers_straddling_64kib_rejected() {
    let (base_url, handle) = spawn_mock_server(1, |_target| {
        // Total header section = 65540 bytes (> 64 KiB), straddling the 64 KiB boundary
        let pad = "x".repeat(65_500);
        let resp = format!(
            "HTTP/1.1 200 OK\r\nX-Pad: {pad}\r\nContent-Length: 2\r\n\r\nok"
        );
        MockReply::Raw(resp.into_bytes())
    });

    let client = RustXngClient::new(&base_url).expect("create client");
    let err = client
        .healthz()
        .expect_err("headers > 64 KiB must be rejected");
    assert!(
        matches!(err, RustXngError::MalformedHttp(ref m) if m.contains("64 KiB")),
        "expected 64 KiB header error, got {err:?}"
    );

    handle.join().expect("server thread finished");
}

#[test]
fn issue89_adversarial_chunked_and_crlf_injection_rejected() {
    // CRLF injection in base_url
    assert!(matches!(
        RustXngClient::new("http://127.0.0.1:29483/foo\r\nX-Injected: 1"),
        Err(RustXngError::InvalidBaseUrl(_))
    ));

    let counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&counter);
    let (base_url, handle) = spawn_mock_server(2, move |_target| {
        let idx = counter_clone.fetch_add(1, Ordering::SeqCst);
        if idx == 0 {
            // Signed hex chunk size (+2) must be rejected
            MockReply::Raw(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+2\r\n{}\r\n0\r\n\r\n"
                    .to_vec(),
            )
        } else {
            // Excessive trailer lines (> 64) must be rejected
            let mut resp = String::from(
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n",
            );
            for i in 0..70 {
                resp.push_str(&format!("X-Trailer-{i}: v\r\n"));
            }
            resp.push_str("\r\n");
            MockReply::Raw(resp.into_bytes())
        }
    });

    let client = RustXngClient::new(&base_url).expect("create client");
    let err1 = client
        .search(&RustXngSearchRequest::new("plus"))
        .expect_err("signed chunk size must be rejected");
    assert!(matches!(err1, RustXngError::MalformedHttp(_)));

    let err2 = client
        .search(&RustXngSearchRequest::new("trailers"))
        .expect_err("excessive chunk trailers must be rejected");
    assert!(matches!(err2, RustXngError::MalformedHttp(_)));

    handle.join().expect("server thread finished");
}
