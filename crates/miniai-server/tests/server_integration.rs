use miniai_server::agent::{execute_tool, parse_tool_call};
use miniai_server::config::ServerConfig;
use miniai_server::spawn_server;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;

fn http_req(addr: SocketAddr, raw: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(raw.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut buf = String::new();
    stream.read_to_string(&mut buf).unwrap();
    buf
}

#[test]
fn agent_tool_parse_and_exec() {
    let raw = "Sure, let me check.\n<tool_call>{\"name\":\"list_dir\",\"arguments\":{\"path\":\".\"}}</tool_call>";
    let call = parse_tool_call(raw).expect("parse_tool_call");
    assert_eq!(call.name, "list_dir");
    let out = execute_tool(&call, true);
    assert!(out.contains("Cargo.toml"));

    let raw2 = "{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}";
    let call2 = parse_tool_call(raw2).expect("parse_tool_call raw json");
    assert_eq!(call2.name, "read_file");
    let out2 = execute_tool(&call2, true);
    assert!(out2.contains("[package]"));
}

#[test]
fn http_and_sse_server_end_to_end() {
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/smollm2_135m_instruct_q8_0.miniai");
    let mut model_paths = Vec::new();
    if model_path.exists() {
        model_paths.push(model_path.clone());
    }

    let web_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../web");
    let mut srv = spawn_server(ServerConfig {
        host: "127.0.0.1".into(),
        port: 0,
        threads: 2,
        http_workers: 2,
        max_ram_bytes: 0,
        model_paths,
        web_dir: web_dir.is_dir().then_some(web_dir.clone()),
    })
    .unwrap();

    // 0. Static web UI routes (if web/ exists)
    if web_dir.is_dir() {
        let index = http_req(
            srv.addr,
            "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(index.starts_with("HTTP/1.1 200 OK"), "{index}");
        assert!(index.contains("text/html"), "{index}");

        let app_js = http_req(
            srv.addr,
            "GET /app.js HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(app_js.starts_with("HTTP/1.1 200 OK"), "{app_js}");
        assert!(app_js.contains("application/javascript"), "{app_js}");

        let trav = http_req(
            srv.addr,
            "GET /../Cargo.toml HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(trav.starts_with("HTTP/1.1 403"), "{trav}");
    }

    // 1. GET /health
    let health = http_req(
        srv.addr,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert!(health.starts_with("HTTP/1.1 200 OK"), "{health}");
    assert!(health.contains("\"status\":\"ok\""), "{health}");
    assert!(health.contains("\"models\":["), "{health}");

    // 2. Cross-origin block on /v1/models/unload
    let cors_blk = http_req(
        srv.addr,
        "POST /v1/models/unload HTTP/1.1\r\nHost: localhost\r\nOrigin: http://evil.example\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    );
    assert!(cors_blk.starts_with("HTTP/1.1 403"), "{cors_blk}");

    if model_path.exists() {
        // 3. GET /v1/models
        let models = http_req(
            srv.addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(models.contains("smollm2_135m_instruct_q8_0"), "{models}");

        // 4. POST /v1/tokenize
        let tok_body = r#"{"text":"Hello world"}"#;
        let tok_resp = http_req(
            srv.addr,
            &format!(
                "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{tok_body}",
                tok_body.len()
            ),
        );
        assert!(tok_resp.starts_with("HTTP/1.1 200 OK"), "{tok_resp}");
        assert!(tok_resp.contains("\"tokens\":["), "{tok_resp}");

        // 5. POST /v1/chat/completions (non-streaming)
        let chat_body = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0.0}"#;
        let chat_resp = http_req(
            srv.addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{chat_body}",
                chat_body.len()
            ),
        );
        assert!(chat_resp.starts_with("HTTP/1.1 200 OK"), "{chat_resp}");
        assert!(chat_resp.contains("\"chat.completion\""), "{chat_resp}");

        // 6. POST /v1/chat/completions (SSE streaming)
        let sse_body = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
        let sse_resp = http_req(
            srv.addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_body}",
                sse_body.len()
            ),
        );
        assert!(sse_resp.starts_with("HTTP/1.1 200 OK"), "{sse_resp}");
        assert!(sse_resp.contains("text/event-stream"), "{sse_resp}");
        assert!(sse_resp.contains("data: [DONE]"), "{sse_resp}");
    }

    srv.stop();
}
