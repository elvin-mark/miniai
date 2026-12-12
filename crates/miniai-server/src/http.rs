use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;

pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
    pub keep_alive: bool,
}

impl HttpRequest {
    pub fn header(&self, key: &str) -> Option<&str> {
        self.headers.get(&key.to_ascii_lowercase()).map(String::as_str)
    }

    pub fn is_same_origin(&self) -> bool {
        let Some(orig) = self.header("origin") else {
            return true;
        };
        let Some(host) = self.header("host") else {
            return false;
        };
        let stripped = orig
            .strip_prefix("http://")
            .or_else(|| orig.strip_prefix("https://"))
            .unwrap_or("");
        if stripped.is_empty() {
            return false;
        }
        let authority = stripped.split('/').next().unwrap_or("");
        authority.eq_ignore_ascii_case(host)
    }
}

pub fn read_http_request(reader: &mut BufReader<TcpStream>) -> io::Result<Option<HttpRequest>> {
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return Ok(None);
    }
    let mut parts = trimmed.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_target = parts.next().unwrap_or("/");
    let version = parts.next().unwrap_or("HTTP/1.1");
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (raw_target.to_string(), String::new()),
    };

    let mut headers = HashMap::new();
    let mut content_len = 0usize;
    let mut conn_hdr = String::new();

    loop {
        let mut line = String::new();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        let l = line.trim_end_matches(['\r', '\n']);
        if l.is_empty() {
            break;
        }
        if let Some((k, v)) = l.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_len = val.parse().unwrap_or(0);
            } else if key == "connection" {
                conn_hdr = val.to_ascii_lowercase();
            }
            headers.insert(key, val);
        }
    }

    let mut body = vec![0u8; content_len.min(64 * 1024 * 1024)];
    if !body.is_empty() {
        reader.read_exact(&mut body)?;
    }

    let keep_alive = if version == "HTTP/1.0" {
        conn_hdr == "keep-alive"
    } else {
        conn_hdr != "close"
    };

    Ok(Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
        keep_alive,
    }))
}

fn conn_headers(keep_alive: bool) -> &'static str {
    if keep_alive {
        "Connection: keep-alive\r\nKeep-Alive: timeout=5, max=100\r\n"
    } else {
        "Connection: close\r\n"
    }
}

pub fn status_text(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

pub fn send_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         {}\r\n",
        status_text(status),
        body.len(),
        conn_headers(keep_alive)
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

pub fn send_json(
    stream: &mut TcpStream,
    status: u16,
    json_body: &str,
    keep_alive: bool,
) -> io::Result<()> {
    send_response(
        stream,
        status,
        "application/json",
        json_body.as_bytes(),
        keep_alive,
    )
}

pub fn json_str(s: &str) -> String {
    miniai::processing::json::Value::String(s.to_string()).to_json_string()
}

pub fn send_error(
    stream: &mut TcpStream,
    status: u16,
    message: &str,
    err_type: &str,
    keep_alive: bool,
) -> io::Result<()> {
    let msg_j = json_str(message);
    let type_j = json_str(err_type);
    let body = format!("{{\"error\":{{\"message\":{msg_j},\"type\":{type_j}}}}}");
    send_json(stream, status, &body, keep_alive)
}

pub fn send_cors_preflight(stream: &mut TcpStream, keep_alive: bool) -> io::Result<()> {
    let resp = format!(
        "HTTP/1.1 204 No Content\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, Accept\r\n\
         Access-Control-Max-Age: 86400\r\n\
         Content-Length: 0\r\n\
         {}\r\n",
        conn_headers(keep_alive)
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

pub fn start_sse_stream(stream: &mut TcpStream) -> io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Cache-Control: no-cache\r\n\
                Connection: close\r\n\
                Access-Control-Allow-Origin: *\r\n\r\n";
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

pub fn send_sse_data(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()
}

pub fn finish_sse_stream(stream: &mut TcpStream) -> io::Result<()> {
    send_sse_data(stream, "[DONE]")?;
    let _ = stream.shutdown(std::net::Shutdown::Both);
    Ok(())
}
