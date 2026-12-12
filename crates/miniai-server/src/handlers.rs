use crate::config::{ModelEntry, ServerState, now_ms};
use crate::http::{
    HttpRequest, finish_sse_stream, json_str, send_cors_preflight, send_error, send_json,
    send_response, send_sse_data, start_sse_stream,
};
use miniai::format::ArchId;
use miniai::generation::{GenParams, ReasoningEffort};
use miniai::log::LogLevel;
use miniai::miniai_log;
use miniai::model::Model;
use miniai::processing::audio::save_wav_bytes;
use miniai::processing::json::{self, Value};
use std::io;
use std::net::TcpStream;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

pub fn dispatch(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<ServerState>,
) -> io::Result<()> {
    let t0 = Instant::now();
    if req.method == "OPTIONS" {
        if is_model_mgmt(&req.path) && !req.is_same_origin() {
            return send_error(
                stream,
                403,
                "Cross-origin requests are not allowed for model management endpoints",
                "forbidden",
                req.keep_alive,
            );
        }
        return send_cors_preflight(stream, req.keep_alive);
    }

    let is_api = req.method == "POST" || req.path.starts_with("/v1/");
    let res = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => handle_health(stream, state, req.keep_alive),
        ("GET", "/openapi.json") => handle_openapi(stream, state, req.keep_alive),
        ("GET", "/v1/models") => handle_models(stream, state, req.keep_alive),
        ("GET", "/v1/models/available") => handle_models_available(stream, state, req.keep_alive),
        ("GET", _) => handle_static(stream, req, state),
        ("POST", "/v1/chat/completions") => handle_completions(stream, req, state, true),
        ("POST", "/v1/completions") | ("POST", "/v1/fim/completions") => {
            handle_completions(stream, req, state, false)
        }
        ("POST", "/v1/embeddings") => handle_embeddings(stream, req, state),
        ("POST", "/v1/qa") => handle_qa(stream, req, state),
        ("POST", "/v1/translate") => handle_translate(stream, req, state),
        ("POST", "/v1/decide") => handle_decide(stream, req, state),
        ("POST", "/v1/audio/speech") => handle_speech(stream, req, state),
        ("POST", "/v1/audio/transcriptions") => handle_transcriptions(stream, req, state),
        ("POST", "/v1/vision/detections") => handle_vision_detections(stream, req, state),
        ("POST", "/v1/vision/classifications") => handle_vision_classifications(stream, req, state),
        ("POST", "/v1/vision/zero-shot") => handle_vision_zero_shot(stream, req, state),
        ("POST", "/v1/images/embeddings") | ("POST", "/v1/vision/embeddings") => {
            handle_image_embeddings(stream, req, state)
        }
        ("POST", "/v1/audio/embeddings") => handle_audio_embeddings(stream, req, state),
        ("POST", "/v1/tokenize") => handle_tokenize(stream, req, state),
        ("POST", "/v1/detokenize") => handle_detokenize(stream, req, state),
        ("POST", "/v1/models/unload") => {
            if !req.is_same_origin() {
                return send_error(
                    stream,
                    403,
                    "Cross-origin requests are not allowed for model management endpoints",
                    "forbidden",
                    req.keep_alive,
                );
            }
            handle_unload(stream, req, state)
        }
        _ => send_error(
            stream,
            404,
            "Endpoint not found",
            "invalid_request_error",
            req.keep_alive,
        ),
    };
    let elapsed_ms = t0.elapsed().as_millis();
    if is_api {
        miniai_log!(
            LogLevel::Info,
            "{} {} ({} ms)",
            req.method,
            req.path,
            elapsed_ms
        );
    } else {
        miniai_log!(
            LogLevel::Debug,
            "{} {} ({} ms)",
            req.method,
            req.path,
            elapsed_ms
        );
    }
    res
}

fn is_model_mgmt(path: &str) -> bool {
    path == "/v1/models/download" || path == "/v1/models/unload"
}

fn parse_json_body(req: &HttpRequest) -> Result<Value, String> {
    let text = std::str::from_utf8(&req.body).map_err(|_| "Request body is not valid UTF-8")?;
    json::parse(text).map_err(|e| format!("Invalid JSON: {e}"))
}

fn with_model<F>(
    stream: &mut TcpStream,
    state: &ServerState,
    model_id: Option<&str>,
    keep_alive: bool,
    f: F,
) -> io::Result<()>
where
    F: FnOnce(&mut TcpStream, &mut Model, &ModelEntry) -> io::Result<()>,
{
    let Some(entry) = state.find_entry(model_id) else {
        return send_error(
            stream,
            404,
            "No matching model found",
            "invalid_request_error",
            keep_alive,
        );
    };
    if let Err(e) = state.ensure_loaded(&entry) {
        return send_error(
            stream,
            500,
            &format!("Failed to load model '{}': {e}", entry.id),
            "server_error",
            keep_alive,
        );
    }
    entry.active_requests.fetch_add(1, Ordering::AcqRel);
    let res = {
        let mut guard = entry.model.lock().unwrap();
        if let Some(model) = guard.as_mut() {
            f(stream, model, &entry)
        } else {
            send_error(
                stream,
                503,
                "Model unloaded",
                "server_error",
                keep_alive,
            )
        }
    };
    entry.touch();
    entry.active_requests.fetch_sub(1, Ordering::AcqRel);
    res
}

fn host_rss_bytes() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return kb * 1024;
        }
    }
    0
}

fn format_size_str(bytes: u64) -> String {
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GB {
        format!("{:.1} GB", bytes as f64 / GB)
    } else {
        format!("{:.0} MB", bytes as f64 / MB)
    }
}

fn handle_health(stream: &mut TcpStream, state: &ServerState, keep_alive: bool) -> io::Result<()> {
    let guard = state.entries.read().unwrap();
    let mut model_bytes: u64 = 0;
    let mut items = Vec::with_capacity(guard.len());
    for e in guard.iter() {
        let loaded = e.is_loaded();
        if loaded {
            model_bytes += e.file_size;
        }
        let id_j = json_str(&e.id);
        let arch_j = json_str(e.arch);
        items.push(format!(
            "{{\"id\":{id_j},\"arch\":{arch_j},\"size_bytes\":{},\"loaded\":{loaded}}}",
            e.file_size
        ));
    }
    let rss = host_rss_bytes();
    let body = format!(
        "{{\"status\":\"ok\",\"engine\":\"miniai-rs\",\"version\":\"0.1.0\",\"memory\":{{\"model_bytes\":{model_bytes},\"arena_capacity_bytes\":0,\"arena_peak_bytes\":0,\"host_rss_bytes\":{rss}}},\"models\":[{}]}}",
        items.join(",")
    );
    send_json(stream, 200, &body, keep_alive)
}

fn handle_openapi(
    stream: &mut TcpStream,
    state: &ServerState,
    keep_alive: bool,
) -> io::Result<()> {
    if let Some(root) = &state.config.web_dir {
        let p = root.join("openapi.json");
        if p.is_file()
            && let Ok(bytes) = std::fs::read(&p)
        {
            return send_response(
                stream,
                200,
                "application/json; charset=utf-8",
                &bytes,
                keep_alive,
            );
        }
    }
    let spec = r#"{"openapi":"3.1.0","info":{"title":"miniai","version":"0.1.0"},"paths":{"/health":{"get":{}},"/v1/models":{"get":{}},"/v1/chat/completions":{"post":{}},"/v1/completions":{"post":{}},"/v1/embeddings":{"post":{}},"/v1/qa":{"post":{}},"/v1/translate":{"post":{}},"/v1/decide":{"post":{}},"/v1/audio/speech":{"post":{}},"/v1/audio/transcriptions":{"post":{}},"/v1/tokenize":{"post":{}},"/v1/detokenize":{"post":{}}}}"#;
    send_json(stream, 200, spec, keep_alive)
}

fn mime_type_for(path: &std::path::Path) -> &'static str {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js") => "application/javascript; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        Some("wav") => "audio/wav",
        Some("wasm") => "application/wasm",
        _ => "application/octet-stream",
    }
}

fn handle_static(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    if req.path.contains("..") {
        return send_error(
            stream,
            403,
            "Access denied",
            "invalid_request_error",
            req.keep_alive,
        );
    }
    let (base_root, rel): (std::path::PathBuf, &str) =
        if let Some(sample_rel) = req.path.strip_prefix("/samples/") {
            let local_samples = std::path::PathBuf::from("samples");
            let samples_root = if local_samples.is_dir() {
                local_samples
            } else if let Some(web_parent) = state.config.web_dir.as_ref().and_then(|w| w.parent()) {
                web_parent.join("samples")
            } else {
                std::path::PathBuf::from("/usr/local/share/miniai/samples")
            };
            (samples_root, sample_rel)
        } else {
            let Some(root) = &state.config.web_dir else {
                return send_error(
                    stream,
                    404,
                    "Endpoint not found",
                    "invalid_request_error",
                    req.keep_alive,
                );
            };
            let rel = match req.path.as_str() {
                "/" | "/index.html" => "index.html",
                "/docs" | "/docs/" => "docs.html",
                "/architectures" | "/architectures/" => "architectures.html",
                "/wasm" | "/wasm/" => "wasm.html",
                other => other
                    .strip_prefix("/web/")
                    .or_else(|| other.strip_prefix('/'))
                    .unwrap_or(other),
            };
            (root.clone(), rel)
        };
    let target = base_root.join(rel);
    let Ok(canon_root) = base_root.canonicalize() else {
        return send_error(
            stream,
            404,
            "Endpoint not found",
            "invalid_request_error",
            req.keep_alive,
        );
    };
    let Ok(canon_target) = target.canonicalize() else {
        return send_error(
            stream,
            404,
            "Endpoint not found",
            "invalid_request_error",
            req.keep_alive,
        );
    };
    if !canon_target.starts_with(&canon_root) {
        return send_error(
            stream,
            403,
            "Access denied",
            "invalid_request_error",
            req.keep_alive,
        );
    }
    if !canon_target.is_file() {
        return send_error(
            stream,
            404,
            "Endpoint not found",
            "invalid_request_error",
            req.keep_alive,
        );
    }
    match std::fs::read(&canon_target) {
        Ok(bytes) => {
            if bytes.len() > 32 * 1024 * 1024 {
                return send_error(
                    stream,
                    500,
                    "File too large",
                    "server_error",
                    req.keep_alive,
                );
            }
            send_response(
                stream,
                200,
                mime_type_for(&canon_target),
                &bytes,
                req.keep_alive,
            )
        }
        Err(_) => send_error(
            stream,
            404,
            "Endpoint not found",
            "invalid_request_error",
            req.keep_alive,
        ),
    }
}

fn handle_models(stream: &mut TcpStream, state: &ServerState, keep_alive: bool) -> io::Result<()> {
    let guard = state.entries.read().unwrap();
    let mut items = Vec::with_capacity(guard.len());
    for e in guard.iter() {
        let id_j = json_str(&e.id);
        let loaded = e.is_loaded();
        items.push(format!(
            "{{\"id\":{id_j},\"object\":\"model\",\"owned_by\":\"miniai\",\"loaded\":{loaded}}}"
        ));
    }
    let body = format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","));
    send_json(stream, 200, &body, keep_alive)
}

fn handle_models_available(
    stream: &mut TcpStream,
    state: &ServerState,
    keep_alive: bool,
) -> io::Result<()> {
    let guard = state.entries.read().unwrap();
    let mut items = Vec::with_capacity(guard.len());
    for e in guard.iter() {
        let id_j = json_str(&e.id);
        let filename = e
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&e.id);
        let fn_j = json_str(filename);
        let arch_j = json_str(e.arch);
        let task_j = json_str(e.task);
        let size_str_j = json_str(&format_size_str(e.file_size));
        let desc_j = json_str(&format!("{} ({})", e.arch, e.task));
        let loaded = e.is_loaded();
        items.push(format!(
            "{{\"name\":{id_j},\"id\":{id_j},\"filename\":{fn_j},\"arch\":{arch_j},\"task\":{task_j},\"description\":{desc_j},\"size_bytes\":{},\"disk_bytes\":{},\"size_str\":{size_str_j},\"downloaded\":true,\"loaded\":{loaded}}}",
            e.file_size, e.file_size
        ));
    }
    let body = format!("{{\"models\":[{}]}}", items.join(","));
    send_json(stream, 200, &body, keep_alive)
}

fn handle_unload(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let Ok(val) = parse_json_body(req) else {
        return send_error(stream, 400, "Invalid JSON", "invalid_request_error", req.keep_alive);
    };
    let model_id = val.get("model").and_then(Value::as_str);
    let Some(entry) = state.find_entry(model_id) else {
        return send_error(stream, 404, "Model not found", "invalid_request_error", req.keep_alive);
    };
    if entry.active_requests.load(Ordering::Acquire) > 0 {
        return send_error(
            stream,
            409,
            "Model has active requests",
            "invalid_request_error",
            req.keep_alive,
        );
    }
    *entry.model.lock().unwrap() = None;
    let id_j = json_str(&entry.id);
    send_json(
        stream,
        200,
        &format!("{{\"status\":\"unloaded\",\"model\":{id_j}}}"),
        req.keep_alive,
    )
}

fn format_chat_prompt(model: &Model, messages: &[Value]) -> String {
    let is_hunyuan = model.arch() == ArchId::Hunyuan
        || model
            .tokenizer()
            .is_some_and(|t| t.token_to_id("<｜hy_User｜>").is_some());
    let has_chatml = !is_hunyuan
        && model
            .tokenizer()
            .is_some_and(|t| t.token_to_id("<|im_start|>").is_some());
    let has_llama3 = !is_hunyuan
        && !has_chatml
        && model
            .tokenizer()
            .is_some_and(|t| t.token_to_id("<|start_header_id|>").is_some());
    let has_gemma_turn = !is_hunyuan
        && !has_chatml
        && !has_llama3
        && model
            .tokenizer()
            .is_some_and(|t| t.token_to_id("<|turn>").is_some());

    let mut prompt = String::new();
    if is_hunyuan {
        prompt.push_str("<｜hy_begin▁of▁sentence｜>");
    } else if has_gemma_turn {
        prompt.push_str("<bos>");
    }
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let content_owned: String;
        let content = if let Some(s) = msg.get("content").and_then(Value::as_str) {
            s
        } else if let Some(arr) = msg.get("content").and_then(Value::as_array) {
            let mut parts: Vec<String> = Vec::new();
            for p in arr {
                let kind = p.get("type").and_then(Value::as_str).unwrap_or("");
                if kind == "image_url" || kind == "image" {
                    if has_gemma_turn {
                        parts.push("<|image|>".to_string());
                    } else if model.arch() == ArchId::SmolVlm {
                        parts.push("<fake_token_around_image><global-img><image><fake_token_around_image>".to_string());
                    }
                } else if kind == "input_audio" || kind == "audio" {
                    if has_gemma_turn {
                        parts.push("<|audio|>".to_string());
                    }
                } else if let Some(txt) = p.get("text").and_then(Value::as_str) {
                    parts.push(txt.to_string());
                }
            }
            content_owned = parts.join("\n");
            &content_owned
        } else {
            ""
        };
        if is_hunyuan {
            if role == "system" {
                prompt.push_str(content);
                prompt.push_str("<｜hy_place▁holder▁no▁3｜>");
            } else if role == "assistant" {
                prompt.push_str("<｜hy_Assistant｜>");
                prompt.push_str(content);
                prompt.push_str("<｜hy_place▁holder▁no▁2｜>");
            } else {
                prompt.push_str("<｜hy_User｜>");
                prompt.push_str(content);
            }
        } else if has_chatml {
            prompt.push_str("<|im_start|>");
            prompt.push_str(role);
            prompt.push('\n');
            prompt.push_str(content);
            prompt.push_str("<|im_end|>\n");
        } else if has_llama3 {
            prompt.push_str("<|start_header_id|>");
            prompt.push_str(role);
            prompt.push_str("<|end_header_id|>\n\n");
            prompt.push_str(content);
            prompt.push_str("<|eot_id|>");
        } else if has_gemma_turn {
            let mapped_role = if role == "assistant" { "model" } else { role };
            prompt.push_str("<|turn>");
            prompt.push_str(mapped_role);
            prompt.push('\n');
            prompt.push_str(content);
            prompt.push_str("<turn|>\n");
        } else {
            prompt.push_str(role);
            prompt.push_str(": ");
            prompt.push_str(content);
            prompt.push('\n');
        }
    }
    if is_hunyuan {
        prompt.push_str("<｜hy_Assistant｜>");
    } else if has_chatml {
        prompt.push_str("<|im_start|>assistant\n");
    } else if has_llama3 {
        prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else if has_gemma_turn {
        prompt.push_str("<|turn>model\n");
    } else {
        prompt.push_str("assistant: ");
    }
    prompt
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    Some(out)
}

fn decode_data_or_b64(s: &str) -> Option<Vec<u8>> {
    let b64 = if let Some(idx) = s.find("base64,") {
        &s[idx + "base64,".len()..]
    } else {
        s
    };
    decode_base64(b64)
}

fn extract_chat_media(messages: &[Value]) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut image = None;
    let mut audio = None;
    for msg in messages {
        let Some(arr) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in arr {
            let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
            if kind == "image_url" || kind == "image" {
                let url = part
                    .get("image_url")
                    .and_then(|v| v.get("url"))
                    .and_then(Value::as_str)
                    .or_else(|| part.get("image_url").and_then(Value::as_str))
                    .or_else(|| part.get("url").and_then(Value::as_str));
                if let Some(u) = url
                    && let Some(bytes) = decode_data_or_b64(u)
                {
                    image = Some(bytes);
                }
            } else if kind == "input_audio" || kind == "audio" {
                let data = part
                    .get("input_audio")
                    .and_then(|v| v.get("data"))
                    .and_then(Value::as_str)
                    .or_else(|| part.get("data").and_then(Value::as_str));
                if let Some(d) = data
                    && let Some(bytes) = decode_data_or_b64(d)
                {
                    audio = Some(bytes);
                }
            }
        }
    }
    (image, audio)
}

fn handle_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
    is_chat: bool,
) -> io::Result<()> {
    let val = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &e, "invalid_request_error", req.keep_alive),
    };
    let model_id = find_model_by_archs(
        state,
        val.get("model").and_then(Value::as_str),
        &[
            "hunyuan",
            "gemma4",
            "lfm3",
            "lfm3_omni",
            "lfm2_moe",
            "qwen3",
            "nanbeige",
            "llama",
            "smollm2",
            "gpt2",
            "smolvlm",
        ],
    );
    let stream_mode = val.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let max_tokens = val
        .get("max_tokens")
        .or_else(|| val.get("max_completion_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(256)
        .clamp(1, 8192) as usize;
    let temp = val
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(0.7) as f32;
    let top_p = val.get("top_p").and_then(Value::as_f64).unwrap_or(0.9) as f32;
    let top_k = val.get("top_k").and_then(Value::as_i64).unwrap_or(40) as usize;
    let repeat_penalty = val
        .get("repetition_penalty")
        .or_else(|| val.get("repeat_penalty"))
        .and_then(Value::as_f64)
        .unwrap_or(1.1) as f32;
    let frequency_penalty = val
        .get("frequency_penalty")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let presence_penalty = val
        .get("presence_penalty")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let min_p = val.get("min_p").and_then(Value::as_f64).unwrap_or(0.0) as f32;

    let params = GenParams {
        temperature: temp,
        top_p,
        top_k,
        repeat_penalty,
        frequency_penalty,
        presence_penalty,
        min_p,
        ..GenParams::default()
    };

    with_model(stream, state, model_id.as_deref(), req.keep_alive, |stream, model, entry| {
        let (prompt, chat_img, chat_aud) = if is_chat {
            let msgs = val
                .get("messages")
                .and_then(Value::as_array)
                .unwrap_or(&[]);
            let (img, aud) = extract_chat_media(msgs);
            (format_chat_prompt(model, msgs), img, aud)
        } else {
            (
                val.get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                None,
                None,
            )
        };

        let created = now_ms() / 1000;
        let id_j = json_str(&entry.id);
        let gen_t0 = Instant::now();
        let img_len = chat_img.as_ref().map_or(0, Vec::len);
        let aud_len = chat_aud.as_ref().map_or(0, Vec::len);
        miniai_log!(
            LogLevel::Info,
            "Starting {} (model='{}', stream={}, max_tokens={}, img={}B, aud={}B)",
            if is_chat { "chat" } else { "completion" },
            entry.id,
            stream_mode,
            max_tokens,
            img_len,
            aud_len
        );

        if stream_mode {
            start_sse_stream(stream)?;
            let mut write_err = None;
            let mut completion_tokens = 0usize;
            let mut on_tok = |piece: &str, _tok: u32| {
                completion_tokens += 1;
                let piece_j = json_str(piece);
                let chunk = if is_chat {
                    format!(
                        "{{\"id\":\"chatcmpl-{created}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{id_j},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{piece_j}}},\"finish_reason\":null}}]}}"
                    )
                } else {
                    format!(
                        "{{\"id\":\"cmpl-{created}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{id_j},\"choices\":[{{\"index\":0,\"text\":{piece_j},\"finish_reason\":null}}]}}"
                    )
                };
                if let Err(e) = send_sse_data(stream, &chunk) {
                    write_err = Some(e);
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            };
            let gen_res = if chat_img.is_some() || chat_aud.is_some() {
                model.generate_multimodal(
                    chat_img.as_deref(),
                    chat_aud.as_deref(),
                    &prompt,
                    max_tokens,
                    &params,
                    &mut on_tok,
                )
            } else {
                model
                    .generate(&prompt, max_tokens, &params, &mut on_tok)
                    .map(|_| ())
            };
            if let Some(e) = write_err {
                return Err(e);
            }
            if let Err(e) = gen_res {
                miniai_log!(LogLevel::Error, "Generation failed (model='{}'): {}", entry.id, e);
                let err_j = json_str(&e.to_string());
                let _ = send_sse_data(stream, &format!("{{\"error\":{{\"message\":{err_j}}}}}"));
            } else {
                let secs = gen_t0.elapsed().as_secs_f64().max(1e-6);
                miniai_log!(
                    LogLevel::Info,
                    "Finished {} (model='{}', tokens={}, {:.1} tok/s, {} ms)",
                    if is_chat { "chat" } else { "completion" },
                    entry.id,
                    completion_tokens,
                    completion_tokens as f64 / secs,
                    gen_t0.elapsed().as_millis()
                );
                let stop_chunk = if is_chat {
                    format!(
                        "{{\"id\":\"chatcmpl-{created}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{id_j},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}"
                    )
                } else {
                    format!(
                        "{{\"id\":\"cmpl-{created}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{id_j},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}}]}}"
                    )
                };
                send_sse_data(stream, &stop_chunk)?;
            }
            finish_sse_stream(stream)
        } else {
            let mut output = String::new();
            let mut completion_tokens = 0usize;
            let mut on_tok = |piece: &str, _tok: u32| {
                output.push_str(piece);
                completion_tokens += 1;
                ControlFlow::Continue(())
            };
            let gen_res = if chat_img.is_some() || chat_aud.is_some() {
                model.generate_multimodal(
                    chat_img.as_deref(),
                    chat_aud.as_deref(),
                    &prompt,
                    max_tokens,
                    &params,
                    &mut on_tok,
                )
            } else {
                model
                    .generate(&prompt, max_tokens, &params, &mut on_tok)
                    .map(|_| ())
            };
            if let Err(e) = gen_res {
                miniai_log!(LogLevel::Error, "Generation failed (model='{}'): {}", entry.id, e);
                return send_error(
                    stream,
                    500,
                    &e.to_string(),
                    "server_error",
                    req.keep_alive,
                );
            }
            let secs = gen_t0.elapsed().as_secs_f64().max(1e-6);
            miniai_log!(
                LogLevel::Info,
                "Finished {} (model='{}', tokens={}, {:.1} tok/s, {} ms)",
                if is_chat { "chat" } else { "completion" },
                entry.id,
                completion_tokens,
                completion_tokens as f64 / secs,
                gen_t0.elapsed().as_millis()
            );
            let out_j = json_str(&output);
            let body = if is_chat {
                format!(
                    "{{\"id\":\"chatcmpl-{created}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":{id_j},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{out_j}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"completion_tokens\":{completion_tokens}}}}}"
                )
            } else {
                format!(
                    "{{\"id\":\"cmpl-{created}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{id_j},\"choices\":[{{\"index\":0,\"text\":{out_j},\"finish_reason\":\"stop\"}}],\"usage\":{{\"completion_tokens\":{completion_tokens}}}}}"
                )
            };
            send_json(stream, 200, &body, req.keep_alive)
        }
    })
}

fn handle_embeddings(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let val = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &e, "invalid_request_error", req.keep_alive),
    };
    let mut model_id = val.get("model").and_then(Value::as_str).map(str::to_string);
    if model_id.as_deref().is_none_or(str::is_empty)
        && let Ok(guard) = state.entries.read()
        && let Some(emb) = guard
            .iter()
            .find(|e| matches!(e.arch, "bert" | "modernbert" | "embeddinggemma" | "clip"))
    {
        model_id = Some(emb.id.clone());
    }
    let inputs: Vec<&str> = match val.get("input") {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(arr)) => arr.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    if inputs.is_empty() {
        return send_error(
            stream,
            400,
            "Missing or empty 'input' for embeddings",
            "invalid_request_error",
            req.keep_alive,
        );
    }
    with_model(
        stream,
        state,
        model_id.as_deref(),
        req.keep_alive,
        |stream, model, entry| {
            let mut items = Vec::with_capacity(inputs.len());
            for (idx, text) in inputs.iter().enumerate() {
                let vec = match model.embed_text(text) {
                    Ok(v) => v,
                    Err(e) => {
                        return send_error(
                            stream,
                            400,
                            &e.to_string(),
                            "invalid_request_error",
                            req.keep_alive,
                        );
                    }
                };
                let nums: Vec<String> = vec.iter().map(|v| format!("{v:.6}")).collect();
                items.push(format!(
                    "{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":[{}]}}",
                    nums.join(",")
                ));
            }
            let id_j = json_str(&entry.id);
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{}],\"model\":{id_j},\"usage\":{{\"prompt_tokens\":0,\"total_tokens\":0}}}}",
                items.join(",")
            );
            send_json(stream, 200, &body, req.keep_alive)
        },
    )
}

fn handle_qa(stream: &mut TcpStream, req: &HttpRequest, state: &ServerState) -> io::Result<()> {
    let val = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &e, "invalid_request_error", req.keep_alive),
    };
    let model_id = find_model_by_archs(
        state,
        val.get("model").and_then(Value::as_str),
        &["bert", "modernbert"],
    );
    let context = val.get("context").and_then(Value::as_str).unwrap_or("");
    let question = val.get("question").and_then(Value::as_str).unwrap_or("");
    with_model(stream, state, model_id.as_deref(), req.keep_alive, |stream, model, _| {
        match model.qa(context, question) {
            Ok(ans) => {
                let ans_j = json_str(&ans);
                send_json(stream, 200, &format!("{{\"answer\":{ans_j}}}"), req.keep_alive)
            }
            Err(e) => send_error(stream, 400, &e.to_string(), "invalid_request_error", req.keep_alive),
        }
    })
}

fn handle_translate(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let val = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &e, "invalid_request_error", req.keep_alive),
    };
    let model_id = find_model_by_archs(
        state,
        val.get("model").and_then(Value::as_str),
        &[
            "hunyuan",
            "gemma4",
            "lfm3",
            "lfm3_omni",
            "lfm2_moe",
            "qwen3",
            "nanbeige",
            "llama",
            "smollm2",
            "gpt2",
        ],
    );
    let text = val.get("text").and_then(Value::as_str).unwrap_or("");
    let source = val
        .get("source_lang")
        .or_else(|| val.get("from"))
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let target = val
        .get("target_lang")
        .or_else(|| val.get("to"))
        .and_then(Value::as_str)
        .unwrap_or("English");
    let stream_mode = val.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let max_tokens = val
        .get("max_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(512)
        .clamp(1, 8192) as usize;
    let temp = val
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(0.3) as f32;
    let params = GenParams {
        temperature: temp,
        top_k: 20,
        repeat_penalty: 1.05,
        reasoning_effort: ReasoningEffort::None,
        ..GenParams::default()
    };

    with_model(stream, state, model_id.as_deref(), req.keep_alive, |stream, model, entry| {
        let instruction = if source.eq_ignore_ascii_case("auto") || source.is_empty() {
            format!(
                "Translate the following segment into {target}, without additional explanation.\n\n{text}"
            )
        } else {
            format!(
                "Translate the following {source} segment into {target}, without additional explanation.\n\n{text}"
            )
        };
        let prompt = format_chat_prompt(
            model,
            &[json::parse(&format!(
                "{{\"role\":\"user\",\"content\":{}}}",
                json_str(&instruction)
            ))
            .unwrap_or(Value::Null)],
        );
        let created = now_ms() / 1000;
        let id_j = json_str(&entry.id);
        if stream_mode {
            start_sse_stream(stream)?;
            let mut write_err = None;
            let gen_res = model.generate(&prompt, max_tokens, &params, &mut |piece, _| {
                let piece_j = json_str(piece);
                let chunk = format!(
                    "{{\"id\":\"tr-{created}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{id_j},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{piece_j}}},\"finish_reason\":null}}]}}"
                );
                if let Err(e) = send_sse_data(stream, &chunk) {
                    write_err = Some(e);
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            });
            if let Some(e) = write_err {
                return Err(e);
            }
            if let Err(e) = gen_res {
                miniai_log!(LogLevel::Error, "Translate failed (model='{}'): {}", entry.id, e);
                let err_j = json_str(&e.to_string());
                let _ = send_sse_data(stream, &format!("{{\"error\":{{\"message\":{err_j}}}}}"));
            } else {
                let stop_chunk = format!(
                    "{{\"id\":\"tr-{created}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{id_j},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}"
                );
                send_sse_data(stream, &stop_chunk)?;
            }
            finish_sse_stream(stream)
        } else {
            let mut out = String::new();
            let stats = match model.generate(&prompt, max_tokens, &params, &mut |p, _| {
                out.push_str(p);
                ControlFlow::Continue(())
            }) {
                Ok(s) => s,
                Err(e) => {
                    return send_error(stream, 500, &e.to_string(), "server_error", req.keep_alive);
                }
            };
            let out_j = json_str(out.trim());
            send_json(
                stream,
                200,
                &format!(
                    "{{\"translation\":{out_j},\"model\":{id_j},\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                    stats.prompt_tokens,
                    stats.generated_tokens,
                    stats.prompt_tokens + stats.generated_tokens
                ),
                req.keep_alive,
            )
        }
    })
}

fn json_value_to_string(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => {
            if n.fract() == 0.0 && n.abs() < (i64::MAX as f64) {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        Value::String(s) => json_str(s),
        Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(json_value_to_string).collect();
            format!("[{}]", items.join(","))
        }
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(k, val)| format!("{}:{}", json_str(k), json_value_to_string(val)))
                .collect();
            format!("{{{}}}", items.join(","))
        }
    }
}

fn handle_decide(stream: &mut TcpStream, req: &HttpRequest, state: &ServerState) -> io::Result<()> {
    let val = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &e, "invalid_request_error", req.keep_alive),
    };
    let model_id = find_model_by_archs(state, val.get("model").and_then(Value::as_str), &["laya"]);
    let state_owned = val.get("state").map(|v| match v {
        Value::String(s) => s.clone(),
        other => json_value_to_string(other),
    });
    let state_txt = state_owned.as_deref();

    if let Some(Value::Object(questions_map)) = val.get("questions") {
        struct DecideQuestionSpec {
            qid: String,
            qtype: String,
            ins: String,
            opts: Vec<String>,
            descs: Vec<String>,
        }
        let mut q_specs: Vec<DecideQuestionSpec> = Vec::new();
        for (qid, qdef) in questions_map {
            if !matches!(qdef, Value::Object(_)) {
                continue;
            }
            let qtype = qdef
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("choice")
                .to_string();
            let ins = qdef
                .get("instructions")
                .or_else(|| qdef.get("question"))
                .or_else(|| qdef.get("prompt"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let mut opts: Vec<String> = Vec::new();
            let mut descs: Vec<String> = Vec::new();
            let crit = qdef.get("criteria");
            if qtype == "score" {
                if let Some(Value::Array(arr)) = crit {
                    for (i, item) in arr.iter().take(32).enumerate() {
                        opts.push(format!("level {i}"));
                        descs.push(item.as_str().unwrap_or("").to_string());
                    }
                }
            } else if qtype == "noul" {
                opts.push("false".to_string());
                opts.push("true".to_string());
                let mut cf = "no, the statement does not hold".to_string();
                let mut ct = "yes, the statement holds".to_string();
                if let Some(cval) = crit
                    && matches!(cval, Value::Object(_))
                {
                    if let Some(s) = cval.get("false").and_then(Value::as_str) {
                        cf = s.to_string();
                    }
                    if let Some(s) = cval.get("true").and_then(Value::as_str) {
                        ct = s.to_string();
                    }
                }
                descs.push(cf);
                descs.push(ct);
            } else if let Some(Value::Object(cm)) = crit {
                for (k, v) in cm.iter().take(32) {
                    opts.push(k.clone());
                    descs.push(v.as_str().unwrap_or("").to_string());
                }
            } else if let Some(Value::Array(arr)) = crit {
                for item in arr.iter().take(32) {
                    opts.push(item.as_str().unwrap_or("").to_string());
                    descs.push(String::new());
                }
            }
            if opts.len() >= 2 {
                q_specs.push(DecideQuestionSpec {
                    qid: qid.clone(),
                    qtype,
                    ins,
                    opts,
                    descs,
                });
            }
        }
        return with_model(stream, state, model_id.as_deref(), req.keep_alive, |stream, model, entry| {
            let mut ans_items = Vec::with_capacity(q_specs.len());
            for spec in &q_specs {
                let DecideQuestionSpec { qid, qtype, ins, opts, descs } = spec;
                let opt_refs: Vec<&str> = opts.iter().map(String::as_str).collect();
                let has_descs = descs.iter().any(|d| !d.is_empty());
                let desc_refs: Vec<&str> = descs.iter().map(String::as_str).collect();
                let dec = match model.decide(
                    state_txt,
                    ins,
                    &opt_refs,
                    if has_descs { Some(&desc_refs) } else { None },
                ) {
                    Ok(d) => d,
                    Err(e) => {
                        return send_error(
                            stream,
                            400,
                            &e.to_string(),
                            "invalid_request_error",
                            req.keep_alive,
                        );
                    }
                };
                let qid_j = json_str(qid);
                if qtype == "score" {
                    let expected: f32 = dec
                        .options
                        .iter()
                        .enumerate()
                        .map(|(i, o)| (i as f32) * o.probability)
                        .sum();
                    let legend_items: Vec<String> = opts
                        .iter()
                        .enumerate()
                        .map(|(i, o)| {
                            let txt = descs.get(i).filter(|d| !d.is_empty()).unwrap_or(o);
                            format!("\"{i}\":{}", json_str(txt))
                        })
                        .collect();
                    let prob_items: Vec<String> = dec
                        .options
                        .iter()
                        .enumerate()
                        .map(|(i, o)| format!("\"{i}\":{:.4}", o.probability))
                        .collect();
                    ans_items.push(format!(
                        "{qid_j}:{{\"type\":\"score\",\"score\":{expected:.4},\"legend\":{{{}}},\"probabilities\":{{{}}},\"confidence\":{:.4},\"rl_agent\":{{\"act_probability\":{:.4}}}}}",
                        legend_items.join(","),
                        prob_items.join(","),
                        dec.confidence,
                        dec.act_score
                    ));
                } else if qtype == "noul" {
                    let noul_prob = dec.options.get(1).map_or(0.0, |o| o.probability);
                    ans_items.push(format!(
                        "{qid_j}:{{\"type\":\"noul\",\"noul\":{noul_prob:.4},\"confidence\":{:.4},\"rl_agent\":{{\"act_probability\":{:.4}}}}}",
                        dec.confidence, dec.act_score
                    ));
                } else {
                    let choice_j = json_str(&dec.best_label);
                    let prob_items: Vec<String> = dec
                        .options
                        .iter()
                        .map(|o| format!("{}:{:.4}", json_str(&o.label), o.probability))
                        .collect();
                    ans_items.push(format!(
                        "{qid_j}:{{\"type\":\"choice\",\"choice\":{choice_j},\"probabilities\":{{{}}},\"confidence\":{:.4},\"rl_agent\":{{\"act_probability\":{:.4}}}}}",
                        prob_items.join(","),
                        dec.confidence,
                        dec.act_score
                    ));
                }
            }
            let id_j = json_str(&entry.id);
            let body = format!("{{\"model\":{id_j},\"answers\":{{{}}}}}", ans_items.join(","));
            send_json(stream, 200, &body, req.keep_alive)
        });
    }

    let question = val.get("question").and_then(Value::as_str).unwrap_or("");
    let opts: Vec<&str> = val
        .get("options")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    with_model(stream, state, model_id.as_deref(), req.keep_alive, |stream, model, _| {
        match model.decide(state_txt, question, &opts, None) {
            Ok(dec) => {
                let lbl_j = json_str(&dec.best_label);
                let body = format!(
                    "{{\"best_index\":{},\"best_label\":{lbl_j},\"confidence\":{:.6},\"act_score\":{:.6},\"should_escalate\":{}}}",
                    dec.best_option_idx, dec.confidence, dec.act_score, dec.should_escalate
                );
                send_json(stream, 200, &body, req.keep_alive)
            }
            Err(e) => send_error(stream, 400, &e.to_string(), "invalid_request_error", req.keep_alive),
        }
    })
}

fn handle_speech(stream: &mut TcpStream, req: &HttpRequest, state: &ServerState) -> io::Result<()> {
    let val = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &e, "invalid_request_error", req.keep_alive),
    };
    let model_id = find_model_by_archs(state, val.get("model").and_then(Value::as_str), &["kokoro"]);
    let input = val.get("input").and_then(Value::as_str).unwrap_or("");
    let voice = val.get("voice").and_then(Value::as_str).unwrap_or("af_bella");
    let speed = val.get("speed").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    with_model(stream, state, model_id.as_deref(), req.keep_alive, |stream, model, _| {
        match model.synthesize(input, voice, speed) {
            Ok((pcm, sr)) => {
                let wav = save_wav_bytes(&pcm, sr);
                send_response(stream, 200, "audio/wav", &wav, req.keep_alive)
            }
            Err(e) => send_error(stream, 400, &e.to_string(), "invalid_request_error", req.keep_alive),
        }
    })
}

fn handle_transcriptions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let wav_bytes = if let Some(pos) = req.body.windows(4).position(|w| w == b"RIFF") {
        &req.body[pos..]
    } else {
        return send_error(
            stream,
            400,
            "No RIFF WAV payload found in request body",
            "invalid_request_error",
            req.keep_alive,
        );
    };
    let model_id = find_model_by_archs(state, None, &["whisper"]);
    with_model(stream, state, model_id.as_deref(), req.keep_alive, |stream, model, _| {
        match model.transcribe_wav(wav_bytes) {
            Ok(text) => {
                let text_j = json_str(text.trim());
                send_json(stream, 200, &format!("{{\"text\":{text_j}}}"), req.keep_alive)
            }
            Err(e) => send_error(stream, 400, &e.to_string(), "invalid_request_error", req.keep_alive),
        }
    })
}

fn handle_tokenize(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let val = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &e, "invalid_request_error", req.keep_alive),
    };
    let model_id = val.get("model").and_then(Value::as_str);
    let text = val.get("text").and_then(Value::as_str).unwrap_or("");
    with_model(stream, state, model_id, req.keep_alive, |stream, model, _| {
        let Some(tok) = model.tokenizer() else {
            return send_error(stream, 400, "Model has no tokenizer", "invalid_request_error", req.keep_alive);
        };
        let ids = tok.encode(text, false);
        let id_strs: Vec<String> = ids.iter().map(u32::to_string).collect();
        send_json(
            stream,
            200,
            &format!("{{\"tokens\":[{}],\"count\":{}}}", id_strs.join(","), ids.len()),
            req.keep_alive,
        )
    })
}

fn handle_detokenize(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let val = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &e, "invalid_request_error", req.keep_alive),
    };
    let model_id = val.get("model").and_then(Value::as_str);
    let ids: Vec<u32> = val
        .get("tokens")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_i64)
                .filter_map(|v| u32::try_from(v).ok())
                .collect()
        })
        .unwrap_or_default();
    with_model(stream, state, model_id, req.keep_alive, |stream, model, _| {
        let Some(tok) = model.tokenizer() else {
            return send_error(stream, 400, "Model has no tokenizer", "invalid_request_error", req.keep_alive);
        };
        let text = tok.decode(&ids);
        let text_j = json_str(&text);
        send_json(stream, 200, &format!("{{\"text\":{text_j}}}"), req.keep_alive)
    })
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

struct MultipartPart<'a> {
    name: String,
    data: &'a [u8],
}

fn find_bytes(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    haystack
        .get(start..)?
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| start + p)
}

fn parse_multipart<'a>(req: &'a HttpRequest) -> Vec<MultipartPart<'a>> {
    let Some(ct) = req.header("content-type") else {
        return Vec::new();
    };
    let Some(b_idx) = ct.find("boundary=") else {
        return Vec::new();
    };
    let mut boundary = ct[b_idx + 9..].trim();
    if let Some(semi) = boundary.find(';') {
        boundary = boundary[..semi].trim();
    }
    boundary = boundary.trim_matches('"');
    if boundary.is_empty() {
        return Vec::new();
    }
    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();
    let mut parts = Vec::new();
    let mut pos = match find_bytes(&req.body, delim_bytes, 0) {
        Some(p) => p + delim_bytes.len(),
        None => return parts,
    };
    loop {
        if req.body.get(pos..pos + 2) == Some(b"--") {
            break;
        }
        if req.body.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        } else if req.body.get(pos..pos + 1) == Some(b"\n") {
            pos += 1;
        }
        let Some(hdr_end) = find_bytes(&req.body, b"\r\n\r\n", pos) else {
            break;
        };
        let hdr_str = std::str::from_utf8(&req.body[pos..hdr_end]).unwrap_or("");
        let data_start = hdr_end + 4;
        let Some(next_delim) = find_bytes(&req.body, delim_bytes, data_start) else {
            break;
        };
        let mut data_end = next_delim;
        if data_end >= 2 && &req.body[data_end - 2..data_end] == b"\r\n" {
            data_end -= 2;
        } else if data_end >= 1 && &req.body[data_end - 1..data_end] == b"\n" {
            data_end -= 1;
        }
        let mut name = String::new();
        for line in hdr_str.lines() {
            if let Some(ni) = line.find("name=\"") {
                let rest = &line[ni + 6..];
                if let Some(end_q) = rest.find('"') {
                    name = rest[..end_q].to_string();
                }
            }
        }
        parts.push(MultipartPart {
            name,
            data: &req.body[data_start..data_end],
        });
        pos = next_delim + delim_bytes.len();
    }
    parts
}

fn find_model_by_archs(state: &ServerState, explicit: Option<&str>, archs: &[&str]) -> Option<String> {
    if let Some(m) = explicit
        && !m.is_empty()
    {
        return Some(m.to_string());
    }
    let guard = state.entries.read().ok()?;
    for arch in archs {
        if let Some(e) = guard.iter().find(|e| e.arch == *arch) {
            return Some(e.id.clone());
        }
    }
    None
}

fn extract_image_and_fields<'a>(
    req: &'a HttpRequest,
    parts: &'a [MultipartPart<'a>],
) -> (Option<&'a [u8]>, Option<&'a str>, Option<&'a str>) {
    if parts.is_empty() {
        let img = (!req.body.is_empty()).then_some(req.body.as_slice());
        return (img, query_param(&req.query, "model"), None);
    }
    let mut img = None;
    let mut model = None;
    let mut labels = None;
    for p in parts {
        match p.name.as_str() {
            "file" | "image" => img = Some(p.data),
            "model" => {
                if let Ok(s) = std::str::from_utf8(p.data) {
                    let t = s.trim();
                    if !t.is_empty() {
                        model = Some(t);
                    }
                }
            }
            "candidate_labels" | "labels" => {
                if let Ok(s) = std::str::from_utf8(p.data) {
                    labels = Some(s.trim());
                }
            }
            _ => {}
        }
    }
    (img, model.or_else(|| query_param(&req.query, "model")), labels)
}

fn handle_vision_detections(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let parts = parse_multipart(req);
    let (Some(img_bytes), explicit_model, _) = extract_image_and_fields(req, &parts) else {
        return send_error(
            stream,
            400,
            "Missing image payload in request",
            "invalid_request_error",
            req.keep_alive,
        );
    };
    let threshold: f32 = query_param(&req.query, "threshold")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.5);
    let model_id = find_model_by_archs(state, explicit_model, &["yolos"]);
    with_model(
        stream,
        state,
        model_id.as_deref(),
        req.keep_alive,
        |stream, model, entry| match model.detect(img_bytes, threshold) {
            Ok(dets) => {
                let mut items = Vec::with_capacity(dets.len());
                for d in &dets {
                    let lbl = json_str(&d.label);
                    items.push(format!(
                        "{{\"label\":{lbl},\"class_id\":{},\"score\":{:.4},\"box\":[{:.2},{:.2},{:.2},{:.2}]}}",
                        d.class_id,
                        d.score,
                        d.x,
                        d.y,
                        d.x + d.w,
                        d.y + d.h
                    ));
                }
                let id_j = json_str(&entry.id);
                let body = format!(
                    "{{\"model\":{id_j},\"count\":{},\"detections\":[{}]}}",
                    dets.len(),
                    items.join(",")
                );
                send_json(stream, 200, &body, req.keep_alive)
            }
            Err(e) => send_error(stream, 400, &e.to_string(), "invalid_request_error", req.keep_alive),
        },
    )
}

fn handle_vision_classifications(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let parts = parse_multipart(req);
    let (Some(img_bytes), explicit_model, _) = extract_image_and_fields(req, &parts) else {
        return send_error(
            stream,
            400,
            "Missing image payload in request",
            "invalid_request_error",
            req.keep_alive,
        );
    };
    let top_k: usize = query_param(&req.query, "top_k")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5)
        .clamp(1, 100);
    let model_id = find_model_by_archs(state, explicit_model, &["vit"]);
    with_model(
        stream,
        state,
        model_id.as_deref(),
        req.keep_alive,
        |stream, model, entry| match model.classify(img_bytes, top_k) {
            Ok(cls) => {
                let mut items = Vec::with_capacity(cls.len());
                for c in &cls {
                    let lbl = json_str(&c.label);
                    items.push(format!(
                        "{{\"class_id\":{},\"label\":{lbl},\"score\":{:.4}}}",
                        c.class_id, c.score
                    ));
                }
                let id_j = json_str(&entry.id);
                let body = format!(
                    "{{\"model\":{id_j},\"classifications\":[{}]}}",
                    items.join(",")
                );
                send_json(stream, 200, &body, req.keep_alive)
            }
            Err(e) => send_error(stream, 400, &e.to_string(), "invalid_request_error", req.keep_alive),
        },
    )
}

fn handle_vision_zero_shot(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let parts = parse_multipart(req);
    let (Some(img_bytes), explicit_model, labels_opt) = extract_image_and_fields(req, &parts)
    else {
        return send_error(
            stream,
            400,
            "Missing image payload in request",
            "invalid_request_error",
            req.keep_alive,
        );
    };
    let labels_raw = labels_opt
        .or_else(|| query_param(&req.query, "candidate_labels"))
        .or_else(|| query_param(&req.query, "labels"))
        .unwrap_or("");
    let labels: Vec<&str> = labels_raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if labels.is_empty() {
        return send_error(
            stream,
            400,
            "Missing 'candidate_labels' for zero-shot classification",
            "invalid_request_error",
            req.keep_alive,
        );
    }
    let model_id = find_model_by_archs(state, explicit_model, &["clip"]);
    with_model(
        stream,
        state,
        model_id.as_deref(),
        req.keep_alive,
        |stream, model, entry| match model.zero_shot(img_bytes, &labels) {
            Ok(res) => {
                let mut items = Vec::with_capacity(res.len());
                for r in &res {
                    let lbl = json_str(&r.label);
                    items.push(format!(
                        "{{\"class_id\":{},\"label\":{lbl},\"score\":{:.4}}}",
                        r.class_id, r.score
                    ));
                }
                let id_j = json_str(&entry.id);
                let body = format!("{{\"model\":{id_j},\"results\":[{}]}}", items.join(","));
                send_json(stream, 200, &body, req.keep_alive)
            }
            Err(e) => send_error(stream, 400, &e.to_string(), "invalid_request_error", req.keep_alive),
        },
    )
}

fn handle_image_embeddings(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let parts = parse_multipart(req);
    let (Some(img_bytes), explicit_model, _) = extract_image_and_fields(req, &parts) else {
        return send_error(
            stream,
            400,
            "Missing image payload in request",
            "invalid_request_error",
            req.keep_alive,
        );
    };
    let model_id = find_model_by_archs(state, explicit_model, &["embeddinggemma", "clip"]);
    with_model(
        stream,
        state,
        model_id.as_deref(),
        req.keep_alive,
        |stream, model, entry| match model.embed_image(img_bytes) {
            Ok(vec) => {
                let nums: Vec<String> = vec.iter().map(|v| format!("{v:.6}")).collect();
                let id_j = json_str(&entry.id);
                let body = format!(
                    "{{\"object\":\"list\",\"data\":[{{\"object\":\"embedding\",\"index\":0,\"embedding\":[{}]}}],\"model\":{id_j},\"usage\":{{\"prompt_tokens\":0,\"total_tokens\":0}}}}",
                    nums.join(",")
                );
                send_json(stream, 200, &body, req.keep_alive)
            }
            Err(e) => send_error(stream, 400, &e.to_string(), "invalid_request_error", req.keep_alive),
        },
    )
}

fn handle_audio_embeddings(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &ServerState,
) -> io::Result<()> {
    let parts = parse_multipart(req);
    let (audio_bytes_opt, explicit_model, _) = extract_image_and_fields(req, &parts);
    let wav_bytes = if let Some(b) = audio_bytes_opt {
        b
    } else if let Some(pos) = req.body.windows(4).position(|w| w == b"RIFF") {
        &req.body[pos..]
    } else {
        return send_error(
            stream,
            400,
            "Missing audio payload in request",
            "invalid_request_error",
            req.keep_alive,
        );
    };
    let model_id = find_model_by_archs(state, explicit_model, &["embeddinggemma"]);
    with_model(
        stream,
        state,
        model_id.as_deref(),
        req.keep_alive,
        |stream, model, entry| match model.embed_audio(wav_bytes) {
            Ok(vec) => {
                let nums: Vec<String> = vec.iter().map(|v| format!("{v:.6}")).collect();
                let id_j = json_str(&entry.id);
                let body = format!(
                    "{{\"object\":\"list\",\"data\":[{{\"object\":\"embedding\",\"index\":0,\"embedding\":[{}]}}],\"model\":{id_j},\"usage\":{{\"prompt_tokens\":0,\"total_tokens\":0}}}}",
                    nums.join(",")
                );
                send_json(stream, 200, &body, req.keep_alive)
            }
            Err(e) => send_error(stream, 400, &e.to_string(), "invalid_request_error", req.keep_alive),
        },
    )
}
