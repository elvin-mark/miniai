use miniai::error::{Error, Result};
use miniai::generation::GenParams;
use miniai::model::Model;
use miniai::processing::json::{self, Value};
use std::io::{self, BufRead, Write};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::process::Command;

const MAX_OUTPUT_CLAMP_BYTES: usize = 16384;

pub struct AgentConfig {
    pub model_path: PathBuf,
    pub initial_task: Option<String>,
    pub auto_approve: bool,
    pub max_steps: usize,
    pub rules_path: Option<PathBuf>,
    pub threads: usize,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            initial_task: None,
            auto_approve: false,
            max_steps: 25,
            rules_path: None,
            threads: 0,
        }
    }
}

#[derive(Clone)]
struct AgentMsg {
    role: &'static str,
    content: String,
}

fn load_rules(explicit: Option<&PathBuf>) -> String {
    let path = if let Some(p) = explicit {
        p.clone()
    } else {
        let local = PathBuf::from(".miniairules");
        if !local.exists() {
            return String::new();
        }
        local
    };
    match std::fs::read_to_string(&path) {
        Ok(s) => {
            if s.len() > 32768 {
                s[..32768].to_string()
            } else {
                s
            }
        }
        Err(e) => {
            eprintln!("Warning: Failed to read rules '{}': {e}", path.display());
            String::new()
        }
    }
}

fn format_agent_prompt(model: &Model, msgs: &[AgentMsg]) -> String {
    let has_chatml = model
        .tokenizer()
        .is_some_and(|t| t.token_to_id("<|im_start|>").is_some());
    let has_llama3 = model
        .tokenizer()
        .is_some_and(|t| t.token_to_id("<|start_header_id|>").is_some());

    let mut out = String::new();
    for m in msgs {
        if has_chatml {
            out.push_str("<|im_start|>");
            out.push_str(m.role);
            out.push('\n');
            out.push_str(&m.content);
            out.push_str("<|im_end|>\n");
        } else if has_llama3 {
            out.push_str("<|start_header_id|>");
            out.push_str(m.role);
            out.push_str("<|end_header_id|>\n\n");
            out.push_str(&m.content);
            out.push_str("<|eot_id|>");
        } else {
            out.push_str(m.role);
            out.push_str(": ");
            out.push_str(&m.content);
            out.push('\n');
        }
    }
    if has_chatml {
        out.push_str("<|im_start|>assistant\n");
    } else if has_llama3 {
        out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else {
        out.push_str("assistant: ");
    }
    out
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub name: String,
    pub args: Value,
}

pub fn parse_tool_call(response: &str) -> Option<ToolCall> {
    // Support <tool_call>{"name": "...", "arguments": {...}}</tool_call> or raw JSON object
    let inner = if let Some(start) = response.find("<tool_call>") {
        let after = &response[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            after[..end].trim()
        } else {
            after.trim()
        }
    } else if let Some(start) = response.find('{')
        && let Some(end) = response.rfind('}')
        && end >= start
    {
        &response[start..=end]
    } else {
        return None;
    };

    let val = json::parse(inner).ok()?;
    let name = val.get("name").and_then(Value::as_str)?.to_string();
    let args = val
        .get("arguments")
        .or_else(|| val.get("args"))
        .cloned()
        .unwrap_or(Value::Object(Vec::new()));
    Some(ToolCall { name, args })
}

fn confirm_action(auto_approve: bool, desc: &str) -> bool {
    if auto_approve {
        return true;
    }
    eprint!("[agent] Approve {desc}? [y/N]: ");
    let _ = io::stderr().flush();
    let mut line = String::new();
    if io::stdin().lock().read_line(&mut line).is_ok() {
        let l = line.trim().to_ascii_lowercase();
        return l == "y" || l == "yes";
    }
    false
}

fn clamp_output(mut s: String) -> String {
    if s.len() > MAX_OUTPUT_CLAMP_BYTES {
        s.truncate(MAX_OUTPUT_CLAMP_BYTES);
        s.push_str("\n...[truncated]");
    }
    s
}

pub fn execute_tool(call: &ToolCall, auto_approve: bool) -> String {
    match call.name.as_str() {
        "read_file" => {
            let Some(path) = call.args.get("path").and_then(Value::as_str) else {
                return "Error: missing 'path'".into();
            };
            match std::fs::read_to_string(path) {
                Ok(s) => clamp_output(s),
                Err(e) => format!("Error reading '{path}': {e}"),
            }
        }
        "list_dir" => {
            let path = call.args.get("path").and_then(Value::as_str).unwrap_or(".");
            match std::fs::read_dir(path) {
                Ok(rd) => {
                    let mut names: Vec<String> = rd
                        .filter_map(|e| e.ok())
                        .map(|e| {
                            let is_dir = e.file_type().is_ok_and(|t| t.is_dir());
                            let n = e.file_name().to_string_lossy().to_string();
                            if is_dir { format!("{n}/") } else { n }
                        })
                        .collect();
                    names.sort();
                    clamp_output(names.join("\n"))
                }
                Err(e) => format!("Error listing '{path}': {e}"),
            }
        }
        "write_file" => {
            let Some(path) = call.args.get("path").and_then(Value::as_str) else {
                return "Error: missing 'path'".into();
            };
            let content = call.args.get("content").and_then(Value::as_str).unwrap_or("");
            if !confirm_action(auto_approve, &format!("write_file('{path}')")) {
                return "Denied by user".into();
            }
            if let Some(parent) = std::path::Path::new(path).parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(parent);
            }
            match std::fs::write(path, content) {
                Ok(()) => format!("Wrote {} bytes to {path}", content.len()),
                Err(e) => format!("Error writing '{path}': {e}"),
            }
        }
        "run_command" => {
            let Some(cmd) = call.args.get("command").and_then(Value::as_str) else {
                return "Error: missing 'command'".into();
            };
            if !confirm_action(auto_approve, &format!("run_command('{cmd}')")) {
                return "Denied by user".into();
            }
            match Command::new("sh").arg("-c").arg(cmd).output() {
                Ok(out) => {
                    let mut res = format!("exit={}\n", out.status.code().unwrap_or(-1));
                    res.push_str(&String::from_utf8_lossy(&out.stdout));
                    if !out.stderr.is_empty() {
                        res.push_str("\n[stderr]\n");
                        res.push_str(&String::from_utf8_lossy(&out.stderr));
                    }
                    clamp_output(res)
                }
                Err(e) => format!("Error running command: {e}"),
            }
        }
        other => format!("Unknown tool: {other}"),
    }
}

pub fn run_agent(cfg: AgentConfig) -> Result<()> {
    let mut model = Model::load(&cfg.model_path, cfg.threads)?;
    let rules = load_rules(cfg.rules_path.as_ref());

    let mut sys_prompt = String::from(
        "You are an autonomous coding assistant with tools: read_file(path), list_dir(path), write_file(path, content), run_command(command). \
         To invoke a tool, emit <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>. \
         When finished, reply normally without <tool_call>.",
    );
    if !rules.is_empty() {
        sys_prompt.push_str("\n\nProject rules:\n");
        sys_prompt.push_str(&rules);
    }

    let task = match cfg.initial_task {
        Some(t) if !t.trim().is_empty() => t,
        _ => {
            print!("Task> ");
            io::stdout().flush().map_err(Error::Io)?;
            let mut line = String::new();
            io::stdin().lock().read_line(&mut line).map_err(Error::Io)?;
            let trimmed = line.trim().to_string();
            if trimmed.is_empty() {
                return Ok(());
            }
            trimmed
        }
    };

    let mut msgs = vec![
        AgentMsg {
            role: "system",
            content: sys_prompt,
        },
        AgentMsg {
            role: "user",
            content: task,
        },
    ];

    let params = GenParams {
        temperature: 0.2,
        ..GenParams::default()
    };

    for step in 0..cfg.max_steps.max(1) {
        let prompt = format_agent_prompt(&model, &msgs);
        let mut reply = String::new();
        model.generate(&prompt, 512, &params, &mut |piece, _| {
            print!("{piece}");
            let _ = io::stdout().flush();
            reply.push_str(piece);
            ControlFlow::Continue(())
        })?;
        println!();

        if let Some(call) = parse_tool_call(&reply) {
            eprintln!("[step {}] Tool: {}", step + 1, call.name);
            let tool_out = execute_tool(&call, cfg.auto_approve);
            msgs.push(AgentMsg {
                role: "assistant",
                content: reply,
            });
            msgs.push(AgentMsg {
                role: "user",
                content: format!("Tool result ({}):\n{tool_out}", call.name),
            });
        } else {
            break;
        }
    }

    Ok(())
}
