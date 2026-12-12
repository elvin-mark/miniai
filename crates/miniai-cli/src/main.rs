use miniai::arch::CAP_GQA;
use miniai::format::DType;
use miniai::generation::GenParams;
use miniai::kernels::active_backend;
use miniai::model::Model;
use std::io::{self, BufRead, Write};
use std::ops::ControlFlow;
use std::process::ExitCode;
use std::time::Instant;

struct CmdEntry {
    name: &'static str,
    usage: &'static str,
    desc: &'static str,
}

const COMMANDS: &[CmdEntry] = &[
    CmdEntry { name: "serve",      usage: "[model_or_dir...] [--port 3141] [--host 127.0.0.1] [--threads 4] [--max-ram-gb N]", desc: "Run the embedded OpenAI-compatible HTTP/SSE server" },
    CmdEntry { name: "chat",       usage: "<model.miniai> [--system \"...\"] [--temp 0.7] [--top-p 0.9] [--max-tokens 512]", desc: "Interactive terminal chat session with multi-turn history" },
    CmdEntry { name: "agent",      usage: "<model.miniai> [\"task\"] [-y/--auto-approve] [--max-steps 25] [--rules file]", desc: "Autonomous coding and task agent with tool harness" },
    CmdEntry { name: "generate",   usage: "<model.miniai> \"prompt text\" [max_tokens] [temperature]", desc: "Autoregressive LLM text generation" },
    CmdEntry { name: "translate",  usage: "<model.miniai> \"text\" --to <lang> [--from <lang>] [--max-tokens N]", desc: "Multilingual text translation (Hy-MT3 / LLM)" },
    CmdEntry { name: "embed",      usage: "<model.miniai> \"text to embed\"", desc: "Generate text or multimodal embeddings" },
    CmdEntry { name: "similarity", usage: "<model.miniai> \"item 1\" \"item 2\"", desc: "Compute cosine similarity between two inputs" },
    CmdEntry { name: "qa",         usage: "<model.miniai> \"<context>\" \"<question>\"", desc: "Extractive question answering" },
    CmdEntry { name: "transcribe", usage: "<model.miniai> <audio.wav>", desc: "Speech-to-text audio transcription with Whisper" },
    CmdEntry { name: "tts",        usage: "<model.miniai> \"text to speak\" <out.wav> [--voice af_bella] [--speed 1.0]", desc: "Text-to-speech voice synthesis with Kokoro" },
    CmdEntry { name: "detect",     usage: "<model.miniai> <image.jpg/png> [threshold]", desc: "Vision object detection with bounding boxes (YOLOS)" },
    CmdEntry { name: "classify",   usage: "<model.miniai> <image.jpg/png> [top_k]", desc: "Vision image classification (ViT)" },
    CmdEntry { name: "zero-shot",  usage: "<model.miniai> <image.jpg/png> \"label 1\" \"label 2\" ...", desc: "Zero-shot open vocabulary image classification (CLIP)" },
    CmdEntry { name: "vlm",        usage: "<model.miniai> <image.jpg/png> \"prompt\" [--temp 0.7] [--max-tokens 256]", desc: "Vision-Language multimodal generation (SmolVLM)" },
    CmdEntry { name: "decide",     usage: "<model.miniai> \"question\" \"opt1\" \"opt2\" ... [--state \"...\"]", desc: "Policy decision scoring and escalation (Laya)" },
    CmdEntry { name: "info",       usage: "<model.miniai>", desc: "Display model hyperparameters and architecture details" },
    CmdEntry { name: "inspect",    usage: "<model.miniai>", desc: "Detailed inspection of internal tensor table and layout" },
    CmdEntry { name: "benchmark",  usage: "<model.miniai> [iterations] [threads] [sample_path]", desc: "Benchmark inference latency, TTFT, and throughput" },
];

fn print_usage(prog: &str) {
    println!("miniai - Zero-Dependency Rust Inference Engine");
    println!("Usage: {prog} <command> [args...]\n");
    println!("Commands:");
    for c in COMMANDS {
        println!("  {:<12} {}", c.name, c.desc);
    }
    println!("\nRun `{prog} <command> --help` or `{prog} help` for usage details.");
}

fn cmd_info_or_inspect(prog: &str, args: &[String], detailed: bool) -> ExitCode {
    if args.is_empty() {
        eprintln!(
            "Usage: {prog} {} <model.miniai>",
            if detailed { "inspect" } else { "info" }
        );
        return ExitCode::FAILURE;
    }
    let path = &args[0];
    let model = match Model::load(path, 1) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let hdr = model.header();
    let info = model.arch_info();
    let dtype_str = match model.file().weight_dtype() {
        DType::F32 => "FP32",
        DType::Q8_0 => "Q8_0 (8-bit Block Quantized)",
        DType::Q4_0 => "Q4_0 (4-bit Block Quantized)",
        DType::I32 => "I32",
    };

    println!("\n=== Model Information ===");
    println!("  Path:             {path}");
    println!("  Architecture:     {}", info.name);
    println!("  Weight Format:    {dtype_str}");
    println!("  Kernel Backend:   {}", active_backend().name());
    println!("  Hidden Dimension: {}", { hdr.hidden_dim });
    println!("  Layers:           {}", { hdr.num_layers });
    println!("  Attention Heads:  {}", { hdr.num_heads });
    if (info.caps & CAP_GQA) != 0 {
        let kv_heads = if hdr.num_decoder_heads > 0 {
            hdr.num_decoder_heads
        } else {
            hdr.num_heads.max(1)
        };
        let ratio = if kv_heads > 0 { hdr.num_heads / kv_heads } else { 1 };
        let theta = if hdr.num_decoder_layers > 0 {
            hdr.num_decoder_layers as f64
        } else {
            10000.0
        };
        println!("  KV Heads (GQA):   {kv_heads} ({ratio}x group sharing)");
        println!("  RoPE Theta:       {theta:.0}");
    }
    println!("  Intermediate Dim: {}", { hdr.intermediate_dim });
    println!("  Vocab Size:       {}", { hdr.vocab_size });
    println!("  Max Sequence Len: {}", { hdr.max_seq_len });
    println!("  Tensors:          {}", { hdr.num_tensors });
    println!(
        "  Weights Size:     {:.2} MB",
        hdr.weights_size_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("=========================");

    if detailed {
        let entries = model.file().entries();
        println!("\n--- Model Tensor Table ({} Tensors) ---", entries.len());
        println!(
            "  {:<4} {:<48} {:<20} {:<8} {:<12} Size",
            "#", "Tensor Name", "Shape", "Dtype", "Offset"
        );
        println!(
            "  ----------------------------------------------------------------------------------------------------"
        );
        for (i, te) in entries.iter().enumerate() {
            let mut shape_s = String::from("[");
            for (d, dim) in te.shape.iter().enumerate().take(te.ndim.min(4)) {
                if d > 0 {
                    shape_s.push_str(", ");
                }
                shape_s.push_str(&dim.to_string());
            }
            shape_s.push(']');
            let kb = te.size_bytes as f64 / 1024.0;
            let sz_s = if kb >= 1024.0 {
                format!("{:.2} MB", kb / 1024.0)
            } else {
                format!("{kb:.2} KB")
            };
            println!(
                "  {:<4} {:<48} {:<20} {:<8} {:<12} {}",
                i,
                te.name,
                shape_s,
                te.dtype.name(),
                te.offset,
                sz_s
            );
        }
        println!(
            "  ----------------------------------------------------------------------------------------------------"
        );
    }
    println!();
    ExitCode::SUCCESS
}

fn cmd_generate(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("Usage: {prog} generate <model.miniai> \"prompt text\" [max_tokens] [temperature]");
        return ExitCode::FAILURE;
    }
    let path = &args[0];
    let prompt = &args[1];
    let mut max_tokens = 128usize;
    let mut temp = 0.7f32;
    let mut threads = 0usize;

    if let Some(arg) = args.get(2)
        && !arg.starts_with('-')
        && let Ok(v) = arg.parse::<usize>()
    {
        max_tokens = v;
    }
    if let Some(arg) = args.get(3)
        && !arg.starts_with('-')
        && let Ok(v) = arg.parse::<f32>()
    {
        temp = v;
    }
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(max_tokens);
                i += 2;
            }
            "--temp" | "--temperature" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(temp);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(threads);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut model = match Model::load(path, threads) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let params = GenParams {
        temperature: temp,
        ..GenParams::default()
    };

    println!("\n--- Generating with {path} ---");
    let start = Instant::now();
    let mut count = 0usize;
    let res = model.generate(prompt, max_tokens, &params, &mut |piece, _id| {
        print!("{piece}");
        let _ = io::stdout().flush();
        count += 1;
        ControlFlow::Continue(())
    });

    match res {
        Ok(_stats) => {
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let tps = if ms > 0.0 {
                (count as f64) * 1000.0 / ms
            } else {
                0.0
            };
            println!("\n--------------------------");
            println!("Generation finished in {ms:.2} ms ({tps:.1} tokens/sec)");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("\nGeneration error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn format_chat_prompt(model: &Model, system: &str, history: &[(String, String)]) -> String {
    let mut prompt = String::new();
    let tok = model.tokenizer();
    let has_im_start = tok
        .as_ref()
        .is_some_and(|t| t.token_to_id("<|im_start|>").is_some());
    let has_llama3 = tok
        .as_ref()
        .is_some_and(|t| t.token_to_id("<|start_header_id|>").is_some());

    if has_im_start {
        if !system.is_empty() {
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(system);
            prompt.push_str("<|im_end|>\n");
        }
        for (role, content) in history {
            prompt.push_str("<|im_start|>");
            prompt.push_str(role);
            prompt.push('\n');
            prompt.push_str(content);
            prompt.push_str("<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n");
    } else if has_llama3 {
        if !system.is_empty() {
            prompt.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
            prompt.push_str(system);
            prompt.push_str("<|eot_id|>");
        }
        for (role, content) in history {
            prompt.push_str("<|start_header_id|>");
            prompt.push_str(role);
            prompt.push_str("<|end_header_id|>\n\n");
            prompt.push_str(content);
            prompt.push_str("<|eot_id|>");
        }
        prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else {
        if !system.is_empty() {
            prompt.push_str("System: ");
            prompt.push_str(system);
            prompt.push('\n');
        }
        for (role, content) in history {
            prompt.push_str(if role == "user" { "User: " } else { "Assistant: " });
            prompt.push_str(content);
            prompt.push('\n');
        }
        prompt.push_str("Assistant: ");
    }
    prompt
}

fn cmd_chat(prog: &str, args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("Usage: {prog} chat <model.miniai> [--system \"...\"] [--temp 0.7] [--top-p 0.9] [--max-tokens 512]");
        return ExitCode::FAILURE;
    }
    let path = &args[0];
    let mut system = String::from("You are a helpful AI assistant.");
    let mut params = GenParams::default();
    let mut max_tokens = 512usize;
    let mut threads = 0usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--system" if i + 1 < args.len() => {
                system = args[i + 1].clone();
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                params.temperature = args[i + 1].parse().unwrap_or(params.temperature);
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                params.top_p = args[i + 1].parse().unwrap_or(params.top_p);
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(max_tokens);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(threads);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut model = match Model::load(path, threads) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "Chatting with {} ({}, {} threads). Type /exit to quit, /reset to clear history.",
        model.arch_info().name,
        active_backend().name(),
        model.num_threads()
    );

    let mut history: Vec<(String, String)> = Vec::new();
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    loop {
        print!("\n> ");
        let _ = io::stdout().flush();
        let Some(Ok(line)) = lines.next() else {
            break;
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/exit" || input == "/quit" {
            break;
        }
        if input == "/reset" {
            history.clear();
            model.reset_kv_cache();
            println!("Conversation reset.");
            continue;
        }

        history.push(("user".into(), input.to_owned()));
        let prompt = format_chat_prompt(&model, &system, &history);

        let mut reply = String::new();
        if let Err(e) = model.generate(&prompt, max_tokens, &params, &mut |piece, _id| {
            print!("{piece}");
            let _ = io::stdout().flush();
            reply.push_str(piece);
            ControlFlow::Continue(())
        }) {
            eprintln!("\nError: {e}");
        } else {
            println!();
            history.push(("assistant".into(), reply));
        }
    }
    ExitCode::SUCCESS
}

fn cmd_translate(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("Usage: {prog} translate <model.miniai> \"text\" --to <lang> [--from <lang>] [--max-tokens N]");
        return ExitCode::FAILURE;
    }
    let path = &args[0];
    let text = &args[1];
    let mut to_lang = String::from("English");
    let mut from_lang = String::new();
    let mut max_tokens = 256usize;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--to" if i + 1 < args.len() => {
                to_lang = args[i + 1].clone();
                i += 2;
            }
            "--from" if i + 1 < args.len() => {
                from_lang = args[i + 1].clone();
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(max_tokens);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut model = match Model::load(path, 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let instruction = if from_lang.is_empty() {
        format!("Translate the following segment into {to_lang}, without additional explanation.\n\n{text}")
    } else {
        format!("Translate the following {from_lang} segment into {to_lang}, without additional explanation.\n\n{text}")
    };
    let prompt = format_chat_prompt(&model, "", &[("user".into(), instruction)]);
    let params = GenParams {
        temperature: 0.0,
        ..GenParams::default()
    };

    match model.generate(&prompt, max_tokens, &params, &mut |piece, _id| {
        print!("{piece}");
        let _ = io::stdout().flush();
        ControlFlow::Continue(())
    }) {
        Ok(_) => {
            println!();
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Translation error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_benchmark(prog: &str, args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("Usage: {prog} benchmark <model.miniai> [iterations] [threads]");
        return ExitCode::FAILURE;
    }
    let path = &args[0];
    let iterations: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(5);
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);

    let mut model = match Model::load(path, threads) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "\n=== Benchmark: {} ({}, {} threads) ===",
        model.arch_info().name,
        active_backend().name(),
        model.num_threads()
    );

    let params = GenParams {
        temperature: 0.0,
        ..GenParams::default()
    };
    let gen_tokens = 32usize;
    let prompt = "The quick brown fox jumps over the lazy dog";

    // Warmup
    let _ = model.generate(prompt, 4, &params, &mut |_, _| ControlFlow::Continue(()));

    let mut total_prefill_ms = 0.0;
    let mut total_decode_ms = 0.0;
    let mut total_prompt_toks = 0usize;
    let mut total_gen_toks = 0usize;

    for _ in 0..iterations {
        model.reset_kv_cache();
        match model.generate(prompt, gen_tokens, &params, &mut |_, _| ControlFlow::Continue(())) {
            Ok(stats) => {
                total_prefill_ms += stats.prefill_ms;
                total_decode_ms += stats.decode_ms;
                total_prompt_toks += stats.prompt_tokens;
                total_gen_toks += stats.generated_tokens;
            }
            Err(e) => {
                eprintln!("Benchmark failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let avg_prefill = total_prefill_ms / iterations as f64;
    let avg_decode = total_decode_ms / iterations as f64;
    let prefill_tps = if total_prefill_ms > 0.0 {
        total_prompt_toks as f64 * 1000.0 / total_prefill_ms
    } else {
        0.0
    };
    let decode_tps = if total_decode_ms > 0.0 {
        total_gen_toks as f64 * 1000.0 / total_decode_ms
    } else {
        0.0
    };

    println!("  Iterations:    {iterations}");
    println!("  Avg TTFT:      {avg_prefill:.2} ms ({prefill_tps:.1} tok/s prefill)");
    println!("  Avg Decode:    {avg_decode:.2} ms ({decode_tps:.1} tok/s decode)");
    println!("==========================================\n");
    ExitCode::SUCCESS
}

fn cmd_embed(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("Usage: {prog} embed <model.miniai> \"text to embed\"");
        return ExitCode::FAILURE;
    }
    let mut model = match Model::load(&args[0], 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{}': {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let emb = match model.embed_text(&args[1]) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Embed error: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("Embedding ({} dims):", emb.len());
    print!("[");
    for (i, v) in emb.iter().take(8).enumerate() {
        if i > 0 {
            print!(", ");
        }
        print!("{v:.6}");
    }
    if emb.len() > 8 {
        print!(", ...");
    }
    println!("]");
    ExitCode::SUCCESS
}

fn cmd_similarity(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Usage: {prog} similarity <model.miniai> \"item 1\" \"item 2\"");
        return ExitCode::FAILURE;
    }
    let mut model = match Model::load(&args[0], 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{}': {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let e1 = match model.embed_text(&args[1]) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Embed error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let e2 = match model.embed_text(&args[2]) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Embed error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let dot: f32 = e1.iter().zip(e2.iter()).map(|(a, b)| a * b).sum();
    let n1: f32 = e1.iter().map(|a| a * a).sum::<f32>().sqrt();
    let n2: f32 = e2.iter().map(|a| a * a).sum::<f32>().sqrt();
    let cos = if n1 > 0.0 && n2 > 0.0 {
        dot / (n1 * n2)
    } else {
        0.0
    };
    println!("Cosine similarity: {cos:.6}");
    ExitCode::SUCCESS
}

fn cmd_qa(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Usage: {prog} qa <model.miniai> \"<context>\" \"<question>\"");
        return ExitCode::FAILURE;
    }
    let mut model = match Model::load(&args[0], 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{}': {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    match model.qa(&args[1], &args[2]) {
        Ok(ans) => {
            println!("Answer: {ans}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("QA error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_classify(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("Usage: {prog} classify <model.miniai> <image.jpg/png> [top_k]");
        return ExitCode::FAILURE;
    }
    let top_k: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let img_bytes = match std::fs::read(&args[1]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Error reading '{}': {e}", args[1]);
            return ExitCode::FAILURE;
        }
    };
    let mut model = match Model::load(&args[0], 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{}': {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    match model.classify(&img_bytes, top_k) {
        Ok(res) => {
            for (i, c) in res.iter().enumerate() {
                println!("  {}. {} ({:.2}%)", i + 1, c.label, c.score * 100.0);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Classify error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_detect(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("Usage: {prog} detect <model.miniai> <image.jpg/png> [threshold]");
        return ExitCode::FAILURE;
    }
    let threshold: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let img_bytes = match std::fs::read(&args[1]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Error reading '{}': {e}", args[1]);
            return ExitCode::FAILURE;
        }
    };
    let mut model = match Model::load(&args[0], 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{}': {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    match model.detect(&img_bytes, threshold) {
        Ok(dets) => {
            println!("Detected {} object(s):", dets.len());
            for d in dets {
                println!(
                    "  {} ({:.1}%) [{:.0}, {:.0}, {:.0}, {:.0}]",
                    d.label,
                    d.score * 100.0,
                    d.x,
                    d.y,
                    d.w,
                    d.h
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Detect error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_zero_shot(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Usage: {prog} zero-shot <model.miniai> <image.jpg/png> \"label 1\" \"label 2\" ...");
        return ExitCode::FAILURE;
    }
    let img_bytes = match std::fs::read(&args[1]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Error reading '{}': {e}", args[1]);
            return ExitCode::FAILURE;
        }
    };
    let labels: Vec<&str> = args[2..].iter().map(String::as_str).collect();
    let mut model = match Model::load(&args[0], 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{}': {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    match model.zero_shot(&img_bytes, &labels) {
        Ok(res) => {
            for (i, c) in res.iter().enumerate() {
                println!("  {}. {} ({:.2}%)", i + 1, c.label, c.score * 100.0);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Zero-shot error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_decide(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!("Usage: {prog} decide <model.miniai> \"question\" \"opt1\" \"opt2\" ... [--state \"...\"]");
        return ExitCode::FAILURE;
    }
    let mut state: Option<String> = None;
    let mut pos_args: Vec<&str> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--state" && i + 1 < args.len() {
            state = Some(args[i + 1].clone());
            i += 2;
        } else {
            pos_args.push(&args[i]);
            i += 1;
        }
    }
    if pos_args.len() < 3 {
        eprintln!("Usage: {prog} decide <model.miniai> \"question\" \"opt1\" \"opt2\" ... [--state \"...\"]");
        return ExitCode::FAILURE;
    }
    let question = pos_args[0];
    let options = &pos_args[1..];
    let mut model = match Model::load(&args[0], 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{}': {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    match model.decide(state.as_deref(), question, options, None) {
        Ok(dec) => {
            println!(
                "Best: {} (idx={}, conf={:.3}, act={:.3}, escalate={})",
                dec.best_label, dec.best_option_idx, dec.confidence, dec.act_score, dec.should_escalate
            );
            for opt in &dec.options {
                println!("  - {}: {:.2}% (logit={:.3})", opt.label, opt.probability * 100.0, opt.logit);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Decide error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_transcribe(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("Usage: {prog} transcribe <model.miniai> <audio.wav>");
        return ExitCode::FAILURE;
    }
    let wav_bytes = match std::fs::read(&args[1]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Error reading '{}': {e}", args[1]);
            return ExitCode::FAILURE;
        }
    };
    let mut model = match Model::load(&args[0], 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{}': {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let t0 = Instant::now();
    match model.transcribe_wav(&wav_bytes) {
        Ok(text) => {
            println!("{text}");
            eprintln!("[Transcribed in {:.2}s]", t0.elapsed().as_secs_f64());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Transcribe error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_tts(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Usage: {prog} tts <model.miniai> \"text to speak\" <out.wav> [--voice af_bella] [--speed 1.0]");
        return ExitCode::FAILURE;
    }
    let model_path = &args[0];
    let text = &args[1];
    let out_path = &args[2];
    let mut voice = "af_bella".to_string();
    let mut speed = 1.0f32;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--voice" if i + 1 < args.len() => {
                voice = args[i + 1].clone();
                i += 2;
            }
            "--speed" if i + 1 < args.len() => {
                speed = args[i + 1].parse().unwrap_or(1.0);
                i += 2;
            }
            _ => i += 1,
        }
    }
    let mut model = match Model::load(model_path, 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{model_path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let t0 = Instant::now();
    match model.synthesize(text, &voice, speed) {
        Ok((pcm, sr)) => {
            let wav = miniai::processing::audio::save_wav_bytes(&pcm, sr);
            if let Err(e) = std::fs::write(out_path, wav) {
                eprintln!("Error writing '{out_path}': {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "Synthesized {} samples ({:.2}s @ {} Hz) -> {out_path} in {:.2}s",
                pcm.len(),
                pcm.len() as f64 / sr as f64,
                sr,
                t0.elapsed().as_secs_f64()
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("TTS error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_vlm(prog: &str, args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Usage: {prog} vlm <model.miniai> <image.jpg/png> \"prompt\" [--temp 0.7] [--max-tokens 256]");
        return ExitCode::FAILURE;
    }
    let model_path = &args[0];
    let img_path = &args[1];
    let prompt = &args[2];
    let mut temp = 0.7f32;
    let mut max_tokens = 256usize;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--temp" | "--temperature" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(temp);
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(max_tokens);
                i += 2;
            }
            _ => i += 1,
        }
    }
    let img_bytes = match std::fs::read(img_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Error reading '{img_path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut model = match Model::load(model_path, 0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading '{model_path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let params = GenParams {
        temperature: temp,
        ..GenParams::default()
    };
    let res = model.generate_vlm(&img_bytes, prompt, max_tokens, &params, &mut |piece, _| {
        print!("{piece}");
        let _ = io::stdout().flush();
        ControlFlow::Continue(())
    });
    println!();
    if let Err(e) = res {
        eprintln!("VLM error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn cmd_serve(_prog: &str, args: &[String]) -> ExitCode {
    let mut cfg = miniai_server::config::ServerConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" if i + 1 < args.len() => {
                cfg.port = args[i + 1].parse().unwrap_or(cfg.port);
                i += 2;
            }
            "--host" if i + 1 < args.len() => {
                cfg.host = args[i + 1].clone();
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                cfg.threads = args[i + 1].parse().unwrap_or(cfg.threads);
                i += 2;
            }
            "--max-ram-gb" if i + 1 < args.len() => {
                let gb: f64 = args[i + 1].parse().unwrap_or(0.0);
                cfg.max_ram_bytes = (gb * 1024.0 * 1024.0 * 1024.0) as u64;
                i += 2;
            }
            other if !other.starts_with('-') => {
                cfg.model_paths.push(std::path::PathBuf::from(other));
                i += 1;
            }
            _ => i += 1,
        }
    }
    if cfg.model_paths.is_empty() {
        cfg.model_paths.push(std::path::PathBuf::from("models"));
    }
    if let Err(e) = miniai_server::start_server(cfg) {
        eprintln!("Server error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn cmd_agent(prog: &str, args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("Usage: {prog} agent <model.miniai> [\"task\"] [-y/--auto-approve] [--max-steps 25] [--rules file]");
        return ExitCode::FAILURE;
    }
    let mut cfg = miniai_server::agent::AgentConfig {
        model_path: std::path::PathBuf::from(&args[0]),
        ..Default::default()
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-y" | "--auto-approve" => {
                cfg.auto_approve = true;
                i += 1;
            }
            "--max-steps" if i + 1 < args.len() => {
                cfg.max_steps = args[i + 1].parse().unwrap_or(cfg.max_steps);
                i += 2;
            }
            "--rules" if i + 1 < args.len() => {
                cfg.rules_path = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                cfg.threads = args[i + 1].parse().unwrap_or(cfg.threads);
                i += 2;
            }
            other if !other.starts_with('-') && cfg.initial_task.is_none() => {
                cfg.initial_task = Some(other.to_string());
                i += 1;
            }
            _ => i += 1,
        }
    }
    if let Err(e) = miniai_server::agent::run_agent(cfg) {
        eprintln!("Agent error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    let prog = argv.first().map(String::as_str).unwrap_or("miniai");

    if argv.len() < 2 {
        print_usage(prog);
        return ExitCode::FAILURE;
    }

    let cmd = argv[1].as_str();
    if matches!(cmd, "--help" | "-h" | "help") {
        print_usage(prog);
        return ExitCode::SUCCESS;
    }

    if argv.get(2).is_some_and(|a| matches!(a.as_str(), "--help" | "-h"))
        && let Some(entry) = COMMANDS.iter().find(|c| c.name == cmd)
    {
        println!("Usage: {prog} {} {}", entry.name, entry.usage);
        println!("  {}", entry.desc);
        return ExitCode::SUCCESS;
    }

    let rest = &argv[2..];
    match cmd {
        "info" => cmd_info_or_inspect(prog, rest, false),
        "inspect" => cmd_info_or_inspect(prog, rest, true),
        "generate" => cmd_generate(prog, rest),
        "chat" => cmd_chat(prog, rest),
        "translate" => cmd_translate(prog, rest),
        "benchmark" => cmd_benchmark(prog, rest),
        "embed" => cmd_embed(prog, rest),
        "similarity" => cmd_similarity(prog, rest),
        "qa" => cmd_qa(prog, rest),
        "classify" => cmd_classify(prog, rest),
        "detect" => cmd_detect(prog, rest),
        "zero-shot" => cmd_zero_shot(prog, rest),
        "decide" => cmd_decide(prog, rest),
        "transcribe" => cmd_transcribe(prog, rest),
        "tts" => cmd_tts(prog, rest),
        "vlm" => cmd_vlm(prog, rest),
        "serve" => cmd_serve(prog, rest),
        "agent" => cmd_agent(prog, rest),
        other if COMMANDS.iter().any(|c| c.name == other) => {
            eprintln!("Command '{other}' is scheduled for a later milestone and not yet implemented.");
            ExitCode::FAILURE
        }
        unknown => {
            eprintln!("Unknown command: {unknown}");
            print_usage(prog);
            ExitCode::FAILURE
        }
    }
}
