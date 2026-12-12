use miniai::generation::GenParams;
use miniai::model::Model;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::Command;

fn ref_dir() -> PathBuf {
    if let Ok(p) = std::env::var("MINIAI_REF_DIR") {
        return PathBuf::from(p);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn test_load_all_models_headers() {
    let models_dir = ref_dir().join("models");
    if !models_dir.exists() {
        return;
    }
    let mut checked = 0usize;
    for dir in [models_dir.clone(), models_dir.join("synthetic")] {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("miniai") {
                    let m = Model::load(&p, 1)
                        .unwrap_or_else(|e| panic!("Failed to load {}: {e}", p.display()));
                    assert!(!m.file().entries().is_empty());
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0, "Expected at least one .miniai model");
}

fn c_generate(c_bin: &Path, model: &Path, prompt: &str, max_tokens: usize, backend: Option<&str>) -> String {
    let mut cmd = Command::new(c_bin);
    cmd.args(["generate", model.to_str().unwrap(), prompt, &max_tokens.to_string(), "0"]);
    if let Some(b) = backend {
        cmd.env("MINIAI_BACKEND", b);
    }
    let out = cmd.output().expect("run C miniai");
    assert!(out.status.success(), "C miniai failed on {}", model.display());
    let stdout = String::from_utf8_lossy(&out.stdout);
    // Extract text between "--- Generating with ... ---\n" and "\n--------------------------"
    let start_marker = "---\n";
    let end_marker = "\n--------------------------";
    let s = stdout.find(start_marker).map(|i| i + start_marker.len()).unwrap_or(0);
    let e = stdout.find(end_marker).unwrap_or(stdout.len());
    stdout[s..e].to_owned()
}

fn rust_generate(model_path: &Path, prompt: &str, max_tokens: usize, backend: Option<&str>) -> String {
    if let Some(b) = backend {
        let _ = miniai::kernels::set_backend(b);
    } else {
        let _ = miniai::kernels::set_backend("avx2");
    }
    let mut m = Model::load(model_path, 4).expect("load rust model");
    let params = GenParams {
        temperature: 0.0,
        ..GenParams::default()
    };
    let mut out = String::new();
    m.generate(prompt, max_tokens, &params, &mut |piece, _| {
        out.push_str(piece);
        ControlFlow::Continue(())
    })
    .expect("rust generate");
    out
}

#[test]
fn test_llm_greedy_parity_against_c() {
    let rdir = ref_dir();
    let c_bin = rdir.join("build/bin/miniai");
    if !c_bin.exists() {
        return;
    }

    let cases: &[(&str, &str, usize, Option<&str>)] = &[
        ("models/synthetic/synthetic_llama_f32.miniai", "hello world", 8, None),
        ("models/synthetic/synthetic_llama_q8_0.miniai", "hello world", 8, None),
        ("models/synthetic/synthetic_llama_q4_0.miniai", "hello world", 8, None),
        ("models/synthetic/synthetic_gpt2_f32.miniai", "hello world", 8, None),
        ("models/synthetic/synthetic_qwen3_f32.miniai", "hello world", 8, None),
        ("models/synthetic/synthetic_nanbeige_f32.miniai", "hello world", 8, None),
        ("models/smollm2_135m_instruct_q8_0.miniai", "The capital of France is", 16, Some("scalar")),
        ("models/gpt2_q8_0.miniai", "The capital of France is", 16, None),
        ("models/qwen2_5_0_5b_instruct_q8_0.miniai", "The capital of France is", 12, Some("scalar")),
        ("models/qwen3.5_0.8b_q8_0.miniai", "The capital of France is", 8, Some("scalar")),
    ];

    for &(rel, prompt, max_tok, backend) in cases {
        let model_path = rdir.join(rel);
        if !model_path.exists() {
            continue;
        }
        let c_out = c_generate(&c_bin, &model_path, prompt, max_tok, backend);
        let r_out = rust_generate(&model_path, prompt, max_tok, backend);
        assert_eq!(
            r_out, c_out,
            "Greedy parity mismatch on {rel}!\n  Rust: {r_out:?}\n  C:    {c_out:?}"
        );
    }
}

#[test]
fn test_encoder_and_vision_parity_against_c() {
    let rdir = ref_dir();
    let c_bin = rdir.join("build/bin/miniai");
    if !c_bin.exists() {
        return;
    }

    // 1. BERT & ModernBERT embeddings similarity
    for rel in [
        "models/minilm_l6_v2_q8_0.miniai",
        "models/modernbert_embed_base_q8_0.miniai",
    ] {
        let model_path = rdir.join(rel);
        if !model_path.exists() {
            continue;
        }
        let mut m = Model::load(&model_path, 4).unwrap();
        let e1 = m.embed_text("The cat sits on the mat").unwrap();
        let e2 = m.embed_text("A feline rests on the rug").unwrap();
        let cos: f32 = e1.iter().zip(e2.iter()).map(|(a, b)| a * b).sum();
        assert!(cos > 0.5, "Expected positive similarity on {rel}, got {cos}");
    }

    // 2. DistilBERT QA parity
    let qa_path = rdir.join("models/distilbert_squad_q8_0.miniai");
    if qa_path.exists() {
        let mut m = Model::load(&qa_path, 4).unwrap();
        let ans = m
            .qa(
                "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
                "Where is the Eiffel Tower?",
            )
            .unwrap();
        assert!(
            ans.to_lowercase().contains("paris"),
            "Expected 'paris' in QA answer, got {ans:?}"
        );
    }

    // 3. Laya decision parity
    let laya_path = rdir.join("models/laya_q8_0.miniai");
    if laya_path.exists() {
        let mut m = Model::load(&laya_path, 4).unwrap();
        let dec = m
            .decide(
                None,
                "Which city is the capital of France?",
                &["London", "Paris", "Berlin"],
                None,
            )
            .unwrap();
        assert_eq!(dec.best_label, "Paris");
    }

    // 4. ViT classification parity on samples/cats.jpg
    let vit_path = rdir.join("models/vit_tiny_patch16_224_q8_0.miniai");
    let cats_path = rdir.join("samples/cats.jpg");
    if vit_path.exists() && cats_path.exists() {
        let img_bytes = std::fs::read(&cats_path).unwrap();
        let mut m = Model::load(&vit_path, 4).unwrap();
        let top = m.classify(&img_bytes, 3).unwrap();
        assert!(!top.is_empty());
        let c_out = Command::new(&c_bin)
            .args([
                "classify",
                vit_path.to_str().unwrap(),
                cats_path.to_str().unwrap(),
                "1",
            ])
            .output()
            .unwrap();
        let c_str = String::from_utf8_lossy(&c_out.stdout);
        assert!(
            c_str.contains(&top[0].label),
            "ViT top-1 '{}' not in C output:\n{c_str}",
            top[0].label
        );
    }

    // 5. YOLOS detection on samples/cats.jpg
    let yolos_path = rdir.join("models/yolos_tiny_q8_0.miniai");
    if yolos_path.exists() && cats_path.exists() {
        let img_bytes = std::fs::read(&cats_path).unwrap();
        let mut m = Model::load(&yolos_path, 4).unwrap();
        let dets = m.detect(&img_bytes, 0.5).unwrap();
        assert!(!dets.is_empty(), "Expected YOLOS detections on cats.jpg");
        assert!(dets.iter().any(|d| d.label == "cat"));
    }

    // 6. TinyCLIP zero-shot on samples/cats.jpg
    let clip_path = rdir.join("models/tinyclip_8m_3m_q8_0.miniai");
    if clip_path.exists() && cats_path.exists() {
        let img_bytes = std::fs::read(&cats_path).unwrap();
        let mut m = Model::load(&clip_path, 4).unwrap();
        let res = m.zero_shot(&img_bytes, &["cat", "car", "airplane"]).unwrap();
        assert_eq!(res[0].label, "cat");
    }
}

#[test]
fn whisper_and_kokoro_parity() {
    let rdir = ref_dir();
    if !rdir.exists() {
        return;
    }

    // 1. Whisper Tiny on samples/jfk.wav
    let whisper_path = rdir.join("models/whisper_tiny_q8_0.miniai");
    let jfk_path = rdir.join("samples/jfk.wav");
    if whisper_path.exists() && jfk_path.exists() {
        let wav_bytes = std::fs::read(&jfk_path).unwrap();
        let mut m = Model::load(&whisper_path, 4).unwrap();
        let text = m.transcribe_wav(&wav_bytes).unwrap();
        let lower = text.to_ascii_lowercase();
        assert!(
            lower.contains("fellow american") && lower.contains("country"),
            "unexpected Whisper transcript: {text}"
        );

        let c_bin = rdir.join("build/bin/miniai");
        if c_bin.exists() {
            let out = Command::new(&c_bin)
                .arg("transcribe")
                .arg(&whisper_path)
                .arg(&jfk_path)
                .output()
                .unwrap();
            assert!(out.status.success());
            let c_out = String::from_utf8_lossy(&out.stdout);
            let c_text = c_out
                .lines()
                .find_map(|l| l.strip_prefix("Transcription:"))
                .map(|s| s.trim().trim_matches('"').trim())
                .unwrap_or("");
            let c_norm: String = c_text
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || c.is_ascii_whitespace())
                .collect::<String>()
                .to_ascii_lowercase();
            assert!(
                c_norm.contains("fellow american") && c_norm.contains("what your country can do for you"),
                "unexpected C Whisper transcript: {c_text}"
            );
        }
    }

    // 2. Kokoro-82M TTS smoke test
    let kokoro_path = rdir.join("models/kokoro_82m_q8_0.miniai");
    if kokoro_path.exists() {
        let mut m = Model::load(&kokoro_path, 4).unwrap();
        let (pcm, sr) = m.synthesize("Hello world.", "af_bella", 1.0).unwrap();
        assert_eq!(sr, 24000);
        assert!(!pcm.is_empty());
        assert!(pcm.iter().all(|v| v.is_finite()));
        let energy: f32 = pcm.iter().map(|v| v * v).sum();
        assert!(energy > 1e-3, "Kokoro output energy too low: {energy}");
    }
}

#[test]
fn test_m5_models_parity() {
    let rdir = ref_dir();
    if !rdir.exists() {
        return;
    }

    // 1. EmbeddingGemma-2 text embedding
    let eg_path = rdir.join("models/embeddinggemma-2_q8_0.miniai");
    if eg_path.exists() {
        let mut m = Model::load(&eg_path, 4).unwrap();
        let emb1 = m.embed_text("A cat sleeping on a sofa.").unwrap();
        let emb2 = m.embed_text("A feline resting on a couch.").unwrap();
        let emb3 = m.embed_text("Quantum chromodynamics and gauge theory.").unwrap();
        assert_eq!(emb1.len(), 768);
        assert!(emb1.iter().all(|v| v.is_finite()));
        let sim_close: f32 = emb1.iter().zip(emb2.iter()).map(|(a, b)| a * b).sum();
        let sim_far: f32 = emb1.iter().zip(emb3.iter()).map(|(a, b)| a * b).sum();
        assert!(
            sim_close > sim_far,
            "EmbeddingGemma semantic similarity failed: close={sim_close} far={sim_far}"
        );
    }

    // 2. SmolVLM on samples/cats.jpg
    let sv_path = rdir.join("models/smolvlm_256m_q8_0.miniai");
    let cats_path = rdir.join("samples/cats.jpg");
    if sv_path.exists() && cats_path.exists() {
        let img_bytes = std::fs::read(&cats_path).unwrap();
        let mut m = Model::load(&sv_path, 4).unwrap();
        let params = GenParams {
            temperature: 0.0,
            ..GenParams::default()
        };
        let mut out = String::new();
        m.generate_vlm(&img_bytes, "Describe this image.", 8, &params, &mut |piece, _| {
            out.push_str(piece);
            ControlFlow::Continue(())
        })
        .unwrap();
        assert!(!out.trim().is_empty(), "SmolVLM output should be non-empty");
    }

    // 3. LFM3, LFM2-MoE, LFM3-Omni, Gemma4 greedy smoke tests
    let greedy = GenParams {
        temperature: 0.0,
        ..GenParams::default()
    };
    for rel in [
        "models/lfm3_1_7b_q4_0.miniai",
        "models/lfm3_omni_2b_q4_0.miniai",
        "models/lfm2.5-8B-A1B_q4_0.miniai",
        "models/gemma4_e2b_it_q4_0.miniai",
    ] {
        let p = rdir.join(rel);
        if p.exists() {
            let mut m = Model::load(&p, 4).unwrap();
            let mut out = String::new();
            m.generate("Hello", 4, &greedy, &mut |piece, _| {
                out.push_str(piece);
                ControlFlow::Continue(())
            })
            .unwrap();
            assert!(!out.is_empty(), "Expected non-empty output from {rel}");
        }
    }
}
