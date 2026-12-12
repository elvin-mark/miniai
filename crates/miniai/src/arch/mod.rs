pub mod registry;

use crate::error::Result;
use crate::format::ArchId;
use crate::generation::GenParams;
use crate::model_file::ModelFile;
use crate::processing::tokenizer::TextTokenizer;
use std::ops::ControlFlow;

pub const CAP_GENERATE: u32 = 1 << 0;
pub const CAP_EMBED_TEXT: u32 = 1 << 1;
pub const CAP_VISION: u32 = 1 << 2;
pub const CAP_AUDIO_IN: u32 = 1 << 3;
pub const CAP_AUDIO_OUT: u32 = 1 << 4;
pub const CAP_DECIDE: u32 = 1 << 5;
pub const CAP_GQA: u32 = 1 << 6;
pub const CAP_TRANSLATE: u32 = 1 << 7;

#[derive(Debug, Clone, Copy)]
pub struct ArchInfo {
    pub id: ArchId,
    pub slug: &'static str,
    pub name: &'static str,
    pub caps: u32,
}

pub trait Generator {
    fn vocab_size(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    fn prefill(&mut self, tokens: &[u32], start_pos: usize, logits: &mut [f32]) -> Result<()>;
    fn step(&mut self, token: u32, pos: usize, logits: &mut [f32]) -> Result<()>;
    fn reset(&mut self);
    fn extra_eos(&self) -> &[u32] {
        &[]
    }
    fn has_kv_cache(&self) -> bool {
        true
    }
    fn kv_current_pos(&self) -> usize {
        0
    }
    fn has_linear_state(&self) -> bool {
        false
    }
    fn checkpoint_linear_state(&mut self, _pos: usize) {}
    fn restore_linear_state(&mut self) -> Option<usize> {
        None
    }
}

#[derive(Debug, Clone)]
pub struct Classification {
    pub class_id: usize,
    pub score: f32,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct Detection {
    pub class_id: usize,
    pub score: f32,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct LayaOptionScore {
    pub label: String,
    pub probability: f32,
    pub logit: f32,
}

#[derive(Debug, Clone)]
pub struct LayaDecision {
    pub best_option_idx: usize,
    pub best_label: String,
    pub confidence: f32,
    pub act_score: f32,
    pub should_escalate: bool,
    pub options: Vec<LayaOptionScore>,
}

pub trait Embedder {
    fn embedding_dim(&self) -> usize;
    fn embed_text(&mut self, text: &str, out: &mut [f32]) -> Result<()>;
    fn embed_image(&mut self, _image_bytes: &[u8], _out: &mut [f32]) -> Result<()> {
        Err(crate::error::Error::Unsupported("Image embedding not supported".into()))
    }
    fn embed_audio(&mut self, _wav_bytes: &[u8], _out: &mut [f32]) -> Result<()> {
        Err(crate::error::Error::Unsupported("Audio embedding not supported".into()))
    }
}

pub trait QaModel {
    fn answer(&mut self, context: &str, question: &str) -> Result<String>;
}

pub trait Decider {
    fn decide(
        &mut self,
        state: Option<&str>,
        question: &str,
        options: &[&str],
        descriptions: Option<&[&str]>,
    ) -> Result<LayaDecision>;
}

pub trait VisionClassifier {
    fn classify(&mut self, image_bytes: &[u8], top_k: usize) -> Result<Vec<Classification>>;
}

pub trait ObjectDetector {
    fn detect(&mut self, image_bytes: &[u8], threshold: f32) -> Result<Vec<Detection>>;
}

pub trait ZeroShotClassifier {
    fn zero_shot(&mut self, image_bytes: &[u8], labels: &[&str]) -> Result<Vec<Classification>>;
}

pub trait Transcriber {
    fn transcribe_wav(&mut self, wav_bytes: &[u8]) -> Result<String>;
}

pub trait TextToSpeech {
    fn synthesize(&mut self, text: &str, voice: &str, speed: f32) -> Result<(Vec<f32>, u32)>;
}

pub trait VlmGenerator {
    fn generate_vlm(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        max_tokens: usize,
        params: &GenParams,
        cb: TokenCallback<'_>,
    ) -> Result<()>;

    fn generate_multimodal(
        &mut self,
        image_bytes: Option<&[u8]>,
        audio_bytes: Option<&[u8]>,
        prompt: &str,
        max_tokens: usize,
        params: &GenParams,
        cb: TokenCallback<'_>,
    ) -> Result<()> {
        if let Some(img) = image_bytes
            && audio_bytes.is_none()
        {
            return self.generate_vlm(img, prompt, max_tokens, params, cb);
        }
        Err(crate::error::Error::Unsupported(
            "Multimodal audio/combined input is not supported by this model".into(),
        ))
    }
}

pub trait Architecture: Send {
    fn info(&self) -> &'static ArchInfo;
    fn file(&self) -> &ModelFile;
    fn tokenizer(&self) -> Option<std::sync::Arc<dyn TextTokenizer>> {
        None
    }
    fn generator(&mut self) -> Option<&mut dyn Generator> {
        None
    }
    fn embedder(&mut self) -> Option<&mut dyn Embedder> {
        None
    }
    fn qa(&mut self) -> Option<&mut dyn QaModel> {
        None
    }
    fn decider(&mut self) -> Option<&mut dyn Decider> {
        None
    }
    fn classifier(&mut self) -> Option<&mut dyn VisionClassifier> {
        None
    }
    fn detector(&mut self) -> Option<&mut dyn ObjectDetector> {
        None
    }
    fn zero_shot(&mut self) -> Option<&mut dyn ZeroShotClassifier> {
        None
    }
    fn transcriber(&mut self) -> Option<&mut dyn Transcriber> {
        None
    }
    fn tts(&mut self) -> Option<&mut dyn TextToSpeech> {
        None
    }
    fn vlm(&mut self) -> Option<&mut dyn VlmGenerator> {
        None
    }
    fn set_kv_dtype(&mut self, _dtype: crate::format::DType) {}
    fn kv_dtype(&self) -> crate::format::DType {
        crate::format::DType::F32
    }
}

pub type TokenCallback<'a> = &'a mut dyn FnMut(&str, u32) -> ControlFlow<()>;

pub fn arch_info(id: ArchId) -> &'static ArchInfo {
    match id {
        ArchId::Bert => &ArchInfo {
            id: ArchId::Bert,
            slug: "bert",
            name: "BERT / MiniLM / DistilBERT",
            caps: CAP_EMBED_TEXT,
        },
        ArchId::Gpt2 => &ArchInfo {
            id: ArchId::Gpt2,
            slug: "gpt2",
            name: "GPT-2",
            caps: CAP_GENERATE,
        },
        ArchId::Whisper => &ArchInfo {
            id: ArchId::Whisper,
            slug: "whisper",
            name: "Whisper",
            caps: CAP_AUDIO_IN,
        },
        ArchId::Llama => &ArchInfo {
            id: ArchId::Llama,
            slug: "llama",
            name: "LLaMA / SmolLM2",
            caps: CAP_GENERATE | CAP_GQA,
        },
        ArchId::Yolos => &ArchInfo {
            id: ArchId::Yolos,
            slug: "yolos",
            name: "YOLOS",
            caps: CAP_VISION,
        },
        ArchId::Kokoro => &ArchInfo {
            id: ArchId::Kokoro,
            slug: "kokoro",
            name: "Kokoro-82M",
            caps: CAP_AUDIO_OUT,
        },
        ArchId::Vit => &ArchInfo {
            id: ArchId::Vit,
            slug: "vit",
            name: "ViT",
            caps: CAP_VISION,
        },
        ArchId::Clip => &ArchInfo {
            id: ArchId::Clip,
            slug: "clip",
            name: "TinyCLIP / CLIP",
            caps: CAP_VISION | CAP_EMBED_TEXT,
        },
        ArchId::SmolVlm => &ArchInfo {
            id: ArchId::SmolVlm,
            slug: "smolvlm",
            name: "SmolVLM",
            caps: CAP_GENERATE | CAP_VISION | CAP_GQA,
        },
        ArchId::ModernBert => &ArchInfo {
            id: ArchId::ModernBert,
            slug: "modernbert",
            name: "ModernBERT",
            caps: CAP_EMBED_TEXT,
        },
        ArchId::Laya => &ArchInfo {
            id: ArchId::Laya,
            slug: "laya",
            name: "Laya",
            caps: CAP_DECIDE | CAP_EMBED_TEXT,
        },
        ArchId::EmbeddingGemma => &ArchInfo {
            id: ArchId::EmbeddingGemma,
            slug: "embeddinggemma",
            name: "EmbeddingGemma 2",
            caps: CAP_EMBED_TEXT | CAP_VISION | CAP_AUDIO_IN,
        },
        ArchId::Qwen3 => &ArchInfo {
            id: ArchId::Qwen3,
            slug: "qwen3",
            name: "Qwen3 / Qwen3.5",
            caps: CAP_GENERATE | CAP_GQA,
        },
        ArchId::Lfm3 => &ArchInfo {
            id: ArchId::Lfm3,
            slug: "lfm3",
            name: "Liquid AI LFM3",
            caps: CAP_GENERATE | CAP_GQA,
        },
        ArchId::Lfm2Moe => &ArchInfo {
            id: ArchId::Lfm2Moe,
            slug: "lfm2_moe",
            name: "Liquid AI LFM2.5 MoE",
            caps: CAP_GENERATE | CAP_GQA,
        },
        ArchId::Nanbeige => &ArchInfo {
            id: ArchId::Nanbeige,
            slug: "nanbeige",
            name: "Nanbeige 4.2",
            caps: CAP_GENERATE | CAP_GQA,
        },
        ArchId::Lfm3Omni => &ArchInfo {
            id: ArchId::Lfm3Omni,
            slug: "lfm3_omni",
            name: "Liquid AI LFM3-Omni",
            caps: CAP_GENERATE | CAP_VISION | CAP_AUDIO_IN | CAP_AUDIO_OUT | CAP_GQA,
        },
        ArchId::Gemma4 => &ArchInfo {
            id: ArchId::Gemma4,
            slug: "gemma4",
            name: "Gemma 4",
            caps: CAP_GENERATE | CAP_VISION | CAP_AUDIO_IN | CAP_GQA,
        },
        ArchId::Hunyuan => &ArchInfo {
            id: ArchId::Hunyuan,
            slug: "hunyuan",
            name: "HunYuan / Hy-MT3",
            caps: CAP_GENERATE | CAP_GQA | CAP_TRANSLATE,
        },
    }
}
