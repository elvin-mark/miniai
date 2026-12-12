use crate::arch::{
    ArchInfo, Architecture, Classification, Detection, LayaDecision, TokenCallback, registry,
};
use crate::error::{Error, Result};
use crate::format::{ArchId, DType, FileHeader};
use crate::generation::{GenParams, GenStats, GenerationState, generate_autoregressive};
use crate::model_file::ModelFile;
use crate::threadpool::ThreadPool;
use std::path::Path;
use std::sync::Arc;

pub struct Model {
    arch_impl: Box<dyn Architecture>,
    pool: Arc<ThreadPool>,
    gen_state: GenerationState,
}

impl Model {
    pub fn load(path: impl AsRef<Path>, num_threads: usize) -> Result<Self> {
        let file = ModelFile::open(path.as_ref())?;
        Self::from_model_file(file, num_threads)
    }

    pub fn from_bytes(bytes: Vec<u8>, num_threads: usize) -> Result<Self> {
        let file = ModelFile::from_bytes(bytes)?;
        Self::from_model_file(file, num_threads)
    }

    fn from_model_file(file: ModelFile, num_threads: usize) -> Result<Self> {
        // Initialize kernel dispatch table once
        let _ = crate::kernels::k();
        let pool = Arc::new(ThreadPool::new(num_threads));
        let mut arch_impl = registry::build_architecture(file, Arc::clone(&pool))?;
        if let Ok(kv_env) = std::env::var("MINIAI_KV_DTYPE") {
            let s = kv_env.trim().to_ascii_lowercase();
            if s == "q8_0" || s == "1" {
                arch_impl.set_kv_dtype(DType::Q8_0);
            } else if s == "q4_0" || s == "2" {
                arch_impl.set_kv_dtype(DType::Q4_0);
            }
        }
        Ok(Self {
            arch_impl,
            pool,
            gen_state: GenerationState::new(),
        })
    }

    pub fn header(&self) -> &FileHeader {
        self.arch_impl.file().header()
    }

    pub fn file(&self) -> &ModelFile {
        self.arch_impl.file()
    }

    pub fn arch(&self) -> ArchId {
        self.arch_impl.file().arch()
    }

    pub fn arch_info(&self) -> &'static ArchInfo {
        self.arch_impl.info()
    }

    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    pub fn set_kv_dtype(&mut self, dtype: DType) {
        self.arch_impl.set_kv_dtype(dtype);
    }

    pub fn kv_dtype(&self) -> DType {
        self.arch_impl.kv_dtype()
    }

    pub fn reset_kv_cache(&mut self) {
        self.gen_state.cached_tokens.clear();
        if let Some(generator) = self.arch_impl.generator() {
            generator.reset();
        }
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        params: &GenParams,
        callback: TokenCallback<'_>,
    ) -> Result<GenStats> {
        let arch = self.arch();
        let tok = self
            .arch_impl
            .tokenizer()
            .ok_or_else(|| Error::Unsupported(format!("Model {arch:?} has no text tokenizer")))?;
        let generator = self
            .arch_impl
            .generator()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        generate_autoregressive(
            generator,
            tok.as_ref(),
            &mut self.gen_state,
            prompt,
            max_new_tokens,
            params,
            &[],
            callback,
        )
    }

    pub fn tokenizer(&self) -> Option<Arc<dyn crate::processing::tokenizer::TextTokenizer>> {
        self.arch_impl.tokenizer()
    }

    pub fn embedding_dim(&mut self) -> Option<usize> {
        self.arch_impl.embedder().map(|e| e.embedding_dim())
    }

    pub fn embed_text(&mut self, text: &str) -> Result<Vec<f32>> {
        let arch = self.arch();
        let emb = self
            .arch_impl
            .embedder()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        let mut out = vec![0.0f32; emb.embedding_dim()];
        emb.embed_text(text, &mut out)?;
        Ok(out)
    }

    pub fn embed_image(&mut self, image_bytes: &[u8]) -> Result<Vec<f32>> {
        let arch = self.arch();
        let emb = self
            .arch_impl
            .embedder()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        let mut out = vec![0.0f32; emb.embedding_dim()];
        emb.embed_image(image_bytes, &mut out)?;
        Ok(out)
    }

    pub fn embed_audio(&mut self, wav_bytes: &[u8]) -> Result<Vec<f32>> {
        let arch = self.arch();
        let emb = self
            .arch_impl
            .embedder()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        let mut out = vec![0.0f32; emb.embedding_dim()];
        emb.embed_audio(wav_bytes, &mut out)?;
        Ok(out)
    }

    pub fn qa(&mut self, context: &str, question: &str) -> Result<String> {
        let arch = self.arch();
        let qa = self
            .arch_impl
            .qa()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        qa.answer(context, question)
    }

    pub fn decide(
        &mut self,
        state: Option<&str>,
        question: &str,
        options: &[&str],
        descriptions: Option<&[&str]>,
    ) -> Result<LayaDecision> {
        let arch = self.arch();
        let dec = self
            .arch_impl
            .decider()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        dec.decide(state, question, options, descriptions)
    }

    pub fn classify(&mut self, image_bytes: &[u8], top_k: usize) -> Result<Vec<Classification>> {
        let arch = self.arch();
        let cls = self
            .arch_impl
            .classifier()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        cls.classify(image_bytes, top_k)
    }

    pub fn detect(&mut self, image_bytes: &[u8], threshold: f32) -> Result<Vec<Detection>> {
        let arch = self.arch();
        let det = self
            .arch_impl
            .detector()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        det.detect(image_bytes, threshold)
    }

    pub fn zero_shot(&mut self, image_bytes: &[u8], labels: &[&str]) -> Result<Vec<Classification>> {
        let arch = self.arch();
        let zs = self
            .arch_impl
            .zero_shot()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        zs.zero_shot(image_bytes, labels)
    }

    pub fn transcribe_wav(&mut self, wav_bytes: &[u8]) -> Result<String> {
        let arch = self.arch();
        let tr = self
            .arch_impl
            .transcriber()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        tr.transcribe_wav(wav_bytes)
    }

    pub fn synthesize(&mut self, text: &str, voice: &str, speed: f32) -> Result<(Vec<f32>, u32)> {
        let arch = self.arch();
        let tts = self
            .arch_impl
            .tts()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        tts.synthesize(text, voice, speed)
    }

    pub fn generate_vlm(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        max_tokens: usize,
        params: &GenParams,
        cb: TokenCallback<'_>,
    ) -> Result<()> {
        let arch = self.arch();
        let vlm = self
            .arch_impl
            .vlm()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        vlm.generate_vlm(image_bytes, prompt, max_tokens, params, cb)
    }

    pub fn generate_multimodal(
        &mut self,
        image_bytes: Option<&[u8]>,
        audio_bytes: Option<&[u8]>,
        prompt: &str,
        max_tokens: usize,
        params: &GenParams,
        cb: TokenCallback<'_>,
    ) -> Result<()> {
        let arch = self.arch();
        let vlm = self
            .arch_impl
            .vlm()
            .ok_or_else(|| registry::ensure_supported_err(arch))?;
        vlm.generate_multimodal(image_bytes, audio_bytes, prompt, max_tokens, params, cb)
    }
}
