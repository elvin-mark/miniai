use crate::arch::{Architecture, arch_info};
use crate::error::{Error, Result};
use crate::format::ArchId;
use crate::model_file::ModelFile;
use crate::models::audio::{kokoro, whisper};
use crate::models::encoder::{bert, laya, modernbert};
use crate::models::llm::{gpt2, lfm2_moe, lfm3, llama, nanbeige, qwen3};
use crate::models::multimodal::{embeddinggemma, gemma4, lfm3_omni, smolvlm};
use crate::models::vision::{clip, vit, yolos};
use crate::threadpool::ThreadPool;
use std::sync::Arc;

pub fn build_architecture(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Box<dyn Architecture>> {
    let arch = file.arch();
    match arch {
        ArchId::Bert => Ok(Box::new(bert::BertModel::load(file, pool)?)),
        ArchId::ModernBert => Ok(Box::new(modernbert::ModernBertModel::load(file, pool)?)),
        ArchId::Laya => Ok(Box::new(laya::LayaModel::load(file, pool)?)),
        ArchId::Vit => Ok(Box::new(vit::VitModel::load(file, pool)?)),
        ArchId::Yolos => Ok(Box::new(yolos::YolosModel::load(file, pool)?)),
        ArchId::Clip => Ok(Box::new(clip::ClipModel::load(file, pool)?)),
        ArchId::Gpt2 => Ok(Box::new(gpt2::Gpt2Model::load(file, pool)?)),
        ArchId::Llama | ArchId::Hunyuan => Ok(Box::new(llama::LlamaModel::load(file, pool)?)),
        ArchId::Qwen3 => Ok(Box::new(qwen3::Qwen3Model::load(file, pool)?)),
        ArchId::Nanbeige => Ok(Box::new(nanbeige::NanbeigeModel::load(file, pool)?)),
        ArchId::Lfm2Moe => Ok(Box::new(lfm2_moe::Lfm2MoeModel::load(file, pool)?)),
        ArchId::Lfm3 => Ok(Box::new(lfm3::Lfm3Model::load(file, pool)?)),
        ArchId::EmbeddingGemma => Ok(Box::new(embeddinggemma::EmbeddingGemmaModel::load(file, pool)?)),
        ArchId::SmolVlm => Ok(Box::new(smolvlm::SmolVlmModel::load(file, pool)?)),
        ArchId::Gemma4 => Ok(Box::new(gemma4::Gemma4Model::load(file, pool)?)),
        ArchId::Lfm3Omni => Ok(Box::new(lfm3_omni::Lfm3OmniModel::load(file, pool)?)),
        ArchId::Whisper => Ok(Box::new(whisper::WhisperModel::load(file, pool)?)),
        ArchId::Kokoro => Ok(Box::new(kokoro::KokoroModel::load(file, pool)?)),
    }
}

pub fn ensure_supported_err(arch: ArchId) -> Error {
    Error::Unsupported(format!(
        "Architecture '{}' is not yet implemented in this milestone",
        arch_info(arch).name
    ))
}
