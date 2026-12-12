use crate::error::{Error, Result};

pub const MINIAI_MAGIC: u32 = 0x4941_494D; // "MIAI" little-endian
pub const MINIAI_VERSION: u32 = 1;
pub const MINIAI_BLOCK_SIZE: usize = 32;
pub const MINIAI_ALIGNMENT: usize = 64;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
    I32 = 3,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::Q8_0 => "Q8_0",
            DType::Q4_0 => "Q4_0",
            DType::I32 => "I32",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            DType::F32 => "F32 (32-bit Floating Point)",
            DType::Q8_0 => "Q8_0 (8-bit Block Quantized)",
            DType::Q4_0 => "Q4_0 (4-bit Block Quantized)",
            DType::I32 => "I32 (32-bit Integer)",
        }
    }
}

impl TryFrom<u32> for DType {
    type Error = Error;

    fn try_from(v: u32) -> Result<Self> {
        match v {
            0 => Ok(DType::F32),
            1 => Ok(DType::Q8_0),
            2 => Ok(DType::Q4_0),
            3 => Ok(DType::I32),
            _ => Err(Error::Format(format!("Invalid dtype: {v}"))),
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArchId {
    Bert = 0,
    Gpt2 = 1,
    Whisper = 2,
    Llama = 3,
    Yolos = 4,
    Kokoro = 5,
    Vit = 6,
    Clip = 7,
    SmolVlm = 8,
    ModernBert = 9,
    Laya = 10,
    EmbeddingGemma = 11,
    Qwen3 = 12,
    Lfm3 = 13,
    Lfm2Moe = 14,
    Nanbeige = 15,
    Lfm3Omni = 16,
    Gemma4 = 17,
    Hunyuan = 18,
}

impl TryFrom<u32> for ArchId {
    type Error = Error;

    fn try_from(v: u32) -> Result<Self> {
        match v {
            0 => Ok(ArchId::Bert),
            1 => Ok(ArchId::Gpt2),
            2 => Ok(ArchId::Whisper),
            3 => Ok(ArchId::Llama),
            4 => Ok(ArchId::Yolos),
            5 => Ok(ArchId::Kokoro),
            6 => Ok(ArchId::Vit),
            7 => Ok(ArchId::Clip),
            8 => Ok(ArchId::SmolVlm),
            9 => Ok(ArchId::ModernBert),
            10 => Ok(ArchId::Laya),
            11 => Ok(ArchId::EmbeddingGemma),
            12 => Ok(ArchId::Qwen3),
            13 => Ok(ArchId::Lfm3),
            14 => Ok(ArchId::Lfm2Moe),
            15 => Ok(ArchId::Nanbeige),
            16 => Ok(ArchId::Lfm3Omni),
            17 => Ok(ArchId::Gemma4),
            18 => Ok(ArchId::Hunyuan),
            _ => Err(Error::Format(format!("Unknown architecture ID: {v}"))),
        }
    }
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct FileHeader {
    pub magic: u32,
    pub version: u32,
    pub arch: u32,
    pub weight_dtype: u32,

    pub vocab_size: i32,
    pub max_seq_len: i32,
    pub hidden_dim: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub intermediate_dim: i32,
    pub num_decoder_layers: i32,
    pub num_decoder_heads: i32,
    pub layer_norm_eps: f32,

    pub vocab_offset: u64,
    pub vocab_size_bytes: u64,
    pub mel_offset: u64,
    pub mel_size_bytes: u64,
    pub tensor_table_offset: u64,
    pub num_tensors: u32,
    pub weights_offset: u64,
    pub weights_size_bytes: u64,
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct RawTensorEntry {
    pub name: [u8; 64],
    pub dtype: u32,
    pub ndim: u32,
    pub shape: [i64; 4],
    pub offset: u64,
    pub size_bytes: u64,
}

const _: () = assert!(std::mem::size_of::<FileHeader>() == 112);
const _: () = assert!(std::mem::size_of::<RawTensorEntry>() == 120);

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: DType,
    pub ndim: usize,
    pub shape: [i64; 4],
    pub offset: u64,
    pub size_bytes: u64,
}

pub fn tensor_size_bytes(dtype: DType, numel: u64) -> Option<usize> {
    if numel == 0 {
        return Some(0);
    }
    match dtype {
        DType::F32 | DType::I32 => usize::try_from(numel.checked_mul(4)?).ok(),
        DType::Q8_0 => {
            let blocks = (numel - 1) / (MINIAI_BLOCK_SIZE as u64) + 1;
            usize::try_from(blocks.checked_mul(36)?).ok()
        }
        DType::Q4_0 => {
            let blocks = (numel - 1) / (MINIAI_BLOCK_SIZE as u64) + 1;
            usize::try_from(blocks.checked_mul(20)?).ok()
        }
    }
}
