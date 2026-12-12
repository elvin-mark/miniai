use crate::error::{Error, Result};
use crate::format::{
    ArchId, DType, FileHeader, MINIAI_MAGIC, MINIAI_VERSION, RawTensorEntry, TensorEntry,
    tensor_size_bytes,
};
use crate::mmap::Backing;
use crate::tensor::Weight;
use std::path::Path;

pub struct ModelFile {
    backing: Backing,
    header: FileHeader,
    arch: ArchId,
    weight_dtype: DType,
    entries: Vec<TensorEntry>,
    hash_table: Vec<i32>,
    hash_mask: usize,
}

fn djb2(bytes: &[u8]) -> u32 {
    let mut h: u32 = 5381;
    for &b in bytes {
        h = h.wrapping_shl(5).wrapping_add(h).wrapping_add(b as u32);
    }
    h
}

impl ModelFile {
    pub fn open(path: &Path) -> Result<Self> {
        let backing = Backing::from_file(path)?;
        Self::from_backing(backing)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let backing = Backing::from_bytes(bytes);
        Self::from_backing(backing)
    }

    fn from_backing(backing: Backing) -> Result<Self> {
        let data = backing.as_slice();
        let file_size = data.len();
        if file_size < std::mem::size_of::<FileHeader>() {
            return Err(Error::Format("File smaller than FileHeader".into()));
        }

        // SAFETY: Checked length >= size_of::<FileHeader>(). FileHeader is packed POD.
        let mut header: FileHeader =
            unsafe { std::ptr::read_unaligned(data.as_ptr().cast::<FileHeader>()) };

        if header.magic != MINIAI_MAGIC {
            return Err(Error::Format(format!(
                "Invalid magic: 0x{:08X} (expected 0x{:08X})",
                { header.magic },
                MINIAI_MAGIC
            )));
        }
        if header.version != MINIAI_VERSION {
            return Err(Error::Format(format!(
                "Unsupported format version: {} (expected {MINIAI_VERSION})",
                { header.version }
            )));
        }

        let mut arch = ArchId::try_from(header.arch)?;
        let weight_dtype = DType::try_from(header.weight_dtype)?;
        if weight_dtype == DType::I32 {
            return Err(Error::Format(format!(
                "Invalid primary weight_dtype: {}",
                { header.weight_dtype }
            )));
        }

        let dec_layers_is_small = matches!(
            arch,
            ArchId::Whisper | ArchId::Clip | ArchId::Vit | ArchId::Lfm3
        );
        if header.vocab_size < 0
            || header.max_seq_len < 0
            || header.hidden_dim < 0
            || header.num_layers < 0
            || header.num_heads < 0
            || header.intermediate_dim < 0
            || header.num_decoder_layers < 0
            || header.num_decoder_heads < 0
            || header.vocab_size > (1 << 26)
            || header.max_seq_len > (1 << 24)
            || header.hidden_dim > (1 << 20)
            || header.intermediate_dim > (1 << 22)
            || header.num_layers > 4096
            || header.num_heads > 65536
            || (dec_layers_is_small && header.num_decoder_layers > 16384)
            || header.num_decoder_heads > 65536
            || (header.num_layers > 0 && header.hidden_dim > 0 && header.num_heads == 0)
            || (arch == ArchId::Whisper
                && header.num_decoder_layers > 0
                && header.num_decoder_heads == 0)
        {
            return Err(Error::Format("Invalid header hyperparameters".into()));
        }

        let check_bounds = |offset: u64, size: u64, label: &str| -> Result<()> {
            if size > 0 {
                let off = usize::try_from(offset)
                    .map_err(|_| Error::Format(format!("{label} offset overflow")))?;
                let sz = usize::try_from(size)
                    .map_err(|_| Error::Format(format!("{label} size overflow")))?;
                if off > file_size || sz > file_size - off {
                    return Err(Error::Format(format!("{label} bounds exceed file size")));
                }
            }
            Ok(())
        };

        check_bounds(header.vocab_offset, header.vocab_size_bytes, "vocab")?;
        check_bounds(header.mel_offset, header.mel_size_bytes, "mel")?;
        check_bounds(
            header.weights_offset,
            header.weights_size_bytes,
            "weights",
        )?;

        let num_tensors = header.num_tensors as usize;
        let table_bytes = (num_tensors as u64)
            .checked_mul(std::mem::size_of::<RawTensorEntry>() as u64)
            .ok_or_else(|| Error::Format("Tensor table size overflow".into()))?;
        check_bounds(header.tensor_table_offset, table_bytes, "tensor_table")?;

        let mut entries = Vec::with_capacity(num_tensors);
        let table_off = header.tensor_table_offset as usize;
        let entry_size = std::mem::size_of::<RawTensorEntry>();

        for i in 0..num_tensors {
            let ptr = unsafe { data.as_ptr().add(table_off + i * entry_size) };
            // SAFETY: Bounds validated above for all num_tensors entries.
            let raw: RawTensorEntry =
                unsafe { std::ptr::read_unaligned(ptr.cast::<RawTensorEntry>()) };
            let nul_pos = raw
                .name
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| Error::Format(format!("Tensor {i} name not null-terminated")))?;
            let name = std::str::from_utf8(&raw.name[..nul_pos])
                .map_err(|_| Error::Format(format!("Tensor {i} name is invalid UTF-8")))?
                .to_owned();

            if raw.ndim > 4 {
                return Err(Error::Format(format!(
                    "Tensor '{name}' invalid ndim {}",
                    { raw.ndim }
                )));
            }
            let dtype = DType::try_from(raw.dtype)?;
            let ndim = raw.ndim as usize;
            let mut numel: u64 = if ndim > 0 { 1 } else { 0 };
            for d in 0..ndim {
                let dim = raw.shape[d];
                if dim < 0 {
                    return Err(Error::Format(format!("Tensor '{name}' negative dim")));
                }
                numel = numel
                    .checked_mul(dim as u64)
                    .ok_or_else(|| Error::Format(format!("Tensor '{name}' shape overflow")))?;
            }
            let req = tensor_size_bytes(dtype, numel)
                .ok_or_else(|| Error::Format(format!("Tensor '{name}' byte size overflow")))?;
            if (req as u64) > raw.size_bytes
                || raw.offset > header.weights_size_bytes
                || raw.size_bytes > header.weights_size_bytes - raw.offset
            {
                return Err(Error::Format(format!(
                    "Tensor '{name}' bounds exceed weights section"
                )));
            }

            entries.push(TensorEntry {
                name,
                dtype,
                ndim,
                shape: raw.shape,
                offset: raw.offset,
                size_bytes: raw.size_bytes,
            });
        }

        // Build O(1) open-addressing hash table
        let mut cap = 16usize;
        let target = num_tensors.saturating_mul(2);
        while cap < target && cap < (1 << 30) {
            cap <<= 1;
        }
        let hash_mask = cap - 1;
        let mut hash_table = vec![-1i32; cap];
        for (idx, entry) in entries.iter().enumerate() {
            let mut slot = (djb2(entry.name.as_bytes()) as usize) & hash_mask;
            while hash_table[slot] != -1 {
                slot = (slot + 1) & hash_mask;
            }
            hash_table[slot] = idx as i32;
        }

        let mut mf = Self {
            backing,
            header,
            arch,
            weight_dtype,
            entries,
            hash_table,
            hash_mask,
        };

        // Auto-detect Qwen3/3.5, LFM2-MoE, or LFM3 when converted under generic LLAMA / LFM3
        if matches!(mf.arch, ArchId::Llama | ArchId::Lfm3) {
            let is_moe = [
                "layers.2.feed_forward.gate.weight",
                "model.layers.2.feed_forward.gate.weight",
                "layers.2.feed_forward.router.weight",
                "model.layers.2.feed_forward.router.weight",
                "layers.2.mlp.gate.weight",
                "layers.2.block_sparse_moe.gate.weight",
                "layers.2.feed_forward.experts.0.w1.weight",
                "layers.2.mlp.experts.0.w1.weight",
                "layers.0.feed_forward.router.weight",
                "layers.0.feed_forward.gate.weight",
            ]
            .iter()
            .any(|n| mf.tensor_entry(n).is_some());

            if is_moe {
                arch = ArchId::Lfm2Moe;
                header.arch = ArchId::Lfm2Moe as u32;
            } else if mf.arch == ArchId::Llama
                && (mf
                    .tensor_entry("model.layers.0.linear_attn.in_proj_qkv.weight")
                    .is_some()
                    || mf
                        .tensor_entry("layers.0.linear_attn.in_proj_qkv.weight")
                        .is_some())
            {
                arch = ArchId::Qwen3;
                header.arch = ArchId::Qwen3 as u32;
            } else if mf.arch == ArchId::Llama
                && (mf
                    .tensor_entry("layers.0.conv.in_proj.weight")
                    .is_some()
                    || mf
                        .tensor_entry("model.layers.0.conv.in_proj.weight")
                        .is_some()
                    || mf
                        .tensor_entry("model.layers.0.short_conv.in_proj.weight")
                        .is_some())
            {
                arch = ArchId::Lfm3;
                header.arch = ArchId::Lfm3 as u32;
            }
            mf.arch = arch;
            mf.header = header;
        }

        Ok(mf)
    }

    pub fn header(&self) -> &FileHeader {
        &self.header
    }

    pub fn arch(&self) -> ArchId {
        self.arch
    }

    pub fn weight_dtype(&self) -> DType {
        self.weight_dtype
    }

    pub fn entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    pub fn tensor_index(&self, name: &str) -> Option<usize> {
        if self.entries.is_empty() {
            return None;
        }
        let mut slot = (djb2(name.as_bytes()) as usize) & self.hash_mask;
        loop {
            let idx = self.hash_table[slot];
            if idx < 0 {
                return None;
            }
            let uidx = idx as usize;
            if self.entries[uidx].name == name {
                return Some(uidx);
            }
            slot = (slot + 1) & self.hash_mask;
        }
    }

    pub fn tensor_entry(&self, name: &str) -> Option<&TensorEntry> {
        self.tensor_index(name).map(|idx| &self.entries[idx])
    }

    pub fn tensor_by_index(&self, idx: usize) -> Option<Weight<'_>> {
        let entry = self.entries.get(idx)?;
        let base = self.header.weights_offset as usize;
        let start = base + entry.offset as usize;
        let end = start + entry.size_bytes as usize;
        Some(Weight {
            dtype: entry.dtype,
            ndim: entry.ndim,
            shape: entry.shape,
            data: &self.backing.as_slice()[start..end],
        })
    }

    pub fn tensor(&self, name: &str) -> Option<Weight<'_>> {
        let idx = self.tensor_index(name)?;
        self.tensor_by_index(idx)
    }

    pub fn require_tensor(&self, name: &str) -> Result<Weight<'_>> {
        self.tensor(name)
            .ok_or_else(|| Error::Format(format!("Missing required tensor '{name}'")))
    }

    pub fn vocab_bytes(&self) -> Option<&[u8]> {
        if self.header.vocab_size_bytes == 0 {
            return None;
        }
        let start = self.header.vocab_offset as usize;
        let end = start + self.header.vocab_size_bytes as usize;
        Some(&self.backing.as_slice()[start..end])
    }

    pub fn mel_bytes(&self) -> Option<&[u8]> {
        if self.header.mel_size_bytes == 0 {
            return None;
        }
        let start = self.header.mel_offset as usize;
        let end = start + self.header.mel_size_bytes as usize;
        Some(&self.backing.as_slice()[start..end])
    }

    pub fn split_bpe_vocab_and_merges(&self) -> Option<(&[u8], Option<&[u8]>)> {
        let buf = self.vocab_bytes()?;
        let marker = b"#MERGES\n";
        if buf.len() >= marker.len()
            && let Some(pos) = buf.windows(marker.len()).position(|w| w == marker)
        {
            return Some((&buf[..pos], Some(&buf[pos + marker.len()..])));
        }
        Some((buf, None))
    }
}
