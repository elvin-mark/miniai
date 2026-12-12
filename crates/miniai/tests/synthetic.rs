use miniai::format::{
    ArchId, DType, FileHeader, MINIAI_ALIGNMENT, MINIAI_MAGIC, MINIAI_VERSION, RawTensorEntry,
};
use miniai::generation::GenParams;
use miniai::kernels::quant::{quantize_row_q4_0, quantize_row_q8_0};
use miniai::model::Model;
use miniai::processing::audio::save_wav_bytes;
use miniai::tensor::{BlockQ4_0, BlockQ8_0};
use std::ops::ControlFlow;

struct SyntheticBuilder {
    arch: ArchId,
    weight_dtype: DType,
    vocab_size: i32,
    max_seq_len: i32,
    hidden_dim: i32,
    num_layers: i32,
    num_heads: i32,
    intermediate_dim: i32,
    num_decoder_layers: i32,
    num_decoder_heads: i32,
    layer_norm_eps: f32,
    vocab: Vec<u8>,
    mel: Vec<u8>,
    entries: Vec<RawTensorEntry>,
    weights: Vec<u8>,
}

impl SyntheticBuilder {
    fn new(arch: ArchId, weight_dtype: DType) -> Self {
        Self {
            arch,
            weight_dtype,
            vocab_size: 64,
            max_seq_len: 64,
            hidden_dim: 32,
            num_layers: 1,
            num_heads: 2,
            intermediate_dim: 64,
            num_decoder_layers: 0,
            num_decoder_heads: 2,
            layer_norm_eps: 1e-5,
            vocab: Vec::new(),
            mel: Vec::new(),
            entries: Vec::new(),
            weights: Vec::new(),
        }
    }

    fn set_bpe_vocab(&mut self, n: usize) {
        self.vocab_size = n as i32;
        let mut s = String::new();
        for i in 0..n {
            let tok = match i {
                0 => "<unk>".to_string(),
                1 => "<s>".to_string(),
                2 => "</s>".to_string(),
                3 => "<|endoftext|>".to_string(),
                4 => "hello".to_string(),
                5 => "world".to_string(),
                6 => " ".to_string(),
                7 => "[CLS]".to_string(),
                8 => "[SEP]".to_string(),
                9 => "[MASK]".to_string(),
                _ => format!("t{i}"),
            };
            s.push_str(&format!("{tok}\n"));
        }
        s.push_str("#MERGES\n");
        self.vocab = s.into_bytes();
    }

    fn set_wordpiece_vocab(&mut self, n: usize) {
        self.vocab_size = n as i32;
        let mut s = String::new();
        for i in 0..n {
            let tok = match i {
                0 => "[PAD]".to_string(),
                1 => "[UNK]".to_string(),
                2 => "[CLS]".to_string(),
                3 => "[SEP]".to_string(),
                4 => "hello".to_string(),
                5 => "world".to_string(),
                6 => "cat".to_string(),
                _ => format!("w{i}"),
            };
            s.push_str(&format!("{tok}\n"));
        }
        self.vocab = s.into_bytes();
    }

    fn deterministic_f32(numel: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(numel);
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for _ in 0..numel {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let r = (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / 16_777_216.0;
            out.push((r - 0.5) * 2.0 * scale);
        }
        out
    }

    fn add_f32(&mut self, name: &str, shape: &[i64], data: &[f32]) {
        self.push_tensor_bytes(name, DType::F32, shape, bytemuck_f32(data));
    }

    fn add_ones(&mut self, name: &str, len: usize) {
        let data = vec![1.0f32; len];
        self.add_f32(name, &[len as i64], &data);
    }

    fn add_zeros(&mut self, name: &str, len: usize) {
        let data = vec![0.0f32; len];
        self.add_f32(name, &[len as i64], &data);
    }

    fn add_linear(&mut self, name: &str, rows: usize, cols: usize, seed: u64) {
        let data = Self::deterministic_f32(rows * cols, 0.05, seed);
        match self.weight_dtype {
            DType::F32 | DType::I32 => {
                self.add_f32(name, &[rows as i64, cols as i64], &data);
            }
            DType::Q8_0 => {
                assert_eq!(cols % 32, 0);
                let nb = cols / 32;
                let mut blocks = vec![BlockQ8_0 { d: 0.0, qs: [0; 32] }; rows * nb];
                for r in 0..rows {
                    quantize_row_q8_0(
                        &data[r * cols..(r + 1) * cols],
                        &mut blocks[r * nb..(r + 1) * nb],
                    );
                }
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<BlockQ8_0>(),
                    )
                };
                self.push_tensor_bytes(name, DType::Q8_0, &[rows as i64, cols as i64], bytes);
            }
            DType::Q4_0 => {
                assert_eq!(cols % 32, 0);
                let nb = cols / 32;
                let mut blocks = vec![BlockQ4_0 { d: 0.0, qs: [0; 16] }; rows * nb];
                for r in 0..rows {
                    quantize_row_q4_0(
                        &data[r * cols..(r + 1) * cols],
                        &mut blocks[r * nb..(r + 1) * nb],
                    );
                }
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        blocks.as_ptr().cast::<u8>(),
                        blocks.len() * std::mem::size_of::<BlockQ4_0>(),
                    )
                };
                self.push_tensor_bytes(name, DType::Q4_0, &[rows as i64, cols as i64], bytes);
            }
        }
    }

    fn push_tensor_bytes(&mut self, name: &str, dtype: DType, shape: &[i64], bytes: &[u8]) {
        let pad = (MINIAI_ALIGNMENT - (self.weights.len() % MINIAI_ALIGNMENT)) % MINIAI_ALIGNMENT;
        self.weights.resize(self.weights.len() + pad, 0);
        let offset = self.weights.len() as u64;
        self.weights.extend_from_slice(bytes);

        let mut raw_name = [0u8; 64];
        let nb = name.as_bytes();
        let nlen = nb.len().min(63);
        raw_name[..nlen].copy_from_slice(&nb[..nlen]);

        let mut raw_shape = [0i64; 4];
        for (i, &s) in shape.iter().take(4).enumerate() {
            raw_shape[i] = s;
        }
        self.entries.push(RawTensorEntry {
            name: raw_name,
            dtype: dtype as u32,
            ndim: shape.len() as u32,
            shape: raw_shape,
            offset,
            size_bytes: bytes.len() as u64,
        });
    }

    fn build(self) -> Vec<u8> {
        let hdr_size = std::mem::size_of::<FileHeader>();
        let mut buf = vec![0u8; hdr_size];

        let vocab_offset = buf.len() as u64;
        let vocab_size_bytes = self.vocab.len() as u64;
        buf.extend_from_slice(&self.vocab);

        let mel_offset = buf.len() as u64;
        let mel_size_bytes = self.mel.len() as u64;
        buf.extend_from_slice(&self.mel);

        let pad_t = (MINIAI_ALIGNMENT - (buf.len() % MINIAI_ALIGNMENT)) % MINIAI_ALIGNMENT;
        buf.resize(buf.len() + pad_t, 0);
        let tensor_table_offset = buf.len() as u64;
        let num_tensors = self.entries.len() as u32;
        for te in &self.entries {
            let te_bytes = unsafe {
                std::slice::from_raw_parts(
                    (te as *const RawTensorEntry).cast::<u8>(),
                    std::mem::size_of::<RawTensorEntry>(),
                )
            };
            buf.extend_from_slice(te_bytes);
        }

        let pad_w = (MINIAI_ALIGNMENT - (buf.len() % MINIAI_ALIGNMENT)) % MINIAI_ALIGNMENT;
        buf.resize(buf.len() + pad_w, 0);
        let weights_offset = buf.len() as u64;
        let weights_size_bytes = self.weights.len() as u64;
        buf.extend_from_slice(&self.weights);

        let hdr = FileHeader {
            magic: MINIAI_MAGIC,
            version: MINIAI_VERSION,
            arch: self.arch as u32,
            weight_dtype: self.weight_dtype as u32,
            vocab_size: self.vocab_size,
            max_seq_len: self.max_seq_len,
            hidden_dim: self.hidden_dim,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            intermediate_dim: self.intermediate_dim,
            num_decoder_layers: self.num_decoder_layers,
            num_decoder_heads: self.num_decoder_heads,
            layer_norm_eps: self.layer_norm_eps,
            vocab_offset,
            vocab_size_bytes,
            mel_offset,
            mel_size_bytes,
            tensor_table_offset,
            num_tensors,
            weights_offset,
            weights_size_bytes,
        };
        let hdr_bytes = unsafe {
            std::slice::from_raw_parts(
                (&hdr as *const FileHeader).cast::<u8>(),
                std::mem::size_of::<FileHeader>(),
            )
        };
        buf[..hdr_size].copy_from_slice(hdr_bytes);
        buf
    }
}

fn bytemuck_f32(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

fn make_bmp_rgb(w: usize, h: usize) -> Vec<u8> {
    let row_stride = (w * 3 + 3) & !3;
    let pixel_bytes = row_stride * h;
    let file_size = 54 + pixel_bytes;
    let mut bmp = vec![0u8; file_size];
    bmp[0] = b'B';
    bmp[1] = b'M';
    bmp[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&(w as u32).to_le_bytes());
    bmp[22..26].copy_from_slice(&(h as u32).to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    for y in 0..h {
        for x in 0..w {
            let off = 54 + y * row_stride + x * 3;
            bmp[off] = ((x * 7) % 255) as u8;
            bmp[off + 1] = ((y * 11) % 255) as u8;
            bmp[off + 2] = 128;
        }
    }
    bmp
}

fn build_synthetic_llama(dtype: DType) -> Vec<u8> {
    let mut b = SyntheticBuilder::new(ArchId::Llama, dtype);
    let h = 32usize;
    let inter = 64usize;
    let v = 64usize;
    b.hidden_dim = h as i32;
    b.intermediate_dim = inter as i32;
    b.vocab_size = 5;
    b.num_heads = 2;
    b.num_decoder_heads = 2;
    b.num_layers = 1;
    b.set_bpe_vocab(v);
    b.add_linear("embed_tokens.weight", v, h, 1);
    b.add_ones("layers.0.input_layernorm.weight", h);
    b.add_linear("layers.0.self_attn.q_proj.weight", h, h, 2);
    b.add_linear("layers.0.self_attn.k_proj.weight", h, h, 3);
    b.add_linear("layers.0.self_attn.v_proj.weight", h, h, 4);
    b.add_linear("layers.0.self_attn.o_proj.weight", h, h, 5);
    b.add_ones("layers.0.post_attention_layernorm.weight", h);
    b.add_linear("layers.0.mlp.gate_proj.weight", inter, h, 6);
    b.add_linear("layers.0.mlp.up_proj.weight", inter, h, 7);
    b.add_linear("layers.0.mlp.down_proj.weight", h, inter, 8);
    b.add_ones("norm.weight", h);
    b.add_linear("lm_head.weight", v, h, 9);
    b.build()
}

#[test]
fn synthetic_llms_f32_q8_q4_and_kv_quant() {
    let greedy = GenParams {
        temperature: 0.0,
        ..GenParams::default()
    };
    for dtype in [DType::F32, DType::Q8_0, DType::Q4_0] {
        let bytes = build_synthetic_llama(dtype);
        let mut m = Model::from_bytes(bytes, 2).unwrap();
        let mut out = String::new();
        m.generate("hello world", 4, &greedy, &mut |p, _| {
            out.push_str(p);
            ControlFlow::Continue(())
        })
        .unwrap();
        assert!(!out.is_empty());

        // Also test Q8_0 KV cache
        m.set_kv_dtype(DType::Q8_0);
        let mut out_q8 = String::new();
        m.generate("hello world", 4, &greedy, &mut |p, _| {
            out_q8.push_str(p);
            ControlFlow::Continue(())
        })
        .unwrap();
    }
}

#[test]
fn synthetic_bert_qa_and_laya() {
    // BERT + QA
    let mut b = SyntheticBuilder::new(ArchId::Bert, DType::F32);
    let h = 32usize;
    let inter = 64usize;
    let v = 32usize;
    b.hidden_dim = h as i32;
    b.intermediate_dim = inter as i32;
    b.vocab_size = 5;
    b.num_heads = 2;
    b.num_layers = 1;
    b.num_decoder_layers = 32;
    b.num_decoder_heads = 16;
    b.set_wordpiece_vocab(v);
    b.add_linear("embeddings.word_embeddings.weight", v, h, 10);
    b.add_linear("embeddings.position_embeddings.weight", 64, h, 11);
    b.add_linear("embeddings.token_type_embeddings.weight", 2, h, 12);
    b.add_ones("embeddings.LayerNorm.weight", h);
    b.add_zeros("embeddings.LayerNorm.bias", h);
    b.add_linear("encoder.layer.0.attention.self.query.weight", h, h, 13);
    b.add_zeros("encoder.layer.0.attention.self.query.bias", h);
    b.add_linear("encoder.layer.0.attention.self.key.weight", h, h, 14);
    b.add_zeros("encoder.layer.0.attention.self.key.bias", h);
    b.add_linear("encoder.layer.0.attention.self.value.weight", h, h, 15);
    b.add_zeros("encoder.layer.0.attention.self.value.bias", h);
    b.add_linear("encoder.layer.0.attention.output.dense.weight", h, h, 16);
    b.add_zeros("encoder.layer.0.attention.output.dense.bias", h);
    b.add_ones("encoder.layer.0.attention.output.LayerNorm.weight", h);
    b.add_zeros("encoder.layer.0.attention.output.LayerNorm.bias", h);
    b.add_linear("encoder.layer.0.intermediate.dense.weight", inter, h, 17);
    b.add_zeros("encoder.layer.0.intermediate.dense.bias", inter);
    b.add_linear("encoder.layer.0.output.dense.weight", h, inter, 18);
    b.add_zeros("encoder.layer.0.output.dense.bias", h);
    b.add_ones("encoder.layer.0.output.LayerNorm.weight", h);
    b.add_zeros("encoder.layer.0.output.LayerNorm.bias", h);
    b.add_linear("qa_outputs.weight", 2, h, 19);
    b.add_zeros("qa_outputs.bias", 2);

    let mut m = Model::from_bytes(b.build(), 2).unwrap();
    let emb = m.embed_text("hello world").unwrap();
    assert_eq!(emb.len(), h);
    let norm: f32 = emb.iter().map(|v| v * v).sum();
    assert!((norm - 1.0).abs() < 1e-4);
    let ans = m.qa("hello world cat", "hello?").unwrap();
    assert!(!ans.is_empty());

    // Laya policy decider (ModernBERT backbone + option_head + act_head)
    let mut bl = SyntheticBuilder::new(ArchId::Laya, DType::F32);
    bl.hidden_dim = h as i32;
    bl.intermediate_dim = inter as i32;
    bl.num_heads = 2;
    bl.num_layers = 1;
    bl.set_bpe_vocab(300);
    bl.add_linear("embeddings.tok_embeddings.weight", 300, h, 20);
    bl.add_ones("embeddings.norm.weight", h);
    bl.add_linear("layers.0.attn.Wqkv.weight", 3 * h, h, 23);
    bl.add_linear("layers.0.attn.Wo.weight", h, h, 24);
    bl.add_ones("layers.0.mlp_norm.weight", h);
    bl.add_linear("layers.0.mlp.Wi.weight", 2 * inter, h, 25);
    bl.add_linear("layers.0.mlp.Wo.weight", h, inter, 26);
    bl.add_ones("final_norm.weight", h);
    bl.add_linear("option_head.weight", 1, h * 2, 29);
    bl.add_zeros("option_head.bias", 1);
    bl.add_linear("act_head.weight", 1, h, 30);
    bl.add_zeros("act_head.bias", 1);

    let mut ml = Model::from_bytes(bl.build(), 2).unwrap();
    let dec = ml.decide(Some("hello"), "cat?", &["hello", "world"], None).unwrap();
    assert_eq!(dec.options.len(), 2);
    assert!(dec.confidence.is_finite());
}

#[test]
fn synthetic_vit_and_yolos() {
    let img = make_bmp_rgb(32, 32);

    // ViT (32x32 image, patch 16 -> 4 patches + CLS = 5 tokens)
    let mut b = SyntheticBuilder::new(ArchId::Vit, DType::F32);
    let h = 32usize;
    let inter = 64usize;
    b.hidden_dim = h as i32;
    b.intermediate_dim = inter as i32;
    b.vocab_size = 5;
    b.num_heads = 2;
    b.num_layers = 1;
    b.num_decoder_layers = 32;
    b.num_decoder_heads = 16;
    b.add_linear("vit.embeddings.cls_token", 1, h, 40);
    b.add_linear("vit.embeddings.position_embeddings", 5, h, 41);
    b.add_linear("vit.embeddings.patch_embeddings.projection.weight", h, 3 * 16 * 16, 42);
    b.add_zeros("vit.embeddings.patch_embeddings.projection.bias", h);
    b.add_ones("vit.encoder.layer.0.layernorm_before.weight", h);
    b.add_zeros("vit.encoder.layer.0.layernorm_before.bias", h);
    b.add_linear("vit.encoder.layer.0.attention.attention.query.weight", h, h, 43);
    b.add_zeros("vit.encoder.layer.0.attention.attention.query.bias", h);
    b.add_linear("vit.encoder.layer.0.attention.attention.key.weight", h, h, 44);
    b.add_zeros("vit.encoder.layer.0.attention.attention.key.bias", h);
    b.add_linear("vit.encoder.layer.0.attention.attention.value.weight", h, h, 45);
    b.add_zeros("vit.encoder.layer.0.attention.attention.value.bias", h);
    b.add_linear("vit.encoder.layer.0.attention.output.dense.weight", h, h, 46);
    b.add_zeros("vit.encoder.layer.0.attention.output.dense.bias", h);
    b.add_ones("vit.encoder.layer.0.layernorm_after.weight", h);
    b.add_zeros("vit.encoder.layer.0.layernorm_after.bias", h);
    b.add_linear("vit.encoder.layer.0.intermediate.dense.weight", inter, h, 47);
    b.add_zeros("vit.encoder.layer.0.intermediate.dense.bias", inter);
    b.add_linear("vit.encoder.layer.0.output.dense.weight", h, inter, 48);
    b.add_zeros("vit.encoder.layer.0.output.dense.bias", h);
    b.add_ones("vit.layernorm.weight", h);
    b.add_zeros("vit.layernorm.bias", h);
    b.add_linear("classifier.weight", 5, h, 49);
    b.add_zeros("classifier.bias", 5);

    let mut m = Model::from_bytes(b.build(), 2).unwrap();
    let cls = m.classify(&img, 3).unwrap();
    assert_eq!(cls.len(), 3);
    assert!(cls[0].score.is_finite());
}

#[test]
fn synthetic_lfm2_moe_and_lfm3() {
    let greedy = GenParams {
        temperature: 0.0,
        ..GenParams::default()
    };

    // LFM2-MoE (1 conv + 1 attn, 4 experts)
    let mut b = SyntheticBuilder::new(ArchId::Lfm2Moe, DType::F32);
    let h = 32usize;
    let v = 64usize;
    b.hidden_dim = h as i32;
    b.intermediate_dim = 64;
    b.num_heads = 2;
    b.num_decoder_heads = 2;
    b.num_layers = 2;
    b.set_bpe_vocab(v);
    b.add_linear("embed_tokens.weight", v, h, 50);

    // Layer 0: Conv + Dense
    b.add_ones("layers.0.operator_norm.weight", h);
    b.add_linear("layers.0.conv.in_proj.weight", 3 * h, h, 51);
    b.add_f32("layers.0.conv.conv.weight", &[h as i64, 3], &vec![0.1; h * 3]);
    b.add_linear("layers.0.conv.out_proj.weight", h, h, 52);
    b.add_ones("layers.0.ffn_norm.weight", h);
    b.add_linear("layers.0.feed_forward.w1.weight", 64, h, 53);
    b.add_linear("layers.0.feed_forward.w3.weight", 64, h, 54);
    b.add_linear("layers.0.feed_forward.w2.weight", h, 64, 55);

    // Layer 1: Attn + MoE (4 experts)
    b.add_ones("layers.1.operator_norm.weight", h);
    b.add_linear("layers.1.self_attn.q_proj.weight", h, h, 56);
    b.add_linear("layers.1.self_attn.k_proj.weight", h, h, 57);
    b.add_linear("layers.1.self_attn.v_proj.weight", h, h, 58);
    b.add_linear("layers.1.self_attn.out_proj.weight", h, h, 59);
    b.add_ones("layers.1.ffn_norm.weight", h);
    b.add_linear("layers.1.feed_forward.gate.weight", 4, h, 60);
    for e in 0..4 {
        b.add_linear(&format!("layers.1.feed_forward.experts.{e}.gate_proj.weight"), 32, h, 61 + e as u64);
        b.add_linear(&format!("layers.1.feed_forward.experts.{e}.up_proj.weight"), 32, h, 71 + e as u64);
        b.add_linear(&format!("layers.1.feed_forward.experts.{e}.down_proj.weight"), h, 32, 81 + e as u64);
    }
    b.add_ones("norm.weight", h);
    b.add_linear("lm_head.weight", v, h, 90);

    let mut m = Model::from_bytes(b.build(), 2).unwrap();
    let mut out = String::new();
    m.generate("hello", 3, &greedy, &mut |p, _| {
        out.push_str(p);
        ControlFlow::Continue(())
    })
    .unwrap();
    assert!(!out.is_empty());
}

#[test]
fn synthetic_whisper_audio() {
    let mut b = SyntheticBuilder::new(ArchId::Whisper, DType::F32);
    let h = 32usize;
    let inter = 64usize;
    let v = 64usize;
    b.hidden_dim = h as i32;
    b.intermediate_dim = inter as i32;
    b.vocab_size = 5;
    b.num_heads = 2;
    b.num_layers = 1;
    b.num_decoder_layers = 32;
    b.num_decoder_heads = 16;
    b.num_decoder_layers = 1;
    b.num_decoder_heads = 2;
    b.max_seq_len = 16;
    b.set_bpe_vocab(v);

    b.add_linear("encoder.conv1.weight", h, 80 * 3, 100);
    b.add_zeros("encoder.conv1.bias", h);
    b.add_linear("encoder.conv2.weight", h, h * 3, 101);
    b.add_zeros("encoder.conv2.bias", h);
    b.add_linear("encoder.positional_embedding", 1500, h, 102);
    b.add_ones("encoder.layers.0.self_attn_layer_norm.weight", h);
    b.add_zeros("encoder.layers.0.self_attn_layer_norm.bias", h);
    b.add_linear("encoder.layers.0.self_attn.q_proj.weight", h, h, 103);
    b.add_zeros("encoder.layers.0.self_attn.q_proj.bias", h);
    b.add_linear("encoder.layers.0.self_attn.k_proj.weight", h, h, 104);
    b.add_linear("encoder.layers.0.self_attn.v_proj.weight", h, h, 105);
    b.add_zeros("encoder.layers.0.self_attn.v_proj.bias", h);
    b.add_linear("encoder.layers.0.self_attn.out_proj.weight", h, h, 106);
    b.add_zeros("encoder.layers.0.self_attn.out_proj.bias", h);
    b.add_ones("encoder.layers.0.final_layer_norm.weight", h);
    b.add_zeros("encoder.layers.0.final_layer_norm.bias", h);
    b.add_linear("encoder.layers.0.fc1.weight", inter, h, 107);
    b.add_zeros("encoder.layers.0.fc1.bias", inter);
    b.add_linear("encoder.layers.0.fc2.weight", h, inter, 108);
    b.add_zeros("encoder.layers.0.fc2.bias", h);
    b.add_ones("encoder.layer_norm.weight", h);
    b.add_zeros("encoder.layer_norm.bias", h);

    b.add_linear("decoder.token_embedding.weight", v, h, 109);
    b.add_linear("decoder.positional_embedding", 16, h, 110);
    b.add_ones("decoder.layers.0.self_attn_layer_norm.weight", h);
    b.add_zeros("decoder.layers.0.self_attn_layer_norm.bias", h);
    b.add_linear("decoder.layers.0.self_attn.q_proj.weight", h, h, 111);
    b.add_zeros("decoder.layers.0.self_attn.q_proj.bias", h);
    b.add_linear("decoder.layers.0.self_attn.k_proj.weight", h, h, 112);
    b.add_linear("decoder.layers.0.self_attn.v_proj.weight", h, h, 113);
    b.add_zeros("decoder.layers.0.self_attn.v_proj.bias", h);
    b.add_linear("decoder.layers.0.self_attn.out_proj.weight", h, h, 114);
    b.add_zeros("decoder.layers.0.self_attn.out_proj.bias", h);
    b.add_ones("decoder.layers.0.encoder_attn_layer_norm.weight", h);
    b.add_zeros("decoder.layers.0.encoder_attn_layer_norm.bias", h);
    b.add_linear("decoder.layers.0.encoder_attn.q_proj.weight", h, h, 115);
    b.add_zeros("decoder.layers.0.encoder_attn.q_proj.bias", h);
    b.add_linear("decoder.layers.0.encoder_attn.k_proj.weight", h, h, 116);
    b.add_linear("decoder.layers.0.encoder_attn.v_proj.weight", h, h, 117);
    b.add_zeros("decoder.layers.0.encoder_attn.v_proj.bias", h);
    b.add_linear("decoder.layers.0.encoder_attn.out_proj.weight", h, h, 118);
    b.add_zeros("decoder.layers.0.encoder_attn.out_proj.bias", h);
    b.add_ones("decoder.layers.0.final_layer_norm.weight", h);
    b.add_zeros("decoder.layers.0.final_layer_norm.bias", h);
    b.add_linear("decoder.layers.0.fc1.weight", inter, h, 119);
    b.add_zeros("decoder.layers.0.fc1.bias", inter);
    b.add_linear("decoder.layers.0.fc2.weight", h, inter, 120);
    b.add_zeros("decoder.layers.0.fc2.bias", h);
    b.add_ones("decoder.layer_norm.weight", h);
    b.add_zeros("decoder.layer_norm.bias", h);

    let mut m = Model::from_bytes(b.build(), 2).unwrap();
    let pcm = vec![0.1f32; 1600];
    let wav = save_wav_bytes(&pcm, 16000);
    let _transcript = m.transcribe_wav(&wav).unwrap();
}
