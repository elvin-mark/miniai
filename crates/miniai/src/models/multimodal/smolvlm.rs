use crate::arch::{ArchInfo, Architecture, Generator, TokenCallback, VlmGenerator, arch_info};
use crate::error::{Error, Result};
use crate::format::{ArchId, DType};
use crate::generation::GenParams;
use crate::kernels::sampling::sample_token_ex;
use crate::kernels::{attention, gelu, gemm, layernorm};
use crate::model_file::ModelFile;
use crate::models::common::{embedding_lookup, resolve_weight, vec_add_inplace};
use crate::models::llm::llama::LlamaModel;
use crate::processing::image::{decode_image, resize_normalize_planar};
use crate::processing::tokenizer::TextTokenizer;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::ops::ControlFlow;
use std::sync::Arc;

pub struct SmolVlmModel {
    llama: LlamaModel,
    pool: Arc<ThreadPool>,
}

fn sv_weight<'a>(file: &'a ModelFile, names: &[&str]) -> Option<Weight<'a>> {
    for n in names {
        if let Some(w) = file.tensor(n) {
            return Some(w);
        }
    }
    None
}

fn sv_f32<'a>(file: &'a ModelFile, names: &[&str]) -> Option<&'a [f32]> {
    sv_weight(file, names).and_then(|w| w.as_f32().ok())
}

impl SmolVlmModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let llama = LlamaModel::load(file, Arc::clone(&pool))?;
        Ok(Self { llama, pool })
    }

    pub fn encode_image(&self, image_bytes: &[u8]) -> Result<(Vec<f32>, usize)> {
        let file = self.llama.file();
        let pool = Some(self.pool.as_ref());

        let patch_w = sv_weight(
            file,
            &[
                "vision_model.embeddings.patch_embedding.weight",
                "patch_embeddings.projection.weight",
                "model.vision_model.embeddings.patch_embedding.weight",
            ],
        )
        .ok_or_else(|| Error::Format("Missing SmolVLM patch_embedding.weight".into()))?;
        let patch_b = sv_f32(
            file,
            &[
                "vision_model.embeddings.patch_embedding.bias",
                "patch_embeddings.projection.bias",
                "model.vision_model.embeddings.patch_embedding.bias",
            ],
        );
        let vision_dim = patch_w.shape[0] as usize;
        let patch_dim = patch_w.shape[1] as usize;
        let patch_size = ((patch_dim / 3) as f32).sqrt().round().max(1.0) as usize;

        let pos_emb = sv_f32(
            file,
            &[
                "vision_model.embeddings.position_embedding.weight",
                "model.vision_model.embeddings.position_embedding.weight",
            ],
        );
        let num_patches = sv_weight(
            file,
            &[
                "vision_model.embeddings.position_embedding.weight",
                "model.vision_model.embeddings.position_embedding.weight",
            ],
        )
        .map_or(1024, |w| w.shape[0] as usize);
        let grid_size = (num_patches as f32).sqrt().round().max(1.0) as usize;
        if grid_size * grid_size != num_patches {
            return Err(Error::Format(format!(
                "Non-square SmolVLM num_patches={num_patches}"
            )));
        }
        let img_size = grid_size * patch_size;

        let img = decode_image(image_bytes)?;
        let mut planar = vec![0.0f32; 3 * img_size * img_size];
        resize_normalize_planar(
            &img,
            &mut planar,
            img_size,
            img_size,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        );

        let mut patch_matrix = vec![0.0f32; num_patches * patch_dim];
        let mut patch_row = 0usize;
        for py in (0..img_size).step_by(patch_size) {
            for px in (0..img_size).step_by(patch_size) {
                let dst = &mut patch_matrix[patch_row * patch_dim..(patch_row + 1) * patch_dim];
                let mut idx = 0usize;
                for c in 0..3 {
                    let plane = &planar[c * img_size * img_size..];
                    for y in 0..patch_size {
                        let src_off = (py + y) * img_size + px;
                        dst[idx..idx + patch_size]
                            .copy_from_slice(&plane[src_off..src_off + patch_size]);
                        idx += patch_size;
                    }
                }
                patch_row += 1;
            }
        }

        let mut h_cur = vec![0.0f32; num_patches * vision_dim];
        gemm(
            &mut h_cur,
            &patch_matrix,
            patch_w,
            patch_b,
            num_patches,
            vision_dim,
            patch_dim,
            pool,
        );
        if let Some(pe) = pos_emb {
            vec_add_inplace(&mut h_cur, &pe[..num_patches * vision_dim]);
        }

        let mut head_dim = 64usize;
        let mut num_heads = vision_dim / head_dim;
        if num_heads == 0 {
            num_heads = 1;
            head_dim = vision_dim;
        }
        let attn_scale = 1.0 / (head_dim as f32).sqrt();
        let eps = if file.header().layer_norm_eps > 0.0 {
            file.header().layer_norm_eps
        } else {
            1e-6
        };

        let vision_mlp_dim = sv_weight(
            file,
            &[
                "vision_model.encoder.layers.0.mlp.fc1.weight",
                "model.vision_model.encoder.layers.0.mlp.fc1.weight",
            ],
        )
        .map_or(4 * vision_dim, |w| w.shape[0] as usize);

        let mut h_norm = vec![0.0f32; num_patches * vision_dim];
        let mut q = vec![0.0f32; num_patches * vision_dim];
        let mut k = vec![0.0f32; num_patches * vision_dim];
        let mut v = vec![0.0f32; num_patches * vision_dim];
        let mut q_trans = vec![0.0f32; num_patches * vision_dim];
        let mut k_trans = vec![0.0f32; num_patches * vision_dim];
        let mut v_trans = vec![0.0f32; num_patches * vision_dim];
        let mut attn_out_trans = vec![0.0f32; num_patches * vision_dim];
        let mut attn_out = vec![0.0f32; num_patches * vision_dim];
        let mut scores = vec![0.0f32; num_heads * num_patches * num_patches];
        let mut mlp_act = vec![0.0f32; num_patches * vision_mlp_dim];
        let mut mlp_out = vec![0.0f32; num_patches * vision_dim];

        let mut l = 0usize;
        while let Some(ln1_w) = sv_f32(
            file,
            &[
                &format!("vision_model.encoder.layers.{l}.layer_norm1.weight"),
                &format!("model.vision_model.encoder.layers.{l}.layer_norm1.weight"),
            ],
        ) {
            let ln1_b = sv_f32(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.layer_norm1.bias"),
                    &format!("model.vision_model.encoder.layers.{l}.layer_norm1.bias"),
                ],
            );
            layernorm(
                &mut h_norm,
                &h_cur,
                Some(ln1_w),
                ln1_b,
                num_patches,
                vision_dim,
                eps,
            );

            let qw = sv_weight(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.self_attn.q_proj.weight"),
                    &format!("model.vision_model.encoder.layers.{l}.self_attn.q_proj.weight"),
                ],
            )
            .ok_or_else(|| Error::Format(format!("Missing vision layer {l} q_proj")))?;
            let kw = sv_weight(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.self_attn.k_proj.weight"),
                    &format!("model.vision_model.encoder.layers.{l}.self_attn.k_proj.weight"),
                ],
            )
            .ok_or_else(|| Error::Format(format!("Missing vision layer {l} k_proj")))?;
            let vw = sv_weight(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.self_attn.v_proj.weight"),
                    &format!("model.vision_model.encoder.layers.{l}.self_attn.v_proj.weight"),
                ],
            )
            .ok_or_else(|| Error::Format(format!("Missing vision layer {l} v_proj")))?;
            let qb = sv_f32(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.self_attn.q_proj.bias"),
                    &format!("model.vision_model.encoder.layers.{l}.self_attn.q_proj.bias"),
                ],
            );
            let kb = sv_f32(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.self_attn.k_proj.bias"),
                    &format!("model.vision_model.encoder.layers.{l}.self_attn.k_proj.bias"),
                ],
            );
            let vb = sv_f32(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.self_attn.v_proj.bias"),
                    &format!("model.vision_model.encoder.layers.{l}.self_attn.v_proj.bias"),
                ],
            );

            gemm(&mut q, &h_norm, qw, qb, num_patches, vision_dim, vision_dim, pool);
            gemm(&mut k, &h_norm, kw, kb, num_patches, vision_dim, vision_dim, pool);
            gemm(&mut v, &h_norm, vw, vb, num_patches, vision_dim, vision_dim, pool);

            for s in 0..num_patches {
                for hd in 0..num_heads {
                    let src = (s * num_heads + hd) * head_dim;
                    let dst = (hd * num_patches + s) * head_dim;
                    q_trans[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
                    k_trans[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
                    v_trans[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
                }
            }

            attention(
                &mut attn_out_trans,
                Some(&mut scores),
                &q_trans,
                &k_trans,
                &v_trans,
                1,
                num_heads,
                num_patches,
                num_patches,
                head_dim,
                attn_scale,
                false,
                None,
                pool,
            );

            for hd in 0..num_heads {
                for s in 0..num_patches {
                    let src = (hd * num_patches + s) * head_dim;
                    let dst = (s * num_heads + hd) * head_dim;
                    attn_out[dst..dst + head_dim]
                        .copy_from_slice(&attn_out_trans[src..src + head_dim]);
                }
            }

            let ow = sv_weight(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.self_attn.out_proj.weight"),
                    &format!("model.vision_model.encoder.layers.{l}.self_attn.out_proj.weight"),
                ],
            )
            .ok_or_else(|| Error::Format(format!("Missing vision layer {l} out_proj")))?;
            let ob = sv_f32(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.self_attn.out_proj.bias"),
                    &format!("model.vision_model.encoder.layers.{l}.self_attn.out_proj.bias"),
                ],
            );
            gemm(&mut h_norm, &attn_out, ow, ob, num_patches, vision_dim, vision_dim, pool);
            vec_add_inplace(&mut h_cur, &h_norm);

            let ln2_w = sv_f32(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.layer_norm2.weight"),
                    &format!("model.vision_model.encoder.layers.{l}.layer_norm2.weight"),
                ],
            );
            let ln2_b = sv_f32(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.layer_norm2.bias"),
                    &format!("model.vision_model.encoder.layers.{l}.layer_norm2.bias"),
                ],
            );
            layernorm(&mut h_norm, &h_cur, ln2_w, ln2_b, num_patches, vision_dim, eps);

            let fc1_w = sv_weight(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.mlp.fc1.weight"),
                    &format!("model.vision_model.encoder.layers.{l}.mlp.fc1.weight"),
                ],
            )
            .ok_or_else(|| Error::Format(format!("Missing vision layer {l} fc1")))?;
            let fc1_b = sv_f32(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.mlp.fc1.bias"),
                    &format!("model.vision_model.encoder.layers.{l}.mlp.fc1.bias"),
                ],
            );
            gemm(
                &mut mlp_act,
                &h_norm,
                fc1_w,
                fc1_b,
                num_patches,
                vision_mlp_dim,
                vision_dim,
                pool,
            );
            gelu(&mut mlp_act);

            let fc2_w = sv_weight(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.mlp.fc2.weight"),
                    &format!("model.vision_model.encoder.layers.{l}.mlp.fc2.weight"),
                ],
            )
            .ok_or_else(|| Error::Format(format!("Missing vision layer {l} fc2")))?;
            let fc2_b = sv_f32(
                file,
                &[
                    &format!("vision_model.encoder.layers.{l}.mlp.fc2.bias"),
                    &format!("model.vision_model.encoder.layers.{l}.mlp.fc2.bias"),
                ],
            );
            gemm(
                &mut mlp_out,
                &mlp_act,
                fc2_w,
                fc2_b,
                num_patches,
                vision_dim,
                vision_mlp_dim,
                pool,
            );
            vec_add_inplace(&mut h_cur, &mlp_out);

            l += 1;
        }

        if let Some(post_w) = sv_f32(
            file,
            &[
                "vision_model.post_layernorm.weight",
                "model.vision_model.post_layernorm.weight",
            ],
        ) {
            let post_b = sv_f32(
                file,
                &[
                    "vision_model.post_layernorm.bias",
                    "model.vision_model.post_layernorm.bias",
                ],
            );
            let mut normed = vec![0.0f32; num_patches * vision_dim];
            layernorm(&mut normed, &h_cur, Some(post_w), post_b, num_patches, vision_dim, eps);
            h_cur = normed;
        }

        let proj_w = sv_weight(
            file,
            &[
                "connector.modality_projection.proj.weight",
                "connector.modality_projection.weight",
                "model.connector.modality_projection.weight",
                "multi_modal_projector.linear_1.weight",
            ],
        );
        let proj_b = sv_f32(
            file,
            &[
                "connector.modality_projection.proj.bias",
                "connector.modality_projection.bias",
                "model.connector.modality_projection.bias",
                "multi_modal_projector.linear_1.bias",
            ],
        );

        let mut scale_factor = 4usize;
        if let Some(pw) = proj_w
            && pw.shape[1] > 0
            && vision_dim > 0
        {
            let factor = ((pw.shape[1] as usize / vision_dim) as f32).sqrt().round() as usize;
            if factor > 0 {
                scale_factor = factor;
            }
        }

        let out_grid_h = grid_size / scale_factor;
        let out_grid_w = grid_size / scale_factor;
        let num_visual = out_grid_h * out_grid_w;
        let shuffled_dim = scale_factor * scale_factor * vision_dim;
        let mut shuffled = vec![0.0f32; num_visual * shuffled_dim];

        for by in 0..out_grid_h {
            for bx in 0..out_grid_w {
                let block_idx = by * out_grid_w + bx;
                let dst = &mut shuffled[block_idx * shuffled_dim..(block_idx + 1) * shuffled_dim];
                let mut off = 0usize;
                for dy in 0..scale_factor {
                    for dx in 0..scale_factor {
                        let py = by * scale_factor + dy;
                        let px = bx * scale_factor + dx;
                        let patch_idx = py * grid_size + px;
                        dst[off..off + vision_dim].copy_from_slice(
                            &h_cur[patch_idx * vision_dim..(patch_idx + 1) * vision_dim],
                        );
                        off += vision_dim;
                    }
                }
            }
        }

        let text_h = self.llama.hidden_dim();
        let mut out_tokens = vec![0.0f32; num_visual * text_h];
        if let Some(pw) = proj_w {
            gemm(
                &mut out_tokens,
                &shuffled,
                pw,
                proj_b,
                num_visual,
                text_h,
                shuffled_dim,
                pool,
            );
        } else {
            let copy_dim = shuffled_dim.min(text_h);
            for i in 0..num_visual {
                out_tokens[i * text_h..i * text_h + copy_dim]
                    .copy_from_slice(&shuffled[i * shuffled_dim..i * shuffled_dim + copy_dim]);
            }
        }

        Ok((out_tokens, num_visual))
    }
}

impl VlmGenerator for SmolVlmModel {
    fn generate_vlm(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        max_tokens: usize,
        params: &GenParams,
        cb: TokenCallback<'_>,
    ) -> Result<()> {
        self.llama.reset();
        let (visual_tokens, num_visual) = self.encode_image(image_bytes)?;
        let h = self.llama.hidden_dim();

        let tok = self
            .llama
            .tokenizer()
            .ok_or_else(|| Error::Format("Missing SmolVLM tokenizer".into()))?;
        let formatted_prompt = if prompt.contains("<|im_start|>") {
            prompt.to_string()
        } else if prompt.contains("<image>") {
            format!("<|im_start|>User:{prompt}<end_of_utterance>\nAssistant:")
        } else {
            format!(
                "<|im_start|>User:<fake_token_around_image><global-img><image><fake_token_around_image>{prompt}<end_of_utterance>\nAssistant:"
            )
        };
        let prompt_tokens = tok.encode(&formatted_prompt, false);
        if prompt_tokens.is_empty() {
            return Err(Error::InvalidInput("Empty prompt".into()));
        }

        let img_tok_id = tok
            .token_to_id("<image>")
            .or_else(|| tok.token_to_id("<|image|>"));
        let placeholder_pos = img_tok_id.and_then(|id| prompt_tokens.iter().position(|&t| t == id));

        let wte = resolve_weight(self.llama.file(), "embed_tokens.weight")
            .or_else(|| resolve_weight(self.llama.file(), "wte.weight"))
            .ok_or_else(|| Error::Format("Missing embed_tokens.weight".into()))?;

        let max_seq = self.llama.max_seq_len();
        let total_len = if placeholder_pos.is_some() {
            (prompt_tokens.len() - 1 + num_visual).min(max_seq)
        } else {
            (num_visual + prompt_tokens.len()).min(max_seq)
        };

        let mut combined = vec![0.0f32; total_len * h];
        let mut dst = 0usize;
        if let Some(pos) = placeholder_pos {
            for &t in prompt_tokens[..pos].iter() {
                if dst >= total_len {
                    break;
                }
                embedding_lookup(&mut combined[dst * h..(dst + 1) * h], &[t], wte, h);
                dst += 1;
            }
            for i in 0..num_visual {
                if dst >= total_len {
                    break;
                }
                combined[dst * h..(dst + 1) * h]
                    .copy_from_slice(&visual_tokens[i * h..(i + 1) * h]);
                dst += 1;
            }
            for &t in prompt_tokens[pos + 1..].iter() {
                if dst >= total_len {
                    break;
                }
                embedding_lookup(&mut combined[dst * h..(dst + 1) * h], &[t], wte, h);
                dst += 1;
            }
        } else {
            for i in 0..num_visual {
                if dst >= total_len {
                    break;
                }
                combined[dst * h..(dst + 1) * h]
                    .copy_from_slice(&visual_tokens[i * h..(i + 1) * h]);
                dst += 1;
            }
            for &t in prompt_tokens.iter() {
                if dst >= total_len {
                    break;
                }
                embedding_lookup(&mut combined[dst * h..(dst + 1) * h], &[t], wte, h);
                dst += 1;
            }
        }

        let vocab_size = self.llama.vocab_size();
        let mut logits = vec![0.0f32; vocab_size];
        self.llama.prefill_embeddings(&combined, 0, &mut logits)?;

        let eos = tok
            .token_to_id("<end_of_utterance>")
            .or_else(|| tok.token_to_id("<|im_end|>"))
            .or_else(|| tok.token_to_id("</s>"))
            .or_else(|| tok.token_to_id("<|endoftext|>"));
        for cur_pos in (total_len..).take(max_tokens) {
            if cur_pos >= max_seq {
                break;
            }
            let next_id = sample_token_ex(
                &mut logits,
                params.temperature,
                params.top_p,
                params.top_k,
                params.min_p,
            );
            if Some(next_id) == eos {
                break;
            }
            let piece = tok.decode_piece(next_id);
            if let ControlFlow::Break(()) = cb(&piece, next_id) {
                break;
            }
            self.llama.step(next_id, cur_pos, &mut logits)?;
        }
        Ok(())
    }
}

impl Architecture for SmolVlmModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::SmolVlm)
    }

    fn file(&self) -> &ModelFile {
        self.llama.file()
    }

    fn tokenizer(&self) -> Option<Arc<dyn TextTokenizer>> {
        self.llama.tokenizer()
    }

    fn generator(&mut self) -> Option<&mut dyn Generator> {
        Some(&mut self.llama)
    }

    fn vlm(&mut self) -> Option<&mut dyn VlmGenerator> {
        Some(self)
    }

    fn set_kv_dtype(&mut self, dtype: DType) {
        self.llama.set_kv_dtype(dtype);
    }

    fn kv_dtype(&self) -> DType {
        self.llama.kv_dtype()
    }
}
