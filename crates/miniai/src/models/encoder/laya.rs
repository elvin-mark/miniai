use crate::arch::{
    ArchInfo, Architecture, Decider, Embedder, LayaDecision, LayaOptionScore, arch_info,
};
use crate::arena::Arena;
use crate::error::{Error, Result};
use crate::format::ArchId;
use crate::kernels::{attention, gelu, gemm, layernorm, softmax};
use crate::model_file::ModelFile;
use crate::models::common::{embedding_lookup, vec_add_inplace};
use crate::models::encoder::modernbert::ModernBertModel;
use crate::processing::tokenizer::TextTokenizer;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

const MAX_LAYA_TOKENS: usize = 512;
const MAX_HEAD_TOKENS: usize = 192;

pub struct LayaModel {
    backbone: ModernBertModel,
    pool: Arc<ThreadPool>,
    arena: Arena,
    hidden_dim: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
}

fn resolve_laya_weight<'a>(file: &'a ModelFile, name: &str) -> Option<Weight<'a>> {
    file.tensor(name)
        .or_else(|| file.tensor(&format!("model.{name}")))
}

fn resolve_laya_f32<'a>(file: &'a ModelFile, name: &str) -> Result<Option<&'a [f32]>> {
    match resolve_laya_weight(file, name) {
        Some(w) => Ok(Some(w.as_f32()?)),
        None => Ok(None),
    }
}

fn get_temperature(qtype: usize, num_options: usize) -> f32 {
    match qtype {
        0 => {
            if num_options <= 2 {
                1.906_356
            } else if num_options <= 5 {
                1.760_152
            } else if num_options <= 10 {
                1.000_016
            } else {
                0.100_583
            }
        }
        1 => 1.251_430,
        _ => 1.983_400,
    }
}

impl LayaModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let hidden_dim = if hdr.hidden_dim > 0 {
            hdr.hidden_dim as usize
        } else {
            1024
        };
        let num_heads = (hidden_dim / 64).max(1);
        let head_dim = hidden_dim / num_heads;
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-5
        };

        let backbone = ModernBertModel::load(file, Arc::clone(&pool))?;
        let arena = Arena::new(64 * 1024 * 1024)?;

        Ok(Self {
            backbone,
            pool,
            arena,
            hidden_dim,
            num_heads,
            head_dim,
            eps,
        })
    }
}

impl Architecture for LayaModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Laya)
    }

    fn file(&self) -> &ModelFile {
        self.backbone.file()
    }

    fn tokenizer(&self) -> Option<Arc<dyn TextTokenizer>> {
        self.backbone.tokenizer()
    }

    fn embedder(&mut self) -> Option<&mut dyn Embedder> {
        Some(&mut self.backbone)
    }

    fn decider(&mut self) -> Option<&mut dyn Decider> {
        Some(self)
    }
}

impl Decider for LayaModel {
    fn decide(
        &mut self,
        state: Option<&str>,
        question: &str,
        options: &[&str],
        descriptions: Option<&[&str]>,
    ) -> Result<LayaDecision> {
        let num_options = options.len();
        if !(2..=32).contains(&num_options) {
            return Err(Error::InvalidInput("Laya requires 2..=32 options".into()));
        }
        let tok = self
            .backbone
            .tokenizer()
            .ok_or_else(|| Error::Format("Missing BPE tokenizer".into()))?;

        let mut qtype = 0usize;
        if num_options == 2 {
            let o0 = options[0].to_ascii_lowercase();
            let o1 = options[1].to_ascii_lowercase();
            if (o0 == "false" || o0 == "no") && (o1 == "true" || o1 == "yes") {
                qtype = 2;
            }
        }

        let cls_id = tok.token_to_id("[CLS]").unwrap_or(50281);
        let sep_id = tok.token_to_id("[SEP]").unwrap_or(50282);
        let mask_id = tok.token_to_id("[MASK]").unwrap_or(50284);

        let ins = if question.is_empty() {
            "Which option is correct?"
        } else {
            question
        };
        let qtype_name = match qtype {
            1 => "score",
            2 => "noul",
            _ => "choice",
        };
        let head_str = format!("{qtype_name} question: {ins}");
        let head_tokens = tok.encode(&head_str, false);

        let mut opt_tokens: Vec<Vec<u32>> = Vec::with_capacity(num_options);
        let mut total_opt_len = 0usize;
        for (i, opt) in options.iter().enumerate() {
            let opt_str = if let Some(descs) = descriptions
                && let Some(d) = descs.get(i)
                && !d.is_empty()
            {
                format!(" {opt}: {d}")
            } else {
                format!(" {opt}")
            };
            let mut tids = tok.encode(&opt_str, false);
            tids.truncate(48);
            total_opt_len += 1 + tids.len();
            opt_tokens.push(tids);
        }

        if total_opt_len + 16 > MAX_HEAD_TOKENS {
            let per = ((MAX_HEAD_TOKENS - 16) / num_options).max(4);
            total_opt_len = 0;
            for ot in &mut opt_tokens {
                ot.truncate(per);
                total_opt_len += 1 + ot.len();
            }
        }
        let max_head_allow = MAX_HEAD_TOKENS.saturating_sub(total_opt_len).max(8);

        let mut tokens = Vec::with_capacity(MAX_LAYA_TOKENS);
        let mut marker_pos = Vec::with_capacity(num_options);
        tokens.push(cls_id);
        for &id in head_tokens.iter().take(max_head_allow) {
            if tokens.len() >= MAX_LAYA_TOKENS - 1 {
                break;
            }
            tokens.push(id);
        }
        tokens.push(sep_id);

        for ot in &opt_tokens {
            if tokens.len() >= MAX_LAYA_TOKENS - 2 {
                break;
            }
            marker_pos.push(tokens.len());
            tokens.push(mask_id);
            for &id in ot {
                if tokens.len() >= MAX_LAYA_TOKENS - 2 {
                    break;
                }
                tokens.push(id);
            }
        }
        tokens.push(sep_id);

        if let Some(st) = state
            && !st.is_empty()
        {
            let room = MAX_LAYA_TOKENS.saturating_sub(tokens.len() + 1);
            if room > 0 {
                for id in tok.encode(st, false).into_iter().take(room) {
                    tokens.push(id);
                }
            }
        }
        tokens.push(sep_id);

        let seq_len = tokens.len();
        let h_dim = self.hidden_dim;
        let mut h = vec![0.0f32; seq_len * h_dim];
        self.backbone.forward(&tokens, Some(&mut h), None)?;

        self.arena.reset();
        let inter = 4 * h_dim;
        let attn_scale = 1.0 / (self.head_dim as f32).sqrt();
        let pool = Some(self.pool.as_ref());

        let file = self.backbone.file();
        if let Some(type_emb_w) = resolve_laya_weight(file, "type_emb.weight") {
            let mut type_row = vec![0.0f32; h_dim];
            embedding_lookup(&mut type_row, &[qtype as u32], type_emb_w, h_dim);
            for s in 0..seq_len {
                vec_add_inplace(&mut h[s * h_dim..(s + 1) * h_dim], &type_row);
            }
        }

        let total_floats = seq_len * h_dim * 11
            + seq_len * 3 * h_dim
            + self.num_heads * seq_len * seq_len
            + seq_len * inter
            + h_dim * 2
            + (h_dim + 4)
            + 256;
        let buf = self.arena.alloc_f32(total_floats)?;
        let (norm_x, rest) = buf.split_at_mut(seq_len * h_dim);
        let (qkv, rest) = rest.split_at_mut(seq_len * 3 * h_dim);
        let (q, rest) = rest.split_at_mut(seq_len * h_dim);
        let (k, rest) = rest.split_at_mut(seq_len * h_dim);
        let (v, rest) = rest.split_at_mut(seq_len * h_dim);
        let (q_trans, rest) = rest.split_at_mut(seq_len * h_dim);
        let (k_trans, rest) = rest.split_at_mut(seq_len * h_dim);
        let (v_trans, rest) = rest.split_at_mut(seq_len * h_dim);
        let (attn_out_trans, rest) = rest.split_at_mut(seq_len * h_dim);
        let (attn_out, rest) = rest.split_at_mut(seq_len * h_dim);
        let (attn_proj, rest) = rest.split_at_mut(seq_len * h_dim);
        let (mlp_out, rest) = rest.split_at_mut(seq_len * h_dim);
        let (scores, rest) = rest.split_at_mut(self.num_heads * seq_len * seq_len);
        let (mlp_act, rest) = rest.split_at_mut(seq_len * inter);
        let (marker_norm, rest) = rest.split_at_mut(h_dim);
        let (marker_mid, rest) = rest.split_at_mut(h_dim);
        let (act_input, act0_out) = rest.split_at_mut(h_dim + 4);

        for l in 0..2 {
            if let Some(n1_w) = resolve_laya_f32(file, &format!("head.layers.{l}.norm1.weight"))? {
                let n1_b = resolve_laya_f32(file, &format!("head.layers.{l}.norm1.bias"))?;
                layernorm(norm_x, &h, Some(n1_w), n1_b, seq_len, h_dim, self.eps);
            } else {
                norm_x.copy_from_slice(&h);
            }

            if let Some(in_w) = resolve_laya_weight(file, &format!("head.layers.{l}.self_attn.in_proj_weight")) {
                let in_b = resolve_laya_f32(file, &format!("head.layers.{l}.self_attn.in_proj_bias"))?;
                gemm(qkv, norm_x, in_w, in_b, seq_len, 3 * h_dim, h_dim, pool);
                for s in 0..seq_len {
                    let row = &qkv[s * 3 * h_dim..(s + 1) * 3 * h_dim];
                    q[s * h_dim..(s + 1) * h_dim].copy_from_slice(&row[..h_dim]);
                    k[s * h_dim..(s + 1) * h_dim].copy_from_slice(&row[h_dim..2 * h_dim]);
                    v[s * h_dim..(s + 1) * h_dim].copy_from_slice(&row[2 * h_dim..3 * h_dim]);
                }
            } else {
                q.fill(0.0);
                k.fill(0.0);
                v.fill(0.0);
            }

            for s in 0..seq_len {
                for nh in 0..self.num_heads {
                    let src = (s * self.num_heads + nh) * self.head_dim;
                    let dst = (nh * seq_len + s) * self.head_dim;
                    q_trans[dst..dst + self.head_dim].copy_from_slice(&q[src..src + self.head_dim]);
                    k_trans[dst..dst + self.head_dim].copy_from_slice(&k[src..src + self.head_dim]);
                    v_trans[dst..dst + self.head_dim].copy_from_slice(&v[src..src + self.head_dim]);
                }
            }

            attention(
                attn_out_trans,
                Some(scores),
                q_trans,
                k_trans,
                v_trans,
                1,
                self.num_heads,
                seq_len,
                seq_len,
                self.head_dim,
                attn_scale,
                false,
                None,
                pool,
            );

            for nh in 0..self.num_heads {
                for s in 0..seq_len {
                    let src = (nh * seq_len + s) * self.head_dim;
                    let dst = (s * self.num_heads + nh) * self.head_dim;
                    attn_out[dst..dst + self.head_dim]
                        .copy_from_slice(&attn_out_trans[src..src + self.head_dim]);
                }
            }

            if let Some(ow) = resolve_laya_weight(file, &format!("head.layers.{l}.self_attn.out_proj.weight")) {
                let ob = resolve_laya_f32(file, &format!("head.layers.{l}.self_attn.out_proj.bias"))?;
                gemm(attn_proj, attn_out, ow, ob, seq_len, h_dim, h_dim, pool);
                vec_add_inplace(&mut h, attn_proj);
            }

            if let Some(n2_w) = resolve_laya_f32(file, &format!("head.layers.{l}.norm2.weight"))? {
                let n2_b = resolve_laya_f32(file, &format!("head.layers.{l}.norm2.bias"))?;
                layernorm(norm_x, &h, Some(n2_w), n2_b, seq_len, h_dim, self.eps);
            } else {
                norm_x.copy_from_slice(&h);
            }

            if let Some(l1_w) = resolve_laya_weight(file, &format!("head.layers.{l}.linear1.weight")) {
                let l1_b = resolve_laya_f32(file, &format!("head.layers.{l}.linear1.bias"))?;
                gemm(mlp_act, norm_x, l1_w, l1_b, seq_len, inter, h_dim, pool);
                for v_act in mlp_act.iter_mut() {
                    if *v_act < 0.0 {
                        *v_act = 0.0;
                    }
                }
            }
            if let Some(l2_w) = resolve_laya_weight(file, &format!("head.layers.{l}.linear2.weight")) {
                let l2_b = resolve_laya_f32(file, &format!("head.layers.{l}.linear2.bias"))?;
                gemm(mlp_out, mlp_act, l2_w, l2_b, seq_len, h_dim, inter, pool);
                vec_add_inplace(&mut h, mlp_out);
            }
        }

        let sc0_w = resolve_laya_f32(file, "scorer.0.weight")?;
        let sc0_b = resolve_laya_f32(file, "scorer.0.bias")?;
        let sc1_w = resolve_laya_weight(file, "scorer.1.weight");
        let sc1_b = resolve_laya_f32(file, "scorer.1.bias")?;
        let sc3_w = resolve_laya_weight(file, "scorer.3.weight");
        let sc3_b = resolve_laya_f32(file, "scorer.3.bias")?;

        let mut uncal_logits = vec![0.0f32; marker_pos.len()];
        for (i, &mpos) in marker_pos.iter().enumerate() {
            let mvec = &h[mpos * h_dim..(mpos + 1) * h_dim];
            if sc0_w.is_some() {
                layernorm(marker_norm, mvec, sc0_w, sc0_b, 1, h_dim, self.eps);
            } else {
                marker_norm.copy_from_slice(mvec);
            }
            if let Some(w1) = sc1_w {
                gemm(marker_mid, marker_norm, w1, sc1_b, 1, h_dim, h_dim, pool);
                gelu(marker_mid);
            } else {
                marker_mid.copy_from_slice(marker_norm);
            }
            if let Some(w3) = sc3_w {
                let mut logit = [0.0f32; 1];
                gemm(&mut logit, marker_mid, w3, sc3_b, 1, 1, h_dim, pool);
                uncal_logits[i] = logit[0];
            }
        }

        let mut uncal_probs = uncal_logits.clone();
        softmax(&mut uncal_probs, 1, num_options);

        let mut max1 = -1.0f32;
        let mut max2 = -1.0f32;
        for &p in &uncal_probs {
            if p > max1 {
                max2 = max1;
                max1 = p;
            } else if p > max2 {
                max2 = p;
            }
        }
        let k_val = (num_options.max(2)) as f32;
        let ent: f32 = uncal_probs
            .iter()
            .map(|&p| {
                let pc = p.max(1e-9);
                -pc * pc.ln()
            })
            .sum::<f32>()
            / k_val.ln();

        act_input[..h_dim].copy_from_slice(&h[..h_dim]);
        act_input[h_dim] = max1;
        act_input[h_dim + 1] = max1 - max2;
        act_input[h_dim + 2] = ent;
        act_input[h_dim + 3] = k_val / 255.0;

        let mut act_prob = 1.0f32;
        let mut esc_prob = 0.0f32;
        if let (Some(a0w), Some(a2w)) = (
            resolve_laya_weight(file, "act_head.0.weight"),
            resolve_laya_weight(file, "act_head.2.weight"),
        ) {
            let a0b = resolve_laya_f32(file, "act_head.0.bias")?;
            let a2b = resolve_laya_f32(file, "act_head.2.bias")?;
            gemm(act0_out, act_input, a0w, a0b, 1, 256, h_dim + 4, pool);
            gelu(act0_out);
            let mut act_logits = [0.0f32; 2];
            gemm(&mut act_logits, act0_out, a2w, a2b, 1, 2, 256, pool);
            softmax(&mut act_logits, 1, 2);
            act_prob = act_logits[0];
            esc_prob = act_logits[1];
        }

        let temp = get_temperature(qtype, num_options);
        let cal_logits: Vec<f32> = uncal_logits.iter().map(|&x| x / temp).collect();
        let mut cal_probs = cal_logits.clone();
        softmax(&mut cal_probs, 1, num_options);

        let cal_ent: f32 = cal_probs
            .iter()
            .map(|&p| {
                let pc = p.max(1e-12);
                -pc * pc.ln()
            })
            .sum();
        let conf = if num_options > 1 {
            (1.0 - cal_ent / (num_options as f32).ln()).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let mut best_idx = 0usize;
        let mut best_prob = cal_probs[0];
        for (i, &p) in cal_probs.iter().enumerate().skip(1) {
            if p > best_prob {
                best_prob = p;
                best_idx = i;
            }
        }

        let opt_scores = options
            .iter()
            .enumerate()
            .map(|(i, lbl)| LayaOptionScore {
                label: (*lbl).to_owned(),
                probability: cal_probs[i],
                logit: cal_logits[i],
            })
            .collect();

        Ok(LayaDecision {
            best_option_idx: best_idx,
            best_label: options[best_idx].to_owned(),
            confidence: conf,
            act_score: act_prob,
            should_escalate: esc_prob > 0.5,
            options: opt_scores,
        })
    }
}
