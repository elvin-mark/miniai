use crate::arch::{Generator, TokenCallback};
use crate::error::{Error, Result};
use crate::kernels::sampling::{apply_penalties, sample_token_ex};
use crate::processing::tokenizer::TextTokenizer;
use std::ops::ControlFlow;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ReasoningEffort {
    Default = 0,
    None = 1,
    Low = 2,
    Medium = 3,
    High = 4,
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub temperature: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repeat_last_n: usize,
    pub reasoning_effort: ReasoningEffort,
    pub max_reasoning_tokens: i32,
    pub top_k: usize,
    pub min_p: f32,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_last_n: 64,
            reasoning_effort: ReasoningEffort::Default,
            max_reasoning_tokens: 0,
            top_k: 0,
            min_p: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

pub struct GenerationState {
    pub cached_tokens: Vec<u32>,
    pub gen_tokens: Vec<u32>,
    pub logits: Vec<f32>,
}

impl GenerationState {
    pub fn new() -> Self {
        Self {
            cached_tokens: Vec::new(),
            gen_tokens: Vec::new(),
            logits: Vec::new(),
        }
    }
}

impl Default for GenerationState {
    fn default() -> Self {
        Self::new()
    }
}

pub fn generate_autoregressive(
    generator: &mut dyn Generator,
    tok: &dyn TextTokenizer,
    state: &mut GenerationState,
    prompt: &str,
    max_new_tokens: usize,
    params: &GenParams,
    extra_eos: &[u32],
    callback: TokenCallback<'_>,
) -> Result<GenStats> {
    if max_new_tokens == 0 {
        return Ok(GenStats::default());
    }

    let vocab_size = generator.vocab_size().max(1);
    let max_seq_len = generator.max_seq_len().max(64);
    if state.logits.len() != vocab_size {
        state.logits.resize(vocab_size, 0.0);
    }

    let mut prompt_tokens = tok.encode(prompt, false);
    if prompt_tokens.is_empty() {
        prompt_tokens.push(1);
    }
    if prompt_tokens.len() > max_seq_len {
        prompt_tokens.truncate(max_seq_len);
    }
    let prompt_len = prompt_tokens.len();

    // Prefix cache matching
    let mut prefix_match = 0usize;
    let can_reuse = !state.cached_tokens.is_empty()
        && generator.has_kv_cache()
        && generator.kv_current_pos() >= state.cached_tokens.len();
    if can_reuse {
        let max_check = state.cached_tokens.len().min(prompt_len);
        while prefix_match < max_check
            && state.cached_tokens[prefix_match] == prompt_tokens[prefix_match]
        {
            prefix_match += 1;
        }
        // Leave at least 1 token to prefill so logits are populated for the next token
        if prefix_match == prompt_len && prefix_match > 0 {
            prefix_match -= 1;
        }
    }

    if prefix_match > 0 && generator.has_linear_state() {
        let prev_cached = state.cached_tokens.len();
        if prefix_match == prev_cached && prefix_match < prompt_len {
            // Exact append
        } else if let Some(ckpt_pos) = generator.restore_linear_state()
            && prefix_match >= ckpt_pos
        {
            prefix_match = ckpt_pos.min(prompt_len.saturating_sub(1));
        } else {
            prefix_match = 0;
        }
    }

    if prefix_match == 0 {
        generator.reset();
    }

    state.gen_tokens.clear();
    state.gen_tokens.extend_from_slice(&prompt_tokens);

    let t_prefill_start = Instant::now();
    if prompt_len > prefix_match {
        generator.prefill(
            &prompt_tokens[prefix_match..prompt_len],
            prefix_match,
            &mut state.logits,
        )?;
    }
    let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1000.0;

    if generator.has_linear_state() {
        generator.checkpoint_linear_state(prompt_len);
    }

    // Collect EOS token IDs
    let mut eos_ids: Vec<u32> = Vec::with_capacity(12 + extra_eos.len());
    for name in [
        "<|endoftext|>",
        "<|im_end|>",
        "<|end|>",
        "<|eot_id|>",
        "<eos>",
        "</s>",
        "<end_of_turn>",
        "<|turn|>",
        "<turn|>",
        "<｜hy_place▁holder▁no▁2｜>",
        "<｜hy_end▁of▁sentence｜>",
    ] {
        if let Some(id) = tok.token_to_id(name)
            && !eos_ids.contains(&id)
        {
            eos_ids.push(id);
        }
    }
    for &id in extra_eos {
        if !eos_ids.contains(&id) {
            eos_ids.push(id);
        }
    }
    for &id in generator.extra_eos() {
        if !eos_ids.contains(&id) {
            eos_ids.push(id);
        }
    }

    let mut generated = 0usize;
    let mut pending_bytes: Vec<u8> = Vec::new();
    let t_decode_start = Instant::now();

    for (pos, _step) in (prompt_len..).zip(0..max_new_tokens) {
        if pos >= max_seq_len {
            break;
        }

        apply_penalties(
            &mut state.logits,
            &state.gen_tokens,
            params.repeat_last_n,
            params.repeat_penalty,
            params.frequency_penalty,
            params.presence_penalty,
        );

        let next_token = sample_token_ex(
            &mut state.logits,
            params.temperature,
            params.top_p,
            params.top_k,
            params.min_p,
        );

        if eos_ids.contains(&next_token) {
            break;
        }

        state.gen_tokens.push(next_token);
        generated += 1;

        let piece_str = tok.id_to_token(next_token).unwrap_or("");
        let decoded = if !piece_str.is_empty() {
            tok.decode_piece(next_token)
        } else {
            String::new()
        };

        if !decoded.is_empty() {
            pending_bytes.extend_from_slice(decoded.as_bytes());
            if let Ok(valid) = std::str::from_utf8(&pending_bytes) {
                let s = valid.to_owned();
                pending_bytes.clear();
                if matches!(callback(&s, next_token), ControlFlow::Break(())) {
                    break;
                }
            }
        } else if !piece_str.is_empty() && piece_str.starts_with('<') && piece_str.ends_with('>') {
            // Skip emitting special token text, just like C
        }

        if generated >= max_new_tokens || pos + 1 >= max_seq_len {
            break;
        }

        generator
            .step(next_token, pos, &mut state.logits)
            .map_err(|e| Error::InvalidInput(format!("Decode step failed at pos {pos}: {e}")))?;
    }

    if !pending_bytes.is_empty() {
        let s = String::from_utf8_lossy(&pending_bytes).into_owned();
        let _ = callback(&s, 0);
    }

    state.cached_tokens.clear();
    state.cached_tokens.extend_from_slice(&state.gen_tokens);

    let decode_ms = t_decode_start.elapsed().as_secs_f64() * 1000.0;
    Ok(GenStats {
        prompt_tokens: prompt_len,
        generated_tokens: generated,
        prefill_ms,
        decode_ms,
    })
}

/// Format `(role, content)` chat turns into a model-specific prompt string.
pub fn format_chat_messages(
    arch: crate::format::ArchId,
    tokenizer: Option<&dyn TextTokenizer>,
    messages: &[(&str, &str)],
) -> String {
    let is_hunyuan = arch == crate::format::ArchId::Hunyuan
        || tokenizer.is_some_and(|t| t.token_to_id("<｜hy_User｜>").is_some());
    let has_chatml = !is_hunyuan
        && tokenizer.is_some_and(|t| t.token_to_id("<|im_start|>").is_some());
    let has_llama3 = !is_hunyuan
        && !has_chatml
        && tokenizer.is_some_and(|t| t.token_to_id("<|start_header_id|>").is_some());
    let has_gemma_turn = !is_hunyuan
        && !has_chatml
        && !has_llama3
        && tokenizer.is_some_and(|t| t.token_to_id("<|turn>").is_some());

    let mut prompt = String::new();
    if is_hunyuan {
        prompt.push_str("<｜hy_begin▁of▁sentence｜>");
    } else if has_gemma_turn {
        prompt.push_str("<bos>");
    }

    for &(role, content) in messages {
        if is_hunyuan {
            if role == "system" {
                prompt.push_str(content);
                prompt.push_str("<｜hy_place▁holder▁no▁3｜>");
            } else if role == "assistant" {
                prompt.push_str("<｜hy_Assistant｜>");
                prompt.push_str(content);
                prompt.push_str("<｜hy_place▁holder▁no▁2｜>");
            } else {
                prompt.push_str("<｜hy_User｜>");
                prompt.push_str(content);
            }
        } else if has_chatml {
            prompt.push_str("<|im_start|>");
            prompt.push_str(role);
            prompt.push('\n');
            prompt.push_str(content);
            prompt.push_str("<|im_end|>\n");
        } else if has_llama3 {
            prompt.push_str("<|start_header_id|>");
            prompt.push_str(role);
            prompt.push_str("<|end_header_id|>\n\n");
            prompt.push_str(content);
            prompt.push_str("<|eot_id|>");
        } else if has_gemma_turn {
            let mapped_role = if role == "assistant" { "model" } else { role };
            prompt.push_str("<|turn>");
            prompt.push_str(mapped_role);
            prompt.push('\n');
            prompt.push_str(content);
            prompt.push_str("<turn|>\n");
        } else {
            prompt.push_str(role);
            prompt.push_str(": ");
            prompt.push_str(content);
            prompt.push('\n');
        }
    }

    if is_hunyuan {
        prompt.push_str("<｜hy_Assistant｜>");
    } else if has_chatml {
        prompt.push_str("<|im_start|>assistant\n");
    } else if has_llama3 {
        prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else if has_gemma_turn {
        prompt.push_str("<|turn>model\n");
    } else {
        prompt.push_str("assistant: ");
    }
    prompt
}

/// Format a standard translation instruction prompt.
pub fn format_translation_instruction(
    text: &str,
    target_lang: &str,
    source_lang: Option<&str>,
) -> String {
    if let Some(src) = source_lang.filter(|s| !s.is_empty()) {
        format!(
            "Translate the following {src} segment into {target_lang}, without additional explanation.\n\n{text}"
        )
    } else {
        format!(
            "Translate the following segment into {target_lang}, without additional explanation.\n\n{text}"
        )
    }
}
