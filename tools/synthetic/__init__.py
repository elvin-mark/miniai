"""Synthetic .miniai model generator registry."""

from miniai_format import DTYPE_Q4_0, DTYPE_Q8_0
from synthetic.audio import gen_synthetic_kokoro, gen_synthetic_whisper
from synthetic.encoder import gen_synthetic_bert, gen_synthetic_laya, gen_synthetic_modernbert
from synthetic.llm import (
    gen_synthetic_gpt2,
    gen_synthetic_lfm2_moe,
    gen_synthetic_lfm3,
    gen_synthetic_llama,
    gen_synthetic_nanbeige,
    gen_synthetic_qwen3,
)
from synthetic.multimodal import (
    gen_synthetic_embeddinggemma,
    gen_synthetic_gemma4,
    gen_synthetic_lfm3_omni,
    gen_synthetic_smolvlm,
)
from synthetic.vision import gen_synthetic_clip, gen_synthetic_vit, gen_synthetic_yolos

GENERATORS = {
    "bert": ("synthetic_bert_f32.miniai", gen_synthetic_bert),
    "modernbert": ("synthetic_modernbert_f32.miniai", gen_synthetic_modernbert),
    "llama": ("synthetic_llama_f32.miniai", gen_synthetic_llama),
    "llama_q8_0": ("synthetic_llama_q8_0.miniai", lambda p: gen_synthetic_llama(p, DTYPE_Q8_0)),
    "llama_q4_0": ("synthetic_llama_q4_0.miniai", lambda p: gen_synthetic_llama(p, DTYPE_Q4_0)),
    "gpt2": ("synthetic_gpt2_f32.miniai", gen_synthetic_gpt2),
    "whisper": ("synthetic_whisper_f32.miniai", gen_synthetic_whisper),
    "vit": ("synthetic_vit_f32.miniai", gen_synthetic_vit),
    "yolos": ("synthetic_yolos_f32.miniai", gen_synthetic_yolos),
    "clip": ("synthetic_clip_f32.miniai", gen_synthetic_clip),
    "smolvlm": ("synthetic_smolvlm_f32.miniai", gen_synthetic_smolvlm),
    "kokoro": ("synthetic_kokoro_f32.miniai", gen_synthetic_kokoro),
    "laya": ("synthetic_laya_f32.miniai", gen_synthetic_laya),
    "embeddinggemma": ("synthetic_embeddinggemma_f32.miniai", gen_synthetic_embeddinggemma),
    "qwen3": ("synthetic_qwen3_f32.miniai", gen_synthetic_qwen3),
    "lfm3": ("synthetic_lfm3_f32.miniai", gen_synthetic_lfm3),
    "lfm2_moe": ("synthetic_lfm2_moe_f32.miniai", gen_synthetic_lfm2_moe),
    "nanbeige": ("synthetic_nanbeige_f32.miniai", gen_synthetic_nanbeige),
    "lfm3_omni": ("synthetic_lfm3_omni_f32.miniai", gen_synthetic_lfm3_omni),
    "gemma4": ("synthetic_gemma4_f32.miniai", gen_synthetic_gemma4),
}
