"""Per-architecture tensor name normalization for Hugging Face -> .miniai conversion."""

from miniai_format import (
    ARCH_BERT,
    ARCH_CLIP,
    ARCH_EMBEDDINGGEMMA,
    ARCH_GEMMA4,
    ARCH_GPT2,
    ARCH_HUNYUAN,
    ARCH_KOKORO,
    ARCH_LAYA,
    ARCH_LFM2_MOE,
    ARCH_LFM3,
    ARCH_LFM3_OMNI,
    ARCH_LLAMA,
    ARCH_MODERNBERT,
    ARCH_NANBEIGE,
    ARCH_QWEN3,
    ARCH_SMOLVLM,
    ARCH_VIT,
    ARCH_WHISPER,
    ARCH_YOLOS,
)


def normalize_tensor_name(name: str, arch: int) -> str:
    """Maps vendor/framework tensor names to normalized MiniAI tensor names."""
    if arch == ARCH_QWEN3 and (name.startswith("model.visual.") or name.startswith("mtp.")):
        return None

    if arch == ARCH_VIT:
        name = name.replace("vit.layers.", "vit.encoder.layer.")
        name = name.replace(".attention.q_proj.", ".attention.attention.query.")
        name = name.replace(".attention.k_proj.", ".attention.attention.key.")
        name = name.replace(".attention.v_proj.", ".attention.attention.value.")
        name = name.replace(".attention.o_proj.", ".attention.output.dense.")
        name = name.replace(".mlp.fc1.", ".intermediate.dense.")
        name = name.replace(".mlp.fc2.", ".output.dense.")

    if arch == ARCH_MODERNBERT:
        if name.startswith("model."):
            name = name[6:]

    if arch == ARCH_LAYA:
        if name.startswith("encoder."):
            name = name[8:]

    if arch == ARCH_LFM3_OMNI:
        if name.startswith("model.language_model."):
            name = name.replace("model.language_model.", "")
        elif name.startswith("model.vision_tower."):
            name = name.replace("model.vision_tower.", "vision.")
        elif name.startswith("model.multi_modal_projector."):
            name = name.replace("model.multi_modal_projector.", "projector.")
        elif name.startswith("model.audio_encoder."):
            name = name.replace("model.audio_encoder.", "audio.")
        elif name.startswith("model.audio_projector."):
            name = name.replace("model.audio_projector.", "audio_proj.")
        elif name.startswith("model.depth_decoder."):
            name = name.replace("model.depth_decoder.", "depth.")
        elif name.startswith("model.codebook_embedding."):
            name = name.replace("model.codebook_embedding.", "codebook_emb.")
        name = name.replace("short_conv.", "conv.")
        name = name.replace("feed_forward.", "mlp.")
        name = name.replace("self_attn.out_proj.", "self_attn.o_proj.")
        name = name.replace("self_attn.q_layernorm.", "self_attn.q_norm.")
        name = name.replace("self_attn.k_layernorm.", "self_attn.k_norm.")
        if name == "vision.embedding_norm.weight":
            name = "vision.norm.weight"
        if name == "audio.lfm.embedding_norm.weight":
            name = "audio.norm.weight"

    if arch in [ARCH_LFM3, ARCH_LFM2_MOE]:
        if name.startswith("model.language_model.lm_head."):
            name = "lm_head.weight"
        elif name.startswith("model.language_model."):
            name = name.replace("model.language_model.", "model.")
        if name.startswith("model."):
            name = name[6:]
        name = name.replace("short_conv.", "conv.")
        name = name.replace("feed_forward.", "mlp.")
        if name == "embedding_norm.weight":
            name = "norm.weight"

    if arch in [ARCH_SMOLVLM, ARCH_EMBEDDINGGEMMA, ARCH_LLAMA, ARCH_QWEN3]:
        if name.startswith("model.language_model.lm_head."):
            name = "lm_head.weight"
        elif name.startswith("model.language_model."):
            name = name.replace("model.language_model.", "model.")
        elif name.startswith("model.text_model."):
            name = name.replace("model.text_model.", "model.")
        elif name.startswith("language_model.model."):
            name = name.replace("language_model.", "")
        elif name.startswith("language_model.lm_head."):
            name = "lm_head.weight"
        elif name.startswith("language_model."):
            name = name.replace("language_model.", "")
        elif name.startswith("model.vision_model."):
            name = name[6:]
        elif name.startswith("model.connector."):
            name = name[6:]

    if arch == ARCH_HUNYUAN:
        name = name.replace("self_attn.query_layernorm.", "self_attn.q_norm.")
        name = name.replace("self_attn.key_layernorm.", "self_attn.k_norm.")

    return name

