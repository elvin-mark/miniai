"""Architecture graph and Mermaid diagram generation for .miniai models."""

from inspector.analysis import format_bytes, format_params
from inspector.cli_report import TermColor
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


class GraphReportMixin:
    def generate_mermaid_graph(self) -> str:
        """Generate GitHub-compatible Mermaid flowchart syntax for the model architecture."""
        hdr = self.header
        arch = hdr["arch"]
        h = hdr["hidden_dim"]
        l = hdr["num_layers"]
        q = hdr["num_heads"]
        v = hdr["vocab_size"]
        inter = hdr["intermediate_dim"]

        if arch in (3, 8):  # LLaMA / SmolVLM
            kv = hdr.get("kv_heads", q)
            gqa_str = f"RoPE GQA ({q}Q, {kv}KV heads)"
            return f"""flowchart TD
    In["Input Token IDs [SeqLen]"] --> Emb["Embedding: {v:,} vocab ➔ {h} dim"]
    Emb --> L0["Transformer Backbone: {l}x Layers"]
    subgraph Layer["Transformer Block (Repeated {l}x)"]
        direction TB
        B_In["Input x"] --> RMS1["RMSNorm"]
        RMS1 --> Attn["{gqa_str}"]
        Attn -.-> KV["KV Cache"]
        B_In --> Add1["(+) Residual"]
        Attn --> Add1
        Add1 --> RMS2["RMSNorm"]
        RMS2 --> MLP["SwiGLU MLP ({h} ➔ {inter} ➔ {h})"]
        Add1 --> Add2["(+) Residual"]
        MLP --> Add2
    end
    L0 --> Layer
    Layer --> FinalNorm["Final RMSNorm"]
    FinalNorm --> Head["LM Head Projection: {h} ➔ {v:,}"]
    Head --> Out["Token Logits [SeqLen, {v:,}]"]"""

        elif arch == 1:  # GPT-2
            return f"""flowchart TD
    In["Input Token IDs [SeqLen]"] --> Emb["BPE Token + Pos Embeddings ➔ {h} dim"]
    Emb --> L0["Causal Transformer: {l}x Layers"]
    subgraph Layer["GPT-2 Block (Repeated {l}x)"]
        direction TB
        B_In["Input x"] --> LN1["LayerNorm 1"]
        LN1 --> Attn["Causal Multi-Head Attention ({q} heads)"]
        Attn -.-> KV["KV Cache"]
        B_In --> Add1["(+) Residual"]
        Attn --> Add1
        Add1 --> LN2["LayerNorm 2"]
        LN2 --> MLP["Conv1D MLP ({h} ➔ {inter} ➔ {h})"]
        Add1 --> Add2["(+) Residual"]
        MLP --> Add2
    end
    L0 --> Layer
    Layer --> FinalLN["Final LayerNorm"]
    FinalLN --> Head["LM Head: {h} ➔ {v:,}"]
    Head --> Out["Next Token Logits"]"""

        elif arch in (0, 9):  # BERT / ModernBERT
            attn_type = "Bidirectional RoPE Attention" if arch == 9 else "WordPiece Bidirectional Attention"
            mlp_type = "GeGLU MLP" if arch == 9 else "GELU MLP"
            return f"""flowchart TD
    In["Token IDs + Segments"] --> Emb["Embeddings: {v:,} ➔ {h} dim"]
    Emb --> L0["Encoder Stack: {l}x Layers"]
    subgraph Layer["Encoder Layer (Repeated {l}x)"]
        direction TB
        B_In["Input x"] --> LN1["Pre/Post LayerNorm"]
        LN1 --> Attn["{attn_type} ({q} heads)"]
        B_In --> Add1["(+) Residual"]
        Attn --> Add1
        Add1 --> LN2["LayerNorm"]
        LN2 --> MLP["{mlp_type} ({h} ➔ {inter} ➔ {h})"]
        Add1 --> Add2["(+) Residual"]
        MLP --> Add2
    end
    L0 --> Layer
    Layer --> Head["Pooler / Classifier Head"]
    Head --> Out["Contextual Embeddings / Class Logits"]"""

        elif arch == 2:  # Whisper
            dec_l = hdr["num_decoder_layers"]
            dec_h = hdr["num_decoder_heads"]
            return f"""flowchart TD
    Audio["Audio PCM (16 kHz)"] --> Mel["80-Channel Log-Mel Spectrogram"]
    Mel --> Stem["Conv1D Stem (2x Strided)"]
    Stem --> Enc["Audio Encoder: {l}x Layers"]
    Enc --> Cross["Audio Cross-Attention Memory"]
    
    Tokens["Prompt / Decoded Tokens"] --> TextEmb["BPE Text + Pos Embeddings"]
    TextEmb --> Dec["Decoder: {dec_l}x Layers"]
    subgraph DecBlock["Decoder Block (Repeated {dec_l}x)"]
        direction TB
        D_In["Decoder Input"] --> S_Attn["Causal Self-Attention ({dec_h} heads)"]
        S_Attn -.-> KV["Self-Attn KV Cache"]
        D_In --> Add1["(+) Residual"]
        S_Attn --> Add1
        Add1 --> C_Attn["Audio Cross-Attention"]
        Add1 --> Add2["(+) Residual"]
        C_Attn --> Add2
        Add2 --> MLP["GELU MLP ({h} ➔ {inter} ➔ {h})"]
        Add2 --> Add3["(+) Residual"]
        MLP --> Add3
    end
    Dec --> DecBlock
    Cross -.-> C_Attn
    DecBlock --> OutHead["Vocab Projection Head: {h} ➔ {v:,}"]
    OutHead --> Out["Transcript Token Logits"]"""

        elif arch in (4, 6):  # YOLOS / ViT
            is_yolos = (arch == 4)
            task_str = "Bounding Box MLP + Class MLPs" if is_yolos else "1000-Class ImageNet Head"
            return f"""flowchart TD
    Img["Input Image [3, H, W]"] --> Patch["Patch Embedding: 16x16 Conv2D ➔ {h} dim"]
    Patch --> Cat["Concatenate [CLS Token] + Patches"]
    Cat --> Backbone["ViT Transformer Stack: {l}x Layers ({q} heads)"]
    Backbone --> Head["{task_str}"]
    Head --> Out["Output Predictions"]"""

        elif arch == 7:  # CLIP
            return f"""flowchart TD
    Img["Input Image [3, 224, 224]"] --> ViT["Vision ViT Encoder ({l} layers)"]
    ViT --> V_Proj["Visual Projection Head"]
    V_Proj --> V_Norm["L2 Normalization"]
    
    Txt["Input Text Tokens [77]"] --> TextT["Text Causal Transformer"]
    TextT --> T_Proj["Text Projection Head"]
    T_Proj --> T_Norm["L2 Normalization"]
    
    V_Norm --> Sim["Cosine Similarity Matrix"]
    T_Norm --> Sim
    Sim --> Logits["Zero-Shot Classification Logits"]"""

        elif arch == 5:  # Kokoro
            return f"""flowchart TD
    Text["Text Phonemes"] --> ALBERT["ALBERT Context Encoder"]
    ALBERT --> Prosody["Style Predictor (BiLSTM + Prosody)"]
    Style["Voice Pack (af_bella, etc.)"] --> Prosody
    Prosody --> Diffusion["StyleTTS 2 Generator"]
    Diffusion --> ISTFT["ISTFTNet Vocoder (ConvTranspose)"]
    ISTFT --> Audio["Synthesized Audio PCM (24 kHz)"]"""

        else:
            return f"""flowchart TD
    In["Input Sequence"] --> Emb["Embedding Layer: {v:,} ➔ {h}"]
    Emb --> Layers["Transformer Stack: {l} Layers ({q} heads)"]
    Layers --> Head["Output Head: {h} ➔ {v:,}"]
    Head --> Out["Predictions"]"""

    def print_architecture_graph(self):
        """Print ASCII layer flowchart, parameter distribution bar chart, and KV cache memory footprint."""
        c = self.c
        hdr = self.header
        arch = hdr["arch"]
        h = hdr["hidden_dim"]
        l = hdr["num_layers"]
        q = hdr["num_heads"]
        v = hdr["vocab_size"]
        inter = hdr["intermediate_dim"]

        print(c.bold("\n[6] Architecture Flowchart & Memory Footprint Graph"))

        # 1. ASCII Layer Flowchart
        print(c.bold("\n  A. Layer Topology & Data Flow:"))
        if arch in (3, 8):  # LLaMA / SmolVLM
            kv = hdr.get("kv_heads", q)
            kv_info = self.get_kv_cache_footprint()
            tok_kb = (kv_info["bytes_per_token_fp32"] / 1024.0) if kv_info.get("is_autoregressive") else 0
            lines = [
                f"    [ Input Token IDs (Sequence Length S) ]",
                f"                       │",
                f"                       ▼",
                f"    ┌────────────────────────────────────────────────────────┐",
                f"    │ Token Embeddings: [{v:,} vocab ➔ {h} hidden dim]        │",
                f"    └──────────────────┬─────────────────────────────────────┘",
                f"                       │",
                f"    ┌──────────────────┴─────────────────────────────────────┐",
                f"    │ Transformer Layers: Repeated {l}x                      │",
                f"    │                                                        │",
                f"    │   x ──┬── RMSNorm ➔ RoPE GQA ({q} Q-heads, {kv} KV-heads) ── [+]  │",
                f"    │       │                ▲                               │   │",
                f"    │       │                └─ [ KV Cache: {tok_kb:.1f} KB/token ]  │   │",
                f"    │       └────────────────────────────────────────────────┘   │",
                f"    │                                                        │",
                f"    │   x ──┬── RMSNorm ➔ SwiGLU MLP ({h} ➔ {inter} ➔ {h}) ─── [+]  │",
                f"    │       └────────────────────────────────────────────────┘   │",
                f"    └──────────────────┬─────────────────────────────────────┘",
                f"                       │",
                f"                       ▼",
                f"    [ Final RMSNorm ]",
                f"                       │",
                f"                       ▼",
                f"    [ LM Head Logits Projection: {h} ➔ {v:,} ]",
            ]
            print(c.cyan("\n".join(lines)))

        elif arch == 1:  # GPT-2
            kv_info = self.get_kv_cache_footprint()
            tok_kb = (kv_info["bytes_per_token_fp32"] / 1024.0) if kv_info.get("is_autoregressive") else 0
            lines = [
                f"    [ Input Token IDs ]",
                f"            │",
                f"            ▼",
                f"    [ BPE Token Embeddings + Learned Position Embeddings: {v:,} ➔ {h} ]",
                f"            │",
                f"    ┌───────┴────────────────────────────────────────────────┐",
                f"    │ Causal Transformer Layers: Repeated {l}x               │",
                f"    │   x ──┬── LayerNorm 1 ➔ Causal Self-Attn ({q} heads) ── [+]  │",
                f"    │       │                    ▲                           │   │",
                f"    │       │                    └─ [ KV: {tok_kb:.1f} KB/tok ]   │   │",
                f"    │       └────────────────────────────────────────────────┘   │",
                f"    │   x ──┬── LayerNorm 2 ➔ Conv1D MLP ({h} ➔ {inter} ➔ {h}) ─ [+]  │",
                f"    │       └────────────────────────────────────────────────┘   │",
                f"    └───────┬────────────────────────────────────────────────┘",
                f"            │",
                f"            ▼",
                f"    [ Final LayerNorm ] ➔ [ LM Head: {h} ➔ {v:,} ]",
            ]
            print(c.cyan("\n".join(lines)))

        elif arch == 2:  # Whisper
            dec_l = hdr["num_decoder_layers"]
            dec_h = hdr["num_decoder_heads"]
            lines = [
                f"    Audio PCM (16 kHz) ➔ [ 80-channel Log-Mel FFT ] ➔ [ Conv1D Stem (2x) ]",
                f"                               │",
                f"                               ▼",
                f"    [ Audio Encoder Stack: {l}x Layers (MHA {q} heads ➔ MLP) ]",
                f"                               │  (Fixed 1500 acoustic frames)",
                f"                               └──────────────┐",
                f"                                              ▼",
                f"    Text Tokens ➔ [ Text Embed ] ➔ [ Decoder: {dec_l}x Layers ]",
                f"                                     ├─ Causal Self-Attn ({dec_h} heads, KV Cache)",
                f"                                     ├─ Audio Cross-Attn (Acoustic Context)",
                f"                                     └─ MLP ({h} ➔ {inter} ➔ {h})",
                f"                                              │",
                f"                                              ▼",
                f"    [ Output Vocab Projection: {h} ➔ {v:,} ] ➔ [ Transcript Tokens ]",
            ]
            print(c.cyan("\n".join(lines)))

        elif arch in (4, 6):  # YOLOS / ViT
            task_str = "Bounding Box MLP + Class MLPs" if arch == 4 else "1000-Class ImageNet Head"
            lines = [
                f"    Input Image [3, H, W] ➔ [ 16x16 Conv2D Patch Projection ➔ {h} dim ]",
                f"                               │",
                f"                               ▼",
                f"    [ Concatenate CLS Token + Patches ] + [ 2D Position Embeddings ]",
                f"                               │",
                f"                               ▼",
                f"    [ ViT Transformer Stack: {l}x Layers (Self-Attn {q} heads ➔ MLP {inter}) ]",
                f"                               │",
                f"                               ▼",
                f"    [ LayerNorm ] ➔ [ {task_str} ]",
            ]
            print(c.cyan("\n".join(lines)))

        elif arch == 7:  # CLIP
            lines = [
                f"    Image [3, 224, 224] ➔ [ ViT Encoder ] ➔ [ Visual Projection ] ➔ [ L2 Norm ] ──┐",
                f"                                                                                ├── [ Cosine Sim ]",
                f"    Text Tokens [77]    ➔ [ Text Causal ] ➔ [ Text Projection   ] ➔ [ L2 Norm ] ──┘",
            ]
            print(c.cyan("\n".join(lines)))

        elif arch == 5:  # Kokoro
            lines = [
                f"    Text Phonemes ➔ [ ALBERT Context Encoder ]",
                f"                             │",
                f"                             ▼",
                f"    Voice Style Vector ──➔ [ Style Predictor (BiLSTM + Prosody) ]",
                f"                             │",
                f"                             ▼",
                f"    [ StyleTTS 2 Generator ] ➔ [ ISTFTNet Vocoder (ConvTranspose) ] ➔ [ 24 kHz Audio ]",
            ]
            print(c.cyan("\n".join(lines)))

        else:
            lines = [
                f"    [ Input Sequence ] ➔ [ Embeddings: {v:,} ➔ {h} ]",
                f"                               │",
                f"                               ▼",
                f"    [ Transformer Stack: {l}x Layers ({q} heads, MLP: {inter}) ]",
                f"                               │",
                f"                               ▼",
                f"    [ Final Norm ] ➔ [ Output Head: {h} ➔ {v:,} ]",
            ]
            print(c.cyan("\n".join(lines)))

        # 2. Parameter Distribution
        print(c.bold("\n  B. Parameter & Memory Distribution:"))
        dist = self.get_parameter_distribution()
        total_p = dist["total_parameters"]
        total_b = dist["total_bytes"]

        print(c.dim(f"    {'Functional Module':<26} {'Parameters':<14} {'Memory':<12} {'Parameter Share'}"))
        print(c.dim("    " + "─" * 74))

        def ascii_bar(pct, width=20):
            filled = int(round(pct / 100.0 * width))
            return "█" * filled + "░" * (width - filled)

        for name, g in sorted(dist["groups"].items(), key=lambda x: x[1]["params"], reverse=True):
            p_str = f"{format_params(g['params'])} ({g['params']:,})"
            b_str = format_bytes(g["bytes"])
            bar_str = ascii_bar(g["params_pct"], width=20)
            print(f"    {name:<26} {format_params(g['params']):<14} {b_str:<12} {c.green(bar_str)} {g['params_pct']:5.1f}%")

        print(c.dim("    " + "─" * 74))
        print(f"    Total Model Weights:       {format_params(total_p)} ({total_p:,}) | {format_bytes(total_b)}")

        # 3. KV Cache Footprint Calculator
        print(c.bold("\n  C. KV Cache Memory Footprint Calculator:"))
        kv_info = self.get_kv_cache_footprint()
        if not kv_info.get("is_autoregressive"):
            print(f"    • Architecture Type:  {c.cyan(kv_info['description'])}")
            print(f"    • Working Memory:     {format_bytes(kv_info['score_matrix_ram'])} (Attention score matrix at {kv_info['max_seq_len']} tokens)")
        else:
            b_fp32 = kv_info["bytes_per_token_fp32"]
            b_q8 = kv_info["bytes_per_token_q8_0"]
            print(f"    • Attention Scheme:   {c.cyan(kv_info['attention_type'])}")
            print(f"    • Head Configuration: {kv_info['query_heads']} Query Heads, {kv_info['kv_heads']} KV Heads (Dim: {kv_info['head_dim']})")
            print(f"    • Memory Per Token:   {c.bold(format_bytes(b_fp32))} (FP32) | {c.green(format_bytes(b_q8))} (Q8_0 Block-Quantized)")

            if "cross_attention_fixed_ram" in kv_info:
                print(f"    • Audio Cross-Attn:   {format_bytes(kv_info['cross_attention_fixed_ram'])} (Fixed 1500 acoustic frames)")

            print(c.dim("\n    Context Window Scaling Table:"))
            print(c.dim(f"      {'Context Length':<16} {'FP32 KV Cache':<18} {'Q8_0 KV Cache':<18} {'RAM Savings'}"))
            print(c.dim("      " + "─" * 60))
            for row in kv_info["context_table"]:
                tok_str = f"{row['tokens']:,} tokens"
                fp32_str = format_bytes(row["fp32_bytes"])
                q8_str = format_bytes(row["q8_bytes"])
                ratio = row["fp32_bytes"] / max(1, row["q8_bytes"])
                savings = (1.0 - (row["q8_bytes"] / max(1, row["fp32_bytes"]))) * 100.0
                print(f"      {tok_str:<16} {fp32_str:<18} {c.green(q8_str):<26} {savings:.1f}% ({ratio:.1f}x)")
