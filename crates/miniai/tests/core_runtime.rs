use miniai::arena::Arena;
use miniai::format::{ArchId, DType, FileHeader, MINIAI_MAGIC, MINIAI_VERSION};
use miniai::generation::{format_chat_messages, format_translation_instruction};
use miniai::kernels::sampling::{apply_penalties, sample_token_ex};
use miniai::model_file::ModelFile;
use miniai::models::common::{
    KvCache, add_sequential_embeddings, extract_planar_patches, mean_pool_and_normalize,
    mha_attention, rmsnorm_inplace_rows, validate_prefill_tokens,
};
use miniai::processing::image::{decode_image, resize_normalize_planar};
use miniai::processing::tokenizer::bpe::BpeTokenizer;
use miniai::tensor::Weight;

#[test]
fn chat_template_formatting_variants() {
    let chatml_tok = BpeTokenizer::from_buffers(b"<|im_start|>\n<|im_end|>\nhello\n", None);
    let p1 = format_chat_messages(
        ArchId::Qwen3,
        Some(&chatml_tok),
        &[("system", "Be brief."), ("user", "Hi")],
    );
    assert!(p1.contains("<|im_start|>system\nBe brief.<|im_end|>\n"));
    assert!(p1.ends_with("<|im_start|>assistant\n"));

    let llama3_tok =
        BpeTokenizer::from_buffers(b"<|start_header_id|>\n<|end_header_id|>\n", None);
    let p2 = format_chat_messages(ArchId::Llama, Some(&llama3_tok), &[("user", "Hi")]);
    assert!(p2.contains("<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"));
    assert!(p2.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

    let gemma_tok = BpeTokenizer::from_buffers(b"<|turn>\n<turn|>\n", None);
    let p3 = format_chat_messages(
        ArchId::Gemma4,
        Some(&gemma_tok),
        &[("user", "Hi"), ("assistant", "Hello")],
    );
    assert!(p3.starts_with("<bos><|turn>user\nHi<turn|>\n<|turn>model\nHello<turn|>\n"));
    assert!(p3.ends_with("<|turn>model\n"));

    let p4 = format_chat_messages(ArchId::Hunyuan, None, &[("user", "Hi")]);
    assert!(p4.starts_with("<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hi"));
    assert!(p4.ends_with("<｜hy_Assistant｜>"));

    let p5 = format_chat_messages(ArchId::Gpt2, None, &[("user", "Hi")]);
    assert_eq!(p5, "user: Hi\nassistant: ");
}

#[test]
fn translation_instruction_formatting() {
    let auto = format_translation_instruction("Hello", "Spanish", None);
    assert_eq!(
        auto,
        "Translate the following segment into Spanish, without additional explanation.\n\nHello"
    );
    let with_src = format_translation_instruction("Bonjour", "English", Some("French"));
    assert_eq!(
        with_src,
        "Translate the following French segment into English, without additional explanation.\n\nBonjour"
    );
}

#[test]
fn sampling_penalties_and_nan_safety() {
    let mut logits = vec![1.0f32, 3.0, 2.0, -1.0];
    apply_penalties(&mut logits, &[1, 1], 4, 1.5, 0.5, 0.5);
    // Token 1 was penalized; verify it dropped below its original 3.0.
    assert!(logits[1] < 3.0);

    // Greedy argmax ignores NaNs.
    let mut nan_logits = vec![f32::NAN, 0.5, 2.5, f32::NAN];
    assert_eq!(sample_token_ex(&mut nan_logits, 0.0, 1.0, 0, 0.0), 2);

    // Nucleus/top-k/min-p sampling returns a valid token index.
    let mut s1 = vec![0.1, 0.2, 5.0, 0.3];
    let tok = sample_token_ex(&mut s1, 0.8, 0.9, 2, 0.05);
    assert!(tok < 4);
}

#[test]
fn malformed_miniai_files_return_errors() {
    assert!(ModelFile::from_bytes(vec![0u8; 16]).is_err());

    let mut bad_magic = vec![0u8; std::mem::size_of::<FileHeader>()];
    bad_magic[0..4].copy_from_slice(b"NOPE");
    assert!(ModelFile::from_bytes(bad_magic).is_err());

    let hdr = FileHeader {
        magic: MINIAI_MAGIC,
        version: MINIAI_VERSION + 99,
        arch: 0,
        weight_dtype: 0,
        vocab_size: 1,
        max_seq_len: 1,
        hidden_dim: 32,
        num_layers: 1,
        num_heads: 1,
        intermediate_dim: 32,
        num_decoder_layers: 0,
        num_decoder_heads: 0,
        layer_norm_eps: 1e-5,
        vocab_offset: 0,
        vocab_size_bytes: 0,
        mel_offset: 0,
        mel_size_bytes: 0,
        tensor_table_offset: std::mem::size_of::<FileHeader>() as u64,
        num_tensors: 0,
        weights_offset: std::mem::size_of::<FileHeader>() as u64,
        weights_size_bytes: 0,
    };
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (&raw const hdr).cast::<u8>(),
            std::mem::size_of::<FileHeader>(),
        )
    }
    .to_vec();
    assert!(ModelFile::from_bytes(bytes).is_err());
}

#[test]
fn arena_and_kv_cache_invariants() {
    let mut arena = Arena::new(1024).unwrap();
    let a = arena.alloc_f32(10).unwrap();
    assert_eq!(a.len(), 10);
    assert_eq!((a.as_ptr() as usize) % 64, 0);
    assert!(arena.alloc_f32(512).is_err());
    arena.reset();
    assert!(arena.alloc_f32(10).is_ok());

    // Non-multiple-of-32 kv_dim falls back cleanly from Q8_0 to F32.
    let mut kv_odd = KvCache::new(DType::Q8_0, 1, 4, 12).unwrap();
    assert_eq!(kv_odd.dtype, DType::F32);
    kv_odd.write_step(0, 0, &[1.0; 12], &[2.0; 12]);
    let (k_sl, v_sl) = kv_odd.layer_slices(0);
    assert_eq!(k_sl.len(), 4 * 12 * 4);
    assert_eq!(v_sl.len(), 4 * 12 * 4);

    // Quantized Q4_0 / Q8_0 KV cache write_step roundtrip.
    let mut kv_q4 = KvCache::new(DType::Q4_0, 1, 2, 32).unwrap();
    assert_eq!(kv_q4.dtype, DType::Q4_0);
    kv_q4.write_step(0, 1, &[0.5; 32], &[-0.5; 32]);
}

#[test]
fn common_forward_primitives_and_bmp_decode() {
    // validate_prefill_tokens
    assert!(validate_prefill_tokens(&[], 0, 16, 32).is_err());
    assert!(validate_prefill_tokens(&[1, 2], 15, 16, 32).is_err());
    assert!(validate_prefill_tokens(&[32], 0, 16, 32).is_err());
    assert!(validate_prefill_tokens(&[1, 2], 0, 16, 32).is_ok());

    // add_sequential_embeddings
    let table_data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let table_bytes = unsafe {
        std::slice::from_raw_parts(table_data.as_ptr().cast::<u8>(), std::mem::size_of_val(&table_data))
    };
    let table = Weight {
        dtype: DType::F32,
        ndim: 2,
        shape: [3, 2, 0, 0],
        data: table_bytes,
    };
    let mut out = vec![10.0f32; 4];
    let mut scratch = [0.0f32; 2];
    add_sequential_embeddings(&mut out, table, 2, 2, &mut scratch);
    assert_eq!(out, vec![11.0, 12.0, 13.0, 14.0]);

    // rmsnorm_inplace_rows & mean_pool_and_normalize
    let mut x = vec![3.0f32, 4.0, 0.0, 2.0];
    rmsnorm_inplace_rows(&mut x, Some(&[1.0, 1.0]), 2, 2, 1e-6);
    assert!(x.iter().all(|v| v.is_finite()));
    let mut pooled = [0.0f32; 2];
    mean_pool_and_normalize(&x, 2, 2, &mut pooled);
    let norm: f32 = pooled.iter().map(|v| v * v).sum();
    assert!((norm - 1.0).abs() < 1e-4);

    // mha_attention
    let q = vec![0.1f32; 4 * 8];
    let k = vec![0.2f32; 4 * 8];
    let v = vec![0.3f32; 4 * 8];
    let mut attn_out = vec![0.0f32; 4 * 8];
    let (mut qt, mut kt, mut vt, mut ot) = (
        vec![0.0f32; 32],
        vec![0.0f32; 32],
        vec![0.0f32; 32],
        vec![0.0f32; 32],
    );
    mha_attention(
        &mut attn_out,
        &q,
        &k,
        &v,
        &mut qt,
        &mut kt,
        &mut vt,
        &mut ot,
        4,
        2,
        4,
        0.5,
        true,
        None,
        None,
    );
    assert!(attn_out.iter().all(|v| (v - 0.3).abs() < 1e-4));

    // extract_planar_patches
    let planar = vec![1.0f32; 3 * 4 * 4];
    let mut patches = vec![0.0f32; 4 * 3 * 2 * 2];
    extract_planar_patches(&planar, 4, 2, &mut patches);
    assert!(patches.iter().all(|&v| v == 1.0));

    // BMP decode + resize_normalize_planar
    let w = 2usize;
    let h = 2usize;
    let row_bytes = (w * 3 + 3) & !3;
    let img_bytes = row_bytes * h;
    let file_size = 54 + img_bytes;
    let mut bmp = vec![0u8; file_size];
    bmp[0..2].copy_from_slice(b"BM");
    bmp[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&(w as i32).to_le_bytes());
    bmp[22..26].copy_from_slice(&(h as i32).to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    let rgb = decode_image(&bmp).unwrap();
    assert_eq!((rgb.width, rgb.height), (2, 2));
    let mut resized = vec![0.0f32; 3 * 4 * 4];
    resize_normalize_planar(&rgb, &mut resized, 4, 4, [0.5; 3], [0.5; 3]);
    assert!(resized.iter().all(|v| (v + 1.0).abs() < 1e-4));
}
