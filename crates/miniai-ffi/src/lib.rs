use miniai::format::DType;
use miniai::generation::GenParams;
use miniai::model::Model;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ops::ControlFlow;
use std::path::Path;

pub struct MiniaiModel {
    inner: Model,
    arch_name_c: CString,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MiniaiGenParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: c_int,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repeat_last_n: c_int,
}

pub type TokenCallbackFn =
    unsafe extern "C" fn(piece: *const c_char, token_id: i32, user_data: *mut c_void) -> bool;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: &str) {
    let clean = msg.replace('\0', " ");
    LAST_ERROR.with(|cell| {
        if let Ok(c) = CString::new(clean) {
            *cell.borrow_mut() = c;
        }
    });
}

/// Returns the last error message on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn miniai_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

fn wrap_model_result(res: miniai::error::Result<Model>) -> *mut MiniaiModel {
    match res {
        Ok(inner) => {
            let arch_name_c =
                CString::new(inner.arch_info().name).unwrap_or_else(|_| CString::new("").unwrap());
            Box::into_raw(Box::new(MiniaiModel { inner, arch_name_c }))
        }
        Err(e) => {
            set_last_error(&e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// Caller guarantees `ptr` is a valid non-null NUL-terminated C string.
unsafe fn cstr_to_str<'a>(ptr: *const c_char, field: &str) -> Option<&'a str> {
    // SAFETY: Forwarded from caller's contract.
    match unsafe { CStr::from_ptr(ptr) }.to_str() {
        Ok(s) => Some(s),
        Err(_) => {
            set_last_error(&format!("{field} is not valid UTF-8"));
            None
        }
    }
}

/// # Safety
/// Caller guarantees `out_embedding` has space for `out_dim` floats.
unsafe fn write_embedding_result(
    res: miniai::error::Result<Vec<f32>>,
    out_dim: c_int,
    out_embedding: *mut f32,
) -> bool {
    match res {
        Ok(vec) => {
            let n = (out_dim as usize).min(vec.len());
            // SAFETY: Caller guarantees `out_embedding` has space for `out_dim` floats.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_embedding, out_dim as usize) };
            dst.fill(0.0);
            dst[..n].copy_from_slice(&vec[..n]);
            true
        }
        Err(e) => {
            set_last_error(&e.to_string());
            false
        }
    }
}

impl From<&MiniaiGenParams> for GenParams {
    fn from(p: &MiniaiGenParams) -> Self {
        GenParams {
            temperature: p.temperature,
            top_p: p.top_p,
            top_k: p.top_k.max(0) as usize,
            min_p: p.min_p,
            repeat_penalty: p.repeat_penalty,
            frequency_penalty: p.frequency_penalty,
            presence_penalty: p.presence_penalty,
            repeat_last_n: p.repeat_last_n.max(0) as usize,
            ..GenParams::default()
        }
    }
}

/// Loads a `.miniai` model from disk.
///
/// # Safety
/// `filepath` must be a valid, non-null, NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_load(
    filepath: *const c_char,
    num_threads: c_int,
) -> *mut MiniaiModel {

    if filepath.is_null() {
        set_last_error("filepath is null");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees `filepath` is a valid NUL-terminated C string.
    let Some(path_str) = (unsafe { cstr_to_str(filepath, "filepath") }) else {
        return std::ptr::null_mut();
    };
    let threads = num_threads.max(0) as usize;
    wrap_model_result(Model::load(Path::new(path_str), threads))
}

/// Loads a `.miniai` model from an in-memory buffer (copied into owned storage).
///
/// # Safety
/// `buffer` must be non-null and valid for reads of `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_load_from_memory(
    buffer: *const c_void,
    size: usize,
    num_threads: c_int,
) -> *mut MiniaiModel {
    if buffer.is_null() || size == 0 {
        set_last_error("buffer is null or empty");
        return std::ptr::null_mut();
    }
    // SAFETY: Caller guarantees `buffer` points to at least `size` readable bytes.
    let slice = unsafe { std::slice::from_raw_parts(buffer.cast::<u8>(), size) };
    let threads = num_threads.max(0) as usize;
    wrap_model_result(Model::from_bytes(slice.to_vec(), threads))
}

/// Frees a model previously returned by `miniai_model_load` or `miniai_model_load_from_memory`.
///
/// # Safety
/// `model` must be null or a valid pointer previously returned by `miniai_model_load*` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_free(model: *mut MiniaiModel) {
    if !model.is_null() {
        // SAFETY: Pointer was allocated via `Box::into_raw` in `miniai_model_load*`.
        unsafe { drop(Box::from_raw(model)) };
    }
}

/// Returns the numeric `ArchId` of the loaded model.
///
/// # Safety
/// `model` must be a valid non-null pointer to `MiniaiModel`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_arch(model: *const MiniaiModel) -> u32 {
    if model.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `model` is valid for reads.
    let m = unsafe { &*model };
    m.inner.arch() as u32
}

/// Returns the human-readable architecture name as a NUL-terminated C string.
///
/// # Safety
/// `model` must be a valid non-null pointer to `MiniaiModel`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_arch_name(model: *const MiniaiModel) -> *const c_char {
    if model.is_null() {
        return std::ptr::null();
    }
    // SAFETY: Caller guarantees `model` is valid for reads; `arch_name_c` lives as long as `MiniaiModel`.
    let m = unsafe { &*model };
    m.arch_name_c.as_ptr()
}

/// Configures the KV cache dtype (`0=F32`, `1=Q8_0`, `2=Q4_0`).
///
/// # Safety
/// `model` must be a valid non-null pointer to `MiniaiModel`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_set_kv_dtype(model: *mut MiniaiModel, dtype: u32) {
    if model.is_null() {
        return;
    }
    if let Ok(dt) = DType::try_from(dtype) {
        // SAFETY: Caller guarantees `model` is exclusively accessible.
        let m = unsafe { &mut *model };
        m.inner.set_kv_dtype(dt);
    }
}

/// Returns the current KV cache dtype.
///
/// # Safety
/// `model` must be a valid non-null pointer to `MiniaiModel`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_get_kv_dtype(model: *const MiniaiModel) -> u32 {
    if model.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `model` is valid for reads.
    let m = unsafe { &*model };
    m.inner.kv_dtype() as u32
}

/// Resets the model's KV cache / recurrent state.
///
/// # Safety
/// `model` must be a valid non-null pointer to `MiniaiModel`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_reset_kv_cache(model: *mut MiniaiModel) {
    if model.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `model` is exclusively accessible.
    let m = unsafe { &mut *model };
    m.inner.reset_kv_cache();
}

/// Returns the native embedding dimension, or -1 if unsupported.
///
/// # Safety
/// `model` must be a valid non-null pointer to `MiniaiModel`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_embedding_dim(model: *const MiniaiModel) -> c_int {
    if model.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `model` is valid for reads.
    let m = unsafe { &*model };
    m.inner.header().hidden_dim.max(1)
}

/// Computes a text embedding into `out_embedding` (capacity `out_dim` floats).
///
/// # Safety
/// `model`, `text`, and `out_embedding` must be valid non-null pointers, and `out_embedding` must
/// be writable for at least `out_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_embed_text(
    model: *mut MiniaiModel,
    text: *const c_char,
    out_dim: c_int,
    out_embedding: *mut f32,
) -> bool {
    if model.is_null() || text.is_null() || out_embedding.is_null() || out_dim <= 0 {
        set_last_error("Invalid arguments to miniai_model_embed_text");
        return false;
    }
    // SAFETY: Caller guarantees `model`, `text`, and `out_embedding` are valid.
    let m = unsafe { &mut *model };
    // SAFETY: Caller guarantees `text` is a valid NUL-terminated C string.
    let Some(text_str) = (unsafe { cstr_to_str(text, "text") }) else {
        return false;
    };
    // SAFETY: Caller guarantees `out_embedding` has space for `out_dim` floats.
    unsafe { write_embedding_result(m.inner.embed_text(text_str), out_dim, out_embedding) }
}

/// Computes an image embedding from encoded image bytes in memory.
///
/// # Safety
/// `model`, `image_data`, and `out_embedding` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_embed_image_memory(
    model: *mut MiniaiModel,
    image_data: *const u8,
    image_len: usize,
    out_dim: c_int,
    out_embedding: *mut f32,
) -> bool {
    if model.is_null()
        || image_data.is_null()
        || image_len == 0
        || out_embedding.is_null()
        || out_dim <= 0
    {
        set_last_error("Invalid arguments to miniai_model_embed_image_memory");
        return false;
    }
    // SAFETY: Caller guarantees `model` is exclusively accessible and `image_data` has `image_len` bytes.
    let m = unsafe { &mut *model };
    // SAFETY: Caller guarantees `image_data` is valid for `image_len` bytes.
    let img = unsafe { std::slice::from_raw_parts(image_data, image_len) };
    // SAFETY: Caller guarantees `out_embedding` has space for `out_dim` floats.
    unsafe { write_embedding_result(m.inner.embed_image(img), out_dim, out_embedding) }
}

/// Generates text from `prompt`, streaming each token piece to `callback`.
///
/// # Safety
/// `model` and `prompt` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_generate(
    model: *mut MiniaiModel,
    prompt: *const c_char,
    max_new_tokens: c_int,
    temperature: f32,
    top_p: f32,
    callback: Option<TokenCallbackFn>,
    user_data: *mut c_void,
) -> bool {
    let params = MiniaiGenParams {
        temperature,
        top_p,
        top_k: 40,
        min_p: 0.0,
        repeat_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        repeat_last_n: 64,
    };
    // SAFETY: Forwarded pointers satisfy the same invariants.
    unsafe {
        miniai_model_generate_ex(
            model,
            prompt,
            max_new_tokens,
            &params,
            callback,
            user_data,
        )
    }
}

/// Generates text from `prompt` with explicit `MiniaiGenParams`.
///
/// # Safety
/// `model`, `prompt`, and `params` (if non-null) must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_generate_ex(
    model: *mut MiniaiModel,
    prompt: *const c_char,
    max_new_tokens: c_int,
    params: *const MiniaiGenParams,
    callback: Option<TokenCallbackFn>,
    user_data: *mut c_void,
) -> bool {
    if model.is_null() || prompt.is_null() || max_new_tokens <= 0 {
        set_last_error("Invalid arguments to miniai_model_generate_ex");
        return false;
    }
    // SAFETY: Caller guarantees `model` is exclusively accessible.
    let m = unsafe { &mut *model };
    // SAFETY: Caller guarantees `prompt` is a valid NUL-terminated C string.
    let Some(prompt_str) = (unsafe { cstr_to_str(prompt, "prompt") }) else {
        return false;
    };
    let gen_params = if params.is_null() {
        GenParams::default()
    } else {
        // SAFETY: Caller guarantees `params` is valid for reads.
        GenParams::from(unsafe { &*params })
    };

    let res = m.inner.generate(
        prompt_str,
        max_new_tokens as usize,
        &gen_params,
        &mut |piece, id| {
            if let Some(cb) = callback
                && let Ok(c_piece) = CString::new(piece)
            {
                // SAFETY: Caller-provided callback and `user_data` are valid for this call.
                let cont = unsafe { cb(c_piece.as_ptr(), id as i32, user_data) };
                if !cont {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        },
    );
    match res {
        Ok(_) => true,
        Err(e) => {
            set_last_error(&e.to_string());
            false
        }
    }
}

/// Transcribes a WAV buffer into `out_buf` (NUL-terminated). Returns written byte length, or -1 on error.
///
/// # Safety
/// `model`, `wav_data`, and `out_buf` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_transcribe_wav(
    model: *mut MiniaiModel,
    wav_data: *const u8,
    wav_len: usize,
    out_buf: *mut c_char,
    out_cap: usize,
) -> c_int {
    if model.is_null() || wav_data.is_null() || wav_len == 0 || out_buf.is_null() || out_cap == 0
    {
        set_last_error("Invalid arguments to miniai_model_transcribe_wav");
        return -1;
    }
    // SAFETY: Caller guarantees `model` is exclusively accessible and `wav_data` has `wav_len` bytes.
    let m = unsafe { &mut *model };
    // SAFETY: Caller guarantees `wav_data` is valid for `wav_len` bytes.
    let wav = unsafe { std::slice::from_raw_parts(wav_data, wav_len) };
    match m.inner.transcribe_wav(wav) {
        Ok(text) => {
            let bytes = text.as_bytes();
            let copy_len = bytes.len().min(out_cap - 1);
            // SAFETY: Caller guarantees `out_buf` is writable for `out_cap` bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_buf.cast::<u8>(), out_cap) };
            dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
            dst[copy_len] = 0;
            copy_len as c_int
        }
        Err(e) => {
            set_last_error(&e.to_string());
            -1
        }
    }
}

/// Synthesizes speech PCM from `text`. Caller must free `*out_pcm` with `miniai_pcm_free`.
///
/// # Safety
/// `model`, `text`, `out_pcm`, `out_len`, and `out_sample_rate` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_model_synthesize(
    model: *mut MiniaiModel,
    text: *const c_char,
    voice: *const c_char,
    speed: f32,
    out_pcm: *mut *mut f32,
    out_len: *mut usize,
    out_sample_rate: *mut u32,
) -> bool {
    if model.is_null()
        || text.is_null()
        || out_pcm.is_null()
        || out_len.is_null()
        || out_sample_rate.is_null()
    {
        set_last_error("Invalid arguments to miniai_model_synthesize");
        return false;
    }
    // SAFETY: Caller guarantees `model` is exclusively accessible.
    let m = unsafe { &mut *model };
    // SAFETY: Caller guarantees `text` is a valid NUL-terminated C string.
    let Ok(text_str) = (unsafe { CStr::from_ptr(text) }).to_str() else {
        set_last_error("text is not valid UTF-8");
        return false;
    };
    let voice_str = if voice.is_null() {
        "af_bella"
    } else {
        // SAFETY: Caller guarantees `voice` is a valid NUL-terminated C string.
        unsafe { CStr::from_ptr(voice) }.to_str().unwrap_or("af_bella")
    };
    match m.inner.synthesize(text_str, voice_str, speed) {
        Ok((pcm, sr)) => {
            let mut boxed = pcm.into_boxed_slice();
            let len = boxed.len();
            let ptr = boxed.as_mut_ptr();
            std::mem::forget(boxed);
            // SAFETY: Caller guarantees output pointers are valid for writes.
            unsafe {
                *out_pcm = ptr;
                *out_len = len;
                *out_sample_rate = sr;
            }
            true
        }
        Err(e) => {
            set_last_error(&e.to_string());
            false
        }
    }
}

/// Frees a PCM buffer allocated by `miniai_model_synthesize`.
///
/// # Safety
/// `ptr` and `len` must match the values returned by `miniai_model_synthesize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn miniai_pcm_free(ptr: *mut f32, len: usize) {
    if !ptr.is_null() && len > 0 {
        // SAFETY: Buffer was allocated as `Box<[f32]>` in `miniai_model_synthesize`.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        unsafe { drop(Box::from_raw(slice as *mut [f32])) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    unsafe extern "C" fn collect_cb(
        piece: *const c_char,
        _id: i32,
        user_data: *mut c_void,
    ) -> bool {
        // SAFETY: `piece` is a valid NUL-terminated C string and `user_data` is `&mut String`.
        let s = unsafe { CStr::from_ptr(piece) }.to_string_lossy();
        // SAFETY: `user_data` points to `out: String` in `ffi_c_abi_roundtrip`.
        let out = unsafe { &mut *user_data.cast::<String>() };
        out.push_str(&s);
        true
    }

    #[test]
    fn ffi_c_abi_roundtrip() {
        // SAFETY: Null pointer is explicitly handled by `miniai_model_load`.
        let null_m = unsafe { miniai_model_load(std::ptr::null(), 1) };
        assert!(null_m.is_null());
        // SAFETY: `miniai_last_error` returns a valid NUL-terminated thread-local C string.
        let err = unsafe { CStr::from_ptr(miniai_last_error()) }.to_string_lossy();
        assert!(!err.is_empty());

        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/smollm2_135m_instruct_q8_0.miniai");
        if !model_path.exists() {
            return;
        }

        let c_path = CString::new(model_path.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated UTF-8 C string.
        let m = unsafe { miniai_model_load(c_path.as_ptr(), 2) };
        assert!(!m.is_null());

        // SAFETY: `m` is a valid non-null `MiniaiModel` pointer.
        let arch_name = unsafe { CStr::from_ptr(miniai_model_arch_name(m)) }.to_string_lossy();
        assert!(!arch_name.is_empty());

        // SAFETY: `m` is valid.
        unsafe {
            miniai_model_set_kv_dtype(m, 1);
            assert_eq!(miniai_model_get_kv_dtype(m), 1);
            miniai_model_reset_kv_cache(m);
        }

        let prompt = CString::new("Once upon a time").unwrap();
        let mut out = String::new();
        // SAFETY: `m`, `prompt`, and `&mut out` are valid for the duration of the call.
        let ok = unsafe {
            miniai_model_generate(
                m,
                prompt.as_ptr(),
                6,
                0.0,
                1.0,
                Some(collect_cb),
                (&raw mut out).cast::<c_void>(),
            )
        };
        assert!(ok);
        assert!(!out.is_empty());

        // SAFETY: `m` was returned by `miniai_model_load` and is freed once here.
        unsafe { miniai_model_free(m) };
    }
}
