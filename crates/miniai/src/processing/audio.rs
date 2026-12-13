use crate::error::{Error, Result};
use std::f32::consts::PI;

pub const WHISPER_SAMPLE_RATE: usize = 16000;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
pub const WHISPER_N_MELS: usize = 80;
pub const WHISPER_CHUNK_SECONDS: usize = 30;

pub struct AudioPcm {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

pub struct MelFilterbank {
    pub n_mels: usize,
    pub n_fft_bins: usize,
    pub weights: Vec<f32>,
}

pub fn load_wav_bytes(bytes: &[u8]) -> Result<AudioPcm> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::Format("Invalid RIFF/WAVE header".into()));
    }

    let mut pos = 12usize;
    let mut fmt_found = false;
    let mut audio_format = 0u16;
    let mut num_channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        pos += 8;
        if pos + sz > bytes.len() {
            return Err(Error::Format("Truncated WAV chunk".into()));
        }
        if id == b"fmt " {
            if sz < 16 {
                return Err(Error::Format("Truncated WAV fmt chunk".into()));
            }
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            num_channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            fmt_found = true;
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..pos + sz]);
            if fmt_found {
                break;
            }
        }
        pos += sz + (sz & 1);
    }

    let data = data_slice.ok_or_else(|| Error::Format("Missing WAV data chunk".into()))?;
    if !fmt_found || num_channels == 0 || !(1000..=384_000).contains(&sample_rate) {
        return Err(Error::Format("Unsupported WAV fmt parameters".into()));
    }

    let ch = num_channels as usize;
    let mut mono = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            let n_frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 2;
                    let s = i16::from_le_bytes([data[off], data[off + 1]]);
                    sum += s as f32 / 32768.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            let n_frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 4;
                    let s = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
                    sum += s;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        _ => return Err(Error::Unsupported("Unsupported WAV encoding (need PCM16 or F32)".into())),
    };

    if sample_rate as usize != WHISPER_SAMPLE_RATE && !mono.is_empty() {
        let ratio = sample_rate as f64 / WHISPER_SAMPLE_RATE as f64;
        let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
        let mut resampled = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let src_pos = i as f64 * ratio;
            let idx = (src_pos.floor() as usize).min(mono.len() - 1);
            let frac = (src_pos - idx as f64) as f32;
            let s0 = mono[idx];
            let s1 = mono[(idx + 1).min(mono.len() - 1)];
            resampled.push(s0 + (s1 - s0) * frac);
        }
        mono = resampled;
        sample_rate = WHISPER_SAMPLE_RATE as u32;
    }

    Ok(AudioPcm {
        samples: mono,
        sample_rate,
    })
}

pub fn save_wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let v = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn hz_to_mel(hz: f32) -> f32 {
    let min_log_hz = 1000.0f32;
    let min_log_mel = 15.0f32;
    let logstep = 27.0f32 / 6.4f32.ln();
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() * logstep
    } else {
        3.0 * hz / 200.0
    }
}

fn mel_to_hz(mel: f32) -> f32 {
    let min_log_hz = 1000.0f32;
    let min_log_mel = 15.0f32;
    let logstep = 6.4f32.ln() / 27.0f32;
    if mel >= min_log_mel {
        min_log_hz * ((mel - min_log_mel) * logstep).exp()
    } else {
        200.0 * mel / 3.0
    }
}

impl MelFilterbank {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let n_mels = WHISPER_N_MELS;
        let n_fft_bins = WHISPER_N_FFT / 2 + 1;
        if bytes.len() != n_mels * n_fft_bins * 4 {
            return Err(Error::Format("Invalid mel filterbank byte length".into()));
        }
        let mut weights = Vec::with_capacity(n_mels * n_fft_bins);
        for chunk in bytes.as_chunks::<4>().0 {
            weights.push(f32::from_le_bytes(*chunk));
        }
        Ok(Self {
            n_mels,
            n_fft_bins,
            weights,
        })
    }

    pub fn whisper_default() -> Self {
        let n_mels = WHISPER_N_MELS;
        let n_fft = WHISPER_N_FFT;
        let sample_rate = WHISPER_SAMPLE_RATE;
        let n_fft_bins = n_fft / 2 + 1;
        let mut weights = vec![0.0f32; n_mels * n_fft_bins];
        let fft_freqs: Vec<f32> = (0..n_fft_bins)
            .map(|i| i as f32 * sample_rate as f32 / n_fft as f32)
            .collect();
        let mel_min = hz_to_mel(0.0);
        let mel_max = hz_to_mel(8000.0);
        let n_pts = n_mels + 2;
        let hz_pts: Vec<f32> = (0..n_pts)
            .map(|i| mel_to_hz(mel_min + i as f32 * (mel_max - mel_min) / (n_pts - 1) as f32))
            .collect();
        for m in 0..n_mels {
            let fl = hz_pts[m];
            let fc = hz_pts[m + 1];
            let fr = hz_pts[m + 2];
            let enorm = if fr > fl { 2.0 / (fr - fl) } else { 1.0 };
            for (k, &f) in fft_freqs.iter().enumerate() {
                if f > fl && f < fc {
                    weights[m * n_fft_bins + k] = ((f - fl) / (fc - fl)) * enorm;
                } else if f >= fc && f < fr {
                    weights[m * n_fft_bins + k] = ((fr - f) / (fr - fc)) * enorm;
                }
            }
        }
        Self {
            n_mels,
            n_fft_bins,
            weights,
        }
    }
}

/// Periodic Hann window of length `n`.
pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n as f32).cos()))
        .collect()
}

/// Precomputed real-DFT `(cos, sin)` tables of shape `[n_fft / 2 + 1, n_fft]`.
pub fn dft_tables(n_fft: usize) -> (Vec<f32>, Vec<f32>) {
    let n_bins = n_fft / 2 + 1;
    let mut cos_t = vec![0.0f32; n_bins * n_fft];
    let mut sin_t = vec![0.0f32; n_bins * n_fft];
    for k in 0..n_bins {
        let step = -2.0 * PI * k as f32 / n_fft as f32;
        for n in 0..n_fft {
            let a = step * n as f32;
            cos_t[k * n_fft + n] = a.cos();
            sin_t[k * n_fft + n] = a.sin();
        }
    }
    (cos_t, sin_t)
}

pub fn compute_log_mel_spectrogram(pcm: &AudioPcm, fb: &MelFilterbank) -> Vec<f32> {
    let target_samples = WHISPER_SAMPLE_RATE * WHISPER_CHUNK_SECONDS;
    let num_frames = target_samples / WHISPER_HOP_LENGTH; // 3000
    let n_mels = fb.n_mels;
    let mut out = vec![0.0f32; n_mels * num_frames];

    let window = hann_window(WHISPER_N_FFT);
    let (dft_cos, dft_sin) = dft_tables(WHISPER_N_FFT);

    let mut chunk = [0.0f32; WHISPER_N_FFT];
    let mut power = [0.0f32; 201];
    let mut global_max = -1e30f32;

    for t in 0..num_frames {
        let start = t * WHISPER_HOP_LENGTH;
        for i in 0..WHISPER_N_FFT {
            let s = pcm.samples.get(start + i).copied().unwrap_or(0.0);
            chunk[i] = s * window[i];
        }
        for k in 0..201 {
            let ck = &dft_cos[k * 400..(k + 1) * 400];
            let sk = &dft_sin[k * 400..(k + 1) * 400];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for n in 0..400 {
                re += chunk[n] * ck[n];
                im += chunk[n] * sk[n];
            }
            power[k] = re * re + im * im;
        }
        for m in 0..n_mels {
            let fb_row = &fb.weights[m * fb.n_fft_bins..];
            let mut mel_e = 0.0f32;
            for k in 0..201 {
                mel_e += fb_row[k] * power[k];
            }
            let log_mel = mel_e.max(1e-5).log10();
            out[m * num_frames + t] = log_mel;
            if log_mel > global_max {
                global_max = log_mel;
            }
        }
    }

    let min_val = global_max - 8.0;
    for v in &mut out {
        if *v < min_val {
            *v = min_val;
        }
        *v = (*v + 4.0) / 4.0;
    }
    out
}

pub fn fft_radix2(real: &mut [f32], imag: &mut [f32], inverse: bool) {
    let n = real.len();
    debug_assert!(n.is_power_of_two() && imag.len() == n);
    let mut j = 0usize;
    for i in 0..n - 1 {
        if i < j {
            real.swap(i, j);
            imag.swap(i, j);
        }
        let mut k = n / 2;
        while k <= j {
            j -= k;
            k /= 2;
        }
        j += k;
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let angle = sign * 2.0 * PI / len as f32;
        let wlen_r = angle.cos();
        let wlen_i = angle.sin();
        for i in (0..n).step_by(len) {
            let mut w_r = 1.0f32;
            let mut w_i = 0.0f32;
            for k in 0..len / 2 {
                let u_r = real[i + k];
                let u_i = imag[i + k];
                let idx2 = i + k + len / 2;
                let v_r = real[idx2] * w_r - imag[idx2] * w_i;
                let v_i = real[idx2] * w_i + imag[idx2] * w_r;
                real[i + k] = u_r + v_r;
                imag[i + k] = u_i + v_i;
                real[idx2] = u_r - v_r;
                imag[idx2] = u_i - v_i;
                let next_wr = w_r * wlen_r - w_i * wlen_i;
                w_i = w_r * wlen_i + w_i * wlen_r;
                w_r = next_wr;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv = 1.0 / n as f32;
        for r in real.iter_mut() {
            *r *= inv;
        }
        for im in imag.iter_mut() {
            *im *= inv;
        }
    }
}
