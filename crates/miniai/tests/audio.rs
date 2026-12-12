use miniai::kernels::{
    bilstm, conv1d, conv1d_dilated, conv_transpose1d, instance_norm_1d, leaky_relu, snake1d,
};
use miniai::processing::audio::{
    AudioPcm, MelFilterbank, compute_log_mel_spectrogram, load_wav_bytes, save_wav_bytes,
};

#[test]
fn wav_roundtrip_and_resample() {
    let sr = 24000u32;
    let pcm: Vec<f32> = (0..2400)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 0.5)
        .collect();
    let wav = save_wav_bytes(&pcm, sr);
    let loaded = load_wav_bytes(&wav).expect("load_wav_bytes");
    assert_eq!(loaded.sample_rate, 16000);
    assert!((loaded.samples.len() as isize - 1600).abs() <= 2);
    assert!(loaded.samples.iter().all(|v| v.is_finite()));
}

#[test]
fn whisper_mel_spectrogram_shape_and_values() {
    let samples: Vec<f32> = (0..16000)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin() * 0.5)
        .collect();
    let audio = AudioPcm {
        samples,
        sample_rate: 16000,
    };
    let fb = MelFilterbank::whisper_default();
    let mel = compute_log_mel_spectrogram(&audio, &fb);
    assert_eq!(mel.len(), 80 * 3000);
    assert!(mel.iter().all(|v| v.is_finite()));
    let max_val = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min_val = mel.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(max_val > min_val);
}

#[test]
fn audio_kernels_smoke() {
    let mut x = vec![-2.0f32, -1.0, 0.0, 1.0, 2.0];
    leaky_relu(&mut x, 0.2);
    assert!((x[0] - (-0.4)).abs() < 1e-6);
    assert!((x[4] - 2.0).abs() < 1e-6);

    let mut s = vec![1.0f32, 2.0, 3.0, 4.0];
    snake1d(&mut s, &[1.0, 2.0], 2, 2);
    assert!(s.iter().all(|v| v.is_finite()));

    let mut norm = vec![1.0f32, 2.0, 3.0, 4.0];
    instance_norm_1d(&mut norm, None, None, 2, 2, 1e-5);
    assert!((norm[0] + norm[1]).abs() < 1e-5);

    let mut c_out = vec![0.0f32; 4];
    conv1d(&mut c_out, &[1.0, 2.0, 3.0, 4.0], &[1.0, 1.0, 1.0], None, 1, 1, 4, 3, 1, 1, None);
    assert!((c_out[0] - 3.0).abs() < 1e-5);
    assert!((c_out[1] - 6.0).abs() < 1e-5);

    let mut cd_out = vec![0.0f32; 4];
    conv1d_dilated(&mut cd_out, &[1.0, 2.0, 3.0, 4.0], &[1.0, 1.0], None, 1, 1, 4, 2, 1, 0, 2, None);
    assert!((cd_out[0] - 4.0).abs() < 1e-5);

    let mut ct_out = vec![0.0f32; 4];
    conv_transpose1d(&mut ct_out, &[1.0, 2.0], &[1.0, 1.0], None, 1, 1, 2, 2, 2, 0, 1, None);
    assert_eq!(ct_out, vec![1.0, 1.0, 2.0, 2.0]);

    let mut lstm_out = vec![0.0f32; 2 * 4];
    let w_ih = vec![0.1f32; 8 * 2];
    let w_hh = vec![0.1f32; 8 * 2];
    bilstm(
        &mut lstm_out,
        &[1.0, 0.5, -0.5, 1.0],
        &w_ih,
        &w_hh,
        None,
        None,
        &w_ih,
        &w_hh,
        None,
        None,
        2,
        2,
        2,
        None,
    );
    assert!(lstm_out.iter().all(|v| v.is_finite()));
}
