// miniai Web UI — Audio Processing & Microphone Recording Module

import { showToast } from './toast.js';

export function resampleLinear(samples, srcRate, dstRate) {
  if (srcRate === dstRate) return samples;
  const ratio  = srcRate / dstRate;
  const outLen = Math.round(samples.length / ratio);
  const out    = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos  = i * ratio;
    const lo   = Math.floor(pos);
    const hi   = Math.min(lo + 1, samples.length - 1);
    const frac = pos - lo;
    out[i] = samples[lo] * (1 - frac) + samples[hi] * frac;
  }
  return out;
}

export function encodeWav(samples, sampleRate) {
  const numSamples = samples.length;
  const byteRate   = sampleRate * 2;
  const blockAlign = 2;
  const buffer     = new ArrayBuffer(44 + numSamples * 2);
  const view       = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0,  'RIFF');
  view.setUint32(4,  36 + numSamples * 2, true);
  writeStr(8,  'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16,          true);
  view.setUint16(20, 1,           true);
  view.setUint16(22, 1,           true);
  view.setUint32(24, sampleRate,  true);
  view.setUint32(28, byteRate,    true);
  view.setUint16(32, blockAlign,  true);
  view.setUint16(34, 16,          true);
  writeStr(36, 'data');
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

export const WORKLET_RECORDER_CODE = `
  class AudioRecorderProcessor extends AudioWorkletProcessor {
    process(inputs) {
      const input = inputs[0];
      if (input && input[0]) {
        this.port.postMessage(input[0]);
      }
      return true;
    }
  }
  registerProcessor('miniai-recorder', AudioRecorderProcessor);
`;

let workletRecorderBlobUrl = null;

export async function createAudioCaptureNode(ctx, onData) {
  if (ctx.audioWorklet) {
    try {
      if (!workletRecorderBlobUrl) {
        const blob = new Blob([WORKLET_RECORDER_CODE], { type: 'application/javascript' });
        workletRecorderBlobUrl = URL.createObjectURL(blob);
      }
      await ctx.audioWorklet.addModule(workletRecorderBlobUrl);
      const workletNode = new AudioWorkletNode(ctx, 'miniai-recorder');
      workletNode.port.onmessage = e => onData(e.data);
      return workletNode;
    } catch (err) {
      console.warn('AudioWorklet initialization failed, falling back to ScriptProcessor:', err);
    }
  }
  const scriptNode = ctx.createScriptProcessor(4096, 1, 1);
  scriptNode.onaudioprocess = e => onData(e.inputBuffer.getChannelData(0));
  return scriptNode;
}

export function initMicRecorder({ onRecordingComplete }) {
  const btnMicRecord = document.getElementById('btn-mic-record');
  const btnMicStop   = document.getElementById('btn-mic-stop');
  const micTimer     = document.getElementById('mic-timer');
  const micWaveformContainer = document.getElementById('mic-waveform-container');
  const micWaveformCanvas    = document.getElementById('mic-waveform');

  let micStream     = null;
  let audioCtx      = null;
  let scriptNode    = null;
  let sourceNode    = null;
  let analyserNode  = null;
  let pcmChunks     = [];          // Float32Array chunks of raw PCM
  let micTimerInterval = null;
  let micSeconds    = 0;
  let waveformAnimId = null;

  function fmtTime(s) {
    const m = Math.floor(s / 60);
    const sec = String(s % 60).padStart(2, '0');
    return `${m}:${sec}`;
  }

  function startWaveform(analyser) {
    if (!micWaveformCanvas) return;
    const canvas = micWaveformCanvas;
    const ctx    = canvas.getContext('2d');
    const bufLen = analyser.frequencyBinCount;
    const timeDomain = new Uint8Array(bufLen);
    const W = canvas.offsetWidth || 600;
    const H = 60;
    canvas.width  = W * devicePixelRatio;
    canvas.height = H * devicePixelRatio;
    ctx.scale(devicePixelRatio, devicePixelRatio);
    const strokeColor = getComputedStyle(document.documentElement).getPropertyValue('--error').trim() || '#ef4444';

    function draw() {
      waveformAnimId = requestAnimationFrame(draw);
      analyser.getByteTimeDomainData(timeDomain);

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = 'rgba(0,0,0,0.25)';
      ctx.fillRect(0, 0, W, H);

      ctx.beginPath();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth   = 1.5;

      const sliceW = W / bufLen;
      let x = 0;
      for (let i = 0; i < bufLen; i++) {
        const v = timeDomain[i] / 128;
        const y = (v * H) / 2;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        x += sliceW;
      }
      ctx.stroke();
    }
    draw();
  }

  function stopWaveform() {
    if (waveformAnimId) {
      cancelAnimationFrame(waveformAnimId);
      waveformAnimId = null;
    }
    if (micWaveformCanvas) {
      const ctx = micWaveformCanvas.getContext('2d');
      ctx.clearRect(0, 0, micWaveformCanvas.width, micWaveformCanvas.height);
    }
  }

  if (btnMicRecord) {
    btnMicRecord.addEventListener('click', async () => {
      if (btnMicRecord.disabled) return;
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showToast('Microphone access requires HTTPS or localhost (browser security policy). Please upload a WAV audio file or enable HTTPS.', 'error', 6000);
        return;
      }
      btnMicRecord.disabled = true;
      try {
        micStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      } catch (err) {
        btnMicRecord.disabled = false;
        showToast(`Microphone access denied: ${err.message}`, 'error');
        return;
      }

      // Build audio graph
      try {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        sourceNode   = audioCtx.createMediaStreamSource(micStream);
        analyserNode = audioCtx.createAnalyser();
        analyserNode.fftSize = 2048;

        pcmChunks = [];
        scriptNode = await createAudioCaptureNode(audioCtx, data => {
          pcmChunks.push(new Float32Array(data));
        });

        sourceNode.connect(analyserNode);
        analyserNode.connect(scriptNode);
        scriptNode.connect(audioCtx.destination);
      } catch (err) {
        if (micStream) {
          micStream.getTracks().forEach(t => t.stop());
          micStream = null;
        }
        if (audioCtx) {
          audioCtx.close().catch(() => {});
          audioCtx = null;
        }
        btnMicRecord.disabled = false;
        showToast(`Audio capture error: ${err.message}`, 'error');
        return;
      }

      // UI
      btnMicRecord.classList.add('recording');
      btnMicRecord.textContent = '● Recording';
      if (btnMicStop) btnMicStop.classList.remove('hidden');
      micSeconds = 0;
      if (micTimer) {
        micTimer.textContent = fmtTime(0);
        micTimer.classList.remove('hidden');
      }
      if (micWaveformContainer) micWaveformContainer.classList.remove('hidden');

      micTimerInterval = setInterval(() => {
        micSeconds++;
        if (micTimer) micTimer.textContent = fmtTime(micSeconds);
        // Auto-stop at 60s to avoid huge files
        if (micSeconds >= 60 && btnMicStop) btnMicStop.click();
      }, 1000);

      startWaveform(analyserNode);
    });
  }

  if (btnMicStop) {
    btnMicStop.addEventListener('click', () => {
      // Stop all tracks
      if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }

      // Disconnect audio graph
      if (scriptNode)  {
        scriptNode.disconnect();
        if (scriptNode.port) scriptNode.port.onmessage = null;
        scriptNode.onaudioprocess = null;
      }
      if (analyserNode){ analyserNode.disconnect(); }
      if (sourceNode)  { sourceNode.disconnect(); }

      clearInterval(micTimerInterval);
      stopWaveform();

      // Encode PCM → WAV
      const nativeSampleRate = audioCtx ? audioCtx.sampleRate : 44100;
      const TARGET_RATE = 16000;

      // Concatenate all chunks
      const totalLen = pcmChunks.reduce((s, c) => s + c.length, 0);
      const merged   = new Float32Array(totalLen);
      let pos = 0;
      for (const chunk of pcmChunks) { merged.set(chunk, pos); pos += chunk.length; }

      const resampled = resampleLinear(merged, nativeSampleRate, TARGET_RATE);
      const wavBlob   = encodeWav(resampled, TARGET_RATE);
      const wavFile   = new File([wavBlob], 'recording.wav', { type: 'audio/wav' });

      if (audioCtx) { audioCtx.close(); audioCtx = null; }

      if (onRecordingComplete) onRecordingComplete(wavFile);
      showToast(`Recorded ${fmtTime(micSeconds)} — ready to transcribe`, 'success', 3000);

      // Reset UI
      if (btnMicRecord) {
        btnMicRecord.classList.remove('recording');
        btnMicRecord.textContent = '● Record';
        btnMicRecord.disabled = false;
      }
      btnMicStop.classList.add('hidden');
      if (micTimer) micTimer.classList.add('hidden');
      if (micWaveformContainer) micWaveformContainer.classList.add('hidden');
    });
  }
}
