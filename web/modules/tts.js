// miniai Web UI — Text-to-Speech (TTS) Studio Module

import { showToast } from './toast.js';
import { setButtonLoading } from './utils.js';
import { encodeWav } from './audio.js';

export function initTts(state) {
  const btnGenerateTts      = document.getElementById('btn-generate-tts');
  const ttsResult           = document.getElementById('tts-result');
  const ttsAudioPlayer      = document.getElementById('tts-audio-player');
  const ttsDownloadBtn      = document.getElementById('tts-download-btn');
  const ttsStreamToggle     = document.getElementById('tts-stream-toggle');
  const ttsStreamIndicator  = document.getElementById('tts-stream-indicator');
  const ttsTelemetryBadge   = document.getElementById('tts-telemetry-badge');

  let sharedTtsAudioCtx = null;
  let activeTtsSources = [];

  function stopAllTtsAudio() {
    activeTtsSources.forEach(src => {
      try { src.stop(); } catch (_) {}
    });
    activeTtsSources = [];
  }

  function getSharedTtsAudioCtx() {
    if (!sharedTtsAudioCtx || sharedTtsAudioCtx.state === 'closed') {
      try {
        sharedTtsAudioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
      } catch (e) {
        sharedTtsAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
      }
    }
    if (sharedTtsAudioCtx.state === 'suspended') {
      sharedTtsAudioCtx.resume().catch(() => {});
    }
    return sharedTtsAudioCtx;
  }

  if (btnGenerateTts) {
    btnGenerateTts.addEventListener('click', async () => {
      const textInput = document.getElementById('tts-input-text');
      const text = textInput ? textInput.value.trim() : '';
      if (!text) {
        showToast('Please enter text to synthesize.', 'warning');
        return;
      }

      stopAllTtsAudio();

      const modelSelect = document.getElementById('tts-model-select');
      const voiceSelect = document.getElementById('tts-voice-select');
      const speedInput = document.getElementById('tts-speed');

      const model = modelSelect ? modelSelect.value : '';
      const voice = voiceSelect ? voiceSelect.value : 'af_bella';
      const speed = speedInput ? parseFloat(speedInput.value) : 1.0;
      const isStreaming = ttsStreamToggle ? ttsStreamToggle.checked : true;

      setButtonLoading(btnGenerateTts, true, isStreaming ? 'Streaming...' : 'Synthesizing...', 'Synthesize Speech');
      if (ttsTelemetryBadge) ttsTelemetryBadge.classList.add('hidden');

      if (state.ttsAudioUrl) {
        URL.revokeObjectURL(state.ttsAudioUrl);
        state.ttsAudioUrl = null;
      }

      if (isStreaming) {
        // Ultra-low latency chunked audio streaming (TTFA < 200ms)
        if (ttsStreamIndicator) ttsStreamIndicator.classList.remove('hidden');

        const audioCtx = getSharedTtsAudioCtx();
        let nextPlayTime = audioCtx.currentTime + 0.05; // 50ms buffer
        let totalPcmFloats = [];
        let leftoverByte = null;
        let firstChunkArrived = false;
        const t0 = performance.now();
        let tFirstChunk = null;

        try {
          const response = await fetch('/v1/audio/speech', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              model: model || undefined,
              input: text,
              voice,
              speed,
              stream: true,
              response_format: 'pcm'
            })
          });

          if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);

          const reader = response.body.getReader();

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            if (!value || value.length === 0) continue;

            // Handle odd-byte split across network chunks
            let raw = value;
            if (leftoverByte !== null) {
              const combined = new Uint8Array(raw.length + 1);
              combined[0] = leftoverByte;
              combined.set(raw, 1);
              raw = combined;
              leftoverByte = null;
            }

            if (raw.length % 2 !== 0) {
              leftoverByte = raw[raw.length - 1];
              raw = raw.subarray(0, raw.length - 1);
            }

            if (raw.length === 0) continue;

            // Convert Int16 PCM to Float32
            const numSamples = raw.length / 2;
            const dataView = new DataView(raw.buffer, raw.byteOffset, raw.length);
            const floatSamples = new Float32Array(numSamples);
            for (let i = 0; i < numSamples; i++) {
              floatSamples[i] = dataView.getInt16(i * 2, true) / 32768.0;
            }

            totalPcmFloats.push(floatSamples);

            // Schedule immediate playback via Web Audio API
            const audioBuf = audioCtx.createBuffer(1, floatSamples.length, 24000);
            audioBuf.getChannelData(0).set(floatSamples);

            const srcNode = audioCtx.createBufferSource();
            srcNode.buffer = audioBuf;
            srcNode.connect(audioCtx.destination);
            activeTtsSources.push(srcNode);
            srcNode.onended = () => {
              const idx = activeTtsSources.indexOf(srcNode);
              if (idx !== -1) activeTtsSources.splice(idx, 1);
            };

            const startTime = Math.max(audioCtx.currentTime, nextPlayTime);
            srcNode.start(startTime);
            nextPlayTime = startTime + audioBuf.duration;

            if (!firstChunkArrived) {
              firstChunkArrived = true;
              tFirstChunk = performance.now();
              const ttfaMs = Math.round(tFirstChunk - t0);
              showToast(`Audio playback started! (TTFA: ${ttfaMs} ms)`, 'success', 2000);
            }
          }

          // Concatenate all chunks and create downloadable WAV
          const totalLen = totalPcmFloats.reduce((s, c) => s + c.length, 0);
          if (totalLen > 0) {
            const tEnd = performance.now();
            const synthTimeSec = (tEnd - t0) / 1000;
            const synthTimeMs = Math.round(synthTimeSec * 1000);
            const audioDurationSec = totalLen / 24000;
            const rtf = audioDurationSec > 0 ? (synthTimeSec / audioDurationSec).toFixed(3) : '—';
            const speedup = synthTimeSec > 0 ? (audioDurationSec / synthTimeSec).toFixed(1) : '—';
            const ttfaMs = tFirstChunk ? Math.round(tFirstChunk - t0) : null;
            const ttfaText = ttfaMs !== null ? ` · TTFA: <strong>${ttfaMs} ms</strong>` : '';

            const merged = new Float32Array(totalLen);
            let offset = 0;
            for (const chunk of totalPcmFloats) {
              merged.set(chunk, offset);
              offset += chunk.length;
            }

            const wavBlob = encodeWav(merged, 24000);
            state.ttsAudioUrl = URL.createObjectURL(wavBlob);
            if (ttsAudioPlayer) ttsAudioPlayer.src = state.ttsAudioUrl;
            if (ttsDownloadBtn) ttsDownloadBtn.href = state.ttsAudioUrl;

            if (ttsTelemetryBadge) {
              ttsTelemetryBadge.innerHTML = `⚡ Generated in <strong>${synthTimeMs} ms</strong> (${audioDurationSec.toFixed(2)}s audio) — <span class="telemetry-highlight">${rtf}x Real-Time</span> / <strong>${speedup}x</strong> faster than real-time${ttfaText}`;
              ttsTelemetryBadge.classList.remove('hidden');
            }

            if (ttsResult) ttsResult.classList.remove('hidden');
          }
        } catch (err) {
          showToast(`Streaming failed: ${err.message}`, 'error');
        } finally {
          if (ttsStreamIndicator) ttsStreamIndicator.classList.add('hidden');
          setButtonLoading(btnGenerateTts, false, '', 'Synthesize Speech');
        }
      } else {
        // Standard full WAV download
        const t0 = performance.now();
        try {
          const response = await fetch('/v1/audio/speech', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model: model || undefined, input: text, voice, speed, response_format: 'wav' })
          });

          if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);
          const blob = await response.blob();
          const tEnd = performance.now();
          const synthTimeSec = (tEnd - t0) / 1000;
          const synthTimeMs = Math.round(synthTimeSec * 1000);
          const pcmBytes = Math.max(0, blob.size - 44);
          const numSamples = pcmBytes / 2;
          const audioDurationSec = numSamples / 24000;
          const rtf = audioDurationSec > 0 ? (synthTimeSec / audioDurationSec).toFixed(3) : '—';
          const speedup = synthTimeSec > 0 ? (audioDurationSec / synthTimeSec).toFixed(1) : '—';

          state.ttsAudioUrl = URL.createObjectURL(blob);
          if (ttsAudioPlayer) ttsAudioPlayer.src = state.ttsAudioUrl;
          if (ttsDownloadBtn) ttsDownloadBtn.href = state.ttsAudioUrl;

          if (ttsTelemetryBadge) {
            ttsTelemetryBadge.innerHTML = `⚡ Generated in <strong>${synthTimeMs} ms</strong> (${audioDurationSec.toFixed(2)}s audio) — <span class="telemetry-highlight">${rtf}x Real-Time</span> / <strong>${speedup}x</strong> faster than real-time`;
            ttsTelemetryBadge.classList.remove('hidden');
          }

          if (ttsResult) ttsResult.classList.remove('hidden');
          if (ttsAudioPlayer) ttsAudioPlayer.play().catch(() => {});
          showToast('Speech synthesis complete!', 'success', 2500);
        } catch (err) {
          showToast(`Text-to-Speech failed: ${err.message}`, 'error');
        } finally {
          setButtonLoading(btnGenerateTts, false, '', 'Synthesize Speech');
        }
      }
    });
  }

  return {
    stopAllTtsAudio,
    getSharedTtsAudioCtx
  };
}
