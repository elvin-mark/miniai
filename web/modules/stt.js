// miniai Web UI — Speech-to-Text (STT) Module

import { showToast } from './toast.js';
import { setButtonLoading, copyTextToClipboard } from './utils.js';
import { resampleLinear, encodeWav, initMicRecorder } from './audio.js';

export function initStt(state) {
  const sttDropZone       = document.getElementById('stt-drop-zone');
  const sttFileInput      = document.getElementById('stt-file-input');
  const sttAudioPreview   = document.getElementById('stt-audio-preview');
  const sttAudioPlayer    = document.getElementById('stt-audio-player');
  const sttFileName       = document.getElementById('stt-file-name');
  const btnTranscribe     = document.getElementById('btn-transcribe');
  const btnSampleAudio    = document.getElementById('btn-sample-audio');
  const sttResult         = document.getElementById('stt-result');
  const sttTranscriptText = document.getElementById('stt-transcript-text');
  const btnCopyStt        = document.getElementById('btn-copy-stt');

  if (btnCopyStt) {
    btnCopyStt.addEventListener('click', async () => {
      const text = sttTranscriptText ? sttTranscriptText.textContent : '';
      if (text) {
        const ok = await copyTextToClipboard(text);
        showToast(ok ? 'Transcription copied to clipboard!' : 'Clipboard unavailable on this origin', ok ? 'success' : 'error');
      }
    });
  }

  async function convertAudioToWhisperWav(file) {
    let tempCtx = null;
    try {
      const arrayBuf = await file.arrayBuffer();
      tempCtx = new (window.AudioContext || window.webkitAudioContext)();
      const audioBuf = await tempCtx.decodeAudioData(arrayBuf);

      // Downmix channels to mono Float32
      const numCh = audioBuf.numberOfChannels;
      const length = audioBuf.length;
      const mono = new Float32Array(length);
      for (let ch = 0; ch < numCh; ch++) {
        const chData = audioBuf.getChannelData(ch);
        for (let i = 0; i < length; i++) {
          mono[i] += chData[i] / numCh;
        }
      }

      // Resample to 16000 Hz if needed
      const resampled = resampleLinear(mono, audioBuf.sampleRate, 16000);
      const wavBlob = encodeWav(resampled, 16000);
      const outName = file.name.replace(/\.[^/.]+$/, '') + '.wav';
      return new File([wavBlob], outName, { type: 'audio/wav' });
    } catch (err) {
      console.warn('Audio decoding fallback to original file:', err);
      return file;
    } finally {
      if (tempCtx) {
        try { tempCtx.close(); } catch (_) {}
      }
    }
  }

  let sttFileGen = 0;

  async function setSttFile(file) {
    if (!file) return;
    const gen = ++sttFileGen;
    let targetFile = file;
    const isWav = file.type === 'audio/wav' || file.name.toLowerCase().endsWith('.wav');
    if (!isWav) {
      if (sttFileName) sttFileName.textContent = `Converting ${file.name} to 16kHz WAV...`;
      if (sttAudioPreview) sttAudioPreview.classList.remove('hidden');
      targetFile = await convertAudioToWhisperWav(file);
      if (gen !== sttFileGen) return;
    }

    if (state.sttAudioUrl) URL.revokeObjectURL(state.sttAudioUrl);
    state.selectedSttFile = targetFile;
    state.sttAudioUrl = URL.createObjectURL(targetFile);
    if (sttFileName) sttFileName.textContent = targetFile.name;
    if (sttAudioPlayer) sttAudioPlayer.src = state.sttAudioUrl;
    if (sttAudioPreview) sttAudioPreview.classList.remove('hidden');
    if (sttResult) sttResult.classList.add('hidden');
    if (btnTranscribe) btnTranscribe.disabled = false;
  }

  if (sttDropZone && sttFileInput) {
    sttDropZone.addEventListener('click', e => {
      if (e.target !== btnSampleAudio) sttFileInput.click();
    });
    sttDropZone.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') {
        if (e.target !== btnSampleAudio) {
          e.preventDefault();
          sttFileInput.click();
        }
      }
    });
    sttFileInput.addEventListener('change', e => {
      if (e.target.files.length > 0) {
        setSttFile(e.target.files[0]);
        e.target.value = '';
      }
    });
    sttDropZone.addEventListener('dragover', e => {
      e.preventDefault();
      sttDropZone.classList.add('drag-over');
    });
    sttDropZone.addEventListener('dragleave', () => sttDropZone.classList.remove('drag-over'));
    sttDropZone.addEventListener('drop', e => {
      e.preventDefault();
      sttDropZone.classList.remove('drag-over');
      if (e.dataTransfer.files.length > 0) setSttFile(e.dataTransfer.files[0]);
    });
  }

  if (btnSampleAudio) {
    btnSampleAudio.addEventListener('click', async e => {
      e.stopPropagation();
      setButtonLoading(btnSampleAudio, true, 'Loading...', 'Use JFK Sample WAV');
      try {
        const response = await fetch('/samples/jfk.wav');
        if (!response.ok) throw new Error('Sample audio not found on server');
        const blob = await response.blob();
        setSttFile(new File([blob], 'jfk.wav', { type: 'audio/wav' }));
      } catch (err) {
        showToast(`Could not load sample: ${err.message}`, 'error');
      } finally {
        setButtonLoading(btnSampleAudio, false, '', 'Use JFK Sample WAV');
      }
    });
  }

  if (btnTranscribe) {
    btnTranscribe.addEventListener('click', async () => {
      if (!state.selectedSttFile) return;
      setButtonLoading(btnTranscribe, true, 'Transcribing...', 'Transcribe Audio');

      const formData = new FormData();
      formData.append('file', state.selectedSttFile);
      const modelEl = document.getElementById('stt-model-select');
      const model = modelEl ? modelEl.value : '';
      if (model) formData.append('model', model);

      try {
        const response = await fetch('/v1/audio/transcriptions', { method: 'POST', body: formData });
        if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);
        const data = await response.json();
        if (sttTranscriptText) sttTranscriptText.textContent = data.text || '(No text transcribed)';
        if (sttResult) sttResult.classList.remove('hidden');
      } catch (err) {
        showToast(`Transcription failed: ${err.message}`, 'error');
      } finally {
        setButtonLoading(btnTranscribe, false, '', 'Transcribe Audio');
      }
    });
  }

  initMicRecorder({
    onRecordingComplete: (wavFile) => setSttFile(wavFile)
  });
}
