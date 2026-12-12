// miniai Web UI — Conversational Voice Agent Module

import { showToast } from './toast.js';
import { resampleLinear, encodeWav, createAudioCaptureNode } from './audio.js';

export function initVoiceAgent({ state, openModelManager, trapFocusInModal, releaseModalFocusTrap }) {
  const btnOpenVoiceAgent   = document.getElementById('btn-open-voice-agent');
  const btnCloseVoiceAgent  = document.getElementById('btn-close-voice-agent');
  const modalVoiceAgent     = document.getElementById('modal-voice-agent');
  const vaOpenDownloaderBtn = document.getElementById('va-open-downloader-btn');
  const voiceOrb            = document.getElementById('voice-orb');
  const vaOrbIcon           = document.getElementById('va-orb-icon');
  const vaStatusBadge       = document.getElementById('va-status-badge');
  const vaStatusText        = document.getElementById('va-status-text');
  const vaSubStatus         = document.getElementById('va-sub-status');
  const vaBtnAction         = document.getElementById('va-btn-action');
  const vaBtnActionIcon     = document.getElementById('va-btn-action-icon');
  const vaBtnActionText     = document.getElementById('va-btn-action-text');
  const vaBtnInterrupt      = document.getElementById('va-btn-interrupt');
  const vaBtnClear          = document.getElementById('va-btn-clear');
  const vaTranscriptList    = document.getElementById('va-transcript-list');
  const vaModelSelect       = document.getElementById('va-model-select');
  const vaVoiceSelect       = document.getElementById('va-voice-select');
  const vaSpeedSlider       = document.getElementById('va-speed-slider');
  const vaSpeedVal          = document.getElementById('va-speed-val');
  const vaStreamStats       = document.getElementById('va-stream-stats');

  const vaState = {
    status: 'idle', // 'idle' | 'listening' | 'transcribing' | 'thinking' | 'speaking'
    history: [],
    micStream: null,
    recordAudioCtx: null,
    playbackAudioCtx: null,
    analyserNode: null,
    scriptNode: null,
    sourceNode: null,
    pcmChunks: [],
    recordStartTime: 0,
    volumeRafId: null,
    activeController: null,
    scheduledSources: [],
    nextPlayTime: 0,
    ttsQueue: [],
    isTtsProcessing: false,
    llmStreamDone: false,
    activeAssistantBubble: null,
    activeSoundwave: null,
    firstTokenTime: 0,
    requestStartTime: 0,
    runId: 0,
    captureNode: null
  };

  if (vaSpeedSlider && vaSpeedVal) {
    vaSpeedSlider.addEventListener('input', () => {
      vaSpeedVal.textContent = `${parseFloat(vaSpeedSlider.value).toFixed(1)}x`;
    });
  }

  function openVoiceAgentModal() {
    if (modalVoiceAgent) {
      modalVoiceAgent.classList.remove('hidden');
      document.body.style.overflow = 'hidden';
      trapFocusInModal(modalVoiceAgent, btnOpenVoiceAgent, closeVoiceAgentModal);
      if (vaTranscriptList) {
        requestAnimationFrame(() => {
          vaTranscriptList.scrollTop = vaTranscriptList.scrollHeight;
        });
      }
    }
  }

  function closeVoiceAgentModal() {
    if (modalVoiceAgent) {
      releaseModalFocusTrap();
      modalVoiceAgent.classList.add('hidden');
      document.body.style.overflow = '';
      if (vaState.status !== 'idle') {
        interruptVoiceAgent();
      }
    }
  }

  if (btnOpenVoiceAgent) {
    btnOpenVoiceAgent.addEventListener('click', openVoiceAgentModal);
  }
  if (btnCloseVoiceAgent) {
    btnCloseVoiceAgent.addEventListener('click', closeVoiceAgentModal);
  }
  if (modalVoiceAgent) {
    modalVoiceAgent.addEventListener('click', e => {
      if (e.target === modalVoiceAgent) closeVoiceAgentModal();
    });
  }
  if (vaOpenDownloaderBtn) {
    vaOpenDownloaderBtn.addEventListener('click', () => {
      closeVoiceAgentModal();
      if (typeof openModelManager === 'function') openModelManager();
    });
  }

  if (vaBtnClear) {
    vaBtnClear.addEventListener('click', () => {
      interruptVoiceAgent();
      vaState.history = [];
      if (vaTranscriptList) {
        vaTranscriptList.innerHTML = '<div class="va-empty-state">No conversation yet. Click <strong>Start Talking</strong> to chat with Local AI!</div>';
      }
      if (vaStreamStats) vaStreamStats.classList.add('hidden');
    });
  }

  function setVoiceAgentStatus(newStatus, detailText) {
    vaState.status = newStatus;
    if (!voiceOrb || !vaStatusBadge || !vaStatusText || !vaBtnAction) return;

    voiceOrb.className = `voice-orb ${newStatus}`;
    vaStatusBadge.className = `va-status-badge status-${newStatus}`;

    const canInterrupt = (newStatus === 'thinking' || newStatus === 'speaking' || newStatus === 'transcribing');
    if (vaBtnInterrupt) {
      if (canInterrupt) vaBtnInterrupt.classList.remove('hidden');
      else vaBtnInterrupt.classList.add('hidden');
    }

    switch (newStatus) {
      case 'idle':
        if (vaOrbIcon) vaOrbIcon.textContent = '🎙️';
        vaStatusText.textContent = detailText || 'Ready to Talk';
        if (vaSubStatus) vaSubStatus.textContent = 'Click the orb or button below to speak';
        vaBtnAction.className = 'btn btn-primary va-action-btn';
        if (vaBtnActionIcon) vaBtnActionIcon.textContent = '🎙️';
        if (vaBtnActionText) vaBtnActionText.textContent = 'Start Talking';
        break;

      case 'listening':
        if (vaOrbIcon) vaOrbIcon.textContent = '🎙️';
        vaStatusText.textContent = 'Listening...';
        if (vaSubStatus) vaSubStatus.textContent = 'Speak into your microphone (click to finish)';
        vaBtnAction.className = 'btn btn-danger va-action-btn';
        if (vaBtnActionIcon) vaBtnActionIcon.textContent = '⏹️';
        if (vaBtnActionText) vaBtnActionText.textContent = 'Finish Speaking';
        break;

      case 'transcribing':
        if (vaOrbIcon) vaOrbIcon.textContent = '⏳';
        vaStatusText.textContent = 'Whisper Transcribing...';
        if (vaSubStatus) vaSubStatus.textContent = 'Converting speech to text via Whisper C model';
        vaBtnAction.className = 'btn btn-secondary va-action-btn';
        if (vaBtnActionIcon) vaBtnActionIcon.textContent = '🛑';
        if (vaBtnActionText) vaBtnActionText.textContent = 'Cancel';
        break;

      case 'thinking':
        if (vaOrbIcon) vaOrbIcon.textContent = '🧠';
        vaStatusText.textContent = 'SmolLM2 Thinking...';
        if (vaSubStatus) vaSubStatus.textContent = 'Generating response tokens in real-time';
        vaBtnAction.className = 'btn btn-secondary va-action-btn';
        if (vaBtnActionIcon) vaBtnActionIcon.textContent = '🛑';
        if (vaBtnActionText) vaBtnActionText.textContent = 'Interrupt';
        break;

      case 'speaking':
        if (vaOrbIcon) vaOrbIcon.textContent = '🔊';
        vaStatusText.textContent = 'Kokoro Speaking...';
        if (vaSubStatus) vaSubStatus.textContent = 'Synthesizing neural voice stream (click to interrupt)';
        vaBtnAction.className = 'btn btn-danger va-action-btn';
        if (vaBtnActionIcon) vaBtnActionIcon.textContent = '🛑';
        if (vaBtnActionText) vaBtnActionText.textContent = 'Interrupt';
        break;
    }
  }

  function appendVaMessage(role, text) {
    if (!vaTranscriptList) return null;

    const emptyState = vaTranscriptList.querySelector('.va-empty-state');
    if (emptyState) emptyState.remove();

    const msgDiv = document.createElement('div');
    msgDiv.className = `va-msg ${role}`;

    const avatar = document.createElement('div');
    avatar.className = 'va-msg-avatar';
    avatar.textContent = role === 'user' ? '👤' : '⚡';

    const bubble = document.createElement('div');
    bubble.className = 'va-msg-bubble';
    bubble.textContent = text;

    msgDiv.appendChild(avatar);
    msgDiv.appendChild(bubble);
    vaTranscriptList.appendChild(msgDiv);
    vaTranscriptList.scrollTop = vaTranscriptList.scrollHeight;
    requestAnimationFrame(() => {
      vaTranscriptList.scrollTop = vaTranscriptList.scrollHeight;
    });

    return { msgDiv, bubble };
  }

  if (voiceOrb) {
    voiceOrb.addEventListener('click', handleVoiceAgentAction);
    voiceOrb.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        handleVoiceAgentAction();
      }
    });
  }

  if (vaBtnAction) {
    vaBtnAction.addEventListener('click', handleVoiceAgentAction);
  }

  if (vaBtnInterrupt) {
    vaBtnInterrupt.addEventListener('click', interruptVoiceAgent);
  }

  function handleVoiceAgentAction() {
    if (vaState.status === 'idle') {
      startVaListening();
    } else if (vaState.status === 'listening') {
      stopVaListeningAndProcess();
    } else {
      interruptVoiceAgent();
    }
  }

  function cleanupAudioInput() {
    if (vaState.volumeRafId) {
      cancelAnimationFrame(vaState.volumeRafId);
      vaState.volumeRafId = null;
    }
    if (voiceOrb) voiceOrb.style.transform = 'scale(1)';

    if (vaState.micStream) {
      vaState.micStream.getTracks().forEach(t => t.stop());
      vaState.micStream = null;
    }
    if (vaState.captureNode) {
      try { vaState.captureNode.disconnect(); } catch (_) {}
      if (vaState.captureNode.port) vaState.captureNode.port.onmessage = null;
      if (vaState.captureNode.onaudioprocess) vaState.captureNode.onaudioprocess = null;
      vaState.captureNode = null;
    }
    if (vaState.scriptNode) {
      try { vaState.scriptNode.disconnect(); } catch (_) {}
      vaState.scriptNode.onaudioprocess = null;
      vaState.scriptNode = null;
    }
    if (vaState.analyserNode) vaState.analyserNode.disconnect();
    if (vaState.sourceNode) vaState.sourceNode.disconnect();
  }

  // 1. Start Recording Mic
  async function startVaListening() {
    if (vaState.isStartingMic || vaState.status !== 'idle') return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast('Voice Agent requires microphone access over HTTPS or localhost (browser security policy).', 'error', 6000);
      return;
    }
    vaState.isStartingMic = true;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      if (modalVoiceAgent && modalVoiceAgent.classList.contains('hidden')) {
        stream.getTracks().forEach(t => t.stop());
        return;
      }
      vaState.micStream = stream;
    } catch (err) {
      vaState.isStartingMic = false;
      showToast(`Microphone access error: ${err.message}`, 'error');
      return;
    }

    try {
      vaState.recordAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    } catch (err) {
      vaState.isStartingMic = false;
      if (vaState.micStream) {
        vaState.micStream.getTracks().forEach(t => t.stop());
        vaState.micStream = null;
      }
      showToast(`Web Audio API error: ${err.message}`, 'error');
      return;
    }

    vaState.sourceNode = vaState.recordAudioCtx.createMediaStreamSource(vaState.micStream);
    vaState.analyserNode = vaState.recordAudioCtx.createAnalyser();
    vaState.analyserNode.fftSize = 512;
    vaState.pcmChunks = [];

    try {
      vaState.captureNode = await createAudioCaptureNode(vaState.recordAudioCtx, (data) => {
        if (vaState.status !== 'listening') return;
        vaState.pcmChunks.push(new Float32Array(data));
      });
      if ((modalVoiceAgent && modalVoiceAgent.classList.contains('hidden')) || !vaState.recordAudioCtx) {
        cleanupAudioInput();
        vaState.isStartingMic = false;
        return;
      }
      vaState.sourceNode.connect(vaState.analyserNode);
      vaState.analyserNode.connect(vaState.captureNode);
      if (vaState.captureNode.connect) {
        try { vaState.captureNode.connect(vaState.recordAudioCtx.destination); } catch (_) {}
      }
    } catch (err) {
      if ((modalVoiceAgent && modalVoiceAgent.classList.contains('hidden')) || !vaState.recordAudioCtx) {
        cleanupAudioInput();
        vaState.isStartingMic = false;
        return;
      }
      console.warn('AudioWorklet fallback to ScriptProcessor:', err);
      const bufferSize = 4096;
      vaState.scriptNode = vaState.recordAudioCtx.createScriptProcessor(bufferSize, 1, 1);
      vaState.scriptNode.onaudioprocess = e => {
        if (vaState.status !== 'listening') return;
        const channelData = e.inputBuffer.getChannelData(0);
        vaState.pcmChunks.push(new Float32Array(channelData));
      };
      vaState.sourceNode.connect(vaState.analyserNode);
      vaState.analyserNode.connect(vaState.scriptNode);
      vaState.scriptNode.connect(vaState.recordAudioCtx.destination);
    }

    vaState.isStartingMic = false;
    vaState.recordStartTime = Date.now();
    setVoiceAgentStatus('listening');

    const freqData = new Uint8Array(vaState.analyserNode.frequencyBinCount);
    function updateOrbVolume() {
      if (vaState.status !== 'listening') return;
      vaState.analyserNode.getByteFrequencyData(freqData);
      let sum = 0;
      for (let i = 0; i < freqData.length; i++) sum += freqData[i];
      const avg = sum / freqData.length;
      const scale = 1.0 + Math.min(avg / 90.0, 0.45);
      if (voiceOrb) voiceOrb.style.transform = `scale(${scale.toFixed(3)})`;
      vaState.volumeRafId = requestAnimationFrame(updateOrbVolume);
    }
    vaState.volumeRafId = requestAnimationFrame(updateOrbVolume);
  }

  // 2. Stop Recording Mic & Process End-to-End
  async function stopVaListeningAndProcess() {
    cleanupAudioInput();

    const durationMs = Date.now() - vaState.recordStartTime;
    const nativeRate = vaState.recordAudioCtx ? vaState.recordAudioCtx.sampleRate : 44100;
    if (vaState.recordAudioCtx) {
      vaState.recordAudioCtx.close();
      vaState.recordAudioCtx = null;
    }

    if (durationMs < 400 || vaState.pcmChunks.length === 0) {
      showToast('Recording too short (tap and hold to speak)', 'warning', 2500);
      setVoiceAgentStatus('idle');
      return;
    }

    const totalLen = vaState.pcmChunks.reduce((s, c) => s + c.length, 0);
    const merged = new Float32Array(totalLen);
    let pos = 0;
    for (const chunk of vaState.pcmChunks) {
      merged.set(chunk, pos);
      pos += chunk.length;
    }

    const TARGET_RATE = 16000;
    const resampled = resampleLinear(merged, nativeRate, TARGET_RATE);
    const wavBlob = encodeWav(resampled, TARGET_RATE);
    const wavFile = new File([wavBlob], 'va_user.wav', { type: 'audio/wav' });

    // Step A: Transcribe with Whisper
    setVoiceAgentStatus('transcribing');
    vaState.activeController = new AbortController();

    const whisperModel = state.models.find(m => m.arch === 'whisper');
    const formData = new FormData();
    formData.append('file', wavFile);
    if (whisperModel) formData.append('model', whisperModel.id);

    let transcribedText = '';
    try {
      const sttRes = await fetch('/v1/audio/transcriptions', {
        method: 'POST',
        body: formData,
        signal: vaState.activeController.signal
      });

      if (!sttRes.ok) throw new Error(`STT HTTP ${sttRes.status}`);
      const sttData = await sttRes.json();
      transcribedText = (sttData.text || '').trim();
    } catch (err) {
      if (err.name === 'AbortError') return;
      showToast(`Transcription error: ${err.message}`, 'error');
      setVoiceAgentStatus('idle');
      return;
    }

    if (!transcribedText) {
      showToast('No speech detected. Please try speaking again.', 'warning', 2500);
      setVoiceAgentStatus('idle');
      return;
    }

    appendVaMessage('user', transcribedText);
    vaState.history.push({ role: 'user', content: transcribedText });

    // Step B & C: Stream LLM & Pipeline into Kokoro TTS
    await streamChatAndPipelineTts();
  }

  // 3. Stream Chat & Sentence-Pipelined TTS
  async function streamChatAndPipelineTts() {
    setVoiceAgentStatus('thinking');
    vaState.requestStartTime = performance.now();
    vaState.firstTokenTime = 0;

    const assistantMsg = appendVaMessage('assistant', '');
    vaState.activeAssistantBubble = assistantMsg.bubble;
    vaState.activeAssistantBubble.innerHTML = '<span class="typing-indicator"><span></span><span></span><span></span></span>';

    try {
      if (!vaState.playbackAudioCtx || vaState.playbackAudioCtx.state === 'closed') {
        vaState.playbackAudioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
      }
      if (vaState.playbackAudioCtx.state === 'suspended') {
        await vaState.playbackAudioCtx.resume();
      }
    } catch (e) {
      vaState.playbackAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }

    const myRun = ++vaState.runId;
    vaState.nextPlayTime = vaState.playbackAudioCtx.currentTime + 0.05;
    vaState.scheduledSources = [];
    vaState.ttsQueue = [];
    vaState.isTtsProcessing = false;
    vaState.llmStreamDone = false;

    const ttsProcessorPromise = runVaTtsQueueProcessor(myRun);

    vaState.activeController = new AbortController();
    const chatModel = vaModelSelect.value || state.models.find(m => m.arch === 'llama' || m.arch === 'smollm2' || m.arch === 'qwen3' || m.arch === 'lfm3' || m.arch === 'lfm2_moe' || m.arch === 'nanbeige' || m.arch === 'lfm3_omni' || m.arch === 'gemma4')?.id;

    const messages = [
      {
        role: 'system',
        content: 'You are a friendly, direct, and concise AI voice assistant. Respond naturally in 1-3 spoken sentences. Avoid markdown, tables, bullet points, or code blocks.'
      },
      ...vaState.history
    ];

    let fullAssistantText = '';
    let sentenceBuffer = '';

    try {
      const response = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: chatModel || undefined,
          messages,
          temperature: 0.7,
          max_tokens: 180,
          stream: true,
          enable_thinking: false,
          reasoning_effort: 'none'
        }),
        signal: vaState.activeController.signal
      });

      if (!response.ok) throw new Error(`LLM HTTP ${response.status}`);

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let isFirstToken = true;

      sseLoop: while (true) {
        if (myRun !== vaState.runId) {
          try { reader.cancel(); } catch (_) {}
          return;
        }
        let readResult;
        try {
          readResult = await reader.read();
        } catch (rErr) {
          if (rErr.name === 'AbortError') return;
          throw rErr;
        }
        const { done, value } = readResult;
        if (done) {
          buffer += decoder.decode();
        } else {
          buffer += decoder.decode(value, { stream: true });
        }
        const lines = buffer.split('\n');
        buffer = done ? '' : lines.pop();

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const dataStr = line.slice(6).trim();
          if (dataStr === '[DONE]') break sseLoop;

          try {
            const parsed = JSON.parse(dataStr);
            const delta = parsed.choices?.[0]?.delta?.content || '';
            if (delta) {
              if (isFirstToken) {
                isFirstToken = false;
                vaState.firstTokenTime = performance.now();
                const ttft = Math.round(vaState.firstTokenTime - vaState.requestStartTime);
                if (vaStreamStats) {
                  vaStreamStats.textContent = `TTFT: ${ttft}ms`;
                  vaStreamStats.classList.remove('hidden');
                }
                vaState.activeAssistantBubble.textContent = '';
                vaState.activeSoundwave = document.createElement('span');
                vaState.activeSoundwave.className = 'va-soundwave';
                vaState.activeSoundwave.innerHTML = '<span></span><span></span><span></span>';
                vaState.activeAssistantBubble.appendChild(vaState.activeSoundwave);
              }

              fullAssistantText += delta;
              sentenceBuffer += delta;

              vaState.activeAssistantBubble.textContent = fullAssistantText;
              if (vaState.activeSoundwave) {
                vaState.activeAssistantBubble.appendChild(vaState.activeSoundwave);
              }
              if (vaTranscriptList) vaTranscriptList.scrollTop = vaTranscriptList.scrollHeight;

              // Sentence boundary detection: [.?!;\n]
              const match = sentenceBuffer.match(/^(.*?[\.\?\!\;\n]+)(\s+.*|$)/s);
              if (match) {
                const completedSentence = match[1].trim();
                sentenceBuffer = match[2] || '';
                if (completedSentence.length > 2) {
                  vaState.ttsQueue.push(completedSentence);
                }
              }
            }
          } catch (_) {}
        }
        if (done) break;
      }

      if (sentenceBuffer.trim().length > 0) {
        vaState.ttsQueue.push(sentenceBuffer.trim());
        sentenceBuffer = '';
      }

      vaState.llmStreamDone = true;
      vaState.history.push({ role: 'assistant', content: fullAssistantText });

    } catch (err) {
      vaState.llmStreamDone = true;
      if (err.name === 'AbortError') return;
      console.error('Voice chat error:', err);
      if (vaState.activeAssistantBubble) {
        vaState.activeAssistantBubble.textContent = `[Error: ${err.message}]`;
      }
    }

    await ttsProcessorPromise;
  }

  // 4. Background Sentence-by-Sentence TTS Queue Processor
  async function runVaTtsQueueProcessor(myRun) {
    const kokoroModel = state.models.find(m => m.arch === 'kokoro');
    const voice = vaVoiceSelect ? vaVoiceSelect.value : 'af_bella';
    const speed = vaSpeedSlider ? parseFloat(vaSpeedSlider.value) : 1.0;

    while (!vaState.llmStreamDone || vaState.ttsQueue.length > 0) {
      if (myRun !== vaState.runId) return;
      if (vaState.ttsQueue.length === 0) {
        await new Promise(r => setTimeout(r, 25));
        if (myRun !== vaState.runId) return;
        continue;
      }

      const sentence = vaState.ttsQueue.shift();
      if (!sentence) continue;
      if (myRun !== vaState.runId) return;

      try {
        const response = await fetch('/v1/audio/speech', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: kokoroModel ? kokoroModel.id : undefined,
            input: sentence,
            voice,
            speed,
            stream: true,
            response_format: 'pcm'
          }),
          signal: vaState.activeController ? vaState.activeController.signal : undefined
        });

        if (!response.ok) throw new Error(`TTS HTTP ${response.status}`);

        const reader = response.body.getReader();
        let leftoverByte = null;

        while (true) {
          if (myRun !== vaState.runId) {
            try { reader.cancel(); } catch (_) {}
            return;
          }
          let readResult;
          try {
            readResult = await reader.read();
          } catch (rErr) {
            if (rErr.name === 'AbortError') return;
            throw rErr;
          }
          const { done, value } = readResult;
          if (done) break;
          if (!value || value.length === 0) continue;
          if (myRun !== vaState.runId) return;

          if (vaState.status !== 'speaking') {
            setVoiceAgentStatus('speaking');
          }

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

          const numSamples = raw.length / 2;
          const dataView = new DataView(raw.buffer, raw.byteOffset, raw.length);
          const floatSamples = new Float32Array(numSamples);
          for (let i = 0; i < numSamples; i++) {
            floatSamples[i] = dataView.getInt16(i * 2, true) / 32768.0;
          }

          if (!vaState.playbackAudioCtx || myRun !== vaState.runId) continue;
          const audioBuf = vaState.playbackAudioCtx.createBuffer(1, floatSamples.length, 24000);
          audioBuf.getChannelData(0).set(floatSamples);

          const srcNode = vaState.playbackAudioCtx.createBufferSource();
          srcNode.buffer = audioBuf;
          srcNode.connect(vaState.playbackAudioCtx.destination);

          const startTime = Math.max(vaState.playbackAudioCtx.currentTime, vaState.nextPlayTime);
          srcNode.start(startTime);
          vaState.nextPlayTime = startTime + audioBuf.duration;
          vaState.scheduledSources.push(srcNode);
        }
      } catch (err) {
        if (err.name === 'AbortError' || myRun !== vaState.runId) return;
        console.warn('TTS streaming sentence error:', err.message);
      }
    }

    if (myRun !== vaState.runId) return;

    if (vaState.playbackAudioCtx) {
      const waitRemainingMs = Math.max(0, (vaState.nextPlayTime - vaState.playbackAudioCtx.currentTime) * 1000);
      if (waitRemainingMs > 0) {
        await new Promise(r => setTimeout(r, waitRemainingMs + 50));
      }
    }

    if (myRun !== vaState.runId) return;

    if (vaState.status === 'speaking' || vaState.status === 'thinking') {
      if (vaState.activeSoundwave) {
        vaState.activeSoundwave.remove();
        vaState.activeSoundwave = null;
      }
      setVoiceAgentStatus('idle');
    }
  }

  // 5. Interrupt Voice Agent
  function interruptVoiceAgent() {
    vaState.runId++;
    vaState.llmStreamDone = true;

    if (vaState.activeController) {
      vaState.activeController.abort();
      vaState.activeController = null;
    }

    for (const src of vaState.scheduledSources) {
      try { src.stop(); } catch (_) {}
    }
    vaState.scheduledSources = [];
    vaState.ttsQueue = [];
    vaState.nextPlayTime = 0;

    cleanupAudioInput();
    if (vaState.recordAudioCtx) {
      try { vaState.recordAudioCtx.close(); } catch (_) {}
      vaState.recordAudioCtx = null;
    }

    if (vaState.activeSoundwave) {
      vaState.activeSoundwave.remove();
      vaState.activeSoundwave = null;
    }

    setVoiceAgentStatus('idle', 'Ready to Talk (Interrupted)');
  }
}
