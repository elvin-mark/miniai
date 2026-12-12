// miniai Web UI — Chat Multimodal Attachments & Voice Recording

import { showToast } from '../toast.js';
import { encodeWav, resampleLinear } from '../audio.js';

export function initChatAttachments({
  chatAttachmentPreviewBar, btnChatAttachImage, chatFileImage,
  btnChatRecordAudio, btnChatAudioLabel, btnChatUploadAudio,
  chatFileAudio, chatVoiceResponseToggle, chatInput
}) {
  // Multimodal Attachments & Voice State
  let attachedImage = null; // { name: string, dataUrl: string }
  let attachedAudio = null; // { name: string, dataUrl: string }
  let isRecordingVoice = false;
  let micMediaStream = null;
  let micAudioCtx = null;
  let micScriptNode = null;
  let micPcmChunks = [];
  let micRecordStartTime = 0;

  try {
    const savedVoicePref = localStorage.getItem('miniai_chat_voice_response');
    if (chatVoiceResponseToggle) {
      if (savedVoicePref !== null) {
        chatVoiceResponseToggle.checked = savedVoicePref === 'true';
      } else {
        chatVoiceResponseToggle.checked = true;
      }
      chatVoiceResponseToggle.addEventListener('change', () => {
        localStorage.setItem('miniai_chat_voice_response', chatVoiceResponseToggle.checked ? 'true' : 'false');
      });
    }
  } catch (_) {}

  function renderAttachmentPreviewBar() {
    if (!chatAttachmentPreviewBar) return;
    chatAttachmentPreviewBar.innerHTML = '';
    if (!attachedImage && !attachedAudio) {
      chatAttachmentPreviewBar.classList.add('hidden');
      return;
    }
    chatAttachmentPreviewBar.classList.remove('hidden');

    if (attachedImage) {
      const chip = document.createElement('div');
      chip.className = 'chat-attachment-chip is-image';
      chip.title = attachedImage.name || 'Attached image';
      const thumb = document.createElement('img');
      thumb.className = 'chat-attachment-thumb';
      thumb.src = attachedImage.dataUrl;
      thumb.alt = attachedImage.name || 'Image';
      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'chat-attachment-remove';
      removeBtn.title = 'Remove image';
      removeBtn.setAttribute('aria-label', 'Remove attached image');
      removeBtn.innerHTML = '&times;';
      removeBtn.addEventListener('click', () => {
        attachedImage = null;
        if (chatFileImage) chatFileImage.value = '';
        renderAttachmentPreviewBar();
      });
      chip.appendChild(thumb);
      chip.appendChild(removeBtn);
      chatAttachmentPreviewBar.appendChild(chip);
    }

    if (attachedAudio) {
      const chip = document.createElement('div');
      chip.className = 'chat-attachment-chip';
      const icon = document.createElement('span');
      icon.innerHTML = '<svg class="icon-svg xs" aria-hidden="true"><use href="#i-music"></use></svg>';
      const label = document.createElement('span');
      label.className = 'chat-attachment-label';
      label.textContent = attachedAudio.name || 'Audio clip';
      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'chat-attachment-remove';
      removeBtn.title = 'Remove audio';
      removeBtn.setAttribute('aria-label', 'Remove attached audio');
      removeBtn.innerHTML = '&times;';
      removeBtn.addEventListener('click', () => {
        attachedAudio = null;
        if (chatFileAudio) chatFileAudio.value = '';
        renderAttachmentPreviewBar();
      });
      chip.appendChild(icon);
      chip.appendChild(label);
      chip.appendChild(removeBtn);
      chatAttachmentPreviewBar.appendChild(chip);
    }
  }

  function attachImageFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      showToast('Please select a valid image file', 'warning');
      return;
    }
    const reader = new FileReader();
    reader.onload = e => {
      attachedImage = {
        name: file.name || 'image.png',
        dataUrl: e.target.result
      };
      renderAttachmentPreviewBar();
      showToast('Image attached', 'info', 1200);
    };
    reader.readAsDataURL(file);
  }

  function attachAudioFile(file) {
    if (!file || (!file.type.startsWith('audio/') && !file.name.match(/\.(wav|mp3|ogg|flac|m4a)$/i))) {
      showToast('Please select a valid audio file (WAV, MP3, etc.)', 'warning');
      return;
    }
    const reader = new FileReader();
    reader.onload = e => {
      attachedAudio = {
        name: file.name || 'audio.wav',
        dataUrl: e.target.result
      };
      renderAttachmentPreviewBar();
      showToast('Audio attached', 'info', 1200);
    };
    reader.readAsDataURL(file);
  }

  let isStartingVoice = false;

  async function startVoiceRecording() {
    if (isRecordingVoice || isStartingVoice) return;
    isStartingVoice = true;
    try {
      micMediaStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    } catch (err) {
      isStartingVoice = false;
      showToast('Microphone access denied: ' + err.message, 'error');
      return;
    }

    isStartingVoice = false;
    isRecordingVoice = true;
    micPcmChunks = [];
    micRecordStartTime = performance.now();

    if (btnChatRecordAudio) {
      btnChatRecordAudio.classList.add('recording');
    }
    if (btnChatAudioLabel) {
      btnChatAudioLabel.textContent = 'Stop (0s)';
    }

    micAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const localCtx = micAudioCtx;
    const source = localCtx.createMediaStreamSource(micMediaStream);

    const workletCode = `
      class MiniaiMicProcessor extends AudioWorkletProcessor {
        process(inputs) {
          const ch = inputs?.[0]?.[0];
          if (ch && ch.length) this.port.postMessage(new Float32Array(ch));
          return true;
        }
      }
      registerProcessor('miniai-mic-processor', MiniaiMicProcessor);
    `;

    let usedWorklet = false;
    if (localCtx.audioWorklet) {
      let blobUrl = null;
      try {
        blobUrl = URL.createObjectURL(new Blob([workletCode], { type: 'application/javascript' }));
        await localCtx.audioWorklet.addModule(blobUrl);
        if (!isRecordingVoice || micAudioCtx !== localCtx) return;
        const workletNode = new AudioWorkletNode(localCtx, 'miniai-mic-processor');
        workletNode.port.onmessage = e => {
          if (!isRecordingVoice) return;
          micPcmChunks.push(e.data);
          const elapsedSec = Math.floor((performance.now() - micRecordStartTime) / 1000);
          if (btnChatAudioLabel) {
            btnChatAudioLabel.textContent = `Stop (${elapsedSec}s)`;
          }
        };
        source.connect(workletNode);
        micScriptNode = workletNode;
        usedWorklet = true;
      } catch (_) {
        usedWorklet = false;
      } finally {
        if (blobUrl) URL.revokeObjectURL(blobUrl);
      }
    }

    if (!isRecordingVoice || micAudioCtx !== localCtx) return;

    if (!usedWorklet) {
      micScriptNode = localCtx.createScriptProcessor(4096, 1, 1);
      micScriptNode.onaudioprocess = e => {
        if (!isRecordingVoice) return;
        const input = e.inputBuffer.getChannelData(0);
        micPcmChunks.push(new Float32Array(input));
        const elapsedSec = Math.floor((performance.now() - micRecordStartTime) / 1000);
        if (btnChatAudioLabel) {
          btnChatAudioLabel.textContent = `Stop (${elapsedSec}s)`;
        }
      };
      source.connect(micScriptNode);
      micScriptNode.connect(micAudioCtx.destination);
    }
  }

  async function stopVoiceRecording() {
    if (!isRecordingVoice) return;
    isRecordingVoice = false;

    if (btnChatRecordAudio) {
      btnChatRecordAudio.classList.remove('recording');
    }
    if (btnChatAudioLabel) {
      btnChatAudioLabel.textContent = 'Record Voice';
    }

    if (micMediaStream) {
      micMediaStream.getTracks().forEach(t => t.stop());
      micMediaStream = null;
    }
    if (micScriptNode) {
      micScriptNode.disconnect();
      micScriptNode = null;
    }

    const sampleRate = micAudioCtx ? micAudioCtx.sampleRate : 44100;
    if (micAudioCtx) {
      try { await micAudioCtx.close(); } catch (_) {}
      micAudioCtx = null;
    }

    if (micPcmChunks.length === 0) return;

    let totalSamples = 0;
    for (const c of micPcmChunks) totalSamples += c.length;
    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const c of micPcmChunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    micPcmChunks = [];

    const targetRate = 16000;
    const resampled = resampleLinear(merged, sampleRate, targetRate);
    const wavBytes = encodeWav(resampled, targetRate);
    const blob = new Blob([wavBytes], { type: 'audio/wav' });

    const reader = new FileReader();
    reader.onload = e => {
      attachedAudio = {
        name: 'voice_recording.wav',
        dataUrl: e.target.result
      };
      renderAttachmentPreviewBar();
      showToast('Voice message recorded', 'success', 1500);
    };
    reader.readAsDataURL(blob);
  }

  if (btnChatRecordAudio) {
    btnChatRecordAudio.addEventListener('click', () => {
      if (isRecordingVoice) {
        stopVoiceRecording();
      } else {
        startVoiceRecording();
      }
    });
  }

  if (btnChatAttachImage && chatFileImage) {
    btnChatAttachImage.addEventListener('click', () => chatFileImage.click());
    chatFileImage.addEventListener('change', e => {
      if (e.target.files && e.target.files[0]) {
        attachImageFile(e.target.files[0]);
      }
    });
  }

  if (btnChatUploadAudio && chatFileAudio) {
    btnChatUploadAudio.addEventListener('click', () => chatFileAudio.click());
    chatFileAudio.addEventListener('change', e => {
      if (e.target.files && e.target.files[0]) {
        attachAudioFile(e.target.files[0]);
      }
    });
  }

  if (chatInput) {
    chatInput.addEventListener('paste', e => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i++) {
        if (items[i].type.startsWith('image/')) {
          const file = items[i].getAsFile();
          if (file) {
            e.preventDefault();
            attachImageFile(file);
            break;
          }
        }
      }
    });

    chatInput.addEventListener('dragover', e => {
      e.preventDefault();
    });

    chatInput.addEventListener('drop', e => {
      e.preventDefault();
      const files = e.dataTransfer?.files;
      if (!files || files.length === 0) return;
      for (let i = 0; i < files.length; i++) {
        const file = files[i];
        if (file.type.startsWith('image/')) {
          attachImageFile(file);
          break;
        } else if (file.type.startsWith('audio/') || file.name.match(/\.(wav|mp3|ogg|flac|m4a)$/i)) {
          attachAudioFile(file);
          break;
        }
      }
    });
  }

  return {
    hasAttachment: () => !!(attachedImage || attachedAudio),
    consume: () => {
      const img = attachedImage ? attachedImage.dataUrl : null;
      const aud = attachedAudio ? attachedAudio.dataUrl : null;
      attachedImage = null;
      attachedAudio = null;
      if (chatFileImage) chatFileImage.value = '';
      if (chatFileAudio) chatFileAudio.value = '';
      renderAttachmentPreviewBar();
      return { image: img, audio: aud };
    }
  };
}
