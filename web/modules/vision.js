/**
 * miniai — Vision Detection, Classification & Camera Capture Module
 *
 * Encapsulates:
 * - Object detection (YOLOS) with canvas bounding box drawing & interactive card list
 * - VLM image description & QA streaming (SmolVLM)
 * - Zero-shot image classification (CLIP)
 * - Standard ImageNet classification (ViT)
 * - Camera capture and live stream object detection
 */

import { showToast } from './toast.js';
import { escapeHtml, setButtonLoading, copyTextToClipboard } from './utils.js';

export function initVision(state) {
  // DOM Elements — Vision Detection Tab
  const visionDropZone = document.getElementById('vision-drop-zone');
  const visionFileInput = document.getElementById('vision-file-input');
  const visionCanvasContainer = document.getElementById('vision-canvas-container');
  const visionCanvas = document.getElementById('vision-canvas');
  const btnDetectObjects = document.getElementById('btn-detect-objects');
  const visionResult = document.getElementById('vision-result');
  const visionDetCount = document.getElementById('vision-det-count');
  const visionDetectionsList = document.getElementById('vision-detections-list');
  const visionModelSelect = document.getElementById('vision-model-select');
  const visionZeroShotGroup = document.getElementById('vision-zero-shot-group');
  const visionVlmGroup = document.getElementById('vision-vlm-group');
  const visionVlmPrompt = document.getElementById('vision-vlm-prompt');
  const btnVlmPromptPreset = document.getElementById('btn-vlm-prompt-preset');
  const visionVlmBadges = document.getElementById('vision-vlm-badges');
  const vlmTokensBadge = document.getElementById('vlm-tokens-badge');
  const btnCopyVlm = document.getElementById('btn-copy-vlm');
  const visionVlmText = document.getElementById('vision-vlm-text');
  const visionThresholdGroup = document.getElementById('vision-threshold-group');
  const visionCanvasHint = document.getElementById('vision-canvas-hint');

  // DOM Elements — Camera Capture
  const btnCameraOpen = document.getElementById('btn-camera-open');
  const btnCameraCapture = document.getElementById('btn-camera-capture');
  const btnCameraStream = document.getElementById('btn-camera-stream');
  const btnCameraClose = document.getElementById('btn-camera-close');
  const cameraPreviewContainer = document.getElementById('camera-preview-container');
  const cameraVideo = document.getElementById('camera-video');
  const cameraStreamStats = document.getElementById('camera-stream-stats');
  const liveFpsBadge = document.getElementById('live-fps-badge');
  const liveLatencyBadge = document.getElementById('live-latency-badge');
  const cameraCaptureInput = document.getElementById('camera-capture-input');

  let loadedImageObj = null;
  let currentVisionSource = null;
  let currentVisionDetections = [];
  let hoveredDetectionIdx = -1;
  let selectedDetectionIdx = -1;
  let cameraStream = null;
  let isLiveStreaming = false;
  let lastLiveDetLabelsSig = null;

  const DETECTION_COLORS = ['#3b82f6', '#22c55e', '#ef4444', '#f59e0b', '#8b5cf6', '#ec4899', '#06b6d4'];

  function getVisionModelMode() {
    const selectedModelId = visionModelSelect ? visionModelSelect.value : '';
    const selectedModel = state.models.find(m => m.id === selectedModelId);
    if (selectedModel) {
      if (selectedModel.arch === 'smolvlm' || selectedModel.arch === 'lfm3_omni' || selectedModel.arch === 'gemma4') return 'smolvlm';
      if (selectedModel.arch === 'clip') return 'clip';
      if (selectedModel.arch === 'vit') return 'vit';
      return 'yolos';
    }
    if (state.models.some(m => m.arch === 'smolvlm' || m.arch === 'lfm3_omni' || m.arch === 'gemma4') && !state.models.some(x => x.arch === 'yolos' || x.arch === 'vit' || x.arch === 'clip')) {
      return 'smolvlm';
    }
    if (state.models.some(m => m.arch === 'clip') && !state.models.some(x => x.arch === 'yolos' || x.arch === 'vit')) {
      return 'clip';
    }
    if (state.models.some(m => m.arch === 'vit') && !state.models.some(x => x.arch === 'yolos')) {
      return 'vit';
    }
    return 'yolos';
  }

  function updateVisionUIForModel() {
    const mode = getVisionModelMode();
    if (visionZeroShotGroup) {
      if (mode === 'clip') {
        visionZeroShotGroup.classList.remove('hidden');
      } else {
        visionZeroShotGroup.classList.add('hidden');
      }
    }
    if (visionVlmGroup) {
      if (mode === 'smolvlm') {
        visionVlmGroup.classList.remove('hidden');
      } else {
        visionVlmGroup.classList.add('hidden');
      }
    }
    if (visionThresholdGroup) {
      if (mode === 'clip' || mode === 'vit' || mode === 'smolvlm') {
        visionThresholdGroup.style.opacity = '0.4';
        visionThresholdGroup.style.pointerEvents = 'none';
      } else {
        visionThresholdGroup.style.opacity = '1';
        visionThresholdGroup.style.pointerEvents = 'auto';
      }
    }
    if (btnDetectObjects && !btnDetectObjects.disabled) {
      if (mode === 'smolvlm') {
        btnDetectObjects.textContent = 'Ask SmolVLM / Describe Image';
      } else if (mode === 'clip') {
        btnDetectObjects.textContent = 'Run Zero-Shot Classification';
      } else if (mode === 'vit') {
        btnDetectObjects.textContent = 'Run Classification';
      } else {
        btnDetectObjects.textContent = 'Run Object Detection';
      }
    }

    if (btnCameraStream) {
      if (mode === 'yolos') {
        btnCameraStream.disabled = false;
        btnCameraStream.style.opacity = '1';
        btnCameraStream.removeAttribute('disabled');
        btnCameraStream.title = 'Live Stream Object Detection';
      } else {
        btnCameraStream.disabled = true;
        btnCameraStream.style.opacity = '0.4';
        btnCameraStream.setAttribute('disabled', '');
        btnCameraStream.title = 'Live streaming is only supported for Object Detection (YOLOS)';
        if (isLiveStreaming) {
          stopLiveStream();
        }
      }
    }
  }

  const VLM_SUGGESTIONS = [
    "Describe this image in detail.",
    "What are the main objects and subjects visible here?",
    "Explain the actions and interactions occurring in this scene.",
    "Is there any text in this image? If so, transcribe it verbatim.",
    "Provide a concise caption for this image.",
    "What is the mood, lighting, and setting of this scene?"
  ];
  let vlmSuggestionIdx = 0;
  if (btnVlmPromptPreset) {
    btnVlmPromptPreset.addEventListener('click', () => {
      vlmSuggestionIdx = (vlmSuggestionIdx + 1) % VLM_SUGGESTIONS.length;
      if (visionVlmPrompt) {
        visionVlmPrompt.value = VLM_SUGGESTIONS[vlmSuggestionIdx];
        visionVlmPrompt.focus();
      }
    });
  }

  if (btnCopyVlm) {
    btnCopyVlm.addEventListener('click', async () => {
      const text = visionVlmText ? visionVlmText.textContent : '';
      if (!text) return;
      const ok = await copyTextToClipboard(text);
      showToast(ok ? 'Generated text copied to clipboard!' : 'Failed to copy to clipboard', ok ? 'success' : 'error');
    });
  }

  if (visionModelSelect) {
    visionModelSelect.addEventListener('change', updateVisionUIForModel);
  }

  function setVisionFile(file) {
    if (!file) return;
    if (file.type && !file.type.startsWith('image/')) {
      showToast('Please upload a valid image file (JPEG, PNG, or BMP).', 'error');
      return;
    }
    state.selectedVisionFile = file;
    if (state.visionImageUrl) URL.revokeObjectURL(state.visionImageUrl);
    state.visionImageUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      loadedImageObj = img;
      currentVisionSource = img;
      currentVisionDetections = [];
      hoveredDetectionIdx = -1;
      selectedDetectionIdx = -1;
      if (visionCanvasHint) visionCanvasHint.classList.add('hidden');
      visionCanvas.width = img.width;
      visionCanvas.height = img.height;
      visionCanvas.getContext('2d').drawImage(img, 0, 0);
      visionCanvasContainer.classList.remove('hidden');
      btnDetectObjects.disabled = false;
      updateVisionUIForModel();
      visionResult.classList.add('hidden');
    };
    img.onerror = () => {
      showToast('Failed to load image file.', 'error');
    };
    img.src = state.visionImageUrl;
  }

  const SAMPLE_VISION_IMAGES = {
    cats: {
      file: 'cats.jpg',
      label: 'Animals',
      clipLabels: 'cat, kitten, dog, pet, feline, animal',
      vlmPrompt: 'What animals are in this image, and what are they doing?'
    },
    street: {
      file: 'street.jpg',
      label: 'Street Scene',
      clipLabels: 'car, vehicle, pedestrian, street, road, bicycle, building',
      vlmPrompt: 'Describe the vehicles, pedestrians, and overall scene in detail.'
    },
    document: {
      file: 'document.jpg',
      label: 'Document',
      clipLabels: 'invoice, receipt, contract, document, text, paper',
      vlmPrompt: 'Transcribe and summarize the text visible in this document.'
    },
    room: {
      file: 'room.jpg',
      label: 'Indoor Room',
      clipLabels: 'laptop, sofa, chair, indoor plant, desk, room, television',
      vlmPrompt: 'Describe the furniture, arrangement, and lighting in this room.'
    }
  };

  if (visionDropZone) {
    visionDropZone.addEventListener('click', e => {
      if (!e.target.closest('.btn-sample-card')) {
        visionFileInput.click();
      }
    });

    visionDropZone.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') {
        if (!e.target.closest('.btn-sample-card')) {
          e.preventDefault();
          visionFileInput.click();
        }
      }
    });

    visionDropZone.addEventListener('dragover', e => {
      e.preventDefault();
      visionDropZone.classList.add('drag-over');
    });

    visionDropZone.addEventListener('dragleave', () => {
      visionDropZone.classList.remove('drag-over');
    });

    visionDropZone.addEventListener('drop', e => {
      e.preventDefault();
      visionDropZone.classList.remove('drag-over');
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        document.querySelectorAll('.btn-sample-card').forEach(b => b.classList.remove('active'));
        setVisionFile(e.dataTransfer.files[0]);
      }
    });
  }

  if (visionFileInput) {
    visionFileInput.addEventListener('change', e => {
      if (e.target.files && e.target.files.length > 0) {
        document.querySelectorAll('.btn-sample-card').forEach(b => b.classList.remove('active'));
        setVisionFile(e.target.files[0]);
        e.target.value = '';
      }
    });
  }

  document.querySelectorAll('.btn-sample-card').forEach(btn => {
    btn.addEventListener('click', async e => {
      e.stopPropagation();
      const sampleKey = btn.dataset.sample;
      const sample = SAMPLE_VISION_IMAGES[sampleKey];
      if (!sample) return;

      document.querySelectorAll('.btn-sample-card').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      btn.style.opacity = '0.7';
      try {
        const response = await fetch(`/samples/${sample.file}`);
        if (!response.ok) throw new Error(`HTTP ${response.status} - Sample not found`);
        const blob = await response.blob();
        setVisionFile(new File([blob], sample.file, { type: 'image/jpeg' }));

        const candidateLabelsInput = document.getElementById('vision-candidate-labels');
        if (candidateLabelsInput && sample.clipLabels) {
          candidateLabelsInput.value = sample.clipLabels;
        }
        if (visionVlmPrompt && sample.vlmPrompt) {
          visionVlmPrompt.value = sample.vlmPrompt;
        }

        showToast(`Loaded ${sample.label} sample image`, 'success', 1500);
      } catch (err) {
        showToast(`Could not load sample: ${err.message}`, 'error');
      } finally {
        btn.style.opacity = '1';
      }
    });
  });

  if (btnDetectObjects) {
    btnDetectObjects.addEventListener('click', async () => {
      if (!state.selectedVisionFile || !loadedImageObj) return;

      const mode = getVisionModelMode();
      let btnText = 'Run Object Detection';
      let loadingText = 'Detecting...';
      if (mode === 'smolvlm') {
        btnText = 'Ask SmolVLM / Describe Image';
        loadingText = 'Generating...';
      } else if (mode === 'clip') {
        btnText = 'Run Zero-Shot Classification';
        loadingText = 'Classifying...';
      } else if (mode === 'vit') {
        btnText = 'Run Classification';
        loadingText = 'Classifying...';
      }
      setButtonLoading(btnDetectObjects, true, loadingText, btnText);

      const thresholdEl = document.getElementById('vision-threshold');
      const threshold = thresholdEl ? parseFloat(thresholdEl.value) : 0.5;
      const model = visionModelSelect ? visionModelSelect.value : '';

      const formData = new FormData();
      formData.append('file', state.selectedVisionFile);
      if (model) formData.append('model', model);

      try {
        if (mode === 'smolvlm') {
          const promptInput = document.getElementById('vision-vlm-prompt');
          const prompt = promptInput ? promptInput.value.trim() : 'Describe this image in detail.';
          formData.append('prompt', prompt || 'Describe this image in detail.');
          formData.append('stream', 'true');

          currentVisionSource = loadedImageObj;
          currentVisionDetections = [];
          hoveredDetectionIdx = -1;
          selectedDetectionIdx = -1;
          if (visionCanvasHint) visionCanvasHint.classList.add('hidden');
          const ctx = visionCanvas.getContext('2d');
          ctx.drawImage(loadedImageObj, 0, 0);

          const titleEl = document.getElementById('vision-result-title') || (visionResult ? visionResult.querySelector('h3') : null);
          if (titleEl) titleEl.textContent = 'SmolVLM Response';
          if (visionDetectionsList) visionDetectionsList.classList.add('hidden');
          if (visionVlmBadges) visionVlmBadges.classList.remove('hidden');
          if (visionVlmText) {
            visionVlmText.classList.remove('hidden');
            visionVlmText.textContent = '';
          }
          if (vlmTokensBadge) vlmTokensBadge.textContent = 'Generating...';
          if (visionResult) visionResult.classList.remove('hidden');

          const response = await fetch('/v1/vlm/generate', { method: 'POST', body: formData });
          if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);

          const contentType = response.headers.get('content-type') || '';
          if (contentType.includes('text/event-stream')) {
            const reader = response.body.getReader();
            const decoder = new TextDecoder('utf-8');
            let accumulated = '';
            let tokenCount = 0;
            let buffer = '';

            sseLoop: while (true) {
              const { done, value } = await reader.read();
              if (done) {
                buffer += decoder.decode();
              } else {
                buffer += decoder.decode(value, { stream: true });
              }
              const lines = buffer.split('\n');
              buffer = done ? '' : (lines.pop() || '');

              for (const line of lines) {
                const trimmed = line.trim();
                if (!trimmed || trimmed.startsWith(':')) continue;
                if (trimmed === 'data: [DONE]') break sseLoop;
                if (trimmed.startsWith('data: ')) {
                  try {
                    const chunk = JSON.parse(trimmed.slice(6));
                    const choice = chunk.choices && chunk.choices[0];
                    const piece = (choice && choice.delta && choice.delta.content !== undefined)
                      ? choice.delta.content
                      : (choice && choice.text !== undefined)
                        ? choice.text
                        : (chunk.text !== undefined)
                          ? chunk.text
                          : '';
                    if (piece) {
                      accumulated += piece;
                      tokenCount++;
                      if (visionVlmText) visionVlmText.textContent = accumulated;
                      if (vlmTokensBadge) vlmTokensBadge.textContent = `${tokenCount} tokens`;
                    }
                    if (chunk.usage && chunk.usage.completion_tokens) {
                      tokenCount = chunk.usage.completion_tokens;
                      if (vlmTokensBadge) vlmTokensBadge.textContent = `${tokenCount} tokens`;
                    }
                  } catch (e) {
                    // ignore JSON parse error for partial chunk
                  }
                }
              }
              if (done) break;
            }
            if (visionVlmText && !accumulated) {
              visionVlmText.textContent = '(No text generated)';
            }
          } else {
            const data = await response.json();
            const text = data.text || '';
            if (visionVlmText) visionVlmText.textContent = text;
            if (vlmTokensBadge) vlmTokensBadge.textContent = `${data.tokens || 0} tokens`;
          }
        } else if (mode === 'clip') {
          const candidateLabelsInput = document.getElementById('vision-candidate-labels');
          const candidateLabels = candidateLabelsInput ? candidateLabelsInput.value.trim() : '';
          if (!candidateLabels) {
            throw new Error('Please enter at least one candidate text label.');
          }
          formData.append('candidate_labels', candidateLabels);
          const response = await fetch('/v1/vision/zero-shot', { method: 'POST', body: formData });
          if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);
          const data = await response.json();
          renderVisionZeroShot(loadedImageObj, data.results || []);
        } else if (mode === 'vit') {
          const response = await fetch('/v1/vision/classifications?top_k=5', { method: 'POST', body: formData });
          if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);
          const data = await response.json();
          renderVisionClassifications(loadedImageObj, data.classifications || []);
        } else {
          const response = await fetch(`/v1/vision/detections?threshold=${threshold}`, { method: 'POST', body: formData });
          if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);
          const data = await response.json();
          renderVisionDetections(loadedImageObj, data.detections || []);
        }
      } catch (err) {
        showToast(`Vision analysis failed: ${err.message}`, 'error');
      } finally {
        setButtonLoading(btnDetectObjects, false, '', btnText);
      }
    });
  }

  function renderVisionZeroShot(img, results) {
    currentVisionSource = img;
    currentVisionDetections = [];
    hoveredDetectionIdx = -1;
    selectedDetectionIdx = -1;
    if (visionCanvasHint) visionCanvasHint.classList.add('hidden');
    if (visionDetectionsList) visionDetectionsList.classList.remove('hidden');
    if (visionVlmText) visionVlmText.classList.add('hidden');
    if (visionVlmBadges) visionVlmBadges.classList.add('hidden');

    const ctx = visionCanvas.getContext('2d');
    ctx.drawImage(img, 0, 0);

    visionDetectionsList.innerHTML = '';
    visionDetCount.textContent = results.length;

    const titleEl = document.getElementById('vision-result-title') || visionResult.querySelector('h3');
    if (titleEl) titleEl.innerHTML = `Zero-Shot Classifications (<span id="vision-det-count">${results.length}</span>)`;

    const COLORS = ['#3b82f6', '#10b981', '#8b5cf6', '#f59e0b', '#ec4899', '#06b6d4'];
    results.forEach((r, idx) => {
      const color = COLORS[idx % COLORS.length];
      const pct = (r.score * 100).toFixed(2);

      const card = document.createElement('div');
      card.className = 'det-card';
      card.style.borderLeft = `4px solid ${color}`;
      card.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.25rem;">
          <span class="det-label" style="font-weight:600;">#${idx + 1} ${escapeHtml(r.label)}</span>
          <span class="badge badge-info" style="font-size:0.85rem;font-weight:600;">${pct}%</span>
        </div>
        <div style="background:var(--bg-tertiary, #222);height:8px;border-radius:4px;overflow:hidden;margin-top:6px;">
          <div style="background:${color};width:${Math.max(1, pct)}%;height:100%;border-radius:4px;transition:width 0.3s ease;"></div>
        </div>`;
      visionDetectionsList.appendChild(card);
    });

    visionResult.classList.remove('hidden');
  }

  function renderVisionClassifications(img, classifications) {
    currentVisionSource = img;
    currentVisionDetections = [];
    hoveredDetectionIdx = -1;
    selectedDetectionIdx = -1;
    if (visionCanvasHint) visionCanvasHint.classList.add('hidden');
    if (visionDetectionsList) visionDetectionsList.classList.remove('hidden');
    if (visionVlmText) visionVlmText.classList.add('hidden');
    if (visionVlmBadges) visionVlmBadges.classList.add('hidden');

    const ctx = visionCanvas.getContext('2d');
    ctx.drawImage(img, 0, 0);

    visionDetectionsList.innerHTML = '';
    visionDetCount.textContent = classifications.length;

    const titleEl = document.getElementById('vision-result-title') || visionResult.querySelector('h3');
    if (titleEl) titleEl.innerHTML = `Top Classifications (<span id="vision-det-count">${classifications.length}</span>)`;

    const COLORS = ['#3b82f6', '#22c55e', '#8b5cf6', '#f59e0b', '#06b6d4'];
    classifications.forEach((cls, idx) => {
      const color = COLORS[idx % COLORS.length];
      const pct = (cls.score * 100).toFixed(1);

      const card = document.createElement('div');
      card.className = 'det-card';
      card.style.borderLeft = `4px solid ${color}`;
      card.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.25rem;">
          <span class="det-label" style="font-weight:600;">#${idx + 1} ${escapeHtml(cls.label)}</span>
          <span class="badge badge-info">${pct}%</span>
        </div>
        <div style="background:var(--bg-tertiary, #222);height:8px;border-radius:4px;overflow:hidden;margin-top:4px;">
          <div style="background:${color};width:${pct}%;height:100%;border-radius:4px;transition:width 0.3s ease;"></div>
        </div>`;
      visionDetectionsList.appendChild(card);
    });

    visionResult.classList.remove('hidden');
  }

  function drawVisionDetections(activeIdx = -1) {
    if (!currentVisionSource || !visionCanvas) return;
    const ctx = visionCanvas.getContext('2d');
    const width = visionCanvas.width;
    const height = visionCanvas.height;

    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(currentVisionSource, 0, 0, width, height);

    const detections = currentVisionDetections;
    if (!detections || detections.length === 0) return;

    const lineWidth = Math.max(2, Math.round(width / 300));
    const fontSize = Math.max(12, Math.round(width / 60));

    // First pass: draw all non-active bounding boxes
    detections.forEach((det, idx) => {
      if (idx === activeIdx) return;

      ctx.save();
      if (activeIdx >= 0) {
        ctx.globalAlpha = 0.35;
      }

      const color = DETECTION_COLORS[idx % DETECTION_COLORS.length];
      const [xmin, ymin, xmax, ymax] = det.box;
      const w = xmax - xmin, h = ymax - ymin;

      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.strokeRect(xmin, ymin, w, h);

      const labelText = `${det.label} ${(det.score * 100).toFixed(0)}%`;
      ctx.font = `bold ${fontSize}px sans-serif`;
      const textW = ctx.measureText(labelText).width;
      const labelH = fontSize + 8;
      const labelY = (ymin - labelH < 0) ? ymin : ymin - labelH;
      const labelX = Math.min(xmin, Math.max(0, width - (textW + 14)));

      ctx.fillStyle = color;
      ctx.fillRect(labelX, labelY, textW + 10, labelH);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(labelText, labelX + 5, labelY + fontSize);
      ctx.restore();
    });

    // Second pass: draw active highlighted box on top
    if (activeIdx >= 0 && activeIdx < detections.length) {
      const det = detections[activeIdx];
      const color = DETECTION_COLORS[activeIdx % DETECTION_COLORS.length];
      const [xmin, ymin, xmax, ymax] = det.box;
      const w = xmax - xmin, h = ymax - ymin;

      ctx.save();
      ctx.fillStyle = color + '33';
      ctx.fillRect(xmin, ymin, w, h);

      const glowBlur = Math.max(16, Math.round(lineWidth * 4));
      ctx.shadowColor = color;
      ctx.shadowBlur = glowBlur;

      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(3, lineWidth * 2);
      ctx.strokeRect(xmin, ymin, w, h);

      const activeFontSize = fontSize + 2;
      const labelText = `✦ ${det.label.toUpperCase()} ${(det.score * 100).toFixed(1)}%`;
      ctx.font = `bold ${activeFontSize}px sans-serif`;
      const textW = ctx.measureText(labelText).width;
      const labelH = activeFontSize + 10;
      const labelY = (ymin - labelH < 0) ? ymin : ymin - labelH;
      const labelX = Math.min(xmin, Math.max(0, width - (textW + 18)));

      ctx.shadowColor = '#000000';
      ctx.shadowBlur = 10;
      ctx.fillStyle = color;
      ctx.fillRect(labelX, labelY, textW + 14, labelH);

      ctx.shadowBlur = 0;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(labelX, labelY, textW + 14, labelH);

      ctx.fillStyle = '#ffffff';
      ctx.fillText(labelText, labelX + 7, labelY + activeFontSize + 2);
      ctx.restore();
    }
  }

  function getDetectionAtCoordinates(clientX, clientY) {
    if (!visionCanvas || !currentVisionDetections || currentVisionDetections.length === 0) return -1;
    const rect = visionCanvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return -1;

    const scaleX = visionCanvas.width / rect.width;
    const scaleY = visionCanvas.height / rect.height;
    const x = (clientX - rect.left) * scaleX;
    const y = (clientY - rect.top) * scaleY;

    let bestIdx = -1;
    let minArea = Infinity;

    for (let i = 0; i < currentVisionDetections.length; ++i) {
      const [xmin, ymin, xmax, ymax] = currentVisionDetections[i].box;
      const pad = 4;
      if (x >= xmin - pad && x <= xmax + pad && y >= ymin - pad && y <= ymax + pad) {
        const area = (xmax - xmin) * (ymax - ymin);
        if (area < minArea) {
          minArea = area;
          bestIdx = i;
        }
      }
    }
    return bestIdx;
  }

  function highlightCardInList(idx) {
    document.querySelectorAll('.det-card').forEach((card, i) => {
      if (i === idx) {
        card.classList.add('det-card-hovered');
      } else {
        card.classList.remove('det-card-hovered');
      }
    });
  }

  function selectAndScrollToCard(idx) {
    document.querySelectorAll('.det-card').forEach((card, i) => {
      if (i === idx) {
        card.classList.add('det-card-selected');
        card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      } else {
        card.classList.remove('det-card-selected');
      }
    });
  }

  function clearSelectionInList() {
    document.querySelectorAll('.det-card').forEach(card => {
      card.classList.remove('det-card-selected');
      card.classList.remove('det-card-hovered');
    });
  }

  // Canvas Mouse Interaction: Hover & Click
  if (visionCanvas) {
    visionCanvas.addEventListener('mousemove', (e) => {
      if (!currentVisionDetections || currentVisionDetections.length === 0) return;
      const idx = getDetectionAtCoordinates(e.clientX, e.clientY);
      if (idx !== hoveredDetectionIdx) {
        hoveredDetectionIdx = idx;
        if (idx >= 0) {
          visionCanvas.style.cursor = 'pointer';
          drawVisionDetections(idx);
          highlightCardInList(idx);
        } else {
          visionCanvas.style.cursor = 'default';
          drawVisionDetections(selectedDetectionIdx);
          highlightCardInList(selectedDetectionIdx);
        }
      }
    });

    visionCanvas.addEventListener('mouseleave', () => {
      if (!currentVisionDetections || currentVisionDetections.length === 0) return;
      hoveredDetectionIdx = -1;
      visionCanvas.style.cursor = 'default';
      drawVisionDetections(selectedDetectionIdx);
      highlightCardInList(selectedDetectionIdx);
    });

    visionCanvas.addEventListener('click', (e) => {
      if (!currentVisionDetections || currentVisionDetections.length === 0) return;
      const idx = getDetectionAtCoordinates(e.clientX, e.clientY);
      if (idx >= 0) {
        if (selectedDetectionIdx === idx) {
          selectedDetectionIdx = -1;
          drawVisionDetections(-1);
          clearSelectionInList();
        } else {
          selectedDetectionIdx = idx;
          drawVisionDetections(idx);
          selectAndScrollToCard(idx);
        }
      } else {
        selectedDetectionIdx = -1;
        drawVisionDetections(-1);
        clearSelectionInList();
      }
    });
  }

  function buildVisionDetectionCards() {
    if (!visionDetectionsList) return;
    visionDetectionsList.innerHTML = '';
    if (visionDetCount) visionDetCount.textContent = currentVisionDetections.length;

    const titleEl = document.getElementById('vision-result-title') || (visionResult ? visionResult.querySelector('h3') : null);
    if (titleEl) titleEl.innerHTML = `Detected Objects (<span id="vision-det-count">${currentVisionDetections.length}</span>)`;

    if (visionCanvasHint) {
      if (currentVisionDetections.length > 0) {
        visionCanvasHint.classList.remove('hidden');
      } else {
        visionCanvasHint.classList.add('hidden');
      }
    }

    currentVisionDetections.forEach((det, idx) => {
      const color = DETECTION_COLORS[idx % DETECTION_COLORS.length];
      const [xmin, ymin, xmax, ymax] = det.box;

      const card = document.createElement('div');
      card.className = 'det-card';
      card.id = `det-card-${idx}`;
      card.dataset.detIdx = idx;
      card.style.borderLeft = `4px solid ${color}`;
      card.setAttribute('tabindex', '0');
      card.setAttribute('role', 'button');
      card.setAttribute('aria-label', `${det.label}, ${(det.score * 100).toFixed(0)}% confidence`);

      card.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="det-label">${escapeHtml(det.label)}</span>
          <span class="badge" style="background:${color}22;color:${color};font-size:0.75rem;padding:2px 6px;border-radius:4px;font-weight:600;">#${idx + 1}</span>
        </div>
        <span class="det-score">${(det.score * 100).toFixed(1)}% confidence</span>
        <span class="det-box">[${xmin.toFixed(0)}, ${ymin.toFixed(0)}, ${xmax.toFixed(0)}, ${ymax.toFixed(0)}]</span>`;

      card.addEventListener('mouseenter', () => {
        hoveredDetectionIdx = idx;
        drawVisionDetections(idx);
        highlightCardInList(idx);
      });

      card.addEventListener('mouseleave', () => {
        hoveredDetectionIdx = -1;
        drawVisionDetections(selectedDetectionIdx);
        highlightCardInList(selectedDetectionIdx);
      });

      card.addEventListener('click', () => {
        if (selectedDetectionIdx === idx) {
          selectedDetectionIdx = -1;
          drawVisionDetections(-1);
          clearSelectionInList();
        } else {
          selectedDetectionIdx = idx;
          drawVisionDetections(idx);
          selectAndScrollToCard(idx);
        }
      });

      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          card.click();
        }
      });

      visionDetectionsList.appendChild(card);
    });

    if (visionResult) visionResult.classList.remove('hidden');
  }

  function renderVisionFrame(img, detections) {
    currentVisionSource = img;
    currentVisionDetections = detections || [];
    if (visionDetectionsList) visionDetectionsList.classList.remove('hidden');
    if (visionVlmText) visionVlmText.classList.add('hidden');
    if (visionVlmBadges) visionVlmBadges.classList.add('hidden');

    drawVisionDetections(hoveredDetectionIdx !== -1 ? hoveredDetectionIdx : selectedDetectionIdx);
  }

  function renderVisionDetections(img, detections) {
    currentVisionSource = img;
    currentVisionDetections = detections || [];
    hoveredDetectionIdx = -1;
    selectedDetectionIdx = -1;
    if (visionDetectionsList) visionDetectionsList.classList.remove('hidden');
    if (visionVlmText) visionVlmText.classList.add('hidden');
    if (visionVlmBadges) visionVlmBadges.classList.add('hidden');

    drawVisionDetections(-1);
    buildVisionDetectionCards();
  }

  // ── Camera Capture Subsystem ──────────────────────────────────────────────
  if (cameraCaptureInput) {
    cameraCaptureInput.addEventListener('change', e => {
      if (e.target.files && e.target.files.length > 0) {
        setVisionFile(e.target.files[0]);
        showToast('Photo captured from device camera!', 'success', 2500);
      }
    });
  }

  let cameraRequestId = 0;

  async function openCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (cameraCaptureInput) {
        showToast('Live video streaming requires HTTPS or localhost. Opening device camera to snap photo...', 'info', 3500);
        cameraCaptureInput.click();
        return;
      }
      showToast('Camera access requires HTTPS or localhost (browser security policy).', 'error', 5000);
      return;
    }

    const reqId = ++cameraRequestId;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false
      });
      if (reqId !== cameraRequestId) {
        stream.getTracks().forEach(t => t.stop());
        return;
      }
      cameraStream = stream;
      if (cameraVideo) cameraVideo.srcObject = cameraStream;
      if (cameraPreviewContainer) cameraPreviewContainer.classList.remove('hidden');
      if (btnCameraOpen) btnCameraOpen.classList.add('hidden');
      if (btnCameraCapture) btnCameraCapture.classList.remove('hidden');
      if (btnCameraStream) btnCameraStream.classList.remove('hidden');
      if (btnCameraClose) btnCameraClose.classList.remove('hidden');
    } catch (err) {
      if (cameraCaptureInput) {
        showToast('Live camera stream unavailable. Opening device camera capture...', 'info', 3000);
        cameraCaptureInput.click();
        return;
      }
      showToast(`Camera access denied: ${err.message}`, 'error');
    }
  }

  function stopLiveStream() {
    isLiveStreaming = false;
    lastLiveDetLabelsSig = null;
    if (btnCameraStream) {
      btnCameraStream.textContent = '⚡ Live Stream';
      btnCameraStream.className = 'btn btn-secondary btn-sm';
    }
    if (cameraStreamStats) cameraStreamStats.classList.add('hidden');
  }

  function closeCamera() {
    cameraRequestId++;
    stopLiveStream();
    if (cameraStream) { cameraStream.getTracks().forEach(t => t.stop()); cameraStream = null; }
    if (cameraVideo) cameraVideo.srcObject = null;
    if (cameraPreviewContainer) cameraPreviewContainer.classList.add('hidden');
    if (btnCameraOpen) btnCameraOpen.classList.remove('hidden');
    if (btnCameraCapture) btnCameraCapture.classList.add('hidden');
    if (btnCameraStream) btnCameraStream.classList.add('hidden');
    if (btnCameraClose) btnCameraClose.classList.add('hidden');
  }

  function captureFrame() {
    if (!cameraVideo || !cameraStream) return;
    const w = cameraVideo.videoWidth;
    const h = cameraVideo.videoHeight;
    if (!w || !h) { showToast('Camera not ready yet.', 'warning'); return; }

    const offscreen = document.createElement('canvas');
    offscreen.width = w;
    offscreen.height = h;
    offscreen.getContext('2d').drawImage(cameraVideo, 0, 0, w, h);

    offscreen.toBlob(blob => {
      if (!blob) { showToast('Failed to capture frame.', 'error'); return; }
      const file = new File([blob], 'camera-capture.jpg', { type: 'image/jpeg' });
      setVisionFile(file);
      closeCamera();
      showToast('Frame captured — ready to detect objects!', 'success', 2500);
    }, 'image/jpeg', 0.92);
  }

  let liveLoopGeneration = 0;

  async function runLiveDetectionLoop(loopGen) {
    const offscreen = document.createElement('canvas');
    const offCtx = offscreen.getContext('2d');
    let lastTime = performance.now();
    let frameCount = 0;

    while (isLiveStreaming && loopGen === liveLoopGeneration && cameraStream && cameraVideo.readyState >= 2) {
      const t0 = performance.now();
      const vw = cameraVideo.videoWidth || 640;
      const vh = cameraVideo.videoHeight || 480;

      // Downsample slightly for fast network & processing throughput
      const targetW = Math.min(vw, 640);
      const targetH = Math.round(vh * (targetW / vw));
      offscreen.width = targetW;
      offscreen.height = targetH;
      offCtx.drawImage(cameraVideo, 0, 0, targetW, targetH);

      try {
        const blob = await new Promise(r => offscreen.toBlob(r, 'image/jpeg', 0.85));
        if (!isLiveStreaming || loopGen !== liveLoopGeneration) break;
        if (!blob) {
          await new Promise(r => setTimeout(r, 60));
          continue;
        }

        const formData = new FormData();
        formData.append('file', blob, 'live-frame.jpg');
        const thresholdEl = document.getElementById('vision-threshold');
        const threshold = thresholdEl ? parseFloat(thresholdEl.value) : 0.5;
        const model = visionModelSelect ? visionModelSelect.value : '';
        if (model) formData.append('model', model);

        const resp = await fetch(`/v1/vision/detections?threshold=${threshold}`, {
          method: 'POST',
          body: formData
        });

        if (resp.ok && isLiveStreaming && loopGen === liveLoopGeneration) {
          const data = await resp.json();
          if (visionCanvasContainer) visionCanvasContainer.classList.remove('hidden');
          if (visionCanvas) {
            visionCanvas.width = vw;
            visionCanvas.height = vh;
          }

          const sx = targetW > 0 ? (vw / targetW) : 1;
          const sy = targetH > 0 ? (vh / targetH) : 1;
          const detections = (data.detections || []).map(det => {
            if (!det || !Array.isArray(det.box) || det.box.length < 4) return det;
            return {
              ...det,
              box: [
                det.box[0] * sx,
                det.box[1] * sy,
                det.box[2] * sx,
                det.box[3] * sy
              ]
            };
          });
          renderVisionFrame(cameraVideo, detections);

          const detSig = detections.map(d => d.label).sort().join('|');
          if (detSig !== lastLiveDetLabelsSig) {
            lastLiveDetLabelsSig = detSig;
            buildVisionDetectionCards();
          }

          frameCount++;
          const t1 = performance.now();
          const latency = Math.round(t1 - t0);
          if (t1 - lastTime >= 1000) {
            const fps = ((frameCount * 1000) / (t1 - lastTime)).toFixed(1);
            if (liveFpsBadge) liveFpsBadge.textContent = `${fps} FPS`;
            lastTime = t1;
            frameCount = 0;
          }
          if (liveLatencyBadge) liveLatencyBadge.textContent = `${latency} ms`;
        }
      } catch (err) {
        console.warn('Live detection frame error:', err);
      }

      await new Promise(r => setTimeout(r, 60));
    }
  }

  function toggleLiveStream() {
    if (isLiveStreaming) {
      liveLoopGeneration++;
      stopLiveStream();
      showToast('Live stream stopped.', 'info', 2000);
    } else {
      if (!cameraStream || cameraVideo.readyState < 2) {
        showToast('Camera is not ready yet.', 'warning');
        return;
      }
      isLiveStreaming = true;
      const myGen = ++liveLoopGeneration;
      if (btnCameraStream) {
        btnCameraStream.textContent = '■ Stop Live';
        btnCameraStream.className = 'btn btn-stop btn-sm';
      }
      if (cameraStreamStats) cameraStreamStats.classList.remove('hidden');
      showToast('Live stream started!', 'success', 2000);
      runLiveDetectionLoop(myGen);
    }
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden && isLiveStreaming) {
      stopLiveStream();
    }
  });

  if (btnCameraOpen) btnCameraOpen.addEventListener('click', openCamera);
  if (btnCameraClose) btnCameraClose.addEventListener('click', closeCamera);
  if (btnCameraCapture) btnCameraCapture.addEventListener('click', captureFrame);
  if (btnCameraStream) btnCameraStream.addEventListener('click', toggleLiveStream);

  return {
    updateVisionUIForModel,
    closeCamera
  };
}
