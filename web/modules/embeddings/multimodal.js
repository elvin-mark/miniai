// miniai Web UI — Multimodal Embeddings & Cross-Modal Comparison

import { showToast } from '../toast.js';
import { escapeHtml, setButtonLoading } from '../utils.js';
import { cosineSimilarity, decodeEmbedding } from './math.js';

export function initMultimodalEmbeddings(state) {
  // ── MULTIMODAL EMBEDDINGS & CROSS-MODAL COMPARISON ──────────────────────
  const mmState = {
    a: { mod: 'text', imageFile: null, imageFileName: '', audioFile: null, audioFileName: '', lastVec: null },
    b: { mod: 'image', imageFile: null, imageFileName: '', audioFile: null, audioFileName: '', lastVec: null },
    qsource: 'current_a'
  };

  const MOD_ICONS = {
    text: '📝 Text',
    image: '🖼️ Image',
    audio: '🎵 Audio'
  };

  function updateQuerySourcePreview() {
    const qsourceLabel = document.getElementById('mm-qsource-label');
    if (!qsourceLabel) return;
    const itemKey = mmState.qsource === 'current_b' ? 'b' : 'a';
    const item = mmState[itemKey];
    let desc = `${itemKey.toUpperCase()} (${MOD_ICONS[item.mod]})`;
    if (item.mod === 'text') {
      const val = (document.getElementById(`mm-text-${itemKey}`)?.value || '').trim();
      desc += val ? `: "${val.substring(0, 32)}${val.length > 32 ? '...' : ''}"` : '';
    } else if (item.mod === 'image') {
      desc += `: ${item.imageFileName || 'selected media'}`;
    } else {
      desc += `: ${item.audioFileName || 'selected media'}`;
    }
    qsourceLabel.textContent = `Query: Item ${desc}`;
  }

  function updateModalityUI(itemKey, mod) {
    mmState[itemKey].mod = mod;
    mmState[itemKey].lastVec = null;
    const card = document.getElementById(`mm-card-${itemKey}`);
    if (!card) return;

    card.querySelectorAll('.mm-mod-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.mod === mod);
    });

    const textEl = document.getElementById(`mm-content-${itemKey}-text`);
    const imgEl = document.getElementById(`mm-content-${itemKey}-image`);
    const audEl = document.getElementById(`mm-content-${itemKey}-audio`);

    if (textEl) textEl.classList.toggle('hidden', mod !== 'text');
    if (imgEl) imgEl.classList.toggle('hidden', mod !== 'image');
    if (audEl) audEl.classList.toggle('hidden', mod !== 'audio');

    updateQuerySourcePreview();
  }

  function setItemImageFile(itemKey, file, fileName) {
    mmState[itemKey].imageFile = file;
    mmState[itemKey].imageFileName = fileName || file.name || 'image.jpg';
    mmState[itemKey].lastVec = null;

    const imgPreview = document.getElementById(`mm-preview-${itemKey}-image`);
    const innerWrap = document.getElementById(`mm-preview-${itemKey}-image-wrap`);
    if (imgPreview && innerWrap) {
      if (mmState[itemKey].imgObjectUrl) {
        URL.revokeObjectURL(mmState[itemKey].imgObjectUrl);
      }
      mmState[itemKey].imgObjectUrl = URL.createObjectURL(file);
      imgPreview.src = mmState[itemKey].imgObjectUrl;
      imgPreview.classList.remove('hidden');
      innerWrap.classList.add('hidden');
    }
    updateQuerySourcePreview();
  }

  function setItemAudioFile(itemKey, file, fileName) {
    mmState[itemKey].audioFile = file;
    mmState[itemKey].audioFileName = fileName || file.name || 'audio.wav';
    mmState[itemKey].lastVec = null;

    const audioInfo = document.getElementById(`mm-audio-info-${itemKey}`);
    const innerWrap = document.getElementById(`mm-preview-${itemKey}-audio-wrap`);
    const player = document.getElementById(`mm-player-${itemKey}`);
    const nameEl = document.getElementById(`mm-filename-${itemKey}`);

    if (audioInfo && innerWrap && player) {
      if (mmState[itemKey].audioObjectUrl) {
        URL.revokeObjectURL(mmState[itemKey].audioObjectUrl);
      }
      mmState[itemKey].audioObjectUrl = URL.createObjectURL(file);
      player.src = mmState[itemKey].audioObjectUrl;
      if (nameEl) nameEl.textContent = mmState[itemKey].audioFileName;
      audioInfo.classList.remove('hidden');
      innerWrap.classList.add('hidden');
    }
    updateQuerySourcePreview();
  }

  async function loadSampleFile(itemKey, mod, fileName, silent = false) {
    try {
      const resp = await fetch(`/samples/${fileName}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      const mime = mod === 'image' ? 'image/jpeg' : 'audio/wav';
      const file = new File([blob], fileName, { type: mime });
      if (mod === 'image') {
        setItemImageFile(itemKey, file, fileName);
      } else {
        setItemAudioFile(itemKey, file, fileName);
      }
      if (!silent) {
        showToast(`Loaded "${fileName}" for Item ${itemKey.toUpperCase()}`, 'info', 1500);
      }
    } catch (e) {
      if (!silent) {
        showToast(`Failed to load /samples/${fileName}: ${e.message}`, 'error');
      }
    }
  }

  // Setup Item A and B handlers
  ['a', 'b'].forEach(itemKey => {
    const card = document.getElementById(`mm-card-${itemKey}`);
    if (card) {
      card.querySelectorAll('.mm-mod-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          updateModalityUI(itemKey, btn.dataset.mod);
        });
      });
    }

    const textInput = document.getElementById(`mm-text-${itemKey}`);
    if (textInput) {
      textInput.addEventListener('input', () => {
        mmState[itemKey].lastVec = null;
        updateQuerySourcePreview();
      });
    }

    // Image dropzone
    const imgDropzone = document.getElementById(`mm-dropzone-${itemKey}-image`);
    const imgFileInput = document.getElementById(`mm-file-${itemKey}-image`);
    if (imgDropzone && imgFileInput) {
      imgDropzone.addEventListener('click', (e) => {
        if (!e.target.closest('.mm-preview-img')) {
          imgFileInput.click();
        }
      });
      imgFileInput.addEventListener('change', () => {
        if (imgFileInput.files && imgFileInput.files[0]) {
          setItemImageFile(itemKey, imgFileInput.files[0]);
        }
      });
      imgDropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        imgDropzone.classList.add('dragover');
      });
      imgDropzone.addEventListener('dragleave', () => {
        imgDropzone.classList.remove('dragover');
      });
      imgDropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        imgDropzone.classList.remove('dragover');
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
          setItemImageFile(itemKey, e.dataTransfer.files[0]);
        }
      });
    }

    // Audio dropzone
    const audDropzone = document.getElementById(`mm-dropzone-${itemKey}-audio`);
    const audFileInput = document.getElementById(`mm-file-${itemKey}-audio`);
    if (audDropzone && audFileInput) {
      audDropzone.addEventListener('click', (e) => {
        if (!e.target.closest('audio')) {
          audFileInput.click();
        }
      });
      audFileInput.addEventListener('change', () => {
        if (audFileInput.files && audFileInput.files[0]) {
          setItemAudioFile(itemKey, audFileInput.files[0]);
        }
      });
      audDropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        audDropzone.classList.add('dragover');
      });
      audDropzone.addEventListener('dragleave', () => {
        audDropzone.classList.remove('dragover');
      });
      audDropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        audDropzone.classList.remove('dragover');
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
          setItemAudioFile(itemKey, e.dataTransfer.files[0]);
        }
      });
    }

    // Preset sample chips for this card
    if (card) {
      card.querySelectorAll('.btn-sample-chip').forEach(chip => {
        chip.addEventListener('click', () => {
          loadSampleFile(itemKey, 'image', chip.dataset.file);
        });
      });
      card.querySelectorAll('.btn-sample-audio-chip').forEach(chip => {
        chip.addEventListener('click', () => {
          loadSampleFile(itemKey, 'audio', chip.dataset.file);
        });
      });
    }
  });

  // Load initial preset sample for Item B (silent on initial page load)
  loadSampleFile('b', 'image', 'cats.jpg', true);

  async function fetchItemEmbedding(itemKey, preferredModel) {
    const item = mmState[itemKey];
    const mod = item.mod;
    const t0 = performance.now();

    if (mod === 'text') {
      const textInput = document.getElementById(`mm-text-${itemKey}`);
      const text = textInput ? textInput.value.trim() : '';
      if (!text) throw new Error(`Item ${itemKey.toUpperCase()} text is empty.`);

      const res = await fetch('/v1/embeddings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: preferredModel || undefined,
          input: [text],
          encoding_format: 'float'
        })
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`Text embedding failed (HTTP ${res.status}): ${errText}`);
      }
      const data = await res.json();
      const vec = decodeEmbedding(data.data[0].embedding);
      const latency = Math.round(performance.now() - t0);
      item.lastVec = vec;
      item.lastVecModel = preferredModel || '';
      return { vec, dim: vec.length, latency, model: data.model || 'embeddinggemma' };
    }

    if (mod === 'image') {
      if (!item.imageFile) throw new Error(`Item ${itemKey.toUpperCase()} has no image selected.`);
      const fd = new FormData();
      fd.append('file', item.imageFile);
      if (preferredModel) fd.append('model', preferredModel);

      const res = await fetch('/v1/images/embeddings', {
        method: 'POST',
        body: fd
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`Image embedding failed (HTTP ${res.status}): ${errText}`);
      }
      const data = await res.json();
      const vec = decodeEmbedding(data.data[0].embedding);
      const latency = Math.round(performance.now() - t0);
      item.lastVec = vec;
      item.lastVecModel = preferredModel || '';
      return { vec, dim: vec.length, latency, model: data.model || 'embeddinggemma' };
    }

    if (mod === 'audio') {
      if (!item.audioFile) throw new Error(`Item ${itemKey.toUpperCase()} has no audio file selected.`);
      const fd = new FormData();
      fd.append('file', item.audioFile);
      if (preferredModel) fd.append('model', preferredModel);

      const res = await fetch('/v1/audio/embeddings', {
        method: 'POST',
        body: fd
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`Audio embedding failed (HTTP ${res.status}): ${errText}`);
      }
      const data = await res.json();
      const vec = decodeEmbedding(data.data[0].embedding);
      const latency = Math.round(performance.now() - t0);
      item.lastVec = vec;
      item.lastVecModel = preferredModel || '';
      return { vec, dim: vec.length, latency, model: data.model || 'embeddinggemma' };
    }

    throw new Error(`Unknown modality: ${mod}`);
  }

  // Multimodal Similarity Calculation
  const btnCalcMmSimilarity = document.getElementById('btn-calc-mm-similarity');
  const mmResult            = document.getElementById('mm-result');
  const mmSimScoreText      = document.getElementById('mm-sim-score-text');
  const mmSimBar            = document.getElementById('mm-sim-bar');
  const mmModalityBadge     = document.getElementById('mm-modality-badge');
  const mmEmbedDimInfo      = document.getElementById('mm-embed-dim-info');
  const mmTelemetryRow      = document.getElementById('mm-telemetry-row');

  async function triggerMmSimilarity() {
    if (!btnCalcMmSimilarity) return;
    setButtonLoading(btnCalcMmSimilarity, true, 'Computing...', '⚡ Calculate Multimodal Semantic Similarity');

    try {
      const modelSelect = document.getElementById('embed-model-select');
      const preferredModel = modelSelect ? modelSelect.value : '';

      const [resA, resB] = await Promise.all([
        fetchItemEmbedding('a', preferredModel),
        fetchItemEmbedding('b', preferredModel)
      ]);

      const sim = cosineSimilarity(resA.vec, resB.vec);
      const pct = (sim * 100).toFixed(1);

      if (mmSimScoreText) mmSimScoreText.textContent = `${pct}%`;
      if (mmSimBar) mmSimBar.style.width = `${Math.max(0, Math.min(100, parseFloat(pct)))}%`;

      if (mmModalityBadge) {
        mmModalityBadge.textContent = `${MOD_ICONS[mmState.a.mod]} ⟷ ${MOD_ICONS[mmState.b.mod]}`;
      }

      if (mmEmbedDimInfo) {
        mmEmbedDimInfo.textContent = `Generated ${resA.dim}-dimensional vector representations (${resA.model}).`;
      }

      if (mmTelemetryRow) {
        mmTelemetryRow.innerHTML = `
          <span>Item A (${escapeHtml(mmState.a.mod)}): <strong>${resA.latency}ms</strong></span>
          <span>Item B (${escapeHtml(mmState.b.mod)}): <strong>${resB.latency}ms</strong></span>
          <span>Shared Dim: <strong>${resA.dim}</strong></span>
          <span>Model: <strong>${escapeHtml(resA.model)}</strong></span>
        `;
      }

      if (mmResult) mmResult.classList.remove('hidden');
    } catch (err) {
      showToast(`Multimodal similarity failed: ${err.message}`, 'error');
    } finally {
      setButtonLoading(btnCalcMmSimilarity, false, '', '⚡ Calculate Multimodal Semantic Similarity');
    }
  }

  if (btnCalcMmSimilarity) {
    btnCalcMmSimilarity.addEventListener('click', triggerMmSimilarity);
  }

  // Demo Presets
  const btnMmCats = document.getElementById('btn-mm-preset-cats');
  if (btnMmCats) {
    btnMmCats.addEventListener('click', async () => {
      updateModalityUI('a', 'text');
      const textA = document.getElementById('mm-text-a');
      if (textA) textA.value = 'Two domestic cats resting peacefully together on a soft living room couch.';
      updateModalityUI('b', 'image');
      await loadSampleFile('b', 'image', 'cats.jpg');
      triggerMmSimilarity();
    });
  }

  const btnMmJfk = document.getElementById('btn-mm-preset-jfk');
  if (btnMmJfk) {
    btnMmJfk.addEventListener('click', async () => {
      updateModalityUI('a', 'audio');
      await loadSampleFile('a', 'audio', 'jfk.wav');
      updateModalityUI('b', 'text');
      const textB = document.getElementById('mm-text-b');
      if (textB) textB.value = 'Ask not what your country can do for you, ask what you can do for your country.';
      triggerMmSimilarity();
    });
  }

  const btnMmCross = document.getElementById('btn-mm-preset-cross');
  if (btnMmCross) {
    btnMmCross.addEventListener('click', async () => {
      updateModalityUI('a', 'image');
      await loadSampleFile('a', 'image', 'cats.jpg');
      updateModalityUI('b', 'audio');
      await loadSampleFile('b', 'audio', 'jfk.wav');
      triggerMmSimilarity();
    });
  }

  // Multimodal Zero-Shot Candidate Ranking
  const btnCalcMmRank     = document.getElementById('btn-calc-mm-rank');
  const mmCandidateLabels = document.getElementById('mm-candidate-labels');
  const mmRankResults     = document.getElementById('mm-rank-results');
  const mmRankedList      = document.getElementById('mm-ranked-list');
  const mmRankedCount     = document.getElementById('mm-ranked-count');

  document.querySelectorAll('.mm-qsource-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.mm-qsource-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      mmState.qsource = btn.dataset.qsource;
      updateQuerySourcePreview();
    });
  });

  const btnLabelsCats = document.getElementById('btn-mm-labels-cats');
  if (btnLabelsCats && mmCandidateLabels) {
    btnLabelsCats.addEventListener('click', () => {
      mmCandidateLabels.value = [
        'two domestic cats resting peacefully together on a couch',
        'a dog playing fetch in the park',
        'a busy city intersection with moving traffic and cars',
        'a cozy bedroom interior with a desk lamp',
        'an architectural floor plan or printed document'
      ].join('\n');
    });
  }

  const btnLabelsJfk = document.getElementById('btn-mm-labels-jfk');
  if (btnLabelsJfk && mmCandidateLabels) {
    btnLabelsJfk.addEventListener('click', () => {
      mmCandidateLabels.value = [
        'presidential inaugural address on patriotism and duty',
        'space exploration and lunar landing missions',
        'culinary cooking recipe for Italian pasta',
        'weather forecast predicting rain and thunderstorms',
        'computer programming and algorithm optimization'
      ].join('\n');
    });
  }

  if (btnCalcMmRank) {
    btnCalcMmRank.addEventListener('click', async () => {
      const labelsText = mmCandidateLabels ? mmCandidateLabels.value.trim() : '';
      if (!labelsText) {
        showToast('Please provide at least one candidate text description.', 'warning');
        return;
      }
      const labels = labelsText.split('\n').map(l => l.trim()).filter(l => l.length > 0);
      if (labels.length === 0) {
        showToast('Please provide at least one non-empty candidate description.', 'warning');
        return;
      }

      setButtonLoading(btnCalcMmRank, true, 'Scoring...', '🏆 Score & Rank Candidate Hypotheses');

      try {
        const queryItemKey = mmState.qsource === 'current_b' ? 'b' : 'a';
        const modelSelect = document.getElementById('embed-model-select');
        const preferredModel = modelSelect ? modelSelect.value : '';

        // 1. Compute or retrieve query vector
        let queryVec = (mmState[queryItemKey].lastVecModel === (preferredModel || ''))
          ? mmState[queryItemKey].lastVec
          : null;
        if (!queryVec) {
          const qRes = await fetchItemEmbedding(queryItemKey, preferredModel);
          queryVec = qRes.vec;
        }

        // 2. Compute candidate embeddings in a single batch
        const candRes = await fetch('/v1/embeddings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: preferredModel || undefined,
            input: labels,
            encoding_format: 'float'
          })
        });
        if (!candRes.ok) {
          const errText = await candRes.text();
          throw new Error(`Candidate embeddings failed (HTTP ${candRes.status}): ${errText}`);
        }
        const candData = await candRes.json();

        // 3. Compute cosine similarities
        const scored = labels.map((text, idx) => {
          const vec = decodeEmbedding(candData.data[idx].embedding);
          const sim = cosineSimilarity(queryVec, vec);
          return { text, sim, pct: (sim * 100).toFixed(1) };
        });

        scored.sort((a, b) => b.sim - a.sim);

        // 4. Render ranked cards
        if (mmRankedList) {
          mmRankedList.innerHTML = '';
          scored.forEach((item, idx) => {
            const card = document.createElement('div');
            card.className = `ranked-card ${idx === 0 ? 'top-match' : ''}`;
            const pctVal = Math.max(0, Math.min(100, parseFloat(item.pct)));
            card.innerHTML = `
              <div class="ranked-header">
                <span class="rank-badge">#${idx + 1}</span>
                <span class="ranked-sim-score">${item.pct}%</span>
              </div>
              <div class="ranked-progress-bg">
                <div class="ranked-progress-bar" style="width: ${pctVal}%; background-color: ${idx === 0 ? 'var(--accent)' : 'var(--text-muted)'};"></div>
              </div>
              <div class="ranked-text">${escapeHtml(item.text)}</div>
            `;
            mmRankedList.appendChild(card);
          });
        }

        if (mmRankedCount) mmRankedCount.textContent = `${scored.length} hypotheses`;
        if (mmRankResults) mmRankResults.classList.remove('hidden');

      } catch (err) {
        showToast(`Ranking failed: ${err.message}`, 'error');
      } finally {
        setButtonLoading(btnCalcMmRank, false, '', '🏆 Score & Rank Candidate Hypotheses');
      }
    });
  }
}
