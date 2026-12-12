// miniai Web UI — In-UI Model Manager Module

import { escapeHtml } from './utils.js';
import { showToast } from './toast.js';

export function initModelManager({ checkServerHealth, trapFocusInModal, releaseModalFocusTrap }) {
  const btnOpenModelManager  = document.getElementById('btn-open-model-manager');
  const modalModelManager    = document.getElementById('modal-model-manager');
  const btnCloseModelManager = document.getElementById('btn-close-model-manager');
  const modelManagerList     = document.getElementById('model-manager-list');
  const modelSearchInput     = document.getElementById('model-manager-search');
  const modelFilterPills     = document.getElementById('model-filter-pills');
  const systemPopover        = document.getElementById('system-popover');
  const systemStatusBtn      = document.getElementById('system-status-btn');

  let cachedAvailableModels = [];
  let activeModelFilter = 'all';
  const activeDownloadControllers = new Map();

  if (modelSearchInput) {
    modelSearchInput.addEventListener('input', () => renderModelManagerCards(cachedAvailableModels));
  }
  if (modelFilterPills) {
    modelFilterPills.querySelectorAll('.model-filter-pill').forEach(pill => {
      pill.addEventListener('click', () => {
        activeModelFilter = pill.getAttribute('data-filter') || 'all';
        modelFilterPills.querySelectorAll('.model-filter-pill').forEach(p => p.classList.toggle('active', p === pill));
        renderModelManagerCards(cachedAvailableModels);
      });
    });
  }

  function openModelManager() {
    if (systemPopover) {
      systemPopover.classList.add('hidden');
      if (systemStatusBtn) systemStatusBtn.setAttribute('aria-expanded', 'false');
    }
    if (!modalModelManager) return;
    modalModelManager.classList.remove('hidden');
    if (trapFocusInModal) {
      trapFocusInModal(modalModelManager, btnOpenModelManager, closeModelManager);
    }
    loadAvailableModels();
  }

  function closeModelManager() {
    if (!modalModelManager) return;
    if (releaseModalFocusTrap) releaseModalFocusTrap();
    modalModelManager.classList.add('hidden');
  }

  if (btnOpenModelManager)  btnOpenModelManager.addEventListener('click', openModelManager);
  if (btnCloseModelManager) btnCloseModelManager.addEventListener('click', closeModelManager);

  if (modalModelManager) {
    modalModelManager.addEventListener('click', (e) => {
      if (e.target === modalModelManager) closeModelManager();
    });
  }

  async function loadAvailableModels() {
    if (!modelManagerList) return;
    modelManagerList.innerHTML = '<div class="model-manager-loading" style="color:var(--text-muted);padding:1rem;">Fetching model catalog...</div>';

    try {
      const res = await fetch('/v1/models/available');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      cachedAvailableModels = data.models || [];
      renderModelManagerCards(cachedAvailableModels);
    } catch (err) {
      modelManagerList.innerHTML = `<div class="model-card-desc" style="color:var(--danger)">Failed to load model registry: ${escapeHtml(err.message)}</div>`;
    }
  }

  function matchesModelFilter(m) {
    const arch = (m.arch || '').toLowerCase();
    if (activeModelFilter === 'loaded') return !!m.loaded;
    if (activeModelFilter === 'llm') {
      return ['llama', 'smollm2', 'gpt2', 'qwen3', 'lfm3', 'lfm2_moe', 'nanbeige', 'lfm3_omni', 'gemma4', 'hunyuan'].includes(arch);
    }
    if (activeModelFilter === 'vision') {
      return ['yolos', 'vit', 'clip', 'smolvlm', 'lfm3_omni', 'gemma4'].includes(arch);
    }
    if (activeModelFilter === 'audio') {
      return ['whisper', 'kokoro', 'lfm3_omni', 'gemma4'].includes(arch);
    }
    if (activeModelFilter === 'embed') {
      return ['bert', 'modernbert', 'embeddinggemma', 'clip'].includes(arch);
    }
    return true;
  }

  function renderModelManagerCards(models) {
    if (!modelManagerList) return;
    const query = (modelSearchInput?.value || '').trim().toLowerCase();
    const filtered = (models || []).filter(m => {
      if (!matchesModelFilter(m)) return false;
      if (!query) return true;
      return (m.id || '').toLowerCase().includes(query) ||
             (m.name || '').toLowerCase().includes(query) ||
             (m.arch || '').toLowerCase().includes(query) ||
             (m.description || '').toLowerCase().includes(query);
    });
    if (filtered.length === 0) {
      modelManagerList.innerHTML = '<div class="model-card-desc">No matching models found.</div>';
      return;
    }

    modelManagerList.innerHTML = '';
    filtered.forEach((m, idx) => {
      const safeName = String(m.name || `model_${idx}`).replace(/[^a-zA-Z0-9_-]/g, '_');
      const safeId = escapeHtml(m.id || '');
      const safeArch = escapeHtml(m.arch || '');
      const safeSize = escapeHtml(m.size_str || '');
      const safeDesc = escapeHtml(m.description || '');

      const card = document.createElement('div');
      card.className = 'model-manager-card';
      card.id = `model-card-${safeName}`;

      let btnHtml = '';
      if (m.loaded) {
        btnHtml = `
          <button type="button" class="btn btn-secondary btn-sm" disabled style="opacity:0.9;">✅ Loaded</button>
          <button type="button" class="btn btn-danger-outline btn-sm btn-unload-${safeName}" title="Unload model from RAM">⏏ Unload</button>
        `;
      } else if (m.downloaded) {
        btnHtml = `<button type="button" class="btn btn-primary btn-sm btn-action-${safeName}" data-action="load">⚡ Hot Load</button>`;
      } else {
        btnHtml = `<button type="button" class="btn btn-primary btn-sm btn-action-${safeName}" data-action="download">⬇ Download (${safeSize})</button>`;
      }

      card.innerHTML = `
        <div class="model-card-top">
          <div class="model-card-title-group">
            <span class="model-card-name">${safeId}</span>
            <span class="badge badge-info">${safeArch}</span>
            <span class="badge badge-info">${safeSize}</span>
          </div>
          <div class="model-card-actions">
            ${btnHtml}
          </div>
        </div>
        <div class="model-card-desc">${safeDesc}</div>
        <div class="model-progress-container hidden" id="progress-container-${safeName}">
          <div class="model-progress-bar">
            <div class="model-progress-fill" id="progress-fill-${safeName}"></div>
          </div>
          <div class="model-progress-text">
            <span id="progress-status-${safeName}">Connecting...</span>
            <span id="progress-percent-${safeName}">0%</span>
          </div>
        </div>
      `;

      const actionBtn = card.querySelector(`.btn-action-${safeName}`);
      if (actionBtn) {
        actionBtn.addEventListener('click', () => downloadOrLoadModel(m.name, safeName, actionBtn));
      }

      const unloadBtn = card.querySelector(`.btn-unload-${safeName}`);
      if (unloadBtn) {
        unloadBtn.addEventListener('click', () => unloadModel(m.id || m.name, safeName, unloadBtn));
      }

      modelManagerList.appendChild(card);
    });
  }

  async function unloadModel(modelId, safeName, btn) {
    btn.disabled = true;
    const oldText = btn.textContent;
    btn.textContent = 'Unloading...';

    try {
      const response = await fetch('/v1/models/unload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: modelId })
      });

      if (!response.ok) {
        const errJson = await response.json().catch(() => ({}));
        throw new Error(errJson.message || `HTTP ${response.status}`);
      }

      showToast(`Model ${modelId} successfully unloaded!`, 'success', 2500);
      if (checkServerHealth) await checkServerHealth();
      await loadAvailableModels();
    } catch (err) {
      showToast(`Failed to unload model: ${err.message}`, 'error', 4000);
      btn.disabled = false;
      btn.textContent = oldText;
    }
  }

  async function downloadOrLoadModel(modelName, safeName, btn) {
    if (activeDownloadControllers.has(safeName)) return;

    btn.disabled = true;
    btn.textContent = 'Connecting...';

    const getCardEls = () => ({
      progContainer: document.getElementById(`progress-container-${safeName}`),
      progFill:      document.getElementById(`progress-fill-${safeName}`),
      progStatus:    document.getElementById(`progress-status-${safeName}`),
      progPercent:   document.getElementById(`progress-percent-${safeName}`),
    });

    const controller = new AbortController();
    activeDownloadControllers.set(safeName, controller);

    const actionsEl = btn.parentElement;
    let cancelBtn = actionsEl ? actionsEl.querySelector(`.btn-cancel-${safeName}`) : null;
    if (actionsEl && !cancelBtn) {
      cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.className = `btn btn-danger-outline btn-sm btn-cancel-${safeName}`;
      cancelBtn.textContent = 'Cancel';
      cancelBtn.addEventListener('click', () => {
        controller.abort();
      });
      actionsEl.appendChild(cancelBtn);
    }

    const initEls = getCardEls();
    if (initEls.progContainer) initEls.progContainer.classList.remove('hidden');

    const startMs = performance.now();
    try {
      const response = await fetch('/v1/models/download', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ model: modelName })
      });

      if (!response.ok) throw new Error(`HTTP ${response.status}`);

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      sseLoop: while (true) {
        const { done, value } = await reader.read();
        if (done) {
          buffer += decoder.decode();
        } else {
          buffer += decoder.decode(value, { stream: true });
        }
        const lines = buffer.split('\n');
        buffer = done ? '' : lines.pop();

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const jsonStr = line.slice(6).trim();
          if (jsonStr === '[DONE]') break sseLoop;

          let ev;
          try {
            ev = JSON.parse(jsonStr);
          } catch (_) {
            continue;
          }

          const { progContainer, progFill, progStatus, progPercent } = getCardEls();
          if (ev.status === 'downloading') {
            if (progContainer) progContainer.classList.remove('hidden');
            const pct = ev.percent || 0;
            if (progFill) progFill.style.width = `${pct}%`;
            if (progPercent) progPercent.textContent = `${pct.toFixed(0)}%`;
            if (progStatus) {
              const dlBytes = ev.downloaded || 0;
              const dlMb = (dlBytes / (1024 * 1024)).toFixed(1);
              const totMb = ((ev.total || 0) / (1024 * 1024)).toFixed(1);
              const elapsedSec = Math.max(0.1, (performance.now() - startMs) / 1000);
              const speedMb = (dlBytes / (1024 * 1024) / elapsedSec).toFixed(1);
              progStatus.textContent = `Downloading ${dlMb} MB / ${totMb} MB (${speedMb} MB/s)...`;
            }
          } else if (ev.status === 'loading') {
            if (progContainer) progContainer.classList.remove('hidden');
            if (progFill) progFill.style.width = '100%';
            if (progPercent) progPercent.textContent = '100%';
            if (progStatus) progStatus.textContent = 'Hot-loading into inference engine...';
          } else if (ev.status === 'complete') {
            btn.textContent = '✅ Loaded';
            btn.className = 'btn btn-secondary btn-sm';
            btn.disabled = true;
            if (cancelBtn) cancelBtn.remove();
            if (progContainer) progContainer.classList.add('hidden');
            showToast(`Model ${modelName} loaded and ready!`, 'success', 3000);
            if (checkServerHealth) await checkServerHealth();
            await loadAvailableModels();
          } else if (ev.status === 'error') {
            throw new Error(ev.message || 'Download failed');
          }
        }
        if (done) break;
      }
    } catch (err) {
      if (cancelBtn) cancelBtn.remove();
      if (err.name === 'AbortError') {
        showToast(`Cancelled download for ${modelName}`, 'info', 2000);
        btn.disabled = false;
        btn.textContent = 'Retry';
      } else {
        showToast(`Model download error: ${err.message}`, 'error');
        btn.disabled = false;
        btn.textContent = 'Retry';
      }
      if (initEls.progContainer) initEls.progContainer.classList.add('hidden');
    } finally {
      activeDownloadControllers.delete(safeName);
    }
  }

  return {
    openModelManager,
    closeModelManager,
    loadAvailableModels
  };
}
