import { showToast } from './modules/toast.js';
import { escapeHtml, setButtonLoading, copyTextToClipboard } from './modules/utils.js';
import { initStudioShell } from './modules/shell.js';
import { initModelManager } from './modules/models.js';
import { initVoiceAgent } from './modules/voice_agent.js';

const initApp = () => {
  let openModelManager;
  let updateVisionUIForModel;
  let closeCamera;

  // ── Global State ──────────────────────────────────────────────────────────
  const state = {
    models: [],
    selectedSttFile: null,
    selectedVisionFile: null,
    ttsAudioUrl: null,
    sttAudioUrl: null,
    visionImageUrl: null
  };

  // ── Tab Navigation ────────────────────────────────────────────────────────
  const tabNavWrapper = document.querySelector('.tab-nav-wrapper');
  const tabNav = document.querySelector('.tab-nav');
  const tabBtns = document.querySelectorAll('.tab-btn');
  const tabPanels = document.querySelectorAll('.tab-panel');
  const btnTabPrev = document.getElementById('btn-tab-prev');
  const btnTabNext = document.getElementById('btn-tab-next');

  const updateTabNavScroll = () => {
    if (!tabNav || !tabNavWrapper) return;
    const scrollLeft = tabNav.scrollLeft;
    const maxScroll = tabNav.scrollWidth - tabNav.clientWidth;
    tabNavWrapper.classList.toggle('can-scroll-left', scrollLeft > 2);
    tabNavWrapper.classList.toggle('can-scroll-right', maxScroll - scrollLeft > 2);
  };

  if (tabNav) {
    tabNav.addEventListener('scroll', updateTabNavScroll, { passive: true });
    window.addEventListener('resize', updateTabNavScroll, { passive: true });

    tabNav.addEventListener('wheel', (e) => {
      if (e.deltaY !== 0 && tabNav.scrollWidth > tabNav.clientWidth) {
        e.preventDefault();
        tabNav.scrollLeft += e.deltaY;
      }
    }, { passive: false });

    tabNav.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        const tabs = Array.from(tabBtns);
        const activeIdx = tabs.findIndex(b => b.classList.contains('active'));
        if (activeIdx !== -1) {
          e.preventDefault();
          const nextIdx = e.key === 'ArrowRight'
            ? (activeIdx + 1) % tabs.length
            : (activeIdx - 1 + tabs.length) % tabs.length;
          tabs[nextIdx].click();
          tabs[nextIdx].focus();
        }
      }
    });

    if (btnTabPrev) {
      btnTabPrev.addEventListener('click', () => {
        tabNav.scrollBy({ left: -200, behavior: 'smooth' });
      });
    }

    if (btnTabNext) {
      btnTabNext.addEventListener('click', () => {
        tabNav.scrollBy({ left: 200, behavior: 'smooth' });
      });
    }

    setTimeout(updateTabNavScroll, 80);
  }

  let activeTabId = 'tab-chat';
  let shell = null;

  // Lazy ES6 module loaders — each inactive tab is fetched & initialized once on first visit
  const loadedTabModules = new Map();
  const tabModuleLoaders = {
    'tab-chat': async () => {
      const { initChat } = await import('./modules/chat/index.js');
      initChat(state);
    },
    'tab-completion': async () => {
      const { initCompletion } = await import('./modules/completion.js');
      initCompletion(state);
    },
    'tab-embeddings': async () => {
      const { initEmbeddings } = await import('./modules/embeddings/index.js');
      initEmbeddings(state);
    },
    'tab-stt': async () => {
      const { initStt } = await import('./modules/stt.js');
      initStt(state);
    },
    'tab-vision': async () => {
      const { initVision } = await import('./modules/vision.js');
      ({ updateVisionUIForModel, closeCamera } = initVision(state));
      if (typeof updateVisionUIForModel === 'function') updateVisionUIForModel();
    },
    'tab-tts': async () => {
      const { initTts } = await import('./modules/tts.js');
      initTts(state);
    },
    'tab-decide': async () => {
      const { initDecide } = await import('./modules/decide.js');
      initDecide();
    },
    'tab-fim': async () => {
      const { initFim } = await import('./modules/fim.js');
      initFim();
    },
    'tab-translate': async () => {
      const { initTranslate } = await import('./modules/translate.js');
      initTranslate(state);
    }
  };

  function ensureTabModuleLoaded(tabId) {
    if (loadedTabModules.has(tabId)) return loadedTabModules.get(tabId);
    const loader = tabModuleLoaders[tabId];
    if (!loader) return Promise.resolve();
    const p = loader().catch(err => {
      loadedTabModules.delete(tabId);
      console.error(`Failed to load module for ${tabId}:`, err);
      showToast(`Failed to load ${tabId} module: ${err.message}`, 'error');
    });
    loadedTabModules.set(tabId, p);
    return p;
  }

  function activateTab(targetTabId, updateHash = true) {
    ensureTabModuleLoaded(targetTabId);
    const prevTabId = activeTabId;
    activeTabId = targetTabId;

    // Cleanup when leaving media tabs
    if (prevTabId === 'tab-vision' && targetTabId !== 'tab-vision') {
      if (typeof closeCamera === 'function') closeCamera();
    }
    if (prevTabId === 'tab-stt' && targetTabId !== 'tab-stt') {
      const btnMicStop = document.getElementById('btn-mic-stop');
      if (btnMicStop && !btnMicStop.classList.contains('hidden')) {
        btnMicStop.click();
      }
    }

    let activeBtn = null;
    tabBtns.forEach(btn => {
      const match = btn.getAttribute('data-tab') === targetTabId;
      btn.classList.toggle('active', match);
      btn.setAttribute('aria-selected', match ? 'true' : 'false');
      btn.setAttribute('tabindex', match ? '0' : '-1');
      if (match) activeBtn = btn;
    });

    tabPanels.forEach(panel => {
      const match = panel.id === targetTabId;
      panel.classList.toggle('active', match);
      if (match) {
        panel.removeAttribute('hidden');
      } else {
        panel.setAttribute('hidden', '');
      }
    });

    if (activeBtn) {
      activeBtn.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
      setTimeout(updateTabNavScroll, 120);
    }

    if (shell && typeof shell.updateContextualInspector === 'function') {
      shell.updateContextualInspector(targetTabId);
    }

    try {
      localStorage.setItem('miniai_active_tab', targetTabId);
      if (updateHash) {
        const hashTag = targetTabId.replace('tab-', '');
        if (window.location.hash.slice(1) !== hashTag) {
          window.history.replaceState(null, '', '#' + hashTag);
        }
      }
    } catch (_) {}
  }

  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      activateTab(btn.getAttribute('data-tab'), true);
    });
  });

  function initTabFromHashOrStorage() {
    const hash = window.location.hash.slice(1);
    if (hash) {
      const candidate = 'tab-' + hash;
      if (Array.from(tabBtns).some(b => b.getAttribute('data-tab') === candidate)) {
        activateTab(candidate, false);
        return;
      }
    }
    try {
      const savedTab = localStorage.getItem('miniai_active_tab');
      if (savedTab && Array.from(tabBtns).some(b => b.getAttribute('data-tab') === savedTab)) {
        activateTab(savedTab, true);
        return;
      }
    } catch (_) {}
    activateTab('tab-chat', false);
  }

  window.addEventListener('hashchange', () => {
    const hash = window.location.hash.slice(1);
    if (hash) {
      const candidate = 'tab-' + hash;
      if (Array.from(tabBtns).some(b => b.getAttribute('data-tab') === candidate)) {
        activateTab(candidate, false);
      }
    }
  });

  shell = initStudioShell({
    onSelectTab: (targetTabId) => activateTab(targetTabId, true),
    state
  });

  setTimeout(() => {
    initTabFromHashOrStorage();
    if (shell) shell.updateContextualInspector(activeTabId);
  }, 0);

  // ── Slider Value Bindings & Storage ───────────────────────────────────────
  const bindSlider = (sliderId, valueId, suffix = '', decimals = null) => {
    const slider = document.getElementById(sliderId);
    const valueEl = document.getElementById(valueId);
    if (!slider || !valueEl) return;
    const fmt = v => (decimals !== null ? parseFloat(v).toFixed(decimals) : v);

    try {
      const saved = localStorage.getItem(`miniai_slider_${sliderId}`);
      if (saved !== null && !isNaN(parseFloat(saved))) {
        slider.value = saved;
      }
    } catch (_) {}

    valueEl.textContent = fmt(slider.value) + suffix;

    const onValChange = () => {
      valueEl.textContent = fmt(slider.value) + suffix;
      try {
        localStorage.setItem(`miniai_slider_${sliderId}`, slider.value);
      } catch (_) {}
    };

    slider.addEventListener('input', onValChange);
    slider.addEventListener('change', onValChange);
  };

  bindSlider('chat-temperature', 'val-temperature', '', 2);
  bindSlider('chat-top-p', 'val-top-p', '', 2);
  bindSlider('chat-repeat-penalty', 'val-repeat-penalty', '', 2);
  bindSlider('chat-max-tokens', 'val-max-tokens');
  bindSlider('vision-threshold', 'val-vision-threshold', '', 2);
  bindSlider('tts-speed', 'val-tts-speed', 'x', 1);
  bindSlider('fim-temperature', 'val-fim-temperature', '', 2);
  bindSlider('fim-max-tokens', 'val-fim-max-tokens');

  // ── Light / Dark Theme Toggle ─────────────────────────────────────────────
  const btnThemeToggle = document.getElementById('btn-theme-toggle');
  const applyTheme = (theme) => {
    const isLight = theme === 'light';
    document.documentElement.setAttribute('data-theme', isLight ? 'light' : 'dark');
    if (btnThemeToggle) {
      btnThemeToggle.title = isLight ? 'Switch to Dark Theme' : 'Switch to Light Theme';
      btnThemeToggle.innerHTML = `<svg class="icon-svg" aria-hidden="true"><use href="#${isLight ? 'i-moon' : 'i-sun'}"></use></svg>`;
    }
    try { localStorage.setItem('miniai_theme', isLight ? 'light' : 'dark'); } catch (_) {}
  };
  try {
    const savedTheme = localStorage.getItem('miniai_theme');
    if (savedTheme === 'light') applyTheme('light');
  } catch (_) {}
  if (btnThemeToggle) {
    btnThemeToggle.addEventListener('click', () => {
      const curr = document.documentElement.getAttribute('data-theme');
      applyTheme(curr === 'light' ? 'dark' : 'light');
    });
  }

  // ── Modal Focus Trap & Accessible Dialog Helper ──────────────────────────
  let activeModalTrap = null;

  function trapFocusInModal(modalEl, triggerEl, onClose) {
    activeModalTrap = { modalEl, triggerEl, onClose };
    const focusable = modalEl.querySelectorAll('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])');
    if (focusable.length > 0) {
      setTimeout(() => focusable[0].focus(), 50);
    }
  }

  function releaseModalFocusTrap() {
    if (activeModalTrap && activeModalTrap.triggerEl) {
      try { activeModalTrap.triggerEl.focus(); } catch (_) {}
    }
    activeModalTrap = null;
  }

  document.addEventListener('keydown', e => {
    if (!activeModalTrap) return;
    const { modalEl, onClose } = activeModalTrap;

    if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
      releaseModalFocusTrap();
      return;
    }

    if (e.key === 'Tab') {
      const focusables = Array.from(modalEl.querySelectorAll('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'));
      if (focusables.length === 0) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];

      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  });

  // ── System Status Popover & Server Health ─────────────────────────────────
  let healthRetryDelay = 5000;
  const systemStatusBtn = document.getElementById('system-status-btn');
  const systemPopover   = document.getElementById('system-popover');

  if (systemStatusBtn && systemPopover) {
    systemStatusBtn.setAttribute('aria-controls', 'system-popover');

    systemStatusBtn.addEventListener('click', e => {
      e.stopPropagation();
      const isExpanded = systemStatusBtn.getAttribute('aria-expanded') === 'true';
      systemStatusBtn.setAttribute('aria-expanded', String(!isExpanded));
      systemPopover.classList.toggle('hidden');
    });

    document.addEventListener('click', e => {
      if (!systemPopover.classList.contains('hidden') && !systemPopover.contains(e.target) && !systemStatusBtn.contains(e.target)) {
        systemPopover.classList.add('hidden');
        systemStatusBtn.setAttribute('aria-expanded', 'false');
      }
    });

    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && !systemPopover.classList.contains('hidden')) {
        systemPopover.classList.add('hidden');
        systemStatusBtn.setAttribute('aria-expanded', 'false');
      }
    });
  }

  async function checkServerHealth() {
    const statusDot        = document.getElementById('status-dot');
    const popoverStatusDot = document.getElementById('popover-status-dot');
    const statusSummary    = document.getElementById('system-status-summary');
    const statusBadge      = document.getElementById('server-status');
    const modelsCountBadge = document.getElementById('models-count');
    const memModelVal      = document.getElementById('mem-model-val');
    const memArenaVal      = document.getElementById('mem-arena-val');
    const memRssVal        = document.getElementById('mem-rss-val');
    const memTotalVal      = document.getElementById('mem-total-val');

    try {
      const res = await fetch('/health', { signal: AbortSignal.timeout(5000) });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      state.models = data.models || [];
      populateModelDropdowns();

      if (statusDot) statusDot.className = 'status-dot online';
      if (popoverStatusDot) popoverStatusDot.className = 'status-dot online';
      if (statusBadge) statusBadge.textContent = 'Online';
      if (modelsCountBadge) {
        modelsCountBadge.textContent = `${state.models.length} Model${state.models.length === 1 ? '' : 's'} Loaded`;
      }

      let memChipSummary = '';
      if (data.memory) {
        const toMb = bytes => (bytes > 0 ? (bytes / (1024 * 1024)).toFixed(0) : '0');
        const modelMb = Number(toMb(data.memory.model_bytes));
        const arenaMb = Number(toMb(data.memory.arena_capacity_bytes));
        const rssMb   = Number(toMb(data.memory.host_rss_bytes));
        const totalMb = modelMb + arenaMb;

        if (memModelVal) memModelVal.textContent = `${modelMb.toLocaleString()} MB`;
        if (memArenaVal) memArenaVal.textContent = `${arenaMb.toLocaleString()} MB`;
        if (memRssVal)   memRssVal.textContent   = `${rssMb.toLocaleString()} MB`;

        const totalDisplay = (totalMb >= 1024) ? `${(totalMb / 1024).toFixed(1)} GB` : `${totalMb} MB`;
        if (memTotalVal) memTotalVal.textContent = totalDisplay;

        const modelDisplay = (modelMb >= 1024) ? `${(modelMb / 1024).toFixed(1)} GB` : `${modelMb} MB`;
        memChipSummary = ` · ${modelDisplay}`;
      }

      if (statusSummary) {
        statusSummary.innerHTML = `<span class="nav-text-full">${state.models.length} Models${memChipSummary}</span><span class="nav-text-short">${state.models.length}M${memChipSummary}</span>`;
      }

      healthRetryDelay = 10000;
    } catch (err) {
      console.warn('Server check failed:', err.message);
      if (statusDot) statusDot.className = 'status-dot offline';
      if (popoverStatusDot) popoverStatusDot.className = 'status-dot offline';
      if (statusSummary) statusSummary.textContent = 'Offline';
      if (statusBadge) statusBadge.textContent = 'Offline';
      if (modelsCountBadge) modelsCountBadge.textContent = '0 Models Loaded';
      healthRetryDelay = Math.min(healthRetryDelay * 1.5, 30000);
    }
  }

  let lastModelsSignature = null;
  const LLM_ARCHS = ['llama', 'smollm2', 'gpt2', 'qwen3', 'lfm3', 'lfm2_moe', 'nanbeige', 'lfm3_omni', 'gemma4', 'hunyuan'];

  function updateTabModelBanners() {
    const tabRequirements = [
      { tabId: 'tab-chat', archs: LLM_ARCHS, desc: 'LLM / Multimodal model (e.g. Gemma 4, SmolLM2, Qwen3.5, LFM3-Omni, LFM2.5 MoE, Nanbeige 4.2, LLaMA-3.2, GPT-2)' },
      { tabId: 'tab-completion', archs: LLM_ARCHS, desc: 'Text generation model (e.g. Gemma 4, GPT-2, SmolLM2, Qwen3.5, LFM3-Omni, Nanbeige 4.2, LLaMA)' },
      { tabId: 'tab-translate', archs: LLM_ARCHS, desc: 'Translation or generative LLM (e.g. Hy-MT3-1.8B, Gemma 4, Qwen3.5, LLaMA)' },
      { tabId: 'tab-qa', archs: ['bert'], desc: 'BERT / DistilBERT QA model' },
      { tabId: 'tab-embeddings', archs: ['bert', 'clip', 'modernbert', 'embeddinggemma'], desc: 'Embedding model (e.g. MiniLM, ModernBERT, EmbeddingGemma)' },
      { tabId: 'tab-stt', archs: ['whisper', 'lfm3_omni'], desc: 'Whisper / LFM3-Omni STT model' },
      { tabId: 'tab-vision', archs: ['yolos', 'vit', 'clip', 'smolvlm', 'lfm3_omni', 'gemma4'], desc: 'Vision model (e.g. YOLOS, ViT, TinyCLIP, SmolVLM, LFM3-Omni, Gemma 4)' },
      { tabId: 'tab-tts', archs: ['kokoro', 'lfm3_omni'], desc: 'Kokoro / LFM3-Omni TTS model' },
      { tabId: 'tab-decide', archs: ['laya'], desc: 'Laya Decision model' },
      { tabId: 'tab-fim', archs: LLM_ARCHS, desc: 'Code LLM model (e.g. Gemma 4, SmolLM2, Qwen3.5, LFM3, LFM2.5 MoE, Nanbeige 4.2, LLaMA)' }
    ];

    tabRequirements.forEach(({ tabId, archs, desc }) => {
      const hasMatch = state.models.some(m => archs.includes(m.arch));

      // Update sidebar tab availability indicator & explanatory tooltip
      const tabBtn = document.querySelector(`.sidebar-nav .tab-btn[data-tab="${tabId}"]`);
      if (tabBtn) {
        tabBtn.classList.toggle('tab-has-model', hasMatch);
        tabBtn.classList.toggle('tab-no-model', !hasMatch);
        tabBtn.title = hasMatch
          ? 'Compatible model loaded & ready'
          : `Not installed — click to download a ${desc}`;
      }

      const panel = document.getElementById(tabId);
      if (!panel) return;
      let banner = panel.querySelector('.tab-model-warning-banner');
      if (!hasMatch) {
        if (!banner) {
          banner = document.createElement('div');
          banner.className = 'tab-model-warning-banner';
          panel.prepend(banner);
        }
        banner.innerHTML = `<span><svg class="icon-svg xs" aria-hidden="true"><use href="#i-alert"></use></svg> Not installed: no ${escapeHtml(desc)} loaded.</span> <button type="button" class="btn-open-mm-inline">Download Model</button>`;
        const btn = banner.querySelector('.btn-open-mm-inline');
        if (btn) btn.onclick = () => openModelManager();
        banner.classList.remove('hidden');
      } else if (banner) {
        banner.classList.add('hidden');
      }
    });
  }

  function populateModelDropdowns() {
    const currentSignature = JSON.stringify(state.models.map(m => m.id + ':' + m.arch));
    if (currentSignature === lastModelsSignature) return;
    lastModelsSignature = currentSignature;

    const selects = {
      chat: document.getElementById('chat-model-select'),
      completion: document.getElementById('completion-model-select'),
      qa: document.getElementById('qa-model-select'),
      embed: document.getElementById('embed-model-select'),
      stt: document.getElementById('stt-model-select'),
      vision: document.getElementById('vision-model-select'),
      tts: document.getElementById('tts-model-select'),
      va: document.getElementById('va-model-select'),
      laya: document.getElementById('laya-model-select'),
      fim: document.getElementById('fim-model-select'),
      translate: document.getElementById('translate-model-select')
    };

    const isLlm = m => LLM_ARCHS.includes(m.arch);
    const archFilters = {
      chat: isLlm,
      completion: isLlm,
      qa: m => m.arch === 'bert',
      embed: m => m.arch === 'bert' || m.arch === 'clip' || m.arch === 'modernbert' || m.arch === 'embeddinggemma',
      stt: m => m.arch === 'whisper' || m.arch === 'lfm3_omni',
      vision: m => m.arch === 'yolos' || m.arch === 'vit' || m.arch === 'clip' || m.arch === 'smolvlm' || m.arch === 'lfm3_omni' || m.arch === 'gemma4',
      tts: m => m.arch === 'kokoro' || m.arch === 'lfm3_omni',
      va: isLlm,
      laya: m => m.arch === 'laya',
      fim: isLlm,
      translate: isLlm
    };

    const defaultLabels = {
      chat: 'Auto Detect (SmolLM2 / Qwen3.5 / LFM3-Omni / LFM3 / Nanbeige / LLaMA / GPT-2)',
      completion: 'Auto Detect (GPT-2 / SmolLM2 / Qwen3.5 / LFM3-Omni / Nanbeige / LLaMA)',
      qa: 'Auto Detect (DistilBERT / BERT)',
      embed: 'Auto Detect (MiniLM / ModernBERT / EmbeddingGemma / TinyCLIP)',
      stt: 'Auto Detect (Whisper / LFM3-Omni)',
      vision: 'Auto Detect (YOLOS / ViT / TinyCLIP / SmolVLM / LFM3-Omni)',
      tts: 'Auto Detect (Kokoro / LFM3-Omni)',
      va: 'Auto Detect',
      laya: 'Auto Detect (Laya)',
      fim: 'Auto Detect (SmolLM2 / Qwen3.5 / LFM2.5 / LFM3 / Nanbeige / LLaMA / GPT-2)',
      translate: 'Auto Detect (Hy-MT3 / LLM)'
    };

    Object.entries(selects).forEach(([key, selectEl]) => {
      if (!selectEl) return;
      const currentVal = selectEl.value;
      selectEl.innerHTML = `<option value="">${defaultLabels[key] || 'Auto Detect'}</option>`;
      state.models.filter(archFilters[key]).forEach(m => {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.id;
        opt.title = `${m.id} (${m.arch})`;
        selectEl.appendChild(opt);
      });
      if ([...selectEl.options].some(o => o.value === currentVal)) {
        selectEl.value = currentVal;
      }
      if (key === 'chat') {
        selectEl.dispatchEvent(new Event('change'));
      }
    });

    if (typeof updateVisionUIForModel === 'function') {
      updateVisionUIForModel();
    }

    updateTabModelBanners();

    const hasWhisper = state.models.some(m => m.arch === 'whisper');
    const hasLlm = state.models.some(isLlm);
    const hasKokoro = state.models.some(m => m.arch === 'kokoro');
    const vaWarning = document.getElementById('va-model-warning');
    if (vaWarning) {
      vaWarning.classList.toggle('hidden', hasWhisper && hasLlm && hasKokoro);
    }
  }

  let healthTimeout = null;
  function scheduleNextHealthCheck(delay = healthRetryDelay) {
    if (healthTimeout) clearTimeout(healthTimeout);
    healthTimeout = setTimeout(async () => {
      if (!document.hidden) {
        await checkServerHealth();
      }
      scheduleNextHealthCheck(healthRetryDelay);
    }, delay);
  }

  checkServerHealth().then(() => scheduleNextHealthCheck(healthRetryDelay));

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) {
      checkServerHealth().then(() => scheduleNextHealthCheck(healthRetryDelay));
    }
  });

  // ── Mobile Chat Config Accordion Toggle ───────────────────────────────────
  const chatSidebar = document.getElementById('chat-sidebar');
  const chatSidebarToggle = document.getElementById('chat-sidebar-toggle');
  const chatSidebarToggleBadge = document.getElementById('chat-sidebar-toggle-badge');
  if (chatSidebarToggle && chatSidebar) {
    chatSidebarToggle.addEventListener('click', () => {
      if (window.innerWidth <= 860) {
        const isOpen = chatSidebar.classList.toggle('open');
        if (chatSidebarToggleBadge) {
          chatSidebarToggleBadge.textContent = isOpen ? 'Hide ▴' : 'Config ▾';
        }
      }
    });
  }

  // ── Question Answering Tab ────────────────────────────────────────────────
  const btnAnswerQa = document.getElementById('btn-answer-qa');
  const qaResult = document.getElementById('qa-result');
  const qaAnswerText = document.getElementById('qa-answer-text');
  const btnCopyQa = document.getElementById('btn-copy-qa');

  if (btnCopyQa) {
    btnCopyQa.addEventListener('click', async () => {
      const text = qaAnswerText ? qaAnswerText.textContent : '';
      if (text) {
        const ok = await copyTextToClipboard(text);
        showToast(ok ? 'Answer copied to clipboard!' : 'Clipboard unavailable on this origin', ok ? 'success' : 'error');
      }
    });
  }

  if (btnAnswerQa) {
    btnAnswerQa.addEventListener('click', async () => {
      const context = document.getElementById('qa-context').value.trim();
      const question = document.getElementById('qa-question').value.trim();
      const model = document.getElementById('qa-model-select').value;

      if (!context || !question) {
        showToast('Please provide both a context passage and a question.', 'warning');
        return;
      }

      setButtonLoading(btnAnswerQa, true, 'Analyzing...', 'Find Answer');

      try {
        const response = await fetch('/v1/qa', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: model || undefined, context, question })
        });

        if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);
        const data = await response.json();

        qaAnswerText.textContent = data.answer || '(No answer found in context)';
        qaResult.classList.remove('hidden');
      } catch (err) {
        showToast(`Question Answering failed: ${err.message}`, 'error');
      } finally {
        setButtonLoading(btnAnswerQa, false, '', 'Find Answer');
      }
    });
  }

  // ── Initialize Global Modal Modules (Tab modules lazy-load via activateTab) ─
  ({ openModelManager } = initModelManager({
    checkServerHealth,
    trapFocusInModal,
    releaseModalFocusTrap
  }));
  initVoiceAgent({
    state,
    openModelManager,
    trapFocusInModal,
    releaseModalFocusTrap
  });
};

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initApp);
} else {
  initApp();
}
