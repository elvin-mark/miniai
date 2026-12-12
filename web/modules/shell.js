// miniai Web UI — Studio Shell, Command Palette & Contextual Inspector
import { escapeHtml } from './utils.js';

export function initStudioShell({ onSelectTab, state }) {
  const sidebar = document.getElementById('main-sidebar');
  const inspector = document.getElementById('main-inspector');
  const btnToggleSidebar = document.getElementById('btn-toggle-sidebar');
  const btnToggleInspector = document.getElementById('btn-toggle-inspector');
  const btnCloseInspector = document.getElementById('btn-close-inspector');
  const drawerBackdrop = document.getElementById('mobile-drawer-backdrop');
  const headerTaskPill = document.getElementById('header-task-pill');
  const paletteModal = document.getElementById('command-palette-modal');
  const paletteInput = document.getElementById('palette-search-input');
  const paletteResults = document.getElementById('palette-results');
  const btnOpenPalette = document.getElementById('btn-open-palette');
  const activeTaskTitle = document.getElementById('header-active-task-title');
  const activeTaskIcon = document.getElementById('header-active-task-icon');

  function syncMobileBackdrop() {
    if (!drawerBackdrop) return;
    const isMobileSidebarDrawer = window.innerWidth <= 860 && sidebar && !sidebar.classList.contains('collapsed');
    const isMobileInspectorDrawer = window.innerWidth <= 1100 && inspector && !inspector.classList.contains('collapsed');
    drawerBackdrop.classList.toggle('hidden', !(isMobileSidebarDrawer || isMobileInspectorDrawer));
  }

  function closeMobileDrawers() {
    if (window.innerWidth <= 860 && sidebar) {
      sidebar.classList.add('collapsed');
    }
    if (window.innerWidth <= 1100 && inspector) {
      inspector.classList.add('collapsed');
      if (btnToggleInspector) btnToggleInspector.classList.remove('active');
    }
    syncMobileBackdrop();
  }

  function safeStorageGet(key) {
    try { return localStorage.getItem(key); } catch (_) { return null; }
  }
  function safeStorageSet(key, val) {
    try { localStorage.setItem(key, val); } catch (_) {}
  }

  // ── 1. Sidebar Collapse State ───────────────────────────────────────────
  const savedSidebar = safeStorageGet('miniai_sidebar_collapsed');
  if (window.innerWidth <= 860) {
    if (sidebar) sidebar.classList.add('collapsed');
  } else if (savedSidebar === 'true' && sidebar) {
    sidebar.classList.add('collapsed');
  }

  if (btnToggleSidebar && sidebar) {
    btnToggleSidebar.addEventListener('click', () => {
      sidebar.classList.toggle('collapsed');
      const isCollapsed = sidebar.classList.contains('collapsed');
      if (window.innerWidth > 860) {
        safeStorageSet('miniai_sidebar_collapsed', isCollapsed ? 'true' : 'false');
      } else if (!isCollapsed && inspector && !inspector.classList.contains('collapsed')) {
        inspector.classList.add('collapsed');
        if (btnToggleInspector) btnToggleInspector.classList.remove('active');
      }
      syncMobileBackdrop();
    });

    // Auto-close mobile sidebar drawer when a task tab is chosen
    sidebar.querySelectorAll('.tab-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        if (window.innerWidth <= 860) {
          sidebar.classList.add('collapsed');
          syncMobileBackdrop();
        }
      });
    });
  }

  // ── 2. Inspector Toggle State ───────────────────────────────────────────
  const savedInspector = safeStorageGet('miniai_inspector_open');
  if (window.innerWidth <= 1100) {
    if (inspector) inspector.classList.add('collapsed');
    if (btnToggleInspector) btnToggleInspector.classList.remove('active');
  } else if (savedInspector === 'false' && inspector) {
    inspector.classList.add('collapsed');
    if (btnToggleInspector) btnToggleInspector.classList.remove('active');
  } else if (inspector) {
    inspector.classList.remove('collapsed');
    if (btnToggleInspector) btnToggleInspector.classList.add('active');
  }

  if (btnToggleInspector && inspector) {
    btnToggleInspector.addEventListener('click', () => {
      inspector.classList.toggle('collapsed');
      const isOpen = !inspector.classList.contains('collapsed');
      btnToggleInspector.classList.toggle('active', isOpen);
      if (window.innerWidth > 1100) {
        safeStorageSet('miniai_inspector_open', isOpen ? 'true' : 'false');
      } else if (isOpen && window.innerWidth <= 860 && sidebar && !sidebar.classList.contains('collapsed')) {
        sidebar.classList.add('collapsed');
      }
      syncMobileBackdrop();
    });
  }

  if (btnCloseInspector && inspector) {
    btnCloseInspector.addEventListener('click', () => {
      inspector.classList.add('collapsed');
      if (btnToggleInspector) btnToggleInspector.classList.remove('active');
      syncMobileBackdrop();
    });
  }

  if (drawerBackdrop) {
    drawerBackdrop.addEventListener('click', closeMobileDrawers);
  }

  window.addEventListener('resize', syncMobileBackdrop);

  // ── 3. Dynamic Contextual Inspector Synchronization ───────────────────────
  const taskTitles = {
    'tab-chat': { title: 'Chat & LLM', icon: 'i-chat' },
    'tab-completion': { title: 'Text Completion', icon: 'i-text' },
    'tab-translate': { title: 'Translate', icon: 'i-text' },
    'tab-qa': { title: 'Question Answering', icon: 'i-qa' },
    'tab-embeddings': { title: 'Embeddings & Similarity', icon: 'i-embed' },
    'tab-stt': { title: 'Speech-to-Text', icon: 'i-stt' },
    'tab-vision': { title: 'Vision & Multimodal', icon: 'i-vision' },
    'tab-tts': { title: 'Text-to-Speech', icon: 'i-tts' },
    'tab-decide': { title: 'Decision Engine (Laya)', icon: 'i-decide' },
    'tab-fim': { title: 'Code Infill (FIM)', icon: 'i-fim' }
  };

  function updateContextualInspector(tabId) {
    // Update header active task badge
    const info = taskTitles[tabId] || { title: 'Workspace', icon: 'i-sliders' };
    if (activeTaskTitle) activeTaskTitle.textContent = info.title;
    if (activeTaskIcon) {
      activeTaskIcon.innerHTML = `<svg class="icon-svg"><use href="#${info.icon}"></use></svg>`;
    }

    // Toggle contextual inspector sections
    const inspectorSections = document.querySelectorAll('.inspector-task-section');
    inspectorSections.forEach(sec => {
      const target = sec.getAttribute('data-inspector-tab');
      if (target === tabId || (target === 'tab-chat' && tabId === 'tab-fim')) {
        sec.classList.remove('hidden');
      } else {
        sec.classList.add('hidden');
      }
    });

    const inspectorEmptyHint = document.getElementById('inspector-empty-hint');
    const hasSection = Array.from(inspectorSections).some(
      s => s.getAttribute('data-inspector-tab') === tabId
    );
    if (inspectorEmptyHint) {
      inspectorEmptyHint.classList.toggle('hidden', hasSection);
    }
  }

  // ── 4. Command Palette (Ctrl/Cmd + K) ──────────────────────────────────
  const paletteCommands = [
    { id: 'tab-chat', type: 'task', title: 'Chat & LLM', desc: 'Conversational assistant with streaming & think mode', icon: 'i-chat' },
    { id: 'tab-completion', type: 'task', title: 'Text Completion', desc: 'Raw autoregressive text completion playground', icon: 'i-text' },
    { id: 'tab-fim', type: 'task', title: 'Code Infill (FIM)', desc: 'Fill-in-the-middle code generation', icon: 'i-fim' },
    { id: 'tab-translate', type: 'task', title: 'Translate', desc: 'Multilingual translation with local LLMs', icon: 'i-text' },
    { id: 'tab-qa', type: 'task', title: 'Question Answering', desc: 'Extractive passage QA with DistilBERT SQuAD', icon: 'i-qa' },
    { id: 'tab-embeddings', type: 'task', title: 'Embeddings & Similarity', desc: 'Dense vector search & 2D PCA projection', icon: 'i-embed' },
    { id: 'tab-stt', type: 'task', title: 'Speech-to-Text', desc: 'Whisper audio transcription & live microphone', icon: 'i-stt' },
    { id: 'tab-vision', type: 'task', title: 'Vision & Multimodal', desc: 'YOLOS object detection, ViT & SmolVLM image chat', icon: 'i-vision' },
    { id: 'tab-tts', type: 'task', title: 'Text-to-Speech', desc: 'Kokoro-82M neural voice synthesis', icon: 'i-tts' },
    { id: 'tab-decide', type: 'task', title: 'Decision Engine (Laya)', desc: 'Option scoring & action escalation', icon: 'i-decide' },
    { id: 'page-arch', type: 'nav', title: 'Architecture Visualizer', desc: 'Interactive deep dive into all 18 supported architectures', icon: 'i-arch', url: '/architectures' },
    { id: 'page-wasm', type: 'nav', title: 'WebAssembly Studio', desc: 'Zero-server standalone client neural runtime', icon: 'i-wasm', url: '/wasm' },
    { id: 'page-docs', type: 'nav', title: 'API Documentation', desc: 'OpenAI-compatible endpoints reference & schemas', icon: 'i-docs', url: '/docs' },
    { id: 'act-models', type: 'action', title: 'Open Model Manager', desc: 'Inspect, download, and activate local models', icon: 'i-box', action: 'models' },
    { id: 'act-voice', type: 'action', title: 'Open Voice Agent', desc: 'Full-duplex real-time audio conversation orb', icon: 'i-stt', action: 'voice' },
    { id: 'act-inspector', type: 'action', title: 'Toggle Parameter Inspector', desc: 'Show or hide the right configuration drawer', icon: 'i-sliders', action: 'inspector' }
  ];

  function getAllPaletteCommands() {
    const modelCmds = (state?.models || []).map(m => ({
      id: m.id,
      type: 'model',
      title: `Switch Chat Model: ${m.id}`,
      desc: `Architecture: ${m.arch}`,
      icon: 'i-box'
    }));
    return [...paletteCommands, ...modelCmds];
  }

  let selectedIdx = 0;
  let filteredCommands = [...paletteCommands];

  function openPalette() {
    if (!paletteModal) return;
    paletteModal.classList.remove('hidden');
    if (paletteInput) {
      paletteInput.value = '';
      paletteInput.focus();
    }
    renderPaletteResults(getAllPaletteCommands());
  }

  function closePalette() {
    if (!paletteModal) return;
    paletteModal.classList.add('hidden');
  }

  function renderPaletteResults(items) {
    filteredCommands = items;
    selectedIdx = 0;
    if (!paletteResults) return;

    if (items.length === 0) {
      paletteResults.innerHTML = `
        <div class="palette-empty">No matching commands or models found</div>
      `;
      return;
    }

    paletteResults.innerHTML = items.map((cmd, idx) => `
      <div class="palette-item ${idx === 0 ? 'selected' : ''}" data-idx="${idx}">
        <span class="palette-item-icon">
          <svg class="icon-svg"><use href="#${escapeHtml(cmd.icon)}"></use></svg>
        </span>
        <div class="palette-item-content">
          <div class="palette-item-title">${escapeHtml(cmd.title)}</div>
          <div class="palette-item-desc">${escapeHtml(cmd.desc)}</div>
        </div>
        <span class="palette-item-badge">${escapeHtml(String(cmd.type).toUpperCase())}</span>
      </div>
    `).join('');

    paletteResults.querySelectorAll('.palette-item').forEach(el => {
      el.addEventListener('click', () => {
        const idx = parseInt(el.getAttribute('data-idx'), 10);
        executeCommand(filteredCommands[idx]);
      });
      el.addEventListener('mouseenter', () => {
        paletteResults.querySelectorAll('.palette-item').forEach(i => i.classList.remove('selected'));
        el.classList.add('selected');
        selectedIdx = parseInt(el.getAttribute('data-idx'), 10);
      });
    });
  }

  function executeCommand(cmd) {
    if (!cmd) return;
    closePalette();

    if (cmd.type === 'task') {
      if (typeof onSelectTab === 'function') {
        onSelectTab(cmd.id);
      }
    } else if (cmd.type === 'model') {
      if (typeof onSelectTab === 'function') {
        onSelectTab('tab-chat');
      }
      const chatSel = document.getElementById('chat-model-select');
      if (chatSel && [...chatSel.options].some(o => o.value === cmd.id)) {
        chatSel.value = cmd.id;
        chatSel.dispatchEvent(new Event('change'));
      }
    } else if (cmd.type === 'nav' && cmd.url) {
      window.location.href = cmd.url;
    } else if (cmd.type === 'action') {
      if (cmd.action === 'models') {
        const btn = document.getElementById('btn-open-model-manager');
        if (btn) btn.click();
      } else if (cmd.action === 'voice') {
        const btn = document.getElementById('btn-open-voice-agent');
        if (btn) btn.click();
      } else if (cmd.action === 'inspector') {
        if (btnToggleInspector) btnToggleInspector.click();
      }
    }
  }

  if (paletteInput) {
    paletteInput.addEventListener('input', () => {
      const q = paletteInput.value.trim().toLowerCase();
      const allCmds = getAllPaletteCommands();
      if (!q) {
        renderPaletteResults(allCmds);
        return;
      }
      const matched = allCmds.filter(c =>
        c.title.toLowerCase().includes(q) ||
        c.desc.toLowerCase().includes(q) ||
        c.id.toLowerCase().includes(q)
      );
      renderPaletteResults(matched);
    });

    paletteInput.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        if (filteredCommands.length > 0) {
          selectedIdx = (selectedIdx + 1) % filteredCommands.length;
          updateSelectedPaletteItem();
        }
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        if (filteredCommands.length > 0) {
          selectedIdx = (selectedIdx - 1 + filteredCommands.length) % filteredCommands.length;
          updateSelectedPaletteItem();
        }
      } else if (e.key === 'Enter') {
        e.preventDefault();
        if (filteredCommands[selectedIdx]) {
          executeCommand(filteredCommands[selectedIdx]);
        }
      } else if (e.key === 'Escape') {
        e.preventDefault();
        closePalette();
      }
    });
  }

  function updateSelectedPaletteItem() {
    if (!paletteResults) return;
    const items = paletteResults.querySelectorAll('.palette-item');
    items.forEach((item, idx) => {
      item.classList.toggle('selected', idx === selectedIdx);
      if (idx === selectedIdx) {
        item.scrollIntoView({ block: 'nearest' });
      }
    });
  }

  // Keyboard shortcut listener for Ctrl+K / Cmd+K
  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (paletteModal && !paletteModal.classList.contains('hidden')) {
        closePalette();
      } else {
        openPalette();
      }
    } else if (e.key === 'Escape' && paletteModal && !paletteModal.classList.contains('hidden')) {
      closePalette();
    }
  });

  if (btnOpenPalette) {
    btnOpenPalette.addEventListener('click', openPalette);
  }

  if (headerTaskPill) {
    headerTaskPill.addEventListener('click', openPalette);
    headerTaskPill.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        openPalette();
      }
    });
  }

  if (paletteModal) {
    paletteModal.addEventListener('click', (e) => {
      if (e.target === paletteModal) {
        closePalette();
      }
    });
  }

  return {
    updateContextualInspector,
    openPalette,
    closePalette
  };
}
