// miniai Web UI — Fill-in-the-Middle (FIM) Code Infill Module

import { showToast } from './toast.js';
import { setButtonLoading, readSSE, copyTextToClipboard } from './utils.js';

const FIM_PRESETS = {
  fibonacci: {
    lang: 'Python',
    prefix: `def fibonacci(n: int) -> int:
    """Return the nth Fibonacci number efficiently using iteration."""
`,
    suffix: `
    return b
`
  },
  binary_search: {
    lang: 'Python',
    prefix: `def binary_search(arr: list[int], target: int) -> int:
    """Return the index of target in sorted arr, or -1 if not found."""
    left, right = 0, len(arr) - 1
`,
    suffix: `
    return -1
`
  },
  c_aligned: {
    lang: 'C',
    prefix: `void *miniai_aligned_alloc(size_t alignment, size_t size) {
    void *ptr = NULL;
`,
    suffix: `
    return ptr;
}
`
  },
  js_debounce: {
    lang: 'JavaScript',
    prefix: `function debounce(func, waitMs) {
    let timeoutId = null;
    return function(...args) {
`,
    suffix: `
    };
}
`
  },
  sql_query: {
    lang: 'SQL',
    prefix: `SELECT customer_id, customer_name, SUM(amount) AS total_spent
FROM orders
JOIN customers USING(customer_id)
`,
    suffix: `
HAVING total_spent > 1000
ORDER BY total_spent DESC;
`
  },
  blank: {
    lang: 'Code',
    prefix: `// Prefix code before insertion\n`,
    suffix: `\n// Suffix code after insertion\n`
  }
};

export function initFim() {
  const fimUnifiedCode      = document.getElementById('fim-unified-code');
  const fimGhostPreview     = document.getElementById('fim-ghost-preview');
  const fimPrefixCode       = document.getElementById('fim-prefix-code');
  const fimSuffixCode       = document.getElementById('fim-suffix-code');
  const fimMiddleResult     = document.getElementById('fim-middle-result');
  const fimMergedResult     = document.getElementById('fim-merged-result');
  const fimModelSelect      = document.getElementById('fim-model-select');
  const fimTemperature      = document.getElementById('fim-temperature');
  const fimMaxTokens        = document.getElementById('fim-max-tokens');
  const fimStreamToggle     = document.getElementById('fim-stream-toggle');
  const btnRunFim           = document.getElementById('btn-run-fim');
  const btnCopyFim          = document.getElementById('btn-copy-fim');
  const btnClearFim         = document.getElementById('btn-clear-fim');
  const btnCopyMerged       = document.getElementById('btn-copy-merged');
  const btnFimModeUnified   = document.getElementById('btn-fim-mode-unified');
  const btnFimModeSplit     = document.getElementById('btn-fim-mode-split');
  const fimUnifiedView      = document.getElementById('fim-unified-view');
  const fimSplitView        = document.getElementById('fim-split-view');
  const fimTelemetryBadge   = document.getElementById('fim-telemetry-badge');
  const fimEditorLangBadge  = document.getElementById('fim-editor-lang-badge');

  let currentFimMode = 'unified';
  let isFimRunning = false;
  let fimAbortController = null;

  function loadFimPreset(presetKey) {
    const preset = FIM_PRESETS[presetKey] || FIM_PRESETS.fibonacci;
    if (fimEditorLangBadge) fimEditorLangBadge.textContent = preset.lang;

    if (fimUnifiedCode) {
      fimUnifiedCode.value = `${preset.prefix}<FILL>${preset.suffix}`;
    }
    if (fimPrefixCode) fimPrefixCode.value = preset.prefix;
    if (fimSuffixCode) fimSuffixCode.value = preset.suffix;
    if (fimMiddleResult) {
      fimMiddleResult.innerHTML = '<span class="code-placeholder">// AI-generated code will stream here...</span>';
    }
    if (fimMergedResult) {
      fimMergedResult.innerHTML = '<span class="code-placeholder">// Merged code preview...</span>';
    }
    if (fimGhostPreview) {
      fimGhostPreview.classList.add('hidden');
      fimGhostPreview.textContent = '';
    }
    if (fimTelemetryBadge) fimTelemetryBadge.classList.add('hidden');

    document.querySelectorAll('.fim-presets-list [data-fim-preset]').forEach(btn => {
      btn.classList.toggle('active', btn.getAttribute('data-fim-preset') === presetKey);
    });
  }

  function setFimMode(mode) {
    currentFimMode = mode;
    if (mode === 'unified') {
      btnFimModeUnified?.classList.add('active');
      btnFimModeSplit?.classList.remove('active');
      fimUnifiedView?.classList.remove('hidden');
      fimSplitView?.classList.add('hidden');
      if (fimPrefixCode && fimSuffixCode && fimUnifiedCode) {
        if (!fimUnifiedCode.value.trim() && (fimPrefixCode.value || fimSuffixCode.value)) {
          fimUnifiedCode.value = `${fimPrefixCode.value}<FILL>${fimSuffixCode.value}`;
        }
      }
    } else {
      btnFimModeSplit?.classList.add('active');
      btnFimModeUnified?.classList.remove('active');
      fimSplitView?.classList.remove('hidden');
      fimUnifiedView?.classList.add('hidden');
      if (fimUnifiedCode && fimPrefixCode && fimSuffixCode) {
        const val = fimUnifiedCode.value;
        const fillIdx = val.indexOf('<FILL>');
        if (fillIdx >= 0) {
          fimPrefixCode.value = val.substring(0, fillIdx);
          fimSuffixCode.value = val.substring(fillIdx + 6);
        }
      }
    }
  }

  btnFimModeUnified?.addEventListener('click', () => setFimMode('unified'));
  btnFimModeSplit?.addEventListener('click', () => setFimMode('split'));

  document.querySelectorAll('.fim-presets-list [data-fim-preset]').forEach(btn => {
    btn.addEventListener('click', () => {
      const presetKey = btn.getAttribute('data-fim-preset');
      loadFimPreset(presetKey);
    });
  });

  if (fimUnifiedCode) {
    fimUnifiedCode.addEventListener('keydown', (e) => {
      if (e.key === 'Tab' && !e.shiftKey) {
        if (fimUnifiedCode.value.includes('<FILL>')) {
          e.preventDefault();
          runFimInfill();
          return;
        }
        e.preventDefault();
        const start = fimUnifiedCode.selectionStart;
        const end = fimUnifiedCode.selectionEnd;
        fimUnifiedCode.value = fimUnifiedCode.value.substring(0, start) + '    ' + fimUnifiedCode.value.substring(end);
        fimUnifiedCode.selectionStart = fimUnifiedCode.selectionEnd = start + 4;
      } else if (e.key === ' ' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        runFimInfill();
      } else if (e.key === 'Escape' && isFimRunning) {
        e.preventDefault();
        if (fimAbortController) fimAbortController.abort();
      }
    });
  }

  async function runFimInfill() {
    if (isFimRunning) return;

    let prefix = '';
    let suffix = '';
    let fillStartIndex = -1;
    let fillEndIndex = -1;
    const initialUnifiedVal = fimUnifiedCode ? fimUnifiedCode.value : '';

    if (currentFimMode === 'unified') {
      const val = fimUnifiedCode?.value || '';
      const fillIdx = val.indexOf('<FILL>');
      if (fillIdx >= 0) {
        prefix = val.substring(0, fillIdx);
        suffix = val.substring(fillIdx + 6);
        fillStartIndex = fillIdx;
        fillEndIndex = fillIdx + 6;
      } else {
        const cursor = fimUnifiedCode ? fimUnifiedCode.selectionStart : 0;
        prefix = val.substring(0, cursor);
        suffix = val.substring(cursor);
        fillStartIndex = cursor;
        fillEndIndex = cursor;
      }
    } else {
      prefix = fimPrefixCode?.value || '';
      suffix = fimSuffixCode?.value || '';
    }

    if (!prefix && !suffix) {
      showToast('Please provide prefix or suffix code to infill.', 'warning');
      return;
    }

    const model = fimModelSelect ? fimModelSelect.value : '';
    const temp = fimTemperature ? parseFloat(fimTemperature.value) : 0.2;
    const maxTok = fimMaxTokens ? parseInt(fimMaxTokens.value, 10) : 96;
    const isStreaming = fimStreamToggle ? fimStreamToggle.checked : true;

    isFimRunning = true;
    setButtonLoading(btnRunFim, true, 'Synthesizing...', '⚡ Infill Code');
    if (fimTelemetryBadge) {
      fimTelemetryBadge.classList.remove('hidden');
      fimTelemetryBadge.textContent = 'Generating code...';
    }

    if (fimGhostPreview) {
      fimGhostPreview.classList.remove('hidden');
      fimGhostPreview.textContent = '⚡ Infilling code...';
    }
    if (fimMiddleResult) fimMiddleResult.textContent = '';
    if (fimMergedResult) fimMergedResult.textContent = '';

    fimAbortController = new AbortController();
    const t0 = performance.now();
    let tFirstToken = null;
    let tokenCount = 0;
    let infilledText = '';

    try {
      const response = await fetch('/v1/fim/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: fimAbortController.signal,
        body: JSON.stringify({
          model: model || undefined,
          prompt: prefix,
          suffix: suffix,
          temperature: temp,
          max_tokens: maxTok,
          stream: isStreaming
        })
      });

      if (!response.ok) {
        throw new Error(`Server returned HTTP ${response.status}`);
      }

      if (isStreaming) {
        await readSSE(response, ({ data }) => {
          const piece = data?.choices?.[0]?.text;
          if (!piece) return;

          if (tFirstToken === null) tFirstToken = performance.now();
          tokenCount++;
          infilledText += piece;

          if (fimMiddleResult) fimMiddleResult.textContent = infilledText;
          if (fimGhostPreview) fimGhostPreview.textContent = infilledText;
          if (fimMergedResult) fimMergedResult.textContent = `${prefix}${infilledText}${suffix}`;

          const elapsedSec = (performance.now() - t0) / 1000;
          const tokPerSec = elapsedSec > 0 ? (tokenCount / elapsedSec).toFixed(1) : '0.0';
          if (fimTelemetryBadge) {
            fimTelemetryBadge.textContent = `⚡ ${tokPerSec} tok/s · ${tokenCount} tokens`;
          }
        }, { signal: fimAbortController.signal });
      } else {
        const data = await response.json();
        infilledText = data.choices?.[0]?.text || '';
        tokenCount = data.usage?.completion_tokens || 1;
        tFirstToken = performance.now();
      }

      const tEnd = performance.now();
      const totalSec = (tEnd - t0) / 1000;
      const ttftMs = tFirstToken ? Math.round(tFirstToken - t0) : 0;
      const speed = totalSec > 0 ? (tokenCount / totalSec).toFixed(1) : '0.0';

      if (fimMiddleResult) fimMiddleResult.textContent = infilledText;
      if (fimMergedResult) fimMergedResult.textContent = `${prefix}${infilledText}${suffix}`;

      if (currentFimMode === 'unified' && fimUnifiedCode) {
        const fullVal = fimUnifiedCode.value;
        if (fillStartIndex >= 0 && fullVal === initialUnifiedVal) {
          const before = fullVal.substring(0, fillStartIndex);
          const after = fullVal.substring(fillEndIndex);
          fimUnifiedCode.value = `${before}${infilledText}${after}`;
          fimUnifiedCode.selectionStart = fillStartIndex;
          fimUnifiedCode.selectionEnd = fillStartIndex + infilledText.length;
        }
        if (fimGhostPreview) {
          fimGhostPreview.classList.add('hidden');
        }
      }

      if (fimTelemetryBadge) {
        fimTelemetryBadge.textContent = `⚡ ${speed} tok/s · TTFT: ${ttftMs} ms · ${tokenCount} tokens in ${totalSec.toFixed(2)}s`;
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        if (fimTelemetryBadge) {
          fimTelemetryBadge.classList.remove('hidden');
          fimTelemetryBadge.textContent = '⏹ Stopped';
        }
        if (fimGhostPreview) {
          fimGhostPreview.classList.add('hidden');
        }
      } else {
        console.error('FIM infilled error:', err);
        if (fimTelemetryBadge) {
          fimTelemetryBadge.classList.remove('hidden');
          fimTelemetryBadge.textContent = `Error: ${err.message}`;
        }
      }
    } finally {
      isFimRunning = false;
      fimAbortController = null;
      setButtonLoading(btnRunFim, false, '', '⚡ Infill Code');
    }
  }

  btnRunFim?.addEventListener('click', runFimInfill);

  btnClearFim?.addEventListener('click', () => {
    if (fimUnifiedCode) fimUnifiedCode.value = '';
    if (fimPrefixCode) fimPrefixCode.value = '';
    if (fimSuffixCode) fimSuffixCode.value = '';
    if (fimMiddleResult) fimMiddleResult.innerHTML = '<span class="code-placeholder">// AI-generated code will stream here...</span>';
    if (fimMergedResult) fimMergedResult.innerHTML = '<span class="code-placeholder">// Merged code preview...</span>';
    if (fimGhostPreview) {
      fimGhostPreview.classList.add('hidden');
      fimGhostPreview.textContent = '';
    }
    if (fimTelemetryBadge) fimTelemetryBadge.classList.add('hidden');
  });

  const copyToClipboard = async (text, btn, successLabel = '✓ Copied!') => {
    if (!text) return;
    const ok = await copyTextToClipboard(text);
    if (ok) {
      const orig = btn.textContent;
      btn.textContent = successLabel;
      setTimeout(() => { btn.textContent = orig; }, 1500);
    } else {
      showToast('Clipboard unavailable on this origin', 'error');
    }
  };

  btnCopyFim?.addEventListener('click', () => {
    const textToCopy = currentFimMode === 'unified'
      ? (fimUnifiedCode?.value || '')
      : (fimMergedResult?.textContent || '');
    copyToClipboard(textToCopy, btnCopyFim);
  });

  btnCopyMerged?.addEventListener('click', () => {
    copyToClipboard(fimMergedResult?.textContent || '', btnCopyMerged);
  });

  loadFimPreset('fibonacci');
}
