import { showToast } from './toast.js';
import { readError, copyTextToClipboard } from './utils.js';

const TRANSLATE_LANGUAGES = [
  'English', 'Chinese', 'Japanese', 'Korean', 'Spanish', 'French', 'German',
  'Italian', 'Portuguese', 'Russian', 'Arabic', 'Hindi', 'Vietnamese', 'Thai',
  'Indonesian', 'Malay', 'Turkish', 'Polish', 'Dutch', 'Swedish', 'Norwegian',
  'Danish', 'Finnish', 'Czech', 'Greek', 'Hebrew', 'Ukrainian', 'Persian',
  'Bengali', 'Tamil', 'Telugu', 'Urdu', 'Filipino', 'Swahili'
];

export function initTranslate(state) {
  const modelSelect   = document.getElementById('translate-model-select');
  const sourceLangSel = document.getElementById('translate-source-lang');
  const targetLangSel = document.getElementById('translate-target-lang');
  const btnSwapLangs  = document.getElementById('btn-swap-langs');
  const sourceText    = document.getElementById('translate-source-text');
  const targetText    = document.getElementById('translate-target-text');
  const streamToggle  = document.getElementById('translate-stream-toggle');
  const statsEl       = document.getElementById('translate-stats');
  const btnTranslate  = document.getElementById('btn-run-translate');
  const btnStop       = document.getElementById('btn-stop-translate');
  const btnCopy       = document.getElementById('btn-copy-translate');
  const btnClear      = document.getElementById('btn-clear-translate');

  if (!sourceText || !targetText || !btnTranslate) return;

  // Populate language dropdowns
  if (sourceLangSel) {
    sourceLangSel.innerHTML = '<option value="auto">Auto Detect</option>' +
      TRANSLATE_LANGUAGES.map(l => `<option value="${l}">${l}</option>`).join('');
  }
  if (targetLangSel) {
    targetLangSel.innerHTML = TRANSLATE_LANGUAGES
      .map(l => `<option value="${l}"${l === 'English' ? ' selected' : ''}>${l}</option>`)
      .join('');
    // Default target to Japanese if source is Auto, or keep English
    targetLangSel.value = 'Japanese';
  }

  let isTranslating = false;
  let abortController = null;

  function setBusy(busy) {
    isTranslating = busy;
    btnTranslate.disabled = busy;
    btnTranslate.textContent = busy ? 'Translating...' : 'Translate';
    if (btnStop) btnStop.classList.toggle('hidden', !busy);
  }

  if (btnSwapLangs && sourceLangSel && targetLangSel) {
    btnSwapLangs.addEventListener('click', () => {
      const src = sourceLangSel.value;
      const dst = targetLangSel.value;
      if (src !== 'auto') {
        sourceLangSel.value = dst;
        targetLangSel.value = src;
      }
      if (targetText.value.trim()) {
        const tmp = sourceText.value;
        sourceText.value = targetText.value;
        targetText.value = tmp;
      }
    });
  }

  if (btnClear) {
    btnClear.addEventListener('click', () => {
      sourceText.value = '';
      targetText.value = '';
      if (statsEl) statsEl.textContent = 'Ready';
    });
  }

  if (btnCopy) {
    btnCopy.addEventListener('click', async () => {
      const val = targetText.value;
      if (!val) return;
      const ok = await copyTextToClipboard(val);
      showToast(ok ? 'Translation copied to clipboard!' : 'Clipboard unavailable on this origin', ok ? 'success' : 'error');
    });
  }

  if (btnStop) {
    btnStop.addEventListener('click', () => {
      if (abortController) {
        abortController.abort();
        abortController = null;
      }
    });
  }

  async function runTranslate() {
    const text = sourceText.value.trim();
    if (!text) {
      showToast('Please enter text to translate.', 'warning');
      return;
    }

    const model = modelSelect ? modelSelect.value : '';
    const source_lang = sourceLangSel ? sourceLangSel.value : 'auto';
    const target_lang = targetLangSel ? targetLangSel.value : 'English';
    const stream = streamToggle ? streamToggle.checked : true;

    targetText.value = '';
    setBusy(true);
    if (statsEl) statsEl.textContent = 'Translating...';

    abortController = new AbortController();
    const t0 = performance.now();
    let tokenCount = 0;

    try {
      const res = await fetch('/v1/translate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: abortController.signal,
        body: JSON.stringify({
          model: model || undefined,
          text,
          source_lang,
          target_lang,
          stream,
          max_tokens: 512,
          temperature: 0.3
        })
      });

      if (!res.ok) {
        const msg = await readError(res);
        throw new Error(msg || `HTTP ${res.status}`);
      }

      if (stream) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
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
            if (!trimmed.startsWith('data:')) continue;
            const payload = trimmed.slice(5).trim();
            if (payload === '[DONE]') continue;
            try {
              const evt = JSON.parse(payload);
              const delta = evt?.choices?.[0]?.delta?.content;
              if (delta) {
                targetText.value += delta;
                tokenCount++;
              }
              if (evt?.usage?.completion_tokens) {
                tokenCount = evt.usage.completion_tokens;
              }
            } catch (_) {
              // ignore partial JSON chunks
            }
          }
          if (done) break;
        }
      } else {
        const data = await res.json();
        targetText.value = data.translation || '';
        tokenCount = data?.usage?.completion_tokens || 0;
      }

      const elapsedMs = performance.now() - t0;
      const tps = elapsedMs > 0 && tokenCount > 0 ? (tokenCount / (elapsedMs / 1000)).toFixed(1) : '—';
      if (statsEl) {
        statsEl.textContent = `${tokenCount} tokens · ${(elapsedMs / 1000).toFixed(2)}s · ${tps} tok/s`;
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        if (statsEl) statsEl.textContent = 'Stopped by user';
      } else {
        showToast(`Translation failed: ${err.message}`, 'error');
        if (statsEl) statsEl.textContent = `Error: ${err.message}`;
      }
    } finally {
      abortController = null;
      setBusy(false);
    }
  }

  btnTranslate.addEventListener('click', runTranslate);
  sourceText.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !isTranslating) {
      e.preventDefault();
      runTranslate();
    }
  });
}
