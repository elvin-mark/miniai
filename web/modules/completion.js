import { showToast } from './toast.js';
import { readError, copyTextToClipboard } from './utils.js';

export function initCompletion(state) {
  // Elements
  const completionModelSelect      = document.getElementById('completion-model-select');
  const completionTemperature      = document.getElementById('completion-temperature');
  const valCompletionTemperature   = document.getElementById('val-completion-temperature');
  const completionTopP             = document.getElementById('completion-top-p');
  const valCompletionTopP          = document.getElementById('val-completion-top-p');
  const completionRepeatPenalty    = document.getElementById('completion-repeat-penalty');
  const valCompletionRepeatPenalty = document.getElementById('val-completion-repeat-penalty');
  const completionMaxTokens        = document.getElementById('completion-max-tokens');
  const valCompletionMaxTokens     = document.getElementById('val-completion-max-tokens');
  const completionStopWords        = document.getElementById('completion-stop-words');
  const completionStreamToggle     = document.getElementById('completion-stream-toggle');

  const completionPrompt           = document.getElementById('completion-prompt');
  const completionTokensBadge      = document.getElementById('completion-prompt-tokens-badge');
  const completionTelemetryBadge   = document.getElementById('completion-telemetry-badge');
  const completionStats            = document.getElementById('completion-stats');

  const btnRun      = document.getElementById('btn-run-completion');
  const btnContinue = document.getElementById('btn-continue-completion');
  const btnUndo     = document.getElementById('btn-undo-completion');
  const btnStop     = document.getElementById('btn-stop-completion');
  const btnCopy     = document.getElementById('btn-copy-completion');
  const btnClear    = document.getElementById('btnClear-completion') || document.getElementById('btn-clear-completion');

  // Presets definition
  const PRESETS = {
    story: "In a quiet corner of the ancient library, a dusty leather-bound tome began to hum with a soft golden glow. As Elena reached out to touch the worn runes, the parchment pages began turning on their own,",
    science: "The fundamental laws of thermodynamics govern every physical process in our universe. When energy transforms from one state to another,",
    code: "def quicksort(arr):\n    \"\"\"Sort an array using the recursive divide-and-conquer algorithm.\"\"\"\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
    philosophy: "The nature of consciousness and personal identity remains one of the deepest puzzles in modern philosophy. If an exact duplicate of a person's brain state is created,",
    news: "GENEVA — European scientists today published landmark experimental results that could redefine renewable energy storage. According to the international research team,",
    blank: ""
  };

  // Undo history stack
  const undoStack = [];
  let isGenerating = false;
  let abortController = null;

  // Slider bindings
  function bindSlider(slider, display, precision = 2) {
    if (!slider || !display) return;
    const update = () => {
      const v = parseFloat(slider.value);
      display.textContent = precision > 0 ? v.toFixed(precision) : Math.round(v);
    };
    slider.addEventListener('input', update);
    update();
  }

  bindSlider(completionTemperature, valCompletionTemperature, 2);
  bindSlider(completionTopP, valCompletionTopP, 2);
  bindSlider(completionRepeatPenalty, valCompletionRepeatPenalty, 2);
  bindSlider(completionMaxTokens, valCompletionMaxTokens, 0);

  // Update token estimate badge on prompt change
  function updateTokenBadge() {
    if (!completionTokensBadge || !completionPrompt) return;
    const text = completionPrompt.value;
    const est = text ? Math.ceil(text.length / 4) : 0;
    const words = text ? text.trim().split(/\s+/).filter(Boolean).length : 0;
    completionTokensBadge.textContent = `${est} tokens · ${words} words · ${text.length} chars`;
  }

  if (completionPrompt) {
    completionPrompt.addEventListener('input', updateTokenBadge);
    // Shortcut Ctrl+Enter to trigger generate
    completionPrompt.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        if (!isGenerating) {
          generateText(false);
        }
      }
    });
  }

  // Presets click handling
  document.querySelectorAll('[data-completion-preset]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-completion-preset]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const presetKey = btn.getAttribute('data-completion-preset');
      if (PRESETS[presetKey] !== undefined && completionPrompt) {
        if (completionPrompt.value && completionPrompt.value !== PRESETS[presetKey]) {
          undoStack.push(completionPrompt.value);
          if (btnUndo) btnUndo.disabled = false;
        }
        completionPrompt.value = PRESETS[presetKey];
        updateTokenBadge();
        completionPrompt.focus();
        if (completionStats) completionStats.textContent = `Preset loaded: ${btn.textContent.trim()}`;
      }
    });
  });

  // Set initial preset
  if (completionPrompt && !completionPrompt.value) {
    completionPrompt.value = PRESETS.story;
    updateTokenBadge();
  }

  // Generate function (supports new generation and continuation)
  async function generateText(isContinue = false) {
    if (isGenerating) return;
    const promptText = completionPrompt ? completionPrompt.value : '';
    if (!promptText.trim()) {
      showToast('Please enter a prompt to begin text generation.', 'warning');
      completionPrompt?.focus();
      return;
    }

    // Push to undo stack before generating new content
    undoStack.push(promptText);
    if (btnUndo) btnUndo.disabled = false;

    isGenerating = true;
    abortController = new AbortController();

    // UI state while generating
    if (btnRun) {
      btnRun.disabled = true;
      btnRun.textContent = '⏳ Generating...';
    }
    if (btnContinue) btnContinue.disabled = true;
    if (btnStop) btnStop.classList.remove('hidden');

    const model = completionModelSelect?.value || undefined;
    const temperature = parseFloat(completionTemperature?.value || '0.8');
    const top_p = parseFloat(completionTopP?.value || '0.9');
    const repetition_penalty = parseFloat(completionRepeatPenalty?.value || '1.1');
    const max_tokens = parseInt(completionMaxTokens?.value || '128', 10);
    const stream = completionStreamToggle ? completionStreamToggle.checked : true;

    // Parse stop words
    let stopWords = undefined;
    if (completionStopWords && completionStopWords.value.trim()) {
      stopWords = completionStopWords.value.split(',').map(s => s.trim()).filter(Boolean);
      // Unescape \n and \t
      stopWords = stopWords.map(s => s.replace(/\\n/g, '\n').replace(/\\t/g, '\t'));
    }

    const reqBody = {
      model,
      prompt: promptText,
      max_tokens,
      temperature,
      top_p,
      repetition_penalty,
      stream
    };
    if (stopWords && stopWords.length > 0) {
      reqBody.stop = stopWords;
    }

    if (completionTelemetryBadge) {
      completionTelemetryBadge.classList.remove('hidden');
      completionTelemetryBadge.innerHTML = `<span class="telemetry-live-dot"></span> ⚡ Connecting...`;
    }
    if (completionStats) completionStats.textContent = isContinue ? 'Continuing text generation...' : 'Model generating continuation...';

    const t0 = performance.now();
    let tFirstToken = null;
    let tokenCount = 0;

    try {
      const response = await fetch('/v1/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: abortController.signal,
        body: JSON.stringify(reqBody)
      });

      if (!response.ok) {
        const errText = await readError(response);
        throw new Error(errText);
      }

      if (stream) {
        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');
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
            const trimmed = line.trim();
            if (!trimmed || trimmed.startsWith(':')) continue;
            if (trimmed === 'data: [DONE]') break sseLoop;
            if (!trimmed.startsWith('data: ')) continue;

            const jsonStr = trimmed.slice(6);
            try {
              const parsed = JSON.parse(jsonStr);
              const textPiece = parsed.choices?.[0]?.text;
              if (textPiece) {
                if (!tFirstToken) {
                  tFirstToken = performance.now();
                }
                tokenCount++;
                completionPrompt.value += textPiece;
                updateTokenBadge();

                // Live telemetry
                const now = performance.now();
                const elapsedSec = (now - tFirstToken) / 1000;
                const ttftMs = Math.round(tFirstToken - t0);
                if (elapsedSec > 0.05 && tokenCount >= 2 && completionTelemetryBadge) {
                  const tokPerSec = (tokenCount / elapsedSec).toFixed(1);
                  completionTelemetryBadge.innerHTML = `<span class="telemetry-live-dot"></span> ⚡ <strong>${tokPerSec}</strong> tok/s · TTFT: ${ttftMs} ms · ${tokenCount} toks`;
                }
                completionPrompt.scrollTop = completionPrompt.scrollHeight;
              }
            } catch (_) {}
          }
          if (done) break;
        }
      } else {
        // Non-streaming fetch
        const data = await response.json();
        const fullText = data.choices?.[0]?.text || '';
        tokenCount = data.usage?.completion_tokens || Math.ceil(fullText.length / 4);
        completionPrompt.value += fullText;
        updateTokenBadge();
        completionPrompt.scrollTop = completionPrompt.scrollHeight;
      }

      const totalTimeMs = Math.round(performance.now() - t0);
      const totalSec = (totalTimeMs / 1000).toFixed(2);
      const speed = tokenCount > 0 ? (tokenCount / (totalTimeMs / 1000)).toFixed(1) : '0';

      if (completionTelemetryBadge) {
        completionTelemetryBadge.innerHTML = `⚡ <strong>${speed}</strong> tok/s · ${totalSec}s · ${tokenCount} tokens`;
      }
      if (completionStats) {
        completionStats.textContent = `Completed: Generated ${tokenCount} tokens in ${totalSec}s (${speed} tok/s)`;
      }
      showToast(`Generated ${tokenCount} tokens (${speed} tok/s)`, 'success');

    } catch (err) {
      if (err.name === 'AbortError') {
        if (completionStats) completionStats.textContent = 'Generation stopped by user.';
        if (completionTelemetryBadge) completionTelemetryBadge.innerHTML = '⏹️ Stopped';
        showToast('Generation stopped', 'info');
      } else {
        const msg = err.message || 'Text generation failed';
        if (completionStats) completionStats.textContent = `Error: ${msg}`;
        if (completionTelemetryBadge) completionTelemetryBadge.innerHTML = '⚠️ Error';
        showToast(msg, 'error');
      }
    } finally {
      isGenerating = false;
      abortController = null;
      if (btnRun) {
        btnRun.disabled = false;
        btnRun.textContent = '⚡ Generate';
      }
      if (btnContinue) btnContinue.disabled = false;
      if (btnStop) btnStop.classList.add('hidden');
    }
  }

  // Buttons event listeners
  if (btnRun) {
    btnRun.addEventListener('click', () => generateText(false));
  }
  if (btnContinue) {
    btnContinue.addEventListener('click', () => generateText(true));
  }
  if (btnStop) {
    btnStop.addEventListener('click', () => {
      if (abortController) {
        abortController.abort();
      }
    });
  }
  if (btnUndo) {
    btnUndo.addEventListener('click', () => {
      if (undoStack.length > 0 && completionPrompt) {
        const prev = undoStack.pop();
        completionPrompt.value = prev;
        updateTokenBadge();
        if (undoStack.length === 0) btnUndo.disabled = true;
        if (completionStats) completionStats.textContent = 'Reverted to previous state';
        showToast('Reverted last generation', 'info');
      }
    });
    btnUndo.disabled = undoStack.length === 0;
  }
  if (btnCopy) {
    btnCopy.addEventListener('click', async () => {
      if (!completionPrompt || !completionPrompt.value) return;
      const ok = await copyTextToClipboard(completionPrompt.value);
      showToast(ok ? 'Text copied to clipboard!' : 'Failed to copy to clipboard', ok ? 'success' : 'error');
    });
  }
  if (btnClear) {
    btnClear.addEventListener('click', () => {
      if (!completionPrompt || !completionPrompt.value) return;
      undoStack.push(completionPrompt.value);
      if (btnUndo) btnUndo.disabled = false;
      completionPrompt.value = '';
      updateTokenBadge();
      if (completionTelemetryBadge) completionTelemetryBadge.classList.add('hidden');
      if (completionStats) completionStats.textContent = 'Cleared text editor';
      completionPrompt.focus();
    });
  }
}
