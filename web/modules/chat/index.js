// miniai Web UI — Chat Module (Qwen3.5 <think>, Multi-Session History, Regenerate/Edit, Context Meter)

import { renderMarkdown, attachCopyCodeButtons, readError, estimateTokens, parseThinkBlock, escapeHtml, copyTextToClipboard } from '../utils.js';
import { showToast } from '../toast.js';
import { initChatTools, executeClientTool, buildToolCallsHtml, findToolResults } from './tools.js';
import { STORAGE_KEY_SESSIONS, STORAGE_KEY_ACTIVE, idbGet, loadSessions, persistSessions, initChatExport } from './storage.js';
import { initChatAttachments } from './attachments.js';

export function initChat(state) {

  // DOM Elements
  const chatMessages        = document.getElementById('chat-messages');
  const chatInput           = document.getElementById('chat-input');
  const btnSendChat         = document.getElementById('btn-send-chat');
  const btnClearChat        = document.getElementById('btn-clear-chat');
  const btnNewChat          = document.getElementById('btn-new-chat');
  const chatSessionsList    = document.getElementById('chat-sessions-list');
  const chatModelSelect     = document.getElementById('chat-model-select');
  const chatSystemPrompt    = document.getElementById('chat-system-prompt');
  const chatTemperature     = document.getElementById('chat-temperature');
  const chatTopP            = document.getElementById('chat-top-p');
  const chatRepeatPenalty   = document.getElementById('chat-repeat-penalty');
  const chatMaxTokens       = document.getElementById('chat-max-tokens');
  const chatStreamToggle    = document.getElementById('chat-stream-toggle');
  const chatThinkToggle     = document.getElementById('chat-think-toggle');
  const chatThinkBadge      = document.getElementById('chat-think-badge');
  const chatThinkOptions    = document.getElementById('chat-think-options');
  const chatReasoningEffort = document.getElementById('chat-reasoning-effort');
  const chatToolsToggle     = document.getElementById('chat-tools-toggle');
  const chatToolsBadge      = document.getElementById('chat-tools-badge');
  const chatToolsOptions    = document.getElementById('chat-tools-options');
  const toolWeather         = document.getElementById('tool-weather');
  const toolCalculator      = document.getElementById('tool-calculator');
  const toolTime            = document.getElementById('tool-time');
  const chatContextBar      = document.getElementById('chat-context-bar');
  const chatContextVal      = document.getElementById('chat-context-val');
  const chatContextWarn     = document.getElementById('chat-context-warn');
  const composerContextCount = document.getElementById('composer-context-count');

  // Multimodal Attachment & Voice Elements
  const chatAttachmentPreviewBar = document.getElementById('chat-attachment-preview-bar');
  const btnChatAttachMenu        = document.getElementById('btn-chat-attach-menu');
  const chatAttachPopover        = document.getElementById('chat-attach-popover');
  const btnChatAttachImage       = document.getElementById('btn-chat-attach-image');
  const chatFileImage            = document.getElementById('chat-file-image');
  const btnChatRecordAudio       = document.getElementById('btn-chat-record-audio');
  const btnChatAudioLabel        = document.getElementById('btn-chat-audio-label');
  const btnChatUploadAudio       = document.getElementById('btn-chat-upload-audio');
  const chatFileAudio            = document.getElementById('chat-file-audio');
  const chatVoiceResponseToggle  = document.getElementById('chat-voice-response-toggle');

  // Export elements
  const btnExportChat       = document.getElementById('btn-export-chat');
  const chatExportMenu      = document.getElementById('chat-export-menu');
  const btnExportMd         = document.getElementById('btn-export-md');
  const btnExportJson       = document.getElementById('btn-export-json');
  const btnExportJsonl      = document.getElementById('btn-export-jsonl');
  const btnExportPrint      = document.getElementById('btn-export-print');
  const chatPrintMeta       = document.getElementById('chat-print-meta');

  // State
  let chatAbortController = null;
  let isSending = false;
  const ARCH_CONTEXT_DEFAULTS = {
    gpt2: 1024,
    smollm2: 8192,
    llama: 8192,
    qwen3: 32768,
    gemma4: 32768,
    lfm3: 32768,
    lfm2_moe: 32768,
    nanbeige: 32768,
    lfm3_omni: 32768,
    hunyuan: 8192
  };

  function getSelectedModelObj() {
    const models = state?.models || [];
    const selectedId = chatModelSelect ? chatModelSelect.value : '';
    if (selectedId) {
      return models.find(m => m.id === selectedId) || null;
    }
    return models.find(m => ARCH_CONTEXT_DEFAULTS[m.arch]) || models[0] || null;
  }

  function getMaxContextTokens() {
    const m = getSelectedModelObj();
    if (m?.max_seq_len && m.max_seq_len > 0) return m.max_seq_len;
    if (m?.arch && ARCH_CONTEXT_DEFAULTS[m.arch]) return ARCH_CONTEXT_DEFAULTS[m.arch];
    return 4096;
  }

  function updateChatCapabilitiesForModel() {
    const models = state?.models || [];
    const selectedId = chatModelSelect ? chatModelSelect.value : '';
    const m = selectedId ? models.find(x => x.id === selectedId) : null;
    const visionArchs = ['gemma4', 'lfm3_omni', 'smolvlm'];
    const audioArchs = ['gemma4', 'lfm3_omni'];

    const supportsVision = m ? visionArchs.includes(m.arch) : (models.length === 0 || models.some(x => visionArchs.includes(x.arch)));
    const supportsAudio = m ? audioArchs.includes(m.arch) : (models.length === 0 || models.some(x => audioArchs.includes(x.arch)));

    if (btnChatAttachImage) {
      btnChatAttachImage.disabled = !supportsVision;
      btnChatAttachImage.title = supportsVision
        ? 'Attach Image (or drag & drop / paste)'
        : `Selected model (${m?.arch || 'text-only'}) does not support image input`;
    }
    if (btnChatRecordAudio) {
      btnChatRecordAudio.disabled = !supportsAudio;
      btnChatRecordAudio.title = supportsAudio
        ? 'Record Voice / Attach Audio'
        : `Selected model (${m?.arch || 'text-only'}) does not support audio input`;
    }
    if (btnChatUploadAudio) {
      btnChatUploadAudio.disabled = !supportsAudio;
      btnChatUploadAudio.title = supportsAudio
        ? 'Upload Audio File (WAV/MP3)'
        : `Selected model (${m?.arch || 'text-only'}) does not support audio input`;
    }
  }

  // Session Store (initialize currentSessionId before any function call to avoid TDZ)
  let sessions = loadSessions();
  let currentSessionId = null;


  const attachments = initChatAttachments({
    chatAttachmentPreviewBar, btnChatAttachImage, chatFileImage,
    btnChatRecordAudio, btnChatAudioLabel, btnChatUploadAudio,
    chatFileAudio, chatVoiceResponseToggle, chatInput
  });

  // Scroll to bottom indicator button
  let chatScrollBottomBtn = document.getElementById('chat-scroll-bottom-btn');
  if (!chatScrollBottomBtn && chatMessages && chatMessages.parentElement) {
    chatScrollBottomBtn = document.createElement('button');
    chatScrollBottomBtn.id = 'chat-scroll-bottom-btn';
    chatScrollBottomBtn.className = 'chat-scroll-bottom-btn hidden';
    chatScrollBottomBtn.innerHTML = '↓ New messages';
    chatMessages.parentElement.appendChild(chatScrollBottomBtn);
    chatScrollBottomBtn.addEventListener('click', () => {
      chatMessages.scrollTo({ top: chatMessages.scrollHeight, behavior: 'smooth' });
      chatScrollBottomBtn.classList.add('hidden');
    });
  }

  function isUserNearBottom() {
    if (!chatMessages) return true;
    return (chatMessages.scrollHeight - chatMessages.scrollTop - chatMessages.clientHeight) < 80;
  }

  function autoScrollChat(force = false) {
    if (!chatMessages) return;
    if (force || isUserNearBottom()) {
      chatMessages.scrollTop = chatMessages.scrollHeight;
      if (chatScrollBottomBtn) chatScrollBottomBtn.classList.add('hidden');
    } else if (chatScrollBottomBtn) {
      chatScrollBottomBtn.classList.remove('hidden');
    }
  }

  if (chatMessages) {
    chatMessages.addEventListener('scroll', () => {
      if (isUserNearBottom() && chatScrollBottomBtn) {
        chatScrollBottomBtn.classList.add('hidden');
      }
    }, { passive: true });
  }

  // System prompt & stream toggle persistence
  if (chatSystemPrompt) {
    try {
      const savedPrompt = localStorage.getItem('miniai_chat_system_prompt');
      if (savedPrompt !== null) chatSystemPrompt.value = savedPrompt;
      chatSystemPrompt.addEventListener('input', () => {
        try { localStorage.setItem('miniai_chat_system_prompt', chatSystemPrompt.value); } catch (_) {}
        updateContextMeter();
      });
    } catch (_) {}
  }

  if (chatStreamToggle) {
    try {
      const savedStream = localStorage.getItem('miniai_chat_stream');
      if (savedStream !== null) chatStreamToggle.checked = savedStream === 'true';
      chatStreamToggle.addEventListener('change', () => {
        try { localStorage.setItem('miniai_chat_stream', chatStreamToggle.checked ? 'true' : 'false'); } catch (_) {}
      });
    } catch (_) {}
  }

  // Thinking toggle & reasoning effort preferences
  try {
    const savedThinkPref = localStorage.getItem('miniai_chat_think_enabled');
    if (chatThinkToggle && savedThinkPref !== null) {
      chatThinkToggle.checked = savedThinkPref === 'true';
    }
    const savedEffort = localStorage.getItem('miniai_chat_reasoning_effort');
    if (chatReasoningEffort && savedEffort) {
      chatReasoningEffort.value = savedEffort;
    }
  } catch (_) {}

  function updateThinkingUI() {
    const isChecked = chatThinkToggle ? chatThinkToggle.checked : true;
    const effort = chatReasoningEffort ? chatReasoningEffort.value : 'default';

    if (chatThinkOptions) {
      chatThinkOptions.style.display = isChecked ? 'block' : 'none';
    }

    if (chatThinkBadge) {
      if (!isChecked || effort === 'none') {
        chatThinkBadge.textContent = 'Off';
        chatThinkBadge.style.display = 'inline-block';
        chatThinkBadge.style.opacity = '0.6';
      } else if (effort === 'low') {
        chatThinkBadge.textContent = 'Low (~256)';
        chatThinkBadge.style.display = 'inline-block';
        chatThinkBadge.style.opacity = '1';
      } else if (effort === 'medium') {
        chatThinkBadge.textContent = 'Med (~1k)';
        chatThinkBadge.style.display = 'inline-block';
        chatThinkBadge.style.opacity = '1';
      } else if (effort === 'high') {
        chatThinkBadge.textContent = 'Deep (~4k)';
        chatThinkBadge.style.display = 'inline-block';
        chatThinkBadge.style.opacity = '1';
      } else {
        chatThinkBadge.textContent = 'Auto';
        chatThinkBadge.style.display = 'inline-block';
        chatThinkBadge.style.opacity = '0.85';
      }
    }

    applyThinkingVisibility();
  }

  if (chatThinkToggle) {
    chatThinkToggle.addEventListener('change', () => {
      try {
        localStorage.setItem('miniai_chat_think_enabled', chatThinkToggle.checked ? 'true' : 'false');
      } catch (_) {}
      updateThinkingUI();
    });
  }

  if (chatReasoningEffort) {
    chatReasoningEffort.addEventListener('change', () => {
      try {
        localStorage.setItem('miniai_chat_reasoning_effort', chatReasoningEffort.value);
      } catch (_) {}
      updateThinkingUI();
    });
  }

  function applyThinkingVisibility() {
    const isEnabled = (!chatThinkToggle || chatThinkToggle.checked) && (!chatReasoningEffort || chatReasoningEffort.value !== 'none');
    if (chatMessages) {
      if (isEnabled) {
        chatMessages.classList.remove('think-hidden');
      } else {
        chatMessages.classList.add('think-hidden');
      }
    }
  }

  updateThinkingUI();


  const { getActiveTools } = initChatTools({
    chatToolsToggle, chatToolsBadge, chatToolsOptions,
    toolWeather, toolCalculator, toolTime
  });

  function saveSessions() {
    persistSessions(sessions, currentSessionId);
  }

  function getActiveSession() {
    let s = sessions.find(item => item.id === currentSessionId);
    if (!s) {
      s = createNewSession();
    }
    return s;
  }

  function createNewSession(initialTitle = 'New Conversation', isInit = false) {
    if (!isInit) userModifiedSessions = true;
    const newSession = {
      id: 'sess_' + Date.now() + '_' + Math.random().toString(36).substring(2, 7),
      title: initialTitle,
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: []
    };
    sessions.unshift(newSession);
    currentSessionId = newSession.id;
    saveSessions();
    renderSessionsList();
    renderActiveSessionMessages();
    updateContextMeter();
    return newSession;
  }

  function deleteSession(sessionId, e) {
    if (e) e.stopPropagation();
    if (isSending) {
      showToast('Stop generation before deleting a conversation', 'info', 2000);
      return;
    }
    userModifiedSessions = true;
    sessions = sessions.filter(s => s.id !== sessionId);
    if (sessions.length === 0) {
      createNewSession();
    } else {
      if (currentSessionId === sessionId) {
        currentSessionId = sessions[0].id;
      }
      saveSessions();
      renderSessionsList();
      renderActiveSessionMessages();
      updateContextMeter();
    }
    showToast('Conversation deleted', 'info', 1500);
  }

  function formatSessionTime(ts) {
    if (!ts) return '';
    try {
      const diffMs = Date.now() - ts;
      if (diffMs < 60 * 1000) return 'Just now';
      if (diffMs < 60 * 60 * 1000) return `${Math.floor(diffMs / 60000)}m ago`;
      if (diffMs < 24 * 60 * 60 * 1000) return `${Math.floor(diffMs / 3600000)}h ago`;
      const d = new Date(ts);
      const now = new Date();
      const yesterday = new Date(now);
      yesterday.setDate(now.getDate() - 1);
      if (d.toDateString() === yesterday.toDateString()) return 'Yesterday';
      return d.toLocaleDateString([], { month: 'short', day: 'numeric' });
    } catch (_) {
      return '';
    }
  }

  function renderSessionsList() {
    if (!chatSessionsList) return;
    chatSessionsList.innerHTML = '';
    sessions.forEach(sess => {
      const item = document.createElement('div');
      item.className = `chat-session-item ${sess.id === currentSessionId ? 'active' : ''}`;
      item.dataset.sessionId = sess.id;
      item.setAttribute('role', 'listitem');

      const info = document.createElement('div');
      info.className = 'chat-session-info';

      const titleSpan = document.createElement('span');
      titleSpan.className = 'chat-session-title';
      titleSpan.textContent = sess.title || 'Untitled Chat';
      titleSpan.title = sess.title || 'Untitled Chat';

      const metaSpan = document.createElement('span');
      metaSpan.className = 'chat-session-meta';
      const msgCount = (sess.messages || []).filter(m => m.role !== 'tool').length;
      const timeStr = formatSessionTime(sess.updatedAt || sess.createdAt);
      metaSpan.textContent = [timeStr, `${msgCount} message${msgCount === 1 ? '' : 's'}`].filter(Boolean).join(' · ');

      info.appendChild(titleSpan);
      info.appendChild(metaSpan);

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'btn-del-session';
      delBtn.title = 'Delete conversation';
      delBtn.setAttribute('aria-label', 'Delete conversation');
      delBtn.innerHTML = '&times;';
      delBtn.addEventListener('click', (e) => deleteSession(sess.id, e));

      item.appendChild(info);
      item.appendChild(delBtn);

      item.addEventListener('click', () => {
        if (isSending) {
          showToast('Please wait or stop generation before switching chats.', 'warning', 2500);
          return;
        }
        currentSessionId = sess.id;
        saveSessions();
        renderSessionsList();
        renderActiveSessionMessages();
        updateContextMeter();
      });

      chatSessionsList.appendChild(item);
    });
  }

  function buildAssistantHtml(rawText) {
    const { think, final, isThinking } = parseThinkBlock(rawText);
    if (think || isThinking) {
      return (
        `<details class="think-container"${isThinking ? ' open' : ''}>` +
        `<summary class="think-summary">` +
        `<span class="think-icon">💭</span>` +
        `<span class="think-title">Thought Process</span>` +
        `<span class="think-status${isThinking ? ' thinking' : ''}">${isThinking ? '● thinking…' : '✓ thought'}</span>` +
        `</summary>` +
        `<div class="think-content">${renderMarkdown(think)}</div>` +
        `</details>` +
        `<div class="msg-final-text">${renderMarkdown(final)}</div>`
      );
    }
    return renderMarkdown(rawText);
  }

  function renderActiveSessionMessages() {
    if (!chatMessages) return;
    chatMessages.innerHTML = '';

    const session = getActiveSession();
    if (session.messages.length === 0) {
      const welcome = document.createElement('div');
      welcome.className = 'message system-welcome';
      welcome.innerHTML =
        `<div class="msg-avatar" aria-hidden="true">⚡</div>` +
        `<div class="msg-content"><p>Welcome to <strong>miniai Chat</strong>. Select a model or start typing below to interact with local LLMs in real-time!</p></div>`;
      chatMessages.appendChild(welcome);
    } else {
      session.messages.forEach((msg, idx) => {
        appendMessageDOM(msg, idx);
      });
    }
    applyThinkingVisibility();
    autoScrollChat(true);
  }

  function appendMessageDOM(msg, msgIndex) {
    if (msg.role === 'tool') {
      const hiddenEl = document.createElement('div');
      hiddenEl.className = 'message tool hidden';
      hiddenEl.dataset.msgIndex = msgIndex;
      hiddenEl.style.display = 'none';
      chatMessages.appendChild(hiddenEl);
      return hiddenEl;
    }

    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${msg.role}`;
    msgDiv.dataset.msgIndex = msgIndex;

    const avatar = document.createElement('div');
    avatar.className = 'msg-avatar';
    avatar.textContent = msg.role === 'user' ? '👤' : '⚡';

    const body = document.createElement('div');
    body.className = 'msg-body';

    const content = document.createElement('div');
    content.className = 'msg-content';

    if (msg.role === 'assistant') {
      let fullHtml = '';
      if (msg.tool_calls && msg.tool_calls.length > 0) {
        const session = getActiveSession();
        const results = msg.tool_results || findToolResults(session, msgIndex, msg.tool_calls);
        fullHtml += buildToolCallsHtml(msg.tool_calls, results, false);
      }
      if (msg.content) {
        fullHtml += buildAssistantHtml(msg.content);
      }
      content.innerHTML = fullHtml || '';
      attachCopyCodeButtons(content);
      if (msg.audio) {
        const audWrapper = document.createElement('div');
        audWrapper.className = 'msg-audio-player';
        const audEl = document.createElement('audio');
        audEl.controls = true;
        audEl.src = msg.audio;
        audWrapper.appendChild(audEl);
        content.appendChild(audWrapper);
      }
    } else {
      if (msg.image) {
        const img = document.createElement('img');
        img.className = 'msg-attachment-img';
        img.src = msg.image;
        img.alt = 'Attached Image';
        content.appendChild(img);
      }
      if (msg.audio) {
        const audWrapper = document.createElement('div');
        audWrapper.className = 'msg-audio-player';
        const audEl = document.createElement('audio');
        audEl.controls = true;
        audEl.src = msg.audio;
        audWrapper.appendChild(audEl);
        content.appendChild(audWrapper);
      }
      if (msg.content) {
        const textSpan = document.createElement('div');
        textSpan.textContent = msg.content;
        content.appendChild(textSpan);
      }
    }
    body.appendChild(content);

    // Footer with Telemetry and Action Buttons (Regenerate / Edit / Copy)
    const footer = document.createElement('div');
    footer.className = 'msg-footer';

    if (msg.role === 'assistant') {
      const telemetryEl = document.createElement('div');
      telemetryEl.className = `msg-telemetry-chip ${msg.telemetry ? '' : 'hidden'}`;
      telemetryEl.setAttribute('role', 'button');
      telemetryEl.setAttribute('tabindex', '0');
      telemetryEl.setAttribute('aria-expanded', 'false');
      telemetryEl.title = 'Click to toggle detailed generation metrics';
      if (msg.telemetry) {
        if (msg.telemetry.includes('msg-telemetry-summary')) {
          const doc = new DOMParser().parseFromString(msg.telemetry, 'text/html');
          const sumText = doc.querySelector('.msg-telemetry-summary')?.textContent || '';
          const detText = doc.querySelector('.msg-telemetry-details')?.textContent || '';
          telemetryEl.innerHTML =
            `<span class="msg-telemetry-summary">${escapeHtml(sumText)}</span>` +
            `<span class="msg-telemetry-details hidden">${escapeHtml(detText)}</span>`;
        } else {
          // Upgrade legacy saved telemetry strings into a single-line collapsible chip
          const plain = msg.telemetry.replace(/<[^>]+>/g, '').replace(/^⚡\s*/, '').trim();
          const speedMatch = plain.match(/Decode:\s*([\d.]+)\s*tok\/s/i);
          const durMatch = plain.match(/\(([\d.]+s)\)/i);
          const summary = (durMatch && speedMatch)
            ? `${durMatch[1]} · ${speedMatch[1]} tok/s ⌄`
            : `${plain} ⌄`;
          telemetryEl.innerHTML =
            `<span class="msg-telemetry-summary">${escapeHtml(summary)}</span>` +
            `<span class="msg-telemetry-details hidden">${escapeHtml(plain)}</span>`;
        }
      }
      footer.appendChild(telemetryEl);
      content.telemetryEl = telemetryEl;

      const actions = document.createElement('div');
      actions.className = 'msg-actions assistant-msg-actions';

      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'btn-msg-action';
      copyBtn.title = 'Copy response';
      copyBtn.innerHTML = '📋 Copy';
      copyBtn.addEventListener('click', async () => {
        let textToCopy = (msg.content || '').replace(/<think>[\s\S]*?<\/think>/g, '').trim() || msg.content || '';
        if (msg.tool_calls && msg.tool_calls.length > 0) {
          const tcText = msg.tool_calls.map(tc => `[Tool Call: ${tc.function?.name || 'tool'}(${tc.function?.arguments || ''})]`).join('\n');
          textToCopy = tcText + (textToCopy ? '\n\n' + textToCopy : '');
        }
        const ok = await copyTextToClipboard(textToCopy);
        showToast(ok ? 'Copied to clipboard!' : 'Clipboard unavailable on this origin', ok ? 'success' : 'error', 1500);
      });

      const regenBtn = document.createElement('button');
      regenBtn.type = 'button';
      regenBtn.className = 'btn-msg-action';
      regenBtn.title = 'Regenerate response';
      regenBtn.innerHTML = '🔄 Regenerate';
      regenBtn.addEventListener('click', () => regenerateResponse(msgIndex));

      actions.appendChild(copyBtn);
      actions.appendChild(regenBtn);
      footer.appendChild(actions);
    } else if (msg.role === 'user') {
      const actions = document.createElement('div');
      actions.className = 'msg-actions user-msg-actions';

      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'btn-msg-action';
      copyBtn.title = 'Copy text';
      copyBtn.innerHTML = '📋 Copy';
      copyBtn.addEventListener('click', async () => {
        const ok = await copyTextToClipboard(msg.content);
        showToast(ok ? 'Copied to clipboard!' : 'Clipboard unavailable on this origin', ok ? 'success' : 'error', 1500);
      });

      const editBtn = document.createElement('button');
      editBtn.type = 'button';
      editBtn.className = 'btn-msg-action';
      editBtn.title = 'Edit message';
      editBtn.innerHTML = '✏️ Edit';
      editBtn.addEventListener('click', () => startEditUserMessage(msgIndex, body, content));

      actions.appendChild(copyBtn);
      actions.appendChild(editBtn);
      footer.appendChild(actions);
    }

    body.appendChild(footer);
    msgDiv.appendChild(avatar);
    msgDiv.appendChild(body);
    chatMessages.appendChild(msgDiv);

    return content;
  }

  function startEditUserMessage(msgIndex, bodyEl, contentEl) {
    if (isSending) {
      showToast('Please wait or stop current generation first.', 'warning', 2500);
      return;
    }

    const session = getActiveSession();
    const msg = session.messages[msgIndex];
    if (!msg) return;

    const existingEdit = bodyEl.querySelector('.msg-edit-box');
    if (existingEdit) existingEdit.remove();

    const originalContent = msg.content;
    contentEl.style.display = 'none';

    const editBox = document.createElement('div');
    editBox.className = 'msg-edit-box';

    const textarea = document.createElement('textarea');
    textarea.className = 'msg-edit-textarea';
    textarea.value = originalContent;
    textarea.rows = Math.min(6, Math.max(2, originalContent.split('\n').length));

    const actions = document.createElement('div');
    actions.className = 'msg-edit-actions';

    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.className = 'btn btn-secondary btn-sm';
    cancelBtn.textContent = 'Cancel';
    cancelBtn.addEventListener('click', () => {
      editBox.remove();
      contentEl.style.display = '';
    });

    const submitBtn = document.createElement('button');
    submitBtn.type = 'button';
    submitBtn.className = 'btn btn-primary btn-sm';
    submitBtn.textContent = 'Save & Submit';
    submitBtn.addEventListener('click', () => {
      const newText = textarea.value.trim();
      if (!newText) return;
      editBox.remove();
      session.messages = session.messages.slice(0, msgIndex);
      saveSessions();
      renderActiveSessionMessages();
      executeChatPrompt(newText);
    });

    actions.appendChild(cancelBtn);
    actions.appendChild(submitBtn);
    editBox.appendChild(textarea);
    editBox.appendChild(actions);

    bodyEl.insertBefore(editBox, contentEl);
    textarea.focus();
  }

  function regenerateResponse(assistantMsgIndex) {
    if (isSending) {
      showToast('Please wait or stop current generation first.', 'warning', 2500);
      return;
    }
    const session = getActiveSession();
    let userMsgIndex = assistantMsgIndex - 1;
    while (userMsgIndex >= 0 && session.messages[userMsgIndex]?.role !== 'user') {
      userMsgIndex--;
    }
    if (userMsgIndex < 0) {
      showToast('Cannot regenerate: no preceding user prompt found.', 'warning', 2500);
      return;
    }
    session.messages = session.messages.slice(0, userMsgIndex + 1);
    saveSessions();
    renderActiveSessionMessages();
    executeChatPrompt(null);
  }

  function updateContextMeter() {
    if (!chatContextBar || !chatContextVal) return;
    const session = getActiveSession();
    const systemPrompt = chatSystemPrompt ? chatSystemPrompt.value.trim() : '';
    const messagesPayload = [];
    if (systemPrompt) {
      messagesPayload.push({ role: 'system', content: systemPrompt });
    }
    for (const m of session.messages) {
      messagesPayload.push({ role: m.role, content: m.content });
    }
    const maxContext = getMaxContextTokens();
    const totalEstTokens = session.messages.length === 0 && !systemPrompt ? 0 : estimateTokens(messagesPayload);
    const pct = Math.min(100, Math.round((totalEstTokens / maxContext) * 100));

    chatContextBar.style.width = `${pct}%`;
    chatContextVal.textContent = `${totalEstTokens.toLocaleString()} / ${maxContext.toLocaleString()} tokens (${pct}%)`;
    if (composerContextCount) {
      composerContextCount.textContent = `${totalEstTokens.toLocaleString()} / ${maxContext.toLocaleString()}`;
    }

    if (pct >= 95) {
      chatContextBar.className = 'context-progress-bar danger';
      if (chatContextWarn) {
        chatContextWarn.textContent = 'Context almost full — older turns may be truncated.';
        chatContextWarn.classList.remove('hidden');
      }
    } else if (pct >= 80) {
      chatContextBar.className = 'context-progress-bar warn';
      if (chatContextWarn) {
        chatContextWarn.textContent = 'Approaching context limit.';
        chatContextWarn.classList.remove('hidden');
      }
    } else {
      chatContextBar.className = 'context-progress-bar';
      if (chatContextWarn) chatContextWarn.classList.add('hidden');
    }
  }

  async function executeChatPrompt(userText = null) {
    if (isSending) {
      if (chatAbortController) {
        chatAbortController.abort();
        chatAbortController = null;
      }
      return;
    }

    const session = getActiveSession();
    if (userText !== null) {
      const { image: pendingImg, audio: pendingAud } = attachments.consume();

      let displayContent = userText;
      if (!displayContent) {
        if (pendingImg && pendingAud) displayContent = '[Attached Image & Audio]';
        else if (pendingImg) displayContent = '[Attached Image]';
        else if (pendingAud) displayContent = '[Attached Voice/Audio]';
      }

      session.messages.push({
        id: 'msg_' + Date.now(),
        role: 'user',
        content: displayContent,
        image: pendingImg,
        audio: pendingAud
      });
      if (session.messages.length === 1) {
        session.title = displayContent.length > 28 ? displayContent.substring(0, 28) + '…' : displayContent;
      }
      session.updatedAt = Date.now();
      saveSessions();
      renderSessionsList();
      renderActiveSessionMessages();
      updateContextMeter();
    }

    if (session.messages.length === 0) return;

    isSending = true;
    if (btnSendChat) {
      btnSendChat.disabled = false;
      btnSendChat.classList.add('btn-stop');
      btnSendChat.title = 'Stop generation (Esc)';
      btnSendChat.setAttribute('aria-label', 'Stop generation');
      btnSendChat.innerHTML = '<svg class="icon-svg sm" aria-hidden="true"><use href="#i-stop"></use></svg>';
    }

    const MAX_TOOL_TURNS = 4;
    let turnCount = 0;

    try {
      while (turnCount < MAX_TOOL_TURNS && isSending) {
        turnCount++;

        const assistantMsgIndex = session.messages.length;
        const assistantMsg = {
          id: 'msg_' + Date.now(),
          role: 'assistant',
          content: '',
          tool_calls: null,
          tool_results: null,
          telemetry: ''
        };
        session.messages.push(assistantMsg);

        const assistantContentEl = appendMessageDOM(assistantMsg, assistantMsgIndex);
        assistantContentEl.innerHTML = '<span class="typing-indicator"><span></span><span></span><span></span></span>';
        autoScrollChat(true);

        const systemPrompt = chatSystemPrompt ? chatSystemPrompt.value.trim() : '';
        const messagesPayload = [];
        if (systemPrompt) {
          messagesPayload.push({ role: 'system', content: systemPrompt });
        }
        for (let i = 0; i < assistantMsgIndex; i++) {
          const m = session.messages[i];
          if (m.role === 'tool') {
            messagesPayload.push({
              role: 'tool',
              tool_call_id: m.tool_call_id,
              name: m.name,
              content: m.content
            });
          } else if (m.role === 'assistant') {
            const p = { role: 'assistant', content: m.content || null };
            if (m.tool_calls && m.tool_calls.length > 0) {
              p.tool_calls = m.tool_calls;
            }
            messagesPayload.push(p);
          } else if (m.role === 'user' && (m.image || m.audio)) {
            const parts = [];
            if (m.image) {
              parts.push({
                type: 'image_url',
                image_url: { url: m.image }
              });
            }
            if (m.audio) {
              const b64 = m.audio.includes(',') ? m.audio.split(',')[1] : m.audio;
              parts.push({
                type: 'input_audio',
                input_audio: { data: b64, format: 'wav' }
              });
            }
            let userPrompt = (m.content && !m.content.startsWith('[Attached ')) ? m.content.trim() : '';
            if (!userPrompt) {
              if (m.audio) {
                userPrompt = 'Transcribe the speech in this audio.';
              } else if (m.image) {
                userPrompt = 'Describe this image in detail.';
              }
            }
            if (userPrompt) {
              parts.push({ type: 'text', text: userPrompt });
            }
            messagesPayload.push({ role: 'user', content: parts });
          } else {
            messagesPayload.push({ role: m.role, content: m.content });
          }
        }

        const model = chatModelSelect ? chatModelSelect.value : '';
        const temperature = parseFloat(chatTemperature?.value || '0.7');
        const top_p = parseFloat(chatTopP?.value || '0.9');
        const repetition_penalty = parseFloat(chatRepeatPenalty?.value || '1.1');
        const max_tokens = parseInt(chatMaxTokens?.value || '256', 10);
        const stream = chatStreamToggle ? chatStreamToggle.checked : true;
        const activeTools = getActiveTools();

        chatAbortController = new AbortController();
        const t0 = performance.now();
        let tFirstToken = null;
        let tokenCount = 0;
        let rawAssistantText = '';
        let accumToolCalls = [];
        let finalUsageTokens = 0;
        let finishReason = null;

        const promptTokensEst = estimateTokens(messagesPayload);
        const enable_thinking = chatThinkToggle ? chatThinkToggle.checked : true;
        const reasoning_effort = (enable_thinking && chatReasoningEffort) ? chatReasoningEffort.value : 'none';
        const lastUserMsg = session.messages.slice(0, assistantMsgIndex).reverse().find(m => m.role === 'user');
        const userHadAudio = !!(lastUserMsg && (lastUserMsg.audio || (Array.isArray(lastUserMsg.content) && lastUserMsg.content.some(p => p.type === 'input_audio'))));
        const wantVoice = (chatVoiceResponseToggle?.checked) || userHadAudio || false;
        const reqBody = {
          model: model || undefined,
          messages: messagesPayload,
          temperature,
          top_p,
          repetition_penalty,
          max_tokens,
          stream,
          enable_thinking: (enable_thinking && reasoning_effort !== 'none'),
          reasoning_effort
        };
        if (wantVoice) {
          reqBody.modalities = ['text', 'audio'];
          reqBody.voice = true;
          reqBody.voice_response = true;
        }
        if (activeTools.length > 0) {
          reqBody.tools = activeTools;
          reqBody.tool_choice = 'auto';
        }

        if (stream) {
          const response = await fetch('/v1/chat/completions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: chatAbortController.signal,
            body: JSON.stringify(reqBody)
          });

          if (!response.ok) {
            const errText = await readError(response);
            throw new Error(errText);
          }

          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          let buffer = '';
          let liveRenderRaf = null;

          function flushLiveRender() {
            liveRenderRaf = null;
            let liveHtml = '';
            if (accumToolCalls.length > 0) {
              liveHtml += buildToolCallsHtml(accumToolCalls, null, true);
            }
            liveHtml += buildAssistantHtml(rawAssistantText);
            assistantContentEl.innerHTML = liveHtml;
            attachCopyCodeButtons(assistantContentEl);

            if (tFirstToken && assistantContentEl.telemetryEl) {
              const now = performance.now();
              const elapsedSec = (now - tFirstToken) / 1000;
              const ttftMs = Math.round(tFirstToken - t0);
              if (elapsedSec > 0.05 && tokenCount >= 2) {
                const tokPerSec = (tokenCount / elapsedSec).toFixed(1);
                assistantContentEl.telemetryEl.classList.remove('hidden');
                assistantContentEl.telemetryEl.innerHTML = `<span class="msg-telemetry-summary"><span class="telemetry-live-dot"></span> ${tokPerSec} tok/s · TTFT: ${ttftMs} ms</span>`;
              }
            }
            autoScrollChat();
          }

          try {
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
                  if (parsed.usage?.completion_tokens) {
                    finalUsageTokens = parsed.usage.completion_tokens;
                  }
                  const choice = parsed.choices?.[0];
                  if (choice) {
                    if (choice.finish_reason) {
                      finishReason = choice.finish_reason;
                    }
                    if (choice.delta?.audio?.data) {
                      const audioB64 = choice.delta.audio.data;
                      assistantMsg.audio = `data:audio/wav;base64,${audioB64}`;
                    }
                    if (choice.delta?.tool_calls) {
                      if (!tFirstToken) {
                        tFirstToken = performance.now();
                        const ttftMs = Math.round(tFirstToken - t0);
                        if (assistantContentEl.telemetryEl) {
                          assistantContentEl.telemetryEl.classList.remove('hidden');
                          assistantContentEl.telemetryEl.innerHTML = `<span class="msg-telemetry-summary"><span class="telemetry-live-dot"></span> TTFT: ${ttftMs} ms</span>`;
                        }
                      }
                      for (const tc of choice.delta.tool_calls) {
                        const idx = tc.index ?? 0;
                        if (!accumToolCalls[idx]) {
                          accumToolCalls[idx] = {
                            id: tc.id || `call_${Date.now()}_${idx}`,
                            type: 'function',
                            function: { name: '', arguments: '' }
                          };
                        }
                        if (tc.id) accumToolCalls[idx].id = tc.id;
                        if (tc.function?.name) accumToolCalls[idx].function.name += tc.function.name;
                        if (tc.function?.arguments) accumToolCalls[idx].function.arguments += tc.function.arguments;
                      }
                      let liveHtml = buildToolCallsHtml(accumToolCalls, null, true);
                      if (rawAssistantText) liveHtml += buildAssistantHtml(rawAssistantText);
                      assistantContentEl.innerHTML = liveHtml;
                      autoScrollChat();
                    }

                    const delta = choice.delta?.content;
                    if (delta) {
                      if (!tFirstToken) {
                        tFirstToken = performance.now();
                        const ttftMs = Math.round(tFirstToken - t0);
                        if (assistantContentEl.telemetryEl) {
                          assistantContentEl.telemetryEl.classList.remove('hidden');
                          assistantContentEl.telemetryEl.innerHTML = `<span class="msg-telemetry-summary"><span class="telemetry-live-dot"></span> TTFT: ${ttftMs} ms</span>`;
                        }
                      }
                      tokenCount++;
                      rawAssistantText += delta;
                      assistantMsg.content = rawAssistantText;
                      if (!liveRenderRaf) {
                        liveRenderRaf = requestAnimationFrame(flushLiveRender);
                      }
                    }
                  }
                } catch (_) { /* ignore partial chunk JSON parse errors */ }
              }
              if (done) break;
            }
          } finally {
            if (liveRenderRaf) {
              cancelAnimationFrame(liveRenderRaf);
              liveRenderRaf = null;
            }
          }
        } else {
          // Non-streaming fetch
          const response = await fetch('/v1/chat/completions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: chatAbortController.signal,
            body: JSON.stringify(reqBody)
          });

          if (!response.ok) {
            const errText = await readError(response);
            throw new Error(errText);
          }

          const data = await response.json();
          const choice = data.choices?.[0];
          rawAssistantText = choice?.message?.content || '';
          if (choice?.message?.audio?.data) {
            assistantMsg.audio = `data:audio/wav;base64,${choice.message.audio.data}`;
          }
          if (choice?.message?.tool_calls) {
            accumToolCalls = choice.message.tool_calls;
          }
          finishReason = choice?.finish_reason;
          finalUsageTokens = data.usage?.completion_tokens || 0;
        }

        // Format telemetry for this stage
        const count = finalUsageTokens || tokenCount;
        if (count > 0 && assistantContentEl.telemetryEl) {
          const tEnd = performance.now();
          const ttftMs = tFirstToken ? Math.round(tFirstToken - t0) : 0;
          const totalDurationSec = (tEnd - t0) / 1000;
          const rawGenDurationSec = tFirstToken ? (tEnd - tFirstToken) / 1000 : totalDurationSec;
          // Guard against burst chunk delivery (e.g. tool call chunks where rawGen < 0.15s)
          const genDurationSec = (rawGenDurationSec >= 0.15) ? rawGenDurationSec : (totalDurationSec > 0 ? totalDurationSec : 1.0);
          const decodeTokPerSec = genDurationSec > 0 ? (count / genDurationSec).toFixed(1) : '—';
          const prefillTokPerSec = (ttftMs > 20 && promptTokensEst > 0 && ttftMs < totalDurationSec * 950)
            ? (promptTokensEst / (ttftMs / 1000)).toFixed(0)
            : null;
          const prefillStr = prefillTokPerSec ? `Prefill: ${prefillTokPerSec} tok/s · ` : '';
          const telemetryText =
            `<span class="msg-telemetry-summary">${totalDurationSec.toFixed(1)} s · ${decodeTokPerSec} tok/s ⌄</span>` +
            `<span class="msg-telemetry-details hidden">${prefillStr}Decode: ${decodeTokPerSec} tok/s · TTFT: ${ttftMs} ms · ${count} tokens</span>`;
          assistantContentEl.telemetryEl.classList.remove('hidden');
          assistantContentEl.telemetryEl.innerHTML = telemetryText;
          assistantMsg.telemetry = telemetryText;
        }

        // Check if tool calls were requested
        const hasToolCalls = (accumToolCalls && accumToolCalls.length > 0) || finishReason === 'tool_calls';
        if (hasToolCalls && accumToolCalls.length > 0) {
          assistantMsg.tool_calls = accumToolCalls;
          assistantMsg.content = rawAssistantText;

          // Render tool calls in progress
          let inProgHtml = buildToolCallsHtml(accumToolCalls, null, true);
          if (rawAssistantText) inProgHtml += buildAssistantHtml(rawAssistantText);
          assistantContentEl.innerHTML = inProgHtml;

          // Execute each client tool
          const results = [];
          for (const tc of accumToolCalls) {
            let argsObj = {};
            try {
              argsObj = typeof tc.function?.arguments === 'string'
                ? JSON.parse(tc.function.arguments)
                : (tc.function?.arguments || {});
            } catch (_) {}
            const output = executeClientTool(tc.function?.name, argsObj);
            results.push({
              id: tc.id,
              name: tc.function?.name,
              result: output
            });
          }

          assistantMsg.tool_results = results;
          let completedHtml = buildToolCallsHtml(accumToolCalls, results, false);
          if (rawAssistantText) completedHtml += buildAssistantHtml(rawAssistantText);
          assistantContentEl.innerHTML = completedHtml;
          attachCopyCodeButtons(assistantContentEl);

          // Add tool responses to session
          for (const res of results) {
            session.messages.push({
              id: 'msg_tool_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6),
              role: 'tool',
              tool_call_id: res.id,
              name: res.name,
              content: res.result
            });
          }

          saveSessions();
          updateContextMeter();
          autoScrollChat(true);

          // Small delay before follow-up turn
          await new Promise(r => setTimeout(r, 60));
          if (!isSending || (chatAbortController && chatAbortController.signal.aborted)) {
            break;
          }
          // Continue while loop to let model answer using tool results
          continue;
        } else {
          // Normal response without tool calls
          if (!rawAssistantText) rawAssistantText = '(No response)';
          assistantMsg.content = rawAssistantText;
          assistantContentEl.innerHTML = buildAssistantHtml(rawAssistantText);
          attachCopyCodeButtons(assistantContentEl);
          if (assistantMsg.audio) {
            const audWrapper = document.createElement('div');
            audWrapper.className = 'msg-audio-player';
            const audEl = document.createElement('audio');
            audEl.controls = true;
            audEl.autoplay = true;
            audEl.src = assistantMsg.audio;
            audWrapper.appendChild(audEl);
            assistantContentEl.appendChild(audWrapper);
          }
          saveSessions();
          updateContextMeter();
          break; // Finish multi-turn agent loop
        }
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        const lastMsg = session.messages[session.messages.length - 1];
        if (lastMsg && lastMsg.role === 'assistant') {
          lastMsg.content = (lastMsg.content || '') + ' [Generation stopped]';
          const el = chatMessages?.querySelector(`[data-msg-index="${session.messages.length - 1}"] .msg-content`);
          if (el) {
            let full = '';
            if (lastMsg.tool_calls) full += buildToolCallsHtml(lastMsg.tool_calls, lastMsg.tool_results, false);
            full += buildAssistantHtml(lastMsg.content);
            el.innerHTML = full;
            attachCopyCodeButtons(el);
          }
        }
        showToast('Generation stopped', 'info', 2000);
      } else {
        console.error('Chat error:', err);
        const lastMsg = session.messages[session.messages.length - 1];
        if (lastMsg && lastMsg.role === 'assistant') {
          if (!lastMsg.content && !lastMsg.tool_calls) {
            lastMsg.content = `[Error: ${err.message}]`;
            const el = chatMessages?.querySelector(`[data-msg-index="${session.messages.length - 1}"] .msg-content`);
            if (el) {
              el.textContent = lastMsg.content;
              el.style.color = 'var(--error)';
            }
          }
        }
        showToast(`Chat error: ${err.message}`, 'error', 5000);
      }
      saveSessions();
      updateContextMeter();
    } finally {
      chatAbortController = null;
      if (btnSendChat) {
        btnSendChat.disabled = false;
        btnSendChat.classList.remove('btn-stop', 'btn-danger');
        btnSendChat.title = 'Send message (Enter)';
        btnSendChat.setAttribute('aria-label', 'Send message');
        btnSendChat.innerHTML = '<svg class="icon-svg sm" aria-hidden="true"><use href="#i-arrow-up"></use></svg>';
      }
      isSending = false;
      autoScrollChat();
    }
  }

  // Event Listeners
  if (btnSendChat) {
    btnSendChat.addEventListener('click', () => {
      if (isSending) {
        isSending = false;
        if (chatAbortController) chatAbortController.abort();
        return;
      }
      const text = chatInput ? chatInput.value.trim() : '';
      if (!text && !attachments.hasAttachment()) return;
      chatInput.value = '';
      chatInput.style.height = 'auto';
      executeChatPrompt(text);
    });
  }

  if (chatInput) {
    chatInput.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        if (isSending) return;
        const text = chatInput.value.trim();
        if (!text && !attachments.hasAttachment()) return;
        chatInput.value = '';
        chatInput.style.height = 'auto';
        executeChatPrompt(text);
      }
    });

    chatInput.addEventListener('input', () => {
      chatInput.style.height = 'auto';
      chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';
    });
  }

  if (btnNewChat) {
    btnNewChat.addEventListener('click', () => {
      if (isSending) {
        showToast('Please wait or stop generation first.', 'warning', 2500);
        return;
      }
      createNewSession();
      if (chatInput) chatInput.focus();
      showToast('New chat started', 'success', 1500);
    });
  }

  if (btnClearChat) {
    btnClearChat.addEventListener('click', () => {
      if (isSending) {
        showToast('Please wait or stop generation first.', 'warning', 2500);
        return;
      }
      userModifiedSessions = true;
      const session = getActiveSession();
      session.messages = [];
      session.title = 'New Conversation';
      saveSessions();
      renderSessionsList();
      renderActiveSessionMessages();
      updateContextMeter();
      showToast('Conversation cleared', 'info', 1500);
    });
  }


  initChatExport({
    btnExportChat, chatExportMenu, btnExportMd, btnExportJson,
    btnExportJsonl, btnExportPrint, chatPrintMeta,
    chatModelSelect, chatSystemPrompt, chatTemperature, chatTopP,
    getActiveSession
  });

  // Initialize active session safely after all functions are defined
  if (chatModelSelect) {
    chatModelSelect.addEventListener('change', () => {
      updateContextMeter();
      updateChatCapabilitiesForModel();
    });
  }

  // Collapsible Chats & Config sidebar (desktop)
  const chatLayout = document.getElementById('chat-layout');
  const btnCollapseChatSidebar = document.getElementById('btn-collapse-chat-sidebar');
  const btnExpandChatSidebar = document.getElementById('btn-expand-chat-sidebar');
  const setChatSidebarCollapsed = (collapsed) => {
    if (!chatLayout) return;
    chatLayout.classList.toggle('sidebar-collapsed', collapsed);
    if (btnExpandChatSidebar) btnExpandChatSidebar.classList.toggle('hidden', !collapsed);
    try { localStorage.setItem('miniai_chat_sidebar_collapsed', collapsed ? 'true' : 'false'); } catch (_) {}
  };
  try {
    if (localStorage.getItem('miniai_chat_sidebar_collapsed') === 'true') {
      setChatSidebarCollapsed(true);
    }
  } catch (_) {}
  if (btnCollapseChatSidebar) {
    btnCollapseChatSidebar.addEventListener('click', () => setChatSidebarCollapsed(true));
  }
  if (btnExpandChatSidebar) {
    btnExpandChatSidebar.addEventListener('click', () => setChatSidebarCollapsed(false));
  }

  // Composer paperclip attach popover
  if (btnChatAttachMenu && chatAttachPopover) {
    btnChatAttachMenu.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = chatAttachPopover.classList.contains('hidden');
      chatAttachPopover.classList.toggle('hidden', !willOpen);
      btnChatAttachMenu.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
    });
    document.addEventListener('click', (e) => {
      if (!chatAttachPopover.classList.contains('hidden') && !chatAttachPopover.contains(e.target) && !btnChatAttachMenu.contains(e.target)) {
        chatAttachPopover.classList.add('hidden');
        btnChatAttachMenu.setAttribute('aria-expanded', 'false');
      }
    });
    [btnChatAttachImage, btnChatUploadAudio].forEach(btn => {
      if (btn) {
        btn.addEventListener('click', () => {
          chatAttachPopover.classList.add('hidden');
          btnChatAttachMenu.setAttribute('aria-expanded', 'false');
        });
      }
    });
  }

  // System prompt presets & persistence
  const SYSTEM_PRESETS = {
    concise: 'You are a helpful, concise AI assistant. Give direct answers without fluff.',
    coder: 'You are an expert systems and software engineer. Provide clean, idiomatic code with brief explanations.',
    translator: 'You are an accurate, natural-sounding translator. Preserve tone, formatting, and meaning without extra commentary.'
  };
  const syncPresetButtons = () => {
    if (!chatSystemPrompt) return;
    const val = chatSystemPrompt.value.trim();
    const matchedKey = Object.keys(SYSTEM_PRESETS).find(k => SYSTEM_PRESETS[k] === val) || 'custom';
    document.querySelectorAll('.btn-sys-preset').forEach(b => {
      b.classList.toggle('active', b.dataset.sysPreset === matchedKey);
    });
  };
  if (chatSystemPrompt) {
    try {
      const savedSys = localStorage.getItem('miniai_chat_system_prompt');
      if (savedSys !== null) chatSystemPrompt.value = savedSys;
    } catch (_) {}
    syncPresetButtons();
    chatSystemPrompt.addEventListener('input', () => {
      try { localStorage.setItem('miniai_chat_system_prompt', chatSystemPrompt.value); } catch (_) {}
      syncPresetButtons();
      updateContextMeter();
    });
  }
  document.querySelectorAll('.btn-sys-preset').forEach(btn => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.sysPreset;
      if (key === 'custom') {
        document.querySelectorAll('.btn-sys-preset').forEach(b => b.classList.toggle('active', b === btn));
        if (chatSystemPrompt) chatSystemPrompt.focus();
        return;
      }
      if (chatSystemPrompt && SYSTEM_PRESETS[key]) {
        chatSystemPrompt.value = SYSTEM_PRESETS[key];
        try { localStorage.setItem('miniai_chat_system_prompt', chatSystemPrompt.value); } catch (_) {}
        document.querySelectorAll('.btn-sys-preset').forEach(b => b.classList.toggle('active', b === btn));
        updateContextMeter();
      }
    });
  });

  // Expandable telemetry chip click delegation
  if (chatMessages) {
    chatMessages.addEventListener('click', (e) => {
      const chip = e.target.closest('.msg-telemetry-chip');
      if (!chip) return;
      const details = chip.querySelector('.msg-telemetry-details');
      if (!details) return;
      const expanded = details.classList.toggle('hidden') === false;
      chip.setAttribute('aria-expanded', expanded ? 'true' : 'false');
    });
  }

  // Allow Escape key to abort active streaming generation
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && isSending && chatAbortController) {
      isSending = false;
      chatAbortController.abort();
    }
  });

  let savedActiveId = null;
  try { savedActiveId = localStorage.getItem(STORAGE_KEY_ACTIVE); } catch (_) {}
  if (savedActiveId && sessions.some(s => s.id === savedActiveId)) {
    currentSessionId = savedActiveId;
    renderSessionsList();
    renderActiveSessionMessages();
    updateContextMeter();
    updateChatCapabilitiesForModel();
  } else if (sessions.length > 0) {
    currentSessionId = sessions[0].id;
    saveSessions();
    renderSessionsList();
    renderActiveSessionMessages();
    updateContextMeter();
    updateChatCapabilitiesForModel();
  } else {
    createNewSession('New Conversation', true);
    updateChatCapabilitiesForModel();
  }

  // Hydrate full multimodal sessions (with images/audio) from IndexedDB if available
  let userModifiedSessions = false;
  idbGet(STORAGE_KEY_SESSIONS).then(idbSessions => {
    if (isSending || userModifiedSessions) return;
    if (Array.isArray(idbSessions) && idbSessions.length > 0) {
      sessions = idbSessions;
      if (!sessions.some(s => s.id === currentSessionId)) {
        currentSessionId = sessions[0].id;
      }
      renderSessionsList();
      renderActiveSessionMessages();
      updateContextMeter();
    }
  });
}
