// miniai Web UI — Chat Session Persistence (IndexedDB + localStorage) & Export

import { showToast } from '../toast.js';

export const STORAGE_KEY_SESSIONS = 'miniai_chat_sessions_v1';
export const STORAGE_KEY_ACTIVE   = 'miniai_chat_active_session_id';

export function openSessionsDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') { reject(new Error('No IndexedDB')); return; }
    const req = indexedDB.open('miniai_studio_db', 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains('kv')) {
        db.createObjectStore('kv');
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function idbSet(key, val) {
  let db = null;
  try {
    db = await openSessionsDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction('kv', 'readwrite');
      tx.objectStore('kv').put(val, key);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
  } catch (_) { /* ignore IDB errors */ }
  finally {
    if (db) { try { db.close(); } catch (_) {} }
  }
}

export async function idbGet(key) {
  let db = null;
  try {
    db = await openSessionsDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction('kv', 'readonly');
      const req = tx.objectStore('kv').get(key);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  } catch (_) {
    return null;
  } finally {
    if (db) { try { db.close(); } catch (_) {} }
  }
}

export function loadSessions() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_SESSIONS);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch (_) { /* ignore corrupted storage */ }
  return [];
}

export function persistSessions(sessions, currentSessionId) {
    idbSet(STORAGE_KEY_SESSIONS, sessions);
    try {
      localStorage.setItem(STORAGE_KEY_SESSIONS, JSON.stringify(sessions));
    } catch (_) {
      // Fallback if base64 images/audio exceed localStorage 5MB quota: keep metadata/text in localStorage while IndexedDB holds full media
      try {
        const slim = sessions.map(s => ({
          ...s,
          messages: (s.messages || []).map(m => {
            const copy = { ...m };
            if (copy.image && copy.image.startsWith('data:')) delete copy.image;
            if (copy.audio && copy.audio.startsWith('data:')) delete copy.audio;
            return copy;
          })
        }));
        localStorage.setItem(STORAGE_KEY_SESSIONS, JSON.stringify(slim));
      } catch (_) { /* ignore */ }
    }
    try {
      if (currentSessionId) {
        localStorage.setItem(STORAGE_KEY_ACTIVE, currentSessionId);
      }
    } catch (_) { /* ignore */ }
  }

export function downloadExportFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, 100);
}

export function initChatExport({
  btnExportChat, chatExportMenu, btnExportMd, btnExportJson,
  btnExportJsonl, btnExportPrint, chatPrintMeta,
  chatModelSelect, chatSystemPrompt, chatTemperature, chatTopP,
  getActiveSession
}) {
  if (btnExportChat && chatExportMenu) {
    btnExportChat.addEventListener('click', (e) => {
      e.stopPropagation();
      const isHidden = chatExportMenu.classList.contains('hidden');
      chatExportMenu.classList.toggle('hidden', !isHidden);
      btnExportChat.setAttribute('aria-expanded', isHidden ? 'true' : 'false');
    });

    document.addEventListener('click', (e) => {
      if (!btnExportChat.contains(e.target) && !chatExportMenu.contains(e.target)) {
        chatExportMenu.classList.add('hidden');
        btnExportChat.setAttribute('aria-expanded', 'false');
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !chatExportMenu.classList.contains('hidden')) {
        chatExportMenu.classList.add('hidden');
        btnExportChat.setAttribute('aria-expanded', 'false');
        btnExportChat.focus();
      }
    });

    if (btnExportMd) {
      btnExportMd.addEventListener('click', () => {
        chatExportMenu.classList.add('hidden');
        btnExportChat.setAttribute('aria-expanded', 'false');
        const session = getActiveSession();
        if (session.messages.length === 0) {
          showToast('No messages to export', 'warning');
          return;
        }
        const now = new Date();
        const fileDate = now.toISOString().slice(0, 10);
        const modelName = chatModelSelect ? (chatModelSelect.value || 'Auto Detect') : 'Unknown';
        let md = `# miniai — Chat Transcript\n\n`;
        md += `- **Date:** ${now.toLocaleString()}\n`;
        md += `- **Model:** ${modelName}\n`;
        if (chatSystemPrompt && chatSystemPrompt.value.trim()) {
          md += `- **System Prompt:** ${chatSystemPrompt.value.trim()}\n`;
        }
        md += `\n---\n\n`;
        session.messages.forEach(m => {
          if (m.role === 'tool') {
            md += `### Tool Output (${m.name || 'Tool'})\n\n\`\`\`json\n${m.content}\n\`\`\`\n\n`;
          } else {
            const roleLabel = m.role === 'user' ? 'User' : 'Assistant';
            let extra = '';
            if (m.tool_calls && m.tool_calls.length > 0) {
              extra = m.tool_calls.map(tc => `> 🛠️ **Tool Call:** \`${tc.function?.name || 'function'}\`\n\`\`\`json\n${tc.function?.arguments || '{}'}\n\`\`\`\n\n`).join('');
            }
            md += `### ${roleLabel}\n\n${extra}${m.content || ''}\n\n`;
          }
        });
        downloadExportFile(`chat-${fileDate}.md`, md, 'text/markdown;charset=utf-8');
        showToast('Chat exported as Markdown', 'success', 2000);
      });
    }

    if (btnExportJson) {
      btnExportJson.addEventListener('click', () => {
        chatExportMenu.classList.add('hidden');
        btnExportChat.setAttribute('aria-expanded', 'false');
        const session = getActiveSession();
        if (session.messages.length === 0) {
          showToast('No messages to export', 'warning');
          return;
        }
        const now = new Date();
        const fileDate = now.toISOString().slice(0, 10);
        const modelName = chatModelSelect ? (chatModelSelect.value || 'Auto Detect') : 'Unknown';
        const messages = [];
        if (chatSystemPrompt && chatSystemPrompt.value.trim()) {
          messages.push({ role: 'system', content: chatSystemPrompt.value.trim() });
        }
        session.messages.forEach(m => {
          const item = { role: m.role, content: m.content || null };
          if (m.tool_calls) item.tool_calls = m.tool_calls;
          if (m.tool_call_id) item.tool_call_id = m.tool_call_id;
          if (m.name) item.name = m.name;
          messages.push(item);
        });
        const data = {
          export_version: '1.0',
          exported_at: now.toISOString(),
          model: modelName,
          temperature: parseFloat(chatTemperature?.value || '0.7'),
          top_p: parseFloat(chatTopP?.value || '0.9'),
          messages
        };
        downloadExportFile(`chat-${fileDate}.json`, JSON.stringify(data, null, 2), 'application/json;charset=utf-8');
        showToast('Chat exported as JSON', 'success', 2000);
      });
    }

    if (btnExportJsonl) {
      btnExportJsonl.addEventListener('click', () => {
        chatExportMenu.classList.add('hidden');
        btnExportChat.setAttribute('aria-expanded', 'false');
        const session = getActiveSession();
        if (session.messages.length === 0) {
          showToast('No messages to export', 'warning');
          return;
        }
        const fileDate = new Date().toISOString().slice(0, 10);
        const messages = [];
        if (chatSystemPrompt && chatSystemPrompt.value.trim()) {
          messages.push({ role: 'system', content: chatSystemPrompt.value.trim() });
        }
        session.messages.forEach(m => {
          const item = { role: m.role, content: m.content || null };
          if (m.tool_calls) item.tool_calls = m.tool_calls;
          if (m.tool_call_id) item.tool_call_id = m.tool_call_id;
          if (m.name) item.name = m.name;
          messages.push(item);
        });
        const line = JSON.stringify({ messages });
        downloadExportFile(`chat-${fileDate}.jsonl`, line + '\n', 'application/x-jsonlines;charset=utf-8');
        showToast('Chat exported as JSONL', 'success', 2000);
      });
    }

    if (btnExportPrint) {
      btnExportPrint.addEventListener('click', () => {
        chatExportMenu.classList.add('hidden');
        btnExportChat.setAttribute('aria-expanded', 'false');
        const session = getActiveSession();
        if (session.messages.length === 0) {
          showToast('No messages to print', 'warning');
          return;
        }
        const now = new Date();
        const modelName = chatModelSelect ? (chatModelSelect.value || 'Auto Detect') : 'Unknown';
        if (chatPrintMeta) {
          chatPrintMeta.textContent = `Model: ${modelName} · Date: ${now.toLocaleString()} · ${session.messages.length} messages`;
        }
        window.print();
      });
    }
  }
}
