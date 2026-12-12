// miniai Web UI — Chat Client Tools & Tool Call Rendering

import { escapeHtml } from '../utils.js';

export const CLIENT_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'get_current_weather',
      description: 'Get the current weather and temperature for a given city or location.',
      parameters: {
        type: 'object',
        properties: {
          location: {
            type: 'string',
            description: 'The city or location name, e.g. Tokyo, Paris, New York'
          },
          unit: {
            type: 'string',
            enum: ['celsius', 'fahrenheit'],
            description: 'Temperature unit'
          }
        },
        required: ['location']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'calculate',
      description: 'Perform a mathematical arithmetic calculation and return the result.',
      parameters: {
        type: 'object',
        properties: {
          expression: {
            type: 'string',
            description: 'The arithmetic expression to evaluate, e.g. "42 * 17 + 8"'
          }
        },
        required: ['expression']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'get_current_time',
      description: 'Get the current local date and time or UTC time.',
      parameters: {
        type: 'object',
        properties: {
          timezone: {
            type: 'string',
            description: 'Optional timezone or "UTC", e.g. "UTC" or "local"'
          }
        }
      }
    }
  }
];

export function initChatTools({ chatToolsToggle, chatToolsBadge, chatToolsOptions, toolWeather, toolCalculator, toolTime }) {
  try {
    const savedToolsPref = localStorage.getItem('miniai_chat_tools_enabled');
    if (chatToolsToggle && savedToolsPref !== null) {
      chatToolsToggle.checked = savedToolsPref === 'true';
    }
  } catch (_) {}

  function updateToolsUi() {
    const isEnabled = !!(chatToolsToggle && chatToolsToggle.checked);
    if (chatToolsBadge) chatToolsBadge.style.display = isEnabled ? 'inline-block' : 'none';
    if (chatToolsOptions) chatToolsOptions.style.display = isEnabled ? 'block' : 'none';
  }

  if (chatToolsToggle) {
    updateToolsUi();
    chatToolsToggle.addEventListener('change', () => {
      try {
        localStorage.setItem('miniai_chat_tools_enabled', chatToolsToggle.checked ? 'true' : 'false');
      } catch (_) {}
      updateToolsUi();
    });
  }

  function getActiveTools() {
    if (!chatToolsToggle || !chatToolsToggle.checked) return [];
    const tools = [];
    if (!toolWeather || toolWeather.checked) {
      const t = CLIENT_TOOLS.find(x => x.function.name === 'get_current_weather');
      if (t) tools.push(t);
    }
    if (!toolCalculator || toolCalculator.checked) {
      const t = CLIENT_TOOLS.find(x => x.function.name === 'calculate');
      if (t) tools.push(t);
    }
    if (!toolTime || toolTime.checked) {
      const t = CLIENT_TOOLS.find(x => x.function.name === 'get_current_time');
      if (t) tools.push(t);
    }
    return tools;
  }

  return { getActiveTools };
}

export function executeClientTool(name, args) {
  if (!args || typeof args !== 'object') args = {};
  if (name === 'get_current_weather') {
    const loc = (args.location || 'Unknown').trim();
    let hash = 0;
    for (let i = 0; i < loc.length; i++) hash = ((hash << 5) - hash) + loc.charCodeAt(i);
    hash = Math.abs(hash);
    const conditions = ['Sunny', 'Partly Cloudy', 'Clear skies', 'Overcast', 'Light Rain', 'Breezy'];
    const condition = conditions[hash % conditions.length];
    const tempC = 15 + (hash % 16);
    const isF = (args.unit || '').toLowerCase().includes('f');
    const temp = isF ? `${Math.round(tempC * 9 / 5 + 32)}°F` : `${tempC}°C`;
    const humidity = `${45 + (hash % 45)}%`;
    const windSpeed = `${8 + (hash % 20)} km/h`;
    return JSON.stringify({
      location: loc,
      temperature: temp,
      condition,
      humidity,
      wind_speed: windSpeed
    }, null, 2);
  }
  if (name === 'calculate') {
    const expr = (args.expression || '').trim();
    if (!expr) {
      return JSON.stringify({ error: 'Expression is required' });
    }
    if (!/^[0-9+\-*/%().\s^]+$/.test(expr)) {
      return JSON.stringify({ error: 'Invalid characters in mathematical expression' });
    }
    try {
      const sanitized = expr.replace(/\^/g, '**');
      const result = Function(`"use strict"; return (${sanitized});`)();
      if (typeof result !== 'number' || !Number.isFinite(result)) {
        return JSON.stringify({ expression: expr, error: 'Calculation resulted in non-finite number' });
      }
      return JSON.stringify({
        expression: expr,
        result: Math.round(result * 1e8) / 1e8
      }, null, 2);
    } catch (e) {
      return JSON.stringify({ expression: expr, error: `Evaluation error: ${e.message}` });
    }
  }
  if (name === 'get_current_time') {
    const now = new Date();
    const isUtc = (args.timezone || '').toUpperCase() === 'UTC';
    return JSON.stringify({
      iso: now.toISOString(),
      formatted: isUtc ? now.toUTCString() : now.toLocaleString(),
      timezone: isUtc ? 'UTC' : (Intl?.DateTimeFormat()?.resolvedOptions()?.timeZone || 'local')
    }, null, 2);
  }
  return JSON.stringify({ error: `Tool "${name}" is not implemented on client` });
}

export function buildToolCallsHtml(toolCalls, toolResults, isExecuting = false) {
  if (!toolCalls || !toolCalls.length) return '';
  return toolCalls.map(tc => {
    const fn = tc.function || {};
    const callId = tc.id || '';
    const res = toolResults ? toolResults.find(r => r.id === callId || (r.name && r.name === fn.name)) : null;
    let argsPretty = fn.arguments || '{}';
    try {
      const parsed = typeof fn.arguments === 'string' ? JSON.parse(fn.arguments) : fn.arguments;
      argsPretty = JSON.stringify(parsed, null, 2);
    } catch (_) {}

    const isDone = !!res;
    const statusText = isDone ? '✓ completed' : (isExecuting ? '● executing…' : 'calling…');
    const statusClass = isDone ? 'done' : (isExecuting ? 'executing' : '');

    return (
      `<div class="tool-call-card" data-call-id="${escapeHtml(callId)}">` +
        `<div class="tool-call-header">` +
          `<span class="tool-call-badge">🛠️ <strong>Tool Call:</strong> <code>${escapeHtml(fn.name || 'function')}</code></span>` +
          `<span class="tool-call-status-pill ${statusClass}">${statusText}</span>` +
        `</div>` +
        `<pre class="tool-call-code"><code>${escapeHtml(argsPretty)}</code></pre>` +
        (res ? (
          `<div class="tool-result-box">` +
            `<div style="font-weight: 600; color: #38bdf8; margin-bottom: 0.25rem;">Result:</div>` +
            `<pre class="tool-call-code"><code>${escapeHtml(res.result)}</code></pre>` +
          `</div>`
        ) : '') +
      `</div>`
    );
  }).join('');
}

export function findToolResults(session, assistantMsgIndex, toolCalls) {
  if (!toolCalls || !toolCalls.length) return [];
  const msg = session?.messages?.[assistantMsgIndex];
  if (msg?.tool_results && msg.tool_results.length > 0) {
    return msg.tool_results;
  }
  const results = [];
  if (session && session.messages) {
    for (let i = assistantMsgIndex + 1; i < session.messages.length; i++) {
      const next = session.messages[i];
      if (next.role === 'tool') {
        results.push({
          id: next.tool_call_id,
          name: next.name,
          result: next.content
        });
      } else {
        break;
      }
    }
  }
  return results;
}
