// miniai Web UI — Decision (Laya) Dashboard Module

import { showToast } from './toast.js';
import { escapeHtml, setButtonLoading } from './utils.js';

const DECISION_PRESETS = {
  refund: {
    name: "Customer Refund",
    state: {
      message: "Hi, I was charged twice for my order #4471 and I want a refund.",
      plan: "pro",
      order: {
        id: 4471,
        items: ["phone case", "charger"]
      }
    },
    questions: {
      intent: {
        type: "choice",
        instructions: "What does the customer want?",
        criteria: {
          refund: "wants money back",
          cancel: "wants to cancel an order",
          track: "wants to know where an order is",
          other: "anything else"
        }
      },
      urgent: {
        type: "noul",
        instructions: "Does this need a human within the hour?"
      },
      frustration: {
        type: "score",
        instructions: "How frustrated is the customer?",
        criteria: ["calm", "mildly annoyed", "annoyed", "angry"]
      },
      team: {
        type: "choice",
        instructions: "Which team?",
        criteria: {
          billing: "payment and invoice issues",
          shipping: "transit and tracking",
          technical: "hardware or software bugs",
          returns: "physical warehouse returns"
        }
      }
    }
  },
  incident: {
    name: "Server Incident",
    state: {
      alert: "CPU utilization exceeded 98% on prod-api-03. Latency spike: p99 > 4200ms. Error rate: 14.2% HTTP 500.",
      service: "checkout-gateway",
      datacenter: "us-east-1",
      active_users: 48200
    },
    questions: {
      severity: {
        type: "choice",
        instructions: "What is the incident severity?",
        criteria: {
          p0_critical: "immediate company-wide outage",
          p1_high: "degraded core transactions",
          p2_medium: "minor non-blocking errors",
          p3_low: "cosmetic anomaly"
        }
      },
      escalate_pager: {
        type: "noul",
        instructions: "Should on-call engineer be paged immediately?"
      },
      impact: {
        type: "score",
        instructions: "Assess business impact level",
        criteria: ["negligible", "isolated", "moderate", "severe outage"]
      },
      action: {
        type: "choice",
        instructions: "Recommended mitigation action",
        criteria: {
          restart_pods: "restart crashed worker containers",
          scale_up: "add compute instances",
          rollback: "revert last deployment",
          investigate: "continue monitoring logs"
        }
      }
    }
  },
  auth: {
    name: "Account Security",
    state: {
      event: "Login attempt from unfamiliar IP 198.51.100.24 (Tor exit node, Bucharest, RO). 3 failed password attempts prior to successful 2FA bypass.",
      user_id: "usr_99182",
      role: "admin"
    },
    questions: {
      risk_level: {
        type: "score",
        instructions: "What is the security risk score?",
        criteria: ["benign", "suspicious", "high risk", "confirmed breach"]
      },
      lock_account: {
        type: "noul",
        instructions: "Should the user account be locked immediately?"
      },
      threat_type: {
        type: "choice",
        instructions: "Classify the observed threat",
        criteria: {
          credential_stuffing: "automated password guessing",
          session_hijack: "stolen cookies or session tokens",
          brute_force: "repeated attempts",
          authorized_user: "legitimate owner traveling"
        }
      }
    }
  },
  sales: {
    name: "Sales Lead",
    state: {
      company: "Acme Health",
      employees: 450,
      inquiry: "We need an on-premise AI solution for 200 radiologist workstations compliant with HIPAA next quarter. Budget approved: $120k.",
      industry: "Healthcare"
    },
    questions: {
      qualification: {
        type: "choice",
        instructions: "How qualified is this sales lead?",
        criteria: {
          tier1_hot: "budget confirmed & immediate need",
          tier2_warm: "evaluating vendors",
          tier3_cold: "general browsing",
          disqualified: "no budget or fit"
        }
      },
      ready_for_demo: {
        type: "noul",
        instructions: "Is the prospect ready for an executive sales demo?"
      },
      deal_size: {
        type: "score",
        instructions: "Estimated deal size tier",
        criteria: ["starter (<$10k)", "growth ($10k-$50k)", "mid-market ($50k-$150k)", "enterprise ($150k+)"]
      }
    }
  }
};

export function initDecide() {
  let currentDecideData = JSON.parse(JSON.stringify(DECISION_PRESETS.refund));
  let isDecideJsonMode = false;

  const decideStateInput    = document.getElementById('decide-state-input');
  const decideRawJsonEditor = document.getElementById('decide-raw-json-editor');
  const decideQuestionsList = document.getElementById('decide-questions-list');
  const decideQCountBadge   = document.getElementById('decide-q-count');
  const decideFormView      = document.getElementById('decide-form-view');
  const decideJsonView      = document.getElementById('decide-json-view');
  const btnDecideModeForm   = document.getElementById('btn-decide-mode-form');
  const btnDecideModeJson   = document.getElementById('btn-decide-mode-json');
  const btnFormatDecideJson = document.getElementById('btn-format-decide-json');
  const btnAddQuestion      = document.getElementById('btn-add-question');
  const btnRunDecide        = document.getElementById('btn-run-decide');
  const layaModelSelect     = document.getElementById('laya-model-select');
  const decidePlaceholder   = document.getElementById('decide-placeholder');
  const decideResults       = document.getElementById('decide-results');
  const decideRlBanner      = document.getElementById('decide-rl-banner');
  const rlBannerIcon        = document.getElementById('rl-banner-icon');
  const rlBannerStatus      = document.getElementById('rl-banner-status');
  const rlBannerProb        = document.getElementById('rl-banner-prob');
  const rlBannerDesc        = document.getElementById('rl-banner-desc');
  const decideCardsGrid     = document.getElementById('decide-cards-grid');
  const decideRawResponse   = document.getElementById('decide-raw-response');
  const layaTelemetryBadge  = document.getElementById('laya-telemetry-badge');

  function renderDecideQuestions() {
    if (!decideQuestionsList) return;
    decideQuestionsList.innerHTML = '';

    if (decideStateInput) {
      decideStateInput.value = typeof currentDecideData.state === 'string'
        ? currentDecideData.state
        : JSON.stringify(currentDecideData.state, null, 2);
    }

    const qEntries = Object.entries(currentDecideData.questions || {});
    if (decideQCountBadge) decideQCountBadge.textContent = qEntries.length;

    qEntries.forEach(([qid, qdef]) => {
      const item = document.createElement('div');
      item.className = 'decide-q-item';

      let critSummary = '';
      if (qdef.criteria) {
        if (Array.isArray(qdef.criteria)) {
          critSummary = qdef.criteria.join(' · ');
        } else if (typeof qdef.criteria === 'object') {
          critSummary = Object.keys(qdef.criteria).join(', ');
        }
      }

      item.innerHTML = `
        <div class="decide-q-top">
          <div style="display:flex; align-items:center; gap:0.4rem;">
            <span class="decide-q-title">${escapeHtml(qid)}</span>
            <span class="decide-q-type-badge badge-type-${escapeHtml(qdef.type || 'choice')}">${escapeHtml(qdef.type || 'choice')}</span>
          </div>
          <button type="button" class="btn btn-secondary btn-xs btn-del-q" data-qid="${escapeHtml(qid)}" style="padding:0.1rem 0.4rem; font-size:0.7rem; color:#ef4444;" title="Remove Question">&times;</button>
        </div>
        <div class="decide-q-inst">${escapeHtml(qdef.instructions || qdef.question || '')}</div>
        ${critSummary ? `<div class="decide-q-crit">Criteria: ${escapeHtml(critSummary)}</div>` : ''}
      `;
      decideQuestionsList.appendChild(item);
    });

    decideQuestionsList.querySelectorAll('.btn-del-q').forEach(btn => {
      btn.addEventListener('click', () => {
        const qid = btn.getAttribute('data-qid');
        if (currentDecideData.questions && currentDecideData.questions[qid]) {
          delete currentDecideData.questions[qid];
          renderDecideQuestions();
        }
      });
    });
  }

  function syncDecideMode(toMode) {
    if (toMode === 'json') {
      if (decideStateInput) {
        try {
          currentDecideData.state = JSON.parse(decideStateInput.value);
        } catch (_) {
          currentDecideData.state = decideStateInput.value;
        }
      }
      if (decideRawJsonEditor) {
        decideRawJsonEditor.value = JSON.stringify(currentDecideData, null, 2);
      }
      isDecideJsonMode = true;
      if (decideFormView) decideFormView.classList.add('hidden');
      if (decideJsonView) decideJsonView.classList.remove('hidden');
      if (btnDecideModeForm) btnDecideModeForm.classList.remove('active');
      if (btnDecideModeJson) btnDecideModeJson.classList.add('active');
    } else {
      if (decideRawJsonEditor && decideRawJsonEditor.value.trim()) {
        try {
          const parsed = JSON.parse(decideRawJsonEditor.value);
          if (parsed && typeof parsed === 'object') {
            currentDecideData = parsed;
          }
        } catch (err) {
          showToast('Invalid JSON in editor: ' + err.message, 'error');
          return;
        }
      }
      isDecideJsonMode = false;
      if (decideJsonView) decideJsonView.classList.add('hidden');
      if (decideFormView) decideFormView.classList.remove('hidden');
      if (btnDecideModeJson) btnDecideModeJson.classList.remove('active');
      if (btnDecideModeForm) btnDecideModeForm.classList.add('active');
      renderDecideQuestions();
    }
  }

  if (btnDecideModeForm && btnDecideModeJson) {
    btnDecideModeForm.addEventListener('click', () => syncDecideMode('form'));
    btnDecideModeJson.addEventListener('click', () => syncDecideMode('json'));
  }

  if (btnFormatDecideJson && decideRawJsonEditor) {
    btnFormatDecideJson.addEventListener('click', () => {
      try {
        const parsed = JSON.parse(decideRawJsonEditor.value);
        decideRawJsonEditor.value = JSON.stringify(parsed, null, 2);
        showToast('JSON formatted successfully', 'success', 2000);
      } catch (err) {
        showToast('JSON syntax error: ' + err.message, 'error');
      }
    });
  }

  document.querySelectorAll('.decide-presets-bar .btn-preset-pill[data-preset]').forEach(pill => {
    pill.addEventListener('click', () => {
      const presetKey = pill.getAttribute('data-preset');
      const preset = DECISION_PRESETS[presetKey];
      if (!preset) return;

      document.querySelectorAll('.decide-presets-bar .btn-preset-pill[data-preset]').forEach(p => p.classList.remove('active'));
      pill.classList.add('active');

      currentDecideData = JSON.parse(JSON.stringify(preset));
      if (isDecideJsonMode && decideRawJsonEditor) {
        decideRawJsonEditor.value = JSON.stringify(currentDecideData, null, 2);
      } else {
        renderDecideQuestions();
      }
      showToast(`Loaded "${preset.name}" preset`, 'info', 2000);
    });
  });

  if (btnAddQuestion) {
    btnAddQuestion.addEventListener('click', () => {
      const existingForm = document.getElementById('decide-add-q-form');
      if (existingForm) {
        existingForm.remove();
        return;
      }
      const form = document.createElement('div');
      form.id = 'decide-add-q-form';
      form.className = 'decide-q-item';
      form.style.border = '1px solid var(--accent)';
      form.innerHTML = `
        <div style="display:flex; gap:0.5rem; margin-bottom:0.5rem; flex-wrap:wrap;">
          <input type="text" id="new-q-id" class="form-control" placeholder="Question ID (e.g. priority)" style="flex:1; min-width:140px;">
          <select id="new-q-type" class="form-control" style="flex:1; min-width:120px;">
            <option value="choice">choice</option>
            <option value="score">score</option>
            <option value="noul">noul</option>
          </select>
        </div>
        <div style="margin-bottom:0.5rem;">
          <input type="text" id="new-q-instructions" class="form-control" placeholder="Question Instructions / Prompt (e.g. What is the decision?)">
        </div>
        <div style="display:flex; justify-content:flex-end; gap:0.5rem;">
          <button type="button" class="btn btn-secondary btn-xs" id="btn-cancel-add-q">Cancel</button>
          <button type="button" class="btn btn-primary btn-xs" id="btn-confirm-add-q">Add Question</button>
        </div>
      `;
      if (decideQuestionsList) {
        decideQuestionsList.prepend(form);
        const inputId = form.querySelector('#new-q-id');
        if (inputId) inputId.focus();
        form.querySelector('#btn-cancel-add-q')?.addEventListener('click', () => form.remove());
        form.querySelector('#btn-confirm-add-q')?.addEventListener('click', () => {
          const qid = inputId?.value?.trim();
          if (!qid) {
            showToast('Please enter a Question ID', 'warning');
            return;
          }
          const cleanQid = qid.replace(/[^a-zA-Z0-9_-]/g, '_');
          const cleanType = form.querySelector('#new-q-type')?.value || 'choice';
          const instructions = form.querySelector('#new-q-instructions')?.value?.trim() || 'What is the decision?';

          if (!currentDecideData.questions) currentDecideData.questions = {};

          if (cleanType === 'score') {
            currentDecideData.questions[cleanQid] = {
              type: 'score',
              instructions,
              criteria: ['low', 'medium', 'high', 'critical']
            };
          } else if (cleanType === 'noul') {
            currentDecideData.questions[cleanQid] = {
              type: 'noul',
              instructions
            };
          } else {
            currentDecideData.questions[cleanQid] = {
              type: 'choice',
              instructions,
              criteria: {
                option_a: 'first choice',
                option_b: 'second choice',
                other: 'alternative'
              }
            };
          }
          form.remove();
          renderDecideQuestions();
          showToast(`Question "${cleanQid}" added`, 'success', 2000);
        });
      }
    });
  }

  if (btnRunDecide) {
    btnRunDecide.addEventListener('click', async () => {
      let payload;
      if (isDecideJsonMode) {
        try {
          payload = JSON.parse(decideRawJsonEditor.value);
        } catch (err) {
          showToast('Invalid JSON: ' + err.message, 'error');
          return;
        }
        if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
          showToast('JSON payload must be an object.', 'error');
          return;
        }
      } else {
        if (decideStateInput) {
          try {
            currentDecideData.state = JSON.parse(decideStateInput.value);
          } catch (_) {
            currentDecideData.state = decideStateInput.value;
          }
        }
        payload = structuredClone(currentDecideData);
      }

      const selectedModel = layaModelSelect ? layaModelSelect.value : '';
      if (selectedModel) {
        payload.model = selectedModel;
      } else {
        delete payload.model;
      }

      setButtonLoading(btnRunDecide, true, 'Evaluating Decision...', '⚡ Run Decision Engine');
      const t0 = performance.now();

      try {
        const resp = await fetch('/v1/decide', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });

        const latencyMs = Math.max(1, Math.round(performance.now() - t0));

        if (!resp.ok) {
          const errData = await resp.json().catch(() => ({}));
          throw new Error(errData.error?.message || errData.message || `Server responded with ${resp.status}`);
        }

        const data = await resp.json();
        renderDecideResults(data, payload, latencyMs);
      } catch (err) {
        showToast(err.message, 'error', 5000);
      } finally {
        setButtonLoading(btnRunDecide, false, '', '⚡ Run Decision Engine');
      }
    });
  }

  function renderDecideResults(data, reqPayload, latencyMs) {
    if (!decideResults || !decidePlaceholder) return;

    decidePlaceholder.classList.add('hidden');
    decideResults.classList.remove('hidden');

    if (layaTelemetryBadge) {
      layaTelemetryBadge.textContent = `⚡ ${latencyMs} ms · ${data.model || 'laya'}`;
      layaTelemetryBadge.classList.remove('hidden');
    }

    if (decideRawResponse) {
      decideRawResponse.textContent = JSON.stringify(data, null, 2);
    }

    const answers = data.answers || {};
    const answerEntries = Object.entries(answers);

    let actSum = 0;
    let actCount = 0;
    answerEntries.forEach(([_, ans]) => {
      if (ans.rl_agent && typeof ans.rl_agent.act_probability === 'number') {
        actSum += ans.rl_agent.act_probability;
        actCount++;
      }
    });
    const avgActProb = actCount > 0 ? (actSum / actCount) : 1.0;
    const isAct = avgActProb >= 0.5;

    if (decideRlBanner) {
      decideRlBanner.className = `decide-rl-banner ${isAct ? 'status-act' : 'status-escalate'}`;
      if (rlBannerIcon) rlBannerIcon.textContent = isAct ? '⚡' : '🛑';
      if (rlBannerStatus) rlBannerStatus.textContent = isAct ? 'ACT (Autonomous Execution)' : 'ESCALATE (Human In The Loop)';
      if (rlBannerProb) rlBannerProb.textContent = `${Math.round(avgActProb * 100)}% Act Policy`;
      if (rlBannerDesc) {
        rlBannerDesc.textContent = isAct
          ? 'The RL agent policy confirms high decision certainty. Autonomous execution is recommended.'
          : 'Elevated policy uncertainty detected. Recommended to route or escalate to a human supervisor.';
      }
    }

    if (!decideCardsGrid) return;
    decideCardsGrid.innerHTML = '';

    answerEntries.forEach(([qid, ans]) => {
      const card = document.createElement('div');
      card.className = 'decide-card';

      const origQ = reqPayload && reqPayload.questions && reqPayload.questions[qid];
      const origCrit = origQ ? origQ.criteria : null;

      if (ans.type === 'choice') {
        const winner = ans.choice || '';
        const confPct = typeof ans.confidence === 'number' ? (ans.confidence * 100).toFixed(1) : null;
        const probs = ans.probabilities || {};

        let probRowsHtml = '';
        Object.entries(probs).forEach(([optKey, probVal]) => {
          const isWinner = optKey === winner;
          const pct = (probVal * 100).toFixed(1);
          let desc = '';
          if (origCrit && typeof origCrit === 'object' && !Array.isArray(origCrit)) {
            desc = origCrit[optKey] ? ` — ${origCrit[optKey]}` : '';
          }

          probRowsHtml += `
            <div class="decide-prob-row">
              <div class="decide-prob-meta">
                <span class="decide-prob-label ${isWinner ? 'winner' : ''}">
                  ${isWinner ? '✓' : '•'} <strong>${escapeHtml(optKey)}</strong>
                  ${desc ? `<span class="decide-prob-desc">${escapeHtml(desc)}</span>` : ''}
                </span>
                <span class="decide-prob-val ${isWinner ? 'winner' : ''}">${pct}%</span>
              </div>
              <div class="decide-prob-track">
                <div class="decide-prob-fill ${isWinner ? 'winner' : ''}" style="width: ${Math.min(100, Math.max(1, pct))}%;"></div>
              </div>
            </div>
          `;
        });

        card.innerHTML = `
          <div class="decide-card-header">
            <div class="decide-card-id-wrap">
              <span class="decide-card-id">${escapeHtml(qid)}</span>
              <span class="decide-q-type-badge badge-type-choice">choice</span>
            </div>
            <div style="display:flex; align-items:center; gap:0.5rem;">
              ${confPct ? `<span class="decide-card-confidence">${confPct}% confidence</span>` : ''}
              <span class="decide-card-choice-badge">✓ ${escapeHtml(winner)}</span>
            </div>
          </div>
          <div class="decide-prob-rows">${probRowsHtml}</div>
        `;
      } else if (ans.type === 'score') {
        const scoreVal = typeof ans.score === 'number' ? ans.score : 0.0;
        const legend = ans.legend || {};
        const maxLevel = Math.max(1, Object.keys(legend).length - 1);
        const pinPct = Math.min(100, Math.max(0, (scoreVal / maxLevel) * 100));

        const closestIdx = Math.round(scoreVal);
        const activeLabel = legend[closestIdx] || `Level ${closestIdx}`;

        let legendLabelsHtml = '';
        Object.entries(legend).forEach(([lvl, txt]) => {
          legendLabelsHtml += `<span>${escapeHtml(String(lvl))}: ${escapeHtml(txt)}</span>`;
        });

        let probRowsHtml = '';
        if (ans.probabilities) {
          Object.entries(ans.probabilities).forEach(([lvl, probVal]) => {
            const pct = (probVal * 100).toFixed(1);
            const lbl = legend[lvl] || `Level ${lvl}`;
            probRowsHtml += `
              <div class="decide-prob-row">
                <div class="decide-prob-meta">
                  <span class="decide-prob-label">Level ${escapeHtml(String(lvl))}: <strong>${escapeHtml(lbl)}</strong></span>
                  <span class="decide-prob-val">${pct}%</span>
                </div>
                <div class="decide-prob-track">
                  <div class="decide-prob-fill" style="width: ${Math.min(100, Math.max(1, pct))}%;"></div>
                </div>
              </div>
            `;
          });
        }

        card.innerHTML = `
          <div class="decide-card-header">
            <div class="decide-card-id-wrap">
              <span class="decide-card-id">${escapeHtml(qid)}</span>
              <span class="decide-q-type-badge badge-type-score">score</span>
            </div>
            <span class="decide-card-choice-badge" style="background:rgba(234,179,8,0.2); color:#fde047; border-color:rgba(234,179,8,0.4);">
              Score: ${scoreVal.toFixed(2)} / ${maxLevel}
            </span>
          </div>

          <div class="decide-score-summary">
            <span class="decide-score-number">${scoreVal.toFixed(2)}</span>
            <span class="decide-score-label">➔ ${escapeHtml(activeLabel)}</span>
          </div>

          <div class="decide-score-scale">
            <div class="decide-score-track"></div>
            <div class="decide-score-pin" style="left: ${pinPct}%;">
              <div class="decide-score-pin-dot"></div>
            </div>
          </div>
          <div class="decide-score-legend-row">${legendLabelsHtml}</div>

          <div class="decide-prob-rows" style="margin-top: 1rem;">${probRowsHtml}</div>
        `;
      } else if (ans.type === 'noul') {
        const noulProb = typeof ans.noul === 'number' ? ans.noul : 0.0;
        const isTrue = noulProb >= 0.5;
        const truePct = (noulProb * 100).toFixed(1);
        const falsePct = ((1.0 - noulProb) * 100).toFixed(1);

        card.innerHTML = `
          <div class="decide-card-header">
            <div class="decide-card-id-wrap">
              <span class="decide-card-id">${escapeHtml(qid)}</span>
              <span class="decide-q-type-badge badge-type-noul">noul</span>
            </div>
            <span class="decide-noul-decision ${isTrue ? 'is-true' : 'is-false'}">
              ${isTrue ? '✓ YES / TRUE' : '✕ NO / FALSE'} (${(Math.max(noulProb, 1.0 - noulProb) * 100).toFixed(1)}%)
            </span>
          </div>

          <div class="decide-noul-container">
            <div class="decide-noul-split-track">
              <div class="decide-noul-false-bar" style="width: ${falsePct}%;"></div>
              <div class="decide-noul-true-bar" style="width: ${truePct}%;"></div>
            </div>
            <div class="decide-noul-split-labels">
              <span>False: ${falsePct}%</span>
              <span>True: ${truePct}%</span>
            </div>
          </div>
        `;
      }

      decideCardsGrid.appendChild(card);
    });
  }

  renderDecideQuestions();
}
