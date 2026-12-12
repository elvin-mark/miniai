// miniai Web UI — Embeddings & Vector DB Playground Module

import { showToast } from '../toast.js';
import { escapeHtml, setButtonLoading } from '../utils.js';
import { cosineSimilarity, decodeEmbedding, computePCA2D } from './math.js';
import { initMultimodalEmbeddings } from './multimodal.js';

export function initEmbeddings(state) {

  const btnCalcSimilarity   = document.getElementById('btn-calc-similarity');
  const embedResult         = document.getElementById('embed-result');
  const simScoreText        = document.getElementById('sim-score-text');
  const simBar              = document.getElementById('sim-bar');
  const embedDimInfo        = document.getElementById('embed-dim-info');

  const subtabBtnVdb        = document.getElementById('subtab-btn-vdb');
  const subtabBtnPairwise   = document.getElementById('subtab-btn-pairwise');
  const subtabBtnMultimodal = document.getElementById('subtab-btn-multimodal');
  const subtabVdb           = document.getElementById('subtab-vdb');
  const subtabPairwise      = document.getElementById('subtab-pairwise');
  const subtabMultimodal    = document.getElementById('subtab-multimodal');
  const embedCorpusInput    = document.getElementById('embed-corpus-input');
  const embedQueryInput     = document.getElementById('embed-query-input');
  const btnVdbSearch        = document.getElementById('btn-vdb-search');
  const vdbTelemetryBadge   = document.getElementById('vdb-telemetry-badge');
  const vdbResultArea       = document.getElementById('vdb-result-area');
  const embedPcaCanvas      = document.getElementById('embed-pca-canvas');
  const pcaTooltip          = document.getElementById('pca-tooltip');
  const vdbRankedList       = document.getElementById('vdb-ranked-list');
  const vdbRankedCount      = document.getElementById('vdb-ranked-count');

  // Presets definition
  const EMBED_PRESETS = {
    tech_nature_food: {
      query: 'How do artificial neural networks learn from data?',
      docs: [
        'Deep neural networks and backpropagation optimize model weights for AI.',
        'Transformers and multi-head attention mechanisms power modern language models.',
        'GPU clusters accelerate tensor computations for deep learning training.',
        'The dense rainforest canopy provides shelter for diverse tropical wildlife.',
        'Alpine glaciers are slowly melting due to shifting climate temperatures.',
        'The majestic bald eagle nests in high pine trees near mountain lakes.',
        'Freshly baked sourdough bread with a crispy golden crust and rich aroma.',
        'Handmade Italian pasta tossed in extra virgin olive oil, garlic, and basil.',
        'Traditional slow-simmered Japanese ramen broth with tender pork and scallions.',
        'Quantum computing utilizes superposition and entanglement to solve hard problems.',
        'Coral reefs support vibrant marine biodiversity across tropical ocean waters.',
        'Artisanal espresso brewed with roasted Arabica coffee beans and velvety crema.'
      ]
    },
    customer_support: {
      query: 'I want my money back for a purchase',
      docs: [
        'How do I request a full refund for an order placed within the last 30 days?',
        'Where can I track the shipping status and estimated delivery time of my package?',
        'My discount promo code is not applying correctly during checkout.',
        'How do I update my credit card payment details and billing address?',
        'Can I exchange an item for a different size or color before it ships?',
        'The tracking number says delivered but I have not received my package yet.',
        'How do I cancel an active subscription before the next renewal date?',
        'What are the international shipping rates and estimated customs duties?',
        'Do you offer gift wrapping and personalized greeting cards with orders?',
        'I received a damaged item in my parcel and would like a free replacement.'
      ]
    },
    space_science: {
      query: 'telescopes discovering distant stars and galaxies',
      docs: [
        'Black holes warp spacetime so intensely that not even light can escape.',
        'The James Webb Space Telescope observes the earliest galaxies formed after the Big Bang.',
        'Mars rovers search for signs of past microbial life in ancient Martian riverbeds.',
        'Nuclear fusion inside stellar cores produces heavier chemical elements like carbon and iron.',
        'Gravitational wave observatories detect collisions between distant orbiting neutron stars.',
        'Europa and Enceladus possess subsurface liquid oceans beneath icy crusts.',
        'General relativity describes gravity as the curvature of four-dimensional spacetime.',
        'Exoplanets within habitable zones could potentially sustain liquid water on their surfaces.',
        'Solar flares and coronal mass ejections can disrupt satellite communications on Earth.',
        'The cosmic microwave background radiation is the oldest electromagnetic relic of the early universe.'
      ]
    }
  };

  // Subtab switching
  function switchSubtab(activeBtn, activePanel) {
    [
      { btn: subtabBtnVdb, panel: subtabVdb },
      { btn: subtabBtnPairwise, panel: subtabPairwise },
      { btn: subtabBtnMultimodal, panel: subtabMultimodal }
    ].forEach(({ btn, panel }) => {
      if (!btn || !panel) return;
      if (btn === activeBtn) {
        btn.classList.add('active');
        panel.classList.remove('hidden');
      } else {
        btn.classList.remove('active');
        panel.classList.add('hidden');
      }
    });
    if (activeBtn === subtabBtnVdb && lastRenderedPca) drawPcaCanvas();
  }

  if (subtabBtnVdb) subtabBtnVdb.addEventListener('click', () => switchSubtab(subtabBtnVdb, subtabVdb));
  if (subtabBtnPairwise) subtabBtnPairwise.addEventListener('click', () => switchSubtab(subtabBtnPairwise, subtabPairwise));
  if (subtabBtnMultimodal) subtabBtnMultimodal.addEventListener('click', () => switchSubtab(subtabBtnMultimodal, subtabMultimodal));

  // Presets click handling
  document.querySelectorAll('.btn-preset').forEach(btn => {
    btn.addEventListener('click', () => {
      const presetKey = btn.dataset.preset;
      const preset = EMBED_PRESETS[presetKey];
      if (preset && embedCorpusInput && embedQueryInput) {
        embedCorpusInput.value = preset.docs.join('\n');
        embedQueryInput.value = preset.query;
        showToast(`Loaded "${btn.textContent}" preset`, 'info', 1500);
      }
    });
  });

  // Initialize with default preset
  if (embedCorpusInput && !embedCorpusInput.value.trim()) {
    embedCorpusInput.value = EMBED_PRESETS.tech_nature_food.docs.join('\n');
    if (embedQueryInput) embedQueryInput.value = EMBED_PRESETS.tech_nature_food.query;
  }

  // In-memory Vector Index & Cache
  let cachedCorpusKey = null;
  let cachedCorpusVectors = null;
  let cachedCorpusDocs = [];
  let cachedPca = null;
  let lastRenderedPca = null;
  let activeHoverIndex = null;
  let activeClickIndex = null;

  // Power-Iteration PCA (384-d -> 2D)
  let pcaCanvasW = 560;
  let pcaCanvasH = 380;

  function resizePcaCanvas() {
    if (!embedPcaCanvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = embedPcaCanvas.getBoundingClientRect();
    pcaCanvasW = rect.width || 560;
    pcaCanvasH = 380;
    embedPcaCanvas.width = Math.round(pcaCanvasW * dpr);
    embedPcaCanvas.height = Math.round(pcaCanvasH * dpr);
    const ctx = embedPcaCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  let pcaRafId = null;
  function requestPcaRedraw() {
    if (pcaRafId) return;
    pcaRafId = requestAnimationFrame(() => {
      pcaRafId = null;
      drawPcaCanvas();
    });
  }

  let pcaResizeTimer = null;
  window.addEventListener('resize', () => {
    if (pcaResizeTimer) clearTimeout(pcaResizeTimer);
    pcaResizeTimer = setTimeout(() => {
      if (lastRenderedPca) {
        resizePcaCanvas();
        drawPcaCanvas();
      }
    }, 150);
  }, { passive: true });

  // Draw PCA Canvas with Auto-scaling and high DPI
  function drawPcaCanvas() {
    if (!embedPcaCanvas || !lastRenderedPca) return;
    const { items, queryPt } = lastRenderedPca;
    const w = pcaCanvasW || 560;
    const h = pcaCanvasH || 380;
    const ctx = embedPcaCanvas.getContext('2d');

    // Compute bounding box
    let minX = queryPt ? queryPt.x : 0;
    let maxX = queryPt ? queryPt.x : 0;
    let minY = queryPt ? queryPt.y : 0;
    let maxY = queryPt ? queryPt.y : 0;

    items.forEach(it => {
      if (it.x < minX) minX = it.x;
      if (it.x > maxX) maxX = it.x;
      if (it.y < minY) minY = it.y;
      if (it.y > maxY) maxY = it.y;
    });

    const pad = 48;
    const rangeX = Math.max(maxX - minX, 0.05);
    const rangeY = Math.max(maxY - minY, 0.05);

    function toCanvasX(vx) {
      return pad + ((vx - minX) / rangeX) * (w - 2 * pad);
    }
    function toCanvasY(vy) {
      return (h - pad) - ((vy - minY) / rangeY) * (h - 2 * pad);
    }

    // Save mapped coords for interaction hit-testing
    items.forEach(it => {
      it.cx = toCanvasX(it.x);
      it.cy = toCanvasY(it.y);
    });
    if (queryPt) {
      queryPt.cx = toCanvasX(queryPt.x);
      queryPt.cy = toCanvasY(queryPt.y);
    }

    // Clear background
    ctx.clearRect(0, 0, w, h);

    // Draw subtle grid lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 1;
    for (let x = pad; x <= w - pad; x += (w - 2 * pad) / 4) {
      ctx.beginPath();
      ctx.moveTo(x, pad);
      ctx.lineTo(x, h - pad);
      ctx.stroke();
    }
    for (let y = pad; y <= h - pad; y += (h - 2 * pad) / 4) {
      ctx.beginPath();
      ctx.moveTo(pad, y);
      ctx.lineTo(w - pad, y);
      ctx.stroke();
    }

    // Connect top 3 matches to query point with subtle dashed lines
    if (queryPt) {
      const topMatches = items.slice(0, 3);
      topMatches.forEach(match => {
        ctx.beginPath();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
        ctx.moveTo(queryPt.cx, queryPt.cy);
        ctx.lineTo(match.cx, match.cy);
        ctx.stroke();
        ctx.setLineDash([]);
      });
    }

    // Draw Document Points
    items.forEach((it, idx) => {
      const isHovered = activeHoverIndex === idx;
      const isFocused = activeClickIndex === idx;
      const radius = isHovered || isFocused ? 9 : 6.5;

      let fillColor = '#64748b'; // Muted (slate)
      if (idx < 3 || it.similarity >= 0.50) {
        fillColor = '#10b981'; // Match (emerald green)
      }

      ctx.save();
      if (isHovered || isFocused) {
        ctx.shadowColor = fillColor;
        ctx.shadowBlur = 14;
        ctx.fillStyle = fillColor;
        ctx.beginPath();
        ctx.arc(it.cx, it.cy, radius, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2.5;
        ctx.stroke();
      } else {
        ctx.fillStyle = fillColor;
        ctx.beginPath();
        ctx.arc(it.cx, it.cy, radius, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // Draw document index label above node
      ctx.font = isHovered || isFocused ? 'bold 11px system-ui, sans-serif' : '10px system-ui, sans-serif';
      ctx.fillStyle = isHovered || isFocused ? '#ffffff' : 'rgba(255, 255, 255, 0.65)';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(`#${idx + 1}`, it.cx, it.cy - radius - 2);
      ctx.restore();
    });

    // Draw Query Point (Cyan Diamond)
    if (queryPt) {
      const qs = 8;
      ctx.save();
      ctx.shadowColor = '#38bdf8';
      ctx.shadowBlur = 16;
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.moveTo(queryPt.cx, queryPt.cy - qs - 2);
      ctx.lineTo(queryPt.cx + qs + 2, queryPt.cy);
      ctx.lineTo(queryPt.cx, queryPt.cy + qs + 2);
      ctx.lineTo(queryPt.cx - qs - 2, queryPt.cy);
      ctx.closePath();
      ctx.fill();

      ctx.lineWidth = 2;
      ctx.strokeStyle = '#38bdf8';
      ctx.stroke();

      ctx.font = 'bold 11px system-ui, sans-serif';
      ctx.fillStyle = '#38bdf8';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText('✦ Query', queryPt.cx, queryPt.cy + qs + 4);
      ctx.restore();
    }
  }

  // Canvas Mouse Event Listeners (Tooltips and Interactivity)
  if (embedPcaCanvas) {
    embedPcaCanvas.addEventListener('mousemove', e => {
      if (!lastRenderedPca) return;
      const rect = embedPcaCanvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      let closest = null;
      let minDst = 16; // 16px hit tolerance

      lastRenderedPca.items.forEach((it, idx) => {
        const dst = Math.hypot(it.cx - mouseX, it.cy - mouseY);
        if (dst < minDst) {
          minDst = dst;
          closest = { item: it, index: idx };
        }
      });

      if (closest) {
        activeHoverIndex = closest.index;
        requestPcaRedraw();
        if (pcaTooltip) {
          const isMatch = closest.index < 3 || closest.item.similarity >= 0.50;
          const matchLabel = isMatch ? 'Match' : 'Muted';
          const matchColor = isMatch ? '#10b981' : '#94a3b8';
          pcaTooltip.innerHTML = `<strong style="color: ${matchColor};">#${closest.index + 1} (${(closest.item.similarity * 100).toFixed(1)}% ${matchLabel})</strong><br>${escapeHtml(closest.item.text)}`;
          pcaTooltip.classList.remove('hidden');

          const tipWidth = pcaTooltip.offsetWidth || 220;
          const tipHeight = pcaTooltip.offsetHeight || 60;
          const cWidth = rect.width || 560;

          let left = closest.item.cx;
          let transformX = -50;
          if (left - tipWidth / 2 < 12) {
            left = Math.max(8, left - 10);
            transformX = 0;
          } else if (left + tipWidth / 2 > cWidth - 12) {
            left = Math.min(cWidth - 8, left + 10);
            transformX = -100;
          }

          let top = closest.item.cy;
          let transformY = -115;
          if (top - tipHeight < 24) {
            transformY = 24;
          }

          pcaTooltip.style.left = `${left}px`;
          pcaTooltip.style.top = `${top}px`;
          pcaTooltip.style.transform = `translate(${transformX}%, ${transformY}%)`;
        }
      } else {
        if (activeHoverIndex !== null) {
          activeHoverIndex = null;
          requestPcaRedraw();
        }
        if (pcaTooltip) pcaTooltip.classList.add('hidden');
      }
    });

    embedPcaCanvas.addEventListener('mouseleave', () => {
      activeHoverIndex = null;
      if (pcaTooltip) pcaTooltip.classList.add('hidden');
      requestPcaRedraw();
    });

    embedPcaCanvas.addEventListener('click', () => {
      if (activeHoverIndex !== null) {
        activeClickIndex = activeHoverIndex;
        requestPcaRedraw();
        const targetCard = document.getElementById(`vdb-card-${activeClickIndex}`);
        if (targetCard) {
          targetCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          document.querySelectorAll('.ranked-result-card').forEach(c => c.classList.remove('focused'));
          targetCard.classList.add('focused');
        }
      }
    });

    window.addEventListener('resize', () => {
      if (lastRenderedPca && subtabVdb && !subtabVdb.classList.contains('hidden')) {
        drawPcaCanvas();
      }
    });
  }

  // Handle Vector DB Index & Search
  if (btnVdbSearch) {
    btnVdbSearch.addEventListener('click', async () => {
      const corpusRaw = embedCorpusInput ? embedCorpusInput.value : '';
      const docs = corpusRaw.split('\n').map(s => s.trim()).filter(Boolean);
      if (docs.length < 2) {
        showToast('Please provide at least 2 sentences in the corpus.', 'warning');
        return;
      }

      const query = embedQueryInput ? embedQueryInput.value.trim() : '';
      if (!query) {
        showToast('Please enter a semantic search query.', 'warning');
        return;
      }

      const modelSelect = document.getElementById('embed-model-select');
      const model = modelSelect ? modelSelect.value : '';
      setButtonLoading(btnVdbSearch, true, 'Searching...', '⚡ Index & Search');
      if (vdbTelemetryBadge) vdbTelemetryBadge.classList.add('hidden');

      try {
        const formatSelect = document.getElementById('embed-format-select');
        const encodingFormat = formatSelect ? formatSelect.value : 'float';
        const corpusKey = (model || 'auto') + '::' + encodingFormat + '::' + docs.join('|||');
        let embedDurationMs = 0;

        // 1. Batch embed corpus if changed or not cached
        if (corpusKey !== cachedCorpusKey || !cachedCorpusVectors) {
          const t0Corpus = performance.now();
          const response = await fetch('/v1/embeddings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              model: model || undefined,
              input: docs,
              encoding_format: encodingFormat
            })
          });
          if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);
          const data = await response.json();
          embedDurationMs = Math.round(performance.now() - t0Corpus);

          cachedCorpusVectors = data.data.map(d => decodeEmbedding(d.embedding));
          cachedCorpusDocs = docs;
          cachedCorpusKey = corpusKey;
          cachedPca = computePCA2D(cachedCorpusVectors);
        }

        // 2. Embed Query
        const t0Query = performance.now();
        const qResponse = await fetch('/v1/embeddings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: model || undefined,
            input: query,
            encoding_format: encodingFormat
          })
        });
        if (!qResponse.ok) throw new Error(`Query embedding error: HTTP ${qResponse.status}`);
        const qData = await qResponse.json();
        const queryDurationMs = Math.round(performance.now() - t0Query);
        const queryVec = decodeEmbedding(qData.data[0].embedding);

        // 3. Compute Cosine Similarities & Rank
        const ranked = cachedCorpusDocs.map((docText, i) => {
          const sim = cosineSimilarity(queryVec, cachedCorpusVectors[i]);
          return {
            id: i,
            text: docText,
            similarity: sim,
            x: cachedPca.points[i].x,
            y: cachedPca.points[i].y
          };
        }).sort((a, b) => b.similarity - a.similarity);

        // 4. Project query point
        const queryPt = cachedPca.projectQuery(queryVec);

        // 5. Store for canvas rendering & draw
        lastRenderedPca = {
          items: ranked,
          queryPt: queryPt
        };
        activeHoverIndex = null;
        activeClickIndex = null;

        // 6. Update Telemetry Badge
        if (vdbTelemetryBadge) {
          const fmtTag = encodingFormat === 'base64' ? 'base64 binary' : 'float array';
          const embedText = embedDurationMs > 0 ? `Indexed <strong>${docs.length} docs</strong> in <strong>${embedDurationMs} ms</strong> · ` : '';
          vdbTelemetryBadge.innerHTML = `⚡ ${embedText}Query matched in <strong>${queryDurationMs} ms</strong> (${queryVec.length}-d embeddings, ${fmtTag})`;
          vdbTelemetryBadge.classList.remove('hidden');
        }

        // 7. Render Ranked List
        if (vdbRankedList) {
          vdbRankedList.innerHTML = '';
          if (vdbRankedCount) vdbRankedCount.textContent = `${ranked.length} docs`;

          ranked.forEach((item, index) => {
            const card = document.createElement('div');
            card.className = 'ranked-result-card';
            card.id = `vdb-card-${index}`;

            const pct = Math.max(0, Math.min(100, item.similarity * 100)).toFixed(1);
            let barColor = 'linear-gradient(90deg, #64748b, #94a3b8)';
            if (item.similarity >= 0.75) {
              barColor = 'linear-gradient(90deg, #059669, #10b981)';
            } else if (item.similarity >= 0.50) {
              barColor = 'linear-gradient(90deg, #0284c7, #38bdf8)';
            }

            card.innerHTML = `
              <div class="ranked-card-header">
                <span class="rank-badge">#${index + 1}</span>
                <span class="ranked-sim-score">${pct}% Match</span>
              </div>
              <div class="ranked-progress-bg">
                <div class="ranked-progress-bar" style="width: ${pct}%; background: ${barColor};"></div>
              </div>
              <div class="ranked-text">${escapeHtml(item.text)}</div>
            `;

            card.addEventListener('mouseenter', () => {
              activeHoverIndex = index;
              requestPcaRedraw();
            });
            card.addEventListener('mouseleave', () => {
              activeHoverIndex = null;
              requestPcaRedraw();
            });
            card.addEventListener('click', () => {
              activeClickIndex = index;
              document.querySelectorAll('.ranked-result-card').forEach(c => c.classList.remove('focused'));
              card.classList.add('focused');
              requestPcaRedraw();
            });

            vdbRankedList.appendChild(card);
          });
        }

        if (vdbResultArea) vdbResultArea.classList.remove('hidden');
        resizePcaCanvas();
        drawPcaCanvas();

      } catch (err) {
        showToast(`Search failed: ${err.message}`, 'error');
      } finally {
        setButtonLoading(btnVdbSearch, false, '', '⚡ Index & Search');
      }
    });
  }

  const embedModelSelect = document.getElementById('embed-model-select');
  if (embedModelSelect) {
    embedModelSelect.addEventListener('change', () => {
      cachedCorpusKey = null;
      cachedCorpusVectors = null;
      cachedCorpusDocs = [];
      cachedPca = null;
    });
  }

  // Preserve Pairwise Comparison button handler
  if (btnCalcSimilarity) {
    btnCalcSimilarity.addEventListener('click', async () => {
      const text1Input = document.getElementById('embed-text-1');
      const text2Input = document.getElementById('embed-text-2');
      const modelSelect = document.getElementById('embed-model-select');

      const text1 = text1Input ? text1Input.value.trim() : '';
      const text2 = text2Input ? text2Input.value.trim() : '';
      const model = modelSelect ? modelSelect.value : '';

      if (!text1 || !text2) {
        showToast('Please enter two sentences to compare.', 'warning');
        return;
      }

      setButtonLoading(btnCalcSimilarity, true, 'Computing...', 'Calculate Semantic Similarity');

      try {
        const formatSelect = document.getElementById('embed-format-select');
        const encodingFormat = formatSelect ? formatSelect.value : 'float';
        const response = await fetch('/v1/embeddings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: model || undefined,
            input: [text1, text2],
            encoding_format: encodingFormat
          })
        });

        if (!response.ok) throw new Error(`Server error: HTTP ${response.status}`);
        const data = await response.json();

        const vec1 = decodeEmbedding(data.data[0].embedding);
        const vec2 = decodeEmbedding(data.data[1].embedding);
        const sim = cosineSimilarity(vec1, vec2);
        const pct = (sim * 100).toFixed(1);

        if (simScoreText) simScoreText.textContent = `${pct}%`;
        if (simBar) simBar.style.width = `${Math.max(0, Math.min(100, parseFloat(pct)))}%`;
        const fmtInfo = encodingFormat === 'base64' ? ' (base64 binary)' : '';
        if (embedDimInfo) {
          embedDimInfo.textContent = `Generated ${vec1.length}-dimensional vector embeddings (${data.model || 'MiniLM'}${fmtInfo}).`;
        }
        if (embedResult) embedResult.classList.remove('hidden');
      } catch (err) {
        showToast(`Embedding request failed: ${err.message}`, 'error');
      } finally {
        setButtonLoading(btnCalcSimilarity, false, '', 'Calculate Semantic Similarity');
      }
    });
  }

  initMultimodalEmbeddings(state);
}
