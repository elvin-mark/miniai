// miniai Web UI — Utilities & Text Processing

export function escapeHtml(str) {
  if (typeof str !== 'string') return String(str ?? '');
  return str.replace(/[&<>'"]/g,
    tag => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[tag] || tag)
  );
}

// LaTeX math symbol mappings (standard AMS / physics / calculus)
const LATEX_SYMBOLS = {
  alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', varepsilon: 'ε',
  zeta: 'ζ', eta: 'η', theta: 'θ', vartheta: 'ϑ', iota: 'ι', kappa: 'κ',
  lambda: 'λ', mu: 'μ', nu: 'ν', xi: 'ξ', pi: 'π', varpi: 'ϖ',
  rho: 'ρ', varrho: 'ϱ', sigma: 'σ', varsigma: 'ς', tau: 'τ', upsilon: 'υ',
  phi: 'φ', varphi: 'ϕ', chi: 'χ', psi: 'ψ', omega: 'ω',
  Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ',
  Xi: 'Ξ', Pi: 'Π', Sigma: 'Σ', Upsilon: 'Υ', Phi: 'Φ',
  Psi: 'Ψ', Omega: 'Ω',
  times: '×', cdot: '·', approx: '≈', neq: '≠', ne: '≠',
  leq: '≤', le: '≤', geq: '≥', ge: '≥', pm: '±', mp: '∓',
  infty: '∞', partial: '∂', nabla: '∇', sum: '∑', prod: '∏', coprod: '∐',
  int: '∫', iint: '∬', iiint: '∭', oint: '∮',
  to: '→', rightarrow: '→', leftarrow: '←', leftrightarrow: '↔',
  Rightarrow: '⇒', Leftarrow: '⇐', Leftrightarrow: '⇔',
  implies: '⟹', iff: '⟺', mapsto: '↦',
  uparrow: '↑', downarrow: '↓', Uparrow: '⇑', Downarrow: '⇓',
  forall: '∀', exists: '∃', nexists: '∄', in: '∈', notin: '∉', ni: '∋',
  subset: '⊂', supset: '⊃', subseteq: '⊆', supseteq: '⊇',
  cup: '∪', cap: '∩', setminus: '∖',
  equiv: '≡', sim: '∼', simeq: '≃', cong: '≅', propto: '∝',
  parallel: '∥', perp: '⊥', ll: '≪', gg: '≫', mid: '|',
  div: '÷', ast: '∗', star: '⋆', circ: '∘', bullet: '•',
  otimes: '⊗', oplus: '⊕', odot: '⊙', ominus: '⊖',
  wedge: '∧', vee: '∨', neg: '¬', lnot: '¬',
  dag: '†', ddag: '‡', hbar: 'ħ', ell: 'ℓ', prime: '′',
  top: '⊤', bot: '⊥', aleph: 'ℵ', Re: 'ℜ', Im: 'ℑ',
  cdots: '⋯', ldots: '…', vdots: '⋮', ddots: '⋱', dots: '…'
};

const MATH_FUNCS = {
  sin: 'sin', cos: 'cos', tan: 'tan', sec: 'sec', csc: 'csc', cot: 'cot',
  arcsin: 'arcsin', arccos: 'arccos', arctan: 'arctan',
  sinh: 'sinh', cosh: 'cosh', tanh: 'tanh',
  exp: 'exp', ln: 'ln', log: 'log', lg: 'lg',
  lim: 'lim', limsup: 'lim sup', liminf: 'lim inf',
  min: 'min', max: 'max', sup: 'sup', inf: 'inf',
  arg: 'arg', argmax: 'arg max', argmin: 'arg min',
  det: 'det', dim: 'dim', ker: 'ker', hom: 'hom', deg: 'deg',
  gcd: 'gcd', Pr: 'Pr', mod: 'mod'
};

const ACCENT_MAP = {
  dot: '\u0307', ddot: '\u0308', dddot: '\u20DB',
  hat: '\u0302', widehat: '\u0302', bar: '\u0304',
  vec: '\u20D7', tilde: '\u0303', widetilde: '\u0303',
  check: '\u030C', acute: '\u0301', grave: '\u0300'
};

const BB_MAP = {
  A: '𝔸', B: '𝔹', C: 'ℂ', D: '𝔻', E: '𝔼', F: '𝔽', G: '𝔾', H: 'ℍ', I: '𝕀',
  J: '𝕁', K: '𝕂', L: '𝕃', M: '𝕄', N: 'ℕ', O: '𝕆', P: 'ℙ', Q: 'ℚ', R: 'ℝ',
  S: '𝕊', T: '𝕋', U: '𝕌', V: '𝕍', W: '𝕎', X: '𝕏', Y: '𝕐', Z: 'ℤ',
  0: '𝟘', 1: '𝟙', 2: '𝟚', 3: '𝟛', 4: '𝟜', 5: '𝟝', 6: '𝟞', 7: '𝟟', 8: '𝟠', 9: '𝟡'
};

const CAL_MAP = {
  A: '𝒜', B: 'ℬ', C: '𝒞', D: '𝒟', E: 'ℰ', F: 'ℱ', G: '𝒢', H: 'ℋ', I: 'ℐ',
  J: '𝒥', K: '𝒦', L: 'ℒ', M: 'ℳ', N: '𝒩', O: '𝒪', P: '𝒫', Q: '𝒬', R: 'ℛ',
  S: '𝒮', T: '𝒯', U: '𝒰', V: '𝒱', W: '𝒲', X: '𝒳', Y: '𝒴', Z: '𝒵'
};

function findMatchingBrace(str, openIdx) {
  if (str[openIdx] !== '{') return -1;
  let depth = 0;
  for (let i = openIdx; i < str.length; i++) {
    if (str[i] === '{') depth++;
    else if (str[i] === '}') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function formatFormula(s, display) {
  // 0. Normalize unbraced single command sub/superscripts: ^\top -> ^{\top}, _\alpha -> _{\alpha}
  s = s.replace(/([_\^])\\([a-zA-Z]+)/g, '$1{\\$2}');

  // 1. Environments (matrices, cases, aligned)
  s = s.replace(/\\begin\{(matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|cases|aligned|array)\}([\s\S]*?)\\end\{\1\}/g, (m, env, content) => {
    const rows = content.trim().split(/\\\\|\\cr/g);
    const tableRows = rows.map(row => {
      const trimmed = row.trim();
      if (!trimmed) return '';
      const cells = trimmed.split(/(?<!\\)&(?:amp;)?/g);
      const cellsHtml = cells.map(cell => `<td class="math-cell">${formatFormula(cell.trim(), false)}</td>`).join('');
      return `<tr>${cellsHtml}</tr>`;
    }).filter(Boolean).join('');

    let wrapperClass = `math-env math-env-${env}`;
    if (env === 'pmatrix') wrapperClass += ' math-delim-paren';
    else if (env === 'bmatrix') wrapperClass += ' math-delim-bracket';
    else if (env === 'Bmatrix') wrapperClass += ' math-delim-brace';
    else if (env === 'vmatrix') wrapperClass += ' math-delim-vert';
    else if (env === 'Vmatrix') wrapperClass += ' math-delim-doublevert';
    else if (env === 'cases') wrapperClass += ' math-delim-cases';

    return `<table class="${wrapperClass}">${tableRows}</table>`;
  });

  // 2. Text & font styles
  s = s.replace(/\\(?:text|mathrm|operatorname)\{([^{}]+)\}/g, '<span class="math-text">$1</span>');
  s = s.replace(/\\(?:mathbf|boldsymbol|bm|pmb)\{([^{}]+)\}/g, '<strong class="math-bold">$1</strong>');
  s = s.replace(/\\mathit\{([^{}]+)\}/g, '<em class="math-it">$1</em>');
  s = s.replace(/\\mathbb\{([^{}]+)\}/g, (m, inner) => {
    const converted = inner.split('').map(c => BB_MAP[c] || c).join('');
    return `<span class="math-bb">${converted}</span>`;
  });
  s = s.replace(/\\mathcal\{([^{}]+)\}/g, (m, inner) => {
    const converted = inner.split('').map(c => CAL_MAP[c] || c).join('');
    return `<span class="math-cal">${converted}</span>`;
  });
  s = s.replace(/\\underline\{([^{}]+)\}/g, '<span class="math-underline">$1</span>');
  s = s.replace(/\\overline\{([^{}]+)\}/g, '<span class="math-overline">$1</span>');

  // 3. Sizing delimiters: \left and \right
  s = s.replace(/\\left\s*(\\)?([(\[{)\]}|.]|langle|rangle|lceil|rceil|lfloor|rfloor|Vert|vert|\|)?/g, (m, esc, delim) => {
    if (!delim || delim === '.') return '';
    const map = { '(': '(', ')': ')', '[': '[', ']': ']', '{': '{', '}': '}', '|': '|', 'langle': '⟨', 'rangle': '⟩', 'lceil': '⌈', 'rceil': '⌉', 'lfloor': '⌊', 'rfloor': '⌋', 'vert': '|', 'Vert': '‖' };
    return `<span class="math-delim math-delim-open">${map[delim] || delim}</span>`;
  });
  s = s.replace(/\\right\s*(\\)?([(\[{)\]}|.]|langle|rangle|lceil|rceil|lfloor|rfloor|Vert|vert|\|)?/g, (m, esc, delim) => {
    if (!delim || delim === '.') return '';
    const map = { '(': '(', ')': ')', '[': '[', ']': ']', '{': '{', '}': '}', '|': '|', 'langle': '⟨', 'rangle': '⟩', 'lceil': '⌈', 'rceil': '⌉', 'lfloor': '⌊', 'rfloor': '⌋', 'vert': '|', 'Vert': '‖' };
    return `<span class="math-delim math-delim-close">${map[delim] || delim}</span>`;
  });

  // 4. Accents & Diacritics
  s = s.replace(/\\(dot|ddot|dddot|hat|widehat|bar|vec|tilde|widetilde|check|acute|grave)\s*\{([^{}]+)\}/g, (m, acc, inner) => {
    return `<span class="math-accent">${inner}${ACCENT_MAP[acc] || ''}</span>`;
  });
  s = s.replace(/\\(dot|ddot|dddot|hat|widehat|bar|vec|tilde|widetilde|check|acute|grave)\s*([a-zA-Z0-9α-ωΑ-Ω])/g, (m, acc, inner) => {
    return `<span class="math-accent">${inner}${ACCENT_MAP[acc] || ''}</span>`;
  });

  // 5. Square roots: \sqrt{...} and \sqrt[n]{...}
  let sqrtIdx = 0;
  while (true) {
    const match = s.slice(sqrtIdx).match(/\\sqrt(?:\[([^\]]+)\])?\s*\{/);
    if (!match) break;
    const start = sqrtIdx + match.index;
    const openIdx = start + match[0].length - 1;
    const closeIdx = findMatchingBrace(s, openIdx);
    if (closeIdx === -1) { sqrtIdx = start + 5; continue; }
    const degree = match[1] || '';
    const degHtml = degree ? `<sup class="math-root-deg">${degree}</sup>` : '';
    const inner = formatFormula(s.slice(openIdx + 1, closeIdx), display);
    const replacement = `<span class="math-sqrt-wrap">${degHtml}<span class="math-sqrt">√</span><span class="math-radicand">${inner}</span></span>`;
    s = s.slice(0, start) + replacement + s.slice(closeIdx + 1);
    sqrtIdx = start + replacement.length;
  }

  // 6. Fractions (recursive balanced brace parsing)
  let fracIdx = 0;
  while (true) {
    const match = s.slice(fracIdx).match(/\\(?:frac|dfrac|tfrac)\s*\{/);
    if (!match) break;
    const fracStart = fracIdx + match.index;
    const numOpen = fracStart + match[0].length - 1;
    const numClose = findMatchingBrace(s, numOpen);
    if (numClose === -1) { fracIdx = fracStart + 5; continue; }
    const numContent = s.slice(numOpen + 1, numClose);

    const afterNum = s.slice(numClose + 1);
    const denomMatch = afterNum.match(/^\s*\{/);
    if (!denomMatch) { fracIdx = numClose + 1; continue; }
    const denomOpen = numClose + 1 + denomMatch[0].length - 1;
    const denomClose = findMatchingBrace(s, denomOpen);
    if (denomClose === -1) { fracIdx = denomOpen + 1; continue; }
    const denomContent = s.slice(denomOpen + 1, denomClose);

    const formattedNum = formatFormula(numContent, display);
    const formattedDenom = formatFormula(denomContent, display);
    const fracClass = display ? 'math-frac' : 'math-frac math-frac-inline';
    const replacement = `<span class="${fracClass}"><span class="math-num">${formattedNum}</span><span class="math-denom">${formattedDenom}</span></span>`;

    s = s.slice(0, fracStart) + replacement + s.slice(denomClose + 1);
    fracIdx = fracStart + replacement.length;
  }
  // Single char fractions: \frac 1 2 or \frac12
  s = s.replace(/\\(?:frac|dfrac|tfrac)\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])/g, (m, n, d) => {
    const fracClass = display ? 'math-frac' : 'math-frac math-frac-inline';
    return `<span class="${fracClass}"><span class="math-num">${n}</span><span class="math-denom">${d}</span></span>`;
  });

  // 7. LaTeX Symbols and Functions
  s = s.replace(/\\([a-zA-Z]+)/g, (match, name) => {
    if (LATEX_SYMBOLS[name]) return `<span class="math-symbol">${LATEX_SYMBOLS[name]}</span>`;
    if (MATH_FUNCS[name]) return `<span class="math-func">${MATH_FUNCS[name]}</span>`;
    return match;
  });

  // 8. Spacing & Line breaks
  s = s.replace(/\\[,;:!~]|\\\s|\\q?quad/g, ' ');
  s = s.replace(/\\\\|\\cr/g, '<br class="math-break"/>');

  // 9. Subscripts & Superscripts
  s = s.replace(/([_\^])\\([a-zA-Z]+)/g, '$1{\\$2}');
  let subSupIdx = 0;
  while (true) {
    const match = s.slice(subSupIdx).match(/([_\^])\s*\{/);
    if (!match) break;
    const start = subSupIdx + match.index;
    const type = match[1];
    const openIdx = start + match[0].length - 1;
    const closeIdx = findMatchingBrace(s, openIdx);
    if (closeIdx === -1) { subSupIdx = start + 2; continue; }
    const content = formatFormula(s.slice(openIdx + 1, closeIdx), false);
    const tag = type === '_' ? 'sub' : 'sup';
    const replacement = `<${tag}>${content}</${tag}>`;
    s = s.slice(0, start) + replacement + s.slice(closeIdx + 1);
    subSupIdx = start + replacement.length;
  }
  s = s.replace(/_([a-zA-Z0-9α-ωΑ-Ω∂∇])/g, '<sub>$1</sub>');
  s = s.replace(/\^([a-zA-Z0-9α-ωΑ-Ω∂∇+\-*′])/g, '<sup>$1</sup>');

  // 10. Escaped characters & stray grouping braces
  s = s.replace(/\\([%_#$])/g, '$1');
  s = s.replace(/\\\{/g, '@@MINIAI_LBRACE@@');
  s = s.replace(/\\\}/g, '@@MINIAI_RBRACE@@');
  for (let i = 0; i < 2; i++) {
    s = s.replace(/\{([^{}]+)\}/g, '$1');
  }
  s = s.replace(/@@MINIAI_LBRACE@@/g, '{');
  s = s.replace(/@@MINIAI_RBRACE@@/g, '}');

  return s;
}

/**
 * Pure vanilla zero-dependency LaTeX equation formatter.
 * Formats fractions, Greek letters, operators, subscripts, superscripts,
 * accents, roots, environments, and text annotations cleanly without external libraries.
 */
export function formatLaTeX(tex, display = false) {
  let s = (tex || '').trim();
  s = escapeHtml(s);
  s = formatFormula(s, display);

  if (display) {
    return `<div class="math-block" role="math" aria-label="Math equation"><span class="math-formula">${s}</span></div>`;
  }
  return `<span class="math-inline" role="math">${s}</span>`;
}

const CODE_KEYWORDS = new Set([
  'as', 'async', 'await', 'break', 'case', 'catch', 'class', 'const', 'continue',
  'def', 'default', 'defer', 'define', 'delete', 'do', 'elif', 'else', 'enum',
  'except', 'export', 'extends', 'false', 'False', 'finally', 'fn', 'for', 'from',
  'func', 'function', 'if', 'impl', 'import', 'in', 'include', 'inline', 'interface',
  'is', 'lambda', 'let', 'match', 'mut', 'new', 'nil', 'None', 'not', 'null',
  'nullptr', 'NULL', 'or', 'package', 'pass', 'private', 'pub', 'public', 'raise',
  'return', 'self', 'sizeof', 'static', 'struct', 'super', 'switch', 'this', 'throw',
  'trait', 'true', 'True', 'try', 'type', 'typedef', 'typeof', 'use', 'var', 'void',
  'while', 'with', 'yield'
]);

const CODE_TYPES = new Set([
  'Array', 'bool', 'char', 'console', 'dict', 'double', 'float', 'int', 'int32_t',
  'int64_t', 'len', 'list', 'long', 'Map', 'Object', 'Option', 'printf', 'print',
  'Promise', 'range', 'Result', 'Set', 'size_t', 'str', 'String', 'uint8_t',
  'uint32_t', 'uint64_t', 'Vec'
]);

function highlightCode(code, lang) {
  const src = (code || '').replace(/\r?\n$/, '');
  const l = (lang || '').toLowerCase();
  const hashComments = l === 'py' || l === 'python' || l === 'sh' || l === 'bash' ||
    l === 'zsh' || l === 'yaml' || l === 'yml' || l === 'toml' || l === 'ruby' || l === 'rb';
  const tokenRe = hashComments
    ? /(#[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`|\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b|\b[A-Za-z_]\w*\b)/g
    : /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`|\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b|\b[A-Za-z_]\w*\b)/g;

  let out = '';
  let lastIdx = 0;
  let match;
  while ((match = tokenRe.exec(src)) !== null) {
    if (match.index > lastIdx) {
      out += escapeHtml(src.slice(lastIdx, match.index));
    }
    const tok = match[0];
    const esc = escapeHtml(tok);
    if (tok.startsWith('//') || tok.startsWith('/*') || (hashComments && tok.startsWith('#'))) {
      out += `<span class="tok-comment">${esc}</span>`;
    } else if (tok.startsWith('"') || tok.startsWith("'") || tok.startsWith('`')) {
      out += `<span class="tok-string">${esc}</span>`;
    } else if (/^\d/.test(tok)) {
      out += `<span class="tok-number">${esc}</span>`;
    } else if (CODE_KEYWORDS.has(tok)) {
      out += `<span class="tok-keyword">${esc}</span>`;
    } else if (CODE_TYPES.has(tok)) {
      out += `<span class="tok-type">${esc}</span>`;
    } else {
      out += esc;
    }
    lastIdx = tokenRe.lastIndex;
  }
  if (lastIdx < src.length) {
    out += escapeHtml(src.slice(lastIdx));
  }
  return out;
}

function renderCodeBlockHtml(lang, code) {
  const tag = escapeHtml(lang ? lang.trim() : 'code');
  const highlighted = highlightCode(code, lang);
  return `<div class="code-block-container"><div class="code-block-header"><span>${tag}</span><button type="button" class="btn-copy-code">Copy</button></div><pre><code>${highlighted}</code></pre></div>`;
}

export function renderMarkdown(text) {
  if (!text) return '';

  const stash = [];
  let stashPrefix = '@@MINIAI_STASH_';
  while (text.includes(stashPrefix)) {
    stashPrefix = `@@MINIAI_STASH_${Math.random().toString(36).slice(2, 8)}_`;
  }
  function stashBlock(html) {
    const key = `${stashPrefix}${stash.length}@@`;
    stash.push(html);
    return key;
  }

  // 1a. Extract and stash closed fenced code blocks ```lang\ncode\n```
  let src = text.replace(/```([a-zA-Z0-9_-]*)[ \t]*\r?\n([\s\S]*?)```/g, (m, lang, code) => {
    return stashBlock(renderCodeBlockHtml(lang, code));
  });

  // 1b. Handle unclosed trailing fenced code block during live streaming
  src = src.replace(/```([a-zA-Z0-9_-]*)[ \t]*\r?\n([\s\S]*)$/, (m, lang, code) => {
    return stashBlock(renderCodeBlockHtml(lang, code));
  });

  // 2. Extract and stash inline code `code` BEFORE math so `$HOME` / `foo($a)` aren't parsed as LaTeX
  src = src.replace(/(`+)([^`\n]+?)\1/g, (m, ticks, code) => {
    return stashBlock(`<code>${escapeHtml(code)}</code>`);
  });

  // 3. Extract and stash display math: $$...$$ or \[...\]
  src = src.replace(/\$\$([\s\S]*?)\$\$/g, (m, math) => {
    return '\n' + stashBlock(formatLaTeX(math, true)) + '\n';
  });
  src = src.replace(/\\\[([\s\S]*?)\\\]/g, (m, math) => {
    return '\n' + stashBlock(formatLaTeX(math, true)) + '\n';
  });

  // 4. Extract and stash inline math: $...$ (avoiding currency $5 / $10) or \(...\)
  src = src.replace(/(^|[^\\$])\$(?!\s)([^\$\n]+?)(?<!\s)\$(?!\d)/g, (m, prefix, math) => {
    return prefix + stashBlock(formatLaTeX(math, false));
  });
  src = src.replace(/\\\(([\s\S]+?)\\\)/g, (m, math) => {
    return stashBlock(formatLaTeX(math, false));
  });

  // 5. Escape remaining HTML to prevent XSS in text content
  src = escapeHtml(src);

  // 6. Inline formatting (Strikethrough, Bold, Italic, Links)
  src = src.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
  src = src.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  src = src.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
  src = src.replace(/(^|[^\w])_([^_\n]+)_(?=[^\w]|$)/g, '$1<em>$2</em>');
  src = src.replace(/\[([^\[\]\n]+)\]\((https?:\/\/[^\s)]+|mailto:[^\s)]+)\)/g, (m, label, url) => {
    if (url.includes('@@MINIAI_STASH_')) return m;
    return `<a class="md-link" href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  // 7. Block-level parsing: Tables, Blockquotes, HR, Headers, Nested/Task Lists, Paragraphs
  const lines = src.split(/\r?\n/);
  const out = [];
  const listStack = [];
  let inBlockquote = false;

  function closeLists(targetIndent = -1) {
    while (listStack.length > 0 && listStack[listStack.length - 1].indent > targetIndent) {
      const popped = listStack.pop();
      out.push(`</${popped.tag}>`);
    }
  }

  function closeBlockquote() {
    if (inBlockquote) {
      out.push('</blockquote>');
      inBlockquote = false;
    }
  }

  function isTableSep(lineStr) {
    return /^\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(lineStr) ||
           /^\|\s*:?-{3,}:?\s*\|?\s*$/.test(lineStr);
  }

  function splitTableRow(rowStr) {
    let r = rowStr.trim();
    if (r.startsWith('|')) r = r.slice(1);
    if (r.endsWith('|')) r = r.slice(0, -1);
    return r.split('|').map(c => c.trim());
  }

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();

    // Check for stashed block alone on a line
    if (trimmed.startsWith('@@MINIAI_STASH_') && trimmed.endsWith('@@')) {
      closeLists();
      closeBlockquote();
      out.push(trimmed);
      continue;
    }

    // Markdown Table: header row + separator row
    if (trimmed.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1].trim())) {
      closeLists();
      closeBlockquote();
      const headers = splitTableRow(trimmed);
      const sepCells = splitTableRow(lines[i + 1].trim());
      const aligns = sepCells.map(c => {
        if (c.startsWith(':') && c.endsWith(':')) return 'center';
        if (c.endsWith(':')) return 'right';
        if (c.startsWith(':')) return 'left';
        return '';
      });
      let tbl = '<div class="md-table-wrap"><table class="md-table"><thead><tr>';
      for (let c = 0; c < headers.length; c++) {
        const alignAttr = aligns[c] ? ` style="text-align:${aligns[c]}"` : '';
        tbl += `<th${alignAttr}>${headers[c]}</th>`;
      }
      tbl += '</tr></thead><tbody>';
      i += 2;
      while (i < lines.length && lines[i].trim().includes('|') && !isTableSep(lines[i].trim())) {
        const rowCells = splitTableRow(lines[i].trim());
        tbl += '<tr>';
        for (let c = 0; c < headers.length; c++) {
          const alignAttr = aligns[c] ? ` style="text-align:${aligns[c]}"` : '';
          tbl += `<td${alignAttr}>${rowCells[c] ?? ''}</td>`;
        }
        tbl += '</tr>';
        i++;
      }
      i--; // outer loop increments i
      tbl += '</tbody></table></div>';
      out.push(tbl);
      continue;
    }

    // Horizontal Rule: ---, ***, ___
    if (/^(?:---+|\*\*\*+|___+)$/.test(trimmed)) {
      closeLists();
      closeBlockquote();
      out.push('<hr class="md-hr">');
      continue;
    }

    // Markdown Headers: # H1 .. ###### H6
    const headerMatch = trimmed.match(/^(#{1,6})\s+(.*)$/);
    if (headerMatch) {
      closeLists();
      closeBlockquote();
      const level = headerMatch[1].length;
      out.push(`<h${level} class="md-heading md-h${level}">${headerMatch[2]}</h${level}>`);
      continue;
    }

    // Blockquote: > text (escaped as &gt;)
    const bqMatch = trimmed.match(/^&gt;\s?(.*)$/);
    if (bqMatch) {
      closeLists();
      if (!inBlockquote) {
        out.push('<blockquote class="md-blockquote">');
        inBlockquote = true;
      }
      if (bqMatch[1] === '') {
        out.push('<div class="md-spacer"></div>');
      } else {
        out.push(`<p class="md-p">${bqMatch[1]}</p>`);
      }
      continue;
    } else {
      closeBlockquote();
    }

    // Unordered / Ordered / Task list items with nesting
    const ulMatch = line.match(/^(\s*)[*-]\s+(.*)$/);
    const olMatch = !ulMatch ? line.match(/^(\s*)\d+\.\s+(.*)$/) : null;
    if (ulMatch || olMatch) {
      const indent = (ulMatch || olMatch)[1].replace(/\t/g, '  ').length;
      const tag = ulMatch ? 'ul' : 'ol';
      let itemText = (ulMatch || olMatch)[2];

      while (listStack.length > 0 && listStack[listStack.length - 1].indent > indent) {
        out.push(`</${listStack.pop().tag}>`);
      }
      if (listStack.length > 0 && listStack[listStack.length - 1].indent === indent &&
          listStack[listStack.length - 1].tag !== tag) {
        out.push(`</${listStack.pop().tag}>`);
      }
      if (listStack.length === 0 || listStack[listStack.length - 1].indent < indent) {
        out.push(`<${tag} class="md-list md-${tag}">`);
        listStack.push({ tag, indent });
      }

      const taskMatch = ulMatch ? itemText.match(/^\[([ xX])\]\s+(.*)$/) : null;
      if (taskMatch) {
        const checked = taskMatch[1].toLowerCase() === 'x' ? ' checked' : '';
        out.push(`<li class="md-task-item"><input type="checkbox" disabled${checked}><span>${taskMatch[2]}</span></li>`);
      } else {
        out.push(`<li>${itemText}</li>`);
      }
      continue;
    }

    // Regular line / blank line
    closeLists();
    if (trimmed === '') {
      if (out.length > 0 && out[out.length - 1] !== '<div class="md-spacer"></div>') {
        out.push('<div class="md-spacer"></div>');
      }
    } else {
      out.push(`<p class="md-p">${trimmed}</p>`);
    }
  }

  closeLists();
  closeBlockquote();

  let html = out.join('\n');

  // 8. Restore stashed blocks
  for (let i = 0; i < stash.length; i++) {
    html = html.replace(`${stashPrefix}${i}@@`, () => stash[i]);
  }

  return html;
}

export function attachCopyCodeButtons(container) {
  if (!container) return;
  container.querySelectorAll('.btn-copy-code').forEach(btn => {
    btn.addEventListener('click', () => {
      const pre = btn.closest('.code-block-container')?.querySelector('pre code');
      if (pre) {
        copyTextToClipboard(pre.textContent).then((ok) => {
          btn.textContent = ok ? 'Copied!' : 'Failed';
          setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
        });
      }
    });
  });
}

export async function readError(response) {
  try {
    const data = await response.json();
    return data.error?.message || data.error || data.message || `Server error: HTTP ${response.status}`;
  } catch (_) {
    return `Server error: HTTP ${response.status}`;
  }
}

export function setButtonLoading(btn, loading, loadingText = 'Processing...', originalText = '') {
  if (!btn) return;
  btn.disabled = loading;
  if (loading) {
    btn.dataset.originalText = originalText || btn.textContent;
    btn.innerHTML = `<span class="spinner"></span>${escapeHtml(loadingText)}`;
  } else {
    btn.textContent = originalText || btn.dataset.originalText || 'Submit';
  }
}

export function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s < 10 ? '0' : ''}${s}`;
}

export async function readSSE(response, onEvent, { signal } = {}) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  try {
    const processLine = (line) => {
      const trimmed = line.trim();
      if (!trimmed || !trimmed.startsWith('data:')) return false;
      const payloadStr = trimmed.slice(5).trim();
      if (payloadStr === '[DONE]') {
        onEvent({ done: true });
        return true;
      }
      try {
        const parsed = JSON.parse(payloadStr);
        onEvent({ data: parsed });
      } catch (_) {
        onEvent({ text: payloadStr });
      }
      return false;
    };

    while (true) {
      if (signal?.aborted) break;
      const { done, value } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        if (buffer.trim()) {
          processLine(buffer);
        }
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (processLine(line)) return;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export function estimateTokens(input) {
  if (!input) return 0;
  if (typeof input === 'string') {
    return Math.max(1, Math.ceil(input.length / 3.8));
  }
  if (Array.isArray(input)) {
    let chars = 0;
    for (const msg of input) {
      chars += (msg.role || '').length + 4;
      if (typeof msg.content === 'string') {
        chars += msg.content.length;
      } else if (Array.isArray(msg.content)) {
        for (const part of msg.content) {
          if (part.type === 'text' && part.text) chars += part.text.length;
          else if (part.type === 'image_url' || part.type === 'image') chars += 256;
          else if (part.type === 'input_audio' || part.type === 'audio') chars += 256;
        }
      }
    }
    return Math.max(1, Math.ceil(chars / 3.8));
  }
  return 0;
}

/**
 * Parses reasoning blocks: <think>...</think> (Qwen3/DeepSeek) and <|thought>...<thought|> (Gemma 4).
 * Supports streaming states where an opening tag has arrived without its closing tag.
 */
export function parseThinkBlock(rawText) {
  if (!rawText) return { think: '', final: '', isThinking: false };

  const pairs = [
    { open: '<think>', close: '</think>' },
    { open: '<|thought>', close: '<thought|>' }
  ];

  for (const { open, close } of pairs) {
    if (rawText.startsWith(open)) {
      const endIdx = rawText.indexOf(close);
      if (endIdx !== -1) {
        return {
          think: rawText.substring(open.length, endIdx).trim(),
          final: rawText.substring(endIdx + close.length).trimStart(),
          isThinking: false
        };
      }
      return {
        think: rawText.substring(open.length),
        final: '',
        isThinking: true
      };
    }

    const startIdx = rawText.indexOf(open);
    if (startIdx !== -1) {
      const endIdx = rawText.indexOf(close, startIdx);
      if (endIdx !== -1) {
        const before = rawText.substring(0, startIdx);
        const think = rawText.substring(startIdx + open.length, endIdx).trim();
        const after = rawText.substring(endIdx + close.length);
        return { think, final: (before + after).trim(), isThinking: false };
      }
      return {
        think: rawText.substring(startIdx + open.length),
        final: rawText.substring(0, startIdx).trim(),
        isThinking: true
      };
    }

    const closeOnlyIdx = rawText.indexOf(close);
    if (closeOnlyIdx !== -1) {
      return {
        think: rawText.substring(0, closeOnlyIdx).trim(),
        final: rawText.substring(closeOnlyIdx + close.length).trimStart(),
        isThinking: false
      };
    }
  }

  return {
    think: '',
    final: rawText,
    isThinking: false
  };
}

// Copy text to clipboard safely (handles non-HTTPS LAN origins where navigator.clipboard is unavailable)
export async function copyTextToClipboard(text) {
  if (!text) return false;
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_) {
      // Fall through to legacy execCommand fallback
    }
  }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(ta);
    return !!ok;
  } catch (_) {
    return false;
  }
}
