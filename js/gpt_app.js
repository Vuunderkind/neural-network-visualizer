/**
 * ╔══════════════════════════════════════════════════════════════╗
 * ║  GPT MODE — App Controller                                  ║
 * ║  Wires GPT inference engine to all visualization panels     ║
 * ╚══════════════════════════════════════════════════════════════╝
 */

// ── Global state ───────────────────────────────────────────────
let _gpt         = null;   // GPT inference engine
let _gptInfo     = null;   // loaded config
let _gptLoaded   = false;
let _gptGenStop  = { stop: false };
let _gptRunning  = false;
let _lastBlocks  = null;   // from last forward pass
let _lastCtxLen  = 0;
let _lastTokens  = [];     // chars for current context

// Visualization instances
let _flowCanvas  = null;
let _attnGrid    = null;
let _probChart   = null;
let _actMap      = null;
let _residVis    = null;
let _qkView      = null;
let _genDisplay  = null;

// Selected QK head/layer
let _qkLayer = 0, _qkHead = 0;

// Expose GPT engine globally (used by gpt_vis.js)
window._gptEngine = null;

// ── Mode switching ─────────────────────────────────────────────

function setMode(mode) {
  const mlpApp   = document.getElementById('app');
  const gptApp   = document.getElementById('gpt-mode');
  const dlnnApp  = document.getElementById('dlnn-mode');
  const mlpBtn   = document.getElementById('mode-mlp');
  const gptBtn   = document.getElementById('mode-gpt');
  const dlnnBtn  = document.getElementById('mode-dlnn');
  const mlpStat  = document.getElementById('mlp-stats');
  const gptStat  = document.getElementById('gpt-stats-hd');
  const dlnnStat = document.getElementById('dlnn-stats-hd');

  // hide all, clear all active
  [mlpApp, gptApp, dlnnApp].forEach(el => el && (el.style.display = 'none'));
  [mlpBtn, gptBtn, dlnnBtn].forEach(el => el && el.classList.remove('active'));
  [mlpStat, gptStat, dlnnStat].forEach(el => el && (el.style.display = 'none'));

  if (mode === 'gpt') {
    gptApp.style.display  = 'flex';
    gptBtn.classList.add('active');
    gptStat.style.display = '';
    if (!_gptLoaded) initGPT();
    else _resizeAll();
  } else if (mode === 'dlnn') {
    dlnnApp.style.display  = 'block';
    dlnnBtn.classList.add('active');
    dlnnStat.style.display = '';
    if (typeof initDLNN === 'function') initDLNN();
  } else {
    mlpApp.style.display  = '';
    mlpBtn.classList.add('active');
    mlpStat.style.display = '';
  }
}

window.setMode = setMode;

// ── Initialize GPT mode ────────────────────────────────────────

async function initGPT() {
  _showGPTStatus('Загружаю модель...', 'loading');

  try {
    _gpt             = new GPT();
    window._gptEngine = _gpt;

    _gptInfo = await _gpt.load('./gpt_model.json', './gpt_tokenizer.json');
    _gptLoaded = true;

    // Update header stats
    _setEl('gpt-stat-params', _gptInfo.params.toLocaleString());
    _setEl('gpt-stat-vocab',  _gptInfo.vocabSize);
    _setEl('gpt-stat-d',      _gptInfo.dModel);
    _setEl('gpt-stat-lh',     `${_gptInfo.nLayers}×${_gptInfo.nHeads}`);

    // Build visualization instances
    _flowCanvas = new TransformerFlowCanvas('gpt-flow-canvas');
    _flowCanvas.setGPTRef(_gpt);
    _attnGrid   = new AttentionGrid('gpt-attn-grid');
    _probChart  = new ProbChart('gpt-prob-chart');
    _actMap     = new ActivationMap('gpt-act-canvas');
    _residVis   = new ResidualVis('gpt-res-canvas');
    _qkView     = new QKViewer('gpt-qk-canvas');
    _genDisplay = new GenerationDisplay('gpt-gen-display');

    // Wire generation display hover
    _genDisplay.onHover((stepData) => {
      if (!stepData.blocks) return;
      _updateVisFromStep(stepData.blocks, stepData.contextIds?.length || 0, stepData.contextIds || []);
    });

    // Build QK selectors
    _buildQKSelectors();

    // Build architecture card
    _buildArchCard();

    // Wire sliders
    _bindSliders();

    // Wire tab buttons
    document.querySelectorAll('.gpt-tab-btn').forEach(btn =>
      btn.addEventListener('click', () => _switchGTab(btn.dataset.gtab))
    );

    // Wire Enter key in prompt
    document.getElementById('gpt-prompt-inp').addEventListener('keydown', e => {
      if (e.key === 'Enter') gptStart();
    });

    // Draw empty flow canvas (shows model structure)
    _drawInitialFlow();

    _showGPTStatus(`Готов · ${_gptInfo.params.toLocaleString()} параметров · ${_gptInfo.nLayers} блоков × ${_gptInfo.nHeads} голов`, 'ready');

  } catch (err) {
    _showGPTStatus(`Ошибка: ${err.message}`, 'error');
    console.error(err);
    document.getElementById('gpt-gen-display').innerHTML =
      `<div class="gpt-error-msg">
        <div class="gpt-error-title">⚠ GPT модель не найдена</div>
        <p>Чтобы обучить модель и запустить её в браузере:</p>
        <code>pip install numpy</code><br>
        <code>python train_gpt.py</code><br><br>
        <p>Затем файлы <code>gpt_model.json</code> и <code>gpt_tokenizer.json</code>
        должны лежать рядом с <code>index.html</code>.</p>
      </div>`;
  }
}

// ── Generation ─────────────────────────────────────────────────

async function gptStart() {
  if (!_gptLoaded || _gptRunning) return;

  const prompt  = document.getElementById('gpt-prompt-inp').value || '\n';
  const maxNew  = parseInt(document.getElementById('sl-maxnew').value, 10);
  const temp    = parseInt(document.getElementById('sl-temp').value, 10) / 10;
  const topK    = parseInt(document.getElementById('sl-topk').value, 10);
  const delayMs = parseInt(document.getElementById('sl-delay').value, 10);

  _gptRunning = true;
  _gptGenStop = { stop: false };
  document.getElementById('gpt-start-btn').disabled = true;
  document.getElementById('gpt-stop-btn').disabled  = false;
  _showGPTStatus('Генерирую...', 'running');

  _genDisplay.setPrompt(prompt);
  _setEl('gpt-token-count', '0 токенов сгенерировано');

  const promptIds = _gpt.encode(prompt);
  let tokenCount  = 0;

  await _gpt.generate({
    promptIds,
    maxNew,
    temp,
    topK,
    signal: _gptGenStop,
    onStep: async (step) => {
      tokenCount++;
      _setEl('gpt-token-count', `${tokenCount} токенов · последний: "${step.token === '\n' ? '↵' : step.token}" (${(step.rawProbs[step.tokenId]*100).toFixed(1)}%)`);

      // Add token to display
      _genDisplay.addToken(step);

      // Update all visualizations
      const contextChars = step.contextIds.map(id => _gpt.ch(id));
      _updateVisFromStep(step.blocks, step.contextIds.length, contextChars, step.tokenId, step);

      // Animate flow canvas
      const flowData = { blocks: step.blocks, embedSum: Array(step.contextIds.length).fill(null), probs: step.rawProbs };
      _flowCanvas.draw(flowData, contextChars);

      // Store for QK viewer
      _lastBlocks  = step.blocks;
      _lastCtxLen  = step.contextIds.length;
      _lastTokens  = contextChars;

      // Respect delay
      if (delayMs > 0) await new Promise(r => setTimeout(r, delayMs));
    },
  });

  _gptRunning = false;
  document.getElementById('gpt-start-btn').disabled = false;
  document.getElementById('gpt-stop-btn').disabled  = true;
  _showGPTStatus(`Готово — ${tokenCount} токенов · ${_gptInfo.params.toLocaleString()} параметров`, 'ready');
}

function gptStop() {
  _gptGenStop.stop = true;
}

function gptClear() {
  if (_gptRunning) gptStop();
  if (_genDisplay) _genDisplay.clear();
  _setEl('gpt-token-count', '0 токенов сгенерировано');
  _drawInitialFlow();
}

window.gptStart = gptStart;
window.gptStop  = gptStop;
window.gptClear = gptClear;

// ── Update all vis panels ──────────────────────────────────────

function _updateVisFromStep(blocks, contextLen, contextChars, highlightId, step) {
  const activeTab = document.querySelector('.gpt-tab-pane.active')?.id;

  // Attention grid
  if (!activeTab || activeTab === 'gtab-attention') {
    _attnGrid.draw(blocks, contextLen, contextLen - 1);
  }

  // Probabilities
  if (!activeTab || activeTab === 'gtab-probs') {
    if (step) _probChart.draw(step.rawProbs, 32, highlightId);
  }

  // Activations
  if (activeTab === 'gtab-activations') {
    _resizeActCanvas();
    _actMap.draw(blocks, contextLen);
  }

  // Residual stream
  if (activeTab === 'gtab-residual') {
    _resizeResCanvas();
    const fakeData = { blocks, embedSum: Array(contextLen).fill([]), tokens: contextChars.map((c,i) => i) };
    _residVis.draw(fakeData, contextLen);
  }

  // QK matrix
  if (activeTab === 'gtab-qk') {
    _resizeQKCanvas();
    _qkView.draw(blocks[_qkLayer], _qkHead, contextLen, contextChars);
  }
}

// ── Tab switching ───────────────────────────────────────────────

function _switchGTab(name) {
  document.querySelectorAll('.gpt-tab-btn').forEach(b =>
    b.classList.toggle('active', b.dataset.gtab === name));
  document.querySelectorAll('.gpt-tab-pane').forEach(p =>
    p.classList.toggle('active', p.id === 'gtab-' + name));

  if (!_lastBlocks) return;

  if (name === 'activations') {
    _resizeActCanvas();
    _actMap.draw(_lastBlocks, _lastCtxLen);
  }
  if (name === 'residual') {
    _resizeResCanvas();
    // Build fake data with correct token mapping
    const fakeData = {
      blocks:    _lastBlocks,
      embedSum:  Array(_lastCtxLen).fill([]),
      tokens:    Array.from({length: _lastCtxLen}, (_, i) => i),
    };
    _residVis.draw(fakeData, _lastCtxLen);
  }
  if (name === 'qk') {
    _resizeQKCanvas();
    _qkView.draw(_lastBlocks[_qkLayer], _qkHead, _lastCtxLen, _lastTokens);
  }
}

// ── Build QK selectors ─────────────────────────────────────────

function _buildQKSelectors() {
  if (!_gptInfo) return;
  const lSel = document.getElementById('qk-layer-sel');
  const hSel = document.getElementById('qk-head-sel');
  if (!lSel || !hSel) return;

  for (let i = 0; i < _gptInfo.nLayers; i++) {
    const o = document.createElement('option');
    o.value = i; o.text = `Блок ${i + 1}`;
    lSel.appendChild(o);
  }
  for (let i = 0; i < _gptInfo.nHeads; i++) {
    const o = document.createElement('option');
    o.value = i; o.text = `Head ${i + 1}`;
    hSel.appendChild(o);
  }

  lSel.addEventListener('change', () => {
    _qkLayer = +lSel.value;
    if (_lastBlocks) { _resizeQKCanvas(); _qkView.draw(_lastBlocks[_qkLayer], _qkHead, _lastCtxLen, _lastTokens); }
  });
  hSel.addEventListener('change', () => {
    _qkHead = +hSel.value;
    if (_lastBlocks) { _resizeQKCanvas(); _qkView.draw(_lastBlocks[_qkLayer], _qkHead, _lastCtxLen, _lastTokens); }
  });
}

// ── Build arch card ────────────────────────────────────────────

function _buildArchCard() {
  if (!_gptInfo) return;
  const grid = document.getElementById('gai-params-grid');
  if (!grid) return;

  const rows = [
    ['Параметры',         _gptInfo.params.toLocaleString()],
    ['Словарь',           _gptInfo.vocabSize + ' символов'],
    ['d_model',           _gptInfo.dModel],
    ['Голов внимания',    _gptInfo.nHeads],
    ['Трансформер блоков',_gptInfo.nLayers],
    ['d_ff (FFN)',        _gptInfo.dff],
    ['Контекст',         _gptInfo.ctxLen + ' токенов'],
    ['d_head (per head)', Math.round(_gptInfo.dModel / _gptInfo.nHeads)],
    ['Токенизация',       'символьный уровень'],
    ['Активация FFN',     'GELU'],
    ['Нормализация',      'Pre-LN (LayerNorm)'],
    ['Оптимизатор',       'Adam (β₁=0.9, β₂=0.999)'],
  ];

  rows.forEach(([k, v]) => {
    const div = document.createElement('div');
    div.className = 'gai-row';
    div.innerHTML = `<span class="gai-key">${k}</span><span class="gai-val">${v}</span>`;
    grid.appendChild(div);
  });
}

// ── Draw initial flow canvas (no data) ────────────────────────

function _drawInitialFlow() {
  if (!_flowCanvas || !_gptInfo) return;
  // Create placeholder data showing architecture depth
  const fakeBlocks = Array.from({ length: _gptInfo.nLayers }, (_, li) => ({
    layer:    li,
    attnMean: [],
    res2:     [],
  }));
  _flowCanvas.draw({ blocks: fakeBlocks, embedSum: [], probs: null }, ['N','e','u','r','a','l']);
}

// ── Bind sliders ───────────────────────────────────────────────

function _bindSliders() {
  [['sl-maxnew', 'sl-maxnew-v', 1],
   ['sl-temp',   'sl-temp-v',  10],
   ['sl-topk',   'sl-topk-v',   1],
   ['sl-delay',  'sl-delay-v',  1]].forEach(([sid, vid, div]) => {
    const el  = document.getElementById(sid);
    const out = document.getElementById(vid);
    if (!el || !out) return;
    el.addEventListener('input', () => {
      out.textContent = div > 1 ? (el.value / div).toFixed(1) : el.value;
    });
  });
}

// ── Resize canvases ────────────────────────────────────────────

function _resizeAll() {
  _resizeActCanvas();
  _resizeResCanvas();
  _resizeQKCanvas();
}

function _resizeActCanvas() {
  const wrap = document.getElementById('gpt-act-wrap');
  const cvs  = document.getElementById('gpt-act-canvas');
  if (!wrap || !cvs) return;
  cvs.width  = wrap.clientWidth  - 2;
  cvs.height = wrap.clientHeight - 2;
  if (_actMap) _actMap.resize(cvs.width, cvs.height);
}

function _resizeResCanvas() {
  const wrap = document.getElementById('gpt-res-wrap');
  const cvs  = document.getElementById('gpt-res-canvas');
  if (!wrap || !cvs) return;
  cvs.width  = wrap.clientWidth  - 2;
  cvs.height = wrap.clientHeight - 2;
}

function _resizeQKCanvas() {
  const wrap = document.getElementById('gpt-qk-wrap');
  const cvs  = document.getElementById('gpt-qk-canvas');
  if (!wrap || !cvs) return;
  const sz   = Math.min(wrap.clientWidth - 20, wrap.clientHeight - 40);
  cvs.width  = sz;
  cvs.height = sz;
}

// ── Helpers ────────────────────────────────────────────────────

function _setEl(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function _showGPTStatus(msg, state) {
  const el = document.getElementById('gpt-gen-status');
  if (!el) return;
  el.textContent = msg;
  el.className   = `gpt-gen-status gpt-status-${state}`;
}

// ── Init on DOMContentLoaded ───────────────────────────────────

window.addEventListener('DOMContentLoaded', () => {
  // Bind retrain in MLP mode
  document.getElementById('retrain-btn')?.addEventListener('click', onRetrain);
});
