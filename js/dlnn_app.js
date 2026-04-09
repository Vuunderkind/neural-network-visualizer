/* ============================================================
   dlnn_app.js  —  DLNN mode controller
   ============================================================ */

/* ── state ─────────────────────────────────────────────────── */
let _dlnnRunning  = false;
let _dlnnSrc      = null;   // EventSource
let _dlnnVis      = {};     // visualisation instances
let _dlnnLayers   = [       // default architecture
  { n_out: 16, act: 'relu' },
  { n_out: 16, act: 'relu' },
];

let _dlnnInited = false;

/* ── boot (called when workspace screen is shown) ───────────── */
function initDLNN() {
  if (_dlnnInited) { setTimeout(_resizeAll, 50); return; }
  _dlnnInited = true;

  _dlnnVis.boundary  = new DecisionBoundary('dlnn-boundary-canvas');
  _dlnnVis.network   = new NetworkDiagram('dlnn-net-canvas');
  _dlnnVis.lossChart = new LossChart('dlnn-loss-canvas');
  _dlnnVis.gradBar   = new GradientBar('dlnn-grad-bars');
  _dlnnVis.heatmap   = new WeightHeatmap('dlnn-weight-heatmap');

  _renderLayerList();
  _bindControls();
  _bindSliderLabels();
  _resizeAll();

  window.addEventListener('resize', _resizeAll);
}

function _bindSliderLabels() {
  const sliders = [
    ['dlnn-noise',  'dlnn-noise-v',  v => (+v).toFixed(2)],
    ['dlnn-npts',   'dlnn-npts-v',   v => v],
    ['dlnn-epochs', 'dlnn-epochs-v', v => v],
    ['dlnn-batch',  'dlnn-batch-v',  v => v],
    ['dlnn-wd',     'dlnn-wd-v',     v => (+v).toFixed(3)],
  ];
  sliders.forEach(([id, vid, fmt]) => {
    const el = document.getElementById(id);
    const vl = document.getElementById(vid);
    if (!el || !vl) return;
    vl.textContent = fmt(el.value);
    el.addEventListener('input', () => { vl.textContent = fmt(el.value); });
  });
}

function dlnnLossMode(btn, mode) {
  document.querySelectorAll('.dlnn-mode-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  _dlnnVis.lossChart?.setMode(mode);
}

function _resizeAll() {
  _dlnnVis.boundary?.resize();
  _dlnnVis.network?.resize();
  _dlnnVis.lossChart?.resize();
}

/* ── architecture builder ───────────────────────────────────── */
function _renderLayerList() {
  const el = document.getElementById('dlnn-layer-list');
  if (!el) return;
  el.innerHTML = _dlnnLayers.map((l, i) => `
    <div class="dlnn-layer-row" data-i="${i}">
      <span class="dlnn-lbl">L${i + 1}</span>
      <input type="number" class="dlnn-neurons" value="${l.n_out}"
             min="1" max="256" step="1"
             onchange="dlnnSetNeurons(${i}, this.value)">
      <select class="dlnn-act" onchange="dlnnSetAct(${i}, this.value)">
        ${['relu','leakyrelu','tanh','sigmoid','gelu','swish','elu','linear']
          .map(a => `<option${a===l.act?' selected':''}>${a}</option>`).join('')}
      </select>
      <button class="dlnn-btn-sm dlnn-rm-layer" onclick="dlnnRemoveLayer(${i})">✕</button>
    </div>
  `).join('');
}

function dlnnSetNeurons(i, v) {
  _dlnnLayers[i].n_out = Math.max(1, Math.min(256, parseInt(v) || 8));
}
function dlnnSetAct(i, v) {
  _dlnnLayers[i].act = v;
}
function dlnnAddLayer() {
  _dlnnLayers.push({ n_out: 16, act: 'relu' });
  _renderLayerList();
}
function dlnnRemoveLayer(i) {
  if (_dlnnLayers.length <= 1) return;
  _dlnnLayers.splice(i, 1);
  _renderLayerList();
}

/* ── controls wiring ────────────────────────────────────────── */
function _bindControls() {
  document.getElementById('dlnn-start-btn')?.addEventListener('click', dlnnStart);
  document.getElementById('dlnn-stop-btn')?.addEventListener('click', dlnnStop);
  document.getElementById('dlnn-reset-btn')?.addEventListener('click', dlnnReset);
  document.getElementById('dlnn-add-layer-btn')?.addEventListener('click', dlnnAddLayer);

  // dataset change → update n_classes max
  document.getElementById('dlnn-dataset')?.addEventListener('change', _onDatasetChange);
  _onDatasetChange();

  // tab switching
  document.querySelectorAll('.dlnn-tab-btn').forEach(btn => {
    btn.addEventListener('click', () => dlnnSwitchTab(btn.dataset.tab));
  });
}

function _onDatasetChange() {
  const ds = document.getElementById('dlnn-dataset')?.value;
  const ncSel = document.getElementById('dlnn-nclasses');
  if (!ncSel) return;
  const showNc = ds === 'spiral' || ds === 'gaussian';
  ncSel.parentElement.style.display = showNc ? '' : 'none';
}

/* ── build config from UI ───────────────────────────────────── */
function _buildCfg() {
  const g = id => document.getElementById(id);
  const n_classes_raw = parseInt(g('dlnn-nclasses')?.value || '3');
  const ds = g('dlnn-dataset')?.value || 'spiral';
  const n_classes = ['spiral','gaussian'].includes(ds) ? n_classes_raw : 2;

  // build full layer_defs: input(2) → hidden layers → output(n_classes)
  const hidden = _dlnnLayers.map(l => ({
    n_in: -1,   // filled server-side (or we compute it below)
    n_out: l.n_out,
    act: l.act,
  }));
  // compute n_in chain
  let prev = 2;
  const layer_defs = hidden.map(l => {
    const ld = { n_in: prev, n_out: l.n_out, act: l.act };
    prev = l.n_out;
    return ld;
  });
  layer_defs.push({ n_in: prev, n_out: n_classes, act: 'linear' });

  return {
    dataset:    ds,
    noise:      parseFloat(g('dlnn-noise')?.value  || '0.1'),
    n_classes:  n_classes,
    n_pts:      parseInt(g('dlnn-npts')?.value     || '400'),
    layers:     layer_defs,
    lr:         parseFloat(g('dlnn-lr')?.value     || '0.001'),
    epochs:     parseInt(g('dlnn-epochs')?.value   || '300'),
    batch_size: parseInt(g('dlnn-batch')?.value    || '32'),
    optimizer:  g('dlnn-opt')?.value               || 'adam',
    wd:         parseFloat(g('dlnn-wd')?.value     || '0.0'),
    loss:       n_classes > 2 ? 'cce' : 'cce',
  };
}

/* ── training ────────────────────────────────────────────────── */
function dlnnStart() {
  if (_dlnnRunning) return;

  const cfg = _buildCfg();
  _dlnnVis.lossChart?.reset();
  _dlnnRunning = true;

  document.getElementById('dlnn-start-btn').disabled = true;
  document.getElementById('dlnn-stop-btn').disabled  = false;
  document.getElementById('dlnn-status').textContent = 'Инициализация...';

  // Use platform URL if inside model workspace, otherwise fallback
  let url;
  if (typeof platformTrainUrl === 'function') {
    url = platformTrainUrl(cfg);
  }
  if (!url) {
    url = `/api/dlnn/train_stream?cfg=${encodeURIComponent(JSON.stringify(cfg))}`;
  }
  _dlnnSrc  = new EventSource(url);

  _dlnnSrc.onmessage = e => {
    const msg = JSON.parse(e.data);
    _handleDlnnMsg(msg);
  };

  _dlnnSrc.onerror = () => {
    _dlnnDone('Ошибка соединения');
  };
}

function dlnnStop() {
  let stopUrl = '/api/dlnn/stop';
  if (typeof platformStopUrl === 'function') {
    stopUrl = platformStopUrl() || stopUrl;
  }
  fetch(stopUrl, { method: 'POST' });
  _dlnnDone('Остановлено');
}

function dlnnReset() {
  dlnnStop();
  _dlnnVis.lossChart?.reset();
  document.getElementById('dlnn-status').textContent = '';
}

function _dlnnDone(msg) {
  if (_dlnnSrc) { _dlnnSrc.close(); _dlnnSrc = null; }
  _dlnnRunning = false;
  document.getElementById('dlnn-start-btn').disabled = false;
  document.getElementById('dlnn-stop-btn').disabled  = true;
  if (msg) document.getElementById('dlnn-status').textContent = msg;
}

/* ── message handler ─────────────────────────────────────────── */
function _handleDlnnMsg(msg) {
  const statusEl = document.getElementById('dlnn-status');
  const epochEl  = document.getElementById('dlnn-epoch-val');
  const lossEl   = document.getElementById('dlnn-loss-val');
  const accEl    = document.getElementById('dlnn-acc-val');
  const vlossEl  = document.getElementById('dlnn-vloss-val');
  const vaccEl   = document.getElementById('dlnn-vacc-val');

  if (msg.type === 'start') {
    statusEl && (statusEl.textContent =
      `Обучение: ${msg.params} параметров · ${msg.n_train}+${msg.n_val} точек`);

  } else if (msg.type === 'epoch') {
    const pct = Math.round((msg.epoch / msg.epochs) * 100);
    statusEl && (statusEl.textContent = `Эпоха ${msg.epoch}/${msg.epochs} (${pct}%)`);
    epochEl && (epochEl.textContent = `${msg.epoch}/${msg.epochs}`);
    lossEl  && (lossEl.textContent  = msg.loss.toFixed(4));
    accEl   && (accEl.textContent   = (msg.acc * 100).toFixed(1) + '%');
    vlossEl && (vlossEl.textContent = msg.val_loss.toFixed(4));
    vaccEl  && (vaccEl.textContent  = (msg.val_acc * 100).toFixed(1) + '%');

    _dlnnVis.boundary?.update(msg.boundary, msg.pts);
    _dlnnVis.network?.update(msg.sample_acts, msg.weights);
    _dlnnVis.lossChart?.push(msg.loss, msg.val_loss, msg.acc, msg.val_acc);
    _dlnnVis.gradBar?.update(msg.grad_norms, msg.weight_norms);
    _dlnnVis.heatmap?.update(msg.weights);

    // progress bar
    const pb = document.getElementById('dlnn-progress');
    if (pb) pb.style.width = pct + '%';

  } else if (msg.type === 'done') {
    statusEl && (statusEl.textContent = `Готово · ${msg.epochs} эпох`);
    _dlnnDone(null);

  } else if (msg.type === 'stopped') {
    _dlnnDone(`Остановлено на эпохе ${msg.epoch}`);

  } else if (msg.type === 'error') {
    _dlnnDone(`Ошибка: ${msg.msg}`);
  }
}

/* ── tab switching ───────────────────────────────────────────── */
function dlnnSwitchTab(name) {
  document.querySelectorAll('.dlnn-tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === name);
  });
  document.querySelectorAll('.dlnn-tab-pane').forEach(p => {
    p.style.display = p.dataset.tab === name ? '' : 'none';
  });
  // lazy resize canvases
  setTimeout(() => {
    if (name === 'boundary') _dlnnVis.boundary?.resize();
    if (name === 'network')  _dlnnVis.network?.resize();
    if (name === 'loss')     _dlnnVis.lossChart?.resize();
  }, 10);
}
