/**
 * ╔══════════════════════════════════════════════════════╗
 * ║   ГЛАВНОЕ ПРИЛОЖЕНИЕ — Логика интерфейса             ║
 * ╚══════════════════════════════════════════════════════╝
 */

// ── Globals ───────────────────────────────────────────────
let vis = null;            // NetworkVisualizer
let chart = null;          // TrainingChart
let heatmap = null;        // WeightHeatmap
let modelInfo = null;
let currentWeightLayer = 0;
let isProcessing = false;

const API = 'http://localhost:5000/api';

// ── Init ──────────────────────────────────────────────────

window.addEventListener('DOMContentLoaded', async () => {
  vis    = new NetworkVisualizer('nn-canvas');
  chart  = new TrainingChart('loss-chart', 'acc-chart');
  heatmap = new WeightHeatmap('weight-canvas');

  await loadModelInfo();
  bindEvents();
  showTab('steps');
  hideLoading();
  addWelcomeMessage();
});

// ── Loading overlay ───────────────────────────────────────

function hideLoading() {
  document.getElementById('loading-overlay').classList.add('hidden');
}

function showLoading(text) {
  const overlay = document.getElementById('loading-overlay');
  overlay.querySelector('.loading-text').textContent = text || 'ИНИЦИАЛИЗАЦИЯ';
  overlay.classList.remove('hidden');
}

// ── Load model info from server ────────────────────────────

async function loadModelInfo() {
  try {
    const resp = await fetch(`${API}/model-info`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    modelInfo = await resp.json();

    // Update header stats
    document.getElementById('stat-params').textContent =
      modelInfo.total_params?.toLocaleString() || '—';
    document.getElementById('stat-vocab').textContent =
      modelInfo.vocab_size || '—';
    document.getElementById('stat-classes').textContent =
      modelInfo.n_classes || '—';
    document.getElementById('stat-acc').textContent =
      modelInfo.acc_history?.length
        ? (modelInfo.acc_history[modelInfo.acc_history.length - 1] * 100).toFixed(1) + '%'
        : '—';

    vis.setModelInfo(modelInfo);
    buildWeightLayerButtons();

    // Draw training charts
    if (modelInfo.loss_history && chart) {
      chart.draw(modelInfo.loss_history, modelInfo.acc_history);
    }

    console.log('✓ Модель загружена:', modelInfo);
  } catch (err) {
    console.error('Ошибка загрузки модели:', err);
    document.getElementById('stat-params').textContent = 'ERR';
    showServerError();
  }
}

function showServerError() {
  addSystemMessage('⚠️ Сервер недоступен. Запусти: python server.py');
}

// ── Events ────────────────────────────────────────────────

function bindEvents() {
  // Отправка сообщения
  document.getElementById('send-btn').addEventListener('click', sendMessage);
  document.getElementById('chat-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  // Табы
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => showTab(btn.dataset.tab));
  });

  // Примеры запросов
  document.querySelectorAll('.example-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      const input = document.getElementById('chat-input');
      input.value = chip.textContent;
      input.focus();
      sendMessage();
    });
  });

  // Кнопки выбора слоя для весов
  document.getElementById('weight-layer-btns').addEventListener('click', (e) => {
    const btn = e.target.closest('.layer-sel-btn');
    if (!btn) return;
    currentWeightLayer = parseInt(btn.dataset.layer);
    document.querySelectorAll('.layer-sel-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    loadWeights(currentWeightLayer);
  });

  // Ресайз весового canvas
  const observer = new ResizeObserver(() => {
    if (document.querySelector('#tab-weights').classList.contains('active')) {
      resizeWeightCanvas();
      loadWeights(currentWeightLayer);
    }
  });
  const weightWrap = document.getElementById('weight-canvas-wrap');
  if (weightWrap) observer.observe(weightWrap);
}

// ── Send message ──────────────────────────────────────────

async function sendMessage() {
  const input = document.getElementById('chat-input');
  const text = input.value.trim();
  if (!text || isProcessing) return;

  isProcessing = true;
  input.value = '';
  document.getElementById('send-btn').disabled = true;

  // Добавляем сообщение пользователя
  addMessage('user', text);

  // Показываем "думаем..."
  const loadingId = addMessage('bot', '⠿ Обрабатываю через нейроны...', { loading: true });

  // Активируем полосу прогресса
  const progBar = document.getElementById('processing-bar');
  progBar.classList.add('active');

  // Сбрасываем визуализацию
  vis.reset();

  try {
    const resp = await fetch(`${API}/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });

    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();

    // Убираем loading
    removeMessage(loadingId);
    progBar.classList.remove('active');

    // Добавляем ответ
    addBotResponse(data);

    // Анимируем нейросеть
    animateNetwork(data);

    // Обновляем панели
    updateStepsTab(data.steps);
    updateLayersTab(data.layers);
    updateConfidenceTab(data.all_confidences, data.intent);

  } catch (err) {
    removeMessage(loadingId);
    progBar.classList.remove('active');
    addMessage('bot', `❌ Ошибка: ${err.message}. Проверь, что сервер запущен.`);
    console.error(err);
  }

  isProcessing = false;
  document.getElementById('send-btn').disabled = false;
  input.focus();
}

// ── Messages ──────────────────────────────────────────────

let msgIdCounter = 0;

function addMessage(role, text, opts = {}) {
  const id = `msg-${++msgIdCounter}`;
  const container = document.getElementById('chat-messages');

  const div = document.createElement('div');
  div.id = id;
  div.className = `msg msg-${role}${opts.loading ? ' loading' : ''}`;
  div.textContent = text;

  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
  return id;
}

function addBotResponse(data) {
  const container = document.getElementById('chat-messages');
  const id = `msg-${++msgIdCounter}`;

  const confPct = (data.confidence * 100).toFixed(1);
  const confClass = data.confidence > 0.7 ? 'conf-high' : data.confidence > 0.4 ? 'conf-mid' : 'conf-low';

  const div = document.createElement('div');
  div.id = id;
  div.className = 'msg msg-bot';

  div.innerHTML = `
    <div>${escHtml(data.response)}</div>
    <div class="msg-meta">
      <span class="confidence-badge ${confClass}">${confPct}%</span>
      <span>→ ${escHtml(data.intent)}</span>
      <span style="color:#3a3a6a">| ${data.tokens?.length || 0} токенов</span>
    </div>
  `;

  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
  return id;
}

function removeMessage(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

function addWelcomeMessage() {
  const container = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.className = 'msg msg-bot';
  div.innerHTML = `
    <div>🧠 Нейросеть инициализирована и готова к работе!</div>
    <div style="margin-top:8px;color:#6060a0;font-size:11px">
      Задай вопрос — и наблюдай как сигнал распространяется<br>
      через слои нейронов в визуализации слева.
    </div>
  `;
  container.appendChild(div);
}

function addSystemMessage(text) {
  const container = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.className = 'msg';
  div.style.cssText = 'background:#1a0505;border-color:#440000;color:#ff8866;align-self:center;font-size:11px';
  div.textContent = text;
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
}

function escHtml(str) {
  return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// ── Animate network ───────────────────────────────────────

function animateNetwork(data) {
  if (!vis || !data.layers) return;

  // Обновляем лейблы входных слов
  vis.setActivations(data.layers, data.input_matches);

  // Запускаем анимацию волны через слои
  vis.animateForwardPass(data.layers, data.input_matches, () => {
    // После завершения анимации обновляем детальные данные
    updateLayersTab(data.layers);
  });
}

// ── Tabs ──────────────────────────────────────────────────

function showTab(name) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.toggle('active', c.id === `tab-${name}`));

  if (name === 'chart') {
    resizeCharts();
    if (modelInfo) chart.draw(modelInfo.loss_history, modelInfo.acc_history);
  }
  if (name === 'weights') {
    resizeWeightCanvas();
    loadWeights(currentWeightLayer);
  }
}

// ── Steps tab ─────────────────────────────────────────────

function updateStepsTab(steps) {
  if (!steps) return;
  const container = document.getElementById('tab-steps');
  container.innerHTML = '';

  steps.forEach((step, i) => {
    const card = document.createElement('div');
    card.className = 'step-card';

    card.innerHTML = `
      <div class="step-num">ШАГ ${step.step}</div>
      <div class="step-title">${step.icon || '⚡'} ${escHtml(step.title)}</div>
      <div class="step-desc">${escHtml(step.description)}</div>
      <div class="step-detail">${escHtml(step.details || '')}</div>
    `;

    container.appendChild(card);

    // Последовательная подсветка
    setTimeout(() => card.classList.add('active'), i * 200);
  });
}

// ── Layers tab ────────────────────────────────────────────

function updateLayersTab(layers) {
  if (!layers) return;
  const container = document.getElementById('tab-layers');
  container.innerHTML = '';

  layers.forEach((layer, i) => {
    const card = document.createElement('div');
    card.className = 'layer-card';

    const vals = layer.values || [];
    const maxVal = Math.max(...vals.map(Math.abs), 0.001);
    const activePct = vals.filter(v => v > 0.01).length;

    // Мини-бары для первых N нейронов
    const barCount = Math.min(vals.length, 32);
    let barsHtml = '<div class="mini-bars">';
    for (let j = 0; j < barCount; j++) {
      const v = vals[j] || 0;
      const h = Math.min(Math.abs(v) / maxVal * 100, 100).toFixed(0);
      const col = v > 0 ? '#00ff88' : '#ff4444';
      barsHtml += `<div class="mini-bar"><div class="mini-bar-fill" style="height:${h}%;background:${col}"></div></div>`;
    }
    barsHtml += '</div>';

    const actName = layer.activation || 'none';
    const meanAct = vals.length ? (vals.reduce((a,b)=>a+b,0)/vals.length).toFixed(3) : '—';
    const maxAct  = vals.length ? Math.max(...vals).toFixed(3) : '—';

    card.innerHTML = `
      <div class="layer-card-title">${escHtml(layer.name || `Layer ${i}`)}</div>
      <div class="layer-act-label">${actName.toUpperCase()} | ${layer.n_neurons} нейронов</div>
      ${barsHtml}
      <div class="layer-stats">
        <div class="layer-stat-row">активных <span>${activePct}/${vals.length}</span></div>
        <div class="layer-stat-row">среднее <span>${meanAct}</span></div>
        <div class="layer-stat-row">максимум <span>${maxAct}</span></div>
      </div>
    `;

    container.appendChild(card);
  });
}

// ── Confidence tab ────────────────────────────────────────

function updateConfidenceTab(allConf, topIntent) {
  if (!allConf) return;
  const container = document.getElementById('tab-confidence');
  container.innerHTML = '';

  // Сортируем по убыванию
  const sorted = Object.entries(allConf).sort((a, b) => b[1] - a[1]);
  const maxConf = sorted[0][1] || 1;

  sorted.forEach(([tag, val]) => {
    const isTop = tag === topIntent;
    const row = document.createElement('div');
    row.className = `conf-row${isTop ? ' top-intent' : ''}`;

    const pct = (val / maxConf * 100).toFixed(1);
    const displayVal = (val * 100).toFixed(2) + '%';

    row.innerHTML = `
      <div class="conf-tag">${isTop ? '▶ ' : ''}${escHtml(tag)}</div>
      <div class="conf-bar-wrap">
        <div class="conf-bar" style="width:0%" data-target="${pct}%"></div>
      </div>
      <div class="conf-val">${displayVal}</div>
    `;

    container.appendChild(row);

    // Анимируем ширину
    requestAnimationFrame(() => {
      const bar = row.querySelector('.conf-bar');
      if (bar) bar.style.width = bar.dataset.target;
    });
  });
}

// ── Weights ───────────────────────────────────────────────

function buildWeightLayerButtons() {
  if (!modelInfo) return;
  const container = document.getElementById('weight-layer-btns');
  container.innerHTML = '';

  modelInfo.architecture.forEach((layer, i) => {
    const btn = document.createElement('button');
    btn.className = `layer-sel-btn${i === 0 ? ' active' : ''}`;
    btn.dataset.layer = i;
    btn.textContent = layer.name;
    container.appendChild(btn);
  });

  // Статистика первого слоя
  loadWeights(0);
}

async function loadWeights(layerIdx) {
  try {
    const resp = await fetch(`${API}/weights/${layerIdx}`);
    if (!resp.ok) return;
    const data = await resp.json();

    // Рисуем тепловую карту
    resizeWeightCanvas();
    heatmap.draw(data.weights_norm, data.shape, data.stats);

    // Обновляем статистику
    const stats = data.stats || {};
    document.getElementById('wstat-min').textContent = stats.min?.toFixed(3) || '—';
    document.getElementById('wstat-max').textContent = stats.max?.toFixed(3) || '—';
    document.getElementById('wstat-mean').textContent = stats.mean?.toFixed(3) || '—';
    document.getElementById('wstat-std').textContent = stats.std?.toFixed(3) || '—';
    document.getElementById('weight-shape').textContent =
      `${data.name}: ${data.shape?.[0]}×${data.shape?.[1]} = ${data.shape?.[0]*data.shape?.[1]} весов`;

  } catch (err) {
    console.error('Ошибка загрузки весов:', err);
  }
}

function resizeWeightCanvas() {
  const wrap = document.getElementById('weight-canvas-wrap');
  const canvas = document.getElementById('weight-canvas');
  if (!wrap || !canvas) return;
  const rect = wrap.getBoundingClientRect();
  canvas.width = Math.max(rect.width - 4, 200);
  canvas.height = Math.max(150, 170);
}

function resizeCharts() {
  const lc = document.getElementById('loss-chart');
  const ac = document.getElementById('acc-chart');
  const wrap = document.getElementById('tab-chart');
  if (!wrap) return;
  const h = wrap.clientHeight - 30;
  [lc, ac].forEach(c => {
    if (c) {
      c.width  = c.parentElement?.clientWidth || 300;
      c.height = Math.max(h, 80);
    }
  });
}

// ── Retrain ───────────────────────────────────────────────

async function retrain() {
  if (!confirm('Переобучить нейросеть? Это займёт ~30 секунд.')) return;

  showLoading('ОБУЧЕНИЕ НЕЙРОСЕТИ...');
  const btn = document.getElementById('retrain-btn');
  if (btn) btn.disabled = true;

  try {
    const resp = await fetch(`${API}/retrain`, { method: 'POST' });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    await loadModelInfo();
    addSystemMessage('✓ Нейросеть переобучена!');
  } catch (err) {
    addSystemMessage(`❌ Ошибка переобучения: ${err.message}`);
  }

  hideLoading();
  if (btn) btn.disabled = false;
}

// ── Global API for HTML ───────────────────────────────────

window.sendMessage = sendMessage;
window.showTab = showTab;
window.retrain = retrain;
