/**
 * ╔══════════════════════════════════════════════════════╗
 * ║   ГЛАВНОЕ ПРИЛОЖЕНИЕ — логика и управление UI        ║
 * ╚══════════════════════════════════════════════════════╝
 */

// ── Глобальные объекты ────────────────────────────────────
let bot       = null;
let vis       = null;
let chart     = null;
let heatmap   = null;
let particles = null;
let isProcessing   = false;
let currentWLayer  = 0;
let trainStopSignal = { stop: false };

// ─────────────────────────────────────────────────────────
// ИНИЦИАЛИЗАЦИЯ
// ─────────────────────────────────────────────────────────

window.addEventListener('DOMContentLoaded', async () => {
  // Запускаем частицы на фоне
  particles = new ParticleBackground('bg-canvas');
  particles.start();

  // Инициализируем визуализатор нейросети
  vis     = new NetworkVisualizer('nn-canvas');
  chart   = new TrainingChart('loss-chart', 'acc-chart');
  heatmap = new WeightHeatmap('weight-canvas');

  // Привязываем события UI
  bindEvents();

  // Пытаемся загрузить обученную модель
  await loadModel();
});

// ── Загрузка модели ───────────────────────────────────────

async function loadModel() {
  setLoadingText('Загрузка нейронной сети...');

  bot = new ChatBot();

  try {
    const info = await bot.loadFromFiles();
    onModelReady(info, 'loaded');
  } catch (err) {
    console.warn('Модель не найдена, обучаем с нуля...', err);
    setLoadingText('Модель не найдена — запускаем обучение в браузере...');
    await trainInBrowser();
  }
}

async function trainInBrowser() {
  trainStopSignal = { stop: false };

  const progressBar  = document.getElementById('train-progress-fill');
  const progressText = document.getElementById('train-progress-text');
  const overlay      = document.getElementById('loading-overlay');

  setLoadingText('ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ');
  overlay.classList.remove('hidden');

  let lastEpoch = 0;
  const info = await bot.trainFromScratch(
    (progress, loss, acc) => {
      if (progressBar)  progressBar.style.width = (progress * 100) + '%';
    },
    (epoch, total, loss, acc) => {
      lastEpoch = epoch;
      if (progressText) {
        progressText.textContent =
          `Epoch ${epoch}/${total}  |  loss: ${loss.toFixed(4)}  |  acc: ${(acc*100).toFixed(1)}%`;
      }
    },
    trainStopSignal
  );

  overlay.classList.add('hidden');
  onModelReady(info, 'trained');
}

function onModelReady(info, source) {
  // Скрываем оверлей
  document.getElementById('loading-overlay').classList.add('hidden');

  // Передаём архитектуру визуализатору
  vis.setModelInfo(bot.getModelInfo());

  // Обновляем статистику в хедере
  animCount('stat-params',  info.params  || 0);
  animCount('stat-vocab',   info.vocabSize || 0);
  animCount('stat-classes', info.classes || 0);
  document.getElementById('stat-acc').textContent = info.accuracy || '—';

  // Рисуем графики обучения
  const mi = bot.getModelInfo();
  if (mi.lossHistory?.length) {
    resizeCharts();
    chart.draw(mi.lossHistory, mi.accHistory);
  }

  // Строим кнопки выбора слоя для весов
  buildWeightButtons();
  loadWeights(0);

  // Приветственное сообщение
  addWelcomeMsg(source, info);
}

function setLoadingText(text) {
  const el = document.getElementById('loading-text');
  if (el) el.textContent = text;
}

// ─────────────────────────────────────────────────────────
// СОБЫТИЯ
// ─────────────────────────────────────────────────────────

function bindEvents() {
  // Отправка сообщения
  document.getElementById('send-btn').addEventListener('click', sendMessage);
  document.getElementById('chat-input').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });

  // Вкладки
  document.querySelectorAll('.tab-btn').forEach(btn =>
    btn.addEventListener('click', () => switchTab(btn.dataset.tab))
  );

  // Примеры запросов
  document.querySelectorAll('.chip').forEach(chip =>
    chip.addEventListener('click', () => {
      document.getElementById('chat-input').value = chip.textContent.trim();
      sendMessage();
    })
  );

  // Кнопки выбора слоя для весов
  document.getElementById('weight-layer-btns').addEventListener('click', e => {
    const btn = e.target.closest('[data-layer]');
    if (!btn) return;
    currentWLayer = +btn.dataset.layer;
    document.querySelectorAll('[data-layer]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    resizeWeightCanvas();
    loadWeights(currentWLayer);
  });

  // Переобучение
  document.getElementById('retrain-btn').addEventListener('click', onRetrain);

  // Resize chart when tab becomes visible
  const resizeObs = new ResizeObserver(() => {
    if (document.getElementById('tab-chart').classList.contains('active')) {
      resizeCharts();
      const mi = bot?.getModelInfo();
      if (mi?.lossHistory?.length) chart.draw(mi.lossHistory, mi.accHistory);
    }
  });
  resizeObs.observe(document.getElementById('bottom-panel'));
}

// ─────────────────────────────────────────────────────────
// ОТПРАВКА СООБЩЕНИЯ
// ─────────────────────────────────────────────────────────

async function sendMessage() {
  const input = document.getElementById('chat-input');
  const text  = input.value.trim();
  if (!text || isProcessing || !bot?.ready) return;

  isProcessing = true;
  input.value  = '';
  document.getElementById('send-btn').disabled = true;

  addMsg('user', text);

  const loadId = addMsg('bot', '⠿ Обрабатываю сигнал через нейроны...', { loading: true });

  // Сбрасываем визуализацию
  vis.reset();
  showProcessingBar(true);

  // Небольшая задержка чтобы увидеть сброс
  await delay(50);

  const result = bot.predict(text);
  removeMsg(loadId);
  showProcessingBar(false);

  if (!result) {
    addMsg('bot', '❌ Модель не готова.');
  } else {
    addBotMsg(result);
    vis.animateForwardPass(result.layers, result.matches, () => {
      updateLayersTab(result.layers);
    });
    updateStepsTab(result.steps);
    updateLayersTab(result.layers);
    updateConfTab(result.allConf, result.intent);
    switchTab('steps');
  }

  isProcessing = false;
  document.getElementById('send-btn').disabled = false;
  input.focus();
}

// ─────────────────────────────────────────────────────────
// СООБЩЕНИЯ ЧАТА
// ─────────────────────────────────────────────────────────

let msgId = 0;

function addMsg(role, text, opts = {}) {
  const id  = `m${++msgId}`;
  const box = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.id = id;
  div.className = `msg msg-${role}${opts.loading ? ' loading' : ''}`;
  div.textContent = text;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return id;
}

function addBotMsg(data) {
  const box = document.getElementById('chat-messages');
  const pct = (data.confidence * 100).toFixed(1);
  const cls = data.confidence > 0.7 ? 'cf-high' : data.confidence > 0.4 ? 'cf-mid' : 'cf-low';

  const div = document.createElement('div');
  div.id = `m${++msgId}`;
  div.className = 'msg msg-bot';

  const txt = document.createElement('div');
  txt.className = 'msg-text';
  div.appendChild(txt);

  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  meta.innerHTML = `
    <span class="cf-badge ${cls}">${pct}%</span>
    <span class="msg-intent">→ ${esc(data.intent)}</span>
    <span class="msg-tokens">${data.tokens?.length ?? 0} токенов</span>
  `;
  div.appendChild(meta);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;

  // Эффект печатания
  typewrite(txt, data.response, 18);
}

function removeMsg(id) { document.getElementById(id)?.remove(); }

function addWelcomeMsg(source, info) {
  const box = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.className = 'msg msg-bot welcome';
  div.innerHTML = `
    <div class="welcome-title">🧠 Нейронная сеть готова к работе</div>
    <div class="welcome-info">
      ${source === 'loaded' ? 'Модель загружена из Python-файлов.' : 'Модель обучена прямо в браузере!'}<br>
      <strong>${info.params?.toLocaleString()}</strong> параметров ·
      <strong>${info.vocabSize}</strong> слов в словаре ·
      <strong>${info.classes}</strong> классов намерений<br>
      Точность: <strong style="color:var(--green)">${info.accuracy}</strong>
    </div>
    <div class="welcome-hint">Задай вопрос и наблюдай как сигнал проходит через нейроны →</div>
  `;
  box.appendChild(div);
}

function typewrite(el, text, speed = 20) {
  let i = 0;
  const tick = () => {
    el.textContent += text[i++];
    if (i < text.length) setTimeout(tick, speed);
  };
  tick();
}

// ─────────────────────────────────────────────────────────
// ВКЛАДКИ
// ─────────────────────────────────────────────────────────

function switchTab(name) {
  document.querySelectorAll('.tab-btn').forEach(b =>
    b.classList.toggle('active', b.dataset.tab === name));
  document.querySelectorAll('.tab-pane').forEach(p =>
    p.classList.toggle('active', p.id === 'tab-' + name));

  if (name === 'chart') {
    resizeCharts();
    const mi = bot?.getModelInfo();
    if (mi?.lossHistory?.length) chart.draw(mi.lossHistory, mi.accHistory);
  }
  if (name === 'weights') {
    resizeWeightCanvas();
    loadWeights(currentWLayer);
  }
}

// ─────────────────────────────────────────────────────────
// ВКЛАДКА: ШАГИ
// ─────────────────────────────────────────────────────────

function updateStepsTab(steps) {
  if (!steps) return;
  const c = document.getElementById('tab-steps');
  c.innerHTML = '';
  steps.forEach((s, i) => {
    const card = document.createElement('div');
    card.className = 'step-card';
    card.innerHTML = `
      <div class="sc-num">ШАГ ${s.step}</div>
      <div class="sc-title">${s.icon} ${esc(s.title)}</div>
      <div class="sc-desc">${esc(s.desc)}</div>
      <div class="sc-detail">${esc(s.detail || '')}</div>
    `;
    c.appendChild(card);
    setTimeout(() => card.classList.add('active'), i * 150);
  });
}

// ─────────────────────────────────────────────────────────
// ВКЛАДКА: СЛОИ
// ─────────────────────────────────────────────────────────

function updateLayersTab(layers) {
  if (!layers) return;
  const c = document.getElementById('tab-layers');
  c.innerHTML = '';
  layers.forEach(layer => {
    const vals    = layer.values || [];
    const maxV    = Math.max(...vals.map(Math.abs), 0.001);
    const active  = vals.filter(v => v > 0.01).length;
    const mean    = vals.length ? (vals.reduce((a,b)=>a+b,0)/vals.length).toFixed(3) : '—';
    const maxVal  = vals.length ? Math.max(...vals).toFixed(3) : '—';
    const barCnt  = Math.min(vals.length, 36);

    let bars = '';
    for (let j = 0; j < barCnt; j++) {
      const v = vals[j] ?? 0;
      const h = Math.min(Math.abs(v) / maxV * 100, 100).toFixed(0);
      const col = v > 0 ? '#00ff88' : '#ff4444';
      bars += `<div class="mini-bar"><div class="mini-fill" style="height:${h}%;background:${col}"></div></div>`;
    }

    const card = document.createElement('div');
    card.className = 'layer-card';
    card.innerHTML = `
      <div class="lc-title">${esc(layer.name || '')}</div>
      <div class="lc-act">${(layer.activation||'').toUpperCase()} · ${layer.n_neurons} нейронов</div>
      <div class="mini-bars">${bars}</div>
      <div class="lc-stats">
        <span>активных <b>${active}/${vals.length}</b></span>
        <span>среднее <b>${mean}</b></span>
        <span>макс <b>${maxVal}</b></span>
      </div>
    `;
    c.appendChild(card);
  });
}

// ─────────────────────────────────────────────────────────
// ВКЛАДКА: УВЕРЕННОСТЬ
// ─────────────────────────────────────────────────────────

function updateConfTab(allConf, topTag) {
  if (!allConf) return;
  const c = document.getElementById('tab-confidence');
  c.innerHTML = '';
  const sorted = Object.entries(allConf).sort((a,b) => b[1]-a[1]);
  const maxV   = sorted[0][1] || 1;

  sorted.forEach(([tag, val]) => {
    const isTop = tag === topTag;
    const pct   = (val / maxV * 100).toFixed(1);
    const row   = document.createElement('div');
    row.className = 'conf-row' + (isTop ? ' top' : '');
    row.innerHTML = `
      <div class="conf-tag">${isTop ? '▶ ' : ''}${esc(tag)}</div>
      <div class="conf-bar-wrap">
        <div class="conf-bar" style="width:0%" data-w="${pct}%"></div>
      </div>
      <div class="conf-val">${(val*100).toFixed(2)}%</div>
    `;
    c.appendChild(row);
    requestAnimationFrame(() => {
      row.querySelector('.conf-bar').style.width = pct + '%';
    });
  });
}

// ─────────────────────────────────────────────────────────
// ВКЛАДКА: ВЕСА
// ─────────────────────────────────────────────────────────

function buildWeightButtons() {
  const info = bot?.getModelInfo();
  if (!info) return;
  const c = document.getElementById('weight-layer-btns');
  c.innerHTML = '';
  info.architecture.forEach((l, i) => {
    const btn = document.createElement('button');
    btn.className = 'wl-btn' + (i === 0 ? ' active' : '');
    btn.dataset.layer = i;
    btn.textContent = l.name;
    c.appendChild(btn);
  });
}

function loadWeights(idx) {
  if (!bot) return;
  const data = bot.getWeightsForLayer(idx);
  if (!data) return;

  resizeWeightCanvas();
  heatmap.draw(data.weightsNorm, data.shape);

  document.getElementById('ws-shape').textContent =
    `${data.name}: ${data.shape[0]}×${data.shape[1]} = ${data.shape[0]*data.shape[1]} весов`;
  document.getElementById('ws-min').textContent  = data.stats.min;
  document.getElementById('ws-max').textContent  = data.stats.max;
  document.getElementById('ws-mean').textContent = data.stats.mean;
  document.getElementById('ws-std').textContent  = data.stats.std;
}

function resizeWeightCanvas() {
  const wrap   = document.getElementById('wc-wrap');
  const canvas = document.getElementById('weight-canvas');
  if (!wrap || !canvas) return;
  const r = wrap.getBoundingClientRect();
  canvas.width  = Math.max(r.width - 4, 200);
  canvas.height = 160;
}

// ─────────────────────────────────────────────────────────
// ПЕРЕОБУЧЕНИЕ
// ─────────────────────────────────────────────────────────

async function onRetrain() {
  if (!confirm('Переобучить нейросеть с нуля в браузере? (~10-20 сек)')) return;

  trainStopSignal = { stop: false };
  document.getElementById('loading-overlay').classList.remove('hidden');
  setLoadingText('ПЕРЕОБУЧЕНИЕ НЕЙРОСЕТИ');
  vis.reset();

  bot = new ChatBot();
  await trainInBrowser();
}

// ─────────────────────────────────────────────────────────
// УТИЛИТЫ
// ─────────────────────────────────────────────────────────

function showProcessingBar(show) {
  document.getElementById('proc-bar').classList.toggle('running', show);
}

function resizeCharts() {
  const pane = document.getElementById('tab-chart');
  const h    = pane.clientHeight - 40;
  [['loss-chart', 'chart-loss-wrap'], ['acc-chart', 'chart-acc-wrap']].forEach(([cid, wid]) => {
    const canvas = document.getElementById(cid);
    const wrap   = document.getElementById(wid);
    if (canvas && wrap) {
      canvas.width  = wrap.clientWidth - 4;
      canvas.height = Math.max(h, 80);
    }
  });
}

function animCount(id, target) {
  const el  = document.getElementById(id);
  if (!el) return;
  const dur = 1200, steps = 40;
  let step  = 0;
  const timer = setInterval(() => {
    step++;
    const t = step / steps;
    const ease = 1 - Math.pow(1 - t, 3);
    el.textContent = Math.round(target * ease).toLocaleString();
    if (step >= steps) { el.textContent = target.toLocaleString(); clearInterval(timer); }
  }, dur / steps);
}

function delay(ms) { return new Promise(r => setTimeout(r, ms)); }

function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// Глобально для HTML
window.switchTab  = switchTab;
window.sendMessage = sendMessage;
window.onRetrain  = onRetrain;
