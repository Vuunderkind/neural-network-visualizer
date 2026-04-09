/* ============================================================
   platform.js — Multi-user AI platform controller
   Handles: auth, dashboard, model CRUD, community
   ============================================================ */

const API = '/api';

// ── Global state ──────────────────────────────────────────────
let _plUser        = null;   // logged-in user
let _plModels      = [];     // user's models list
let _plCurrentMid  = null;   // model ID open in workspace
let _plInited      = false;

// ── Bootstrap ─────────────────────────────────────────────────
async function platformInit() {
  if (_plInited) return;
  _plInited = true;
  try {
    const res  = await apiFetch('/auth/me');
    if (res.logged_in) {
      _plUser = res.user;
      showScreen('dashboard');
    } else {
      showScreen('auth');
    }
  } catch {
    showScreen('auth');
  }
}

// ── Screen switching ──────────────────────────────────────────
function showScreen(name) {
  // all root screens
  ['auth-screen', 'dashboard-screen', 'workspace-screen',
   'community-screen', 'app', 'gpt-mode', 'dlnn-mode'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.display = 'none';
  });

  // header: show only in non-auth screens
  const hdr = document.getElementById('header');
  if (hdr) hdr.style.display = name === 'auth' ? 'none' : '';

  // update header user info
  _updateHeaderUser();

  if (name === 'auth') {
    document.getElementById('auth-screen').style.display = '';
    document.getElementById('auth-error').textContent   = '';

  } else if (name === 'dashboard') {
    document.getElementById('dashboard-screen').style.display = '';
    document.getElementById('mode-toggle-wrap').style.display = 'none';
    document.getElementById('mlp-stats').style.display        = 'none';
    document.getElementById('gpt-stats-hd').style.display     = 'none';
    document.getElementById('dlnn-stats-hd').style.display    = 'none';
    loadUserModels();

  } else if (name === 'workspace') {
    document.getElementById('workspace-screen').style.display = '';
    document.getElementById('mode-toggle-wrap').style.display = 'none';
    document.getElementById('dlnn-stats-hd').style.display    = '';
    document.getElementById('mlp-stats').style.display        = 'none';
    document.getElementById('gpt-stats-hd').style.display     = 'none';
    // lazy-init DLNN visualizations
    if (typeof initDLNN === 'function') initDLNN();

  } else if (name === 'community') {
    document.getElementById('community-screen').style.display = '';
    document.getElementById('mode-toggle-wrap').style.display = 'none';
    loadCommunity();

  } else if (name === 'mlp') {
    document.getElementById('app').style.display             = '';
    document.getElementById('mode-toggle-wrap').style.display = '';
    document.getElementById('mlp-stats').style.display       = '';

  } else if (name === 'gpt') {
    document.getElementById('gpt-mode').style.display        = 'flex';
    document.getElementById('mode-toggle-wrap').style.display = '';
    document.getElementById('gpt-stats-hd').style.display    = '';
    if (!window._gptLoaded && typeof initGPT === 'function') initGPT();
  }
}

function _updateHeaderUser() {
  const el = document.getElementById('hd-user-info');
  if (!el) return;
  if (_plUser) {
    el.innerHTML = `
      <div class="hd-user">
        <div class="hd-avatar" style="border-color:${_plUser.color||'#00ff88'}">
          ${(_plUser.username||'?')[0].toUpperCase()}
        </div>
        <span class="hd-username">${_plUser.username}</span>
      </div>
      <button class="hd-logout-btn" onclick="platformLogout()">Выйти</button>
    `;
  } else {
    el.innerHTML = '';
  }
}

// ── Auth ───────────────────────────────────────────────────────
function authSwitchTab(tab) {
  document.getElementById('auth-login-form').style.display  = tab === 'login'    ? '' : 'none';
  document.getElementById('auth-reg-form').style.display    = tab === 'register' ? '' : 'none';
  document.querySelectorAll('.auth-tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === tab);
  });
  document.getElementById('auth-error').textContent = '';
}

async function authLogin() {
  const un = document.getElementById('login-username').value.trim();
  const pw = document.getElementById('login-password').value;
  const res = await apiFetch('/auth/login', 'POST', {username: un, password: pw});
  if (res.ok) {
    _plUser = res.user;
    showScreen('dashboard');
  } else {
    document.getElementById('auth-error').textContent = res.error || 'Ошибка';
  }
}

async function authRegister() {
  const un = document.getElementById('reg-username').value.trim();
  const pw = document.getElementById('reg-password').value;
  const res = await apiFetch('/auth/register', 'POST', {username: un, password: pw});
  if (res.ok) {
    _plUser = res.user;
    showScreen('dashboard');
  } else {
    document.getElementById('auth-error').textContent = res.error || 'Ошибка';
  }
}

async function platformLogout() {
  await apiFetch('/auth/logout', 'POST');
  _plUser = null;
  _plModels = [];
  _plCurrentMid = null;
  showScreen('auth');
}

// ── Dashboard ──────────────────────────────────────────────────
async function loadUserModels() {
  _plModels = await apiFetch('/models');
  renderDashboard();
}

function renderDashboard() {
  const el = document.getElementById('dash-model-grid');
  if (!el) return;

  if (_plModels.length === 0) {
    el.innerHTML = `
      <div class="dash-empty">
        <div class="dash-empty-icon">🧠</div>
        <p>У тебя пока нет моделей</p>
        <p class="dash-empty-sub">Нажми «+ Создать модель» чтобы начать</p>
      </div>
    `;
    return;
  }

  el.innerHTML = _plModels.map(m => `
    <div class="model-card" id="mc-${m.id}">
      <div class="mc-glow" style="background:${statusColor(m.status)}"></div>
      <div class="mc-top">
        <div class="mc-name">${escHtml(m.name)}</div>
        <div class="mc-badge mc-badge--${m.status}">${statusLabel(m.status)}</div>
      </div>
      <div class="mc-desc">${escHtml(m.description || '')}</div>
      <div class="mc-stats-row">
        <div class="mc-stat"><div class="mc-sl">Датасет</div><div class="mc-sv">${m.dataset}</div></div>
        <div class="mc-stat"><div class="mc-sl">Параметры</div><div class="mc-sv">${m.params_count}</div></div>
        <div class="mc-stat"><div class="mc-sl">Эпохи</div><div class="mc-sv">${m.epochs_done}</div></div>
        <div class="mc-stat"><div class="mc-sl">Val Acc</div>
          <div class="mc-sv ${m.best_val_acc > 0.8 ? 'mc-good' : m.best_val_acc > 0.5 ? 'mc-ok' : ''}">
            ${(m.best_val_acc * 100).toFixed(1)}%
          </div>
        </div>
      </div>
      <div class="mc-actions">
        <button class="mc-btn mc-btn--open" onclick="openWorkspace(${m.id})">▶ Открыть</button>
        <button class="mc-btn mc-btn--pub ${m.is_public ? 'active' : ''}"
                onclick="togglePublicModel(${m.id})" title="${m.is_public ? 'Публичная' : 'Приватная'}">
          ${m.is_public ? '🌐' : '🔒'}
        </button>
        <button class="mc-btn mc-btn--del" onclick="deleteModelConfirm(${m.id})" title="Удалить">✕</button>
      </div>
    </div>
  `).join('');
}

function statusLabel(s) {
  return {idle:'● Готова', training:'⟳ Обучается', done:'✓ Обучена', error:'✗ Ошибка'}[s] || s;
}
function statusColor(s) {
  return {idle:'#3060a0', training:'#ff8800', done:'#00cc66', error:'#cc2244'}[s] || '#333';
}
function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// ── New model dialog ───────────────────────────────────────────
function showNewModelDialog() {
  document.getElementById('new-model-dialog').style.display = '';
  document.getElementById('new-model-name').value = '';
  document.getElementById('new-model-desc').value = '';
  document.getElementById('new-model-name').focus();
}

function hideNewModelDialog() {
  document.getElementById('new-model-dialog').style.display = 'none';
}

async function createAndOpenModel() {
  const name = document.getElementById('new-model-name').value.trim() || 'Моя нейросеть';
  const desc = document.getElementById('new-model-desc').value.trim();

  // Default architecture
  const arch = [
    {n_in:2, n_out:16, act:'relu'},
    {n_in:16, n_out:16, act:'relu'},
    {n_in:16, n_out:3, act:'linear'},
  ];
  const res = await apiFetch('/models', 'POST', {
    name, description: desc,
    architecture: arch, dataset: 'spiral', n_classes: 3,
    train_cfg: {lr: 0.003, epochs: 300, batch_size: 32, optimizer: 'adam', wd: 0, noise: 0.1, n_pts: 400},
  });
  hideNewModelDialog();
  if (res.id) openWorkspace(res.id);
}

// ── Open workspace ─────────────────────────────────────────────
async function openWorkspace(mid) {
  const m = await apiFetch(`/models/${mid}`);
  if (m.error) return;

  _plCurrentMid = mid;

  // Load config into DLNN UI
  const arch = JSON.parse(m.architecture || '[]');
  const tcfg = JSON.parse(m.train_cfg    || '{}');

  // Update workspace title
  const titleEl = document.getElementById('ws-model-name');
  if (titleEl) titleEl.textContent = m.name;

  // Populate DLNN controls from saved config
  _loadConfigIntoDLNN(m, arch, tcfg);

  showScreen('workspace');
}

function _loadConfigIntoDLNN(m, arch, tcfg) {
  // Dataset
  const dsEl = document.getElementById('dlnn-dataset');
  if (dsEl) dsEl.value = m.dataset;

  // Architecture: rebuild _dlnnLayers from arch (all except last output layer)
  if (typeof _dlnnLayers !== 'undefined' && arch.length > 1) {
    _dlnnLayers = arch.slice(0, -1).map(l => ({n_out: l.n_out, act: l.act}));
    if (typeof _renderLayerList === 'function') _renderLayerList();
  }

  // Training params
  const set = (id, val) => { const el = document.getElementById(id); if (el) el.value = val; };
  if (tcfg.lr)         set('dlnn-lr', tcfg.lr);
  if (tcfg.optimizer)  set('dlnn-opt', tcfg.optimizer);
  if (tcfg.epochs)     set('dlnn-epochs', tcfg.epochs);
  if (tcfg.batch_size) set('dlnn-batch', tcfg.batch_size);
  if (tcfg.wd !== undefined) set('dlnn-wd', tcfg.wd);
  if (tcfg.noise !== undefined) set('dlnn-noise', tcfg.noise);
  if (tcfg.n_pts)      set('dlnn-npts', tcfg.n_pts);
  if (m.n_classes)     set('dlnn-nclasses', m.n_classes);
  if (typeof _bindSliderLabels === 'function') _bindSliderLabels();
}

function backToDashboard() {
  // Stop any running training
  if (_plCurrentMid && typeof dlnnStop === 'function') dlnnStop();
  _plCurrentMid = null;
  showScreen('dashboard');
  loadUserModels(); // refresh stats
}

// ── Save model config before training ─────────────────────────
async function _saveCurrentConfig(cfg) {
  if (!_plCurrentMid) return;
  const m = await apiFetch(`/models/${_plCurrentMid}`);
  if (m.error) return;
  await apiFetch(`/models/${_plCurrentMid}`, 'PUT', {
    name: m.name, description: m.description,
    architecture: cfg.layers, dataset: cfg.dataset,
    n_classes: cfg.n_classes, train_cfg: cfg,
  });
}

// ── Override dlnnStart to use platform API ─────────────────────
// Called by dlnn_app.js via _getTrainUrl() hook
function platformTrainUrl(cfg) {
  if (!_plCurrentMid) return null;
  _saveCurrentConfig(cfg); // fire-and-forget
  return `/api/models/${_plCurrentMid}/train?cfg=${encodeURIComponent(JSON.stringify(cfg))}`;
}

function platformStopUrl() {
  if (!_plCurrentMid) return null;
  return `/api/models/${_plCurrentMid}/stop`;
}

// ── Delete model ───────────────────────────────────────────────
async function deleteModelConfirm(mid) {
  const m = _plModels.find(x => x.id === mid);
  if (!confirm(`Удалить модель «${m?.name || mid}»? Это действие необратимо.`)) return;
  await apiFetch(`/models/${mid}`, 'DELETE');
  loadUserModels();
}

// ── Toggle public ──────────────────────────────────────────────
async function togglePublicModel(mid) {
  const res = await apiFetch(`/models/${mid}/publish`, 'POST');
  if (res.is_public !== undefined) {
    const m = _plModels.find(x => x.id === mid);
    if (m) m.is_public = res.is_public;
    renderDashboard();
  }
}

// ── Community ──────────────────────────────────────────────────
async function loadCommunity() {
  const models = await apiFetch('/community');
  const el = document.getElementById('community-grid');
  if (!el) return;

  if (!models.length) {
    el.innerHTML = '<div class="dash-empty"><p>Пока нет публичных моделей</p></div>';
    return;
  }

  el.innerHTML = models.map(m => `
    <div class="model-card model-card--community">
      <div class="mc-glow" style="background:${statusColor(m.status)}"></div>
      <div class="mc-top">
        <div class="mc-name">${escHtml(m.name)}</div>
        <div class="mc-author">
          <span class="mc-avatar-sm" style="border-color:${m.color||'#00ff88'}">${m.username[0].toUpperCase()}</span>
          ${escHtml(m.username)}
        </div>
      </div>
      <div class="mc-stats-row">
        <div class="mc-stat"><div class="mc-sl">Датасет</div><div class="mc-sv">${m.dataset}</div></div>
        <div class="mc-stat"><div class="mc-sl">Параметры</div><div class="mc-sv">${m.params_count}</div></div>
        <div class="mc-stat"><div class="mc-sl">Val Acc</div>
          <div class="mc-sv ${m.best_val_acc > 0.8 ? 'mc-good' : ''}">
            ${(m.best_val_acc*100).toFixed(1)}%
          </div>
        </div>
      </div>
    </div>
  `).join('');
}

// ── Utility ────────────────────────────────────────────────────
async function apiFetch(path, method = 'GET', body = null) {
  const opts = {
    method,
    credentials: 'include',
    headers: {'Content-Type': 'application/json'},
  };
  if (body) opts.body = JSON.stringify(body);
  try {
    const res = await fetch(API + path, opts);
    return await res.json();
  } catch (e) {
    return {error: String(e)};
  }
}

// ── Keyboard shortcuts ─────────────────────────────────────────
document.addEventListener('keydown', e => {
  // Enter on auth forms
  if (e.key === 'Enter') {
    const authLogin  = document.getElementById('auth-login-form');
    const authReg    = document.getElementById('auth-reg-form');
    if (authLogin && authLogin.style.display !== 'none') authLogin.querySelector('[data-submit]')?.click();
    if (authReg   && authReg.style.display   !== 'none') authReg.querySelector('[data-submit]')?.click();
  }
});
