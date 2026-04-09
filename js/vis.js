/**
 * ╔══════════════════════════════════════════════════════╗
 * ║  ВИЗУАЛИЗАЦИЯ — Canvas, Частицы, Нейросеть           ║
 * ╚══════════════════════════════════════════════════════╝
 */

// ── 1. ФОНОВЫЕ ЧАСТИЦЫ ───────────────────────────────────

class ParticleBackground {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx    = this.canvas.getContext('2d');
    this.particles = [];
    this.N = 80;
    this._resize();
    this._init();
    window.addEventListener('resize', () => this._resize());
  }

  _resize() {
    this.canvas.width  = window.innerWidth;
    this.canvas.height = window.innerHeight;
  }

  _init() {
    this.particles = Array.from({ length: this.N }, () => ({
      x:  Math.random() * window.innerWidth,
      y:  Math.random() * window.innerHeight,
      vx: (Math.random() - 0.5) * 0.4,
      vy: (Math.random() - 0.5) * 0.4,
      r:  Math.random() * 1.5 + 0.5,
      opacity: Math.random() * 0.4 + 0.1,
    }));
  }

  draw() {
    const { ctx, canvas } = this;
    const W = canvas.width, H = canvas.height;

    ctx.clearRect(0, 0, W, H);

    // Обновляем позиции
    for (const p of this.particles) {
      p.x += p.vx; p.y += p.vy;
      if (p.x < 0) p.x = W; if (p.x > W) p.x = 0;
      if (p.y < 0) p.y = H; if (p.y > H) p.y = 0;
    }

    // Связи между близкими частицами
    const MAX_DIST = 120;
    for (let i = 0; i < this.N; i++) {
      for (let j = i + 1; j < this.N; j++) {
        const dx = this.particles[i].x - this.particles[j].x;
        const dy = this.particles[i].y - this.particles[j].y;
        const d  = Math.sqrt(dx * dx + dy * dy);
        if (d < MAX_DIST) {
          const a = (1 - d / MAX_DIST) * 0.12;
          ctx.strokeStyle = `rgba(0,180,100,${a})`;
          ctx.lineWidth = 0.5;
          ctx.beginPath();
          ctx.moveTo(this.particles[i].x, this.particles[i].y);
          ctx.lineTo(this.particles[j].x, this.particles[j].y);
          ctx.stroke();
        }
      }
    }

    // Точки
    for (const p of this.particles) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(0,220,120,${p.opacity})`;
      ctx.fill();
    }
  }

  start() {
    const loop = () => { this.draw(); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }
}


// ── 2. ВИЗУАЛИЗАТОР НЕЙРОННОЙ СЕТИ ───────────────────────

class NetworkVisualizer {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx    = this.canvas.getContext('2d');

    this.modelInfo    = null;
    this.layerDefs    = [];    // определения слоёв (n, label, color)
    this.nodeGroups   = [];    // массив групп нейронов по слоям
    this.allNodes     = [];    // плоский список всех нод

    this.animLayer    = -1;    // текущий анимируемый слой
    this.animating    = false;
    this.pulses       = [];    // летящие пульсы по связям

    this.hoveredNode  = null;
    this.selectedNode = null;

    this.MAX_NODES_PER_LAYER = 26;
    this.idleT = 0;

    this.PALETTE = {
      input:   { fill: '#003844', border: '#00aaff', glow: '#00aaff' },
      hidden:  { fill: '#002a1a', border: '#00ff88', glow: '#00ff88' },
      output:  { fill: '#2a0044', border: '#aa44ff', glow: '#aa44ff' },
    };

    this._resize();
    window.addEventListener('resize', () => this._resize());
    this._bindMouse();
    this._idleLoop();
  }

  // ── Resize / Layout ────────────────────────────────────

  _resize() {
    const r = this.canvas.parentElement.getBoundingClientRect();
    this.canvas.width  = r.width;
    this.canvas.height = r.height;
    this._computeLayout();
    this._draw();
  }

  _computeLayout() {
    if (!this.modelInfo) return;

    const W = this.canvas.width, H = this.canvas.height;
    const PAD_X = 70, PAD_Y = 50;
    const defs  = this._buildLayerDefs();
    const nL    = defs.length;

    this.layerDefs  = defs;
    this.nodeGroups = [];
    this.allNodes   = [];

    defs.forEach((def, li) => {
      const x    = PAD_X + li * (W - PAD_X * 2) / (nL - 1);
      const vis  = Math.min(def.n, this.MAX_NODES_PER_LAYER);
      const r    = this._nodeR(vis);
      const spc  = this._spacing(vis, H, PAD_Y, r);
      const topY = (H - (vis - 1) * spc) / 2;

      const nodes = Array.from({ length: vis }, (_, ni) => {
        const realIdx = def.n <= this.MAX_NODES_PER_LAYER ? ni
          : Math.round(ni * (def.n - 1) / (vis - 1));
        const node = {
          x, y: topY + ni * spc, r,
          layerIdx: li, ni, realIdx,
          def,
          value: 0, zValue: 0,
          label: def.labels ? def.labels[realIdx] : null,
          _glow: 0,
        };
        this.allNodes.push(node);
        return node;
      });
      this.nodeGroups.push({ x, nodes, def, _actProg: 0 });
    });
  }

  _buildLayerDefs() {
    const info = this.modelInfo;
    const defs = [];
    defs.push({
      label: 'INPUT', subLabel: `${info.vocab_size} features`,
      n: info.vocab_size, type: 'input',
      color: this.PALETTE.input,
      activation: 'bag-of-words',
      labels: this._inputLabels || null,
    });
    info.architecture.forEach((a, i) => {
      const isOut = i === info.architecture.length - 1;
      defs.push({
        label: a.name, subLabel: `${a.n_neurons} neurons`,
        n: a.n_neurons, type: isOut ? 'output' : 'hidden',
        color: isOut ? this.PALETTE.output : this.PALETTE.hidden,
        activation: a.activation,
        labels: isOut ? info.tags : null,
      });
    });
    return defs;
  }

  _nodeR(count) {
    if (count <= 6)  return 22;
    if (count <= 12) return 16;
    if (count <= 20) return 11;
    return 8;
  }

  _spacing(count, H, padY, r) {
    return count <= 1 ? 0 : (H - padY * 2 - r * 2) / (count - 1);
  }

  // ── Данные ─────────────────────────────────────────────

  setModelInfo(info) {
    this.modelInfo  = info;
    this._inputLabels = null;
    this._computeLayout();
    this._draw();
  }

  setActivations(layersData, matches) {
    if (!this.nodeGroups.length) return;

    // Обновляем метки входного слоя
    const labelMap = {};
    if (matches) matches.filter(m => m.found).forEach(m => { labelMap[m.index] = m.word; });

    layersData.forEach((ld, li) => {
      const grp = this.nodeGroups[li];
      if (!grp) return;
      grp.nodes.forEach(node => {
        const v  = ld.values  ? (ld.values[node.realIdx]  ?? 0) : 0;
        const z  = ld.z_values? (ld.z_values[node.realIdx]?? 0) : 0;
        node.value  = v;
        node.zValue = z;
        if (li === 0) node.label = labelMap[node.realIdx] || null;
      });
    });
    this._draw();
  }

  // ── Animation ──────────────────────────────────────────

  animateForwardPass(layersData, matches, onDone) {
    if (this.animating) this._stopAnim();
    this.animating = true;
    this.animLayer = -1;
    this.nodeGroups.forEach(g => { g._actProg = 0; });

    const step = (li) => {
      if (li >= this.nodeGroups.length) {
        this.animating = false;
        if (onDone) onDone();
        return;
      }
      this.animLayer = li;
      if (layersData[li]) {
        const grp = this.nodeGroups[li];
        grp.nodes.forEach(node => {
          node.value  = layersData[li].values?.[node.realIdx]   ?? 0;
          node.zValue = layersData[li].z_values?.[node.realIdx] ?? 0;
        });
        if (li === 0 && matches) {
          const lm = {};
          matches.filter(m => m.found).forEach(m => { lm[m.index] = m.word; });
          grp.nodes.forEach(n => { n.label = lm[n.realIdx] || null; });
        }
      }

      // Запуск пульсов от предыдущего слоя
      if (li > 0) this._spawnPulses(li - 1, li);

      // Анимация включения слоя
      this._animLayerOn(li);

      const delay = li === 0 ? 300 : 650;
      this._animTimer = setTimeout(() => step(li + 1), delay);
    };
    step(0);
  }

  _animLayerOn(li) {
    const grp = this.nodeGroups[li];
    if (!grp) return;
    const start = performance.now();
    const dur   = 350;
    const tick  = (now) => {
      if (!this.animating) return;
      grp._actProg = Math.min((now - start) / dur, 1);
      this._draw();
      if (grp._actProg < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  _spawnPulses(fromLi, toLi) {
    const from = this.nodeGroups[fromLi];
    const to   = this.nodeGroups[toLi];
    if (!from || !to) return;

    // Топ активных нейронов из предыдущего слоя
    const topFrom = [...from.nodes]
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .slice(0, 10);

    topFrom.forEach((fn, i) => {
      const tn = to.nodes[i % to.nodes.length];
      this.pulses.push({
        x1: fn.x, y1: fn.y, x2: tn.x, y2: tn.y,
        t: 0, delay: i * 40,
        startTime: performance.now(),
        dur: 500, value: fn.value,
      });
    });
    this._animPulses();
  }

  _animPulses() {
    const now = performance.now();
    this.pulses = this.pulses.filter(p => {
      const elapsed = now - p.startTime - p.delay;
      if (elapsed < 0) return true;
      p.t = Math.min(elapsed / p.dur, 1);
      return p.t < 1;
    });
    if (this.pulses.length) {
      this._draw();
      requestAnimationFrame(() => this._animPulses());
    }
  }

  _stopAnim() {
    this.animating = false;
    clearTimeout(this._animTimer);
    this.pulses = [];
    this.animLayer = -1;
    this.nodeGroups.forEach(g => { g._actProg = 0; });
  }

  reset() {
    this._stopAnim();
    this.allNodes.forEach(n => { n.value = 0; n.zValue = 0; n._glow = 0; n.label = null; });
    this._draw();
  }

  // ── Idle loop ──────────────────────────────────────────

  _idleLoop() {
    const tick = () => {
      if (!this.animating) {
        this.idleT += 0.02;
        this.allNodes.forEach((n, idx) => {
          if (n.value < 0.01) {
            n._glow = 0.15 + 0.12 * Math.sin(this.idleT + idx * 0.6);
          }
        });
        this._draw();
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  // ── Mouse events ───────────────────────────────────────

  _bindMouse() {
    this.canvas.addEventListener('mousemove', e => {
      const { x, y } = this._canvasPos(e);
      const node = this._hitTest(x, y);
      if (node !== this.hoveredNode) {
        this.hoveredNode = node;
        this._draw();
      }
      node ? this._showTooltip(node, e.clientX, e.clientY)
           : document.getElementById('nn-tooltip').style.display = 'none';
    });

    this.canvas.addEventListener('mouseleave', () => {
      this.hoveredNode = null;
      document.getElementById('nn-tooltip').style.display = 'none';
    });

    this.canvas.addEventListener('click', e => {
      const { x, y } = this._canvasPos(e);
      this.selectedNode = this._hitTest(x, y);
      this._updateNeuronPanel(this.selectedNode);
      this._draw();
    });
  }

  _canvasPos(e) {
    const r = this.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  _hitTest(mx, my) {
    for (const n of this.allNodes) {
      const dx = n.x - mx, dy = n.y - my;
      if (dx * dx + dy * dy <= (n.r + 5) ** 2) return n;
    }
    return null;
  }

  _showTooltip(node, cx, cy) {
    const tt  = document.getElementById('nn-tooltip');
    const grp = this.nodeGroups[node.layerIdx];
    const label = node.label || `#${node.realIdx}`;

    tt.innerHTML = `
      <div class="tt-title">${label}</div>
      <div class="tt-row">Слой <span>${grp?.def.label ?? '—'}</span></div>
      <div class="tt-row">Индекс <span>${node.realIdx}</span></div>
      <div class="tt-row">z (до акт.) <span>${node.zValue.toFixed(4)}</span></div>
      <div class="tt-row">a (после) <span style="color:${this._valColor(node.value)}">${node.value.toFixed(4)}</span></div>
      <div class="tt-row">Тип <span>${grp?.def.type ?? ''} · ${grp?.def.activation ?? ''}</span></div>
    `;

    let left = cx + 14, top = cy - 50;
    if (left + 190 > window.innerWidth) left = cx - 194;
    if (top < 0) top = cy + 14;
    tt.style.left = left + 'px';
    tt.style.top  = top  + 'px';
    tt.style.display = 'block';
  }

  _updateNeuronPanel(node) {
    const panel = document.getElementById('neuron-panel');
    if (!node) { panel.classList.remove('visible'); return; }

    const grp = this.nodeGroups[node.layerIdx];
    const pct = Math.min(Math.abs(node.value) * 100, 100).toFixed(0);

    panel.querySelector('.np-title').textContent = node.label || `Нейрон #${node.realIdx}`;
    panel.querySelector('.np-layer').textContent = grp?.def.label ?? '—';
    panel.querySelector('.np-idx').textContent   = `#${node.realIdx}`;
    panel.querySelector('.np-z').textContent     = node.zValue.toFixed(5);
    panel.querySelector('.np-a').textContent     = node.value.toFixed(5);
    panel.querySelector('.np-act').textContent   = (grp?.def.activation ?? '').toUpperCase();
    panel.querySelector('.np-bar-fill').style.width = pct + '%';
    panel.querySelector('.np-pct').textContent   = pct + '%';
    panel.classList.add('visible');
  }

  // ── Draw ───────────────────────────────────────────────

  _draw() {
    const { ctx, canvas } = this;
    const W = canvas.width, H = canvas.height;

    ctx.clearRect(0, 0, W, H);

    if (!this.modelInfo || !this.nodeGroups.length) {
      this._drawPlaceholder(W, H);
      return;
    }

    this._drawConnections();
    this._drawPulses();
    this._drawNodes();
    this._drawLayerLabels(H);
  }

  _drawPlaceholder(W, H) {
    const ctx = this.ctx;
    ctx.font = '14px monospace';
    ctx.fillStyle = 'rgba(100,100,160,0.4)';
    ctx.textAlign = 'center';
    ctx.fillText('Загрузка нейронной сети...', W / 2, H / 2);
  }

  _drawConnections() {
    const { ctx } = this;
    const nL = this.nodeGroups.length;

    for (let li = 0; li < nL - 1; li++) {
      const from = this.nodeGroups[li];
      const to   = this.nodeGroups[li + 1];
      const layerActive = li < this.animLayer;

      // Ограничиваем кол-во связей для производительности
      let drawn = 0;
      for (const fn of from.nodes) {
        for (const tn of to.nodes) {
          if (drawn++ > 150) break;
          const act = Math.abs(fn.value) * Math.abs(tn.value);
          let alpha, color;

          if (layerActive && act > 0.005) {
            alpha = Math.min(act * 0.9, 0.55);
            color = fn.value >= 0
              ? `rgba(0,255,136,${alpha})`
              : `rgba(255,80,80,${alpha})`;
            ctx.lineWidth = 1.0;
          } else {
            alpha = 0.04;
            color = `rgba(180,180,255,${alpha})`;
            ctx.lineWidth = 0.4;
          }

          ctx.strokeStyle = color;
          ctx.beginPath();
          ctx.moveTo(fn.x, fn.y);
          ctx.lineTo(tn.x, tn.y);
          ctx.stroke();
        }
      }
    }
  }

  _drawPulses() {
    const { ctx } = this;
    for (const p of this.pulses) {
      if (p.t <= 0) continue;
      const x = p.x1 + (p.x2 - p.x1) * p.t;
      const y = p.y1 + (p.y2 - p.y1) * p.t;
      const a = 1 - p.t;
      const rp = 6 * (1 - p.t * 0.5);

      const g = ctx.createRadialGradient(x, y, 0, x, y, rp * 4);
      g.addColorStop(0, `rgba(0,255,136,${a * 0.9})`);
      g.addColorStop(1, 'rgba(0,255,136,0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(x, y, rp * 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _drawNodes() {
    const { ctx } = this;

    for (const node of this.allNodes) {
      const grp     = this.nodeGroups[node.layerIdx];
      const pal     = node.def.color;
      const abs     = Math.abs(node.value);
      const prog    = grp._actProg ?? (node.layerIdx < this.animLayer ? 1 : 0);
      const isHov   = node === this.hoveredNode;
      const isSel   = node === this.selectedNode;
      const drawR   = node.r * (0.55 + 0.45 * prog);
      const glowStr = (abs > 0.01 ? abs : node._glow ?? 0) * prog;

      // Glow / shadow
      if (glowStr > 0.05 || isHov) {
        ctx.shadowColor = pal.glow;
        ctx.shadowBlur  = drawR * (isHov ? 3 : 2.5) * glowStr;
      } else {
        ctx.shadowBlur = 0;
      }

      // Fill
      if (abs > 0.01 && prog > 0.1) {
        const bg = ctx.createRadialGradient(node.x, node.y, 0, node.x, node.y, drawR);
        bg.addColorStop(0, `rgba(${hex2rgb(pal.glow)},${0.5 * abs * prog})`);
        bg.addColorStop(1, `rgba(${hex2rgb(pal.glow)},0.05)`);
        ctx.fillStyle = bg;
      } else {
        ctx.fillStyle = pal.fill;
      }

      ctx.beginPath();
      ctx.arc(node.x, node.y, drawR, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      // Border
      const borderA = abs > 0.05 && prog > 0.2 ? 0.5 + 0.5 * abs : (isHov || isSel ? 0.9 : 0.25);
      ctx.strokeStyle = `rgba(${hex2rgb(pal.border)},${borderA})`;
      ctx.lineWidth   = isHov || isSel ? 2.5 : 1.5;
      ctx.beginPath();
      ctx.arc(node.x, node.y, drawR, 0, Math.PI * 2);
      ctx.stroke();

      // Value text inside large nodes
      if (drawR >= 14 && abs > 0.005) {
        ctx.fillStyle = abs > 0.5 ? '#000' : 'rgba(220,220,255,0.9)';
        ctx.font = `${Math.max(8, drawR * 0.55)}px monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(node.value.toFixed(2), node.x, node.y);
      }

      // Label below node
      if (node.label && drawR >= 7) {
        ctx.font = `${Math.min(10, Math.max(7, drawR * 0.7))}px monospace`;
        ctx.fillStyle = abs > 0.1 ? 'rgba(220,220,255,0.9)' : 'rgba(120,120,180,0.6)';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        const lbl = node.label.length > 9 ? node.label.slice(0, 9) + '…' : node.label;
        ctx.fillText(lbl, node.x, node.y + drawR + 3);
      }

      // Selected ring
      if (isSel) {
        ctx.strokeStyle = 'rgba(255,255,255,0.6)';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(node.x, node.y, drawR + 6, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  _drawLayerLabels(H) {
    const { ctx } = this;
    for (let li = 0; li < this.nodeGroups.length; li++) {
      const grp = this.nodeGroups[li];
      const pal = grp.def.color;
      const active = li <= this.animLayer;
      const alpha  = active ? 0.9 : 0.3;

      // Пунктирная ось слоя
      ctx.strokeStyle = active ? `rgba(${hex2rgb(pal.border)},0.12)` : 'rgba(180,180,255,0.04)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      ctx.moveTo(grp.x, 20); ctx.lineTo(grp.x, H - 50);
      ctx.stroke();
      ctx.setLineDash([]);

      // Имя слоя
      ctx.font = 'bold 11px monospace';
      ctx.fillStyle = `rgba(${hex2rgb(pal.border)},${alpha})`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(grp.def.label, grp.x, H - 28);

      // Число нейронов
      ctx.font = '9px monospace';
      ctx.fillStyle = `rgba(150,150,200,${alpha * 0.7})`;
      ctx.fillText(grp.def.subLabel, grp.x, H - 16);

      // Функция активации вверху
      if (grp.def.activation && grp.def.activation !== 'none') {
        ctx.font = '9px monospace';
        ctx.fillStyle = active ? 'rgba(170,80,255,0.7)' : 'rgba(170,80,255,0.2)';
        ctx.textBaseline = 'top';
        ctx.fillText(grp.def.activation.toUpperCase(), grp.x, 8);
      }
    }
  }

  // ── Utilities ──────────────────────────────────────────

  _valColor(v) {
    const a = Math.abs(v);
    if (a < 0.001) return '#505080';
    if (a < 0.1)   return '#4488ff';
    if (a < 0.5)   return '#00aaff';
    return '#00ff88';
  }
}


// ── 3. ТЕПЛОВАЯ КАРТА ВЕСОВ ──────────────────────────────

class WeightHeatmap {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx    = this.canvas.getContext('2d');
  }

  draw(weightsNorm, shape) {
    const [rows, cols] = shape;
    const W = this.canvas.width, H = this.canvas.height;
    const maxR = Math.min(rows, 64), maxC = Math.min(cols, 64);
    const cw = Math.floor(W / maxC), ch = Math.floor(H / maxR);

    this.ctx.fillStyle = '#020209';
    this.ctx.fillRect(0, 0, W, H);

    for (let r = 0; r < maxR; r++) {
      const ri = Math.round(r * (rows - 1) / Math.max(maxR - 1, 1));
      for (let c = 0; c < maxC; c++) {
        const ci = Math.round(c * (cols - 1) / Math.max(maxC - 1, 1));
        const v  = weightsNorm[ri][ci];  // 0..1

        let color;
        if (v < 0.5) {
          const t = (0.5 - v) * 2;
          color = `rgba(255,${Math.round(40 + 40 * (1-t))},${Math.round(40*(1-t))},${0.2 + t*0.8})`;
        } else {
          const t = (v - 0.5) * 2;
          color = `rgba(0,${Math.round(120 + 135 * t)},${Math.round(60 + 80 * t)},${0.2 + t*0.8})`;
        }

        this.ctx.fillStyle = color;
        this.ctx.fillRect(c * cw, r * ch, cw, ch);
      }
    }
  }
}


// ── 4. ГРАФИК ОБУЧЕНИЯ ─────────────────────────────────

class TrainingChart {
  constructor(lossId, accId) {
    this.lossCanvas = document.getElementById(lossId);
    this.accCanvas  = document.getElementById(accId);
    this.lossCtx = this.lossCanvas?.getContext('2d');
    this.accCtx  = this.accCanvas?.getContext('2d');
  }

  draw(loss, acc) {
    this._drawLine(this.lossCtx, this.lossCanvas, loss, '#ff6644', 'Loss');
    this._drawLine(this.accCtx,  this.accCanvas,  acc,  '#00ff88', 'Accuracy');
  }

  _drawLine(ctx, canvas, data, color, label) {
    if (!ctx || !canvas || !data?.length) return;
    const W = canvas.width, H = canvas.height, P = 28;

    ctx.fillStyle = '#050512';
    ctx.fillRect(0, 0, W, H);

    const mn = Math.min(...data), mx = Math.max(...data);
    const rng = mx - mn || 1;

    // Grid lines
    ctx.strokeStyle = 'rgba(50,50,100,0.6)';
    ctx.lineWidth = 0.5;
    for (let i = 0; i <= 4; i++) {
      const y = P + (H - P * 2) * i / 4;
      ctx.beginPath(); ctx.moveTo(P, y); ctx.lineTo(W - P, y); ctx.stroke();
    }

    // Area fill
    const firstX = P, lastX = P + (W - P * 2);
    ctx.beginPath();
    data.forEach((v, i) => {
      const x = P + (W - P * 2) * i / (data.length - 1);
      const y = P + (H - P * 2) * (1 - (v - mn) / rng);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.lineTo(lastX, H - P);
    ctx.lineTo(firstX, H - P);
    ctx.closePath();
    const areaGrad = ctx.createLinearGradient(0, P, 0, H - P);
    areaGrad.addColorStop(0, color.replace(/^#/, 'rgba(').replace(/(.{2})(.{2})(.{2})/, (_, r, g, b) =>
      `${parseInt(r,16)},${parseInt(g,16)},${parseInt(b,16)},0.18)`));
    areaGrad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = areaGrad;
    ctx.fill();

    // Main line
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.shadowColor = color;
    ctx.shadowBlur  = 8;
    ctx.beginPath();
    data.forEach((v, i) => {
      const x = P + (W - P * 2) * i / (data.length - 1);
      const y = P + (H - P * 2) * (1 - (v - mn) / rng);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Labels
    ctx.font = '9px monospace';
    ctx.fillStyle = 'rgba(120,120,180,0.7)';
    ctx.textAlign = 'right';
    ctx.fillText(mx.toFixed(3), P - 2, P + 4);
    ctx.fillText(mn.toFixed(3), P - 2, H - P + 3);
    ctx.textAlign = 'left';
    ctx.fillStyle = color;
    ctx.font = 'bold 10px monospace';
    ctx.fillText(label, P + 2, P - 6);
    ctx.font = '10px monospace';
    ctx.fillStyle = 'rgba(200,200,240,0.8)';
    ctx.fillText('→ ' + data[data.length - 1].toFixed(3), P + 2, P + 8);
  }
}


// ── Утилита: hex color → r,g,b string ─────────────────

function hex2rgb(hex) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `${r},${g},${b}`;
}
