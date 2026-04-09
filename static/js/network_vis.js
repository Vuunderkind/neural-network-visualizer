/**
 * ╔══════════════════════════════════════════════════════╗
 * ║   ВИЗУАЛИЗАЦИЯ НЕЙРОННОЙ СЕТИ — Canvas API           ║
 * ║   Рисует слои, нейроны, связи и анимирует сигнал     ║
 * ╚══════════════════════════════════════════════════════╝
 */

class NetworkVisualizer {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');

    // Состояние сети
    this.layers = [];          // данные слоёв от сервера
    this.nodes = [];           // вычисленные позиции нейронов
    this.modelInfo = null;     // архитектура

    // Анимация
    this.animating = false;
    this.animProgress = 0;     // 0..1 — прогресс волны
    this.animLayer = -1;       // текущий анимируемый слой
    this.animTimeout = null;
    this.pulses = [];          // активные пульсы на связях

    // Состояние наведения
    this.hoveredNode = null;
    this.selectedNode = null;

    // Параметры отрисовки
    this.COLORS = {
      bg:          '#05050f',
      grid:        'rgba(30,30,63,0.4)',
      nodeIdle:    '#0d0d2a',
      nodeBorder:  '#1e1e3f',
      nodeActive:  '#00ff88',
      nodeBlue:    '#00aaff',
      nodePurple:  '#aa44ff',
      connIdle:    'rgba(255,255,255,0.04)',
      connPos:     'rgba(0,255,136,0.25)',
      connNeg:     'rgba(255,68,68,0.2)',
      connActive:  'rgba(0,255,136,0.7)',
      label:       '#6060a0',
      labelActive: '#e0e0ff',
      accent:      '#00ff88',
      accent2:     '#00aaff',
    };

    this.MAX_VISIBLE_NODES = 28;  // макс нейронов на слой в визуализации

    this._resize();
    this._bindEvents();
    this._startIdleAnimation();
  }

  // ── Resize ──────────────────────────────────────────────

  _resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    this.canvas.width = rect.width;
    this.canvas.height = rect.height;
    this._computeLayout();
    this._draw();
  }

  // ── Layout calculation ───────────────────────────────────

  _computeLayout() {
    if (!this.modelInfo) return;

    const W = this.canvas.width;
    const H = this.canvas.height;
    const PAD_X = 80;
    const PAD_Y = 40;

    const layersDef = this._getLayerDefs();
    const nLayers = layersDef.length;
    const colWidth = (W - PAD_X * 2) / (nLayers - 1);

    this.nodes = [];
    this.layerPositions = [];

    layersDef.forEach((layerDef, li) => {
      const x = PAD_X + li * colWidth;
      const visibleCount = Math.min(layerDef.n, this.MAX_VISIBLE_NODES);
      const nodeR = this._nodeRadius(visibleCount);
      const spacing = this._nodeSpacing(visibleCount, H, PAD_Y, nodeR);
      const totalH = (visibleCount - 1) * spacing;
      const startY = (H - totalH) / 2;

      const layerNodes = [];
      for (let ni = 0; ni < visibleCount; ni++) {
        // Если нейронов больше MAX_VISIBLE, берём равномерную выборку
        const realIdx = layerDef.n <= this.MAX_VISIBLE_NODES
          ? ni
          : Math.round(ni * (layerDef.n - 1) / (visibleCount - 1));

        const node = {
          x,
          y: startY + ni * spacing,
          r: nodeR,
          layerIdx: li,
          nodeIdx: ni,
          realIdx,
          layerDef,
          value: 0,
          zValue: 0,
          label: layerDef.labels ? layerDef.labels[realIdx] : null,
        };
        layerNodes.push(node);
        this.nodes.push(node);
      }

      this.layerPositions.push({
        x, label: layerDef.label, n: layerDef.n,
        visibleCount, layerNodes,
        activation: layerDef.activation || '',
      });
    });
  }

  _getLayerDefs() {
    if (!this.modelInfo) return [];
    const info = this.modelInfo;
    const defs = [];

    // Входной слой
    defs.push({
      label: `INPUT\n${info.vocab_size} токенов`,
      n: info.vocab_size,
      activation: 'bag-of-words',
      color: this.COLORS.nodeBlue,
      labels: this._inputLabels,
    });

    // Скрытые слои + выходной
    info.architecture.forEach((layer, i) => {
      const isOutput = i === info.architecture.length - 1;
      defs.push({
        label: `${layer.name}\n${layer.n_neurons} нейронов`,
        n: layer.n_neurons,
        activation: layer.activation,
        color: isOutput ? this.COLORS.nodePurple : this.COLORS.nodeActive,
        labels: isOutput ? info.tags : null,
      });
    });

    return defs;
  }

  _nodeRadius(count) {
    if (count <= 8) return 18;
    if (count <= 16) return 13;
    if (count <= 24) return 9;
    return 7;
  }

  _nodeSpacing(count, H, padY, r) {
    const available = H - padY * 2 - r * 2;
    return count <= 1 ? 0 : available / (count - 1);
  }

  // ── Events ───────────────────────────────────────────────

  _bindEvents() {
    window.addEventListener('resize', () => this._resize());

    this.canvas.addEventListener('mousemove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      this._onMouseMove(mx, my, e.clientX, e.clientY);
    });

    this.canvas.addEventListener('mouseleave', () => {
      this.hoveredNode = null;
      document.getElementById('tooltip').style.display = 'none';
      this._draw();
    });

    this.canvas.addEventListener('click', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      this._onClick(e.clientX - rect.left, e.clientY - rect.top);
    });
  }

  _onMouseMove(mx, my, cx, cy) {
    let found = null;
    for (const node of this.nodes) {
      const dx = node.x - mx, dy = node.y - my;
      if (dx * dx + dy * dy <= (node.r + 4) ** 2) {
        found = node; break;
      }
    }
    if (found !== this.hoveredNode) {
      this.hoveredNode = found;
      this._draw();
    }
    if (found) {
      this._showTooltip(found, cx, cy);
    } else {
      document.getElementById('tooltip').style.display = 'none';
    }
  }

  _onClick(mx, my) {
    let found = null;
    for (const node of this.nodes) {
      const dx = node.x - mx, dy = node.y - my;
      if (dx * dx + dy * dy <= (node.r + 6) ** 2) {
        found = node; break;
      }
    }
    this.selectedNode = found;
    this._updateNeuronDetail(found);
    this._draw();
  }

  _showTooltip(node, cx, cy) {
    const tt = document.getElementById('tooltip');
    const layerPos = this.layerPositions[node.layerIdx];
    const name = node.label || `Нейрон #${node.realIdx}`;
    const activation = node.value.toFixed(5);
    const z = node.zValue.toFixed(5);

    tt.innerHTML = `
      <div class="tt-title">${name}</div>
      <div class="tt-row">Слой: <span>${layerPos ? layerPos.label.split('\n')[0] : '—'}</span></div>
      <div class="tt-row">Индекс: <span>${node.realIdx}</span></div>
      <div class="tt-row">z (до акт.): <span>${z}</span></div>
      <div class="tt-row">a (после): <span style="color:${this._valueColor(node.value)}">${activation}</span></div>
      <div class="tt-row">Функция: <span>${layerPos ? layerPos.activation : ''}</span></div>
    `;

    const pad = 12;
    let left = cx + pad;
    let top = cy - 40;

    if (left + 200 > window.innerWidth) left = cx - 200 - pad;
    if (top < 0) top = cy + pad;

    tt.style.left = left + 'px';
    tt.style.top = top + 'px';
    tt.style.display = 'block';
  }

  _updateNeuronDetail(node) {
    const nd = document.getElementById('neuron-detail');
    if (!node) { nd.classList.remove('show'); return; }

    const layerPos = this.layerPositions[node.layerIdx];
    const pct = Math.min(Math.abs(node.value) * 100, 100).toFixed(0);

    nd.innerHTML = `
      <div class="nd-title">⬡ ${node.label || 'Нейрон #' + node.realIdx}</div>
      <div class="nd-row">Слой <span>${layerPos ? layerPos.label.split('\n')[0] : '—'}</span></div>
      <div class="nd-row">Индекс <span>#${node.realIdx}</span></div>
      <div class="nd-row">z = Σ(wᵢxᵢ)+b <span>${node.zValue.toFixed(4)}</span></div>
      <div class="nd-row">a = f(z) <span style="color:${this._valueColor(node.value)}">${node.value.toFixed(4)}</span></div>
      <div class="nd-row">Активация <span>${layerPos ? layerPos.activation.toUpperCase() : ''}</span></div>
      <div class="activation-bar" style="margin-top:8px">
        <div class="activation-fill" style="width:${pct}%"></div>
      </div>
      <div style="font-size:9px;color:#6060a0;margin-top:4px;text-align:right">${pct}% активности</div>
    `;
    nd.classList.add('show');
  }

  // ── Set data ─────────────────────────────────────────────

  setModelInfo(info) {
    this.modelInfo = info;
    this._inputLabels = null;
    this._computeLayout();
    this._draw();
  }

  setActivations(layersData, inputMatches) {
    // inputMatches — какие слова нашлись в словаре
    this._inputLabels = null;
    if (inputMatches) {
      const labels = {};
      inputMatches.forEach(m => {
        if (m.found) labels[m.index] = m.word;
      });
      this._inputLabels = labels;
    }

    // Обновляем значения нейронов
    layersData.forEach((layerData, li) => {
      const layerPos = this.layerPositions[li];
      if (!layerPos) return;

      layerPos.layerNodes.forEach(node => {
        const vals = layerData.values || [];
        const zvals = layerData.z_values || [];
        node.value = vals[node.realIdx] !== undefined ? vals[node.realIdx] : 0;
        node.zValue = zvals[node.realIdx] !== undefined ? zvals[node.realIdx] : 0;
      });

      // Обновляем метки для входного слоя
      if (li === 0 && this._inputLabels) {
        layerPos.layerNodes.forEach(node => {
          node.label = this._inputLabels[node.realIdx] || null;
        });
      }
    });

    this._draw();
  }

  // ── Animation ────────────────────────────────────────────

  animateForwardPass(layersData, inputMatches, onDone) {
    if (this.animating) this._stopAnim();
    this.animating = true;
    this.animLayer = 0;

    const totalLayers = this.layerPositions.length;

    const advanceLayer = (li) => {
      if (li >= totalLayers) {
        this.animating = false;
        if (onDone) onDone();
        return;
      }

      this.animLayer = li;

      // Устанавливаем значения для этого слоя
      if (layersData[li]) {
        const layerPos = this.layerPositions[li];
        if (layerPos) {
          layerPos.layerNodes.forEach(node => {
            const vals = layersData[li].values || [];
            const zvals = layersData[li].z_values || [];
            node.value = vals[node.realIdx] || 0;
            node.zValue = zvals[node.realIdx] || 0;
          });
        }
      }

      // Запускаем пульсы от предыдущего слоя к текущему
      if (li > 0) this._launchPulses(li - 1, li);

      // Анимируем "включение" нейронов этого слоя
      this._animateLayerActivation(li);

      // Переходим к следующему слою
      const delay = li === 0 ? 400 : 600;
      this.animTimeout = setTimeout(() => advanceLayer(li + 1), delay);
    };

    advanceLayer(0);
  }

  _animateLayerActivation(li) {
    const layerPos = this.layerPositions[li];
    if (!layerPos) return;

    let progress = 0;
    const duration = 300;
    const startTime = performance.now();

    const animate = (now) => {
      if (!this.animating) return;
      progress = Math.min((now - startTime) / duration, 1);
      layerPos._activationProgress = progress;
      this._draw();
      if (progress < 1) requestAnimationFrame(animate);
      else layerPos._activationProgress = 1;
    };

    requestAnimationFrame(animate);
  }

  _launchPulses(fromLi, toLi) {
    const fromLayer = this.layerPositions[fromLi];
    const toLayer   = this.layerPositions[toLi];
    if (!fromLayer || !toLayer) return;

    // Запускаем несколько пульсов по топ-активным связям
    const activeFrom = [...fromLayer.layerNodes]
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .slice(0, 8);

    activeFrom.forEach((fn, i) => {
      const tn = toLayer.layerNodes[i % toLayer.layerNodes.length];
      const pulse = {
        x1: fn.x, y1: fn.y,
        x2: tn.x, y2: tn.y,
        progress: 0,
        value: fn.value,
        startDelay: i * 30,
        startTime: performance.now(),
        duration: 400,
      };
      this.pulses.push(pulse);
    });

    this._animatePulses();
  }

  _animatePulses() {
    const now = performance.now();
    this.pulses = this.pulses.filter(p => {
      const elapsed = now - p.startTime - p.startDelay;
      if (elapsed < 0) return true;
      p.progress = Math.min(elapsed / p.duration, 1);
      return p.progress < 1;
    });

    if (this.pulses.length > 0) {
      this._draw();
      requestAnimationFrame(() => this._animatePulses());
    }
  }

  _stopAnim() {
    this.animating = false;
    if (this.animTimeout) clearTimeout(this.animTimeout);
    this.pulses = [];
    this.animLayer = -1;
  }

  // ── Idle animation ────────────────────────────────────────

  _startIdleAnimation() {
    let t = 0;
    const idle = () => {
      if (!this.animating && this.nodes.length > 0) {
        // Лёгкое мерцание нейронов в покое
        this.nodes.forEach(node => {
          if (node.value === 0) {
            node._idleGlow = 0.3 + 0.15 * Math.sin(t * 0.5 + node.nodeIdx * 0.8);
          }
        });
        this._draw();
      }
      t += 0.05;
      requestAnimationFrame(idle);
    };
    requestAnimationFrame(idle);
  }

  // ── Drawing ───────────────────────────────────────────────

  _draw() {
    const ctx = this.ctx;
    const W = this.canvas.width;
    const H = this.canvas.height;

    // Фон
    ctx.fillStyle = this.COLORS.bg;
    ctx.fillRect(0, 0, W, H);

    // Сетка
    this._drawGrid(W, H);

    if (!this.modelInfo || this.layerPositions.length === 0) {
      this._drawPlaceholder(W, H);
      return;
    }

    // Связи
    this._drawConnections();

    // Пульсы
    this._drawPulses();

    // Нейроны
    this._drawNodes();

    // Подписи слоёв
    this._drawLayerLabels();
  }

  _drawGrid(W, H) {
    const ctx = this.ctx;
    const step = 40;
    ctx.strokeStyle = this.COLORS.grid;
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    for (let x = 0; x < W; x += step) {
      ctx.moveTo(x, 0); ctx.lineTo(x, H);
    }
    for (let y = 0; y < H; y += step) {
      ctx.moveTo(0, y); ctx.lineTo(W, y);
    }
    ctx.stroke();
  }

  _drawPlaceholder(W, H) {
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(96,96,160,0.4)';
    ctx.font = '14px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Загрузка нейронной сети...', W / 2, H / 2);
  }

  _drawConnections() {
    const ctx = this.ctx;

    for (let li = 0; li < this.layerPositions.length - 1; li++) {
      const fromLayer = this.layerPositions[li];
      const toLayer   = this.layerPositions[li + 1];

      const fromNodes = fromLayer.layerNodes;
      const toNodes   = toLayer.layerNodes;

      // Рисуем только часть связей для читаемости
      const maxConns = 120;
      let drawn = 0;

      for (const fn of fromNodes) {
        for (const tn of toNodes) {
          if (drawn > maxConns) break;

          const activity = Math.abs(fn.value) * Math.abs(tn.value);
          const isActive = this.animLayer >= li + 1;

          let alpha, color;
          if (isActive && activity > 0.01) {
            alpha = Math.min(activity * 0.8, 0.6);
            color = fn.value >= 0
              ? `rgba(0,255,136,${alpha})`
              : `rgba(255,68,68,${alpha})`;
          } else {
            alpha = this.animLayer === -1 ? 0.05 : 0.03;
            color = `rgba(255,255,255,${alpha})`;
          }

          ctx.strokeStyle = color;
          ctx.lineWidth = isActive ? 0.8 : 0.4;
          ctx.beginPath();
          ctx.moveTo(fn.x, fn.y);
          ctx.lineTo(tn.x, tn.y);
          ctx.stroke();
          drawn++;
        }
      }
    }
  }

  _drawPulses() {
    const ctx = this.ctx;
    for (const p of this.pulses) {
      const t = p.progress;
      const x = p.x1 + (p.x2 - p.x1) * t;
      const y = p.y1 + (p.y2 - p.y1) * t;

      const alpha = 1 - t;
      const r = 5 * (1 - t * 0.5);

      const grad = ctx.createRadialGradient(x, y, 0, x, y, r * 3);
      grad.addColorStop(0, `rgba(0,255,136,${alpha * 0.9})`);
      grad.addColorStop(1, `rgba(0,255,136,0)`);

      ctx.beginPath();
      ctx.arc(x, y, r * 3, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();
    }
  }

  _drawNodes() {
    const ctx = this.ctx;

    for (const node of this.nodes) {
      const { x, y, r, value, layerIdx } = node;
      const layerPos = this.layerPositions[layerIdx];
      const isHovered  = node === this.hoveredNode;
      const isSelected = node === this.selectedNode;
      const isCurrentLayer = layerIdx === this.animLayer;

      // Вычисляем цвет на основе активации
      const absVal = Math.abs(value);
      const activePct = Math.min(absVal, 1);
      const activeProg = layerPos?._activationProgress ?? (layerIdx < this.animLayer ? 1 : 0);

      // Размер с учётом анимации появления
      const drawR = r * (0.6 + 0.4 * activeProg);

      // Фон нейрона
      if (activePct > 0.01 && activeProg > 0.1) {
        // Активный нейрон — градиент
        const grad = ctx.createRadialGradient(x, y, 0, x, y, drawR);
        const col = layerPos?.layerNodes[0].layerDef?.color || this.COLORS.nodeActive;
        grad.addColorStop(0, this._hexToRgba(col, 0.4 * activePct * activeProg));
        grad.addColorStop(1, this._hexToRgba(col, 0.05));
        ctx.fillStyle = grad;
      } else {
        ctx.fillStyle = this.COLORS.nodeIdle;
      }

      // Тень/свечение для активных нейронов
      if (activePct > 0.1 && activeProg > 0.3) {
        ctx.shadowColor = layerPos?.layerNodes[0].layerDef?.color || this.COLORS.nodeActive;
        ctx.shadowBlur = drawR * 2 * activePct * activeProg;
      } else if (isHovered) {
        ctx.shadowColor = this.COLORS.accent2;
        ctx.shadowBlur = 15;
      } else if (node._idleGlow) {
        ctx.shadowColor = this.COLORS.accent;
        ctx.shadowBlur = 8 * (node._idleGlow || 0);
      } else {
        ctx.shadowBlur = 0;
      }

      ctx.beginPath();
      ctx.arc(x, y, drawR, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      // Граница нейрона
      const defColor = layerPos?.layerNodes[0].layerDef?.color || this.COLORS.nodeActive;
      if (activePct > 0.05 && activeProg > 0.2) {
        ctx.strokeStyle = this._hexToRgba(defColor, 0.6 + 0.4 * activePct);
        ctx.lineWidth = isHovered || isSelected ? 2.5 : 1.5;
      } else if (isHovered || isSelected) {
        ctx.strokeStyle = this.COLORS.accent2;
        ctx.lineWidth = 2;
      } else {
        ctx.strokeStyle = this.COLORS.nodeBorder;
        ctx.lineWidth = 1;
      }
      ctx.beginPath();
      ctx.arc(x, y, drawR, 0, Math.PI * 2);
      ctx.stroke();

      // Значение внутри нейрона (только для больших нейронов)
      if (drawR >= 13 && activePct > 0.01) {
        ctx.fillStyle = activePct > 0.5 ? '#000' : this.COLORS.labelActive;
        ctx.font = `${Math.max(8, drawR * 0.55)}px monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(value.toFixed(2), x, y);
      }

      // Метка под нейроном (входные слова и выходные классы)
      if (node.label && drawR >= 7) {
        ctx.fillStyle = activePct > 0.1 ? this.COLORS.labelActive : this.COLORS.label;
        ctx.font = `${Math.max(8, Math.min(11, drawR))}px monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText(node.label.slice(0, 10), x, y + drawR + 3);
      }

      // Маркер выбранного нейрона
      if (isSelected) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(x, y, drawR + 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  _drawLayerLabels() {
    const ctx = this.ctx;
    const H = this.canvas.height;

    this.layerPositions.forEach((lp, li) => {
      const isActive = li <= this.animLayer;

      // Линия под/над слоем
      ctx.strokeStyle = isActive ? 'rgba(0,255,136,0.2)' : 'rgba(255,255,255,0.05)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(lp.x, 20);
      ctx.lineTo(lp.x, H - 36);
      ctx.stroke();
      ctx.setLineDash([]);

      // Метка слоя
      const lines = lp.label.split('\n');
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';

      lines.forEach((line, i) => {
        const isMain = i === 0;
        ctx.font = isMain ? 'bold 11px monospace' : '10px monospace';
        ctx.fillStyle = isActive
          ? (isMain ? this.COLORS.accent : this.COLORS.accent2)
          : this.COLORS.label;
        ctx.fillText(line, lp.x, H - 6 - (lines.length - 1 - i) * 14);
      });

      // Функция активации над столбцом
      if (lp.activation && lp.activation !== 'none') {
        ctx.font = '9px monospace';
        ctx.fillStyle = isActive ? 'rgba(170,68,255,0.8)' : 'rgba(170,68,255,0.3)';
        ctx.textBaseline = 'top';
        ctx.fillText(lp.activation.toUpperCase(), lp.x, 8);
      }
    });
  }

  // ── Utilities ─────────────────────────────────────────────

  _valueColor(v) {
    const av = Math.abs(v);
    if (av < 0.001) return '#6060a0';
    if (av < 0.1) return '#4488ff';
    if (av < 0.5) return '#00aaff';
    return '#00ff88';
  }

  _hexToRgba(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  // ── Reset ────────────────────────────────────────────────

  reset() {
    this._stopAnim();
    this.nodes.forEach(n => {
      n.value = 0; n.zValue = 0; n._idleGlow = 0;
    });
    this.layerPositions.forEach(lp => { lp._activationProgress = 0; });
    this._draw();
  }
}


// ── Weight heatmap visualizer ────────────────────────────

class WeightHeatmap {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');
  }

  draw(weightsNorm, shape, stats) {
    const [rows, cols] = shape;
    const W = this.canvas.width;
    const H = this.canvas.height;

    // Ограничиваем для отображения
    const maxRows = Math.min(rows, 60);
    const maxCols = Math.min(cols, 60);
    const cellW = Math.floor(W / maxCols);
    const cellH = Math.floor(H / maxRows);

    this.ctx.fillStyle = '#05050f';
    this.ctx.fillRect(0, 0, W, H);

    for (let r = 0; r < maxRows; r++) {
      const ri = Math.round(r * (rows - 1) / Math.max(maxRows - 1, 1));
      for (let c = 0; c < maxCols; c++) {
        const ci = Math.round(c * (cols - 1) / Math.max(maxCols - 1, 1));
        const v = weightsNorm[ri][ci];  // 0..1

        // v < 0.5 → отрицательный вес (красный), v > 0.5 → положительный (зелёный)
        let color;
        if (v < 0.5) {
          const t = (0.5 - v) * 2;  // 0..1
          color = `rgba(255,${Math.round(68 + 40 * (1 - t))},${Math.round(68 * (1-t))},${0.3 + t * 0.7})`;
        } else {
          const t = (v - 0.5) * 2;
          color = `rgba(${Math.round(68 * (1-t))},${Math.round(136 + 119 * t)},${Math.round(68 + 120 * t)},${0.3 + t * 0.7})`;
        }

        this.ctx.fillStyle = color;
        this.ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
      }
    }

    // Border grid
    this.ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    this.ctx.lineWidth = 0.5;
    for (let c = 0; c <= maxCols; c++) {
      this.ctx.beginPath();
      this.ctx.moveTo(c * cellW, 0);
      this.ctx.lineTo(c * cellW, maxRows * cellH);
      this.ctx.stroke();
    }
  }
}


// ── Training chart ───────────────────────────────────────

class TrainingChart {
  constructor(lossCanvasId, accCanvasId) {
    this.lossCanvas = document.getElementById(lossCanvasId);
    this.accCanvas  = document.getElementById(accCanvasId);
    this.lossCtx = this.lossCanvas.getContext('2d');
    this.accCtx  = this.accCanvas.getContext('2d');
  }

  draw(lossHistory, accHistory) {
    this._drawLine(this.lossCtx, this.lossCanvas, lossHistory, '#ff6644', 'Loss');
    this._drawLine(this.accCtx,  this.accCanvas,  accHistory,  '#00ff88', 'Accuracy');
  }

  _drawLine(ctx, canvas, data, color, label) {
    if (!data || data.length === 0) return;
    const W = canvas.width;
    const H = canvas.height;
    const PAD = 24;

    ctx.fillStyle = '#0a0a1a';
    ctx.fillRect(0, 0, W, H);

    const minV = Math.min(...data);
    const maxV = Math.max(...data);
    const range = maxV - minV || 1;

    // Grid
    ctx.strokeStyle = 'rgba(30,30,63,0.8)';
    ctx.lineWidth = 0.5;
    for (let i = 0; i <= 4; i++) {
      const y = PAD + (H - PAD * 2) * i / 4;
      ctx.beginPath(); ctx.moveTo(PAD, y); ctx.lineTo(W - PAD, y); ctx.stroke();
    }

    // Line
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.shadowColor = color;
    ctx.shadowBlur = 6;
    ctx.beginPath();
    data.forEach((v, i) => {
      const x = PAD + (W - PAD * 2) * i / (data.length - 1);
      const y = PAD + (H - PAD * 2) * (1 - (v - minV) / range);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Fill area under line
    ctx.fillStyle = color.replace(')', ', 0.08)').replace('rgb', 'rgba');
    ctx.beginPath();
    data.forEach((v, i) => {
      const x = PAD + (W - PAD * 2) * i / (data.length - 1);
      const y = PAD + (H - PAD * 2) * (1 - (v - minV) / range);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    const lastX = PAD + (W - PAD * 2);
    ctx.lineTo(lastX, H - PAD);
    ctx.lineTo(PAD, H - PAD);
    ctx.closePath();
    ctx.fill();

    // Labels
    ctx.fillStyle = 'rgba(96,96,160,0.8)';
    ctx.font = '9px monospace';
    ctx.textAlign = 'left';
    ctx.fillText(maxV.toFixed(3), 2, PAD + 4);
    ctx.fillText(minV.toFixed(3), 2, H - PAD + 2);

    ctx.textAlign = 'right';
    ctx.fillStyle = color;
    ctx.font = 'bold 9px monospace';
    ctx.fillText(label, W - 2, 12);
    ctx.fillStyle = 'rgba(224,224,255,0.8)';
    ctx.font = '9px monospace';
    ctx.fillText(`→ ${data[data.length-1].toFixed(3)}`, W - 2, 24);
  }
}
