/**
 * ╔══════════════════════════════════════════════════════════════╗
 * ║  GPT VISUALIZATION SYSTEM                                   ║
 * ║  — TransformerFlowCanvas  animated architecture flow        ║
 * ║  — AttentionGrid          all heads × all layers heatmaps   ║
 * ║  — ProbChart              probability bar chart             ║
 * ║  — ActivationMap          FFN neuron heatmaps per layer     ║
 * ║  — ResidualVis            residual stream magnitude         ║
 * ╚══════════════════════════════════════════════════════════════╝
 */

// ─────────────────────────────────────────────────────────────────
// COLOUR HELPERS
// ─────────────────────────────────────────────────────────────────

function lerp(a, b, t) { return a + (b - a) * t; }

function vecMag(row) {
  if (!row || !row.length) return 0;
  return Math.sqrt(row.reduce((s, v) => s + v * v, 0));
}

function rowStats(arr) {
  const flat = arr.flat();
  const mn = Math.min(...flat), mx = Math.max(...flat);
  const range = mx - mn || 1;
  return { mn, mx, range };
}

function norm01(v, mn, range) { return (v - mn) / range; }

// Blue-white gradient for attention (0=dark, 1=bright)
function attnColor(w) {
  const b = Math.round(lerp(10, 255, w));
  const g = Math.round(lerp(10, 200, w * 0.6));
  const r = Math.round(lerp(10, 160, w * 0.4));
  return `rgb(${r},${g},${b})`;
}

// Green-yellow-red for activation
function actColor(v01) {
  if (v01 < 0.5) return `rgba(0,${Math.round(lerp(60,255,v01*2))},${Math.round(lerp(180,80,v01*2))},0.9)`;
  return `rgba(${Math.round(lerp(0,255,(v01-0.5)*2))},${Math.round(lerp(255,60,(v01-0.5)*2))},0,0.9)`;
}

// Purple gradient for residual magnitude
function residColor(v01) {
  const r = Math.round(lerp(30, 180, v01));
  const g = Math.round(lerp(10,  80, v01));
  const b = Math.round(lerp(80, 255, v01));
  return `rgba(${r},${g},${b},0.88)`;
}

// ─────────────────────────────────────────────────────────────────
// TRANSFORMER FLOW CANVAS
//
// Shows transformer as a layered node graph:
//   Row 0: input tokens
//   Row 1…N: transformer block outputs
//   Row N+1: output probabilities (top tokens)
//
// During generation: animated glowing pulse flows upward.
// Attention connections drawn as curved arcs.
// Node color = activation magnitude.
// ─────────────────────────────────────────────────────────────────

class TransformerFlowCanvas {
  constructor(canvasId) {
    this.canvas   = document.getElementById(canvasId);
    this.ctx      = this.canvas.getContext('2d');
    this.animId   = null;
    this.pulseT   = 0;       // animation progress 0→1
    this.pulseOn  = false;
    this.lastData = null;    // last forward data for redraw
    this.tokens   = [];      // currently shown tokens (chars)
    this.hoverTok = -1;
    this._resize();
    window.addEventListener('resize', () => this._resize());
  }

  _resize() {
    const wrap = this.canvas.parentElement;
    this.canvas.width  = wrap ? wrap.clientWidth  : 700;
    this.canvas.height = wrap ? wrap.clientHeight : 360;
    if (this.lastData) this.draw(this.lastData, this.tokens);
  }

  // Draw static state
  draw(data, tokens) {
    this.lastData = data;
    this.tokens   = tokens || [];
    const ctx     = this.ctx;
    const W = this.canvas.width, H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);

    const nLayers = data ? data.blocks.length : 3;
    const nRows   = nLayers + 2;          // input + blocks + output
    const rowH    = H / (nRows + 0.5);
    const T       = Math.min(tokens.length, 32);
    const padX    = 28, usableW = W - 2 * padX;
    const tokW    = T > 1 ? usableW / (T - 1) : usableW;

    // Layout helpers
    const nodeX  = (t) => padX + t * tokW;
    const rowY   = (r) => H - padX / 2 - r * rowH;
    const nodeR  = Math.min(tokW * 0.36, 13);

    // ── Draw connection lines (residual + attention) ──
    if (data) {
      // Residual connections (vertical, thin grey)
      for (let t = 0; t < T; t++) {
        const x = nodeX(t);
        ctx.strokeStyle = 'rgba(80,80,140,0.18)';
        ctx.lineWidth   = 1;
        ctx.beginPath();
        ctx.moveTo(x, rowY(0));
        ctx.lineTo(x, rowY(nRows - 1));
        ctx.stroke();
      }

      // Attention arcs (last generated token attending to context)
      const lastBlock = data.blocks[data.blocks.length - 1];
      if (lastBlock && T > 1) {
        const lastT    = T - 1;
        const meanAttn = lastBlock.attnMean[lastT];  // (T) — last token's attention
        const maxA     = Math.max(...meanAttn.slice(0, T), 0.001);

        for (let j = 0; j < T; j++) {
          const w = meanAttn[j] / maxA;
          if (w < 0.05) continue;

          const x1 = nodeX(lastT), y1 = rowY(1.3);
          const x2 = nodeX(j),     y2 = rowY(1.3);
          const cp  = rowY(0.4);   // control point

          ctx.strokeStyle = `rgba(0,180,255,${w * 0.7})`;
          ctx.lineWidth   = w * 3;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.quadraticCurveTo((x1 + x2) / 2, cp, x2, y2);
          ctx.stroke();
        }
      }
    }

    // ── Draw nodes ──

    // Row 0: Input tokens
    for (let t = 0; t < T; t++) {
      const x   = nodeX(t);
      const y   = rowY(0);
      const ch  = tokens[t] || '?';
      const mag = data ? vecMag(data.embedSum[t]) : 0;
      const s   = data ? rowStats(data.blocks.map(b => b.res2[t] || [0])) : null;
      const act = s ? 0.4 : 0;

      // Token box
      ctx.fillStyle   = `rgba(0,100,200,${0.25 + act * 0.4})`;
      ctx.strokeStyle = `rgba(0,153,255,${0.5 + act * 0.4})`;
      ctx.lineWidth   = 1.5;
      const bw = Math.max(nodeR * 1.6, 16);
      this._roundRect(x - bw / 2, y - 8, bw, 18, 4);

      // Char label
      ctx.fillStyle = '#c8d8ff';
      ctx.font      = '10px JetBrains Mono';
      ctx.textAlign = 'center';
      ctx.fillText(ch === '\n' ? '↵' : ch, x, y + 5);
    }

    // Rows 1…nLayers: Transformer block outputs
    if (data) {
      for (let li = 0; li < data.blocks.length; li++) {
        const bl   = data.blocks[li];
        const row  = li + 1;
        const { mn, range } = rowStats(bl.res2);

        for (let t = 0; t < T; t++) {
          const x   = nodeX(t);
          const y   = rowY(row);
          const v01 = norm01(vecMag(bl.res2[t]), 0, range || 1);

          // Node circle
          const grd = ctx.createRadialGradient(x, y, 0, x, y, nodeR);
          grd.addColorStop(0,   residColor(Math.min(v01 * 1.5, 1)));
          grd.addColorStop(0.7, residColor(v01 * 0.7));
          grd.addColorStop(1,   'rgba(0,0,0,0)');

          ctx.beginPath();
          ctx.arc(x, y, nodeR, 0, Math.PI * 2);
          ctx.fillStyle = grd;
          ctx.fill();
          ctx.strokeStyle = `rgba(120,80,255,${0.3 + v01 * 0.5})`;
          ctx.lineWidth   = 1;
          ctx.stroke();
        }

        // Layer label
        ctx.fillStyle = 'rgba(153,68,255,0.65)';
        ctx.font      = '9px Orbitron';
        ctx.textAlign = 'left';
        ctx.fillText(`B${li + 1}`, 2, rowY(row) + 4);
      }
    }

    // Row N+1: Output probabilities (top-8 tokens)
    if (data && data.probs) {
      const top = data.probs
        .map((p, i) => ({ p, i }))
        .sort((a, b) => b.p - a.p)
        .slice(0, Math.min(T, 8));

      const maxP = top[0]?.p || 1;
      const barH = Math.max(rowH * 0.5, 10);
      const topY = rowY(nRows - 1);

      top.forEach(({ p, i }, idx) => {
        const x  = padX + idx * (usableW / (top.length - 1 || 1));
        const w  = (p / maxP) * tokW * 0.85;
        const h  = barH * (p / maxP);

        ctx.fillStyle   = `rgba(0,255,136,${0.25 + p / maxP * 0.6})`;
        ctx.strokeStyle = `rgba(0,255,136,${0.5 + p / maxP * 0.4})`;
        ctx.lineWidth   = 1;
        this._roundRect(x - w / 2, topY - h, w, h, 3);

        ctx.fillStyle = 'rgba(0,255,136,0.8)';
        ctx.font      = '9px JetBrains Mono';
        ctx.textAlign = 'center';
        const ch = this._gptRef?.ch(i) || '?';
        ctx.fillText(ch === '\n' ? '↵' : ch, x, topY + 11);
        ctx.fillStyle = 'rgba(0,255,136,0.4)';
        ctx.fillText((p * 100).toFixed(0) + '%', x, topY + 21);
      });
    }

    // Labels
    ctx.fillStyle = 'rgba(80,80,130,0.55)';
    ctx.font      = '8px JetBrains Mono';
    ctx.textAlign = 'left';
    ctx.fillText('INPUT TOKENS', 2, rowY(0) + 14);
    ctx.fillText('OUTPUT PROBS', 2, rowY(nRows - 1) + 5);
  }

  // Animate a forward pass (pulse from bottom to top)
  animateForward(data, tokens, onDone) {
    this.pulseOn = true;
    this.pulseT  = 0;
    const nRows  = (data?.blocks?.length || 3) + 2;
    const step   = 0.025;
    const self   = this;

    const tick = () => {
      self.draw(data, tokens);
      const H    = self.canvas.height;
      const padX = 28;
      const rowH = H / (nRows + 0.5);
      const rowY = (r) => H - padX / 2 - r * rowH;
      const t01  = self.pulseT;

      // Pulse glow across current row
      const curRow = t01 * (nRows - 1);
      const y      = rowY(curRow);

      const grd = self.ctx.createLinearGradient(0, y - 20, 0, y + 20);
      grd.addColorStop(0,   'rgba(0,255,136,0)');
      grd.addColorStop(0.5, `rgba(0,255,136,${0.25 * Math.sin(t01 * Math.PI)})`);
      grd.addColorStop(1,   'rgba(0,255,136,0)');
      self.ctx.fillStyle = grd;
      self.ctx.fillRect(0, y - 20, self.canvas.width, 40);

      self.pulseT += step;
      if (self.pulseT < 1) {
        self.animId = requestAnimationFrame(tick);
      } else {
        self.pulseOn = false;
        self.draw(data, tokens);
        if (onDone) onDone();
      }
    };

    if (this.animId) cancelAnimationFrame(this.animId);
    this.animId = requestAnimationFrame(tick);
  }

  _roundRect(x, y, w, h, r) {
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  setGPTRef(gpt) { this._gptRef = gpt; }
}

// ─────────────────────────────────────────────────────────────────
// ATTENTION GRID
//
// Shows n_layers × n_heads attention matrices simultaneously.
// Each matrix: T×T grid of colored cells.
// Last generated token's row highlighted.
// ─────────────────────────────────────────────────────────────────

class AttentionGrid {
  constructor(containerId) {
    this.container = document.getElementById(containerId);
    this.lastData  = null;
    this.lastT     = 0;
  }

  draw(blocks, contextLen, highlightT = -1) {
    if (!this.container) return;
    this.lastData = { blocks, contextLen, highlightT };

    const T        = Math.min(contextLen, 24);  // cap at 24 for readability
    const nLayers  = blocks.length;
    const nHeads   = blocks[0].attn.length;

    this.container.innerHTML = '';

    // Layer headers
    for (let li = 0; li < nLayers; li++) {
      const layerDiv = document.createElement('div');
      layerDiv.className = 'ag-layer';

      const title = document.createElement('div');
      title.className   = 'ag-layer-title';
      title.textContent = `BLOCK ${li + 1}`;
      layerDiv.appendChild(title);

      const headsRow = document.createElement('div');
      headsRow.className = 'ag-heads-row';

      for (let hi = 0; hi < nHeads; hi++) {
        const attn = blocks[li].attn[hi];  // (full_T, full_T)

        const headDiv = document.createElement('div');
        headDiv.className = 'ag-head';

        const headTitle = document.createElement('div');
        headTitle.className   = 'ag-head-title';
        headTitle.textContent = `Head ${hi + 1}`;
        headDiv.appendChild(headTitle);

        // Canvas for this attention matrix
        const cellSize = Math.max(3, Math.min(14, Math.floor(160 / T)));
        const cvs      = document.createElement('canvas');
        cvs.width  = T * cellSize;
        cvs.height = T * cellSize;
        cvs.style.cssText = 'display:block;border-radius:3px';

        const c = cvs.getContext('2d');

        for (let i = 0; i < T; i++) {
          for (let j = 0; j < T; j++) {
            const w = attn[i] ? (attn[i][j] || 0) : 0;
            c.fillStyle = attnColor(Math.min(w * 2.5, 1));  // boost contrast
            c.fillRect(j * cellSize, i * cellSize, cellSize, cellSize);
          }
        }

        // Highlight last row (current token generating)
        const ht = Math.min(T - 1, highlightT >= 0 ? highlightT : T - 1);
        if (ht >= 0 && ht < T) {
          c.strokeStyle = 'rgba(0,255,136,0.8)';
          c.lineWidth   = 1.5;
          c.strokeRect(0, ht * cellSize, T * cellSize, cellSize);
        }

        headDiv.appendChild(cvs);

        // Entropy of last row
        const row = attn[ht] || [];
        let entropy = 0;
        for (let j = 0; j < T; j++) {
          const p = row[j] || 0;
          if (p > 0) entropy -= p * Math.log2(p);
        }
        const entDiv = document.createElement('div');
        entDiv.className   = 'ag-entropy';
        entDiv.textContent = `H=${entropy.toFixed(1)}`;
        entDiv.title       = 'Entropy of attention (higher = more spread)';
        headDiv.appendChild(entDiv);

        headsRow.appendChild(headDiv);
      }

      layerDiv.appendChild(headsRow);
      this.container.appendChild(layerDiv);
    }
  }
}

// ─────────────────────────────────────────────────────────────────
// PROBABILITY CHART
//
// Horizontal bar chart of top-K next token probabilities.
// Animated bar widths. Shows raw vs sampled distribution.
// ─────────────────────────────────────────────────────────────────

class ProbChart {
  constructor(containerId) {
    this.container = document.getElementById(containerId);
    this._bars     = [];
  }

  draw(probs, topK = 32, highlightId = -1) {
    if (!this.container) return;

    const top = probs
      .map((p, i) => ({ p, i }))
      .sort((a, b) => b.p - a.p)
      .slice(0, topK);

    const maxP = top[0]?.p || 1;

    // First render: build DOM
    if (this._bars.length !== top.length) {
      this.container.innerHTML = '';
      this._bars = top.map(() => {
        const row = document.createElement('div');
        row.className = 'pc-row';

        const lbl = document.createElement('span');
        lbl.className = 'pc-lbl';
        const bar = document.createElement('div');
        bar.className = 'pc-bar-wrap';
        const fill = document.createElement('div');
        fill.className = 'pc-fill';
        bar.appendChild(fill);
        const val = document.createElement('span');
        val.className = 'pc-val';

        row.appendChild(lbl);
        row.appendChild(bar);
        row.appendChild(val);
        this.container.appendChild(row);
        return { row, lbl, fill, val };
      });
    }

    top.forEach(({ p, i }, idx) => {
      const { row, lbl, fill, val } = this._bars[idx];
      const pct = (p / maxP * 100).toFixed(1);
      const ch  = window._gptEngine?.ch(i) ?? '?';

      lbl.textContent = ch === '\n' ? '↵' : (ch === ' ' ? '·' : ch);
      lbl.style.color = i === highlightId ? '#00ff88' : '#8080b0';
      fill.style.width = pct + '%';
      fill.style.background = i === highlightId
        ? 'linear-gradient(90deg, #00ff88, #00aa55)'
        : 'linear-gradient(90deg, #0099ff, #0055aa)';
      val.textContent = (p * 100).toFixed(2) + '%';
      row.classList.toggle('pc-row-top', i === highlightId);
    });
  }
}

// ─────────────────────────────────────────────────────────────────
// ACTIVATION MAP
//
// Heatmap of FFN activations per layer.
// Rows = token positions, Cols = FFN neurons (first 64 shown).
// Color = activation magnitude (GELU output).
// ─────────────────────────────────────────────────────────────────

class ActivationMap {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx    = this.canvas ? this.canvas.getContext('2d') : null;
  }

  draw(blocks, contextLen) {
    if (!this.canvas || !this.ctx) return;
    const T       = Math.min(contextLen, 20);
    const nLayers = blocks.length;
    const nNeur   = Math.min(blocks[0]?.ffPost[0]?.length || 0, 64);

    if (!nNeur) return;

    const cellW = Math.floor(this.canvas.width / nNeur);
    const cellH = Math.floor(this.canvas.height / (nLayers * T + nLayers - 1));
    const cellWf = this.canvas.width / nNeur;
    const cellHf = Math.max(2, this.canvas.height / (nLayers * (T + 0.5)));

    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    for (let li = 0; li < nLayers; li++) {
      const ffPost = blocks[li].ffPost;  // (T_full, d_ff)
      const yBase  = li * (T * cellHf + cellHf * 0.7);

      // Layer label
      this.ctx.fillStyle = 'rgba(153,68,255,0.55)';
      this.ctx.font      = '8px Orbitron';
      this.ctx.fillText(`B${li + 1}`, 0, yBase + cellHf * 0.55);

      // Find max activation for normalization
      let maxAct = 0;
      for (let t = 0; t < T; t++)
        for (let n = 0; n < nNeur; n++)
          maxAct = Math.max(maxAct, Math.abs(ffPost[t]?.[n] || 0));
      if (!maxAct) maxAct = 1;

      for (let t = 0; t < T; t++) {
        const y = yBase + t * cellHf + cellHf * 0.7;
        for (let n = 0; n < nNeur; n++) {
          const v    = ffPost[t]?.[n] || 0;
          const v01  = Math.min(Math.abs(v) / maxAct, 1);
          const x    = n * cellWf;
          this.ctx.fillStyle = v > 0 ? actColor(v01) : `rgba(100,0,30,${v01 * 0.8})`;
          this.ctx.fillRect(x, y, cellWf - 0.5, cellHf - 0.5);
        }
      }
    }
  }

  resize(w, h) {
    if (!this.canvas) return;
    this.canvas.width  = w;
    this.canvas.height = h;
  }
}

// ─────────────────────────────────────────────────────────────────
// RESIDUAL STREAM VISUALIZER
//
// Shows how the hidden state (residual stream) magnitude changes
// through each layer for each token position.
// ─────────────────────────────────────────────────────────────────

class ResidualVis {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx    = this.canvas ? this.canvas.getContext('2d') : null;
  }

  draw(data, contextLen) {
    if (!this.canvas || !this.ctx || !data) return;
    const ctx  = this.ctx;
    const W    = this.canvas.width, H = this.canvas.height;
    const T    = Math.min(contextLen, 28);
    const nL   = data.blocks.length + 1;  // +1 for embed
    ctx.clearRect(0, 0, W, H);

    const padL = 30, padB = 24, padT = 10;
    const gW = W - padL - 10, gH = H - padB - padT;
    const colW = gW / Math.max(T - 1, 1);

    // Collect magnitudes: [layer][token] → magnitude
    const mags = [];
    // Layer 0 = embeddings
    mags.push(data.embedSum.map((r, t) => t < T ? vecMag(r) : 0));
    // Layers 1…N = block outputs
    data.blocks.forEach(bl => {
      mags.push(bl.res2.map((r, t) => t < T ? vecMag(r) : 0));
    });

    const allMags  = mags.flat().filter((_, i, a) => i < T * nL);
    const maxMag   = Math.max(...allMags, 1);

    const colors = ['#0099ff', '#00cc88', '#9944ff', '#ff6633', '#ffcc00'];

    // Draw lines per layer
    for (let li = 0; li < nL; li++) {
      const col = colors[li % colors.length];
      ctx.strokeStyle = col;
      ctx.lineWidth   = 1.5;
      ctx.globalAlpha = 0.7;
      ctx.beginPath();
      for (let t = 0; t < T; t++) {
        const x = padL + t * colW;
        const y = padT + gH - (mags[li][t] / maxMag) * gH;
        t === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Dots
      for (let t = 0; t < T; t++) {
        const x = padL + t * colW;
        const y = padT + gH - (mags[li][t] / maxMag) * gH;
        ctx.fillStyle   = col;
        ctx.globalAlpha = 0.85;
        ctx.beginPath();
        ctx.arc(x, y, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;

    // Axes
    ctx.strokeStyle = 'rgba(80,80,140,0.4)';
    ctx.lineWidth   = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + gH);
    ctx.lineTo(padL + gW, padT + gH);
    ctx.stroke();

    // Token labels on X axis
    ctx.fillStyle = 'rgba(120,120,180,0.6)';
    ctx.font      = '8px JetBrains Mono';
    ctx.textAlign = 'center';
    for (let t = 0; t < T; t += Math.ceil(T / 16)) {
      const x  = padL + t * colW;
      const ch = window._gptEngine?.ch(data.tokens?.[t]) ?? '?';
      ctx.fillText(ch === '\n' ? '↵' : (ch === ' ' ? '·' : ch), x, padT + gH + 13);
    }

    // Legend
    const labels = ['Embed', ...data.blocks.map((_, i) => `B${i+1}`)];
    labels.forEach((lbl, li) => {
      ctx.fillStyle = colors[li % colors.length];
      ctx.font      = '8px JetBrains Mono';
      ctx.textAlign = 'left';
      ctx.fillRect(padL + li * 44, 0, 10, 6);
      ctx.fillText(lbl, padL + li * 44 + 13, 7);
    });
  }
}

// ─────────────────────────────────────────────────────────────────
// GENERATION DISPLAY
//
// Shows generated text with interactive tokens.
// Hover / click → show attention attribution for that token.
// ─────────────────────────────────────────────────────────────────

class GenerationDisplay {
  constructor(containerId) {
    this.container  = document.getElementById(containerId);
    this.history    = [];   // [{tokenId, token, blocks}]
    this.promptLen  = 0;
    this._onHover   = null;
  }

  setPrompt(text) {
    this.history   = [];
    this.promptLen = text.length;
    this.container.innerHTML = '';

    const promptSpan       = document.createElement('span');
    promptSpan.className   = 'gd-prompt';
    promptSpan.textContent = text;
    this.container.appendChild(promptSpan);
  }

  addToken(stepData) {
    this.history.push(stepData);
    const span = document.createElement('span');
    span.className = 'gd-token gd-new';
    const ch = stepData.token;
    span.textContent = ch === '\n' ? '↵\n' : (ch === ' ' ? '\u00b7' : ch);
    span.title = `token: ${JSON.stringify(ch)} (id ${stepData.tokenId}) p=${(stepData.rawProbs[stepData.tokenId]*100).toFixed(1)}%`;

    const idx = this.history.length - 1;
    span.addEventListener('mouseenter', () => {
      document.querySelectorAll('.gd-token').forEach((s, i) => {
        s.style.background = '';
        s.style.color      = '';
      });
      // Highlight based on attention to this token's context
      if (stepData.blocks && stepData.contextIds) {
        const lastBlock = stepData.blocks[stepData.blocks.length - 1];
        const lastT     = stepData.contextIds.length - 1;
        const meanAttn  = lastBlock.attnMean[lastT];
        if (meanAttn) {
          const maxA = Math.max(...meanAttn, 0.001);
          const allTokenSpans = document.querySelectorAll('.gd-token');
          allTokenSpans.forEach((s, i) => {
            const contextIdx = stepData.contextIds.length - allTokenSpans.length + i;
            const w = (meanAttn[contextIdx] || 0) / maxA;
            s.style.background = `rgba(0,153,255,${w * 0.5})`;
          });
        }
      }
      if (this._onHover) this._onHover(stepData, idx);
    });

    span.addEventListener('mouseleave', () => {
      document.querySelectorAll('.gd-token').forEach(s => {
        s.style.background = '';
        s.style.color      = '';
      });
    });

    this.container.appendChild(span);
    this.container.scrollTop = this.container.scrollHeight;

    // Fade in animation
    requestAnimationFrame(() => span.classList.remove('gd-new'));
  }

  clear() {
    this.history = [];
    const prompt = this.container.querySelector('.gd-prompt');
    this.container.innerHTML = '';
    if (prompt) this.container.appendChild(prompt);
  }

  onHover(fn) { this._onHover = fn; }
}

// ─────────────────────────────────────────────────────────────────
// QK MATRIX VIEWER
//
// Shows Q @ K^T / sqrt(dk) before softmax for one head.
// Raw scores reveal what the model "wants to attend to".
// ─────────────────────────────────────────────────────────────────

class QKViewer {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx    = this.canvas ? this.canvas.getContext('2d') : null;
  }

  draw(block, headIdx, contextLen, tokens) {
    if (!this.ctx || !block) return;
    const T    = Math.min(contextLen, 24);
    const ctx  = this.ctx;
    const W    = this.canvas.width, H = this.canvas.height;
    const cell = Math.min(Math.floor(W / T), Math.floor(H / T));

    ctx.clearRect(0, 0, W, H);

    // Reconstruct raw scores from Q, K
    const Q = block.Q, K = block.K;
    const dk = Q[0].length / block.attn.length;
    const s  = headIdx * dk, e = s + dk;
    const scale = Math.sqrt(dk);

    // Compute scores
    let mn = Infinity, mx = -Infinity;
    const scores = [];
    for (let i = 0; i < T; i++) {
      scores[i] = [];
      for (let j = 0; j < T; j++) {
        if (j > i) { scores[i][j] = null; continue; }
        let dot = 0;
        for (let d = s; d < e; d++) dot += Q[i][d] * K[j][d];
        dot /= scale;
        scores[i][j] = dot;
        mn = Math.min(mn, dot);
        mx = Math.max(mx, dot);
      }
    }
    const range = mx - mn || 1;

    for (let i = 0; i < T; i++) {
      for (let j = 0; j < T; j++) {
        const v = scores[i][j];
        if (v === null) {
          ctx.fillStyle = 'rgba(15,5,30,0.9)';
        } else {
          const v01 = (v - mn) / range;
          ctx.fillStyle = attnColor(v01);
        }
        ctx.fillRect(j * cell, i * cell, cell - 0.5, cell - 0.5);
      }
    }

    // Axis labels
    if (tokens && cell >= 6) {
      ctx.fillStyle = 'rgba(180,180,220,0.7)';
      ctx.font      = `${Math.min(cell - 2, 9)}px JetBrains Mono`;
      ctx.textAlign = 'center';
      for (let t = 0; t < T; t++) {
        const ch = tokens[t] === '\n' ? '↵' : (tokens[t] === ' ' ? '·' : tokens[t]);
        if (ch) {
          ctx.fillText(ch, t * cell + cell / 2, T * cell + 10);
          ctx.fillText(ch, -8, t * cell + cell / 2 + 3);
        }
      }
    }
  }
}
