/* ============================================================
   dlnn_vis.js  —  DLNN visualization components
   ============================================================ */

/* ── colour palettes ─────────────────────────────────────── */
const CLASS_COLORS = [
  '#4fc3f7','#ef5350','#66bb6a','#ffa726',
  '#ab47bc','#26c6da','#ff7043','#8d6e63',
];
const BG_COLORS = [
  'rgba(79,195,247,.25)','rgba(239,83,80,.25)',
  'rgba(102,187,106,.25)','rgba(255,167,38,.25)',
  'rgba(171,71,188,.25)','rgba(38,198,218,.25)',
  'rgba(255,112,67,.25)','rgba(141,110,99,.25)',
];

/* ── DecisionBoundary ─────────────────────────────────────── */
class DecisionBoundary {
  constructor(canvasId) {
    this.cvs = document.getElementById(canvasId);
    this.ctx = this.cvs.getContext('2d');
    this._pts = null;
    this._bd  = null;
  }

  resize() {
    const r = this.cvs.getBoundingClientRect();
    this.cvs.width  = r.width  || 400;
    this.cvs.height = r.height || 400;
    this._draw();
  }

  update(boundary, pts) {
    this._bd  = boundary;
    this._pts = pts;
    this._draw();
  }

  _draw() {
    const { cvs, ctx } = this;
    ctx.clearRect(0, 0, cvs.width, cvs.height);
    if (!this._bd) return;

    const { classes, prob, res } = this._bd;
    const W = cvs.width, H = cvs.height;
    const cw = W / res, ch = H / res;

    // background grid
    for (let i = 0; i < res * res; i++) {
      const col = classes[i], p = prob[i];
      const cx = (i % res) * cw, cy = Math.floor(i / res) * ch;
      const base = CLASS_COLORS[col % CLASS_COLORS.length];
      ctx.globalAlpha = 0.15 + p * 0.5;
      ctx.fillStyle = base;
      ctx.fillRect(cx, cy, cw + 1, ch + 1);
    }
    ctx.globalAlpha = 1;

    if (!this._pts) return;
    const { X, Y } = this._pts;

    // data points
    const r2 = Math.min(W, H) * 0.012;
    for (let i = 0; i < X.length; i++) {
      const [px, py] = X[i];
      const sx = ((px + 1.5) / 3) * W;
      const sy = H - ((py + 1.5) / 3) * H;
      ctx.beginPath();
      ctx.arc(sx, sy, r2, 0, Math.PI * 2);
      ctx.fillStyle = CLASS_COLORS[Y[i] % CLASS_COLORS.length];
      ctx.strokeStyle = '#111';
      ctx.lineWidth = 1;
      ctx.fill(); ctx.stroke();
    }
  }
}

/* ── NetworkDiagram ──────────────────────────────────────── */
class NetworkDiagram {
  constructor(canvasId) {
    this.cvs = document.getElementById(canvasId);
    this.ctx = this.cvs.getContext('2d');
    this._acts    = null;
    this._weights = null;
  }

  resize() {
    const r = this.cvs.getBoundingClientRect();
    this.cvs.width  = r.width  || 500;
    this.cvs.height = r.height || 280;
    this._draw();
  }

  update(sampleActs, weights) {
    this._acts    = sampleActs;   // list of lists (layer activations incl. input)
    this._weights = weights;      // list of {W, b, ...}
    this._draw();
  }

  _draw() {
    const { cvs, ctx } = this;
    ctx.clearRect(0, 0, cvs.width, cvs.height);
    if (!this._acts) return;

    const acts    = this._acts;
    const W       = cvs.width, H = cvs.height;
    const nLayers = acts.length;
    const PAD     = 30;

    const layerX = i => PAD + (i / (nLayers - 1)) * (W - 2 * PAD);

    // compute node positions
    const nodes = acts.map((layer, li) => {
      const n = layer.length;
      const maxNodes = 16;
      const show = Math.min(n, maxNodes);
      return Array.from({ length: show }, (_, ni) => {
        const ry = (ni + 0.5) / show;
        return {
          x: layerX(li),
          y: PAD + ry * (H - 2 * PAD),
          val: layer[ni] ?? 0,
          orig_i: ni,
        };
      });
    });

    // draw edges (only between adjacent layers, weight-coloured)
    if (this._weights) {
      for (let li = 0; li < nodes.length - 1; li++) {
        const Wmat = this._weights[li]?.W;
        if (!Wmat) continue;
        const src = nodes[li], dst = nodes[li + 1];
        for (const s of src) {
          for (const d of dst) {
            const w = (Wmat[s.orig_i] && Wmat[s.orig_i][d.orig_i]) ?? 0;
            const alpha = Math.min(0.7, Math.abs(w) * 0.3 + 0.05);
            const hue   = w > 0 ? 200 : 0;
            ctx.strokeStyle = `hsla(${hue},80%,60%,${alpha})`;
            ctx.lineWidth   = Math.min(2.5, Math.abs(w) * 0.4 + 0.2);
            ctx.beginPath();
            ctx.moveTo(s.x, s.y);
            ctx.lineTo(d.x, d.y);
            ctx.stroke();
          }
        }
      }
    }

    // draw nodes
    const R = Math.max(3, Math.min(10, H / 60));
    for (let li = 0; li < nodes.length; li++) {
      const layer = nodes[li];
      const allVals = layer.map(n => n.val);
      const mx = Math.max(...allVals.map(Math.abs), 1e-6);
      for (const n of layer) {
        const t    = n.val / mx;        // -1..1
        const hue  = t > 0 ? 120 : 0;  // green/red
        const sat  = 70, lig = 40 + Math.abs(t) * 30;
        ctx.beginPath();
        ctx.arc(n.x, n.y, R, 0, Math.PI * 2);
        ctx.fillStyle   = `hsl(${hue},${sat}%,${lig}%)`;
        ctx.strokeStyle = '#222';
        ctx.lineWidth   = 0.8;
        ctx.fill(); ctx.stroke();
      }
      // layer label
      const labels = li === 0 ? 'Input' : li === nodes.length - 1 ? 'Output' : `L${li}`;
      ctx.fillStyle = '#aaa';
      ctx.font = '10px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(labels, layerX(li), H - 6);
    }
  }
}

/* ── LossChart ───────────────────────────────────────────── */
class LossChart {
  constructor(canvasId) {
    this.cvs    = document.getElementById(canvasId);
    this.ctx    = this.cvs.getContext('2d');
    this._trLoss  = [];
    this._valLoss = [];
    this._trAcc   = [];
    this._valAcc  = [];
    this._mode    = 'loss'; // 'loss' | 'acc'
  }

  setMode(m) { this._mode = m; this._draw(); }
  resize() {
    const r = this.cvs.getBoundingClientRect();
    this.cvs.width  = r.width  || 400;
    this.cvs.height = r.height || 160;
    this._draw();
  }

  push(trLoss, valLoss, trAcc, valAcc) {
    this._trLoss.push(trLoss);
    this._valLoss.push(valLoss);
    this._trAcc.push(trAcc);
    this._valAcc.push(valAcc);
    this._draw();
  }

  reset() {
    this._trLoss = []; this._valLoss = [];
    this._trAcc  = []; this._valAcc  = [];
    this._draw();
  }

  _draw() {
    const { cvs, ctx } = this;
    const W = cvs.width, H = cvs.height;
    ctx.clearRect(0, 0, W, H);

    const useAcc = this._mode === 'acc';
    const tr  = useAcc ? this._trAcc  : this._trLoss;
    const val = useAcc ? this._valAcc : this._valLoss;
    if (tr.length < 2) return;

    const PAD = { t: 8, r: 8, b: 20, l: 36 };
    const pw = W - PAD.l - PAD.r;
    const ph = H - PAD.t - PAD.b;

    const allVals = [...tr, ...val];
    const mn = Math.min(...allVals);
    const mx = Math.max(...allVals, mn + 1e-6);

    const sx = i => PAD.l + (i / (tr.length - 1)) * pw;
    const sy = v => PAD.t + (1 - (v - mn) / (mx - mn)) * ph;

    // grid lines
    ctx.strokeStyle = '#333'; ctx.lineWidth = 0.5;
    for (let k = 0; k <= 4; k++) {
      const y = PAD.t + k * ph / 4;
      ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(W - PAD.r, y); ctx.stroke();
      const v = mx - k * (mx - mn) / 4;
      ctx.fillStyle = '#666'; ctx.font = '9px monospace'; ctx.textAlign = 'right';
      ctx.fillText(v.toFixed(3), PAD.l - 3, y + 3);
    }

    const line = (data, color) => {
      ctx.strokeStyle = color; ctx.lineWidth = 1.5;
      ctx.beginPath();
      data.forEach((v, i) => i === 0 ? ctx.moveTo(sx(i), sy(v)) : ctx.lineTo(sx(i), sy(v)));
      ctx.stroke();
    };

    line(tr,  useAcc ? '#66bb6a' : '#4fc3f7');
    line(val, useAcc ? '#aed581' : '#29b6f6');

    // legend
    ctx.font = '9px monospace'; ctx.textAlign = 'left';
    ctx.fillStyle = useAcc ? '#66bb6a' : '#4fc3f7';
    ctx.fillText('train', PAD.l + 4, PAD.t + 12);
    ctx.fillStyle = useAcc ? '#aed581' : '#29b6f6';
    ctx.fillText('val', PAD.l + 44, PAD.t + 12);
  }
}

/* ── GradientBar ─────────────────────────────────────────── */
class GradientBar {
  constructor(containerId) {
    this.el = document.getElementById(containerId);
  }

  update(gradNorms, weightNorms) {
    if (!this.el) return;
    const n = gradNorms.length;
    this.el.innerHTML = Array.from({ length: n }, (_, i) => {
      const g = gradNorms[i];
      const w = weightNorms[i];
      const gPct = Math.min(100, g * 200);
      const wPct = Math.min(100, w * 10);
      return `
        <div class="grad-row">
          <span class="grad-lbl">L${i + 1}</span>
          <div class="grad-track">
            <div class="grad-fill grad-fill--g" style="width:${gPct}%"></div>
            <span class="grad-val">${g.toFixed(4)}</span>
          </div>
          <div class="grad-track">
            <div class="grad-fill grad-fill--w" style="width:${wPct}%"></div>
            <span class="grad-val">${w.toFixed(3)}</span>
          </div>
        </div>`;
    }).join('');
  }
}

/* ── WeightHeatmap ───────────────────────────────────────── */
class WeightHeatmap {
  constructor(containerId) {
    this.el = document.getElementById(containerId);
  }

  update(weights) {
    if (!this.el || !weights) return;
    this.el.innerHTML = '';
    weights.forEach((lw, li) => {
      const W = lw.W;
      if (!W || !W.length) return;
      const rows = W.length, cols = W[0].length;
      const flat = W.flat();
      const mx   = Math.max(...flat.map(Math.abs), 1e-6);

      const canvas = document.createElement('canvas');
      canvas.width  = cols * 12;
      canvas.height = rows * 12 + 18;
      canvas.style.cssText = 'display:block;margin:4px auto;image-rendering:pixelated';
      const ctx = canvas.getContext('2d');

      // label
      ctx.fillStyle = '#aaa'; ctx.font = '10px monospace';
      ctx.fillText(`Layer ${li + 1}  (${rows}×${cols})`, 2, 12);

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const v = W[r][c] / mx;
          const h = v > 0 ? 200 : 0;
          const s = 70, l = 30 + Math.abs(v) * 40;
          ctx.fillStyle = `hsl(${h},${s}%,${l}%)`;
          ctx.fillRect(c * 12, 18 + r * 12, 11, 11);
        }
      }
      this.el.appendChild(canvas);
    });
  }
}
