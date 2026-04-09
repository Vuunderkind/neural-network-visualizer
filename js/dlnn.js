/**
 * ╔══════════════════════════════════════════════════════════════╗
 * ║  DEEP LEARNING NEURAL NETWORK — Pure JavaScript             ║
 * ║  Fully configurable architecture, trains in browser         ║
 * ║  Returns complete intermediate state for visualization      ║
 * ╚══════════════════════════════════════════════════════════════╝
 */

// ─────────────────────────────────────────────────────────────────
// MATH UTILITIES
// ─────────────────────────────────────────────────────────────────

function randn() {
  // Box-Muller transform
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

// ─────────────────────────────────────────────────────────────────
// ACTIVATIONS
// ─────────────────────────────────────────────────────────────────

const ACT = {
  relu:      { f: x => Math.max(0, x),   d: x => x > 0 ? 1 : 0 },
  leakyrelu: { f: x => x > 0 ? x : 0.1*x, d: x => x > 0 ? 1 : 0.1 },
  sigmoid:   { f: x => sigmoid(x),        d: x => { const s=sigmoid(x); return s*(1-s); } },
  tanh:      { f: x => Math.tanh(x),      d: x => 1 - Math.tanh(x)**2 },
  gelu: {
    f: x => 0.5*x*(1+Math.tanh(Math.sqrt(2/Math.PI)*(x+0.044715*x**3))),
    d: x => {
      const t = Math.tanh(Math.sqrt(2/Math.PI)*(x+0.044715*x**3));
      return 0.5*(1+t)+0.5*x*(1-t*t)*Math.sqrt(2/Math.PI)*(1+3*0.044715*x**2);
    }
  },
  linear:  { f: x => x, d: () => 1 },
  swish:   { f: x => x*sigmoid(x), d: x => { const s=sigmoid(x); return s+x*s*(1-s); } },
  elu:     { f: x => x >= 0 ? x : (Math.exp(x)-1), d: x => x >= 0 ? 1 : Math.exp(x) },
};

// ─────────────────────────────────────────────────────────────────
// LAYER
// ─────────────────────────────────────────────────────────────────

class DenseLayer {
  constructor(nIn, nOut, activation = 'relu') {
    this.nIn  = nIn;
    this.nOut = nOut;
    this.act  = activation;
    this._init();
  }

  _init() {
    // He init for relu-family, Xavier for others
    const needsHe = ['relu','leakyrelu','gelu','swish','elu'].includes(this.act);
    const scale   = needsHe ? Math.sqrt(2.0/this.nIn) : Math.sqrt(1.0/this.nIn);

    this.W = Array.from({length: this.nIn},  () =>
             Array.from({length: this.nOut}, () => randn() * scale));
    this.b = new Array(this.nOut).fill(0);

    // Accumulated gradients (sum over batch)
    this.gW = Array.from({length: this.nIn}, () => new Array(this.nOut).fill(0));
    this.gb = new Array(this.nOut).fill(0);

    // Adam moments
    this.mW = Array.from({length: this.nIn}, () => new Array(this.nOut).fill(0));
    this.vW = Array.from({length: this.nIn}, () => new Array(this.nOut).fill(0));
    this.mb = new Array(this.nOut).fill(0);
    this.vb = new Array(this.nOut).fill(0);

    // Last gradient norms (for gradient flow viz)
    this.gradNormVal  = 0;
    this.weightNorm   = 0;
  }

  // Forward pass for one sample vector x (length nIn)
  // Returns { z: pre-act, a: post-act }
  forward(x) {
    const fn = ACT[this.act].f;
    const z  = new Array(this.nOut).fill(0);
    for (let j = 0; j < this.nOut; j++) {
      for (let i = 0; i < this.nIn; i++) z[j] += x[i] * this.W[i][j];
      z[j] += this.b[j];
    }
    return { z, a: z.map(fn) };
  }

  // Backward pass: accumulates gradients (does NOT divide by batch size here)
  // da: d_loss / d_activation (length nOut)
  // z:  pre-activation from forward pass
  // x:  input to this layer (length nIn)
  // Returns: dx (d_loss / d_x, length nIn)
  backward(da, z, x) {
    const dfn = ACT[this.act].d;
    // dz = da * f'(z)
    const dz = da.map((v, j) => v * dfn(z[j]));

    // Accumulate weight gradients
    for (let i = 0; i < this.nIn; i++)
      for (let j = 0; j < this.nOut; j++)
        this.gW[i][j] += x[i] * dz[j];
    for (let j = 0; j < this.nOut; j++) this.gb[j] += dz[j];

    // Propagate gradient to input
    const dx = new Array(this.nIn).fill(0);
    for (let i = 0; i < this.nIn; i++)
      for (let j = 0; j < this.nOut; j++)
        dx[i] += dz[j] * this.W[i][j];

    return dx;
  }

  // Adam optimizer step (call after full mini-batch)
  adamStep(t, lr, batchSize, wd = 0) {
    const β1 = 0.9, β2 = 0.999, ε = 1e-8;
    let gSumSq = 0;

    for (let i = 0; i < this.nIn; i++) {
      for (let j = 0; j < this.nOut; j++) {
        const g = this.gW[i][j] / batchSize + wd * this.W[i][j];
        gSumSq += g * g;
        this.mW[i][j] = β1*this.mW[i][j] + (1-β1)*g;
        this.vW[i][j] = β2*this.vW[i][j] + (1-β2)*g*g;
        this.W[i][j]  -= lr * (this.mW[i][j]/(1-β1**t)) / (Math.sqrt(this.vW[i][j]/(1-β2**t)) + ε);
        this.gW[i][j]  = 0;
      }
    }
    for (let j = 0; j < this.nOut; j++) {
      const g = this.gb[j] / batchSize;
      this.mb[j] = β1*this.mb[j] + (1-β1)*g;
      this.vb[j] = β2*this.vb[j] + (1-β2)*g*g;
      this.b[j]  -= lr * (this.mb[j]/(1-β1**t)) / (Math.sqrt(this.vb[j]/(1-β2**t)) + ε);
      this.gb[j]  = 0;
    }
    this.gradNormVal = Math.sqrt(gSumSq / batchSize);
    this.weightNorm  = Math.sqrt(this.W.flat().reduce((s,v)=>s+v*v,0));
  }

  sgdStep(lr, batchSize, momentum = 0) {
    // Accumulate momentum in mW
    let gSumSq = 0;
    for (let i = 0; i < this.nIn; i++) {
      for (let j = 0; j < this.nOut; j++) {
        const g = this.gW[i][j] / batchSize;
        gSumSq += g * g;
        this.mW[i][j] = momentum*this.mW[i][j] + (1-momentum)*g;
        this.W[i][j] -= lr * this.mW[i][j];
        this.gW[i][j] = 0;
      }
    }
    for (let j = 0; j < this.nOut; j++) {
      const g = this.gb[j] / batchSize;
      this.mb[j] = momentum*this.mb[j] + (1-momentum)*g;
      this.b[j] -= lr * this.mb[j];
      this.gb[j] = 0;
    }
    this.gradNormVal = Math.sqrt(gSumSq / batchSize);
    this.weightNorm  = Math.sqrt(this.W.flat().reduce((s,v)=>s+v*v,0));
  }

  zeroGrad() {
    for (let i = 0; i < this.nIn; i++)  this.gW[i].fill(0);
    this.gb.fill(0);
  }
}

// ─────────────────────────────────────────────────────────────────
// DEEP NEURAL NETWORK
// ─────────────────────────────────────────────────────────────────

class DLNN {
  constructor(layerDefs) {
    // layerDefs: [{nIn, nOut, act}, ...]
    this.layers     = layerDefs.map(d => new DenseLayer(d.nIn, d.nOut, d.act));
    this.step_t     = 0;  // Adam step counter
    this.epoch      = 0;
    this.lossHistory  = [];
    this.accHistory   = [];
  }

  // ── Forward pass: returns full state ──────────────────────────
  // state.activations[i] = activation AFTER layer i  (a[0] = input)
  // state.preacts[i]     = pre-activation (z) of layer i
  forward(x) {
    const activations = [x];    // a[0] = input
    const preacts     = [];

    let a = x;
    for (const layer of this.layers) {
      const { z, a: a2 } = layer.forward(a);
      preacts.push(z);
      activations.push(a2);
      a = a2;
    }

    return {
      activations,   // length = nLayers+1
      preacts,       // length = nLayers
      output: a,     // last activation
    };
  }

  // ── Compute predictions (no state, faster) ────────────────────
  predict(x) {
    let a = x;
    for (const l of this.layers) a = l.forward(a).a;
    return a;
  }

  // ── Softmax for output layer ──────────────────────────────────
  softmax(logits) {
    const mx = Math.max(...logits);
    const e  = logits.map(v => Math.exp(v - mx));
    const s  = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }

  // ── Loss functions ────────────────────────────────────────────

  // Binary cross-entropy (output layer: 1 sigmoid neuron)
  bceLoss(pred, target) {
    const p = Math.max(1e-7, Math.min(1-1e-7, pred[0]));
    return -(target * Math.log(p) + (1-target) * Math.log(1-p));
  }

  // Categorical cross-entropy (output: softmax)
  cceLoss(probs, target) {
    return -Math.log(Math.max(1e-7, probs[target]));
  }

  // MSE (regression)
  mseLoss(pred, target) {
    return (pred[0] - target) ** 2;
  }

  // ── Full backward pass ────────────────────────────────────────
  backward(state, target, lossType = 'bce') {
    const { activations, preacts, output } = state;
    const nL = this.layers.length;

    let dLoss;

    if (lossType === 'cce') {
      // Softmax + CCE combined gradient
      const probs = this.softmax(output);
      dLoss = probs.map((p, i) => p - (i === target ? 1 : 0));
    } else if (lossType === 'bce') {
      // Sigmoid + BCE combined gradient: pred - target
      const p = Math.max(1e-7, Math.min(1-1e-7, output[0]));
      dLoss = [p - target];
      // Since last layer is sigmoid, the combined grad is (pred-target)
      // We need to bypass the normal backward activation derivative
      // So set dz directly:
      const dz = [p - target];
      const x  = activations[nL - 1];
      const dx = this.layers[nL-1]._bceBackward(dz, x);
      // Fall through with dx as input gradient to previous layers
      let g = dx;
      for (let li = nL-2; li >= 0; li--) {
        g = this.layers[li].backward(g, preacts[li], activations[li]);
      }
      return;
    } else if (lossType === 'mse') {
      dLoss = [2 * (output[0] - target)];
    }

    // General backward through layers
    let g = dLoss;
    for (let li = nL - 1; li >= 0; li--) {
      g = this.layers[li].backward(g, preacts[li], activations[li]);
    }
  }

  // ── Mini-batch training step ──────────────────────────────────
  trainBatch(Xb, Yb, lr, optimizer = 'adam', lossType = 'cce', wd = 0) {
    this.step_t++;
    const bs = Xb.length;

    // Zero gradients
    this.layers.forEach(l => l.zeroGrad());

    let totalLoss = 0;
    let correct   = 0;

    for (let i = 0; i < bs; i++) {
      const state = this.forward(Xb[i]);
      totalLoss += this._computeLoss(state.output, Yb[i], lossType);
      correct   += this._isCorrect(state.output, Yb[i], lossType);
      this._backward(state, Yb[i], lossType);
    }

    // Update weights
    for (const layer of this.layers) {
      if (optimizer === 'adam')  layer.adamStep(this.step_t, lr, bs, wd);
      else                       layer.sgdStep(lr, bs, 0.9);
    }

    return {
      loss: totalLoss / bs,
      acc:  correct  / bs,
    };
  }

  _computeLoss(output, target, type) {
    if (type === 'cce') return this.cceLoss(this.softmax(output), target);
    if (type === 'bce') return this.bceLoss(output, target);
    return this.mseLoss(output, target);
  }

  _isCorrect(output, target, type) {
    if (type === 'cce') {
      const probs = this.softmax(output);
      return probs.indexOf(Math.max(...probs)) === target ? 1 : 0;
    }
    if (type === 'bce') {
      return (output[0] >= 0.5 ? 1 : 0) === target ? 1 : 0;
    }
    return 0;
  }

  _backward(state, target, type) {
    const { activations, preacts, output } = state;
    const nL = this.layers.length;
    let g;

    if (type === 'cce') {
      const probs = this.softmax(output);
      g = probs.map((p, i) => p - (i === target ? 1 : 0));
      // Last layer: linear (no activation derivative, combined with softmax)
      // We need to treat last layer as linear for CCE+softmax
      for (let li = nL - 1; li >= 0; li--) {
        if (li === nL - 1) {
          // Use dz directly as combined CE+softmax gradient
          const x = activations[li];
          const dx = new Array(x.length).fill(0);
          for (let i = 0; i < x.length; i++)
            for (let j = 0; j < g.length; j++) {
              this.layers[li].gW[i][j] += x[i] * g[j];
              dx[i] += g[j] * this.layers[li].W[i][j];
            }
          for (let j = 0; j < g.length; j++) this.layers[li].gb[j] += g[j];
          g = dx;
        } else {
          g = this.layers[li].backward(g, preacts[li], activations[li]);
        }
      }
    } else if (type === 'bce') {
      const p = Math.max(1e-7, Math.min(1-1e-7, output[0]));
      g = [p - target];
      for (let li = nL - 1; li >= 0; li--) {
        if (li === nL - 1) {
          const x = activations[li];
          const dx = new Array(x.length).fill(0);
          for (let i = 0; i < x.length; i++) {
            this.layers[li].gW[i][0] += x[i] * g[0];
            dx[i] += g[0] * this.layers[li].W[i][0];
          }
          this.layers[li].gb[0] += g[0];
          g = dx;
        } else {
          g = this.layers[li].backward(g, preacts[li], activations[li]);
        }
      }
    } else {
      g = [2 * (output[0] - target)];
      for (let li = nL - 1; li >= 0; li--) {
        g = this.layers[li].backward(g, preacts[li], activations[li]);
      }
    }
  }

  // Predict class for 2D data point
  predictClass(x) {
    const out = this.predict(x);
    if (out.length === 1) return out[0] >= 0.5 ? 1 : 0;
    const probs = this.softmax(out);
    return probs.indexOf(Math.max(...probs));
  }

  predictProb(x) {
    const out = this.predict(x);
    if (out.length === 1) return out[0];
    return Math.max(...this.softmax(out));
  }

  countParams() {
    return this.layers.reduce((s, l) => s + l.nIn*l.nOut + l.nOut, 0);
  }

  // Get gradient norms per layer (for gradient flow chart)
  getGradNorms() { return this.layers.map(l => l.gradNormVal); }
  getWeightNorms() { return this.layers.map(l => l.weightNorm); }

  // Get all weights for heatmap
  getWeights() {
    return this.layers.map(l => ({
      W:    l.W,
      b:    l.b,
      nIn:  l.nIn,
      nOut: l.nOut,
      act:  l.act,
    }));
  }
}

// ─────────────────────────────────────────────────────────────────
// DATASETS
// ─────────────────────────────────────────────────────────────────

const Datasets = {

  spiral(n = 150, noise = 0.15, nClasses = 3) {
    const X = [], Y = [];
    const perClass = Math.floor(n / nClasses);
    for (let c = 0; c < nClasses; c++) {
      for (let i = 0; i < perClass; i++) {
        const r = (i / perClass) * 1.0;
        const t = (i / perClass) * 4 * Math.PI + (2 * Math.PI * c / nClasses);
        X.push([r * Math.sin(t) + randn() * noise, r * Math.cos(t) + randn() * noise]);
        Y.push(c);
      }
    }
    return { X, Y, nClasses, name: 'Spiral' };
  },

  xor(n = 200, noise = 0.08) {
    const X = [], Y = [];
    for (let i = 0; i < n; i++) {
      const x1 = Math.random() * 2 - 1, x2 = Math.random() * 2 - 1;
      const y  = (x1 > 0) !== (x2 > 0) ? 1 : 0;
      X.push([x1 + randn()*noise, x2 + randn()*noise]);
      Y.push(y);
    }
    return { X, Y, nClasses: 2, name: 'XOR' };
  },

  circles(n = 200, noise = 0.1) {
    const X = [], Y = [];
    for (let i = 0; i < n; i++) {
      const r = Math.random() < 0.5 ? 0.3 : 0.9;
      const t = Math.random() * 2 * Math.PI;
      X.push([r*Math.cos(t) + randn()*noise, r*Math.sin(t) + randn()*noise]);
      Y.push(r < 0.6 ? 0 : 1);
    }
    return { X, Y, nClasses: 2, name: 'Circles' };
  },

  moons(n = 200, noise = 0.1) {
    const X = [], Y = [];
    for (let i = 0; i < n; i++) {
      const t = Math.random() * Math.PI;
      if (i < n/2) {
        X.push([Math.cos(t) + randn()*noise, Math.sin(t) + randn()*noise]);
        Y.push(0);
      } else {
        X.push([1-Math.cos(t) + randn()*noise, 1-Math.sin(t)-0.5 + randn()*noise]);
        Y.push(1);
      }
    }
    return { X, Y, nClasses: 2, name: 'Moons' };
  },

  gaussian(n = 200, noise = 0.25) {
    const X = [], Y = [];
    const centers = [[-0.7,-0.7], [0.7,0.7], [-0.7,0.7], [0.7,-0.7]];
    for (let i = 0; i < n; i++) {
      const c = centers[i % centers.length];
      X.push([c[0]+randn()*noise, c[1]+randn()*noise]);
      Y.push(i % centers.length < 2 ? 0 : 1);
    }
    return { X, Y, nClasses: 2, name: 'Gaussian' };
  },

  // Normalize data to [-1, 1]
  normalize(data) {
    let mx = -Infinity, mn = Infinity;
    data.X.forEach(x => x.forEach(v => { mx = Math.max(mx,v); mn = Math.min(mn,v); }));
    const range = Math.max(mx - mn, 0.001);
    const center = (mx + mn) / 2;
    return {
      ...data,
      X: data.X.map(x => x.map(v => (v - center) / (range / 2))),
    };
  }
};
