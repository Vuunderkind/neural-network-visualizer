/**
 * ╔══════════════════════════════════════════════════════════════╗
 * ║  GPT TRANSFORMER — Pure JavaScript Inference Engine         ║
 * ║  Loads weights from gpt_model.json · No server required     ║
 * ╚══════════════════════════════════════════════════════════════╝
 *
 * Full forward pass with ALL intermediate states returned:
 *   embeddings, Q/K/V matrices, attention weights (every head,
 *   every layer), FFN pre/post-GELU activations, residuals,
 *   final logits and probability distribution.
 */

class GPT {

  constructor() {
    this.cfg   = null;
    this.W     = null;
    this.vocab = null;
    this.ready = false;
  }

  // ── Load weights ───────────────────────────────────────────────

  async load(modelPath = './gpt_model.json', tokPath = './gpt_tokenizer.json') {
    const [mr, tr] = await Promise.all([fetch(modelPath), fetch(tokPath)]);
    if (!mr.ok) throw new Error('gpt_model.json not found — run: python train_gpt.py');
    if (!tr.ok) throw new Error('gpt_tokenizer.json not found');

    this.W     = await mr.json();
    this.vocab = await tr.json();
    this.cfg   = this.W.config;
    this.ready = true;

    return {
      params:    this._countParams(),
      vocabSize: this.cfg.vocab_size,
      dModel:    this.cfg.d_model,
      nHeads:    this.cfg.n_heads,
      nLayers:   this.cfg.n_layers,
      dff:       this.cfg.d_ff,
      ctxLen:    this.cfg.context_len,
    };
  }

  // ── Tokenizer ──────────────────────────────────────────────────

  encode(text) { return [...text].map(c => this.vocab.stoi[c] ?? 0); }
  decode(ids)  { return ids.map(id => this.vocab.itos[String(id)] ?? '?').join(''); }
  ch(id)       { return this.vocab.itos[String(id)] ?? '?'; }

  // ── Math primitives ────────────────────────────────────────────

  // Matrix multiply: A (T×K) @ B (K×D) → (T×D)
  mm(A, B) {
    const T = A.length, K = B.length, D = B[0].length;
    const R = Array.from({length: T}, () => new Float64Array(D));
    for (let i = 0; i < T; i++)
      for (let k = 0; k < K; k++) {
        if (!A[i][k]) continue;
        const a = A[i][k];
        for (let j = 0; j < D; j++) R[i][j] += a * B[k][j];
      }
    return R;
  }

  // Add bias vector to each row
  bias(A, b) {
    for (let i = 0; i < A.length; i++)
      for (let j = 0; j < b.length; j++) A[i][j] += b[j];
    return A;
  }

  // Softmax over each row of a 2D array
  softmaxRows(M) {
    return M.map(row => {
      const mx  = Math.max(...row);
      const e   = row.map(v => Math.exp(v - mx));
      const s   = e.reduce((a, b) => a + b, 0);
      return e.map(v => v / s);
    });
  }

  // Softmax of 1D array
  softmax(arr) {
    const mx = Math.max(...arr);
    const e  = arr.map(v => Math.exp(v - mx));
    const s  = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }

  // GELU activation: x * Phi(x)
  gelu(row) {
    return Array.from(row).map(v =>
      0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v ** 3)))
    );
  }

  // Layer normalization
  layerNorm(x, g, b, eps = 1e-5) {
    return x.map(row => {
      const n   = row.length;
      const mu  = Array.from(row).reduce((a, v) => a + v, 0) / n;
      const v2  = Array.from(row).reduce((a, v) => a + (v - mu) ** 2, 0) / n;
      const std = Math.sqrt(v2 + eps);
      return Array.from(row).map((v, j) => g[j] * (v - mu) / std + b[j]);
    });
  }

  // Copy 2D array for snapshot
  snap(M) { return M.map(r => Array.from(r)); }

  // ── Full Forward Pass ──────────────────────────────────────────
  //
  // Returns an object with EVERY intermediate state:
  //   .tokens         — input token IDs
  //   .tokEmbeds      — token embeddings (T × d_model)
  //   .posEmbeds      — position embeddings (T × d_model)
  //   .embedSum       — tok + pos (T × d_model) — input to blocks
  //   .blocks[]       — per-block states:
  //     .Q, .K, .V    — projections (T × d_model)
  //     .attn[]       — attention weights per head (n_heads × T × T)
  //     .attnMean     — mean attention across heads (T × T)
  //     .attnOut      — (T × d_model)
  //     .res1         — after residual 1 (T × d_model)
  //     .ffPre        — before GELU (T × d_ff)
  //     .ffPost       — after GELU (T × d_ff)  ← which neurons fire
  //     .ffOut        — after W2 (T × d_model)
  //     .res2         — after residual 2 (T × d_model)
  //   .finalNorm      — after last LayerNorm (T × d_model)
  //   .logits         — (T × vocab_size)
  //   .probs          — softmax(logits[-1])  vocabulary probabilities

  forward(tokens) {
    const { d_model, n_heads, n_layers } = this.cfg;
    const T  = tokens.length;
    const dk = d_model / n_heads;
    const W  = this.W;

    // ── Causal mask (upper triangular = -inf) ──
    const mask = [];
    for (let i = 0; i < T; i++) {
      mask[i] = [];
      for (let j = 0; j < T; j++) mask[i][j] = j > i ? -1e9 : 0;
    }

    // ── Embedding layer ──
    const tokEmbeds = tokens.map(id => [...W.tok_emb[id]]);
    const posEmbeds = tokens.map((_, pos) => [...W.pos_emb[pos]]);
    let x = tokEmbeds.map((te, pos) => te.map((v, j) => v + posEmbeds[pos][j]));

    const out = {
      tokens,
      tokEmbeds: this.snap(tokEmbeds),
      posEmbeds: this.snap(posEmbeds),
      embedSum:  this.snap(x),
      blocks:    [],
    };

    // ── Transformer blocks ──
    for (let li = 0; li < n_layers; li++) {
      const bl = W.blocks[li];

      // Pre-LN before attention
      const xn1 = this.layerNorm(x, bl.g1, bl.b1);

      // Q, K, V projections
      const Q = this.bias(this.mm(xn1, bl.attn_Wq), bl.attn_bq);
      const K = this.bias(this.mm(xn1, bl.attn_Wk), bl.attn_bk);
      const V = this.bias(this.mm(xn1, bl.attn_Wv), bl.attn_bv);

      // Multi-head attention
      const headAttns = [];   // (n_heads, T, T) — attention weights
      const headOuts  = [];   // (n_heads, T, dk)

      for (let h = 0; h < n_heads; h++) {
        const s = h * dk, e = s + dk;

        // Extract head slice
        const Qh = Q.map(r => Array.from(r).slice(s, e));
        const Kh = K.map(r => Array.from(r).slice(s, e));
        const Vh = V.map(r => Array.from(r).slice(s, e));

        // Scaled dot-product scores (T×T)
        const scale  = Math.sqrt(dk);
        const scores = Qh.map((qi, i) =>
          Kh.map((kj, j) => {
            let dot = 0;
            for (let d = 0; d < dk; d++) dot += qi[d] * kj[d];
            return dot / scale + mask[i][j];
          })
        );

        const attn = this.softmaxRows(scores);  // (T×T)
        headAttns.push(attn);

        // Weighted value sum
        const headOut = [];
        for (let t = 0; t < T; t++) {
          headOut[t] = new Array(dk).fill(0);
          for (let s2 = 0; s2 < T; s2++) {
            for (let d = 0; d < dk; d++) headOut[t][d] += attn[t][s2] * Vh[s2][d];
          }
        }
        headOuts.push(headOut);
      }

      // Concat heads → (T, d_model)
      const concat = tokens.map((_, t) => {
        const row = [];
        headOuts.forEach(h => row.push(...h[t]));
        return row;
      });

      const attnOut = this.bias(this.mm(concat, bl.attn_Wo), bl.attn_bo);

      // Residual connection 1
      const res1 = x.map((xRow, t) => Array.from(xRow).map((v, j) => v + attnOut[t][j]));

      // Pre-LN before FFN
      const xn2 = this.layerNorm(res1, bl.g2, bl.b2);

      // Feed-Forward Network
      const ffPre  = this.bias(this.mm(xn2, bl.ff_W1), bl.ff_b1);    // (T, d_ff)
      const ffPost = ffPre.map(r => this.gelu(Array.from(r)));         // GELU activations
      const ffOut  = this.bias(this.mm(ffPost, bl.ff_W2), bl.ff_b2);  // (T, d_model)

      // Residual connection 2
      const res2 = res1.map((xRow, t) => Array.from(xRow).map((v, j) => v + ffOut[t][j]));
      x = res2;

      // Mean attention across all heads for summary view
      const attnMean = [];
      for (let i = 0; i < T; i++) {
        attnMean[i] = [];
        for (let j = 0; j < T; j++) {
          let sum = 0;
          headAttns.forEach(h => sum += h[i][j]);
          attnMean[i][j] = sum / n_heads;
        }
      }

      out.blocks.push({
        layer:    li,
        Q:        this.snap(Q),
        K:        this.snap(K),
        V:        this.snap(V),
        attn:     headAttns,           // (n_heads, T, T) — raw arrays OK
        attnMean: attnMean,            // (T, T)
        attnOut:  this.snap(attnOut),
        res1:     this.snap(res1),
        ffPre:    this.snap(ffPre),    // (T, d_ff)
        ffPost:   ffPost.map(r => [...r]),  // (T, d_ff) — GELU activations
        ffOut:    this.snap(ffOut),
        res2:     this.snap(res2),
      });
    }

    // Final LayerNorm + LM head
    const xFinal = this.layerNorm(x, W.ln_g, W.ln_b);
    const logits  = this.mm(xFinal, W.head);   // (T, vocab_size)

    out.finalNorm = this.snap(xFinal);
    out.logits    = logits.map(r => Array.from(r));
    out.probs     = this.softmax(out.logits[T - 1]);

    return out;
  }

  // ── Autoregressive Generation ──────────────────────────────────

  async generate({ promptIds, maxNew = 200, temp = 0.8, topK = 40, onStep, signal }) {
    const ids = [...promptIds];
    const CL  = this.cfg.context_len;

    for (let s = 0; s < maxNew; s++) {
      if (signal?.stop) break;

      const ctx  = ids.slice(-CL);
      const data = this.forward(ctx);

      // Temperature + top-k filtering
      let logits = [...data.logits[ctx.length - 1]].map(v => v / Math.max(temp, 1e-5));

      if (topK > 0) {
        const sorted  = [...logits].sort((a, b) => b - a);
        const thresh  = sorted[Math.min(topK - 1, sorted.length - 1)];
        logits = logits.map(v => v < thresh ? -1e9 : v);
      }

      const sampledProbs = this.softmax(logits);
      const nextId       = this._sample(sampledProbs);
      ids.push(nextId);

      if (onStep) {
        await onStep({
          step:        s,
          tokenId:     nextId,
          token:       this.ch(nextId),
          rawProbs:    data.probs,          // before temp/topk
          sampledProbs,                      // after temp/topk
          blocks:      data.blocks,
          contextIds:  ctx,
          allIds:      [...ids],
        });
        // Yield to browser repaint
        await new Promise(r => setTimeout(r, 0));
      }
    }

    return ids;
  }

  _sample(probs) {
    let r = Math.random(), cum = 0;
    for (let i = 0; i < probs.length; i++) {
      cum += probs[i];
      if (r <= cum) return i;
    }
    return probs.length - 1;
  }

  // Top-K tokens sorted by probability
  topK(probs, k = 30) {
    return probs
      .map((p, i) => ({ p, id: i, ch: this.ch(i) }))
      .sort((a, b) => b.p - a.p)
      .slice(0, k);
  }

  _countParams() {
    let n = 0;
    const walk = v => {
      if (typeof v === 'number') { n++; return; }
      if (Array.isArray(v)) v.forEach(walk);
    };
    ['tok_emb','pos_emb','ln_g','ln_b','head'].forEach(k => walk(this.W[k]));
    this.W.blocks.forEach(b => Object.values(b).forEach(walk));
    return n;
  }
}
