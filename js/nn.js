/**
 * ╔══════════════════════════════════════════════════════╗
 * ║   НЕЙРОННАЯ СЕТЬ — Pure JavaScript                   ║
 * ║   Dense слои, Xavier init, ReLU/Softmax, Adam        ║
 * ╚══════════════════════════════════════════════════════╝
 */

// ── Активационные функции ─────────────────────────────────

const Activation = {
  relu:    z => Math.max(0, z),
  reluD:   z => z > 0 ? 1 : 0,
  sigmoid: z => 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, z)))),
  sigmoidD(z) { const s = this.sigmoid(z); return s * (1 - s); },
  tanh:    z => Math.tanh(z),
  tanhD:   z => 1 - Math.tanh(z) ** 2,
  softmax(arr) {
    const max = Math.max(...arr);
    const exp = arr.map(v => Math.exp(v - max));
    const sum = exp.reduce((a, b) => a + b, 0);
    return exp.map(v => v / sum);
  }
};

// ── Вспомогательные матричные операции ───────────────────

// dot(X[1×m], W[m×n]) → Z[1×n]
function dot1xN(x, W, b) {
  const n = W[0].length;
  const z = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let s = b[j];
    for (let i = 0; i < x.length; i++) s += x[i] * W[i][j];
    z[j] = s;
  }
  return z;
}

// ── Полносвязный слой ─────────────────────────────────────

class DenseLayer {
  /**
   * n_inputs  → количество входных нейронов
   * n_neurons → количество нейронов этого слоя
   * activation → 'relu' | 'sigmoid' | 'tanh' | 'softmax'
   * name       → имя для отображения
   */
  constructor(n_inputs, n_neurons, activation = 'relu', name = '') {
    this.n_inputs  = n_inputs;
    this.n_neurons = n_neurons;
    this.activation = activation;
    this.name = name;

    // ── Xavier/Glorot инициализация весов ─────────────────
    // Предотвращает затухание/взрыв градиентов на старте
    // limit = sqrt(6 / (fan_in + fan_out))
    const limit = Math.sqrt(6 / (n_inputs + n_neurons));
    this.W = Array.from({ length: n_inputs }, () =>
      Array.from({ length: n_neurons }, () => (Math.random() * 2 - 1) * limit)
    );
    this.b = new Array(n_neurons).fill(0);

    // ── Adam optimizer — моменты ──────────────────────────
    // m: экспоненциально взвешенное среднее градиентов (1-й момент)
    // v: экспоненциально взвешенное среднее кв.граддиентов (2-й момент)
    this.mW = Array.from({ length: n_inputs }, () => new Array(n_neurons).fill(0));
    this.vW = Array.from({ length: n_inputs }, () => new Array(n_neurons).fill(0));
    this.mb = new Array(n_neurons).fill(0);
    this.vb = new Array(n_neurons).fill(0);

    // Кэш для backprop
    this._x = null;   // входной вектор
    this._z = null;   // до активации (линейная комбинация)
    this._a = null;   // после активации
  }

  // ── Прямой проход ─────────────────────────────────────
  // x: Float64Array или Array, длина n_inputs
  // Возвращает: Float64Array длины n_neurons
  forward(x) {
    this._x = x;

    // z = W·x + b  (матричное умножение)
    this._z = dot1xN(x, this.W, this.b);

    // a = f(z)  (поэлементная активация)
    if (this.activation === 'softmax') {
      this._a = new Float64Array(Activation.softmax(Array.from(this._z)));
    } else {
      const fn = Activation[this.activation] || Activation.relu;
      this._a = new Float64Array(this._z.length);
      for (let j = 0; j < this._z.length; j++) {
        this._a[j] = fn(this._z[j]);
      }
    }

    return this._a;
  }

  // ── Обратный проход ──────────────────────────────────
  backward(dA, t, lr = 0.001, β1 = 0.9, β2 = 0.999, ε = 1e-8) {
    const n = this.n_neurons;
    const m = this.n_inputs;

    // Градиент через функцию активации: dZ = dA * f'(z)
    const dZ = new Float64Array(n);
    if (this.activation === 'softmax') {
      for (let j = 0; j < n; j++) dZ[j] = dA[j];  // уже вычислен снаружи
    } else {
      const fnD = Activation[this.activation + 'D'] || Activation.reluD;
      for (let j = 0; j < n; j++) dZ[j] = dA[j] * fnD(this._z[j]);
    }

    // Градиент входа: dX = dZ @ W^T
    const dX = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += dZ[j] * this.W[i][j];
      dX[i] = s;
    }

    // Adam update весов W
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        const g = this._x[i] * dZ[j];  // dW[i][j] (batch=1)
        this.mW[i][j] = β1 * this.mW[i][j] + (1 - β1) * g;
        this.vW[i][j] = β2 * this.vW[i][j] + (1 - β2) * g * g;
        const mH = this.mW[i][j] / (1 - β1 ** t);
        const vH = this.vW[i][j] / (1 - β2 ** t);
        this.W[i][j] -= lr * mH / (Math.sqrt(vH) + ε);
      }
    }

    // Adam update смещений b
    for (let j = 0; j < n; j++) {
      this.mb[j] = β1 * this.mb[j] + (1 - β1) * dZ[j];
      this.vb[j] = β2 * this.vb[j] + (1 - β2) * dZ[j] * dZ[j];
      const mH = this.mb[j] / (1 - β1 ** t);
      const vH = this.vb[j] / (1 - β2 ** t);
      this.b[j] -= lr * mH / (Math.sqrt(vH) + ε);
    }

    return dX;
  }

  // Загрузка весов из Python model.json
  loadWeights(W, b) {
    this.W = W;
    // b хранится как [[...]] в Python, нам нужен 1D массив
    this.b = Array.isArray(b[0]) ? b[0] : b;
  }

  // Состояние для визуализации
  getState() {
    return {
      name: this.name,
      activation: this.activation,
      n_inputs: this.n_inputs,
      n_neurons: this.n_neurons,
      values: this._a ? Array.from(this._a) : new Array(this.n_neurons).fill(0),
      z_values: this._z ? Array.from(this._z) : new Array(this.n_neurons).fill(0),
    };
  }
}


// ── Нейронная сеть (MLP) ──────────────────────────────────

class NeuralNetwork {
  constructor() {
    this.layers = [];
    this.t = 0;               // шаг Adam
    this.lossHistory = [];
    this.accHistory  = [];
  }

  add(layer) { this.layers.push(layer); return this; }

  // ── Forward pass ────────────────────────────────────────
  forward(x) {
    let out = x;
    for (const layer of this.layers) out = layer.forward(out);
    return out;
  }

  // Forward pass с сохранением всех промежуточных активаций
  // Возвращает структуру для визуализации
  forwardDetailed(x) {
    const layersData = [{
      name: 'Входной',
      type: 'input',
      activation: 'bag-of-words',
      n_neurons: x.length,
      values: Array.from(x),
      z_values: [],
    }];

    let out = x;
    for (const layer of this.layers) {
      out = layer.forward(out);
      const s = layer.getState();
      layersData.push({
        name: s.name,
        type: 'dense',
        activation: s.activation,
        n_neurons: s.n_neurons,
        values: s.values,
        z_values: s.z_values,
      });
    }

    return { layers: layersData, output: Array.from(out) };
  }

  // ── Loss: Cross-Entropy ──────────────────────────────────
  // L = -Σ yᵢ · log(ŷᵢ)
  crossEntropy(pred, trueLabel) {
    let loss = 0;
    for (let i = 0; i < pred.length; i++) {
      loss -= trueLabel[i] * Math.log(pred[i] + 1e-10);
    }
    return loss;
  }

  // ── Backward pass ────────────────────────────────────────
  backward(pred, trueLabel, lr = 0.001) {
    this.t++;
    // Градиент softmax + CrossEntropy: dL/dZ = pred - y
    const grad = new Float64Array(pred.length);
    for (let i = 0; i < pred.length; i++) grad[i] = pred[i] - trueLabel[i];

    let g = grad;
    for (let i = this.layers.length - 1; i >= 0; i--) {
      g = this.layers[i].backward(g, this.t, lr);
    }
  }

  // ── Train ─────────────────────────────────────────────────
  // Обучение с колбэком прогресса (для анимации в браузере)
  async train(X, y, {
    epochs = 400,
    lr = 0.001,
    onProgress = null,
    onEpoch = null,
    stopSignal = { stop: false }
  } = {}) {
    const n = X.length;
    this.lossHistory = [];
    this.accHistory  = [];

    for (let epoch = 0; epoch < epochs; epoch++) {
      if (stopSignal.stop) break;

      // Shuffle
      const idx = Array.from({ length: n }, (_, i) => i)
        .sort(() => Math.random() - 0.5);

      let totalLoss = 0;
      let correct = 0;

      for (const i of idx) {
        const pred = this.forward(X[i]);
        totalLoss += this.crossEntropy(pred, y[i]);
        if (argmax(pred) === argmax(y[i])) correct++;
        this.backward(pred, y[i], lr);
      }

      const loss = totalLoss / n;
      const acc  = correct / n;
      this.lossHistory.push(+loss.toFixed(6));
      this.accHistory.push(+acc.toFixed(6));

      if (onEpoch) onEpoch(epoch + 1, epochs, loss, acc);

      // Yield to UI every 5 epochs
      if (epoch % 5 === 0) {
        await new Promise(r => setTimeout(r, 0));
        if (onProgress) onProgress((epoch + 1) / epochs, loss, acc);
      }
    }

    return { lossHistory: this.lossHistory, accHistory: this.accHistory };
  }

  // ── Load from Python model.json ──────────────────────────
  static fromJSON(modelJson) {
    const nn = new NeuralNetwork();
    for (const ld of modelJson.layers) {
      const layer = new DenseLayer(ld.n_inputs, ld.n_neurons, ld.activation, ld.name);
      layer.loadWeights(ld.W, ld.b);
      nn.add(layer);
    }
    nn.t = modelJson.t || 0;
    nn.lossHistory = modelJson.loss_history || [];
    nn.accHistory  = modelJson.acc_history  || [];
    return nn;
  }
}

// ── Утилиты ───────────────────────────────────────────────

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
  return best;
}

function shuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}
