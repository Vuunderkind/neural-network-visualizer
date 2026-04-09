"""
╔══════════════════════════════════════════════════════════╗
║         НЕЙРОННАЯ СЕТЬ С НУЛЯ — только NumPy             ║
║  Реализованы: Dense слои, активации, Adam, backprop      ║
╚══════════════════════════════════════════════════════════╝
"""

import numpy as np
import json
import math


# ─────────────────────────────────────────────────────────
# ФУНКЦИИ АКТИВАЦИИ
# Каждый нейрон после вычисления z = W·x + b применяет
# функцию активации, чтобы внести нелинейность
# ─────────────────────────────────────────────────────────

class Activation:
    @staticmethod
    def relu(z):
        """ReLU: f(z) = max(0, z) — убивает отрицательные сигналы"""
        return np.maximum(0.0, z)

    @staticmethod
    def relu_grad(z):
        """Производная ReLU: 1 если z>0, иначе 0"""
        return (z > 0).astype(np.float64)

    @staticmethod
    def sigmoid(z):
        """Sigmoid: f(z) = 1/(1+e^-z) — сжимает в (0,1)"""
        z_safe = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_safe))

    @staticmethod
    def sigmoid_grad(z):
        s = Activation.sigmoid(z)
        return s * (1.0 - s)

    @staticmethod
    def tanh(z):
        """Tanh: f(z) = (e^z - e^-z)/(e^z + e^-z) — сжимает в (-1,1)"""
        return np.tanh(z)

    @staticmethod
    def tanh_grad(z):
        return 1.0 - np.tanh(z) ** 2

    @staticmethod
    def softmax(z):
        """
        Softmax: превращает вектор чисел в вероятности (сумма = 1)
        Используется в выходном слое для классификации
        """
        # Вычитаем max для численной стабильности
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    @staticmethod
    def linear(z):
        return z

    @staticmethod
    def linear_grad(z):
        return np.ones_like(z)


# ─────────────────────────────────────────────────────────
# ПОЛНОСВЯЗНЫЙ СЛОЙ (Dense Layer)
# Основной строительный блок нейронной сети
# ─────────────────────────────────────────────────────────

class DenseLayer:
    """
    Полносвязный слой: каждый нейрон соединён с каждым входом.

    Вычисление в нейроне:
        z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b   (линейная комбинация)
        a = activation(z)                      (нелинейное преобразование)

    Параметры слоя:
        W (матрица весов): shape = (n_inputs, n_neurons)
        b (вектор смещений): shape = (1, n_neurons)
    """

    def __init__(self, n_inputs: int, n_neurons: int,
                 activation: str = 'relu', name: str = ''):
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.activation = activation
        self.name = name

        # ── Инициализация Glorot/Xavier ──────────────────────
        # Variance = 2 / (fan_in + fan_out)
        # Предотвращает затухание/взрыв градиентов при старте
        limit = math.sqrt(6.0 / (n_inputs + n_neurons))
        self.W = np.random.uniform(-limit, limit, (n_inputs, n_neurons))
        self.b = np.zeros((1, n_neurons))

        # ── Adam optimizer — моменты 1-го и 2-го порядка ─────
        # m: экспоненциальное скользящее среднее градиентов
        # v: экспоненциальное скользящее среднее кв. градиентов
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)

        # ── Кеш для backpropagation ──────────────────────────
        self._X = None   # входные данные
        self._z = None   # до активации
        self._a = None   # после активации

    # ── Прямой проход ────────────────────────────────────────

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        X: (batch, n_inputs) → output: (batch, n_neurons)

        Шаги:
        1) Z = X @ W + b   — матричное умножение (dot product для всего батча)
        2) A = f(Z)        — поэлементная активация
        """
        self._X = X
        self._z = X @ self.W + self.b          # (batch, n_neurons)
        self._a = self._apply_activation(self._z)
        return self._a

    def _apply_activation(self, z):
        fns = {
            'relu':    Activation.relu,
            'sigmoid': Activation.sigmoid,
            'tanh':    Activation.tanh,
            'softmax': Activation.softmax,
            'linear':  Activation.linear,
        }
        return fns[self.activation](z)

    def _activation_grad(self, z):
        grads = {
            'relu':    Activation.relu_grad,
            'sigmoid': Activation.sigmoid_grad,
            'tanh':    Activation.tanh_grad,
            'linear':  Activation.linear_grad,
        }
        return grads[self.activation](z)

    # ── Обратный проход ──────────────────────────────────────

    def backward(self, dA: np.ndarray, t: int,
                 lr: float = 0.001,
                 beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8) -> np.ndarray:
        """
        Обратное распространение ошибки (chain rule).

        dA: градиент функции потерь по выходу этого слоя
        t:  шаг оптимизатора (нужен Adam для bias-correction)

        Цепное правило:
            dZ = dA * f'(Z)          — градиент до активации
            dW = Xᵀ @ dZ / batch     — градиент весов
            db = mean(dZ)             — градиент смещений
            dX = dZ @ Wᵀ             — градиент входа (для предыдущего слоя)
        """
        batch = self._X.shape[0]

        # Градиент через активацию
        if self.activation == 'softmax':
            dZ = dA  # уже вычислен снаружи (softmax + CE вместе)
        else:
            dZ = dA * self._activation_grad(self._z)  # (batch, n_neurons)

        # Градиенты параметров
        dW = self._X.T @ dZ / batch   # (n_inputs, n_neurons)
        db = np.mean(dZ, axis=0, keepdims=True)  # (1, n_neurons)

        # Передаём градиент предыдущему слою
        dX = dZ @ self.W.T             # (batch, n_inputs)

        # ── Adam update ──────────────────────────────────────
        # Момент 1: скользящее среднее градиентов
        self.mW = beta1 * self.mW + (1 - beta1) * dW
        self.mb = beta1 * self.mb + (1 - beta1) * db
        # Момент 2: скользящее среднее кв. градиентов
        self.vW = beta2 * self.vW + (1 - beta2) * dW ** 2
        self.vb = beta2 * self.vb + (1 - beta2) * db ** 2

        # Коррекция смещения (первые шаги недооценены)
        mW_hat = self.mW / (1 - beta1 ** t)
        mb_hat = self.mb / (1 - beta1 ** t)
        vW_hat = self.vW / (1 - beta2 ** t)
        vb_hat = self.vb / (1 - beta2 ** t)

        # Обновление: θ ← θ - lr * m̂ / (√v̂ + ε)
        self.W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
        self.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

        return dX

    # ── Утилиты ──────────────────────────────────────────────

    def get_state(self):
        """Текущее состояние активаций (для визуализации)"""
        return {
            'name': self.name,
            'activation': self.activation,
            'n_inputs': self.n_inputs,
            'n_neurons': self.n_neurons,
            'z_values': self._z[0].tolist() if self._z is not None else [],
            'a_values': self._a[0].tolist() if self._a is not None else [],
            'w_sample': self.W[:8, :8].tolist(),   # образец весов для визуализации
            'b_sample': self.b[0, :8].tolist(),
            'w_stats': {
                'min': float(self.W.min()),
                'max': float(self.W.max()),
                'mean': float(self.W.mean()),
                'std': float(self.W.std()),
            }
        }

    def to_dict(self):
        return {
            'n_inputs': self.n_inputs,
            'n_neurons': self.n_neurons,
            'activation': self.activation,
            'name': self.name,
            'W': self.W.tolist(),
            'b': self.b.tolist(),
        }

    @classmethod
    def from_dict(cls, d):
        layer = cls(d['n_inputs'], d['n_neurons'], d['activation'], d.get('name', ''))
        layer.W = np.array(d['W'])
        layer.b = np.array(d['b'])
        return layer


# ─────────────────────────────────────────────────────────
# НЕЙРОННАЯ СЕТЬ
# ─────────────────────────────────────────────────────────

class NeuralNetwork:
    """
    Многослойный персептрон (MLP) с произвольной архитектурой.

    Процесс обучения:
        1) Forward pass: вычислить предсказание
        2) Loss: посчитать ошибку (кросс-энтропия)
        3) Backward pass: вычислить градиенты (backprop)
        4) Update: обновить веса (Adam optimizer)
        5) Повторить для каждого батча, epoch раз
    """

    def __init__(self):
        self.layers: list[DenseLayer] = []
        self.t = 0                    # шаг Adam
        self.loss_history = []
        self.acc_history = []

    def add(self, layer: DenseLayer) -> 'NeuralNetwork':
        self.layers.append(layer)
        return self

    # ── Forward ──────────────────────────────────────────────

    def forward(self, X: np.ndarray) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def forward_detailed(self, X: np.ndarray) -> dict:
        """
        Прямой проход с полной информацией о каждом слое.
        Используется API-ом для визуализации на фронтенде.
        """
        layers_data = []

        # Входной слой
        layers_data.append({
            'layer_idx': -1,
            'name': 'Input',
            'type': 'input',
            'activation': 'none',
            'n_neurons': X.shape[1],
            'values': X[0].tolist(),
            'z_values': [],
        })

        out = X
        for i, layer in enumerate(self.layers):
            out = layer.forward(out)
            state = layer.get_state()
            layers_data.append({
                'layer_idx': i,
                'name': layer.name,
                'type': 'dense',
                'activation': layer.activation,
                'n_neurons': layer.n_neurons,
                'values': state['a_values'],
                'z_values': state['z_values'],
                'w_sample': state['w_sample'],
                'b_sample': state['b_sample'],
                'w_stats': state['w_stats'],
            })

        return {
            'layers': layers_data,
            'output': out[0].tolist()
        }

    # ── Loss ─────────────────────────────────────────────────

    def cross_entropy(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Кросс-энтропийная потеря:
        L = -Σ y_true * log(y_pred)

        Измеряет насколько предсказанные вероятности
        отличаются от истинных меток.
        """
        eps = 1e-10
        return float(-np.mean(np.sum(y_true * np.log(y_pred + eps), axis=1)))

    def accuracy(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        return float(np.mean(np.argmax(y_pred, 1) == np.argmax(y_true, 1)))

    # ── Backward ─────────────────────────────────────────────

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray,
                 lr: float = 0.001):
        """
        Обратное распространение ошибки через все слои.

        Начальный градиент (softmax + CE вместе):
            dL/dZ_out = y_pred - y_true   (очень простая формула!)
        """
        self.t += 1
        # Градиент комбинированного softmax+CrossEntropy
        grad = y_pred - y_true         # (batch, n_classes)

        for layer in reversed(self.layers):
            grad = layer.backward(grad, self.t, lr)

    # ── Train ────────────────────────────────────────────────

    def train(self, X: np.ndarray, y: np.ndarray,
              epochs: int = 600,
              lr: float = 0.001,
              batch_size: int = 16,
              verbose: bool = True) -> tuple:
        """
        Мини-батч градиентный спуск с Adam.

        X: (n_samples, n_features) — матрица признаков
        y: (n_samples, n_classes)  — one-hot метки классов
        """
        n = X.shape[0]
        self.loss_history = []
        self.acc_history = []

        for epoch in range(1, epochs + 1):
            # Перемешиваем данные (стохастичность)
            idx = np.random.permutation(n)
            X_s, y_s = X[idx], y[idx]

            total_loss = 0.0
            n_batches = 0

            for i in range(0, n, batch_size):
                Xb = X_s[i:i + batch_size]
                yb = y_s[i:i + batch_size]

                pred = self.forward(Xb)
                loss = self.cross_entropy(pred, yb)
                total_loss += loss
                n_batches += 1

                self.backward(pred, yb, lr)

            avg_loss = total_loss / max(n_batches, 1)
            acc = self.accuracy(self.forward(X), y)

            self.loss_history.append(round(avg_loss, 6))
            self.acc_history.append(round(acc, 6))

            if verbose and (epoch % 100 == 0 or epoch == 1):
                bar = '█' * int(acc * 20) + '░' * (20 - int(acc * 20))
                print(f"  Epoch {epoch:4d}/{epochs}  loss={avg_loss:.4f}  "
                      f"acc={acc*100:5.1f}%  [{bar}]")

        return self.loss_history, self.acc_history

    # ── Save / Load ──────────────────────────────────────────

    def save(self, path: str):
        data = {
            'layers': [l.to_dict() for l in self.layers],
            't': self.t,
            'loss_history': self.loss_history,
            'acc_history': self.acc_history,
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  Модель сохранена → {path}")

    def load(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.layers = [DenseLayer.from_dict(d) for d in data['layers']]
        self.t = data.get('t', 0)
        self.loss_history = data.get('loss_history', [])
        self.acc_history = data.get('acc_history', [])
        print(f"  Модель загружена ← {path}")

    def summary(self):
        """Сводка архитектуры"""
        import sys, io
        out = sys.stdout
        print("\n  === ARKHITEKTURA SETI ===", flush=True)
        print(f"  {'Sloy':<14} {'Nejrony':>8} {'Aktivaciya':<11} {'Param.':>7}")
        print("  " + "-" * 44)
        total = 0
        for l in self.layers:
            params = l.W.size + l.b.size
            total += params
            print(f"  {l.name:<14} {l.n_neurons:>8} {l.activation:<11} {params:>7}")
        print("  " + "-" * 44)
        print(f"  Vsego parametrov: {total}")
        print()
