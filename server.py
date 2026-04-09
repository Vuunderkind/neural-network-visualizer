"""
Flask сервер — API для нейросети + раздача статики
"""

import os, json, time, threading, queue
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context
from flask_cors import CORS
from chatbot import ChatBot

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=BASE_DIR)
CORS(app)

# ── Глобальный экземпляр чатбота (MLP) ───────────────────
bot = ChatBot()

# ── GPT: загружаем если обучен ────────────────────────────
_gpt_model     = None
_gpt_tokenizer = None

def _load_gpt_if_exists():
    global _gpt_model, _gpt_tokenizer
    if os.path.exists('gpt_model.json') and os.path.exists('gpt_tokenizer.json'):
        try:
            from transformer import GPT, CharTokenizer
            _gpt_tokenizer = CharTokenizer.load('gpt_tokenizer.json')
            _gpt_model     = GPT.load('gpt_model.json')
            print("  GPT модель загружена.")
        except Exception as e:
            print(f"  GPT не загружен: {e}")

# ─────────────────────────────────────────────────────────
# ИНИЦИАЛИЗАЦИЯ: загрузка или обучение модели
# ─────────────────────────────────────────────────────────

def init_bot():
    print("\n══════════════════════════════════════════")
    print("  НЕЙРОСЕТЬ — ИНИЦИАЛИЗАЦИЯ")
    print("══════════════════════════════════════════")

    loaded = bot.load()
    if not loaded:
        print("  Модель не найдена → запускаем обучение...")
        bot.train()
    else:
        print("  ✓ Готово к работе!\n")


# ─────────────────────────────────────────────────────────
# API ENDPOINTS
# ─────────────────────────────────────────────────────────

@app.route('/api/query', methods=['POST'])
def query():
    """
    Основной endpoint: обработка запроса к нейросети.

    POST JSON: { "text": "привет как дела" }

    Returns: полные данные о прохождении сигнала через сеть
    """
    data = request.get_json(force=True)
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'Пустой запрос'}), 400

    if len(text) > 500:
        return jsonify({'error': 'Слишком длинный текст (макс 500 символов)'}), 400

    result = bot.predict_detailed(text)
    return jsonify(result)


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Архитектура и статистика модели"""
    return jsonify(bot.get_model_info())


@app.route('/api/weights/<int:layer_idx>', methods=['GET'])
def weights(layer_idx):
    """Матрица весов конкретного слоя"""
    return jsonify(bot.get_weights_for_layer(layer_idx))


@app.route('/api/retrain', methods=['POST'])
def retrain():
    """Переобучить модель заново"""
    try:
        # Удаляем старые файлы
        for path in [bot.MODEL_PATH, bot.META_PATH]:
            if os.path.exists(path):
                os.remove(path)
        bot.is_trained = False
        bot.train()
        return jsonify({'status': 'ok', 'message': 'Модель переобучена'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/training-history', methods=['GET'])
def training_history():
    """История обучения (loss + accuracy по эпохам)"""
    if not bot.is_trained:
        return jsonify({'loss': [], 'acc': []})
    return jsonify({
        'loss': bot.nn.loss_history[::5],
        'acc':  bot.nn.acc_history[::5],
    })


@app.route('/api/vocabulary', methods=['GET'])
def vocabulary():
    """Словарь модели"""
    if not bot.is_trained:
        return jsonify([])
    return jsonify({
        'words': bot.processor.vocabulary,
        'size': len(bot.processor.vocabulary)
    })


# ─────────────────────────────────────────────────────────
# GPT ENDPOINTS
# ─────────────────────────────────────────────────────────

@app.route('/api/gpt/info', methods=['GET'])
def gpt_info():
    """Информация о GPT модели"""
    if _gpt_model is None:
        return jsonify({'available': False, 'message': 'GPT не обучен. Запусти train_gpt.py'})
    m = _gpt_model
    with open('gpt_history.json', 'r', encoding='utf-8') as f:
        hist = json.load(f)
    return jsonify({
        'available':   True,
        'params':      m.count_params(),
        'vocab_size':  m.vocab_size,
        'd_model':     m.d_model,
        'n_heads':     m.n_heads,
        'n_layers':    m.n_layers,
        'd_ff':        m.d_ff,
        'context_len': m.context_len,
        'loss_history': hist.get('loss', [])[::5],
    })


@app.route('/api/gpt/generate', methods=['POST'])
def gpt_generate():
    """Генерация текста трансформером."""
    if _gpt_model is None:
        return jsonify({'error': 'GPT модель не загружена. Запустите train_gpt.py'}), 503

    data        = request.get_json(force=True)
    prompt      = data.get('prompt', '\n')
    max_new     = min(int(data.get('max_new', 200)), 400)
    temperature = float(data.get('temperature', 0.8))
    top_k       = int(data.get('top_k', 40))
    detailed    = bool(data.get('detailed', False))

    try:
        prompt_ids = _gpt_tokenizer.encode(prompt)
        if not prompt_ids:
            prompt_ids = [0]

        if detailed:
            ids, steps = _gpt_model.generate_detailed(
                prompt_ids, max_new=max_new, temperature=temperature, top_k=top_k)
            generated = _gpt_tokenizer.decode(ids[len(prompt_ids):])
            return jsonify({
                'prompt':    prompt,
                'generated': generated,
                'full_text': _gpt_tokenizer.decode(ids),
                'steps':     steps,
                'tokens_generated': len(ids) - len(prompt_ids),
            })
        else:
            ids = _gpt_model.generate(
                prompt_ids, max_new=max_new, temperature=temperature, top_k=top_k)
            generated = _gpt_tokenizer.decode(ids[len(prompt_ids):])
            return jsonify({
                'prompt':    prompt,
                'generated': generated,
                'full_text': _gpt_tokenizer.decode(ids),
                'tokens_generated': len(ids) - len(prompt_ids),
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─────────────────────────────────────────────────────────
# DLNN ENDPOINTS
# ─────────────────────────────────────────────────────────

_dlnn_lock      = threading.Lock()
_dlnn_model     = None
_dlnn_data      = None       # (X_train, Y_train, X_val, Y_val, n_classes)
_dlnn_cfg       = {}
_dlnn_stop_flag = threading.Event()
_dlnn_queue     = queue.Queue()


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _build_dlnn(layer_defs):
    from dlnn_model import DLNN
    return DLNN(layer_defs)


def _load_dataset(name, noise, n_classes, n):
    import dlnn_datasets as ds
    return ds.get(name, noise=noise, n_classes=n_classes, n=n)


def _split(X, Y, val_ratio=0.2, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))
    cut = int(len(X) * (1 - val_ratio))
    return X[idx[:cut]], Y[idx[:cut]], X[idx[cut:]], Y[idx[cut:]]


@app.route('/api/dlnn/train_stream')
def dlnn_train_stream():
    """SSE: streamed DLNN training. Query params forwarded as JSON config."""
    raw = request.args.get('cfg')
    if not raw:
        return jsonify({'error': 'missing cfg'}), 400
    try:
        cfg = json.loads(raw)
    except Exception:
        return jsonify({'error': 'bad cfg json'}), 400

    def generate():
        global _dlnn_model, _dlnn_data, _dlnn_cfg
        _dlnn_stop_flag.clear()

        # — dataset —
        ds_name   = cfg.get('dataset', 'spiral')
        noise     = float(cfg.get('noise', 0.1))
        n_classes = int(cfg.get('n_classes', 3))
        n_pts     = int(cfg.get('n_pts', 400))

        try:
            X, Y, nc = _load_dataset(ds_name, noise, n_classes, n_pts)
            n_classes = nc
        except Exception as e:
            yield _sse({'type': 'error', 'msg': str(e)}); return

        X_tr, Y_tr, X_val, Y_val = _split(X, Y)

        # — architecture —
        layer_defs = cfg.get('layers', [
            {'n_in': 2, 'n_out': 16, 'act': 'relu'},
            {'n_in': 16, 'n_out': 16, 'act': 'relu'},
            {'n_in': 16, 'n_out': n_classes, 'act': 'linear'},
        ])
        # ensure last layer matches n_classes
        layer_defs[-1]['n_out'] = n_classes

        from dlnn_model import DLNN
        model = DLNN(layer_defs)

        with _dlnn_lock:
            _dlnn_model = model
            _dlnn_data  = (X_tr, Y_tr, X_val, Y_val, n_classes)
            _dlnn_cfg   = cfg

        # — hyper-params —
        lr          = float(cfg.get('lr', 1e-3))
        epochs      = int(cfg.get('epochs', 200))
        batch_size  = int(cfg.get('batch_size', 32))
        optimizer   = cfg.get('optimizer', 'adam')
        loss_fn     = 'cce' if n_classes > 2 else cfg.get('loss', 'cce')
        wd          = float(cfg.get('wd', 0.0))
        report_every = max(1, epochs // 200)   # ≤200 SSE events

        yield _sse({'type': 'start', 'params': model.count_params(),
                    'n_classes': n_classes, 'n_train': len(X_tr), 'n_val': len(X_val)})

        rng = np.random.default_rng(0)
        for ep in range(1, epochs + 1):
            if _dlnn_stop_flag.is_set():
                yield _sse({'type': 'stopped', 'epoch': ep}); return

            # — mini-batch loop —
            idx = rng.permutation(len(X_tr))
            ep_loss, ep_acc, n_batches = 0.0, 0.0, 0
            for start in range(0, len(X_tr), batch_size):
                b = idx[start:start + batch_size]
                l, a = model.train_batch(X_tr[b], Y_tr[b], lr, optimizer, loss_fn, wd)
                ep_loss += l; ep_acc += a; n_batches += 1
            ep_loss /= n_batches; ep_acc /= n_batches

            if ep % report_every == 0 or ep == epochs:
                val_loss, val_acc = model.evaluate(X_val, Y_val, loss_fn)
                boundary = model.decision_boundary(res=45)
                sample_acts = model.get_state_for_sample(X_tr[0].tolist())
                grad_norms  = model.get_grad_norms()
                weight_norms = model.get_weight_norms()

                yield _sse({
                    'type':        'epoch',
                    'epoch':       ep,
                    'epochs':      epochs,
                    'loss':        round(ep_loss, 5),
                    'acc':         round(ep_acc, 4),
                    'val_loss':    round(val_loss, 5),
                    'val_acc':     round(val_acc, 4),
                    'grad_norms':  [round(g, 5) for g in grad_norms],
                    'weight_norms':[round(w, 4) for w in weight_norms],
                    'boundary':    boundary,
                    'sample_acts': sample_acts,
                    'weights':     model.get_all_weights(),
                    'pts':         {'X': X.tolist(), 'Y': Y.tolist()},
                })

        yield _sse({'type': 'done', 'epochs': epochs})

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control':   'no-cache',
            'X-Accel-Buffering': 'no',
        }
    )


@app.route('/api/dlnn/stop', methods=['POST'])
def dlnn_stop():
    _dlnn_stop_flag.set()
    return jsonify({'status': 'stopping'})


@app.route('/api/dlnn/predict', methods=['POST'])
def dlnn_predict():
    if _dlnn_model is None:
        return jsonify({'error': 'no model'}), 404
    data = request.get_json(force=True)
    x = np.array(data['x'], dtype=np.float32).reshape(1, -1)
    probs_raw = _dlnn_model.predict(x)
    from dlnn_model import softmax
    probs = softmax(probs_raw)[0].tolist()
    cls   = int(np.argmax(probs))
    acts  = _dlnn_model.get_state_for_sample(data['x'])
    return jsonify({'class': cls, 'probs': probs, 'activations': acts})


@app.route('/api/dlnn/boundary', methods=['GET'])
def dlnn_boundary():
    if _dlnn_model is None:
        return jsonify({'error': 'no model'}), 404
    res = int(request.args.get('res', 55))
    return jsonify(_dlnn_model.decision_boundary(res=res))


@app.route('/api/dlnn/info', methods=['GET'])
def dlnn_info():
    if _dlnn_model is None:
        return jsonify({'available': False})
    return jsonify({
        'available':  True,
        'params':     _dlnn_model.count_params(),
        'n_layers':   len(_dlnn_model.layers),
        'layer_sizes': [l.n_out for l in _dlnn_model.layers],
        'activations': [l.act for l in _dlnn_model.layers],
        'cfg':        _dlnn_cfg,
    })


# ─────────────────────────────────────────────────────────
# STATIC FILES
# ─────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'index.html')


@app.route('/<path:path>')
def static_files(path):
    return send_from_directory(BASE_DIR, path)


# ─────────────────────────────────────────────────────────
# ЗАПУСК
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    init_bot()
    _load_gpt_if_exists()
    print("\n  Сервер запускается на http://localhost:5000")
    print("  Открой браузер и перейди по адресу выше\n")
    app.run(debug=False, host='0.0.0.0', port=5000)
