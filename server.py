"""
AI Platform — Flask server
Multi-user DLNN creation, training, and visualization
"""

import os, json, time, threading
import numpy as np
from flask import (Flask, request, jsonify, send_from_directory,
                   Response, stream_with_context, session)
from flask_cors import CORS
import db as DB

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=BASE_DIR)
app.secret_key = os.environ.get('SECRET_KEY', 'ai-platform-dev-secret-2025')
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
CORS(app, supports_credentials=True)

# Init database on startup
DB.init_db()

# Active training stop-events: { model_id: threading.Event }
_stop_events = {}
_stop_lock   = threading.Lock()


# ──────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────

def current_uid():
    return session.get('user_id')

def require_auth(f):
    from functools import wraps
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not current_uid():
            return jsonify({'error': 'Требуется авторизация'}), 401
        return f(*args, **kwargs)
    return wrapper

def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# ──────────────────────────────────────────────────────────────
# AUTH
# ──────────────────────────────────────────────────────────────

@app.route('/api/auth/register', methods=['POST'])
def register():
    d  = request.get_json(force=True)
    un = d.get('username', '').strip()
    pw = d.get('password', '').strip()

    if len(un) < 3:
        return jsonify({'error': 'Имя минимум 3 символа'}), 400
    if len(pw) < 6:
        return jsonify({'error': 'Пароль минимум 6 символов'}), 400
    if not all(c.isalnum() or c in '_-' for c in un):
        return jsonify({'error': 'Только буквы, цифры, _ и -'}), 400

    user = DB.create_user(un, pw)
    if not user:
        return jsonify({'error': 'Имя уже занято'}), 409

    session['user_id'] = user['id']
    return jsonify({'ok': True, 'user': user})


@app.route('/api/auth/login', methods=['POST'])
def login():
    d = request.get_json(force=True)
    user = DB.verify_user(d.get('username', ''), d.get('password', ''))
    if not user:
        return jsonify({'error': 'Неверный логин или пароль'}), 401

    session['user_id'] = user['id']
    return jsonify({'ok': True, 'user': {'id': user['id'], 'username': user['username']}})


@app.route('/api/auth/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'ok': True})


@app.route('/api/auth/me')
def me():
    uid = current_uid()
    if not uid:
        return jsonify({'logged_in': False})
    user = DB.get_user(uid)
    if not user:
        session.clear()
        return jsonify({'logged_in': False})
    return jsonify({'logged_in': True, 'user': user})


# ──────────────────────────────────────────────────────────────
# MODELS — CRUD
# ──────────────────────────────────────────────────────────────

@app.route('/api/models', methods=['GET'])
@require_auth
def list_models():
    return jsonify(DB.get_user_models(current_uid()))


@app.route('/api/models', methods=['POST'])
@require_auth
def create_model():
    d    = request.get_json(force=True)
    name = (d.get('name') or 'Моя сеть').strip()
    desc = (d.get('description') or '').strip()
    arch = d.get('architecture', [])
    ds   = d.get('dataset', 'spiral')
    nc   = int(d.get('n_classes', 3))
    tcfg = d.get('train_cfg', {})

    try:
        from dlnn_model import DLNN
        params = DLNN(arch).count_params()
    except Exception:
        params = 0

    mid = DB.create_model(current_uid(), name, desc, arch, ds, nc, tcfg, params)
    return jsonify({'id': mid, 'name': name})


@app.route('/api/models/<int:mid>', methods=['GET'])
@require_auth
def get_model_route(mid):
    m = DB.get_model(mid)
    if not m or m['user_id'] != current_uid():
        return jsonify({'error': 'Не найдено'}), 404
    return jsonify(m)


@app.route('/api/models/<int:mid>', methods=['PUT'])
@require_auth
def update_model_route(mid):
    m = DB.get_model(mid)
    if not m or m['user_id'] != current_uid():
        return jsonify({'error': 'Не найдено'}), 404
    d    = request.get_json(force=True)
    name = (d.get('name') or m['name']).strip()
    desc = (d.get('description') or m['description']).strip()
    arch = d.get('architecture', json.loads(m['architecture']))
    ds   = d.get('dataset', m['dataset'])
    nc   = int(d.get('n_classes', m['n_classes']))
    tcfg = d.get('train_cfg', json.loads(m['train_cfg']))
    try:
        from dlnn_model import DLNN
        params = DLNN(arch).count_params()
    except Exception:
        params = m['params_count']
    DB.update_model_config(mid, current_uid(), name, desc, arch, ds, nc, tcfg, params)
    return jsonify({'ok': True})


@app.route('/api/models/<int:mid>', methods=['DELETE'])
@require_auth
def delete_model_route(mid):
    m = DB.get_model(mid)
    if not m or m['user_id'] != current_uid():
        return jsonify({'error': 'Не найдено'}), 404
    # Stop training if running
    with _stop_lock:
        if mid in _stop_events:
            _stop_events[mid].set()
    DB.delete_model(mid, current_uid())
    return jsonify({'ok': True})


@app.route('/api/models/<int:mid>/publish', methods=['POST'])
@require_auth
def publish_model(mid):
    result = DB.toggle_public(mid, current_uid())
    if result is None:
        return jsonify({'error': 'Не найдено'}), 404
    return jsonify({'is_public': result})


@app.route('/api/community', methods=['GET'])
def community():
    return jsonify(DB.get_public_models(60))


# ──────────────────────────────────────────────────────────────
# TRAINING — SSE stream per model
# ──────────────────────────────────────────────────────────────

@app.route('/api/models/<int:mid>/train')
@require_auth
def train_stream(mid):
    m = DB.get_model(mid)
    if not m or m['user_id'] != current_uid():
        return jsonify({'error': 'Не найдено'}), 404

    raw = request.args.get('cfg')
    cfg = json.loads(raw) if raw else {}

    uid = current_uid()

    def generate():
        # Stop previous training for this model
        with _stop_lock:
            if mid in _stop_events:
                _stop_events[mid].set()
                time.sleep(0.05)
            stop = threading.Event()
            _stop_events[mid] = stop

        DB.update_model_stats(mid, 0, 999, 0, 'training')

        # ── Dataset ──
        import dlnn_datasets as ds_mod
        ds_name   = cfg.get('dataset', m['dataset'])
        noise     = float(cfg.get('noise', 0.1))
        n_classes = int(cfg.get('n_classes', m['n_classes']))
        n_pts     = int(cfg.get('n_pts', 400))

        try:
            X, Y, nc = ds_mod.get(ds_name, noise=noise, n_classes=n_classes, n=n_pts)
            n_classes = nc
        except Exception as e:
            yield sse({'type': 'error', 'msg': str(e)}); return

        rng = np.random.RandomState(42)
        idx = rng.permutation(len(X))
        cut = int(len(X) * 0.8)
        X_tr, Y_tr = X[idx[:cut]], Y[idx[:cut]]
        X_val, Y_val = X[idx[cut:]], Y[idx[cut:]]

        # ── Architecture ──
        arch = cfg.get('layers') or json.loads(m['architecture'])
        if not arch:
            arch = [
                {'n_in': 2, 'n_out': 16, 'act': 'relu'},
                {'n_in': 16, 'n_out': 16, 'act': 'relu'},
                {'n_in': 16, 'n_out': n_classes, 'act': 'linear'},
            ]
        arch[-1]['n_out'] = n_classes

        from dlnn_model import DLNN
        model = DLNN(arch)

        lr          = float(cfg.get('lr', 0.003))
        epochs      = int(cfg.get('epochs', 300))
        batch_size  = int(cfg.get('batch_size', 32))
        optimizer   = cfg.get('optimizer', 'adam')
        wd          = float(cfg.get('wd', 0.0))
        report_every = max(1, epochs // 150)

        yield sse({'type': 'start', 'params': model.count_params(),
                   'n_classes': n_classes, 'n_train': len(X_tr), 'n_val': len(X_val)})

        rng2 = np.random.default_rng(0)
        best_val_acc  = 0.0
        best_val_loss = 999.0

        for ep in range(1, epochs + 1):
            if stop.is_set():
                DB.update_model_stats(mid, best_val_acc, best_val_loss, ep - 1, 'idle')
                yield sse({'type': 'stopped', 'epoch': ep}); return

            batch_idx = rng2.permutation(len(X_tr))
            ep_loss = ep_acc = 0.0
            n_batches = 0
            for s in range(0, len(X_tr), batch_size):
                b = batch_idx[s:s + batch_size]
                l, a = model.train_batch(X_tr[b], Y_tr[b], lr, optimizer, 'cce', wd)
                ep_loss += l; ep_acc += a; n_batches += 1
            ep_loss /= n_batches; ep_acc /= n_batches

            if ep % report_every == 0 or ep == epochs:
                val_loss, val_acc = model.evaluate(X_val, Y_val, 'cce')

                if val_acc > best_val_acc:
                    best_val_acc  = val_acc
                    best_val_loss = val_loss
                    # Save best weights
                    wp = DB.model_weights_path(uid, mid)
                    np.savez_compressed(wp,
                        **{f'W{i}': la.W for i, la in enumerate(model.layers)},
                        **{f'b{i}': la.b for i, la in enumerate(model.layers)})

                yield sse({
                    'type':        'epoch',
                    'epoch':       ep,
                    'epochs':      epochs,
                    'loss':        round(ep_loss,  5),
                    'acc':         round(ep_acc,   4),
                    'val_loss':    round(val_loss, 5),
                    'val_acc':     round(val_acc,  4),
                    'grad_norms':  [round(g, 5) for g in model.get_grad_norms()],
                    'weight_norms':[round(w, 4) for w in model.get_weight_norms()],
                    'boundary':    model.decision_boundary(res=45),
                    'sample_acts': model.get_state_for_sample(X_tr[0].tolist()),
                    'weights':     model.get_all_weights(),
                    'pts':         {'X': X.tolist(), 'Y': Y.tolist()},
                })

        DB.update_model_stats(mid, best_val_acc, best_val_loss, epochs, 'done')
        with _stop_lock:
            _stop_events.pop(mid, None)
        yield sse({'type': 'done', 'epochs': epochs,
                   'best_val_acc': round(best_val_acc, 4)})

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.route('/api/models/<int:mid>/stop', methods=['POST'])
@require_auth
def stop_training(mid):
    with _stop_lock:
        if mid in _stop_events:
            _stop_events[mid].set()
    return jsonify({'ok': True})


@app.route('/api/models/<int:mid>/predict', methods=['POST'])
@require_auth
def predict_model(mid):
    m = DB.get_model(mid)
    if not m:
        return jsonify({'error': 'Не найдено'}), 404
    if m['user_id'] != current_uid() and not m['is_public']:
        return jsonify({'error': 'Доступ запрещён'}), 403

    wp = DB.model_weights_path(m['user_id'], mid)
    if not os.path.exists(wp):
        return jsonify({'error': 'Веса не найдены — сначала обучи модель'}), 404

    d = request.get_json(force=True)
    x = np.array(d['x'], dtype=np.float32).reshape(1, -1)

    from dlnn_model import DLNN, softmax
    arch  = json.loads(m['architecture'])
    model = DLNN(arch)
    w     = np.load(wp)
    for i, la in enumerate(model.layers):
        la.W = w[f'W{i}']
        la.b = w[f'b{i}']

    logits = model.predict(x)
    probs  = softmax(logits)[0].tolist()
    return jsonify({'class': int(np.argmax(probs)), 'probs': probs,
                    'activations': model.get_state_for_sample(d['x'])})


# ──────────────────────────────────────────────────────────────
# OLD MLP CHATBOT (kept for MLP mode)
# ──────────────────────────────────────────────────────────────

from chatbot import ChatBot
_bot = ChatBot()

def _init_bot():
    if not _bot.load():
        _bot.train()

@app.route('/api/query', methods=['POST'])
def query():
    d    = request.get_json(force=True)
    text = d.get('text', '').strip()
    if not text:   return jsonify({'error': 'Пустой запрос'}), 400
    if len(text) > 500: return jsonify({'error': 'Слишком длинный текст'}), 400
    return jsonify(_bot.predict_detailed(text))

@app.route('/api/model-info')
def model_info():
    return jsonify(_bot.get_model_info())

@app.route('/api/weights/<int:layer_idx>')
def weights(layer_idx):
    return jsonify(_bot.get_weights_for_layer(layer_idx))

@app.route('/api/retrain', methods=['POST'])
def retrain():
    try:
        for p in [_bot.MODEL_PATH, _bot.META_PATH]:
            if os.path.exists(p): os.remove(p)
        _bot.is_trained = False
        _bot.train()
        return jsonify({'status': 'ok'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/training-history')
def training_history():
    if not _bot.is_trained: return jsonify({'loss': [], 'acc': []})
    return jsonify({'loss': _bot.nn.loss_history[::5], 'acc': _bot.nn.acc_history[::5]})

@app.route('/api/vocabulary')
def vocabulary():
    if not _bot.is_trained: return jsonify([])
    return jsonify({'words': _bot.processor.vocabulary, 'size': len(_bot.processor.vocabulary)})


# ──────────────────────────────────────────────────────────────
# GPT (kept as-is)
# ──────────────────────────────────────────────────────────────

_gpt_model     = None
_gpt_tokenizer = None

def _load_gpt():
    global _gpt_model, _gpt_tokenizer
    if os.path.exists('gpt_model.json') and os.path.exists('gpt_tokenizer.json'):
        try:
            from transformer import GPT, CharTokenizer
            _gpt_tokenizer = CharTokenizer.load('gpt_tokenizer.json')
            _gpt_model     = GPT.load('gpt_model.json')
            print('  GPT модель загружена.')
        except Exception as e:
            print(f'  GPT не загружен: {e}')

@app.route('/api/gpt/info')
def gpt_info():
    if _gpt_model is None:
        return jsonify({'available': False})
    with open('gpt_history.json', encoding='utf-8') as f:
        hist = json.load(f)
    m = _gpt_model
    return jsonify({'available': True, 'params': m.count_params(),
                    'vocab_size': m.vocab_size, 'd_model': m.d_model,
                    'n_heads': m.n_heads, 'n_layers': m.n_layers,
                    'd_ff': m.d_ff, 'context_len': m.context_len,
                    'loss_history': hist.get('loss', [])[::5]})

@app.route('/api/gpt/generate', methods=['POST'])
def gpt_generate():
    if _gpt_model is None:
        return jsonify({'error': 'GPT не загружен. Запустите train_gpt.py'}), 503
    d           = request.get_json(force=True)
    prompt      = d.get('prompt', '\n')
    max_new     = min(int(d.get('max_new', 200)), 400)
    temperature = float(d.get('temperature', 0.8))
    top_k       = int(d.get('top_k', 40))
    try:
        ids = _gpt_tokenizer.encode(prompt) or [0]
        ids = _gpt_model.generate(ids, max_new=max_new, temperature=temperature, top_k=top_k)
        return jsonify({'prompt': prompt,
                        'generated': _gpt_tokenizer.decode(ids[len(_gpt_tokenizer.encode(prompt)):]),
                        'full_text': _gpt_tokenizer.decode(ids)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ──────────────────────────────────────────────────────────────
# STATIC FILES
# ──────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory(BASE_DIR, path)


# ──────────────────────────────────────────────────────────────
# STARTUP
# ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('\n══════════════════════════════════════════')
    print('  AI PLATFORM — ЗАПУСК')
    print('══════════════════════════════════════════')
    _init_bot()
    _load_gpt()
    print('\n  Открой браузер: http://localhost:5000\n')
    app.run(debug=False, host='0.0.0.0', port=5000)
