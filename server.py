"""
Flask сервер — API для нейросети + раздача статики
"""

import os, json
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from chatbot import ChatBot

app = Flask(__name__, static_folder='static')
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
# STATIC FILES
# ─────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('static', path)


# ─────────────────────────────────────────────────────────
# ЗАПУСК
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    init_bot()
    _load_gpt_if_exists()
    print("\n  Сервер запускается на http://localhost:5000")
    print("  Открой браузер и перейди по адресу выше\n")
    app.run(debug=False, host='0.0.0.0', port=5000)
