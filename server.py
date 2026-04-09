"""
Flask сервер — API для нейросети + раздача статики
"""

import os, json
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from chatbot import ChatBot

app = Flask(__name__, static_folder='static')
CORS(app)

# ── Глобальный экземпляр чатбота ──────────────────────────
bot = ChatBot()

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
    print("\n  Сервер запускается на http://localhost:5000")
    print("  Открой браузер и перейди по адресу выше\n")
    app.run(debug=False, host='0.0.0.0', port=5000)
