"""
╔══════════════════════════════════════════════════════════╗
║   ЧАТБОТ — Классификация намерений (Intent Detection)   ║
║   Текст → Токены → Вектор → Нейросеть → Ответ           ║
╚══════════════════════════════════════════════════════════╝
"""

import numpy as np
import json
import re
import os
import random
from neural_network import NeuralNetwork, DenseLayer

# ─────────────────────────────────────────────────────────
# ДАТАСЕТ НАМЕРЕНИЙ (INTENTS)
# Каждый intent = набор паттернов (входы) + набор ответов
# ─────────────────────────────────────────────────────────

INTENTS = [
    {
        "tag": "greeting",
        "patterns": [
            "привет", "здравствуй", "здравствуйте", "привет как дела",
            "добрый день", "добрый вечер", "доброе утро", "хай", "хей",
            "hello", "hi", "hey", "greetings", "good morning",
            "приветствую", "рад тебя видеть", "приветик", "приветствие",
            "ку", "хелло", "хола", "доброго времени суток",
        ],
        "responses": [
            "Привет! Я нейронная сеть, обученная с нуля на Python и NumPy. Задавай любые вопросы!",
            "Здравствуй! Мои нейроны активированы и готовы к работе. Чем могу помочь?",
            "Привет! Твоё сообщение уже прошло через все мои слои и я рад поздороваться!",
        ]
    },
    {
        "tag": "farewell",
        "patterns": [
            "пока", "до свидания", "прощай", "до встречи", "увидимся",
            "bye", "goodbye", "see you", "farewell",
            "всего хорошего", "бывай", "до скорого", "ухожу",
            "выхожу", "хватит", "до завтра", "пока пока",
        ],
        "responses": [
            "До свидания! Было приятно обрабатывать твои запросы.",
            "Пока! Мои нейроны всегда рады твоему возвращению.",
            "До встречи! Помни: я учусь на каждом твоём вопросе.",
        ]
    },
    {
        "tag": "what_is_ai",
        "patterns": [
            "что такое ии", "что такое искусственный интеллект",
            "объясни ии", "расскажи про ии", "what is ai",
            "искусственный интеллект это", "что такое ai",
            "как работает ии", "ии это", "объясни искусственный интеллект",
            "для чего ии", "зачем ии", "смысл ии",
            "что означает ии", "расшифруй ии",
        ],
        "responses": [
            "ИИ — это системы, имитирующие когнитивные функции человека: обучение, распознавание паттернов, принятие решений. Я сам являюсь примером ИИ — нейронная сеть, обученная классифицировать тексты.",
            "Искусственный интеллект — область компьютерных наук, создающая машины, способные решать задачи, которые раньше требовали человеческого разума. Наша с тобой беседа — живая демонстрация!",
        ]
    },
    {
        "tag": "what_is_neural_network",
        "patterns": [
            "что такое нейронная сеть", "расскажи о нейронных сетях",
            "нейронная сеть это", "как устроена нейронная сеть",
            "what is neural network", "нейросеть это",
            "из чего состоит нейронная сеть", "объясни нейросеть",
            "что такое нейросеть", "нейросети это",
            "как работают нейронные сети", "принцип нейросети",
        ],
        "responses": [
            "Нейронная сеть — это математическая модель, вдохновлённая мозгом. Я состою из слоёв нейронов: входной слой принимает текст, скрытые слои извлекают признаки, выходной определяет намерение. Посмотри на визуализацию слева!",
            "Нейросеть — граф из нейронов, соединённых взвешенными связями. Каждый нейрон: z = Σ(wᵢ·xᵢ) + b, затем a = f(z). Обучение меняет веса w через обратное распространение ошибки.",
        ]
    },
    {
        "tag": "what_is_neuron",
        "patterns": [
            "что такое нейрон", "как работает нейрон", "нейрон это",
            "объясни нейрон", "из чего состоит нейрон",
            "what is neuron", "как устроен нейрон",
            "нейрон в нейросети", "искусственный нейрон",
            "как нейрон принимает решение", "что делает нейрон",
        ],
        "responses": [
            "Искусственный нейрон вычисляет взвешенную сумму входов: z = w₁x₁ + w₂x₂ + ... + b, затем применяет функцию активации: a = f(z). Если a > 0 (ReLU) — нейрон 'активен' и передаёт сигнал дальше.",
            "Нейрон — базовая единица сети. Он получает числа от предыдущего слоя, умножает каждое на свой вес, складывает, добавляет смещение и пропускает через активацию. Смотри на любой нейрон в визуализации!",
        ]
    },
    {
        "tag": "what_is_training",
        "patterns": [
            "как ты обучался", "расскажи об обучении", "что такое обучение нейросети",
            "как обучается нейросеть", "тренировка нейросети",
            "how do you learn", "что такое backpropagation",
            "как работает обратное распространение", "gradient descent",
            "градиентный спуск", "обратное распространение",
            "как нейросеть учится", "процесс обучения",
        ],
        "responses": [
            "Я обучался так: 1) Тексты-паттерны → векторы (bag of words). 2) Forward pass через мои слои → предсказание. 3) Кросс-энтропийная потеря измерила ошибку. 4) Backpropagation вычислил градиенты. 5) Adam optimizer обновил веса. Повторить 600 раз!",
            "Обучение — итеративный процесс минимизации функции потерь. Градиентный спуск двигает веса в направлении антиградиента. Adam делает это умнее: он адаптирует learning rate для каждого веса отдельно.",
        ]
    },
    {
        "tag": "what_is_weights",
        "patterns": [
            "что такое веса", "что такое веса нейросети", "веса это",
            "зачем нужны веса", "как работают веса",
            "what are weights", "матрица весов",
            "как инициализируются веса", "случайные веса",
            "как меняются веса", "обновление весов",
        ],
        "responses": [
            "Веса — числа на связях между нейронами. Они определяют насколько важен каждый входной сигнал. При инициализации — случайные (Xavier). При обучении — обновляются градиентным спуском. Посмотри на матрицу весов в разделе 'Веса'!",
            "Вес wᵢⱼ = насколько нейрон i влияет на нейрон j. Большой положительный вес — сильное возбуждение. Большой отрицательный — торможение. Близкий к нулю — практически нет связи. Это и есть 'знание' нейросети.",
        ]
    },
    {
        "tag": "what_is_activation",
        "patterns": [
            "что такое функция активации", "relu это", "sigmoid это",
            "зачем функция активации", "softmax это",
            "what is activation function", "что такое relu",
            "нелинейность нейросети", "зачем нелинейность",
            "как работает relu", "что такое tanh",
        ],
        "responses": [
            "Функция активации вносит нелинейность. Без неё сеть — просто линейная алгебра, неспособная учить сложные паттерны. ReLU: f(z) = max(0,z) — убивает отрицательные сигналы. Softmax: превращает числа в вероятности. Я использую ReLU в скрытых слоях и Softmax на выходе.",
            "ReLU (Rectified Linear Unit) — самая популярная активация: f(z) = max(0, z). Проста, быстра, не убивает градиенты. Softmax на выходном слое нормализует выходы в распределение вероятностей (сумма = 1).",
        ]
    },
    {
        "tag": "math_question",
        "patterns": [
            "посчитай", "сколько будет", "математика", "вычисли",
            "math", "calculate", "сложи", "умножь",
            "что такое матрица", "линейная алгебра",
            "производная", "интеграл", "матрица",
            "dot product", "скалярное произведение",
        ],
        "responses": [
            "Я не калькулятор, но знаю математику нейросетей! Ключевые операции: матричное умножение Z = X@W (dot product), производная для backprop, цепное правило. Всё это делается с NumPy у меня внутри.",
            "Математика нейросетей — линейная алгебра + матанализ. Прямой проход: Z = XW + b (матрица × матрица). Обратный: dL/dW = Xᵀ·dZ. Визуализация показывает реальные числа в каждом нейроне!",
        ]
    },
    {
        "tag": "who_are_you",
        "patterns": [
            "кто ты", "что ты такое", "представься", "расскажи о себе",
            "who are you", "what are you", "ты робот",
            "ты человек", "ты ии", "ты программа",
            "как тебя зовут", "твоё имя", "твоя суть",
        ],
        "responses": [
            "Я — нейронная сеть, написанная с нуля на Python и NumPy! Без TensorFlow, без PyTorch. Архитектура: Input→Dense(48,ReLU)→Dense(32,ReLU)→Dense(16,ReLU)→Output(Softmax). Обучен на 15 классах намерений.",
            "Я MLP (многослойный персептрон) — классическая нейросеть для классификации текста. Мои веса были случайными, потом я учился на паттернах, и теперь понимаю твои запросы. Посмотри как я работаю на визуализации!",
        ]
    },
    {
        "tag": "what_can_you_do",
        "patterns": [
            "что ты умеешь", "твои возможности", "что ты можешь",
            "what can you do", "помоги мне", "покажи что умеешь",
            "твои функции", "чем ты полезен",
            "зачем ты нужен", "твоя цель", "что ты делаешь",
        ],
        "responses": [
            "Я умею: отвечать на вопросы об ИИ, нейросетях и машинном обучении. Но главное — я ДЕМОНСТРИРУЮ как работает нейросеть изнутри! Каждый твой запрос визуализируется: видно какие нейроны активируются и с какой силой.",
            "Моя главная цель — показать как работает ИИ изнутри. Я классифицирую твой текст через слои нейронов, и сайт показывает этот процесс в реальном времени. Спрашивай об ИИ, нейронах, обучении — объясню!",
        ]
    },
    {
        "tag": "thanks",
        "patterns": [
            "спасибо", "благодарю", "спасибо большое", "thanks",
            "thank you", "merci", "gracias", "отлично",
            "классно", "круто", "здорово", "супер",
            "молодец", "хорошо", "ок", "понял",
        ],
        "responses": [
            "Пожалуйста! Мои нейроны рады были помочь.",
            "Всегда готов! Обработка твоих запросов — моё предназначение.",
            "Рад помочь! Задавай ещё вопросы — каждый запрос делает меня лучше.",
        ]
    },
    {
        "tag": "positive_emotion",
        "patterns": [
            "я счастлив", "всё хорошо", "отличный день", "я в восторге",
            "замечательно", "прекрасно", "всё отлично",
            "i am happy", "great day", "wonderful",
            "радость", "счастье", "хорошее настроение", "позитив",
        ],
        "responses": [
            "Отлично! Позитивные эмоции — лучший контекст для обучения. И для нейросетей тоже!",
            "Рад это слышать! Хорошее настроение — залог продуктивного обучения. Давай поговорим об ИИ?",
        ]
    },
    {
        "tag": "negative_emotion",
        "patterns": [
            "всё плохо", "я грущу", "грустно", "плохое настроение",
            "всё сломалось", "неудача", "провал",
            "sad", "bad day", "i am upset", "frustrated",
            "скучно", "тоскливо", "уныние", "депрессия",
        ],
        "responses": [
            "Понимаю. Но помни: нейронные сети тоже начинают с хаоса (случайных весов) и учатся через ошибки. Каждая неудача — это градиент в правильном направлении!",
            "Не переживай! Даже я делал много ошибок во время обучения. Главное — продолжать и корректировать направление.",
        ]
    },
    {
        "tag": "deep_learning",
        "patterns": [
            "что такое глубокое обучение", "deep learning",
            "cnn это", "rnn это", "lstm это", "transformer это",
            "gpt это", "что такое bert", "внимание в нейросетях",
            "attention mechanism", "свёрточная сеть",
            "рекуррентная сеть", "архитектуры нейросетей",
            "глубокие нейронные сети",
        ],
        "responses": [
            "Глубокое обучение (Deep Learning) — нейросети со многими слоями. CNN — для изображений (свёрточные фильтры). RNN/LSTM — для последовательностей. Transformer (GPT, BERT) — для текста через механизм внимания. Я — простой MLP, демонстрирующий основы!",
            "Я — классический MLP (многослойный персептрон), базовый тип. Более сложные: CNN (свёртки для изображений), LSTM (память для текста), Transformer (GPT-4 — тоже нейросеть, но с миллиардами параметров и механизмом self-attention).",
        ]
    },
]


# ─────────────────────────────────────────────────────────
# ТЕКСТОВЫЙ ПРЕПРОЦЕССОР
# ─────────────────────────────────────────────────────────

class TextProcessor:
    """
    Преобразует текст в числовой вектор (Bag of Words).

    Процесс:
        "Привет как дела" → ["привет", "как", "дела"]
                         → [0, 0, 1, 0, 1, 0, 0, 1, ...]  (one-hot + BOW)
    """

    def __init__(self):
        self.vocabulary: list[str] = []
        self.word2idx: dict[str, int] = {}

    def tokenize(self, text: str) -> list[str]:
        """Разбивает текст на токены и очищает"""
        text = text.lower().strip()
        # Убираем знаки препинания, оставляем буквы, цифры, пробелы
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = text.split()
        return [t for t in tokens if len(t) > 1]

    def build_vocabulary(self, sentences: list[str]):
        """Строим словарь из всех обучающих предложений"""
        all_words = set()
        for sentence in sentences:
            for token in self.tokenize(sentence):
                all_words.add(token)
        self.vocabulary = sorted(list(all_words))
        self.word2idx = {w: i for i, w in enumerate(self.vocabulary)}
        print(f"  Словарь: {len(self.vocabulary)} уникальных токенов")

    def encode(self, text: str) -> tuple[np.ndarray, list[dict]]:
        """
        Преобразует текст в bag-of-words вектор.

        Возвращает:
            vector: массив (1, vocab_size) с 1 для найденных слов
            matches: список найденных слов с их индексами
        """
        tokens = self.tokenize(text)
        vector = np.zeros((1, len(self.vocabulary)), dtype=np.float64)
        matches = []

        for token in tokens:
            if token in self.word2idx:
                idx = self.word2idx[token]
                vector[0, idx] = 1.0
                matches.append({
                    'word': token,
                    'index': idx,
                    'found': True
                })
            else:
                matches.append({
                    'word': token,
                    'index': -1,
                    'found': False
                })

        return vector, matches

    def to_dict(self):
        return {
            'vocabulary': self.vocabulary,
            'word2idx': self.word2idx
        }

    @classmethod
    def from_dict(cls, d):
        p = cls()
        p.vocabulary = d['vocabulary']
        p.word2idx = d['word2idx']
        return p


# ─────────────────────────────────────────────────────────
# ЧАТБОТ — СОБИРАЕТ ВСЁ ВМЕСТЕ
# ─────────────────────────────────────────────────────────

class ChatBot:
    """
    Полная система чатбота:
        1) Препроцессор текста (токенизация → BOW)
        2) Нейронная сеть (MLP для классификации намерений)
        3) Генератор ответов (выбор из заготовленных ответов)
    """

    MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.json')
    META_PATH  = os.path.join(os.path.dirname(__file__), 'model_meta.json')

    def __init__(self):
        self.processor = TextProcessor()
        self.nn = NeuralNetwork()
        self.intents = INTENTS
        self.tags = [i['tag'] for i in INTENTS]
        self.is_trained = False

    # ── Подготовка данных ────────────────────────────────────

    def prepare_data(self):
        """Создаём обучающую выборку из INTENTS"""
        all_patterns = []
        for intent in self.intents:
            all_patterns.extend(intent['patterns'])

        self.processor.build_vocabulary(all_patterns)
        n_classes = len(self.tags)
        vocab_size = len(self.processor.vocabulary)

        X_list, y_list = [], []
        for class_idx, intent in enumerate(self.intents):
            for pattern in intent['patterns']:
                vec, _ = self.processor.encode(pattern)
                X_list.append(vec[0])
                label = np.zeros(n_classes)
                label[class_idx] = 1.0
                y_list.append(label)

        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list, dtype=np.float64)
        print(f"  Датасет: {X.shape[0]} примеров, {vocab_size} признаков, {n_classes} классов")
        return X, y, vocab_size, n_classes

    # ── Построение архитектуры ───────────────────────────────

    def build_model(self, vocab_size: int, n_classes: int):
        """
        Архитектура нейронной сети:

        Input(vocab_size) → Dense(48, ReLU) → Dense(32, ReLU)
                         → Dense(24, ReLU) → Dense(n_classes, Softmax)

        Слои становятся меньше к выходу — воронка признаков.
        """
        self.nn = NeuralNetwork()
        self.nn.add(DenseLayer(vocab_size,  48, 'relu',    'Скрытый-1'))
        self.nn.add(DenseLayer(48,          32, 'relu',    'Скрытый-2'))
        self.nn.add(DenseLayer(32,          24, 'relu',    'Скрытый-3'))
        self.nn.add(DenseLayer(24,    n_classes,'softmax', 'Выходной'))

    # ── Обучение ─────────────────────────────────────────────

    def train(self):
        print("\n══════════════════════════════════════════")
        print("  ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ")
        print("══════════════════════════════════════════")

        X, y, vocab_size, n_classes = self.prepare_data()
        self.build_model(vocab_size, n_classes)
        self.nn.summary()

        print("  Начинаем обучение...\n")
        losses, accs = self.nn.train(
            X, y,
            epochs=700,
            lr=0.001,
            batch_size=16,
            verbose=True
        )

        final_acc = accs[-1] * 100
        print(f"\n  ✓ Обучение завершено! Точность: {final_acc:.1f}%")

        self._save_all()
        self.is_trained = True
        return losses, accs

    # ── Save / Load ──────────────────────────────────────────

    def _save_all(self):
        self.nn.save(self.MODEL_PATH)
        meta = {
            'processor': self.processor.to_dict(),
            'tags': self.tags,
            'intents': self.intents,
            'architecture': [l.get_state()['name'] if hasattr(l, '_a') else l.name
                             for l in self.nn.layers],
        }
        with open(self.META_PATH, 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"  Метаданные сохранены → {self.META_PATH}")

    def load(self) -> bool:
        if not os.path.exists(self.MODEL_PATH) or not os.path.exists(self.META_PATH):
            return False
        self.nn.load(self.MODEL_PATH)
        with open(self.META_PATH, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        self.processor = TextProcessor.from_dict(meta['processor'])
        self.tags = meta['tags']
        self.intents = meta['intents']
        self.is_trained = True
        print(f"  ✓ Модель загружена. Словарь: {len(self.processor.vocabulary)} слов, "
              f"Классов: {len(self.tags)}")
        return True

    # ── Предсказание ─────────────────────────────────────────

    def predict_detailed(self, text: str) -> dict:
        """
        Полный предсказательный конвейер с данными для визуализации.

        Возвращает:
            intent: предсказанный класс
            response: текст ответа
            confidence: уверенность (0-1)
            visualization: данные для отрисовки нейросети
        """
        if not self.is_trained:
            return {'error': 'Модель не обучена'}

        # Шаг 1: Токенизация
        tokens = self.processor.tokenize(text)

        # Шаг 2: Векторизация (Bag of Words)
        input_vector, matches = self.processor.encode(text)

        # Шаг 3: Forward pass через нейросеть (с деталями)
        detailed = self.nn.forward_detailed(input_vector)

        # Шаг 4: Определение намерения
        output_probs = np.array(detailed['output'])
        pred_idx = int(np.argmax(output_probs))
        confidence = float(output_probs[pred_idx])

        # Шаг 5: Выбор ответа
        intent_data = self.intents[pred_idx]
        response = random.choice(intent_data['responses'])

        # Формируем словарь всех уверенностей
        all_confidences = {
            tag: round(float(output_probs[i]), 4)
            for i, tag in enumerate(self.tags)
        }

        # Шаг 6: Пошаговое объяснение
        steps = self._build_steps(tokens, matches, input_vector, detailed)

        return {
            'intent': self.tags[pred_idx],
            'response': response,
            'confidence': round(confidence, 4),
            'all_confidences': all_confidences,
            'tokens': tokens,
            'input_matches': matches,
            'input_vector_nonzero': int(np.sum(input_vector > 0)),
            'vocab_size': len(self.processor.vocabulary),
            'layers': detailed['layers'],
            'steps': steps,
            'loss_history': self.nn.loss_history[::5],   # каждый 5-й для графика
            'acc_history': self.nn.acc_history[::5],
        }

    def _build_steps(self, tokens, matches, vector, detailed) -> list:
        """Строим пошаговое объяснение для UI"""
        found = [m for m in matches if m['found']]
        not_found = [m for m in matches if not m['found']]

        steps = [
            {
                'step': 1,
                'title': 'Токенизация',
                'icon': '✂️',
                'description': f'Текст разбит на {len(tokens)} токен(а/ов)',
                'details': f'Токены: {" | ".join(tokens) if tokens else "(пусто)"}',
                'highlight': 'input'
            },
            {
                'step': 2,
                'title': 'Поиск в словаре',
                'icon': '📖',
                'description': f'Найдено {len(found)} из {len(tokens)} токенов в словаре ({len(not_found)} не найдено)',
                'details': f'Найдены: {[m["word"] for m in found]}\nНе найдены: {[m["word"] for m in not_found]}',
                'highlight': 'input'
            },
            {
                'step': 3,
                'title': 'Bag-of-Words вектор',
                'icon': '🔢',
                'description': f'Создан вектор размера {len(self.processor.vocabulary)}: {int(np.sum(vector))} ненулевых',
                'details': f'Ненулевые позиции: {[m["index"] for m in found]}',
                'highlight': 'input'
            },
        ]

        layer_names = ['Скрытый-1', 'Скрытый-2', 'Скрытый-3', 'Выходной']
        icons = ['⚡', '🔥', '💡', '🎯']
        for i, (layer, icon) in enumerate(zip(detailed['layers'][1:], icons)):
            vals = np.array(layer['values'])
            active = int(np.sum(vals > 0.01))
            mean_act = float(np.mean(vals))
            steps.append({
                'step': 4 + i,
                'title': f'Слой {layer["name"]}',
                'icon': icon,
                'description': f'{layer["n_neurons"]} нейронов | активных: {active} | ср. активация: {mean_act:.3f}',
                'details': f'Активация: {layer["activation"].upper()}\nМакс: {max(layer["values"]):.4f}  Мин: {min(layer["values"]):.4f}',
                'highlight': f'layer_{i}'
            })

        return steps

    def get_model_info(self) -> dict:
        """Информация об архитектуре для фронтенда"""
        if not self.is_trained:
            return {}
        return {
            'vocab_size': len(self.processor.vocabulary),
            'n_classes': len(self.tags),
            'tags': self.tags,
            'architecture': [
                {
                    'name': l.name,
                    'n_inputs': l.n_inputs,
                    'n_neurons': l.n_neurons,
                    'activation': l.activation,
                    'params': l.W.size + l.b.size,
                }
                for l in self.nn.layers
            ],
            'total_params': sum(l.W.size + l.b.size for l in self.nn.layers),
            'loss_history': self.nn.loss_history[::5],
            'acc_history': self.nn.acc_history[::5],
        }

    def get_weights_for_layer(self, layer_idx: int) -> dict:
        """Матрица весов слоя для визуализации"""
        if layer_idx < 0 or layer_idx >= len(self.nn.layers):
            return {}
        layer = self.nn.layers[layer_idx]
        W = layer.W
        # Нормализуем для отображения
        W_norm = (W - W.min()) / (W.max() - W.min() + 1e-8)
        return {
            'name': layer.name,
            'shape': list(W.shape),
            'weights': W.tolist(),
            'weights_norm': W_norm.tolist(),
            'stats': {
                'min': round(float(W.min()), 4),
                'max': round(float(W.max()), 4),
                'mean': round(float(W.mean()), 4),
                'std': round(float(W.std()), 4),
            }
        }
