/**
 * ╔══════════════════════════════════════════════════════╗
 * ║  ЧАТБОТ — Намерения + NLP конвейер (JavaScript)     ║
 * ╚══════════════════════════════════════════════════════╝
 */

// ─────────────────────────────────────────────────────────
// ДАТАСЕТ НАМЕРЕНИЙ
// ─────────────────────────────────────────────────────────

const INTENTS = [
  {
    tag: 'greeting',
    patterns: [
      'привет','здравствуй','здравствуйте','привет как дела',
      'добрый день','добрый вечер','доброе утро','хай','хей',
      'hello','hi','hey','greetings','good morning',
      'приветствую','рад тебя видеть','приветик','доброго времени суток',
      'ку','хелло',
    ],
    responses: [
      'Привет! Я нейронная сеть, обученная с нуля на JavaScript. Задавай любые вопросы!',
      'Здравствуй! Мои нейроны активированы и готовы к работе. Чем могу помочь?',
      'Привет! Твоё сообщение только что прошло через все мои слои — рад поздороваться!',
    ]
  },
  {
    tag: 'farewell',
    patterns: [
      'пока','до свидания','прощай','до встречи','увидимся',
      'bye','goodbye','see you','farewell',
      'всего хорошего','бывай','до скорого','ухожу','до завтра',
    ],
    responses: [
      'До свидания! Было приятно обрабатывать твои запросы.',
      'Пока! Мои нейроны всегда рады твоему возвращению.',
      'До встречи! Помни: я учусь на каждом вопросе.',
    ]
  },
  {
    tag: 'what_is_ai',
    patterns: [
      'что такое ии','что такое искусственный интеллект',
      'объясни ии','расскажи про ии','what is ai','искусственный интеллект это',
      'как работает ии','ии это','объясни искусственный интеллект',
      'зачем ии','смысл ии','что означает ии',
    ],
    responses: [
      'ИИ — это системы, имитирующие когнитивные функции человека: обучение, распознавание паттернов, принятие решений. Я сам являюсь примером ИИ — нейронная сеть, обученная классифицировать тексты.',
      'Искусственный интеллект — область компьютерных наук, создающая машины, способные решать задачи, требовавшие человеческого разума. Наша беседа — живая демонстрация!',
    ]
  },
  {
    tag: 'what_is_neural_network',
    patterns: [
      'что такое нейронная сеть','расскажи о нейронных сетях',
      'нейронная сеть это','как устроена нейронная сеть',
      'what is neural network','нейросеть это',
      'из чего состоит нейронная сеть','объясни нейросеть',
      'что такое нейросеть','как работают нейронные сети',
    ],
    responses: [
      'Нейронная сеть — это математическая модель, вдохновлённая мозгом. Я состою из слоёв нейронов: входной слой принимает текст, скрытые слои извлекают признаки, выходной определяет намерение. Смотри на визуализацию слева!',
      'Нейросеть — граф нейронов со взвешенными связями. Каждый нейрон: z = Σ(wᵢ·xᵢ) + b, затем a = f(z). Обучение меняет веса w через обратное распространение ошибки.',
    ]
  },
  {
    tag: 'what_is_neuron',
    patterns: [
      'что такое нейрон','как работает нейрон','нейрон это',
      'объясни нейрон','из чего состоит нейрон',
      'what is neuron','как устроен нейрон',
      'нейрон в нейросети','искусственный нейрон',
      'как нейрон принимает решение',
    ],
    responses: [
      'Искусственный нейрон вычисляет взвешенную сумму входов: z = w₁x₁ + w₂x₂ + ... + b, затем применяет функцию активации: a = f(z). Если a > 0 (ReLU) — нейрон «активен» и передаёт сигнал дальше.',
      'Нейрон — базовая единица сети. Он получает числа от предыдущего слоя, умножает каждое на свой вес, складывает, добавляет смещение, пропускает через активацию. Кликни на любой нейрон в визуализации!',
    ]
  },
  {
    tag: 'what_is_training',
    patterns: [
      'как ты обучался','расскажи об обучении','что такое обучение нейросети',
      'как обучается нейросеть','тренировка нейросети',
      'how do you learn','что такое backpropagation',
      'как работает обратное распространение','gradient descent',
      'градиентный спуск','обратное распространение','как нейросеть учится',
    ],
    responses: [
      'Я обучался так: 1) Тексты-паттерны → векторы (bag of words). 2) Forward pass → предсказание. 3) Кросс-энтропийная потеря измерила ошибку. 4) Backpropagation вычислил градиенты. 5) Adam обновил веса. Повторить 700 раз!',
      'Обучение — итеративная минимизация функции потерь. Градиентный спуск движет веса антиградиентом. Adam адаптирует learning rate для каждого веса отдельно.',
    ]
  },
  {
    tag: 'what_is_weights',
    patterns: [
      'что такое веса','веса это','зачем нужны веса','как работают веса',
      'what are weights','матрица весов','как инициализируются веса',
      'как меняются веса','обновление весов','случайные веса',
    ],
    responses: [
      'Веса — числа на связях между нейронами. Они определяют насколько важен каждый входной сигнал. При инициализации — случайные (Xavier). При обучении — обновляются градиентным спуском. Посмотри на вкладку «Веса»!',
      'Вес wᵢⱼ = насколько нейрон i влияет на нейрон j. Большой положительный — сильное возбуждение. Большой отрицательный — торможение. Близкий к нулю — слабая связь. Это и есть «знание» сети.',
    ]
  },
  {
    tag: 'what_is_activation',
    patterns: [
      'что такое функция активации','relu это','sigmoid это',
      'зачем функция активации','softmax это',
      'what is activation function','что такое relu',
      'нелинейность нейросети','зачем нелинейность',
      'как работает relu','что такое tanh',
    ],
    responses: [
      'Функция активации вносит нелинейность. Без неё сеть — просто линейная алгебра, неспособная учить сложные паттерны. ReLU: f(z) = max(0,z) — убивает отрицательные сигналы. Softmax: превращает числа в вероятности.',
      'ReLU — самая популярная активация: f(z) = max(0, z). Проста, быстра, не убивает градиенты. Softmax на выходном слое нормализует выходы в распределение вероятностей (сумма = 1).',
    ]
  },
  {
    tag: 'math_question',
    patterns: [
      'посчитай','сколько будет','математика','вычисли',
      'math','calculate','что такое матрица','линейная алгебра',
      'производная','матрица','dot product','скалярное произведение',
    ],
    responses: [
      'Я не калькулятор, но знаю математику нейросетей! Ключевые операции: матричное умножение Z = X@W (dot product), производная для backprop, цепное правило. Всё это реализовано в js/nn.js!',
      'Математика нейросетей — линейная алгебра + матанализ. Прямой проход: Z = XW + b. Обратный: dL/dW = Xᵀ·dZ. Визуализация показывает реальные числа в каждом нейроне!',
    ]
  },
  {
    tag: 'who_are_you',
    patterns: [
      'кто ты','что ты такое','представься','расскажи о себе',
      'who are you','what are you','ты робот','ты человек','ты ии',
      'как тебя зовут','твоё имя',
    ],
    responses: [
      'Я — нейронная сеть, написанная с нуля на JavaScript! Без TensorFlow, без PyTorch. Архитектура: Input→Dense(48,ReLU)→Dense(32,ReLU)→Dense(24,ReLU)→Softmax(15). Работаю прямо в браузере.',
      'Я MLP (многослойный персептрон) — классическая нейросеть для классификации текста. Мои веса были случайными, потом я учился на паттернах. Теперь понимаю твои запросы. Наблюдай на визуализации!',
    ]
  },
  {
    tag: 'what_can_you_do',
    patterns: [
      'что ты умеешь','твои возможности','что ты можешь',
      'what can you do','твои функции','чем ты полезен',
      'зачем ты нужен','твоя цель','что ты делаешь',
    ],
    responses: [
      'Я умею отвечать на вопросы об ИИ и нейросетях. Но главное — ПОКАЗЫВАЮ как работает нейросеть изнутри! Каждый запрос визуализируется: видно какие нейроны активируются и с какой силой.',
      'Моя цель — показать как работает ИИ изнутри. Я классифицирую твой текст через слои нейронов, и сайт показывает этот процесс в реальном времени. Спрашивай — объясню!',
    ]
  },
  {
    tag: 'thanks',
    patterns: [
      'спасибо','благодарю','спасибо большое','thanks',
      'thank you','отлично','классно','круто','здорово','супер','молодец',
    ],
    responses: [
      'Пожалуйста! Мои нейроны рады были помочь.',
      'Всегда готов! Обработка запросов — моё предназначение.',
      'Рад помочь! Задавай ещё вопросы.',
    ]
  },
  {
    tag: 'positive_emotion',
    patterns: [
      'я счастлив','всё хорошо','отличный день','я в восторге',
      'замечательно','прекрасно','всё отлично','i am happy','great day',
      'радость','счастье','хорошее настроение','позитив',
    ],
    responses: [
      'Отлично! Позитивные эмоции — лучший контекст для обучения. Для нейросетей тоже!',
      'Рад это слышать! Давай поговорим об ИИ или нейронах?',
    ]
  },
  {
    tag: 'negative_emotion',
    patterns: [
      'всё плохо','я грущу','грустно','плохое настроение',
      'неудача','провал','sad','bad day','i am upset',
      'скучно','тоскливо','уныние',
    ],
    responses: [
      'Понимаю. Но помни: нейронные сети начинают с хаоса (случайных весов) и учатся через ошибки. Каждая неудача — это градиент в правильном направлении!',
      'Не переживай! Даже я ошибался во время обучения. Главное — продолжать и корректировать направление.',
    ]
  },
  {
    tag: 'deep_learning',
    patterns: [
      'что такое глубокое обучение','deep learning',
      'cnn это','rnn это','lstm это','transformer это',
      'gpt это','что такое bert','внимание в нейросетях',
      'attention mechanism','свёрточная сеть','рекуррентная сеть',
      'глубокие нейронные сети',
    ],
    responses: [
      'Глубокое обучение — нейросети со многими слоями. CNN — для изображений. RNN/LSTM — для последовательностей. Transformer (GPT, BERT) — для текста с механизмом внимания. Я — простой MLP, демонстрирующий основы!',
      'Я классический MLP. Более сложные: CNN (свёртки для изображений), LSTM (память для текста), Transformer (GPT-4 — тоже нейросеть, но с миллиардами параметров и self-attention).',
    ]
  },
];

// ─────────────────────────────────────────────────────────
// TEXT PROCESSOR
// Текст → Bag-of-Words вектор
// ─────────────────────────────────────────────────────────

class TextProcessor {
  constructor() {
    this.vocabulary = [];   // Sorted unique words
    this.word2idx = {};     // word → index
  }

  tokenize(text) {
    return text.toLowerCase()
      .replace(/[^\wа-яёА-ЯЁ\s]/gi, ' ')
      .split(/\s+/)
      .filter(t => t.length > 1);
  }

  buildVocabulary(sentences) {
    const words = new Set();
    for (const s of sentences)
      for (const t of this.tokenize(s)) words.add(t);
    this.vocabulary = Array.from(words).sort();
    this.word2idx = Object.fromEntries(this.vocabulary.map((w, i) => [w, i]));
  }

  // Кодирует текст в Bag-of-Words вектор
  encode(text) {
    const tokens = this.tokenize(text);
    const vector = new Float64Array(this.vocabulary.length);
    const matches = [];

    for (const token of tokens) {
      if (token in this.word2idx) {
        const idx = this.word2idx[token];
        vector[idx] = 1.0;
        matches.push({ word: token, index: idx, found: true });
      } else {
        matches.push({ word: token, index: -1, found: false });
      }
    }

    return { vector, matches, tokens };
  }

  fromData(vocab, word2idx) {
    this.vocabulary = vocab;
    this.word2idx   = word2idx;
  }
}

// ─────────────────────────────────────────────────────────
// CHATBOT
// ─────────────────────────────────────────────────────────

class ChatBot {
  constructor() {
    this.processor = new TextProcessor();
    this.nn        = null;
    this.tags      = INTENTS.map(i => i.tag);
    this.intents   = INTENTS;
    this.ready     = false;
  }

  // Загрузка весов из model.json + meta из model_meta.json
  async loadFromFiles() {
    const [modelResp, metaResp] = await Promise.all([
      fetch('./model.json'),
      fetch('./model_meta.json'),
    ]);

    if (!modelResp.ok) throw new Error('model.json не найден');
    if (!metaResp.ok)  throw new Error('model_meta.json не найден');

    const modelJson = await modelResp.json();
    const metaJson  = await metaResp.json();

    this.nn = NeuralNetwork.fromJSON(modelJson);
    this.processor.fromData(metaJson.processor.vocabulary, metaJson.processor.word2idx);
    this.tags = metaJson.tags;
    this.intents = metaJson.intents || INTENTS;
    this.ready = true;

    return {
      vocabSize: this.processor.vocabulary.length,
      classes:   this.tags.length,
      params:    this.nn.layers.reduce((s, l) => s + l.n_inputs * l.n_neurons + l.n_neurons, 0),
      accuracy:  this.nn.accHistory.length
        ? (this.nn.accHistory[this.nn.accHistory.length - 1] * 100).toFixed(1) + '%' : '—',
      architecture: this.nn.layers.map(l => ({
        name: l.name, n_inputs: l.n_inputs,
        n_neurons: l.n_neurons, activation: l.activation,
      })),
    };
  }

  // Обучить с нуля в браузере
  async trainFromScratch(onProgress, onEpoch, stopSignal) {
    // Строим словарь и датасет
    const allPatterns = this.intents.flatMap(i => i.patterns);
    this.processor.buildVocabulary(allPatterns);
    const vocabSize = this.processor.vocabulary.length;
    const nClasses  = this.tags.length;

    // Собираем обучающую выборку
    const X = [], y = [];
    for (let ci = 0; ci < this.intents.length; ci++) {
      for (const pattern of this.intents[ci].patterns) {
        const { vector } = this.processor.encode(pattern);
        X.push(vector);
        const label = new Float64Array(nClasses);
        label[ci] = 1.0;
        y.push(label);
      }
    }

    // Строим архитектуру
    this.nn = new NeuralNetwork();
    this.nn.add(new DenseLayer(vocabSize, 48, 'relu',    'Скрытый-1'));
    this.nn.add(new DenseLayer(48,        32, 'relu',    'Скрытый-2'));
    this.nn.add(new DenseLayer(32,        24, 'relu',    'Скрытый-3'));
    this.nn.add(new DenseLayer(24, nClasses,  'softmax', 'Выходной'));

    await this.nn.train(X, y, { epochs: 500, lr: 0.001, onProgress, onEpoch, stopSignal });
    this.ready = true;

    return {
      vocabSize, classes: nClasses,
      params: this.nn.layers.reduce((s, l) => s + l.n_inputs * l.n_neurons + l.n_neurons, 0),
      accuracy: (this.nn.accHistory[this.nn.accHistory.length - 1] * 100).toFixed(1) + '%',
    };
  }

  // Обработать запрос пользователя
  predict(text) {
    if (!this.ready) return null;

    const { vector, matches, tokens } = this.processor.encode(text);
    const detailed = this.nn.forwardDetailed(vector);
    const probs    = detailed.output;

    const predIdx    = argmax(probs);
    const confidence = probs[predIdx];
    const intent     = this.intents[predIdx];
    const response   = intent.responses[Math.floor(Math.random() * intent.responses.length)];

    const allConf = Object.fromEntries(this.tags.map((t, i) => [t, +probs[i].toFixed(4)]));

    // Шаги объяснения
    const found    = matches.filter(m => m.found);
    const notFound = matches.filter(m => !m.found);

    const steps = [
      {
        step: 1, icon: '✂️', title: 'Токенизация',
        desc:   `Текст разбит на ${tokens.length} токен(а/ов)`,
        detail: `Токены: ${tokens.join(' | ') || '(пусто)'}`,
      },
      {
        step: 2, icon: '📖', title: 'Поиск в словаре',
        desc:   `Найдено ${found.length}/${tokens.length} токенов (словарь: ${this.processor.vocabulary.length} слов)`,
        detail: `Найдены: [${found.map(m => m.word).join(', ')}]\nНе найдены: [${notFound.map(m => m.word).join(', ')}]`,
      },
      {
        step: 3, icon: '🔢', title: 'Bag-of-Words вектор',
        desc:   `Вектор размера ${vector.length}: ${found.length} ненулевых значений`,
        detail: `Индексы в словаре: [${found.map(m => m.index).join(', ')}]`,
      },
      ...detailed.layers.slice(1).map((layer, i) => {
        const vals   = layer.values;
        const active = vals.filter(v => v > 0.01).length;
        const mean   = (vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(3);
        const icons  = ['⚡', '🔥', '💡', '🎯'];
        return {
          step: 4 + i, icon: icons[i] || '●', title: `Слой ${layer.name}`,
          desc:   `${layer.n_neurons} нейронов | активных: ${active} | среднее: ${mean}`,
          detail: `${layer.activation.toUpperCase()}\nМакс: ${Math.max(...vals).toFixed(4)} | Мин: ${Math.min(...vals).toFixed(4)}`,
        };
      }),
    ];

    return {
      intent:      this.tags[predIdx],
      response,
      confidence:  +confidence.toFixed(4),
      allConf,
      tokens,
      matches,
      inputVector: Array.from(vector),
      layers:      detailed.layers,
      steps,
      lossHistory: this.nn.lossHistory.filter((_, i) => i % 5 === 0),
      accHistory:  this.nn.accHistory.filter((_,  i) => i % 5 === 0),
    };
  }

  getModelInfo() {
    if (!this.nn) return null;
    return {
      vocabSize: this.processor.vocabulary.length,
      nClasses:  this.tags.length,
      tags:      this.tags,
      architecture: this.nn.layers.map(l => ({
        name: l.name, n_inputs: l.n_inputs,
        n_neurons: l.n_neurons, activation: l.activation,
        params: l.n_inputs * l.n_neurons + l.n_neurons,
      })),
      totalParams: this.nn.layers.reduce((s, l) => s + l.n_inputs * l.n_neurons + l.n_neurons, 0),
      lossHistory: this.nn.lossHistory.filter((_, i) => i % 5 === 0),
      accHistory:  this.nn.accHistory.filter((_,  i) => i % 5 === 0),
    };
  }

  getWeightsForLayer(idx) {
    if (!this.nn || idx < 0 || idx >= this.nn.layers.length) return null;
    const l = this.nn.layers[idx];
    const W = l.W;  // [n_inputs][n_neurons]
    const flat = W.flat();
    const min = Math.min(...flat), max = Math.max(...flat);
    const norm = W.map(row => row.map(v => (v - min) / (max - min + 1e-8)));
    return {
      name: l.name,
      shape: [l.n_inputs, l.n_neurons],
      weights: W,
      weightsNorm: norm,
      stats: {
        min:  +min.toFixed(4),
        max:  +max.toFixed(4),
        mean: +(flat.reduce((a, b) => a + b, 0) / flat.length).toFixed(4),
        std:  +(Math.sqrt(flat.reduce((a, b) => a + (b - flat.reduce((x,y)=>x+y,0)/flat.length)**2, 0) / flat.length)).toFixed(4),
      }
    };
  }
}
