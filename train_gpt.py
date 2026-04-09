"""
Скрипт обучения GPT-трансформера с нуля.
Запуск: python train_gpt.py
Сохраняет: gpt_model.json, gpt_tokenizer.json
"""

import sys, os, time, math, json
os.environ['PYTHONIOENCODING'] = 'utf-8'

import numpy as np
from transformer import GPT, CharTokenizer
from corpus import TEXT

# ─────────────────────────────────────────────────────────────────
# КОНФИГУРАЦИЯ
# ─────────────────────────────────────────────────────────────────

CFG = {
    # Архитектура (оптимизировано для CPU обучения)
    'd_model':     64,       # размерность эмбеддингов
    'n_heads':     4,        # голов внимания
    'n_layers':    3,        # трансформерных блоков
    'd_ff':        256,      # размерность FFN
    'context_len': 128,      # длина контекста (токенов)

    # Обучение
    'lr':          3e-3,     # скорость обучения
    'epochs':      400,      # количество эпох (каждая = 1 мини-батч)
    'batch_size':  12,       # размер батча
    'seq_len':     48,       # длина одной обучающей последовательности

    # Пути
    'model_path':  'gpt_model.json',
    'tok_path':    'gpt_tokenizer.json',
}

# ─────────────────────────────────────────────────────────────────
# ПОДГОТОВКА ДАННЫХ
# ─────────────────────────────────────────────────────────────────

def prepare_data(text, tokenizer, seq_len):
    """Нарезаем корпус на (input, target) пары."""
    ids = tokenizer.encode(text)
    X, Y = [], []
    step = seq_len // 2   # 50% перекрытие
    for i in range(0, len(ids) - seq_len - 1, step):
        X.append(ids[i:i + seq_len])
        Y.append(ids[i + 1:i + seq_len + 1])
    return np.array(X), np.array(Y)

def get_batch(X, Y, batch_size):
    """Случайный батч."""
    idx = np.random.randint(0, len(X), size=batch_size)
    return X[idx], Y[idx]

# ─────────────────────────────────────────────────────────────────
# ОБУЧЕНИЕ
# ─────────────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("  GPT Transformer — обучение с нуля")
    print("=" * 60)

    # Токенизатор
    tokenizer = CharTokenizer()
    tokenizer.build(TEXT)
    tokenizer.save(CFG['tok_path'])
    vocab_size = tokenizer.vocab_size
    print(f"  Словарь: {vocab_size} символов")

    # Данные
    X, Y = prepare_data(TEXT, tokenizer, CFG['seq_len'])
    print(f"  Последовательностей: {len(X)}")
    print(f"  Длина корпуса: {len(TEXT):,} символов")

    # Модель
    model = GPT(
        vocab_size   = vocab_size,
        d_model      = CFG['d_model'],
        n_heads      = CFG['n_heads'],
        n_layers     = CFG['n_layers'],
        d_ff         = CFG['d_ff'],
        context_len  = CFG['context_len'],
    )
    n_params = model.count_params()
    print(f"  Параметров: {n_params:,}")
    print(f"  Устройство: CPU (NumPy)")
    print("=" * 60)

    history = []
    best_loss = float('inf')

    t0 = time.time()
    for epoch in range(1, CFG['epochs'] + 1):
        # Мини-батч
        bx, by = get_batch(X, Y, CFG['batch_size'])

        epoch_loss = 0.0
        model.zero_grad()

        for i in range(len(bx)):
            logits, _ = model.forward(bx[i].tolist())
            loss = model.backward(logits, by[i].tolist())
            epoch_loss += loss

        # Усредняем градиенты по батчу
        n = len(bx)
        for p in model.all_params():
            p.grad /= n

        # Шаг Adam
        model.update(lr=CFG['lr'])

        epoch_loss /= n
        history.append(float(epoch_loss))

        # Прогресс
        if epoch % 10 == 0 or epoch <= 5:
            elapsed = time.time() - t0
            eta_s   = elapsed / epoch * (CFG['epochs'] - epoch)
            eta_m   = eta_s / 60.0
            bar     = int(epoch / CFG['epochs'] * 30)
            bar_str = '[' + '#' * bar + '-' * (30 - bar) + ']'
            print(f"  Epoch {epoch:4d}/{CFG['epochs']}  {bar_str}  "
                  f"loss={epoch_loss:.4f}  "
                  f"eta={eta_m:.1f}min", flush=True)

            # Пример генерации
            if epoch % 50 == 0:
                sample_text = _sample(model, tokenizer, "\n", 80, 0.7)
                print(f"  Пример: {repr(sample_text[:80])}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            if epoch % 50 == 0:
                model.save(CFG['model_path'])

    # Финальное сохранение
    model.save(CFG['model_path'])

    # История обучения
    hist_path = 'gpt_history.json'
    with open(hist_path, 'w', encoding='utf-8') as f:
        json.dump({'loss': history, 'config': CFG, 'params': n_params,
                   'vocab_size': vocab_size}, f)
    print(f"\n  История → {hist_path}")

    # Финальный тест генерации
    print("\n" + "=" * 60)
    print("  ГЕНЕРАЦИЯ ТЕКСТА (тест)")
    print("=" * 60)
    prompts = ["\n", "Нейрон", "Transformer", "Обучение"]
    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        gen = model.generate(ids, max_new=150, temperature=0.8, top_k=40)
        text = tokenizer.decode(gen)
        print(f"\n  Промпт: {repr(prompt)}")
        print(f"  {text[:200]}")

    elapsed_total = (time.time() - t0) / 60
    print(f"\n  Обучение завершено за {elapsed_total:.1f} минут")
    print(f"  Лучший loss: {best_loss:.4f}")
    print(f"  Модель: {CFG['model_path']}")
    return model, tokenizer, history


def _sample(model, tokenizer, prompt, max_new, temp):
    """Быстрая генерация для проверки прогресса."""
    ids = tokenizer.encode(prompt)
    gen = model.generate(ids, max_new=max_new, temperature=temp, top_k=40)
    return tokenizer.decode(gen)


# ─────────────────────────────────────────────────────────────────
# ПРОВЕРКА ПОСЛЕ ОБУЧЕНИЯ
# ─────────────────────────────────────────────────────────────────

def test_loaded_model():
    """Проверяем что модель сохранилась и загружается корректно."""
    print("\n  Тест загрузки модели...")
    model = GPT.load(CFG['model_path'])
    tokenizer = CharTokenizer.load(CFG['tok_path'])
    text = _sample(model, tokenizer, "Нейронная сеть", 100, 0.7)
    print(f"  Генерация после загрузки: {repr(text[:120])}")
    print("  OK")


if __name__ == '__main__':
    np.random.seed(42)
    model, tokenizer, history = train()
    test_loaded_model()
