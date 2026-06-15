# CRFTorchModel — PyTorch CRF (GPU)

`crf_torch.py` — полная реализация CRF на PyTorch с поддержкой GPU. Включает: свою имплементацию LinearChainCRF, feature embedding, датасет, тренировочный цикл.

## Архитектура

```
Feature dict → Vocabulary → EmbeddingBag(mean) → Linear(64→36) → LinearChainCRF
```

1. **Feature dict** — от `crf_features.word_to_features` (~12 признаков на позицию)
2. **Vocabulary** — маппинг `{key=value}` → `int` (строится по всему датасету)
3. **EmbeddingBag** — `nn.EmbeddingBag(vocab_size, 64, mode='mean')` — усреднение эмбеддингов признаков
4. **Linear** — проекция 64 → `NUM_TAGS` (36 меток)
5. **LinearChainCRF** — forward-backward (NLL loss) и Viterbi decoding

---

## Метки (36 шт)

```python
ALL_CHARS = 'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ -'  # 33 буквы + пробел + дефис
LABEL_TO_ID['END'] = 35  # конец слова
# Итого: NUM_TAGS = 36
```

---

## LinearChainCRF

Собственная имплементация CRF-слоя (без внешних зависимостей):

### forward(emissions, tags, mask) → loss

Вычисляет Negative Log-Likelihood:

```python
score = start_transitions[tags[0]] + sum(emissions[t, tags[t]] + transitions[tags[t-1], tags[t]]) + end_transitions[tags[-1]]
logZ = forward_algorithm(emissions)  # log partition function
loss = -(score - logZ).mean()
```

Позиции, помеченные `mask=False`, исключаются из `score` (умножением валидности на 0).

### decode(emissions, mask) → tags

Viterbi-декодирование с обратным проходом по backpointers.

### _compute_logZ(emissions, lengths)

Forward-алгоритм:

```python
alpha_0[j] = start[j] + emit[0, j]
alpha_t[j] = logsumexp(alpha_{t-1} + transitions[:, j]) + emit[t, j]
logZ = logsumexp(alpha_T + end)
```

---

## CRFTagger

Полная модель (nn.Module):

```python
class CRFTagger(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_tags):
        self.embedding = EmbeddingBag(vocab_size, embed_dim, mode='mean')
        self.projection = Linear(embed_dim, num_tags)
        self.crf = LinearChainCRF(num_tags)
```

- `forward(indices, offsets, tags, mask)` — обучение (возвращает loss)
- `predict_tags(indices, offsets)` — инференс (возвращает последовательность меток)

---

## CRFTorchDataset

Загружает JSONL-данные, конвертирует в feature IDs, хранит labels и masks.

1. Читает JSONL строки
2. Для каждого слова + падежа: извлекает фичи → маппит в ID через vocabulary
3. Кодирует метки (буквы → ID) и маски (1 для валидных позиций, 0 для PAD)
4. `collate_fn` собирает batch: все feature ID в плоский тензор + offsets

---

## CRFTorchModel

Основной класс, наследующий `BaseModel`:

### train(data_path, n_rows)

1. Строит vocabulary на одном проходе по данным
2. Для каждого из 6 падежей:
   - Создаёт датасет и DataLoader
   - Обучает CRFTagger на GPU (AdamW, gradient clipping 5.0)
   - Сохраняет `state_dict` в `src/saved_models/crf_torch/crf_{case}.pt`

**Гиперпараметры (по умолчанию):**

| Параметр | Значение |
|---|---|
| `embed_dim` | 64 |
| `lr` | 0.001 |
| `batch_size` | 512 |
| `epochs` | 10 |

### predict(fio)

- Загружает все 6 моделей (lazy)
- Для каждого падежа/компонента: извлекает фичи → CRF → Viterbi → сборка слова
- Определяет род через pymorphy3 (как baseline)
- Приводит к proper case

### benchmark(dataset, limit)

- Авто-загрузка моделей через `load_models()`
- Измерение через `@measure`

---

## Особенности

- **GPU**: автоматическое определение `cuda` vs `cpu`
- **Spacy features**: нет зависимостей от sklearn-crfsuite в рантайме
- **Mini-batch**: EmbeddingBag + CRF поддерживают батчи произвольного размера
- **Variable-length**: EmbeddingBag обрабатывает разное число признаков на позицию через offsets
