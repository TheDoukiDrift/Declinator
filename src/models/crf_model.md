# CRFModel — sklearn-crfsuite (CPU)

`crf_model.py` — реализация CRF на `sklearn-crfsuite`. 6 независимых CRF (по одному на падеж). CPU-only, использует L-BFGS оптимизацию.

## Наследование

```python
class CRFModel(BaseModel):
```

---

## train(data_path, n_rows)

1. Загружает предобработанные JSONL-данные из `src/data/processed/crf_train.jsonl`
2. Для каждого из 6 падежей:
   - Извлекает признаки через `make_sequence` из `crf_features`
   - Обучает `sklearn_crfsuite.CRF` с L-BFGS
   - Сохраняет модель в `pickle` в `src/saved_models/crf/crf_{case}.pkl`

**Гиперпараметры:**

```python
CRF(
    algorithm='lbfgs',
    c1=0.1,                    # L1-регуляризация (0.5 для nomn)
    c2=0.1,                    # L2-регуляризация
    max_iterations=100,
    all_possible_transitions=True,
)
```

---

## predict(fio)

1. Разбивает строку на `[фамилия, имя, отчество]`, приводит к uppercase
2. Определяет род через pymorphy3 (первый разбор имени)
3. Для каждого падежа:
   - Загружает соответствующий CRF (lazy loading)
   - Для каждого компонента ФИО извлекает признаки, CRF предсказывает метки
   - Собирает слово из меток (до токена `END`)
4. Приводит к proper case (первая заглавная, остальные строчные)

**Пример восстановления слова из меток:**

```python
model.predict([seq_x])[0]
# → ['И', 'В', 'А', 'Н', 'О', 'В', 'А', 'END', 'END', ...]
out = ''.join(l for l in labels if l in RUSSIAN_LETTERS)
# → 'ИВАНОВА'
```

---

## benchmark(dataset, limit)

Замеряет время/RAM/CPU через декоратор `@measure` (аналогично BaselineModel). Читает CSV, для каждой строки вызывает `_decline_row`.

---

## Ограничения

- CPU-only (sklearn-crfsuite не поддерживает GPU)
- Все обучающие данные должны помещаться в RAM
- Для больших датасетов (>100K rows) требуется много памяти (~3-4GB на падеж)
- Не поддерживает mini-batch обучение
