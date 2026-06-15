# Declinator — Склонение ФИО по падежам

Сравнение подходов для автоматического склонения русских фамилий, имён и отчеств по 6 падежам. CPU-only, LLM не используются.

**Приоритет:** RAM/CPU → Точность → Скорость

---

## Модели

| Модель | Тип | Библиотека | Статус |
|--------|-----|------------|--------|
| pymorphy3 | Rule-based (baseline) | `pymorphy3` | Готова |
| CRF | Классический ML | `sklearn-crfsuite` | Заглушка |

---

## Установка

```bash
conda create -p .venv python=3.11
conda activate ./.venv
pip install -r requirements.txt
```

## Использование

```bash
conda activate ./.venv

# Предсказать падежи
python -c "from src.models.baseline import BaselineModel; m=BaselineModel(); print(m.predict('Иванов Иван Иванович'))"

# Запустить бенчмарк
python -m src.benchmark.runner
```

---

## Структура

```
src/
├── models/
│   ├── base.py           # BaseModel ABC
│   ├── baseline.py       # pymorphy3
│   └── crf_model.py      # CRF (заглушка)
├── benchmark/
│   └── runner.py         # сбор метрик
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── analysis.ipynb
└── saved_models/
```

---

## Бенчмарк

Метрики (в порядке приоритета):

1. **Нагрузка** — `tracemalloc` (RAM), `psutil` (CPU)
2. **Точность** — word accuracy, по падежам, по группам имён
3. **Скорость** — время одного предсказания и батча

---

## Лицензия

MIT
