# Declinator — Agent guide

## What this is

Research project comparing approaches for Russian name declension across 6 cases. CPU-only inference. LLMs are explicitly out of scope.

## Priority order

1. RAM/CPU usage
2. Accuracy
3. Inference speed

## Project state

Only `baseline.py` is implemented. CRF is a stub. LSTM and Transformer were removed. Only raw data exists (`src/data/raw/data.csv`). No test framework, no lint/format config, no CI.

## Code structure

```
src/
├── models/           # Model implementations
│   ├── base.py       # BaseModel ABC: train(), predict(fio), benchmark(dataset)
│   ├── baseline.py   # pymorphy3 wrapper (BaselineModel(BaseModel))
│   └── crf_model.py  # CRFModel(BaseModel) — sklearn-crfsuite (stub)
├── benchmark/runner.py
├── data/raw/data.csv
├── data/processed/   # empty
├── notebooks/analysis.ipynb
└── saved_models/     # empty
```

## Environment

```bash
conda create -p .venv python=3.11
conda activate ./.venv
pip install -r requirements.txt
```

## Commands

```bash
conda activate ./.venv

# Run any model
python -c "from src.models.baseline import BaselineModel; m=BaselineModel(); print(m.predict('Иванов Иван Иванович'))"

# Run benchmark
python -m src.benchmark.runner
```

## Dependencies (requirements.txt)

pymorphy3, psutil, pandas, matplotlib, seaborn, scikit-learn, sklearn-crfsuite, torch, onnxruntime

## OpenCode config

Uses local Ollama at `http://localhost:11434/v1`. Models: GLM-4.7-Flash (reasoning), Gemma4-12b, Gemma4-e4b.

## Key spec (from README)

- Input: FIO string → Output: `dict[str, str]` with 6 case forms
- Dataset split: 80/20 train/test
- Models: pymorphy3 (baseline), CRF
- Metrics: tracemalloc (RAM), psutil (CPU), word accuracy per case, inference time (single + batch)
