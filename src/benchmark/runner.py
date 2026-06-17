import json
import sys
from typing import Dict, List, Optional, Tuple

import jiwer

from src.models.base import BaseModel

CASES_SHORT = ['nomn', 'gent', 'datv', 'accs', 'ablt', 'loct']
CASES_RU = {
    'nomn': 'Именительный',
    'gent': 'Родительный',
    'datv': 'Дательный',
    'accs': 'Винительный',
    'ablt': 'Творительный',
    'loct': 'Предложный',
}


def compute_cer(predicted: str, reference: str) -> float:
    return jiwer.cer(reference.lower(), predicted.lower())


def compute_word_accuracy(predicted: str, reference: str) -> float:
    pred_words = predicted.strip().lower().split()
    ref_words = reference.strip().lower().split()
    if not ref_words:
        return 1.0
    matches = sum(1 for p, r in zip(pred_words, ref_words) if p == r)
    return matches / len(ref_words)


def load_ground_truth(path: str, limit: Optional[int] = None) -> List[dict]:
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            records.append(json.loads(line))
    return records


def evaluate_model_on_test(
    model: BaseModel,
    test_records: List[dict],
) -> Dict[str, float]:
    total_cer = 0.0
    case_cer = {c: 0.0 for c in CASES_SHORT}
    total_word_acc = 0.0
    case_word_acc = {c: 0.0 for c in CASES_SHORT}
    n = len(test_records)

    for rec in test_records:
        fio = f"{rec['last']} {rec['first']} {rec['patronymic']}"
        pred = model.predict(fio)

        for c in CASES_SHORT:
            ref = ' '.join(rec['cases'][c])
            p = pred[CASES_RU[c]]
            case_cer[c] += compute_cer(p, ref)
            case_word_acc[c] += compute_word_accuracy(p, ref)
            total_cer += compute_cer(p, ref)
            total_word_acc += compute_word_accuracy(p, ref)

    n_cases = n * len(CASES_SHORT)
    return {
        'cer': round(total_cer / n_cases, 4),
        'cer_per_case': {c: round(case_cer[c] / n, 4) for c in CASES_SHORT},
        'word_accuracy': round(total_word_acc / n_cases, 4),
        'word_accuracy_per_case': {c: round(case_word_acc[c] / n, 4) for c in CASES_SHORT},
    }


def benchmark_model(model: BaseModel, dataset_path: str, limit: int = 100):
    return model.benchmark(dataset_path, limit=limit)


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else 'baseline'
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    ground_truth = sys.argv[3] if len(sys.argv) > 3 else None

    if model_name == 'baseline':
        from src.models.baseline import BaselineModel
        model = BaselineModel()
    elif model_name == 'crf':
        from src.models.crf_model import CRFModel
        model = CRFModel()
    elif model_name == 'crf_torch':
        from src.models.crf_torch import CRFTorchModel
        model = CRFTorchModel()
    else:
        print(f"Unknown model: {model_name}")
        sys.exit(1)

    result = benchmark_model(model, "src/data/raw/data.csv", limit=limit)

    print(f"Model: {result['model']}")
    print(f"Samples: {result['n_samples']}")
    print(f"Time: {result['time_s']}s | CPU: {result['cpu_percent']}% | "
          f"RAM peak: {result['ram_peak_mb']} MB | RAM delta: {result['ram_delta_mb']} MB")

    if ground_truth:
        test_records = load_ground_truth(ground_truth, limit=limit)
        eval_results = evaluate_model_on_test(model, test_records)
        print(f"CER: {eval_results['cer']}")
        print(f"Word accuracy: {eval_results['word_accuracy']}")
        for c in CASES_SHORT:
            print(f"  {CASES_RU[c]}: CER={eval_results['cer_per_case'][c]}, "
                  f"Acc={eval_results['word_accuracy_per_case'][c]}")
        result['cer'] = eval_results['cer']
        result['cer_per_case'] = eval_results['cer_per_case']

    single = model.predict("Иванов Иван Иванович")
    print("\nSingle FIO:")
    for case, val in single.items():
        print(f"  {case}: {val}")
