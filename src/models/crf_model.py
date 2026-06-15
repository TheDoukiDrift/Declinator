import csv
import functools
import json
import os
import pickle
import time
import tracemalloc
from typing import Dict, Optional

import psutil
from sklearn_crfsuite import CRF

from .base import BaseModel
from .crf_features import (
    END_TOKEN,
    MAX_OUTPUT_LEN,
    RUSSIAN_LETTERS,
    make_sequence,
    word_to_features,
)

CASES = {
    'nomn': 'Именительный',
    'gent': 'Родительный',
    'datv': 'Дательный',
    'accs': 'Винительный',
    'ablt': 'Творительный',
    'loct': 'Предложный',
}
CASE_ORDER = ['nomn', 'gent', 'datv', 'accs', 'ablt', 'loct']


def measure(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        process = psutil.Process()
        tracemalloc.start()
        cpu_before = process.cpu_percent(interval=None)
        mem_before = tracemalloc.get_traced_memory()[0]
        time_before = time.perf_counter()
        result = func(*args, **kwargs)
        time_after = time.perf_counter()
        mem_after = tracemalloc.get_traced_memory()[0]
        cpu_after = process.cpu_percent(interval=None)
        tracemalloc.stop()
        return {
            'result': result,
            'metrics': {
                'time_s': round(time_after - time_before, 6),
                'cpu_percent': round((cpu_before + cpu_after) / 2, 2),
                'ram_peak_mb': round(mem_after / 1024 / 1024, 4),
                'ram_delta_mb': round((mem_after - mem_before) / 1024 / 1024, 4),
            },
        }
    return wrapper


class CRFModel(BaseModel):
    def __init__(self, model_dir: str = 'src/saved_models/crf',
                 max_len: int = MAX_OUTPUT_LEN):
        self.model_dir = model_dir
        self.max_len = max_len
        self.models: Dict[str, CRF] = {}
        os.makedirs(model_dir, exist_ok=True)

    def _model_path(self, case: str) -> str:
        return os.path.join(self.model_dir, f'crf_{case}.pkl')

    def train(self, data_path: str, n_rows: Optional[int] = None) -> None:
        print(f"Loading data from {data_path}")
        data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if n_rows and i >= n_rows:
                    break
                data.append(json.loads(line))
        print(f"Loaded {len(data)} records, "
              f"{len(data) * 3} word-case pairs per case")

        for case in CASE_ORDER:
            print(f"\nTraining CRF for {case} ({CASES[case]})...")
            X, y = [], []
            for rec in data:
                gender = rec['gender']
                words_in = [rec['last'], rec['first'], rec['patronymic']]
                words_out = rec['cases'][case]
                for nt, (w_in, w_out) in enumerate(zip(words_in, words_out)):
                    sx, sy = make_sequence(w_in, w_out, gender, nt, self.max_len)
                    X.append(sx)
                    y.append(sy)

            c1, c2 = (0.5, 0.1) if case == 'nomn' else (0.1, 0.1)
            crf = CRF(
                algorithm='lbfgs',
                c1=c1,
                c2=c2,
                max_iterations=100,
                all_possible_transitions=True,
                verbose=True,
            )
            crf.fit(X, y)

            path = self._model_path(case)
            with open(path, 'wb') as f:
                pickle.dump(crf, f)
            self.models[case] = crf

            print(f"  {len(X)} sequences -> {path}")

    def _get_model(self, case: str) -> CRF:
        if case not in self.models:
            path = self._model_path(case)
            with open(path, 'rb') as f:
                self.models[case] = pickle.load(f)
        return self.models[case]

    def _predict_word(self, word: str, case: str, gender: str,
                      name_type: int) -> str:
        if not word:
            return word
        model = self._get_model(case)
        seq_x = [word_to_features(word, gender, name_type, i, self.max_len)
                 for i in range(self.max_len)]
        labels = model.predict([seq_x])[0]
        out = ''.join(l for l in labels if l in RUSSIAN_LETTERS)
        return out

    def _proper(self, word: str) -> str:
        if not word:
            return word
        return word[0].upper() + word[1:].lower()

    def predict(self, fio: str) -> Dict[str, str]:
        import pymorphy3
        parts = fio.upper().split()
        if not parts:
            return {v: '' for v in CASES.values()}

        last, first = parts[0], (parts[1] if len(parts) > 1 else '')
        patronymic = parts[2] if len(parts) > 2 else ''

        morph = pymorphy3.MorphAnalyzer()
        parsed = morph.parse(first)[0]
        gender = 'masc' if 'masc' in parsed.tag else 'femn'

        result = {}
        for case in CASE_ORDER:
            comps = []
            for word, nt in [(last, 0), (first, 1), (patronymic, 2)]:
                pred = self._predict_word(word, case, gender, nt)
                comps.append(self._proper(pred.lower()))
            result[CASES[case]] = ' '.join(comps)

        return result

    def _decline_row(self, last: str, first: str, patronymic: str,
                     sex: str) -> Dict[str, str]:
        gender = 'masc' if sex == 'М' else 'femn'
        result = {}
        for case in CASE_ORDER:
            comps = []
            for word, nt in [(last, 0), (first, 1), (patronymic, 2)]:
                comps.append(self._predict_word(word, case, gender, nt))
            result[CASES[case]] = ' '.join(comps)
        return result

    @measure
    def _benchmark_all(self, dataset_path: str, limit: Optional[int] = None):
        rows = []
        with open(dataset_path, newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if limit and i >= limit:
                    break
                last, first, patronymic, sex = row
                rows.append(self._decline_row(last, first, patronymic, sex))
        return rows

    def benchmark(self, dataset: any, limit: Optional[int] = None) -> dict:
        dataset_path = str(dataset)
        result = self._benchmark_all(dataset_path, limit=limit)
        return {
            'model': 'crf',
            'n_samples': len(result['result']),
            **result['metrics'],
        }
