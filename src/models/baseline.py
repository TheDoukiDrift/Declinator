import csv
import functools
import time
import tracemalloc
from typing import Dict, Optional

import psutil
import pymorphy3

from .base import BaseModel

CASES = {
    "nomn": "Именительный",
    "gent": "Родительный",
    "datv": "Дательный",
    "accs": "Винительный",
    "ablt": "Творительный",
    "loct": "Предложный",
}

CASE_ORDER = ["nomn", "gent", "datv", "accs", "ablt", "loct"]

GENDER_MAP = {"М": "masc", "Ж": "femn"}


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
            "result": result,
            "metrics": {
                "time_s": round(time_after - time_before, 6),
                "cpu_percent": round((cpu_before + cpu_after) / 2, 2),
                "ram_peak_mb": round(mem_after / 1024 / 1024, 4),
                "ram_delta_mb": round((mem_after - mem_before) / 1024 / 1024, 4),
            },
        }
    return wrapper


class BaselineModel(BaseModel):
    def __init__(self):
        self.morph = pymorphy3.MorphAnalyzer()

    def train(self, dataset=None):
        pass

    def _inflect_word(self, word: str, case: str, gender: str) -> str:
        parsed = self.morph.parse(word)[0]
        inflection = parsed.inflect({case, gender})
        return inflection.word if inflection else word

    def predict(self, fio: str) -> Dict[str, str]:
        parts = fio.split()
        if len(parts) != 3:
            last, first, patronymic = parts[0], parts[1], parts[2] if len(parts) > 2 else ""
        else:
            last, first, patronymic = parts
        parsed = self.morph.parse(first)[0]
        gender = "masc" if "masc" in parsed.tag else "femn"
        return {
            CASES[c]: (
                f"{self._inflect_word(last, c, gender)} "
                f"{self._inflect_word(first, c, gender)} "
                f"{self._inflect_word(patronymic, c, gender)}"
            )
            for c in CASE_ORDER
        }

    def _decline_row(self, last: str, first: str, patronymic: str, gender: str) -> Dict[str, str]:
        gender_tag = GENDER_MAP[gender]
        return {
            CASES[c]: (
                f"{self._inflect_word(last, c, gender_tag)} "
                f"{self._inflect_word(first, c, gender_tag)} "
                f"{self._inflect_word(patronymic, c, gender_tag)}"
            )
            for c in CASE_ORDER
        }

    @measure
    def _benchmark_all(self, dataset_path: str, limit: Optional[int] = None):
        rows = []
        with open(dataset_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if limit and i >= limit:
                    break
                last, first, patronymic, gender = row
                rows.append(self._decline_row(last, first, patronymic, gender))
        return rows

    def benchmark(self, dataset: any, limit: Optional[int] = None) -> dict:
        if isinstance(dataset, str):
            dataset_path = dataset
        elif hasattr(dataset, "name"):
            dataset_path = dataset.name
        else:
            dataset_path = str(dataset)
        result = self._benchmark_all(dataset_path, limit=limit)
        return {
            "model": "pymorphy3",
            "n_samples": len(result["result"]),
            **result["metrics"],
        }
