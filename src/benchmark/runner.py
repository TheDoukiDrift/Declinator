import sys

from src.models.base import BaseModel


def benchmark_model(model: BaseModel, dataset_path: str, limit: int = 100):
    return model.benchmark(dataset_path, limit=limit)


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else 'baseline'
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100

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

    single = model.predict("Иванов Иван Иванович")
    print("\nSingle FIO:")
    for case, val in single.items():
        print(f"  {case}: {val}")
