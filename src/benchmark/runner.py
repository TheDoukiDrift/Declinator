from src.models.baseline import BaselineModel


def benchmark_model(model, dataset_path, limit=100):
    return model.benchmark(dataset_path, limit=limit)


if __name__ == "__main__":
    model = BaselineModel()
    result = benchmark_model(model, "src/data/raw/data.csv")

    print(f"Model: {result['model']}")
    print(f"Samples: {result['n_samples']}")
    print(f"Time: {result['time_s']}s | CPU: {result['cpu_percent']}% | "
          f"RAM peak: {result['ram_peak_mb']} MB | RAM delta: {result['ram_delta_mb']} MB")

    single = model.predict("Иванов Иван Иванович")
    print("\nSingle FIO:")
    for case, val in single.items():
        print(f"  {case}: {val}")
