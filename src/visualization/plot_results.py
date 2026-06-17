import json
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

CASES_RU = ['Именительный', 'Родительный', 'Дательный',
            'Винительный', 'Творительный', 'Предложный']

CASES_SHORT = ['nomn', 'gent', 'datv', 'accs', 'ablt', 'loct']

plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False


def plot_accuracy_per_case(
    results: Dict[str, Dict],
    save_path: Optional[str] = None,
):
    models = list(results.keys())
    case_accs = {c: [] for c in CASES_SHORT}
    for m in models:
        for c in CASES_SHORT:
            case_accs[c].append(results[m].get('word_accuracy_per_case', {}).get(c, 0))

    x = np.arange(len(CASES_RU))
    n_models = len(models)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, m in enumerate(models):
        vals = [case_accs[c][i] * 100 for c in CASES_SHORT]
        offset = (i - (n_models - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=m)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(CASES_RU, rotation=30, ha='right')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Word Accuracy per Case')
    ax.legend()
    ax.set_ylim(0, 105)
    fig.subplots_adjust(bottom=0.15)

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.close(fig)


def plot_speed_vs_batch_size(
    results: Dict[str, Dict],
    batch_sizes: List[int],
    save_path: Optional[str] = None,
):
    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name, data in results.items():
        times = data.get('batch_times_ms', [])
        if times:
            ax.plot(batch_sizes[:len(times)], times, marker='o', label=model_name)

    ax.set_xlabel('Batch size')
    ax.set_ylabel('Time (ms)')
    ax.set_title('Inference Speed vs Batch Size')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.close(fig)


def plot_resource_usage(
    results: Dict[str, Dict],
    save_path: Optional[str] = None,
):
    models = list(results.keys())
    ram_vals = [results[m].get('ram_peak_mb', 0) for m in models]
    cpu_vals = [results[m].get('cpu_percent', 0) for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(8, 5))
    bars1 = ax1.bar(x - width / 2, ram_vals, width, label='RAM (MB)', color='tab:blue')
    ax1.set_ylabel('RAM (MB)')
    for bar, v in zip(bars1, ram_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f'{v:.2f}', ha='center', va='bottom', fontsize=8)

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, cpu_vals, width, label='CPU (%)', color='tab:orange')
    ax2.set_ylabel('CPU (%)')
    for bar, v in zip(bars2, cpu_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f'{v:.1f}', ha='center', va='bottom', fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_title('RAM / CPU Usage per Model')
    fig.legend(loc='upper right', bbox_to_anchor=(0.85, 0.85))
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.close(fig)


def plot_cer(
    results: Dict[str, Dict],
    save_path: Optional[str] = None,
):
    models = list(results.keys())
    cer_values = [results[m].get('cer', 0) for m in models]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(models, cer_values, color='tab:red')
    ax.set_ylabel('CER')
    ax.set_title('Character Error Rate (CER) per Model')
    for bar, v in zip(bars, cer_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f'{v:.4f}', ha='center', va='bottom', fontsize=9)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.close(fig)


def plot_cer_per_case(
    results: Dict[str, Dict],
    save_path: Optional[str] = None,
):
    models = list(results.keys())
    x = np.arange(len(CASES_RU))
    n_models = len(models)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, m in enumerate(models):
        vals = [results[m].get('cer_per_case', {}).get(c, 0) for c in CASES_SHORT]
        offset = (i - (n_models - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=m)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(CASES_RU, rotation=30, ha='right')
    ax.set_ylabel('CER')
    ax.set_title('CER per Case')
    ax.legend()
    fig.subplots_adjust(bottom=0.15)

    if save_path:
        fig.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.close(fig)


def plot_all(results: Dict[str, Dict], output_dir: str = 'reports/figures'):
    os.makedirs(output_dir, exist_ok=True)

    plot_accuracy_per_case(results, save_path=os.path.join(output_dir, 'accuracy_per_case.png'))
    plot_resource_usage(results, save_path=os.path.join(output_dir, 'resource_usage.png'))
    plot_cer(results, save_path=os.path.join(output_dir, 'cer.png'))
    plot_cer_per_case(results, save_path=os.path.join(output_dir, 'cer_per_case.png'))

    print(f"\nAll plots saved to {output_dir}/")


def load_results(path: str) -> Dict[str, Dict]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        results = load_results(sys.argv[1])
    else:
        results = {
            'pymorphy3': {
                'ram_peak_mb': 0.5,
                'cpu_percent': 1.2,
                'cer': 0.0,
                'cer_per_case': {c: 0.0 for c in CASES_SHORT},
                'word_accuracy_per_case': {c: 100.0 for c in CASES_SHORT},
            },
            'crf': {
                'ram_peak_mb': 10.0,
                'cpu_percent': 5.0,
                'cer': 0.05,
                'cer_per_case': {c: 0.05 for c in CASES_SHORT},
                'word_accuracy_per_case': {c: 95.0 for c in CASES_SHORT},
            },
        }
        print("No results file provided; using dummy data for layout check.")

    output_dir = sys.argv[2] if len(sys.argv) > 2 else 'reports/figures'
    plot_all(results, output_dir)
