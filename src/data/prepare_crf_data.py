import csv
import json
import os

import pymorphy3
from sklearn.model_selection import train_test_split
from tqdm import tqdm

CASES = ['nomn', 'gent', 'datv', 'accs', 'ablt', 'loct']


def get_base(word: str, gender_tag: str, morph: pymorphy3.MorphAnalyzer):
    parses = morph.parse(word)
    for p in parses:
        if gender_tag in p.tag and 'nomn' in p.tag:
            return p
    for p in parses:
        if gender_tag in p.tag:
            return p
    base = parses[0]
    if 'nomn' not in base.tag:
        nomn = base.inflect({'nomn'})
        if nomn:
            return morph.parse(nomn.word)[0]
    return base


def generate(input_path: str, output_path: str, n_rows: int):
    morph = pymorphy3.MorphAnalyzer()
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    with open(input_path, 'r', encoding='utf-8') as inf, \
         open(output_path, 'w', encoding='utf-8') as outf:
        reader = csv.reader(inf)
        count = 0
        for row in tqdm(reader, total=n_rows, desc="Generating"):
            if count >= n_rows:
                break
            last, first, patronymic, sex = row
            gender_tag = 'masc' if sex == 'М' else 'femn'

            bases = {}
            for word in [last, first, patronymic]:
                bases[word] = get_base(word, gender_tag, morph)

            cases = {}
            for case in CASES:
                forms = []
                for word in [last, first, patronymic]:
                    base = bases[word]
                    try:
                        result = base.inflect({case, gender_tag})
                        form = result.word.upper() if result else word.upper()
                    except Exception:
                        form = word.upper()
                    forms.append(form)
                cases[case] = forms

            record = {
                'last': last,
                'first': first,
                'patronymic': patronymic,
                'gender': gender_tag,
                'cases': cases,
            }
            outf.write(json.dumps(record, ensure_ascii=False) + '\n')
            count += 1

    print(f"Done: {count} records -> {output_path}")


def split(input_path: str, train_path: str, test_path: str, ratio: float = 0.2):
    os.makedirs(os.path.dirname(train_path) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(test_path) or '.', exist_ok=True)

    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    train_lines, test_lines = train_test_split(
        lines, test_size=ratio, random_state=42
    )

    with open(train_path, 'w', encoding='utf-8') as trf:
        trf.writelines(train_lines)
    with open(test_path, 'w', encoding='utf-8') as tef:
        tef.writelines(test_lines)

    print(f"Train: {train_path} ({len(train_lines)} lines)")
    print(f"Test:  {test_path} ({len(test_lines)} lines)")


if __name__ == '__main__':
    import sys
    input_path = sys.argv[1] if len(sys.argv) > 1 else 'src/data/raw/data.csv'
    n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 50000
    base_out = 'src/data/processed/crf'

    generate(input_path, f'{base_out}_all.jsonl', n_rows)
    split(f'{base_out}_all.jsonl', f'{base_out}_train.jsonl', f'{base_out}_test.jsonl')
