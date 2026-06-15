import csv
import functools
import json
import os
import pickle
import time
import tracemalloc
from typing import Dict, Optional

import psutil
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from .base import BaseModel
from .crf_features import (
    MAX_OUTPUT_LEN,
    RUSSIAN_LETTERS,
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

ALL_CHARS = RUSSIAN_LETTERS + ' -'
LABEL_TO_ID = {c: i for i, c in enumerate(ALL_CHARS)}
LABEL_TO_ID['END'] = len(ALL_CHARS)
NUM_TAGS = len(LABEL_TO_ID)
ID_TO_LABEL = {i: c for c, i in LABEL_TO_ID.items()}
ALLOWED_OUTPUT = set(ALL_CHARS)

MAX_LEN = MAX_OUTPUT_LEN


class LinearChainCRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    @torch.no_grad()
    def _mask_to_lengths(self, mask: torch.Tensor) -> torch.Tensor:
        return mask.sum(dim=1)

    def forward(self, emissions: torch.Tensor, tags: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = emissions.shape
        lengths = self._mask_to_lengths(mask)

        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0:1]).squeeze(-1)

        for t in range(1, seq_len):
            valid = (t < lengths).float()
            score += (emissions[:, t].gather(1, tags[:, t:t+1]).squeeze(-1)
                      * valid)
            score += self.transitions[tags[:, t-1], tags[:, t]] * valid

        last_mask = torch.arange(seq_len, device=mask.device) == (
            lengths.unsqueeze(-1) - 1)
        last_tags = tags.masked_select(last_mask)
        score += self.end_transitions[last_tags]

        logZ = self._compute_logZ(emissions, lengths)

        return -(score - logZ).mean()

    def _compute_logZ(self, emissions: torch.Tensor,
                      lengths: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, num_tags = emissions.shape
        device = emissions.device

        alpha = emissions[:, 0] + self.start_transitions.unsqueeze(0)

        for t in range(1, seq_len):
            valid = (t < lengths).unsqueeze(-1)
            alpha_t = alpha.unsqueeze(2) + self.transitions.unsqueeze(0)
            alpha_t = torch.logsumexp(alpha_t, dim=1)
            alpha_t = alpha_t + emissions[:, t]
            alpha = torch.where(valid, alpha_t, alpha)

        return torch.logsumexp(
            alpha + self.end_transitions.unsqueeze(0), dim=1)

    def decode(self, emissions: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, num_tags = emissions.shape
        lengths = self._mask_to_lengths(mask)

        score = emissions[:, 0] + self.start_transitions.unsqueeze(0)
        backpointers = []

        for t in range(1, seq_len):
            score_expanded = score.unsqueeze(2) + self.transitions.unsqueeze(0)
            max_score, max_idx = score_expanded.max(dim=1)
            score = max_score + emissions[:, t]
            valid = (t < lengths).unsqueeze(-1)
            score = torch.where(valid, score, max_score)
            backpointers.append(max_idx)

        score_final = score + self.end_transitions.unsqueeze(0)
        best_last = score_final.argmax(dim=1)

        tags = [best_last]
        for t in range(seq_len - 2, -1, -1):
            bp = backpointers[t]
            tag = bp.gather(1, tags[-1].unsqueeze(-1)).squeeze(-1)
            tags.append(tag)
        tags.reverse()

        return torch.stack(tags, dim=1)


class CRFTagger(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_tags: int):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode='mean')
        self.projection = nn.Linear(embed_dim, num_tags)
        self.crf = LinearChainCRF(num_tags)
        self.num_tags = num_tags
        self.vocab_size = vocab_size

    def forward(self, indices: torch.Tensor, offsets: torch.Tensor,
                tags: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None):
        emb = self.embedding(indices, offsets)
        n_positions = offsets.size(0)
        batch_size = n_positions // MAX_LEN
        emissions = self.projection(emb)
        emissions = emissions.view(batch_size, MAX_LEN, self.num_tags)

        if tags is not None:
            return self.crf(emissions, tags, mask)
        return self.crf.decode(emissions, mask)

    @torch.no_grad()
    def predict_tags(self, indices: torch.Tensor,
                     offsets: torch.Tensor) -> torch.Tensor:
        self.eval()
        emb = self.embedding(indices, offsets)
        n_positions = offsets.size(0)
        batch_size = n_positions // MAX_LEN
        emissions = self.projection(emb)
        emissions = emissions.view(batch_size, MAX_LEN, self.num_tags)
        mask = torch.ones(batch_size, MAX_LEN, dtype=torch.bool,
                          device=indices.device)
        return self.crf.decode(emissions, mask)


class CRFTorchDataset(Dataset):
    def __init__(self, data_path: str, case: str, n_rows: Optional[int] = None,
                 vocab: Optional[dict] = None):
        self.case = case
        self.raw_records = []
        self.label_sequences = []
        self.masks = []

        with open(data_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if n_rows and i >= n_rows:
                    break
                rec = json.loads(line)
                gender = rec['gender']
                words_in = [rec['last'], rec['first'], rec['patronymic']]
                words_out = rec['cases'][case]
                for nt, (w_in, w_out) in enumerate(zip(words_in, words_out)):
                    feat_list = [word_to_features(w_in, gender, nt, p, MAX_LEN)
                                 for p in range(MAX_LEN)]
                    label_ids = []
                    mask = []
                    for p in range(MAX_LEN):
                        if p < len(w_out):
                            label_ids.append(LABEL_TO_ID[w_out[p]])
                            mask.append(1)
                        elif p == len(w_out):
                            label_ids.append(LABEL_TO_ID['END'])
                            mask.append(1)
                        else:
                            label_ids.append(0)
                            mask.append(0)
                    self.raw_records.append(feat_list)
                    self.label_sequences.append(label_ids)
                    self.masks.append(mask)

        self.vocab = vocab

    def build_vocab(self) -> dict:
        vocab = {}
        for feat_list in self.raw_records:
            for f_dict in feat_list:
                for k, v in f_dict.items():
                    key = f"{k}={v}"
                    if key not in vocab:
                        vocab[key] = len(vocab)
        self.vocab = vocab
        return vocab

    def set_vocab(self, vocab: dict):
        self.vocab = vocab
        self._precompute_ids()

    def _precompute_ids(self):
        if self.vocab is None:
            return
        self.feature_ids = []
        for feat_list in self.raw_records:
            pos_ids = []
            for f_dict in feat_list:
                ids = [self.vocab.get(f"{k}={v}", 0) for k, v in f_dict.items()]
                pos_ids.append(ids)
            self.feature_ids.append(pos_ids)
        self.raw_records = None

    def __len__(self):
        return len(self.label_sequences)

    def __getitem__(self, idx):
        return (self.feature_ids[idx], self.label_sequences[idx],
                self.masks[idx])


def collate_fn(batch):
    all_ids = []
    offsets = []
    all_labels = []
    all_masks = []

    for feat_ids, label_ids, mask in batch:
        for pos_ids in feat_ids:
            offsets.append(len(all_ids))
            all_ids.extend(pos_ids)
        all_labels.append(label_ids)
        all_masks.append(mask)

    return {
        'indices': torch.tensor(all_ids, dtype=torch.long),
        'offsets': torch.tensor(offsets, dtype=torch.long),
        'labels': torch.tensor(all_labels, dtype=torch.long),
        'mask': torch.tensor(all_masks, dtype=torch.bool),
    }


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


class CRFTorchModel(BaseModel):
    def __init__(self, model_dir: str = 'src/saved_models/crf_torch',
                 embed_dim: int = 64, lr: float = 0.001,
                 batch_size: int = 512, epochs: int = 10):
        self.model_dir = model_dir
        self.embed_dim = embed_dim
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.models: Dict[str, CRFTagger] = {}
        self.vocab = None
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        os.makedirs(model_dir, exist_ok=True)
        print(f"Using device: {self.device}")

    def _model_path(self, case: str) -> str:
        return os.path.join(self.model_dir, f'crf_{case}.pt')

    def _vocab_path(self) -> str:
        return os.path.join(self.model_dir, 'vocab.json')

    def train(self, data_path: str, n_rows: Optional[int] = None) -> None:
        print(f"Building vocabulary from {data_path}...")
        ds_temp = CRFTorchDataset(data_path, 'gent', n_rows)
        self.vocab = ds_temp.build_vocab()
        del ds_temp

        with open(self._vocab_path(), 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False)
        print(f"Vocabulary size: {len(self.vocab)}")

        for case in CASE_ORDER:
            print(f"\n{'='*60}")
            print(f"Training CRF for {case} ({CASES[case]})")
            print(f"{'='*60}")

            dataset = CRFTorchDataset(data_path, case, n_rows)
            dataset.set_vocab(self.vocab)

            model = CRFTagger(len(self.vocab) + 1, self.embed_dim, NUM_TAGS)
            model.to(self.device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr)
            dataloader = DataLoader(
                dataset, batch_size=self.batch_size,
                shuffle=True, collate_fn=collate_fn,
                num_workers=0, pin_memory=(self.device.type == 'cuda'))

            n_batches = len(dataloader)
            print(
                f"  {len(dataset)} sequences, {n_batches} batches, "
                f"vocab={len(self.vocab)}, embed={self.embed_dim}")

            for epoch in range(self.epochs):
                model.train()
                total_loss = 0.0
                for batch_idx, batch in enumerate(dataloader):
                    indices = batch['indices'].to(self.device)
                    offsets = batch['offsets'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    mask = batch['mask'].to(self.device)

                    optimizer.zero_grad()
                    loss = model(indices, offsets, labels, mask)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()

                    total_loss += loss.item()

                    if (batch_idx + 1) % max(1, n_batches // 10) == 0:
                        print(f"    epoch {epoch+1}/{self.epochs} "
                              f"[{batch_idx+1}/{n_batches}] "
                              f"loss={loss.item():.4f}")

                avg_loss = total_loss / n_batches
                print(f"  epoch {epoch+1}/{self.epochs} avg_loss={avg_loss:.4f}")

            path = self._model_path(case)
            torch.save(model.state_dict(), path)
            self.models[case] = model
            print(f"  Saved to {path}")
            del dataset, dataloader, model

        print(f"\nAll models saved to {self.model_dir}")

    def load_models(self):
        if self.vocab is None:
            vpath = self._vocab_path()
            if os.path.exists(vpath):
                with open(vpath, 'r', encoding='utf-8') as f:
                    self.vocab = json.load(f)

        for case in CASE_ORDER:
            path = self._model_path(case)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Model not found: {path}. Train first.")
            model = CRFTagger(len(self.vocab) + 1, self.embed_dim, NUM_TAGS)
            model.load_state_dict(torch.load(path, map_location='cpu'))
            model.to(self.device)
            model.eval()
            self.models[case] = model

    def _predict_word_torch(self, word: str, case: str,
                            gender: str, name_type: int) -> str:
        model = self.models[case]

        feat_list = [word_to_features(word, gender, name_type, p, MAX_LEN)
                     for p in range(MAX_LEN)]

        all_ids = []
        offsets = []
        for f_dict in feat_list:
            offsets.append(len(all_ids))
            ids = [self.vocab.get(f"{k}={v}", 0) for k, v in f_dict.items()]
            all_ids.extend(ids)

        indices = torch.tensor(all_ids, dtype=torch.long, device=self.device)
        offsets_t = torch.tensor(offsets, dtype=torch.long,
                                 device=self.device)

        with torch.no_grad():
            tags = model.predict_tags(indices, offsets_t)

        chars = []
        for tag_id in tags[0].tolist():
            if tag_id == LABEL_TO_ID['END']:
                break
            if tag_id < len(ALL_CHARS):
                chars.append(ID_TO_LABEL[tag_id])

        return ''.join(chars)

    def _proper(self, word: str) -> str:
        if not word:
            return word
        return word[0].upper() + word[1:].lower()

    def predict(self, fio: str) -> Dict[str, str]:
        import pymorphy3
        if not self.models:
            self.load_models()

        parts = fio.upper().split()
        if not parts:
            return {v: '' for v in CASES.values()}

        last = parts[0]
        first = parts[1] if len(parts) > 1 else ''
        patronymic = parts[2] if len(parts) > 2 else ''

        morph = pymorphy3.MorphAnalyzer()
        parsed = morph.parse(first)[0]
        gender = 'masc' if 'masc' in parsed.tag else 'femn'

        result = {}
        for case in CASE_ORDER:
            comps = []
            for word, nt in [(last, 0), (first, 1), (patronymic, 2)]:
                pred = self._predict_word_torch(word, case, gender, nt)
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
                comps.append(self._predict_word_torch(word, case, gender, nt))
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
        if not self.models:
            self.load_models()
        dataset_path = str(dataset)
        result = self._benchmark_all(dataset_path, limit=limit)
        return {
            'model': 'crf_torch',
            'n_samples': len(result['result']),
            **result['metrics'],
        }
