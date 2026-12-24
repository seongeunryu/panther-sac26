import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .text import Vocab, split_sentences, tokenize

# name: (file, augmented file, # of classes)
DATASETS = {
    "SEMEVAL": ("SemEval.csv", "semeval-aug.csv", 2),
    "ALLSIDES-S": ("AllSides-S.csv", "allsides-s-aug.csv", 3),
    "ALLSIDES-L": ("AllSides-L.csv", "allsides-l-aug.csv", 5),
}


def _read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)[["title", "text", "label"]].dropna().reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    return df


def load_dataset(name: str, data_path: str) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], int]:
    if name not in DATASETS:
        raise ValueError("Unknown dataset: {}".format(name))
    file_name, aug_name, num_class = DATASETS[name]

    path = os.path.join(data_path, file_name)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = _read_csv(path)

    aug_path = os.path.join(data_path, aug_name)
    aug_df = _read_csv(aug_path) if os.path.exists(aug_path) else None
    return df, aug_df, num_class


class ArticleDataset(Dataset):
    """
    title:     [K]
    sentences: [S, K]  (S: max_sentence, K: max_words, 0 = padding)
    """

    def __init__(self, df: pd.DataFrame, vocab: Vocab, max_sentence: int, max_words: int):
        self.vocab = vocab
        self.max_sentence = max_sentence
        self.max_words = max_words
        self.labels = df["label"].tolist()
        self.titles = [self._encode_words(tokenize(t)) for t in df["title"].tolist()]
        self.sentences = [self._encode_article(t) for t in df["text"].tolist()]

    def _encode_words(self, tokens: List[str]) -> List[int]:
        ids = self.vocab.lookup_indices(tokens[: self.max_words])
        return ids + [self.vocab.pad_index] * (self.max_words - len(ids))

    def _encode_article(self, text) -> List[List[int]]:
        sentences = split_sentences(tokenize(text))[: self.max_sentence]
        encoded = [self._encode_words(s) for s in sentences]
        empty = [self.vocab.pad_index] * self.max_words
        return encoded + [empty] * (self.max_sentence - len(encoded))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return self.labels[idx], self.titles[idx], self.sentences[idx]


def collate_batch(batch):
    labels, titles, sentences = zip(*batch)
    return (torch.tensor(labels, dtype=torch.long),
            torch.tensor(titles, dtype=torch.long),
            torch.tensor(sentences, dtype=torch.long))


def class_balanced_sampler(labels: List[int]) -> WeightedRandomSampler:
    labels = np.asarray(labels)
    counts = np.bincount(labels)
    weights = (len(labels) / counts)[labels]
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(labels))


def build_dataloaders(train_df: pd.DataFrame, test_df: pd.DataFrame, vocab: Vocab, args):
    train_set = ArticleDataset(train_df, vocab, args.max_sentence, args.max_words)
    test_set = ArticleDataset(test_df, vocab, args.max_sentence, args.max_words)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=class_balanced_sampler(train_set.labels),
                              collate_fn=collate_batch)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    return train_loader, test_loader
