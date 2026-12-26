import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def read_dict(path: str) -> Dict[str, int]:
    d = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            idx, name = line.rstrip("\n").split("\t")
            d[name] = int(idx)
    return d


def read_triplets(path: str, ent2id: Dict[str, int], rel2id: Dict[str, int]) -> List[Tuple[int, int, int]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            h, r, t = line.rstrip("\n").split("\t")
            out.append((ent2id[h], rel2id[r], ent2id[t]))
    return out


def load_kg(kg_dir: str):
    ent2id = read_dict(os.path.join(kg_dir, "entities.dict"))
    rel2id = read_dict(os.path.join(kg_dir, "relations.dict"))
    splits = {s: read_triplets(os.path.join(kg_dir, s + ".txt"), ent2id, rel2id)
              for s in ("train", "valid", "test")}
    return ent2id, rel2id, splits


class TrainDataset(Dataset):
    """Positive triplet + negative heads or tails (mode: 'head' / 'tail')."""

    def __init__(self, triplets, num_entity: int, num_neg: int, mode: str):
        assert mode in ("head", "tail")
        self.triplets = triplets
        self.num_entity = num_entity
        self.num_neg = num_neg
        self.mode = mode
        self.true_head, self.true_tail = defaultdict(set), defaultdict(set)
        for h, r, t in triplets:
            self.true_head[(r, t)].add(h)
            self.true_tail[(h, r)].add(t)
        # subsampling weight as in RotatE
        self.count = defaultdict(lambda: 4)
        for h, r, t in triplets:
            self.count[(h, r)] += 1
            self.count[(t, -r - 1)] += 1

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        h, r, t = self.triplets[idx]
        weight = 1.0 / np.sqrt(self.count[(h, r)] + self.count[(t, -r - 1)])
        true = self.true_head[(r, t)] if self.mode == "head" else self.true_tail[(h, r)]
        if len(true) >= self.num_entity:
            true = set()
        neg = []
        while len(neg) < self.num_neg:
            cand = np.random.randint(self.num_entity, size=self.num_neg * 2)
            cand = cand[~np.isin(cand, list(true))]
            neg.extend(cand.tolist())
        neg = torch.tensor(neg[:self.num_neg], dtype=torch.long)
        return torch.tensor([h, r, t], dtype=torch.long), neg, torch.tensor(weight, dtype=torch.float)

    @staticmethod
    def collate(batch):
        pos = torch.stack([b[0] for b in batch])
        neg = torch.stack([b[1] for b in batch])
        weight = torch.stack([b[2] for b in batch])
        return pos, neg, weight


def alternate(head_loader, tail_loader):
    """Yields (batch, mode) switching between head and tail corruption."""
    h_it, t_it = iter(head_loader), iter(tail_loader)
    while True:
        for it, mode in ((h_it, "head"), (t_it, "tail")):
            try:
                yield next(it), mode
            except StopIteration:
                return
