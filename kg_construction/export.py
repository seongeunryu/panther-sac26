import os
import random
from typing import Dict, List, Sequence

from .extract import Triplet


def build_dicts(triplets: Sequence[Triplet]):
    ents, rels = {}, {}
    for h, r, t in triplets:
        for e in (h, t):
            ents.setdefault(e, len(ents))
        rels.setdefault(r, len(rels))
    return ents, rels


def _write_dict(path: str, d: Dict[str, int]):
    with open(path, "w", encoding="utf-8") as f:
        for name, idx in sorted(d.items(), key=lambda x: x[1]):
            f.write("{}\t{}\n".format(idx, name))


def _write_triplets(path: str, triplets: Sequence[Triplet]):
    with open(path, "w", encoding="utf-8") as f:
        for h, r, t in triplets:
            f.write("{}\t{}\t{}\n".format(h, r, t))


def split_triplets(triplets: List[Triplet], valid: float = 0.05, test: float = 0.05,
                   seed: int = 0):
    triplets = list(triplets)
    random.Random(seed).shuffle(triplets)
    n_valid, n_test = int(len(triplets) * valid), int(len(triplets) * test)
    return (triplets[n_valid + n_test:], triplets[:n_valid],
            triplets[n_valid:n_valid + n_test])


def export_kg(triplets: List[Triplet], out_dir: str, seed: int = 0):
    os.makedirs(out_dir, exist_ok=True)
    ents, rels = build_dicts(triplets)
    _write_dict(os.path.join(out_dir, "entities.dict"), ents)
    _write_dict(os.path.join(out_dir, "relations.dict"), rels)
    train, valid, test = split_triplets(triplets, seed=seed)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        _write_triplets(os.path.join(out_dir, name + ".txt"), part)
    return len(ents), len(rels), (len(train), len(valid), len(test))


def sample_for_check(triplets: Sequence[Triplet], path: str, n: int = 200, seed: int = 0):
    """Random triplets in a tsv with an empty 'ok' column for manual checking."""
    rows = random.Random(seed).sample(list(triplets), min(n, len(triplets)))
    with open(path, "w", encoding="utf-8") as f:
        f.write("head\trelation\ttail\tok\n")
        for h, r, t in rows:
            f.write("{}\t{}\t{}\t\n".format(h, r, t))
    return len(rows)
