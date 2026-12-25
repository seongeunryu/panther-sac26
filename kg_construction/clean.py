import re
from collections import Counter
from typing import Iterable, List

from .extract import Triplet

_BAD_NAME = re.compile(r"^[\W\d_]+$")
_STOP_REL = {"be", "have", "do"}


def valid_entity(name: str, min_len: int = 2) -> bool:
    return len(name) >= min_len and not _BAD_NAME.match(name)


def clean_triplets(triplets: Iterable[Triplet], min_freq: int = 3,
                   drop_relations=_STOP_REL) -> List[Triplet]:
    """Drop self loops, odd names and generic verbs, then triplets seen < min_freq times."""
    kept = []
    for h, r, t in triplets:
        if h == t or r in drop_relations:
            continue
        if not (valid_entity(h) and valid_entity(t)):
            continue
        kept.append((h, r, t))
    counts = Counter(kept)
    return sorted(k for k, c in counts.items() if c >= min_freq)
