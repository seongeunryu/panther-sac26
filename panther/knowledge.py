import glob
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

from .text import Vocab
from .utils import get_logger

logger = get_logger()

# {kg_path}/entities_*.dict, {kg_path}/{prefix}.{KGE}.{d}/entity_embedding.npy
KG_FILES = {
    "common": ("entities_yago.dict", None),
    "liberal": ("entities_lib.dict", "liberal"),
    "conservative": ("entities_con.dict", "conservative"),
}


@dataclass
class KnowledgeTables:
    # [V, d] each, zero rows for non-entity words
    common: torch.Tensor
    liberal: torch.Tensor
    conservative: torch.Tensor

    @property
    def entity_mask(self) -> torch.Tensor:
        return (self.common.abs().sum(-1) + self.liberal.abs().sum(-1) + self.conservative.abs().sum(-1)) > 0


def read_entity_dict(path: str, common: bool = False) -> List[str]:
    entities = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t") if "\t" in line else line.split()
            if len(parts) < 2:
                continue
            name = parts[1]
            if common:
                # YAGO: Joe_Biden -> joe
                name = name.split("_")[0]
            entities.append(name.lower())
    return entities


def _embedding_path(kg_path: str, prefix: str, kge: str, dim: int) -> Optional[str]:
    path = os.path.join(kg_path, "{}.{}.{}".format(prefix, kge, dim), "entity_embedding.npy")
    if os.path.exists(path):
        return path
    candidates = sorted(glob.glob(os.path.join(kg_path, "{}.*.{}".format(prefix, dim), "entity_embedding.npy")))
    if candidates:
        logger.warning("%s not found, using %s", path, candidates[0])
        return candidates[0]
    return None


def align_to_vocab(entities: List[str], embeddings: np.ndarray, vocab: Vocab) -> torch.Tensor:
    # first matched entity is used for each word
    table = np.zeros((len(vocab), embeddings.shape[1]), dtype=np.float32)
    filled = np.zeros(len(vocab), dtype=bool)
    for entity_id, name in enumerate(entities[: len(embeddings)]):
        idx = vocab.stoi.get(name)
        if idx is None or idx in (vocab.pad_index, vocab.unk_index) or filled[idx]:
            continue
        table[idx] = embeddings[entity_id]
        filled[idx] = True
    return torch.from_numpy(table)


def load_knowledge(vocab: Vocab, kg_path: str, kge: str, dim: int, common_kg: str = "YAGO") -> KnowledgeTables:
    tables = {}
    for key, (dict_name, prefix) in KG_FILES.items():
        prefix = prefix or common_kg
        dict_path = os.path.join(kg_path, dict_name)
        emb_path = _embedding_path(kg_path, prefix, kge, dim)
        if emb_path is None or not os.path.exists(dict_path):
            logger.warning("no %s knowledge (%s.*.%d), set to zero", key, prefix, dim)
            tables[key] = torch.zeros(len(vocab), dim)
            continue
        embeddings = np.load(emb_path)
        if embeddings.shape[1] != dim:
            raise ValueError("{}: dim {} != embed_size {}".format(emb_path, embeddings.shape[1], dim))
        entities = read_entity_dict(dict_path, common=(key == "common"))
        tables[key] = align_to_vocab(entities, embeddings, vocab)
        covered = int((tables[key].abs().sum(-1) > 0).sum())
        logger.info("  - %s: %s (%d entities, %d words matched)", key, emb_path, len(entities), covered)
    return KnowledgeTables(**tables)
