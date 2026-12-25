import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .data import build_dataloaders, load_dataset
from .knowledge import load_knowledge
from .models import PANther
from .text import Vocab, tokenize
from .trainer import train_fold
from .utils import get_logger

logger = get_logger()


def build_vocab(df) -> Vocab:
    return Vocab.build(tokenize(t) for t in df["title"].tolist() + df["text"].tolist())


def select_aug_rows(df, aug_df, train_idx, test_idx):
    # row-aligned aug file: take the train rows
    if len(aug_df) == len(df) and (aug_df["title"].values == df["title"].values).all():
        return aug_df.iloc[train_idx]
    # otherwise match by title, and drop anything that also appears in the test split
    train_titles = set(df["title"].iloc[train_idx])
    test_titles = set(df["title"].iloc[test_idx])
    keep = aug_df["title"].isin(train_titles) & ~aug_df["title"].isin(test_titles)
    return aug_df[keep]


def run_cross_validation(args, device):
    df, aug_df, num_class = load_dataset(args.dataset, args.data_path)
    skf = StratifiedKFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)

    results, total_time = [], 0.0
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(df, df["label"]), start=1):
        train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
        if args.use_aug:
            if aug_df is None:
                raise FileNotFoundError("augmented data for {} not found".format(args.dataset))
            train_df = pd.concat([train_df, select_aug_rows(df, aug_df, train_idx, test_idx)], ignore_index=True)
        logger.info("Fold %d: train %d, test %d", fold_idx, len(train_df), len(test_df))

        # vocab from the training split only
        vocab = build_vocab(train_df)
        knowledge = load_knowledge(vocab, args.kg_path, args.kge, args.embed_size, args.common_kg)
        model = PANther(len(vocab), num_class, knowledge, args)

        train_loader, test_loader = build_dataloaders(train_df, test_df, vocab, args)
        best, fold_time = train_fold(model, train_loader, test_loader, args, device, fold_idx)
        logger.info("Fold %d best: acc %.4f, f1 %.4f (epoch %d), %.1fs",
                    fold_idx, best["acc"], best["f1"], best.get("epoch", 0), fold_time)
        results.append(best)
        total_time += fold_time

    accs = np.array([r["acc"] for r in results])
    f1s = np.array([r["f1"] for r in results])
    logger.info("=" * 60)
    logger.info("%d-fold  Acc %.4f (+-%.4f)  F1 %.4f (+-%.4f)  Time %.1fs",
                len(results), accs.mean(), accs.std(), f1s.mean(), f1s.std(), total_time)
    return results
