import os
import time

import torch
from sklearn.metrics import f1_score
from torch import nn

from .utils import get_logger

logger = get_logger()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for labels, titles, sentences in loader:
        titles, sentences = titles.to(device), sentences.to(device)
        y_pred += model(titles, sentences).argmax(dim=1).tolist()
        y_true += labels.tolist()
    acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / max(len(y_true), 1)
    return {"acc": acc, "f1": f1_score(y_true, y_pred, average="macro", zero_division=0)}


def train_one_epoch(model, loader, optimizer, criterion, device, max_grad_norm: float = 0.0):
    model.train()
    total_loss, correct, count = 0.0, 0, 0
    for labels, titles, sentences in loader:
        labels, titles, sentences = labels.to(device), titles.to(device), sentences.to(device)
        optimizer.zero_grad()
        logits = model(titles, sentences)
        loss = criterion(logits, labels)
        loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += loss.item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / max(len(loader), 1), correct / max(count, 1)


def save_checkpoint(model, args, fold_idx: int) -> str:
    os.makedirs(args.model_dir, exist_ok=True)
    path = os.path.join(args.model_dir, "{}_{}_fold{}.pt".format(args.model, args.dataset.lower(), fold_idx))
    torch.save(model.state_dict(), path)
    return path


def train_fold(model, train_loader, test_loader, args, device, fold_idx: int = 1):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    # halve lr when the training loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=args.lr_patience)

    start = time.time()
    best = {"acc": 0.0, "f1": 0.0}
    for epoch in range(1, args.num_epochs + 1):
        epoch_start = time.time()
        loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, args.max_grad_norm)
        scheduler.step(loss)
        result = evaluate(model, test_loader, device)
        logger.info("Fold %2d | Epoch %3d | Loss %.4f | TrainAcc %.4f | TestAcc %.4f | TestF1 %.4f | %.1fs",
                    fold_idx, epoch, loss, train_acc, result["acc"], result["f1"], time.time() - epoch_start)
        if (result["acc"], result["f1"]) > (best["acc"], best["f1"]):
            best = dict(result, epoch=epoch)
            if args.save_model:
                save_checkpoint(model, args, fold_idx)
    return best, time.time() - start
