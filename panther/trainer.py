import time

import torch
from torch import nn

from .utils import get_logger

logger = get_logger()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, count = 0, 0
    for labels, titles, sentences in loader:
        labels, titles, sentences = labels.to(device), titles.to(device), sentences.to(device)
        preds = model(titles, sentences).argmax(dim=1)
        correct += (preds == labels).sum().item()
        count += labels.size(0)
    return {"acc": correct / max(count, 1)}


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, count = 0.0, 0, 0
    for labels, titles, sentences in loader:
        labels, titles, sentences = labels.to(device), titles.to(device), sentences.to(device)
        optimizer.zero_grad()
        logits = model(titles, sentences)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / max(len(loader), 1), correct / max(count, 1)


def train_fold(model, train_loader, test_loader, args, device, fold_idx: int = 1):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    start = time.time()
    best = {"acc": 0.0}
    for epoch in range(1, args.num_epochs + 1):
        epoch_start = time.time()
        loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        result = evaluate(model, test_loader, device)
        logger.info("Fold %2d | Epoch %3d | Loss %.4f | TrainAcc %.4f | TestAcc %.4f | %.1fs",
                    fold_idx, epoch, loss, train_acc, result["acc"], time.time() - epoch_start)
        if result["acc"] > best["acc"]:
            best = result
    return best, time.time() - start
