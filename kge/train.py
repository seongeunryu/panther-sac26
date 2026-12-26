import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import TrainDataset, alternate, load_kg
from .evaluate import link_prediction, true_sets
from .models import MODELS


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--kg_dir", required=True, help="entities.dict, relations.dict, train/valid/test.txt")
    p.add_argument("--prefix", required=True, help="e.g. liberal, conservative")
    p.add_argument("--out_dir", default="./pre-trained")
    p.add_argument("--model", default="CompoundE", choices=list(MODELS))
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--gamma", type=float, default=12.0)
    p.add_argument("--num_neg", type=int, default=128)
    p.add_argument("--adv_temperature", type=float, default=1.0, help="0 to turn off self-adversarial sampling")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max_steps", type=int, default=50000)
    p.add_argument("--valid_every", type=int, default=5000)
    p.add_argument("--test_batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


def train_step(model, optimizer, pos, neg, weight, mode, adv_temperature):
    model.train()
    neg_score = model(pos, neg, mode)
    if adv_temperature > 0:
        p = F.softmax(neg_score * adv_temperature, dim=1).detach()
        neg_loss = (p * F.logsigmoid(-neg_score)).sum(dim=1)
    else:
        neg_loss = F.logsigmoid(-neg_score).mean(dim=1)
    pos_loss = F.logsigmoid(model(pos)).squeeze(1)
    loss = -((pos_loss * weight).sum() + (neg_loss * weight).sum()) / (2 * weight.sum())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def batches(train, num_entity, args):
    loaders = [DataLoader(TrainDataset(train, num_entity, args.num_neg, mode), batch_size=args.batch_size,
                          shuffle=True, collate_fn=TrainDataset.collate) for mode in ("head", "tail")]
    while True:
        yield from alternate(*loaders)


def main(argv=None):
    args = get_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    ent2id, rel2id, splits = load_kg(args.kg_dir)
    train, valid, test = splits["train"], splits["valid"], splits["test"]
    heads, tails = true_sets(train, valid, test)
    print("entities {}, relations {}, train/valid/test {}/{}/{}".format(
        len(ent2id), len(rel2id), len(train), len(valid), len(test)))

    model = MODELS[args.model](len(ent2id), len(rel2id), args.dim, args.gamma).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    best_mrr, best_state, losses = -1.0, None, []
    start = time.time()
    for step, ((pos, neg, weight), mode) in enumerate(batches(train, len(ent2id), args), 1):
        losses.append(train_step(model, optimizer, pos.to(device), neg.to(device), weight.to(device),
                                 mode, args.adv_temperature))
        if step % args.valid_every == 0 or step == args.max_steps:
            metrics = link_prediction(model, valid or train, len(ent2id), heads, tails,
                                      args.test_batch_size, device)
            print("step {}  loss {:.4f}  valid MRR {:.4f}  H@10 {:.4f}  ({:.0f}s)".format(
                step, np.mean(losses), metrics["MRR"], metrics["Hits@10"], time.time() - start))
            losses = []
            if metrics["MRR"] > best_mrr:
                best_mrr = metrics["MRR"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if step >= args.max_steps:
            break

    model.load_state_dict(best_state)
    metrics = link_prediction(model, test or valid or train, len(ent2id), heads, tails,
                              args.test_batch_size, device)
    print("test  " + "  ".join("{} {:.4f}".format(k, v) for k, v in metrics.items()))

    save_dir = os.path.join(args.out_dir, "{}.{}.{}".format(args.prefix, args.model, args.dim))
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "entity_embedding.npy"), model.entity_vectors())
    np.save(os.path.join(save_dir, "relation_embedding.npy"), model.relation_embedding.detach().cpu().numpy())
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    with open(os.path.join(save_dir, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("saved to {}".format(save_dir))


if __name__ == "__main__":
    main()
