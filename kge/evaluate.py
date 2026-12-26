from collections import defaultdict

import torch


def true_sets(*splits):
    heads, tails = defaultdict(set), defaultdict(set)
    for triplets in splits:
        for h, r, t in triplets:
            heads[(r, t)].add(h)
            tails[(h, r)].add(t)
    return heads, tails


@torch.no_grad()
def link_prediction(model, triplets, num_entity, heads, tails, batch_size=64, device="cpu"):
    """Filtered ranking of the true head and tail. Returns MR, MRR, Hits@1/3/10."""
    model.eval()
    ranks = []
    all_ent = torch.arange(num_entity, device=device)
    for i in range(0, len(triplets), batch_size):
        batch = triplets[i:i + batch_size]
        pos = torch.tensor(batch, dtype=torch.long, device=device)
        cand = all_ent.unsqueeze(0).expand(len(batch), -1)
        for mode, col in (("head", 0), ("tail", 2)):
            scores = model(pos, cand, mode)
            target = scores.gather(1, pos[:, col:col + 1])
            for j, (h, r, t) in enumerate(batch):
                known = heads[(r, t)] if mode == "head" else tails[(h, r)]
                others = [e for e in known if e != (h if mode == "head" else t)]
                if others:
                    scores[j, others] = float("-inf")
            ranks += ((scores > target).sum(dim=1) + 1).tolist()
    ranks = torch.tensor(ranks, dtype=torch.float)
    return {
        "MR": ranks.mean().item(),
        "MRR": (1.0 / ranks).mean().item(),
        "Hits@1": (ranks <= 1).float().mean().item(),
        "Hits@3": (ranks <= 3).float().mean().item(),
        "Hits@10": (ranks <= 10).float().mean().item(),
    }
