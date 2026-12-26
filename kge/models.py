import math

import torch
from torch import Tensor, nn


class KGEModel(nn.Module):
    """Score is gamma - distance (higher is better)."""

    rel_mult = 1

    def __init__(self, num_entity: int, num_relation: int, dim: int, gamma: float = 12.0,
                 epsilon: float = 2.0):
        super().__init__()
        self.dim = dim
        self.gamma = nn.Parameter(torch.tensor([gamma]), requires_grad=False)
        self.embedding_range = (gamma + epsilon) / self.hidden
        self.entity_embedding = nn.Parameter(torch.empty(num_entity, dim))
        self.relation_embedding = nn.Parameter(torch.empty(num_relation, self.rel_dim))
        nn.init.uniform_(self.entity_embedding, -self.embedding_range, self.embedding_range)
        nn.init.uniform_(self.relation_embedding, -self.embedding_range, self.embedding_range)

    @property
    def hidden(self) -> int:
        return self.dim

    @property
    def rel_dim(self) -> int:
        return self.hidden * self.rel_mult

    def forward(self, pos: Tensor, neg: Tensor = None, mode: str = "single") -> Tensor:
        # pos: [B, 3], neg: [B, N] -> scores [B, 1] or [B, N]
        h = self.entity_embedding[pos[:, 0]].unsqueeze(1)
        r = self.relation_embedding[pos[:, 1]].unsqueeze(1)
        t = self.entity_embedding[pos[:, 2]].unsqueeze(1)
        if mode == "head":
            h = self.entity_embedding[neg]
        elif mode == "tail":
            t = self.entity_embedding[neg]
        return self.score(h, r, t)

    def score(self, h: Tensor, r: Tensor, t: Tensor) -> Tensor:
        raise NotImplementedError

    def entity_vectors(self):
        return self.entity_embedding.detach().cpu().numpy()


class TransE(KGEModel):

    def score(self, h, r, t):
        return self.gamma - torch.norm(h + r - t, p=1, dim=-1)


class RotatE(KGEModel):
    # entity: [re; im], relation: phase

    @property
    def hidden(self) -> int:
        return self.dim // 2

    def score(self, h, r, t):
        re_h, im_h = h.chunk(2, dim=-1)
        re_t, im_t = t.chunk(2, dim=-1)
        phase = r / (self.embedding_range / math.pi)
        re_r, im_r = torch.cos(phase), torch.sin(phase)
        re = re_h * re_r - im_h * im_r - re_t
        im = re_h * im_r + im_h * re_r - im_t
        return self.gamma - torch.stack([re, im]).norm(dim=0).sum(dim=-1)


class HAKE(KGEModel):
    # entity: [phase; modulus], relation: [phase; modulus; bias]
    rel_mult = 3

    def __init__(self, num_entity, num_relation, dim, gamma=12.0, epsilon=2.0,
                 modulus_weight: float = 1.0, phase_weight: float = 0.5):
        super().__init__(num_entity, num_relation, dim, gamma, epsilon)
        h = self.hidden
        with torch.no_grad():
            self.relation_embedding[:, h:2 * h] = 1.0
            self.relation_embedding[:, 2 * h:] = 0.0
        self.modulus_weight = nn.Parameter(torch.tensor([modulus_weight]))
        self.phase_weight = nn.Parameter(torch.tensor([phase_weight * self.embedding_range]))

    @property
    def hidden(self) -> int:
        return self.dim // 2

    def score(self, h, r, t):
        phase_h, mod_h = h.chunk(2, dim=-1)
        phase_r, mod_r, bias_r = r.chunk(3, dim=-1)
        phase_t, mod_t = t.chunk(2, dim=-1)

        scale = self.embedding_range / math.pi
        phase_h, phase_r, phase_t = phase_h / scale, phase_r / scale, phase_t / scale

        mod_r = mod_r.abs()
        bias_r = bias_r.clamp(max=1)
        bias_r = torch.maximum(bias_r, -mod_r)

        r_score = mod_h * (mod_r + bias_r) - mod_t * (1 - bias_r)
        p_score = torch.sin((phase_h + phase_r - phase_t) / 2).abs().sum(dim=-1)
        return self.gamma - (self.phase_weight * p_score + self.modulus_weight * r_score.norm(dim=-1))


class CompoundE(KGEModel):
    # h' = translate(rotate(scale(h))), relation: [translation; scale; phase]
    rel_mult = 5

    def __init__(self, num_entity, num_relation, dim, gamma=12.0, epsilon=2.0):
        super().__init__(num_entity, num_relation, dim, gamma, epsilon)
        with torch.no_grad():
            self.relation_embedding[:, dim:2 * dim] = 1.0

    @property
    def hidden(self) -> int:
        return self.dim // 2

    def score(self, h, r, t):
        d = self.dim
        trans, scale, phase = r[..., :d], r[..., d:2 * d], r[..., 2 * d:]
        x, y = (h * scale).chunk(2, dim=-1)
        phase = phase / (self.embedding_range / math.pi)
        cos, sin = torch.cos(phase), torch.sin(phase)
        h = torch.cat([x * cos - y * sin, x * sin + y * cos], dim=-1) + trans
        return self.gamma - torch.norm(h - t, p=1, dim=-1)


MODELS = {"TransE": TransE, "RotatE": RotatE, "HAKE": HAKE, "CompoundE": CompoundE}
