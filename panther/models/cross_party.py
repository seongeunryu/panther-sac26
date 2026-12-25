import torch
from torch import Tensor, nn


class CrossPartyGate(nn.Module):
    # Eq. (2)-(3)
    # theta = sigmoid(W_g [e_lib; e_con] + b_g)
    # e_pol = theta * e_con + (1 - theta) * e_lib

    def __init__(self, embed_size: int):
        super().__init__()
        self.gate = nn.Linear(2 * embed_size, 1)

    def forward(self, e_lib: Tensor, e_con: Tensor):
        theta = torch.sigmoid(self.gate(torch.cat([e_lib, e_con], dim=-1)))  # [..., 1]
        e_pol = theta * e_con + (1.0 - theta) * e_lib
        return e_pol, theta


class KnowledgeAttention(nn.Module):
    # Eq. (4)-(6)
    # alpha = softmax(E q / sqrt(d)), E = [e_pol; e_com]
    # e_final = e_pol + alpha^T E

    def __init__(self, embed_size: int):
        super().__init__()
        self.query = nn.Parameter(torch.empty(embed_size))
        nn.init.normal_(self.query, std=embed_size ** -0.5)
        self.scale = embed_size ** 0.5

    def forward(self, e_pol: Tensor, e_com: Tensor):
        E = torch.stack([e_pol, e_com], dim=-2)                       # [..., 2, d]
        alpha = torch.softmax(E @ self.query / self.scale, dim=-1)    # [..., 2]
        e_attn = (alpha.unsqueeze(-1) * E).sum(dim=-2)
        return e_pol + e_attn, alpha


class CrossPartyKnowledgeEncoder(nn.Module):

    def __init__(self, knowledge, embed_size: int, dropout: float = 0.1):
        super().__init__()
        # pre-trained KG embeddings (frozen)
        self.common = nn.Embedding.from_pretrained(knowledge.common, freeze=True)
        self.liberal = nn.Embedding.from_pretrained(knowledge.liberal, freeze=True)
        self.conservative = nn.Embedding.from_pretrained(knowledge.conservative, freeze=True)
        self.register_buffer("entity_mask", knowledge.entity_mask, persistent=False)

        self.gate = CrossPartyGate(embed_size)
        self.attention = KnowledgeAttention(embed_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, tokens: Tensor):
        e_pol, theta = self.gate(self.liberal(tokens), self.conservative(tokens))
        e_final, _ = self.attention(e_pol, self.common(tokens))
        return e_final, theta

    def forward(self, word_embeddings: Tensor, tokens: Tensor) -> Tensor:
        # w_hat = w + e_final (only for entity words)
        e_final, _ = self.encode(tokens)
        mask = self.entity_mask[tokens].unsqueeze(-1).to(word_embeddings.dtype)
        return word_embeddings + self.dropout(e_final) * mask


class CommonKnowledgeEncoder(nn.Module):
    # PANther-PKG: common KG only, no party KGs

    def __init__(self, knowledge, embed_size: int, dropout: float = 0.1):
        super().__init__()
        self.common = nn.Embedding.from_pretrained(knowledge.common, freeze=True)
        self.register_buffer("entity_mask", knowledge.common.abs().sum(-1) > 0, persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, word_embeddings: Tensor, tokens: Tensor) -> Tensor:
        mask = self.entity_mask[tokens].unsqueeze(-1).to(word_embeddings.dtype)
        return word_embeddings + self.dropout(self.common(tokens)) * mask


class ConcatKnowledgeEncoder(nn.Module):
    # PANther-CPA: [e_com; e_lib; e_con] -> linear, no gate / attention

    def __init__(self, knowledge, embed_size: int, dropout: float = 0.1):
        super().__init__()
        self.common = nn.Embedding.from_pretrained(knowledge.common, freeze=True)
        self.liberal = nn.Embedding.from_pretrained(knowledge.liberal, freeze=True)
        self.conservative = nn.Embedding.from_pretrained(knowledge.conservative, freeze=True)
        self.register_buffer("entity_mask", knowledge.entity_mask, persistent=False)
        self.proj = nn.Linear(3 * embed_size, embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, word_embeddings: Tensor, tokens: Tensor) -> Tensor:
        e = torch.cat([self.common(tokens), self.liberal(tokens), self.conservative(tokens)], dim=-1)
        mask = self.entity_mask[tokens].unsqueeze(-1).to(word_embeddings.dtype)
        return word_embeddings + self.dropout(self.proj(e)) * mask
