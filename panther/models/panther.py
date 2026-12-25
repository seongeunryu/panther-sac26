import math

import torch
from torch import Tensor, nn

from .cross_party import CommonKnowledgeEncoder, ConcatKnowledgeEncoder, CrossPartyKnowledgeEncoder
from .encoder import HierarchicalEncoder

KNOWLEDGE_ENCODERS = {
    "PANther": CrossPartyKnowledgeEncoder,
    "PANther-PKG": CommonKnowledgeEncoder,
    "PANther-CPA": ConcatKnowledgeEncoder,
}


class PANther(nn.Module):

    def __init__(self, vocab_size: int, num_class: int, knowledge, args):
        super().__init__()
        d = args.embed_size
        self.embed_size = d
        self.embeddings = nn.Embedding(vocab_size, d, padding_idx=0)
        encoder_cls = KNOWLEDGE_ENCODERS[getattr(args, "model", "PANther")]
        self.knowledge_encoder = encoder_cls(knowledge, d, args.dropout)
        self.encoder = HierarchicalEncoder(d, args.num_head, args.d_hid, args.num_layer, args.dropout,
                                           args.max_words, args.max_sentence)
        self.classifier = nn.Linear(d, num_class)
        self.init_weights()

    def init_weights(self, initrange: float = 0.5) -> None:
        self.embeddings.weight.data.uniform_(-initrange, initrange)
        self.embeddings.weight.data[0].zero_()
        self.classifier.weight.data.uniform_(-initrange, initrange)
        self.classifier.bias.data.zero_()

    def embed(self, tokens: Tensor) -> Tensor:
        words = self.embeddings(tokens) * math.sqrt(self.embed_size)
        return self.knowledge_encoder(words, tokens)

    def forward(self, titles: Tensor, sentences: Tensor) -> Tensor:
        # titles: [B, K], sentences: [B, S, K]
        doc = self.encoder(self.embed(titles), titles.ne(0), self.embed(sentences), sentences.ne(0))
        return self.classifier(doc)  # Eq. (13), softmax in the loss

    @torch.no_grad()
    def gate_values(self, tokens: Tensor) -> Tensor:
        # theta of each entity word (1: conservative, 0: liberal)
        if not isinstance(self.knowledge_encoder, CrossPartyKnowledgeEncoder):
            raise ValueError("gate_values is only defined for PANther")
        _, theta = self.knowledge_encoder.encode(tokens)
        mask = self.knowledge_encoder.entity_mask[tokens]
        return theta.squeeze(-1)[mask]
