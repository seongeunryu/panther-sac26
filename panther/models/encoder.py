import math

import torch
from torch import Tensor, nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


def masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    mask = mask.unsqueeze(-1).to(x.dtype)
    return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class AttentionLayer(nn.Module):
    # FFN(MultiHead(Q, K, V)), Q = K = V

    def __init__(self, embed_size: int, nhead: int, d_hid: int, nlayers: int, dropout: float, max_len: int):
        super().__init__()
        self.pos_encoder = PositionalEncoding(embed_size, dropout, max_len)
        layer = nn.TransformerEncoderLayer(embed_size, nhead, d_hid, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, nlayers, enable_nested_tensor=False)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        # mask: True for non-padding positions
        # keep one position for all-padding rows, otherwise softmax gives nan
        safe_mask = mask.clone()
        safe_mask[~mask.any(dim=1), 0] = True
        return self.encoder(self.pos_encoder(x), src_key_padding_mask=~safe_mask)


class HierarchicalEncoder(nn.Module):
    # word-level attention in each sentence -> sentence-level attention over {T, s_1, ..., s_n}

    def __init__(self, embed_size: int, nhead: int, d_hid: int, nlayers: int, dropout: float,
                 max_words: int, max_sentence: int):
        super().__init__()
        self.word_attention = AttentionLayer(embed_size, nhead, d_hid, nlayers, dropout, max_words)
        self.sentence_attention = AttentionLayer(embed_size, nhead, d_hid, nlayers, dropout, max_sentence + 1)

    def encode_sentences(self, words: Tensor, word_mask: Tensor) -> Tensor:
        # Eq. (10)-(11): s_i = Avg(W~_i)
        return masked_mean(self.word_attention(words, word_mask), word_mask)

    def forward(self, title_words: Tensor, title_mask: Tensor, sent_words: Tensor, sent_mask: Tensor) -> Tensor:
        # title_words: [B, K, d], sent_words: [B, S, K, d]
        B, S, K, d = sent_words.shape
        title = self.encode_sentences(title_words, title_mask)
        sentences = self.encode_sentences(sent_words.reshape(B * S, K, d), sent_mask.reshape(B * S, K)).view(B, S, d)

        S_j = torch.cat([title.unsqueeze(1), sentences], dim=1)                                 # [B, 1+S, d]
        S_mask = torch.cat([title_mask.any(dim=1, keepdim=True), sent_mask.any(dim=2)], dim=1)
        S_tilde = self.sentence_attention(S_j, S_mask)                                          # Eq. (12)
        return masked_mean(S_tilde, S_mask)
