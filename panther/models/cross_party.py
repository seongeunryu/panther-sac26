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
