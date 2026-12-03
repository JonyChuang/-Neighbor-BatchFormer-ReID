"""Learnable softmax fusion of the post-block CLS vectors from layers 9--12."""
import torch
from torch import nn


class MLDC(nn.Module):
    selected_layers = (9, 10, 11, 12)

    def __init__(self, temperature=0.9):
        super().__init__()
        # Preserve the original initialization RNG sequence and checkpoint key.
        logits = torch.randn(12)
        logits.zero_()
        self.layer_weights = nn.Parameter(logits[8:].clone())
        self.temperature = float(temperature)

    def normalized_weights(self):
        weights = (self.layer_weights / self.temperature).softmax(0)
        return torch.cat((weights.new_zeros(8), weights))

    def forward(self, layers):
        weights = (self.layer_weights / self.temperature).softmax(0)
        return (layers[8:12] * weights[:, None, None]).sum(0)
