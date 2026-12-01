"""utils.py — small helper functions shared across the TTAT pipeline."""

from __future__ import annotations
import torch
import torch.nn.functional as F


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-sample Shannon entropy (in nats) of the softmax distribution.
    logits: (B, num_classes) -> returns (B,)"""
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1)


def batch_mean_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Scalar mean entropy over a batch. logits: (B, num_classes) -> scalar tensor."""
    return softmax_entropy(logits).mean()


class EMA:
    """Simple scalar/tensor exponential moving average, used to stabilize the
    domain-shift signal across consecutive test-time batches (Section 3.2 /
    ablation: 'EMA vs no EMA')."""

    def __init__(self, momentum: float = 0.9):
        self.momentum = momentum
        self.value = None

    def update(self, new_value: torch.Tensor) -> torch.Tensor:
        if self.value is None:
            self.value = new_value.detach().clone()
        else:
            self.value = self.momentum * self.value + (1 - self.momentum) * new_value.detach()
        return self.value

    def reset(self):
        self.value = None
