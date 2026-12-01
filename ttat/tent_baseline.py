"""
tent_baseline.py — a minimal Tent-style (Wang et al., 2021) gradient-based
TTA baseline, applied to a SINGLE fixed granularity of the same backbone.

This exists purely for a fair, apples-to-apples comparison in Section 4:
"TTA classical (gradient-based)" row of the results table. It adapts only
LayerNorm affine parameters via entropy minimization on the test batch,
exactly as in the original Tent paper, and never touches tokenization.

Unlike GranularityController (controller.py), this DOES call backward()
and DOES modify model parameters — that is precisely the axis of comparison
the paper's ablations are designed to isolate.
"""

from __future__ import annotations
from typing import List

import torch
import torch.nn as nn

from .model import SlimmableMultiGranularityViT
from .utils import softmax_entropy


def collect_layernorm_params(model: nn.Module) -> List[nn.Parameter]:
    params = []
    for m in model.modules():
        if isinstance(m, nn.LayerNorm):
            params.extend([m.weight, m.bias])
    return params


class TentBaseline:
    def __init__(
        self,
        model: SlimmableMultiGranularityViT,
        patch_size: int,
        lr: float = 1e-3,
        steps_per_batch: int = 1,
    ):
        assert patch_size in model.patch_sizes
        self.model = model
        self.patch_size = patch_size
        self.steps_per_batch = steps_per_batch

        # Tent only adapts normalization affine params; everything else
        # stays frozen (this is what avoids Tent catastrophically drifting
        # on a small unlabeled test batch).
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.ln_params = collect_layernorm_params(self.model)
        for p in self.ln_params:
            p.requires_grad_(True)

        self.optimizer = torch.optim.SGD(self.ln_params, lr=lr, momentum=0.9)
        # IMPORTANT (bug fix): the backbone must stay in eval() mode. An earlier
        # version called model.train() here, on the assumption that "LayerNorm
        # behaves the same in train and eval". That is true for LayerNorm, but the
        # backbone also contains stochastic depth (DropPath), which is active in
        # train() mode. Tent was therefore run - both for the entropy-minimisation
        # step AND for the final prediction - with random residual branches
        # dropped, which degrades its accuracy and made the comparison against the
        # (eval-mode) Fixed / Ensemble / TTAT methods unfair. Tent only needs
        # gradients w.r.t. the LayerNorm affine parameters; that does not require
        # train() mode. (Original Tent also keeps non-BN layers in eval mode.)
        self.model.eval()
        assert not self.model.training

    def step(self, x: torch.Tensor) -> dict:
        for k in range(self.steps_per_batch):
            logits = self.model.forward_one_granularity(x, self.patch_size)
            if k == 0:
                # predictions of the adaptation forward pass, i.e. BEFORE this batch's update (the protocol of the
                # original Tent/SAR code); step() itself still returns the post-update predictions as before
                self.last_pre_logits = logits.detach()
            loss = softmax_entropy(logits).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        with torch.no_grad():
            final_logits = self.model.forward_one_granularity(x, self.patch_size)
        return {"logits": final_logits, "loss": loss.detach()}
