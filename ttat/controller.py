"""
controller.py — Test-Time Granularity Controller (gradient-free, PER-SAMPLE).

REVISION NOTE (v2): The original design made ONE decision per test BATCH
(mean entropy across the batch -> single weight vector applied to every
image in that batch). Diagnostics on a real trained checkpoint
(diagnostics.csv, see paper Section 5 "Diagnostic Analysis") showed:

  - mean oracle gain (best-of-3 branches, chosen per INDIVIDUAL sample)
    over the best single branch: +7.26 percentage points, up to +11.75pp
    under severe corruption;
  - mean "all three branches agree" accuracy was 20.4%, far below the best
    single branch's 35.7% — i.e. branches disagree on WHICH samples they
    get right far more than a purely "some branches are just worse"
    picture would predict;
  - the accuracy ranking across granularities DID flip under some
    conditions (e.g. severe Gaussian noise: patch16 and even patch32 beat
    patch8), confirming the core hypothesis that optimal granularity is
    content/domain dependent.

A batch-level decision cannot exploit most of this: it applies the same
weights to every image in the batch regardless of that image's individual
content. This revision moves the decision to the PER-SAMPLE level: each
image in a batch gets its own entropy-derived weight vector over
granularities, still with NO gradient computation and NO parameter update
— only the selection/weighting changes, not the mechanism (still purely
forward passes over frozen, pre-trained branches).

The batch-level domain-shift signal (variance of per-branch mean entropy)
is KEPT as a secondary, EMA-smoothed diagnostic — useful for the
continual/streaming experiment and for explainability plots — but no
longer gates the per-sample decision itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import torch
import torch.nn.functional as F

from .model import SlimmableMultiGranularityViT
from .utils import softmax_entropy, EMA


def per_sample_entropy(logits: torch.Tensor) -> torch.Tensor:
    """(B, C) logits -> (B,) per-sample Shannon entropy (nats). Thin wrapper
    kept for readability at call sites in this module."""
    return softmax_entropy(logits)


class RunningStats:
    """Tracks a running (EMA-based) mean and std for a scalar signal. Used
    to standardize each granularity branch's entropy onto a comparable
    scale before cross-branch comparison (see ControllerConfig.calibrate).

    WHY THIS IS NEEDED (see paper Section 5, 'Cross-Branch Entropy Offset'):
    diagnostics on a real checkpoint showed that patch=32 has a
    SYSTEMATICALLY higher raw entropy than patch=8 on every single
    condition tested (~0.25-0.3 nats higher on average) — including on
    samples patch=32 gets RIGHT and patch=8 gets WRONG. Comparing raw
    entropy across branches therefore structurally under-selects coarser
    branches regardless of their actual per-sample correctness, which is
    exactly why the uncalibrated per-sample controller failed to recover
    most of the measured oracle gain. Standardizing each branch's entropy
    by its own running mean/std removes this fixed offset while preserving
    each branch's *relative* (within-branch) confidence ordering, which
    diagnostics showed IS informative (correct/wrong separability ~0.77)."""

    def __init__(self, momentum: float = 0.98):
        self.momentum = momentum
        self.mean = None
        self.mean_sq = None

    def update(self, values: torch.Tensor):
        batch_mean = values.mean().detach()
        batch_mean_sq = (values ** 2).mean().detach()
        if self.mean is None:
            self.mean, self.mean_sq = batch_mean, batch_mean_sq
        else:
            self.mean = self.momentum * self.mean + (1 - self.momentum) * batch_mean
            self.mean_sq = self.momentum * self.mean_sq + (1 - self.momentum) * batch_mean_sq

    @property
    def std(self) -> torch.Tensor:
        var = (self.mean_sq - self.mean ** 2).clamp(min=1e-6)
        return var.sqrt()

    def standardize(self, values: torch.Tensor) -> torch.Tensor:
        if self.mean is None:
            return values  # no stats yet (first batch) -> pass through unchanged
        return (values - self.mean) / (self.std + 1e-6)

    def reset(self):
        self.mean = None
        self.mean_sq = None


@dataclass
class ControllerConfig:
    temperature: float = 1.0          # softmax temperature over per-sample -entropy
    ema_momentum: float = 0.9         # smoothing of the (diagnostic) shift signal only
    calibration_momentum: float = 0.98  # EMA momentum for per-branch entropy standardization
    use_ema: bool = True
    calibrate: bool = True            # standardize entropy per branch before comparison (recommended)
    mode: Literal["soft", "hard"] = "soft"


class GranularityController:
    def __init__(self, model: SlimmableMultiGranularityViT, config: Optional[ControllerConfig] = None):
        self.model = model
        self.cfg = config or ControllerConfig()
        self.patch_sizes: List[int] = list(model.patch_sizes)
        self._shift_signal_ema = EMA(self.cfg.ema_momentum)
        self._branch_stats: Dict[int, RunningStats] = {
            p: RunningStats(self.cfg.calibration_momentum) for p in self.patch_sizes
        }
        self.model.eval()

    @torch.no_grad()
    def step(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Run one test-time batch. Every sample in the batch gets its OWN
        granularity weighting, derived from that sample's own per-branch
        predictive entropy. No gradient is computed and no model parameter
        is modified.

        If cfg.calibrate is True (recommended, default), each branch's
        entropy is first standardized using that branch's own running
        mean/std (updated online, batch by batch — still no gradients)
        before being compared across branches. This corrects the
        systematic cross-branch entropy offset documented in the class
        docstring above, which diagnostics showed was suppressing the
        controller's ability to ever prefer a coarser branch even when it
        was the objectively correct choice for a given sample.

        Returns a dict with:
          - 'logits': final per-sample prediction, shape (B, C)
          - 'sample_weights': (B, num_gran) tensor, weights[:, i] is the
             weight given to patch_sizes[i] for each sample (rows sum to 1
             in 'soft' mode; one-hot in 'hard' mode) — this is exactly the
             signal needed for the paper's Explainability analysis.
          - 'shift_signal': scalar batch-level diagnostic (EMA-smoothed).
          - 'per_branch_logits': dict[patch_size] -> (B, C) raw logits.
        """
        per_branch_logits = self.model.forward_all_granularities(x)  # {p: (B,C)}

        # --- per-sample entropy for every branch, stacked -> (B, num_gran) ---
        raw_entropy_stack = torch.stack(
            [per_sample_entropy(per_branch_logits[p]) for p in self.patch_sizes], dim=1
        )  # (B, num_gran)

        # --- batch-level diagnostic signal (unchanged from v1), EMA-smoothed ---
        mean_entropy_per_branch = raw_entropy_stack.mean(dim=0)          # (num_gran,)
        shift_signal_raw = mean_entropy_per_branch.var(unbiased=False)
        shift_signal = (
            self._shift_signal_ema.update(shift_signal_raw) if self.cfg.use_ema else shift_signal_raw
        )

        # --- cross-branch calibration: standardize each branch's entropy
        #     onto a comparable scale before comparing across branches ---
        if self.cfg.calibrate:
            standardized_cols = []
            for i, p in enumerate(self.patch_sizes):
                col = raw_entropy_stack[:, i]
                self._branch_stats[p].update(col)          # update running stats first
                standardized_cols.append(self._branch_stats[p].standardize(col))
            entropy_for_selection = torch.stack(standardized_cols, dim=1)  # (B, num_gran)
        else:
            entropy_for_selection = raw_entropy_stack

        # --- per-sample weighting: lower (standardized) entropy on THIS
        #     sample -> higher weight for that branch ---
        sample_weights = F.softmax(-entropy_for_selection / self.cfg.temperature, dim=1)  # (B, num_gran)

        # Stack per-branch logits into (B, num_gran, C) for weighted combination.
        logits_stack = torch.stack([per_branch_logits[p] for p in self.patch_sizes], dim=1)  # (B, G, C)

        if self.cfg.mode == "hard":
            best_idx = sample_weights.argmax(dim=1)                       # (B,)
            final_logits = logits_stack[torch.arange(x.size(0)), best_idx]  # (B, C)
            # one-hot weights for logging consistency with 'soft' mode
            sample_weights = F.one_hot(best_idx, num_classes=len(self.patch_sizes)).float()
        else:  # "soft"
            final_logits = (sample_weights.unsqueeze(-1) * logits_stack).sum(dim=1)  # (B, C)

        return {
            "logits": final_logits,
            "sample_weights": sample_weights,             # (B, num_gran)
            "shift_signal": shift_signal,
            "per_branch_logits": per_branch_logits,
            "per_branch_entropy_mean": {p: mean_entropy_per_branch[i].item()
                                          for i, p in enumerate(self.patch_sizes)},
        }

    def reset_streaming_state(self):
        """Call between independent evaluation runs (e.g. between datasets)
        so the diagnostic shift-signal EMA and per-branch calibration
        statistics do not leak across domains, unless you are specifically
        testing continual/streaming adaptation (in which case leaving them
        running IS the point — they should adapt to the new domain's
        entropy scale online, batch by batch)."""
        self._shift_signal_ema.reset()
        for stats in self._branch_stats.values():
            stats.reset()

    def branch_usage_summary(self, sample_weights: torch.Tensor) -> Dict[int, float]:
        """Convenience for Explainability plots: given a batch's
        sample_weights (B, num_gran), returns the mean weight/usage per
        granularity, e.g. {8: 0.61, 16: 0.29, 32: 0.10}."""
        mean_w = sample_weights.mean(dim=0)
        return {p: mean_w[i].item() for i, p in enumerate(self.patch_sizes)}


# ---------------------------------------------------------------------------
# Baseline controllers, for the ablations described in Section 4.
# ---------------------------------------------------------------------------

class FixedGranularityBaseline:
    """Always uses a single fixed granularity. Equivalent to a plain ViT
    with that patch size — the 'no adaptation' baseline."""

    def __init__(self, model: SlimmableMultiGranularityViT, patch_size: int):
        assert patch_size in model.patch_sizes
        self.model = model
        self.patch_size = patch_size
        self.model.eval()

    @torch.no_grad()
    def step(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.model.forward_one_granularity(x, self.patch_size)
        return {"logits": logits}


class UniformEnsembleBaseline:
    """Ablation: averages all granularities with EQUAL weight for every
    sample, i.e. no entropy signal is used at all (neither batch- nor
    sample-level). Isolates the contribution of the Granularity
    Controller's *signal-driven, per-sample* weighting."""

    def __init__(self, model: SlimmableMultiGranularityViT):
        self.model = model
        self.patch_sizes = list(model.patch_sizes)
        self.model.eval()

    @torch.no_grad()
    def step(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        per_branch_logits = self.model.forward_all_granularities(x)
        final_logits = sum(per_branch_logits[p] for p in self.patch_sizes) / len(self.patch_sizes)
        return {"logits": final_logits, "per_branch_logits": per_branch_logits}


class BatchLevelGranularityController:
    """The ORIGINAL (v1) batch-level controller, kept here so the paper can
    report a direct ablation: 'per-sample controller (ours) vs. per-batch
    controller (v1 design)' — this is now the more informative ablation
    than 'controller vs. uniform ensemble', since the diagnostics showed
    the batch-level version barely beats the uniform ensemble."""

    def __init__(self, model: SlimmableMultiGranularityViT, config: Optional[ControllerConfig] = None):
        self.model = model
        self.cfg = config or ControllerConfig()
        self.patch_sizes: List[int] = list(model.patch_sizes)
        self._emas: Dict[int, EMA] = {p: EMA(self.cfg.ema_momentum) for p in self.patch_sizes}
        self.model.eval()

    @torch.no_grad()
    def step(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        per_branch_logits = self.model.forward_all_granularities(x)
        per_branch_entropy = {p: softmax_entropy(per_branch_logits[p]).mean() for p in self.patch_sizes}

        if self.cfg.use_ema:
            smoothed = {p: self._emas[p].update(per_branch_entropy[p]) for p in self.patch_sizes}
        else:
            smoothed = per_branch_entropy

        neg_entropy = torch.stack([-smoothed[p] for p in self.patch_sizes])
        weights = F.softmax(neg_entropy / self.cfg.temperature, dim=0)
        weight_dict = {p: weights[i] for i, p in enumerate(self.patch_sizes)}

        if self.cfg.mode == "hard":
            best_p = self.patch_sizes[int(torch.argmax(weights).item())]
            final_logits = per_branch_logits[best_p]
        else:
            final_logits = sum(weight_dict[p] * per_branch_logits[p] for p in self.patch_sizes)

        return {"logits": final_logits, "weights": weight_dict, "per_branch_logits": per_branch_logits}

    def reset_streaming_state(self):
        for ema in self._emas.values():
            ema.reset()
