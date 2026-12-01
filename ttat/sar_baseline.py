"""
sar_baseline.py - SAR (Niu et al., "Towards Stable Test-Time Adaptation in Dynamic Wild World", ICLR 2023) on the
patch-p branch of the backbone. SAR is a reliability-oriented relative of Tent, designed to avoid the collapses of
entropy minimisation under severe shift, and is therefore the natural stronger gradient-based comparison for TTAT.

Re-implementation following the authors' public reference code (hyper-parameters at their defaults except the learning rate):
  * adapts only LayerNorm affine parameters, skipping the last three transformer blocks and the final norm
    (the reference code skips blocks 9-11 and the final norm for ViT-B; our backbone also has 12 blocks);
  * reliable-sample selection: only samples with entropy < margin = 0.4 * ln(C) contribute to the loss;
  * sharpness-aware minimisation (SAM, rho = 0.05) of the entropy of the selected samples, base optimiser SGD (momentum 0.9);
  * model recovery: an exponential moving average (factor 0.9) of the second-pass loss is tracked, and when it drops
    below 0.2 the model and optimiser are reset to their initial state.
The backbone stays in eval() mode (stochastic depth off), as in our fixed Tent baseline.

Two sets of predictions are exposed for every batch: 'logits_pre' (from the adaptation forward pass, i.e. before this
batch's update - the protocol of the original code) and 'logits_post' (a fresh forward pass after the update - the
protocol of our Tent baseline); 'logits' is the post-update one.

Run `python -m ttat.sar_baseline` for a quick self-test (needs only torch).
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from .model import SlimmableMultiGranularityViT
from .utils import softmax_entropy


def _update_ema(ema, new):
    return new if ema is None else 0.9 * ema + 0.1 * new


class SarBaseline:
    def __init__(self, model: SlimmableMultiGranularityViT, patch_size: int, lr: float = 1e-3, rho: float = 0.05,
                 margin_frac: float = 0.4, reset_threshold: float = 0.2, num_classes: int = 100,
                 skip_blocks=(9, 10, 11)):
        assert patch_size in model.patch_sizes
        self.model, self.patch_size, self.rho = model, patch_size, rho
        self.margin = margin_frac * math.log(num_classes)
        self.reset_threshold = reset_threshold
        for p in model.parameters():
            p.requires_grad_(False)
        self.params, self.param_names = [], []
        for name, m in model.named_modules():
            if not isinstance(m, nn.LayerNorm) or name == "norm":
                continue                                           # final norm is skipped, as in the reference code
            if any(name.startswith(f"blocks.{b}.") for b in skip_blocks):
                continue
            for pn, p in m.named_parameters():
                p.requires_grad_(True)
                self.params.append(p); self.param_names.append(f"{name}.{pn}")
        assert self.params, "no adaptable LayerNorm parameters found"
        self.opt = torch.optim.SGD(self.params, lr=lr, momentum=0.9)
        self.model.eval()
        assert not self.model.training
        self._model_state = copy.deepcopy(model.state_dict())
        self._opt_state = copy.deepcopy(self.opt.state_dict())
        self.ema = None
        self.n_resets = 0
        self.last_selected_frac = float("nan")

    def _reset(self):
        self.model.load_state_dict(self._model_state)
        self.opt.load_state_dict(copy.deepcopy(self._opt_state))
        self.n_resets += 1

    def step(self, x: torch.Tensor) -> dict:
        m, p = self.model, self.patch_size
        logits = m.forward_one_granularity(x, p)                          # adaptation forward pass (with grad)
        ent = softmax_entropy(logits)
        keep = torch.where(ent < self.margin)[0]                          # reliable samples
        self.last_selected_frac = keep.numel() / max(1, x.size(0))
        pre = logits.detach()
        did_update = False
        if keep.numel() > 0:
            self.opt.zero_grad()
            ent[keep].mean().backward()
            grads = [q.grad for q in self.params if q.grad is not None]
            gnorm = torch.norm(torch.stack([g.norm(p=2) for g in grads]), p=2)
            scale = self.rho / (gnorm + 1e-12)
            olds = [q.detach().clone() for q in self.params]              # exact copy, restored after the second pass
            with torch.no_grad():                                         # SAM ascent step to the perturbed weights
                for q in self.params:
                    if q.grad is not None:
                        q.add_(q.grad * scale)
            self.opt.zero_grad()
            ent2 = softmax_entropy(m.forward_one_granularity(x, p))[keep]   # second pass at the perturbed weights
            keep2 = torch.where(ent2 < self.margin)[0]
            if keep2.numel() > 0:
                loss2 = ent2[keep2].mean()
                self.ema = _update_ema(self.ema, float(loss2.detach()))
                loss2.backward()
            with torch.no_grad():                                         # undo the perturbation EXACTLY (as the SAM reference code
                for q, old in zip(self.params, olds):                     # does: w + e - e is not bit-identical to w in floating point)
                    q.copy_(old)
            if keep2.numel() > 0:
                self.opt.step(); did_update = True
            self.opt.zero_grad()
        reset = self.ema is not None and self.ema < self.reset_threshold     # model recovery
        if reset:
            self._reset()
        with torch.no_grad():
            post = m.forward_one_granularity(x, p)
        return {"logits": post, "logits_post": post, "logits_pre": pre, "selected_frac": self.last_selected_frac,
                "updated": did_update, "reset": bool(reset)}


def selftest():
    """Structural checks on a tiny backbone (random weights): which parameters can change, that the SAM perturbation is
    undone, that the recovery mechanism restores the initial model, and that Tent keeps the model in eval mode."""
    torch.manual_seed(0)
    mk = lambda: SlimmableMultiGranularityViT(img_size=96, patch_sizes=[8, 16, 32], num_classes=100, embed_dim=32,
                                              depth=12, num_heads=2, drop_path_rate=0.1)
    base = mk().eval(); state0 = copy.deepcopy(base.state_dict()); x = torch.rand(8, 3, 96, 96)
    changed_names = lambda a, b: [k for k in a if not torch.equal(a[k], b[k])]

    # (1) one real update (a huge margin makes every sample 'reliable'): only blocks 0-8 LayerNorm parameters may change
    m1 = mk(); m1.load_state_dict(state0)
    sar = SarBaseline(m1, 16, lr=1e-2, margin_frac=10.0, reset_threshold=-1.0)
    out = sar.step(x)
    ch = changed_names(state0, m1.state_dict())
    allowed = set(sar.param_names)
    assert out["updated"] and ch, "SAR did not update anything"
    assert set(ch) <= allowed, f"unexpected parameters changed: {sorted(set(ch) - allowed)[:5]}"
    assert not any(n.startswith(("blocks.9.", "blocks.10.", "blocks.11.", "norm.", "head.", "patch_embeds.")) for n in ch)
    assert torch.isfinite(out["logits_pre"]).all() and torch.isfinite(out["logits_post"]).all()
    print(f"[1] update touches {len(ch)} of {len(allowed)} adaptable LayerNorm tensors, nothing else - OK")

    # (2) with lr = 0 the weights must be EXACTLY restored after the SAM perturbation
    m2 = mk(); m2.load_state_dict(state0)
    SarBaseline(m2, 16, lr=0.0, margin_frac=10.0, reset_threshold=-1.0).step(x)
    assert not changed_names(state0, m2.state_dict()), "SAM perturbation was not undone"
    print("[2] SAM perturbation undone exactly - OK")

    # (3) model recovery: a huge reset threshold forces a reset -> weights equal the initial ones again
    m3 = mk(); m3.load_state_dict(state0)
    out3 = SarBaseline(m3, 16, lr=1e-2, margin_frac=10.0, reset_threshold=1e9).step(x)
    assert out3["reset"] and not changed_names(state0, m3.state_dict()), "recovery did not restore the initial model"
    print("[3] model recovery restores the initial model - OK")

    # (4) no reliable sample (margin 0) -> no update, no crash
    m4 = mk(); m4.load_state_dict(state0)
    out4 = SarBaseline(m4, 16, lr=1e-2, margin_frac=0.0, reset_threshold=-1.0).step(x)
    assert not out4["updated"] and not changed_names(state0, m4.state_dict())
    print("[4] empty reliable set handled - OK")

    # (5) Tent: eval mode, pre-update predictions exposed, only LayerNorm parameters change
    from .tent_baseline import TentBaseline
    m5 = mk(); m5.load_state_dict(state0); m5.train()
    t = TentBaseline(m5, 16, lr=1e-2)
    assert not m5.training, "Tent must keep the backbone in eval mode"
    o5 = t.step(x)
    assert hasattr(t, "last_pre_logits") and torch.isfinite(o5["logits"]).all()
    assert all("norm" in k for k in changed_names(state0, m5.state_dict()))
    print("[5] Tent: eval mode, pre-update logits exposed, only LayerNorm params change - OK")
    print("\nSAR / Tent self-test passed.")


if __name__ == "__main__":
    selftest()
