"""
train.py — offline training of the SlimmableMultiGranularityViT backbone.

REVISION NOTE (v2): The first full-scale run (100-epoch target, embed_dim
384/depth 12) showed classic overfitting: training loss collapsed toward
~0.03-0.08 by epoch ~40-60 while validation (clean) average accuracy
plateaued around 0.43-0.45 from epoch ~24 onward and stopped improving.
ViTs are well known to overfit badly on CIFAR-scale data without strong
regularization (this is precisely why the original ViT paper needed
JFT-300M, and why DeiT's entire contribution was a training RECIPE, not a
new architecture). This revision adds the standard, empirically proven
countermeasures, all of which are OFF by default in naive ViT training
scripts but essential at this data scale:

  1. Stochastic depth (DropPath) — see model.py. Randomly drops entire
     residual branches per sample during training.
  2. RandAugment + Random Erasing — much stronger input augmentation than
     crop+flip alone.
  3. Mixup / CutMix — convex/regional combination of two training images
     and their labels, applied identically across all three granularity
     branches within the sandwich-rule step (same mixed image, same mixed
     targets, for every branch).
  4. Label smoothing — prevents the model from becoming arbitrarily
     overconfident, which otherwise compounds with entropy-based TTA
     signals downstream (Section 5 of the paper).
  5. Model EMA (exponential moving average of weights) — a shadow copy of
     the model updated after every step; typically more robust and
     slightly higher-accuracy than the raw end-of-training weights,
     especially under heavy augmentation/regularization noise. Evaluation
     and checkpointing use the EMA weights.
  6. Early stopping — since the previous run's plateau was visible by
     epoch ~24 and never recovered, training now stops automatically once
     validation accuracy hasn't improved for `--early-stop-patience`
     epochs (after `--min-epochs-before-stop`), instead of burning compute
     for another 60+ epochs of no progress.

Sandwich-rule training (every granularity forwarded/backpropped every
step) and the --resume mechanism from v1 are both preserved.

Example
-------
python train.py --dataset cifar100 --epochs 150 --img-size 96 \
    --patch-sizes 8 16 32 --batch-size 128 --lr 5e-4 \
    --drop-path 0.1 --mixup-alpha 0.2 --cutmix-alpha 1.0 --label-smoothing 0.1
"""

from __future__ import annotations
import argparse
import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

from ttat.model import SlimmableMultiGranularityViT


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_dataloaders(dataset: str, img_size: int, batch_size: int, data_root: str,
                       randaug_n: int, randaug_m: int, random_erase_prob: float):
    train_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomCrop(img_size, padding=img_size // 8),
        T.RandomHorizontalFlip(),
        T.RandAugment(num_ops=randaug_n, magnitude=randaug_m),
        T.ToTensor(),
        T.RandomErasing(p=random_erase_prob, value=0),  # value=0 keeps pixels in [0,1]
    ])
    test_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
    ])

    if dataset == "cifar100":
        train_set = torchvision.datasets.CIFAR100(data_root, train=True, download=True, transform=train_tf)
        test_set = torchvision.datasets.CIFAR100(data_root, train=False, download=True, transform=test_tf)
        num_classes = 100
    elif dataset == "cifar10":
        train_set = torchvision.datasets.CIFAR10(data_root, train=True, download=True, transform=train_tf)
        test_set = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=test_tf)
        num_classes = 10
    else:
        raise ValueError(f"Unsupported dataset '{dataset}'. Use cifar10 or cifar100, "
                          f"or extend this function for ImageNet / DomainNet.")

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               num_workers=2, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    return train_loader, test_loader, num_classes


# ---------------------------------------------------------------------------
# Mixup / CutMix
# ---------------------------------------------------------------------------

def rand_bbox(size, lam):
    """Random bounding box for CutMix, sized so the cut area fraction is (1-lam)."""
    H, W = size[-2], size[-1]
    cut_rat = (1.0 - lam) ** 0.5
    cut_h, cut_w = int(H * cut_rat), int(W * cut_rat)
    cy, cx = torch.randint(H, (1,)).item(), torch.randint(W, (1,)).item()
    y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, H)
    x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, W)
    return y1, y2, x1, x2


def mixup_cutmix(x: torch.Tensor, y: torch.Tensor, mixup_alpha: float, cutmix_alpha: float,
                  switch_prob: float = 0.5):
    """
    Applies EITHER Mixup or CutMix (chosen randomly per batch when both are
    enabled) to a batch. Returns (mixed_x, y_a, y_b, lam) — the caller
    computes loss as: lam * CE(pred, y_a) + (1 - lam) * CE(pred, y_b).
    If both alphas are 0, returns the batch unchanged with lam=1 (pure y_a).
    """
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or torch.rand(1).item() < switch_prob)
    perm = torch.randperm(x.size(0), device=x.device)
    y_a, y_b = y, y[perm]

    if use_cutmix:
        lam = torch.distributions.Beta(cutmix_alpha, cutmix_alpha).sample().item()
        y1, y2, x1, x2 = rand_bbox(x.shape, lam)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        # Recompute lam based on actual cut area (may differ slightly from the sampled lam)
        lam = 1 - ((y2 - y1) * (x2 - x1) / (x.shape[-2] * x.shape[-1]))
    elif mixup_alpha > 0:
        lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item()
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = 1.0

    return x, y_a, y_b, lam


# ---------------------------------------------------------------------------
# Model EMA
# ---------------------------------------------------------------------------

class ModelEma:
    """Exponential moving average of model parameters/buffers, updated after
    every optimizer step. Evaluation and 'best' checkpoint selection use
    these EMA weights, which are typically smoother and slightly more
    accurate than the raw weights under heavy augmentation (standard
    practice in DeiT / timm training recipes)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for shadow_p, p in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if shadow_p.dtype.is_floating_point:
                shadow_p.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            else:
                shadow_p.copy_(p)  # non-float buffers (e.g. counters): just copy


# ---------------------------------------------------------------------------
# Training / evaluation steps
# ---------------------------------------------------------------------------

def sandwich_step(model: SlimmableMultiGranularityViT, x: torch.Tensor, y_a: torch.Tensor,
                   y_b: torch.Tensor, lam: float, label_smoothing: float) -> torch.Tensor:
    """One sandwich-rule training step with mixed (Mixup/CutMix) targets:
    forward every granularity, sum the per-branch mixed cross-entropy
    losses, return the mean loss (caller does backward + optimizer.step)."""
    total_loss = 0.0
    for p in model.patch_sizes:
        logits = model.forward_one_granularity(x, p)
        loss = lam * F.cross_entropy(logits, y_a, label_smoothing=label_smoothing) + \
               (1 - lam) * F.cross_entropy(logits, y_b, label_smoothing=label_smoothing)
        total_loss = total_loss + loss
    return total_loss / len(model.patch_sizes)


@torch.no_grad()
def evaluate_all_branches(model: SlimmableMultiGranularityViT, loader: DataLoader, device: str):
    was_training = model.training
    model.eval()
    correct = {p: 0 for p in model.patch_sizes}
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        total += y.size(0)
        for p in model.patch_sizes:
            logits = model.forward_one_granularity(x, p)
            correct[p] += (logits.argmax(dim=-1) == y).sum().item()
    if was_training:
        model.train()
    return {p: correct[p] / total for p in model.patch_sizes}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100"])
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--img-size", type=int, default=96,
                     help="Must be divisible by every value in --patch-sizes.")
    ap.add_argument("--patch-sizes", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--embed-dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=150,
                     help="Upper bound; early stopping will typically stop sooner.")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=int, default=5)

    # --- anti-overfitting additions (v2) ---
    ap.add_argument("--drop-path", type=float, default=0.1,
                     help="Max stochastic-depth probability (linearly ramped across layers).")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--mixup-alpha", type=float, default=0.2, help="0 disables Mixup.")
    ap.add_argument("--cutmix-alpha", type=float, default=1.0, help="0 disables CutMix.")
    ap.add_argument("--mixup-switch-prob", type=float, default=0.5,
                     help="When both Mixup and CutMix are enabled, probability of using CutMix per batch.")
    ap.add_argument("--randaug-n", type=int, default=2, help="RandAugment number of ops.")
    ap.add_argument("--randaug-m", type=int, default=9, help="RandAugment magnitude (0-30ish).")
    ap.add_argument("--random-erase-prob", type=float, default=0.25)
    ap.add_argument("--ema-decay", type=float, default=0.999, help="0 disables model EMA.")
    ap.add_argument("--early-stop-patience", type=int, default=20,
                     help="Stop if val avg accuracy hasn't improved for this many epochs.")
    ap.add_argument("--min-epochs-before-stop", type=int, default=40,
                     help="Never early-stop before this many epochs, to allow augmentation "
                          "and the LR schedule time to have an effect.")

    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="./checkpoints")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume", default=None,
                     help="Path to a checkpoint saved by this script. Restores model, EMA, "
                          "optimizer, scheduler, epoch/step counters, and early-stopping state.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for p in args.patch_sizes:
        assert args.img_size % p == 0, f"img_size {args.img_size} not divisible by patch size {p}"

    train_loader, test_loader, num_classes = build_dataloaders(
        args.dataset, args.img_size, args.batch_size, args.data_root,
        args.randaug_n, args.randaug_m, args.random_erase_prob,
    )

    model = SlimmableMultiGranularityViT(
        img_size=args.img_size,
        patch_sizes=args.patch_sizes,
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        drop_path_rate=args.drop_path,
    ).to(args.device)

    ema = ModelEma(model, decay=args.ema_decay) if args.ema_decay > 0 else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159265)).item())

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    global_step = 0
    best_avg_acc = 0.0
    epochs_since_improvement = 0

    if args.resume is not None:
        print(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=args.device)

        for key in ["img_size", "patch_sizes", "embed_dim", "depth", "num_heads", "dataset"]:
            if ckpt["args"].get(key) != vars(args)[key]:
                raise ValueError(
                    f"--resume checkpoint was trained with {key}={ckpt['args'].get(key)!r}, "
                    f"but current run specifies {key}={vars(args)[key]!r}. "
                    f"Match the original training arguments when resuming."
                )

        model.load_state_dict(ckpt["model_state"])
        if ema is not None and "ema_state" in ckpt:
            ema.shadow.load_state_dict(ckpt["ema_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt.get("epoch", -1) + 1
        global_step = ckpt.get("global_step", start_epoch * len(train_loader))
        best_avg_acc = ckpt.get("best_avg_acc", 0.0)
        epochs_since_improvement = ckpt.get("epochs_since_improvement", 0)
        print(f"  -> resumed at epoch {start_epoch}, global_step {global_step}, "
              f"best_avg_acc so far {best_avg_acc:.4f}, "
              f"epochs_since_improvement {epochs_since_improvement}")

        if start_epoch >= args.epochs:
            print(f"Checkpoint's epoch ({start_epoch - 1}) already reached/exceeds "
                  f"--epochs ({args.epochs}); nothing to do. Increase --epochs to continue training.")
            return

    def save_checkpoint(path, epoch):
        ckpt = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "global_step": global_step,
            "best_avg_acc": best_avg_acc,
            "epochs_since_improvement": epochs_since_improvement,
        }
        if ema is not None:
            ckpt["ema_state"] = ema.shadow.state_dict()
        torch.save(ckpt, path)

    print(f"Training with: drop_path={args.drop_path}, label_smoothing={args.label_smoothing}, "
          f"mixup_alpha={args.mixup_alpha}, cutmix_alpha={args.cutmix_alpha}, "
          f"randaug=({args.randaug_n},{args.randaug_m}), random_erase={args.random_erase_prob}, "
          f"ema_decay={args.ema_decay}, early_stop_patience={args.early_stop_patience}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(args.device), y.to(args.device)
            x, y_a, y_b, lam = mixup_cutmix(x, y, args.mixup_alpha, args.cutmix_alpha,
                                              args.mixup_switch_prob)
            loss = sandwich_step(model, x, y_a, y_b, lam, args.label_smoothing)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            global_step += 1
            if global_step % args.log_every == 0:
                print(f"epoch {epoch} step {i}/{len(train_loader)} "
                      f"loss {loss.item():.4f} lr {scheduler.get_last_lr()[0]:.2e}")

        # Evaluate using EMA weights when available (smoother, typically
        # more accurate under heavy augmentation) — this is what gets
        # checkpointed as 'best' and used for early-stopping decisions.
        eval_model = ema.shadow if ema is not None else model
        accs = evaluate_all_branches(eval_model, test_loader, args.device)
        avg_acc = sum(accs.values()) / len(accs)
        tag = "(EMA)" if ema is not None else "(raw)"
        print(f"[epoch {epoch}] per-granularity clean acc {tag}: {accs} | avg {avg_acc:.4f}")

        if avg_acc > best_avg_acc:
            best_avg_acc = avg_acc
            epochs_since_improvement = 0
            save_checkpoint(os.path.join(args.out_dir, "ttat_backbone_best.pt"), epoch)
            print(f"  -> saved new best checkpoint (avg acc {avg_acc:.4f})")
        else:
            epochs_since_improvement += 1

        # Always-resumable 'last' checkpoint, overwritten every epoch.
        save_checkpoint(os.path.join(args.out_dir, "ttat_backbone_last.pt"), epoch)

        if epoch + 1 >= args.min_epochs_before_stop and epochs_since_improvement >= args.early_stop_patience:
            print(f"\nEarly stopping at epoch {epoch}: no improvement in {epochs_since_improvement} "
                  f"epochs (patience={args.early_stop_patience}, min_epochs={args.min_epochs_before_stop}). "
                  f"Best avg clean accuracy: {best_avg_acc:.4f}")
            break

    print(f"\nTraining finished. Best avg clean accuracy: {best_avg_acc:.4f}")
    print(f"Checkpoints saved in {args.out_dir}/ "
          f"(ttat_backbone_best.pt = highest accuracy [EMA weights], "
          f"ttat_backbone_last.pt = most recent epoch, for --resume)")


if __name__ == "__main__":
    main()
