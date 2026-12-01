"""
eval_extra_baselines.py - the two additional experiments requested after the main CIFAR-100-C study:

  (1) Sensitivity of Tent to its learning rate (the main study used one tuned value and found collapses at severe shifts;
      is the collapse an artefact of that learning rate?), and to the prediction protocol (predict with the adaptation
      forward pass = BEFORE the batch update, as in the original Tent/SAR code, or with a fresh pass AFTER the update,
      as in the main study) - both are recorded from the same run.
  (2) SAR (Niu et al., ICLR 2023), a reliability-oriented gradient-based method designed against exactly this failure mode.

Everything else is identical to eval_cifar100c.py (same images, preprocessing, episodic protocol, batch size 32), so the
per-condition results can be paired with the main study's shards. Output: one .json + one .npz per condition in --out-dir
(resumable). Variants recorded per condition: tent_lr<lr>_post, tent_lr<lr>_pre, sar_post, sar_pre.

  python eval_extra_baselines.py --checkpoint CKPT --tune-sar --out-dir OUT                # SAR learning rate, validation corruptions only
  python eval_extra_baselines.py --checkpoint CKPT --corruptions gaussian_noise --severities 5 --limit 640 --out-dir OUT   # smoke test
  python eval_extra_baselines.py --checkpoint CKPT --sar-hparams OUT/tuned_sar.json --out-dir OUT                          # main run (severities 3 4 5)
  python summarize_extra.py --main-dir MAIN --extra-dir OUT
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

from eval_cifar100c import STANDARD15, VAL3, check_files, expand_corruptions, load_backbone, load_condition, sync
from ttat.sar_baseline import SarBaseline
from ttat.tent_baseline import TentBaseline

TEST16 = STANDARD15 + ["gaussian_blur"]      # the 16 test corruptions of the main study


def tent_name(lr, proto):
    return f"tent_lr{lr:g}_{proto}"


def _empty_cache(device):
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def run_tent(model, x_u8, patch, lr, bs, device):
    m = copy.deepcopy(model)                       # private copy; the shared pristine model is never modified
    tent = TentBaseline(m, patch, lr=lr)           # eval mode, LayerNorm affine parameters only
    post, pre = [], []
    sync(device); t0 = time.time()
    for i in range(0, x_u8.size(0), bs):
        xb = x_u8[i:i + bs].to(device, non_blocking=True).float().div_(255.0)
        out = tent.step(xb)
        post.append(out["logits"].argmax(-1).cpu()); pre.append(tent.last_pre_logits.argmax(-1).cpu())
    sync(device); dt = time.time() - t0
    del tent, m; _empty_cache(device)
    return torch.cat(post), torch.cat(pre), dt


def run_sar(model, x_u8, patch, lr, bs, device, num_classes):
    m = copy.deepcopy(model)
    sar = SarBaseline(m, patch, lr=lr, num_classes=num_classes)
    post, pre, sel = [], [], []
    sync(device); t0 = time.time()
    for i in range(0, x_u8.size(0), bs):
        xb = x_u8[i:i + bs].to(device, non_blocking=True).float().div_(255.0)
        out = sar.step(xb)
        post.append(out["logits_post"].argmax(-1).cpu()); pre.append(out["logits_pre"].argmax(-1).cpu()); sel.append(out["selected_frac"])
    sync(device); dt = time.time() - t0
    stats = {"n_resets": int(sar.n_resets), "mean_selected_frac": float(np.mean(sel))}
    del sar, m; _empty_cache(device)
    return torch.cat(post), torch.cat(pre), dt, stats


def tune_sar(args, model, size, device):
    lrs = [1e-4, 3e-4, 1e-3, 3e-3]
    miss = check_files(args.c100c_root, VAL3)
    if miss:
        sys.exit(f"Missing CIFAR-100-C files for tuning: {miss}")
    nc = model.head.out_features
    conds = [(c, s) for c in VAL3 for s in args.tune_severities]
    acc = {lr: [] for lr in lrs}; ref = []; t_start = time.time()
    for k, (c, s) in enumerate(conds, 1):
        x, y = load_condition(args.c100c_root, c, s, size, args.limit, args.workers)
        with torch.no_grad():
            pr = torch.cat([model.forward_one_granularity(x[i:i + 250].to(device).float().div_(255.0), args.fixed_patch).argmax(-1).cpu()
                            for i in range(0, x.size(0), 250)])
        ref.append(float((pr == y).float().mean()) * 100)
        for lr in lrs:
            post, _, _, _ = run_sar(model, x, args.fixed_patch, lr, args.ctrl_batch, device, nc)
            acc[lr].append(float((post == y).float().mean()) * 100)
        print(f"  tuned on {c} s{s} ({k}/{len(conds)}, {time.time() - t_start:.0f}s)")
    mean = lambda v: float(np.mean(v))
    print(f"\nValidation corruptions {VAL3}, severities {args.tune_severities}; unadapted Fixed p{args.fixed_patch}: {mean(ref):.2f}")
    for lr in lrs:
        print(f"  SAR lr={lr:<8g} mean validation accuracy {mean(acc[lr]):.2f}")
    best = max(lrs, key=lambda l: mean(acc[l]))
    out = {"sar_lr": best, "val_acc": {f"{l:g}": mean(acc[l]) for l in lrs}, "ref_fixed": mean(ref),
           "val_corruptions": VAL3, "val_severities": args.tune_severities}
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(args.out_dir, "tuned_sar.json"), "w"), indent=1)
    print(f"\nSelected SAR learning rate: {best:g}  (saved tuned_sar.json; pass it with --sar-hparams)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--c100c-root", default="/content/data/CIFAR-100-C")
    ap.add_argument("--out-dir", default="./c100c_extra")
    ap.add_argument("--corruptions", nargs="+", default=["test16"], help="names and/or presets (test16, standard15, our5, val3, all19)")
    ap.add_argument("--severities", nargs="+", type=int, default=[3, 4, 5])
    ap.add_argument("--tent-lrs", nargs="+", type=float, default=[1e-4, 3e-4, 1e-3, 3e-3])
    ap.add_argument("--sar-lr", type=float, default=None)
    ap.add_argument("--sar-hparams", default=None, help="json written by --tune-sar")
    ap.add_argument("--no-sar", action="store_true")
    ap.add_argument("--no-tent", action="store_true")
    ap.add_argument("--tune-sar", action="store_true")
    ap.add_argument("--tune-severities", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--fixed-patch", type=int, default=16)
    ap.add_argument("--ctrl-batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.limit > 0:
        args.out_dir = args.out_dir.rstrip("/") + f"_limit{args.limit}"
        print(f"[smoke test] --limit {args.limit}: results go to {args.out_dir} (never mix with real results)")
    device = args.device
    model, targs = load_backbone(args.checkpoint, device)
    size, nc = targs["img_size"], model.head.out_features
    if args.tune_sar:
        return tune_sar(args, model, size, device)

    corr = []
    for it in args.corruptions:
        corr += TEST16 if it == "test16" else expand_corruptions([it])
    corr = list(dict.fromkeys(corr))
    miss = check_files(args.c100c_root, corr)
    if miss:
        sys.exit(f"Missing CIFAR-100-C files under {args.c100c_root}: {miss}")
    sar_lr = args.sar_lr
    if sar_lr is None and args.sar_hparams:
        sar_lr = json.load(open(args.sar_hparams))["sar_lr"]
    if sar_lr is None:
        sar_lr = 1e-3
        if not args.no_sar:
            print("WARNING: no --sar-lr / --sar-hparams given; using the default learning rate 1e-3 (run --tune-sar first)")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Tent learning rates: {args.tent_lrs} | SAR learning rate: {sar_lr:g} | classes: {nc}")

    todo = [(c, s) for c in corr for s in args.severities]
    t0, n_done = time.time(), 0
    for k, (c, s) in enumerate(todo, 1):
        stem = os.path.join(args.out_dir, f"{c}_s{s}")
        if os.path.exists(stem + ".json") and os.path.exists(stem + ".npz") and not args.overwrite:
            print(f"[{k}/{len(todo)}] {c} s{s}: already done, skipping"); continue
        tc = time.time()
        x, y = load_condition(args.c100c_root, c, s, size, args.limit, args.workers)
        correct, times, sar_stats = {}, {}, None
        if not args.no_tent:
            for lr in args.tent_lrs:
                post, pre, dt = run_tent(model, x, args.fixed_patch, lr, args.ctrl_batch, device)
                correct[tent_name(lr, "post")] = (post == y).numpy(); correct[tent_name(lr, "pre")] = (pre == y).numpy()
                times[f"tent_lr{lr:g}"] = dt
        if not args.no_sar:
            post, pre, dt, sar_stats = run_sar(model, x, args.fixed_patch, sar_lr, args.ctrl_batch, device, nc)
            correct["sar_post"] = (post == y).numpy(); correct["sar_pre"] = (pre == y).numpy(); times["sar"] = dt
        rec = {"corruption": c, "severity": s, "n": int(y.numel()), "acc": {m: float(v.mean()) for m, v in correct.items()},
               "seconds": times, "sar_stats": sar_stats, "hparams": {"tent_lrs": args.tent_lrs, "sar_lr": sar_lr}}
        np.savez_compressed(stem + ".npz", **correct); json.dump(rec, open(stem + ".json", "w"), indent=1)
        n_done += 1
        eta = (time.time() - t0) / n_done * (len(todo) - k)
        show = " | ".join(f"{m} {a * 100:5.2f}" for m, a in rec["acc"].items() if m.endswith("_post"))
        extra = f" | sar resets {sar_stats['n_resets']}, reliable {sar_stats['mean_selected_frac'] * 100:.0f}%" if sar_stats else ""
        print(f"[{k}/{len(todo)}] {c:>17} s{s}: {show}{extra} ({time.time() - tc:.0f}s, ETA {eta / 60:.0f} min)")
    print(f"\nDone. Results in {args.out_dir}. Next: python summarize_extra.py --main-dir <main results> --extra-dir {args.out_dir}")


if __name__ == "__main__":
    main()
