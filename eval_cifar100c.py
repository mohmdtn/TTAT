"""
eval_cifar100c.py - evaluation of TTAT and baselines on the standard CIFAR-100-C benchmark
(Hendrycks & Dietterich, ICLR 2019), replacing the lightweight synthetic corruptions used
during development.

What it does
------------
For every (corruption, severity) condition it evaluates, on the SAME 10,000 images:

    fixed_p8 / fixed_p16 / fixed_p32   single granularity, no adaptation  (fixed_p16 = "Fixed" in the paper)
    uniform_ensemble                   equal-weight average of the three branches
    tent                               gradient-based TTA (LayerNorm affine params), patch-16 branch
    ttat_batch_soft / ttat_batch_hard  batch-level entropy controller        (the proposed method)
    ttat_sample_raw_soft               per-sample controller, raw entropy
    ttat_sample_cal_soft               per-sample controller, per-branch standardised entropy

plus the per-sample oracle (best branch per image), mean controller weights per branch (for the
explainability figure) and per-sample correctness arrays (for paired bootstrap tests).

Design notes
------------
* Efficiency: the three branch logits are computed ONCE per condition and cached. Fixed, the
  ensemble and every controller variant are then evaluated from the cached logits by running the
  repository's own controller classes through a tiny stand-in "model" object (CachedBranches), so
  the decision logic is exactly the code used in the paper, not a re-implementation. Tent needs
  real forward/backward passes and is run separately. (Everything is in eval() mode, so logits do
  not depend on the batch size used for caching.)
* Protocol: episodic - controller state and Tent weights are re-initialised for every condition;
  test batches have size 32 (--ctrl-batch), images are processed in dataset order.
* Pre-processing is identical to training/evaluation on clean CIFAR-100: the 32x32 uint8 image is
  resized to 96x96 with torchvision's T.Resize (bilinear, PIL), scaled to [0,1], no normalisation.
  NOTE: CIFAR-100-C corruptions were applied at 32x32 by the benchmark authors, i.e. BEFORE the
  upsampling; this differs from the synthetic corruptions used earlier (applied at 96x96).
* Hyper-parameters (Tent learning rate; controller temperature tau and EMA momentum) can be tuned
  with --tune on the four held-out "validation" corruptions that Hendrycks & Dietterich provide for
  exactly this purpose (speckle_noise, spatter, saturate; gaussian_blur is kept as a test
  corruption), never on the test corruptions.
* Resumable: one .json + one .npz per condition is written to --out-dir; finished conditions are
  skipped on restart (use --overwrite to recompute).

Typical use (see TTAT_CIFAR100C_Colab.ipynb)
--------------------------------------------
  python eval_cifar100c.py --checkpoint CKPT --sanity
  python eval_cifar100c.py --checkpoint CKPT --corruptions gaussian_noise --severities 5 --limit 640   # smoke
  python eval_cifar100c.py --checkpoint CKPT --tune --out-dir OUT
  python eval_cifar100c.py --checkpoint CKPT --hparams OUT/tuned_hparams.json --corruptions standard15 --severities 5 --out-dir OUT
  python eval_cifar100c.py --checkpoint CKPT --hparams OUT/tuned_hparams.json --corruptions our5 --severities 1 2 3 4 5 --out-dir OUT
  python eval_cifar100c.py --checkpoint CKPT --bench --out-dir OUT
  python summarize_c100c.py --dir OUT
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image

from ttat.model import SlimmableMultiGranularityViT
from ttat.controller import (
    BatchLevelGranularityController,
    ControllerConfig,
    GranularityController,
    UniformEnsembleBaseline,
)
from ttat.tent_baseline import TentBaseline

STANDARD15 = [
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
    "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
    "jpeg_compression",
]
OUR5 = ["gaussian_noise", "gaussian_blur", "brightness", "contrast", "pixelate"]  # same families as the synthetic study
VAL3 = ["speckle_noise", "spatter", "saturate"]                                   # held-out validation corruptions
PRESETS = {
    "standard15": STANDARD15,
    "our5": OUR5,
    "val3": VAL3,
    "all19": sorted(set(STANDARD15 + OUR5 + VAL3)),
}
METHODS = ["fixed_p8", "fixed_p16", "fixed_p32", "uniform_ensemble", "tent", "ttat_batch_soft",
           "ttat_batch_hard", "ttat_sample_raw_soft", "ttat_sample_cal_soft"]


# ----------------------------------------------------------------------------- model / data
def load_backbone(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    a = ckpt["args"]
    model = SlimmableMultiGranularityViT(
        img_size=a["img_size"], patch_sizes=a["patch_sizes"],
        num_classes=100 if a["dataset"] == "cifar100" else 10,
        embed_dim=a["embed_dim"], depth=a["depth"], num_heads=a["num_heads"],
        drop_path_rate=a.get("drop_path", 0.0),
    ).to(device)
    # 'best' checkpoints are selected by EMA-evaluated accuracy -> prefer the EMA weights
    state = ckpt["ema_state"] if "ema_state" in ckpt else ckpt["model_state"]
    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)   # Tent re-enables LayerNorm params on its own private copy
    src = "EMA" if "ema_state" in ckpt else "raw"
    print(f"Loaded {ckpt_path} ({src} weights, epoch {ckpt.get('epoch')}); "
          f"patch sizes {model.patch_sizes}, img_size {a['img_size']}")
    return model, a


def prep_uint8(arr: np.ndarray, size: int, workers: int = 4) -> torch.Tensor:
    """(N,32,32,3) uint8 -> (N,3,size,size) uint8 using the SAME resize as training/eval on clean data."""
    resize = T.Resize((size, size))                      # bilinear on PIL, exactly as in train.py / evaluate.py

    def _one(a):
        return np.asarray(resize(Image.fromarray(a)))   # (size,size,3) uint8

    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(_one, arr))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).contiguous()


def load_condition(root: str, corruption: str, severity: int, size: int, limit: int, workers: int):
    arr = np.load(os.path.join(root, f"{corruption}.npy"), mmap_mode="r")
    labels = np.load(os.path.join(root, "labels.npy"))
    sl = slice((severity - 1) * 10000, severity * 10000)    # 5 blocks of 10,000, severity 1..5
    x, y = np.asarray(arr[sl]), labels[sl]
    if limit > 0:
        x, y = x[:limit], y[:limit]
    return prep_uint8(x, size, workers), torch.from_numpy(y.astype(np.int64))


def expand_corruptions(items):
    out = []
    for it in items:
        out.extend(PRESETS[it] if it in PRESETS else [it])
    seen, res = set(), []
    for c in out:
        if c not in seen:
            seen.add(c); res.append(c)
    return res


def check_files(root, corruptions):
    missing = [c for c in corruptions if not os.path.exists(os.path.join(root, f"{c}.npy"))]
    if not os.path.exists(os.path.join(root, "labels.npy")):
        missing.append("labels")
    return missing


# ----------------------------------------------------------------------------- cached evaluation
class CachedBranches:
    """Stand-in for the backbone: serves pre-computed per-branch logits to the repository's own
    controller classes, so their decision logic is reused verbatim."""

    def __init__(self, patch_sizes):
        self.patch_sizes = list(patch_sizes)
        self._cur = None

    def eval(self):
        return self

    def set_batch(self, logits_dict):
        self._cur = logits_dict

    def forward_all_granularities(self, x):
        return self._cur

    def forward_one_granularity(self, x, p):
        return self._cur[p]


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def cache_logits(model, x_u8, patch_sizes, bs, device):
    """Per-branch logits for all images (CPU float32) and per-branch GPU time."""
    out = {p: [] for p in patch_sizes}
    t = {p: 0.0 for p in patch_sizes}
    for i in range(0, x_u8.size(0), bs):
        xb = x_u8[i:i + bs].to(device, non_blocking=True).float().div_(255.0)
        for p in patch_sizes:
            sync(device); t0 = time.time()
            lg = model.forward_one_granularity(xb, p)
            sync(device); t[p] += time.time() - t0
            out[p].append(lg.float().cpu())
    return {p: torch.cat(v) for p, v in out.items()}, t


def run_controller(ctrl, cache, logits, bs):
    """Runs a controller over consecutive test batches of size bs using cached logits.
    Returns predictions and the mean per-branch weight (averaged over images)."""
    ps = cache.patch_sizes
    N = logits[ps[0]].size(0)
    preds, wsum = [], torch.zeros(len(ps))
    for i in range(0, N, bs):
        d = {p: logits[p][i:i + bs] for p in ps}
        cache.set_batch(d)
        B = d[ps[0]].size(0)
        out = ctrl.step(torch.empty(B, 1))
        preds.append(out["logits"].argmax(dim=-1))
        if "sample_weights" in out:                                   # per-sample controller: (B, G)
            wsum += out["sample_weights"].sum(dim=0)
        elif "weights" in out:                                        # batch controller: dict p -> scalar
            wsum += torch.stack([out["weights"][p].detach().float() for p in ps]) * B
    return torch.cat(preds), {int(p): float(w) / N for p, w in zip(ps, wsum)}


def run_tent(model, x_u8, patch, lr, bs, device):
    m = copy.deepcopy(model)              # private copy; the shared pristine model is never modified
    tent = TentBaseline(m, patch, lr=lr)  # keeps eval() mode (stochastic depth OFF), adapts LayerNorm only
    preds = []
    sync(device); t0 = time.time()
    for i in range(0, x_u8.size(0), bs):
        xb = x_u8[i:i + bs].to(device, non_blocking=True).float().div_(255.0)
        preds.append(tent.step(xb)["logits"].argmax(dim=-1).cpu())
    sync(device)
    dt = time.time() - t0
    del tent, m
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return torch.cat(preds), dt


def make_controllers(cache, tau, ema):
    c = lambda **kw: ControllerConfig(temperature=tau, use_ema=True, **kw)
    return {
        "ttat_batch_soft": BatchLevelGranularityController(cache, c(mode="soft", ema_momentum=ema)),
        "ttat_batch_hard": BatchLevelGranularityController(cache, c(mode="hard", ema_momentum=ema)),
        "ttat_sample_raw_soft": GranularityController(cache, c(mode="soft", ema_momentum=0.9, calibrate=False)),
        "ttat_sample_cal_soft": GranularityController(cache, c(mode="soft", ema_momentum=0.9, calibrate=True)),
    }


def evaluate_condition(model, x_u8, y, hp, args, device):
    ps = list(model.patch_sizes)
    N = y.numel()
    logits, tbranch = cache_logits(model, x_u8, ps, args.fwd_batch, device)
    cache = CachedBranches(ps)

    correct, weights = {}, {}
    for p in ps:
        correct[f"fixed_p{p}"] = (logits[p].argmax(-1) == y).numpy()
    ue = UniformEnsembleBaseline(cache)
    preds = []
    for i in range(0, N, args.ctrl_batch):
        cache.set_batch({p: logits[p][i:i + args.ctrl_batch] for p in ps})
        preds.append(ue.step(torch.empty(min(args.ctrl_batch, N - i), 1))["logits"].argmax(-1))
    correct["uniform_ensemble"] = (torch.cat(preds) == y).numpy()

    for name, ctrl in make_controllers(cache, hp["tau"], hp["ema_momentum"]).items():
        pred, w = run_controller(ctrl, cache, logits, args.ctrl_batch)
        correct[name] = (pred == y).numpy()
        weights[name] = {str(k): v for k, v in w.items()}

    t_tent = None
    if not args.no_tent:
        pred, t_tent = run_tent(model, x_u8, args.fixed_patch, hp["tent_lr"], args.ctrl_batch, device)
        correct["tent"] = (pred == y.cpu()).numpy()

    # per-sample oracle / complementarity
    bc = np.stack([correct[f"fixed_p{p}"] for p in ps])           # (G, N)
    fin, coa = ps.index(min(ps)), ps.index(max(ps))
    others = [i for i in range(len(ps)) if i != coa]
    rec_extra = {
        "oracle_acc": float(bc.any(0).mean()),
        "all_agree_acc": float(bc.all(0).mean()),
        "only_coarsest_correct": float((bc[coa] & ~bc[others].any(0)).mean()),
        "only_finest_correct": float((bc[fin] & ~bc[[i for i in range(len(ps)) if i != fin]].any(0)).mean()),
    }
    rec = {
        "n": int(N),
        "acc": {m: float(v.mean()) for m, v in correct.items()},
        **rec_extra,
        "seconds": {"branch_forward": {str(p): tbranch[p] for p in ps}, "tent": t_tent},
        "mean_weights": weights,
        "hparams": hp,
    }
    return rec, correct


# ----------------------------------------------------------------------------- modes
def resolve_hparams(args):
    hp = {"tent_lr": 1e-3, "tau": 1.0, "ema_momentum": 0.9}
    if args.hparams:
        hp.update({k: v for k, v in json.load(open(args.hparams)).items() if k in hp})
    for k, a in [("tent_lr", args.tent_lr), ("tau", args.tau), ("ema_momentum", args.ema_momentum)]:
        if a is not None:
            hp[k] = a
    return hp


def sanity(args, model, size, device):
    print("\n=== SANITY CHECK: clean CIFAR-100 test set through the CIFAR-100-C pre-processing path ===")
    ds = torchvision.datasets.CIFAR100(args.data_root, train=False, download=True)
    x = prep_uint8(ds.data, size, args.workers)
    y = torch.tensor(ds.targets)
    ps = list(model.patch_sizes)
    logits, _ = cache_logits(model, x, ps, args.fwd_batch, device)
    accs = {p: float((logits[p].argmax(-1) == y).float().mean()) * 100 for p in ps}
    print("clean accuracy per branch (%):", {p: round(a, 2) for p, a in accs.items()})
    print("expected (EMA 'best' checkpoint of the final run): patch8 ~65.2, patch16 ~62.4, patch32 ~54.3")
    lab = os.path.join(args.c100c_root, "labels.npy")
    if os.path.exists(lab):
        same = np.array_equal(np.load(lab)[:10000], np.array(ds.targets))
        print("CIFAR-100-C labels.npy == CIFAR-100 test labels (first 10,000):", same)
        if not same:
            print("WARNING: label order differs from the torchvision test set!")
    else:
        print(f"(labels.npy not found under {args.c100c_root}; label-order check skipped)")


def bench(args, model, size, device):
    """Cost benchmark at a CONSISTENT batch size (32): per-image time of Fixed, 3-branch forward and Tent."""
    corr = expand_corruptions(args.corruptions)[0]
    x, y = load_condition(args.c100c_root, corr, args.severities[0], size, min(args.limit or 2048, 2048), args.workers)
    bs, ps = args.ctrl_batch, list(model.patch_sizes)
    hp = resolve_hparams(args)

    def timeit(fn, warm=3):
        for i in range(warm):
            fn(i)
        sync(device); t0 = time.time(); n = 0
        for i in range(0, x.size(0), bs):
            fn(i); n += min(bs, x.size(0) - i)
        sync(device)
        return (time.time() - t0) / n * 1000.0   # ms / image

    @torch.no_grad()
    def fwd(i, plist):
        xb = x[i:i + bs].to(device).float().div_(255.0)
        for p in plist:
            model.forward_one_granularity(xb, p)

    res = {"batch_size": bs, "condition": f"{corr}_s{args.severities[0]}", "ms_per_image": {}}
    for p in ps:
        res["ms_per_image"][f"forward_p{p}"] = timeit(lambda i, p=p: fwd(i, [p]))
    res["ms_per_image"]["forward_3_branches"] = timeit(lambda i: fwd(i, ps))
    m = copy.deepcopy(model); tent = TentBaseline(m, args.fixed_patch, lr=hp["tent_lr"])
    res["ms_per_image"]["tent_step"] = timeit(lambda i: tent.step(x[i:i + bs].to(device).float().div_(255.0)))
    base = res["ms_per_image"][f"forward_p{args.fixed_patch}"]
    res["ratio_to_fixed"] = {k: v / base for k, v in res["ms_per_image"].items()}
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(args.out_dir, "cost_bench.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


def tune(args, model, size, device):
    taus, emas = [0.25, 0.5, 1.0, 2.0, 4.0], [0.0, 0.5, 0.9, 0.99]
    lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    conds = [(c, s) for c in VAL3 for s in args.tune_severities]
    miss = check_files(args.c100c_root, VAL3)
    if miss:
        sys.exit(f"Missing CIFAR-100-C files for tuning: {miss}")
    ps = list(model.patch_sizes)
    cache = CachedBranches(ps)
    tent_acc = {lr: [] for lr in lrs}
    ctrl_acc = {(t, e): [] for t in taus for e in emas}
    ref = {"fixed_p16": [], "uniform_ensemble": []}
    t_start = time.time()
    for k, (c, s) in enumerate(conds, 1):
        x, y = load_condition(args.c100c_root, c, s, size, args.limit, args.workers)
        logits, _ = cache_logits(model, x, ps, args.fwd_batch, device)
        ref["fixed_p16"].append(float((logits[args.fixed_patch].argmax(-1) == y).float().mean()) * 100)
        ue = torch.stack([logits[p] for p in ps]).mean(0)
        ref["uniform_ensemble"].append(float((ue.argmax(-1) == y).float().mean()) * 100)
        for (t, e) in ctrl_acc:
            ctrl = BatchLevelGranularityController(cache, ControllerConfig(mode="soft", temperature=t, ema_momentum=e, use_ema=True))
            pred, _ = run_controller(ctrl, cache, logits, args.ctrl_batch)
            ctrl_acc[(t, e)].append(float((pred == y).float().mean()) * 100)
        if not args.no_tent:
            for lr in lrs:
                pred, _ = run_tent(model, x, args.fixed_patch, lr, args.ctrl_batch, device)
                tent_acc[lr].append(float((pred == y.cpu()).float().mean()) * 100)
        print(f"  tuned on {c} s{s}  ({k}/{len(conds)}, {time.time() - t_start:.0f}s)")

    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
    print("\nValidation corruptions:", VAL3, "severities", args.tune_severities)
    print(f"reference: Fixed(p16) {mean(ref['fixed_p16']):.2f} | Uniform Ens. {mean(ref['uniform_ensemble']):.2f}")
    print("\nTTAT-batch (soft): mean validation accuracy, rows = tau, cols = EMA momentum")
    print("tau\\ema " + " ".join(f"{e:>7}" for e in emas))
    for t in taus:
        print(f"{t:>7} " + " ".join(f"{mean(ctrl_acc[(t, e)]):7.2f}" for e in emas))
    best_c = max(ctrl_acc, key=lambda k: mean(ctrl_acc[k]))
    out = {"tau": best_c[0], "ema_momentum": best_c[1],
           "ttat_batch_val_acc": mean(ctrl_acc[best_c]), "default_ttat_batch_val_acc": mean(ctrl_acc[(1.0, 0.9)]),
           "val_corruptions": VAL3, "val_severities": args.tune_severities,
           "ref_fixed_p16": mean(ref["fixed_p16"]), "ref_uniform_ensemble": mean(ref["uniform_ensemble"])}
    if not args.no_tent:
        print("\nTent: mean validation accuracy per learning rate")
        for lr in lrs:
            print(f"  lr={lr:<8g} {mean(tent_acc[lr]):.2f}")
        best_lr = max(lrs, key=lambda l: mean(tent_acc[l]))
        out.update({"tent_lr": best_lr, "tent_val_acc": mean(tent_acc[best_lr])})
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "tuned_hparams.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nSelected: {json.dumps({k: out[k] for k in ('tau', 'ema_momentum') + (('tent_lr',) if 'tent_lr' in out else ())})}")
    print(f"Saved {path}  (pass it to the main run with --hparams)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--c100c-root", default="/content/data/CIFAR-100-C")
    ap.add_argument("--data-root", default="./data", help="torchvision CIFAR-100 root (used by --sanity)")
    ap.add_argument("--out-dir", default="./c100c_results")
    ap.add_argument("--corruptions", nargs="+", default=["standard15"],
                    help="names and/or presets: standard15, our5, val3, all19")
    ap.add_argument("--severities", nargs="+", type=int, default=[5])
    ap.add_argument("--limit", type=int, default=0, help="use only the first N images of each condition (smoke test)")
    ap.add_argument("--fwd-batch", type=int, default=250, help="batch size for caching branch logits")
    ap.add_argument("--ctrl-batch", type=int, default=32, help="test-time batch size seen by controllers and Tent")
    ap.add_argument("--fixed-patch", type=int, default=16)
    ap.add_argument("--tent-lr", type=float, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--ema-momentum", type=float, default=None)
    ap.add_argument("--hparams", default=None, help="json from --tune")
    ap.add_argument("--no-tent", action="store_true")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--check-files", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-severities", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.limit > 0 and not args.sanity:
        args.out_dir = args.out_dir.rstrip("/") + f"_limit{args.limit}"
        print(f"[smoke test] --limit {args.limit}: results go to {args.out_dir} (never mix with real results)")
    device = args.device
    corruptions = expand_corruptions(args.corruptions)

    if args.check_files:
        miss = check_files(args.c100c_root, sorted(set(corruptions + VAL3)))
        print("All required CIFAR-100-C files present." if not miss else f"MISSING: {miss}")
        sys.exit(0 if not miss else 1)

    model, targs = load_backbone(args.checkpoint, device)
    size = targs["img_size"]

    if args.sanity:
        return sanity(args, model, size, device)
    if args.bench:
        return bench(args, model, size, device)
    if args.tune:
        return tune(args, model, size, device)

    miss = check_files(args.c100c_root, corruptions)
    if miss:
        sys.exit(f"Missing CIFAR-100-C files under {args.c100c_root}: {miss}")
    hp = resolve_hparams(args)
    print("hyper-parameters:", hp)
    os.makedirs(args.out_dir, exist_ok=True)

    todo = [(c, s) for c in corruptions for s in args.severities]
    t0, done_now = time.time(), 0
    for k, (c, s) in enumerate(todo, 1):
        stem = os.path.join(args.out_dir, f"{c}_s{s}")
        if os.path.exists(stem + ".json") and os.path.exists(stem + ".npz") and not args.overwrite:
            print(f"[{k}/{len(todo)}] {c} s{s}: already done, skipping")
            continue
        tc = time.time()
        x, y = load_condition(args.c100c_root, c, s, size, args.limit, args.workers)
        rec, correct = evaluate_condition(model, x, y, hp, args, device)
        rec.update({"corruption": c, "severity": s})
        np.savez_compressed(stem + ".npz", **correct)
        json.dump(rec, open(stem + ".json", "w"), indent=1)
        done_now += 1
        a = rec["acc"]
        eta = (time.time() - t0) / done_now * (len(todo) - k)
        fmt = lambda m: f"{a[m] * 100:5.2f}" if m in a else "  n/a"
        print(f"[{k}/{len(todo)}] {c:>17} s{s}: fixed16 {fmt('fixed_p16')} | ens {fmt('uniform_ensemble')} | "
              f"tent {fmt('tent')} | batch {fmt('ttat_batch_soft')} | samp-raw {fmt('ttat_sample_raw_soft')} | "
              f"samp-cal {fmt('ttat_sample_cal_soft')} | oracle {rec['oracle_acc'] * 100:5.2f} "
              f"({time.time() - tc:.0f}s, ETA {eta / 60:.0f} min)")
    print(f"\nDone. Results in {args.out_dir}. Next: python summarize_c100c.py --dir {args.out_dir}")


if __name__ == "__main__":
    main()
