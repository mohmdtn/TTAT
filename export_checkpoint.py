"""Make a lightweight checkpoint (EMA weights + training arguments only) from a full training checkpoint, e.g. for sharing.
The full checkpoint also stores optimizer state and is several times larger.

    python export_checkpoint.py --in checkpoints/ttat_backbone_best.pt --out ttat_backbone_ema.pt

The result can be passed to --checkpoint of eval_cifar100c.py / eval_extra_baselines.py. By default the weights stay in float32,
which reproduces the reported numbers; --half stores float16 (about half the size, tiny numerical differences)."""
import argparse
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--half", action="store_true")
a = ap.parse_args()
ckpt = torch.load(a.inp, map_location="cpu")
state = ckpt["ema_state"] if "ema_state" in ckpt else ckpt["model_state"]
if a.half:
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
torch.save({"args": ckpt["args"], "epoch": ckpt.get("epoch"), "ema_state": state}, a.out)
print("saved", a.out)
