"""
Find where the float16 forward pass overflows.

Loads a checkpoint (e.g. resume.pt of the failing run), runs one training batch through the
model under the same float16 autocast as training, and records the largest |value| that every
module outputs. Prints the first module whose output is inf/NaN and the modules closest to the
float16 limit (65504).

Usage (from the project root):
    python find_overflow.py --ckpt outputs/LPD/MiniPETSlabScanner12_mrd0/2d_gunet_local_s100/resume.pt \
                            --exp 2d_gunet_local --slab_rings 12
"""
import argparse
import math
import os
import sys
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import array_api_compat.torch as xp
import torch
from loguru import logger

sys.path.append(os.getcwd())

from lpd_training import ALL_EXPERIMENTS, build_model
from utils.dataset import RandomEllipsoids
from utils.scanners import MiniPETScanner, MiniPETSlabScanner, SmallPETScanner

FP16_MAX = 65504.0

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="resume.pt or *_weights.pt of the run")
    p.add_argument("--exp", required=True, choices=list(ALL_EXPERIMENTS))
    p.add_argument("--scan", default="MiniPETSlab", choices=["SmallPET", "MiniPET", "MiniPETSlab"])
    p.add_argument("--slab_rings", type=int, default=12)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args()

    logger.remove(); logger.add(sys.stderr, level="WARNING")
    device = torch.device("cuda")
    scan = {"SmallPET": lambda: SmallPETScanner(device), "MiniPET": lambda: MiniPETScanner(device),
            "MiniPETSlab": lambda: MiniPETSlabScanner(device, num_rings=args.slab_rings)}[args.scan]()
    norm_value = float(scan.proj.norm(xp, str(device))) ** 2

    model = build_model(ALL_EXPERIMENTS[args.exp], scan, norm_value, device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(state)
    model.train()                                    # same mode as in training

    big_w = [(n, float(w.detach().abs().max())) for n, w in model.named_parameters()]
    big_w.sort(key=lambda t: -t[1])
    print("Largest weights:", ", ".join(f"{n} {v:.3g}" for n, v in big_w[:5]))

    ds = RandomEllipsoids(device, projector=scan.proj, n_imgs=args.batch, seed=args.seed)
    sino = torch.stack([ds[i][0] for i in range(args.batch)]).to(device).float().unsqueeze(1)
    print(f"Input sinogram max {float(sino.max()):.3g}")

    records = []                                     # (call order, module name, dtype, max |out|)

    def hook(name):
        def f(mod, inp, out):
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for o in outs:
                if torch.is_tensor(o) and o.is_floating_point():
                    records.append((len(records), name, str(o.dtype).replace("torch.", ""),
                                    float(o.detach().float().abs().max())))
        return f

    for name, mod in model.named_modules():
        if name:
            mod.register_forward_hook(hook(name))

    for label, amp in (("float32", False), ("float16 autocast", True)):
        records.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(sino)
        print(f"\n=== {label}: output max {float(out.float().abs().max()):.4g} "
              f"({'finite' if torch.isfinite(out).all() else 'NON-FINITE'})")
        bad = next((r for r in records if not math.isfinite(r[3])), None)
        if bad:
            print(f"FIRST non-finite output: #{bad[0]} {bad[1]} ({bad[2]})")
            before = [r for r in records if r[0] < bad[0]][-5:]
            for r in before:
                print(f"    before: #{r[0]} {r[1]:55s} {r[2]:8s} max {r[3]:.4g}")
        finite = [r for r in records if math.isfinite(r[3])]
        print(f"Largest finite module outputs (float16 limit {FP16_MAX:g}):")
        for r in sorted(finite, key=lambda r: -r[3])[:args.top]:
            flag = "  <-- near/over fp16 range" if r[3] > 0.25 * FP16_MAX else ""
            print(f"    #{r[0]:4d} {r[1]:55s} {r[2]:8s} max {r[3]:.4g}{flag}")