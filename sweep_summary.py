"""
Summarise a lambda sweep of one learned-graph experiment (run from the repository root):

    python sweep_summary.py --exp 3d_glm_learn_geom_diag
    python sweep_summary.py --exp 3d_glm_learn_loose --tag SmallPETScanner_mrd2 --seed 1

Reads outputs/LPD/<tag>/<exp>_s<seed>_l1<lambda>/*_metrics.pkl and prints, per lambda:
  - final and best validation loss, and the change vs lambda = 0
  - final validation PSNR
  - how many edge types are "off" (weight < --off x initial weight) in each LPD iteration
and then the learned weights / initial weight per edge type for every lambda (iteration 0..2).
"""
import argparse
import glob
import os
import pickle
import re


def load_runs(tag, exp, seed):
    runs = {}
    for d in glob.glob(f"outputs/LPD/{tag}/{exp}_s{seed}_l1*"):
        m = re.search(r"_l1([^_/]+)$", d)
        files = sorted(glob.glob(os.path.join(d, "*_metrics.pkl")))
        if not m or not files:
            continue
        with open(files[-1], "rb") as f:
            runs[float(m.group(1))] = pickle.load(f)
    return dict(sorted(runs.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True)
    p.add_argument("--tag", default="SmallPETScanner_mrd2")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--off", type=float, default=0.1, help="weight / initial below this counts as off")
    args = p.parse_args()

    runs = load_runs(args.tag, args.exp, args.seed)
    if not runs:
        raise SystemExit(f"no finished runs in outputs/LPD/{args.tag}/{args.exp}_s{args.seed}_l1*")

    ref = runs.get(0.0)
    ref_val = ref["history"]["val_loss"][-1] if ref else None
    print(f"{args.exp} ({args.tag}, seed {args.seed}); 'off' = weight < {args.off:g} x initial\n")
    print(f"{'lambda':>8} | {'final val':>10} {'vs l=0':>7} {'best val':>10} {'PSNR':>6} | types off per iteration")
    print("-" * 78)
    for lam, r in runs.items():
        h = r["history"]
        val = h["val_loss"][-1]
        rel = f"{100 * (val / ref_val - 1):+6.1f}%" if ref_val else "   n/a"
        off = [sum(w / w0 < args.off for w in t.values())
               for t, w0 in zip(r.get("edge_weights", []), r.get("edge_init", []))]
        n = len(r["edge_weights"][0]) if r.get("edge_weights") else 0
        print(f"{lam:>8g} | {val:>10.3e} {rel:>7} {r['best_val_loss']:>10.3e} {h['val_psnr'][-1]:>6.2f} | "
              + "  ".join(f"{o}/{n}" for o in off))

    print("\nLearned weight / initial weight (iterations 0 / 1 / 2)")
    lams = list(runs)
    first = next(r for r in runs.values() if r.get("edge_weights"))
    keys = list(first["edge_weights"][0])
    print(f"{'edge type':>18} | " + " | ".join(f"{'l=' + format(l, 'g'):>17}" for l in lams))
    for k in keys:
        cells = []
        for l in lams:
            r = runs[l]
            if not r.get("edge_init"):
                cells.append(f"{'n/a':>17}")
                continue
            vals = [t[k] / w0 for t, w0 in zip(r["edge_weights"], r["edge_init"])]
            cells.append(" ".join(f"{v:>5.2f}" for v in vals))
        print(f"{str(k):>18} | " + " | ".join(cells))


if __name__ == "__main__":
    main()