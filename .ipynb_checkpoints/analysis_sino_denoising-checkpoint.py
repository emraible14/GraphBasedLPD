"""
Summarise the sinogram-denoising runs (sino_denoising.py) for the thesis tables.
Run from the repository root:

    python analysis_sino_denoising.py                          # MicroPET, all runs
    python analysis_sino_denoising.py --scan MicroPET --seed 0 1
    python analysis_sino_denoising.py --root outputs/Denoiser --scan MiniPET

For every run folder outputs/Denoiser/<scanner tag>/<name>_s<seed>/ it reads the newest
*_metrics.pkl (written when a run finishes) and the training log, and reports:
    final train   training loss of the last epoch (mean over the epoch's batches)
    min train     lowest training loss of any epoch
    best val      lowest validation loss, and the epoch it was reached
    final val     validation loss of the last epoch
    peak memory   highest "peak ... GB" in the log (CUDA runs only)
    parameters    from the log
Runs without a metrics file (not finished, or stopped on a non-finite loss) are listed
separately.

Runs that differ only in the seed (<name>_s0, <name>_s1, ...) are then grouped per model:
mean and standard deviation over the seeds (sample std, n - 1; 0 for a single run) of the
final training loss, best and final validation loss and peak memory, with n = number of seeds.

Writes, next to the run folders:
    denoising_summary.csv    one row per run
    denoising_mean.csv       one row per model: n, mean and std of every quantity
    denoising_rows.tex       table rows per dual network,
                             "Graph & memory & train (mean +- std) & best val (mean +- std)",
                             lowest mean best-val loss per network in bold
The graph label is built from the run's settings (graph_mode / axial) and printed next to the
run name, so check it once against your experiment list; use --labels to override.
"""
import argparse
import csv
import glob
import os
import pickle
import re
import sys

import numpy as np

sys.path.append(os.getcwd())

GRAPH_ORDER = ["local", "local+shift", "local+interleave", "local+both", "shift", "interleave", "both"]
MODEL_NAMES = {"GLM": "SG-GLM", "GUNet": "SG-UNet"}
AXIAL_NAMES = {"shift": "shift", "interleave": "interleave", "inter": "interleave", "both": "both"}
STATS = ["final_train", "min_train", "best_val", "final_val", "peak_gb"]     # aggregated over seeds


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def newest(folder, pattern):
    files = sorted(glob.glob(os.path.join(folder, pattern)), key=os.path.getmtime)
    return files[-1] if files else None


def read_log(folder):
    """Peak memory (GB, max over epochs) and number of parameters from the run's log."""
    peak, params = None, None
    for path in glob.glob(os.path.join(folder, "*.log")):
        with open(path, errors="ignore") as f:
            for line in f:
                m = re.search(r"peak ([\d.]+) GB", line)
                if m:
                    peak = max(peak or 0.0, float(m.group(1)))
                m = re.search(r"number of parameters: ([\d,]+)", line)
                if m:
                    params = int(m.group(1).replace(",", ""))
    return peak, params


def graph_label(d, name):
    """'local', 'local+shift', ..., or a planar graph 'shift' / 'interleave' / 'both'.
    Uses the saved Denoiser settings; falls back to the run name."""
    mode = str(d.get("graph_mode", "")).lower()
    axial = AXIAL_NAMES.get(str(d.get("axial", "")).lower(), str(d.get("axial", "")))
    if mode == "local":
        return "local"
    if mode in ("axial", "local_axial", "local+axial"):
        return f"local+{axial}"
    if mode in ("planar", "axial_only", "plane", "planes", "no_local", "nolocal"):
        return axial
    # fall back to the name: e.g. glm_local_inter, gunet_shift_only, glm_planar_both
    n = name.lower()
    ax = next((AXIAL_NAMES[k] for k in ("both", "inter", "interleave", "shift") if k in n), None)
    if ax is None:
        return "local" if "local" in n else name
    planar = any(k in n for k in ("planar", "only", "nolocal", "no_local"))
    return ax if planar else f"local+{ax}"


def read_run(folder, labels):
    name = os.path.basename(folder.rstrip("/"))
    m = re.fullmatch(r"(.+)_s(\d+)", name)
    exp, seed = (m.group(1), int(m.group(2))) if m else (name, None)
    peak, params = read_log(folder)
    pk = newest(folder, "*_metrics.pkl")
    row = dict(run=name, exp=exp, seed=seed, peak_gb=peak, params=params, finished=pk is not None)
    if pk is None:
        return row
    with open(pk, "rb") as f:
        res = pickle.load(f)
    d = res.get("denoiser", {}) or {}
    h = res["history"]
    tr, va = np.asarray(h["train_loss"], float), np.asarray(h["val_loss"], float)
    best = int(np.nanargmin(va))
    row.update(model=d.get("model", "?"), graph_mode=d.get("graph_mode", ""), axial=d.get("axial", ""),
               graph=labels.get(exp) or graph_label(d, exp), epochs=len(tr),
               final_train=float(tr[-1]), min_train=float(np.nanmin(tr)),
               best_val=float(res.get("best_val_loss", va[best])), best_epoch=best + 1,
               final_val=float(va[-1]))
    return row


# --------------------------------------------------------------------------- #
# Aggregation over seeds
# --------------------------------------------------------------------------- #
def aggregate(rows):
    """Group finished runs that differ only in the seed (same experiment name) -> one row per
    model with n, <stat>_mean and <stat>_std (sample std over seeds; 0 for a single run)."""
    groups = {}
    for r in rows:
        groups.setdefault(r["exp"], []).append(r)
    out = []
    for exp, rs in groups.items():
        g = dict(exp=exp, model=rs[0]["model"], graph=rs[0]["graph"], n=len(rs),
                 seeds=" ".join(str(r["seed"]) for r in rs), params=rs[0]["params"],
                 epochs=" ".join(sorted({str(r["epochs"]) for r in rs})))
        for k in STATS:
            v = np.array([r[k] for r in rs if r.get(k) is not None], float)
            g[k + "_mean"] = float(v.mean()) if v.size else None
            g[k + "_std"] = float(v.std(ddof=1)) if v.size > 1 else (0.0 if v.size else None)
        if len({r["params"] for r in rs}) > 1:
            print(f"  WARNING: {exp}: parameter counts differ between seeds "
                  f"({', '.join(str(r['params']) for r in rs)}); the runs may use different settings")
        out.append(g)
    return sorted(out, key=lambda g: sort_key(dict(g, seed=0)))


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def sort_key(r):
    model_rank = list(MODEL_NAMES).index(r["model"]) if r.get("model") in MODEL_NAMES else 9
    g = r.get("graph", "")
    return model_rank, GRAPH_ORDER.index(g) if g in GRAPH_ORDER else 99, g, r["seed"] or 0


def fmt(x, spec):
    return "-" if x is None else format(x, spec)


def pm(mean, std, n, spec=".3e", std_spec=".1e"):
    """'mean +- std' for the console; just the mean for a single run."""
    if mean is None:
        return "-"
    return f"{mean:{spec}}" if n < 2 else f"{mean:{spec}} ± {std:{std_spec}}"


def tex_pm(mean, std, n, spec=".3e", std_spec=".1e"):
    """Cell in the style of the other thesis tables: 1.090e-01 $\\pm$ 3.1e-03 (no +- for n = 1)."""
    if mean is None:
        return "--"
    return f"{mean:{spec}}" if n < 2 else f"{mean:{spec}} $\\pm$ {std:{std_spec}}"


def latex_rows(groups):
    """Rows per dual network for the thesis tables; lowest mean best-val loss in bold."""
    out = []
    for model in sorted({g["model"] for g in groups}, key=lambda m: list(MODEL_NAMES).index(m)
                        if m in MODEL_NAMES else 9):
        gs = [g for g in groups if g["model"] == model]
        best = min(g["best_val_mean"] for g in gs)
        ns = sorted({g["n"] for g in gs})
        out.append(f"% {MODEL_NAMES.get(model, model)}: Graph & Peak training memory & Training loss (final epoch) "
                   f"& Validation loss (best); mean +- std over seeds, n = {', '.join(map(str, ns))}")
        planar_started = False
        for g in gs:
            if not g["graph"].startswith("local") and not planar_started:
                out.append("\\midrule")
                planar_started = True
            val = tex_pm(g["best_val_mean"], g["best_val_std"], g["n"])
            if g["best_val_mean"] == best:
                val = f"\\textbf{{{val}}}"
            mem = f"{g['peak_gb_mean']:.2f} GB" if g["peak_gb_mean"] is not None else "--"
            train = tex_pm(g["final_train_mean"], g["final_train_std"], g["n"])
            out.append(f"{g['graph']} & {mem} & {train} & {val} \\\\" + (f"   % n = {g['n']}" if len(ns) > 1 else ""))
        out.append("")
    return "\n".join(out)


def print_runs(done, missing):
    head = (f"{'run':<26} {'model':<6} {'graph':<17} {'(mode / axial)':<20} {'ep':>4} {'final train':>11} "
            f"{'min train':>10} {'best val':>10} {'@ep':>4} {'final val':>10} {'peak':>8} {'params':>10}")
    print(head)
    print("-" * len(head))
    last_model = None
    for r in done:
        if last_model is not None and r["model"] != last_model:
            print()
        last_model = r["model"]
        settings = "({} / {})".format(r["graph_mode"], r["axial"])
        mem = fmt(r["peak_gb"], ".2f") + " GB" if r["peak_gb"] else "-"
        print(f"{r['run']:<26} {r['model']:<6} {r['graph']:<17} {settings:<20} "
              f"{r['epochs']:>4} {r['final_train']:>11.3e} {r['min_train']:>10.3e} {r['best_val']:>10.3e} "
              f"{r['best_epoch']:>4} {r['final_val']:>10.3e} "
              f"{mem:>8} {fmt(r['params'], ','):>10}")
    if missing:
        print("\nno metrics file (not finished, or stopped on a non-finite loss): "
              + ", ".join(r["run"] for r in missing))


def print_groups(groups):
    head = (f"{'model':<6} {'graph':<17} {'n':>2} {'seeds':<10} {'final train':>22} {'best val':>22} "
            f"{'final val':>22} {'peak':>16}")
    print(head)
    print("-" * len(head))
    last_model = None
    for g in groups:
        if last_model is not None and g["model"] != last_model:
            print()
        last_model = g["model"]
        peak = (pm(g["peak_gb_mean"], g["peak_gb_std"], g["n"], ".2f", ".2f") + " GB"
                if g["peak_gb_mean"] is not None else "-")
        print(f"{g['model']:<6} {g['graph']:<17} {g['n']:>2} {g['seeds']:<10} "
              f"{pm(g['final_train_mean'], g['final_train_std'], g['n']):>22} "
              f"{pm(g['best_val_mean'], g['best_val_std'], g['n']):>22} "
              f"{pm(g['final_val_mean'], g['final_val_std'], g['n']):>22} {peak:>16}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/Denoiser")
    p.add_argument("--scan", default="MicroPET", help="scanner folder prefix, e.g. MicroPET -> MicroPETScanner_mrd2")
    p.add_argument("--seed", type=int, nargs="*", default=None, help="only these training seeds (default: all)")
    p.add_argument("--labels", nargs="*", default=[], metavar="RUN=LABEL",
                   help="override graph labels, e.g. glm_shift_only=shift (RUN = name without _s<seed>)")
    args = p.parse_args()
    labels = dict(x.split("=", 1) for x in args.labels)

    scan_dirs = sorted(d for d in glob.glob(os.path.join(args.root, args.scan + "*")) if os.path.isdir(d))
    if not scan_dirs:
        raise SystemExit(f"no folder {args.root}/{args.scan}* (available: "
                         f"{', '.join(sorted(os.listdir(args.root))) if os.path.isdir(args.root) else 'none'})")

    for scan_dir in scan_dirs:
        rows = [read_run(f, labels) for f in sorted(glob.glob(os.path.join(scan_dir, "*/")))]
        if args.seed is not None:
            rows = [r for r in rows if r["seed"] in args.seed]
        done = sorted([r for r in rows if r["finished"]], key=sort_key)
        missing = [r for r in rows if not r["finished"]]

        print(f"\n{scan_dir}: {len(done)} finished runs")
        print_runs(done, missing)
        if not done:
            continue

        groups = aggregate(done)
        print(f"\nPer model: mean ± std over seeds (sample std; single runs show the value only)")
        print_groups(groups)

        csv_path = os.path.join(scan_dir, "denoising_summary.csv")
        cols = ["run", "exp", "seed", "model", "graph", "graph_mode", "axial", "epochs", "final_train",
                "min_train", "best_val", "best_epoch", "final_val", "peak_gb", "params"]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(done)

        mean_path = os.path.join(scan_dir, "denoising_mean.csv")
        mcols = ["exp", "model", "graph", "n", "seeds", "epochs", "params"] + \
                [k + s for k in STATS for s in ("_mean", "_std")]
        with open(mean_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=mcols, extrasaction="ignore")
            w.writeheader()
            w.writerows(groups)

        tex = latex_rows(groups)
        tex_path = os.path.join(scan_dir, "denoising_rows.tex")
        with open(tex_path, "w") as f:
            f.write(tex)
        print(f"\nLaTeX rows ({tex_path}):\n\n{tex}")
        print(f"Saved {csv_path}, {mean_path}")


if __name__ == "__main__":
    main()