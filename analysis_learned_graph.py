"""
Analyse one finished learned-graph run (run from the repository root, CPU is fine):

    python analyze_learned_graph.py outputs/LPD/SmallPETScanner_mrd2/3d_glm_learn_geom_diag_s1_elr20_l10
    python analyze_learned_graph.py <run folder> --baselines 3d_glm_shift 3d_unet3d --baseline_seed 1

Writes <run folder>/analysis/:
  summary.txt          performance vs baselines, and one row per edge type:
                       learned weight / initial weight per LPD iteration, edges per node,
                       share of each node's aggregated signal, and the measured coupling
  angular.png          learned weight vs angular offset (views apart), per LPD iteration
  vs_coupling.png      plane / diagonal edge types: learned weight vs measured coupling Cn,
                       with the rank correlation (Spearman) per iteration
  evolution.png        learned weights over training (are they converged?)
  training_curves.png  validation loss and PSNR vs epoch, against the baselines

Share of the signal: GLM averages a node with its neighbours (GCN normalisation). With
learned weight w_t and c_t type-t edges per node, type t contributes
    share_t = w_t c_t / (1 + sum_s w_s c_s)
of a node's aggregated signal (the 1 is the self-loop). Unlike the raw weight this accounts
for how many edges a type has, so it says how much the network actually relies on it.
"""
import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np

sys.path.append(os.getcwd())


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_metrics(folder):
    files = sorted(glob.glob(os.path.join(folder, "*_metrics.pkl")))
    if not files:
        return None
    with open(files[-1], "rb") as f:
        return pickle.load(f)


def scanner_from_tag(tag, device):
    from utils.scanners import MiniPETScanner, MiniPETSlabScanner, SmallPETScanner, MicroPETScanner
    name, mrd = tag.rsplit("_mrd", 1)
    if name == "SmallPETScanner":
        return SmallPETScanner(device, int(mrd))
    if name == "MiniPETScanner":
        return MiniPETScanner(device)
    if name == "MicroPETScanner":
        return MicroPETScanner(device)
    m = re.fullmatch(r"MiniPETSlabScanner(\d+)", name)
    if m:
        return MiniPETSlabScanner(device, num_rings=int(m.group(1)))
    raise ValueError(f"unknown scanner tag {tag!r}")


def rebuild_geometry(scan, exp):
    """Rebuild the run's learned graph (as lpd_training.build_duals) and measure, per edge
    type, the number of edges per node and the mean coupling Cn of its plane pairs."""
    from utils.plane_coupling import (diag_candidates, diag_coupling, load_or_compute,
                                      plane_candidates, sym_class, window_matrices)
    from utils.sino_graph import build_learned_graph

    kind = exp["learn_graph"]
    pairs, _ = plane_candidates(scan, kind, max_dz_pitch=exp["plane_dz_pitch"],
                                threshold=exp["plane_threshold"], min_frac=exp["plane_min_frac"])
    diag_pairs = None
    if exp.get("diag_views", 0) > 0:
        diag_pairs, _ = diag_candidates(scan, kind, exp["diag_views"], max_dz_pitch=exp["plane_dz_pitch"],
                                        threshold=exp["plane_threshold"], min_frac=exp["plane_min_frac"])
    long_range, kinds = [], tuple(exp.get("long_range_kinds", ("K", "plain")))
    if exp.get("long_range_deg"):
        V = scan.proj.out_shape[1]
        for k in sorted({int(round(d / 180 * V)) for d in exp["long_range_deg"]}):
            long_range.append((k, window_matrices(scan, k) if "K" in kinds else None))
    g = build_learned_graph(scan, exp["angular_range"], pairs, diag_pairs=diag_pairs,
                            long_range=long_range, long_range_kinds=kinds)
    et = np.asarray(g.edge_type.cpu())
    per_node = {k: float((et == t).sum()) / g.num_nodes for t, k in enumerate(g.type_keys)}

    # mean coupling of the plane pairs actually in the graph, per edge type
    pc = load_or_compute(scan, None, max_dz_pitch=exp["plane_dz_pitch"])
    a, b, P = pc["a"], pc["b"], len(pc["a"])
    vals = {}
    for p in range(P):
        for q in range(P):
            if pairs[p, q]:
                m = pc["hits"][p] & pc["hits"][q]
                vals.setdefault(("plane",) + sym_class(int(a[q] - a[p]), int(b[q] - b[p])), []).append(pc["Cn"][p, q][m])
    if diag_pairs is not None:
        dc = diag_coupling(scan, len(diag_pairs))
        for k, dp in enumerate(diag_pairs, start=1):
            for p in range(P):
                for q in range(P):
                    if dp[p, q]:
                        m = dc["hits"][0][p] & dc["hits"][k][q]
                        vals.setdefault(("diag", k) + sym_class(int(a[q] - a[p]), int(b[q] - b[p])),
                                        []).append(dc["Cn"][k - 1, p, q][m])
    coupling = {k: float(np.concatenate(v).mean()) for k, v in vals.items()}
    return per_node, coupling


# --------------------------------------------------------------------------- #
# Numbers
# --------------------------------------------------------------------------- #
def spearman(x, y):
    """Rank correlation (no ties correction)."""
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def shares(table, per_node):
    """Share of a node's aggregated signal per edge type (+ 'self')."""
    contrib = {k: w * per_node[k] for k, w in table.items()}
    total = 1.0 + sum(contrib.values())
    out = {k: c / total for k, c in contrib.items()}
    out["self"] = 1.0 / total
    return out


def perf_row(name, m):
    h = m["history"]
    i = int(np.argmin(h["val_loss"]))
    sl = h["sl_loss"][-1][1] if h.get("sl_loss") else float("nan")
    return (f"{name:<32} {h['val_loss'][-1]:>10.3e} {m['best_val_loss']:>10.3e} "
            f"{h['val_psnr'][-1]:>7.2f} {h['val_psnr'][i]:>7.2f} {h['val_ssim'][-1]:>6.3f} {sl:>9.2e}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="run folder, e.g. outputs/LPD/SmallPETScanner_mrd2/3d_glm_learn_geom_diag_s1_elr20_l10")
    p.add_argument("--baselines", nargs="*", default=["3d_glm_shift", "3d_unet3d"],
                   help="experiment names to compare with (same scanner and seed)")
    p.add_argument("--baseline_seed", default=None, help="seed of the baseline runs (default: same as this run)")
    p.add_argument("--no_geometry", action="store_true", help="skip edge counts and coupling (no projector)")
    args = p.parse_args()

    run = args.run.rstrip("/")
    m = load_metrics(run)
    if m is None or not m.get("edge_weights"):
        raise SystemExit(f"no finished learned-graph metrics in {run}")
    exp, tables, inits = m["experiment"], m["edge_weights"], m["edge_init"]
    tag = os.path.basename(os.path.dirname(run))
    seed = re.search(r"_s(\d+)", os.path.basename(run)).group(1)
    out = os.path.join(run, "analysis")
    os.makedirs(out, exist_ok=True)
    keys = list(tables[0])
    ratios = [{k: t[k] / w0 for k in keys} for t, w0 in zip(tables, inits)]
    n_it = len(tables)

    per_node = coupling = None
    if not args.no_geometry:
        import torch
        scan = scanner_from_tag(tag, torch.device("cpu"))
        per_node, coupling = rebuild_geometry(scan, exp)

    # ---- performance -------------------------------------------------------
    base = {}
    for b in args.baselines:
        bm = load_metrics(os.path.join(os.path.dirname(run), f"{b}_s{args.baseline_seed or seed}"))
        if bm is not None:
            base[b] = bm
    L = [f"Run: {run}", f"Experiment: {exp['name']} ({exp['learn_graph']}, views <= +-{exp['angular_range']}, "
         f"diag views {exp.get('diag_views', 0)}, edge_l1 {exp['edge_l1']:g})", "",
         "Performance (validation set, central slice; SL = Shepp-Logan loss at the last check)",
         f"{'':<32} {'final val':>10} {'best val':>10} {'PSNR':>7} {'bestP':>7} {'SSIM':>6} {'SL loss':>9}",
         perf_row(exp["name"], m)] + [perf_row(b, bm) for b, bm in base.items()]
    missing = [b for b in args.baselines if b not in base]
    if missing:
        L.append(f"(no finished runs found for {', '.join(missing)} in {os.path.dirname(run)} "
                 f"with seed {args.baseline_seed or seed}; see --baseline_seed)")

    # ---- edge types --------------------------------------------------------
    sh = [shares(t, per_node) for t in tables] if per_node else None
    L += ["", "Edge types: weight / initial weight per LPD iteration"
          + ("; edges per node; share of the aggregated signal per iteration; mean coupling Cn" if per_node else ""),
          f"{'edge type':>18} | " + " ".join(f"{'w it' + str(i):>6}" for i in range(n_it))
          + (f" | {'edges':>5} | " + " ".join(f"{'sh it' + str(i):>6}" for i in range(n_it)) + f" | {'Cn':>5}"
             if per_node else "")]
    for k in keys:
        row = f"{str(k):>18} | " + " ".join(f"{ratios[i][k]:>6.2f}" for i in range(n_it))
        if per_node:
            cn = coupling.get(k)                      # None for angular types (no plane pair)
            row += (f" | {per_node[k]:>5.1f} | " + " ".join(f"{100 * sh[i][k]:>5.1f}%" for i in range(n_it))
                    + (f" | {cn:>5.3f}" if cn is not None else " |     -"))
        L.append(row)
    if per_node:
        L.append(f"{'self-loop':>18} | " + " ".join(f"{'':>6}" for _ in range(n_it)) + f" | {1.0:>5.1f} | "
                 + " ".join(f"{100 * sh[i]['self']:>5.1f}%" for i in range(n_it)) + " |")
        groups = {"view": "angular", "plane": "plane (same view)", "diag": "diagonal",
                  "view_K": "long-range, K-mapped", "view_far": "long-range, bin-to-bin"}
        L += ["", "Share of the aggregated signal by family (iterations " + " / ".join(map(str, range(n_it))) + ")"]
        for fam, name in groups.items():
            fam_keys = [k for k in keys if k[0] == fam]
            if fam_keys:
                L.append(f"  {name:<20} " + " / ".join(f"{100 * sum(sh[i][k] for k in fam_keys):5.1f}%"
                                                     for i in range(n_it)))
        L.append(f"  {'self':<20} " + " / ".join(f"{100 * sh[i]['self']:5.1f}%" for i in range(n_it)))

        far = sorted({k[1] for k in keys if k[0] in ("view_K", "view_far")})
        if far:
            L += ["", "Long-range edges: K-mapped vs bin-to-bin share (iterations " + " / ".join(map(str, range(n_it))) + ")"]
            for k in far:
                kk, kp = ("view_K", k), ("view_far", k)
                cell = lambda key: " / ".join(f"{100 * sh[i][key]:5.1f}%" for i in range(n_it)) if key in keys else "n/a"
                L.append(f"  {k} views apart: K-mapped {cell(kk)}   bin-to-bin {cell(kp)}")

        cmp_keys = [k for k in keys if k in coupling]
        if len(cmp_keys) >= 3:
            L += ["", "Rank correlation of learned weight with coupling Cn (plane + diagonal types)"]
            for i in range(n_it):
                L.append(f"  iteration {i}: Spearman {spearman([coupling[k] for k in cmp_keys], [ratios[i][k] for k in cmp_keys]):+.2f}"
                         f" over {len(cmp_keys)} types")

    hist = m["history"].get("edge_weights", [])
    if len(hist) >= 3:
        (e1, t1), (e2, t2) = hist[-3], hist[-1]
        drift = max(abs(np.log(t2[i][k] / t1[i][k])) for i in range(n_it) for k in keys)
        L += ["", f"Convergence: largest change of any weight between epochs {e1 + 1} and {e2 + 1}: "
                  f"x{np.exp(drift):.2f}" + ("  (still moving)" if drift > np.log(1.1) else "  (settled)")]

    text = "\n".join(L)
    print(text)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text + "\n")

    # ---- figures -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    view_keys = sorted([k for k in keys if k[0] == "view"], key=lambda k: k[1])
    if view_keys:
        fig, ax = plt.subplots(figsize=(6, 4))
        for i in range(n_it):
            ax.plot([k[1] for k in view_keys], [ratios[i][k] for k in view_keys], "o-", label=f"iteration {i}")
        ax.axhline(1, color="grey", lw=0.8, ls="--")
        ax.set_xlabel("views apart (same plane)"); ax.set_ylabel("learned weight / initial")
        ax.set_title("Angular edges"); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(out, "angular.png"), dpi=200); plt.close(fig)

    if coupling:
        cmp_keys = [k for k in keys if k in coupling]
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for i in range(n_it):
            ax.scatter([coupling[k] for k in cmp_keys], [ratios[i][k] for k in cmp_keys], color=colours[i],
                       marker="o", label=f"iteration {i} (rho "
                       f"{spearman([coupling[k] for k in cmp_keys], [ratios[i][k] for k in cmp_keys]):+.2f})")
        for k in cmp_keys:
            ax.annotate(" ".join(map(str, k[1:])) if k[0] == "plane" else "d" + " ".join(map(str, k[1:])),
                        (coupling[k], ratios[0][k]), fontsize=6, alpha=0.7)
        ax.axhline(1, color="grey", lw=0.8, ls="--")
        ax.set_xlabel("measured coupling Cn (mean over the type's plane pairs)")
        ax.set_ylabel("learned weight / initial")
        ax.set_title("Plane (labels: da db) and diagonal (labels: d k da db) edge types")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, "vs_coupling.png"), dpi=200); plt.close(fig)

    if hist:
        fig, axes = plt.subplots(1, n_it, figsize=(5 * n_it, 4), sharey=True, squeeze=False)
        for i, ax in enumerate(axes[0]):
            for j, k in enumerate(keys):
                ax.plot([e + 1 for e, _ in hist], [t[i][k] / inits[i] for _, t in hist],
                        color=colours[j % len(colours)], alpha=0.8,
                        lw=2 if k[0] == "view_K" else 1,
                        ls={"view": "-", "plane": "--", "diag": ":", "view_K": "-.", "view_far": "-."}[k[0]])
            ax.set_yscale("log"); ax.set_title(f"iteration {i}"); ax.set_xlabel("epoch")
        axes[0][0].set_ylabel("weight / initial (solid: view, dashed: plane, dotted: diag,\n"
                              "dash-dot: long-range, thick = K-mapped)")
        fig.tight_layout(); fig.savefig(os.path.join(out, "evolution.png"), dpi=200); plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, mm in [(exp["name"], m)] + list(base.items()):
        h = mm["history"]
        ep = np.arange(1, len(h["val_loss"]) + 1)
        a1.plot(ep, h["val_loss"], label=name); a2.plot(ep, h["val_psnr"], label=name)
    a1.set_yscale("log"); a1.set_xlabel("epoch"); a1.set_ylabel("validation loss"); a1.legend(fontsize=8)
    a2.set_xlabel("epoch"); a2.set_ylabel("validation PSNR (dB)")
    lo = min(np.percentile(mm["history"]["val_psnr"], 10) for mm in [m] + list(base.values()))
    a2.set_ylim(bottom=lo)
    fig.tight_layout(); fig.savefig(os.path.join(out, "training_curves.png"), dpi=200); plt.close(fig)
    print(f"\nSaved summary and figures to {out}")


if __name__ == "__main__":
    main()