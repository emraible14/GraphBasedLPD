"""
Analyse one finished learned-graph run (run from the repository root, CPU is fine):

    python analysis_learned_graph.py outputs/LPD/MiniPETScanner_mrd0/3d_glm_learn_all_s100_elr20_l10
    python analysis_learned_graph.py <run folder> --baselines 3d_glm_shift 3d_unet3d --baseline_seed 1

Writes <run folder>/analysis/ (every figure as .png and .pdf):
  summary.txt          performance vs baselines, and one row per edge type:
                       learned weight / initial weight per LPD iteration, edges per node,
                       share of each node's aggregated signal, and the measured coupling
  edge_families        thesis figure: share of the aggregated signal per edge family, one
                       stacked bar per LPD iteration
  edge_shares          thesis figure: heat table, one row per edge type (angular by view offset,
                       long-range, plane pairs (da, db) ordered by coupling Cn, self-loop), one
                       column per LPD iteration, cells = share in %; Cn listed on the right
  angular              learned weight vs angular offset (views apart), per LPD iteration
  vs_coupling          plane / diagonal edge types: learned weight vs measured coupling Cn,
                       with the rank correlation (Spearman) per iteration
  evolution            learned weights over training (are they converged?)
  training_curves      validation loss and PSNR vs epoch, against the baselines

The training curves use analysis_lpd.style() (same colours / markers / labels as the LPD plots).
The edge figures use the same palette: iterations 0 / 1 / 2 = SG-GLM light / mid / dark orange;
angular = SG-GLM orange, plane = SG-UNet teal, diagonal = light teal, long-range = UNet
blue-violet (bin-to-bin lighter), self-loop = MLEM grey.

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
# Figures (same colours as analysis_lpd.py)
# --------------------------------------------------------------------------- #
def figures(out, keys, ratios, inits, sh, coupling, hist, runs, views_to_deg):
    """Imported here so the summary.txt part still works without matplotlib / analysis_lpd."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis_lpd import GRID, MODEL_LABELS, PALETTE, style
    try:
        from lpd_training import ALL_EXPERIMENTS
    except Exception:
        ALL_EXPERIMENTS = {}
    # Colours from the LPD analysis palette: iterations = SG-GLM light / mid / dark orange;
    # angular = SG-GLM orange, plane = SG-UNet teal, diagonal = light teal,
    # long-range = UNet blue-violet (bin-to-bin lighter), self-loop = MLEM grey.
    ITERATION_COLOURS = [PALETTE["sgglm_light"], PALETTE["sgglm_mid"], PALETTE["sgglm_dark"]]
    FAMILIES = [  # (key prefix, label, colour)
        ("view", "angular", PALETTE["sgglm_mid"]),
        ("plane", "plane", PALETTE["sgunet_mid"]),
        ("diag", "diagonal", PALETTE["sgunet_light"]),
        ("view_K", "long-range, K-mapped", PALETTE["unet"]),
        ("view_far", "long-range, bin-to-bin", "#c0c0fb"),          # UNet blue-violet at 40 % on white (as before)
        ("self", "self-loop", PALETTE["mlem"]),
    ]
    FAMILY_COLOUR = {f: c for f, _, c in FAMILIES}
    FAMILY_COLOUR["view_far"] = FAMILY_COLOUR["view_K"]          # one shade ramp for the long-range rows

    def heat_cmap(colour):
        """White -> family colour -> family colour darkened (same hue as in edge_families)."""
        rgb = np.array(matplotlib.colors.to_rgb(colour))
        return matplotlib.colors.LinearSegmentedColormap.from_list(
            colour, [(1, 1, 1), 0.35 * rgb + 0.65, rgb, 0.55 * rgb])
    MIN_SHARE = 0.05          # %, shares below this (they print as 0.0 %) are shown as empty cells
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8})


    def it_colour(i):
        return ITERATION_COLOURS[i] if i < len(ITERATION_COLOURS) else f"C{i}"


    def clean(ax, grid_axis="y"):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if grid_axis:
            ax.grid(True, axis=grid_axis, **GRID)
            ax.set_axisbelow(True)


    def label(name):
        return MODEL_LABELS.get(name, name)


    def save(fig, out, name):
        fig.savefig(os.path.join(out, name + ".png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
        plt.close(fig)


    def families_figure(sh, keys, out):
        """Share of the aggregated signal per edge family, one stacked bar per LPD iteration."""
        n_it = len(sh)
        fig, a = plt.subplots(figsize=(3.4, 2.9))
        x, bottom = np.arange(n_it), np.zeros(n_it)
        for fam, name, colour in FAMILIES:
            fk = ["self"] if fam == "self" else [k for k in keys if k[0] == fam]
            if not fk:
                continue
            v = np.array([100 * sum(sh[i][k] for k in fk) for i in range(n_it)])
            a.bar(x, v, bottom=bottom, color=colour, width=0.62, label=name, edgecolor="white", linewidth=0.6)
            bottom += v
        a.set_xticks(x, [f"iteration {i}" for i in range(n_it)])
        a.set_ylim(0, 100)
        a.set_ylabel("share of aggregated signal (%)")
        handles, labels = a.get_legend_handles_labels()
        a.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
                 handlelength=1.0)                                   # same top-to-bottom order as the bars
        clean(a)
        save(fig, out, "edge_families")


    def shares_figure(sh, keys, coupling, out, views_to_deg=None):
        """Heat table: one row per edge type (angular, long-range, plane / diagonal ordered by coupling),
        one column per LPD iteration; cells shaded by share (log scale) and labelled in %."""
        n_it = len(sh)
        coupling = coupling or {}
        deg = lambda f: f"{views_to_deg[f]:g}°" if views_to_deg and f in views_to_deg else f"{f} views"
        groups = []                                                   # (group name, [(row label, key, Cn)])
        vk = sorted([k for k in keys if k[0] == "view"], key=lambda k: k[1])
        if vk:
            groups.append(("angular", [(f"±{k[1]} view" + ("s" if k[1] > 1 else ""), k, None) for k in vk]))
        far = sorted({k[1] for k in keys if k[0] in ("view_K", "view_far")})
        lr = [(f"{deg(f)}, {'K-mapped' if kind == 'view_K' else 'bin-to-bin'}", (kind, f), None)
              for f in far for kind in ("view_K", "view_far") if (kind, f) in keys]
        if lr:
            groups.append(("long-\nrange", lr))
        for fam, name in (("plane", "plane"), ("diag", "diagonal")):
            fk = sorted([k for k in keys if k[0] == fam],
                        key=lambda k: (-coupling.get(k, 0), -sum(s[k] for s in sh)))
            if fk:
                fmt = (lambda k: f"(Δa, Δb) = ({k[1]}, {k[2]})") if fam == "plane" else \
                      (lambda k: f"{k[1]} views, ({k[2]}, {k[3]})")
                groups.append((name, [(fmt(k), k, coupling.get(k)) for k in fk]))
        groups.append(("", [("self-loop", "self", None)]))

        rows = [r for _, g in groups for r in g]
        vals = np.array([[100 * s.get(key, 0.0) for s in sh] for _, key, _ in rows])
        show_cn = any(cn is not None for _, _, cn in rows)
        h = 0.19 * len(rows) + 0.5
        fig, ax = plt.subplots(figsize=(3.3 if show_cn else 2.8, h))
        norm = matplotlib.colors.LogNorm(vmin=0.1, vmax=100)
        # each section shaded in its edge family's colour (as in edge_families)
        cmaps = [heat_cmap(FAMILY_COLOUR["self" if key == "self" else key[0]]) for _, key, _ in rows]
        img = np.ones((len(rows), n_it, 3))
        for r in range(len(rows)):
            for c in range(n_it):
                if vals[r, c] >= MIN_SHARE:
                    img[r, c] = cmaps[r](norm(vals[r, c]))[:3]
        ax.imshow(img, aspect="auto", interpolation="nearest")
        for r in range(len(rows)):
            for c in range(n_it):
                v = vals[r, c]
                txt = f"{v:.1f}" if v >= MIN_SHARE else "–"
                lum = img[r, c] @ np.array([0.299, 0.587, 0.114])     # white text on dark cells
                dark = v >= MIN_SHARE and lum < 0.5
                ax.text(c, r, txt, ha="center", va="center", fontsize=7, color="white" if dark else "#2a2a28")
        if show_cn:
            for r, (_, _, cn) in enumerate(rows):
                ax.text(n_it - 0.35, r, f"{cn:.3f}" if cn is not None else "", ha="left", va="center",
                        fontsize=7, color="#2a2a28", clip_on=False)
            ax.text(n_it - 0.35, -0.9, "$C_n$", ha="left", va="center", fontsize=8, clip_on=False)
        ax.set_yticks(range(len(rows)), [lab for lab, _, _ in rows], fontsize=7.5)
        ax.set_xticks(range(n_it), [f"it. {i}" for i in range(n_it)], fontsize=8)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        # group names just left of the widest row label; separators run under them
        fig.canvas.draw()
        to_pt = 72 / fig.dpi
        label_w = max(t.get_window_extent().width for t in ax.get_yticklabels()) * to_pt
        name_x = -(label_w + 14)                                     # points left of the cells
        ax_w = ax.get_window_extent().width * to_pt
        line_x0 = (name_x - 12) / ax_w                                # axes fraction
        r0 = 0
        for name, g in groups:
            if r0:
                ax.axhline(r0 - 0.5, color="#2a2a28", linewidth=0.8, xmin=line_x0, clip_on=False)
            if name:
                ax.annotate(name, xy=(0, r0 + (len(g) - 1) / 2), xycoords=("axes fraction", "data"),
                            xytext=(name_x, 0), textcoords="offset points", rotation=90, ha="center",
                            va="center", fontsize=8, fontweight="bold", linespacing=1.0)
            r0 += len(g)
        save(fig, out, "edge_shares")


    def angular_figure(ratios, keys, out):
        vk = sorted([k for k in keys if k[0] == "view"], key=lambda k: k[1])
        if not vk:
            return
        fig, ax = plt.subplots(figsize=(4.5, 3))
        for i, r in enumerate(ratios):
            ax.plot([k[1] for k in vk], [r[k] for k in vk], color=it_colour(i), marker="o", markersize=3.5,
                    linewidth=1.6, label=f"iteration {i}")
        ax.axhline(1, color=PALETTE["mlem"], lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_xlabel("view offset (±, same plane)")
        ax.set_ylabel("learned weight / initial")
        ax.legend(frameon=False)
        clean(ax)
        save(fig, out, "angular")


    def coupling_figure(ratios, keys, coupling, out, spearman):
        ck = [k for k in keys if k in coupling]
        if not ck:
            return
        fig, ax = plt.subplots(figsize=(5, 3.4))
        cn = [coupling[k] for k in ck]
        for i, r in enumerate(ratios):
            ax.scatter(cn, [r[k] for k in ck], color=it_colour(i), s=18, zorder=3,
                       label=f"iteration {i} ($\\rho$ = {spearman(cn, [r[k] for k in ck]):+.2f})")
        for k in ck:
            txt = ("Δ" + ",".join(map(str, k[1:]))) if k[0] == "plane" else ("d" + ",".join(map(str, k[1:])))
            ax.annotate(txt, (coupling[k], ratios[0][k]), fontsize=6.5, xytext=(3, 2), textcoords="offset points",
                        color=PALETTE["mlem"])
        ax.axhline(1, color=PALETTE["mlem"], lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_xlabel("coupling $C_n$ (mean over the type's plane pairs)")
        ax.set_ylabel("learned weight / initial")
        ax.legend(frameon=False)
        clean(ax, "both")
        save(fig, out, "vs_coupling")


    def evolution_figure(hist, keys, inits, out):
        """Family = colour (as in the summary figure); within a family, lighter = further apart."""
        if not hist:
            return
        n_it = len(inits)
        fig, axes = plt.subplots(1, n_it, figsize=(3.2 * n_it, 2.8), sharey=True, squeeze=False)
        epochs = [e + 1 for e, _ in hist]
        for i, ax in enumerate(axes[0]):
            for fam, name, colour in FAMILIES:
                fk = sorted([k for k in keys if k[0] == fam], key=lambda k: k[1:])
                for j, k in enumerate(fk):
                    ax.plot(epochs, [t[i][k] / inits[i] for _, t in hist], color=colour,
                            alpha=1 - 0.6 * j / max(1, len(fk) - 1) if len(fk) > 1 else 1.0,
                            linewidth=1.2, label=name if j == 0 else None)
            ax.set_yscale("log")
            ax.set_title(f"iteration {i}", loc="left")
            ax.set_xlabel("epoch")
            clean(ax)
        axes[0][0].set_ylabel("learned weight / initial")
        axes[0][-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
        save(fig, out, "evolution")


    def training_figure(runs, out, experiments=None):
        """runs: [(experiment name, metrics dict)]; experiments: {name: Experiment} for analysis_lpd's style()."""
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 2.9))
        for name, mm in runs:
            h = mm["history"]
            ep = np.arange(1, len(h["val_loss"]) + 1)
            st = dict(linewidth=1.6)
            if experiments and name in experiments:
                st = style(name, experiments[name], n_points=len(ep))
            a1.plot(ep, h["val_loss"], label=label(name), **st)
            a2.plot(ep, h["val_psnr"], label=label(name), **st)
        a1.set_yscale("log")
        a1.set_xlabel("epoch"); a1.set_ylabel("validation loss")
        a2.set_xlabel("epoch"); a2.set_ylabel("validation PSNR (dB)")
        a2.set_ylim(bottom=min(np.percentile(mm["history"]["val_psnr"], 10) for _, mm in runs))
        for ax in (a1, a2):
            clean(ax)
        a2.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
        save(fig, out, "training_curves")

    # ---- draw -------------------------------------------------------------
    if sh:
        families_figure(sh, keys, out)
        shares_figure(sh, keys, coupling, out, views_to_deg)
    angular_figure(ratios, keys, out)
    if coupling:
        coupling_figure(ratios, keys, coupling, out, spearman)
    evolution_figure(hist, keys, inits, out)
    training_figure(runs, out, ALL_EXPERIMENTS)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="run folder, e.g. outputs/LPD/MiniPETScanner_mrd0/3d_glm_learn_all_s100_elr20_l10")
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
    views_to_deg = None
    if not args.no_geometry:
        import torch
        scan = scanner_from_tag(tag, torch.device("cpu"))
        per_node, coupling = rebuild_geometry(scan, exp)
        V = scan.proj.out_shape[1]                     # views, for the degree labels of long-range edges
        views_to_deg = {int(round(d / 180 * V)): d for d in (exp.get("long_range_deg") or ())}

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
        groups = {"view": "angular", "plane": "plane", "diag": "diagonal",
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
    figures(out, keys, ratios, inits, sh, coupling, hist, [(exp["name"], m)] + list(base.items()), views_to_deg)
    print(f"\nSaved summary and figures to {out}")


if __name__ == "__main__":
    main()