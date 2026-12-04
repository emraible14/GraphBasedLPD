"""
Analysis of the trained LPD experiments.

Parts (run all by default, or pick some with flags):
    --curves        MSE over training (train / validation / Shepp-Logan) from the log files:
                      loss_curves_per_experiment.png  one panel per model, identical axes
                      loss_curves_by_dataset.png      columns train / val / Shepp-Logan, all models
    --val_metrics   validation PSNR and SSIM over training, all models   -> val_psnr_ssim.png
    --noise_sweep   MSE / PSNR / SSIM on fixed test images at noise levels 0.1 ... 1.2 (+ MLEM),
                    for every scanner in --scans                  -> noise_sweep_<scanner>_<weights>.png/.csv
    --shapes        a few random-ellipsoid test phantoms (as in training) with Poisson noise
                    (--shapes_noise): rows = phantoms, columns = true image, MLEM and every
                    model's reconstruction                -> shapes_recon_<scanner>_<weights>_s<seed>.png
    --sl            Shepp-Logan phantom with Poisson noise: true / noisy sinogram, true image,
                    MLEM and every model's reconstruction   -> sl_recon_<scanner>_<weights>_s<seed>.png
    --xcat PATH     XCAT phantom prepared by prepare_xcat.py (an image on the evaluation scanner's
                    grid): projected, Poisson noise (--xcat_noise), MLEM and every model
                                                      -> xcat_recon_nu<noise>_<scanner>_<weights>_s<seed>.png
    --sparse        Shepp-Logan phantom from a small number of sampled LORs (low-count list-mode
                    data histogrammed to a sinogram), one figure per --num_lors
                                                      -> sl_sparse_<N>_<scanner>_<weights>_s<seed>.png

Seeds
    Run folders are named <experiment>_s<seed><suffix>, e.g. 3d_glm_shift_s1, 3d_glm_shift_s2.
    Folders that differ only in the seed are one model. Line plots (curves, validation metrics,
    noise sweep) show the mean over the seeds as a line and the range (min - max) over the
    seeds as a shaded band; legends show n = number of seeds. The reconstruction figures
    (--shapes, --sl, --sparse) are drawn once per seed. The printed summary and the CSV give
    the mean and standard deviation over the seeds.
    --seeds 1 2 restricts everything to those seeds (default: all seeds found).

Weights
    --weights final best (default: both). Every model-based result is computed for each kind,
    with the kind in the file names (..._final..., ..._best...) and a separate cache per kind.
    The log-based figures do not depend on the weights and are drawn once.

Models are always the ones trained on --train_scan (default SmallPET; MiniPETSlab uses
--slab_rings). Evaluating them on another scanner tests how they transfer to a different
geometry: the same weights are rebuilt with that scanner's projector, graph and hierarchy.

MLEM baseline (--mlem_iters)
    auto (default): for every test case, MLEM is run up to --mlem_max_iters iterations and the
    iteration count with the lowest error to the true image (--mlem_criterion: MSE, which also
    maximises PSNR, or SSIM) is used, so low-count and ν = 0.5 inputs each get their own count.
    Cases with several images (one noise level of the sweep, the random shapes) share one count:
    the one with the lowest mean error over their images. This is the best MLEM can do with the
    true image known (an oracle), i.e. a favourable baseline. A number (e.g. --mlem_iters 20) uses
    that fixed count everywhere; 0 disables MLEM. Error vs iteration and the chosen counts:
    mlem_iterations_<scanner>.png.

Data matches the training pipeline: phantoms in a PHANTOM_BOX_MM cube and an isotropic
BLUR_SIGMA_MM blur (lpd_training.py). Caches made with other data / MLEM settings are ignored.

Efficiency
    - each checkpoint is read from disk once and reused for every scanner
    - per scanner, the test data and MLEM are computed once for both weight kinds, and each
      model is built once and evaluated with every weight kind in one pass
    - computed results are cached in analysis/cache_<scanner>_<weights>.pkl and merged with
      new results (evaluating a new seed later keeps the old ones); --replot redraws the
      figures from the cache without loading any model

Usage (from the project root, next to lpd_training.py)
-----
    python analysis_lpd.py --train_scan MiniPET --scans MiniPET --batch 1
    python analysis_lpd.py --curves --val_metrics                 # log-based plots only (fast)
    python analysis_lpd.py --seeds 1 2 --weights best             # two seeds, best-val weights only
    python analysis_lpd.py --seed 100                             # only the runs of seed 100
    python analysis_lpd.py --sl --sparse --scans SmallPET
    python analysis_lpd.py --replot                               # redraw all figures from the cache
    python analysis_lpd.py --train_scan MiniPETSlab --slab_rings 12 --scans MiniPET --batch 1
"""
import argparse
import copy
from dataclasses import fields, replace
import csv
import gc
import glob
import os
import pickle
import re
import sys
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import array_api_compat.torch as xp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from loguru import logger
from matplotlib.gridspec import GridSpec
from torchmetrics.functional.image import structural_similarity_index_measure

sys.path.append(os.getcwd())

from lpd_training import ALL_EXPERIMENTS, BLUR_SIGMA_MM, PHANTOM_BOX_MM, build_model
from utils.dataset import RandomEllipsoids
from utils.scanners import get_scan
from utils.training_utils import blur_mm, central_direct_plane, get_shepp_logan_sino

SCANNERS = ["SmallPET", "MiniPET", "MiniPETSlab", "MicroPET"]
CACHE_VERSION = 4          # bump when the evaluation data changes; old caches are then ignored
METRICS = ("MSE", "PSNR", "SSIM")
WEIGHT_LABEL = {"final": "final weights", "best": "best-validation weights"}

# --------------------------------------------------------------------------- #
# Styling
#   Line plots have one row per primal (2D = UNet2D, 3D = UNet3D).
#   colour = dual network (PALETTE): UNet blue-violet; SG-UNet teal, SG-GLM orange. Within a
#   family the shade marks the graph: local+shift = light, local+interleave = dark (drawn on
#   top), local (2D row) = mid; the learned GLM = mid orange with diamond markers. local+both =
#   mid shade, dash-dot. All lines have the same width. The learned-graph
#   GLM is a deep red with a diamond marker; dashed = a variant within a family (GLM-64 wide,
#   control GUNet-local); hollow markers = runs with a pretrained first dual (_pre folders).
#   Mean over seeds = line, range over seeds = shaded band in the same colour.
#   Colours sharing a row are >= 27 CIELAB units apart (GLM interleave vs learned: also a
#   different marker).
#   MODEL_LABELS: names shown in legends, titles and summaries instead of the run names.
# --------------------------------------------------------------------------- #
MODEL_LABELS = {
    "2d_unet2d":        "UNet2D",
    "2d_glm_local":     "SG-GLM, local",
    "2d_gunet_local":   "SG-UNet, local",
    "3d_unet3d":        "UNet3D",
    "3d_glm_shift":     "SG-GLM, local+shift",
    "3d_glm_inter":     "SG-GLM, local+interleave",
    "3d_gunet_shift":   "SG-UNet, local+shift",
    "3d_gunet_inter":   "SG-UNet, local+interleave",
    "3d_glm_learn_all": "SG-GLM, learned",
}
# One palette for the plots and the LaTeX figures (same hex codes as \definecolor in the thesis):
#   UNet blue-violet; SG-UNet teal (light / dark); SG-GLM orange (light / mid / dark)
PALETTE = {"unet": "#6161f6",
           "sgunet_light": "#5fb3a8", "sgunet_mid": "#3a8f86", "sgunet_dark": "#1d6b63",
           "sgglm_light": "#e9b764", "sgglm_mid": "#d0702e", "sgglm_dark": "#7d2e14",
           "mlem": "#6b6a66"}
GRAPH_COLOURS = {"UNet":  {"2d": PALETTE["unet"], "3d": PALETTE["unet"]},
                 "GLM":   {"local": PALETTE["sgglm_mid"], "shift": PALETTE["sgglm_light"],
                           "interleave": PALETTE["sgglm_dark"], "both": PALETTE["sgglm_mid"]},
                 "GUNet": {"local": PALETTE["sgunet_mid"], "shift": PALETTE["sgunet_light"],
                           "interleave": PALETTE["sgunet_dark"], "both": PALETTE["sgunet_mid"]}}
FAMILY_MARKER = {"UNet": "^", "GLM": "o", "GUNet": "s"}
FAMILY_ORDER = ("UNet", "GLM", "GUNet")
GRAPH_ORDER = ("local", "shift", "both", "interleave", "learned")
LEARNED_COLOUR, LEARNED_MARKER = PALETTE["sgglm_mid"], "D"
HIGHLIGHT = "interleave"          # graph drawn on top of the others (its darker shade is in GRAPH_COLOURS)
BAND_ALPHA = 0.18
MLEM_STYLE = dict(color=PALETTE["mlem"], linestyle=":", linewidth=1.8, marker=None)
DATASET_STYLE = {"train": dict(color="#0b0b0b", linestyle="-", label="train"),
                 "val": dict(color="#52514e", linestyle="--", label="validation"),
                 "sl": dict(color="#52514e", linestyle=":", marker="o", markersize=3, label="Shepp-Logan")}
GROUPS = {"2d": "2D primal (UNet2D)", "3d": "3D primal (UNet3D)"}
GRID = dict(color="#d9d8d4", linewidth=0.6)


def family(exp):
    return "UNet" if exp.dual.startswith("UNet") else exp.dual


def is_learned(exp):
    return getattr(exp, "learn_graph", None) is not None


def graph_kind(exp):
    """'local' | 'shift' | 'interleave' | 'both' | 'learned' for graph duals, None for UNet duals."""
    if is_learned(exp):
        return "learned"
    if exp.dual not in ("GLM", "GUNet"):
        return None
    if exp.graph_mode == "local":
        return "local"
    return getattr(exp, "axial", "shift")


def is_variant(exp):
    return exp.glm_hidden == 64 or exp.name.startswith("ctrl")


def group(exp):
    return "2d" if exp.primal == "UNet2D" else "3d"


def is_pretrained(name):
    """Runs started from a pretrained first dual are stored in folders ending in _pre."""
    return name.endswith("_pre") or "_pre_" in name


def style(name, exp, n_points=None):
    fam, g, kind = family(exp), group(exp), graph_kind(exp)
    if kind == "learned":
        colour, marker = LEARNED_COLOUR, LEARNED_MARKER
    elif kind is None:
        colour, marker = GRAPH_COLOURS["UNet"][g], FAMILY_MARKER[fam]
    else:
        colour, marker = GRAPH_COLOURS[fam].get(kind, GRAPH_COLOURS[fam]["local"]), FAMILY_MARKER[fam]
    hl = kind == HIGHLIGHT
    ls = "--" if is_variant(exp) else "-." if kind == "both" else "-"
    st = dict(color=colour, linestyle=ls, linewidth=1.6, zorder=4 if hl else 2,   # same width for all lines
              marker=marker, markersize=4.5,
              markerfacecolor="white" if is_pretrained(name) else colour)
    if n_points:
        st["markevery"] = max(1, n_points // 10)
    return st


def tidy(ax, xlabel="", ylabel="", title=""):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    ax.grid(True, **GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_order(models):
    """Per dual network: UNet, GLM, GUNet; within a family local, shift, both, interleave, learned."""
    def kind_rank(e):
        k = graph_kind(e)
        return GRAPH_ORDER.index(k) if k in GRAPH_ORDER else -1
    return sorted(models, key=lambda m: (FAMILY_ORDER.index(family(m["exp"])), is_learned(m["exp"]),
                                         group(m["exp"]) == "3d", kind_rank(m["exp"]), m["key"]))


def legend_below(fig, axes, rect_top=1.0, ncol=4):
    """One legend for the whole figure, below the panels (entries from all panels)."""
    seen = {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.tight_layout(rect=(0, 0, 1, rect_top))
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=ncol, frameon=False, fontsize=9)


def overview_figure(nrows, ncols, panel=3.0, title=0.62, wgap=0.12, left=0.45, right=0.05, bottom=0.05):
    """Figure + GridSpec sized so square panels fill their cells exactly: the only vertical space
    between rows is the room for each panel's (up to 3-line) title. Sizes in inches."""
    fig_w = left + ncols * panel + (ncols - 1) * wgap + right
    fig_h = nrows * (title + panel) + bottom
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(nrows, ncols, figure=fig, left=left / fig_w, right=1 - right / fig_w,
                  bottom=bottom / fig_h, top=1 - title / fig_h, wspace=wgap / panel, hspace=title / panel)
    return fig, gs


def row_labels(fig, axes_col0, labels):
    for ax, lab in zip(axes_col0, labels):
        pos = ax.get_position()
        fig.text(0.012, (pos.y0 + pos.y1) / 2, lab, rotation=90, ha="center", va="center",
                 fontsize=12, fontweight="bold")


# --------------------------------------------------------------------------- #
# Runs, seeds and weights
# --------------------------------------------------------------------------- #
SEED_RE = re.compile(r"_s(\d+)(.*)$")


def split_seed(folder, exp_name):
    """'3d_glm_shift_s2_pre' -> ('3d_glm_shift_pre', 2); folders without _s<seed> -> (folder, None)."""
    m = SEED_RE.match(folder[len(exp_name):])
    if m is None:
        return folder, None
    return exp_name + m.group(2), int(m.group(1))


def saved_experiment(d, exp):
    """The settings a run was trained with, from its *_metrics.pkl (written by lpd_training.py
    at the end of training). Weights files hold only the parameters, so the model must be rebuilt
    with these settings; the current definition in lpd_training.py may have changed since.
    Runs without metrics.pkl (still training) use the current definition."""
    pk = sorted(glob.glob(os.path.join(d, "*_metrics.pkl")), key=os.path.getmtime)
    if not pk:
        return exp
    try:
        with open(pk[-1], "rb") as f:
            saved = pickle.load(f).get("experiment") or {}
    except Exception as e:
        print(f"  {os.path.basename(d.rstrip('/'))}: could not read {os.path.basename(pk[-1])} ({e}); "
              f"using the current definition")
        return exp
    names = {fl.name for fl in fields(exp)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in saved.items() if k in names}
    rebuilt = replace(exp, **kw)
    changed = [k for k in kw if getattr(exp, k) != getattr(rebuilt, k)]
    if changed:
        print(f"  {os.path.basename(d.rstrip('/'))}: trained with "
              + ", ".join(f"{k}={getattr(rebuilt, k)!r}" for k in changed)
              + " (differs from lpd_training.py; using the trained settings)")
    return rebuilt


def find_runs(root, only=None, seeds=None):
    """Folders named like an experiment (+ _s<seed> and suffixes). --only matches the folder
    name or the model name without the seed; seeds restricts to those seeds."""
    names = sorted(ALL_EXPERIMENTS, key=len, reverse=True)
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "*/"))):
        folder = os.path.basename(d.rstrip("/"))
        base = next((e for e in names if folder == e or folder.startswith(e + "_")), None)
        if base is None:
            continue
        key, seed = split_seed(folder, base)
        if only is not None and folder not in only and key not in only:
            continue
        if seeds is not None and seed not in seeds:
            continue
        runs.append((folder, saved_experiment(d, ALL_EXPERIMENTS[base]), d))
    order = list(ALL_EXPERIMENTS)

    def sort_key(r):
        key, seed = split_seed(r[0], r[1].name)
        return order.index(r[1].name), key, seed is None, seed or 0
    return sorted(runs, key=sort_key)


def group_models(runs):
    """Runs that differ only in the seed -> one model:
    [{'key': model name, 'exp': Experiment, 'members': [(seed, folder, dir), ...]}, ...]"""
    models = {}
    for folder, exp, d in runs:
        key, seed = split_seed(folder, exp.name)
        models.setdefault(key, {"key": key, "exp": exp, "members": []})["members"].append((seed, folder, d))
    return list(models.values())


def all_seeds(models):
    return sorted({s for m in models for s, _, _ in m["members"]}, key=lambda s: (s is None, s or 0))


def seed_tag(seed):
    return f"s{seed}" if seed is not None else "noseed"


_DISPLAY = {}                     # model key -> display name (set_labels)


def display(key, exp=None):
    """Name shown for a model: MODEL_LABELS[key], else MODEL_LABELS[experiment name] (+ pretrained),
    else the key itself."""
    if key in _DISPLAY:
        return _DISPLAY[key]
    if key in MODEL_LABELS:
        return MODEL_LABELS[key]
    if exp is not None and exp.name in MODEL_LABELS:
        return MODEL_LABELS[exp.name] + (" (pretrained)" if is_pretrained(key) else "")
    return key


def set_labels(models):
    """Fix the display names; models that would share a name get their run suffix appended."""
    _DISPLAY.clear()
    names = {m["key"]: display(m["key"], m["exp"]) for m in models}
    for m in models:
        n = names[m["key"]]
        dup = sum(v == n for v in names.values()) > 1
        suffix = m["key"][len(m["exp"].name):].strip("_")
        _DISPLAY[m["key"]] = f"{n} [{suffix}]" if dup and suffix else n


def model_label(key, n):
    return f"{display(key)} (n={n})" if n > 1 else display(key)


def _newest(d, *patterns):
    files = [f for p in patterns for f in glob.glob(os.path.join(d, p))]
    return max(files, key=os.path.getmtime) if files else None


def pick_weights(d, prefer="final"):
    """final -> resume.pt (run in progress) -> best_val; or best_val first with prefer='best'."""
    final = _newest(d, "*_final_weights.pt", "*_final_results.pt")
    best = _newest(d, "*_best_val_weights.pt")
    resume = os.path.join(d, "resume.pt")
    resume = resume if os.path.exists(resume) else None
    if final and resume and os.path.getmtime(final) < os.path.getmtime(resume):
        final = None                                    # final file is from an older run
    order = [(final, "final"), (resume, "resume"), (best, "best_val")]
    if prefer == "best":
        order = [(best, "best_val"), (final, "final"), (resume, "resume")]
    return next(((p, k) for p, k in order if p), (None, None))


def load_states(runs, prefer):
    """Read every checkpoint once (to CPU); reused for all scanners."""
    states = {}
    for name, _, d in runs:
        path, kind = pick_weights(d, prefer)
        if path is None:
            print(f"  {name}: no weights found, skipped")
            continue
        state = torch.load(path, map_location="cpu", weights_only=False)
        epoch = None
        if isinstance(state, dict) and "model" in state and "optimizer" in state:   # resume.pt
            epoch, state = state.get("epoch", -1) + 1, state["model"]
        states[name] = dict(state=state, kind=kind, epoch=epoch, file=os.path.basename(path))
        print(f"  {name}: {kind} weights {os.path.basename(path)}" + (f" (epoch {epoch})" if epoch else ""))
    return states


# --------------------------------------------------------------------------- #
# Aggregation over seeds
# --------------------------------------------------------------------------- #
def aggregate(series):
    """series: [(x, y), ...] one per seed -> (x, mean, min, max, n) over the seeds at every x.
    Seeds may cover different x (e.g. a run still in progress); missing / non-finite = ignored."""
    series = [(np.asarray(x), np.asarray(y, dtype=float)) for x, y in series if len(x)]
    if not series:
        return None
    xs = np.array(sorted(set().union(*(set(x.tolist()) for x, _ in series))))
    pos = {v: i for i, v in enumerate(xs.tolist())}
    M = np.full((len(series), len(xs)), np.nan)
    for r, (x, y) in enumerate(series):
        M[r, [pos[v] for v in x.tolist()]] = np.where(np.isfinite(y), y, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)      # all-NaN columns
        return xs, np.nanmean(M, 0), np.nanmin(M, 0), np.nanmax(M, 0), len(series)


def draw(ax, agg, **st):
    """Mean over the seeds as a line, range over the seeds as a band (only with > 1 seed)."""
    x, mean, lo, hi, n = agg
    ax.plot(x, mean, **st)
    if n > 1:
        ax.fill_between(x, lo, hi, color=st.get("color"), alpha=BAND_ALPHA, linewidth=0)


def seed_stats(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else 0.0), len(a)


# --------------------------------------------------------------------------- #
# Log parsing
# --------------------------------------------------------------------------- #
NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf)"
EPOCH_RE = re.compile(rf"Epoch (\d+)/(\d+) - train {NUM} \| val {NUM} \| PSNR {NUM} \| SSIM {NUM}")
SL_RE = re.compile(rf"Shepp-Logan loss: {NUM}", re.IGNORECASE)


def parse_logs(d):
    """Merge all *_logs.log of a run (a resumed run writes a new log each start). Later files
    overwrite earlier epochs; logs with a different total epoch count (test runs) are ignored."""
    per_file = []
    for f in sorted(glob.glob(os.path.join(d, "*_logs.log"))):
        rows, sl, last, total = {}, {}, None, None
        with open(f, errors="ignore") as fh:
            for line in fh:
                m = EPOCH_RE.search(line)
                if m:
                    last, total = int(m.group(1)), int(m.group(2))
                    rows[last] = [float(x) for x in m.groups()[2:]]       # train, val, psnr, ssim
                    continue
                m = SL_RE.search(line)
                if m and last is not None:
                    sl[last] = float(m.group(1))
        if rows:
            per_file.append((total, rows, sl))
    if not per_file:
        return None
    main_total = max(t for t, _, _ in per_file)
    rows, sl = {}, {}
    for t, r, s in per_file:
        if t == main_total:
            rows.update(r); sl.update(s)
    ep = np.array(sorted(rows))
    vals = np.array([rows[e] for e in ep])
    sl_ep = np.array(sorted(sl))
    return {"epoch": ep, "train": vals[:, 0], "val": vals[:, 1], "psnr": vals[:, 2],
            "ssim": vals[:, 3], "sl_epoch": sl_ep, "sl": np.array([sl[e] for e in sl_ep]),
            "total": main_total}


def curve_agg(curves, model, key):
    xkey = "sl_epoch" if key == "sl" else "epoch"
    return aggregate([(curves[f][xkey], curves[f][key]) for _, f, _ in model["members"]
                      if curves.get(f) is not None])


# --------------------------------------------------------------------------- #
# Log-based figures
# --------------------------------------------------------------------------- #
def plot_curves_per_experiment(curves, models, path):
    models = [m for m in models if any(curves.get(f) is not None for _, f, _ in m["members"])]
    if not models:
        return
    cols = 3
    rows = int(np.ceil(len(models) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.3 * cols, 3.6 * rows), sharex=True, sharey=True,
                             squeeze=False)
    for i, (ax, m) in enumerate(zip(axes.ravel(), models)):
        n = 0
        for key in ("train", "val", "sl"):
            agg = curve_agg(curves, m, key)
            if agg is not None:
                draw(ax, agg, linewidth=1.8, **DATASET_STYLE[key])
                n = max(n, agg[4])
        ax.set_yscale("log")
        done = [int(curves[f]["epoch"].max()) for _, f, _ in m["members"] if curves.get(f) is not None]
        total = next(curves[f]["total"] for _, f, _ in m["members"] if curves.get(f) is not None)
        ep = f"{min(done)}" if min(done) == max(done) else f"{min(done)}-{max(done)}"
        last_row = i >= len(models) - cols
        tidy(ax, "Epoch" if last_row else "", "MSE" if i % cols == 0 else "",
             f"{display(m['key'], m['exp'])}  (n={n}, {ep}/{total} ep.)")
        ax.tick_params(labelbottom=True)
    for ax in axes.ravel()[len(models):]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_curves_grid(curves, models, path, panels, sharey):
    """Rows = 2D / 3D primal, one column per panel (key, title, log); mean line + seed range."""
    has = lambda m: any(curves.get(f) is not None for _, f, _ in m["members"])
    groups = [g for g in GROUPS if any(group(m["exp"]) == g and has(m) for m in models)]
    if not groups:
        return
    fig, axes = plt.subplots(len(groups), len(panels), figsize=(5.0 * len(panels), 3.9 * len(groups)),
                             sharex=True, sharey=sharey, squeeze=False)
    for r, g in enumerate(groups):
        g_models = [m for m in plot_order(models) if group(m["exp"]) == g and has(m)]
        for c_idx, (key, title, log) in enumerate(panels):
            ax = axes[r, c_idx]
            for m in g_models:
                agg = curve_agg(curves, m, key)
                if agg is not None:
                    draw(ax, agg, label=model_label(m["key"], agg[4]), **style(m["key"], m["exp"], len(agg[0])))
            if log:
                ax.set_yscale("log")
            tidy(ax, "Epoch" if r == len(groups) - 1 else "",
                 ("MSE" if log else title) if c_idx == 0 or sharey == "col" else "",
                 title if r == 0 else "")
        axes[r, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0.03, 0, 1, 1))
    row_labels(fig, axes[:, 0], [GROUPS[g] for g in groups])
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Data: test phantoms, Shepp-Logan, sparse sampling, MLEM
# --------------------------------------------------------------------------- #
def make_test_phantoms(scan, data_device, n_test, seed):
    """Clean (sinogram, image) pairs, generated ONCE; noise is added per level later."""
    ds = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=n_test, noise_interval=(1.0, 1.0),
                          phantom_box_mm=PHANTOM_BOX_MM, blur_sigma_mm=BLUR_SIGMA_MM, seed=seed, fixed=True)
    sinos, imgs = [], []
    for i in range(n_test):
        _, s, im = ds[i]
        sinos.append(s.float().cpu()); imgs.append(im.float().cpu())
    return torch.stack(sinos), torch.stack(imgs)


def poisson_noise(sino, level, seed, device):
    """Same noise model as RandomEllipsoids: Poisson(sino / level) * level."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    s = torch.clamp_min(sino.to(device), 0)
    return torch.poisson(s / level, generator=gen) * level


def sparse_sinogram(sino_clean, num_lors, seed, device):
    """Sample num_lors LORs with probability ~ Poisson(A x) (as generate_lors_from_image) and
    histogram them back into a sinogram. Scaled by sum(A x) / num_lors so its expectation matches
    the clean sinogram the networks were trained on. Returns (sinogram, equivalent noise level)."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    fwd = torch.clamp_min(sino_clean.to(device), 0)
    weights = torch.poisson(fwd, generator=gen).flatten()
    if weights.sum() <= 0:
        raise ValueError("Sinogram is empty. Ensure phantom is within scanner FOV.")
    idx = torch.multinomial(weights / weights.sum(), int(num_lors), replacement=True, generator=gen)
    counts = torch.bincount(idx, minlength=weights.numel()).float().reshape(fwd.shape)
    scale = float(fwd.sum()) / num_lors          # one count represents this much projected activity
    return counts * scale, scale


@torch.no_grad()
def mlem(proj, y, n_iter, eps=1e-8):
    """Plain MLEM on the (scaled) measured sinogram; x_0 = 1."""
    y = torch.clamp_min(y, 0).float()
    sens = proj.adjoint(torch.ones_like(y))
    x = torch.ones(tuple(proj.in_shape), device=y.device, dtype=y.dtype)
    for _ in range(n_iter):
        x = x * proj.adjoint(y / (proj(x) + eps)) / (sens + eps)
    return x


@torch.no_grad()
def mlem_error_curve(proj, y, img, n_iter, criterion="MSE", every=5, eps=1e-8):
    """Run MLEM for n_iter iterations and record the error to the true image img.
    MSE after every iteration (cheap, on the device); SSIM, if it is the criterion, only every
    `every` iterations (and at the last one), since 3D SSIM is slow.
    Returns {"iters": [k...], "MSE": [...], "SSIM_iters": [...], "SSIM": [...]}."""
    y = torch.clamp_min(y, 0).float()
    img = img.to(y.device).float()
    sens = proj.adjoint(torch.ones_like(y))
    x = torch.ones(tuple(proj.in_shape), device=y.device, dtype=y.dtype)
    curve = {"iters": [], "MSE": [], "SSIM_iters": [], "SSIM": []}
    for k in range(1, n_iter + 1):
        x = x * proj.adjoint(y / (proj(x) + eps)) / (sens + eps)
        curve["iters"].append(k)
        curve["MSE"].append(float(((x - img) ** 2).mean()))
        if criterion == "SSIM" and (k % every == 0 or k == n_iter):
            curve["SSIM_iters"].append(k)
            curve["SSIM"].append(float(volume_metrics(x[None], img[None])["SSIM"][0]))
    return curve


def best_iteration(curves, criterion="MSE"):
    """Iteration count with the lowest mean MSE (or highest mean SSIM) over one or more curves."""
    if criterion == "SSIM":
        ks = curves[0]["SSIM_iters"]
        return int(ks[int(np.argmax(np.mean([c["SSIM"] for c in curves], axis=0)))])
    ks = curves[0]["iters"]
    return int(ks[int(np.argmin(np.mean([c["MSE"] for c in curves], axis=0)))])


def mlem_auto(proj, ys, imgs, args):
    """MLEM with the iteration count chosen on these inputs (shared by all of them).
    ys / imgs: lists of sinograms / true images. Returns (count, reconstructions, mean curve)."""
    if args.mlem_iters != "auto":
        k = int(args.mlem_iters)
        return k, [mlem(proj, y, k) for y in ys], None
    curves = [mlem_error_curve(proj, y, im, args.mlem_max_iters, args.mlem_criterion, args.mlem_every)
              for y, im in zip(ys, imgs)]
    k = best_iteration(curves, args.mlem_criterion)
    mean_curve = {"iters": curves[0]["iters"], "MSE": list(np.mean([c["MSE"] for c in curves], axis=0)),
                  "SSIM_iters": curves[0]["SSIM_iters"],
                  "SSIM": list(np.mean([c["SSIM"] for c in curves], axis=0)) if curves[0]["SSIM"] else [],
                  "best": k}
    return k, [mlem(proj, y, k) for y in ys], mean_curve


def mlem_name(it):
    """Legend / title label of the MLEM baseline."""
    return "MLEM" if it is None else f"MLEM ({it} it.)"


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def volume_metrics(pred, target):
    """Per-image MSE, PSNR (data range 1) and 3D SSIM; pred/target (B, W, D, H). Computed on CPU."""
    pred, target = pred.detach().float().cpu(), target.detach().float().cpu()
    mse = ((pred - target) ** 2).flatten(1).mean(1)
    psnr = 10 * torch.log10(1.0 / mse.clamp_min(1e-12))
    ssim = structural_similarity_index_measure(pred[:, None], target[:, None], data_range=1.0, reduction="none")
    return {"MSE": mse.numpy(), "PSNR": psnr.numpy(), "SSIM": ssim.numpy()}


def central(img):
    """Central axial slice of a (W, D, H) volume as numpy."""
    img = img.detach().float().cpu()
    return img[:, img.shape[1] // 2, :].numpy()


def scan_label(scan_name, args):
    """Name used in figure titles and file names, e.g. SmallPET, MiniPET, MiniPETSlab8."""
    return f"{scan_name}{args.slab_rings}" if scan_name == "MiniPETSlab" else scan_name


def data_key(args):
    """Identifies the evaluation data; a cache made with another key is recomputed."""
    mlem_setting = (("auto", int(args.mlem_max_iters), args.mlem_criterion) if args.mlem_iters == "auto"
                    else int(args.mlem_iters))
    return (CACHE_VERSION, float(PHANTOM_BOX_MM), float(BLUR_SIGMA_MM), mlem_setting,
            int(args.test_seed), int(args.noise_seed))


# --------------------------------------------------------------------------- #
# Evaluation for one scanner: test data + MLEM once, every model once for all weight kinds
# --------------------------------------------------------------------------- #
def evaluate_scanner(scan_name, runs, states_by_kind, args, device, data_device, parts):
    """Returns {weight kind: results}."""
    scan = get_scan(scan_name, data_device, args.slab_rings)
    norm_value = float(scan.proj.norm(xp, str(data_device))) ** 2
    plane = central_direct_plane(scan)
    base = {"scanner": scan_label(scan_name, args), "plane": plane, "data_key": data_key(args),
            "mlem_iters": args.mlem_iters}
    batch = args.batch

    # ---------------- inputs (generated once)
    if "noise_sweep" in parts:
        print(f"[{scan_name}] generating {args.n_test} test phantoms (seed {args.test_seed})")
        sweep_sinos, sweep_imgs = make_test_phantoms(scan, data_device, args.n_test, args.test_seed)
        levels = np.round(np.linspace(args.noise_min, args.noise_max, args.n_noise), 4)
        noise_seed = lambda j, i: args.test_seed * 100_000 + j * 1_000 + i
        base["sweep"] = {"levels": levels, "n_test": args.n_test, "models": {}, "mlem": None}

    if "shapes" in parts:
        # same phantom distribution as training; seed differs from train (0), val (1000) and sweep
        sh_seed = args.test_seed + 1
        print(f"[{scan_name}] generating {args.n_shapes} random-shape phantoms (seed {sh_seed}), "
              f"noise level {args.shapes_noise}")
        sh_sinos, sh_imgs = make_test_phantoms(scan, data_device, args.n_shapes, sh_seed)
        sh_noisy = [poisson_noise(sh_sinos[i], args.shapes_noise, sh_seed * 1_000 + i, data_device)
                    for i in range(args.n_shapes)]
        base["shapes"] = {"noise": args.shapes_noise, "seed": sh_seed,
                          "truth": [central(im) for im in sh_imgs],
                          "inputs": [s[:, :, plane].cpu().numpy() for s in sh_noisy],
                          "recons": {}, "metrics": {}}

    sl_inputs = {}                    # key -> (input sinogram, title, true image, noise-free sinogram)
    if "sl" in parts or "sparse" in parts:
        sl_sino, _, sl_img = get_shepp_logan_sino(scan, device=data_device, box_mm=PHANTOM_BOX_MM,
                                                  sigma_mm=BLUR_SIGMA_MM)
        if "sl" in parts:
            sl_inputs["sl"] = (poisson_noise(sl_sino, args.sl_noise, args.noise_seed, data_device),
                               f"Poisson noise, level {args.sl_noise}", sl_img, sl_sino)
        if "sparse" in parts:
            for n in args.num_lors:
                s, scale = sparse_sinogram(sl_sino, n, args.noise_seed + int(n), data_device)
                frac = float((s > 0).float().mean())
                sl_inputs[f"sparse_{int(n)}"] = (s, f"{int(n):,} sampled LORs ({frac:.1%} of bins non-zero, "
                                                    f"≈ noise level {scale:.2f})", sl_img, sl_sino)
        base["sl_truth"] = {"image": central(sl_img), "sino": sl_sino[:, :, plane].cpu().numpy()}
    if "xcat" in parts and args.xcat:
        xd = torch.load(args.xcat, map_location="cpu", weights_only=False)
        x_img = (xd["image"] if isinstance(xd, dict) else xd).float()
        grid = tuple(int(n) for n in scan.proj.in_shape)
        if tuple(x_img.shape) != grid:
            print(f"[{scan_name}] XCAT image {tuple(x_img.shape)} is not on this scanner's grid {grid}: skipped "
                  f"(make one with: python prepare_xcat.py <file.npy> --scan {scan_name})")
        else:
            x_img = x_img.to(data_device)
            x_sino = scan.proj(blur_mm(x_img, scan.VOXEL_SIZE, BLUR_SIGMA_MM))     # as the training data
            sl_inputs[f"xcat_nu{args.xcat_noise:g}"] = (poisson_noise(x_sino, args.xcat_noise, args.noise_seed + 7, data_device),
                                 f"XCAT {os.path.basename(args.xcat)}, Poisson noise, level {args.xcat_noise}",
                                 x_img, x_sino)
    if sl_inputs:
        base["sl_cases"] = {k: {"title": t, "input": s[:, :, plane].cpu().numpy(),
                                "truth": {"image": central(img), "sino": ts[:, :, plane].cpu().numpy()},
                                "recons": {}, "metrics": {}}
                            for k, (s, t, img, ts) in sl_inputs.items()}

    # ---------------- MLEM baselines (independent of the weights: computed once)
    # with --mlem_iters auto, every case gets its own iteration count (best error to the true image)
    if args.mlem_iters == "auto" or int(args.mlem_iters) > 0:
        how = (f"best of 1..{args.mlem_max_iters} it. by {args.mlem_criterion}" if args.mlem_iters == "auto"
               else f"{args.mlem_iters} it.")
        if "noise_sweep" in parts and not args.no_sweep_mlem:
            print(f"[{scan_name}] MLEM on the noise sweep ({how}, one count per noise level)")
            per_level, iters, curves = [], [], []
            for j, nl in enumerate(levels):
                ys = [poisson_noise(sweep_sinos[i], nl, noise_seed(j, i), data_device) for i in range(args.n_test)]
                k, recs, curve = mlem_auto(scan.proj, ys, [sweep_imgs[i] for i in range(args.n_test)], args)
                per_level.append(volume_metrics(torch.stack(recs), sweep_imgs))
                iters.append(k); curves.append(curve)
            base["sweep"]["mlem"] = {m: np.stack([p[m] for p in per_level]) for m in METRICS}
            base["sweep"]["mlem_iters"] = np.array(iters)
            base["sweep"]["mlem_curves"] = curves
            print(f"[{scan_name}]   MLEM iterations per noise level: "
                  + ", ".join(f"{nl:g}: {k}" for nl, k in zip(levels, iters)))
        if "shapes" in parts:
            k, recs, curve = mlem_auto(scan.proj, sh_noisy, list(sh_imgs), args)
            base["shapes"]["recons"]["MLEM"] = [central(r) for r in recs]
            mt = volume_metrics(torch.stack(recs), sh_imgs)
            base["shapes"]["metrics"]["MLEM"] = [{m: float(mt[m][i]) for m in mt} for i in range(args.n_shapes)]
            base["shapes"]["mlem_iters"], base["shapes"]["mlem_curve"] = k, curve
            print(f"[{scan_name}]   MLEM on the random shapes: {k} iterations")
        for key, (s, _, img, _) in sl_inputs.items():
            k, (rec,), curve = mlem_auto(scan.proj, [s], [img], args)
            case = base["sl_cases"][key]
            case["recons"]["MLEM"] = central(rec)
            case["metrics"]["MLEM"] = {m: float(v[0]) for m, v in volume_metrics(rec[None], img[None]).items()}
            case["mlem_iters"], case["mlem_curve"] = k, curve
            print(f"[{scan_name}]   MLEM on {key}: {k} iterations")

    results = {}
    for kind, states in states_by_kind.items():
        results[kind] = copy.deepcopy(base)
        results[kind]["weights"] = kind
        results[kind]["info"] = {n: (s["kind"], s["epoch"]) for n, s in states.items()}

    @torch.no_grad()
    def run_model(model, name, res):
        if "noise_sweep" in parts:
            per_level = []
            for j, nl in enumerate(levels):
                outs = []
                for b in range(0, args.n_test, batch):
                    idx = range(b, min(b + batch, args.n_test))
                    noisy = torch.stack([poisson_noise(sweep_sinos[i], nl, noise_seed(j, i), data_device)
                                         for i in idx])
                    outs.append(model(noisy.to(device).float().unsqueeze(1)).float().cpu())
                per_level.append(volume_metrics(torch.cat(outs), sweep_imgs))
            res["sweep"]["models"][name] = {m: np.stack([p[m] for p in per_level]) for m in METRICS}
        if "shapes" in parts:
            outs = torch.cat([model(s[None, None].to(device).float()).float().cpu() for s in sh_noisy])
            res["shapes"]["recons"][name] = [central(o) for o in outs]
            mt = volume_metrics(outs, sh_imgs)
            res["shapes"]["metrics"][name] = [{m: float(mt[m][i]) for m in mt} for i in range(args.n_shapes)]
        for k, (s, _, img, _) in sl_inputs.items():
            out = model(s[None, None].to(device).float()).float().cpu()          # (1, W, D, H)
            case = res["sl_cases"][k]
            case["recons"][name] = central(out[0])
            case["metrics"][name] = {m: float(v[0]) for m, v in volume_metrics(out, img[None]).items()}

    # ---------------- models: built once per scanner, evaluated with every weight kind
    for name, exp, _ in runs:
        kinds = [k for k, st in states_by_kind.items() if name in st]
        if not kinds:
            continue
        model = None
        try:
            model = build_model(exp, scan, norm_value, device)
            for kind in kinds:
                model.load_state_dict(states_by_kind[kind][name]["state"], strict=True)
                model.eval()
                run_model(model, name, results[kind])
                print(f"[{scan_name}] {name} ({kind}): done")
        except Exception as e:                       # e.g. out of memory on the larger scanner
            print(f"[{scan_name}] {name}: FAILED ({type(e).__name__}: {e})")
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()
    return results


def merge_results(cached, new):
    """Keep model results from the cache that were not recomputed (e.g. other seeds), as long
    as they were computed on the same test data."""
    if not cached:
        return new
    out = {**cached, **{k: v for k, v in new.items() if k not in ("sweep", "shapes", "sl_cases", "info")}}
    out["info"] = {**cached.get("info", {}), **new.get("info", {})}
    if "sweep" in new:
        c, n = cached.get("sweep"), new["sweep"]
        if c and np.array_equal(c["levels"], n["levels"]) and c.get("n_test") == n.get("n_test"):
            n["models"] = {**c["models"], **n["models"]}
        out["sweep"] = n
    if "shapes" in new:
        c, n = cached.get("shapes"), new["shapes"]
        if c and (c["noise"], c["seed"], len(c["truth"])) == (n["noise"], n["seed"], len(n["truth"])):
            for k in ("recons", "metrics"):
                n[k] = {**c[k], **n[k]}
        out["shapes"] = n
    if "sl_cases" in new:
        cases = dict(cached.get("sl_cases", {}))
        for k, n in new["sl_cases"].items():
            c = cases.get(k)
            if c and c["title"] == n["title"]:
                for kk in ("recons", "metrics"):
                    n[kk] = {**c[kk], **n[kk]}
            cases[k] = n
        out["sl_cases"] = cases
    return out


# --------------------------------------------------------------------------- #
# Result figures
# --------------------------------------------------------------------------- #
def sweep_agg(sw, model, metric):
    """Mean over the test images per seed, then (levels, mean, min, max, n) over the seeds."""
    fs = [f for _, f, _ in model["members"] if f in sw["models"]]
    if not fs:
        return None
    per_seed = np.stack([sw["models"][f][metric].mean(axis=1) for f in fs])          # (n, levels)
    return sw["levels"], per_seed.mean(0), per_seed.min(0), per_seed.max(0), len(fs)


def plot_noise_sweep(res, models, path, subtitle):
    """Rows = 2D / 3D primal, columns = MSE / PSNR / SSIM; MLEM in every row."""
    sw = res.get("sweep")
    if not sw or not sw["models"]:
        return
    levels = sw["levels"]
    present = lambda m: any(f in sw["models"] for _, f, _ in m["members"])
    groups = [g for g in GROUPS if any(group(m["exp"]) == g and present(m) for m in models)]
    if not groups:
        return
    metrics = [("MSE", "MSE (lower is better)"), ("PSNR", "PSNR [dB] (higher is better)"),
               ("SSIM", "SSIM (higher is better)")]
    fig, axes = plt.subplots(len(groups), 3, figsize=(15, 4.2 * len(groups)), sharex=True, sharey="col",
                             squeeze=False)
    for r, g in enumerate(groups):
        g_models = [m for m in plot_order(models) if group(m["exp"]) == g and present(m)]
        for c_idx, (metric, label) in enumerate(metrics):
            ax = axes[r, c_idx]
            if sw["mlem"] is not None:
                its = sw.get("mlem_iters")
                lab = (f"MLEM ({res['mlem_iters']} it.)" if its is None else
                       f"MLEM ({int(its.min())} it.)" if its.min() == its.max() else
                       f"MLEM (best count per level, {int(its.min())}–{int(its.max())} it.)")
                ax.plot(levels, sw["mlem"][metric].mean(axis=1), label=lab, **MLEM_STYLE)
            for m in g_models:
                agg = sweep_agg(sw, m, metric)
                if agg is not None:
                    draw(ax, agg, label=model_label(m["key"], agg[4]), **style(m["key"], m["exp"]))
            tidy(ax, "Noise level" if r == len(groups) - 1 else "", label, metric if r == 0 else "")
        axes[r, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)
    # fig.suptitle(f"{res['scanner']}: mean over {sw['n_test']} test images; line = mean over seeds, "
    # f"band = range over seeds ({subtitle})", x=0.03, ha="left", fontsize=12)
    fig.tight_layout(rect=(0.03, 0, 1, 0.97))
    row_labels(fig, axes[:, 0], [GROUPS[g] for g in groups])
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_noise_csv(res, models, path):
    """One row per run (seed) and, per model, a 'mean' row: mean / std over the seeds of the
    per-seed means over the test images."""
    sw = res.get("sweep")
    if not sw:
        return
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "label", "seed", "folder", "weights", "epoch", "noise_level", "metric", "mean", "std", "n"])
        if sw["mlem"] is not None:
            for metric, arr in sw["mlem"].items():
                for j, nl in enumerate(sw["levels"]):
                    its = sw.get("mlem_iters")
                    lab = mlem_name(int(its[j]) if its is not None else res["mlem_iters"])
                    w.writerow(["MLEM", lab, "", "", "", "", f"{nl:.2f}", metric, f"{arr[j].mean():.6g}",
                                f"{arr[j].std():.6g}", arr.shape[1]])
        for m in models:
            fs = [(s, f) for s, f, _ in m["members"] if f in sw["models"]]
            for s, f in fs:
                kind, ep = res["info"].get(f, ("", None))
                for metric, arr in sw["models"][f].items():
                    for j, nl in enumerate(sw["levels"]):
                        w.writerow([m["key"], display(m["key"]), "" if s is None else s, f, kind, "" if ep is None else ep,
                                    f"{nl:.2f}", metric, f"{arr[j].mean():.6g}", f"{arr[j].std():.6g}",
                                    arr.shape[1]])
            if len(fs) > 1:
                for metric in METRICS:
                    per_seed = np.stack([sw["models"][f][metric].mean(axis=1) for _, f in fs])
                    for j, nl in enumerate(sw["levels"]):
                        mean, std, n = seed_stats(per_seed[:, j])
                        w.writerow([m["key"], display(m["key"]), "mean", "", res.get("weights", ""), "", f"{nl:.2f}", metric,
                                    f"{mean:.6g}", f"{std:.6g}", n])


def seed_columns(models, seed, available):
    """[(folder, model name, exp)] of the runs with this seed, 2D-primal models first; within a
    group the same order as the lines/legend (UNet, SG-GLM, SG-UNet; local, shift, interleave, learned)."""
    cols = []
    for g in GROUPS:
        for m in plot_order(models):
            if group(m["exp"]) == g:
                cols += [(f, display(m["key"], m["exp"]), m["exp"]) for s, f, _ in m["members"]
                         if s == seed and f in available]
    return cols


def metric_text(mt):
    """Metrics shown above a reconstruction: MSE on one line, PSNR and SSIM on the next."""
    return f"MSE {mt['MSE']:.2e}\nPSNR {mt['PSNR']:.1f} dB · SSIM {mt['SSIM']:.3f}"


def plot_mlem_iterations(res, path):
    """MLEM error to the true image vs iteration count (--mlem_iters auto), with the chosen count
    marked: (a) one curve per case (Shepp-Logan, sparse, XCAT, shapes), (b) the noise sweep, one curve
    per noise level, (c) the chosen count vs noise level."""
    cases = [(c.get("title", k), c["mlem_curve"]) for k, c in res.get("sl_cases", {}).items()
             if c.get("mlem_curve")]
    if (res.get("shapes") or {}).get("mlem_curve"):
        cases.append(("random shapes (mean)", res["shapes"]["mlem_curve"]))
    sw = res.get("sweep") or {}
    sweep_curves = [c for c in sw.get("mlem_curves", []) if c]
    panels = [p for p, ok in (("cases", cases), ("sweep", sweep_curves), ("k", sweep_curves)) if ok]
    if not panels:
        return
    crit = "SSIM" if any(c[1]["SSIM"] for c in cases) or any(c["SSIM"] for c in sweep_curves) else "MSE"

    def series(c):
        return (c["SSIM_iters"], c["SSIM"]) if crit == "SSIM" else (c["iters"], c["MSE"])

    def norm(v):          # MSE relative to its minimum, so cases with different scales share one axis
        v = np.asarray(v, float)
        return v if crit == "SSIM" else v / v.min()

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), squeeze=False)
    for ax, pnl in zip(axes[0], panels):
        if pnl == "cases":
            cols = plt.cm.viridis(np.linspace(0, 0.9, len(cases)))
            for (name, c), col in zip(cases, cols):
                it, v = series(c)
                ax.plot(it, norm(v), color=col, label=f"{name} (k = {c['best']})")
                ax.plot(c["best"], norm(v)[list(it).index(c["best"])], "o", color=col, ms=5)
            ax.set_title("Test cases")
        elif pnl == "sweep":
            levels = np.asarray(sw["levels"])
            cmap = plt.cm.cividis(np.linspace(0, 0.9, len(sweep_curves)))
            for nl, c, col in zip(levels, sweep_curves, cmap):
                it, v = series(c)
                ax.plot(it, norm(v), color=col, lw=1.2, label=f"noise {nl:g}")
                ax.plot(c["best"], norm(v)[list(it).index(c["best"])], "o", color=col, ms=4)
            ax.set_title(f"Noise sweep (mean over {sw.get('n_test', '?')} images)")
        else:
            ax.plot(sw["levels"], sw["mlem_iters"], "o-", color=PALETTE["mlem"])
            ax.set_xlabel("Noise level")
            ax.set_ylabel("Chosen MLEM iterations")
            ax.set_title("Chosen count per noise level")
            ax.grid(alpha=0.3)
            continue
        ax.set_xlabel("MLEM iteration")
        ax.set_ylabel("SSIM" if crit == "SSIM" else "MSE / minimum MSE")
        if crit == "MSE":
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False, ncol=1 if pnl == "cases" else 2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_shapes(res, columns, path, subtitle):
    """Rows = test phantoms; columns = noisy sinogram, true image, MLEM, then every model of
    one seed. Same grey scale per row (0 .. true max)."""
    sh = res.get("shapes")
    if not sh or not columns:
        return
    names = {f: key for f, key, _ in columns}
    cols = (["Noisy sinogram", "True image"] + (["MLEM"] if "MLEM" in sh["recons"] else [])
            + [f for f, _, _ in columns])
    n_rows, n_cols = len(sh["truth"]), len(cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.7 * n_cols, 3.2 * n_rows + 0.6), squeeze=False)
    for r in range(n_rows):
        vmax = max(float(sh["truth"][r].max()), 1e-6)
        for c, col in enumerate(cols):
            ax = axes[r, c]
            if col == "Noisy sinogram":
                ax.imshow(sh["inputs"][r], cmap="bone", aspect="auto")
            elif col == "True image":
                ax.imshow(sh["truth"][r], cmap="bone", vmin=0, vmax=vmax)
            name = (f"MLEM ({sh.get('mlem_iters', res['mlem_iters'])} it.)" if col == "MLEM"
                    else names.get(col, col))
            if col in ("Noisy sinogram", "True image"):
                title = col if r == 0 else ""
            else:
                ax.imshow(sh["recons"][col][r], cmap="bone", vmin=0, vmax=vmax)
                metrics = metric_text(sh["metrics"][col][r])          # above every image
                title = f"{name}\n{metrics}" if r == 0 else metrics
            ax.set_title(title, fontsize=8.5)
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_ylabel(f"phantom {r}", fontsize=9)
    fig.suptitle(f"{res['scanner']}: random-shape test phantoms, Poisson noise level {sh['noise']} "
                 f"(central slice; MSE, PSNR · SSIM of the volume; {subtitle})", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_sl_case(res, case_key, columns, path, subtitle):
    """Top row: true sinogram, input sinogram, true image, MLEM. Then one row per primal group
    with the models of one seed."""
    case = res.get("sl_cases", {}).get(case_key)
    if case is None or not columns:
        return
    truth = case.get("truth") or res["sl_truth"]          # each case has its own ground truth
    groups = {g: [(f, key) for f, key, e in columns if group(e) == g] for g in GROUPS}
    groups = {g: ns for g, ns in groups.items() if ns}
    ncols = max([4] + [len(ns) for ns in groups.values()])
    nrows = 1 + len(groups)
    fig, gs = overview_figure(nrows, ncols)                  # tight rows, no figure title
    vmax = max(float(truth["image"].max()), 1e-6)
    smax = float(truth["sino"].max())

    def show(ax, data, title, kind="img"):
        if kind == "sino":
            ax.imshow(data, cmap="bone", aspect="auto", vmin=0, vmax=smax)
        else:
            ax.imshow(data, cmap="bone", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([])

    show(fig.add_subplot(gs[0, 0]), truth["sino"], f"True sinogram (plane {res['plane']})", "sino")
    show(fig.add_subplot(gs[0, 1]), case["input"], "Input sinogram", "sino")
    show(fig.add_subplot(gs[0, 2]), truth["image"], "True image (central slice)")
    if "MLEM" in case["recons"]:
        mt = case["metrics"]["MLEM"]
        show(fig.add_subplot(gs[0, 3]), case["recons"]["MLEM"],
             f"MLEM ({case.get('mlem_iters', res['mlem_iters'])} it.)\n{metric_text(mt)}")
    first_axes = []
    for r, (g, items) in enumerate(groups.items(), start=1):
        for c, (folder, key) in enumerate(items):
            ax = fig.add_subplot(gs[r, c])
            mt = case["metrics"][folder]
            show(ax, case["recons"][folder], f"{key}\n{metric_text(mt)}")
            if c == 0:
                first_axes.append(ax)
    row_labels(fig, first_axes, [GROUPS[g] for g in groups])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def print_summary(res, models):
    """Mean +- std over the seeds (n = seeds) of each model's mean metric."""
    def row(name, per_seed):                      # per_seed: {metric: [value per seed]}
        cells = []
        for m in METRICS:
            mean, std, n = seed_stats(per_seed[m])
            cells.append(f"{mean:10.3e} ± {std:8.1e}" if m == "MSE" else
                         f"{mean:7.2f} ± {std:5.2f}" if m == "PSNR" else f"{mean:6.3f} ± {std:5.3f}")
        print(f"  {name:32s} " + "  ".join(cells) + f"  n={n}")

    def table(title, values, mlem_label="MLEM"):  # values(folder) -> {metric: float} or None
        print(f"\n[{res['scanner']}, {WEIGHT_LABEL.get(res.get('weights'), '')}] {title}")
        print(f"  {'model (mean ± std over seeds)':32s} {'MSE':>21s}  {'PSNR':>15s}  {'SSIM':>14s}")
        rows = []
        mlem = values("MLEM")
        if mlem is not None:
            rows.append((mlem_label, {m: [mlem[m]] for m in METRICS}))
        for m in models:
            vals = [values(f) for _, f, _ in m["members"]]
            vals = [v for v in vals if v is not None]
            if vals:
                rows.append((display(m["key"], m["exp"]), {k: [v[k] for v in vals] for k in METRICS}))
        for name, per_seed in sorted(rows, key=lambda r: np.mean(r[1]["MSE"])):
            row(name, per_seed)

    sw = res.get("sweep")
    if sw and sw["models"]:
        def sweep_val(f):
            r = sw["mlem"] if f == "MLEM" else sw["models"].get(f)
            return None if r is None else {m: float(r[m].mean()) for m in METRICS}
        table("noise sweep, mean over all levels and test images", sweep_val)
    sh = res.get("shapes")
    if sh and sh["metrics"]:
        def shape_val(f):
            v = sh["metrics"].get(f)
            return None if v is None else {m: float(np.mean([d[m] for d in v])) for m in METRICS}
        table(f"random shapes, noise level {sh['noise']}, mean over {len(sh['truth'])} phantoms", shape_val,
              mlem_name(sh.get("mlem_iters")))
    for k, case in res.get("sl_cases", {}).items():
        table(f"{k}: {case['title']}", lambda f, case=case: case["metrics"].get(f), mlem_name(case.get("mlem_iters")))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # parts
    parser.add_argument("--curves", action="store_true", help="loss curves from the logs")
    parser.add_argument("--val_metrics", action="store_true", help="validation PSNR / SSIM from the logs")
    parser.add_argument("--noise_sweep", action="store_true")
    parser.add_argument("--shapes", action="store_true", help="random-shape phantoms (Poisson noise), all models")
    parser.add_argument("--sl", action="store_true", help="Shepp-Logan reconstructions (Poisson noise)")
    parser.add_argument("--sparse", action="store_true", help="Shepp-Logan reconstructions (sampled LORs)")
    parser.add_argument("--replot", action="store_true", help="redraw result figures from the cache only")
    # what to evaluate
    parser.add_argument("--train_scan", default="SmallPET", choices=SCANNERS, help="scanner the models were trained on")
    parser.add_argument("--slab_rings", type=int, default=8, help="rings of MiniPETSlab (training and/or evaluation)")
    parser.add_argument("--scans", nargs="+", default=None, choices=SCANNERS,
                        help="scanner geometries to evaluate on (default: the training scanner only)")
    parser.add_argument("--weights", nargs="+", default=["final", "best"], choices=["final", "best"],
                        help="weight kinds to evaluate (default both; separate figures / caches)")
    parser.add_argument("--seeds", "--seed", dest="seeds", type=int, nargs="+", default=None,
                        help="training seed(s) of the runs to analyse, e.g. --seed 100 (default: all seeds)")
    parser.add_argument("--only", nargs="*", default=None,
                        help="models to include: folder names, or model names without _s<seed>")
    # noise sweep
    parser.add_argument("--n_test", type=int, default=20, help="test phantoms (same ones at every noise level)")
    parser.add_argument("--n_noise", type=int, default=12)
    parser.add_argument("--noise_min", type=float, default=0.1)
    parser.add_argument("--noise_max", type=float, default=1.2)
    parser.add_argument("--test_seed", type=int, default=5000, help="differs from train (0) and val (1000)")
    parser.add_argument("--batch", type=int, default=None,
                        help="volumes per forward pass (default: 4 on a CUDA GPU, 1 otherwise)")
    parser.add_argument("--no_sweep_mlem", action="store_true", help="skip the MLEM line in the noise sweep")
    # random shapes
    parser.add_argument("--n_shapes", type=int, default=3, help="random-shape phantoms (rows of the figure)")
    parser.add_argument("--shapes_noise", type=float, default=0.5, help="Poisson noise level for --shapes")
    # Shepp-Logan
    parser.add_argument("--sl_noise", type=float, default=0.5, help="Poisson noise level for --sl")
    # XCAT
    parser.add_argument("--xcat", default=None, help="XCAT test image from prepare_xcat.py (.pt)")
    parser.add_argument("--xcat_noise", type=float, default=0.5, help="Poisson noise level for --xcat")
    parser.add_argument("--num_lors", type=float, nargs="+", default=[1e4, 1e5, 2e5], help="sampled LORs for --sparse")
    parser.add_argument("--mlem_iters", default="auto",
                        help="'auto' (default): best iteration count per test case, see --mlem_max_iters / "
                             "--mlem_criterion; a number: that fixed count everywhere; 0 disables MLEM")
    parser.add_argument("--mlem_max_iters", type=int, default=100, help="auto: largest iteration count tried")
    parser.add_argument("--mlem_criterion", default="MSE", choices=["MSE", "SSIM"],
                        help="auto: pick the count with the lowest MSE (= highest PSNR) or the highest SSIM")
    parser.add_argument("--mlem_every", type=int, default=5,
                        help="auto with SSIM: evaluate SSIM every this many iterations (3D SSIM is slow)")
    parser.add_argument("--noise_seed", type=int, default=0, help="noise seed of the Shepp-Logan / XCAT inputs")
    parser.add_argument("--force_cpu", action="store_true")
    args = parser.parse_args()
    if args.mlem_iters != "auto":
        args.mlem_iters = int(args.mlem_iters)

    ALL_EVAL = ["noise_sweep", "shapes", "sl", "sparse", "xcat"]
    log_parts = [p for p in ("curves", "val_metrics") if getattr(args, p)]
    eval_parts = [p for p in ALL_EVAL if getattr(args, p)]
    if not log_parts and not eval_parts:                     # nothing chosen -> everything
        log_parts, eval_parts = ["curves", "val_metrics"], list(ALL_EVAL)
    if args.replot and not eval_parts:
        eval_parts = list(ALL_EVAL)
    if not args.xcat and "xcat" in eval_parts:               # needs a prepared XCAT image
        eval_parts.remove("xcat")
    kinds = list(dict.fromkeys(args.weights))                # unique, in the given order

    logger.remove(); logger.add(sys.stderr, level="WARNING")      # keep build_model quiet

    if args.force_cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    data_device = torch.device("cpu") if device.type == "mps" else device
    if args.scans is None:                                   # evaluate where the models were trained
        args.scans = [args.train_scan]
    if args.batch is None:                                   # memory: one volume at a time without CUDA
        args.batch = 4 if device.type == "cuda" else 1
    print(f"Evaluating on {', '.join(args.scans)} with batch {args.batch} ({device})")

    train_scan = get_scan(args.train_scan, data_device, args.slab_rings)

    root = f"outputs/LPD/{train_scan.tag()}"
    out_dir = os.path.join(root, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    runs = find_runs(root, args.only, None if args.seeds is None else set(args.seeds))
    if not runs:
        sys.exit(f"No experiment folders found in {root}" + (f" for seeds {args.seeds}" if args.seeds else ""))
    models = group_models(runs)
    set_labels(models)
    seeds = all_seeds(models)
    print(f"Found {len(runs)} runs of {len(models)} models in {root} (seeds {', '.join(map(str, seeds))}):")
    for m in models:
        print(f"  {m['key']:32s} -> {display(m['key']):28s} seeds {', '.join(str(s) for s, _, _ in m['members'])}")

    # ---------------- log-based figures (no models needed)
    if log_parts:
        curves = {name: parse_logs(d) for name, _, d in runs}
        for name, c in curves.items():
            if c is None:
                print(f"  {name}: no training epochs found in the logs")
        if "curves" in log_parts:
            plot_curves_per_experiment(curves, models, os.path.join(out_dir, "loss_curves_per_experiment.png"))
            plot_curves_grid(curves, models, os.path.join(out_dir, "loss_curves_by_dataset.png"),
                             [("train", "Training data", True), ("val", "Validation data", True),
                              ("sl", "Shepp-Logan phantom", True)], sharey=True)
        if "val_metrics" in log_parts:
            plot_curves_grid(curves, models, os.path.join(out_dir, "val_psnr_ssim.png"),
                             [("psnr", "Validation PSNR [dB]", False), ("ssim", "Validation SSIM", False)],
                             sharey="col")
        print(f"Saved log-based figures to {out_dir}")

    if not eval_parts:
        sys.exit(0)

    # ---------------- evaluation (or cache), per scanner and weight kind
    train_label = scan_label(args.train_scan, args)
    states_by_kind = None
    for scan_name in args.scans:
        label = scan_label(scan_name, args)
        cache_path = lambda kind: os.path.join(out_dir, f"cache_{label}_{kind}.pkl")
        cached = {}
        for kind in kinds:
            c = {}
            if os.path.exists(cache_path(kind)):
                with open(cache_path(kind), "rb") as f:
                    c = pickle.load(f)
                if c.get("data_key") != data_key(args):
                    print(f"[{label}, {kind}] cache was made with other data / MLEM settings: ignoring it")
                    c = {}
            cached[kind] = c

        if args.replot:
            res_by_kind = {k: c for k, c in cached.items() if c}
            for k in kinds:
                if k not in res_by_kind:
                    print(f"[{label}, {k}] no cache at {cache_path(k)}, skipped")
        else:
            if states_by_kind is None:
                print(f"Using {device} (projector / data on {data_device}); loading weights")
                states_by_kind = {}
                for kind in kinds:
                    print(f" {WEIGHT_LABEL[kind]}:")
                    states_by_kind[kind] = load_states(runs, kind)
            new = evaluate_scanner(scan_name, runs, states_by_kind, args, device, data_device, eval_parts)
            res_by_kind = {}
            for kind in kinds:
                res_by_kind[kind] = merge_results(cached[kind], new[kind])
                with open(cache_path(kind), "wb") as f:
                    pickle.dump(res_by_kind[kind], f)

        for kind, res in res_by_kind.items():
            tag = f"{label}_{kind}"
            subtitle = f"{WEIGHT_LABEL[kind]}, models trained on {train_label}"
            if "noise_sweep" in eval_parts:
                plot_noise_sweep(res, models, os.path.join(out_dir, f"noise_sweep_{tag}.png"), subtitle)
                write_noise_csv(res, models, os.path.join(out_dir, f"noise_sweep_{tag}.csv"))
            for seed in seeds:                                   # reconstruction figures: one per seed
                s_sub = f"{subtitle}, seed {seed}"
                if "shapes" in eval_parts and res.get("shapes"):
                    plot_shapes(res, seed_columns(models, seed, res["shapes"]["recons"]),
                                os.path.join(out_dir, f"shapes_recon_{tag}_{seed_tag(seed)}.png"), s_sub)
                for key, case in res.get("sl_cases", {}).items():
                    if ((key == "sl" and "sl" in eval_parts) or (key.startswith("sparse") and "sparse" in eval_parts)
                            or (key.startswith("xcat") and "xcat" in eval_parts)):
                        name = ("sl_recon" if key == "sl" else
                                f"xcat_recon_{key[5:]}" if key.startswith("xcat") else f"sl_{key}")
                        plot_sl_case(res, key, seed_columns(models, seed, case["recons"]),
                                     os.path.join(out_dir, f"{name}_{tag}_{seed_tag(seed)}.png"), s_sub)
            print_summary(res, models)
        if args.mlem_iters == "auto":                      # MLEM does not depend on the weights
            plot_mlem_iterations(next(iter(res_by_kind.values())),
                                 os.path.join(out_dir, f"mlem_iterations_{label}.png"))

    print(f"\nSaved figures to {out_dir}")