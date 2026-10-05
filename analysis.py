
"""
Plot training / validation / Shepp-Logan loss from sino_denoising training logs.
 
Usage
-----
    # one run: train vs. val in one panel, Shepp-Logan in another
    python plot_logs.py outputs/GLM_2/SmallPETScanner_mrd2/plane_shift/20261001_2250_logs.log
 
    # several runs: three panels (train / val / Shepp-Logan), one colour per graph type
    python plot_logs.py run_a.log run_b.log run_c.log
 
    # a directory: every *_logs.log below it is picked up
    python plot_logs.py outputs/GLM_2/SmallPETScanner_mrd2
 
Options
-------
    --out FILE      where to save the figure (default: next to the log, or
                    loss_comparison.png in the current folder for several runs)
    --linear        linear y-axis (default is log, since epoch 0 is ~100x the rest)
    --skip N        drop the first N epochs (an alternative to the log axis)
    --smooth N      N-epoch moving average on the training loss (comparison view)
    --show          open the figure in a window instead of only saving it
"""
import argparse
import re
from pathlib import Path
 
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
 
EPOCH_RE = re.compile(r"Epoch (\d+), Loss: ([\d.eE+-]+), Validation Loss: ([\d.eE+-]+)")
SL_RE = re.compile(r"Shepp-Logan Loss: ([\d.eE+-]+)")
GRAPH_RE = re.compile(r"SinoGraph\[([^\]]+)\]")      # e.g. "plane/interleave"
MODE_RE = re.compile(r"Graph - (\S+)")                  # fallback: "plane"
 
# fixed categorical order (assigned in order, never cycled)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
 
# Each graph type always gets the same colour, whichever subset of runs you plot.
# Graph types not in this list take the remaining colours in order.
GRAPH_ORDER = ["local",
               "plane/shift", "plane/interleave", "plane/both",
               "axial/shift", "axial/interleave", "axial/both"]
 
# secondary encoding so 7 overlapping lines stay distinguishable without colour:
# line style by axial variant, marker by graph family
LINESTYLES = {"shift": "-", "interleave": "--", "both": ":"}
MARKERS = {"local": "o", "plane": "s", "axial": "^"}
 
 
def parse_log(path: Path) -> dict:
    """Return {'epochs', 'train', 'val', 'sl_epochs', 'sl'} for one log file."""
    epochs, train, val, sl_epochs, sl = [], [], [], [], []
    graph = None
    last_epoch = None
    for line in path.read_text().splitlines():
        if m := EPOCH_RE.search(line):
            last_epoch = int(m.group(1))
            epochs.append(last_epoch)
            train.append(float(m.group(2)))
            val.append(float(m.group(3)))
        elif m := SL_RE.search(line):
            # the Shepp-Logan eval is logged right after the epoch it belongs to.
            # The final eval after the loop can repeat the last epoch, so replace instead of appending a duplicate.
            if sl_epochs and sl_epochs[-1] == last_epoch:
                sl[-1] = float(m.group(1))
            else:
                sl_epochs.append(last_epoch if last_epoch is not None else 0)
                sl.append(float(m.group(1)))
        elif m := GRAPH_RE.search(line):
            graph = m.group(1)
        elif graph is None and (m := MODE_RE.search(line)):
            graph = m.group(1)
    return dict(epochs=epochs, train=train, val=val, sl_epochs=sl_epochs, sl=sl, graph=graph)
 
 
def graph_label(run: dict, path: Path, all_paths: list[Path], all_runs: list[dict]) -> str:
    """Label by graph type (e.g. 'plane/interleave'), falling back to the folder name.
    If two runs share a graph type (e.g. different scanners), add the path to tell them apart."""
    g = run["graph"]
    if g and g != "local" and "/" not in g:      # only the coarse mode was found
        g = None
    if g and sum(r["graph"] == run["graph"] for r in all_runs) == 1:
        return g
    return run_label(path, all_paths)
 
 
def run_label(path: Path, all_paths: list[Path]) -> str:
    """Short label: the run folder (e.g. 'plane_shift'); add more path if that's ambiguous."""
    for depth in (1, 2, 3):
        parts = path.parent.parts[-depth:]
        label = "/".join(parts)
        others = ["/".join(p.parent.parts[-depth:]) for p in all_paths if p != path]
        if label not in others:
            return label
    return f"{'/'.join(path.parent.parts[-2:])}/{path.stem.replace('_logs', '')}"
 
 
def collect_logs(inputs: list[str]) -> list[Path]:
    paths = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.rglob("*_logs.log")))
        elif p.is_file():
            paths.append(p)
        else:
            raise SystemExit(f"Not found: {item}")
    if not paths:
        raise SystemExit("No log files found.")
    return paths
 
 
def style_axis(ax, title, log_y):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    if log_y:
        ax.set_yscale("log")
        # plain numbers (0.6, 2, 10, 100) instead of 6x10^-1
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(LogLocator(subs=(2, 3, 5)))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, which="major", color="#e4e4e0", linewidth=0.8)
    ax.grid(False, which="minor")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4ac")
    ax.tick_params(colors="#55554f")
 
 
def trim(xs, ys, skip):
    pairs = [(x, y) for x, y in zip(xs, ys) if x >= skip]
    return [p[0] for p in pairs], [p[1] for p in pairs]
 
 
def plot_single(run, label, log_y, skip):
    fig, (ax_loss, ax_sl) = plt.subplots(1, 2, figsize=(12, 4.5))
 
    x, y = trim(run["epochs"], run["train"], skip)
    ax_loss.plot(x, y, color=COLORS[0], lw=2, label="Training")
    x, y = trim(run["epochs"], run["val"], skip)
    ax_loss.plot(x, y, color=COLORS[1], lw=2, label="Validation")
    style_axis(ax_loss, "Training vs. validation loss", log_y)
    ax_loss.legend(frameon=False)
 
    # mark the best validation epoch (that's the one saved as *_best_val_weights.pt)
    best = min(range(len(run["val"])), key=run["val"].__getitem__)
    if run["epochs"][best] >= skip:
        ax_loss.plot(run["epochs"][best], run["val"][best], "o", ms=8, color=COLORS[1],
                     markeredgecolor="white", markeredgewidth=2, zorder=5)
        ax_loss.annotate(f"best val {run['val'][best]:.3f} (epoch {run['epochs'][best]})",
                         (run["epochs"][best], run["val"][best]), xytext=(-6, 14),
                         textcoords="offset points", ha="right", fontsize=9, color="#55554f")
 
    x, y = trim(run["sl_epochs"], run["sl"], skip)
    ax_sl.plot(x, y, color=COLORS[0], lw=2, marker="o", ms=5)
    style_axis(ax_sl, "Shepp-Logan loss", log_y)
    if y:
        ax_sl.annotate(f"final {y[-1]:.4f}", (x[-1], y[-1]), xytext=(-4, 10),
                       textcoords="offset points", ha="right", fontsize=9, color="#55554f")
 
    fig.suptitle(label, x=0.01, ha="left", fontsize=13, fontweight="bold")
    return fig
 
 
def assign_styles(labels):
    """Colour per graph type (fixed by GRAPH_ORDER), plus line style / marker as backup."""
    if len(labels) > len(COLORS):
        raise SystemExit(f"At most {len(COLORS)} runs per figure - split them into several calls.")
    known = {g: COLORS[i] for i, g in enumerate(GRAPH_ORDER)}
    spare = [c for c in COLORS if c not in [known.get(l) for l in labels]]
    styles = {}
    for label in labels:
        key = label.replace("_", "/")
        family, _, variant = key.partition("/")
        color = known.get(key) or spare.pop(0)
        styles[label] = dict(color=color,
                             ls=LINESTYLES.get(variant, "-"),
                             marker=MARKERS.get(family, "o"))
    return styles
 
 
def smooth(y, n):
    """Trailing moving average over n epochs (n=1 -> unchanged)."""
    if n <= 1:
        return y
    return [sum(y[max(0, i - n + 1):i + 1]) / (i + 1 - max(0, i - n + 1)) for i in range(len(y))]
 
 
def plot_multi(runs, labels, log_y, skip, smooth_n):
    # keep the legend in GRAPH_ORDER rather than file order
    order = sorted(range(len(runs)), key=lambda i: (GRAPH_ORDER.index(labels[i].replace("_", "/"))
                                                    if labels[i].replace("_", "/") in GRAPH_ORDER else 99, labels[i]))
    runs, labels = [runs[i] for i in order], [labels[i] for i in order]
    styles = assign_styles(labels)
 
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True)
    train_title = "Training loss" + (f" ({smooth_n}-epoch moving avg.)" if smooth_n > 1 else "")
    panels = [("train", "epochs", train_title, False),
              ("val", "epochs", "Validation loss", False),
              ("sl", "sl_epochs", "Shepp-Logan loss", True)]
    for ax, (key, xkey, title, markers) in zip(axes, panels):
        for run, label in zip(runs, labels):
            st = styles[label]
            x, y = trim(run[xkey], run[key], skip)   # trim first so early epochs don't leak into the average
            if key == "train":
                y = smooth(y, smooth_n)
            ax.plot(x, y, color=st["color"], ls=st["ls"], lw=1.8,
                    marker=st["marker"] if markers else None, ms=6,
                    markeredgecolor="white", markeredgewidth=1, label=label)
        style_axis(ax, title, log_y)
 
    handles, leg_labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, leg_labels, title="Graph", loc="center left",
               bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.suptitle("Graph comparison", x=0.01, ha="left", fontsize=13, fontweight="bold")
    return fig
 
 
def print_summary(runs, labels):
    print(f"{'run':<35} {'epochs':>6} {'best val':>10} {'@epoch':>7} {'final val':>10} {'final SL':>10}")
    for run, label in zip(runs, labels):
        if not run["epochs"]:
            print(f"{label:<35} (no epochs found)")
            continue
        best = min(range(len(run["val"])), key=run["val"].__getitem__)
        final_sl = f"{run['sl'][-1]:.4f}" if run["sl"] else "-"
        print(f"{label:<35} {len(run['epochs']):>6} {run['val'][best]:>10.4f} "
              f"{run['epochs'][best]:>7} {run['val'][-1]:>10.4f} {final_sl:>10}")
 
 
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", help="log file(s) or folder(s) containing *_logs.log")
    parser.add_argument("--out", type=str, default=None, help="output image path")
    parser.add_argument("--linear", action="store_true", help="linear y-axis instead of log")
    parser.add_argument("--skip", type=int, default=0, help="drop the first N epochs")
    parser.add_argument("--smooth", type=int, default=1,
                        help="moving average over N epochs for the (noisy) training loss, comparison view only")
    parser.add_argument("--show", action="store_true", help="show the figure window")
    args = parser.parse_args()
 
    paths = collect_logs(args.logs)
    runs = [parse_log(p) for p in paths]
    labels = [graph_label(r, p, paths, runs) for r, p in zip(runs, paths)]
 
    # drop logs from crashed / empty runs
    keep = [i for i, r in enumerate(runs) if r["epochs"]]
    for i in set(range(len(runs))) - set(keep):
        print(f"Skipping {paths[i]} - no epoch lines found")
    runs, labels, paths = [runs[i] for i in keep], [labels[i] for i in keep], [paths[i] for i in keep]
    if not runs:
        raise SystemExit("Nothing to plot.")
 
    rank = lambda l: GRAPH_ORDER.index(l.replace("_", "/")) if l.replace("_", "/") in GRAPH_ORDER else 99
    order = sorted(range(len(runs)), key=lambda i: (rank(labels[i]), labels[i]))
    runs, labels, paths = [runs[i] for i in order], [labels[i] for i in order], [paths[i] for i in order]
    print_summary(runs, labels)
 
    log_y = not args.linear
    if len(runs) == 1:
        fig = plot_single(runs[0], labels[0], log_y, args.skip)
        out = Path(args.out) if args.out else paths[0].with_name(paths[0].stem.replace("_logs", "") + "_losses.png")
    else:
        fig = plot_multi(runs, labels, log_y, args.skip, args.smooth)
        out = Path(args.out) if args.out else Path("loss_comparison.png")
 
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")
    if args.show:
        plt.show()
 
 
if __name__ == "__main__":
    main()