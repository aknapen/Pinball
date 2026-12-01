'''
Generate all plots for RESULTS.md from the JSON outputs in ../artifacts/.

    python3 make_plots.py            # writes PNGs into ../artifacts/plots/

Census plots additionally print the fitted log-log slope of the
mis-resolved-window rate vs d, per physical error rate.
'''

import json
import glob
from os import makedirs, path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

REPO_ROOT = path.abspath(path.join(path.dirname(__file__), '..'))
PLOTS = path.join(REPO_ROOT, "artifacts", "plots")

# Fixed categorical order (validated reference palette, light mode);
# p values always map to the same slot across every figure.
SERIES = {1e-4: "#2a78d6", 2e-4: "#eb6834", 5e-4: "#1baf7a", 1e-3: "#eda100"}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e7e6e2"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.linewidth": 1.0,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "font.size": 11, "axes.titlesize": 12,
    "legend.frameon": False,
})


def load_dir(name):
    out = {}
    for f in glob.glob(path.join(REPO_ROOT, "artifacts", name, "*.json")):
        with open(f) as fh:
            r = json.load(fh)
        out[(r["distance"], r["error_rate"])] = r
    return out


def style_axes(ax):
    ax.grid(True, which="major", axis="both", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plabel(p):
    return f"p = {p:g}"


def plot_census(census, ler):
    ds = sorted({d for d, _ in census})
    ps = sorted({p for _, p in census})

    # --- mis-resolved-window rate vs d (log-log), slope fits ---
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    slopes = {}
    for p in ps:
        xs, ys, ub_x, ub_y = [], [], [], []
        for d in ds:
            r = census.get((d, p))
            if r is None:
                continue
            if r["n_resolved_wrong"] > 0:
                xs.append(d)
                ys.append(r["mis_resolved_window_rate"])
            else:
                ub_x.append(d)
                ub_y.append(3.0 / r["num_shots"])  # 95% CL upper bound
        c = SERIES[p]
        if xs:
            ax.plot(xs, ys, "-o", color=c, lw=2, ms=6, label=plabel(p),
                    zorder=3)
        if ub_x:
            ax.plot(ub_x, ub_y, "v", color=c, ms=7, mfc="none", mew=1.6,
                    zorder=3,
                    label=f"{plabel(p)} (95% upper bound)" if not xs else None)
        if len(xs) >= 3:
            k, b = np.polyfit(np.log(xs), np.log(ys), 1)
            slopes[p] = k
    # MWPM-only LER reference from experiment 3, if present
    for p in ps:
        xs = [d for d in ds if (d, p) in ler
              and ler[(d, p)]["errors_mwpm_only"] > 0]
        ys = [ler[(d, p)]["ler_mwpm_only"] for d in xs]
        if xs:
            ax.plot(xs, ys, "--", color=SERIES[p], lw=1.4, alpha=0.65,
                    zorder=2)
    ax.plot([], [], "--", color=INK2, lw=1.4, alpha=0.65,
            label="MWPM-only LER (ref.)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ds)
    ax.set_xticklabels([str(d) for d in ds])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("code distance d")
    ax.set_ylabel("mis-resolved windows per shot")
    ax.set_title("Pinball mis-resolved-window rate vs distance")
    ax.legend(fontsize=9, loc="lower left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path.join(PLOTS, "census_misresolved_vs_d.png"), dpi=160)
    plt.close(fig)

    # --- time-like FP rate per window vs d ---
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    fp_slopes = {}
    for p in ps:
        xs = [d for d in ds if (d, p) in census]
        ys = [census[(d, p)]["tl_fp_rate_per_window"] for d in xs]
        ax.plot(xs, ys, "-o", color=SERIES[p], lw=2, ms=6, label=plabel(p))
        if len(xs) >= 3:
            k, _ = np.polyfit(np.log(xs), np.log(ys), 1)
            fp_slopes[p] = k
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ds)
    ax.set_xticklabels([str(d) for d in ds])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("code distance d")
    ax.set_ylabel("time-like false positives per window")
    ax.set_title("Time-like false-positive rate vs distance")
    ax.legend(fontsize=9, loc="lower right")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path.join(PLOTS, "census_fp_rate_vs_d.png"), dpi=160)
    plt.close(fig)

    print("log-log slope of mis-resolved-window rate vs d (positive-count points):")
    for p, k in slopes.items():
        print(f"  p={p:g}: slope {k:+.2f}")
    print("log-log slope of time-like FP rate vs d:")
    for p, k in fp_slopes.items():
        print(f"  p={p:g}: slope {k:+.2f}")
    return slopes, fp_slopes


def plot_gate_sweep(sweep):
    ds = sorted({d for d, _ in sweep})
    ps = sorted({p for _, p in sweep})

    # --- FP blocked vs TP lost ---
    fig, axes = plt.subplots(1, len(ds), figsize=(3.6 * len(ds), 3.9),
                             sharex=True, sharey=True)
    for ax, d in zip(np.atleast_1d(axes), ds):
        for p in ps:
            r = sweep.get((d, p))
            if r is None:
                continue
            x = 100 * np.array(r["tp_lost_frac"])
            y = 100 * np.array(r["fp_blocked_frac"])
            ax.plot(x, y, "-o", color=SERIES[p], lw=2, ms=5, label=plabel(p))
            bi = r["best_threshold_index"]
            ax.plot(x[bi], y[bi], "o", color=SERIES[p], ms=10, mfc="none",
                    mew=2)
        ax.set_title(f"d = {d}", color=INK)
        ax.set_xlabel("true positives lost (%)")
        style_axes(ax)
    np.atleast_1d(axes)[0].set_ylabel("false positives blocked (%)")
    np.atleast_1d(axes)[0].legend(fontsize=9, loc="lower right")
    fig.suptitle("Soft gate: FP blocked vs TP lost (ring = best threshold)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path.join(PLOTS, "sweep_fp_vs_tp.png"), dpi=160)
    plt.close(fig)

    # --- coverage vs accuracy ---
    fig, axes = plt.subplots(1, len(ds), figsize=(3.6 * len(ds), 3.9))
    for ax, d in zip(np.atleast_1d(axes), ds):
        for p in ps:
            r = sweep.get((d, p))
            if r is None:
                continue
            x = np.array(r["coverage_pct"])
            y = np.array(r["l1_accuracy_pct"])
            ax.plot(x, y, "-o", color=SERIES[p], lw=2, ms=5, label=plabel(p))
            # hard Pinball = threshold 0 (index 0)
            ax.plot(x[0], y[0], "s", color=SERIES[p], ms=9, mfc="none", mew=2)
        ax.set_title(f"d = {d}", color=INK)
        ax.set_xlabel("L1 coverage (%)")
        ax.ticklabel_format(useOffset=False, axis="y")
        style_axes(ax)
    np.atleast_1d(axes)[0].set_ylabel("L1 accuracy (%)")
    np.atleast_1d(axes)[0].legend(fontsize=9, loc="lower left")
    fig.suptitle("Soft gate: coverage vs accuracy (square = hard Pinball)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path.join(PLOTS, "sweep_coverage_vs_accuracy.png"), dpi=160)
    plt.close(fig)


def plot_ler(ler):
    ds = sorted({d for d, _ in ler})
    if not ds:
        return
    fig, axes = plt.subplots(1, len(ds), figsize=(3.8 * len(ds), 4.0),
                             sharey=True)
    schemes = [
        ("ler_pinball_mwpm", "errors_pinball_mwpm", "Pinball + MWPM",
         "#2a78d6", "-o"),
        ("ler_softgate_mwpm", "errors_softgate_mwpm", "SoftGate + MWPM",
         "#eb6834", "-s"),
        ("ler_mwpm_only", "errors_mwpm_only", "MWPM only",
         "#1baf7a", "-^"),
    ]
    for ax, d in zip(np.atleast_1d(axes), ds):
        ps = sorted(p for dd, p in ler if dd == d)
        for key, ekey, label, color, fmt in schemes:
            xs = [p for p in ps if ler[(d, p)][ekey] > 0]
            ys = [ler[(d, p)][key] for p in xs]
            if xs:
                ax.plot(xs, ys, fmt, color=color, lw=2, ms=6, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ps)
        ax.set_xticklabels([f"{p:g}" for p in ps])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"d = {d}", color=INK)
        ax.set_xlabel("physical error rate p")
        style_axes(ax)
    np.atleast_1d(axes)[0].set_ylabel("logical error rate")
    np.atleast_1d(axes)[0].legend(fontsize=9, loc="upper left")
    fig.suptitle("End-to-end logical error rate", fontsize=12)
    fig.tight_layout()
    fig.savefig(path.join(PLOTS, "ler_vs_p.png"), dpi=160)
    plt.close(fig)


def main():
    makedirs(PLOTS, exist_ok=True)
    census = load_dir("census")
    sweep = load_dir("gate_sweep")
    ler = load_dir("ler")
    if census:
        plot_census(census, ler)
    if sweep:
        plot_gate_sweep(sweep)
    if ler:
        plot_ler(ler)
    print(f"Plots written to {PLOTS}")


if __name__ == "__main__":
    main()
