"""Each network's win rate against Foul Play, by depth and belief head.

    python figures/plot_foulplay.py        # writes figures/foulplay_by_architecture.png

Reads runs/selfplay/<run>/foulplay.jsonl for the scores and log.jsonl to put
them on a common x-axis of training samples (the runs differ in samples per
iteration). Needs matplotlib, which is not in requirements.txt.
"""
import json
import pathlib

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "selfplay"
OUT = HERE / "foulplay_by_architecture.png"

# Run directory, transformer layers, whether it has the belief heads, and its
# parameter count (read from the snapshots' weights). Every network is 256 wide,
# 8 heads, feed-forward 1024; the belief heads add ~0.28M parameters.
SHOWN = [
    ("4_layers",             4, False, 4.63),
    ("4_layers_belief",      4, True,  4.91),
    ("6_layers",             6, False, 6.21),
    ("6_layers_item_belief", 6, True,  6.49),
    ("8_layers",             8, False, 7.79),
    ("8_layers_belief",      8, True,  8.07),
]

# Where a run's end label sits, in points from the end of its line, for those
# whose label would otherwise land on another line. Retune as the runs grow.
# Labels moved further than LEADER points get a leader line back to the line's end.
LABEL_OFFSET = {"4_layers_belief": (34, -42), "8_layers": (6, -15), "8_layers_belief": (6, 13)}
LEADER = 20

SMOOTH = 11        # evaluations in the rolling mean (centered)
LAST = 10          # evaluations pooled for the summary

# Color carries depth, line style carries the belief head.
DEPTH_COLOR = {4: "#257de0", 6: "#f47230", 8: "#00b894"}
BELIEF_DASH = {True: "-", False: (0, (4, 2.5))}
INK, INK_2 = "#191919", "#666666"
GRID, BASELINE = "#e7e7e7", "#c2c2c2"


def label(layers, belief):
    return f"{layers} layers" + (" + belief" if belief else "")


def load(run):
    evals = [json.loads(l) for l in open(RUNS / run / "foulplay.jsonl") if l.strip()]
    log = [json.loads(l) for l in open(RUNS / run / "log.jsonl") if l.strip()]
    samples = {r["iteration"]: r["samples"] for r in log if "samples" in r}
    its = np.array(sorted(samples))
    to_samples = lambda i: np.interp(i, its, [samples[k] for k in its])
    iteration = np.array([r["iteration"] for r in evals])
    return dict(
        iteration=iteration,
        samples=to_samples(iteration) / 1e9,
        score=np.array([r["score"] for r in evals]),
        wins=np.array([r["wins"] + 0.5 * r["ties"] for r in evals]),
        battles=np.array([r["battles"] for r in evals]),
        greedy=np.array([bool(r.get("greedy")) for r in evals]),
    )


def rolling(y, w):
    h = w // 2
    return np.array([y[max(0, i - h): i + h + 1].mean() for i in range(len(y))])


def pooled(wins, battles):
    p = wins.sum() / battles.sum()
    return p, 1.96 * np.sqrt(p * (1 - p) / battles.sum())


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_2, labelsize=9, length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    runs = [(run, layers, belief, params, load(run))
            for run, layers, belief, params in SHOWN
            if (RUNS / run / "foulplay.jsonl").exists()]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (curves, summary) = plt.subplots(
        1, 2, figsize=(13, 6.2), dpi=200, gridspec_kw=dict(width_ratios=[2.15, 1], wspace=0.42))
    fig.patch.set_facecolor("white")

    # Left: win rate over training.
    style(curves)
    curves.axhline(0.5, color=BASELINE, linewidth=0.9, zorder=1)
    curves.text(0.003, 0.5, "even with Foul Play", transform=curves.get_yaxis_transform(),
                ha="left", va="bottom", fontsize=8.5, color=INK_2)
    for run, layers, belief, params, d in runs:
        c = DEPTH_COLOR[layers]
        curves.scatter(d["samples"], d["score"], s=5, color=c, alpha=0.22, linewidths=0, zorder=2)
        smooth = rolling(d["score"], SMOOTH)
        curves.plot(d["samples"], smooth, color=c, linestyle=BELIEF_DASH[belief], linewidth=1.8,
                    solid_capstyle="round", dash_capstyle="round", zorder=3)
        curves.scatter(d["samples"][-1], smooth[-1], s=30, color=c, edgecolors="white",
                       linewidths=1.5, zorder=4)
        offset = LABEL_OFFSET.get(run, (7, 0))
        leader = (dict(arrowstyle="-", color=INK_2, linewidth=0.7, shrinkA=2, shrinkB=5,
                       relpos=(0, 0.5)) if np.hypot(*offset) > LEADER else None)
        curves.annotate(label(layers, belief), (d["samples"][-1], smooth[-1]),
                        xytext=offset, textcoords="offset points", va="center",
                        fontsize=8.5, color=INK, zorder=5, arrowprops=leader)
    curves.set_xlim(0, max(d["samples"].max() for *_, d in runs) * 1.17)
    curves.set_ylim(0, 0.62)
    curves.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    curves.xaxis.set_major_formatter(lambda v, _: f"{v:g}B")
    curves.set_xlabel("Training samples", color=INK_2, fontsize=9.5, labelpad=8)
    curves.set_ylabel("Win rate against Foul Play", color=INK_2, fontsize=9.5, labelpad=8)
    curves.set_title("Over training", loc="left", fontsize=11, color=INK, pad=30)

    legend = [Line2D([], [], color=DEPTH_COLOR[n], linewidth=2.2, label=f"{n} layers")
              for n in sorted({r[1] for r in runs})]
    legend += [Line2D([], [], color=INK_2, linewidth=1.8, linestyle=BELIEF_DASH[True],
                      label="with belief heads"),
               Line2D([], [], color=INK_2, linewidth=1.8, linestyle=BELIEF_DASH[False],
                      label="without")]
    curves.legend(handles=legend, loc="lower right", bbox_to_anchor=(1, 0.02), ncol=2, frameon=False,
                  fontsize=8.5, labelcolor=INK_2, handlelength=2.6, columnspacing=1.6)

    # Right: the last LAST evaluations of each run, pooled, and its best stretch.
    style(summary)
    summary.grid(axis="y", visible=False)
    summary.grid(axis="x", color=GRID, linewidth=0.8)
    summary.spines["bottom"].set_visible(False)
    summary.axvline(0.5, color=BASELINE, linewidth=0.9, zorder=1)
    # One row per run, top to bottom, with a gap between depths.
    depths = sorted({r[1] for r in runs})
    ys = -np.array([i + 0.6 * depths.index(r[1]) for i, r in enumerate(runs)])
    right = summary.get_yaxis_transform()     # x in axes fraction, y in data
    for y, (run, layers, belief, params, d) in zip(ys, runs):
        c = DEPTH_COLOR[layers]
        p, ci = pooled(d["wins"][-LAST:], d["battles"][-LAST:])
        best = max(pooled(d["wins"][i:i + LAST], d["battles"][i:i + LAST])[0]
                   for i in range(len(d["wins"]) - LAST + 1))
        summary.plot([p - ci, p + ci], [y, y], color=c, linewidth=1.8, solid_capstyle="round", zorder=2)
        summary.scatter(best, y, s=46, facecolors="white", edgecolors=c, linewidths=1.6, zorder=3)
        summary.scatter(p, y, s=46, color=c, edgecolors="white", linewidths=1.5, zorder=4)
        summary.text(1.04, y + 0.17, f"{p:.1%}", transform=right, va="center", ha="left",
                     fontsize=9, color=INK)
        summary.text(1.04, y - 0.2, f"{d['samples'][-1]:.2f}B samples · {params:.1f}M params",
                     transform=right, va="center", ha="left", fontsize=7, color=INK_2)
    summary.set_yticks(ys, [label(r[1], r[2]) for r in runs], fontsize=9, color=INK)
    summary.tick_params(axis="y", colors=INK)
    summary.set_xlim(0.1, 0.62)
    summary.set_ylim(ys.min() - 0.7, ys.max() + 0.7)
    summary.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    summary.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    summary.set_xlabel("Win rate against Foul Play", color=INK_2, fontsize=9.5, labelpad=8)
    summary.set_title(f"Last {LAST} evaluations ({LAST * 200:,} battles)", loc="left",
                      fontsize=11, color=INK, pad=30)
    summary.legend(handles=[
        Line2D([], [], color=INK_2, marker="o", markersize=6.5, linewidth=1.8,
               markeredgecolor="white", label="last 10, with 95% interval"),
        Line2D([], [], color="none", marker="o", markersize=6.5, markerfacecolor="white",
               markeredgecolor=INK_2, markeredgewidth=1.4, label=f"best {LAST} in a row"),
    ], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8,
        labelcolor=INK_2, handlelength=1.8, columnspacing=1.2, borderaxespad=0)

    fig.suptitle("Win rate against Foul Play, by network depth and belief heads",
                 x=0.075, y=0.995, ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.075, 0.935,
             f"Dots are single 200-battle evaluations; lines are {SMOOTH}-evaluation rolling means. "
             "Every network is a 256-wide transformer (8 heads, feed-forward 1024).",
             ha="left", fontsize=9.5, color=INK_2)
    fig.text(0.075, 0.015,
             "Belief heads: an auxiliary loss predicting the opponent's hidden moves, item, ability "
             "and tera type. Runs also differ in learning rate and other PPO settings (each run's config.json).\n"
             "Foul Play searches 100 ms per move. The belief runs, and 6 layers from iteration 7,740, play "
             "the likeliest action; the others sample.\n"
             "4 layers' evaluations begin at iteration 1,300. 6_layers_belief_larger has no evaluations yet.",
             ha="left", va="bottom", fontsize=7.5, color=INK_2, linespacing=1.5)
    fig.subplots_adjust(left=0.075, right=0.86, top=0.83, bottom=0.19)
    fig.savefig(OUT, facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
