"""Replot from published aggregate counts only. No access to private observations."""
from io import BytesIO
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]/"docs/goal/E4_67C10"
TEAL, BLUE, INK, BRICK = "#097364", "#34568D", "#172C3E", "#B74A33"
matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                            "axes.spines.top": False, "axes.spines.right": False,
                            "axes.spines.left": False, "axes.spines.bottom": False,
                            "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                            "svg.hashsalt": "lecs-c10", "axes.labelcolor": INK})


def load(stage):
    return json.loads((ROOT/stage/"summary.json").read_bytes())["methods"]


def save(fig, folder, name):
    svg = BytesIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    with (folder/(name+".svg")).open("xb") as f:
        for line in svg.getvalue().splitlines():
            f.write(line.rstrip()+b"\n")
    with (folder/(name+".png")).open("xb") as f:
        fig.savefig(f, format="png", dpi=118)
    plt.close(fig)


def coverage(folder, stages):
    data = [load(stage) for stage in stages]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    fig.subplots_adjust(left=.147, right=.965, bottom=.206, top=.722, wspace=.37)
    title = "Historical evidence coverage across cache designs"
    fig.text(.027, .914, title, weight="bold", size=16)
    fig.text(.027, .852, "SafeMoveBench development   /   Hits among 342 actions with verifiable evidence   /   Two seeds shown separately", size=10)
    labels = ["F   Per action", "J   Shared vote", "K   Before action"]
    shapes = ["o", "s", "^"]
    for ax, grid, header in zip(axes, ["one", "four"],
                                ["A    One pixel per block", "B    Four pixels per block"]):
        ax.set_title(header, loc="left", color=INK, fontsize=12, weight="bold", pad=10)
        keys = ["H_1051", "H_2027", "Z_1051", "Z_2027", "prior"]
        ax.set_yticks(np.arange(5), ["H   1051", "H   2027", "Z   1051", "Z   2027", "Prior"])
        ax.set_ylim(4.55, -.55)
        ax.set_xlim(0, 348)
        ax.set_xticks([0, 100, 200, 300, 342])
        ax.grid(axis="x", color="#DFE6EC", zorder=0)
        ax.tick_params(length=0, pad=8)
        for j, key in enumerate(keys):
            for i, stage in enumerate(data):
                value = stage[key+"_"+grid]["hits"]
                y = j+(i-(len(data)-1)/2)*.25
                color = [BLUE, TEAL, BRICK][i]
                ax.plot(value, y, shapes[i], color=color, ms=5.3,
                        label=labels[i] if not j else None, zorder=3)
                ax.text(value-7 if value > 315 else value+7, y, str(value),
                        va="center", ha="right" if value > 315 else "left", color=color, fontsize=8)
    axes[0].legend(loc="upper left", bbox_to_anchor=(-.36, -.19), ncol=len(stages),
                   frameon=False, handlelength=1, columnspacing=2)
    fig.text(.027, .026, "F budgets 144 old pixels per action. J and K budget 144 per history. H = DiT state, Z = VAE latent. Hits do not imply collision.", size=9)
    save(fig, folder, "coverage")


def decisions(folder):
    rows = load("H")
    fig, ax = plt.subplots(figsize=(10.1, 4.25))
    fig.subplots_adjust(left=.228, right=.96, bottom=.235, top=.715)
    keys = ["H_1051_one", "H_2027_one", "H_1051_four", "H_2027_four", "prior_one", "greedy_four"]
    fig.text(.032, .884, "Disagreement replay depends on one scene", size=16, weight="bold")
    fig.text(.032, .802, "Additional false alarms on FREE actions when a verified historical change switches the physical-input alert to H", size=10)
    ax.axvline(0, color=INK, lw=.9)
    ax.set_yticks(range(len(keys)), ["H 1051   /   1 px", "H 2027   /   1 px", "H 1051   /   4 px",
                                    "H 2027   /   4 px", "Prior   /   1 px", "Greedy   /   4 px"])
    for j, k in enumerate(keys):
        row = rows[k]["fixed"]["P_switch_H"]
        a = row["total"][2]
        b = a-row["by_scene"][0][2]
        ax.plot([a, b], [j, j], color="#BCCAD4", lw=2, zorder=0)
        for pos, marker, col, name, off, ha in [(a, "o", TEAL, "All scenes", -.62, "right"),
                                                (b, "s", BRICK, "Without scene 0", .62, "left")]:
            ax.plot(pos, j, marker, color=col, label=None if j else name)
            ax.text(pos+off, j, f"{pos:+d}" if pos else "0", va="center", ha=ha, size=10, color=col)
    ax.set_xlim(-16, 16)
    ax.set_ylim(len(keys)-.5, -.5)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.legend(loc="upper left", bbox_to_anchor=(-.28, -.08), ncol=2, frameon=False)
    fig.text(.032, .039, "Negative = fewer false alarms. The four H rows each add 7 BLOCK alerts and lose 4 on the full panel. No action was executed.", size=9)
    save(fig, folder, "disagreement")


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    coverage(dest, ("F", "J", "K"))
    decisions(dest)
