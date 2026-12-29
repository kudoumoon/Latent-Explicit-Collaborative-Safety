"""Run a public C5 recount, evaluate development JSONL or expand the planned ablations."""
import argparse
import csv
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from wms.study.evaluation import Case, Outcome, require
from wms.study.reporting import digest, export, external, score, strict_json, write_json

CONFIG = ROOT / "configs/cpu_study"
RESULTS = ROOT / "docs/cpu_study/results/T4"


def matrix():
    plan = strict_json((CONFIG/"main_design.json").read_bytes())
    require(plan["mode"] == "design_only" and plan["must_lock_before_release"], "unsafe mode")
    expanded = []
    for name, specification in plan["ablations"].items():
        axes = specification["axes"]
        require(bool(axes) and all(axes.values()) and specification["fixed"], "incomplete ablation")
        for index, values in enumerate(product(*axes.values())):
            expanded.append(dict(key=f"{name}-{index:02d}", type=specification["type"],
                                 settings=dict(zip(axes, values)), fixed=specification["fixed"],
                                 semantics={k: v for k, v in specification.items() if k.startswith("off_")},
                                 design_sha256=digest(CONFIG/"main_design.json")))
    return expanded


def replay():
    with (RESULTS/"panel.csv").open() as f:
        for r in csv.DictReader(f):
            yield Case(r["request"], "family-"+str(int(r["group"])//4), r["group"],
                       r["history"], r["side"]+"-"+r["prefix"], 400+int(r["prefix"])*200,
                       r["truth"], r["V3"], None)


def scores():
    with gzip.open(RESULTS/"traces.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            yield Outcome(r["request"], r["arm"], r["final"], int(r["blocks"]))


def render(report, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    matplotlib.rcParams.update({"svg.hashsalt": "LECS_C5", "font.family": "DejaVu Sans",
                                "font.size": 10, "axes.spines.top": False,
                                "axes.spines.right": False, "axes.spines.left": False})
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.25), gridspec_kw={"width_ratios": [1.18, 1]})
    fig.subplots_adjust(left=.072, right=.971, bottom=.246, top=.716, wspace=.24)
    ink = "#15283e"
    fig.text(.032, .925, "LECS    /    C5 DEVELOPMENT REPLAY", color="#16675f", size=10, weight="bold")
    fig.text(.032, .845, "What did each physical review buy?", color=ink, size=19, weight="bold")
    fig.text(.032, .787, "1,008 requests   ·   396 penetrations   ·   568 free movements   ·   44 contacts",
             color="#40576b", size=10)
    family = {"geometry": "#b45a26", "pixels": "#7052a5", "clearance": "#007c70",
              "delta_old": "#1d61a5"}
    left, right = ax
    for a in ax:
        a.grid(axis="y", color="#dbe4e9", linewidth=.75)
        a.spines["bottom"].set_color("#b6c5ce")
        a.tick_params(axis="both", length=0, pad=7, labelcolor=ink)
        a.set_axisbelow(True)
    left.set_ylim(-1, 30)
    left.set_yticks([0, 4, 8, 12, 16, 20, 24, 28])
    left.set_xlim(-5, 160)
    left.set_xlabel("Paid blocks across requests", color=ink, labelpad=8)
    left.set_ylabel("Unsafe approvals (of 396)", color=ink, labelpad=7)
    for head, color in family.items():
        for i, tag in enumerate(("risk", "source")):
            points = Counter()
            for s in (6801, 6802, 6803):
                cells = report[f"{tag}/{head}{s}"]["summary"]["counts"]
                points[cells["units"], cells["PENETRATION/PASS"]] += 1
            for (x, y), n in points.items():
                left.scatter([x], [y], s=42*n, marker=("o", "^")[i],
                             color=color if i else "white", linewidths=1.45, edgecolors=color)
    left.scatter([0], [28], marker="x", s=56, color=ink)
    left.text(4, 27, "V3", color=ink)
    left.text(78, 20, "circle   risk gate\ntriangle   site gate", color="#50697b", size=9)
    right.set_xlim(-.4, 4.4)
    right.set_ylim(-.6, 5.2)
    right.set_xticks(range(5), ["Center", "Geo.", "Pixels", "Clear.", "Delta"])
    right.set_yticks(range(5))
    right.set_xlabel("One block per original V3 permission", labelpad=8, color=ink)
    right.set_ylabel("Unsafe approvals (of 396)", color=ink, labelpad=7)
    for i, (head, color) in enumerate([("center", ink), *family.items()], 0):
        for s, offset in zip((6801, 6802, 6803), (-.14, 0., .14)):
            if not i and offset:
                continue
            arm = f"always/{head}{s}" if i else head
            cells = report[arm]["summary"]["counts"]
            right.scatter(i+offset, cells["PENETRATION/PASS"], s=56, color=color, zorder=4)
    right.text(2.95, 4.35, "640 blocks each", ha="center", color="#50697b", size=10)
    handles = [Line2D([], [], color=v, lw=3, label=k) for k,v in family.items()]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.026,.058),
               ncol=4, frameon=False, handlelength=1.2)
    fig.text(.032, .035, "Seeds 6801–6803 may overlap. No legal moves rejected. No unresolved requests."
             "  Offline decisions only.", color="#50697b", size=9)
    fig.savefig(folder/"review.svg", metadata={"Date": None})
    path = folder/"review.svg"
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")
    fig.savefig(folder/"preview.png", dpi=130)
    plt.close(fig)


def development(out, chart):
    config = CONFIG/"c5.json"
    cfg = strict_json(config.read_bytes())
    require(cfg["mode"] == "recount", "invalid use of the development adapter")
    limits = dict(cfg["fixed_caps"])
    limits.update({f"{k}/{h}{s}": v for k, v in cfg["reader_caps"].items()
                   for h in cfg["heads"] for s in cfg["seeds"]})
    pins = strict_json((RESULTS/"runs.json").read_bytes())
    require([p["start"]["purpose"] for p in pins] == ["development", "reproduction"]
            and all(p["receipt"]["exit"] == 0 for p in pins)
            and len({p["start"]["head"] for p in pins}) == 1, "missing T4 receipts")
    files = ("panel.csv", "traces.csv.gz", "summary.json")
    for f in files:
        require(all(rec["receipt"]["files"][f] == digest(RESULTS/f) for rec in pins), "T4 drift")
    report = score(replay(), scores(), limits, cfg["baseline"], cfg["draws"], cfg["seed"])
    original = strict_json((RESULTS/"summary.json").read_bytes())["arms"]
    require(set(report) == set(original), "changed arms")
    for a, data in report.items():
        s = data["summary"]
        for k, n in original[a].items():
            if k == "corrected":
                value = s["transitions"].get("PENETRATION/PASS/REJECT", 0)
            elif k == "rows":
                value = s["n"]
            else:
                value = s["counts"]["units" if k == "blocks" else k]
            require(n == value, f"summary drift {a} {k}")
    out.mkdir(exist_ok=False, parents=True)
    export(out, report)
    write_json(out/"inputs.json", dict(configuration=digest(config),
                                       receipts={f: digest(RESULTS/f) for f in files}))
    write_json(out/"ablation_design.json", matrix())
    if chart:
        render(report, out)
    print(f"Reconciled all {len(report)} arms. Six paired development clusters. No formal test.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    public = commands.add_parser("recount")
    public.add_argument("--chart", action="store_true")
    public.add_argument("--out", type=Path, required=True)
    commands.add_parser("design")
    custom = commands.add_parser("score")
    for k in ("config", "assignments", "outcomes", "out"):
        custom.add_argument("--"+k, type=Path, required=True)
    args = cli.parse_args()
    if args.command == "design":
        print(json.dumps(matrix(), indent=2))
    elif args.command == "recount":
        development(args.out, args.chart)
    else:
        external(args.config, args.assignments, args.outcomes, args.out)


if __name__ == "__main__":
    main()
