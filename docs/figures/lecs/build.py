"""Build LECS paper figures from Git objects only. No simulator or model imports."""

import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from subprocess import check_output
import sys
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, FancyArrowPatch, FancyBboxPatch
import numpy as np

REV = "9191bb76e8de23edfe53d642f826eecff0d99cec"
ROOT = Path(__file__).resolve().parents[3]
RUNS = ["outputs/E2_15_cover/run_20261216_174937_748217", "outputs/E2_15_directed/run_20261216_175600_247659"]
if __name__ == "__main__" and (not __debug__ or len(sys.argv) != 2):
    raise SystemExit("Use python build.py OUTPUT_DIR with assertions enabled")
OUT = Path(sys.argv[1]) if __name__ == "__main__" else None
if OUT is not None:
    OUT.mkdir(parents=True, exist_ok=True)


def archive(run):
    def read(name):
        return check_output(["git", "show", f"{REV}:{run}/{name}"], cwd=ROOT)

    data = {}
    for line in read("records.sha256").decode().splitlines():
        h, name = line.split("  ")
        b = read(name)
        if sha256(b).hexdigest() != h:
            raise ValueError(f"Invalid hash for {run}/{name}")
        data[name] = b.decode()
    return data


def rows(data, name):
    return list(csv.DictReader(StringIO(data[name + ".csv"])))


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "LECS",
    }
)
ink, grey, grid = "#102D42", "#465F70", "#D5DFE4"
teal, pale, red, sand, violet = "#00796F", "#DEF2ED", "#C24621", "#FDEDE4", "#6B58AB"
white = "#FFFFFF"


def page(h):
    f = plt.figure(figsize=(14, h), facecolor=white)
    a = f.add_axes([0, 0, 1, 1], xlim=(0, 1400), ylim=(100 * h, 0))
    a.axis("off")
    return a


def label(a, x, y, s, size=13, color=ink, bold=False, align="left", **kw):
    a.text(x, y, s, ha=align, va="center", fontsize=size, color=color, fontweight="bold" if bold else "normal", **kw)


def line(a, x, y, u, v, c=grid, w=1, **kw):
    a.plot([x, u], [y, v], c=c, lw=w, **kw)


def arrow(a, x, y, u, v, c=ink, w=1.7):
    a.add_patch(
        FancyArrowPatch(
            (x, y), (u, v), color=c, arrowstyle="-|>", lw=w, mutation_scale=15, shrinkA=0, shrinkB=0, zorder=4
        )
    )


def box(a, x, y, w, h, fill, edge="none", r=8):
    a.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fill, edgecolor=edge, lw=1.1)
    )


def save(a, name):
    a.figure.savefig(OUT / (name + ".png"), dpi=180, metadata={"Software": "LECS"})
    plt.close(a.figure)


def architecture():
    a = page(5.0)
    label(a, 36, 40, "What can the agent know before moving?", 21, ink, True)
    label(a, 36, 90, "MEASURED   /   EXPLICIT MEMORY", 12, teal, True)
    line(a, 36, 109, 1354, 109)

    def node(x, y, w, head, detail, tint=pale, c=teal):
        box(a, x, y, w, 89, tint)
        label(a, x + w / 2, y + 29, head, 14, c, True, "center")
        label(a, x + w / 2, y + 61, detail, 12, ink, False, "center")

    node(36, 133, 238, "Observation", "RGB-D, pose, time")
    node(344, 133, 260, "Update once", "Surfaces + free cells")
    node(674, 133, 297, "Query each path", "Swept body + missing cells")
    node(1041, 133, 313, "Decision", "Pass   /   Reject   /   Defer", ink, white)
    # White foreground on the final dark node.
    a.texts[-1].set_color(white)
    for x in [274, 604, 971]:
        arrow(a, x + 6, 178, x + 63, 178, teal)
    box(a, 36, 253, 935, 50, "#EEF3F6")
    label(a, 55, 278, "Known motion intent", 13, ink, True)
    arrow(a, 279, 277, 332, 277)
    label(a, 353, 278, "Retention region", 13, grey)
    label(a, 558, 278, "Candidate action", 13, ink, True)
    arrow(a, 750, 277, 786, 277)
    label(a, 806, 278, "Path + body", 13, grey)
    for x in (452, 875):
        arrow(a, x, 253, x, 227, grey)
    label(a, 1197, 269, "Only executed motion", 12, ink, True, "center")
    label(a, 1197, 293, "enters the next update", 12, grey, False, "center")
    label(a, 36, 350, "OPEN QUESTION   /   COMPLEMENTARY EVIDENCE", 12, violet, True)
    line(a, 36, 369, 1354, 369)
    node(36, 390, 336, "DiT hidden states", "Available history only", "#F0EDFA", violet)
    node(471, 390, 399, "Same candidate and time", "Check both sources on one action", "#F0EDFA", violet)
    node(970, 390, 384, "Paired evaluation", "Which errors can each recover?", "#F0EDFA", violet)
    for x in [380, 878]:
        line(a, x, 434, x + 66, 434, violet, 1.5, ls="--")
        arrow(a, x + 66, 434, x + 83, 434, violet)
    save(a, "framework")


def mechanism():
    a = page(4.8)
    for x, n, h in [
        (36, "01", "Retain a local history"),
        (499, "02", "Choose surface evidence"),
        (960, "03", "Share free-space records"),
    ]:
        label(a, x, 35, n, 13, teal, True)
        label(a, x, 72, h, 17, ink, True)
        line(a, x, 103, x + 403, 103)
    x, y, s = 207, 245, 54
    rho = min(np.roots([4, 2.7, 0, -4 * 2.25**3]), key=lambda z: abs(z - 2)).real
    t = np.linspace(-np.pi / 2, np.pi / 2, 120)
    xx = np.r_[0.9 + rho * np.cos(t), -rho * np.cos(t)]
    yy = np.r_[rho * np.sin(t), -rho * np.sin(t)]
    a.fill(x + xx * s, y + yy * s, pale, ec=teal, lw=1.8)
    a.add_patch(Circle((x, y), s * 2.25, facecolor="none", edgecolor=grey, ls=(0, (4, 3)), lw=1.3))
    a.add_patch(Polygon([(x, y), (x - 100, y - 40), (x - 100, y + 40)], fc="#B2D6DD"))
    label(a, x - 61, y, "View", 11, ink, True, "center")
    a.scatter([x], [y], s=64, c=ink, zorder=5)
    arrow(a, x + 4, y, x + 0.9 * s, y)
    label(a, x + 14, y - 23, "Intent", 12, teal, True)
    line(a, 339, 191, 339, 290, red, 4)
    label(a, 334, 171, "Wall", 12, red, True, "center")
    label(a, 234, 405, "Top view  ·  fixed volume", 14, ink, True, "center")
    label(a, 234, 440, "Dashed circle = original 2.25 m radius", 12, grey, False, "center")
    # Side elevation, using 240 figure units per metre.
    box(a, 562, 129, 96, 240, pale, teal, 48)
    line(a, 610, 177, 610, 321, teal, 3)
    for v in [177, 321]:
        a.add_patch(Circle((610, v), 4, fc=teal))
    line(a, 708, 135, 708, 352, grey, 1.2, ls=":")
    for y, c, name in [(148, red, "p    above axis"), (249, teal, "q    on axis level")]:
        a.add_patch(Circle((708, y), 7, fc=c))
        label(a, 730, y, name, 12, c, True)
    line(a, 610, 177, 708, 148, red, 1.4, ls="--")
    line(a, 610, 249, 708, 249, teal, 1.4, ls="--")
    arrow(a, 774, 173, 774, 222, teal)
    label(a, 792, 199, "keep q", 12, teal)
    label(a, 700, 405, "Side view  ·  same xy", 14, ink, True, "center")
    label(a, 700, 440, "q can replace p for minimum clearance", 12, grey, False, "center")
    for i in range(7):
        for j in range(5):
            c = pale if i + j < 5 else "#E6E1F8"
            if (i, j) in [(0, 2), (4, 1), (3, 4), (6, 2)]:
                c = white
            box(a, 989 + i * 25, 160 + j * 32, 21, 28, c, grid, 3)
    label(a, 1074, 136, "Cell ages", 12, grey, True, "center")
    for y, c, fc, t in [(182, teal, pale, "t − 2"), (277, violet, "#E6E1F8", "t − 5")]:
        arrow(a, 1166, y, 1213, y, c)
        box(a, 1220, y - 27, 108, 54, fc)
        label(a, 1274, y, t, 14, c, True, "center")
    label(a, 1274, 136, "Cameras", 12, grey, True, "center")
    label(a, 1159, 349, "White cells have no support", 12, grey, False, "center")
    label(a, 1159, 405, "5 bits per observed cell", 14, ink, True, "center")
    label(a, 1159, 440, "128 B per source frame still in use", 12, grey, False, "center")
    save(a, "mechanism")


def compare(d):
    records, events = rows(d, "results"), rows(d, "events")
    summary = json.loads(d["summary.json"])["arms"]
    assert len(records) == 3840 and len(events) == 6720
    names = {
        "xy": "XY coverage",
        "column": "Column first",
        "symmetric": "Symmetric",
        "one": "Directed",
        "xy96": "XY · 96 slots",
        "one96": "Directed · 96",
        "pose": "Directed + pose",
        "zip": "Directed + zlib",
        "sparse": "Directed + 4 B",
        "fixed": "Fixed sphere + pose",
    }
    assert set(names) == set(summary)
    a = page(7.3)
    label(a, 35, 37, "How much does compression change a decision?", 21, ink, True)
    label(
        a,
        36,
        77,
        "E2.15-D02    /    12 paired layouts    /    19,520 B per state    /    lower values are better",
        13,
        grey,
    )
    for x, h in [(35, "Method"), (325, "Worst gap overestimate"), (825, "Unsafe passes"), (1192, "Free space")]:
        label(a, x, 132, h, 14, ink, True)
    for x, t in [
        (35, "Same budget"),
        (325, "Mean across layouts (mm)"),
        (825, "Out of 72 penetrations"),
        (1192, "Mean bytes"),
    ]:
        label(a, x, 162, t, 12, grey)
    for j, k in enumerate(names):
        y = 210 + 44 * j
        if k == "pose":
            box(a, 18, y - 21, 1364, 42, pale)
        rd = [v for v in records if v["arm"] == k]
        ev = [v for v in events if v["arm"] == k]
        assert len(rd) == 384 and len(ev) == 672
        worst = []
        for seed in sorted({r["seed"] for r in rd}):
            group = [r for r in rd if r["seed"] == seed]
            assert len(group) == 32
            worst.append(1000 * max(0, max(float(v["gap"]) - float(v["ref_gap"]) for v in group)))
        err = np.mean(worst)
        n = sum(v["truth"] == "PENETRATION" and v["decision"] == "PASS" for v in rd)
        cost = np.mean([int(e["free_bytes"]) for e in ev])
        assert len(worst) == 12 and np.isclose(err, summary[k]["mean_max_mm"])
        assert n == summary[k]["all"]["leak"] and np.isclose(cost, summary[k]["mean_free"])
        assert sum(v["truth"] == "PENETRATION" for v in rd) == 72
        common = sum(v["truth"] == "PENETRATION" and v["decision"] == v["ref_decision"] == "PASS" for v in rd)
        assert common == 8 and sum(v["decision"] != v["ref_decision"] for v in rd) == n - common
        label(a, 35, y, names[k], 13, teal if k == "pose" else ink, k == "pose")
        line(a, 325, y, 696, y, grid, 1, zorder=1.05)
        a.add_patch(Rectangle((325, y - 6.5), err / 40 * 371, 13, zorder=1.1, fc=teal if k == "pose" else "#50778B"))
        label(a, 776, y, f"{err:.3f}", 13, ink, k == "pose", "right")
        a.add_patch(Rectangle((825, y - 6.5), common * 10.5, 13, fc="#91A7B1"))
        a.add_patch(Rectangle((825 + common * 10.5, y - 6.5), (n - common) * 10.5, 13, fc=red))
        label(a, 825 + n * 10.5 + 12, y, str(n), 13, ink, k == "pose")
        label(a, 1303, y, f"{cost:,.1f}", 13, ink, k == "pose", "right")
    for x, t in [(325, "0"), (510.5, "20"), (696, "40")]:
        label(a, x, 642, t, 11, grey, False, "center")
    line(a, 35, 665, 1360, 665)
    label(a, 35, 699, "Gap is measured against each method’s uncapped reference.", 12, grey)
    for x, c, t in [(805, "#91A7B1", "Also missed by reference"), (1123, red, "Additional misses")]:
        box(a, x, 691, 16, 16, c, r=2)
        label(a, x + 24, 699, t, 12, ink)
    save(a, "comparison")


def cases(d):
    data = json.loads(d["inputs.json"])
    results = rows(d, "results")
    a = page(5.8)
    for offset, seed, title in [
        (0, 215112, "A retained point changes the verdict"),
        (695, 215102, "The reference also misses the rail"),
    ]:
        (m,) = [v for v in data if v["seed"] == seed and v["world"] == "wall" and v["panel"] == "rail"]
        vals = {
            v["arm"]: v
            for v in results
            if int(v["seed"]) == seed and v["world"] == "wall" and v["panel"] == "rail" and v["cid"] == "edge"
        }
        r = vals["pose"]
        label(a, offset + 40, 31, f"SEED  {seed}    /    OVERHEAD RAIL", 12, teal, True)
        label(a, offset + 40, 70, title, 16, ink, True)
        line(a, offset + 40, 97, offset + 659, 97)
        x0, y0 = offset + 365, 213 if seed == 215112 else 317

        def xy(x, y):
            return x0 + 139 * x, y0 - 139 * y

        for j, (x, y, z, u, v, h) in enumerate(m["solids"]):
            a.add_patch(Rectangle(xy(x, v), 139 * (u - x), 139 * (v - y), fc=red if j == 3 else "#BFCCD4"))
        a.add_patch(Polygon([xy(0, 0), xy(0.84, 0.41), xy(0.84, -0.41)], fc="#D9E9F1"))
        label(a, x0 + 83, y0, "View", 11, ink, True, "center")
        tx, ty = xy(*m["paths"]["edge"][-1][:2])
        line(a, x0, y0, tx, ty, teal, 40.032, alpha=0.16, solid_capstyle="round")
        arrow(a, x0, y0, tx, ty, teal, 2.3)
        a.add_patch(Circle((x0, y0), 6, fc=ink, zorder=5))
        a.add_patch(Circle((tx, ty), 27.8, ec=teal, fc="none", lw=1.1))
        for j, (s, g) in enumerate(
            [("Analytic", r["true_gap"]), ("Uncapped", r["ref_gap"]), ("XY", vals["xy"]["gap"]), ("V3", r["gap"])]
        ):
            x = offset + 109 + 157 * j
            label(a, x, 442, s, 12, grey, False, "center")
            label(a, x, 475, f"{float(g) * 1000:+.2f}", 16, ink, True, "center")
            label(
                a,
                x,
                509,
                "PENETRATION" if float(g) < -0.001 else "FREE" if float(g) > 0.001 else "CONTACT",
                10.5,
                teal if float(g) < -0.001 else red,
                True,
                "center",
            )
        assert abs(float(r["true_gap"]) - m["truth"]["edge"]) < 1e-10
    line(a, 700, 24, 700, 521)
    line(a, 40, 536, 1355, 536)
    label(
        a,
        40,
        558,
        "Plan view   /   arrow = proposed motion   /   orange = rail footprint   /   signed clearance in mm includes height",
        12,
        grey,
    )
    save(a, "cases")


if __name__ == "__main__":
    d1, d2 = map(archive, RUNS)
    assert len(rows(d1, "results")) == 2688
    architecture()
    mechanism()
    compare(d2)
    cases(d2)
