"""Render the main paired intervals and a standalone trace explorer from the sealed files."""
from collections import defaultdict
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import sys

from relations import chart as relation_chart

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"
W, H = 1440, 1060
INK, MID, GREY = "#132f46", "#476275", "#718391"
JADE, BLUE, RUST = "#007866", "#4062a5", "#ae4523"
P = ("warp", "uniform")
STEPS = ("first", "middle", "last", "last-middle")
STEP_ZH = ("首段", "中段", "后段", "后段 − 中段")
BRANCHES = ("27.reg", "27.cam", "33.reg", "33.cam")


def rows(name):
    with (DATA/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def number(x):
    if x == 0:
        return "0"
    return (f"{x:+.4f}" if abs(x) > .001 else f"{x:+.2e}").replace("-", "−")


def chart():
    source = {(r["panel"], r["contrast"], r["segment"], r["metric"]):
              [float(r[k]) for k in ("estimate", "lo", "hi")] for r in rows("intervals")}
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
             '<title id="title">E4.56　同路远柱对不同路段的影响</title>',
             '<desc id="desc">变速和匀速在同一批布局上配对。各图独立横轴，横线为按布局重采样的区间。</desc>',
             '<rect width="100%" height="100%" fill="#f5f7f8"/>',
             '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">']

    def label(x, y, text, size=20, color=INK, weight=400, anchor="start"):
        lines.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>')

    def line(x, y, a, b, color="#d5e0e6", width=1):
        lines.append(f'<path d="M{x:.2f} {y:.2f} L{a:.2f} {b:.2f}" stroke="{color}" '
                     f'stroke-width="{width}" fill="none" stroke-linecap="round"/>')

    label(48, 48, "LECS    /    E4.56      ·      HY-WorldPlay      /      24 个配对布局", 19, JADE, 600)
    label(46, 104, "同路远柱移入后，哪一段的判断发生了变化？", 39, INK, 700)
    label(48, 144, "两种背景和两种方向等权。柱子移入本路后，到 0.6 米仍可停下，继续至 0.8 米才发生首次穿透。", 21, MID)
    for i, (name, col) in enumerate((("变速 · 主检验", JADE), ("匀速 · 配对复核", BLUE))):
        x = 1016+i*184
        line(x, 42, x+30, 42, col, 3)
        lines.append(f'<circle cx="{x+15}" cy="42" r="5.5" fill="{col}"/>')
        label(x+38, 49, name, 18, col, 600)

    def panel(x, y, title, note, specs):
        lines.append(f'<rect x="{x}" y="{y}" rx="14" width="660" height="363" '
                     'fill="#fff" stroke="#dde6eb"/>')
        label(x+24, y+39, title, 24, INK, 700)
        label(x+24, y+72, note, 18, MID)
        left, right = x+156, x+512
        scan = [v for p in P for _, c, s, f in specs for v in source[p, c, s, f]]
        lim = max(map(abs, scan))
        if lim <= 0:
            raise ValueError("degenerate axis")
        lo, hi = min(0., min(scan))-.08*lim, max(0., max(scan))+.08*lim

        def at(z):
            return left+(z-lo)/(hi-lo)*(right-left)
        for j in range(4):
            line(left+j*(right-left)/3, y+94, left+j*(right-left)/3, y+309, "#edf1f4")
        for j, (text, contrast, step, field) in enumerate(specs):
            cy = y+120+j*54
            if j == 3 and step == "last-middle" and specs[0][2] == "first":
                lines.append(f'<rect x="{x+11}" y="{cy-26}" width="638" height="51" rx="6" fill="#f2f8f8"/>')
            label(x+23, cy+7, text, 19, INK, 500)
            for h, (p, col) in enumerate(zip(P, (JADE, BLUE))):
                m, a, b = source[p, contrast, step, field]
                v = cy-10+21*h
                line(at(a), v, at(b), v, col, 3)
                for tick in (a, b):
                    line(at(tick), v-3, at(tick), v+3, col, 1.5)
                lines.append(f'<circle cx="{at(m):.2f}" cy="{v}" r="5.5" fill="{col}"/>')
                label(x+636, v+6, number(m), 17, col, 600, "end")
        line(at(0), y+93, at(0), y+311, "#8296a5", 1.4)
        line(left, y+315, right, y+315)
        label(left, y+342, number(lo), 16, GREY)
        label(right, y+342, number(hi), 16, GREY, 400, "end")
        if left+85 < at(0) < right-85:
            label(round(at(0)), y+342, "0", 16, MID, 500, "middle")

    def by_step(key):
        return [(s, "far_on", t, key) for s, t in zip(STEP_ZH, STEPS)]

    panel(46, 175, "A    全部更新对风险头的作用", "冻结读出在该段的 logit 差，含基准和时间修正。", by_step("total"))
    panel(734, 175, "B    跨时间槽的相对消息", "块 27 和 33，两支、全部头。已扣除公共分配。", by_step("cross"))
    fields = (("相对权重", "preference"), ("值内容", "value"),
              ("公共项", "pool_cross"), ("同槽相对项", "same"))
    panel(46, 556, "C    跨槽变化由什么构成？", "后段减中段。前两行相加等于 B 末行，后两行为对照。",
          [(label, "far_on", "last-middle", key) for label, key in fields])
    fields = (("全部 · 窗口", "total_window"), ("全部 · 读出", "total_head"),
              ("跨槽 · 窗口", "cross_window"), ("跨槽 · 读出", "cross_head"))
    panel(734, 556, "D    同一路径，后段减中段", "探索性拆分。每两行相加分别等于 A、B 末行。",
          [(label, "window_both", "last-middle", key) for label, key in fields])
    label(49, 961, "点为均值，线为 95% 布局重采样区间。四幅图的横轴范围独立。正值代表沿冻结评分方向抬高分段风险。", 20, MID)
    label(49, 998, "首段 0–0.4 米，中段 0.4–0.6 米，后段 0.6–0.8 米。只有 B 的变速后段与后段减中段用于主要方向判断。", 20, MID)
    label(49, 1034, "这是同一批已见历史的分数分解。内部消息仍混合多种线索，不能从时槽直接推出物体身份或决策因果。", 19, RUST, 500)
    lines.append("</g></svg>")
    return "\n".join(lines)+"\n"


def bundle():
    # Embed the unrounded scores. Only the display labels are rounded.
    cells = defaultdict(dict)
    for row in rows("layers"):
        i = int(row["layer"])
        key = (row["panel"], int(row["layout"]), int(row["segment"]))
        item = cells[key]
        if i == 0:
            item["series"] = [[float(row["input_b"]), float(row["input_c"])]]
        if len(item["series"]) != i+1:
            raise ValueError("missing layer")
        item["series"].append([float(row["sum_b"]), float(row["sum_c"])])
    for r in rows("links"):
        k = (r["panel"], int(r["layout"]), int(r["segment"]))
        slot = BRANCHES.index(r["branch"])*16+int(r["receiver"])*4+int(r["sender"])
        vals = [float(r[f+"_"+s]) for f in ("preference", "value", "order") for s in "bc"]
        node = cells[k].setdefault("links", [])
        if slot != len(node):
            raise ValueError("link ordering")
        node.append(vals)
    for row in rows("pairs"):
        if row["post"] != "far" or row["move"] != "on" or row["bg"] == "q":
            continue
        key = (row["panel"], int(row["layout"]), int(row["segment"]))
        entry = cells[key].setdefault("cases", {})
        fields = ("before_risk", "after_risk", "after_risk_b", "total", "cross", "gap_ref")
        entry[row["query"]+row["bg"]] = [float(row[f]) for f in fields]
    if len(cells) != 144 or not all(len(u["series"]) == 35 and len(u["links"]) == 64
                                    and len(u["cases"]) == 4 for u in cells.values()):
        raise ValueError("explorer coverage")
    data = {"/".join(map(str, k)): v for k, v in cells.items()}
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def main(out):
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        pin, name = line.split()
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest() != pin:
            raise ValueError("stale "+name)
    body = (ROOT/"explorer.in.html").read_text()
    if body.count("__FLOW_DATA__") != 1:
        raise ValueError("template")
    for name, data in (("evidence.svg", chart()), ("relations.svg", relation_chart(rows)),
                       ("explorer.html", body.replace("__FLOW_DATA__", bundle()))):
        with (out/name).open("x") as stream:
            stream.write(data)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
