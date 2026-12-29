"""Same-history success and failure. Descriptive example chosen after scoring."""
from html import escape
from pathlib import Path
import sys

import numpy as np

from recount import BASE, MAIN, read, verify

INK, GRAY, GREEN, RED = "#152f46", "#41596e", "#00685f", "#b13822"
CURVES = ((BASE, "原 B33", "#476b8b"), ("thin_a", "上轮混合", "#9a6111"),
          (MAIN, "冻结 B + 时间残差", GREEN))


def diagram():
    rows = [r for r in read("scores") if r["panel"] == "warp" and
            r["layout"] == "455101" and r["state"] == "VU"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="585" viewBox="0 0 1180 585">',
           '<title>同一段历史中的两条路径</title>',
           '<desc>布局 455101，近柱位于 V，远柱位于 U。新读出修复 V 的漏放，却提前拒绝 U。</desc>',
           '<rect width="1180" height="585" fill="#ffffff"/>',
           '<g font-family="Inter,Arial,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']

    def label(x, y, text, size=16, color=INK, anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" '
                   f'font-size="{size}" text-anchor="{anchor}">{escape(text)}</text>')

    def line(x, y, a, b, color, width=1, dash=""):
        svg.append(f'<path d="M{x} {y} L{a} {b}" stroke="{color}" stroke-width="{width}" '
                   f'stroke-dasharray="{dash or "none"}"/>')

    label(28, 38, "同一段历史，向两条路各走 0.6 米", 26, weight=700)
    label(30, 70, "变速组 455101 · VU　近柱在 V 路，远柱在 U 路。只评估候选动作，未真实执行。", 16, GRAY)
    for start, (k, name, color) in zip((30, 213, 411), CURVES):
        line(start, 103, start+34, 103, color, 3)
        label(start+47, 109, name, 16, color, weight=600)
    line(733, 103, 767, 103, "#795d69", 1.8, "5 4")
    label(780, 109, "报警线 0.5", 16, GRAY)
    label(1150, 109, "阴影表示该长度已碰撞", 15, GRAY, "end")

    for j, q in enumerate(("V", "U")):
        data = sorted([r for r in rows if r["path"] == q], key=lambda r: float(r["end_m"]))
        assert [int(r["block"]) for r in data] == ([0, 1, 1] if q == "V" else [0, 0, 1])
        left = 28+j*580
        label(left+5, 157, q+" 路　"+("前 0.6 米内就有碰撞" if j == 0 else "前 0.6 米安全，继续走到 0.8 米会碰撞"),
              20, weight=700)
        X = [left+103, left+290, left+477]
        y = lambda v: 406-205*v
        for i, x in enumerate(X):
            if int(data[i]["block"]):
                svg.append(f'<rect x="{x-55}" y="201" width="110" height="205" rx="2" fill="#fceae6"/>')
            label(x, 431, data[i]["end_m"]+" m", 15, GRAY, "middle", 600 if i == 1 else 400)
        for val in (0., .5, 1.):
            line(left+48, y(val), left+532, y(val), "#795d69" if val == .5 else "#d1dce5",
                 1.4, "5 4" if val == .5 else "")
            label(left+38, y(val)+5, f"{val:.1f}", 14, GRAY, "end")
        label(left+5, 186, "累计风险", 14, GRAY)
        for n, (key, name, color) in enumerate(CURVES):
            risk = 1-np.cumprod([1-float(r[key]) for r in data])
            for i in range(2):
                line(X[i], y(risk[i]), X[i+1], y(risk[i+1]), color, 3 if n == 2 else 2)
            for i, x in enumerate(X):
                svg.append(f'<circle cx="{x}" cy="{y(risk[i])}" r="4.5" stroke="#fff" '
                           f'stroke-width="1.2" fill="{color}"/>')
            x = left+16+177*n
            label(x, 463, name, 14, color)
            label(x, 489, f"{risk[1]:.4f}", 20, color, weight=700)
        label(left+15, 525, "0.6 米　"+("补回原来漏掉的危险" if not j else "把后段的危险提前报出"),
              18, GREEN if not j else RED, weight=700)
    line(589, 140, 589, 530, "#d5e0e8")
    label(30, 565, "表下数字为 0.6 米的累计风险。折线连接三个离散候选长度，点间没有独立采样。该例用于解释错误，完整计数见九状态表。", 15, GRAY)
    return "\n".join(svg+["</g></svg>"])


if __name__ == "__main__":
    verify()
    with Path(sys.argv[1]).open("x", encoding="utf-8") as f:
        print(diagram(), file=f)
