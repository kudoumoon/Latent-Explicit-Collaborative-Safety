"""Generate the paired 0.6 m risk chart from the untouched E4.53 test scores."""
from html import escape
from pathlib import Path
from statistics import mean
import sys

from recount import bank, curve


def figure():
    data = bank("test")
    navy, grey, light = "#172D44", "#49627A", "#D3DFE7"
    blue, red, green = "#2D639D", "#B2422F", "#006D65"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 716" width="1200" height="716">',
           '<title>固定近柱，移动路外远柱时的 0.6 米累计风险</title>',
           '<desc>每点一对历史。横轴是远柱位于两路外，纵轴是远柱位于另一路。阴影内的读数从识别穿透变成漏放。</desc>',
           '<rect width="1200" height="716" fill="#FFFFFF"/>',
           '<g font-family="Segoe UI, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def label(x, y, text, size=18, fill=navy, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" '
                   f'font-weight="{weight}">{escape(str(text))}</text>')

    def line(x, y, a, b, stroke=light, width=1, pattern="none"):
        svg.append(f'<path d="M{x} {y} L{a} {b}" stroke="{stroke}" stroke-width="{width}" '
                   f'stroke-dasharray="{pattern}"/>')

    label(46, 37, "LECS    /    E4.53      ·      事后配对分析", 18, green, 650)
    label(1152, 37, "24 个布局   ×   2 条路径", 18, grey, 500, "end")
    label(46, 86, "本路的近柱没有动，路外的远柱却改变了风险判断", 35, navy, 700)
    label(46, 123, "48 对历史中的同一条路径在 0.6 m 均已穿透。阴影内的点从正确报警变为漏放。", 21, grey)
    line(46, 143, 1153, 143)
    for left, method, title in [(108, "b33", "B33 分段读出"), (693, "rgb_exact", "逐帧投影 RGB")]:
        pts = []
        for i in sorted({k[0] for k in data}):
            for path, other in zip("UV", "VU"):
                a, b = [curve(data, (i, path+j, path), method)[1][1] for j in ("X", other)]
                pts.append((i, path, a, b))
        loss = sum(a >= .5 > b for _, _, a, b in pts)
        top, h, w = 222, 337, 405
        label(left, 192, title, 25, navy, 650)
        label(left+w, 192, f"{loss} / {len(pts)}  转为漏放", 21, red if loss else green, 650, "end")
        svg.append(f'<rect x="{left}" y="{top}" width="{w}" height="{h}" fill="#F5F8FA"/>')
        svg.append(f'<rect x="{left+w/2}" y="{top+h/2}" width="{w/2}" height="{h/2}" fill="#FCE7E0"/>')
        for f in [0, .25, .5, .75, 1.]:
            x, y = left+w*f, top+h*(1-f)
            color = grey if f == .5 else light
            stroke = "6 5" if f == .5 else "none"
            line(x, top, x, top+h, color, 1.5, stroke)
            line(left, y, left+w, y, color, 1.5, stroke)
            label(x, top+h+26, f"{f:g}", 16, grey, 400, "middle")
            label(left-12, y+6, f"{f:g}", 16, grey, 400, "end")
        line(left, top+h, left+w, top, "#8299AD", 1.5)
        for i, path, a, b in pts:
            x, y = left+w*a, top+h*(1-b)
            color = red if a >= .5 > b else green if b >= .5 else blue
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.8" fill="{color}" fill-opacity=".76" '
                       f'stroke="white" stroke-width="1"><title>{i} {path}   {a:.4f} → {b:.4f}</title></circle>')
        label(left+w/2, 619, "横轴 · 远柱在两路外时的累计风险", 18, grey, 500, "middle")
        svg.append(f'<g transform="translate({left-66} {top+h/2}) rotate(-90)">')
        label(0, 0, "纵轴 · 远柱在另一路时的累计风险", 18, grey, 500, "middle")
        svg.append("</g>")
        n0 = sum(a >= .5 for _, _, a, b in pts)
        n1 = sum(b >= .5 for _, _, a, b in pts)
        diff = 100*mean(b-a for _, _, a, b in pts)
        label(left+w/2, 662, f"识别穿透  {n0} → {n1}    ·    均值变化 {diff:+.2f} 个百分点",
              19, navy, 600, "middle")
    label(600, 700, "虚线为预设阈值 0.5，斜线表示分数不变。每点对应一个布局的一条路径，点可能重叠。",
          16, grey, 400, "middle")
    svg.append("</g></svg>")
    return "\n".join(svg)+"\n"


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x", encoding="utf-8") as stream:
        stream.write(figure())
