"""Plot slot directions and all paired outcomes. Both views are exploratory."""
from collections import Counter
from html import escape
from math import fsum


def chart(rows):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1270" '
           'viewBox="0 0 1440 1270" role="img" aria-labelledby="title desc">',
           '<title id="title">E4.56　跨槽分数变化与提前报警</title>',
           '<desc id="desc">上图按时间槽分解后段减中段。下图每点是一组远柱移入对照。'
           '右上象限表示后段响应更强，在中段仍提前报警。</desc>',
           '<rect width="1440" height="1270" fill="#f4f7f8"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
    ink, neutral, teal, amber, blue = "#132f46", "#496578", "#007666", "#b24421", "#285699"

    def text(x, y, label, size=20, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def rule(x, y, x2, y2, color="#dbe4e9", width=1., dash="none"):
        svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                   f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def box(x, y, w, h, color, r=0, stroke="none"):
        svg.append(f'<rect x="{x}" y="{y}" rx="{r}" width="{w}" height="{h}" '
                   f'fill="{color}" stroke="{stroke}"/>')

    def val(v):
        return f"{v:+.4f}".replace("-", "−")

    def message(r):
        return sum(float(r[f+"_"+s]) for s in "bc" for f in ("preference", "value"))

    panels = ("warp", "uniform")
    trans = {}
    for row in rows("links"):
        tag, i, j = row["panel"], int(row["receiver"]), int(row["sender"])
        k = tag, i, j
        trans.setdefault(k, 0.)
        if int(row["segment"]) in (1, 2):
            trans[k] += (1. if row["segment"] == "2" else -1.)*message(row)/24.
    peak = max(abs(v) for (_, i, j), v in trans.items() if i != j)
    cases = {}
    for r in rows("pairs"):
        if r["post"] == "far" and r["move"] == "on" and r["bg"] in ("X", "r"):
            k = r["panel"], r["layout"], r["query"], r["before"], r["after"]
            step = int(r["segment"])
            cell = cases.setdefault(k, {})
            if step in cell or not int(r["at_risk"]) or int(r["y1"]) != int(step == 2):
                raise ValueError("duplicate or ineligible case")
            cell[step] = r
    if len(cases) != 192 or any(len(v) != 3 for v in cases.values()):
        raise ValueError("case coverage")
    text(47, 49, "LECS   /   E4.56      ·      内部关系与错误分析     /     探索性", 19, teal, 650)
    text(45, 104, "后段响应更强，仍可能在中段提前报警", 40, ink, 700)
    text(46, 145, "在本路移入远柱后，0.6 米处仍安全，延伸到 0.8 米才首次穿透。两个模板使用相同的 24 个布局。", 22, neutral)
    text(46, 203, "A   哪些时间槽之间的消息发生了变化？", 26, ink, 650)
    text(46, 239, "列是发送槽，行是接收槽。数字为跨槽相对项的后段减中段，单位为 logit。两图共用色阶，灰格为另列的同槽对照。", 19, neutral)
    text(46, 708, "B   将每组远柱移入前后的差值与真实报警对照", 26, ink, 650)
    text(46, 743, "每点对应一组历史对比。右侧表示后段响应较强，上半区表示中段累计风险已达 0.5。两个条件可同时成立。", 19, neutral)
    for index, p in enumerate(panels):
        x = 46+688*index
        title = ("变速 · 主模板", "匀速 · 配对复核")[index]
        box(x, 263, 660, 389, "#ffffff", 14, "#dee7eb")
        text(x+25, 307, title, 23, ink, 680)
        text(x+25, 354, "收＼发", 16, neutral)
        diag = 0.
        earlier, later = 0., 0.
        for i in range(4):
            text(x+131+83*i, 354, "槽 "+str(i), 17, neutral, 500, "middle")
            text(x+45, 403+i*57, "槽 "+str(i), 17, neutral, 500, "middle")
            for j in range(4):
                v = trans[p, i, j]
                if i == j:
                    diag += v
                elif i < j:
                    later += v
                else:
                    earlier += v
                a = min(1., (abs(v)/peak)**.6)
                stop = (176, 60, 24) if v > 0 else (25, 77, 147)
                c = "#%02x%02x%02x" % tuple(round(250+(t-250)*a) for t in stop)
                box(x+92+83*j, 371+57*i, 78, 51, "#eef2f5" if i == j else c, 6)
                text(x+131+83*j, 403+i*57, val(v), 16,
                     neutral if i == j else "#ffffff" if a > .64 else ink,
                     650 if a > .6 and i != j else 450, "middle")
        for i, (note, v) in enumerate((("较晚槽 → 较早槽", later), ("较早槽 → 较晚槽", earlier),
                                        ("全部跨槽", earlier+later), ("全部同槽", diag))):
            text(x+458, 356+i*65, note, 16, neutral)
            text(x+458, 383+i*65, val(v), 23, teal if i == 2 else ink, 650)
        box(x+25, 610, 14, 14, amber, 2)
        text(x+47, 624, "正向贡献", 16, neutral)
        box(x+158, 610, 14, 14, blue, 2)
        text(x+180, 624, "负向贡献", 16, neutral)
        text(x+318, 624, "块 27、33 合计，保留全部头", 16, neutral)
        box(x, 765, 660, 376, "#ffffff", 14, "#dee7eb")
        text(x+25, 805, title, 23, ink, 680)
        text(x+25, 839, "0.6 米累计风险", 16, neutral)
        xp = lambda slope: x+83+(slope+.10)/.35*540
        yp = lambda risk: 1065-risk*208
        box(xp(0), yp(1), xp(.25)-xp(0), yp(.5)-yp(1), "#fff1e8")
        for v in (0., .25, .5, .75, 1.):
            rule(xp(-.1), yp(v), xp(.25), yp(v), "#9a705c" if v == .5 else "#dce5e9",
                 1.5 if v == .5 else 1., "5 4" if v == .5 else "none")
            text(x+69, yp(v)+6, f"{v:.2f}", 15, neutral, 400, "end")
        for v in (-.10, -.05, 0., .05, .10, .15, .20, .25):
            rule(xp(v), yp(1), xp(v), yp(0), "#70869a" if not v else "#e2e8ec",
                 1.5 if not v else 1., "5 4" if not v else "none")
            text(xp(v), 1091, f"{v:.2f}".replace("-", "−"), 15, neutral, 400, "middle")
        counts, slopes = Counter(), []
        for (tag, layout, direction, before, after), case in sorted(cases.items()):
            if p != tag:
                continue
            u = float(case[2]["cross"])-float(case[1]["cross"])
            v = float(case[1]["after_risk"])
            if not (-.10 <= u <= .25 and 0 <= v <= 1):
                raise ValueError("point outside plot")
            counts[v >= .5, u > 0] += 1
            slopes.append(u)
            desc = f"{layout} {direction} {before}→{after}  Δ {u:+.6f}  R {v:.6f}"
            color = amber if v >= .5 else teal
            svg.append(f'<circle cx="{xp(u):.3f}" cy="{yp(v):.3f}" r="4.9" fill="{color}" '
                       f'stroke="#fff" stroke-width=".8" fill-opacity=".77"><title>{escape(desc)}</title></circle>')
        if len(slopes) != 96 or abs(fsum(slopes)/96-earlier-later) > 1e-10:
            raise ValueError("slot sum")
        n, both = counts[True, False]+counts[True, True], counts[True, True]
        text(x+632, 805, f"{n} 次提前报警中，{both} 次后段响应更强", 18, amber, 650, "end")
        text(x+632, 839, f"共 96 对，{both+counts[False, True]} 对在零线右侧", 16, neutral, 500, "end")
        text(x+354, 1123, "跨槽相对项，后段减中段（logit）", 17, neutral, 500, "middle")
    text(47, 1193, "所有槽都来自决策前已观察的同一个 13 帧历史块。槽号表示计算位置，较大槽号发向较小槽号仍只使用过去观测。", 19, neutral)
    text(47, 1233, "每个布局包含四组相互关联的对照。图中两轴的单位不同，跨槽贡献只是完整分段分数中的一部分。", 19, neutral)
    svg.append("</g></svg>")
    return "\n".join(svg)+"\n"
