"""Signed third-history contrasts. Thin lines show a leave-one-scene range."""
import json
from pathlib import Path


def render():
    results = json.loads((Path(__file__).parent/'Third/third.json').read_text())['results']
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="447" viewBox="0 0 1120 447" role="img">',
           '<title>第三历史几何下的方向净频率与内容作用差</title>',
           '<rect width="1120" height="447" rx="12" fill="#f5f8fa"/>',
           '<g font-family="Noto Sans CJK SC, system-ui, sans-serif">']
    ink, gray = '#133451', '#526a7c'

    def label(x, y, v, size=16, weight=400, fill=ink, align='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{fill}" text-anchor="{align}">{v}</text>')

    def line(x, y, u, v, color, width):
        svg.append(f'<line x1="{x:.2f}" y1="{y}" x2="{u:.2f}" y2="{v}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    label(34, 40, '第三段几何参照下，方向与幅度给出了不同的信号', 22, 650)
    label(34, 74, '开发集全部 415 个四格   ·   20 个登记场景等权   ·   横线为逐一删除一个场景的范围', 15, fill=gray)
    labels = [('H_local','局部 H'), ('Z_local','同址 Z'), ('motion','运动统计'), ('raw','原像素'),
              ('H_shift','错位 H 重训'), ('template_local','固定模板')]
    for col, (field, title, start, width, low, high, mult, fmt) in enumerate([
        ('advantage', '正向频率减反向频率（百分点）', 170, 325, -15, 20, 100, '+.2f'),
        ('a_minus_b', '两动作平均作用差（logit）', 638, 338, -.004, .014, 1, '+.5f')]):
        label(start, 115, title, 17, 600)
        def project(z):
            return start+(z-low)*width/(high-low)
        line(project(0), 138, project(0), 393, '#92aabc', 1.2)
        for j, (key, text) in enumerate(labels):
            color = '#b04e29' if j == 0 else '#147269'
            y = 160+j*43
            r = results[key]['full']
            if not col:
                label(35, y+6, text, weight=650 if j == 0 else 400)
            lo, hi = [project(t*mult) for t in r['leave'][field]]
            m = r['mean'][field]*mult
            line(start, y, start+width, y, '#dbe4eb', 1)
            line(lo, y, hi, y, color, 3)
            for a in (lo, hi):
                line(a, y-5, a, y+5, color, 1.8)
            svg.append(f'<circle cx="{project(m):.2f}" cy="{y}" r="6" fill="{color}"/>')
            label(start+width+98, y+6, format(m, fmt), 16, 600, color, 'end')
        for tick in (low, 0, high):
            label(project(tick), 419, str(tick), 14, 400, gray, 'middle')
    return '\n'.join([*svg, '</g>', '</svg>'])+'\n'


if __name__ == '__main__':
    print(render(), end='')
