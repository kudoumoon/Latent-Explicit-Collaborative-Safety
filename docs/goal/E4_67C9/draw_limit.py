"""Development-only exact feasibility and matched errors, not prediction rates."""
import json
from pathlib import Path


def render():
    folder = Path(__file__).resolve().parent
    cap = json.loads((folder/'Limit/ceiling.json').read_text())
    audit = json.loads((folder/'Shape/shapes.json').read_text())
    ink, muted, teal, accent = '#193952', '#536979', '#07766a', '#ae462b'
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="480" viewBox="0 0 1120 480">',
           '<title>在不引入新错误的前提下，哪些漏报具有单独修复的可能？</title>',
           '<rect width="1120" height="480" rx="15" fill="#f5f8fa"/>',
           '<g font-family="Noto Sans CJK SC, system-ui, sans-serif">']

    def text(x, y, label, size=16, weight=400, color=ink, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def rect(x, y, w, h, color):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>')

    text(34, 44, 'A    每条来源只能给出一个修正系数', 20, 650)
    text(34, 78, '181 次漏报    ·    仅用二次与匀速的重叠差值', 16, color=muted)
    for i, (label, color) in enumerate([('分别有解', teal), ('无解', accent)]):
        rect(36+152*i, 110, 16, 14, color)
        text(60+152*i, 123, label, 15)
    for i, (key, label) in enumerate([('none', '无轨迹'), ('single', '单轨迹'), ('multi', '多轨迹')]):
        row = cap[key]
        n, yes = row['missed'], row['repairable_missed']
        y = 175+i*84
        text(35, y, label+'   ·   '+str(n)+' 次', 16, 600)
        for x, count, color in ((35, yes, teal), (35+yes*4.5, n-yes, accent)):
            if count:
                rect(x, y+11, count*4.5-2, 30, color)
                text(x+count*2.25, y+32, count, 16, 650, '#ffffff', 'middle')
    rect(520, 32, 1, 380, '#cfdae3')
    text(563, 44, 'B    改用匀速重叠，能修复的是同一批吗？', 20, 650)
    text(563, 78, '同一批 96 次单轨迹漏报，逐个交叉核对', 16, color=muted)
    m = audit['single']['vs_D']['velocity']['missed']
    text(887, 123, '匀速重叠', 16, 650, anchor='middle')
    text(566, 155, '外推分歧', 16, 650)
    for i, tag in enumerate(('有解', '无解')):
        text(796+184*i, 155, tag, 16, 600, anchor='middle')
        text(632, 224+108*i, tag, 16, 600, anchor='middle')
    for i, key in enumerate(('both', 'D_only', 'alt_only', 'neither')):
        x, y = 706+i%2*184, 173+i//2*108
        rect(x, y, 178, 102, ['#c5e6df', '#e6ecf1', '#d5e6f8', '#f2ded6'][i])
        text(x+89, y+61, m[key], 31, 650, anchor='middle')
    text(35, 445, '系数可以任取，但要保住同一段历史里原本正确的所有动作。逐个有解的计数不能当成一次预测能修复的错误数。', 16, color=muted)
    return '\n'.join([*out, '</g>', '</svg>'])+'\n'


if __name__ == '__main__':
    print(render(), end='')
