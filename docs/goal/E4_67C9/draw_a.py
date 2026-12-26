"""Render stage A's matched control counts. No learned estimates."""
import json
from pathlib import Path


def render():
    folder = Path(__file__).resolve().parent/'A'
    s = json.loads((folder/'summary.json').read_text())
    t = json.loads((folder/'transition.json').read_text())
    items = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="490" viewBox="0 0 1080 490" role="img">',
             '<title>动作区分、同组置换及两种外推之间的报警变化</title>',
             '<rect width="1080" height="490" rx="12" fill="#f7f9fb"/>',
             '<g font-family="Noto Sans CJK SC, system-ui, sans-serif" fill="#112d44">']

    def text(x, y, label, size=16, weight=400, anchor='start', color='#112d44'):
        items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def bar(x, y, w, h, color):
        items.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{color}"/>')

    ink, teal, rust, muted = '#123b56', '#008174', '#b34a2e', '#607486'
    text(35, 44, 'A    风险变化指向了受影响的动作吗？', 20, 650)
    text(35, 79, '20 个场景等权    ·    59 对历史    ·    415 个等长对照', 15, color=muted)
    text(578, 44, 'B    换成二次外推，哪些报警改变了？', 20, 650)
    text(578, 79, '同一候选逐项配对    ·    只显示发生改变的两类动作', 15, color=muted)
    bar(549, 25, 1, 426, '#d8e2ea')
    for i, (label, color) in enumerate([('原历史', teal), ('组内六种置换均值', muted)]):
        bar(40+145*i, 111, 17, 13, color)
        text(67+145*i, 123, label, 15)
    for i, (k, label) in enumerate([('local', '局部全史'), ('recent', '近期窗口'),
                                    ('total_x', '全场计数 × 动作'), ('grid_x', '固定网格 × 动作')]):
        y = 157+66*i
        text(35, y+20, label, 15)
        for j, tag in enumerate(('primary', 'permuted')):
            rate = s[k]['main']['rate'][tag]
            w = 720*rate
            bar(172, y+17*j, w, 12, [teal, muted][j])
            text(181+w, y+11+17*j, f'{rate:.1%}', 14, 600)
    text(35, 444, '主指标只衡量分数变化，不能替代绝对风险。', 15, color=muted)
    for j, (x, label, color) in enumerate([(580, '新增报警', ink), (730, '撤去报警', rust)]):
        bar(x, 111, 17, 13, color)
        text(x+25, 123, label, 15)
    for i, (key, label) in enumerate([('dynamic', '动态阻断'), ('free', '自由动作')]):
        mat = t[key]
        a, b = mat[0][1], mat[1][0]
        total = sum(map(sum, mat))
        y = 170+127*i
        text(580, y, f'{label}   n = {total:,}', 17, 600)
        text(1022, y, f'净增 {a-b} 次', 16, 600, 'end')
        for j, num in enumerate((a, b)):
            bar(580, y+15+30*j, num*1.80, 19, [ink, rust][j])
            text(591+num*1.80, y+31+30*j, num, 15, 650)
    text(580, 444, '另有 44 个动态阻断、345 个自由动作均无追踪结果。', 15, color=muted)
    items.extend(['</g>', '</svg>'])
    return '\n'.join(items)+'\n'


if __name__ == '__main__':
    print(render(), end='')
