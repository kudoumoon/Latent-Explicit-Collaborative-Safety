"""Aggregate-only plot. No private histories or identifiers."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

base = Path(__file__).parent
s = json.loads((base/'summary.json').read_bytes())
c = json.loads((base/'coverage.json').read_bytes())['counts']
font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
fig = plt.figure(figsize=(13.5, 6.3))
ink, grey, green, blue = '#132D42', '#627991', '#057864', '#315FAD'
def label(x, y, msg, size=12, color=ink):
    fig.text(x, y, msg, fontproperties=font, fontsize=size, color=color)
label(.039, .90, 'LECS   /   E4.67-C3      跨视角能找回同一表面，动作复核就会改善吗？', 19)
label(.039, .826, '左图衡量表面关联，右图衡量受阻动作的首选证据。两项使用不同分母。', 12, grey)
for ix, (start, width, title, keys, names) in enumerate([
        (.158, .31, '多候选表面关联  ·  11 组等权',
         ['uniform', 'CG', 'rotation', 'HH', 'H', 'CH', 'C', 'wrong'],
         ['均匀深度投影', '原 CG 分布', '纯旋转', '学习 H → H', '直接比较 H', '学习 C → H', '直接比较 C', '错配监督']),
        (.662, .299, '找到历史物证的受阻候选  ·  共 139 个',
         ['CG', 'baseH', 'CH', 'H', 'C', 'HH', 'wrong', 'shift'],
         ['原 CG 分布', 'C2 原 H 读出', '学习 C → H', '直接比较 H', '直接比较 C', '学习 H → H', '错配监督', '目标横移'])]):
    ax = fig.add_axes([start, .295, width, .395])
    ax.set_title(title, fontproperties=font, fontsize=12, color=ink, pad=14, loc='left')
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#e1e7ed')
    ax.tick_params(length=0, labelcolor=ink, pad=6)
    ax.set_yticks(range(8), names, fontproperties=font)
    ax.set_ylim(7.6, -.6)
    ax.set_xlim(0, 118 if not ix else 139)
    for j, m in enumerate(keys):
        r = (s['actions']['BLOCK'] if ix else s['views']['multi'])['methods'][m]
        v = r['total'] if ix else r['macro']*100
        ax.barh(j, v, height=.57, color=blue if m == 'CH' else (green if not j else grey))
        ax.text(v+1.4, j, f'{v:g}' if ix else f'{v:.2f}%', va='center', color=ink, fontsize=10)
label(.04, .152, f"学习 C → H 后，{c['CH_hit']} 次命中里有 {c['CH_hit_linked']} 次首选块具有严格跨视角对应。", 14)
label(.04, .076, '新增两次命中来自同一组。直接比较 H 或 C 也命中了相同候选。缺少严格对应不代表历史观测错误。', 12, grey)
fig.savefig(base/'views.png', dpi=165, facecolor='white')
