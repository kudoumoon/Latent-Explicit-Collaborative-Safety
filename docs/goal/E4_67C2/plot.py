"""Render aggregate tables without source identifiers."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

base = Path(__file__).parent
s = json.loads((base/'summary.json').read_bytes())['metrics']
font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
fig, ax = plt.subplots(1, 2, figsize=(13.6, 5.7))
fig.subplots_adjust(left=.157, right=.966, top=.705, bottom=.18, wspace=.48)
ink = '#182b45'
teal = '#07766d'
blue = '#3663ac'
muted = '#718399'
fig.text(.04, .883, 'LECS   /   E4.67-C2     换一个候选动作，能找到对应的历史表面吗？',
         fontproperties=font, fontsize=19, color=ink)
fig.text(.04, .798, '同一份历史表征，分别查询不同动作扫过的空间。两图都以原始深度点核验首选块。',
         fontproperties=font, fontsize=12, color=ink)
names = ['CG', 'Cwrong', 'C', 'H', 'CP', 'add', 'G', 'uniform', 'shift']
labels = ['内容 × 相机', '内容 × 错位 P', '普通注意力 C', '隐藏状态 H', '内容 × 位置分支 P',
          'C 与 P 相加', '仅相机 G', '均匀深度投影', '整块横移']
for a, title in zip(ax, ['受阻动作首选块命中率  ·  9 组等权', '等长动作对  ·  55 对中的次数']):
    a.set_title(title, fontproperties=font, fontsize=12, color=ink, pad=13, loc='left')
    a.spines[:].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis='x', color='#e1e7ed')
    a.tick_params(length=0, labelcolor=ink, pad=6)
    a.set_yticks(range(9), labels, fontproperties=font)
    a.set_ylim(8.65, -.65)
for j, m in enumerate(names):
    value = s['BLOCK']['by_method'][m]['macro']*100
    ax[0].barh(j, value, height=.55, color=teal if m == 'CG' else blue if m == 'CP' else muted)
    ax[0].text(value+1, j, f'{value:.1f}%', ha='left', va='center', fontsize=10, color=ink)
    for t, col in [('rank', '#cedaea'), ('strict', teal)]:
        count = s['mirror_'+t]['by_method'][m]['total']
        ax[1].barh(j, count, height=.58, color=col)
        ax[1].text(count+1, j, f'{count:g}', ha='left', va='center', fontsize=10, color=ink)
ax[0].set_xlim(0, 65)
ax[1].set_xlim(0, 55)
fig.text(.04, .046, '左图含无证据候选。右图浅色为排序得分（平局计半），深色还要求两侧地址不同且受阻侧定位正确。',
         fontproperties=font, fontsize=11, color=ink)
fig.savefig(base/'retrieval.png', dpi=175, facecolor='white')
