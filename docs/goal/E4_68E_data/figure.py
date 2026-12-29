"""Sample 07. Render the supplied joint schedule and rounded physical intervals."""
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def font(size, bold=False):
    name = 'Bold' if bold else 'Regular'
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-' + name + '.ttc',
                          size=size)


ink, gray = '#102d43', '#455f71'
red, blue, teal = '#b7402b', '#265fa3', '#136955'
fig = plt.figure(figsize=(13.5, 6.55), facecolor='white')
fig.text(.042, .907, '同一抽屉到达相同位置，后续碰撞取决于运动方向和候选轨迹', color=ink, fontproperties=font(20, True))
fig.text(.042, .845, 'SafeMoveBench   /   Diverse F3  ·  训练组 07     |     决策时刻为 0 秒，三段历史的末帧 RGB 与深度相同', color=gray, fontproperties=font(12))
fig.text(.042, .749, '抽屉伸出量（厘米）', color=ink, fontproperties=font(14, True))
fig.text(.547, .749, '全轨迹最小间隙（毫米）', color=ink, fontproperties=font(14, True))
ax = fig.add_axes([.083, .275, .402, .393])
ax.set_xlim(-2, 1)
ax.set_ylim(-1, 48)
ax.set_xticks([-2, -1, 0, 1], ['−2', '−1', '0', '+1'])
ax.set_yticks([0, 23.5, 47], ['0', '23.5', '47'])
ax.spines[:].set_visible(False)
ax.tick_params(axis='both', length=0, pad=6, labelsize=11, colors=gray)
ax.set_axisbelow(True)
ax.grid(axis='y', color='#dce6ec')
ax.axvspan(0, 1, color='#f2f5f8')
for past, end, style in [(-2, 0, '-'), (0, 1, '--')]:
    t = np.linspace(past, end, (end-past)*24+1)
    f = np.clip((t+1)/2, 0, 1)
    inc = f*f*(3-2*f)
    for values, color in [(inc, red), (1-inc, teal), (np.full_like(t,.5), blue)]:
        ax.plot(t, 47*values, style, c=color, lw=2.55)
ax.axvline(0, ls=':', color=ink)
ax.scatter(0, 23.5, s=66, c=ink, zorder=9)
for y, s, col in [(42, '回缩', teal), (27, '静止', blue), (4.8, '伸出', red)]:
    ax.text(-1.91, y, s, fontproperties=font(12, True), c=col, va='center')
ax.text(-1, 52, '历史 49 帧', fontproperties=font(11), color=gray, ha='center')
ax.text(.5, 52, '评分端演化', fontproperties=font(11), color=gray, ha='center')
fig.text(.274, .167, '相对决策时刻（秒）', color=gray, ha='center', fontproperties=font(11))
# One decimal, rounded upper endpoints from physical_truth.gap_m, not point gaps.
panel = fig.add_axes([.538, .199, .435, .493])
panel.set_xlim(-1.0, 3.02)
panel.set_ylim(4.23, -.91)
panel.axis('off')
for x, name, color in [(-.44,'派发',ink), (.5,'回缩',teal),(1.5,'静止',blue),(2.5,'伸出',red)]:
    panel.text(x,-.49,name,ha='center',va='center',color=color,fontproperties=font(12,True))
for row, (j, values) in enumerate([(0,[322.9147,170.,-65.]),(6,[322.9147,104.94,-130.0551]),
                                   (23,[291.22,65.53,-156.064]),(29,[255.97,112.98,-10.199])]):
    panel.text(-.44,row+.5, str(j) if j else '0  原指令', ha='center',va='center',
               color=ink,fontproperties=font(12,True))
    for x, val in enumerate(values):
        panel.add_patch(Rectangle((x+.015,row+.025),.97,.95,facecolor='#e2f2ed' if val>0 else '#fae6df'))
        panel.text(x+.5,row+.5,f'{val:+.1f}',ha='center',va='center',color=teal if val>0 else red,fontsize=14)
fig.text(.758,.167,'正数为净空，本例负数均超出接触带',color=gray,ha='center',fontproperties=font(11))
fig.text(.042,.056,'实线按实存关节位姿绘制，虚线依据模拟器运动设定。右图取间隙区间上界，未使用未来实拍图像。',color=gray,fontproperties=font(11))
with open(sys.argv[1], 'xb') as out:
    fig.savefig(out, dpi=142, format='png', metadata={'Software': 'LECS'})
