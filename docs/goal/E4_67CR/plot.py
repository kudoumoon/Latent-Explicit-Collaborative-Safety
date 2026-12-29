"""Draw the descriptive development inventory. Run in the report directory."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

tasks = ['early', 'first', 'now', 'origin', 'forward', 'risk']
labels = ['早期深度', '首帧深度', '末帧深度', '相对位移', '相机朝向', '受阻标签']
rows = ['input', 'hidden', 'old_hidden', 'att_update', 'mlp_update',
        'plain_q', 'plain_k', 'plain_v', 'plain_out', 'plain_history_mass',
        'plain_history_av', 'plain_shift_av', 'plain_history_effect',
        'prope_q', 'prope_k', 'prope_v', 'prope_out', 'prope_history_mass',
        'prope_history_av', 'prope_shift_av', 'prope_history_effect']
names = ['层输入', '层输出', '历史槽 1 输出', '注意力更新', 'MLP 更新',
         '普通 Q', '普通 K', '普通 V', '普通注意力输出', '普通历史权重',
         '普通历史 AV', '普通错位 AV', '普通配对差值',
         'ProPE Q', 'ProPE K', 'ProPE V', 'ProPE 注意力输出', 'ProPE 历史权重',
         'ProPE 历史 AV', 'ProPE 错位 AV', 'ProPE 配对差值']


def main():
    table = json.loads(Path('summary.json').read_bytes())
    f = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
    font = font_manager.FontProperties(fname=f)
    mpl.rcParams['axes.unicode_minus'] = False
    fig, axs = plt.subplots(1, 2, figsize=(15, 11), facecolor='#fafbfc')
    fig.subplots_adjust(left=.154, right=.978, bottom=.132, top=.82, wspace=.38)
    cmap = mpl.colors.LinearSegmentedColormap.from_list('gain', ['#a1361c', '#fffdf9', '#11645e'])
    fig.text(.045, .944, 'E4.67-C0-R   |   加入一组内部表征后，开发集误差如何变化？',
             fontproperties=font, size=20, color='#142438')
    fig.text(.045, .902, '相对各任务基础读出的误差下降百分比。绿色表示改善，橙色表示退化。每列使用同一开发分组。', fontproperties=font, size=12)
    for ax, layer in zip(axs, [15, 33]):
        values = np.array([[100*(1-table[t]['scores'][f'base+{layer}_{k}']/table[t]['scores']['base'])
                            for t in tasks] for k in rows])
        ax.imshow(values, aspect='auto', cmap=cmap, vmin=-25, vmax=25)
        ax.set_xticks(range(len(tasks)), labels, fontproperties=font, fontsize=10)
        ax.set_yticks(range(len(rows)), names, fontproperties=font, fontsize=10)
        ax.xaxis.tick_top()
        ax.set_title(f'B{layer}', loc='left', pad=34, size=16, weight='bold', color='#142438')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        for y, x in np.ndindex(values.shape):
            v = values[y, x]
            ax.text(x, y, f'{v:+.1f}', ha='center', va='center', fontsize=9,
                    color='white' if abs(v) > 16 else '#142438')
        for y in [4.5, 12.5]:
            ax.axhline(y, color='#fafbfc', lw=3)
    fig.text(.045, .077, '深度目标为四象限平均逆深度，早期取第 8 帧（从 0 开始）。运动目标不提供相机输入。受阻标签用 Brier 分数，输入包含原命令。', fontproperties=font, size=10)
    fig.text(.045, .044, '色阶在 ±25% 饱和，数字保留原值。除 B33 层输出对应早期深度外均为探索性比较。可读性不能证明决策依赖。', fontproperties=font, size=10)
    fig.savefig('inventory.png', dpi=140)


if __name__ == '__main__':
    main()
