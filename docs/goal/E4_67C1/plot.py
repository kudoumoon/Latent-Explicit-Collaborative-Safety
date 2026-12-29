"""Plot the frozen C1 summary without private arrays."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

s = json.loads(Path(__file__).with_name('summary.json').read_bytes())
font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
fig.subplots_adjust(left=.105, right=.985, top=.735, bottom=.205, wspace=.57)
fig.text(.036, .89, 'LECS   /   E4.67-C1     历史向量预测得更准，空间与风险读出会一起改善吗？',
         fontproperties=font, fontsize=17, color='#172c45')
for ax, (key, title, ref, line) in zip(axes, [
        ('relation', '历史向量的归一化误差', 'mean', '训练均值'),
        ('early', '早期逆深度均方误差', 'H', '直接历史'),
        ('risk', '原命令受阻 Brier', 'command', '仅命令')]):
    data = s[key]['normalized'] if key == 'relation' else s[key]['mse']
    methods = ['C', 'CP', 'CG', 'wrongP', 'interaction']
    labels = ['普通注意力', '加入 ProPE Q', '加入相机', '错配 ProPE Q', '乘积交互']
    vs = [data[k if key == 'relation' else 'split_'+k] for k in methods]
    ax.set_title(title, fontproperties=font, fontsize=13, pad=14)
    ax.set_yticks(range(5), labels, fontproperties=font, fontsize=9)
    ax.set_ylim(4.6, -.6)
    ax.axvline(data[ref], lw=1.3, ls='--', color='#64768b')
    ax.text(data[ref], 4.95, line, ha='center', va='top', fontproperties=font, fontsize=9)
    for i, v in enumerate(vs):
        color = '#00786a' if v < data[ref] else '#ac4723'
        ax.plot([v, data[ref]], [i, i], lw=2, color=color, alpha=.48)
        ax.scatter(v, i, s=48, color=color)
        ax.annotate(f'{v:.4f}', (v, i), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=10)
    ax.margins(x=.21)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelbottom=False)
fig.text(.036, .045, '越低越好。左图评价预测向量，后两图联合读取预测部分和剩余差异。各列虚线为该任务的参照，横轴尺度不同。', fontproperties=font, fontsize=11)
fig.savefig('relations.png', dpi=150)
