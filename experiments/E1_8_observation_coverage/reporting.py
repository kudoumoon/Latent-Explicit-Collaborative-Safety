"""Paired classification summaries. Shifted views never inflate the case count."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PEN = 'PENETRATION'


def score(rows, key):
    counts = {(a, b): 0 for a in (True, False) for b in (True, False)}
    errors = dict(misses=[], rejects=[], contact_free_disagreements=[])
    correct = contacts = hits = 0
    for row in rows:
        actual, predicted = row['reference'], row[key]
        counts[actual == PEN, predicted == PEN] += 1
        contacts += actual == 'CONTACT'
        hits += actual == predicted == 'CONTACT'
        correct += actual == predicted
        if actual != predicted:
            kind = ('misses' if actual == PEN else 'rejects' if predicted == PEN
                    else 'contact_free_disagreements')
            errors[kind].append(row['case'])
    tp, tn = counts[True, True], counts[False, False]
    fn, fp = counts[True, False], counts[False, True]
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, false_safe=fn/(tp+fn), false_positive=fp/(tn+fp),
                accuracy=(tp+tn)/len(rows), correct_three=correct, three_state=correct/len(rows),
                contact_hits=hits, contacts=contacts, **errors)


def summarize(rows, times, config):
    metrics = {}
    for panel, cases in config['panels'].items():
        metrics[panel] = {}
        for pose in config['poses']:
            part = [r for r in rows if r['panel'] == panel and r['pose'] == pose]
            if [r['case'] for r in part] != [c[0] for c in cases]:
                raise ValueError(f'Incomplete panel {panel}/{pose}')
            group = dict(n=len(part), unstable=[r['case'] for r in part if not r['stable']],
                         online={}, offline_GT4=score(part, 'GT4'))
            for key in config['groups']:
                elapsed = np.array([times[pose][r['case']][key] for r in part])/1000
                stats = score(part, key)
                stats.update(median_us=float(np.median(elapsed)),
                             p95_us=float(np.percentile(elapsed, 95)))
                group['online'][key] = stats
            metrics[panel][pose] = group
    return metrics


def plot_counts(out, metrics, config):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), constrained_layout=True)
    keys = list(config['groups'])
    for j, (panel, views) in enumerate(metrics.items()):
        base = views['center']['online']['F']
        for i, (field, label, denom) in enumerate([
                ('fn', 'Missed penetrations', base['tp']+base['fn']),
                ('fp', 'False rejections', base['tn']+base['fp'])]):
            ax = axes[i, j]
            for k, (pose, color) in enumerate([('minus', '#8aaab6'), ('center', '#134562'),
                                              ('plus', '#c7662d')]):
                counts = [views[pose]['online'][method][field] for method in keys]
                bars = ax.bar(np.arange(len(keys))+(k-1)*.25, counts, .23, color=color, label=pose)
                ax.bar_label(bars, fontsize=9, padding=2)
            ax.set_xticks(range(len(keys)), keys)
            ax.set_title(f'{"E1.7 replay" if panel=="E17" else "Stress"}   /   {label} of {denom}',
                         loc='left', fontsize=11)
            ax.set_ylim(0, max(2, ax.get_ylim()[1]*1.3))
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
    axes[0, 0].legend(ncols=3, frameon=False, loc='upper right', fontsize=9)
    fig.suptitle('Sweep   /   Paired camera shifts on the same paths', fontsize=14)
    fig.savefig(out / 'visualizations/comparison.png', dpi=155)
    plt.close(fig)


def plot_cases(out, rows, config):
    keys = ['reference', *config['groups'], 'GT4']
    diff = [r for r in rows if r['pose'] == 'center'
            and any(r[k] != r['reference'] for k in keys)]
    fig, ax = plt.subplots(figsize=(10, 2.1+.35*len(diff)))
    for i, row in enumerate(diff):
        for j, key in enumerate(keys):
            actual, result = row['reference'], row[key]
            color = ('#edf2f6' if result == actual else '#ff9e89' if actual == PEN
                     else '#ffd57e' if result == PEN else '#a3d5ed')
            gap = row['min_m'] if key == 'reference' else row[key+'_gap_m']
            ax.add_patch(plt.Rectangle((j-.48, i-.45), .96, .9, color=color))
            ax.text(j, i, f'{result[0]}  {gap*1000:+.2f}', fontsize=9, ha='center', va='center')
    ax.set(xticks=range(len(keys)), xticklabels=['PyBullet', *keys[1:-1], 'GT4 offline'],
           yticks=range(len(diff)), yticklabels=[r['case'] for r in diff],
           xlim=(-.5, len(keys)-.5), ylim=(len(diff)-.5, -.5))
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title('Center views   /   All disagreements   /   F free, C contact, P penetration\n'
                 'Minimum clearance in mm. Sweep uses distance to a face minus radius.', pad=15)
    ax.set_xlabel('Red: missed penetration      Gold: false rejection      Blue: free / contact mismatch',
                  labelpad=12)
    fig.tight_layout()
    fig.savefig(out / 'visualizations/disagreements.png', dpi=155)
    plt.close(fig)


def present(out, rows, metrics, config):
    plot_counts(out, metrics, config)
    plot_cases(out, rows, config)
    lines = ['# E1.8 观测覆盖与 Sweep 误差归因', '',
             '[预定方案](../../../experiments/E1_8_observation_coverage/design.md) · '
             '[配置](config.json) · [环境](environment_report.json) · [逐例距离](results.csv) · '
             '[指标和全部错误清单](metrics.json)', '',
             '固定解析 Sweep，对照 F 正面、FR 加背面、FS 加双侧面、FRS 全部实测面、'
             'Clip 全部实测面相互裁剪。GT4 仅离线使用实体四面，独立标签来自 PyBullet。'
             '允许接触，仅拒绝间距小于 −1 mm 的穿透。'
             '漏放率分母为实际穿透数，误拒率分母为其余样本数。', '',
             '原 36 例已逐项复核。新增用例和原例分开统计。center 为主机位，'
             'minus、plus 是相反方向的平移复测，不能累计为独立样本。'
             '时间为 CPU 单次查询中位数/P95，单位 µs。', '',
             '![漏放与误拒](visualizations/comparison.png)', '']
    for panel, views in metrics.items():
        for pose, group in views.items():
            lines += [f'## {panel} / {pose} · {group["n"]} 例', '',
                      f'半步下界跨分类的用例为 {group["unstable"]}。', '',
                      '|组|TP/TN/FP/FN|漏放率|误拒率|二分类|三态正确|接触命中|查询 µs|',
                      '|---|---|---|---|---|---|---|---|']
            for name, s in {**group['online'], 'GT4 离线': group['offline_GT4']}.items():
                timing = f"{s['median_us']:.2f}/{s['p95_us']:.2f}" if 'median_us' in s else '—'
                lines.append(f"|{name}|{s['tp']}/{s['tn']}/{s['fp']}/{s['fn']}|"
                             f"{s['false_safe']:.2%}|{s['false_positive']:.2%}|{s['accuracy']:.2%}|"
                             f"{s['correct_three']}/{group['n']}|{s['contact_hits']}/{s['contacts']}|{timing}|")
            lines.append('')
    lines += ['## 中心机位的全部分歧', '', '![逐案判定](visualizations/disagreements.png)', '',
              '各格顺序为状态与毫米间距。PyBullet 用实体有符号距离，Sweep 用到最近表面的距离减半径。'
              '穿入内部时两种距离幅值不可直接解释成同一种穿透深度。', '',
              '每个机位的面点数和范围见 visualizations/*_observations.json。'
              '本机 logs/ 保留各帧 npz、各路径 npy（位置 xyz、普通墙与薄墙的距离）以及逐次查询计时。'
              '结论仅限预置相机、静态双墙、精确位姿、颜色标识、定高胶囊和已知运动模型。'
              'FREE 未证明未观测区域可通行。未测试模型、真实历史检索或闭环安全。']
    return '\n'.join(lines)+'\n'
