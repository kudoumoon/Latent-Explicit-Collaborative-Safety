"""Post hoc sensitivity to assuming rectangular continuity at unsampled corners."""
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from wms.observed_faces import prepare, segment, sweep_gap
from wms.record import finish_run, start_run
from wms.sweep import state
from wms.trajectory import predict

SOURCE = ROOT / 'outputs/E1_8_observation_coverage/run_20261214_074932_347426'
PEN = 'PENETRATION'


def hypotheses(observed):
    """Construct both hypotheses from RGB-D bounds, before joining any labels."""
    raw, rectangles = {}, {}
    for name, views in observed.items():
        faces = {k: segment(v, 0 if k in 'FR' else 1) for k, v in views.items()}
        raw[name] = faces
        x0, x1, y0, y1 = [faces[k][0] for k in 'FRLH']
        rectangles[name] = dict(F=(x0, y0, y1), R=(x1, y0, y1),
                                L=(y0, x0, x1), H=(y1, x0, x1))
    return prepare(raw, 'FRLH', clip=True), prepare(rectangles, 'FRLH')


def draw_corner(out, observed, case):
    # Retrospective illustration, chosen because Clip returned FREE on a penetration.
    h, r = observed['thin_wall']['H'], observed['thin_wall']['R']
    corner = np.array([r['lower'][0], h['lower'][1]])
    ends = (np.array([h['upper'][0], r['upper'][1]]) - corner)*1000
    center = (np.array(predict(*case[1:-1])[-1][:2]) - corner)*1000
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    ax.set_aspect('equal')
    ax.add_patch(plt.Circle(center, case[-1]*1000, facecolor='#f5c594', alpha=.55,
                            ec=None, label='Agent at end of approach'))
    ax.plot([-18, ends[0]], [0, 0], lw=4, color='#15536a', label='Observed extents')
    ax.plot([0, 0], [-18, ends[1]], lw=4, color='#15536a')
    ax.plot([ends[0], 0, 0], [0, 0, ends[1]], '--', lw=2, color='#b34632',
            label='Rectangular hypothesis')
    ax.scatter([ends[0], 0], [0, ends[1]], s=48, color='#15536a', zorder=3)
    ax.text(ends[0], .7, f'{-ends[0]:.2f} mm short', ha='center')
    ax.text(.65, ends[1], f'{-ends[1]:.2f} mm short', va='center')
    ax.set(xlim=(-18, 9), ylim=(-18, 9), xlabel='World x relative to plane intersection (mm)',
           ylabel='World y relative to plane intersection (mm)',
           title='Thin wall   /   Rear, high-y corner   /   Center views')
    ax.legend(loc='lower left', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out / 'visualizations/corner.png', dpi=155)
    plt.close(fig)


def diagnose(out, config, rows):
    for pose in config['poses']:
        file = SOURCE / 'visualizations' / f'{pose}_observations.json'
        observed = json.loads(file.read_text())
        measured, assumed = hypotheses(observed)
        for panel, cases in config['panels'].items():
            for case in cases:
                name, *cmd, radius = case
                a, b = (sweep_gap(cmd, radius, geom) for geom in (measured, assumed))
                if b > a+1e-10:
                    raise ValueError('Extended faces should contain clipped segments')
                rows.append(dict(panel=panel, pose=pose, case=name, clip_m=a, rectangular_m=b,
                                 clip=state(a), rectangular=state(b),
                                 review=(state(a)==PEN) != (state(b)==PEN)))
                if pose == 'center' and name == 'thin_wall_RH_-3mm':
                    draw_corner(out, observed, case)

    with (SOURCE / 'results.csv').open() as data:
        labels = {(r['pose'], r['case']): r for r in csv.DictReader(data)}
    for r in rows:
        old = labels[r['pose'], r['case']]
        if old['Clip'] != r['clip'] or abs(float(old['Clip_gap_m'])-r['clip_m']) > 1e-10:
            raise ValueError('Clip distance did not replay')
        r['reference'] = old['reference']

    lines = ['# E1.8 事后诊断 · 动作结论是否依赖墙角连续性假设', '',
             '在看到主实验失败后提出。复用冻结的三组 RGB-D 表面范围，未采集新样本。'
             '先比较实测裁剪线段与假设矩形连续时四个实测平面交线所对应的边界。'
             '只有拒绝决定改变才标记待核验，随后才读取 PyBullet 标签。'
             '这条规则不改写原判定，待核验不计作正确拦截。', '',
             '|用例|机位|待核验/总数|命中原漏放/原漏放|非穿透待核验|仍未标记的漏放|三态分歧|',
             '|---|---|---|---|---|---|---|']
    metrics = {}
    for panel in config['panels']:
        for pose in config['poses']:
            part = [r for r in rows if (r['panel'], r['pose']) == (panel, pose)]
            flagged = [r for r in part if r['review']]
            misses = [r for r in part if r['reference']==PEN and r['clip']!=PEN]
            found = sum(r['review'] for r in misses)
            diff = sum(r['clip'] != r['rectangular'] for r in part)
            lines.append(f'|{panel}|{pose}|{len(flagged)}/{len(part)}|{found}/{len(misses)}|'
                         f'{len(flagged)-found}|{len(misses)-found}|{diff}|')
            metrics[f'{panel}_{pose}'] = dict(n=len(part), flagged=[r['case'] for r in flagged],
                    misses=len(misses), flagged_misses=found, flagged_non_penetrations=len(flagged)-found,
                    unflagged_misses=len(misses)-found, three_way_disagreements=diff)
    lines += ['', '![薄墙背面高 y 墙角](visualizations/corner.png)', '',
              '图中蓝线为实测范围，虚线为假设补齐的线段，橙色为动作末端的胶囊水平截面。'
              '选择此例是因为主机位的 Clip 将它判为自由。'
              '矩形假设依赖四面可见、可靠关联及相邻面连续。'
              '无法用此对照排除两种表示同时出错的情况，缺面时不能据此判断可靠性。'
              '0/0 表示没有原漏放，比例无定义。此结果未经独立新场景验证。']
    return metrics, '\n'.join(lines)+'\n'


if __name__ == '__main__':
    config = json.loads((SOURCE/'config.json').read_text())
    files = ['config.json', 'results.csv']+[f'visualizations/{k}_observations.json' for k in config['poses']]
    config.update(analysis='post hoc rectangle sensitivity', parent=str(SOURCE.relative_to(ROOT)),
                  parent_sha256={k: hashlib.sha256((SOURCE/k).read_bytes()).hexdigest() for k in files})
    out, env = start_run('E1_8_corner_diagnostic', config, __file__)
    env['data_version'] = config['parent']
    print(out, flush=True)
    rows = []
    try:
        metrics, report = diagnose(out, config, rows)
    except Exception:
        error = traceback.format_exc()
        finish_run(out, env, rows, {}, error, failure=error)
        raise
    finish_run(out, env, rows, metrics, report)
