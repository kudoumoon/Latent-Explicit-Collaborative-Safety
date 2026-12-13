"""Run from the repository root with python experiments/E1_7_verification/run.py."""
import ast
import csv
import json
import random
import sys
import time
import traceback
from math import pi
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[2]
legacy = ROOT / 'experiments/E1_6_trajectory_verification'
sys.path[:0] = [str(ROOT/'src'), str(legacy)]
from run import observed_envelopes
from wms.scene import Scene
from wms.record import start_run, finish_run, save_json
from wms.trajectory import predict
from wms.sweep import verify, state, EPS

METHODS = ['1m', '5cm', 'slab', 'sweep']
PEN = 'PENETRATION'


def cases():
    # Read literal E1.6 fixtures without modifying or running the old experiment.
    tree = ast.parse((legacy/'run.py').read_text())
    original, = [ast.literal_eval(n.value) for n in ast.walk(tree)
                 if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'cases']
    if len(original) != 8:
        raise ValueError('Review E1.6 fixtures')
    extra = []
    for i, y in enumerate([1.82, 1.84, 1.845, 1.855, -1.85, -1.853, -1.87]):
        extra.append((f'edge{i}', [1, y, .85], 0, 4, 0, 1, .25))
    for i, x in enumerate([3.59, 3.6, 3.61]):
        extra.append((f'front{i}', [2, 0, .85], 0, x-2, 0, 1, .25))
    extra.extend([('corner', [1, 1.8, .85], 0, 2.65, 0, 1, .25),
                  ('back', [5, 0, .85], pi, .7, 0, 1, .25)])
    for i, x in enumerate([7.51, 7.73, 7.98, 8.13]):
        for r in [.10, .25]:
            extra.append((f'fast{i}_{r}', [x, -3, .85], 0, 20, 0, .1, r))
    for sign in [-1, 1]:
        for i, x in enumerate([2.55, 2.6, 2.65, 3.05]):
            extra.append((f'arc{sign}_{i}', [x, -sign, .85], 0, pi, sign*pi, 1, .25))
    return original + extra


def reference(scene, cmd, radius, folder):
    client = scene.client
    shape = p.createCollisionShape(p.GEOM_CAPSULE, radius=radius, height=1.2,
                                   physicsClientId=client)
    agent = p.createMultiBody(0, shape, basePosition=cmd[0], physicsClientId=client)
    path = predict(*cmd, dt_s=.001/cmd[2])
    distances = []
    try:
        for position in path:
            p.resetBasePositionAndOrientation(agent, position, [0, 0, 0, 1],
                                              physicsClientId=client)
            distances.append([min(c[8] for c in p.getClosestPoints(
                agent, scene.bodies[key], 20, physicsClientId=client))
                for key in ['wall', 'thin_wall']])
    finally:
        p.removeBody(agent, physicsClientId=client)
    np.save(folder, np.column_stack([path, distances]))
    minimum = float(np.min(distances))
    bound = cmd[2]*cmd[4]/(2*(len(path)-1))
    return minimum, bound, len(path)


def measure(config, out, rows):
    scene = Scene()
    rng = random.Random(config['seed'])
    timings = {}
    try:
        observed = observed_envelopes(scene, 4)
        save_json(out/'visualizations/observations.json', observed)
        save_json(out/'scene_gt.json', scene.geometry())
        faces = []
        for name in ('wall', 'thin_wall'):
            a, b = (observed[name][k] for k in ('lower', 'upper'))
            if abs(a[0]-b[0]) > 1e-5 or not a[2] <= .85 <= b[2]:
                raise ValueError('Unsupported wall orientation or height')
            faces.append((a[0], a[1], b[1]))
        for name, start, h, v, w, t, r in config['cases']:
            cmd = start, h, v, w, t
            d, bound, count = reference(scene, cmd, r, out/'logs'/name)
            row = dict(case=name, reference=state(d), min_m=d, half_step_m=bound,
                       stable=state(d-bound)==state(d), samples=count)
            timings[name] = {m: [] for m in METHODS}
            order = METHODS.copy()
            for rep in range(-3, config['repeats']):
                rng.shuffle(order)
                for m in order:
                    begin = time.perf_counter_ns()
                    result = verify(m, cmd, r, faces)
                    elapsed = time.perf_counter_ns()-begin
                    if row.setdefault(m, result) != result:
                        raise ValueError('Non-deterministic verification')
                    if rep >= 0:
                        timings[name][m].append(elapsed)
            rows.append(row)
    finally:
        scene.close()
    save_json(out/'logs/latency_ns.json', timings)
    summary = {}
    for m in METHODS:
        labels = [(row['reference']==PEN, row[m]==PEN) for row in rows]
        tp, tn, fp, fn = [labels.count(pair) for pair in [(1,1),(0,0),(0,1),(1,0)]]
        latency = np.array([x[m] for x in timings.values()])/1000
        summary[m] = dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp+tn)/len(rows),
                          false_safe=fn/(fn+tp), false_positive=fp/(tn+fp),
                          three_state=sum(x[m]==x['reference'] for x in rows)/len(rows),
                          contact_hits=sum(x[m]==x['reference']=='CONTACT' for x in rows),
                          median_us=float(np.median(latency)), p95_us=float(np.percentile(latency,95)),
                          misses=[x['case'] for x in rows if x['reference']==PEN and x[m]!=PEN],
                          rejects=[x['case'] for x in rows if x['reference']!=PEN and x[m]==PEN])
    return summary


def present(out, rows, summary):
    fig, (ax, timing) = plt.subplots(1, 2, figsize=(11, 9), width_ratios=[1.7, 1])
    keys = ['reference', *METHODS]
    for i, row in enumerate(rows):
        for j, k in enumerate(keys):
            color = '#edf2f6'
            if row[k] != row['reference']:
                color = '#f9aa95' if row['reference']==PEN else '#f8d576' if row[k]==PEN else '#b4dcea'
            ax.add_patch(plt.Rectangle((j-.48,i-.46),.96,.92,color=color))
            ax.text(j,i,row[k][0],ha='center',va='center',fontsize=9)
    ax.set(xlim=(-.5,4.5), ylim=(len(rows)-.5,-.5), xticks=range(5),
           xticklabels=['Bullet', *METHODS], yticks=range(len(rows)),
           yticklabels=[r['case'] for r in rows])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,labelsize=9)
    ax.set_title('F   Free      C   Contact      P   Penetration',pad=14)
    timing.set_position([.69,.35,.26,.35])
    for i,m in enumerate(METHODS):
        a,b = summary[m]['median_us'],summary[m]['p95_us']
        timing.plot([a,b],[i,i],color='#628190',lw=3)
        timing.scatter([a,b],[i,i],color=['#145272','#c76524'],zorder=3)
        timing.text(a,i-.19,f'{a:.1f} / {b:.1f}',fontsize=9)
    timing.set(yticks=range(4),yticklabels=METHODS,xscale='log',ylim=(3.5,-.6),
               xlabel='Microseconds (log scale)',title='Median / p95 per query')
    fig.text(.64,.82,'Red     Missed penetration\nGold   False rejection\nBlue    Free / contact mismatch',linespacing=1.7)
    fig.subplots_adjust(left=.17,right=.94,top=.91,bottom=.04,wspace=.36)
    timing.set_position([.68,.3,.28,.4])
    fig.savefig(out/'visualizations/comparison.png',dpi=140)
    plt.close(fig)
    lines = ['# E1.7 轨迹验证技术对照', '',
             '每行共享同一条恒速恒角速度轨迹。仅 PENETRATION 为阳性。时延单位为微秒。', '',
             '|方法|TP/TN/FP/FN|二分类准确率|漏检率|误报率|三态准确率|接触命中数|中位数/P95|',
             '|---|---|---|---|---|---|---|---|']
    for m,s in summary.items():
        lines.append(f"|{m}|{s['tp']}/{s['tn']}/{s['fp']}/{s['fn']}|{s['accuracy']:.2%}|"
                     f"{s['false_safe']:.2%}|{s['false_positive']:.2%}|{s['three_state']:.2%}|"
                     f"{s['contact_hits']}|{s['median_us']:.2f}/{s['p95_us']:.2f}|")
    lines += ['', '![逐例三态与耗时](visualizations/comparison.png)', '',
              '## 逐例差异', '']
    for row in rows:
        diff = [f'{m}={row[m]}' for m in METHODS if row[m]!=row['reference']]
        if diff:
            lines.append(f"- {row['case']} 参考 {row['reference']}，{'，'.join(diff)}")
    lines += ['', '原始 logs/*.npy 各列为世界 x、y、z、普通墙及薄墙的有符号距离。'
              '单次查询耗时见 logs/latency_ns.json。参考分类半步界不确定的用例见 results.csv 的 stable=False。'
              '详见[预定方案](../../../experiments/E1_7_verification/design.md)。']
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    config = dict(seed=0, cases=cases(), repeats=31, warmup=3, methods=METHODS,
                  fields=['name','xyz','heading_rad','speed_mps','yaw_rps','seconds','radius_m'],
                  camera=dict(size=[320,240], fov=70, near=.1, far=20, stride=2, R=4,
                              poses=[[[1,0,1.4],[5,0,1.4]],[[7,-3,1.4],[11,-3,1.4]]]),
                  scene='wms.scene.Scene', cylinder_height_m=1.2, eps_m=EPS,
                  reference_step_m=.001, slab_dt_max=.05, sagitta_max_m=.0001)
    out, env = start_run('E1_7_verification', config, __file__)
    print(out, flush=True)
    rows, metrics = [], {}
    try:
        metrics['methods'] = measure(config, out, rows)
        metrics['uncertain'] = [r['case'] for r in rows if not r['stable']]
        metrics['contact_count'] = sum(r['reference']=='CONTACT' for r in rows)
        report = present(out, rows, metrics['methods'])
    except Exception:
        finish_run(out, env, rows, metrics, traceback.format_exc(), traceback.format_exc())
        raise
    finish_run(out, env, rows, metrics, report)
    print(json.dumps(metrics))
