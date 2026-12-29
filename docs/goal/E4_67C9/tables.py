"""Regenerate all report rows from archived aggregates. No case selection."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads((ROOT/p).read_bytes())


def prediction(stage):
    print('|方法|主检验 %|自身置换 %|四格全对 %|动态报警|自由误警|接触报警|Brier|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, row in read(stage+'/summary.json').items():
        m, a = row['main']['rate'], row['absolute']
        rates = [f"{100*m[k]:.2f}" for k in ('primary', 'permuted', 'four_correct')]
        alarms = [str(a[k]['alarm']) for k in ('dynamic', 'free', 'contact')]
        b = f"{a['dynamic_brier']:.5f}" if 'dynamic_brier' in a else '—'
        print('|'+ '|'.join([name, *rates, *alarms, b])+'|')


def parts():
    t = {**read('D/attribution.json'), **read('PixelCross/pixels.json')}
    print('|输入|正向 / 反向格数|正向 %|反向 %|净差 pp|平均作用差|受阻端|自由端|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, q in t.items():
        terms = q['terms']
        m, c = terms['T']['mean'], terms['T']['counts']
        endpoint = [terms[k]['mean']['a_minus_b'] for k in ('T_blocked_geometry', 'T_free_geometry')]
        print(f"|{name}|{c['primary']} / {c['reverse']}|{100*m['primary']:.2f}|"
              f"{100*m['reverse']:.2f}|{100*m['advantage']:+.2f}|{m['a_minus_b']:+.5f}|"
              f"{endpoint[0]:+.5f}|{endpoint[1]:+.5f}|")


def third(subset):
    print('|输入|正向 / 反向格数|净差 pp|净差删场景范围 pp|平均作用差|作用差删场景范围|绝对差均值|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name, r in read('Third/third.json')['results'].items():
        p = r[subset]
        c, m, s = p['counts'], p['mean'], p['leave']
        lo, hi = s['advantage']
        a, b = s['a_minus_b']
        print(f"|{name}|{c['primary']} / {c['reverse']}|{100*m['advantage']:+.2f}|"
              f"[{lo*100:+.2f}, {hi*100:+.2f}]|{m['a_minus_b']:+.5f}|"
              f"[{a:+.5f}, {b:+.5f}]|{m['abs_a_minus_b']:.5f}|")


def swaps():
    print('|输入|原序主检验 %|排列平均 %|循环错配 %|对平均的动态变化|对平均的自由变化|对错配的动态变化|对错配的自由变化|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, x in read('Swap/exchange.json').items():
        rates = [f"{100*x[k]['primary']:.2f}" for k in ('original','mean','roll')]
        shifts = []
        for k in ('mean','roll'):
            for q in ('dynamic','free'):
                v = x[k]['transitions'][q]
                shifts.append(f"+{v['added']} / −{v['removed']}")
        print('|'+'|'.join([name, *rates, *shifts])+'|')


if __name__ == '__main__':
    print('# C9　完整对照表\n')
    print('主检验、置换和四格全对按场景等权。动态、自由、接触报警分母分别为 228、2,719、11。'
          '匀速和二次外推各有 44 个动态、345 个自由和 6 个接触未决。Brier 分母为 2,947。'
          'pp 为百分点。按行名对照各阶段 JSON，部分基准跨表重复。\n')
    for stage, label in [('B', '整段读出'), ('C', '逐来源读出'), ('R', '像素对照')]:
        print(f'## {stage}　{label}\n')
        prediction(stage)
        print()
    print('## 事后来源置换\n\n恢复原序后新增 / 撤回的报警次数。\n')
    swaps()
    print('\n## 两个几何参照的内容分解\n\n作用差为变化动作减恒安动作的内容效应，单位 logit。\n')
    parts()
    print('\n## 固定第三段几何\n\n全部 415 个四格。\n')
    third('full')
    print('\n第三段有可用轨迹的 371 个四格。\n')
    third('active')
