"""Print two archived decisions without access to private RGB-D or a simulator."""
from pathlib import Path
import csv

RUN=Path(__file__).resolve().parents[1]/'outputs/E2_10_action/run_20261215_202526_629748'


def pair():
    with (RUN/'results.csv').open() as f:
        cases=[r for r in csv.DictReader(f)
               if (r['seed'],r['condition'],r['panel'],r['arm'],r['tick'],r['cid'])
               ==('210201','clean','arms','base','11','line_b')
               and r['scene'] in ('low','overhead')]
    if sorted(x['scene'] for x in cases)!=['low','overhead']:
        raise ValueError('pair is incomplete')
    return cases


if __name__=='__main__':
    print('E2.10 归档 · 210201 · 相机已转身 · 候选沿世界 +X 移动 75.8 cm，未实际执行')
    for r in pair():
        name='矮栏' if r['scene']=='low' else '头顶横杆'
        print(f"{name}  真实间隙 {float(r['ref'])*1000:+.2f} mm  "
              f"第 {r['source_tick']} 帧像素 {r['pixel']}  "
              f"估计 {float(r['gap'])*1000:+.2f} mm  "
              f"{r['physical']}  {r['decision']}")
