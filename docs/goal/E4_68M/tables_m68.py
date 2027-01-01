"""Render the full M68 decision table from archived counts with no training dependencies."""
from check_reference import data

NAMES = {
    'full': '均值门、同址选路',
    'roll': '仅错位选路相似度',
    'reverse': '同址门、均值选路',
    'local': '两路同址',
    'global': '两路均值',
    'motion': '仅运动',
    'geometry': '纯几何',
    'shift': '均值门、错位重训',
    'motion_route': '均值门、运动选路',
    'local_motion_route': '同址门、运动选路',
    'm64_gate': 'M64 支持量',
    'm64_motion': 'M64 运动',
    'm64_geometry': 'M64 几何',
}


def name(k):
    return NAMES[k.removesuffix('_plain')]+('，无辅助' if k.endswith('_plain') else '')


def emit(values):
    print('|'+'|'.join(map(str, values))+'|')


def report():
    p = data('splitroute2')
    emit(['F3 训练及折外验证', '方向 /2236', '首位 /90', '前四 /90', '联合 /90',
          '活动报警 /96', '自由误警 /977', 'Brier ↓', '对数损失 ↓'])
    emit(['---']+['---:']*8)
    for k, v in p['paths'].items():
        b, l = p['curves']['f3'][k]['overall']
        emit([name(k), v['mixed'][0], v['first'], v['four'], v['joint'],
              sum(v['errors'][:2]), v['errors'][3], f'{b:.6f}', f'{l:.6f}'])
    print()
    emit(['89 史迁移及另训参照', '换史 /180', '换动作 /74', '活动报警 /111', '补警 /4',
          '新增自由误警 /2376', '新增接触误警 /8', 'Brier ↓', '对数损失 ↓'])
    emit(['---']+['---:']*8)
    t = p['transfer']
    for k, v in t['panel'].items():
        a, e = v['alarms'], v['extra']
        emit([name(k), v['history'][0], t['micron'][k][0], a[0]+a[2], e[0]+e[2],
              e[3], e[4], f"{v['brier']:.6f}", f"{v['nll']:.6f}"])


if __name__ == '__main__':
    report()
