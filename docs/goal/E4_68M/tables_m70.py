"""Regenerate the tables and paired examples in M70 with Python stdlib only."""
from check_reference import data

LABELS = dict(full='交换监督', plain='无干预监督', reverse='反向监督', shuffled='部位标签置换',
              static='局部读出不见动作', **{'global': '广播均值'}, shifted='错位重训',
              pseudo='等长伪动作', geometry='纯几何', roll='推理错位', m64_gate='M64 支持量',
              m64_motion='M64 运动', m64_geometry='M64 几何')


def row(items):
    print('|'+'|'.join(map(str, items))+'|')


def report():
    p = data('swaplearn1')
    row(['F3', '原排序 /90', '换 P 后', '换 N 后', 'P 响应', 'N 响应',
         '严格差宏均', '异动作差宏均', '直接动作效应宏均'])
    row(['---']+['---:']*8)
    for k, r in p['paths'].items():
        row([LABELS[k], *r['changed_pos'][:2], r['changed_neg'][1],
             *[f"{r[v][0 if v in ('pos','neg') else 1]:.4f}" for v in
               ('pos', 'neg', 'strict', 'select', 'crossed')]])
    print()
    row(['F3', '首位 /90', '联合 /90', '活动报警 /96', '自由误警 /977', '接触误警 /4',
         'Brier ↓', '对数损失 ↓'])
    row(['---']+['---:']*7)
    for k, v in p['paths'].items():
        b, l = p['curves']['f3'][k]['overall']
        no = k in ('global', 'geometry')
        row([LABELS[k], '—' if no else v['first'], '—' if no else v['joint'],
             sum(v['errors'][:2]), *v['errors'][3:], f'{b:.6f}', f'{l:.6f}'])
    print()
    row(['89 史迁移', '换史 /180', '换动作 /74', '活动报警 /111', '补警 /4',
         '新增自由误警 /2376', '新增接触误警 /8', 'Brier ↓', '对数损失 ↓'])
    row(['---']+['---:']*8)
    t = p['transfer']
    for k, v in t['panel'].items():
        a, e = v['alarms'], v['extra']
        row([LABELS[k], v['history'][0], t['micron'][k][0], a[0]+a[2], e[0]+e[2],
             e[3], e[4], f"{v['brier']:.6f}", f"{v['nll']:.6f}"])


if __name__ == '__main__':
    report()
