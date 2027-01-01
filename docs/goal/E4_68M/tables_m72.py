"""Generate M72 result tables from verified summaries."""
from check_reference import data
from tables_m70 import row

LABELS = dict(roll='推理错位', full='活动区内双差', raw='原始双差', plain='无辅助', reverse='反向',
              broadcast='全局广播', shifted='位置错位', pseudo='等长伪动作',
              geometry='几何含查询量', m64_gate='M64 支持量', m64_motion='M64 运动',
              m64_geometry='M64 几何')


def report():
    p = data('field2')
    row(['训练', '总双差', '共同项', '局部剩余', '局部与错位之差', '严格局部差', '自然差', '自然严格差'])
    row(['---']+['---:']*7)
    for k, r in p['paths'].items():
        v = ['—']*5
        if 'all' in r:
            v = [f'{x[1]:.5f}' for x in [r['all']['dd'], r['common']['dd'], r['residual']['dd'],
                                       r['increment'], r['residual']['strict']]]
        row([LABELS[k], *v, f"{r['natural'][1]:.4f}", f"{r['stable'][1]:.4f}"])
    print()
    row(['F3', '换史 /90', '首位 /90', '联合 /90', '活动报警 /96', '自由误警 /977', '接触误警 /4',
         'Brier ↓', '对数损失 ↓'])
    row(['---']+['---:']*8)
    for k, v in p['paths'].items():
        b, l = p['curves']['f3'][k]['overall']
        no = k in ('broadcast', 'geometry')
        row([LABELS[k], v['rank'], '—' if no else v['first'], '—' if no else v['joint'],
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
