"""Score locked C22-A predictions on the archived C17-E2 development panel."""
import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C16_value import score as c16
from experiments.E4_67C17_intent import focus as e, natural as b
from experiments.E4_67C21_review import implicit as prev


def paired(rows, risk, hits, proof, scene, group, reverse):
    """Marginal order, physical witnesses and their conjunction on identical rows."""
    danger = rows[:, [0, 3]] if reverse else rows[:, :1]
    upper = proof.any(-1).ravel()[danger].all(1)
    result = dict(n=len(rows), distinct_danger=len(np.unique(danger)), ceiling=int(upper.sum()))
    outcomes = {}
    for key, value in risk.items():
        s = value.ravel()[rows]
        if reverse:
            flags = prev.flags(s, np.array([True, False, False, True]))
            order = flags['both_rank']
            strict = flags['all_rank']
            absolute = flags['four_correct']
        elif rows.shape[1] == 4:
            a, c, d, f = s.T
            order = a-c > abs(d-f)+prev.c9.TOL
            strict = order & (a-d > prev.c9.TOL)
            absolute = ((s >= 0) == [True, False, False, False]).all(1)
        else:
            order = strict = s[:, 0]-s[:, 1] > prev.c9.TOL
            absolute = (s[:, 0] >= 0) & (s[:, 1] < 0)
        table = dict(ordered=int(order.sum()), strict=int(strict.sum()), absolute=int(absolute.sum()))
        if key in hits:
            verified = hits[key].ravel()[danger].all(1)
            require(not (verified & ~upper).any(), 'proof ceiling')
            joint = order & verified
            table.update(proof=int(verified.sum()), joint=int(joint.sum()),
                         strict_joint=int((strict & verified).sum()),
                         absolute_joint=int((absolute & verified).sum()),
                         joint_scenes=int(len(np.unique(scene[danger[joint, 0]//34]))),
                         joint_histories=int(len(np.unique(danger[joint]//34))),
                         joint_by_scene=np.bincount(scene[danger[joint, 0]//34], minlength=22).tolist(),
                         joint_groups=int(len(np.unique(group[danger[joint, 0]//34]))))
            outcomes[key] = joint
        result[key] = table
    for key, v in outcomes.items():
        result[key]['H_gain'] = int((outcomes['H'] & ~v).sum())
        result[key]['H_loss'] = int((~outcomes['H'] & v).sum())
    return result


def evaluate(folder, x):
    meta = check(folder, prev.E2)
    require(meta['stage'] == 'score' and meta['parents']['blind'] == prev.E1, 'C17-E2')
    fields = ('ids', 'actions', 'label', 'proof', 'scene', 'group', 'v3', 'query__dual_geo',
              'hit__H', 'hit__geo', 'risk__H', 'risk__geo', 'risk__G', 'risk__X',
              'queue__H', 'data__ix', 'data__y', 'data__gate', 'data__scene')
    z = dict(zip(fields, b.select(folder/'private.npz', meta['private'], fields), strict=True))
    require(all(np.array_equal(x[k], z[k]) for k in ('actions', 'ids'))
            and z['proof'].dtype == bool and z['proof'].shape == (90, 34, 144),
            'development registration')
    data = {k[6:]: v for k, v in z.items() if k.startswith('data__')}
    ix, y, gate = data['ix'], data['y'], data['gate']
    prev.roster(ix, x['actions'])
    rows, rect = b.s.panels(ix, y, gate)
    masks = {k: z['label'].ravel()[ix] == label for k, label in zip(b.s.SIZES, c16.LABELS, strict=True)}
    require({k: int(m.sum()) for k, m in masks.items()} == b.s.SIZES
            and np.array_equal(masks['dynamic'], gate & (y == 1) & (prev.c9.LENGTH > 0))
            and np.array_equal(masks['free'], gate & (y == 0) & (prev.c9.LENGTH > 0))
            and np.array_equal(z['scene'][ix[:, 0, 0]//34], data['scene']), 'CF panel')
    risk = {k[6:]: v for k, v in x.items() if k.startswith('risk__')}
    risk.update(C17=z['risk__H'], C17_geo=z['risk__geo'], G=z['risk__G'], X=z['risk__X'])
    hits = {k[5:]: np.take_along_axis(z['proof'], v, -1).any(-1)
            for k, v in x.items() if k.startswith('idx__')}
    hits.update(C17=z['hit__H'], C17_geo=z['hit__geo'], dual_geo=z['query__dual_geo'])
    danger = z['label'] == 'BLOCK'
    pending = danger & (z['v3'] == 'UNKNOWN')
    ceiling = z['proof'].any(-1)
    require(np.array_equal(hits['direct'], hits['C17']) and int((danger & hits['C17']).sum()) == 60
            and int((danger & hits['dual_geo']).sum()) == 69 and int(pending.sum()) == 86
            and int((ceiling & danger).sum()) == 91, 'reference proof replay')
    ranks = b.risk_report(risk, z, data, masks, rows, rect)
    budget, raw = e.budget(risk, hits, z)
    require(all(m['selected'] == 352 and m['eligible'] == 2348 for m in budget.values())
            and np.array_equal(raw['queue__C17'], z['queue__H']), 'queue accounting')
    locations = {}
    for key, v in hits.items():
        row = dict(all=int((v & danger).sum()), pending=int((v & pending).sum()),
                   H_minus=c16.paired(hits['H'], v, z['scene'], danger),
                   H_pending_minus=c16.paired(hits['H'], v, z['scene'], pending))
        if 'idx__'+key in x:
            idx = x['idx__'+key]
            selected = np.take_along_axis(z['proof'], idx, 2)
            row.update(first=int((selected[..., 0] & danger).sum()),
                       multiple=int(((selected.sum(-1) > 1) & danger).sum()),
                       recovered_by_second_pair=int((~selected[..., :2].any(-1) & v & danger).sum()))
        locations[key] = row
    reverse = next(r for name, r, _ in prev.c9._rectangles(y, gate) if name == 'reverse')
    g, p, i, j, a, d = reverse
    rows['reverse'] = np.column_stack([ix[g, i, a], ix[g, j, a], ix[g, i, d], ix[g, j, d]])
    require(len(g) == 13 and len(np.unique(3*g+p)) == 8 and len(np.unique(data['scene'][g])) == 5,
            'reversal population')
    joint = {k: paired(r, risk, hits, z['proof'], z['scene'], z['group'], k == 'reverse')
             for k, r in rows.items()}
    require(joint['reverse']['C17']['joint'] == 0 and joint['reverse']['ceiling'] == 8,
            'C21-I replay')
    effect = {}
    moving = x['actions'].any(-1)
    for key, score in risk.items():
        diff = risk['H']-score
        effect[key] = dict(changed=int(((abs(diff) > prev.c9.TOL) & moving).sum()),
                           mean_abs=float(abs(diff[moving]).mean()),
                           H_alarm_minus={name: c16.paired(risk['H'] >= 0, score >= 0, z['scene'],
                                                          z['label'] == name)
                                          for name in ('BLOCK', 'FREE', 'CONTACT')})
    # Namespace C17 fields to avoid overwriting this run's H queue or H hits.
    raw.update({('prior__'+k if k.startswith(('queue__', 'risk__', 'hit__')) else k): v
                for k, v in z.items()})
    raw.update({'row__'+k: v for k, v in rows.items()})
    raw.update({'hit__'+k: v for k, v in hits.items()})
    population = dict(sizes=b.s.SIZES, pending=int(pending.sum()), slate=int((danger & ceiling).sum()),
                      pending_slate=int((pending & ceiling).sum()), reversals=len(g), pairs=8, scenes=5)
    return dict(population=population, risk=ranks, budget=budget, location=locations, joint=joint,
                effects=effect), raw
