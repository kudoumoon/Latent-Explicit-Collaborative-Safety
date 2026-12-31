"""M40 OUT MODEL TRANSFER DENSITY OWNER. Factor last readout only."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from . import leverage as lev, optional_score as os
from .leverage import check, load, pinned, digest, seal, OWNER, SEEDS
from .signature_targets import save


def final_hits(model, ref, ids, arm):
    first = ref[f'{arm}_6801_hit'][ids]
    check(all(np.array_equal(first, ref[f'{arm}_{s}_hit'][ids]) for s in SEEDS), 'support seeds')
    rows = model[arm+'_rows'][:, :3]
    h, a, j = rows.T.astype(int)
    slot = np.searchsorted(ids, h)
    val = model[arm+'_support']
    check(np.array_equal(ids[slot], h) and np.array_equal(rows, rows.astype(int))
          and np.isin(val, [0, 1]).all() and first[slot, a, j].all()
          and len(np.unique(rows, axis=0)) == len(h), 'post-selection rows')
    result = first.copy()
    result[slot, a, j] = val.astype(bool)
    return result


def diagnostics(y, contact, base, after, component):
    cases = {}
    for label, keep in [('danger', y), ('free', ~(y | contact)), ('contact', contact)]:
        win = keep & (after == y) & (base != y)
        loss = keep & (base == y) & (after != y)
        ids = np.unique(component)
        vals = [int(win[component == g].sum()-loss[component == g].sum()) for g in ids]
        cases[label] = dict(changes=[int(win.sum()), int(loss.sum())],
                            components=[sum(v > 0 for v in vals), sum(v < 0 for v in vals)],
                            delta=vals)
    return cases


def main(out, model, ref, density, owner):
    p = lev.fs.PINS
    check(pinned(out, density) == os.op.al.transfer.PINS['density'], 'density')
    info = json.loads((density/'done.json').read_bytes())
    with load(out, model, p['model']) as m, load(out, ref, p['fit']) as t:
        ids = m['ids']
        check(np.array_equal(ids, np.flatnonzero(t['eligible'])), 'eligibility')
        source = np.stack([t[f'source_{s}'][ids] for s in SEEDS])
        fixed = t['fixed_prob'][ids]
        law, face, hit, saved = {}, {}, {}, dict(ids=ids, fixed=fixed)
        for arm in lev.ARMS:
            hit[arm] = final_hits(m, t, ids, arm)
            face[arm] = t[f'{arm}__hit'][ids].any(-1)
            law[arm] = []
            for seed in SEEDS:
                w, b = lev.pl.ch.sh.read_law(density, info, f'{arm}_{seed}', t['fold'])
                law[arm].append((w[ids], b[ids]))
            saved[arm+'_peak'] = np.stack([(s[:, None]*hit[arm]).max(-1) for s in source], -1)
            saved[arm+'_face'] = face[arm]
            saved[arm+'_n'] = hit[arm].sum(-1)
            saved[arm+'_pick'] = os.sc.cs.nomination(hit[arm], source.mean(0))
        errors = {}
        for h, l, f in product(lev.ARMS, repeat=3):
            k = '_'.join((h, l, f))
            risk, alarm = os.sc.cs.estimate([hit[h]]*len(SEEDS), source, law[l], fixed, face[f])
            if h == l == f:
                err = float(np.abs(m[h+'_risk']-risk).max())
                check(err <= 1.e-6 and np.array_equal(alarm, m[h]), 'replay '+k+' '+str(err))
                errors[h] = err
            saved[k] = alarm
            saved[k+'_risk'] = risk
    sha = save(out, 'cases.npz', **saved)
    results = {}
    with load(out, owner, OWNER) as o:
        check(np.array_equal(ids, o['ids']), 'outcome order')
        component, y, contact = o['component'], o['y'], o['contact']
        base = saved['geometry_geometry_geometry']
        regions = dict(all=np.ones_like(y), request=np.arange(34) == 0,
                       remote=~o['linked'][:, None],
                       remote_request=(~o['linked'][:, None]) & (np.arange(34) == 0))
        for mix in product(lev.ARMS, repeat=3):
            k = '_'.join(mix)
            pred = saved[k]
            r = {part: os.alarms(pred, base, y, contact, sel) for part, sel in regions.items()}
            for part, jj in [('request', slice(1)), ('all', slice(None))]:
                r['delta_'+part] = diagnostics(y[:, jj], contact[:, jj], base[:, jj], pred[:, jj],
                                               component)
            h, a = np.nonzero(base != pred)
            r['changes'] = np.column_stack([ids[h], a, pred[h, a], y[h, a], contact[h, a]]).tolist()
            results[k] = r
        rows = []
        for i, h in enumerate(ids):
            if (base[i, 0] == saved['hy_hy_hy'][i, 0]) and h not in (88, 90):
                continue
            row = dict(id=int(h), component=int(component[i]), y=bool(y[i, 0]),
                       contact=bool(contact[i, 0]), fixed=float(fixed[i, 0]))
            for arm in lev.ARMS:
                row[arm] = dict(n=int(saved[arm+'_n'][i, 0]), pick=int(saved[arm+'_pick'][i, 0]),
                                face=bool(face[arm][i, 0]), peak=saved[arm+'_peak'][i, 0].tolist(),
                                risk=[float(saved[f'{arm}_{l}_geometry_risk'][i, 0]) for l in lev.ARMS])
            rows.append(row)
    seal(out, files={'cases.npz': sha}, script=digest(Path(__file__)), model=p['model'],
         transfer=p['fit'], density=os.op.al.transfer.PINS['density'], owner=OWNER,
         arms=lev.ARMS, cases=rows, panel=results, components=np.unique(component).tolist(),
         replay=errors, scope='Post-selection interventions. Support, law, surface. '
         'Error counts danger/free/contact. Paired reference is geometry. Selected motions '
         'and contests were computed under each original pipeline, not rerun.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
