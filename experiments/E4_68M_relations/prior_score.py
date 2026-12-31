"""M37b. OUT GRID DATA SENSOR MODEL OWNER. Sealed historical records only."""
import json
from pathlib import Path
import sys

import numpy as np

from . import prior_site as ps
from .leverage import check, load, digest, pinned, seal, OWNER
from .signature_targets import save

GRID = '826286809d8ec4bcdcc8de38560244b9494f80c7cd211518f609ec07be22b796'
SENSOR = '89faa24c73afa1d063c351cfbfda378a91972effa354d0a28745b728156e73ed'
MODEL = ps.access.PINS['model']


def read_grid(out, folder, ids):
    check(pinned(out, folder) == GRID, 'rays receipt')
    m = json.loads((folder/'done.json').read_bytes())
    check(m['script'] == digest(Path(ps.__file__)), 'archived rule')
    result = []
    for n in ('old.npz', 'reply.npz'):
        check(digest(folder/n) == m['files'][n], 'pixel hash')
        with np.load(folder/n) as z:
            check(np.array_equal(ids, z['ids']), 'population')
            result.append(z['depth'])
    return result


def surrounding(z):
    return np.stack([z[:, r:r+29, c:c+51].reshape(len(z), -1)
                     for r in range(2) for c in range(2)], -1)


def partition(hit, far):
    check(hit.dtype == far.dtype == bool and hit.shape[:-1] == far.shape, 'site support')
    stale = hit.any((1, 2))
    seen = (hit & far[..., None]).any((1, 2))
    residual = (hit & ~far[..., None]).any((1, 2))
    return dict(history=stale, at_least_one=seen, all_pass=stale & ~residual, remaining=residual)


def assess(fields, y, contact, linked, group):
    labels = [y, ~(y | contact), contact]
    result = {}
    for name, region in [('all', y | ~y), ('remote', (~linked)[:, None])]:
        for part, jj in [('request', np.arange(34) == 0), ('alternatives', np.arange(34) != 0)]:
            sel = region & jj
            cell = {}
            for key, value in fields.items():
                cell[key] = [int((sel & value & lab).sum()) for lab in labels]
            cell['components_with_all_pass'] = int(len(np.unique(group[(sel & fields['all_pass']).any(1)])))
            result[name+'_'+part] = cell
    return result


def main(out, grid, data, sensor, model, owner):
    ids, x = ps.access.public_inputs(data)
    old, reply = read_grid(out, grid, ids)
    dist, _ = ps.panel(x, ids, old)
    hit = (dist < .199) & (old > 0)[..., None]
    lab = ps.relation(old, reply)
    far = lab == 2
    adj = surrounding(x['z'][ids, 48].astype(float))
    coarse = adj.min(-1, keepdims=True) > old+.020
    avg = (adj.mean(-1, keepdims=True) > old+.020) & (adj.min(-1, keepdims=True) > 0)
    res = partition(hit, far)
    res.update(corners=partition(hit, coarse)['all_pass'], mean=partition(hit, avg)['all_pass'])
    with load(out, sensor, SENSOR) as s, load(out, model, MODEL) as m, load(out, owner, OWNER) as o:
        check(all(np.array_equal(ids, z['ids']) for z in (s, m, o)), 'history order')
        y, contact, linked, comp = (o[k] for k in ('y', 'contact', 'linked', 'component'))
        dense, sparse = s['dense'], s['sparse']
        check(not (hit.any(1) & ~dense[:, list(ps.STAMP)]).any(), 'dense sweep')
        res.update(population=np.ones_like(y), centre_old=sparse[:, list(ps.STAMP)].any(1),
                   dense_old=dense[:, list(ps.STAMP)].any(1), dense_now=dense[:, 48],
                   now_clear_and_old_pass=res['all_pass'] & ~dense[:, 48])
        for arm in ('hy', 'geometry'):
            alarm = m[arm].astype(bool)
            res[arm] = alarm
            res['challenged_'+arm] = alarm & res['all_pass']
            res['new_'+arm] = ~alarm & res['all_pass']
    keep = hit.any(-1)
    def detail(sel, pred):
        return np.bincount((2*far+pred)[sel].astype(int), minlength=4).tolist()
    tables = {key: [detail(mask, pred) for pred in (coarse, avg)] for key, mask in
              [('all', keep), ('request', hit[..., 0])]}
    count = hit[..., 0].sum((1, 2))
    summary = assess(res, y, contact, linked, comp)
    check(not (y & contact).any() and not (res['history'] ^ (res['remaining'] | res['all_pass'])).any(),
          'accounting')
    req = ['history', 'all_pass', 'corners', 'mean', 'dense_now', 'hy', 'geometry']
    rows = np.column_stack([ids, comp, count, y[:, 0], contact[:, 0], *(res[k][:, 0] for k in req)])
    sha = save(out, 'cases.npz', ids=ids, y=y, contact=contact, **res)
    seal(out, files={'cases.npz': sha}, grid=GRID, model=MODEL, sensor=SENSOR, owner=OWNER,
         script=digest(Path(__file__)), counts=summary, tables=tables,
         columns=['id', 'component', 'hits', 'danger', 'contact', *req],
         requests=rows[count > 0].tolist(),
         scope='Post hoc diagnostic. Neither a deployed policy nor grounds to cancel an alert.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
