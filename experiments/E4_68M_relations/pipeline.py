"""M23. OUT FIT DATA DENSITY SEGMENT REFERENCE CAP B1 B2 B9 B10."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import choice as ch, choice_null as null
from .curve_fit import pinned

ARMS = ('hy', 'geometry', 'shifted')
SIZE = dict(hy=615, geometry=553, shifted=557)


def intersect(parts, flags, contest):
    touched = parts & flags[:, None, :] & contest[None, :, None]
    check(not touched[:2].any(), 'unsupported earlier interval')
    return np.nonzero(touched[2])


def proposals(z, sg, public, arm):
    ids = sg['ids']
    flags = sg[arm+'_6801_flags'][:, 0]
    hit, contest = z[arm+'_6801_hit'], sg[arm+'_contest']
    delta = z[arm+'_6801_delta']
    for s in ch.SEEDS[1:]:
        check(np.array_equal(hit, z[f'{arm}_{s}_hit'])
              and np.array_equal(flags, sg[f'{arm}_{s}_flags'][:, 0])
              and np.array_equal(delta, z[f'{arm}_{s}_delta'], equal_nan=True), 'shared disputes')
    out = {}
    for t, h in enumerate(ids):
        sites = np.flatnonzero(flags[t].any(0) & (hit[h] & contest[t, :, None]).any(0))
        if not len(sites):
            continue
        k, depth, action = [public[key][h].astype(float) for key in ('k', 'z', 'action')]
        y, x = np.divmod(sites, 52)
        uv = np.stack([12*x+6, 12*y+6, np.ones_like(x)], -1)
        point = (uv @ np.linalg.inv(k).T)*depth[48, y, x, None]
        past = np.concatenate([point[None], point[None]+delta[h, ::-1][:, sites].astype(float)])
        parts = ch.sh.support(point, past, action, hit[h][:, sites])
        i, pos = intersect(parts, flags[t][:, sites], contest[t])
        if not len(i):
            continue
        unique, j = np.unique(pos, return_inverse=True)
        j = j.reshape(-1)
        loc = sites[unique]
        current, paths = point[unique], past[:, unique]
        valid, stats = ch.alt.alternatives(current, paths, action, k, depth, 2)
        rows = np.column_stack((np.full(len(i), h), i, sites[pos], np.full(len(i), 2),
                                stats[i, j], valid['joint'][i, j]))
        out[int(h)] = (loc, (current, paths, action, k, depth, hit[h][:, loc],
                             flags[t][:, loc]), i, j, rows)
    check(sum(len(v[2]) for v in out.values()) == SIZE[arm], 'change support '+arm)
    return out


def screen(z, sg, rows, factors, density, meta, arm):
    ids = sg['ids']
    key = np.searchsorted(ids, rows[:, 0]), rows[:, 1], rows[:, 2]
    check(np.array_equal(ids[key[0]], rows[:, 0]) and
          len(np.unique(rows[:, :3], axis=0)) == len(rows), 'alignment')
    fixed, face = z['fixed_prob'][ids], z[arm+'__hit'][ids].any(-1)
    hit = z[arm+'_6801_hit'][ids]
    predictions = {k: [] for k in factors}
    for s in ch.SEEDS:
        tag = f'{arm}_{s}'
        w, b = ch.sh.read_law(density, meta, tag, z['fold'])
        prior, raw = z[f'source_{s}'][ids], z[tag+'_prob'][ids]
        for key_name, value in factors.items():
            predictions[key_name].append(ch.aggregate(
                raw, prior, hit, key, value, w[ids], b[ids]))
    out = {}
    for name, pred in predictions.items():
        risk = (fixed[None]+(1.-fixed[None])*np.stack(pred).astype(float)).mean(0)
        alarm = ((risk >= .5) | face).astype(np.int8)
        check(((sg[arm+'_joint'] <= alarm) & (alarm <= sg[arm+'_original'])).all(),
              'outside original bounds')
        if name == 'base':
            check(np.array_equal(alarm, sg[arm+'_joint']), 'M20 replay')
        else:
            out[name+'_risk'], out[name] = risk, alarm
    return out


@torch.no_grad()
def replay(dev, z, sg, public, folders, density, meta):
    panels = {a: proposals(z, sg, public, a) for a in ARMS}
    buf = torch.empty(1, len(ch.wb.TAPS), 1560, len(ch.wb.LAYERS)*ch.wb.WIDTH, dtype=ch.wb.DT)
    addr = ch.tr.rf.me.align.window(dev)[0].cpu().numpy()
    offsets = {arm+'_delta': z[arm+'_6801_delta'] for arm in ARMS}
    errors, data = {}, {}
    fold = z['fold']
    for h in sorted(set().union(*panels.values())):
        ch.recover_points(h, folders, buf)
        sub = {k: v[[h]] for k, v in public.items()}
        _, obs = ch.tr.model_inputs(sub, buf, np.arange(1), dev)
        scores, errors[h] = ch.logits(obs, density, meta, fold, h, offsets)
        del obs
        for arm, panel in panels.items():
            if h not in panel:
                continue
            sites, inputs, i, j, rows = panel[h]
            result = ch.assess(*inputs, addr[sites], {k: v[:, sites] for k, v in scores.items()},
                               i, j, rows)
            for field, item in [('rows', rows), ('code', result['index_'+arm]),
                                ('base', result['retained']), ('support', result['factor_'+arm]),
                                ('stress', result['factor_'+arm+'_ties'])]:
                data.setdefault(arm+'_'+field, []).append(item)
        print(h, errors[h], flush=True)
    arrays = {k: np.concatenate(v) for k, v in data.items()}
    arrays['ids'] = sg['ids']
    counts = {}
    for arm in ARMS:
        rows = arrays[arm+'_rows']
        factors = {'base': arrays[arm+'_base'], arm: arrays[arm+'_support'],
                   arm+'_ties': arrays[arm+'_stress']}
        arrays.update(screen(z, sg, rows, factors, density, meta, arm))
        counts[arm] = dict(rows=len(rows), histories=len(panels[arm]),
                           positions=len(np.unique(rows[:, [0, 2]], axis=0)),
                           actions=len(np.unique(rows[:, :2], axis=0)),
                           retained=int(factors[arm].sum()),
                           stress=int(factors[arm+'_ties'].sum()))
    return arrays, counts, errors


def main(out, fit, data, density, segment, reference, cap, *batches):
    dev = ch.tr.base.setup()
    deps = {n: pinned(out, d) for n, d in [('fit', fit), ('density', density),
                                          ('segment', segment), ('reference', reference)]}
    check(deps == dict(fit=ch.sh.sf.FROZEN, density=ch.tr.PINS['density'],
                       segment=ch.alt.SEGMENT, reference=null.PIN)
          and digest(data/'done.json') == ch.tr.wide.DATA and digest(data/'public.npz')
          == json.loads((data/'done.json').read_bytes())['public'], 'inputs')
    pins = json.loads((fit/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'capture')
    for d in (fit, segment, reference):
        check(digest(d/'cases.npz') == json.loads((d/'done.json').read_bytes())
              ['files']['cases.npz'], 'cases')
    meta = json.loads((density/'done.json').read_bytes())
    with np.load(data/'public.npz') as v:
        public = {k: v[k] for k in (*ch.tr.wide.FIELDS, 'rgb')}
    with np.load(fit/'cases.npz') as z, np.load(segment/'cases.npz') as sg:
        arrays, counts, errors = replay(dev, z, sg, public, (cap, *batches), density, meta)
    with np.load(reference/'cases.npz') as ref:
        for name in ('ids', 'hy', 'hy_ties', 'hy_risk', 'hy_ties_risk'):
            check(np.array_equal(arrays[name], ref[name]), 'M22 score '+name)
        check(np.array_equal(arrays['hy_rows'], ref['records'][:, :11])
              and np.array_equal(arrays['hy_code'], ref['index_hy']), 'M22 row replay')
    files = {'cases.npz': ch.tr.signature_targets.save(out, 'cases.npz', **arrays)}
    seal(out, **deps, files=files, script=digest(Path(__file__)), arms=ARMS, counts=counts,
         max_allocated=torch.cuda.max_memory_allocated(), captures=pins, replay=errors,
         scope='Matched rule per arm, own maps, own disputes, own calibration. Screening only.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
