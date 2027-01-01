"""M46. OUT DATA M35FIT M45FIT M45SCORE TRANSFER DENSITY MODEL CAP B1 B2 B9 B10.

Sealed out-of-fold replay only. The sole M45 scoring artifact read here is
predictions.npz, generated before ground truth is opened by turn_score.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import action_contrast as ac, aligned_consequence as al, aligned_score as sc
from . import inside_route as ir, choice as ch, path_coupling as pc, turn_review as tr
from . import turn_probe, turn_score
from .leverage import check, digest, load, pinned, seal, SEEDS
from .signature_targets import save

FIT = 'c9803c39b65655b22d407c95644d2e422f786c45113e73bf21edb9612f87b144'
SCORE = '348e86af637bd8b97d185dfd5fbb7a99cbe12d0585ce162b3db103e85b16eee3'
MODES = ('mirror', 'learned', 'rankone')
PINS = al.c.ir.PINS


def stages(arm):
    return ('post', 'low', 'ties', 'geo', 'wrong') if arm == 'hy' else ('post', 'low', 'ties')


def sorted_rows(rows):
    check(rows.ndim == 2 and rows.shape[1] == 5, 'audit columns')
    return rows[np.lexsort(rows.T[::-1])]


def store(arrays, name, items, index=slice(None)):
    for tag, x in zip(('_risk', '', '_pick'), items, strict=True):
        arrays[name+tag][index] = x


def inputs(out, arrays, prev, z, old, ref, density, meta, view):
    ids, valid = arrays['ids'], arrays['valid']
    ctx = sc.sw.context(out, ref, density, arrays)
    states, laws = {}, {}
    for arm in al.ARMS:
        face = ref[arm+'__hit'][ids].any(-1)
        available = ref[arm+'__available'][ids]
        own = []
        for seed in SEEDS:
            w, b = ch.sh.read_law(density, meta, f'{arm}_{seed}', ref['fold'])
            own.append((w[ids], b[ids]))
        laws[arm] = own, face
        joint = old[arm+'_joint'].astype(float)
        for mode in ('legacy', *MODES):
            name = arm+'_'+mode
            rot = z[arm+'_mirror' if mode == 'legacy' else name]
            turn_score.rotation(rot, len(ids), mode in ('legacy', 'mirror'))
            if mode == 'legacy':
                motion = ref[arm+'_6801_delta'][ids].astype(float)
                hit = ref[arm+'_6801_hit'][ids]
            else:
                motion = joint
                gap = sc.sweep(view.point, view.plane, view.action, turn_probe.rotate(motion, rot, valid))
                check(np.isfinite(gap).all(), 'clearance')
                hit = (gap < -.001) & valid[:, None]
            risk, alarm = sc.cs.estimate([hit]*len(SEEDS), ctx['source'], own, ctx['fixed'], face)
            pick = sc.cs.nomination(hit, ctx['source'].mean(0))
            if mode == 'legacy':
                check(np.array_equal(alarm, ref[arm+'_pair'][ids]), 'original observations')
                variants = ('post', 'ties')
            else:
                check(np.array_equal(alarm, prev['own_'+name]) and
                      np.array_equal(risk, prev['own_'+name+'_risk']) and
                      np.array_equal(pick, prev[name+'_pick']), 'M45 replay '+name)
                variants = ('pre', *stages(arm))
            contest = alarm & available[:, None] & ~face & (ctx['fixed'] < .5)
            states[arm, mode] = hit, motion, rot, contest
            for stage in variants:
                key = name+'_'+stage
                arrays[key], arrays[key+'_risk'], arrays[key+'_pick'] = alarm.copy(), risk.copy(), pick.copy()
    return states, laws, ctx


def scores(obs, i, params, fold, states):
    result = {}
    for arm in al.ARMS:
        field = al.features(obs, arm).double()
        logit = field @ torch.as_tensor(params[arm, fold[i]], device=field.device)
        mask = obs.visibility[0]
        prob = al.transfer.rf.normalise(logit, mask)
        replay = (prob[..., None]*obs.offset[0]).sum(-2).float().cpu().numpy()
        check(np.allclose(replay, states[arm, 'mirror'][1][i], atol=1.e-6, rtol=0.), 'M35 motion')
        result[arm] = logit.masked_fill(~mask, -torch.inf).cpu().numpy()
        del field
    return result


def verify(arrays, m, records, legacy_hits, ref):
    for arm in al.ARMS:
        name = arm+'_legacy'
        rows = np.column_stack((m[arm+'_rows'][:, :4], m[arm+'_code']))
        check(np.array_equal(sorted_rows(records[name+'_post']), sorted_rows(rows)), 'M23 codes '+arm)
        check(np.array_equal(legacy_hits[arm], ir.lr.final_hits(m, ref, arrays['ids'], arm)),
              'M23 local support '+arm)
        for stage, target in [('post', arm), ('ties', arm+'_ties')]:
            key = name+'_'+stage
            check(np.array_equal(arrays[key], m[target]) and
                  np.allclose(arrays[key+'_risk'], m[target+'_risk'], rtol=0., atol=1.e-6),
                  'M23 output '+key)


def review(args, name, route, prior, info, arrays, i, h, records, stats, legacy_hits):
    arm, mode = name
    for stage in (('post', 'ties') if mode == 'legacy' else stages(arm)):
        key = '_'.join((*name, stage))
        if stage != 'low':
            score = route[{'geo': 'geometry', 'wrong': 'shifted'}.get(stage, arm)]
            audit = {}
            low, uncertain, rows = tr.revise(*args, score, prior, ties=stage == 'ties', audit=audit)
            records[key].append(np.column_stack((np.full(len(rows), h), rows)))
            stats[key].append([h, len(rows), int(uncertain.sum()), audit['unknown_mid'],
                               audit['unknown_no_hit']])
        bits = low if stage == 'low' else low | uncertain
        if mode == 'legacy' and stage == 'post':
            check(not uncertain.any() and (rows[:, 2] == 2).all(), 'M23 scope')
            legacy_hits[arm][i] = bits
        store(arrays, key, ir.predict(bits, info), i)

@torch.no_grad()
def replay(out, data, folders, density, oldfit, ref, m, z, old, prev, dev):
    ids, public = al.c.ir.public_inputs(data)
    fold, valid = ref['fold'][ids], ref['valid_site'][ids]
    x = {k: v[ids] for k, v in public.items()}
    view = al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    arrays = dict(ids=ids, fold=fold, valid=valid, action=view.action)
    check(len(ids) == 162 and np.array_equal(ids, m['ids']) and np.array_equal(ids, np.unique(ids)),
          'panel')
    for archive in (old, z, prev):
        for key in ('ids', 'fold'):
            check(np.array_equal(archive[key], arrays[key]), 'order '+key)
    check(np.array_equal(prev['valid'], valid) and np.array_equal(prev['action'], view.action),
          'geometry')
    meta = json.loads((density/'done.json').read_bytes())
    params = pc.weights(oldfit, json.loads((oldfit/'done.json').read_bytes()), fold)
    states, laws, ctx = inputs(out, arrays, prev, z, old, ref, density, meta, view)
    legacy_hits = {a: states[a, 'legacy'][0].copy() for a in al.ARMS}
    offsets = {a+'_delta': ref[a+'_6801_delta'] for a in al.ARMS}
    addr = al.transfer.rf.me.align.window(dev)[0].cpu().numpy()
    needed = np.logical_or.reduce([c.any(-1) for _, _, _, c in states.values()])
    records = {key: [] for key in arrays if key.endswith(('_post', '_ties', '_geo', '_wrong'))}
    stats = {key: [] for key in records}
    seen = []
    for h, raw in al.c.ir.stream(ids[needed], folders):
        i = int(np.searchsorted(ids, h))
        seen.append(h)
        bank, obs = al.inputs(public, raw, h, dev)
        current = scores(obs, i, params, fold, states)
        legacy, _ = ch.logits(obs, density, meta, ref['fold'], h, offsets)
        # M23 only evaluated interval 2. Never invent a score for frame 42.
        legacy = {a: np.concatenate((s, np.full_like(s[:1], -np.inf))) for a, s in legacy.items()}
        del obs, bank
        depth, k = public['z'][h].astype(float), public['k'][h].astype(float)
        for (arm, mode), (hit, motion, rot, contest) in states.items():
            if not contest[i].any():
                continue
            own, face = laws[arm]
            info = (ctx['source'][:, i], [(w[i:i+1], b[i:i+1]) for w, b in own],
                    ctx['fixed'][i], face[i])
            args = (hit[i], view.point[i], motion[i], rot[i], depth, k, view.action[i],
                    contest[i], addr)
            review(args, (arm, mode), legacy if mode == 'legacy' else current,
                   ctx['source'][0, i], info, arrays, i, h, records, stats, legacy_hits)
        if len(seen) % 5 == 0:
            print('reviewed histories', len(seen), int(needed.sum()), flush=True)
    check(np.array_equal(ids[needed], seen), 'coverage')
    records = {k: np.concatenate(rows) if rows else np.empty((0, 5), int)
               for k, rows in records.items()}
    verify(arrays, m, records, legacy_hits, ref)
    names = sorted(k for k in arrays if '_legacy_' not in k and k.endswith(
        ('_pre', '_post', '_low', '_ties', '_geo', '_wrong')))
    check(len(names) == 42, 'method count')
    totals = {}
    for key, rows in records.items():
        counts = np.asarray(stats[key], dtype=int).reshape(-1, 5)
        arrays[key+'_log'] = counts
        arrays[key+'_rows'] = rows
        totals[key] = dict(rows=len(rows), unknown=int(counts[:, 2].sum()),
                           middle=int(counts[:, 3].sum()), middle_no_hit=int(counts[:, 4].sum()),
                           unresolved_rows=int((rows[:, 4] == -1).sum()),
                           sites=len(np.unique(rows[:, [0, 2]], axis=0)))
    return arrays, names, totals, len(seen)


def main(out, data, oldfit, fit, score, reference, density, model, cap, *batches):
    dev = al.c.ir.tr.base.setup()
    torch.set_num_threads(3)
    pins = [digest(cap/'done.json'), *(pinned(out, b) for b in batches)]
    check(pins == json.loads((oldfit/'done.json').read_bytes())['captures'], 'captures')
    check(pinned(out, score) == SCORE and digest(score/'predictions.npz') ==
          json.loads((score/'done.json').read_bytes())['files']['predictions.npz'], 'M45 predictions')
    with (load(out, oldfit, ac.OLDFIT) as old, load(out, fit, FIT) as z,
          load(out, reference, PINS['fit']) as ref, load(out, model, PINS['model']) as m,
          np.load(score/'predictions.npz') as prev):
        arrays, names, totals, history = replay(out, data, (cap, *batches), density, oldfit,
                                                ref, m, z, old, prev, dev)
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, names=names, model=PINS['model'], transfer=PINS['fit'],
         density=al.transfer.PINS['density'], script=digest(Path(__file__)),
         review=digest(Path(tr.__file__)), score=SCORE, fit=FIT, oldfit=ac.OLDFIT, captures=pins,
         histories=history, totals=totals, peak=torch.cuda.max_memory_allocated(),
         scope='Dev. Frozen M23 law. Rows: history, action, site, interval, code (-1 unresolved). '
         'Log: history, rows, unresolved supports, unknown middle rows, unknown with no hit.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
