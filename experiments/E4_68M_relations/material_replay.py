"""M48. OUT DATA FIT TRANSFER DENSITY M46 CAP B1 B2 B9 B10. No outcome inputs."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import material_relation as mr, combined_turn as ct
from .address_effect import PIN
from .leverage import check, load, digest, pinned, seal, SEEDS
from .signature_targets import save


def routes(arm):
    return ('pre', 'post', 'ties') + (('geo', 'wrong') if arm == 'hy' else ())


def identity(arm, mode, stage):
    return '_'.join((arm, 'mirror' if mode == 'joint' else mode, stage))


def compare_support(left, right, prior):
    check(left.shape == right.shape and left.shape[::2] == prior.shape[1:], 'support dimensions')
    changed = (left != right).any(-1)
    peaks = np.stack([((left*s[:, None]).max(-1) != (right*s[:, None]).max(-1)) for s in prior])
    check((peaks <= changed[None]).all(), 'peak changed before support')
    return dict(rows=int((left != right).sum()), candidates=int(changed.sum()),
                original=int(changed[:, 0].sum()), peak_candidates=int(peaks.any(0).sum()),
                peak_original=int(peaks[:, :, 0].any(0).sum()))


def read_weights(fit, meta, fold):
    result = {}
    for k in range(4):
        file = f'weights_{k}.npz'
        check(digest(fit/file) == meta['files'][file], 'weight hash')
        with np.load(fit/file) as z:
            for tag, group in [('inference', fold == k), ('te', fold[:39] == k),
                               ('tr', fold[:39] != k)]:
                check(np.array_equal(z[tag], np.flatnonzero(group)), 'parameter group')
            for arm in mr.ARMS:
                for mode in mr.MODES:
                    value = z[arm+'_'+mode]
                    check(value.shape == (17,) and np.isfinite(value).all(), 'weights')
                    result[arm, mode, k] = value
    return result


def build(view, z, ref, ctx, arrays, density):
    ids, valid = arrays['ids'], arrays['valid']
    models, laws = {}, {}
    meta = json.loads((density/'done.json').read_bytes())
    for arm in mr.ARMS:
        face = ref[arm+'__hit'][ids].any(-1)
        available = ref[arm+'__available'][ids]
        own = []
        for seed in SEEDS:
            w, b = ct.ch.sh.read_law(density, meta, f'{arm}_{seed}', ref['fold'])
            own.append((w[ids], b[ids]))
        laws[arm] = own, face
        for mode in mr.MODES:
            motion = z[arm+'_'+mode].astype(float)
            gap = ct.sc.sweep(view.point, view.plane, view.action, motion)
            check(np.isfinite(gap).all(), 'clearance')
            hit = (gap < -.001) & valid[:, None]
            risk, alarm = ct.sc.cs.estimate([hit]*len(SEEDS), ctx['source'], own, ctx['fixed'], face)
            pick = ct.sc.cs.nomination(hit, ctx['source'].mean(0))
            contest = alarm & available[:, None] & ~face & (ctx['fixed'] < .5)
            models[arm, mode] = hit, motion, contest, hit.copy()
            for stage in routes(arm):
                key = identity(arm, mode, stage)
                arrays[key] = alarm.copy()
                arrays[key+'_risk'], arrays[key+'_pick'] = risk.copy(), pick.copy()
    return models, laws


def fetch(obs, weights, models, i, fold):
    scores = {}
    visible = obs.visibility[0]
    for arm in mr.ARMS:
        field = mr.al.features(obs, arm).double()
        for mode in mr.MODES:
            theta = torch.as_tensor(weights[arm, mode, fold[i]], device=field.device)
            logit = field @ theta
            prob = mr.al.transfer.rf.normalise(logit, visible)
            flow = (prob[..., None]*obs.offset[0]).sum(-2).float().cpu().numpy()
            check(np.allclose(flow, models[arm, mode][1][i], atol=1.e-6, rtol=0.), 'address replay')
            scores[arm, mode] = logit.masked_fill(~visible, -torch.inf).cpu().numpy()
        del field
    return scores


def row_set(rows):
    return {tuple(row) for row in rows[:, :4]}


def report(models, arrays, records, reference, ctx):
    counts, diffs = {}, {}
    for (arm, mode), (pre, _, _, post) in models.items():
        name = identity(arm, mode, 'post')
        peer = identity(arm, 'joint', 'post')
        for stage in routes(arm):
            key = identity(arm, mode, stage)
            if mode == 'joint':
                for suffix in ('', '_risk', '_pick'):
                    check(np.array_equal(arrays[key+suffix], reference[key+suffix]), 'M46 '+key+suffix)
            if stage == 'pre':
                continue
            block = records[key]
            rows = np.concatenate(block) if block else np.empty((0, 5), int)
            check(len(row_set(rows)) == len(rows) and
                  len(np.unique(rows[:, [0, 2, 3, 4]], axis=0))
                  == len(np.unique(rows[:, [0, 2, 3]], axis=0)), 'shared endpoint')
            if mode == 'joint':
                check(np.array_equal(rows, reference[key+'_rows']), 'M46 disputes '+key)
            arrays[key+'_rows'] = rows
        rows = arrays[name+'_rows']
        refrows = row_set(reference[peer+'_rows'])
        counts[name] = dict(rows=len(rows), common=len(refrows & row_set(rows)),
                            by_interval=np.bincount(rows[:, 3], minlength=3).tolist(),
                            sites=len(np.unique(rows[:, [0, 2]], axis=0)),
                            unresolved=int((rows[:, 4] < 0).sum()))
        for label, source, pos in [('pre', pre, 0), ('post', post, 3)]:
            left = identity(arm, mode, label)
            right = identity(arm, 'joint', label)
            arrays[left+'_mask'] = np.packbits(source, axis=-1)
            diffs[left] = compare_support(source, models[arm, 'joint'][pos], ctx['source'])
            for suffix, title in [('', 'alarms'), ('_risk', 'risk'), ('_pick', 'nominations')]:
                different = arrays[left+suffix] != arrays[right+suffix]
                diffs[left][title] = int(different.sum())
                diffs[left][title+'_original'] = int(different[:, 0].sum())
    return counts, diffs

@torch.no_grad()
def replay(out, data, fit, meta, z, ref, density, reference, folders, dev):
    ids, public = mr.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in public.items()}
    view = mr.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    fold = ref['fold'][ids]
    arrays = dict(ids=ids, fold=fold, valid=ref['valid_site'][ids], action=view.action)
    check(len(ids) == 162 and all(np.array_equal(reference[k], v) for k, v in arrays.items())
          and np.array_equal(ids, z['ids']) and np.array_equal(fold, z['fold']), 'panel')
    ctx = ct.sc.sw.context(out, ref, density, arrays)
    weights = read_weights(fit, meta, fold)
    models, laws = build(view, z, ref, ctx, arrays, density)
    names = [identity(a, m, s) for a in mr.ARMS for m in mr.MODES[1:] for s in routes(a)]
    records = {k: [] for k in arrays if k.endswith(('_post', '_geo', '_wrong', '_ties'))}
    needed = np.logical_or.reduce([c.any(1) for _, _, c, _ in models.values()])
    addr = mr.al.transfer.rf.me.align.window(dev)[0].cpu().numpy()
    rotation = np.broadcast_to(np.eye(3), (3, 3, 3))
    seen = []
    for h, raw in mr.al.c.ir.stream(ids[needed], folders):
        seen.append(h)
        i = int(np.searchsorted(ids, h))
        bank, obs = mr.al.inputs(public, raw, h, dev)
        scores = fetch(obs, weights, models, i, fold)
        del bank, obs
        depth, k = public['z'][h].astype(float), public['k'][h].astype(float)
        for (arm, mode), (hit, motion, contest, revised) in models.items():
            if not contest[i].any():
                continue
            own, face = laws[arm]
            info = (ctx['source'][:, i], [(w[i:i+1], b[i:i+1]) for w, b in own],
                    ctx['fixed'][i], face[i])
            for stage in routes(arm)[1:]:
                key = identity(arm, mode, stage)
                route = {'geo': 'geometry', 'wrong': 'shifted'}.get(stage, arm)
                low, unresolved, rows = ct.tr.revise(
                    hit[i], view.point[i], motion[i], rotation, depth, k, view.action[i],
                    contest[i], addr, scores[route, mode], ctx['source'][0, i], ties=stage == 'ties')
                bits = low | unresolved
                if stage == 'post':
                    revised[i] = bits
                ct.store(arrays, key, ct.ir.predict(bits, info), i)
                records[key].append(np.column_stack((np.full(len(rows), h), rows)))
        if len(seen) % 10 == 0:
            print('reviewed', len(seen), int(needed.sum()), flush=True)
        del scores
    check(np.array_equal(ids[needed], seen), 'reviewed histories')
    counts, diffs = report(models, arrays, records, reference, ctx)
    return arrays, names, counts, diffs, len(seen)


def main(out, data, fit, transfer, density, combined, cap, *batches):
    dev = mr.al.c.ir.tr.base.setup()
    torch.set_num_threads(3)
    training = pinned(out, fit)
    meta = json.loads((fit/'done.json').read_bytes())
    check(meta['script'] == digest(Path(mr.__file__)) and meta['oldfit'] == mr.OLDFIT and
          meta['fit'] == ct.PINS['fit'] and meta['prior'] == mr.al.transfer.PINS['density']
          and tuple(meta['modes']) == mr.MODES, 'training protocol')
    check([digest(cap/'done.json'), *(pinned(out, b) for b in batches)] == meta['captures'],
          'observations')
    with (load(out, fit, training) as z, load(out, transfer, ct.PINS['fit']) as ref,
          load(out, combined, PIN) as prev):
        arrays, names, counts, diffs, n = replay(out, data, fit, meta, z, ref, density, prev,
                                                (cap, *batches), dev)
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, training=training, reference=PIN, transfer=ct.PINS['fit'],
         density=mr.al.transfer.PINS['density'], script=digest(Path(__file__)),
         review=digest(Path(ct.tr.__file__)), names=names, counts=counts, differences=diffs,
         histories=n, peak=torch.cuda.max_memory_allocated(),
         scope='M46 mirror review on frozen development histories. Joint replay exact. '
         'Differences refer to the same arm and stage of M46 mirror.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
