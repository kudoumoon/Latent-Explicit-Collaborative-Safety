"""Held-fixed geometry. Replace one HY token along the registered sibling difference."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value import ray_extract as native
from experiments.E4_67C11_value.paired_check import _calibration
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C25_response import pairs, fit
from wms.safemove import require
from . import factor, score


def aligned(data, ids, prep, pilot, full, groups):
    """A donor is read at the recipient's ORIGINAL addresses, even if not nominated there."""
    _, jobs = native.admission(prep, pilot, full)
    family = {int(i): row for row in groups for i in row}
    cameras, peers = {}, {}
    for i, job in enumerate(jobs[231:]):
        geo = native._npz(job.prep/'geo'/(job.key+'.npz'), job.geo,
                          (*native.CAL, 'actions_m', 'depth_m'))
        k, pose, _ = _calibration(*(geo[z] for z in native.CAL))
        cameras[i] = k, pose
        h = native._state(job, k)['H'].reshape(-1, 2048)
        for j in family[i]:
            v = h[ids[j]].double().numpy()
            if j == i:
                require(np.array_equal(v, data['h'][j, :, 0]), 'anchor reproduction')
            else:
                peers[int(j), i] = v
    return cameras, peers


def match(delta, valid, support, slots):
    """Each usable proof token gets one non-proof token in the same slot, with matched L2."""
    sizes = np.linalg.norm(delta, axis=-1)
    ok = sizes > 0.
    for t in np.flatnonzero(valid):
        pool = np.flatnonzero(~valid & ok & (slots == slots[t]))
        if not ok[t]:
            yield t, 'unchanged'
        elif not len(pool):
            yield t, 'no_control'
        else:
            gap = np.linalg.norm(support[pool]-support[t], axis=-1)
            distance = np.abs(np.log(sizes[pool]/sizes[t]))
            u = pool[np.argmin(distance+gap)]
            step = min(sizes[t], sizes[u])
            yield t, (u, step/sizes[t], step/sizes[u])


def prepare(old, x, cameras, peers):
    entries, missing = [], Counter()
    for pair, (a, b) in enumerate(old['row__across']):
        i, act = divmod(int(a), 34)
        j = int(b//34)
        require(b % 34 == act and old['label'][i, act] == 'BLOCK'
                and old['label'][j, act] == 'FREE'
                and np.array_equal(x['moves'][i], x['moves'][j]), 'sibling label')
        proof = old['proof'][i, act]
        if not proof.any():
            missing['no_proof_pairs'] += 1
            continue
        if not all(np.array_equal(v, w) for v, w in zip(cameras[i], cameras[j])):
            missing['unaligned_pairs'] += 1
            continue
        stable = np.flatnonzero((old['label'][i] == 'FREE') & (old['label'][j] == 'FREE')
                  & np.isclose(np.linalg.norm(x['moves'][i], axis=-1),
                               np.linalg.norm(x['moves'][i, act]), rtol=1.e-9, atol=1.e-9))
        delta = peers[i, j]-x['h'][i, :, 0]
        for t, q in match(delta, proof, x['segment'][i, act], old['ids'][i]//1560):
            if isinstance(q, str):
                missing[q+'_tokens'] += 1
                continue
            u, f, g = q
            entries.append((pair, i, act, j, int(t), int(u), f, g, stable))
    return entries, dict(missing)


@torch.no_grad()
def effects(model, x, entries, peers):
    rows = []
    for start in range(0, len(entries), 16):
        part = entries[start:start+16]
        base = factor.train.batch(x, [v[1] for v in part], 'cpu')
        z = model(**base)[0].numpy()
        changes = []
        for token in (4, 5):
            h = base['h'].clone()
            for n, entry in enumerate(part):
                i, j, k = entry[1], entry[3], entry[token]
                h[n, k, 0] += entry[token+2]*torch.from_numpy(peers[i, j][k]-x['h'][i, k, 0])
            changes.append(z-model(**dict(base, h=h))[0].numpy())
        for n, (_, i, a, j, t, u, f, g, stable) in enumerate(part):
            row = [z[n, a], changes[0][n, a], changes[1][n, a]]
            if len(stable):
                row.extend([float(np.abs(c[n, stable]).mean()) for c in changes])
            rows.append(row)
    return rows


def summarize(entries, values, index, ref):
    selected = {}
    groups = {}
    for n, (pair, i, a, j, t, u, f, g, stable) in enumerate(entries):
        require(abs(values[n][0]-ref[i, a]) < 1.e-8 and np.isfinite(values[n]).all(), 'risk replay')
        groups.setdefault(pair, []).append(n)
        rank = np.flatnonzero(index[i, a] == t)
        if rank.size and (pair not in selected or rank[0] < selected[pair][0]):
            selected[pair] = (int(rank[0]), n)
    def stats(collection):
        rows = [np.mean([values[n] for n in ids], axis=0) for ids in collection]
        if not rows:
            return dict(n=0)
        v, ctrl = np.array([r[1:3] for r in rows]).T
        both = [r for r in rows if len(r) == 5]
        out = dict(n=len(rows), positive=int((v > 0).sum()), negative=int((v < 0).sum()),
                   beats_ctrl=int((v > ctrl).sum()), beats_abs_ctrl=int((v > abs(ctrl)).sum()),
                   mean=float(v.mean()), control=float(ctrl.mean()), median=float(np.median(v)),
                   mean_delta=float((v-ctrl).mean()), stable=len(both))
        if both:
            r = np.asarray(both)
            out.update(selective=int(((r[:, 1] > abs(r[:, 2])) & (r[:, 1] > r[:, 3])).sum()),
                       stable_effect=float(r[:, 3].mean()))
        return out
    return dict(all=stats(groups.values()), nominated=stats([[n] for _, n in selected.values()]),
                selected={str(k):v for k,v in selected.items()})


def model(folder, pin, restore, name):
    rec = pairs.check(folder, pin)
    require(digest(folder/'training.json') == rec['training'], 'trace')
    import json
    file = folder/(name+'.pt')
    require(json.loads((folder/'training.json').read_bytes())[name]['weights'] == digest(file),
            'checkpoint')
    return restore(file)


def main(out, c24, old_eval, cfargs, captures, arms):
    torch.set_num_threads(2)
    old = score.archive(old_eval, 2401)
    x, _, _, groups, extra = factor.cf.inputs(*cfargs)
    x = {k: v[231:] for k, v in x.items()}
    require(np.array_equal(extra['ids'], old['ids']), 'identity')
    cameras, peers = aligned(x, old['ids'], *captures, old['data__ix'][:, :, 0]//34)
    entries, missing = prepare(old, x, cameras, peers)
    require(bool(entries), 'no matched tokens')
    summary = dict(skips=missing, n_tokens=len(entries), pairs=180, with_proof=113, methods={})
    rows = [[int(v) for v in e[:6]]+[float(e[6]), float(e[7]), e[8].tolist()] for e in entries]
    private = dict(entries=rows, effects={})
    def run(tag, m, data, k):
        values = effects(m, x, entries, peers)
        private['effects'][tag] = values
        summary['methods'][tag] = summarize(entries, values, data['idx__'+k], data['risk__'+k])
    run('C24', model(c24, pairs.C24, factor.train.load, 'H'), old, 'C24')
    stamps = []
    for num, (earlier, trained, pin) in enumerate(arms, 1):
        seed = 2400+num
        prev = score.OLD[score.PRIOR[seed]]
        meta = pairs.check(earlier, prev)
        rec = pairs.check(trained, pin)
        require(rec['seed'] == seed, 'seed')
        stamps.append([prev, pin])
        for k in ('early', 'late'):
            for stage, folder, stamp, loader, info in (
                    ('prior', earlier, prev, fit.restore, meta),
                    ('set', trained, pin, factor.restore, rec)):
                data = pairs.read(folder, 'predictions', info['predictions'], ('idx__'+k, 'risk__'+k))
                run(f'{stage}_{k}_{seed}', model(folder, stamp, loader, k), data, k)
    dump(out/'done.json', dict(script=digest(__file__), inputs=stamps, C24=pairs.C24,
         private=dump(out/'patch.json', private), summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    paths = list(map(Path, sys.argv[1:11]))
    q = sys.argv[11:]
    require(len(q) == 9, 'three seed triplets')
    main(*paths[:3], paths[3:7], paths[7:],
         [(Path(q[i]), Path(q[i+1]), q[i+2]) for i in (0, 3, 6)])
