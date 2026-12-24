"""Stage 1. Replay the verifier and freeze action choices before point queries."""
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np

from experiments.E4_59_recheck.physical import replay
from experiments.E4_61_exchange import scene
from experiments.E4_61C_audit.environment import schedule as design
from experiments.E4_62_conflict.physics import changed
from experiments.E4_63_reverse.prepare import reverse
from experiments.E4_64_joint.panel import ROOT, read, require, sha, save
from experiments.E4_65_feedback.memory import routes
from .policy import schedule


def make(job):
    h, flip, cfg = job
    angle, approach, radii, view, first = cfg
    w = reverse(cfg) if flip else scene.make(first, radii, view, angle, approach)
    poses = w.poses @ np.diag([1., -1., -1., 1.])
    paths = routes(w.axes)
    d = np.stack([scene._render(w, t, 80, 60)[1] for t in range(13)])
    for_remove = []
    for removal in range(1 if view == 'missing' else 2):
        if removal:
            alt = changed(w)
            d[7:] = np.stack([scene._render(alt, t, 80, 60)[1] for t in range(7, 13)])
        start = time.perf_counter()
        snap, _ = replay(d, poses)
        before = snap.digest()
        q = [snap.query('read', path) for path in paths]
        require(before == snap.digest(), 'candidate mutation')
        for_remove.append(dict(h=h, flip=flip, removal=removal, digest=before,
                               v3=[r['decision'] for r in q], physical=[r['physical'] for r in q],
                               gap=[r['gap'] for r in q], missing=[r['missing'] for r in q],
                               reason=[r['reason'] for r in q], axes=w.axes.tolist(),
                               seconds=time.perf_counter()-start))
    return for_remove


def read_heads(key):
    base = read(ROOT/'E4_64/data'/(key+'.csv'))
    prev = read(ROOT/'E4_65/data'/(key+'.csv'))
    require(len(base) == len(prev) == 10584 and all(
        r['case'] == s['case'] == str(i) for i,(r,s) in enumerate(zip(base,prev))), 'head ids')
    def col(rows, k):
        v = np.array([float(r[k]) for r in rows]).reshape(-1, 6)
        require(np.isfinite(v).all(), k)
        return v
    stable = col(prev, 'stable')
    require(np.allclose(-np.expm1(-stable), col(base,'old_AV'), atol=1e-8, rtol=0), 'AV')
    return dict(av=stable, joint=col(base,'joint'), positive=col(prev,'positive'),
                feedback=col(prev,'feedback'))


def main(out, bank):
    with np.load(bank, allow_pickle=False) as data:
        meta = {k:data[k] for k in ('history','flip','removed','decision','same','uid')}
    heads = [read_heads(k) for k in ('original','reverse')]
    frozen = [read(ROOT/d/'data/addresses.csv') for d in ('E4_62','E4_63R')]
    tables = [read(ROOT/'E4_64/data'/(key+'.csv')) for key in ('original','reverse')]
    jobs = [(h, f, cfg) for f in (0,1) for h,cfg in enumerate(design())]
    i = 0
    path = out/'locked.jsonl'
    with path.open('x') as stream, get_context('spawn').Pool(5) as pool:
        for n, pair in enumerate(pool.imap(make, jobs, chunksize=4), 1):
            for r in pair:
                f, h, m = r['flip'], r['h'], r['removal']
                require((f,h,m) == (meta['flip'][i], meta['history'][i], meta['removed'][i]),
                        'history order')
                require(r['v3'] == meta['decision'][i].tolist(), 'V3 replay')
                if not m:
                    require(r['v3'] == [row['decision'] for row in tables[f][6*h:6*h+6]],
                            'E4.64 mismatch')
                same = meta['uid'][i] == frozen[f][6*h]['source']
                require(bool(same) == bool(meta['same'][i]) and (same or m), 'history sha')
                values = {k:v[h] for k,v in heads[f].items()} if same else {}
                r['selected'] = schedule(r['v3'], np.asarray(r['gap'], float), values)
                r['scores'] = {k:v.tolist() for k,v in values.items()}
                print(json.dumps(r, allow_nan=False), file=stream)
                i += 1
            if n % 196 == 0:
                stream.flush()
                print(n, len(jobs), i, flush=True)
    require(i == 5880, 'history count')
    save(out/'lock.json', {'locked.jsonl':sha(path), 'bank.npz':sha(bank)})


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
