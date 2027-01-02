"""C22. Conditional, causal first scans from authenticated frozen history outputs."""
from pathlib import Path
import sys

import numpy as np

from .adaptive import adaptive
from .late import ready, seg, d, require, ext

PARENT = '15a9917072fe6f51e27e75d8fdec2f2aa049bf7ac8018f1dccd6abc5e537064d'
READERS = ('H', 'E', 'opposite_H', 'RGB')
POLICIES = {
    'c21': (None, None), 'four': ('four', None), 'depth': ('E', 'E'),
    'risk': ('H', None), 'location': (None, 'H'), 'joint': ('H', 'H'),
    'wrong': ('opposite_H', 'opposite_H'), 'rgb': ('RGB', 'RGB'),
    'h_e': ('H', 'E'), 'e_h': ('E', 'H'),
}


def select(order, late, probability=None, tile=None, *, low=4):
    if late:
        return order[:64]
    require(low in (4, 8), 'early scan size')
    n = 16 if probability is None or probability >= .5 else low
    if tile is None:
        return order[:n]
    require(0 <= tile < 26*15, 'invalid historical source')
    pixel = 32*(tile % 26)+15.5
    bearing = np.arctan((pixel-seg.d.K[0, 2])/seg.d.K[0, 0])
    keep = order[:n-n//4]
    rank = np.abs(d.THETA-bearing)
    rank[keep] = np.inf
    return np.r_[keep, np.argsort(rank, kind='stable')[:n//4]]


def prepare(folder, fresh):
    start = seg.replay.load(folder, d.B1, 'start', ('initial', 'axes', 'grant', 'cols'))
    fields = ('q', 'sampled', 'columns', 'rows')
    raw = seg.replay.load(folder, d.B1, 'requests', ['live__'+k for k in fields])
    plan = {k: raw['live__'+k] for k in fields}
    source = seg.replay.load(fresh, seg.b.NEW, 'measurement', ('wide', 'axes'))
    require(np.array_equal(start['axes'], source['axes']), 'same origin')
    old = np.take_along_axis(source['wide'], start['cols'][..., None], axis=1)
    jobs = d.contracts(start, plan, old)
    return start, plan, jobs, [ready(job) for job in jobs]


def proposals(folder, start, rows, states):
    obs = seg.replay.load(folder, PARENT, 'observed', ('axes', 'pose', 'ids'))
    fields = [name+'_'+k for name in READERS for k in ('risk', 'tile')]
    raw = seg.replay.load(folder, PARENT, 'requests', fields)
    pose = [[1,0,0,0], [0,0,1,-.3], [0,-1,0,1], [0,0,0,1]]
    require(np.array_equal(obs['axes'], start['axes']) and obs['pose'].shape == (108,4,4)
            and np.allclose(obs['pose'], pose, rtol=0, atol=1.e-10)
            and obs['ids'].shape == (108,2,9), 'registration')
    for k, v in raw.items():
        shape = (108,2,3) if k.endswith('_risk') else (108,2,9,3)
        require(v.shape == shape and ((v >= 0) & (v <= 1)).all(), k)
    plans = []
    for (i, s, j), state in zip(rows, states, strict=True):
        slate = obs['ids'][i, s]
        require(np.array_equal(slate, seg.d.slate(slate[4])), 'history slate')
        score = {name: float(raw[name+'_risk'][i,s,j]) for name in READERS}
        tile = {name: int(slate[np.argmax(raw[name+'_tile'][i,s,:,j])]) for name in READERS}
        orders = {}
        for arm, (risk, site) in POLICIES.items():
            p = 0. if risk == 'four' else score.get(risk)
            orders[arm] = select(state[4], state[0] == .75, p, tile.get(site)).tolist()
        plans.append(dict(key=list(map(int, (i,s,j))), q=state[0], risk=score,
                          tile=tile, orders=orders))
    return plans


def run_one(job, state, first, observe):
    paid = []

    def read(t, q, cols):
        require(t >= 0 and q > t and (not paid or t > paid[-1]['q'])
                and sum(len(p['cols']) for p in paid)+len(cols) <= 64, 'receipt')
        if paid:
            require(np.array_equal(cols, state[4][:24]), 'renewal addresses')
        z = d.ranges(observe(t, cols)[:, :2])
        paid.append(dict(t=t, q=q, cols=cols.tolist(), z=z.tolist()))
        return z

    trace = adaptive(job, state, read, bounded_stop=True, first_cols=np.asarray(first))
    require(len(trace) == len(paid) and not trace[-1]['more'], 'decision')
    return dict(trace=trace, paid=paid)


def wider(orders, states):
    for entry, state in zip(orders, states, strict=True):
        old = entry['orders']
        bank = {key: old[key] for key in ['c21', 'four']}
        late = state[0] == .75
        def route(score=None, site=None):
            return select(state[4], late, 0. if score is None else entry['risk'][score],
                          entry['tile'].get(site), low=8).tolist()
        bank.update(eight=route(), wide=old['c21'] if late else old['c21'][::2],
                    fixed_h=route(None, 'H'), fixed_e=route(None, 'E'),
                    joint=route('H','H'), depth=route('E','E'),
                    risk=route('H'), wrong=route('opposite_H','opposite_H'))
        entry['orders'] = bank


def execute(out, folder, fresh, parent, wide=False):
    start, plan, jobs, states = prepare(folder, fresh)
    orders = proposals(parent, start, plan['rows'], states)
    if wide:
        wider(orders, states)
    d.dump(out/'schedule.json', orders)
    from . import delayed_scene as sim
    logs = {}
    for scene in sim.BRANCHES:
        logs[scene] = {}
        for arm in orders[0]['orders']:
            runs = []
            for job, state, entry in zip(jobs, states, orders, strict=True):
                def observe(t, cols):
                    return sim.read(entry['key'][0], scene, t, cols)
                runs.append(run_one(job, state, entry['orders'][arm], observe))
            logs[scene][arm] = runs
        print(scene, flush=True)
    d.dump(out/'replay.json', logs)
    ext.evaluate(out, start, plan, logs, sim)


if __name__ == '__main__':
    execute(*map(Path, sys.argv[1:5]), wide=sys.argv[5:]==['wide'])
