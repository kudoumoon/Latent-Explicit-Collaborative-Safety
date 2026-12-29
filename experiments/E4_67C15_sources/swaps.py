"""C15-F. Intervention on source correspondence at controlled geometric strength."""
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from experiments.E4_67C13_applicability import scoring as s
from . import memory, readout as ro

TOL = .25


def choices(witness, role, r):
    for slot in range(12):
        ids = np.arange(slot*12, (slot+1)*12)
        pos = ids[witness[ids]]
        rest = ids[~witness[ids]]
        if not len(pos) or len(rest) < 3:
            continue
        k, l = np.where(~np.eye(len(rest), dtype=bool))
        k, l = rest[k], rest[l]
        for i in pos:
            for j in rest:
                d = r[i]-r[j]
                scale = np.linalg.norm(d)
                if scale <= 1.e-12:
                    continue
                err = np.linalg.norm(d-(r[k]-r[l]), axis=-1)/scale
                ok = (k != j) & (l != j)
                same = (role[k] == role[i]) & (role[l] == role[j])
                for tag, use in enumerate((ok, ok & same)):
                    if use.any():
                        m = np.argmin(np.where(use, err, np.inf))
                        yield tag, i, j, k[m], l[m], scale, err[m]


def effect(r, q, idx):
    h, a, _, i, j, k, l = idx
    delta = []
    for p, t in [(i, j), (k, l)]:
        delta.append(((r[h, a, p]-r[h, a, t])*(q[h, p]-q[h, t])).sum(1)/144.)
    return np.stack(delta, 1)


def decompose(r, q, idx):
    """Symmetric split. r is hazard geometry less the mean over free alternatives."""
    h, a, _, i, j, k, l = idx
    x = r[h, a, i]-r[h, a, j]
    v = r[h, a, k]-r[h, a, l]
    y = q[h, i]-q[h, j]
    w = q[h, k]-q[h, l]
    return np.column_stack((((x+v)*(y-w)).sum(1), ((x-v)*(y+w)).sum(1)))/288.


def pool(delta, rows, active, unit, scene, split=None):
    h, a = rows[active, :2].astype(int).T
    if len(h) == 0:
        return dict(pairs=0, n=0)
    cell, inv, n = np.unique(34*h+a, return_inverse=True, return_counts=True)
    u = unit.ravel()[cell]
    result = dict(pairs=len(a), n=len(cell), histories=len(np.unique(u)),
                  groups=len(np.unique(u//3)))
    for k, v in dict(effect=delta[:, 0], control=delta[:, 1], excess=delta[:, 0]-delta[:, 1],
                     magnitude=abs(delta[:, 0])-abs(delta[:, 1]), error=rows[:, 8],
                     strength=rows[:, 7], **(dict(content=split[:, 0], mismatch=split[:, 1])
                                          if split is not None else {})).items():
        y = np.bincount(inv, weights=v[active])/n
        ids, z = s.by_scene([y], u, scene)
        result['scenes'] = len(ids)
        out = dict(mean=float(y.mean()), positive=int((y > 1.e-12).sum()),
                   negative=int((y < -1.e-12).sum()), macro=float(z.mean()))
        if len(ids) > 1:
            leave = s.leave(z.ravel())
            out['leave'] = [float(leave.min()), float(leave.max())]
        result[k] = out
    return result


def main(out, fit, pin, target, original, clock, table, bridge):
    a, z, trace = ro.predictions(fit, pin)
    data, _, pairs, _, old, use, dev = ro.audit(a, z, target, original, clock, table, bridge)
    proof = old['proof']
    role = np.take_along_axis(dev['role'], a['ids'], 1)
    r, scene, unit = a['r'], data['scene'], old['unit']
    alt = np.zeros_like(r)
    planned = []
    for h, act in zip(*np.nonzero(use['proposed'])):
        valid = pairs['within'][:, 0] == 34*h+act
        routes = pairs['within'][valid, 1] % 34
        if len(routes):
            alt[h, act] = r[h, routes].mean(0)
        for pair in choices(proof[h, act], role[h], r[h, act]):
            planned.append((h, act, *pair, len(routes)))
    rows = np.array(planned, float).reshape(-1, 10)
    idx = rows[:, :7].astype(int).T
    require(np.isfinite(rows).all(), 'match')
    masks = {}
    for t, label in enumerate(('any', 'same')):
        eligible = idx[2] == t
        masks[label+'_untrimmed'] = eligible
        masks[label] = eligible & (rows[:, 8] <= TOL)
    raw = dict(rows=rows, within=pairs['within'], has_free=rows[:, -1] > 0)
    reports = {}
    for name, (q, _) in trace.items():
        danger = effect(r, q, idx)
        alternative = effect(alt, q, idx)
        split = decompose(r-alt, q, idx)
        require(np.allclose(split.sum(1), (danger-alternative) @ [1., -1.],
                            atol=1.e-10, rtol=0.), 'intervention factorization')
        raw[name] = np.column_stack((danger, alternative, split))
        temp = {}
        for k, sel in masks.items():
            shared = sel & (rows[:, -1] > 0)
            temp[k] = dict(danger=pool(danger, rows, sel, unit, scene),
                           danger_shared=pool(danger, rows, shared, unit, scene),
                           free=pool(alternative, rows, shared, unit, scene),
                           specific=pool(danger-alternative, rows, shared, unit, scene, split))
        reports[name] = temp
    summary = dict(proposed=int(use['proposed'].sum()), relative_limit=TOL, effects=reports)
    memory.save(out, dict(swaps_script=ro.digest(__file__), fit=pin, target=ro.transport.A, original=memory.D2, clock=s.CLOCK,
                          table=s.EVAL, bridge=s.D3), summary, raw)


if __name__ == '__main__':
    main(*(v if i == 2 else Path(v) for i, v in enumerate(sys.argv[1:])))
