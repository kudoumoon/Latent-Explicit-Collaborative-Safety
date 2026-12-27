"""Score locked interpolation and extrapolation, including all zero-yield methods."""
from pathlib import Path
import sys
import numpy as np
from wms.safemove import require
from .continuation import B7, data, check
from .intake import dump, digest
from .interpolation_score import HEADS, EVAL, BRIDGE, _npz, support, compare, LENGTH, binary_only


def rates(hit, den, scenes):
    require(not (hit & ~den).any(), 'conditional denominator')
    return np.array([float(hit[scenes == s].sum()/den[scenes == s].sum())
                     if den[scenes == s].any() else np.nan for s in np.unique(scenes)])


def describe(x):
    v = x[np.isfinite(x)]
    other = (v.sum()-v)/(len(v)-1) if len(v) > 1 else None
    return dict(n=len(v), mean=float(v.mean()) if len(v) else None,
                leave=None if other is None else [float(other.min()), float(other.max())])


def main(out, run, pin, d3, evaluation):
    info = check(run, pin)
    names = info['order']
    require(info['parent'] == B7 and len(names) == 26, 'B7 controls')
    rows = [data(run, info, str(i+231)) for i in range(90)]
    src = check(d3, BRIDGE)
    require(digest(d3/'scores.npz') == src['scores'], 'frozen G')
    with np.load(d3/'scores.npz', allow_pickle=False) as f:
        g = f['G']
    panel = _npz(d3/'roster.npz', src['roster'], ('groups', 'donors', 'scenes', 'actions'))
    scenes, groups, a = (panel[k] for k in ('scenes', 'groups', 'actions'))
    r = _npz(evaluation/'evaluation.npz', check(evaluation, EVAL)['private'], ('ix', 'y', 'gate', 'scene'))
    y = np.empty_like(g, dtype=int)
    y.ravel()[r['ix']] = np.where(r['gate'] & (LENGTH > 0), r['y'], -1)
    require(((g < 0) & (y == 1)).sum() == 171, 'G miss')
    metrics, conditional, all_hits = {}, {}, []
    for j, name in enumerate(names):
        t = {k: np.stack([row[k][j] for row in rows]) for k in rows[0]}
        end = t['only_positive']
        mid = t['mid']
        together = end & mid
        all_hits.append(together)
        report = dict(reads=int(t['logical'].sum()), extra=int(t['added'].sum()),
                      maximum=int(t['logical'].sum(1).max()), histories=int(together.any(1).sum()))
        conditions = dict(all_locked=t['locked'], mid=mid, not_mid=t['locked'] & ~mid,
                          mid_visible_no=t['mid_visible'] & ~mid, mid_visible_end=mid & t['comparable'])
        for label, mask in conditions.items():
            fields = ('only_positive', 'only_reverse', 'only_stationary', 'multiple', 'none', 'missing')
            totals = {k: int((mask & t[k]).sum()) for k in fields}
            require(sum(totals.values()) == int(mask.sum()), 'direction partition')
            value = rates(mask & end, mask, scenes)
            if label == 'mid':
                conditional[name] = value
            report[label] = dict(n=int(mask.sum()), **totals, scene=describe(value))
        for label, evidence in [('extended', end), ('joint', together)]:
            event = (t['both'] & evidence[:, None]).any(-1)
            m = support(event[..., None], binary_only(y), g, groups, scenes, np.linalg.norm(a, axis=-1))
            m.update(contact=int(event[y == 2].sum()),
                     new_contact=int((event & (y == 2) & (g < 0)).sum()),
                     new_free=int((event & (y == 0) & (g < 0)).sum()),
                     stop=int(event.ravel()[r['ix']][..., LENGTH == 0].sum()),
                     nav=int(event.ravel()[r['ix']][~r['gate']].sum()))
            report[label] = m
        metrics[name] = report
    x = np.stack(all_hits, 1).astype(int)
    result = dict(methods=metrics, scenes=compare(x, names, scenes),
                  total_extra=sum(v['extra'] for v in metrics.values()),
                  differences={h: compare(x[:, [names.index(h)]]-x, names, scenes) for h in HEADS},
                  given_mid={h: {k: describe(conditional[h]-v) for k, v in conditional.items()}
                             for h in HEADS})
    dump(out/'done.json', dict(parent=pin, d3=BRIDGE, evaluation=EVAL,
                               summary=dump(out/'summary.json', result)))


if __name__ == '__main__':
    out, run, pin, d3, evaluation = sys.argv[1:]
    main(Path(out), Path(run), pin, Path(d3), Path(evaluation))
