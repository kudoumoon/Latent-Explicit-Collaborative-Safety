"""C11-D3. Score only after sealing train-only residuals and all exchanges."""
from pathlib import Path
import sys
import numpy as np

from experiments.E4_67C9_motion.metrics import LENGTH
from experiments.E4_67C10_evidence.risk_score import transition, errors
from wms.safemove import require
from .bridge_train import D2, VOTES, B4, HEADS, read
from .panels import check, VALUE
from .intake import digest, dump
from .ray_extract import _npz
from .value_score import checks
from .screen import support

EVAL = 'f5102bf08291ecf7a8beb4e257155d0ee8ce9e47c5e40dc0ab397577d53b4fb4'


def scorecard(value, arguments):
    y, gate, scenes = arguments
    result = checks(value, y, gate, scenes)
    result['calibration'] = errors(value, y, gate)['bins']
    return result


def main(out, src, pin, eval_dir):
    info = check(src, pin)
    require(info['writer'] == B4 and info['votes'] == VOTES and info['model'] == D2 and
            digest(src/'fits.json') == info['stats'], 'D3 input chain')
    inputs = info['designs']
    raw = _npz(src/'scores.npz', info['scores'], ['G', *info['names']])
    w = _npz(src/'weights.npz', info['weights'], [s+'_'+k for s in ('joint', 'binary') for k in inputs])
    x = _npz(src/'design.npz', info['design'], inputs)
    roster = _npz(src/'roster.npz', info['roster'], ('groups', 'donors', 'scenes', 'actions'))
    g = raw.pop('G')
    require(len(raw) == 70 and g.shape == (90, 34) and all(
        v.shape == g.shape and np.isfinite(v).all() for v in [*raw.values(), g]), 'D3 scores')
    for name, weight in w.items():
        key = name.split('_', 1)[1]
        require(np.array_equal(raw[name], read(x[key], weight)), 'coefficient reproduction')
        if key in HEADS:
            for j, perm in enumerate(roster['donors'], 1):
                require(np.array_equal(raw[name+f'_b{j}'], raw[name][perm]), 'exchange identity')
    table = check(eval_dir, EVAL)
    require(table['source'] == VALUE, 'B2 scoring source')
    r = _npz(eval_dir/'evaluation.npz', table['private'], ('ix', 'y', 'gate', 'scene'))
    ix, y, gate = r['ix'], r['y'], r['gate']
    args = (y, gate, r['scene'].tolist())
    require(np.array_equal(np.sort(ix.ravel()), np.arange(g.size)), 'scoring permutation')
    ref = g.ravel()[ix]
    labels = np.empty_like(g, dtype=int)
    labels.ravel()[ix] = np.where(gate & (LENGTH > 0) & (y != 2), y, -1)
    require(((labels == 1) & (g < 0)).sum() == 171 and ((labels == 0) & (g < 0)).sum() == 2696,
            'D2 baseline alarms')
    limits = {k: support(v, labels, g, roster['groups'], roster['scenes'],
                         np.linalg.norm(roster['actions'], axis=-1)) for k, v in x.items()}
    logits = {k: (g+v).ravel()[ix] for k, v in raw.items()}
    panel = {k: scorecard(s, args) for k, s in dict(G=ref, **logits).items()}
    delta = {k: transition(s, ref, *args) for k, s in logits.items()}
    pairs = {}
    for k in HEADS:
        for branch in ('joint', 'binary'):
            name = branch+'_'+k
            pairs[name] = {other: transition(logits[name], logits[other], *args)
                           for other in logits if other != name and
                           (other.startswith(name+'_') or (other in w and
                            (other.startswith(branch+'_') or other.endswith('_'+k))))}
    summary = dict(metrics=panel, versus_G=delta, limits=limits, comparisons=pairs)
    dump(out/'done.json', dict(train=pin, table=EVAL, summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    out, src, pin, reports = sys.argv[1:]
    main(Path(out), Path(src), pin, Path(reports))
