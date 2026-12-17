"""Read the independent E4.15 targets only after the prediction job is sealed."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, digest
from experiments.E4_15_revisit import metrics as prior, verify as previous
from . import metrics
from .protocol import SEEDS, SOURCE
from .verify import verify


def paired(final, first):
    change = {str(i): final['layouts'][str(i)]['interaction']-first['layouts'][str(i)]['interaction']
              for i in SEEDS}
    delta = np.array(list(change.values()))
    draws = np.random.default_rng(415).integers(len(delta), size=(10000, len(delta)))
    return dict(layouts=change, mean=float(delta.mean()), positive=int((delta > 0).sum()),
                ci95=np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist())


def recount(rows):
    primary = metrics.recount(rows['primary'])
    first = prior.aggregate(rows['first'])
    unit = prior.aggregate(rows['unit'])
    check(unit == json.loads((SOURCE.parent/'summary.json').read_text()), 'E4.15 drift')
    speed = rows['velocity']
    # The old projection formula reverses velocity differences to account for negative dt.
    check(set(speed) == {'left', 'right', 'controlled'}, 'velocity keys')
    velocity = metrics.recount(dict(speed, final=rows['primary']['final']))
    del velocity['final'], velocity['joint']
    for group in (rows['first'], rows['unit'], *speed.values()):
        for j, r in enumerate(group):
            check((r['seed'], r['side'], r['other'], r['n']) == metrics.IDS[j] and
                  r['reference_sq'] == rows['primary']['final'][j]['reference_sq'], 'paired references')
    return dict(primary=primary, first=first, unit=unit, velocity=velocity,
                change=paired(primary['final'], first))


def project(pred, target, scale):
    # Multiply after conversion to float64 so the -0.625 diagnostic is unrounded.
    class Scaled:
        def __getitem__(self, key):
            return pred[key].astype(np.float64)*scale
    return [prior.contrast(Scaled(), target, *key) for key in metrics.IDS]


def score(root, ref, out):
    tensors, report = verify(root)
    check(digest((ref/'private.sha256').read_bytes()) ==
          '8cda70f8fa522db01a209e5e1f109b65b3768cbc640cf97a6ba7309a01e5f69d', 'prior seal')
    old, target, stats = previous.load(ref)
    check((ref/'events.jsonl').read_bytes() == SOURCE.read_bytes(), 'paired log')
    report['reference'] = stats
    rows, primary = metrics.evaluate(tensors['final'], tensors['left'], tensors['right'], target)
    speed = {a: project(tensors[a+'_velocity'], target, .625) for a in ('left', 'right')}
    speed['controlled'] = [metrics._controlled(a, b) for a, b in
                           zip(speed['left'], speed['right'], strict=True)]
    data = dict(primary=rows, velocity=speed, first=project(tensors['first'], target, -1.),
                unit=[prior.contrast(old, target, *key) for key in metrics.IDS])
    result = recount(data)
    check(result['primary'] == primary, 'primary mismatch')
    out.mkdir()
    for name, value in [('summary', result), ('gpu', report), ('contrasts', data)]:
        with (out/(name+'.json')).open('x') as f:
            print(json.dumps(value, allow_nan=False, indent=2), file=f)
    audit(out)


def audit(root):
    data = json.loads((root/'contrasts.json').read_text())
    check(recount(data) == json.loads((root/'summary.json').read_text()), 'recount')
    print('recount OK')


if __name__ == '__main__':
    if len(sys.argv) == 2:
        audit(Path(sys.argv[1]))
    else:
        score(*map(Path, sys.argv[1:]))
