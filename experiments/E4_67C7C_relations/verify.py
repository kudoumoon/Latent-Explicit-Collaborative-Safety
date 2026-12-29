"""Break one private branch, reconstruct the other's complete output before scoring."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7C_relations.predict import (
    C4, USE, inputs, index, read, raw, standard, check, close, branch, pool)
from experiments.E4_67C7B_residual.score import save


def disable(p, side):
    return {k: np.full_like(v, np.nan) if k.startswith(side) or (side == 'r' and k == 'cmd')
            else v for k, v in p.items()}


def main(out, feat, geom, fit, job, pred, pin):
    fi, gi, _, _, dev = inputs(feat, geom, fit)
    ix, src = index(pred, pin), index(job, C4)
    params = read(pred, 'readers.npz', ix['params'])
    norm = read(job, 'fitted.npz', src['model'])
    p = {k.split('__')[1]: v for k, v in params.items() if k.startswith('shared__')}
    check(set(p) == {'H', 'rG', 'eG', 'rgain', 'egain', 'cmd'}, 'parameters')
    no_r, no_e = disable(p, 'r'), disable(p, 'e')
    results = {}
    for i in dev:
        row = raw(i, feat, geom, fi, gi)
        z = standard(row, norm)
        y = read(pred, i+'.npz', ix['files'][i])
        base, delta = branch('shared', no_e, z, row['d'], 'r')
        risk = pool(row['cmd'] @ no_e['cmd'], base, delta, False)
        a, r = branch('shared', no_r, z, row['d'], 'e')
        loc = a+r
        close(risk, y['shared'])
        close(loc, y['shared_loc'])
        check(np.array_equal(loc[USE].argmax(1), y['shared_loc'][USE].argmax(1)), 'top')
        check(np.array_equal(risk[USE] >= 0, y['shared'][USE] >= 0), 'alarm')
        mask = np.isfinite(loc)
        results[i] = [float(np.max(np.abs(risk[USE]-y['shared'][USE]))),
                      float(np.max(np.abs(loc[mask]-y['shared_loc'][mask])))]
    save(out, 'private.json', results)
    a, b = np.max(list(results.values()), axis=0)
    save(out, 'summary.json', dict(pin=pin, histories=len(results), candidates=len(results)*33,
                                   max_logit_difference=a, max_source_difference=b))
    print('opposite branch disabled', a, b, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:7]), sys.argv[7])
