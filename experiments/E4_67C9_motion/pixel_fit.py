"""Training-only probes under the original B and C readout rules."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from .design import actions, cross, fit, scale
from .fit import ledger, load, supervise
from .physical import verify_input
from .pixel_read import VARIANTS, READS
from .prepare import save, sha
from .residual import source_fit, source_predict
from .support import valid_sources


def train(geo, labels, offset, d, address, groups):
    n = len(labels)
    features, gate = actions(geo['actions'])
    design = [scale(features, n, per_column=True), scale(geo['local'], n), cross(address, gate, n)[0]]
    scores, weights, coeff = {}, {}, {}
    for field in VARIANTS:
        for arm in ('B', 'C'):
            prefix = arm+'_'+field+'_'
            wrong = groups[prefix+'shift']
            for key in READS:
                name = prefix+key
                val = groups[name]
                if arm == 'B':
                    z, change = cross(np.stack(val), gate, n, np.stack(wrong) if key == 'local' else None)
                    switches = {'_replace': (3, change)} if change is not None else None
                    result, weights[name] = fit([*design, z], labels, switches)
                    scores.update({name+k: v for k, v in result.items()})
                else:
                    r = source_fit(offset, labels, d, val)
                    scores[name], weights[name], coeff[name] = r.scores, r.w, np.concatenate(r.coeff)
                    if key == 'local':
                        alt = source_predict(offset, d, wrong, r.w, n_train=n)
                        scores[name+'_replace'] = alt.scores
                        coeff[name+'_replace'] = np.concatenate(alt.coeff)
                print('fit', name, flush=True)
    return scores, weights, coeff


def main(data, prep, support, out, pixel, *folders):
    info = verify_input(prep)
    summary = json.loads((pixel/'done.json').read_bytes())
    proof = json.loads((support/'done.json').read_bytes())
    require(len(folders) == 6 and summary['inputs'] == [sha(p/'done.json')
            for p in (prep, support, *folders)] and proof['offset'] == sha(support/'offset.npz'),
            'inputs changed')
    files = ledger([pixel], info['vision'])
    geo = load(ledger(folders[:3], info['geo']), exclude=('sites',))
    tracks = ledger(folders[3:], info['geo'])
    groups = {a+'_'+b+'_'+k: [] for a in ('B', 'C') for b in VARIANTS for k in READS}
    addr, d = [], []
    for i in sorted(files):
        with np.load(files[i], allow_pickle=False) as row, np.load(tracks[i], allow_pickle=False) as tr:
            keep = valid_sources(tr)
            require(np.array_equal(keep, row['keep']), 'support changed')
            d.append((tr['accel']-tr['velocity'])[keep])
            addr.append(row['address'])
            for k in groups:
                groups[k].append(row[k])
    with np.load(support/'offset.npz', allow_pickle=False) as f:
        offset = f['logit']
    y = supervise(data, prep, geo['actions'])
    scores, weights, coeff = train(geo, y, offset, d, np.stack(addr), groups)
    require(len(scores) == 24 and all(z.shape == (90, 34) and np.isfinite(z).all()
            for z in scores.values()), 'coverage')
    files = {}
    for key, block in [('scores', scores), ('weights', weights), ('coeff', coeff)]:
        with (out/(key+'.npz')).open('xb') as f:
            np.savez(f, **block)
        files[key] = sha(out/(key+'.npz'))
    save(out/'done.json', dict(**files, source=info, stage='R', read=sha(pixel/'done.json'),
                               positive=int((y == 1).sum()), negative=int((y == 0).sum())))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
