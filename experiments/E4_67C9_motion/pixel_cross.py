"""Post-hoc endpoint decomposition with frozen RGB and motion controls."""
import json
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from wms.smb import Development
from .cross_read import verify_triad
from .decompose import decompose
from .fit import ledger
from .physical import verify_input
from .pixel import features, pool
from .pixel_read import VARIANTS
from .prepare import save, sha
from .score import dispatch, read_scores
from .support import valid_sources


def apply(x, sites, d, beta, base):
    coeff = np.array([beta[0]+pool(x, w)['local'] @ beta[1:] for w in sites])
    require(len(coeff) == len(d), 'alignment')
    return base+coeff @ d


def main(data, prep, support, fit_a, rgb, fit_r, score_r, out, *tracks):
    info = verify_input(prep)
    a = read_scores(fit_a, info, 'A')['local']
    r = read_scores(fit_r, info, 'R')
    proof, inputs, model, summary = [json.loads((p/'done.json').read_bytes())
                                     for p in (support, rgb, fit_r, score_r)]
    require(proof['base'] == sha(fit_a/'done.json') and proof['source'] == info
            and proof['tracks'] == inputs['inputs'][-3:] == [sha(p/'done.json') for p in tracks]
            and inputs['inputs'][:2] == [sha(p/'done.json') for p in (prep, support)]
            and model['read'] == sha(rgb/'done.json') and summary['inputs'][2] == sha(fit_r/'done.json')
            and summary['analysis'] == sha(score_r/'analysis.json')
            and (score_r/'exit').read_text().strip() == '0', 'original protocol')
    reference = json.loads((score_r/'analysis.json').read_bytes())
    with np.load(fit_r/'weights.npz', allow_pickle=False) as f:
        weights = dict(f)
    files = ledger(tracks, info['geo'])
    vision, geo = [json.loads((prep/k/'index.json').read_bytes()) for k in ('vision', 'geo')]
    ix, y, gate, scenes = dispatch(Development(data, split='dev'), prep)
    require(np.all(ix//34 == ix[:, :, :1]//34) and np.all(ix % 34 == ix[:, :1] % 34),
            'candidate alignment')
    tables = {k: np.empty((30, 3, 3, 34)) for k in VARIANTS}
    for g in range(30):
        ids = [f'{j+231:03d}' for j in ix[g, :, 0]//34]
        verify_triad(prep, ids, vision, geo)
        rows = []
        for i in ids:
            with np.load(files[i], allow_pickle=False) as tr:
                keep = valid_sources(tr)
                rows.append((tr['sites'][keep], (tr['accel']-tr['velocity'])[keep], a[int(i)-231]))
        for j, i in enumerate(ids):
            with np.load(prep/'vision'/(i+'.npz'), allow_pickle=False) as v:
                x = features(v['rgb'])
            x['last'] = np.broadcast_to(x['raw'][-1:], x['raw'].shape)
            for h, (sites, d, base) in enumerate(rows):
                for key in VARIANTS:
                    val = apply(x[key], sites, d, weights['C_'+key+'_local'], base)
                    tables[key][g, h, j] = val[ix[g, h] % 34]
            del x
        print('verified', g, flush=True)
    require(not np.any(np.ptp(tables['last'], axis=2)), 'common endpoint')
    output = {}
    for key, table in tables.items():
        name = 'C_'+key+'_local'
        ref = reference[name]['main']
        original = table[:, np.arange(3), np.arange(3)]
        diff = float(np.max(np.abs(original-r[name].ravel()[ix])))
        result = decompose(table, y, gate, scenes)
        require(diff <= 1e-10 and ref['n'] == result['n']
                and all(abs(result['terms']['original']['mean'][k]-ref['rate'][k]) <= 1e-12
                        for k in ('primary', 'tie', 'loss')), 'diagonal drift')
        output[key] = dict(**result, max_replay_error=diff)
    with (out/'crossed.npz').open('xb') as f:
        np.savez(f, **tables)
    save(out/'pixels.json', output)
    save(out/'done.json', dict(inputs=[sha(p/'done.json') for p in (support, fit_a, rgb, fit_r, score_r)],
                               crossed=sha(out/'crossed.npz'), pixels=sha(out/'pixels.json')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
