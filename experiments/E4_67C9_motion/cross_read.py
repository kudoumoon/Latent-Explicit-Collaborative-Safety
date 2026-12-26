"""Offline paired decomposition. Never used to select or predict an action."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from wms.safemove import require
from wms.smb import Development
from .content import describe_all
from .decompose import decompose
from .extract import state
from .fit import ledger
from .prepare import save, sha
from .score import dispatch, read_scores
from .source_content import inputs
from .support import valid_sources


SPECS = {'H_local': ('H', 'local'), 'H_global': ('H', 'global'),
         'H_shift': ('H', 'shift'), 'H_local_replace': ('H', 'shift'),
         'Z_local': ('Z', 'local'), 'template_local': ('template', 'local')}


def verify_triad(prep, ids, vision, geo):
    baseline = None
    for i in ids:
        for sub, fingerprint in (('vision', vision), ('geo', geo)):
            require(sha(prep/sub/(i+'.npz')) == fingerprint[i], 'observation alignment')
        with np.load(prep/'vision'/(i+'.npz'), allow_pickle=False) as x, np.load(
                prep/'geo'/(i+'.npz'), allow_pickle=False) as y:
            keys = ['K_rgb', 'camera_cv', 't_s']
            require(all(np.array_equal(x[k], y[k]) for k in keys), 'sensor registration')
            current = [x[k] for k in keys]+[x['rgb'][-1], y['actions_m']]
        if baseline is not None:
            require(all(np.array_equal(a, b) for a, b in zip(current, baseline, strict=True)),
                    'camera, clock, endpoint or actions differ')
        baseline = current


def response(geo, states, weights, template, base, order):
    """One fixed geometry, all donor histories. Output in original action order."""
    keep = valid_sources(geo)
    sites = geo['sites'][keep]
    d = (geo['accel']-geo['velocity'])[keep]
    rows = {k: [] for k in SPECS}
    fixed = [describe_all(template, p)['local'] for p in sites]
    for x in states:
        descriptors = [{'H': describe_all(x['H'], p), 'Z': describe_all(x['Z'], p),
                        'template': {'local': v}} for p, v in zip(sites, fixed, strict=True)]
        for key, (field, term) in SPECS.items():
            beta = weights[key]
            block = np.asarray([r[field][term] for r in descriptors],
                               dtype=np.float64).reshape(len(sites), len(beta)-1)
            c = beta[0] + block @ beta[1:]
            rows[key].append((base + c @ d)[order])
    return {k: np.stack(v) for k, v in rows.items()}


def run(data, prep, pilotprep, pilot, full, support, content, fit_a, fit_c, score_c, out, *tracks):
    torch.set_num_threads(1)
    info, files, vision, manifest = inputs(prep, pilotprep, pilot, full, support, tracks)
    geo = json.loads((prep/'geo/index.json').read_bytes())
    require((score_c/'exit').read_text().strip() == (content/'exit').read_text().strip() == '0',
            'frozen stages')
    scoring, model, extra = [json.loads((p/'done.json').read_bytes()) for p in (score_c, fit_c, content)]
    require(scoring['inputs'][2] == sha(fit_c/'done.json')
            and scoring['analysis'] == sha(score_c/'analysis.json')
            and model['inputs'][0] == sha(fit_a/'done.json')
            and model['inputs'][2:4] == [sha(p/'done.json') for p in (support, content)]
            and extra['capture'] == [sha(p/'done.json') for p in (pilot, full)], 'forecast identity')
    control = json.loads((score_c/'analysis.json').read_bytes())
    a = read_scores(fit_a, info, 'A')['local']
    c = read_scores(fit_c, info, 'C')
    with np.load(fit_c/'weights.npz', allow_pickle=False) as f:
        weights = dict(f)
    require(np.array_equal(weights['H_local'], weights['H_local_replace']), 'frozen intervention')
    ix, y, gate, scenes = dispatch(Development(data, split='dev'), prep)
    require(np.all(ix//34 == ix[:, :, :1]//34) and
            np.all(ix % 34 == ix[:, :1] % 34), 'same candidate order')
    template = state(pilot, '000', sha(pilot/'000.json'), vision['000'])['H']
    tables = {k: np.empty((30, 3, 3, 34), dtype=np.float64) for k in SPECS}
    for g in range(30):
        ids = [f'{j+231:03d}' for j in ix[g, :, 0]//34]
        verify_triad(prep, ids, vision, geo)
        states = [state(full, i, manifest[i], vision[i]) for i in ids]
        for j, i in enumerate(ids):
            with np.load(files[i], allow_pickle=False) as z:
                rows = response(z, states, weights, template, a[int(i)-231], ix[g, j] % 34)
            for k in SPECS:
                tables[k][g, j] = rows[k]
        del states
        print('crossed', g, flush=True)
    results = {}
    require(not np.any(np.ptp(tables['template_local'], axis=2)), 'fixed template changes')
    for k, table in tables.items():
        diagonal = table[:, np.arange(3), np.arange(3)]
        delta = float(np.max(np.abs(diagonal-c[k].ravel()[ix])))
        require(delta <= 1e-10, 'crossed replay '+k)
        summary = decompose(table, y, gate, scenes)
        original = summary['terms']['original']['mean']
        ref = control[k]['main']
        require(ref['n'] == summary['n'] and
                all(abs(ref['rate'][t]-original[t]) < 1e-12 for t in ('primary', 'tie', 'loss')),
                'diagonal metric reconstruction')
        results[k] = dict(**summary, max_replay_error=delta)
    with (out/'crossed.npz').open('xb') as f:
        np.savez(f, **tables)
    save(out/'attribution.json', results)
    save(out/'done.json', dict(inputs=[sha(p/'done.json') for p in
                                       (fit_a, fit_c, score_c, content, full, pilot, support)],
                               crossed=sha(out/'crossed.npz'),
                               attribution=sha(out/'attribution.json')))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
