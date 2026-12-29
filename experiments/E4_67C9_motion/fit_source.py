"""Predeclared source correction with frozen out-of-fold train offsets."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from .basis import stats
from .fit import ledger, load, supervise
from .physical import verify_input
from .prepare import save, sha
from .residual import source_fit, source_predict
from .score import read_scores
from .support import valid_sources


def support_flags(d):
    # Structural support, independent of learned features, scores or correctness.
    return np.ptp(d, axis=0) > 1e-12 if len(d) > 1 else np.zeros(d.shape[1], dtype=bool)


def correct(offset, y, d, inputs):
    fitted = {}
    for name, block in inputs.items():
        result = source_fit(offset, y, d, block)
        fitted[name] = result
        print('fit', name, flush=True)
    # Keep motion, aperture and offset unchanged. Only change the hidden vector.
    for key, swap in [('replace', inputs['H_shift']),
                      ('roll', [np.roll(v, 1, axis=0) for v in inputs['H_local']])]:
        alt = source_predict(offset, d, swap, fitted['H_local'].w, n_train=len(y))
        fitted['H_local_'+key] = alt
    single = np.array([len(v) < 2 for v in d[len(y):]])
    require(np.array_equal(fitted['H_local_roll'].scores[single], fitted['H_local'].scores[single]),
            'changed a single or empty history')
    for v in fitted.values():
        absent = ~v.applicable[len(y):]
        require(np.array_equal(v.scores[absent], offset[len(y):][absent]), 'empty sum')
    return fitted


def blocks(files, features, cases):
    d = []
    inputs = {k: [] for k in ('constant', 'kinematics', 'address', 'H_local', 'H_shift',
                               'H_global', 'template_local', 'Z_local')}
    for i in sorted(files):
        with np.load(files[i], allow_pickle=False) as tr, np.load(
                features[i], allow_pickle=False) as rows:
            keep = valid_sources(tr)
            n = int(keep.sum())
            require(np.array_equal(keep, rows['keep']) and cases[i]['active'] == n,
                    'effective source alignment')
            d.append((tr['accel']-tr['velocity'])[keep])
            inputs['kinematics'].append(tr['kinematics'][keep])
            inputs['constant'].append(np.empty((n, 0)))
            for name in rows.files:
                if name != 'keep':
                    inputs[name].append(rows[name])
    return d, inputs


def main(data, prep, fit_a, fit_b, support, content, extract_b, out, *parts):
    require(len(parts) == 6, 'shard count')
    info = verify_input(prep)
    a = read_scores(fit_a, info, 'A')
    b = read_scores(fit_b, info, 'B')
    a_meta, b_meta, proof, extra = [json.loads((p/'done.json').read_bytes())
                                     for p in (fit_a, fit_b, support, content)]
    require((support/'exit').read_text().strip() == '0' and proof['source'] == info
            and proof['base'] == sha(fit_a/'done.json') and proof['offset'] == sha(support/'offset.npz')
            and proof['cases'] == sha(support/'cases.json')
            and proof['tracks'] == [sha(p/'done.json') for p in parts[3:]], 'support identity')
    require(extra['geo'] == info['geo'] and extra['support'] == sha(support/'done.json')
            and a_meta['inputs'] == b_meta['inputs'][:3] == [sha(p/'done.json') for p in parts[:3]],
            'geometric identity')
    previous = json.loads((extract_b/'done.json').read_bytes())
    require((extract_b/'exit').read_text().strip() == '0'
            and b_meta['inputs'][3] == sha(extract_b/'done.json')
            and extra['capture'] == previous['capture'], 'H/Z provenance')
    with np.load(support/'offset.npz', allow_pickle=False) as f:
        offset = f['logit']
    require(np.array_equal(offset[231:], a['local']), 'base scores')
    files = ledger(parts[3:], info['geo'])
    features = ledger([content], info['vision'])
    geo = load(ledger(parts[:3], info['geo']), exclude=('sites',))
    actions = geo['actions'][231:]
    diagnostic = {'B_local_vs_frozen_shift': stats(b['H_local']-b['H_local_replace'], actions)}
    require(diagnostic['B_local_vs_frozen_shift']['max_abs'] < 1e-8, 'B expression bound')
    y = supervise(data, prep, geo['actions'])
    d, x = blocks(files, features, json.loads((support/'cases.json').read_bytes()))
    counts = np.array([len(v) for v in d])
    contrast = np.stack([support_flags(v) for v in d[231:]])
    require([int(sum(counts[:231])), int(sum(counts[231:]))] == [318, 106], 'C0 count')
    results = correct(offset, y, d, x)
    scores = {k: m.scores for k, m in results.items()}
    for k, score in scores.items():
        diagnostic[k+'_vs_A'] = stats(score-a['local'], actions)
    for ctrl in ('roll', 'replace'):
        diagnostic['C_local_vs_'+ctrl] = stats(scores['H_local']-scores['H_local_'+ctrl], actions)
    save(out/'basis.json', diagnostic)
    artifacts = dict(weights={k: m.w for k, m in results.items()}, scores=scores,
                     coeff={k: np.concatenate(m.coeff) for k, m in results.items()},
                     support=dict(counts=counts[231:], contrast=contrast), sizes={'all_counts': counts})
    info_files = dict(basis=sha(out/'basis.json'))
    for name, values in artifacts.items():
        p = out/(name+'.npz')
        with p.open('xb') as f:
            np.savez(f, **values)
        info_files[name] = sha(p)
    save(out/'done.json', dict(**info_files, source=info, stage='C',
                               inputs=[sha(p/'done.json') for p in (fit_a, fit_b, support, content, *parts)],
                               positive=int((y == 1).sum()), negative=int((y == 0).sum())))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
