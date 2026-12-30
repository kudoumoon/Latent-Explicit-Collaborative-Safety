"""K4. Reconstruct every decision from its provenance before scoring the egress policies."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

from experiments.E4_68J_evidence import evaluate as e
from .audit import measure
from .ledger import Ledger, SEEDS
from .memory import POLICIES, plan
from .complement import design

AUDIT = '0e4be33018e3efe3cca5c15fef07ba666582ef388bb36fc8c4f105e9323bbdeb'
COMBINE = '4995c73a5156d9b5fb8d53cf601a93ca532557188bf372b30ead493e3c11b3d6'


def loaded(path, manifest, key):
    e.check(e.digest(path) == manifest[key], key)
    with np.load(path) as z:
        return dict(z)


def withdrawn(ids, ticket_ids, drop):
    """Return a scoped withdrawal mask, never a clearance or blanket eviction.

    The five-tap memory has tap 36 but no tap 42. The two-timestamp receipt
    can only deactivate the corresponding old projected support in that half.
    """
    frame = np.asarray(e.score.TAPS)[ids//1560]
    same = (ids[..., None] % 1560 == ticket_ids[:, None, None, :])
    return (frame[..., None] == 36) & (same[..., None] & drop[:, :, None, :, :, 0]).any(-2)


def verify_plans(reader, prep, saved):
    # Regenerate proposal ensemble directly from the corresponding private fold.
    sites = np.empty((39, 34, 5, 30, 52), np.float32)
    for fold in range(4):
        reader._cache(fold)
        values = np.mean([z['site'] for z in reader.fields], axis=0, dtype=float)
        sites[list(reader.rows)] = values.reshape(-1, 34, 5, 30, 52)
    with np.load(prep/'public.npz') as public:
        current = plan(sites, public)
    for key, arr in current.items():
        e.check(np.array_equal(arr, saved['G4_'+key]), 'G4 retention drift '+key)
    return current


def policy(p, ref, floor):
    # Policy is applied after averaging. It is not a calibrated probability model.
    return dict(signed=(p, (p >= .5) | floor),
                positive=(np.maximum(p, ref), (p >= .5) | (ref >= .5) | floor))


def detailed(out, reader, pred, weights, memory, scores, offsets, state):
    errors = [0., 0.]
    per_seed = []
    line = out/'cases.jsonl.gz'
    with line.open('xb') as stream, gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as rows:
        for fold in range(4):
            reader._cache(fold)
            for h in reader.rows:
                for d in range(34):
                    row = reader.query(h, d)
                    e.check([n['address'] for n in row['nominations']] == memory['direct'][h, d].tolist(),
                            'source drift')
                    row['memory'] = {k:v[h, d].tolist() for k,v in state.items()}
                    row['memory'].update({k:v[h,d].tolist() for k,v in memory.items()
                                          if k.startswith('cover_')})
                    row['policies'] = {k:[float(v[0][-1,h,d]), bool(v[1][-1,h,d])]
                                       for k,v in scores.items()}
                    for i, seed in enumerate(SEEDS):
                        r = row['seeds'][str(seed)]
                        err = max(r['pre_error'], r['paid_error'])
                        ref = logit(r['g4']) + offsets[h, d]
                        fit = weights[f'{fold}_{seed}']['coef']['source']['beta']
                        estimated = design(np.asarray(ref), np.asarray(r['pre_table']),
                                           np.asarray(r['paid_table']), 'source')*fit
                        change = pred['terms'][i,h,d]
                        error = abs(pred['source'][i,h,d]-expit(ref+estimated.sum()))
                        errors = [max(errors[0], err), max(errors[1], float(error))]
                        e.check(error < 1.e-5 and np.allclose(estimated, change, atol=1.e-5, rtol=0.),
                                'reconstructed increment')
                        r['reference_logit'] = float(ref)
                        r['innovation_terms'] = change.tolist()
                        r['signed'] = float(pred['source'][i,h,d])
                        per_seed.append((h, d, seed, err, error))
                    rows.write((json.dumps(row, allow_nan=False)+'\n').encode())
    e.check(len({r[:3] for r in per_seed}) == 3*39*34, 'incomplete evidence')
    return dict(cases=e.digest(line), maximum_replay_errors=errors, seeds_checked=len(per_seed))


def main(out, prep, target, h5, field, fit, audit, combine):
    e.check(e.digest(combine/'done.json') == COMBINE and e.digest(audit/'done.json') == AUDIT and
            e.digest(prep/'public.npz') == e.PUBLIC, 'input pins')
    k = json.loads((combine/'done.json').read_bytes())
    m = json.loads((audit/'done.json').read_bytes())
    e.check(e.digest(fit/'done.json') == m['fit'] == k['fit'] and
            e.digest(combine/'fits.json') == k['files']['fits.json'], 'fit pins')
    pred = loaded(combine/'pred.npz', k['files'], 'pred.npz')
    weights = json.loads((combine/'fits.json').read_bytes())
    old = loaded(audit/'alarms.npz', m, 'alarms')
    loc = loaded(audit/'locations.npz', m, 'locations')
    reader = Ledger(field, fit, h5)
    memory = verify_plans(reader, prep, loc)
    offsets, base, _ = e.frozen(h5)
    action, support = e.geometry(prep/'public.npz')
    prior = old['I8_risk']
    e.check(np.allclose(prior[:3], pred['prior'], rtol=0., atol=1.e-9), 'I8 seeds')
    # Independently replay the protection bit with the archived G4 seed outputs.
    raw = np.empty_like(prior)
    for fold in range(4):
        reader._cache(fold)
        for i, field_row in enumerate(reader.fields):
            raw[i,list(reader.rows)] = field_row['risk']
    raw[-1] = base['g4']
    floor = support[None] & (raw >= .5)
    ref = old['I8_alarm']
    e.check(np.array_equal(ref, (prior >= .5) | floor), 'I8 guard')

    def aggregate(z):
        return np.concatenate((z, z.mean(0, keepdims=True)))

    partner = aggregate(pred['partner'])
    e.check(np.allclose(partner, old['frozen_risk'], atol=1.e-9, rtol=0.), 'frozen replay')
    scores = dict(I8=(prior, ref), either=(np.maximum(prior, partner), ref | (partner >= .5)))
    values = {name:aggregate(pred[name]) for name in k['arms']}
    values['average'] = (prior+partner)/2
    for name, point in values.items():
        for rule, pair in policy(point, prior, floor).items():
            scores[name+'_'+rule] = pair
            if rule == 'positive':
                e.check(not (ref & ~pair[1]).any(), 'reference loss')
    states = {key+'_withdrawn':withdrawn(memory[key], reader.book['ids'], reader.book['drop'])
              for mode in POLICIES for key in (mode+'_write',mode+'_keep')}
    private = {k+'_'+key:v[i] for k,v in scores.items() for i,key in enumerate(('risk','alarm'))}
    saved = e.save(out, 'snapshot.npz', **states, **private)
    case_meta = detailed(out, reader, pred, weights, memory, scores, offsets['paid'], states)
    # Only at this point is the scoring table read.
    e.check(e.digest(target) == e.TARGET, 'scoring target')
    with np.load(target) as t:
        truth = e.score.labels(t)
    z = loaded(audit/'truth.npz', m, 'truth')
    y, c = truth['y'], truth['contact']
    e.check(np.array_equal(y, z['fixed'] | z['active']), 'labels')
    results = {}
    for name, (prob, alarm) in scores.items():
        result = {}
        for i, tag in enumerate([*map(str, SEEDS), 'mean']):
            stats = measure(prob[i], alarm[i], truth, z['fixed'], z['active'], z['focus'],
                            action, ref[i])
            stats['active'] = e.score.coverage(z['rank_g4'][z['avail']], alarm[i][z['avail']])
            stats['vs_or'] = e.transitions(alarm[i], scores['either'][1][i], y, c)
            result[tag] = stats
        results[name] = result
    scopes = {name:dict(withdrawals=int(mask.sum()), affected=int(mask.any((-1,-2)).sum()))
              for name, mask in states.items()}
    e.seal(out, scores=results, snapshot=saved, retention=scopes, audit=AUDIT, combine=COMBINE,
           extra_depth=66924, **case_meta)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
