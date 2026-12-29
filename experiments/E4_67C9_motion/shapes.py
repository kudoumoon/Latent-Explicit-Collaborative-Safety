"""Offline C9 capacity audit with one column per eligible source.

All five designs use the same source mask, candidate order and base logits.
The repeated columns of the bias control span only one direction when tracks
exist, and none otherwise. No coefficients are fitted or exported.
"""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb import Development
from .capacity import Ceiling, summarize
from .fit import ledger
from .physical import verify_input
from .prepare import save, sha
from .score import dispatch, read_scores
from .support import valid_sources


METHODS = ('D', 'bias', 'velocity', 'accel', 'mean')


def compare(b, velocity, accel, labels, gate):
    """One history in raw action order. Keep each error's paired feasibility."""
    require(velocity.shape == accel.shape and velocity.dtype == accel.dtype == np.float64,
            'paired signed overlaps')
    designs = (accel-velocity, np.ones_like(velocity), velocity, accel, (velocity+accel)*.5)
    tasks = {name: Ceiling(b, x, labels, gate) for name, x in zip(METHODS, designs, strict=True)}
    base = tasks['D']
    methods = {k: task.summary() for k, task in tasks.items()}
    errors = []
    for i in sorted(base.all-base.good):
        repair = {k: task.check(base.good | {i}) for k, task in tasks.items()}
        errors.append(dict(action=i, kind='missed' if i in base.hazards else 'false', repair=repair))
    return dict(methods=methods, errors=errors)


def cross(rows, reference, alt):
    """Count paired possibilities on precisely the same errors and histories."""
    counts = {kind: dict.fromkeys(('neither', reference+'_only', 'alt_only', 'both'), 0)
              for kind in ('missed', 'false', 'feasible')}

    def add(kind, left, right):
        key = ('neither', reference+'_only', 'alt_only', 'both')[int(left) + 2*int(right)]
        counts[kind][key] += 1

    for r in rows:
        add('feasible', r['methods'][reference]['feasible'], r['methods'][alt]['feasible'])
        for err in r['errors']:
            add(err['kind'], err['repair'][reference], err['repair'][alt])
    return counts


def aggregate(rows):
    result = dict(methods={k: summarize([r['methods'][k] for r in rows]) for k in METHODS})
    for ref in ('D', 'bias'):
        result['vs_'+ref] = {}
        for alt in METHODS:
            if alt == ref:
                continue
            table = cross(rows, ref, alt)
            for kind, bucket in table.items():
                key, size = ('feasible', 'histories') if kind == 'feasible' else ('repairable_'+kind, kind)
                left, right = result['methods'][ref], result['methods'][alt]
                require(sum(bucket.values()) == left[size] == right[size]
                        and bucket['both']+bucket[ref+'_only'] == left[key]
                        and bucket['both']+bucket['alt_only'] == right[key], 'paired cells')
            result['vs_'+ref][alt] = table
    return result


def verify_limit(folder, info, base, support):
    done = json.loads((folder/'done.json').read_bytes())
    require((folder/'exit').read_text().strip() == '0' and done['source'] == info
            and done['base'] == base and done['support'] == support
            and done['cases'] == sha(folder/'cases.json')
            and done['ceiling'] == sha(folder/'ceiling.json'), 'capacity identity')
    histories = json.loads((folder/'cases.json').read_bytes())['histories']
    require(len(histories) == 90, 'capacity coverage')
    return histories, json.loads((folder/'ceiling.json').read_bytes())


def run(data, prep, fit_a, support, limit, out, *tracks):
    info = verify_input(prep)
    a = read_scores(fit_a, info, 'A')['local']
    base_id, support_id = sha(fit_a/'done.json'), sha(support/'done.json')
    proof = json.loads((support/'done.json').read_bytes())
    require((support/'exit').read_text().strip() == '0' and proof['source'] == info
            and proof['base'] == base_id and len(tracks) == 3
            and proof['tracks'] == [sha(t/'done.json') for t in tracks], 'source identity')
    original, ceiling = verify_limit(limit, info, base_id, support_id)
    files = ledger(tracks, info['geo'])
    ix, y, gate, _ = dispatch(Development(data, split='dev'), prep)
    require(np.all(ix//34 == ix[:, :, :1]//34), 'order')
    histories = []
    for g, i in np.ndindex(ix.shape[:2]):
        order = ix[g, i]
        j = order[0]//34
        with np.load(files[f'{j+231:03d}'], allow_pickle=False) as tr:
            keep = valid_sources(tr)
            v = tr['velocity'][keep][:, order % 34]
            q = tr['accel'][keep][:, order % 34]
        history = compare(a.ravel()[order], v, q, y[g, i], gate[g, i])
        require(history['methods']['D'] == original[len(histories)], 'D history replay')
        histories.append(history)
    result = {}
    for key, select in (('all', lambda n: True), ('none', lambda n: n == 0),
                        ('single', lambda n: n == 1), ('multi', lambda n: n > 1)):
        rows = [r for r in histories if select(r['methods']['D']['tracks'])]
        result[key] = aggregate(rows)
        require(result[key]['methods']['D'] == ceiling[key], 'D group replay')
    save(out/'cases.json', dict(histories=histories))
    save(out/'shapes.json', result)
    save(out/'done.json', dict(source=info, cases=sha(out/'cases.json'), shapes=sha(out/'shapes.json'),
                               base=base_id, support=support_id, limit=sha(limit/'done.json')))
    print('verified histories', len(histories), 'methods', len(METHODS), flush=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
