"""Blinded B2 reads and separately labelled exchange interventions.

No development outcomes. Use original B0 lookup rows for the address recipient
and two cyclic donors. Interventions are never chosen by their measured effect.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C10_evidence.write_eval import frozen, registered, MODES, SEEDS
from wms.safemove import require
from .address_control import fit_address
from .intake import digest, dump
from .physical_value import Reader, choose, collect, current, fixed, response, validate
from .risk_train import geometry
from .ray_extract import PINS, KEYS, routes
from .vote_audit import archive, read_votes

MARGIN = 'bfbc61bb02d4b0a8b74905f5a7ed5c5db09e8a7f869bd3f82f2cf2f2e68ab4a8'
VOTES = 'c2a3a5434bd5c36712524533adf02c3faca186fcf02175e341ef29f31e0a2dce'
TRAIN = 231


def writers(model, pin, parts):
    require((model/'exit').read_text().strip() == '0' and digest(model/'done.json') == pin,
            'training receipt')
    meta = json.loads((model/'done.json').read_bytes())
    trained = {f'{k}_{s}' for k in MODES for s in SEEDS}
    predicted = trained | {f'replace_{s}' for s in SEEDS}
    require(meta['margin'] == MARGIN and meta['parts'] == parts and meta['inputs'] == PINS
            and meta['steps'] == 5 and meta['seeds'] == list(SEEDS) and set(meta['weights']) == trained
            and meta['plans'] == digest(model/'plans.npz') and meta['dev'] == digest(model/'dev.npz')
            and meta['lease'] == digest(model/'lease.json'), 'value source')
    for name, hashes in meta['weights'].items():
        require(digest(model/(name+'.json')) == hashes['log']
                and digest(model/(name+'.pt')) == hashes['params'], 'training seal')
    with np.load(model/'plans.npz', allow_pickle=False) as p:
        require(set(p.files) == predicted | {'prior', 'fixed'}, 'value writers')
        plans = dict(p)
    with np.load(model/'dev.npz', allow_pickle=False) as p:
        require(set(p.files) == predicted, 'blind scores')
        for name, v in plans.items():
            require(v.shape == (321, 12, 12) and np.all(v[..., :-1] == fixed()[:, :-1]),
                    'fixed context')
            for row in v:
                validate(row)
            if name in predicted:
                require(np.array_equal(np.stack([choose(q) for q in p[name]]), v[TRAIN:]),
                        'blind score reproduction')
            else:
                require(np.all(v == v[0]), 'varying reference')
    require(np.all(plans['fixed'] == fixed()), 'anchor')
    return plans


def readers(source):
    require((source/'exit').read_text().strip() == '0' and digest(source/'done.json') == MARGIN,
            'margin receipt')
    meta = json.loads((source/'done.json').read_bytes())
    require(meta['votes'] == VOTES and digest(source/'reader.npz') == meta['reader'], 'readout')
    with np.load(source/'reader.npz', allow_pickle=False) as f:
        return tuple(Reader(f[k][1:], float(f[k][0])) for k in ('current', 'reader'))


def train_only(source, actions):
    """The diagnostic fits receive the sealed B1 training labels in C9 order."""
    meta = json.loads((source/'done.json').read_bytes())
    require(digest(source/'done.json') == MARGIN and
            digest(source/'audit.npz') == meta['audit'], 'training-only audit')
    with np.load(source/'audit.npz', allow_pickle=False) as f:
        y = f['y']
    require(y.shape == (TRAIN, 34) and (y == 0).sum() == 7036 and (y == 1).sum() == 481
            and (y[(actions[:TRAIN] == 0).all(-1)] == -1).all(), 'training eligibility')
    return y


def shifts(assignments):
    by_group = defaultdict(list)
    for i, key in enumerate(KEYS[TRAIN:]):
        by_group[assignments[key][0]].append(i)
    require(len(by_group) == 30 and all(len(v) == 3 for v in by_group.values()), 'dev groups')
    a = np.array(list(by_group.values()))
    result = np.empty((2, 90), dtype=int)
    for j in range(2):
        result[j, a] = np.roll(a, j+1, 1)
    require(np.all(result[0, result[1]] == np.arange(90)) and not np.any(result[0] == result[1]),
            'cyclic assignments')
    return result


def partial(data, columns):
    """B1 seven features. The same 132 old pixels for every new writer."""
    v = response(data, columns.ravel())
    return v.reshape(3, -1, 34, 7).sum(1).transpose(1, 0, 2).reshape(34, 21)


def logit(reader, now, obs):
    s = reader.logit(np.c_[now, obs])
    require(s.shape == (34,) and np.isfinite(s).all(), 'readout')
    return s


def parts(data, grid, reader):
    changed = grid[:, -1] != fixed()[:, -1]
    new = response(data, grid[:, -1])
    old = response(data, fixed()[:, -1])
    def calculate(x, keep):
        points = x*keep[:, None, None]
        counts = (points != 0.).any(2).sum(0)
        effect = points.reshape(3, 4, 34, 7).sum(1).transpose(1, 0, 2).reshape(34, 21)
        return counts, effect @ reader.beta[-21:]
    coef = np.repeat(reader.beta[-21:].reshape(3, 7), 4, axis=0)
    by_slot = np.einsum('sac,sc->sa', new-old, coef)
    return (*calculate(new, changed), *calculate(old, changed), *calculate(new, ~changed),
            np.full(34, int(changed.sum())), *by_slot)


def replay(reader, now, plans, donors, get):
    """The own, foreign-list, foreign-depth and both-foreign cells."""
    n = len(now)
    output = defaultdict(list)
    contributions = {}
    for tag in (1, 2):
        for name in plans:
            for role in ('d', 'b'):
                output[f'{role}{tag}__'+name] = [None]*n
    for i in range(n):
        data = get(i)
        fixed_obs = partial(data, fixed()[:, :-1])
        output['remove'].append(logit(reader, now[i], fixed_obs))
        for name, v in plans.items():
            obs = collect(data, v[i])
            if not name.startswith('K_'):
                delta = partial(data, v[i, :, -1:])
                require(np.array_equal(obs, fixed_obs+delta), '132 plus 12')
                active = (delta != 0).any(1)
                effect = delta @ reader.beta[-21:]
                stats = contributions.setdefault(name, [])
                stats.append(np.stack((active, effect, *parts(data, v[i], reader)), -1))
            output[name].append(logit(reader, now[i], obs))
            for tag, perm in enumerate(donors, 1):
                # Open each donor once. Recompute the other recipients with their own current row.
                j = perm[i]
                require(np.array_equal(now[j], now[i]), 'receiver mismatch')
                wrong = collect(data, v[j])
                output[f's{tag}__'+name].append(logit(reader, now[i], wrong))
                rev = 3-tag
                output[f'd{rev}__'+name][j] = logit(reader, now[j], wrong)
                output[f'b{rev}__'+name][j] = logit(reader, now[j], obs)
    a = {k: np.stack(v) for k, v in output.items()}
    for name in plans:
        for tag, perm in enumerate(donors, 1):
            require(np.array_equal(a[f'b{tag}__'+name], a[name][perm]), 'crossed donor')
    return a, {k: np.stack(v) for k, v in contributions.items()}


def main(out, root, prep, source, votes, writer, pin, legacy, geometry_dirs):
    last, model = readers(source)
    info = json.loads((source/'done.json').read_bytes())
    banks = writers(writer, pin, info['parts'])
    k_pin = registered(legacy, 'K', 'cx27write3')
    previous = frozen(legacy, info['parts'])
    plans = {name: v[TRAIN:] for name, v in banks.items()}
    for name, v in previous.items():
        if name.endswith('_one'):
            k = 'K_'+name[:-4]
            plans[k] = np.stack([validate(t.reshape(12, 12)) for t in v])
    require(len(plans) == 31, 'counterfactual plan families')
    pins = archive(votes, VOTES)
    geo = geometry(prep, geometry_dirs)
    require(info['geometry'] == [digest(p/'done.json') for p in geometry_dirs], 'C9 pins')
    now = current(geo)
    roster = routes(root, json.loads((prep/'private.json').read_bytes()))
    donors = shifts(roster)
    require(np.all(geo['actions'][TRAIN:][donors] == geo['actions'][TRAIN:]), 'aligned actions')

    def get(i):
        data = read_votes(votes, KEYS[TRAIN+i], pins)
        require(np.array_equal(data['actions'], geo['actions'][TRAIN+i]), 'B0 action order')
        return data

    scores, detail = replay(model, now[TRAIN:], plans, donors, get)
    scores['current'] = last.logit(now[TRAIN:])
    require(np.all(scores['current'][donors] == scores['current']), 'terminal drift')
    y = train_only(source, geo['actions'])
    audit = {}
    for name, v in banks.items():
        estimate, audit[name] = fit_address(v, now, geo['actions'], y)
        scores['address__'+name] = estimate[TRAIN:]
    error = np.max(abs(scores['address__fixed']-scores['current']))
    require(error <= 1e-6,
            'zero address regression')
    for k, x in scores.items():
        require(x.shape == (90, 34) and np.isfinite(x).all() and x.dtype == np.float64, k)
    with (out/'predictions.npz').open('xb') as f:
        np.savez(f, **scores)
    with (out/'details.npz').open('xb') as f:
        np.savez(f, donors=donors, **detail)
    dump(out/'done.json', dict(source=pin, k=k_pin, margin=MARGIN, votes=VOTES, ref_error=float(error),
                               scores=digest(out/'predictions.npz'), evidence=digest(out/'details.npz'),
                               methods=sorted(scores), address=dump(out/'address.json', audit)))


if __name__ == '__main__':
    out, root, prep, source, votes, writer, pin, legacy, *dirs = sys.argv[1:]
    main(Path(out), Path(root), Path(prep), Path(source), Path(votes), Path(writer), pin,
         Path(legacy), list(map(Path, dirs)))
