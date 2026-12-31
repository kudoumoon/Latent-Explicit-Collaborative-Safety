"""M17. F3 CPU scoring with explicit missing predictions. OUT FIT SCORE OLD_SCORE PAIRS."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import SHAPE, SIZE, check, digest
from . import rigid_score as rs, witness_score
from .curve_fit import pinned
from .density_score import OLD_SCORE

SCORE = '89e9a45da8f16ba0b72cd4c5644d01f22e762b0bdaaa17d06b44a549d69cf491'
CONTROLS = ('m16c', 'm16c_point', 'm16a', 'm15d')
READS = ('risk', 'only', 'removed', 'empty')
PAIRED = ('miss', 'active_miss', 'original_miss', 'false_free', 'false_contact',
          'original_false_free', 'active_decisive', 'original_decisive', 'swap_both',
          'alt_both', 'mixed_exact', 'original_exact', 'mixed_decisive')


def archived(z, law, mode, *, arm='hy'):
    rows = {}
    for key in READS:
        p = z[f'{law}_{arm}_{mode}_{key}']
        check(p.shape == (len(rs.SEEDS), *SHAPE) and ((p >= 0.) & (p <= 1.)).all(),
              'archived forecast')
        rows[key] = (p.mean(0) >= .5).astype(np.int8)
    return rows


def inputs(out, fit, score, old_score, pairs):
    paths = dict(fit=fit, score=score, old_score=old_score, pairs=pairs)
    pins = {k: pinned(out, d) for k, d in paths.items()}
    check(pins['score'] == SCORE and pins['old_score'] == OLD_SCORE and pins['pairs'] == rs.PAIRS,
          'M16c, M16a or M15d version')
    meta = {k: json.loads((d/'done.json').read_bytes()) for k, d in paths.items()}
    train, ref = meta['fit'], meta['score']
    names = train['methods']
    check(train['public'] == witness_score.PUBLIC and train['density'] == ref['train']
          and ref['train'] != meta['old_score']['train']
          and all(ref[k] == meta['old_score'][k] for k in
                  ('claims', 'static', 'pairs', 'script', 'seeds', 'threshold', 'components'))
          and isinstance(names, list) and names and len(names) == len(set(names))
          and all(isinstance(k, str) and k and k not in CONTROLS for k in names),
          'surface editions')
    check(all(digest(d/'cases.npz') == meta[k]['files']['cases.npz'] for k, d in paths.items()),
          'case hashes')
    with np.load(score/'cases.npz') as z, np.load(old_score/'cases.npz') as old, \
            np.load(pairs/'cases.npz') as p:
        panel = {k: z[k] for k in (*rs.ROSTER, 'local', 'stable')}
        check(all(np.array_equal(v, old[k]) for k, v in panel.items())
              and all(np.array_equal(panel[k], p[k]) for k in (*rs.ROSTER, 'stable')),
              'unmatched panels')
        controls = {law: dict(m16c=archived(z, law, 'rigid'), m16c_point=archived(z, law, 'point'),
                              m16a=archived(old, law, 'rigid'), m15d=archived(p, law, 'repeat')) for law in rs.LAWS}
    code = panel['code']
    check(code.shape == SHAPE and panel['local'].shape == (*SHAPE, SIZE)
          and np.array_equal(code % 2, (code[::3] % 2).repeat(3, 0))
          and all(np.array_equal(panel[k], panel[k][::3].repeat(3)) for k in ('component', 'fold'))
          and panel['stable'].shape == (len(rs.SEEDS), *SHAPE), 'history alignment')
    return pins, names, panel, controls, ref


def intervene(hit, available, local, fixed):
    """On an unavailable history the only certain positive is the frozen fixed alarm."""
    check(hit.shape == local.shape and hit.dtype == bool and available.dtype == bool
          and available.shape == (len(hit),) and not hit[~available].any(), 'surface coverage')
    active = dict(risk=hit.any(-1), only=(hit & (local == 1)).any(-1),
                  removed=(hit & (local != 1)).any(-1), empty=np.zeros(hit.shape[:2], bool))
    return {k: np.where(fixed | alarm, 1, np.where(available[:, None], 0, -1)).astype(np.int8)
            for k, alarm in active.items()}


def measurements(panel, rows, law):
    """Unit records contain history, observed flag, and the event being counted."""
    code, contact = panel['code'], panel['contact']
    use = (code % 2 == 0) if law == 'activity' else np.ones_like(contact)
    risk, only, removed = (rows[k] for k in ('risk', 'only', 'removed'))
    seen, alarm = risk >= 0, risk == 1
    decisive = alarm & (only == 1) & (removed == 0)
    active, legal = code == 2, code == 0
    danger = (code > 0) & use
    original = np.arange(code.shape[1]) == 0
    values = {}

    def event(key, mask, flag):
        values[key] = np.where(mask)[0], seen[mask], flag[mask]

    for prefix, mask in [('', danger), ('active_', active), ('original_', original & danger)]:
        event(prefix+'miss', mask, ~alarm)
    for name, mask in [('free', legal & ~contact), ('contact', contact), ('legal', legal)]:
        event('false_'+name, mask, alarm)
        event('original_false_'+name, original & mask, alarm)
    event('active_decisive', active, decisive)
    event('original_decisive', original & active, decisive)
    for key in ('only', 'removed', 'empty'):
        event('active_'+key+'_alarm', active, rows[key] == 1)
    if law == 'stable':
        event('fixed_miss', code == 1, ~alarm)
        event('dual_miss', code == 3, ~alarm)

    for name in ('swap', 'alt'):
        i, a, j, b = panel[name].T
        eligible = use[i, a] & use[j, b]
        valid = seen[i, a] & seen[j, b]
        both = alarm[i, a] & ~alarm[j, b]
        values[name+'_both'] = i[eligible], valid[eligible], both[eligible]
        if name == 'swap':
            values['swap_decisive'] = i, valid, both & decisive[i, a]
            values['original_swap_both'] = i[a == 0], valid[a == 0], both[a == 0]

    def group(x):
        return x.reshape(-1, 3, code.shape[1])

    mixed = group(danger).any(1) & group(legal).any(1)
    valid = group(seen).all(1)
    exact = group(alarm == danger).all(1)
    explained = exact & group(~danger | decisive).all(1)
    for name, mask in [('triple', group(use).all(1)), ('mixed', mixed),
                       ('original', mixed & original)]:
        h = 3*np.where(mask)[0]
        values[name+'_exact'] = h, valid[mask], exact[mask]
        if name != 'triple':
            values[name+'_exact_decisive' if name == 'original' else 'mixed_decisive'] = (
                h, valid[mask], explained[mask])
    return values


def summarize(values, denominators):
    result, missing = {}, {}
    for k, (h, valid, event) in values.items():
        check(denominators.setdefault(k, len(h)) == len(h), 'different denominators')
        result[k] = int((event & valid).sum())
        missing[k] = int((~valid).sum())
    return dict(**result, missing=missing)


def paired(values, baseline):
    """Missing new predictions do not count as quiet, an error, or a repaired unit."""
    changes = {}
    for k in PAIRED:
        h, valid, current = values[k]
        old_h, known, previous = baseline[k]
        check(np.array_equal(h, old_h) and known.all(), 'different control units')
        better, worse = current & ~previous, ~current & previous
        if k.endswith('miss') or 'false_' in k:
            better, worse = worse, better
        changes[k] = [int((flag & valid).sum()) for flag in (better, worse)]
    return changes


def main(out, fit, score, old_score, pairs):
    pins, names, panel, controls, ref = inputs(out, fit, score, old_score, pairs)
    cases = dict(panel)
    counts, methods, baseline, changes = ({law: {} for law in rs.LAWS} for _ in range(4))
    fixed = panel['stable'].mean(0) >= .5

    def record(law, name, rows, dest):
        cases.update({f'{law}_{name}_{k}': v for k, v in rows.items()})
        values = measurements(panel, rows, law)
        dest[name] = summarize(values, counts[law])
        return values

    for law in rs.LAWS:
        originals = {k: record(law, k, v, baseline[law]) for k, v in controls[law].items()}
        for name, mode in [('m16c', 'rigid'), ('m16c_point', 'point')]:
            expected = ref['methods'][law]['hy'][mode]['mean']['micro']
            check(all(baseline[law][name][k] == v for k, v in expected.items()
                      if k in baseline[law][name]), 'control alarm replay')
        with np.load(fit/'cases.npz') as data:
            for name in names:
                hit, available = data[name+'__hit'], data[name+'__available']
                cases[name+'__available'] = available
                rows = intervene(hit, available, panel['local'], fixed if law == 'stable' else False)
                values = record(law, name, rows, methods[law])
                changes[law][name] = {k: paired(values, v) for k, v in originals.items()}
                print(law, name, methods[law][name], flush=True)
    check(all([counts[l][k] for k in ('triple_exact', 'mixed_exact', 'original_exact',
                                       'swap_both', 'active_miss', 'false_free', 'false_contact')]
              == [n, 45, 13, 90, 54, 977, 4] for l, n in [('stable', 442), ('activity', 345)]),
          'F3 reference denominators')
    files = {'cases.npz': rs.cs.ws.signature_targets.save(out, 'cases.npz', **cases)}
    result = dict(**pins, pin=ref['pin'], order=ref['order'], script=digest(Path(__file__)),
                  files=files, methods=methods, controls=baseline, denominators=counts,
                  paired=changes, unavailable_histories={n: np.flatnonzero(~cases[n+'__available']).tolist()
                                                        for n in names},
                  scope='F3 development replay. No execution. Only done.json is public.',
                  scoring='Surface activity means any hit. Stable adds the mean fixed alarm by OR. '
                  'Activity metrics exclude fixed-positive candidates and pairs. M16c and M16a '
                  'use archived HY rigid, m16c_point HY point and M15d HY repeat. Controls '
                  'average their original '
                  'per-seed probabilities before thresholding at .5. States -1, 0, 1 denote '
                  'unavailable, quiet and alarm. Missing counts stay in denominators but enter '
                  'neither correct nor error counts. A fixed alarm remains certain. Triple exact '
                  'requires all three histories correct at the same action. Mixed restricts to '
                  'truth changes, original exact to mixed dispatch 0. Decisive requires full and '
                  'only certified sites alarming with those removed quiet. Mixed decisive requires '
                  'exact decisions and every dangerous endpoint decisive. Paired [gain, loss] '
                  'counts observed matched units versus each control.')
    with (out/'done.json').open('x') as fp:
        json.dump(result, fp, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
