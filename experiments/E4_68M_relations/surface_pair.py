"""M17b. Frozen two-channel alerts. OUT SURFACE SCORE. No action permissions."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import surface_score as sc, signature_targets
from .curve_fit import pinned

SURFACE = '083148d0bb97fe1fff7e421b8303e66b683f078e1d61e31f248516162186cb60'
TRACKERS = ('hy', 'equal', 'geometry', 'shifted')


def combine(first, second):
    """Alarm if either path fires. Keep unresolved physical queries separately."""
    check(first.shape == second.shape and np.isin(first, [0, 1]).all()
          and np.isin(second, [-1, 0, 1]).all(), 'alert states')
    # Bit 0 local, 1 surface warning, 2 unresolved surface. Zero means no alert.
    provenance = (first.astype(np.uint8) | ((second == 1).astype(np.uint8) << 1)
                  | ((second == -1).astype(np.uint8) << 2))
    return ((provenance & 3) != 0).astype(np.int8), provenance


def attribution(data):
    return (data['risk'] == 1) & (data['only'] == 1) & (data['removed'] == 0)


def points(mask):
    return np.argwhere(mask).tolist()


def report(panel, law, local, face, combined, provenance):
    code = panel['code']
    use = (code % 2 == 0) if law == 'activity' else np.ones_like(code, bool)
    active = code == 2
    valid = code == 0
    rescue = (provenance == 2) & use
    single = ((provenance & 3) == 1) & use
    unknown = (provenance & 4) != 0
    check(not ((local['risk'] == 1) & (combined['risk'] != 1)).any(), 'suppression')
    correct = attribution(combined)
    effects = dict(
        new_active=active & rescue, new_decisive=active & rescue & correct,
        new_legal=valid & rescue, new_other=rescue & ~valid & ~active,
        point_active=active & single, point_decisive=active & single & correct,
        point_legal=valid & single,
        unresolved_active=active & unknown, unresolved_alert=active & unknown & single,
        unresolved_legal=valid & unknown, unresolved_false=valid & unknown & single,
        lost_dependence=active & attribution(local) & ~correct,
        gained_dependence=active & ~attribution(local) & correct,
        lost_surface=active & attribution(face) & ~correct,
        preserved_surface=active & attribution(face) & correct)
    return {k: points(v) for k, v in effects.items()}


def inputs(out, surface, score):
    check(pinned(out, surface) == SURFACE and pinned(out, score) == sc.SCORE, 'pins')
    for path in (surface, score):
        meta = json.loads((path/'done.json').read_bytes())
        check(digest(path/'cases.npz') == meta['files']['cases.npz'], 'case digest')
    with np.load(surface/'cases.npz') as z, np.load(score/'cases.npz') as p:
        panel = {k: z[k] for k in (*sc.rs.ROSTER, 'stable', 'local')}
        check(all(np.array_equal(a, p[k]) for k, a in panel.items()), 'alignment')
        old = {law: {m: {k: z[f'{law}_{m}_{k}'] for k in sc.READS}
                     for m in (*TRACKERS, *sc.CONTROLS)} for law in sc.rs.LAWS}
        forecasts = {law: {m: sc.archived(p, law, 'point', arm=m) for m in sc.rs.ARMS}
                     for law in sc.rs.LAWS}
        for law in sc.rs.LAWS:
            check(all(np.array_equal(forecasts[law]['hy'][k], old[law]['m16c_point'][k])
                      for k in sc.READS), 'point replay')
    return panel, old, forecasts


def comparison(panel, x, y, comp):
    """Count paired changes separately in each connected component."""
    result = {}
    for k in ('active_miss', 'mixed_exact', 'mixed_decisive', 'original_exact',
              'original_miss', 'false_free', 'active_decisive', 'swap_both', 'alt_both'):
        h, seen, a = x[k]
        old, known, b = y[k]
        check(np.array_equal(h, old) and seen.all() and known.all(), 'units')
        signs = a.astype(int)-b.astype(int)
        if k in ('active_miss', 'original_miss', 'false_free'):
            signs *= -1
        result[k] = [[int(np.sum((panel['component'][h] == i) & (signs == s)))
                      for i in comp] for s in (1, -1)]
    return result


def main(out, surface, score):
    panel, old, forecasts = inputs(out, surface, score)
    comp = np.unique(panel['component']).tolist()
    cases = {k: v for k, v in panel.items() if k != 'local'}
    summaries, changes, effects, counts, differences = {}, {}, {}, {}, {}
    for law in sc.rs.LAWS:
        summaries[law], changes[law], effects[law], counts[law] = {}, {}, {}, {}
        differences[law] = {}
        def add(name, row):
            units = sc.measurements(panel, row, law)
            summaries[law][name] = sc.summarize(units, counts[law])
            return units
        prior = {k: add(k, old[law][k]) for k in sc.CONTROLS}
        for arm, base in forecasts[law].items():
            ref = add(arm, base)
            for m in TRACKERS:
                tag = arm+'_'+m
                face = old[law][m]
                joined = {}
                for k in sc.READS:
                    joined[k], src = combine(base[k], face[k])
                    cases[f'{law}_{tag}_{k}'] = src
                val = add(tag, joined)
                effects[law][tag] = report(panel, law, base, face, joined,
                                           cases[f'{law}_{tag}_risk'])
                changes[law][tag] = {k: sc.paired(val, r)
                                     for k, r in dict(prior, point=ref).items()}
                differences[law][tag] = comparison(panel, val, ref, comp)
        print(law, summaries[law]['hy_hy'], flush=True)
    files = {'cases.npz': signature_targets.save(out, 'cases.npz', **cases)}
    result = dict(surface=SURFACE, score=sc.SCORE, script=digest(Path(__file__)), files=files,
                  methods=summaries, by_component=differences, components=comp,
                  denominators=counts, changes=changes, effects=effects,
                  scoring='Screening only. Positive if either branch alarms. Provenance bit 0 '
                  'is point, 1 surface, 2 unresolved. Both quiet or unresolved never prove '
                  'clearance. Effects list history and candidate. Changes [gain,loss]. '
                  'First name gives the point variant, second gives the surface variant. '
                  'Stable keeps fixed alerts even if surface fit is unavailable.')
    with (out/'done.json').open('x') as fp:
        json.dump(result, fp, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
