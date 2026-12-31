"""M36. Freeze scoped replies before outcome scoring.

OUT PLAN RETURN OLD LEVERAGE MODEL FIT DENSITY DATA OWNER
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from . import reply_guard as guard, reply_update as ru
from .leverage import check, digest, pinned, load, seal, SEEDS, ARMS, OWNER
from .signature_targets import save

READ = '5fbf40d64cab4c6721d36ca3c236b986e38ecc7d09a163f7e0c2ccd7381db06c'
rp = ru.ra.rp
sh = rp.sh


def at_clock(now, path, motion, normal, time):
    """One axis distance per queried time. Mirror the historical displacement."""
    d = 2.*now[:, None]-path-motion[:, None]*time[..., None]
    z = (d*normal[:, None]).sum(-1)
    axis = np.clip(z, -.3, .3)
    return np.linalg.norm(d-axis[..., None]*normal[:, None], axis=-1)-sh.RADIUS


def local_scope(rows, path, x):
    _, h, a, site, _, tick, _ = rows.T
    check(np.isin(tick, [-1, 0, 1, 2]).all(), 'unrecognized interval')
    time = (48.-rp.TIMES[tick.clip(min=0)])/24.
    y, u = np.divmod(site, 52)
    uv = np.column_stack([u*12+6, y*12+6, np.ones(len(y))])
    inv = np.linalg.inv(x['k'][h].astype(float))
    here = (inv @ uv[..., None]).squeeze(-1)*x['z'][h, 48, y, u, None]
    normal = np.stack([np.cross(*sh.motion_basis(cmd).T) for cmd in x['action'][h]])
    check(np.allclose(np.linalg.norm(normal, axis=-1), 1.), 'unit axis')
    gap = at_clock(here, path, x['action'][h, a].astype(float), normal, time)
    check(np.isfinite(gap).all(), 'gap')
    return gap, (tick[:, None] >= 0) & (gap < -.001)


def masks(inside):
    n = inside.sum(1, keepdims=True)
    all_times = np.ones_like(inside)
    k = np.arange(3)[None]
    return dict(sync=inside, roll1=np.roll(inside, 1, 1), roll2=np.roll(inside, 2, 1),
                latest=k >= 3-n, last=all_times & (k == 2), unanimous=all_times,
                reverse=inside, coarse=inside)


def challenge(used, replies):
    """As soon as a required measurement is not contradictory, this interval stays."""
    check(used.dtype == bool and used.shape == replies.shape and used.shape[1] == 3
          and np.isin(replies, np.arange(5)).all(), 'reply contract')
    full = used.any(1) & ((replies == 4) | ~used).all(1)
    alive = used.any(1)
    paid = np.zeros_like(used)
    for j in range(3):
        paid[:, j] = alive & used[:, j]
        indexes = np.flatnonzero(paid[:, j])
        alive[indexes] &= replies[indexes, j] == 4
    check(np.array_equal(full, alive), 'sequential reply')
    return full, paid


def remove_sites(rows, challenged):
    """Call only on one arm, history and candidate at a time."""
    check(len(rows) and len(np.unique(rows[:, :3], axis=0)) == 1 and
          len(rows) == len(challenged), 'candidate scope')
    return np.asarray([site for site in np.unique(rows[:, 3])
                       if challenged[rows[:, 3] == site].all()], dtype=int)


def spend(address, rows, used):
    pixels = address[used].reshape(-1, 4)
    act = np.repeat(np.broadcast_to(rows[:, 2:3], used.shape)[used], 4)
    valid = pixels[:, 0] >= 0
    fresh = valid & ((pixels[:, 2] % 12 != 6) | (pixels[:, 3] % 12 != 6))
    unique = np.unique(pixels[fresh], axis=0)
    within = np.unique(np.column_stack([act[fresh], pixels[fresh]]), axis=0)
    return [int(used.sum()), int(valid.sum()), int(fresh.sum()), len(within), len(unique)]


def action_groups(rows, challenges, inside):
    # Same history, centre, interval and motion path. No grouping by label.
    keys = rows[:, [1, 3, 5, 6]]
    buckets = {}
    for r, key in enumerate(keys):
        buckets.setdefault(tuple(key), []).append(r)
    multi = [np.asarray(ix) for ix in buckets.values() if len(np.unique(rows[ix, 2])) > 1]
    def varying(a):
        return sum(int(np.any(a[ix] != a[ix[0]])) for ix in multi)
    return dict(distinct=len(buckets), reused=len(multi), time_changes=varying(inside),
                challenged_changes=varying(challenges))


def reaggregate(arm, rows, z, model, frozen, old, density, versions, *, other_clocks=frozenset()):
    ids = model['ids']
    hit = z[arm+'_6801_hit'][ids].copy()
    address = model[arm+'_rows'][:, :3].astype(int)
    hit[np.searchsorted(ids, address[:, 0]), address[:, 1], address[:, 2]] = (
        model[arm+'_support'].astype(bool))
    x = np.stack([z[f'source_{s}'][ids] for s in SEEDS], 1)
    meta = json.loads((density/'done.json').read_bytes())
    law = np.array([sh.read_law(density, meta, f'{arm}_{s}', z['fold']) for s in SEEDS])
    w, b = law.transpose(1, 2, 0)[:, ids]
    check((w >= 0).all() and (x >= 0).all(), 'nonmonotone branch')
    face, fixed, base = (frozen[arm+'_'+s] for s in ('face', 'fixed', 'base'))
    eligible = old[arm+'_eligible']
    check(np.array_equal(np.unique(rows[:, 1:3], axis=0),
                         np.column_stack([ids[np.nonzero(eligible)[0]], np.nonzero(eligible)[1]])),
          'query eligibility')
    risk = {name: base.copy() for name in versions}
    for i, a in zip(*np.nonzero(eligible), strict=True):
        selected = (rows[:, 1] == ids[i]) & (rows[:, 2] == a)
        chosen = rows[selected]
        check(hit[i, a, chosen[:, 3]].all(), 'support was not present')
        for name, version in versions.items():
            present = hit[i, a].copy()
            present[remove_sites(chosen, version[selected])] = False
            peak = (x[i]*present).max(-1)
            point = expit(peak*w[i]+b[i]).mean()
            risk[name][i, a] = fixed[i, a]+(1.-fixed[i, a])*point
    alarms = {k: (v >= .5) | face for k, v in risk.items()}
    check(np.allclose(risk['any'], old[arm+'_risk'][0, 0], atol=1.e-12, rtol=0.) and
          np.array_equal(alarms['any'], old[arm+'_alarm'][0, 0]), 'M29 replay')
    start = old[arm+'_base']
    check(np.array_equal(start, model[arm]) and all((a <= start).all() for a in alarms.values()),
          'new alert')
    for name, value in risk.items():
        which = dict(reverse=1, coarse=2).get(name, 0)
        # A different time grid may challenge a different subset of the four points.
        lower = frozen[arm+'_lo4'] if name in other_clocks else old[arm+'_risk'][which, 0]
        check((value >= lower-1.e-12).all()
              and (value <= base+1.e-12).all() and
              (np.abs(value[value != base]-.5) > 1.e-6).all(), 'outside scope or unstable')
    mixed = old[arm+'_support'][0, 0, ..., 2].astype(bool)
    alarms['m29c'] = alarms['any'] | (start & mixed)
    return risk, alarms


def proposal(index, rows, inside, address, states, z, model, frozen, old, density):
    arm = ARMS[index]
    take = rows[:, 0] == index
    block = rows[take]
    views = masks(inside[take])
    versions = dict(any=(states[0, take] == 4).any(1))
    evidence = {}
    for key, used in views.items():
        m = dict(reverse=1, coarse=2).get(key, 0)
        challenged, paid = challenge(used, states[m, take])
        versions[key] = challenged
        evidence[key] = dict(eager=spend(address[m, take], block, used),
                             lazy=spend(address[m, take], block, paid),
                             challenged=int(challenged.sum()),
                             excluded_agreement=int((challenged &
                                 ((states[m, take] == 3) & ~used).any(1)).sum()))
    count = inside[take].sum(1)
    for mode in ['roll1', 'roll2', 'latest']:
        check(np.array_equal(views[mode].sum(1), count) and
              ((versions[mode] == versions['sync']) | ((count > 0) & (count < 3))).all(),
              'matched mask')
    risk, alarms = reaggregate(arm, block, z, model, frozen, old, density, versions)
    high = versions['sync']
    records = dict(cost=evidence, hits=np.bincount(count, minlength=4).tolist(),
                   middle=int(inside[take, 1].sum()),
                   endpoints_only=int(((count > 0) & ~inside[take, 1]).sum()),
                   overlap=action_groups(block, high, inside[take]))
    payload = {arm+'_risk_'+k: v for k, v in risk.items()}
    payload.update({arm+'_alarm_'+k: v for k, v in alarms.items()})
    payload[arm+'_challenge'] = high
    return payload, records


def assess(arrays, old, owner):
    y, contact, ids = owner['y'], owner['contact'], owner['ids']
    check(np.array_equal(ids, arrays['ids']) and not (y & contact).any(), 'label join')
    labels = dict(danger=y, contact=contact, free=~(y | contact))
    orig = np.broadcast_to(np.arange(34) == 0, y.shape)
    shared = np.logical_and.reduce([old[a+'_eligible'] for a in ARMS])
    parts = dict(original=orig, extended=~orig, common_original=orig & shared,
                 common_extended=~orig & shared)
    results, traces = {}, {}
    for n, arm in enumerate(ARMS):
        base, allow = old[arm+'_base'], old[arm+'_eligible']
        prefix = arm+'_alarm_'
        reports = {k[len(prefix):]: v for k, v in arrays.items() if k.startswith(prefix)}
        results[arm] = {part: guard.panel(ids, owner['component'], labels, cohort, base,
                                          allow, reports) for part, cohort in parts.items()}
        take = arrays['rows'][:, 0] == n
        rows = arrays['rows'][take]
        trace = []
        for i, a in zip(*np.nonzero(base & ~reports['any']), strict=True):
            where = (rows[:, 1] == ids[i]) & (rows[:, 2] == a)
            entries = [dict(site=int(r[3]), interval=int(r[5]), path=int(r[6]),
                            inside=in_time.tolist(), mm=(1000.*g).tolist(), state=s.tolist(),
                            challenged=bool(reject))
                       for r, in_time, g, s, reject in zip(
                           rows[where], arrays['inside'][take][where], arrays['gap'][take][where],
                           old['states'][0, take][where], arrays[arm+'_challenge'][where], strict=True)]
            trace.append(dict(history=int(ids[i]), action=int(a), danger=bool(y[i, a]),
                              contact=bool(contact[i, a]), prior=float(arrays[arm+'_before'][i, a]),
                              sync=float(arrays[arm+'_risk_sync'][i, a]), records=entries))
        traces[arm] = trace
    return results, traces


def main(out, plan, read, update, frozen, model, fit, density, data, owner):
    check(pinned(out, density) == ru.lev.pl.ch.tr.PINS['density'], 'calibration')
    with load(out, plan, ru.PLAN) as pr, load(out, read, READ) as d, \
            load(out, update, guard.UPDATE) as u, load(out, frozen, rp.L) as f, \
            load(out, model, ru.lev.fs.PINS['model']) as prior, \
            load(out, fit, ru.lev.fs.PINS['fit']) as z:
        ids, rows, path, q = (pr[k] for k in ['ids', 'rows', 'xyz', 'query'])
        check(all(np.array_equal(ids, rec['ids']) for rec in (u, f, prior)) and
              np.array_equal(rows, u['rows']) and len(rows) == 415 and (rows[:, 5] == 2).all(),
              'sealed rows')
        depth = d['depth']
        states = np.stack([ru.responses(r, path[..., 2]) for r in depth])
        check(np.array_equal(states, u['states']), 'state replay')
        x = rp.reader._public(data, ids)
        check(np.array_equal(rp.addresses(rows, path, x), q), 'addresses')
        gap, inside = local_scope(rows, path, x)
        arrays = dict(ids=ids, rows=rows, gap=gap, inside=inside)
        summaries = {}
        for i, arm in enumerate(ARMS):
            payload, summaries[arm] = proposal(i, rows, inside, q, states, z, prior, f, u, density)
            arrays.update(payload)
            arrays[arm+'_before'] = f[arm+'_base']
        verified = save(out, 'cases.npz', **arrays)
        with load(out, owner, OWNER) as target:
            results, traces = assess(arrays, u, target)
    seal(out, script=digest(Path(__file__)), files={'cases.npz': verified}, plan=ru.PLAN,
         update=guard.UPDATE, read=READ, owner=OWNER, frozen=rp.L, model=ru.lev.fs.PINS['model'],
         fit=ru.lev.fs.PINS['fit'], density=ru.lev.pl.ch.tr.PINS['density'], summary=summaries,
         results=results, traces=traces, costs=['stamps', 'valid_addresses', 'new', 'per_action',
         'per_history'], scope='M29 replies. Only logical queries; no new actions or permissions.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
