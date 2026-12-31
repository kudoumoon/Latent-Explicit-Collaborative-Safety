"""M31. OUT TRAIN OWNER MODEL BASE. Factorized versus joint likelihood."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp, softmax

from . import event_score as ev, factor_fit as ff
from .leverage import check, digest, seal, pinned, load, OWNER
from .fullsensor_owners import MODEL


def split(raw, mask):
    """Additive log score on positives. Competition depends on the normalizer."""
    check(mask.shape == raw.shape and np.isfinite(raw).all()
          and mask.any(-1).all() and (raw[..., 0] == 0).all(), 'raw shape')
    owner = mask[..., 1:4].any(-1)
    either = owner | mask[..., 4:].any(-1)
    check(not (owner & mask[..., 4:].any(-1)).any() and (either == ~mask[..., 0]).all(),
          'ambiguous owner')
    local = np.where(owner[..., None], raw[..., 1:4], raw[..., 4:])
    local_z = np.logaddexp(0., logsumexp(local, axis=-1))
    full_z = logsumexp(raw, axis=-1)
    correct = logsumexp(np.where(mask, raw, -np.inf), axis=-1)
    return {'within': local_z-correct, 'competition': full_z-local_z, 'total': full_z-correct}


def separate(base, y):
    valid = ev.compatible(y['first_penetration'], y['first_penetration_s'],
                          dict(danger=y['y'], fixed=y['fixed_block'], active=y['active_block']))
    results = {}
    fold = y['fold']
    for name in ff.fit.ARMS:
        raw = base[name+'_raw']
        values = split(raw, valid)
        check(np.allclose(values['total'], -np.log((base[name]*valid).sum(-1)), atol=1.e-12,
                          rtol=0), 'score reconstruction')
        records = {}
        for source, target in [('fixed', 'static'), ('active', 'active')]:
            pos = y['first_penetration'] == target
            for key, group in [('all', fold >= 0), ('remote', ~y['linked']),
                               *((str(k), fold == k) for k in range(4))]:
                mask = pos & group[:, None]
                check(mask.any(), 'empty source split')
                records[source+'_'+key] = {k: float(v[mask].mean()) for k, v in values.items()}
        results[name] = records
    return results


def audits(train, owner, methods):
    valid = ev.compatible(owner['first_penetration'], owner['first_penetration_s'],
                          dict(danger=owner['y'], fixed=owner['fixed_block'],
                               active=owner['active_block']))
    block = owner['component']
    scores = {}
    for key in methods:
        prob = train[key]
        check(np.array_equal(prob, ff.combined(train[key+'_conditional'], key.split('_')[0])),
              'conditional reconstruction')
        scores[key] = -np.log((prob*valid).sum(-1))
    deltas = {}
    for order in ff.ORDERS:
        def s(name):
            return scores[order+'_'+name]
        identity = np.abs(s('gh')+s('hg')-s('gg')-s('hh'))
        changes = {}
        for key in ff.ROUTES:
            if key == 'gh':
                continue
            diff = s('gh')-s(key)
            means = np.asarray([diff[block == c].mean() for c in sorted(set(block))])
            sums = np.asarray([diff[block != c].mean() for c in sorted(set(block))])
            changes[key] = dict(better=int((means < 0).sum()), worse=int((means > 0).sum()),
                                mean=float(diff.mean()), component_mean=float(means.mean()),
                                omit_low=float(sums.min()), omit_high=float(sums.max()))
        deltas[order] = dict(max_route_identity_error=float(identity.max()), gh_minus=changes)
    return deltas


def main(out, train, owner, model, baseline):
    pin = pinned(out, train)
    meta = json.loads((train/'done.json').read_bytes())
    methods = [d+'_'+r for d in ff.ORDERS for r in ff.ROUTES]
    check(meta['owner'] == OWNER and meta['features'] == ff.FEATURES
          and meta['baseline'] == ff.BASE and meta['methods'] == methods
          and meta['script'] == digest(Path(ff.__file__)), 'factorized fit')
    with load(out, train, pin) as learned, load(out, owner, OWNER) as y, \
            load(out, model, MODEL) as m, load(out, baseline, ff.BASE) as base:
        check(all(np.array_equal(learned[k], base[k]) for k in ('ids', 'fold', 'group', 'action')),
              'paired inputs')
        for route, original in [('joint_gg', 'geometry'), ('joint_hh', 'hy')]:
            check(np.array_equal(learned[route], base[original]), 'fixed baseline predictions')
        cases = {k: learned[k] for k in learned.files}
        metrics = ev.evaluate(cases, y, m, methods)
        checks = audits(cases, y, methods)
        competition = separate(base, y)
    seal(out, script=digest(Path(__file__)), scoring=digest(Path(ev.__file__)), train=pin,
         owner=OWNER, model=MODEL, baseline=ff.BASE, converged=meta['converged'], methods=methods,
         competition=competition, checks=checks, **metrics,
         scope='Within-source versus normalization penalties on first events only. '
               'One development roster, no new evaluation split, no movement executed.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
