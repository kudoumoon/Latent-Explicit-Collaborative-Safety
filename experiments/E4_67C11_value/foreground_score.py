"""C11-B4. Offline localization and same-address physical opportunity checks."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from .intake import digest, dump, fingerprint
from .panels import registration, evaluation, check, b2, AUDIT, VALUE, SOURCE
from .ray_extract import PINS, CAL, _npz
from .physical_value import fixed, validate
from .loc_metrics import _select, summarize
from .unique import foreground
from .vote_audit import archive, read_votes, decode
from .value_predict import VOTES, MODES, SEEDS
from .motion_votes import COUNT

B3 = 'f7c827ee03a9ec583e0311990b9fd27a5c1bb21e915c10eaa5dc2bd442fb61cd'


def read_blind(writer, pin, train):
    info = check(writer, pin)
    parent = check(train, B3)
    require(parent['prep'] == info['inputs']['prep1'] == PINS['prep1']
            and parent['votes'] == VOTES and info['source'] == B3 and info['inputs'] == PINS
            and info['steps'] == 5 and info['seeds'] == list(SEEDS)
            and digest(writer/'lease.json') == info['lease'], 'B4 provenance')
    trained = {f'{m}_{s}' for m in MODES for s in SEEDS}
    require(set(info['weights']) == trained, 'training coverage')
    for k, rec in info['weights'].items():
        require(digest(writer/(k+'.json')) == rec['log']
                and digest(writer/(k+'.pt')) == rec['params'], 'weights')
    names = trained | {f'replace_{seed}' for seed in SEEDS}
    plans = _npz(writer/'plans.npz', info['plans'], names)
    scores = _npz(writer/'dev.npz', info['dev'], names)
    for k, a in scores.items():
        require(a.shape == (90, COUNT) and np.isfinite(a).all() and a.dtype == np.float64
                and plans[k].shape == (321, 144)
                and np.array_equal(_select(a)[1], plans[k][231:]), 'frozen plan')
        for row in plans[k]:
            validate(row.reshape(12, 12))
    grid = np.zeros(COUNT)
    grid[fixed().ravel()] = 1.
    y = _npz(train/'labels.npz', parent['labels'], ('foreground', 'eligible'))['foreground']
    for k, v in (('fixed', grid), ('prior', y.mean(0))):
        scores[k] = np.broadcast_to(v, (90, COUNT))
    return scores


def offline(source, views, groups):
    depth = np.empty((90, COUNT))
    registration_keys = []
    for j, (r, _, v) in enumerate(views):
        z = _npz(source/'offline'/r['name'], r['offline'], (*CAL, 'depth'))
        depth[j] = z.pop('depth')
        registration_keys.append((r['last'], fingerprint(dict(**z, actions=v['actions']))))
    mask = np.empty_like(depth, dtype=bool)
    ok = np.empty_like(mask)
    for g in groups:
        require(len({registration_keys[i] for i in g}) == 1, 'offline alignment')
        mask[g], ok[g] = foreground(depth[g])
    return mask, ok, depth > 0.


def evidence(hit, confirmed, mask, idx):
    """Offline masks. W and hit must belong to the exact same point."""
    return np.stack([v[:, idx].any(1) for v in (hit, confirmed, hit & mask, confirmed & mask)], -1)


def physical(views, plans, votes, valid, mask):
    pins = archive(votes, VOTES)
    out = {k: [] for k in [*plans, 'all']}
    for i, (_, _, v) in enumerate(views):
        record = read_votes(votes, f'{231+i:03d}', pins)
        require(np.array_equal(record['valid'], valid[i])
                and np.array_equal(record['actions'], v['actions']), 'B0 seal')
        bank = decode(record, slice(None))
        require(not (bank['supported'] & ~bank['hit']).any(), 'support')
        hit, confirmed = (bank[k].any(-1) for k in ('hit', 'supported'))
        # Each bit of supported already intersects the two sweeps at the same velocity.
        all_rows = evidence(hit, confirmed, mask[i], slice(None))
        out['all'].append(all_rows)
        for k, plan in plans.items():
            seen = evidence(hit, confirmed, mask[i], plan[i])
            require(not (seen & ~all_rows).any(), 'subset')
            out[k].append(seen)
    return {k: np.stack(v) for k, v in out.items()}


def compare(x, seen, scenes):
    ref = seen['all']
    rows = {}
    for k, s in seen.items():
        rows[k] = {key: dict(n=int(m.sum()), hit=int((s[..., 0] & m).sum()),
                             supported=int((s[..., 1] & m).sum()),
                             w_hit=int((s[..., 2] & m).sum()),
                             w_supported=int((s[..., 3] & m).sum()),
                             w_hit_scenes=len(np.unique(scenes[(s[..., 2] & m).any(1)])),
                             w_full_missed=int((ref[..., 2] & ~s[..., 2] & m).sum()),
                             hit_without_w_hit=int((s[..., 0] & ~s[..., 2] & m).sum()))
                   for key, m in x.items()}
    return rows


def main(out, writer, pin, train, source, prep, base, votes, values, audit):
    scores = read_blind(writer, pin, train)
    views, g, scenes = registration(prep, base, source)
    plans = {k: _select(s)[1] for k, s in scores.items()}
    for k in ('fixed', 'prior', 'ray_1051', 'ray_2027'):
        require((plans[k][g] == plans[k][g[:, :1]]).all()
                and (scores[k][g] == scores[k][g[:, :1]]).all(), 'shared control')
    mask, ok, valid = offline(source, views, g)
    loc = {}
    for k, s in scores.items():
        r = summarize(s, mask, ok, g, scenes, probabilities=k not in ('fixed', 'prior'))
        selected = np.take_along_axis(mask, plans[k], axis=1)
        r['slots_recovered'] = int(selected.reshape(90, 12, 12).any(-1).sum())
        if k in ('fixed', 'prior', 'ray_1051', 'ray_2027'):
            require(r['top1'] <= 30, 'shared-address bound')
        loc[k] = r
    seen = physical(views, plans, votes, valid, mask)
    current = b2(values, ['current'])['current']
    with (out/'facts.npz').open('xb') as f:
        np.savez_compressed(f, mask=mask, ok=ok, groups=g, scene=scenes, **seen)
    strata = evaluation(audit, views)[0]
    cells = {k: strata == k for k in np.unique(strata)}
    cells['miss'] = cells['BLOCK'] & (current < 0.)
    summary = dict(histories=90, slots_available=int(mask.reshape(90, 12, -1).any(-1).sum()),
                   slots_total=1080, loc=loc, physical=compare(cells, seen, scenes))
    dump(out/'done.json', dict(writer=pin, train=B3, source=SOURCE, current=VALUE,
                               audit=AUDIT, votes=VOTES, facts=digest(out/'facts.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    out, writer, pin, *parents = sys.argv[1:]
    main(Path(out), Path(writer), pin, *map(Path, parents))
