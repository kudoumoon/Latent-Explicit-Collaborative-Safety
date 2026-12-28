"""C25-C. Audit only already paid, same-ray C5 observations. No policy update."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C4_safety.fixtures import F
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C16_value import controlled as d
from wms.safemove import require

POLICIES = ('early', 'late', 'geo', 'C24_H', 'fixed', 'early_center')
STATES = ('UNKNOWN', 'CHECKED_MISS', 'LOCAL_REFUTATION', 'PROVED')
FIELDS = ('old', 'fresh', 'farther', 'nearer', 'within_eps', 'min_pixel', 'proof_pixel')


def classify(old, fresh, past, current):
    """Compare axial depths only along rays that gave a strict old witness."""
    require(old.shape == fresh.shape == past.shape == current.shape == (1024,)
            and past.dtype == current.dtype == bool
            and all(np.isfinite(x).all() and x.min() > 0 for x in (old, fresh)),
            'invalid paid observation')
    far = past & (fresh > old + d.EPS)
    near = past & (fresh < old - d.EPS)
    state = 'CHECKED_MISS'
    if current.any():
        state = 'PROVED'
    elif past.any() and np.array_equal(far, past):
        state = 'LOCAL_REFUTATION'
    pixel = int(np.where(past, fresh-old, np.inf).argmin()) if past.any() else -1
    return dict(state=state, old=past.sum(), fresh=current.sum(), farther=far.sum(),
                nearer=near.sum(), within_eps=(past & ~(far | near)).sum(),
                min_pixel=pixel, min_delta=(fresh[pixel]-old[pixel]) if past.any() else np.nan,
                proof_pixel=current.argmax() if current.any() else -1)


def compare(old, fresh, tile, pose, axis, length):
    """C4 read_tile equations, restricted to the one requested movement and block."""
    require(old.shape == fresh.shape == (480, 832) and 0 <= tile < 390, 'C5 depth grid')
    row, col = divmod(int(tile), 26)
    v, u = np.indices((32, 32)).reshape(2, -1)
    v += 32*row
    u += 32*col
    rays = np.stack(((u-415.5)/F, (v-239.5)/F, np.ones_like(u)), -1)

    def witness(depth):
        p = (rays*depth[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        return d.support(p, axis, length)

    a, b = old[v, u].astype(float), fresh[v, u].astype(float)
    return classify(a, b, witness(a), witness(b))


def read_receipts(folder, meta):
    """Select only the sealed actual receipts, excluding all hypothetical second choices."""
    require(digest(folder/'decisions.npz') == meta['decisions'], 'decision pin')
    with np.load(folder/'decisions.npz', allow_pickle=False) as f:
        pos, points = [np.stack([f[m+'_'+k] for m in POLICIES]) for k in ('position', 'points')]
    require(pos.shape == points.shape == (len(POLICIES), 2, d.N, 2, 3)
            and pos.dtype.kind == points.dtype.kind == 'i'
            and ((-1 <= pos) & (pos < 9)).all() and ((-1 <= points) & (points <= 1024)).all()
            and np.array_equal(pos == -1, points == -1)
            and np.array_equal(pos[:, 1] >= 0, points[:, 0] == 0)
            and ((pos[:, 1] < 0) | (pos[:, 1] != pos[:, 0])).all(), 'C25 paid trace')
    for m in ('fixed', 'early_center'):
        first = pos[POLICIES.index(m), 0]
        require((first[first >= 0] == 4).all(), 'fixed first address')
    return pos, points


def extract(panel, pos, points):
    """UNKNOWN means unissued, never a C5 reply. No read can authorize a pass."""
    result = {k: np.full(pos.shape, -1, np.int16) for k in (*FIELDS, 'tile')}
    result.update(state=np.full(pos.shape, 'UNKNOWN', dtype='<U16'), position=pos,
                  min_delta=np.full(pos.shape, np.nan), policies=np.array(POLICIES),
                  ids=np.empty((d.N, 2, 9), np.int16))
    for i in range(d.N):
        name = f'{i:03d}.npz'
        cam = panel.numeric('numeric/'+name, ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        obs = panel.numeric(name, ('dep', 'old', 'axes', 'loc'))
        poses, axes = cam['camera_cv'], obs['axes']
        require(poses.shape == (13, 4, 4) and np.isfinite(poses[[4, 8]]).all()
                and np.array_equal(poses[4], poses[8]) and np.array_equal(cam['K_rgb'], d.K)
                and np.array_equal(cam['t_s'], np.arange(13)/24)
                and axes.shape == (2, 2) and np.allclose(np.linalg.norm(axes, axis=1), 1)
                and obs['loc'].shape == (2,), 'C5 matched camera')
        ids = np.stack([d.slate(k) for k in obs['loc']])
        require(np.unique(ids).size == 18, 'overlapping C5 addresses')
        result['ids'][i] = ids
        active = np.argwhere(pos[:, :, i] >= 0)
        if not len(active):
            continue
        fresh = panel.numeric('new'+name, ('fresh',))['fresh']
        for m, k, s, j in active:
            index = (m, k, i, s, j)
            tile = ids[s, pos[index]]
            reply = compare(obs['old'], fresh, tile, poses[4], axes[s], d.LENGTHS[j])
            require(reply['fresh'] == points[index], 'C25 paid count differs')
            result['tile'][index] = tile
            for key, value in reply.items():
                result[key][index] = value
    return result


def metrics(row, truth, base, event):
    """Counts by action, never interpreted as independent scenes."""
    state, tile = row['state'], row['tile']
    paid, proved = state != 'UNKNOWN', state == 'PROVED'
    refuted = state == 'LOCAL_REFUTATION'
    danger = truth == 'PENETRATION'
    require(np.array_equal(paid[0], base != 'REJECT')
            and np.array_equal(paid[1], paid[0] & ~proved[0])
            and (tile[1][paid[1]] != tile[0][paid[1]]).all(), 'C25 review scope')

    def example(mask):
        if not mask.any():
            return None
        i, s, j = x = tuple(np.argwhere(mask)[0].tolist())
        steps = []
        for k in range(2):
            idx = (k, *x)
            if paid[idx]:
                step = {key: row[key][idx].item() for key in ('state', 'tile', 'position', *FIELDS)}
                step['min_delta'] = float(row['min_delta'][idx]) if step['old'] else None
                steps.append(step)
        return dict(history=i, side=s, length=d.LENGTHS[j], event=str(event[i]),
                    truth=str(truth[x]), initial=str(base[x]), steps=steps)

    output = {}
    for k in range(2):
        checked = state[k] == 'CHECKED_MISS'
        # Separate lack of old evidence from occlusion/tolerance failures.
        failed = checked & (row['old'][k] > 0)
        output[str(k+1)] = dict(
            actions=truth.size, reads=int(paid[k].sum()), pixels=int(paid[k].sum())*1024,
            states={tag: int((state[k] == tag).sum()) for tag in STATES},
            by_truth={y: {tag: int(((truth == y) & (state[k] == tag)).sum()) for tag in STATES}
                      for y in d.Y},
            rays={key: int(row[key][k][paid[k]].sum()) for key in FIELDS[:5]},
            miss_no_old=int((checked & ~failed).sum()),
            miss_with_nearer=int((failed & (row['nearer'][k] > 0)).sum()),
            miss_tolerance_only=int((failed & (row['nearer'][k] == 0)).sum()),
            false_proof=int((proved[k] & ~danger).sum()),
            still_unsafe_pass=int((danger & (base == 'PASS') & ~proved[:k+1].any(0)).sum()))
    elsewhere = refuted[0] & proved[1]
    remaining = refuted.any(0) & danger & ~proved.any(0)
    output.update(actions_with_refutation=int(refuted.any(0).sum()),
                  refuted_then_proved_elsewhere=int(elsewhere.sum()),
                  refuted_but_danger_unproved=int(remaining.sum()),
                  examples=dict(refutation=example(refuted.any(0)), elsewhere=example(elsewhere),
                                remaining=example(remaining),
                                unproved=example(danger & paid[0] & ~proved.any(0)),
                                false_proof=example(~danger & proved.any(0)),
                                miss=example((state == 'CHECKED_MISS').any(0))))
    return output


def main(out, root, chosen, pin):
    meta = check(chosen, pin)
    require(meta['inputs']['sources'] == {k: list(v) for k, v in d.RUNS.items()}
            and meta['script'] == digest(Path(__file__).with_name('chosen.py')), 'chosen source')
    data = extract(d.Archive(root, 'panel'), *read_receipts(chosen, meta))
    seal = d.seal(out/'events.npz', data)
    data = _npz(out/'events.npz', seal, data)
    labels = _npz(chosen/'private.npz', meta['private'], ('base', 'truth', 'event', 'ids'))
    base, truth, event = (labels[k] for k in ('base', 'truth', 'event'))
    require(np.array_equal(labels['ids'], data['ids']) and truth.shape == base.shape == (d.N, 2, 3)
            and event.shape == (d.N,) and np.isin(truth, d.Y).all()
            and np.isin(base, d.OUTCOMES).all(), 'C25 labels')
    policies = {}
    for m, name in enumerate(POLICIES):
        row = {k: a[m] for k, a in data.items() if k not in ('ids', 'policies')}
        policies[name] = metrics(row, truth, base, event)
    summary = dict(policies=policies, eps=d.EPS, lengths=d.LENGTHS, histories=d.N,
                   unknown='Unissued query. No missing C5 reply was imputed.',
                   scope='Same-view old point invalidation only. Requires old rays and depths. '
                         'No decision changes, online memory or movement execution evaluated.')
    dump(out/'done.json', dict(script=digest(__file__), chosen=pin, panel=d.RUNS['panel'],
                               events=seal, summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
