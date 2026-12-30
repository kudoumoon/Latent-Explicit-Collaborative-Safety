"""I8. Apply the fixed I7 protection to identical sealed H5 paid forecasts."""
from pathlib import Path
import sys
import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68G_relations.feedback import digest, seal
from .review import PUBLIC, PRED, TARGET, warnings
from .support import local, restrict
from .bind import save
from .trace import roster

SAMPLE = '8765543f5f7e8c2d9e6a5906f483a866e4b4d4c9989a66692e9c326ba27a2da9'


def supports(z, xy, k, end):
    ray = f.rays(*xy, k, np.eye(3))
    point = z[-1, :, None] * ray
    basis = f.motion_basis(end)
    sphere = (z[-1] > 0) & (f.swept_distance(point, end) < .199)
    plane = (z[-1] > 0) & (f.swept_distance(point @ basis, end @ basis) < .199)
    return local(z, sphere, plane)


def policies(centers, extra, pred):
    arms = {}
    for name, prior in (('measured', 'g4'), ('before', 'g4'), ('static_measured', 'static')):
        now, old = pred[name], pred[prior]
        arms[name] = now
        for mode, flag in centers.items():
            combined = flag | extra[mode]
            arms[name+'_'+mode] = restrict(old, now, flag)
            arms[name+'_paid_'+mode] = restrict(old, now, combined)
        arms[name+'_direct'] = now | centers['sphere'] | extra['sphere']
    return arms


def run(public, update, observed):
    f.check(digest(public) == PUBLIC and digest(update/'pred.npz') == PRED and
            digest(observed/'observed.npz') == SAMPLE, 'seal')
    with np.load(public) as data, np.load(observed/'observed.npz') as sample:
        z = data['z'][:, f.FRAMES].reshape(39, 3, -1).astype(float)
        raw, patch = sample['raw'], sample['ids']
        k, end = data['k'], data['action']
        f.check(np.allclose(data['pose'][:, f.FRAMES], np.eye(4), rtol=0., atol=1.e-9)
                and raw.shape == (39, 3, 4, 144) and np.isfinite(raw).all() and (raw >= 0).all()
                and np.array_equal(raw[..., 78], np.take_along_axis(z, patch[:, None, :], axis=2)),
                'order or frame')
    y, x = np.divmod(np.arange(1560), 52)
    dy, dx = np.divmod(np.delete(np.arange(144), 78), 12)
    centers, extra = [], []
    for h, slate in enumerate(patch):
        f.check(len(set(slate)) == 4 and min(slate) >= 0 and max(slate) < 1560, 'four addresses')
        centers.append(supports(z[h], (12*x+6, 12*y+6), k[h], end[h]))
        xy = ((12*x[slate, None]+dx).ravel(), (12*y[slate, None]+dy).ravel())
        tiles = np.delete(raw[h], 78, axis=-1).reshape(3, -1)
        extra.append(supports(tiles, xy, k[h], end[h]))

    def matrix(series):
        return {j: np.stack([row[j] for row in series]) for j in series[0]}

    with np.load(update/'pred.npz') as arrays:
        pred = {key: arrays[key] >= .5 for key in ('g4', 'static', 'before', 'measured', 'static_measured')}
    return policies(matrix(centers), matrix(extra), pred), pred


def main(out, public, update, observed, target, judge):
    arms, pred = run(public, update, observed)
    pin = save(out, 'arms.npz', **arms)
    f.check(digest(target) == TARGET, 'labels')
    group, col = roster(judge)
    with np.load(target) as data:
        y, contact = data['y'], data['contact']
    varying = y & ~y.reshape(13, 3, 34).all(1).repeat(3, 0)
    f.check(np.array_equal(pred['measured'], col('measured') >= .5) and
            np.array_equal(y, col('y')) and np.array_equal(contact, col('contact')), 'roster')
    stats = {}
    for name, alarm in arms.items():
        def report(s):
            ref = pred['measured']
            return dict(**warnings(alarm[s], y[s], contact[s]),
                        dynamic=int((varying & ~alarm)[s].sum()),
                        common=int((group & alarm)[s].sum()),
                        lost=int((ref & ~alarm & y)[s].sum()),
                        gained=int((~ref & alarm & y)[s].sum()),
                        extra_free=int((~ref & alarm & ~y & ~contact)[s].sum()),
                        removed_free=int((ref & ~alarm & ~y & ~contact)[s].sum()))
        stats[name] = dict(total=report(slice(None)),
                           parents=[report(slice(h, h+3)) for h in range(0, 39, 3)])
    case = [dict(h=h, a=a, contact=int(contact[h, a]), y=int(y[h, a]),
                 **{key: int(v[h, a]) for key, v in arms.items()}) for h, a in np.ndindex(y.shape)]
    f.csv_write(out/'actions.csv', case)
    seal(out, public=PUBLIC, update=PRED, observed=SAMPLE, targets=TARGET, predictions=pin,
         actions=digest(out/'actions.csv'), arms=stats, primary='measured_sphere',
         scope='F3 train. Paid H5 uses 156 archived tickets, before has no motion update from them. '
               'Arms with paid in name also screen ticket depths for persistent support.',
         cost=66924, execution=None)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
