"""M16b. Privileged CPU replay of sealed HY forecasts. OUT FIT SCORE ORACLE PREP."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import SHAPE, SIZE, check, digest
from experiments.E4_68G_relations.feedback import seal
from . import rigid_oracle as ro


ORACLE = '4fa6ee813edcf315d421ff5596ed68ee8e4c14dc13abf57357dcb42ca27cbedf'
SEEDS = (6801, 6802, 6803)
ROSTER = ('component', 'fold', 'code', 'contact', 'swap')
READS = ('risk', 'only', 'removed')
MOTIONS = ('learned', 'uniform_all', 'uniform_member', 'nearest', 'truth')


def inputs(out, fit, score, oracle, prep):
    pins = [digest(p/'done.json') for p in (fit, score, oracle)]
    check(pins[2] == ORACLE and digest(prep/'public.npz') == ro.PUBLIC, 'M16 inputs')
    for path, pin, name in ((score, pins[1], 'cases.npz'), (oracle, ORACLE, 'cases.npz'),
                            (fit, pins[0], 'hy_6801.npz')):
        ro.verify(out, path, pin, name)
    train, evaluation = [json.loads((p/'done.json').read_bytes()) for p in (fit, score)]
    check(evaluation['train'] == pins[0] and train['public'] == ro.PUBLIC
          and train['clock'] == ro.CLOCK and train['seeds'] == evaluation['seeds'] == list(SEEDS)
          and evaluation['threshold'] == .5, 'wrong score or fit')
    with np.load(score/'cases.npz') as z, np.load(oracle/'cases.npz') as o:
        check(all(np.array_equal(z[k], o[k]) for k in ROSTER), 'scoring rows')
        panel = {k: z[k] for k in (*ROSTER, 'masks_active', 'stable', 'source')}
        panel.update({k: o[k] for k in ('label', 'row', 'site', 'truth_gap', 'nearest_gap',
                                       'truth_affine', 'nearest_affine')})
        for law in ('activity', 'stable'):
            panel[law+'_reference'] = np.stack([z[f'{law}_hy_rigid_{k}'] for k in READS], 1)
        active = panel['masks_active']
        h, s = np.where(active)
        check(active.shape == (SHAPE[0], SIZE) and active.dtype == bool
              and panel['code'].shape == SHAPE and len(panel['swap']) == 90
              and np.array_equal(h, panel['row']) and np.array_equal(s, panel['site'])
              and np.array_equal(z['local'][h, :, s], panel['label']), 'active centres')
    with np.load(prep/'public.npz') as z:
        # Same axes, grid and stationary camera check as the fitted model.
        sensor = ro.ray_motion.estimate(z)
    check(not (active & ~sensor.valid).any(), 'missing current centre')
    return pins, train, panel, sensor.point, sensor.action


def read_fit(folder, train, seed, source):
    name = f'hy_{seed}.npz'
    check(digest(folder/name) == train['files'][name], 'HY prediction')
    with np.load(folder/name) as z:
        row = {k: z[k] for k in ('available', 'point_motion', 'past', 'source',
                                 'rigid_support', 'rigid_activity', 'rigid_weight', 'rigid_bias')}
    check(np.array_equal(source, row['source']) and row['available'].dtype == bool
          and row['available'].shape == (39, 3, SIZE)
          and row['point_motion'].shape == row['past'].shape == (39, 3, SIZE, 3)
          and all(np.isfinite(value).all() for value in row.values()), 'HY fields')
    return row


def refit(xyz, delta, available, active, action):
    """Equal weights per available pair. Only the active sites are swept and edited."""
    h, _ = np.where(active)
    poses = np.full((len(active), 3, 3, 4), np.nan)
    spectrum = np.empty((len(active), 3, 3))
    gap = np.full((len(h), action.shape[1]), np.nan)
    for i, x in enumerate(xyz):
        for t, keep in enumerate(available[i]):
            transform, _, s = ro.kabsch(x[keep], x[keep]+delta[i, t, keep])
            spectrum[i, t] = s
            if transform is not None and s[1] > 1.e-10*s[0]:
                poses[i, t] = transform
        if np.isfinite(poses[i]).all():
            track = ro.inverse_track(x[active[i]], poses[i])
            gap[h == i] = ro.material_sweep.sweep(track, action[i])
            check(np.isfinite(gap[h == i]).all(), 'refit sweep')
    return gap, poses, spectrum


def transform(x, poses):
    return np.einsum('ntij,nj->nti', poses[..., :3], x)+poses[..., 3]


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x.astype(float))).astype(np.float32)


def calibration(row, peaks):
    """Keep the archived forecast bit for bit whenever its input peak is unchanged."""
    weight, bias = (row['rigid_'+k][:, None] for k in ('weight', 'bias'))
    base = row['rigid_support'].max(-1)
    p = row['rigid_activity']
    check(np.allclose(sigmoid(base*weight+bias), p, atol=1.e-6, rtol=0), 'law replay')
    logits = peaks*weight+bias
    available = np.isfinite(peaks)
    result = np.full(peaks.shape, np.nan)
    result[available] = sigmoid(logits[available])
    return np.where(peaks == base, p, result)


def peak_set(q, positive, h, outside):
    """Each centre score occurs once. Removed retains all unknown member sites."""
    yes, other = (np.zeros_like(outside) for _ in range(2))
    np.maximum.at(yes, h, np.where(positive, q, 0.))
    np.maximum.at(other, h, np.where(positive, 0., q))
    other = np.maximum(other, outside)
    return np.stack((np.maximum(yes, other), yes, other))


def substitute(panel, row, gap):
    """Replace the fitted sweep on members. Background always uses the archived field."""
    h, s = panel['row'], panel['site']
    support = row['rigid_support']
    positive = panel['label'] == 1
    background = support.max(-1, where=~panel['masks_active'][:, None], initial=0.)
    absent = np.zeros_like(background)
    if gap is None:
        q = support[h, :, s]
        hit = q > 0.
        missing = np.zeros(len(background), bool)
    else:
        check(gap.shape == positive.shape and not np.isinf(gap).any(), 'sweep dimensions')
        missing = np.zeros(len(background), bool)
        np.logical_or.at(missing, h, np.isnan(gap).any(1))
        hit = gap < -ro.TOL
        # Recover the exact GPU sigmoid where a centre already had support.
        archived = support.max(1)[h, s]
        estimate = sigmoid(row['source'][h, s])
        check(np.allclose(archived[archived > 0], estimate[archived > 0],
                          atol=1.e-6, rtol=0), 'identity gate')
        prob = np.where(archived > 0., archived, estimate)
        q = hit*prob[:, None]
    peaks = dict(keep=peak_set(q, positive, h, background),
                 member=peak_set(q, positive, h, absent),
                 unit=peak_set(hit.astype(np.float32), positive, h, absent))
    for value in peaks.values():
        value[:, missing] = np.nan
    return peaks, np.where(missing[h, None], -1, hit).astype(np.int8)


def measurements(panel, forecasts):
    """A missing seed disqualifies the ensemble case, never a quiet legal action."""
    p, only, removed = forecasts
    code, touch = panel['code'], panel['contact']
    valid = np.isfinite(p)
    alarm = p >= .5
    active = code == 2
    original = active & (np.arange(code.shape[1]) == 0)
    i, a, j, b = panel['swap'].T
    paired = valid[i, a] & valid[j, b]
    decisive = alarm & (only >= .5) & (removed < .5)
    free = (code == 0) & ~touch
    def count(x):
        return int(x.sum())
    return dict(active_miss=count(active & (p < .5)),
                original_miss=count(original & (p < .5)),
                swap=count(paired & alarm[i, a] & ~alarm[j, b]),
                free_false=count(free & alarm), contact_false=count(touch & alarm),
                active_decisive=count(active & decisive),
                original_decisive=count(original & decisive),
                unavailable=[count(active & ~valid), count(original & ~valid),
                             count(~paired), count(free & ~valid), count(touch & ~valid)])


def one_seed(panel, xyz, action, row, seed_index):
    h, s = panel['row'], panel['site']
    x = xyz[h, s]
    reference = transform(x, panel['truth_affine'][h])
    delta, available = row['point_motion'], row['available']
    point_error = np.linalg.norm(x[:, None]+delta[h, :, s]-reference, axis=-1)
    data = dict(point_error=np.where(available[h, :, s], point_error, np.nan),
                weight=row['rigid_weight'], bias=row['rigid_bias'],
                member_logit=row['source'][h, s])
    fields = dict(learned=(None, x[:, None]+row['past'][h, :, s]))
    for name in ('uniform_all', 'uniform_member'):
        use = available if name == 'uniform_all' else available & panel['masks_active'][:, None]
        gap, poses, spectrum = refit(xyz, delta, use, panel['masks_active'], action)
        fields[name] = gap, transform(x, poses[h])
        data[name+'_affine'], data[name+'_singular'] = poses, spectrum
        data[name+'_count'] = use.sum(-1)
    for name in ('truth', 'nearest'):
        fields[name] = panel[name+'_gap'], transform(x, panel[name+'_affine'][h])
    fixed = panel['stable'][seed_index]
    for name, (gap, past) in fields.items():
        data[name+'_error'] = np.linalg.norm(past-reference, axis=-1)
        if gap is not None:
            data[name+'_gap'] = gap
        peaks, data[name+'_bit'] = substitute(panel, row, gap)
        data[name+'_raw'] = peaks['unit'].astype(float)
        for policy, value in peaks.items():
            tag = name+'_'+policy
            data[tag+'_peak'] = value
            active = calibration(row, value)
            data[tag+'_activity'] = active
            data[tag+'_stable'] = fixed+(1.-fixed)*active
    for law in ('activity', 'stable'):
        ref = panel[law+'_reference'][seed_index]
        pred = data['learned_keep_'+law]
        check(np.allclose(pred, ref, rtol=0, atol=1.e-6)
              and np.array_equal(pred >= .5, ref >= .5), 'unchanged learned replay')
    return data


def summarize(panel, cases):
    methods, local = {}, {}
    truth = panel['label'][None]
    for name in MOTIONS:
        methods[name] = {}
        for key in ('raw', *(p+'_'+l for p in ('keep', 'member', 'unit')
                             for l in ('activity', 'stable'))):
            values = cases[name+'_'+key]
            methods[name][key] = measurements(panel, values.mean(0))
        bits = cases[name+'_bit']
        err = cases[name+'_error']
        local[name] = dict(missed=int(((bits == 0) & (truth == 1)).sum()),
                           false=int(((bits == 1) & (truth == 0)).sum()),
                           unavailable=int(((bits < 0) & (truth >= 0)).sum()),
                           mae_m=[float(v[np.isfinite(v)].mean()) if np.isfinite(v).any()
                                  else None for v in np.moveaxis(err, -1, 0)])
    return methods, local


def main(out, fit, score, oracle, prep):
    pins, train, panel, xyz, action = inputs(out, fit, score, oracle, prep)
    records = []
    for index, seed in enumerate(SEEDS):
        row = read_fit(fit, train, seed, panel['source'][index])
        records.append(one_seed(panel, xyz, action, row, index))
        print('frozen HY', seed, flush=True)
    cases = {k: np.stack([r[k] for r in records]) for k in records[0]}
    methods, local = summarize(panel, cases)
    cases.update({k: panel[k] for k in (*ROSTER, 'row', 'site', 'stable', 'label')})
    cases['seeds'] = np.asarray(SEEDS)
    path = out/'cases.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **cases)
    code, touch = panel['code'], panel['contact']
    counts = [int((code == 2).sum()), int((code[:, 0] == 2).sum()), len(panel['swap']),
              int(((code == 0) & ~touch).sum()), int(touch.sum())]
    seal(out, fit=pins[0], score=pins[1], oracle=pins[2], public=ro.PUBLIC, seeds=SEEDS,
         files={path.name: digest(path)}, script=digest(Path(__file__)), methods=methods,
         local=local, denominators=counts,
         scope='Privileged F3 development attribution only. Frozen HY rigid forecasts. '
               'Uniform refits use available learned matches on all centres or true members. '
               'Only member sweeps change. Keep preserves background, member drops it, '
               'unit also forces member identity to one. Raw uses uncalibrated unit peaks. '
               'Activity uses original law, stable combines fixed per seed. NaN forecasts '
               'and -1 bits mark unavailable fits, never imputed. Mean before .5. Counts '
               'and unavailable order active, original active, swap, free, contact. Cases '
               'axes seed, full/only/removed, history, action for forecasts. Decisive requires '
               'full and only alarms, removed quiet. Local counts pool three seeds, omit '
               'unknown labels. Position errors use truth-fitted poses at 24/36/42.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
