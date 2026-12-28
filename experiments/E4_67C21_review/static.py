"""C21-C. Fixed D1r historical sensor audit. No fitting or cross-phase inputs."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms.review_value import adjudicate, inclusion_by_group, opportunity
from wms.safemove import require
from experiments.E4_67C4_safety.witness import read_tile
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import feedback
from experiments.E4_67C18_validity import clearance

PANEL = 'cf82c6df87925a71b74b3adfe84ca39f292ad807ab6d652cabbf1ef97f401850'
TRANSFER = '3dd5ddbf893dfc431db46119137f7f1f13072fdc94204ca92cb65330ede1d1ce'
PHASES = ('full', 'sparse', 'mirror')
MODES = ('H', 'E', 'RGB', 'opposite_H')
FAMILY = np.arange(108) // 36
SHAPE = (108, 2, 3)
SAMPLES = dict(full=832, half=416, quarter=208, reread=832, none=0)
NO_PROOF = np.full(SHAPE, 'UNKNOWN')


def fields(path, pin, names):
    """Verify the entire container but decode only specified members."""
    with np.load(io.BytesIO(_checked(path, pin)), allow_pickle=False) as z:
        return {k: z[k] for k in names}


def select(base, old, low, pred, forecasts):
    require(base.shape == old.shape == SHAPE and np.isin(base, d.OUTCOMES).all()
            and np.isin(old, d.OUTCOMES).all() and low.shape == (108, 2, 9, 3)
            and (low >= 0).all(), 'phase inputs')
    row = lambda x: x.sum((1, 2))
    risk, tile = pred['H_risk'], pred['H_tile']
    native = pred['H_request']
    gate = native | (base == 'UNKNOWN') | ((base == 'REJECT') & ~pred['H_alert'])
    scores = dict(uniform=np.zeros(len(base)), risk=row(risk), address=row(tile.max(2)),
                  dual=native.any((1, 2)).astype(float),
                  gate=gate.any((1, 2)).astype(float),
                  conflict=row((old != 'UNKNOWN') & (base != 'UNKNOWN') & (old != base)),
                  coarse=row((base == 'PASS') & low.any(2)))
    for mode in MODES:
        q, r = np.moveaxis(forecasts[mode], -1, 0)
        scores['value_'+mode] = row(opportunity(base, q, r))
    weights = {k: inclusion_by_group(score, FAMILY, 18) for k, score in scores.items()}
    require(all(np.allclose(w.reshape(3, 36).sum(1), 18) for w in weights.values()),
            'whole-row quotas')
    return scores, weights, gate.any((1, 2)).astype(float)


def prepare(folder, meta, phase):
    require(phase in PHASES, 'phase')
    prefix = phase + '_'
    a = fields(folder/'observed.npz', meta['observed'],
               ('axes', 'ids', 'pose', 'old', 'certificate', prefix+'low', prefix+'base'))
    base, low = a[prefix+'base'], a[prefix+'low']
    keys = ('H_request', 'H_alert', 'H_rank', 'H_risk', 'H_tile')
    pred = fields(folder/(prefix+'pred.npz'), meta[prefix+'pred'], keys)
    forecast = fields(folder/(prefix+'forecast.npz'), meta[prefix+'forecast'], MODES)
    rebuilt = feedback.nominate(pred['H_risk'], pred['H_tile'], a['old'], base)
    require(all(np.array_equal(pred['H_'+k], rebuilt[k]) for k in ('rank', 'alert', 'request')),
            'C17 nomination')
    scores, weights, gate = select(base, a['certificate'], low, pred, forecast)
    ones = np.ones(len(base))
    schedule = {k: ('full', w) for k, w in weights.items()}
    schedule.update(V3=('none', ones), uniform416=('half', ones), uniform208=('quarter', ones),
                    old4=('reread', weights['uniform']), all832=('full', ones),
                    native_gate=('full', gate))
    require(a['ids'].shape == (108, 2, 9) and a['axes'].shape == (108, 2, 2)
            and np.all((0 <= a['ids']) & (a['ids'] < 390))
            and np.allclose(a['pose'], [[1, 0, 0, 0], [0, 0, 1, -.3],
                                        [0, -1, 0, 1], [0, 0, 0, 1]], atol=1.e-10, rtol=0),
            'D1r registration')
    addr = np.take_along_axis(a['ids'], pred['H_rank'], axis=2)
    plan = dict(base=base, old=a['certificate'], axes=a['axes'], pose=a['pose'],
                request=pred['H_request'], address_id=addr)
    plan.update({'score_'+k: v for k, v in scores.items()})
    for k, (sensor, w) in schedule.items():
        plan['prob_'+k] = w
        plan['sensor_'+k] = np.array(sensor)
    return plan


def line(row, axes, sensor):
    cfg = clearance.SENSORS[sensor]
    require(len(range(0, cfg[0], cfg[-1])) == SAMPLES[sensor], 'sampling cost')
    return [[clearance.assess(cfg, row, axis, length) for length in d.LENGTHS] for axis in axes]


def read_blocks(image, plan, i):
    """Only nominated C17 addresses. A true witness can add a veto, never a pass."""
    reply = np.full((2, 3), 'UNKNOWN')
    for s, j in np.argwhere(plan['request'][i]):
        loc = plan['address_id'][i, s, j]
        entry = read_tile(image, loc, plan['pose'][i], plan['axes'][i, s])
        if entry['count'][j]:
            reply[s, j] = 'REJECT'
    return reply


def outcome(raw):
    require(np.isin(raw, ['PENETRATION', 'NONPENETRATION', 'UNKNOWN']).all(), 'row response')
    return np.where(raw == 'PENETRATION', 'REJECT',
                    np.where(raw == 'NONPENETRATION', 'PASS', 'UNKNOWN'))


def measure(panel, meta, plans):
    """Same registered camera and rows. No phase gets access to another phase's coarse data."""
    rows = json.loads(_checked(panel/'v3.json', meta['v3']))
    require(len(rows) == 108, 'D1r panel')
    lines = {k: [] for k in ('reread', 'full', 'half', 'quarter')}
    blocks = {k: [] for k in plans}
    for i, row in enumerate(rows):
        require(row['i'] == i, 'D1r ordering')
        obs = fields(panel/f'{i:03d}.npz', row['obs'], ('old', 'axes'))
        for phase, plan in plans.items():
            require(np.array_equal(obs['axes'], plan['axes'][i]) and
                    np.array_equal(plan['base'][i], row['decisions'][phase]), 'D1r join')
        old = obs['old']
        image = _npz(panel/f'new{i:03d}.npz', row['audit'], ('fresh',))['fresh']
        require(old.shape == image.shape == (480, 832) and np.isfinite(image).all()
                and image.min() > 0, 'HD depth')
        lines['reread'].append(line(old[239], obs['axes'], 'full'))
        for key in ('full', 'half', 'quarter'):
            lines[key].append(line(image[239], obs['axes'], key))
        for phase, plan in plans.items():
            blocks[phase].append(read_blocks(image, plan, i))
    dtype = [('response', 'U16'), ('uncovered', int), ('cells', int), ('rank', int)]
    data = {k: np.asarray(v, dtype=dtype) for k, v in lines.items()}
    old = outcome(data['reread']['response'])
    require(all(np.array_equal(plan['old'], old) for plan in plans.values()), 'old row mismatch')
    data.update({phase+'_tile': np.stack(v) for phase, v in blocks.items()})
    return data


def decisions(plan, data, phase):
    """Seal both endpoints of each lottery. Selection probabilities are in the sealed plan."""
    replies = {k: outcome(data[k]['response']) for k in ('full', 'half', 'quarter')}
    replies.update(reread=NO_PROOF, none=NO_PROOF, tile=data[phase+'_tile'])
    result = {}
    for key, reply in replies.items():
        for label, keep in (('retain', True), ('proof', False)):
            skip, read = adjudicate(plan['base'], reply, np.full(SHAPE, keep))
            result[label+'_skip'] = skip
            result[label+'_'+key] = read
    require(np.array_equal(result['retain_reread'], plan['base'])
            and np.array_equal(result['proof_reread'], NO_PROOF), 'stale renewal')
    return result


def metrics(y, base, skip, read, weights):
    """Expected counts for uniform draws only within a tied boundary stratum."""
    require(base.shape == y.shape == skip.shape == read.shape and weights.shape == (len(y),)
            and ((weights >= 0.) & (weights <= 1.)).all(), 'policy alignment')
    w = weights[:, None, None]
    p = {s: (1.-w)*(skip == s) + w*(read == s) for s in d.OUTCOMES}
    table = {k+'_'+s: float(v[y == k].sum()) for k in d.Y for s, v in p.items()}
    require(abs(sum(table.values()) - y.size) < 1.e-8, 'action census')
    danger = y == 'PENETRATION'
    fix = p['REJECT']*danger*(base == 'PASS')
    recover = p['PASS']*~danger*(base == 'REJECT')
    return dict(table=table, rejected=float(p['REJECT'].sum()), passed=float(p['PASS'].sum()),
                unknown=float(p['UNKNOWN'].sum()), unsafe=float(p['PASS'][danger].sum()),
                normal_reject=float(p['REJECT'][~danger].sum()), fixes=float(fix.sum()),
                recovered=float(recover.sum()), recovered_contact=float(recover[y == 'CONTACT'].sum()),
                new_unsafe=float(p['PASS'][danger & (base != 'PASS')].sum()),
                new_normal_reject=float(p['REJECT'][~danger & (base != 'REJECT')].sum()),
                fixed_by_family=fix.reshape(3, -1).sum(1).tolist(),
                recovered_by_family=recover.reshape(3, -1).sum(1).tolist())


def evaluate(y, plan, states):
    base = plan['base']
    start = clearance.metrics(y, base, base)
    rows = {}
    for k in plan:
        if not k.startswith('prob_'):
            continue
        name = k[5:]
        sensor = str(plan['sensor_'+name])
        w = plan[k]
        rows[name] = dict(sensor=sensor, logical_points=float(w.sum()*SAMPLES[sensor]),
                          per_family=(w.reshape(3, 36).sum(1)*SAMPLES[sensor]).tolist())
    n = int(plan['request'].sum())
    rows['C17'] = dict(sensor='tile', logical_points=n*1024, requests=n)
    for name, info in rows.items():
        w = np.ones(len(base)) if name == 'C17' else plan['prob_'+name]
        sensor = info['sensor']
        for k in ('retain', 'proof'):
            info[k] = metrics(y, base, states[k+'_skip'], states[k+'_'+sensor], w)
            result = info[k]
            require(result['new_unsafe'] == result['new_normal_reject'] == 0,
                    'new error after review')
            if k == 'proof':
                require(result['unsafe'] == result['normal_reject'] == 0, 'wrong physical proof')
    return dict(start=start, missed_denominator=start['unsafe'],
                denied_denominator=start['normal_reject'], policies=rows)


def main(out, panel, transfer):
    m = check(panel, PANEL)
    meta = check(transfer, TRANSFER)
    require(meta['panel'] == PANEL and m['histories'] == 108 and m['actions'] == 648, 'lineage')
    plans = {phase: prepare(transfer, meta, phase) for phase in PHASES}
    def seal(name, groups):
        return d.seal(out/(name+'.npz'), {phase+'__'+key: val for phase, plan in groups.items()
                                         for key, val in plan.items()})
    request = seal('plans', plans)
    data = measure(panel, m, plans)
    sensor = d.seal(out/'readings.npz', data)
    states = {phase: decisions(plans[phase], data, phase) for phase in PHASES}
    locked = seal('decisions', states)
    require(all(digest(out/(k+'.npz')) == pin for k, pin in
                [('plans', request), ('readings', sensor), ('decisions', locked)]), 'sealed stages')
    truth = json.loads(_checked(panel/'truth.json', m['truth']))
    require(len(truth) == 108 and all(r['i'] == i and r['group'] == i//9
                                     for i, r in enumerate(truth)), 'offline label order')
    y = np.asarray([r['y'] for r in truth])
    require(y.shape == SHAPE and np.isin(y, d.Y).all(), 'three-state evaluation')
    summary = dict(histories=108, actions=y.size, labels={k: int((y == k).sum()) for k in d.Y})
    summary.update({phase: evaluate(y, plans[phase], states[phase]) for phase in PHASES})
    dump(out/'done.json', dict(panel=PANEL, transfer=TRANSFER, plans=request, readings=sensor,
                               decisions=locked, labels=m['truth'],
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
