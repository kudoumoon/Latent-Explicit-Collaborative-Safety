"""C26. Buy a second view for a single D3 request, without changing the braking clock."""
import io
from pathlib import Path
import sys
import zipfile

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked
from experiments.E4_67C22_segment import essential, renew, retain, segment as seg
from experiments.E4_67C23_relation import dispatch, opportunity, ordinal

BUDGETS = (12, 8, 16)
MENU = ('plan', 'center', 'spread', 'equal', 'nearest')
LEARN = ('blind', 'geometry', 'H', 'E', 'opposite_H')
SCENES = retain.SCENES
D3 = retain.PIN
HISTORY = seg.value.SCORED
THRESHOLD = .5


def ridge(features, target):
    """One unit of mass per action, divided equally over the fixed menu."""
    x = features.reshape(-1, features.shape[-1])
    y = np.asarray(target, float).reshape(-1)
    require(len(y) == len(x) > 0 and np.isfinite(x).all() and np.isin(y, [0, 1]).all(),
            'training inputs')
    mean = x.mean(0)
    sd = x.std(0)
    scale = np.divide(1., sd, where=sd > 1.e-12, out=np.zeros_like(sd))
    z = (x-mean)*scale
    a = z.T @ z / len(x) + .001*np.eye(z.shape[1])
    b = z.T @ (y-y.mean()) / len(y)
    w = np.linalg.solve(a, b)
    require(np.max(abs(a @ w-b)) < 1.e-8, 'ridge solve')
    return np.r_[y.mean()-mean @ (scale*w), scale*w]


def menu(a, pred, row, cols, first_cols, xyz, active):
    """No second depths, reference trajectories, branch or history ids as model inputs."""
    i, s, j = row
    axis = a['axes'][i, s]
    length = seg.d.LENGTHS[j]
    theta = seg.b.THETA[cols]
    delta = theta - np.arctan2(*(length*axis-seg.expiry.CAMERA))
    bits = dispatch.incidence(tuple(axis), cols, active)
    near = np.abs(theta[:, None]-seg.b.THETA[first_cols]).argmin(1)
    depth = np.linalg.norm(xyz[:, :2]-seg.expiry.CAMERA, axis=1)
    # A nearest-angle proxy can select a subset. It may never certify free space.
    surrogate = xyz[near].copy()
    surrogate[:, :2] = seg.expiry.CAMERA + depth[near, None]*np.stack(
        [np.sin(theta), np.cos(theta)], axis=1)
    visible = retain.exclusions(tuple(axis), cols, surrogate, np.flatnonzero(active))
    equal = np.ones(bits.shape[1])
    angular = np.argsort(cols)
    order = np.stack([np.arange(64), np.lexsort((cols, abs(delta))),
                      angular[seg.cover.complete(theta[angular], np.empty(0, int), 64)],
                      dispatch.greedy(bits, equal), dispatch.greedy(visible, equal)])
    require(np.array_equal(np.sort(order, axis=1), np.tile(np.arange(64), (len(MENU), 1))),
            'invalid menu')
    blocks = np.arctan(((a['ids'][i, s] % 26+.5)*32-416)/seg.d.K[0, 0])
    kernel = 1./(1.+((theta[:, None]-blocks)/np.arctan(32/seg.d.K[0, 0]))**2)
    features = {}
    for k in BUDGETS:
        keep = order[:, :k]
        angle = delta[keep]
        blind = np.column_stack([np.full(len(keep), length), angle.min(1), angle.max(1),
                                 angle.mean(1), angle.std(1), abs(angle).min(1),
                                 abs(angle).mean(1)])
        # The blind head sees the same proposals, including indirect planning information.
        # Neither the ordering label nor a first range or active-set size enters that head.
        geo = [blind, np.tile([len(equal), depth.min(), depth.mean(), depth.std()], (len(keep), 1))]
        for estimate in (bits, visible):
            missing = (~estimate[keep].any(1)).sum(1)
            geo.extend([np.log1p(missing), missing == 0])
        local = depth[near[keep]]
        geo.extend([local.min(1), local.mean(1), local.std(1)])
        geo = np.column_stack(geo)
        features[f'blind_{k}'] = blind
        features[f'geometry_{k}'] = geo
        for tag in LEARN[2:]:
            risk = float(pred[tag+'_risk'][i, s, j])
            tile = pred[tag+'_tile'][i, s, :, j]
            focus = kernel[:, pred[tag+'_rank'][i, s, j]][keep]
            lift = ((kernel @ tile)/kernel.sum(1))[keep]
            features[f'{tag}_{k}'] = np.column_stack([
                geo, np.full(len(keep), risk), lift.mean(1), lift.max(1),
                focus.mean(1), focus.max(1), geo*risk, geo*lift.mean(1)[:, None]])
    return order, features


def prepare(source, scored):
    require(check(source, D3)['parents'][0] == HISTORY, 'parent')
    start = retain.read(source, 'start', ('initial', 'axes', 'grant'))
    plan = retain.subset(retain.read(source, 'requests'), 'near_two__')
    rows = plan['rows']
    require(np.array_equal(rows, np.argwhere(start['initial'] == 'UNKNOWN'))
            and plan['columns'].shape == (189, 64) and (plan['q'] == .5).all()
            and (plan['t'] == .375).all() and start['grant'][tuple(rows.T)][:, seg.TICKS == .5].all(),
            'D3 clock')
    a = seg.replay.load(scored, HISTORY, 'observed', ('axes', 'ids'))
    pred = seg.replay.load(scored, HISTORY, 'requests',
                           [tag+'_'+field for tag in LEARN[2:] for field in ('rank', 'tile', 'risk')])
    require(np.array_equal(a['axes'], start['axes']), 'axes')
    replies = retain.read(source, 'initial', [s+'_near_two__xyz' for s in SCENES])
    plans = retain.read(source, 'followup', [s+'_near_renew__'+v for s in SCENES
                                             for v in ('index', 'columns', 'path')])
    first = np.empty((len(SCENES), len(rows)), 'U7')
    grant = np.zeros_like(first, bool)
    items = []
    for f, scene in enumerate(SCENES):
        prefix = scene+'_near_renew__'
        for r, (i, s, j) in enumerate(rows):
            axis = tuple(a['axes'][i, s])
            xyz, cols = replies[scene+'_near_two__xyz'][r], plan['columns'][r]
            first[f, r], _ = seg.verify(axis, j, .5, .375, cols, xyz, plan['path'][r])
            if first[f, r] != 'UNKNOWN':
                continue
            left = seg.possible(axis, cols, xyz)
            path, halt = [np.unpackbits(plan[t][r], count=len(left)).astype(bool)
                          for t in ('path', 'halt')]
            grant[f, r] = start['grant'][i, s, j, -1] or not (halt & left).any()
            if not grant[f, r]:
                continue
            m = int(grant[f, :r].sum())
            active = renew.carry(j, .75, .625, left & path, .375)
            focus = renew.c.priority(a, pred, i, s, j, xyz)['near']
            columns = renew.choose(axis, active, focus, 64)[0]
            packed = np.packbits(active)
            require(np.array_equal(columns, plans[prefix+'columns'][m])
                    and np.array_equal(packed, plans[prefix+'path'][m]), 'second plan')
            order, features = menu(a, pred, rows[r], columns, cols, xyz, active)
            pattern = ordinal.fingerprint(dict(axis=np.asarray(axis), length=np.array([j]),
                                               columns=columns, active=packed))
            items.append(dict(index=[f, r, m], family=i//36, active=packed, columns=columns,
                              pattern=pattern, order=order, risk=pred['H_risk'][i, s, j], **features))
        require(np.array_equal(np.flatnonzero(grant[f]), plans[prefix+'index']), 'second license')
    require(len(items) == 214 and (first == 'UNKNOWN').sum() == 375, 'D3 counts')
    return start, dict(rows=rows, first=first, grant=grant,
                       **{key: np.stack([it[key] for it in items]) for key in items[0]})


def scans(source, data, ids):
    """Decode only authorized rows. The integrity hash and ZIP transport scan extra bytes."""
    blob = _checked(source/'decisions.npz', check(source, D3)['decisions'])
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for f, scene in enumerate(SCENES):
            here = ids[data['index'][ids, 0] == f]
            with archive.open(scene+'_near_renew__xyz.npy') as member:
                rows = opportunity.requested_rows(member, data['index'][here, 2])
                yield from zip(here, rows, strict=True)


def verifier(start, data, n, xyz):
    r = data['index'][n, 1]
    i, s, j = data['rows'][r]
    axis = tuple(start['axes'][i, s])

    def evaluate(slots):
        return seg.verify(axis, j, .75, .625, data['columns'][n, slots],
                          xyz[slots], data['active'][n])[0]
    return evaluate


def replay(source, start, data, ids):
    """All five counterfactual sets are scored separately, with no cross-set observations."""
    result = {}
    for n, xyz in scans(source, data, ids):
        verify = verifier(start, data, n, xyz)
        result[n] = [[verify(order[:k]) for order in data['order'][n]] for k in BUDGETS]
    require(list(result) == ids.tolist(), 'row access')
    return np.array(list(result.values()))


def decide(data, held, training, answers):
    require(np.array_equal(training, np.flatnonzero(data['family'] != held))
            and answers.shape == (len(training), len(BUDGETS), len(MENU)), 'training fold')
    test = np.flatnonzero(data['family'] == held)
    models = {}
    scores = []
    for b, k in enumerate(BUDGETS):
        preds = []
        for tag in LEARN:
            key = f'{tag}_{k}'
            x = data[key]
            w = ridge(x[training], answers[:, b] != 'UNKNOWN')
            models[key] = w
            preds.append(x[test] @ w[1:] + w[0])
        scores.append(np.stack(preds, axis=1))
    return dict(train=training, test=test, scores=np.stack(scores, axis=1), **models)


def arms(scores, risk):
    """Every arm consumes exactly k columns when on. Early stop retains UNKNOWN."""
    n = len(scores)
    require(scores.shape == (n, len(LEARN), len(MENU)) and np.isfinite(scores).all(), 'scores')
    always = np.ones(n, bool)
    choice = {name: np.full(n, v, int) for v, name in enumerate(MENU)}
    choice.update({tag: scores[:, m].argmax(1) for m, tag in enumerate(LEARN)})
    gates = {tag: scores[:, m].max(1) >= THRESHOLD for m, tag in enumerate(LEARN)}
    result = {tag: (always, col) for tag, col in choice.items()}
    result.update({'matched_'+tag: (gates['H'], col) for tag, col in choice.items()})
    result.update({'stop_'+tag: (gates[tag], choice[tag]) for tag in LEARN})
    result.update(risk=(risk >= THRESHOLD, choice['plan']), no_second=(~always, choice['plan']))
    return result


def witnesses(bits, k, minimum):
    """Exact same-price PASS vs UNKNOWN witnesses when the full scan has no hit."""
    require(0 < k <= len(bits), 'price')
    if minimum is None or len(minimum) > k or bits.shape[1] == 0:
        return None
    weak = bits.sum(0).argmin()
    miss = np.flatnonzero(~bits[:, weak])
    if len(miss) < k:
        return None
    win = essential.extend(minimum, np.arange(len(bits)))[:k]
    require(bits[win].any(0).all() and not bits[miss[:k]].any(0).all(), 'witness error')
    return np.array([win, miss[:k]])


def hindsight(source, start, data, response):
    """No data from this pass is used by the folds or dispatch."""
    n = len(data['index'])
    ids = np.arange(n)
    out = dict(price=np.full(n, -1), full=np.empty(n, 'U7'))
    for k in BUDGETS:
        out[str(k)] = np.full((n, 2, k), -1)
    for t, xyz in scans(source, data, ids):
        verify = verifier(start, data, t, xyz)
        full = out['full'][t] = verify(np.arange(64))
        # C23-G reports no D3 near_renew rejection on this exact panel.
        require(full in ('PASS', 'UNKNOWN') and np.all((response[t] == full)
                | (response[t] == 'UNKNOWN')), 'D3 subset contract')
        if full == 'UNKNOWN':
            continue
        r = data['index'][t, 1]
        i, s, _ = data['rows'][r]
        cells = np.flatnonzero(np.unpackbits(data['active'][t], count=len(renew.grid())))
        bits = retain.exclusions(tuple(start['axes'][i, s]), data['columns'][t], xyz, cells)
        minimum = essential.minimum(bits)
        out['price'][t] = len(minimum)
        for k in BUDGETS:
            pair = witnesses(bits, k, minimum)
            if pair is not None:
                require(verify(pair[0]) == 'PASS' and verify(pair[1]) == 'UNKNOWN', 'physical witness')
                out[str(k)][t] = pair
    original = retain.read(source, 'decisions', [s+'_near_renew__state' for s in SCENES])
    for f, scene in enumerate(SCENES):
        state = start['initial'].copy()
        state[tuple(data['rows'].T)] = data['first'][f]
        use = data['index'][:, 0] == f
        state[tuple(data['rows'][data['index'][use, 1]].T)] = out['full'][use]
        require(np.array_equal(state, original[scene+'_near_renew__state']), 'full D3 comparison')
    return out


def physical(start, data, truth, f, ids, use, answer, k):
    rows = data['rows']
    loc = tuple(rows.T)
    state = start['initial'].copy()
    state[loc] = data['first'][f]
    where = tuple(rows[data['index'][ids, 1]].T)
    require((state[where] == 'UNKNOWN').all() and (use | (answer == 'UNKNOWN')).all(),
            'ineligible or unpaid decision')
    state[where] = answer
    q = np.full(state.shape, -1.)
    q[loc] = .5
    q[where] = np.where(use, .75, .5)
    index = np.where(q < 0, 0, np.searchsorted(seg.TICKS, q)+1)
    backup = np.take_along_axis(truth['stopped'][f], index[..., None], -1)[..., 0]
    gap = truth['gap'][f]
    actual = np.where(state == 'PASS', gap, backup)
    ratio = np.where(state == 'PASS', 1., np.where(q < 0, 0., q+.125))
    y = np.where(gap < -seg.EPS, 'PENETRATION', np.where(gap > seg.EPS, 'FREE', 'CONTACT'))
    counts = seg.clearance.metrics(y, start['initial'], state)
    counts.update(n=int(state.size), first=len(rows), licensed=len(ids), second=int(use.sum()),
                  columns=int(416*state.size+64*len(rows)+k*use.sum()),
                  second_pass=int((answer == 'PASS').sum()), second_reject=int((answer == 'REJECT').sum()),
                  early_stop=int((~use).sum()), execution_penetrations=int((actual < -seg.EPS).sum()),
                  late=int((q[loc] > truth['last'][f][loc]+1.e-10).sum()),
                  invalid_backup=int((backup[loc] < -seg.EPS).sum()),
                  min_gap=float(actual.min()), metres=float((ratio*seg.d.LENGTHS).sum()))
    return counts, state, actual


def summary(start, data, decisions, response, oracle, truth):
    result = {}
    rows = data['rows'][data['index'][:, 1]]
    traces = dict(rows=rows, branches=data['index'][:, 0], **truth)
    failure = False
    for b, k in enumerate(BUDGETS):
        stats = {}
        for f, scene in enumerate(SCENES):
            ids = np.flatnonzero(data['index'][:, 0] == f)
            possible = (oracle['price'][ids] >= 0) & (oracle['price'][ids] <= k)
            different = oracle[str(k)][ids, 0, 0] >= 0
            varied = np.any(response[ids, b] != response[ids, b, :1], axis=1)
            require((~varied | different).all(), 'menu outside oracle')
            examples = [dict(row=rows[t].tolist(), price=int(oracle['price'][t]),
                             passed=data['columns'][t, oracle[str(k)][t, 0]].tolist(),
                             pending=data['columns'][t, oracle[str(k)][t, 1]].tolist())
                        for t in ids[different][:2]]
            stats[scene] = dict(licensed=len(ids), full_pass=int((oracle['full'][ids] == 'PASS').sum()),
                                possible=int(possible.sum()), same_price_difference=int(different.sum()),
                                patterns=len(set(data['pattern'][ids[different]])),
                                by_family=np.bincount(data['family'][ids[different]], minlength=3).tolist(),
                                menu_difference=int(varied.sum()), examples=examples, policies={})
            outcomes = {}
            for tag, (all_paid, choice) in decisions[k].items():
                paid = all_paid[ids]
                picked = choice[ids]
                answer = np.where(paid, response[ids, b, picked], 'UNKNOWN')
                counts, state, actual = physical(start, data, truth, f, ids, paid, answer, k)
                failure |= any(counts[key] for key in ('unsafe', 'normal_reject', 'late',
                                                        'execution_penetrations', 'invalid_backup'))
                stats[scene]['policies'][tag] = counts
                outcomes[tag] = answer == 'PASS'
                key = f'{k}_{scene}_{tag}'
                traces[key] = state
                traces[key+'_actual'] = actual
            for tag, passed in outcomes.items():
                baseline = 'matched_H' if tag.startswith('matched_') else 'H'
                if tag.startswith('stop_') or tag in ('risk', 'no_second'):
                    continue
                gain = outcomes[baseline] & ~passed
                loss = passed & ~outcomes[baseline]
                stats[scene]['policies'][tag].update(
                    H_gain=int(gain.sum()), H_loss=int(loss.sum()),
                    gain_families=np.bincount(data['family'][ids[gain]], minlength=3).tolist(),
                    loss_families=np.bincount(data['family'][ids[loss]], minlength=3).tolist())
        result[str(k)] = stats
    return result, traces, failure


def main(out, source, scored):
    start, data = prepare(source, scored)
    pins = dict(parent=D3, history=HISTORY)

    def seal(name, arrays):
        pins[name] = seg.d.seal(out/(name+'.npz'), arrays)

    seal('prefix', data)
    family = data['family']
    require(np.array_equal(np.unique(family), np.arange(3)), 'fold labels')
    scores = np.empty((len(family), len(BUDGETS), len(LEARN), len(MENU)))
    for held in range(3):
        train = np.flatnonzero(family != held)
        labels = replay(source, start, data, train)
        model = decide(data, held, train, labels)
        scores[model['test']] = model['scores']
        seal(f'fold_{held}', dict(**model, train_answers=labels))
    decisions = {k: arms(scores[:, b], data['risk']) for b, k in enumerate(BUDGETS)}
    seal('dispatch', {f'{k}_{name}': np.column_stack([gate, choice])
                      for k, plans in decisions.items() for name, (gate, choice) in plans.items()})
    response = replay(source, start, data, np.arange(len(family)))
    seal('responses', dict(states=response))
    oracle = hindsight(source, start, data, response)
    seal('oracle', oracle)
    truth = retain.read(source, 'scores', ('gap', 'stopped', 'last'))
    require(all(np.isfinite(x).all() for x in truth.values()), 'nonfinite physical measurements')
    result, traces, failure = summary(start, data, decisions, response, oracle, truth)
    seal('traces', traces)
    pins['summary'] = dump(out/'summary.json', dict(
        budgets=BUDGETS, menu=MENU, models=LEARN, threshold=THRESHOLD, scenes=SCENES,
        first_pending=int((data['first'] == 'UNKNOWN').sum()), results=result))
    require(not failure, 'unsafe replay, inspect traces')
    dump(out/'done.json', pins)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
