"""Post hoc M4 readout audit on sealed training-side predictions, without fitting.

python -B -m experiments.E4_68M_relations.witness_path OUT TRAIN EVAL SWAP
OUT/dependencies must pin the three done.json files. Only done.json is shareable.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest, mean, SHAPE, SIZE
from experiments.E4_68G_relations.feedback import seal
from . import intervene, witness_fit as fit, witness_score as score
from .witness_edit import EDIT
from .witness import ARMS

SEEDS = score.SEEDS
LEVELS = intervene.LEVELS
CAPTURE = '13c313a355346239480288a86f85919383a2248ecda93ccdeb006ab00536df54'


def receipt(out, folders):
    entries = [line.split(None, 1) for line in (out/'dependencies').read_text().splitlines()]
    pins, metadata = {}, []
    for role, folder in zip(('train', 'eval', 'swap'), folders, strict=True):
        manifest = folder/'done.json'
        pin = pins[role] = digest(manifest)
        check([s for s, path in entries if Path(path) == manifest] == [pin], role+' receipt')
        metadata.append(json.loads(manifest.read_bytes()))
    tr, ev, sw = metadata
    check(tr['geo'] == fit.GEO and tr['field'] == fit.FIELD and tr['steps'] == fit.wide.STEPS
          and tr['capture'] == CAPTURE and tr['target'] == fit.TARGET and tr['owners'] == fit.OWNERS
          and tr['public'] == score.PUBLIC and tr['dataset'] == fit.wide.DATA
          and tr['group'] == fit.wide.GROUP, 'train edition')
    check(ev['script'] == digest(Path(score.__file__)) and ev['train'] == sw['train'] == pins['train']
          and tr['arms'] == ev['arms'] == list(ARMS) and tr['seeds'] == ev['seeds'] == list(SEEDS)
          and ev['threshold'] == .5 and ev['components'] == 11 and sw['edit'] == EDIT
          and sw['levels'] == LEVELS and set(sw['panels']) == {'original', 'tight'}
          and all(ev['sources'][k] == tr[k] for k in ('public', 'target', 'owners', 'group', 'dataset')),
          'scoring editions')
    return pins, metadata


def verified(folder, meta, name):
    path = folder/name
    check(digest(path) == meta['files'][name], 'hash '+name)
    return path


def roster(rows, labels, panels):
    """Recover the exact case order, including unmatched rows and an empty tight panel."""
    code, component, aux = (labels[k] for k in ('code', 'component', 'aux'))
    y = code > 0
    event = np.arange(len(y))//3
    expected = set(zip(*np.where(y[:, None] & ~y[None, :] &
                                 (event[:, None, None] == event[None, :, None]))))
    ids = [(r['h'], r['k'], r['d']) for r in rows]
    check(len(ids) == len(expected) and set(ids) == expected, 'flip census')
    selected = dict(original=[], tight=[])
    blocks = dict(original=0, tight=0)
    cases = []
    for i, row in enumerate(rows):
        h, k, d = ids[i]
        stable = row['stable']
        check(row['parent'] == h//3 and component[h] == component[k]
              and code[h, d] == 2 and code[k, d] == 0 and len(stable) <= 1, 'flip identities')
        if stable:
            a, = stable
            check(2 <= a < code.shape[1] and a != d and y[h, a] == y[k, a]
                  and (code[h, a] == code[k, a] or sorted(code[[h, k], a]) == [1, 3]),
                  'stable identities')
        cases.append((int(component[h]), h, k, d, stable))
        if row['matched_control']:
            left, right = [np.asarray(row[j]['ids']) for j in ('matched', 'clear')]
            keep = row['indices_kept']
            check(len(left) == len(right) > 0 and len(np.unique(np.r_[left, right])) == 2*len(left)
                  and all((a >= 0).all() and (a < aux.shape[-1]).all() for a in (left, right))
                  and keep == sorted(set(keep)) and all(0 <= j < len(left) for j in keep),
                  'matching rows')
            for name, count in [('original', len(left)), ('tight', len(keep))]:
                if count:
                    selected[name].append(i)
                    blocks[name] += count
    for key, indices in selected.items():
        meta = panels[key]
        check(meta['n'] == len(indices) and meta['blocks'] == blocks[key]
              and meta['stable'] == sum(bool(cases[i][4]) for i in indices), 'panel census')
    return cases, selected


def laws(train, meta, arm, seed, component):
    """Use each held-out component's own readout, including the refit for unbound."""
    name = 'witness' if arm == 'unbound' else arm
    result = np.full((len(component), 3), np.nan)
    seen = np.zeros(len(component), int)
    for k in range(4):
        path = verified(train, meta, f'{name}_{seed}_{k}.pt')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        test = np.asarray(saved['test'])
        tr = np.setdiff1d(np.arange(len(component)), test)
        check((saved['seed'], saved['fold'], saved['arm']) == (seed, k, name)
              and len(test) and np.array_equal(saved['train'], tr)
              and np.array_equal(test, np.setdiff1d(np.arange(len(component)), tr))
              and not np.intersect1d(component[test], component[tr]).size, 'readout fold')
        law = saved['readout'][arm]
        w, bias = law['weight'].numpy(), law['bias'].numpy()
        check(w.shape == (2, 2) and (w >= 0).all() and bias.shape == (2,), 'readout coefficients')
        result[test] = [*w[0], bias[0]]
        seen[test] += 1
    check((seen == 1).all() and np.isfinite(result).all(), 'readout coverage')
    return result


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def decompose(log_support, marked, fixed, law):
    """Two groups. Average their exact marginal effects in both replacement orders.

    Evaluate each hybrid at the fixed marginal of the background recipient.
    This allocates any tiny row-wise fixed drift to the complement.
    """
    def evaluate(x, f):
        peak, total = x.max(-1), np.logaddexp.reduce(x, axis=-1)
        logit = law[:, 0]*peak + law[:, 1]*total + law[:, 2]
        risk = f + (1-f)*sigmoid(logit)
        return np.stack((peak, total, logit, risk))

    h, k = log_support
    high, low = evaluate(h, fixed[0]), evaluate(k, fixed[1])
    add = evaluate(np.where(marked, h, k), fixed[1])
    remove = evaluate(np.where(marked, k, h), fixed[0])
    local = ((high-remove)+(add-low))*.5
    other = ((high-add)+(remove-low))*.5
    check(np.allclose(local+other, high-low, atol=1.e-12, rtol=1.e-12), 'attribution sum')
    return high, low, local, other


def local_path(raw, aux, ids, law, arm):
    """Arrays have axes history side, swap pair, tile. All 90 pairs remain in order."""
    h, k, d = ids.T
    index = (np.stack((h, k)), d[None])
    point, avail = [raw[key][index].astype(float) for key in ('point', 'avail')]
    observed = (aux[h, d] == 1) & (aux[k, d] == 0)
    count = observed.sum(-1)
    fixed = sigmoid(raw['fixed'][index].astype(float))
    check(np.max(np.abs(fixed[0]-fixed[1])) < 1.e-5 and np.array_equal(law[h], law[k]),
          'history-invariant readout')
    effective = np.roll(point, point.shape[-1]//2, -1) if arm == 'unbound' else point
    mass = -np.logaddexp(0., -avail)-np.logaddexp(0., -effective)
    high, low, local, other = decompose(mass, observed, fixed, law[h])
    check(np.allclose(np.stack((high[-1], low[-1])), raw['risk'][index], atol=2.e-6, rtol=0),
          'frozen risk replay')

    def margin(x):
        sums = ((x[0]-x[1])*observed).sum(-1)
        return np.divide(sums, count, out=np.full(len(d), np.nan), where=count > 0)

    values = dict(point=margin(sigmoid(point)), read_point=margin(sigmoid(effective)),
                  avail=margin(sigmoid(avail)), product=margin(np.exp(mass)))
    for i, key in enumerate(('log_max', 'log_sum', 'logit', 'risk')):
        values[key] = high[i]-low[i]
        values['local_'+key] = local[i]
        values['other_'+key] = other[i]
    return values


def transitions(rows, valid, risk, ids):
    """Seed-mean products are means of products. Decisions use the saved OOF scale."""
    h, k, d = ids.T
    bad, good = risk[:, h, d], risk[:, k, d]
    point, product = rows['point'], rows['product']
    win, gain = point > 0, product > 0
    order = bad > good
    both = (bad >= .5) & (good < .5)
    items = dict(point_win=win, product_win=gain, point_win_product_loss=win & (product < 0),
                 point_win_product_tie=win & (product == 0), point_loss_product_win=(point < 0) & gain,
                 product_win_local_nonpositive=gain & (rows['local_risk'] <= 0),
                 local_win_order_failure=(rows['local_risk'] > 0) & ~order,
                 order_without_local=order & (rows['local_risk'] <= 0),
                 full_chain=win & gain & (rows['local_risk'] > 0) & both)
    rows.update({k: np.where(valid, v.astype(float), np.nan) for k, v in items.items()})
    rows.update(order=order.astype(float), both=both.astype(float))


def conditional(state):
    """Never clip zero cells. The probability and log odds have separate domains."""
    p, q = state[..., 0], state[..., 2]
    denom = p+q
    prob = np.divide(q, denom, out=np.full(q.shape, np.nan), where=denom > 0)
    logit = np.full(q.shape, np.nan)
    ok = (p > 0) & (q > 0)
    logit[ok] = np.log(q[ok])-np.log(p[ok])
    return prob, logit


def contrasts(values, stable, change):
    """Values [level, pair, version, history, command]. Keep BLOCK minus legal order."""
    gap = values[..., 0, :]-values[..., 1, :]
    matched = gap[:, :, 0]-gap[:, :, 1]
    clear = gap[:, :, 0]-gap[:, :, 2]
    net = matched-clear
    select = net[..., 0]-net[..., 1]
    result = dict(matched=matched[..., 0], clear=clear[..., 0], net=net[..., 0])
    for key, mask in [('all_stable', stable), ('unchanged', stable & ~change),
                      ('active_switch', stable & change)]:
        result[key+'_main'] = np.where(mask, net[..., 0], np.nan)
        result[key+'_stable'] = np.where(mask, net[..., 1], np.nan)
        result[key+'_selective'] = np.where(mask, select, np.nan)
    return result


def intervention(folder, meta, panel, cases, arm, labels, risk, state):
    """Audit all stored actions before selecting the primary and stable commands."""
    if not cases:
        empty = np.empty((len(LEVELS), 0, 3, 2, 2))
        return {key+'_'+k: v for key in ('risk', 'alarm', 'q0', 'logit')
                for k, v in contrasts(empty, np.zeros(0, bool), np.zeros(0, bool)).items()}
    histories = np.array([[r[1], r[2]] for r in cases])
    stable = np.array([bool(r[4]) for r in cases])
    acts = np.array([[r[3], r[4][0] if r[4] else r[3]] for r in cases])
    owner = labels['code'][histories, acts[:, 1:]]
    with np.load(verified(folder, meta, f'{panel}_{arm}.npz')) as z:
        r, s, oof = (z[k] for k in ('risk', 'state', 'oof'))
    shape = (len(SEEDS), len(cases), 3, 2, risk.shape[-1])
    check(r.shape == shape and s.shape == (*shape, 4) and np.isfinite(s).all()
          and ((r >= 0) & (r <= 1)).all() and (s >= 0).all()
          and np.allclose(s.sum(-1), 1, atol=1.e-6, rtol=0)
          and np.allclose(1-s[..., 0], r, atol=1.e-6, rtol=0)
          and np.array_equal(oof, risk[:, histories])
          and np.allclose(r[:, :, 0], oof, atol=1.e-5, rtol=0)
          and np.allclose(s[:, :, 0], state[:, histories], atol=1.e-5, rtol=0)
          and np.allclose(s[..., 0]+s[..., 2], (s[..., 0]+s[..., 2])[:, :, :1],
                          atol=2.e-6, rtol=0), 'intervention replay')
    data = np.concatenate((r[..., None], s), -1)
    check(intervene.report(data, cases, labels['code'], labels['contact'], arm)
          == meta['panels'][panel][arm], 'intervention aggregate')
    if arm == 'geometry':
        check(np.array_equal(data, np.broadcast_to(data[:, :, :1], data.shape)), 'geometry response')
    v = np.take_along_axis(data, acts[None, :, None, None, :, None], axis=4)
    prob = intervene.levels(v[..., 0])
    q0, logit = conditional(intervene.levels(v[..., 1:]))
    measures = dict(risk=prob, alarm=(prob >= .5).astype(float), q0=q0, logit=logit)
    return {key+'_'+k: v for key, x in measures.items()
            for k, v in contrasts(x, stable, owner[:, 0] != owner[:, 1]).items()}


def per_arm(train, swap, metadata, evaluation, labels, cases, selected, arm):
    tr, ev, sw = metadata
    ids = np.array([r[1:4] for r in cases])
    h, k, d = ids.T
    aux, code = labels['aux'], labels['code']
    valid = ((aux[h, d] == 1) & (aux[k, d] == 0)).any(-1)
    sums, paths, risks, states = {}, [], [], []
    for seed in SEEDS:
        with np.load(verified(train, tr, f'{arm}_{seed}.npz')) as z:
            raw = {key: z[key] for key in ('risk', 'fixed', 'state', 'point', 'avail')}
        r, s = raw['risk'], raw['state']
        check(r.shape == raw['fixed'].shape == SHAPE and s.shape == (*SHAPE, 4)
              and raw['point'].shape == raw['avail'].shape == aux.shape
              and all(x.dtype == np.float32 and np.isfinite(x).all() for x in raw.values())
              and (s >= 0).all() and ((r >= 0) & (r <= 1)).all()
              and np.allclose(s.sum(-1), 1., atol=1.e-6, rtol=0)
              and np.allclose(1-s[..., 0], r, atol=1.e-6, rtol=0)
              and np.allclose(s[..., 1]+s[..., 3], sigmoid(raw['fixed'].astype(float)),
                              atol=1.e-6, rtol=0), 'OOF probabilities')
        risks.append(r)
        states.append(s)
        for key in ('point', 'avail'):
            prob = sigmoid(raw[key].astype(float))
            if key not in sums:
                sums[key] = np.zeros_like(prob)
            sums[key] += prob
        law = laws(train, tr, arm, seed, labels['component'])
        paths.append(local_path(raw, aux, ids, law, arm))
    risk, state = np.stack(risks), np.stack(states)
    levels = intervene.levels(risk)
    check(np.array_equal(evaluation[arm+'_risk'], levels[-1])
          and np.array_equal(evaluation[arm+'_state'], intervene.levels(state)[-1])
          and all(np.array_equal(evaluation[arm+'_'+j], x/len(SEEDS)) for j, x in sums.items()),
          'evaluation ensemble')
    values = {}
    for key in paths[0]:
        v = np.stack([row[key] for row in paths])
        values[key] = np.concatenate((v, v.mean(0, keepdims=True)))
    transitions(values, valid, levels, ids)
    for i, name in enumerate(LEVELS):
        result = ev['methods'][arm][name]
        flip = result['local']['swap']['flip']
        check(int(values['order'][i].sum()) == result['paired']['switch_order']
              and int(values['both'][i].sum()) == result['paired']['both_correct']
              and int(valid.sum()) == flip['n']
              and int(values['point_win'][i, valid].sum()) == flip['local_win']
              and int(values['both'][i, valid].sum()) == flip['both'], 'local transfer replay')
    result = {'path': values}
    for panel, indices in selected.items():
        result[panel] = intervention(swap, sw, panel, [cases[j] for j in indices],
                                     arm, labels, risk, state)
    return result


def summarize(values, component):
    """Input axes level, case. A missing cell has no sign and no vote."""
    groups = np.unique(component)
    check(values.ndim == 2 and values.shape[1] == len(component) and not np.isinf(values).any(),
          'summary axes')
    result = {}
    for x in values:
        valid = np.isfinite(x)
        micro = x[valid]
        macro = np.array([x[valid & (component == c)].mean() for c in groups
                          if np.any(valid & (component == c))])
        item = dict(n=len(micro), missing=int((~valid).sum()), mean=mean(micro),
                    positive=int((micro > 0).sum()), negative=int((micro < 0).sum()),
                    tie=int((micro == 0).sum()), components=len(macro), macro=mean(macro),
                    positive_components=int((macro > 0).sum()), negative_components=int((macro < 0).sum()),
                    tied_components=int((macro == 0).sum()))
        for key, value in item.items():
            result.setdefault(key, []).append(value)
    return result


def tables(results, owner, private):
    """One shared case order for every arm and paired difference."""
    report = {}
    for panel, component in owner.items():
        table = report[panel] = {}
        keys = list(results['witness'][panel])
        matrix = np.stack([[results[arm][panel][key] for key in keys] for arm in ARMS])
        private[panel+'_values'] = matrix
        private[panel+'_keys'] = np.asarray(keys)
        private[panel+'_component'] = component
        for j, key in enumerate(keys):
            values = matrix[:, j]
            item = table[key] = {arm: summarize(v, component) for arm, v in zip(ARMS, values)}
            for arm, v in zip(ARMS[1:], values[1:]):
                item['vs_'+arm] = summarize(values[0]-v, component)
    return report


def main(out, train, evaluation, swap):
    pins, metadata = receipt(out, (train, evaluation, swap))
    _, ev, sw = metadata
    rows = json.loads(verified(swap, sw, 'roster.json').read_bytes())
    with np.load(verified(evaluation, ev, 'cases.npz')) as data:
        labels = {k: data[k] for k in ('code', 'component', 'contact', 'aux')}
        code, component, aux = (labels[k] for k in ('code', 'component', 'aux'))
        with np.load(verified(swap, sw, 'labels.npz')) as z:
            check(all(np.array_equal(labels[k], z[k]) for k in ('code', 'component', 'contact')),
                  'label agreement')
        check(code.shape == labels['contact'].shape == SHAPE and np.isin(code, np.arange(4)).all()
              and labels['contact'].dtype == bool and not (labels['contact'] & (code != 0)).any()
              and component.shape == (SHAPE[0],) and len(np.unique(component)) == ev['components']
              and np.array_equal(component[::3].repeat(3), component)
              and aux.shape == (*SHAPE, SIZE) and np.isin(aux, [-1, 0, 1]).all()
              and not ((aux == 1).any(-1) & (code < 2)).any(), 'label shapes and values')
        cases, selected = roster(rows, labels, sw['panels'])
        check(len(cases) == 90 and len(selected['original']) == 89, 'M4 denominator')
        results = {}
        for arm in ARMS:
            results[arm] = per_arm(train, swap, metadata, data, labels, cases, selected, arm)
            print('verified', arm, flush=True)
    ids = np.array([r[1:4] for r in cases])
    h, k, d = ids.T
    count = ((aux[h, d] == 1) & (aux[k, d] == 0)).sum(-1)
    owner = {'path': component[h]}
    private = dict(pairs=ids, labelled_blocks=count, stable=np.array([r[4][0] if r[4] else -1
                                                                     for r in cases]))
    roster_info = dict(path=dict(n=len(cases), labelled=int((count > 0).sum()),
                                 blocks=int(count.sum()), components=len(np.unique(component[h]))))
    for key, indices in selected.items():
        private[key+'_index'] = np.asarray(indices, dtype=int)
        owner[key] = component[h[indices]]
        meta = sw['panels'][key]
        roster_info[key] = dict(n=len(indices), unmatched=len(cases)-len(indices),
                                stable=meta['stable'], blocks=meta['blocks'],
                                components=len(np.unique(owner[key])))
    report = tables(results, owner, private)
    dest = out/'paths.npz'
    with open(dest, 'xb', opener=lambda path, flags: os.open(path, flags, 0o600)) as fp:
        np.savez_compressed(fp, **private)
    seal(out, scope='Post hoc M4 F3 grouped train predictions only. No action execution.',
         script=digest(Path(__file__)), sources=pins, arms=ARMS, levels=LEVELS, threshold=.5,
         roster=roster_info, results=report, files={dest.name: digest(dest)},
         summary='Each array follows levels. vs_X is witness minus X on common finite rows. '
                 'Macro is an equal mean of supported component means. Missing includes ineligible '
                 'controls and undefined conditional cells. Ties have zero difference.',
         path='BLOCK minus legal on one action. Point is raw. Read_point uses the effective '
              'address, shifted only in unbound. Product includes predicted availability. '
              'Tile margins average 1 to 0 labelled flips. Local and other split each aggregate '
              'by averaging both hybrid replacement orders. Other includes any fixed drift. '
              'Empty flip masks have undefined tile margins and zero local contribution. '
              'Logit is for activity given no fixed hazard. Full_chain requires positive point, '
              'product, local risk contribution and correct alarms on both ends.',
         edit='Matched and clear are original minus edited BLOCK to legal gaps. Net subtracts '
              'clear from matched. Selective subtracts stable net from primary net. Q0 is '
              'P01/(P00+P01), logit is log(P01/P00). Undefined cells are never clipped.',
         averaging='Path contributions and products average seed-specific values. Decisions use '
                   'mean saved probabilities before thresholding. Intervention q0 and logit use '
                   'the ensemble state probabilities before conditioning and differencing.',
         limits='Attribution uses labelled positions offline. Hybrids are score decompositions, '
                'not feasible histories. Conditional effects need not represent action-specific '
                'physics or calibrated probabilities. Stable union can conceal a source change.',
         private_axes='Each values array is arm, key, level, pair. Pair indices refer to the '
                      'original roster. NaN marks missing values. Component IDs stay private.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
