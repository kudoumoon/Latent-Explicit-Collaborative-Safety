"""M3. Offline scoring of sealed, grouped out-of-fold predictions on train only.

python -B -m experiments.E4_68M_relations.wide_score OUT DATA GROUP GEO HY TARGET
Only done.json is shareable. cases.npz and components.json.gz are private.
"""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import partition, wide
from .curve import SEEDS, METHODS, TARGET
from .expand import ORDER, TRAIN_ONLY, FAMILIES


ARMS = ('geometry', 'bound')
DOSES = wide.DOSES
SHAPE = (195, 34)
ERRORS = ('miss', 'false_free', 'false_contact')


def inputs(data, group, target):
    check(digest(data/'done.json') == wide.DATA and digest(group/'done.json') == wide.GROUP
          and digest(target) == TARGET, 'input editions')
    meta = json.loads((data/'done.json').read_bytes())
    split = json.loads((group/'done.json').read_bytes())
    check(meta['order'] == split['order_m'] == ORDER and meta['train_only'] == TRAIN_ONLY
          and meta['split'] == 'train' and split['prepared'] == wide.DATA
          and digest(data/'targets.npz') == meta['targets']
          and digest(data/'public.npz') == meta['public']
          and digest(group/'partition.npz') == split['files']['partition.npz'], 'train inputs')
    with np.load(data/'targets.npz') as z, np.load(data/'public.npz') as v:
        labels = {k: z[k] for k in (*partition.COLUMNS, 'y', 'contact')}
        action = v['action']
    y, contact = labels['y'], labels['contact']
    check(y.shape == contact.shape == SHAPE and y.dtype == contact.dtype == bool
          and not (y & contact).any() and action.shape == (*SHAPE, 3)
          and np.isfinite(action).all(), 'native labels and action')
    fold, linked, rows = partition.design(labels)
    expected = dict(fold=fold, linked=linked, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    with np.load(group/'partition.npz') as z:
        check(set(z.files) == set(expected) and all(np.array_equal(z[k], v)
              for k, v in expected.items()), 'component assignments')
    with np.load(target) as z:
        old = score.labels(z)
    check(np.array_equal(labels['family'] == 3, np.arange(len(y)) < 39)
          and all(np.array_equal(labels[k][:39], old[k]) for k in ('y', 'contact')), 'F3 prefix')
    labels.update(fold=fold, linked=linked)
    return action, labels, old, rows


def panels(labels):
    family, linked = labels['family'], labels['linked']
    core = family == 3
    return dict(core=core, linked=linked & ~core, remote=~linked, all=np.ones_like(core),
                **{k: family == int(k[1]) for k in FAMILIES if k != 'F3'})


def comparisons(action, y, group):
    """Orient one pair from BLOCK to legal. Events may be interleaved or four-way."""
    swap, alt = [], []
    for event in np.unique(group):
        ids = np.flatnonzero(group == event)
        bank = action[ids[0]]
        check(len(ids) in (3, 4) and (action[ids] == bank).all(), 'event size or actions')
        h, j, a = np.where(y[ids, None] & ~y[None, ids])
        swap.extend(zip(ids[h], a, ids[j], a))
        for a, b in score.equal_alt(bank):
            for h in ids[y[ids, a] != y[ids, b]]:
                bad, good = (a, b) if y[h, a] else (b, a)
                alt.append((h, bad, h, good))
    return {k: np.asarray(pairs, dtype=int).reshape(-1, 4)
            for k, pairs in [('swap', swap), ('alt', alt)]}


def manifest(folder, arm):
    meta = json.loads((folder/'done.json').read_bytes())
    check(meta['arm'] == arm and meta['seeds'] == list(SEEDS)
          and meta['dataset'] == wide.DATA and meta['group'] == wide.GROUP
          and meta['owners'] == wide.OWNERS and meta['link'] == wide.nested.LINK
          and meta['steps'] == wide.STEPS and len(meta['captures']) == (6 if arm == 'bound' else 0)
          and meta['target'] == TARGET and meta['doses'] == list(DOSES), 'training identity')
    check({f'{d}_{s}.npz' for d in DOSES for s in SEEDS} <= set(meta['files']), 'prediction roster')
    check(digest(folder/'plans.json') == meta['files']['plans.json'], 'plan hash')
    return meta


def replay(folder, groups, masks):
    plans = json.loads((folder/'plans.json').read_bytes())
    expected = {}
    for seed in SEEDS:
        for k, mask in enumerate(masks):
            for dose, steps in wide.schedule(groups, mask, seed, k).items():
                expected[f'{dose}_{seed}_{k}'] = [[u.tolist(), v.tolist()] for u, v in steps]
    check(plans == expected, 'training plan replay')


def read(path, pin):
    check(digest(path) == pin, 'prediction hash '+path.name)
    with np.load(path) as z:
        risk, state, site = (z[k] for k in ('risk', 'state', 'site'))
    check(risk.shape == SHAPE and state.shape == (*SHAPE, 4)
          and site.shape == (*score.SHAPE, len(score.TAPS)*score.SIZE), 'prediction shape')
    check(all(v.dtype.kind == 'f' and np.isfinite(v).all() for v in (risk, state, site)),
          'nonfinite or nonfloating prediction')
    check(((risk >= 0) & (risk <= 1)).all() and ((state >= 0) & (state <= 1)).all()
          and np.allclose(state.sum(-1), 1, rtol=0, atol=1e-6)
          and np.allclose(1-state[..., 0], risk, rtol=0, atol=1e-6), 'joint distribution')
    return risk, state, site


def predictions(folder, files, dose):
    """Use M2's float64 sums and float32 export before ranking or thresholding."""
    for i, seed in enumerate(SEEDS):
        key = f'{dose}_{seed}.npz'
        row = read(folder/key, files[key])
        if i == 0:
            sums = [x.astype(float) for x in row]
        else:
            for total, x in zip(sums, row, strict=True):
                total += x
        yield str(seed), row[0].astype(float), row[1], score.top_four(row[2])
        del row
    risk, state, site = [(v/len(SEEDS)).astype(np.float32) for v in sums]
    yield 'mean', risk.astype(float), state, score.top_four(site)


def measurements(labels, pairs, old, risk, picks):
    """Record the history and outcome of each eligible candidate or ordered pair."""
    y, contact = labels['y'], labels['contact']
    alarm = risk >= .5
    h, a = np.indices(y.shape)
    values = {'brier': (h.ravel(), ((risk-y)**2).ravel())}
    for key, mask, error in [('miss', y, ~alarm), ('false_free', ~(y | contact), alarm),
                             ('false_contact', contact, alarm)]:
        values[key] = (h[mask], error[mask])
        original = mask & (a == 0)
        values['original_'+key] = (h[original], error[original])
    for key, pair in pairs.items():
        i, a, j, b = pair.T
        bad, good = risk[i, a], risk[j, b]
        values[key+'_win'] = (i, bad > good)
        values[key+'_tie'] = (i, bad == good)
        values[key+'_both'] = (i, alarm[i, a] & ~alarm[j, b])
    proxy = old['proxy'].reshape(*old['kind'].shape, -1)
    rank = score.rank(proxy, picks)
    for kind, name in enumerate(('moving', 'static'), 1):
        use = (old['kind'] == kind) & proxy.any(-1)
        rows = np.where(use)[0]
        hit = rank[use] > 0
        values[name+'_hit4'] = (rows, hit)
        values[name+'_joint4'] = (rows, hit & alarm[:len(use)][use])
    return values, rank


def summarize(values, component, panel):
    """Keep zero-denominator groups in the ledger. Only a defined rate gets a vote."""
    ids, inverse = np.unique(component, return_inverse=True)
    micro, macro, denom, detail = {}, {}, {}, {}
    for key, (history, outcome) in values.items():
        keep = panel[history]
        ix, x = inverse[history[keep]], outcome[keep]
        n = np.bincount(ix, minlength=len(ids))
        total = np.bincount(ix, weights=x.astype(float), minlength=len(ids))
        valid = n > 0
        denom[key] = dict(n=len(x), components=int(valid.sum()))
        micro[key] = score.mean(x) if key == 'brier' else int(x.sum())
        macro[key] = score.mean(total[valid]/n[valid])
        detail[key] = dict(n=n.tolist(), total=total.tolist())
    return dict(micro=micro, macro=macro), denom, dict(ids=ids.tolist(), metrics=detail)


def paired(new, old, component, panel):
    """Count matched repairs and regressions in the natural direction of each outcome."""
    result = {}
    for key, (rows, current) in new.items():
        if key.endswith('_tie'):
            continue
        reference, previous = old[key]
        check(np.array_equal(rows, reference), 'unpaired outcomes')
        mask = panel[rows]
        change = current[mask].astype(float) - previous[mask]
        if key == 'brier':
            ids = component[rows[mask]]
            delta = [float(change[ids == j].mean()) for j in np.unique(ids)]
            result.update(brier_delta=score.mean(change), macro_brier_delta=score.mean(delta),
                          better_components=sum(v < 0 for v in delta),
                          worse_components=sum(v > 0 for v in delta),
                          tied_components=sum(v == 0 for v in delta))
        else:
            if key.removeprefix('original_') in ERRORS:
                change = -change
            result[key] = dict(gain=int((change > 0).sum()), loss=int((change < 0).sum()))
    return result


def contrasts():
    for arm in ARMS:
        for new, old in [('remote', 'core'), ('all', 'remote'), ('all', 'core')]:
            yield (arm, new), (arm, old)
    for dose in DOSES:
        yield ('bound', dose), ('geometry', dose)


def report(folders, manifests, panels_by_name, labels, pairs, old):
    component = labels['component']
    cases = dict(**labels, **pairs, kind=old['kind'], available=old['proxy'].any(axis=(-1, -2)))
    scores, denom, details, outcomes = {}, {}, {}, {}
    for arm, folder in folders.items():
        scores[arm] = {}
        for dose in DOSES:
            bank = scores[arm][dose] = {}
            for seed, risk, state, picks in predictions(folder, manifests[arm]['files'], dose):
                tag = f'{arm}_{dose}_{seed}'
                values, rank = measurements(labels, pairs, old, risk, picks)
                cases.update({tag+'_'+k: v for k, v in dict(risk=risk, state=state,
                                                           picks=picks, rank=rank).items()})
                bank[seed], details[tag], outcomes[arm, dose, seed] = {}, {}, values
                for name, panel in panels_by_name.items():
                    # Proxies exist only in the F3 panel. Never score additional rows as misses.
                    if name != 'core':
                        selected = {k: v for k, v in values.items()
                                    if not k.startswith(('moving_', 'static_'))}
                    else:
                        selected = values
                    stats, support, groups = summarize(selected, component, panel)
                    check(support == denom.setdefault(name, support), 'changed denominator')
                    bank[seed][name] = stats
                    details[tag][name] = groups
                if seed == 'mean':
                    print(arm, dose, bank[seed]['core']['micro'], flush=True)
    changes = {}
    for new, old_key in contrasts():
        name = '_'.join(new)+'_vs_'+'_'.join(old_key)
        changes[name] = {}
        for seed in METHODS:
            changes[name][seed] = {}
            for key, panel in panels_by_name.items():
                ref = outcomes[(*old_key, seed)]
                use = {k: outcomes[(*new, seed)][k] for k in denom[key]}
                changes[name][seed][key] = paired(use, ref, component, panel)
    return scores, denom, changes, details, cases


def save_private(out, details, changes, cases):
    def private(path, flags):
        return os.open(path, flags, 0o600)

    table, arrays = out/'components.json.gz', out/'cases.npz'
    with open(table, 'xb', opener=private) as fp:
        with gzip.GzipFile(fileobj=fp, mode='wb', mtime=0) as stream:
            stream.write(json.dumps(dict(components=details, paired=changes), allow_nan=False).encode())
    with open(arrays, 'xb', opener=private) as fp:
        np.savez_compressed(fp, **cases)
    return {p.name: digest(p) for p in (table, arrays)}


def main(out, data, group, geo, hy, target):
    action, labels, old, masks = inputs(data, group, target)
    folders = dict(zip(ARMS, (geo, hy), strict=True))
    manifests = {arm: manifest(path, arm) for arm, path in folders.items()}
    plans = manifests['geometry']['files']['plans.json']
    check(plans == manifests['bound']['files']['plans.json'], 'different training plans')
    replay(geo, labels['group'], masks)
    subsets = panels(labels)
    component = labels['component']
    roster = {name: dict(histories=int(mask.sum()), events=len(np.unique(labels['group'][mask])),
                         components=len(np.unique(component[mask]))) for name, mask in subsets.items()}
    check([roster[k]['histories'] for k in ('core', 'linked', 'remote')] == [39, 52, 104]
          and roster['all']['components'] == 35 and roster['all']['events'] == 61, 'panel coverage')
    pairs = comparisons(action, labels['y'], labels['group'])
    for pair in pairs.values():
        check(all((mask[pair[:, 0]] == mask[pair[:, 2]]).all() for mask in subsets.values())
              and (component[pair[:, 0]] == component[pair[:, 2]]).all(), 'cross-panel comparison')
    scores, denom, changes, details, cases = report(folders, manifests, subsets, labels, pairs, old)
    check([denom['core'][k]['n'] for k in ('miss', 'false_free', 'false_contact', 'swap_win',
           'alt_win', 'moving_hit4', 'static_hit4')] == [345, 977, 4, 90, 208, 78, 20],
          'F3 reference counts')
    files = save_private(out, details, changes, cases)
    seal(out, scope='HSSD Diverse train only, grouped out-of-fold. No independent test or execution.',
         order_m=ORDER, dataset=wide.DATA, group=wide.GROUP, target=TARGET, plans=plans,
         training={arm: digest(path/'done.json') for arm, path in folders.items()},
         script=digest(Path(__file__)), seeds=SEEDS, doses=DOSES, steps=wide.STEPS, threshold=.5,
         averaging='Mean probabilities and mean site logits across seeds before decisions and ranks.',
         units='Micro counts except mean Brier. Macro averages component rates with nonzero n.',
         comparisons='BLOCK vs legal. swap changes history within event. alt compares equal-length '
                     'distinct ALT vectors. Win is strict. Both requires correct alarms at both ends.',
         localization=dict(panel='core = F3', taps=score.TAPS,
                           moving49=int((old['kind'] == 1).sum()), static49=int((old['kind'] == 2).sum()),
                           missing49=int(((old['kind'] == 0) & old['y']).sum()),
                           joint4='Top-four proxy hit and alarm. Denominator requires a sampled proxy.'),
         transfer='Paired seed means. Gain repairs an error or adds a success. Loss is the reverse. '
                  'Brier delta is first minus second. Per-seed transfers and component sums are private.',
         roster=roster, denominators=denom, scores=scores,
         paired={k: v['mean'] for k, v in changes.items()}, files=files)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
