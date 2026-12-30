"""G9 private post-seal scoring. No purchases, fitting or candidate execution.

python -B -m experiments.E4_68G_relations.surface_swap OUT ROOT PREP CAP TARGET MAPPER TRAINED

Use the original G3/G8 physical masks for both two-way swaps. Controls are
paired within a seed, not averaged over folds. Only done.json is shareable.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations import learn as f
from experiments.E4_68F_relations.exchange import Pack, samples
from experiments.E4_68F_relations.score import comparisons, equal_alt
from .frozen import checkpoint, common_inputs
from .links import inputs, setup
from .mapped import same_fold
from .posterior import private_csv
from .surface import Surface, view, warning
from .switches import TARGETS


MAPPER = 'af39ba4ce67f2c2ca7135578fba59344c7c251a99dfd0237958781840c28eca8'
SHAPE = (39, 34)
STAGES = ('raw', 'motion')
CONTRASTS = (('true', 'shifted', 90, 62), ('matched', 'clear', 89, 61))


def validate_cases(cases, y, action):
    """Check identity and direction against every unlike-label action in the same parent."""
    expected = {(h, k, int(d)) for h in range(39) for k in range(h//3*3, h//3*3+3)
                for d in np.flatnonzero(y[h] & ~y[k])}
    keys = {(h, k, d) for _, h, k, d, *_ in cases}
    f.check(len(cases) == len(keys) == 90 and keys == expected, 'F flip roster')
    roster = {}
    for g, h, k, d, stable, masks, energy, bias, valid in cases:
        controls = [int(b if a == d else a) for a, b in equal_alt(action[h])
                    if d in (a, b) and y[h, b if a == d else a] == y[k, b if a == d else a]]
        f.check(g == h//3 == k//3 and stable == controls and len(stable) <= 1,
                'stable control identity')
        f.check(set(masks) in ({'true', 'shifted'}, {'true', 'shifted', 'matched', 'clear'})
                and np.array_equal(masks['shifted'], (masks['true']+780) % f.N), 'mask roster')
        for u in (energy, bias, valid):
            f.check(u.shape == (f.N,) and np.isfinite(u).all(), 'matching features')
        for name, ids in masks.items():
            f.check(ids.ndim == 1 and ids.dtype.kind in 'iu' and len(ids) > 0
                    and np.unique(ids).size == len(ids) and ((ids >= 0) & (ids < f.N)).all(),
                    'intervention addresses')
            roster[h, k, d, name] = stable[0] if stable else None
        if 'matched' in masks:
            a, b = masks['matched'], masks['clear']
            f.check(len(a) == len(b) and np.isin(a, masks['true']).all()
                    and not np.isin(b, masks['true']).any(), 'matched support')
    for name, _, count, adjusted in CONTRASTS:
        controls = [v for key, v in roster.items() if key[-1] == name]
        f.check(len(controls) == count and sum(v is not None for v in controls) == adjusted,
                'F stable or matched denominator')
    return roster


def predict(net, obs, image, edges, restore=False):
    state, forecast = net.encode(obs, image, edges, restore=restore)
    return net.knots(obs, state, forecast)


def exchange_pair(net, obs, image, edges, motion, anchor, address):
    """Swap raw HY in all five slots, or only the two already decoded knots."""
    ids = torch.as_tensor(address, device=motion.device, dtype=torch.long)
    changed = image.clone()
    changed[:, :, ids] = image[:, :, ids].flip(0)
    induced = predict(net, obs, changed, edges)
    direct = motion.clone()
    direct[:, ids] = motion[:, ids].flip(0)
    return torch.stack([warning(obs, m, anchor)[0] for m in (induced, direct)])


def replay_error(logit, motion, saved, ids):
    p = logit.sigmoid().cpu().numpy()
    m = motion.cpu().numpy()
    errors = np.array([np.max(np.abs(p-saved['risk'][ids])),
                       np.max(np.abs(m-saved['motion'][ids]))])
    f.check(torch.isfinite(logit).all() and np.isfinite(errors).all() and (errors < 1.e-5).all(), 'risk or motion replay')
    return errors


def effects(before, after, d, stable):
    """Logits are ordered BLOCK, legal. Positive means the original separation drops."""
    delta = before-after
    change = delta[0]-delta[1]
    control = None if stable is None else float(change[stable])
    return dict(original=float(before[0, d]-before[1, d]),
                edited=float(after[0, d]-after[1, d]),
                drop=float(delta[0, d]), rise=float(-delta[1, d]), effect=float(change[d]),
                stable_effect=control,
                selectivity=None if control is None else float(change[d]-control))


def pair_rows(net, prefix, cases, fold, bank, obs, edges, saved):
    rows, error = [], np.zeros(2)
    for g, h, k, d, stable, masks, energy, bias, valid in cases:
        if g % 4 != fold:
            continue
        ids = [h, k]
        pair, image = obs.subset(ids), bank[ids]
        links = tuple(x[ids] for x in edges)
        motion = predict(net, pair, image, links)
        base, _, anchor = warning(pair, motion)
        error = np.maximum(error, replay_error(base, motion, saved, ids))
        before = base.cpu().numpy().astype(float)
        names = list(masks)
        changed = torch.stack([exchange_pair(net, pair, image, links, motion, anchor, masks[name])
                               for name in names]).cpu().numpy().astype(float)
        f.check(np.isfinite(changed).all() and np.isfinite(before).all(), 'nonfinite swap logits')
        j = stable[0] if stable else None
        for name, versions in zip(names, changed, strict=True):
            address = masks[name]
            for kind, after in zip(STAGES, versions, strict=True):
                rows.append(dict(model=prefix, stage=kind, parent=g+1, fold=fold,
                                 h=h, k=k, d=d, stable=j, name=name, tiles=len(address),
                                 addresses=' '.join(map(str, address)),
                                 energy=float(energy[address].mean()), valid=float(valid[address].mean()),
                                 penalty=float(bias[address].mean()),
                                 overlap=len(np.intersect1d(address, masks['true'])),
                                 **effects(before, after, d, j)))
    return rows, error


def describe(rows, key, other=None):
    """All pairs contribute once. Give both pair-weighted and equal-parent summaries."""
    pairs = [(r['parent'], r[key] if other is None else r[key]-other[h][key])
             for h, r in rows.items() if r[key] is not None]
    v = np.asarray([value for _, value in pairs], dtype=float)
    f.check(len(v) > 0 and np.isfinite(v).all(), 'empty or invalid effect')
    groups = {p: [x for group, x in pairs if p == group] for p in sorted({p for p, _ in pairs})}
    parents = {p: float(np.mean(xs)) for p, xs in groups.items()}
    return dict(n=len(v), positive=int((v > 0).sum()), negative=int((v < 0).sum()),
                tie=int((v == 0).sum()), mean=float(v.mean()), median=float(np.median(v)),
                mean_abs=float(np.abs(v).mean()), parents=parents,
                counts={p: len(xs) for p, xs in groups.items()},
                macro=float(np.mean(list(parents.values()))))


def contrast(rows, roster):
    """Do not implicitly pool repeated seeds, folds, intervention types or missing controls."""
    f.check(len({(r['model'], r['stage']) for r in rows}) == 1, 'mixed intervention')
    keys = {(r['h'], r['k'], r['d'], r['name']): r['stable'] for r in rows}
    f.check(len(keys) == len(rows) and keys == roster, 'repeated or missing intervention')
    report = {}
    for first, second, n, adjusted in CONTRASTS:
        groups = []
        for name in (first, second):
            table = {(r['h'], r['k'], r['d']): r for r in rows if r['name'] == name}
            f.check(len(table) == n and sum(r['stable'] is not None for r in table.values())
                    == adjusted and all((r['selectivity'] is None) == (r['stable_effect'] is None)
                    == (r['stable'] is None) and r['fold'] == r['h']//3 % 4 for r in table.values()),
                    'paired denominator')
            groups.append(table)
            report[name] = {key: describe(table, key) for key in
                            ('effect', 'selectivity', 'drop', 'rise', 'stable_effect')}
        left, right = groups
        f.check(left.keys() == right.keys() and all(
            r['stable'] == right[k]['stable'] and r['tiles'] == right[k]['tiles']
            and r['parent'] == right[k]['parent'] == k[0]//3+1
            and r['original'] == right[k]['original'] for k, r in left.items()), 'paired join')
        report[first+'_vs_'+second] = {key: describe(left, key, right)
                                      for key in ('effect', 'selectivity')}
    return report


def compare_risk(action, y, contact, base, restored):
    """Before/after counts on the identical set, including normal contacts."""
    masks = dict(block=y, free=~(y | contact), contact=contact)

    def scores(p):
        result = dict(n=p.size, brier=float(((p-y)**2).mean()), missed=int((y & (p < .5)).sum()),
                      false_free=int((masks['free'] & (p >= .5)).sum()),
                      false_contact=int((contact & (p >= .5)).sum()))
        pairs = comparisons(action, y, contact, p)
        result.update(alt=pairs['alt'], swap=pairs['swap'], did=pairs['did'],
                      did_logit=pairs['logit']['did'])
        return result

    up = (base < .5) & (restored >= .5)
    down = (base >= .5) & (restored < .5)
    return dict(original=scores(base), restored=scores(restored),
                brier_change=float(((restored-y)**2-(base-y)**2).mean()),
                mean_abs_change=float(np.abs(restored-base).mean()),
                alerts={key: dict(n=int(mask.sum()), added=int((up & mask).sum()),
                                  removed=int((down & mask).sum())) for key, mask in masks.items()})


def restoration(prefix, action, y, contact, base, restored, records):
    f.check(all(x.shape == SHAPE and ((x >= 0) & (x <= 1)).all()
                for x in (base, restored)), 'invalid restoration')
    for h, d in np.ndindex(SHAPE):
        records.append(dict(model=prefix, parent=h//3+1, fold=h//3 % 4, h=h, d=d,
                            block=int(y[h, d]), contact=int(contact[h, d]),
                            original=base[h, d], restored=restored[h, d]))
    result = compare_risk(action, y, contact, base, restored)
    for key in ('original', 'restored'):
        summary = result[key]
        f.check([summary[k]['n'] for k in ('alt', 'swap', 'did')] == [208, 90, 62] and
                summary['did_logit']['total'] == 62, 'restoration comparisons')
    result['parents'] = {i//3+1: compare_risk(*(v[i:i+3] for v in
                         (action, y, contact, base, restored))) for i in range(0, 39, 3)}
    return result


def prequery_seal(trained, meta):
    path = trained/'prequery.json'
    f.check(f.sha(path) == meta['files'][path.name], 'prequery manifest')
    pre = json.loads(path.read_bytes())
    f.check(all(meta[k] == pre[k] for k in ('target', 'public', 'mapper')) and
            tuple(meta['seeds']) == f.SEEDS == (6801, 6802, 6803), 'prequery identity')
    for seed in f.SEEDS:
        prefix = f'surface_{seed}'
        for name in [f'blind_{prefix}.npz', *(f'{prefix}_{i}.pt' for i in range(4))]:
            f.check(meta['files'][name] == pre['files'][name], 'prequery digest')


def predictions(trained, meta, prefix):
    path = trained/(prefix+'.npz')
    f.check(f.sha(path) == meta['files'][path.name], 'prediction seal')
    with np.load(path, allow_pickle=False) as src:
        p, m = src['risk'], src['motion']
    f.check(p.shape == SHAPE and m.shape == (39, f.N, 2, 3)
            and ((p >= 0) & (p <= 1)).all() and np.isfinite(m).all(), 'pre-purchase arrays')
    blind = trained/('blind_'+path.name)
    f.check(f.sha(blind) == meta['files'][blind.name], 'blind prediction seal')
    with np.load(blind, allow_pickle=False) as src:
        f.check(np.array_equal(p, src['risk']) and np.array_equal(m, src['motion']),
                'prequery predictions changed')
    return dict(risk=p, motion=m)


@torch.no_grad()
def main(out, root, prep, capture, target, mapper, trained):
    device = setup()
    info = inputs(prep, capture)
    train = json.loads((trained/'done.json').read_bytes())
    seal = json.loads((mapper/'done.json').read_bytes())
    f.check(train['capture'] == seal['capture'] == f.sha(capture/'done.json') and
            train['public'] == seal['public'] == info['public'] and
            train['mapper'] == f.sha(mapper/'done.json') == MAPPER and
            train['target'] == f.sha(target) == TARGETS, 'surface input seals')
    prequery_seal(trained, train)
    with np.load(prep/'public.npz', allow_pickle=False) as public:
        obs = view(public, device)
    common, action = common_inputs(prep, device)  # frozen F matching covariates only
    bank = f.hidden(capture, info['index'], device)
    with np.load(target, allow_pickle=False) as labels:
        y, contact = labels['y'], labels['contact']
    f.check(y.shape == contact.shape == SHAPE and y.dtype == contact.dtype == bool
            and not (y & contact).any() and y.sum() == 345 and contact.sum() == 4
            and np.array_equal(action, np.repeat(action[::3], 3, axis=0)), 'F3 target roster')
    cases = list(samples(Pack(root), y, action, common, bank))
    roster = validate_cases(cases, y, action)
    del common
    maps = [same_fold(mapper, seal, 'hy', fold, device) for fold in range(4)]
    results, complete, records = {}, [], []
    probabilities = []
    for seed in f.SEEDS:
        prefix = f'surface_{seed}'
        saved = predictions(trained, train, prefix)
        seen = np.zeros(39, int)
        full_error, pair_error = np.zeros(2), np.zeros(2)
        base, restored = np.empty(SHAPE), np.empty(SHAPE)
        edits = []
        for fold, edges in enumerate(maps):
            net, test = checkpoint(trained, train, prefix, seed, 'surface', fold, device,
                                   factory=Surface)
            seen[test] += 1
            image, batch = bank[test], obs.subset(test)
            links = tuple(x[test] for x in edges)
            knots = predict(net, batch, image, links)
            old, _, anchor = warning(batch, knots)
            full_error = np.maximum(full_error, replay_error(old, knots, saved, test))
            reset = predict(net, batch, image, links, restore=True)
            new = warning(batch, reset, anchor)[0]
            f.check(torch.isfinite(new).all() and torch.isfinite(reset).all(),
                    'restored logits or motion')
            base[test] = old.sigmoid().cpu().numpy()
            restored[test] = new.sigmoid().cpu().numpy()
            del image
            rows, drift = pair_rows(net, prefix, cases, fold, bank, obs, edges, saved)
            edits.extend(rows)
            pair_error = np.maximum(pair_error, drift)
        f.check((seen == 1).all(), 'incomplete OOF surface replay')
        f.check(np.array_equal(base, saved['risk']) and full_error[1] == 0.,
                'full-fold replay changed')
        summary = {kind: contrast([r for r in edits if r['stage'] == kind], roster)
                   for kind in STAGES}
        complete.extend(edits)
        summary['restore'] = restoration(prefix, action, y, contact, base, restored, records)
        summary['replay'] = dict(risk=float(full_error[0]), motion_m=float(full_error[1]),
                                 pair_risk=float(pair_error[0]), pair_motion_m=float(pair_error[1]))
        summary['prediction'] = train['files'][prefix+'.npz']
        results[prefix] = summary
        probabilities.append((base, restored))
        print(prefix, summary['replay'], flush=True)
    mean = np.mean(probabilities, axis=0).astype(np.float32).astype(float)
    path = trained/'surface.npz'
    f.check(f.sha(path) == train['files'][path.name], 'ensemble seal')
    with np.load(path, allow_pickle=False) as src:
        f.check(np.array_equal(mean[0], src['risk']), 'ensemble replay')
    ensemble = restoration('mean', action, y, contact, *mean, records)
    f.check(len(complete) == 2148 and len(records) == 5304, 'scoring rows')
    files = {}
    for name, rows in [('interventions.csv', complete), ('restore.csv', records)]:
        private_csv(out/name, rows)
        files[name] = f.sha(out/name)
    result = dict(train=f.sha(trained/'done.json'), prequery=train['files']['prequery.json'],
                  mapper=train['mapper'], target=train['target'],
                  public=info['public'], capture=train['capture'], seeds=f.SEEDS, files=files,
                  results=results, restore_mean=ensemble, interventions=len(complete),
                  restore_rows=len(records), peak=torch.cuda.max_memory_allocated(),
                  reserved=torch.cuda.max_memory_reserved(), threshold=.5,
                  scope='F3 train only, before purchases. Local effects use BLOCK minus legal '
                        'logit separation before minus after. Restore changes incoming HY '
                        'content only, with the reverse link, geometry and weights frozen.')
    with (out/'done.json').open('x') as fp:
        json.dump(result, fp, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
