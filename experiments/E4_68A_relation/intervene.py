"""Post-seal C5 sibling exchanges on the held family's CPU reader. No fitting."""
import json
from pathlib import Path

import numpy as np

from experiments.E4_67C11_value.intake import digest
from wms.safemove import require
from . import contrast


def variants(raw, geo, score, proof, last):
    """Axes 0 and 1 are the dangerous and normal recipients. Inputs use fold units."""
    require(raw.shape[:5] == (2, 9, 4, 2, 2) and geo.shape[0] == 2
            and geo.shape[2:] == (9, 12) and np.array_equal(geo[0, ..., -2:], geo[1, ..., -2:]),
            'different movements')
    require(proof.shape == last.shape == score.shape == (9,) and proof.any()
            and (last | ~proof).all() and np.isfinite(score).all(), 'source mask')
    arms = {'base': (raw, geo), 'H': (raw[::-1], geo), 'geometry': (raw, geo[::-1]),
            'both': (raw[::-1], geo[::-1])}
    for layer, name in enumerate(('B15', 'B33')):
        x = raw.copy()
        x[..., layer, :] = raw[::-1, ..., layer, :]
        arms[name] = x, geo

    def patch(name, position, fraction=1.):
        x = raw.copy()
        y = raw[:, position]
        x[:, position] = y[::-1] if fraction == 1. else y+fraction*(y[::-1]-y)
        arms[name] = x, geo

    top = int(score.argmax())
    target = int(np.where(proof, score, -np.inf).argmax())
    size = np.linalg.norm((raw[0]-raw[1]).reshape(9, -1), axis=1)
    control = ~proof & (size > 0)
    meta = dict(top=top, top_hit=int(proof[top]), target=target, target_norm=float(size[target]),
                control=-1, control_norm=None, step=None, sole=-1,
                supports=int(proof.sum()), final_supports=int(last.sum()))
    patch('top', top)
    patch('target', target)
    patch('all_support', proof)
    if last.sum() == 1:
        meta['sole'] = int(last.argmax())
        patch('sole', meta['sole'])
    if control.any() and size[target] > 0:
        c = int(np.where(control, abs(size-size[target]), np.inf).argmin())
        step = float(min(size[target], size[c]))
        meta.update(control=c, control_norm=float(size[c]), step=step)
        patch('control', c)
        patch('equal_target', target, step/size[target])
        patch('equal_control', c, step/size[c])
    return arms, meta


def paired_rows(info, arms, logits):
    """Positive changes follow the donor's risk direction. Save both raw logits."""
    require(logits.shape[:2] == (len(arms), 2) and np.isfinite(logits).all(), 'exchange shape')
    z = dict(zip(arms, logits, strict=True))
    np.testing.assert_allclose(z['base'], z['both'][::-1], rtol=1.e-9, atol=1.e-10)
    np.testing.assert_allclose(z['H'], z['geometry'][::-1], rtol=1.e-9, atol=1.e-10)
    for i, direction in enumerate(('remove', 'add')):
        sign = 2*i-1
        base = float(z['base'][i, -1])
        for arm, val in z.items():
            after = float(val[i, -1])
            yield dict(info, direction=direction, arm=arm, before=base, after=after,
                       effect=sign*(after-base),
                       probability_effect=float(sign*(np.exp(-np.logaddexp(0., -after)) -
                                                       np.exp(-np.logaddexp(0., -base)))),
                       short_abs=float(abs(val[i, 0]-z['base'][i, 0])),
                       crossing=sign*(int(after >= 0)-int(base >= 0)))


def summarize(rows):
    group = {}
    for row in rows:
        group.setdefault(row['arm'], {})[row['pair'], row['direction']] = row
    result = {}
    for arm, pairs in group.items():
        idx = [i for i, d in pairs if d == 'remove']
        item = dict(n=len(idx), both_cross=sum(
            pairs[i, 'remove']['crossing'] == pairs[i, 'add']['crossing'] == 1 for i in idx))
        for direction in ('remove', 'add'):
            data = [pairs[i, direction] for i in idx]
            effect = np.array([r['effect'] for r in data])
            change = np.array([r['crossing'] for r in data])
            item[direction] = dict(correct_delta=int((effect > 0).sum()),
                changed_correct=int((change > 0).sum()), changed_wrong=int((change < 0).sum()),
                mean_logit=float(effect.mean()), median_logit=float(np.median(effect)),
                mean_probability=float(np.mean([r['probability_effect'] for r in data])))
            if arm == 'equal_target':
                item[direction]['selective'] = sum(
                    r['effect'] > max(abs(group['equal_control'][r['pair'], direction]['effect']),
                                      r['short_abs']) for r in data)
        result[arm] = item
    originals = [r for r in rows if r['arm'] == 'base' and r['direction'] == 'remove']
    return dict(n=len(originals), top_hit=sum(r['top_hit'] for r in originals),
                sole_at_final=sum(r['sole'] >= 0 for r in originals),
                matched=sum(r['control'] >= 0 for r in originals), arms=result)


def run(out, train_path, pin, capture_path, capture_pin, bank, ids, counts, truth):
    """Return evidence summaries and the per-exchange CSV digest."""
    import torch
    from . import train

    folder = Path(train_path)
    receipt = train.s.chosen.old.check(folder, pin)
    require(receipt['capture'] == capture_pin and receipt['mode'] == 'both'
            and receipt['seed'] == 6801 and receipt['epochs'] == train.EPOCHS
            and receipt['seg'] == train.SEG and receipt['cache'] == train.s.CACHE
            and receipt['module'] == digest(train.net.__file__)
            and digest(folder/'fits.json') == receipt['fits']
            and digest(folder/'predictions.npz') == receipt['predictions'], 'sealed both 6801')
    fits = json.loads((folder/'fits.json').read_bytes())
    _, groups = contrast.validate(ids, counts, truth)
    raw, geom, index = train.inputs(Path(capture_path), capture_pin, Path(bank))
    require(np.array_equal(index, ids), 'capture address binding')
    with np.load(folder/'predictions.npz', allow_pickle=False) as pred:
        risk = np.logaddexp.accumulate(pred['neutral_hazard'][:, :, 0], axis=1)
        site = np.logaddexp.accumulate(pred['neutral_source'][:, :, 0], axis=1)
    rows = []
    with torch.no_grad():
        for fold in range(6):
            entry = fits[str(fold)]
            file = folder/f'fold{fold}.pt'
            held = np.flatnonzero(train.s.chosen.old.FOLD == fold).tolist()
            require(entry['held'] == held and digest(file) == entry['weights'], 'held checkpoint')
            model, ck = train.reload(file)
            require((ck['mode'], ck['seed'], ck['epochs'], ck['fold']) ==
                    ('both', 6801, train.EPOCHS, fold), 'checkpoint identity')
            for pair, ((p, side, j), (n, other, length)) in enumerate(groups['event']):
                if p not in held:
                    continue
                require(n in held and p//7 == n//7 and (side, j) == (other, length), 'pair')
                event = 'remove' if p % 7 == 0 else 'move'
                require((p % 7, n % 7) == ((0, side+1) if event == 'remove' else (side+5, 0)),
                        'event orientation')
                ix = [2*p+side, 2*n+side]
                x, g = train.normalize(raw[ix].double(), geom[ix, :j+1], ck['stats'])
                arms, info = variants(x.numpy(), g.numpy(), site[ix[0], j],
                                      counts[p, side, j] > 0, counts[p, side, -1] > 0)
                batch = [torch.from_numpy(np.concatenate(v)) for v in zip(*arms.values())]
                state = model.observe(*batch)
                flags = torch.zeros(state.shape[:-1], dtype=torch.bool)
                hazard, source, _, _ = model.read(state, flags)
                z = hazard[..., 0].logcumsumexp(1).numpy().reshape(len(arms), 2, j+1)
                np.testing.assert_allclose(z[0], risk[ix, :j+1], rtol=1.e-8, atol=1.e-9)
                np.testing.assert_allclose(source[:2, :, 0].logcumsumexp(1).numpy(),
                                           site[ix, :j+1], rtol=1.e-8, atol=1.e-9)
                info.update(pair=pair, fold=fold, danger=int(p), normal=int(n), side=int(side),
                            metres=contrast.METRES[j], event=event)
                for k in ('target', 'top', 'control', 'sole'):
                    info[k+'_tile'] = int(ids[p, side, info[k]]) if info[k] >= 0 else -1
                rows.extend(paired_rows(info, arms, z))
    report = {'all': summarize(rows)}
    for event in ('remove', 'move'):
        report[event] = summarize([r for r in rows if r['event'] == event])
    require([report[k]['n'] for k in ('all', 'remove', 'move')] == [96, 60, 36], 'pair counts')
    report['scope'] = (
        'Offline sibling exchanges. Both directions reuse each pair. H and reverse geometry '
        'create the same hybrid. A hybrid can be outside the observed distribution. '
        'Both replaces all inputs and checks the donor endpoint. Its crossing count is limited '
        'by baseline classification and does not bound hybrid changes. Top uses the dangerous '
        'prior. Target, control, sole and all_support use measured labels only after prediction. '
        'Sole requires one supporting tile at 0.8 m. Equal arms match fold-normalized L2, '
        'without matching prior geometry. No intervention establishes physical causation.')
    name = 'interventions.csv'
    return report, {name: contrast.write(Path(out)/name, rows)}
