"""M7c. CPU intervention on sealed F3 development predictions, downstream of HY.

python -B -m experiments.E4_68M_relations.material_exchange OUT TRAIN CLOCK PREP TARGET OWNERS GROUP DATA
Pin TRAIN and CLOCK receipts in OUT/dependencies. Only done.json is public.
"""
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68G_relations.surface import view
from . import material_score as ms, witness_score
from .material_fit import CLOCK
from .material_model import ARMS, clearance, concern
from .train import f
from .witness import readout
from .witness_edit import checkpoint

FIELDS = ('motion', 'source', 'both')
OUTCOMES = ('active', 'risk')
SUPPORT_ATOL, SUPPORT_RTOL, PROB_ATOL = 2.e-5, 2.e-6, 1.e-5


def match(distance, active, valid):
    """Minimum sum of absolute differences in one dimension, without replacement.

    An optimal matching can be sorted on both sides. Each row holds the minimum
    cost ending at each control index, and backtracking picks the earliest tie.
    Leave the entire control unavailable if it cannot match every active site.
    """
    check(active.dtype == valid.dtype == bool and not (active & ~valid).any()
          and np.isfinite(distance[valid]).all(), 'matching sites')
    left, right = np.flatnonzero(active), np.flatnonzero(valid & ~active)
    ids = np.full(len(active), -1, int)
    if not len(left) or len(left) > len(right):
        return ids
    left = left[np.argsort(distance[left], kind='stable')]
    right = right[np.argsort(distance[right], kind='stable')]
    cost = np.abs(distance[left, None].astype(float) - distance[right])
    for i in range(1, len(left)):
        cost[i, 0] = np.inf
        cost[i, 1:] += np.minimum.accumulate(cost[i-1, :-1])
    end = len(right)
    for i in reversed(range(len(left))):
        end = int(cost[i, :end].argmin())
        ids[left[i]] = right[end]
    return ids


def alternative(action, free, dispatch):
    """Lowest directional cosine among equal-length, distinct FREE movements."""
    candidates = [int(b if a == dispatch else a) for a, b in score.equal_alt(action)
                  if dispatch in (a, b)]
    choices = []
    u = action[dispatch].astype(float)
    for b in candidates:
        v = action[b].astype(float)
        if free[b]:
            cosine = (u @ v)/(np.linalg.norm(u)*np.linalg.norm(v))
            if cosine < 1.-1.e-9:
                choices.append((cosine, b))
    return min(choices)[1] if choices else -1


def distances(frame, motion):
    # As in M7b, bound the working set of the analytic capsule sweep.
    return torch.cat([clearance(frame.xyz[i:i+6, -1], motion[i:i+6],
                                frame.plane[i:i+6], frame.actions[i:i+6])
                      for i in range(0, len(motion), 6)])


def panel(frame, mask, swap, code, contact, component, fold):
    """Select all sites before consulting any prediction, including for the other action."""
    for x in (frame.xyz[:, -1], frame.valid[:, -1], frame.plane, frame.actions):
        check(torch.equal(x, x[::3].repeat_interleave(3, 0)), 'different terminal geometry')
    check(np.array_equal(mask, mask[::3].repeat(3, 0)), 'different terminal masks')
    h, a, k, b = swap.T
    check(np.array_equal(a, b) and (h//3 == k//3).all() and (fold[h] == fold[k]).all()
          and (code[h, a] == 2).all() and (code[k, b] == 0).all(), 'pair order or fold')
    active, valid = mask[h], frame.valid[h, -1].numpy()
    event = frame.subset(slice(None, None, 3))
    zero = event.xyz.new_zeros((len(event.xyz), 3, mask.shape[1], 3))
    gap = distances(event, zero)[h//3, a].numpy()
    assignment = np.stack([match(*row) for row in zip(gap, active, valid)])
    control = np.zeros_like(active)
    pair, site = np.where(assignment >= 0)
    control[pair, assignment[pair, site]] = True
    enough = (active.sum(1) > 0) & (2*active.sum(1) <= valid.sum(1))
    check(not (control & (~valid | active)).any()
          and (control.sum(1) == active.sum(1)*enough).all(), 'control allocation')
    free = (code == 0) & ~contact
    alt = np.array([alternative(frame.actions[i].numpy(), free[i] & free[j], d)
                    for i, d, j, _ in swap])
    other = np.flatnonzero(alt >= 0)
    return dict(swap=swap, code=code, contact=contact, component=component, fold=fold,
                active=active, valid=valid, control=control, assignment=assignment, gap=gap,
                pair=np.r_[np.arange(len(swap)), other], action=np.r_[a, alt[other]])


def coverage(p):
    active, valid, control = (p[k].sum(1) for k in ('active', 'valid', 'control'))
    i, j = np.where(p['assignment'] >= 0)
    error = p['gap'][i, p['assignment'][i, j]] - p['gap'][i, j]
    n = len(p['swap'])
    return dict(pairs=n, components=len(np.unique(p['component'][p['swap'][:, 0]])),
                event_actions=len(np.unique(p['swap'][:, :2]//[3, 1], axis=0)),
                no_active=int((active == 0).sum()), insufficient=int((valid < 2*active).sum()),
                matched=int((control > 0).sum()), other=len(p['pair'])-n,
                missing_other=2*n-len(p['pair']), active_sites=int(active.sum()),
                control_sites=len(error), mean_error_m=float(error.mean()) if len(error) else None,
                mae_m=float(abs(error).mean()) if len(error) else None,
                max_error_m=float(abs(error).max()) if len(error) else None)


def laws(train, meta, arm, seed, fold):
    result = {}
    for k in np.unique(fold):
        name = f'{arm}_{seed}_{k}'
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        model = checkpoint(train, meta, name, tr, te)
        check((model['arm'], model['seed'], model['fold']) == (arm, seed, k),
              'readout identity '+name)
        law = model['readout'][arm]
        w, b = law['weight'], law['bias']
        check(w.shape == (2, 1) and b.shape == (2,) and (w >= 0).all()
              and torch.isfinite(w).all() and torch.isfinite(b).all(), 'calibration '+name)
        result[k] = law
    return result


def probabilities(peak, fixed, fold, fitted):
    """Preserve the recipient's fixed marginal and both conditional calibrations."""
    out = peak.new_empty((*peak.shape, len(OUTCOMES)))
    for k in np.unique(fold):
        use = fold == k
        pred = readout(peak[use].unsqueeze(-1), fixed[use], fitted[k])
        state = pred['state']
        check(torch.allclose(state[..., 1]+state[..., 3], fixed[use].sigmoid(),
                             rtol=0., atol=1.e-6), 'fixed marginal drift')
        out[use] = torch.stack([pred[key] for key in OUTCOMES], -1)
    check(torch.isfinite(out).all() and ((out >= 0) & (out <= 1)).all(), 'probabilities')
    return out.numpy()


def select(p, version):
    """Rows in the compact response table. Never score a missing edit as no effect."""
    if version in ('base', 'whole'):
        return np.arange(len(p['pair']))
    site = version.split('_')[0]
    return np.flatnonzero(p[site].any(1)[p['pair']])


def exchange(p, source, gap, support, fixed, fitted):
    """Exchange predictions only. Identical geometry permits reusing donor gaps."""
    pair, action = p['pair'], p['action'][:, None]
    h = p['swap'][pair][:, [0, 2]]
    base = support[h, action]
    n = base.size(-1)
    valid = np.repeat(p['valid'][pair], 2, axis=0)
    cross = concern(source[h].reshape(-1, n), gap[h[:, ::-1].copy(), action].reshape(-1, 1, n),
                    torch.from_numpy(valid)).reshape_as(base)
    # (recipient logit, donor gap) reversed is (donor logit, recipient gap).
    donors = dict(motion=cross, source=cross.flip(1), both=base.flip(1))
    peaks = dict(base=base.amax(-1), whole=donors['both'].amax(-1))
    for site in ('active', 'control'):
        use = select(p, site+'_both')
        mask = torch.from_numpy(p[site][pair[use], None])
        for field, donor in donors.items():
            peaks[site+'_'+field] = torch.where(mask, donor[use], base[use]).amax(-1)
    rows = np.concatenate([select(p, name) for name in peaks])
    read = probabilities(torch.cat(list(peaks.values())), fixed[h[rows], action[rows]],
                         p['fold'][h[rows, 0]], fitted)
    parts = np.split(read, np.cumsum([len(v) for v in peaks.values()])[:-1])
    return dict(zip(peaks, parts, strict=True))


def verify(pred, saved, name):
    err = float(np.max(abs(pred-saved)))
    check(err <= PROB_ATOL and np.array_equal(pred >= ms.THRESHOLD, saved >= ms.THRESHOLD),
          f'probability or alarm drift {name}, max error {err}')
    return err


def magnitudes(p, source, motion):
    """Absolute change per site, averaged within each full matched pair."""
    use = p['control'].any(1)
    h, _, k, _ = p['swap'][use].T
    changes = np.stack([abs(source[h]-source[k]),
                        np.linalg.norm(motion[h]-motion[k], axis=-1).mean(1)], -1)
    return np.stack([np.sum(changes*p[key][use, :, None], 1, dtype=float)
                     /p[key][use].sum(1, keepdims=True) for key in ('active', 'control')], 1)


def replay(train, meta, arm, seed, frame, p, frozen):
    path = train/f'{arm}_{seed}.npz'
    saved = ms.read(path, meta['files'][path.name])
    check(np.array_equal(frozen.setdefault(seed, saved['fixed']), saved['fixed']),
          'changed fixed logits')
    fitted = laws(train, meta, arm, seed, p['fold'])
    # ms.read checks the archive but returns probabilities for source and support.
    # Read their native logits directly, without inverting rounded probabilities.
    with np.load(path) as z:
        source, reference = torch.from_numpy(z['source']), torch.from_numpy(z['support'])
    gap = distances(frame, torch.from_numpy(saved['motion']))
    support = concern(source, gap, frame.valid[:, -1])
    delta = float((support-reference).abs().max())
    check(torch.allclose(support, reference, atol=SUPPORT_ATOL, rtol=SUPPORT_RTOL),
          f'log support drift {path.name}, max error {delta}')
    fixed = torch.from_numpy(saved['fixed'])
    baseline = probabilities(support.amax(-1), fixed, p['fold'], fitted)
    original = np.stack([saved[k] for k in OUTCOMES], -1)
    err = verify(baseline, original, path.name)
    result = exchange(p, source, gap, support, fixed, fitted)
    h = p['swap'][p['pair']][:, [0, 2]]
    verify(result['base'], original[h, p['action'][:, None]], 'paired '+path.name)
    donor = result['base'][:, ::-1]
    whole = float(abs(result['whole']-donor).max())
    # The fixed marginal can differ by up to 1e-5 within a triple. Report even
    # an isolated alarm difference at the threshold instead of forcing equality.
    check(whole <= 2*PROB_ATOL, 'whole exchange drift')
    drift = dict(log_support=delta, probability=err, whole_vs_donor=whole,
                 whole_flag_differences=int(np.sum((result['whole'] >= ms.THRESHOLD)
                                                   != (donor >= ms.THRESHOLD))))
    return result, baseline, original, drift, magnitudes(p, source.numpy(), saved['motion'])


def contrast(values, component):
    if not len(values):
        return dict(n=0)
    means = np.array([values[component == c].mean() for c in np.unique(component)])
    return dict(n=len(values), mean=float(values.mean()), positive=int((values > 0).sum()),
                negative=int((values < 0).sum()), components=len(means),
                macro=float(means.mean()), components_positive=int((means > 0).sum()),
                components_negative=int((means < 0).sum()))


def impact(before, after, component):
    """Oriented pairs. The hazardous endpoint is first even after intervention."""
    if not len(before):
        return dict(n=0)
    old, new = before >= ms.THRESHOLD, after >= ms.THRESHOLD
    left, right = old.T
    h, k = new.T
    good, now = left & ~right, h & ~k
    gap = before[:, 0]-before[:, 1]
    edited = after[:, 0]-after[:, 1]
    return dict(n=len(before), gap_before=float(gap.mean()), gap_after=float(edited.mean()),
                drop=contrast(gap-edited, component), correct_before=int(good.sum()),
                correct_after=int(now.sum()), correct_to_reversed=int((good & ~h & k).sum()),
                lost=int((good & ~now).sum()), gained=int((~good & now).sum()),
                reversed_after=int((~h & k).sum()), quiet_after=int((~h & ~k).sum()),
                double_after=int((h & k).sum()), any_change=int((old != new).any(1).sum()),
                exchanged=int(((old != new).all(1) & (left != right)).sum()),
                danger_off=int((left & ~h).sum()), legal_on=int((~right & k).sum()))


def spillover(before, after):
    if not len(before):
        return dict(pairs=0, endpoints=0)
    old, new = before >= ms.THRESHOLD, after >= ms.THRESHOLD
    return dict(pairs=len(before), endpoints=before.size, mae_change=float(abs(after-before).mean()),
                alarms_before=int(old.sum()), alarms_after=int(new.sum()),
                added=int((~old & new).sum()), removed=int((old & ~new).sum()))


def summarize(p, mean):
    n = len(p['swap'])
    component = p['component'][p['swap'][:, 0]]
    matched = np.flatnonzero(p['control'].any(1))
    reports = {}
    for j, outcome in enumerate(OUTCOMES):
        report = reports[outcome] = {}
        for version, values in mean.items():
            rows = select(p, version)
            primary = rows < n
            before, after = mean['base'][rows, :, j], values[:, :, j]
            report[version] = dict(
                primary=impact(before[primary], after[primary], component[rows[primary]]),
                other=spillover(before[~primary], after[~primary]))
        net = report['drop_difference'] = {}
        for field in FIELDS:
            # Compare only pairs with a full-size control. The common baseline
            # cancels in (base gap - active gap) - (base gap - control gap).
            active, control = ('active_'+field, 'control_'+field)
            eligible = select(p, active)
            a = mean[active][np.searchsorted(eligible, matched), :, j]
            c = mean[control][:len(matched), :, j]
            net[field] = contrast((c[:, 0]-c[:, 1])-(a[:, 0]-a[:, 1]), component[matched])
    return reports


def evaluate(out, train, meta, frame, p):
    reports, files, drift, frozen = {}, {}, {}, {}
    f.write(out, 'panel', p, files)
    for arm in ARMS[:-1]:
        records, originals, baselines, sizes = [], [], [], []
        drift[arm] = {}
        for seed in ms.SEEDS:
            values, base, original, error, size = replay(train, meta, arm, seed, frame, p, frozen)
            sizes.append(size)
            records.append(values)
            originals.append(original)
            baselines.append(base)
            drift[arm][str(seed)] = error
        original = np.mean(originals, axis=0, dtype=float)
        err = verify(np.mean(baselines, axis=0, dtype=float), original, 'mean '+arm)
        arrays = {k: np.stack([x[k] for x in records]) for k in records[0]}
        mean = {k: x.mean(axis=0, dtype=float) for k, x in arrays.items()}
        h = p['swap'][p['pair']][:, [0, 2]]
        verify(mean['base'], original[h, p['action'][:, None]], 'paired mean '+arm)
        drift[arm]['mean_probability'] = err
        size = np.stack(sizes)
        f.write(out, arm, dict(baseline=np.stack(baselines), original=np.stack(originals),
                               magnitudes=size, **arrays), files)
        reports[arm] = summarize(p, mean)
        reports[arm]['magnitudes'] = {
            key: dict(source_logit=float(size[:, :, i, 0].mean()), motion_m=float(size[:, :, i, 1].mean()))
            for i, key in enumerate(('active', 'control'))} if size.size else None
        print(arm, reports[arm]['risk']['active_both']['primary'], flush=True)
    return reports, files, drift


@torch.no_grad()
def main(out, train, clock, prep, target, owners, group, data):
    component = witness_score.components(group, data)
    pin, meta, action, labels, code, sets, truth = ms.inputs(out, train, clock, prep, target, owners)
    check(meta['clock'] == CLOCK, 'M7a edition')
    swap = ms.cs.roster(action, code, sets, component)['swap']
    check(len(swap) == 90, 'F3 history swaps')
    with np.load(group/'partition.npz') as z:
        fold = z['fold'][:len(code)]
    with np.load(prep/'public.npz') as z:
        frame = view(z, 'cpu')
    p = panel(frame, truth['mask'], swap, code, labels['contact'], component, fold)
    reports, files, drift = evaluate(out, train, meta, frame, p)
    seal(out, files=files, train=pin, clock=CLOCK, script=digest(Path(__file__)),
         sources={k: meta[k] for k in ('public', 'owners', 'target', 'dataset', 'group',
                                         'fixed_from', 'capture', 'field', 'geo', 'steps')},
         runtime=dict(numpy=np.__version__, torch=torch.__version__, device='cpu'),
         arms=ARMS[:-1], seeds=ms.SEEDS, threshold=ms.THRESHOLD, outcomes=OUTCOMES,
         coverage=coverage(p), reports=reports, drift=drift,
         tolerance=dict(log_support_atol=SUPPORT_ATOL, log_support_rtol=SUPPORT_RTOL,
                        probability_atol=PROB_ATOL, baseline_flag_changes_allowed=0),
         scope='Post hoc F3 development OOF. Only done.json is public. No candidate executed. '
         'Exchange model outputs at corresponding decision-frame sites in both directions. '
         'The privileged part mask selects addresses only. No measured motion is substituted. '
         'This tests readout dependence, not HY token locality or independent generalization.',
         matching='Match every valid part centre to a distinct valid nonpart centre by minimum '
         'sum absolute stationary 3D capsule clearance differences on the primary action. '
         'Error is control minus part in metres, pooled over repeated pair-sites. No partial '
         'match. Magnitudes average absolute logit differences and Euclidean displacement '
         'differences across frames, sites, fully matched pairs, then seeds. They may differ.',
         scores='Reuse the recipient fixed logits and fold calibration. Exchange motion, source '
         'logit or both. Whole exchanges both everywhere. Mean of three seed probabilities '
         'before flagging at or above threshold. Active is the marginal, risk the total alarm. '
         'Gap is dangerous '
         'minus legal, drop is original minus edited gap. Drop_difference is part minus control '
         'on matched pairs. Macro weights supported components equally. Pairs share endpoints. '
         'Correct requires only the dangerous endpoint flagged. Exchanged requires two unequal '
         'flags before the edit and both changed. Any_change requires either endpoint changed.',
         other='Same sites on the most directionally distinct equal-length action FREE in both '
         'histories, excluding dispatches 0 and 1 on either side. Lowest index breaks ties. '
         'MAE_change is the mean absolute probability change over these repeated endpoints. '
         'Unchanged labels do not establish irrelevant motion or equal clearance.',
         private='Panel pair indexes swap. Primary rows precede available other actions. '
         'Assignment maps active sites to controls, -1 otherwise. Per arm, baseline and original '
         'use seed, history, action, outcome. Edits use seed, eligible row, endpoint, outcome. '
         'Active and control rows require a nonempty respective mask at the indexed pair. '
         'Magnitudes use seed, matched pair, active/control site set, source logit/motion m.')


if __name__ == '____main__':
    main(*map(Path, sys.argv[1:]))
