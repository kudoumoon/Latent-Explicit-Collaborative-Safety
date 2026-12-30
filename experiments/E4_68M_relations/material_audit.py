"""M7a. Privileged trajectory assumptions on the 39 development histories.

Not deployable. No contact tick or simulator pose may be used as a public input.
"""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68F_relations.score import check, digest, labels
from . import material_sweep as sweep, material_targets as target, witness_score
from .train import OWNERS, TARGET, truth, f

ARMS = (*sweep.MODES, 'rigid_async', 'segment_async')
TOL = .001


def paired(code, alarm, component, seen):
    event = np.arange(len(code))//3
    a, b, d = np.where((code[:, None] == 2) & (code[None, :] == 0) &
                       (event[:, None, None] == event[None, :, None]))
    ok = seen[a] & seen[b]
    win = ok & alarm[a, d] & ~alarm[b, d]
    return dict(total=len(a), usable=int(ok.sum()), hit=int(win.sum()),
                hit_components=len(np.unique(component[a[win]])),
                reversed=int((ok & ~alarm[a, d] & alarm[b, d]).sum()))


def stats(code, contact, component, minima, seen):
    active = code >= 2
    ok = seen[:, None]
    hit = (minima < -TOL) & ok
    result = dict(covered_histories=int(seen.sum()), paired=paired(code, hit, component, seen))
    for name, scope in (('active', active), ('active_only', code == 2), ('dual', code == 3),
                        ('fixed_only', code == 1), ('free', (code == 0) & ~contact),
                        ('contact', contact), ('original_active', active & (np.arange(code.shape[1]) == 0))):
        result[name] = dict(n=int(scope.sum()), missing=int((scope & ~ok).sum()),
                            alarm=int((scope & hit).sum()))
    return result


def asynchronous(sync, other, code):
    check(np.all(other <= sync+1.e-7), 'asynchronous cannot increase minimum')
    more = (other < -TOL) & (sync >= -TOL)
    return dict(extra=int(more.sum()), by_code=np.bincount(code[more], minlength=4).tolist())


def point_stats(gap, first, t):
    positive = t['upper'] < -TOL
    negative = t['lower'] > TOL
    hit = gap < -TOL
    observed = t['first'] >= 0
    both = observed & (first >= 0.)
    dt = first[both]-t['first'][both]/1920.
    return dict(positive=int(positive.sum()), negative=int(negative.sum()),
                unresolved=int((~positive & ~negative).sum()),
                true_hit=int((positive & hit).sum()), false_hit=int((negative & hit).sum()),
                mae_m=float(abs(gap-np.clip(gap, t['lower'], t['upper'])).mean()),
                sampled_contact=int(observed.sum()), predicted_contact=int((first >= 0.).sum()),
                common_contact=int(both.sum()), within_frame=int((abs(dt) <= 1./24).sum()),
                timing_mae_s=float(abs(dt).mean()) if len(dt) else None)


def true_pair_coverage(t, code, alarm, reference):
    """A flip must be resolved by one and the same auxiliary location in both histories."""
    event = np.arange(len(code))//3
    a, b, d = np.where((code[:, None] == 2) & (code[None, :] == 0) &
                       (event[:, None, None] == event[None, :, None]))
    shared = matched = 0
    for h, k, j in zip(a, b, d):
        left, right = t['point_row'] == h, t['point_row'] == k
        at = (t['upper'][left, j] < -TOL) & (t['lower'][right, j] > TOL)
        shared += int(at.any())
        vote = alarm[left, j] & ~alarm[right, j]
        matched += int((vote & at).any() and reference[h, j] and not reference[k, j])
    return dict(n=len(a), measured=shared, same_point_and_pair=matched)


def main(out, root, prep, target_file, owners, group, data):
    component = witness_score.components(group, data)
    code = truth(target_file, owners)
    with np.load(target_file) as src:
        scoring = labels(src)
    public = prep/'public.npz'
    with np.load(public) as src:
        action = src['action'].astype(np.float64)
    t = target.build(root, public)
    check(len(t['mask']) == 39, 'history count')
    files, evidence, reports = {}, {}, {}
    # Separate training labels from evaluation-only sparse coordinates and future events.
    f.write(out, 'material', {k: t[k] for k in ('mask', 'past')}, files)
    f.write(out, 'scoring', {**{k: t[k] for k in target.RAGGED}, 'rigid': t['rigid'],
                             'code': code, 'contact': scoring['contact'], 'component': component}, files)
    for view in ('aux', 'centres'):
        per_mode = {mode: [] for mode in ARMS}
        by_point = {mode: [] for mode in sweep.MODES}
        clocks = {mode: [] for mode in sweep.MODES}
        visible, actual = [], []
        for h in range(39):
            if view == 'aux':
                use = t['point_row'] == h
                p, old = t['p'][use], t['old'][use]
                actual.append(t['upper'][use].min(0))
            else:
                use = t['mask'][h]
                p, old = t['xyz'][h, use], t['past'][h][:, use].transpose(1, 0, 2)
            visible.append(len(p) > 0)
            paths = sweep.postulates(p, old, t['rigid'][h])
            for mode in ARMS:
                track = paths['rigid'] if mode.endswith('_async') else paths[mode]
                clock = view == 'aux' and not mode.endswith('_async')
                result = sweep.sweep(track, action[h], sync=not mode.endswith('_async'), contact=clock,
                                     within=mode == 'segment_async')
                if clock:
                    gap, timestamp = result
                    by_point[mode].append(gap)
                    clocks[mode].append(timestamp)
                else:
                    gap = result
                # Zero placeholder is never evaluated. Each row retains its coverage flag.
                per_mode[mode].append(gap.min(0) if len(p) else np.zeros(34))
            print(view, h, len(p), flush=True)
        seen = np.array(visible)
        evidence[view+'_seen'] = seen
        if actual:
            per_mode['sampled'] = actual
            check(np.array_equal(np.stack(actual) < -TOL, (scoring['aux'] == 1).any(-1)),
                  'decision support mismatch')
        report = reports[view] = {}
        for mode, values in per_mode.items():
            gap = np.stack(values)
            evidence[view+'_'+mode] = gap
            row = report[mode] = stats(code, scoring['contact'], component, gap, seen)
            if view == 'aux' and mode in sweep.MODES:
                point, timestamp = np.concatenate(by_point[mode]), np.concatenate(clocks[mode])
                row['points'] = point_stats(point, timestamp, t)
                row['shared'] = true_pair_coverage(t, code, point < -TOL, gap < -TOL)
                evidence['points_'+mode], evidence['clock_'+mode] = point, timestamp
        report['async_extra'] = asynchronous(evidence[view+'_rigid'], evidence[view+'_rigid_async'], code)
        segment = evidence[view+'_segment_async']
        report['segment_extra'] = asynchronous(evidence[view+'_rigid'], segment, code)
        check(np.all(evidence[view+'_rigid_async'] <= segment+1.e-7), 'clock order')
    f.write(out, 'oracle', evidence, files)
    seal(out, files=files, public=target.PUBLIC, group=witness_score.wide.GROUP,
         dataset=witness_score.wide.DATA, owners=OWNERS, target=TARGET, manifest=target.MANIFEST,
         scripts={p.name: digest(p) for p in map(Path, (__file__, target.__file__, sweep.__file__))},
         reports=reports, times=sweep.TIMES.tolist(), usable_centres=int(t['mask'].sum()),
         scope='F3 development, privileged material identity and history. No deployment or execution. '
         'Past material locations are not necessarily visible. Constant and inverse motions are '
         'hypotheses. Interpolate within segments. Contact time is a sampled point touching '
         'the capsule and distinct from analytic body penetration. Centre and auxiliary '
         'samples are different. Missing centre rows have no classification.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
