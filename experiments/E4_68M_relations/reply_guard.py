"""M29c. OUT UPDATE OWNER. Post-hoc candidate-level alarm guards on sealed M29b."""
import json
from pathlib import Path
import sys

import numpy as np

from . import reply_update as ru

UPDATE = '4e773c3d9e0d01a83ee0062e6c04ee4324f376e877db023a868228561c6ec48f'
WATCH = (13, 105, 107, 10, 115)


def guards(base, eligible, alarm, support):
    """Use only the three-sample clock. A guard can restore only an existing alarm."""
    shape = (len(ru.MODES), 2, *base.shape)
    ru.check(base.dtype == eligible.dtype == alarm.dtype == bool and eligible.shape == base.shape
             and alarm.shape == shape and support.shape == (*shape, 3), 'candidate arrays')
    ru.check((alarm <= base).all() and ((base & ~alarm) <= eligible).all()
             and np.isin(support[..., 1:], [0, 1]).all(), 'frozen intervention')
    results = {}
    for m, mode in enumerate(ru.MODES):
        after = alarm[m, 0]
        # Each mixed flag requires both observations within a single interval.
        # Separate agreeing intervals may concern another site of this same candidate.
        aligned, mixed = support[m, 0, ..., 1:].astype(bool).transpose(2, 0, 1)
        results[mode] = after
        results[mode+'_mixed'] = after | (base & mixed)
        results[mode+'_any'] = after | (base & (aligned | mixed))
    results['fine_coarse'] = results['fine'] | results['coarse']
    ru.check(all((a <= base).all() and ((base & ~a) <= eligible).all()
                 for a in results.values()), 'guard changed a silent or ineligible candidate')
    return results


def panel(ids, component, labels, mask, base, eligible, results):
    """All changes are relative to this arm's unchanged M23 alarms."""
    def counts(sel):
        return {k: int((sel & v).sum()) for k, v in labels.items()}

    def cases(sel):
        i, a = np.nonzero(sel)
        return np.column_stack((ids[i], a, component[i])).tolist()

    def compare(after):
        changed = mask & base & ~after
        by_component = []
        for group in np.unique(component[changed.any(1)]):
            row = counts(changed & (component[:, None] == group))
            by_component.append([int(group), row['danger'], row['contact'], row['free']])
        return dict(after=counts(mask & after), removed=counts(changed),
                    gain_contact=cases(changed & labels['contact']),
                    gain_free=cases(changed & labels['free']),
                    loss_danger=cases(changed & labels['danger']),
                    changed_components=by_component)

    return dict(total=counts(mask), eligible=counts(mask & eligible), m23=counts(mask & base),
                methods={name: compare(a) for name, a in results.items()})


def evaluate(u, target):
    ids, component = target['ids'], target['component']
    y, contact = target['y'], target['contact']
    ru.check(np.array_equal(ids, u['ids']) and len(np.unique(ids)) == len(ids)
             and component.shape == ids.shape and y.shape == contact.shape == (len(ids), 34)
             and y.dtype == contact.dtype == bool and not (y & contact).any(), 'physical join')
    ru.check(np.array_equal(~(u['hy_base'] | u['geometry_base']), target['quiet']),
             'M24 quiet replay')
    original = np.broadcast_to(np.arange(34) == 0, y.shape)
    labels = dict(danger=y, contact=contact, free=~(y | contact))
    report = {}
    for arm in ru.lev.ARMS:
        base, eligible, alarm, support = (u[arm+'_'+k] for k in ('base', 'eligible', 'alarm', 'support'))
        ru.check(base.shape == y.shape, 'action alignment')
        methods = guards(base, eligible, alarm, support)
        scopes = {key: panel(ids, component, labels, mask, base, eligible, methods)
                  for key, mask in [('original', original), ('expanded', ~original)]}
        watch = []
        for history in WATCH:
            i = np.flatnonzero(ids == history).item()
            watch.append(dict(history=history, action=0, component=int(component[i]),
                              label=next(k for k, v in labels.items() if v[i, 0]),
                              m23=bool(base[i, 0]), eligible=bool(eligible[i, 0]),
                              support=support[:, 0, i, 0].tolist(),
                              after={k: bool(v[i, 0]) for k, v in methods.items()}))
        report[arm] = dict(**scopes, watch=watch)
    return report


def main(out, update, owner):
    with ru.lev.load(out, update, UPDATE) as u, ru.lev.load(out, owner, ru.lev.OWNER) as truth:
        meta = json.loads((update/'done.json').read_bytes())
        ru.check(meta['script'] == ru.digest(Path(ru.__file__)) and meta['plan'] == ru.PLAN
                 and tuple(meta['modes']) == ru.MODES and tuple(meta['arms']) == ru.lev.ARMS,
                 'M29b source and axes')
        report = evaluate(u, truth)
    ru.seal(out, script=ru.digest(Path(__file__)), update=UPDATE, owner=ru.lev.OWNER,
            modes=ru.MODES, support=['removed_sites', 'aligned_without_conflict', 'mixed'],
            case_columns=['history', 'action', 'component'],
            changed_components=['component', 'loss_danger', 'gain_contact', 'gain_free'],
            reference='Own M23 alarms. Omitted components have zero changes.',
            rules=dict(mixed='Protect if any one interval has both aligned and farther returns.',
                       any='Protect if any selected interval has any aligned return.',
                       fine_coarse='Remove only if fine and coarse both remove the alarm.'),
            results=report, scope='Post-hoc candidate-level alarm guards on all three time samples. '
            'No local path update, rescoring, new alarms, clearance, or execution.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
