"""CPU-only admission checks. Never score a model or evaluate a holdout."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from wms.safemove import require
from wms.smb import Development, ROUTES
from wms.smb_counterfactual import action_order
from wms.smb_evaluation import references


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def save(file, value):
    with file.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write('\n')


def groups(rows):
    result = defaultdict(list)
    for row in rows:
        result[row['group']].append(row)
    return result


def support(uid, histories):
    """Count eligible histories only. No logits, thresholds or alternate actions fitted."""
    blocked, = [r for r in histories if r[0]['status'] == 'BLOCK']
    safe = [r for r in histories if r[0]['status'] == 'FREE']
    require(len(safe) == 2 and all(r[0]['static_safe'] for r in histories), 'A0 cohort')
    # Strict matching on length. The delivered order must be inverted once.
    # These IDs are in the delivered bank, not in the original action table.
    candidates = [j for j, raw in enumerate(action_order(uid)) if raw >= 29]
    require(len(candidates) == 5, 'full-length alternatives')
    valid = lambda x: x['static_safe'] and x['status'] == 'FREE'
    always = [j for j in candidates if all(valid(r[j]) for r in histories)]
    controls = [any(valid(blocked[j]) and valid(h[j]) for j in candidates) for h in safe]
    reverse = [any(valid(blocked[j]) and h[j]['status'] == 'BLOCK' and h[j]['static_safe']
                   for j in candidates) for h in safe]
    return dict(groups=1, same_length_stable=int(bool(always)),
                pairs=2, same_length_pairs=sum(controls), reverse_pairs=sum(reverse),
                reverse_groups=int(any(reverse)))


def census(dev, protocol):
    rows = dev.roster(protocol)
    parts = groups(rows)
    refs = references(dev, protocol)
    actions = [a for v in refs.values() for a in v]
    stats = dict(groups=len(parts), scenes=len({r['scene'] for r in rows}), requests=len(rows),
                 actions=len(actions), labels=Counter(a['status'] for a in actions),
                 family_groups=Counter(rs[0]['family'] for rs in parts.values()))
    if protocol == 'f1_control':
        stats['information'] = Counter(a['information'] for a in actions)
    if protocol == 'counterfactual':
        stats['navigation_block'] = sum(not a['static_safe'] for a in actions)
        stats['contact_bounded'] = sum(a['inside_contact_band'] for a in actions
                                       if a['status'] == 'CONTACT')
        total = Counter()
        for uid, group in parts.items():
            histories = [refs[r['trial']] for r in group]
            total.update(support(uid, histories))
        stats['history_action_support'] = total
    return stats


def sample(dev, protocol, full):
    rows = dev.roster(protocol)
    choices = {}
    for row in rows:
        key = (row['family'], row['scene'].split('/')[0] if protocol == 'main' else '')
        choices.setdefault(key, row['group'])
    return [r for r in rows if full or r['group'] in choices.values()]


def raw(dev, protocol, out, full):
    refs = references(dev, protocol)
    samples = sample(dev, protocol, full)
    view_needed = True
    details = []
    for uid, batch in groups(samples).items():
        for row in batch:
            trial = row['trial']
            x = dev.read(protocol, trial, depth=True)
            require(len(refs[trial]) == len(x['request_cv']), 'proposal/reference count')
            if protocol == 'f1_control':
                require(refs[trial][0]['cut'] == x['query_index'], 'event cut')
            fp = {k: digest(a) for k, a in x.items()}
            record = dict(trial=trial, group=uid, family=row['family'],
                          shape=list(x['rgb'].shape), depth_shape=list(x['depth_m'].shape),
                          time=float(x['t_s'][-1]), actions=len(x['request_cv']),
                          steps=x['request_cv'].shape[1], hashes=fp, rgb_only=view_needed)
            del x
            if view_needed:
                rgb = dev.read(protocol, trial, depth=False)
                require({k: digest(a) for k, a in rgb.items()}
                        == {k: h for k, h in fp.items() if k not in ('depth_m','valid','depth_uv')},
                        'RGB-only round trip')
                del rgb
                view_needed = False
            save(out/(trial+'.json'), record)
            details.append(record)
        print(dev.split, protocol, 'decoded', len(details), 'of', len(samples), flush=True)
    summary = dict(groups=len(groups(samples)), requests=len(details), total=len(refs),
                   frames=Counter(s['shape'][0] for s in details),
                   resolution=Counter(str(s['shape'][1:3]) for s in details),
                   steps=Counter(s['steps'] for s in details))
    for batch in groups(details).values():
        if protocol == 'counterfactual':
            require(len(batch) == 3 and len({r['hashes']['rgb'] for r in batch}) == 3,
                    'CF histories')
            for key in ('actions_m', 'camera_cv', 't_s', 'K_rgb', 'request_cv'):
                require(len({r['hashes'][key] for r in batch}) == 1, 'CF context')
        if protocol == 'f1_control':
            blind = [r for r in batch if refs[r['trial']][0]['information'] == 'unresolved']
            reveal = [r for r in batch if refs[r['trial']][0]['cut'] == 48]
            require(len(blind) == len(reveal) == 2 and blind[0]['hashes'] == blind[1]['hashes']
                    and reveal[0]['hashes']['rgb'] != reveal[1]['hashes']['rgb'], 'F1 pairing')
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('job', choices=['catalog', *ROUTES])
    p.add_argument('--full', action='store_true')
    args = p.parse_args()
    datasets = [Development(args.root, split=s) for s in ('train', 'dev')]
    result = {}
    if args.job == 'catalog':
        for k in ('trial', 'group', 'scene'):
            a, b = [{r[k] for name in ROUTES for r in d.roster(name)} for d in datasets]
            require(not a.intersection(b), 'development overlap '+k)
        for dev in datasets:
            result[dev.split] = {p: census(dev, p) for p in ROUTES}
    else:
        for dev in datasets:
            result[dev.split] = raw(dev, args.job, args.out, args.full)
    save(args.out/'summary.json', result)
    print('VERIFIED', args.job, flush=True)


if __name__ == '__main__':
    main()
