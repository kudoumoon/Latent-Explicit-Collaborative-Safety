"""E4.67-C8-A. Read sealed V11 development scores without fitting or new inference."""
from itertools import permutations
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docs.goal.M2_EVIDENCE_ROLES import verify
from experiments.E4_67C4A_audit.run import check

METHODS = ('joint', 'joint_mean', 'command', 'geometry', 'NPW')
ORDER = ('minus_a', 'minus_b', 'plus_a', 'plus_b')
TRUTH = ('FREE', 'FREE', 'BLOCK', 'FREE')


def roles(labels, histories, actions):
    """The stored mirror orientation is arbitrary. Rebuild from the physical labels."""
    check(len(set(histories)) == len(set(actions)) == 2, 'distinct axes')
    matches = []
    for minus, plus in permutations(histories):
        for a, b in permutations(actions):
            keys = ((minus, a), (minus, b), (plus, a), (plus, b))
            if tuple(labels[i][j] for i, j in keys) == TRUTH:
                matches.append(keys)
    check(len(matches) <= 1, 'ambiguous orientation')
    return matches[0] if matches else None


def response(logits):
    """All archived values, including Prediction, already increase towards risk."""
    check(len(logits) == 4 and all(math.isfinite(x) for x in logits), 'four finite logits')
    ma, mb, pa, pb = logits
    da, db = pa - ma, pb - mb
    alarms = [int(x >= 0.) for x in logits]
    prob = []
    for x in logits:
        t = math.exp(-abs(x))
        prob.append((1. if x >= 0. else t) / (1. + t))
    return dict(logit=logits, probability=prob, alarm=alarms,
                flip_a=alarms[2] - alarms[0], flip_b=alarms[3] - alarms[1],
                da=da, db=db, abs_da=abs(da), abs_db=abs(db), D=da-db,
                larger_a=abs(da) > abs(db), plus_gap=pa-pb, minus_gap=ma-mb)


def main(out):
    verify.main()
    _, pairs = verify.archive('A', 'paths', 'align1', 'pairs.json')
    _, plan = verify.archive('C4A', 'audit', 's67c4aaudit1', 'dev.json')
    _, score = verify.archive('C6', 'readout', 's67c6score1', 'private.json')
    hist = {r['i']: r for r in score['history']}
    labels = {i: h['labels'] for i, h in hist.items()}
    support = {(r['unit'], r['action']): r['supported'] for r in plan['actions']}
    mirrors = [r for r in plan['f1'] if r['kind'] == 'mirror']
    groups, cases, private = {}, [], []
    for r in sorted(mirrors, key=lambda x: (x['unit'], x['a'])):
        pair = pairs[r['unit']]
        check(pair['split'] == 'dev', 'V11 dev only')
        ids = [f'{i:03d}' for i in pair['indices']]
        keys = roles(labels, ids, (r['a'], r['b']))
        check(r['eligible'] == (keys is not None), 'C4-A role mismatch')
        if keys is None:
            continue
        evidence = [support[k] for k in keys]
        check(evidence[2] == r['supported'] and r['localized'], 'archived support scope')
        group = groups.setdefault(r['group'], len(groups)+1)
        tag = f'Q{len(cases)+1}'
        methods = {m: response([hist[i]['logits'][m][j] for i, j in keys]) for m in METHODS}
        cases.append(dict(case=tag, group=group, support=evidence, methods=methods))
        private.append(dict(case=tag, unit=r['unit'], group=r['group'], keys=keys))
    check((len(mirrors), len(cases), len(groups)) == (56, 3, 2), 'scope')
    result = dict(screened=len(mirrors), groups=len(groups), order=ORDER, truth=TRUTH,
                  threshold=0.5, cases=cases)
    for file, data in [('private.json', private), ('summary.json', result)]:
        with (out / file).open('x') as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write('\n')
    print('Verified 56 orientations, 3 eligible quartets, 2 groups, 5 frozen score series.')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
