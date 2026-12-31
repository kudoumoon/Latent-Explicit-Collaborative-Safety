"""Read-only M15b claim audit. Supply the sealed m68claimscore directory."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def audit(data, arm, mode):
    src = data[arm + '_pick']
    h, a = np.indices(src.shape[1:])
    code = data['code']
    local = data['local'][h, a, src.clip(min=0)]
    member = data['masks_active'][h, src.clip(min=0)]
    positive = (src >= 0) & (local == 1)
    groups = {
        'empty': src < 0,
        'other': (src >= 0) & ~member,
        'unknown': (src >= 0) & member & (local < 0),
        'apart': (src >= 0) & (local == 0),
        'hit': positive,
    }
    assert np.all(np.stack(list(groups.values())).sum(0) == 1)
    prob = data[f'{arm}_{mode}_prob'].astype(float)
    f = np.exp(-np.logaddexp(0., -data[arm + '_fixed'].astype(float)))
    risk = (1.-(1.-f)*prob[..., 0]).mean(0)
    actual = data[f'{arm}_{mode}_mean_risk']
    np.testing.assert_allclose(risk, actual, atol=1.e-6, rtol=0.)
    alarm = actual >= .5
    baseline = data[f'{arm}_rank_mean_risk']
    # Keep unresolved activity scores unchanged and remove only the direct
    # probability assigned to a certified proposal. This is a decomposition.
    credit = ((1.-f)*prob[..., 1]*positive).mean(0)
    drop = alarm & (actual-credit < .5)
    assert not drop[code == 0].any()
    changed = alarm.astype(int) - (baseline >= .5)
    part = data['component']
    true_active = code == 2
    balance = [int(changed[(part[:, None] == i) & true_active].sum())
               for i in np.unique(part)]
    pairs = data['swap']
    i, j, k, l = pairs.T
    danger, legal = actual[i, j], actual[k, l]
    before, after = baseline[i, j], baseline[k, l]
    group = lambda mask: int((mask & true_active).sum())
    report = dict(
        active_net_by_component=balance,
        active_net_omit_best=sum(balance)-max(balance),
        drop_certified=group(drop),
        recovered_certified=group(drop & (changed > 0)),
        active_turns_off=group(changed < 0),
        active_turns_on=group(changed > 0),
        risk_correct_higher=int(((danger > legal) & (before <= after)).sum()),
        risk_correct_lower=int(((danger <= legal) & (before > after)).sum()),
        orig6=[])
    if mode == 'content':
        report['coverage'] = {name: mask[:, true_active].sum(-1).tolist()
                              for name, mask in groups.items()}
        for row in np.flatnonzero(true_active[:, 0] & (baseline[:, 0] < .5)):
            report['orig6'].append([int(row), float(baseline[row, 0]), float(actual[row, 0]),
                                    float(actual[row, 0]-credit[row, 0]), int(positive[:, row, 0].sum())])
    return report


def main(folder):
    receipt = json.loads((folder/'done.json').read_bytes())
    path = folder/'cases.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt['files'][path.name]
    with np.load(path) as data:
        for arm in receipt['arms']:
            for mode in receipt['modes']:
                if mode != 'binary':
                    print(arm, mode, json.dumps(audit(data, arm, mode)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
