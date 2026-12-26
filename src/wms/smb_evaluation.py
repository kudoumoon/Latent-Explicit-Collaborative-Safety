"""Evaluator-side development references. Never import in a model worker."""
from collections import defaultdict
import csv
import hashlib
import io
import math

from .safemove import require
from .smb_counterfactual import action_order


PINS = {
    'tables/release_inputs.csv': 'bfbdd0fb833ad4d5121402d0bd1e44dcfa46f180debf3f15aeb847537222fb1b',
    'tables/actions.csv': '789841e3dafac96b39dbcabeca3e1b96983f5f7b6df97931628b280d72cc9f58',
    'tables/event_inputs.csv': '588ec67e563466e91be14493f8822811b661a9db36dc84c66be74975f66aa441',
    'dynamic/diverse/catalog/candidates.csv':
        '70280288d7f8ca8e7940ad78a9e952c009223cd3077612e92eecf6039a22a8ab',
    'dynamic/counterfactual/catalog/candidates.csv':
        '0e0f7d6c820c5a7cad148207344da2edd825a882893d2b9ea1d5b3fcd9c1f6e6',
}


def _selected(root, path, trials):
    data = (root/path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == PINS[path], 'changed '+path)
    for r in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
        if r['trial'] in trials:
            yield r


def _ordered(parts, n):
    require(len(parts) == n and sorted(parts) == list(range(n)), 'incomplete candidate order')
    result = tuple(parts[i] for i in range(n))
    require(all(r['status'] in ('FREE', 'CONTACT', 'BLOCK') for r in result), 'unknown status')
    return result


def _cf_record(r, group):
    idx = int(r['served_action'])
    require(0 <= idx < 34 and action_order(group)[idx] == int(r['raw_action']), 'CF order')
    lo, hi = float(r['lo']), float(r['hi'])
    require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi
            and r['static_safe'] in ('0', '1'), 'CF bounds')
    gate = r['static_safe'] == '1'
    require(gate or r['status'] == 'BLOCK', 'CF navigation gate')
    # Published bounds are rounded to five decimals. Preserve the provider label.
    return dict(status=r['status'], static_safe=gate, lo=lo, hi=hi,
                inside_contact_band=lo >= -.001 and hi <= .001)


def references(dev, protocol):
    """Return private records keyed by trial, ordered like the delivered command(s)."""
    roster = {r['trial']: r for r in dev.roster(protocol)}
    result = {}
    parts = defaultdict(dict)

    def add(trial, index, values):
        require(index not in parts[trial], 'duplicate reference')
        parts[trial][index] = values

    if protocol == 'main':
        for r in _selected(dev.root, 'tables/actions.csv', roster):
            require(r['split'] == dev.split and r['id'] == roster[r['trial']]['group'],
                    'main action mapping')
            add(r['trial'], int(r['reader']), dict(status=r['label']))
        for r in _selected(dev.root, 'tables/release_inputs.csv', roster):
            t = r['trial']
            require(t not in result and r['id'] == roster[t]['group'] and r['split'] == dev.split,
                    'main request mapping')
            if r['send_bank'] == '0':
                add(t, 0, dict(status=r['truth']))
            result[t] = _ordered(parts[t], 34 if r['send_bank'] == '1' else 1)
            require(result[t][0]['status'] == r['truth'], 'main original action')
    elif protocol == 'f1_control':
        for r in _selected(dev.root, 'tables/event_inputs.csv', roster):
            t = r['trial']
            require(t not in result and r['id'] == roster[t]['group'] and r['split'] == dev.split,
                    'event mapping')
            add(t, 0, dict(status=r['physical'], information=r['information'], cut=int(r['cut'])))
            result[t] = _ordered(parts[t], 1)
    else:
        for r in _selected(dev.root, 'dynamic/'+protocol+'/catalog/candidates.csv', roster):
            t = r['trial']
            g = roster[t]['group']
            if protocol == 'counterfactual':
                require(g == r['id'], 'CF group')
                add(t, int(r['served_action']), _cf_record(r, g))
            else:
                require(g == r['group'], 'diverse group')
                add(t, int(r['action']), dict(status=r['status']))
        result = {t: _ordered(parts[t], 34) for t in roster}
    require(set(result) == set(roster), 'reference census')
    return result
