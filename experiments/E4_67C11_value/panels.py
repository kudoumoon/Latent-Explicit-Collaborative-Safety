"""Align sealed C11 evidence to C9 canonical order. Evaluation targets isolated."""
import json
from collections import defaultdict
import numpy as np

from wms.safemove import require
from .intake import digest
from .ray_extract import PINS, _npz, _canonical
from .source_check import A0, A1
from .replay import receipt

SOURCE = '98ed066da2008a6659ce5215bc415cf83df8487915e965f43b0638c5f9bbfdb8'
VALUE = 'daf0de99862dac90aa2d45ff43777483a35bb4a62224306ac8452738a2641406'
AUDIT = '068d5342ef08e019bc586ad0b291b0b5498cbd2e7bef04c8c19e4d577a909b01'


def check(root, pin):
    require((root/'exit').read_text().strip() == '0' and digest(root/'done.json') == pin,
            'panel receipt')
    return json.loads((root/'done.json').read_bytes())


def registration(prep, base, folder):
    meta = check(prep, PINS['prep1'])
    require(digest(prep/'private.json') == meta['mapping'], 'C9 dispatch')
    mapping = json.loads((prep/'private.json').read_bytes())
    check(base, A0)
    original = receipt(base)
    require(check(folder, SOURCE)['parent'] == [A0, A1], 'E0')
    pointers = {r['trial']: r for r in receipt(folder)}
    groups, scene, views = defaultdict(list), [], []
    for i in range(90):
        m = mapping[f'{231+i:03d}']
        r = pointers[m['trial']]
        entry = original[r['index']]
        require(entry['trial'] == m['trial'] and entry['protocol'] == 'counterfactual'
                and m['split'] == 'dev' and sorted(m['order']) == list(range(34)), 'alignment')
        groups[entry['group']].append(i)
        scene.append(entry['scene'])
        v = _npz(folder/r['name'], r['private'],
                 ('actions', 'hit', 'top', 'current', 'inside', 'valid', 'deeper', 'centre',
                  'uv', 'coarse', 'pixel', 'tick'))
        for k in ('actions', 'hit', 'top', 'current'):
            v[k] = v[k][m['order']]
        _canonical(v['actions'])
        views.append((r, np.asarray(m['order']), v))
    g = np.array(list(groups.values()))
    _, s = np.unique(scene, return_inverse=True)
    a = np.stack([v['actions'] for _, _, v in views])
    require(g.shape == (30, 3) and len(pointers) == 90 and len(set(scene)) == 22
            and (s[g] == s[g[:, :1]]).all() and (a[g] == a[g[:, :1]]).all(), 'dev panel')
    return views, g, s


def b2(folder, names):
    d = check(folder, VALUE)
    require(digest(folder/'predictions.npz') == d['scores'], 'B2 scores')
    with np.load(folder/'predictions.npz', allow_pickle=False) as f:
        data = {k: f[k] for k in names}
    require(all(x.shape == (90, 34) and np.isfinite(x).all() for x in data.values()), 'prediction')
    return data


def evaluation(audit, views):
    require(check(audit, AUDIT)['parents'][:2] == [A0, A1], 'A1 labels')
    rows = {(r['trial'], r['idx']): r for r in receipt(audit)}
    require(len(rows) == 8402, 'A1 coverage')
    strata, current, last = [], [], []
    for r, order, v in views:
        q = [rows[(r['trial'], j)] for j in order]
        predicted = np.array([item['v3'] == 'REJECT' for item in q])
        require(np.array_equal(predicted, v['current'] | v['hit'].any(1)), 'A1 reject set')
        kinds = []
        for j, item in enumerate(q):
            k = item['protocol']
            require(k in {'counterfactual', 'counterfactual_static', 'counterfactual_stop'}
                    and k.endswith('_stop') == (not v['actions'][j].any()), 'A1 stratum')
            kinds.append('stop' if k.endswith('_stop') else
                         'navigation' if k.endswith('_static') else item['y'])
        strata.append(kinds)
        current.append([item['evidence'] == 'current' for item in q])
        last.append([item['last'] == 'REJECT' for item in q])
    s = np.asarray(strata)
    require(dict(zip(*np.unique(s, return_counts=True))) ==
            dict(BLOCK=228, FREE=2719, CONTACT=11, stop=90, navigation=12), 'A1 dev population')
    return s, np.asarray(current), np.asarray(last)
