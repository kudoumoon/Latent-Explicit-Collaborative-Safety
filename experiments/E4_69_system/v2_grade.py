"""C53. Trusted scoring only, after the complete prediction manifest is sealed."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from . import score
from .core import require
from .window import checked, write

ARMS = ('hy', 'geometry', 'shifted', 'hy_roll')
PLANS = ('multi_hy', 'multi_geometry', 'multi_shifted', 'multi_hy_novote',
         'multi_hy_static', 'spread')


def aggregate(records):
    risks = {}
    for arm in ARMS:
        rows = [dict(group=i//4, history=i//2 % 2, action=i % 2, truth=r['truth'],
                     score=None if r['outputs'] is None else r['outputs'][arm]['probability'])
                for i, r in enumerate(records)]
        risks[arm] = score.summary(rows, 'score')
    seen = [r for r in records if r['outputs'] is not None]
    def compare(a, b):
        return [r['i'] for r in seen if r['outputs'][a]['alert'] != r['outputs'][b]['alert']]
    changes = {k:compare('hy', k) for k in ARMS[1:]}
    hy = [r['outputs']['hy'] for r in seen]
    def affected(test):
        return [r['i'] for r, h in zip(seen, hy, strict=True) if test(h)]
    sources = dict(hard=affected(lambda h:h['hard_site'] is not None),
                   soft=affected(lambda h:bool(h['soft_sites'])),
                   seed_disagreement=affected(lambda h:len(set(h['seed_sites'])) > 1),
                   hard_in_soft=affected(lambda h:h['hard_site'] in h['soft_sites']),
                   silent_soft=affected(lambda h:not h['alert'] and h['soft_sites']),
                   alert_without_hard=affected(lambda h:h['alert'] and h['hard_site'] is None))
    deletions = {}
    for mode in ('empty', 'hard1', 'soft4', 'rolled4'):
        deletions[mode] = dict(
            changed=affected(lambda h:abs(h['checks'][mode]-h['probability']) > 1e-6),
            flipped=affected(lambda h:(h['checks'][mode] >= .5) != h['alert']))
    plans = {}
    for name in PLANS:
        plans[name] = dict(
            paid_pixels=sum(r['plans'][name]['paid'] for r in seen),
            changed_vs_geometry=[r['i'] for r in seen if r['plans'][name]['changed_ticks']],
            timely_block=[r['i'] for r in seen if r['truth']=='BLOCK' and r['plans'][name]['timely']])
    return dict(n=len(records), covered=len(seen), groups=len(seen)//4, risks=risks,
                alert_changes=changes, hy_sources=sources, hy_deletion=deletions, plans=plans)


def verify(pred, previous, fold):
    new = json.loads(pred['record'].item())
    old = json.loads(previous['original'].item())[fold]
    require(set(new) == set(ARMS), 'arms')
    for arm in ARMS[:-1]:
        a, b = new[arm], old[arm]
        require(a['hard_site'] == b['site'] and abs(a['probability']-b['prob']) <= 1e-6
                and np.allclose(a['seed_scores'], b['seeds'], rtol=0, atol=1e-6), 'C3 parity')
        for seed in (6801, 6802, 6803):
            name = f'{fold}_{seed}_{arm}'
            for key in (name, name + '_mass'):
                x, y = pred[key], previous[key]
                require(np.isfinite(x).all() and x.dtype == y.dtype and np.array_equal(x, y),
                        'C35 field mismatch ' + key)
    return new


def grade(out, pred, bank):
    prep, archive, query = [Path((bank / d / 'run').read_text().strip())
                             for d in ('e469prepare2', 'e469trails1', 'e469bands1')]
    manifest = json.loads((pred / 'sealed.json').read_bytes())
    pins = json.loads(checked((archive / 'trails.json').read_bytes(),
                      'd1afa9e51c7d096a1e7102d4c50b074491db98c5640c47c72a05dbf2b3d0a4ac'))['files']
    require(set(pins) == set(manifest) and len(pins) == 16, 'incomplete P1')
    results = {}
    for key, item in manifest.items():
        def load(path, digest):
            return np.load(io.BytesIO(checked(path.read_bytes(), digest)))
        with load(pred / f'pred{key}.npz', item['sha256']) as a, \
                load(archive / f'trails{key}.npz', pins[key]) as b:
            results[key] = verify(a, b, item['fold'])
    ledger = json.loads(checked((query / 'ledger.json').read_bytes(),
                        'e03a4dce2a950377d494e9706067c1817097b5b44cd40ee596615b87e7e9acb1'))
    keys = json.loads(checked((prep / 'manager/keys.json').read_bytes(),
                      'ae0277f919556332b7d0a591912004954bfd07005d658391c35b5ede08aa5fa4'))
    require(len(keys) == 40, 'scope')
    records = []
    for i, row in enumerate(keys):
        require((row['group'], row['history'], row['action']) == (i//4, i//2 % 2, i % 2), 'order')
        k = str(i)
        entry = dict(i=i, truth=row['truth'], outputs=results.get(k))
        records.append(entry)
        if k not in manifest:
            continue
        fold = manifest[k]['fold']
        ref, = [r for r in ledger[str(fold)] if r['i'] == i]
        require(ref['label'] == row['truth'], 'request')
        detail = ref['detail']
        entry.update(fold=fold, plans={})
        for name in PLANS:
            d = detail[name]
            require(d['paid'] == 17*360*64 and len(d['columns']) == 17 and
                    all(len(c) == len(set(c)) == 64 for c in d['columns']), 'equal spend')
            ticks = sum(set(x) != set(y) for x, y in
                        zip(d['columns'], detail['multi_geometry']['columns'], strict=True))
            entry['plans'][name] = dict(timely=d['timely'], paid=d['paid'], changed_ticks=ticks)
    write(out / 'records.json', records)
    write(out / 'summary.json', aggregate(records))


if __name__ == '__main__':
    grade(*map(Path, sys.argv[1:]))
