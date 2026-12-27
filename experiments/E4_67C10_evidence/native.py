"""C10-C. Verify the admitted single-command overlap and produce blind inputs."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

from docs.goal.M2_EVIDENCE_ROLES import verify
from experiments.E4_66_admission.run import digest
from experiments.E4_67C2_local.run import sha
from experiments.E4_67C8G_memory.depth import blocks
from experiments.E4_67C9_motion.prepare import save
from wms.safemove import require
from wms.smb import Development
from wms.smb_evaluation import _selected

from .native_geometry import TILES, STATES, four, physical, registered

PRIVATE = '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
PANEL = '56f53e08c1b7f8569580e61ad5a4d2c4160ecf7205e910f31df0065c3d979375'
PINS = 'e35f5e17d748dc7849fe3611bba0c9d2d736ffcd454599f26b73c979999460ed'
SIZES = {'train': (26, 13, 13), 'dev': (20, 10, 9)}
LABELS = ('BLOCK', 'FREE', 'CONTACT')


def sources(root):
    """Only pinned routing, integrity and input indexes. Never open a stale action bank."""
    prep = root/'outputs/E4_66C_hy/run_20261224_081450_112136'
    receipts = root/'outputs/E4_67CR_inventory/run_20261224_154221_844467/targets.jsonl'
    require(sha(prep/'private.json') == PRIVATE and sha(prep/'panel.json') == PANEL
            and sha(receipts) == PINS, 'panel integrity')
    private = json.loads((prep/'private.json').read_bytes())
    panel = json.loads((prep/'panel.json').read_bytes())['inputs']
    # Only the depth digest of the admitted key will be extracted, never old labels.
    pins = receipts.read_bytes().splitlines()
    require(len(panel) == len(private) == len(pins) == 125, 'inventory')
    verify.ROOT = root
    archives = [verify.archive('C2', 'local', 's67c2geo3', 'index.json'),
                verify.archive('C8G', 'memory', 's67c8gprefix1', 'index.json'),
                verify.archive('C8G', 'memory', 's67c8gdepth1', 'index.json')]
    g, h, d = [index.keys() for _, index in archives]
    require(g == h == d and len(g) == 51, 'archive keys')
    return private, (prep, panel, pins, archives)


def selected(dev, private, index):
    """The release is authoritative. Trial and split are never model inputs."""
    approved = {r['trial']: r for r in dev.roster('main')}
    selected_rows = {}
    for key in sorted(index):
        old = private[int(key)]
        trial = old['trial']
        if trial not in approved:
            continue
        require(old['split'] == dev.split == index[key]['split'] and trial not in selected_rows,
                'split or duplicate')
        selected_rows[trial] = dict(approved[trial], key=key)
    rows = list(selected_rows.values())
    require((len(rows), len({r['group'] for r in rows}), len({r['scene'] for r in rows}))
            == SIZES[dev.split], 'release intersection')
    # Inspect application mode first. No old action/label files are loaded.
    seen = set()
    for r in _selected(dev.root, 'tables/release_inputs.csv', selected_rows):
        trial = r['trial']
        require(trial not in seen and r['id'] == selected_rows[trial]['group'] and
                r['split'] == dev.split and r['send_bank'] == '0', 'single route')
        seen.add(trial)
    require(seen == selected_rows.keys(), 'missing route')
    return rows


def bind(x, key, source):
    prep, panel, pins, archives = source
    (g, gi), (h, hi), (d, di) = archives
    i = int(key)
    px = prep/'numeric'/(key+'.npz')
    require(hi[key]['source'] == di[key]['source'] == gi[key]['source'] ==
            panel[i]['file'] == sha(px), 'camera source')
    hashes = {}
    with np.load(px, allow_pickle=False) as prev:
        require(set(prev.files) == {'K_rgb', 't_s', 'rgb', 'camera_cv'}, 'camera fields')
        for k in prev.files:
            hashes[k] = digest(x[k])
            require(hashes[k] == digest(prev[k]), 'native field changed '+k)
    hashes['depth_m'] = digest(x['depth_m'])
    require(re.findall(rb'"depth":\s*"([0-9a-f]{64})"', pins[i]) ==
            [hashes['depth_m'].encode()], 'native depth changed')
    n = len(x['rgb'])
    slots = np.arange(4, n-13, 4)
    require(n in (29, 45) and 'depth_uv' not in x and
            [part['n'] for part in hi[key]['parts']] == ([13] if n == 29 else [13, 29]),
            'unsupported image or prefix extent')
    hp, dp, gp = h/(key+'.npy'), d/(key+'.npy'), g/(key+'.npz')
    require(sha(hp) == hi[key]['sha'] and sha(dp) == di[key]['sha'] and
            sha(gp) == gi[key]['sha'], 'sealed archive drift')
    hidden = np.load(hp, mmap_mode='r', allow_pickle=False)
    depth = np.load(dp, mmap_mode='r', allow_pickle=False)
    require(hidden.shape == (len(slots)*TILES, 2048) and np.isfinite(hidden).all() and
            np.array_equal(depth, blocks(x['depth_m'])), 'old slot alignment')
    # Verify the sealed container, then deserialize only the old pose field.
    with np.load(gp, allow_pickle=False) as poses:
        world, move, error = registered(x, slots, poses['poses'])
    hashes.update(poses=gi[key]['sha'], hidden=hi[key]['sha'], tiles=di[key]['sha'],
                  request=digest(x['request_cv'], x['request_index'], x['command_m']))
    return slots, hidden, world, move, hashes, error


def emit(path, **arrays):
    with path.open('xb') as f:
        np.savez(f, **arrays)
    return sha(path)


def prepare(out, x, row, source, uid):
    slots, hidden, world, move, hashes, error = bind(x, row['key'], source)
    name = uid+'.npz'
    blind = {k: x[k] for k in ('camera_cv', 'K_rgb', 't_s', 'request_cv')}
    blind.update(slots=slots, H=hidden, rgb=x['rgb'][slots])
    view = emit(out/'blind'/name, **blind)
    probe = emit(out/'probe'/name, axial_m=four(blocks(x['depth_m'])))
    result = physical(x['K_rgb'], world, x['depth_m'], slots, move)
    ref = emit(out/'targets'/name, **result)
    dates = np.isfinite(result['first'])
    values = result['first'][dates]
    supports = {k: int(np.sum(result[k])) for k in
                ('ever', 'final', 'latest', 'outside_all', 'final_occluded', 'final_deeper')}
    states = result['post_states'].sum((0, 1))
    count = int(result['count'].sum())
    stats = dict(blocks=len(hidden), support_blocks=int(dates.sum()), points=count,
                 sparse_blocks=int(np.isfinite(result['sparse']).sum()),
                 first_m=float(values.min()) if len(values) else None,
                 span_m=float(np.linalg.norm(move)), **supports,
                 post=dict(zip(STATES, map(int, states), strict=True)))
    return dict(**row, uid=uid, hashes=hashes, error=error, blind=view, probe=probe,
                targets=ref, stats=stats)


def totals(rows):
    data = [r['stats'] for r in rows]
    totals = Counter()
    for x in data:
        have, four_ok = x['points'] > 0, x['sparse_blocks'] > 0
        totals.update(dict(requests=1, blocks=x['blocks'], points=x['points'],
                           strict_blocks=x['support_blocks'], sparse_blocks=x['sparse_blocks'],
                           full=have, sparse=four_ok, no_witness=not have,
                           beyond_four=have and not four_ok, ever=bool(x['ever']),
                           latest=bool(x['latest']), final=bool(x['final']),
                           final_occluded=bool(x['final_occluded']),
                           final_deeper=bool(x['final_deeper']),
                           always_outside=have and x['outside_all'] == x['points']))
    return dict(totals) if data else {'requests': 0}


def summarize(rows):
    return dict(groups=len({r['group'] for r in rows}), scenes=len({r['scene'] for r in rows}),
                all=totals(rows), by_status={s: totals([r for r in rows if r['label'] == s])
                                             for s in LABELS},
                post_point_frames={s: sum(r['stats']['post'][s] for r in rows) for s in STATES},
                max_alignment_error={k: max(r['error'][k] for r in rows)
                                     for k in rows[0]['error']})


def main(out, root, data):
    private, source = sources(root)
    index = source[-1][0][1]
    devs = {s: Development(data, split=s) for s in SIZES}
    plan = {s: selected(dev, private, index) for s, dev in devs.items()}
    for field in ('trial', 'group', 'scene'):
        require(not {r[field] for r in plan['train']} & {r[field] for r in plan['dev']},
                'split overlap '+field)
    for folder in ('blind', 'probe', 'targets'):
        (out/folder).mkdir()
    rng = np.random.default_rng(10673)
    rows = []
    for s, dev in devs.items():
        rng.shuffle(plan[s])
        for row in plan[s]:
            uid = f'{len(rows):03d}'
            print('checking', s, uid, flush=True)
            x = dev.read('main', row['trial'], depth=True)
            rows.append(prepare(out, x, row, source, uid))
    # Scoring only after physical arrays and blind views have all been sealed.
    for s, dev in devs.items():
        group = {r['trial']: r for r in rows if r['split'] == s}
        for r in _selected(dev.root, 'tables/release_inputs.csv', group):
            target = group[r['trial']]
            require(r['send_bank'] == '0' and r['truth'] in LABELS and 'label' not in target,
                    'provider status')
            target['label'] = r['truth']
    save(out/'private.json', rows)
    for key in ('blind', 'probe', 'targets'):
        save(out/key/'index.json', {r['uid']: r[key] for r in rows})
    summary = {s: summarize([r for r in rows if r['split'] == s]) for s in SIZES}
    save(out/'summary.json', summary)
    save(out/'done.json', dict(summary=sha(out/'summary.json'), private=sha(out/'private.json'),
                               inputs=[sha(p/'index.json') for p, _ in source[-1]],
                               **{k: sha(out/k/'index.json') for k in ('blind', 'probe', 'targets')}))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
