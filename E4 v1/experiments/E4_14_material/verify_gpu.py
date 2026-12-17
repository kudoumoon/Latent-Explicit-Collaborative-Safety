"""CPU preflight and independent verification of the E4.14 descriptor archive."""
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, check_hash, digest, records


COUNT = 144
ADVANCES = 96
WIDTHS = dict(vit=1152, vae=32, b27=2048, b33=2048)
ASSETS = '9ba83cbb113f4c6a0a05c5a53555309f70524e2948508765e9bfa0ae326a44e7'
REPO = Path(__file__).resolve().parents[2]
SOURCES = {name: Path(__file__).parent/name for name in
           ('gpu.py', 'verify_gpu.py', 'launch_gpu.sh', 'design.md')}
SOURCES.update({'dit_tap.py': REPO/'src/wms/dit_tap.py',
                'hy_load.py': REPO/'experiments/E4_01_dit/run.py'})


def manifest(path, expected):
    lines = path.read_text().splitlines()
    entries = {}
    for row in lines:
        h, name = row.split('  ', 1)
        check_hash(h)
        check(name in expected and name not in entries, ('manifest entry', name))
        entries[name] = h
    check(set(entries) == expected, ('manifest coverage', path.name))
    return entries


def preflight(panel, root):
    """Keep the scientific panel out of the model process."""
    score = panel/'scored'
    files = {p.name for p in (panel/'clips').glob('*.npz')}
    check(len(files) == COUNT and all(re.fullmatch(r'[0-9a-f]{64}\.npz', n) for n in files),
          'expected exactly 144 unique RGB clips')
    manifest(root/'clips.sha256', files)
    check((score/'clips.sha256').read_bytes() == (root/'clips.sha256').read_bytes(), 'panel manifest')
    lines = (panel/'scored.sha256').read_text().splitlines()
    for name in ('summary.json', 'clips.sha256'):
        check(lines.count(digest((score/name).read_bytes()) + '  ' + name) == 1,
              ('unsigned panel artifact', name))
    summary = json.loads((score/'summary.json').read_text())
    check(summary['eligible'] is True and summary['clips'] == COUNT,
          'CPU screen did not authorize a GPU comparison')
    receipt = dict(eligible=True, summary_sha256=digest((score/'summary.json').read_bytes()),
                   scored_sha256=digest((panel/'scored.sha256').read_bytes()),
                   clips_sha256=digest((root/'clips.sha256').read_bytes()),
                   commit=(panel/'commit').read_text().strip(), clips=len(files))
    with (root/'panel.json').open('x') as f:
        print(json.dumps(receipt, allow_nan=False), file=f)


def archive(root, keys):
    check((root/'exit_code').read_text().strip() == '0', 'incomplete GPU job')
    commit = (root/'commit').read_text().strip()
    check(re.fullmatch('[a-f0-9]{40}', commit) and
          (root/'panel.commit').read_text().strip() == commit, 'CPU/GPU commit')
    check(len(keys) == COUNT, 'clip count')
    for key in keys:
        check_hash(key)
    clips = manifest(root/'clips.sha256', {k+'.npz' for k in keys})
    clip_hash = digest((root/'clips.sha256').read_bytes())
    receipt, = records(root/'panel.json')
    check(receipt['eligible'] is True and receipt['clips'] == COUNT and
          receipt['clips_sha256'] == clip_hash and receipt['commit'] == commit, 'panel receipt')
    for k in ('summary_sha256', 'scored_sha256'):
        check_hash(receipt[k])
    expected = {f'desc_{k}.npz' for k in keys}
    check({p.name for p in root.glob('*.npz')} == expected, 'descriptor files')
    files = expected | set(SOURCES) | {'events.jsonl', 'commit', 'panel.commit', 'panel.json',
                                       'clips.sha256', 'assets.sha256'}
    hashes = manifest(root/'private.sha256', files)
    check(hashes['assets.sha256'] == ASSETS, 'HY asset pins')
    for name in files - expected:
        check(not (root/name).is_symlink() and digest((root/name).read_bytes()) == hashes[name], name)
    for name, original in SOURCES.items():
        check(digest(original.read_bytes()) == hashes[name], ('source mismatch', name))
    return clips, hashes, receipt


def bf16(x):
    bits = np.array(x, np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def camera(row):
    eye = np.asarray(row['eye'], dtype=float)
    u = np.arange(4)/9.
    early = 1.05*u*u*(3.-2*u)
    check(eye.shape == (4,) and eye[0] == 0. and
          (np.all(eye == 0.) or np.allclose(eye, early, atol=1e-14, rtol=0)), 'window motion')
    check(np.array_equal(row['view_z'], bf16(-.4*eye)), 'camera transform')
    check(row['code'] == (9*(np.diff(eye, prepend=0.) > 0.)).tolist(), 'action')
    f = 640*480/720
    check(np.array_equal(row['K'], bf16([[f/832, 0, .5], [0, f/480, .5], [0, 0, 1]])), 'calibration')
    check_hash(row['view'])


def verify_desc(path, wr, file_hash):
    check(not path.is_symlink(), 'linked descriptor')
    raw = path.read_bytes()
    check(digest(raw) == wr['digest'] == file_hash, 'descriptor file SHA256')
    with np.load(BytesIO(raw), allow_pickle=False) as saved:
        check(sorted(saved.files) == sorted(WIDTHS), 'descriptor methods')
        descs = dict(saved)
    for name, width in WIDTHS.items():
        x = descs[name]
        check(x.shape == (2, width) and x.dtype == np.float64 and np.isfinite(x).all(),
              ('descriptor format', name))
        check(digest(x.tobytes()) == wr['desc'][name], ('descriptor hash', name))
    check(wr['sizes'] == {k: x.nbytes for k, x in descs.items()}, 'descriptor bytes')
    return descs


def load(root: Path, keys: set):
    """Return descriptors by clip and method, plus JSON-compatible audit statistics."""
    clips, hashes, receipt = archive(root, keys)
    order = sorted(keys)
    events = records(root/'events.jsonl')
    stream = iter(events)
    counts = Counter(r.get('stage', 'module') for r in events)
    times = Counter()

    def take(stage, **expected):
        event = next(stream, None)
        check(event is not None and event.get('stage', 'module') == stage and
              all(event[k] == v for k, v in expected.items()), ('event order or mismatch', stage))
        return event

    def timed(row, kind, names):
        for name in names:
            check(row[name] > 0, ('elapsed', name))
            times[kind+'_'+name] += row[name]
        if 'vit_seconds' in names:
            check(math.isclose(row['seconds'], row['vit_seconds']+row['vae_seconds'], rel_tol=1e-10),
                  'encode timing')

    def repeat(kind, row, fields):
        copy = take('repeat_'+kind, same=True)
        timed(copy, 'repeat_'+kind, fields)
        ignore = {*fields, 'stage', 'same', 'digest'}
        stable = lambda event: {k: v for k, v in event.items() if k not in ignore}
        check(stable(copy) == stable(row), ('non-repeatable', kind))

    start = take('start', clips=order, layers=[27, 33], seed=414,
                 prompt='A first-person view in a room.', timestep=14)
    take('module', module='vae', dtype='torch.float32', tensors=218)
    encoder = take('encoder', bucket=[480, 832], vision_size=dict(height=384, width=384),
                   patch=[14, 14], stride=[14, 14], grid=[27, 27], vision_dtype='torch.float16',
                   vae_autocast='torch.float16', latent_dtype='torch.bfloat16', aggregate='float64')
    check(encoder['resample'] in range(6), 'processor filter')
    encoded, descs, views = {}, {}, {}
    for key in order:
        row = take('encode', clip=key, rgb=key, input_sha256=clips[key+'.npz'])
        encoded[key] = row
        fields = ('seconds', 'vit_seconds', 'vae_seconds')
        timed(row, 'encode', fields)
        for name in ('weights', 'vision_weights', 'pixels', 'vit', 'vision', 'initial', 'z'):
            check_hash(row[name])
        check(set(row['desc']) == {'vit', 'vae'}, 'early descriptors')
        for name, max_area in [('weight_sum', 1560), ('vision_weight_sum', 729)]:
            check(len(row[name]) == 2 and all(0 < a <= max_area for a in row[name]), name)
        if key == order[0]:
            repeat('encode', row, fields)
    take('module', module='transformer/480p_i2v', dtype='torch.bfloat16', tensors=1905)
    for key in order:
        row = encoded[key]
        wr = take('write', clip=key, **{k: row[k] for k in ('z', 'vision', 'initial', 'eye')})
        fields = ('seconds', 'cache_seconds', 'pool_seconds', 'audit_seconds')
        timed(wr, 'write', fields)
        camera(wr)
        check(views.setdefault(tuple(wr['eye']), wr['view']) == wr['view'], 'view hash')
        check_hash(wr['kv'])
        check(set(wr['hidden']) == {'27', '33'} and set(wr['desc']) == set(WIDTHS), 'layers')
        for value in wr['hidden'].values():
            check_hash(value)
        check(all(wr['desc'][k] == v for k, v in row['desc'].items()), 'changed early descriptor')
        path = root/f'desc_{key}.npz'
        descs[key] = verify_desc(path, wr, hashes[path.name])
        if key == order[0]:
            repeat('write', wr, fields)
    advancing = sum(r['eye'][-1] > 0 for r in encoded.values())
    check(advancing == ADVANCES and len(set(views.values())) == 2, 'camera groups')
    end = take('end', clips=len(keys), writes=len(keys)+1)
    check(next(stream, None) is None and 0 < end['allocated'] <= end['reserved']
          and 0 < end['seconds'] <= 2400, 'job end')
    check(len(end['prompt_hash']) == 2, 'text states')
    for value in end['prompt_hash']:
        check_hash(value)
    return descs, dict(commit=receipt['commit'], clips=len(keys), writes=end['writes'],
                       gpu=start['gpu'], torch=start['torch'], counts=dict(counts),
                       events_sha256=hashes['events.jsonl'], clips_sha256=receipt['clips_sha256'],
                       private_sha256=digest((root/'private.sha256').read_bytes()),
                       panel_summary_sha256=receipt['summary_sha256'], scored_sha256=receipt['scored_sha256'],
                       advancing=advancing, stationary=len(keys)-advancing, allocated=end['allocated'],
                       reserved=end['reserved'], seconds=end['seconds'], timing_s=dict(times),
                       descriptor_bytes={k: 2*width*8 for k, width in WIDTHS.items()},
                       scope='Clip pairs per file. Event hashes only for unarchived intermediate tensors.')


if __name__ == '__main__':
    preflight(*map(Path, sys.argv[1:]))
