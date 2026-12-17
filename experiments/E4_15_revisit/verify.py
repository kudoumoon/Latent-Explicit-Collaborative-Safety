"""CPU verification of the E4.15 prediction and independent reference streams."""
from collections import Counter
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np

from experiments.E4_02_history.analyze import LAYERS, TARGETS, check, check_hash, digest, records
from experiments.E4_02_history.scene import Y
from experiments.E4_04_range.audit import bf16_nearest
from .scene import SEEDS, SIDES, WORLDS, geometry, positions


SHAPE = (32, 4, 30, 52)
ORDER = tuple(product(SIDES, (0, 1)))
F = 640*480/720
K = [[F/832, 0., .5], [0., F/480, .5], [0., 0., 1.]]
METADATA = ('commit', 'panel.jsonl', 'inputs.sha256', 'assets.sha256', 'design.md', 'run.py',
            'launch_gpu.sh', 'dit_tap.py', 'hy_load.py', 'events.jsonl', 'predictions.sha256',
            'prefix.sha256')


def _manifest(path, expected):
    entries = {}
    for line in path.read_text().splitlines():
        value, name = line.split('  ', 1)
        check(name not in entries, 'duplicate digest')
        entries[name] = value
    check(entries == expected, path.name)


def _panel(path):
    rows = records(path)
    inputs = {}
    check([r['seed'] for r in rows] == list(SEEDS), 'panel layout order')
    for row in rows:
        check(row['geometry'] == geometry(row['seed']), 'physical geometry')
        past, future = row['past'], row['future']
        check(set(past) == set(WORLDS) and set(future) == set(SIDES) and
              all(set(future[s]) == {'0', '1'} for s in SIDES), 'panel keys')
        clips = [*past.values(), *(future[s][str(b)] for s, b in ORDER)]
        for clip in clips:
            check_hash(clip['rgb'])
            check_hash(clip['file_sha256'])
        check(len({clip['rgb'] for clip in clips}) == len(clips), 'indistinct panel videos')
        seed = row['seed']
        for world in WORLDS:
            inputs[f'past/{seed}_{world}.npz'] = past[world]['file_sha256']
        for side, bit in ORDER:
            inputs[f'future/{seed}_{side}_{bit}.npz'] = future[side][str(bit)]['file_sha256']
        for side, world in zip(SIDES, ('L', 'R')):
            for clip, length in ((past[world], 13), (future[side]['1'], 17)):
                area = clip['changed']
                check(len(area) == length and area[0] == area[-1] == 0 and area[8] > 0
                      and (length != 13 or area[4] > 0)
                      and all(type(n) is int and 0 <= n <= 416*480 for n in area), 'visible pixels')
    _manifest(path.parent/'inputs.sha256', inputs)
    return {r['seed']: r for r in rows}


def _array(path, row):
    """Rebuild the native bytes exactly from the lossless FP32 expansion."""
    check(not path.is_symlink(), 'linked output')
    raw = path.read_bytes()
    check(digest(raw) == row['digest'], 'NPY file hash')
    stream = BytesIO(raw)
    x = np.load(stream, allow_pickle=False)
    check(isinstance(x, np.ndarray) and x.shape == SHAPE and x.dtype == np.float32
          and np.isfinite(x).all() and stream.tell() == len(raw), 'invalid NPY tensor')
    check(digest(x.tobytes()) == row['array'], 'FP32 array hash')
    dtype = row['dtype']
    if dtype == 'torch.bfloat16':
        bits = x.view(np.uint32)
        check(not (bits & 0xffff).any(), 'not a BF16 expansion')
        native = (bits >> 16).astype(np.uint16)
    elif dtype == 'torch.float16':
        check(np.max(np.abs(x)) <= np.finfo(np.float16).max, 'FP16 range')
        native = x.astype(np.float16)
        check(native.astype(np.float32).tobytes() == x.tobytes(), 'not an FP16 expansion')
    else:
        check(dtype == 'torch.float32', 'unexpected output precision')
        native = x
    check(digest(native.tobytes()) == row['native'], 'native output hash')
    return x


def _clip(row, clip):
    for field in ('first', 'last'):
        check_hash(row[field])
    check(row['first'] == row['last'] and row['rgb'] == clip['rgb']
          and row['file_sha256'] == clip['file_sha256'], 'clip or endpoints')


def load(root: Path):
    """Verify all stored arrays and pairing invariants before returning FP32 data."""
    check((root/'exit_code').read_text().strip() == '0', 'incomplete GPU job')
    panel = _panel(root/'panel.jsonl')
    path = root/'events.jsonl'
    raw = path.read_bytes()
    events = records(path)
    lines = raw.splitlines(keepends=True)
    check(len(events) == len(lines), 'event file length')
    cursor = 0
    seconds = Counter()

    def take(stage, **keys):
        nonlocal cursor
        check(cursor < len(events), ('missing event', stage))
        row = events[cursor]
        cursor += 1
        check(row.get('stage', 'module') == stage and all(row[k] == v for k, v in keys.items()),
              ('event order or mismatch', stage, keys))
        if stage not in ('start', 'module', 'targets_start'):
            check(0 < row['seconds'] <= 2400, ('event timing', stage))
            seconds[stage] += row['seconds']
        return row

    start = take('start', seeds=list(SEEDS), worlds=list(WORLDS), sides=list(SIDES),
                 layers=list(LAYERS), prompt='A first-person view in a room.', write_t=14, query_t=1000,
                 K_nominal=K, K_bf16=bf16_nearest(K).tolist())
    take('module', module='vae', dtype='torch.float32', tensors=218)
    encoded, current = {}, {}
    for seed, world in product(SEEDS, WORLDS):
        r = take('encode', seed=seed, world=world)
        _clip(r, panel[seed]['past'][world])
        for k in ('z', 'initial', 'vision'):
            check_hash(r[k])
        common = r['first'], r['initial'], r['vision']
        check(current.setdefault(seed, common) == common, 'shared visual conditions')
        encoded[seed, world] = r['z']

    take('module', module='transformer/480p_i2v', dtype='torch.bfloat16', tensors=1905)
    pred, target, files, noise, precision = {}, {}, {}, {}, {}
    for seed in SEEDS:
        order = ORDER if seed % 2 else ORDER[::-1]
        text = None
        for world in WORLDS:
            write = take('write', seed=seed, world=world, z=encoded[seed, world],
                         view_z=bf16_nearest(-.4*Y[::4]).tolist(), code=[0, 18, 0, 9])
            if text is None:
                text = write['text']
            check(write['text'] == text and len(write['hidden']) == len(LAYERS), 'write cache')
            for h in (text, write['kv'], write['input'], *write['hidden']):
                check_hash(h)
            first = {}
            for repeat in range(2 if seed == SEEDS[0] else 1):
                for side, n in (order[::-1] if repeat else order):
                    x = positions(side)[4::4]
                    row = take('reverse' if repeat else 'query', seed=seed, world=world,
                               side=side, n=n, kv=write['kv'], text=text, noise_seed=seed+100000*n,
                               view_x=bf16_nearest(-.4*x).tolist(),
                               code=np.where(np.diff(x, prepend=0.) > 0, 27, 36).tolist())
                    pair = row['noise'], row['input']
                    check(noise.setdefault((seed, n), pair) == pair, 'unpaired noise or input')
                    check(set(row['hashes']) == set(TARGETS), 'query layers')
                    for h in (*pair, *row['hashes'].values()):
                        check_hash(h)
                    check(row['native'] == row['hashes']['output'], 'output tensor identity')
                    stable = {k: v for k, v in row.items() if k not in ('stage', 'same', 'seconds')}
                    if repeat:
                        check(row['same'] is True and first[side, n] == stable, 'reverse mismatch')
                        continue
                    first[side, n] = stable
                    check(precision.setdefault('pred', row['dtype']) == row['dtype'], 'query precision')
                    name = f'pred_{seed}_{world}_{side}_{n}.npy'
                    files[name] = row['digest']
                    pred[seed, world, side, n] = _array(root/name, row)
    check(all(len(set(values)) == 2*len(SEEDS) for values in zip(*noise.values())),
          'reused noise or query input')
    end = take('end')
    check(len(end['prompt_hash']) == 2, 'text inputs')
    for h in end['prompt_hash']:
        check_hash(h)
    # The VAE process hashes the exact event prefix before it appends anything.
    prefix = digest(b''.join(lines[:cursor]))
    take('targets_start', prediction_events=prefix, torch=start['torch'], gpu=start['gpu'])
    _manifest(root/'prefix.sha256', {'events.jsonl': prefix})
    _manifest(root/'predictions.sha256', files)
    take('module', module='vae', dtype='torch.float32', tensors=218)
    for seed, side, bit in product(SEEDS, SIDES, (0, 1)):
        row = take('target', seed=seed, side=side, bit=bit, first=current[seed][0])
        _clip(row, panel[seed]['future'][side][str(bit)])
        check(precision.setdefault('target', row['dtype']) == row['dtype'], 'target precision')
        name = f'target_{seed}_{side}_{bit}.npy'
        files[name] = row['digest']
        target[seed, side, bit] = _array(root/name, row)
        if bit:
            check(not np.array_equal(target[seed, side, 0], target[seed, side, 1]), 'zero target contrast')
    stop = take('targets_end')
    check(cursor == len(events) and end['seconds'] + stop['seconds'] <= 2400, 'end or budget')
    check({p.name for p in root.glob('*.npy')} == set(files), 'output files')
    metadata = {name: digest((root/name).read_bytes()) for name in METADATA}
    _manifest(root/'private.sha256', {**metadata, **files})
    peaks = {}
    for name, row in [('prediction', end), ('reference', stop)]:
        check(0 < row['allocated'] <= row['reserved'], 'GPU memory')
        peaks[name] = dict(allocated=row['allocated'], reserved=row['reserved'])
    counts = Counter(r.get('stage', 'module') for r in events)
    stats = dict(gpu=start['gpu'], torch=start['torch'], counts=dict(counts), precision=precision,
                 seconds=end['seconds']+stop['seconds'], timing_s=dict(seconds), peaks=peaks,
                 allocated=max(end['allocated'], stop['allocated']),
                 reserved=max(end['reserved'], stop['reserved']),
                 events_sha256=digest(raw), prediction_events=prefix,
                 panel_sha256=digest((root/'panel.jsonl').read_bytes()),
                 scope='Stored arrays and event identities. Cache and hidden tensors are not archived.')
    return pred, target, stats
