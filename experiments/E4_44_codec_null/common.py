"""Frozen E4.44 inputs and byte-level provenance shared by capture and scoring."""
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import (LEDGERS, SEEDS, SIDES, WORLDS, bits, check,
                                              digest, read, table)
from experiments.E4_30_decode.score import load_capture
from experiments.E4_34_prefix.pair import toggle

BASE = Path(__file__).resolve().parents[2]
DESIGN = 'a07f3aa723735c27576b9c28a68e663350a19821ad45b8ab8a93e69ffbf7c0ae'
PANEL = '6f1fb58a867d0d452c73375c18a2b2d4356110026f63047c0a8c1d820bd98d26'
RECORD = 'de295817386e0c268c156bef8c0cb3e5e76f8ec77a87b27ccf0170868d9e7285'
CAPTURE = '20d8a6fe661f2a8ae08ef00e3f91eb42cb2bfb254af14e713d50a3242eab556d'
ROUNDTRIP = '1c812be63f302336d405dcd766ab193197cd6955e330941d6373e6fc082e2902'
SCORES = 'a5262213529faf43cd349d30ec6ae0fe35194b5bc2cbae8ddcc76514bc822b5a'
REFERENCE = '48b70e9b9d9fb9c3c2ddb274abbf1dbcf3117fba3a36028413ac68758eeee427'
GPU = 'NVIDIA RTX 5880 Ada Generation'
NATIVE = dict(seed=402, torch='2.8.0+cu128', torch_cuda='12.8', vae='fp32',
              autocast='fp16', buffer='bf16', scaling=1.03682)
GROUPS = tuple(product(SEEDS, SIDES, (0, 1)))
CELLS = tuple(product((0, 1), repeat=2))
Z_SHAPE = (32, 8, 30, 52)
BUDGET = 16 * 2**30


def pinned(path, pin):
    check(not path.is_symlink(), 'linked file: ' + str(path))
    raw = path.read_bytes()
    check(digest(raw) == pin, 'hash mismatch: ' + str(path))
    return raw


def sources(panel, decoded, root):
    """Read ledgers only. No pixels from the archived E4.30 videos."""
    pinned(Path(__file__).with_name('design.md'), DESIGN)
    check(os.environ['CAPTURE_PIN'] == CAPTURE, 'unexpected E4.30 capture')
    record = json.loads(pinned(BASE/'docs/goal/E4_30/capture/record.json', RECORD))
    check(record['exit'] == 0 and record['files']['capture.json'] == CAPTURE and
          (decoded.parent/'commit').read_text().strip() == record['commit'], 'E4.30 provenance')
    for name, pin in record['files'].items():
        pinned(decoded/name, pin)
    for name in ('packages', 'devices'):
        pinned(decoded.parent/name, record[name + '_sha256'])
    pinned(root.parent/'packages', record['packages_sha256'])
    entries, pins = load_capture(decoded)
    check(pins['roundtrip'] == ROUNDTRIP, 'E4.30 roundtrip')
    path, pin = LEDGERS[0]
    events = list(map(json.loads, pinned(BASE/'E4 v1/outputs'/path/'events.jsonl', pin).splitlines()))
    past = table(events, 'encode', 'seed world')
    targets = table(events, 'target', 'seed side bit')
    check(set(past) == set(product(SEEDS, WORLDS)) and set(targets) == set(GROUPS),
          'E4.15 census')
    panel_rows = map(json.loads, pinned(panel/'scored/panel.jsonl', PANEL).splitlines())
    for seed, row in zip(SEEDS, panel_rows, strict=True):
        check(row['seed'] == seed, 'panel order')
        for world in WORLDS:
            enc = past[seed, world]
            check(all(row['past'][world][k] == enc[k] for k in ('file_sha256', 'rgb')),
                  'history ledger')
            for side in SIDES:
                clip = entries[seed, world, side, None]
                check(clip['past'] == enc['z'] and clip['dtype'] == 'torch.float16',
                      'E4.30 history or precision')
        for side, bit in product(SIDES, (0, 1)):
            check(all(row['future'][side][str(bit)][k] == targets[seed, side, bit][k]
                      for k in ('file_sha256', 'rgb')), 'reference ledger')
    return past, targets, entries


def worlds(side, opposite):
    other = SIDES[1 - SIDES.index(side)]
    off, = [w for w in WORLDS if bits(w, side) == 0 and bits(w, other) == opposite]
    on = toggle(off, side)
    check(bits(on, side) == 1 and bits(on, other) == opposite, 'opposite wall changed')
    return off, on


def sensor(path, length, record):
    raw = pinned(path, record['file_sha256'])
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        check(archive.files == ['rgb'], 'sensor fields')
        rgb = archive['rgb']
    check(rgb.shape == (length, 480, 832, 3) and rgb.dtype == np.uint8 and
          all(digest(x.tobytes()) == record[k] for k, x in
              (('rgb', rgb), ('first', rgb[0]), ('last', rgb[-1]))), 'E4.15 sensor bytes')
    return rgb


def inputs(panel, past, targets, key):
    """The only capture-time future path is the literal bit-zero file."""
    seed, side, opposite = key
    check(key in GROUPS, 'group')
    f = targets[seed, side, 0]
    future = sensor(panel/'future'/f'{seed}_{side}_0.npz', 17, f)
    clips, rows = [], []
    for b, world in enumerate(worlds(side, opposite)):
        h = past[seed, world]
        history = sensor(panel/'past'/f'{seed}_{world}.npz', 13, h)
        check(np.array_equal(history[-1], future[0]), 'discontinuous splice')
        clip = np.concatenate((history, future[1:]), axis=0)
        clips.append(clip)
        rows.append(dict(b=b, world=world, history_file=h['file_sha256'], history_rgb=h['rgb'],
                         current=h['last'], future_bit=0, future_file=f['file_sha256'],
                         future_rgb=f['rgb'], input_rgb=digest(clip.tobytes())))
    check(np.array_equal(clips[0][12:], clips[1][12:]) and
          not np.array_equal(clips[0][:12], clips[1][:12]), 'history/future isolation')
    return clips, rows


def identity(key):
    seed, side, opposite = key
    return dict(seed=seed, side=side, opposite=opposite)


def stem(key):
    return '_'.join(map(str, key))


def as_float(words):
    """Recreate BF16 exactly in FP32 before differencing in FP64."""
    check(words.dtype == np.uint16, 'expected native BF16 words')
    value = (words.astype(np.uint32) << 16).view(np.float32)
    check(np.isfinite(value).all(), 'nonfinite BF16')
    return value.astype(np.float64)


def encoded(key, origins, codes, entries):
    seed, side, opposite = key
    rows, ends = [], []
    for b, (world, origin, z) in enumerate(zip(worlds(side, opposite), origins, codes, strict=True)):
        check(z.shape == Z_SHAPE and z.dtype == np.uint16 and z.flags.c_contiguous and
              (origin['b'], origin['world'], origin['future_bit']) == (b, world, 0),
              'encoded source')
        ref = entries[seed, world, side, None]
        p, r = np.split(z, 2, axis=1)
        past = digest(p.tobytes())
        check(past == ref['past'], 'history latent mismatch')
        check(b or digest(z) == ref['z'], 'Z0 differs from E4.30')
        ends.append(as_float(r))
        rows.append(dict(**origin, z=digest(z), past=past, end=digest(r.tobytes()),
                         file=f'z_{stem(key)}_{b}.npy'))
    delta = ends[1] - ends[0]
    return dict(stage='encoded', **identity(key), streams=rows,
                r_l2=float(np.sqrt(np.sum(delta**2))), r_max=float(np.abs(delta).max()))


def cell(key, a, b, codes, entries):
    seed, side, opposite = key
    pair = worlds(side, opposite)
    ref = entries[seed, pair[a], side, None]
    z = np.concatenate((codes[a][:, :4], codes[b][:, 4:]), axis=1)
    reuse = a == b == 0
    row = dict(stage='cell', **identity(key), a=a, b=b, bit=0, world=pair[a], source=pair[b],
               past=ref['past'], end=digest(codes[b][:, 4:].tobytes()), z=digest(z),
               prefix=ref['prefix'], dtype=ref['dtype'], reused=reuse)
    if reuse:
        check(row['z'] == ref['z'], '00 reuse mismatch')
        row.update({k: ref[k] for k in ('file', 'file_sha256', 'y', 'rgb')})
    else:
        row['file'] = f'codec_{stem(key)}_{a}{b}.npy'
    return row


def verify_group(folder, key, origins, record, cells, entries):
    codes, pins = [], []
    for b, stream in enumerate(record['streams']):
        pin = stream['file_sha256']
        codes.append(read(folder/f'z_{stem(key)}_{b}.npy', Z_SHAPE, np.uint16, pin))
        pins.append(pin)
    expected = encoded(key, origins, codes, entries)
    for stream, pin in zip(expected['streams'], pins, strict=True):
        stream['file_sha256'] = pin
    check(expected == record, 'encoding provenance')
    for (a, b), row in zip(CELLS, cells, strict=True):
        wanted = cell(key, a, b, codes, entries)
        check(all(row[k] == v for k, v in wanted.items()), 'cell provenance')
        check(all(len(bytes.fromhex(row[k])) == 32 for k in ('rgb', 'y', 'file_sha256')),
              'video fingerprint')
