"""Read a confirmed timeout once. Keep raw ledgers separate and immutable."""
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.E4_29_increment.run import (
    SEEDS, SHAPE, WORLDS, SIDES, check, digest, read, saved, table,
)
from experiments.E4_29_increment.fit import bf

SOURCE_COMMIT = 'aed9565ac9cd2c6c16b5c496a5e53097c88ba8aa'
SOURCE_TASK = 'vae27_aed9565ac9'
TOKENS = (4, 30, 52, 2048)
TIMING = {'seconds', 'allocated', 'reserved'}


def exact(actual, expected):
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        check(a.keys() == b.keys() and all(a[k] == b[k] for k in b.keys()-TIMING),
              f'prefix mismatch at {i}')


def split_prefix(rows, reference):
    start = next(i for i, r in enumerate(reference) if r.get('stage') == 'write')
    end = next(i for i, r in enumerate(reference) if r.get('stage') == 'end')
    check(start < len(rows) <= end, 'not a prediction prefix')
    exact(rows, reference[:len(rows)])
    boundaries = [i for i in range(start, end) if reference[i].get('stage') == 'write'
                  and reference[i]['world'] == WORLDS[0]] + [end]
    check([reference[i]['seed'] for i in boundaries[:-1]] == list(SEEDS), 'seed order')
    count = sum(i <= len(rows) for i in boundaries[1:])
    check(0 < count < len(SEEDS), 'need a nonempty proper prefix')
    return start, boundaries[count], list(SEEDS[:count])


def verify_files(folder, seeds, reference):
    enc = table(reference, 'encode', 'seed world')
    writes = table(reference, 'write', 'seed world')
    queries = table(reference, 'query', 'seed world side n')
    for s in seeds:
        cur = read(folder/f'current_{s}.npy', (32, 30, 52), np.float32)
        fp16 = cur.astype(np.float16)
        check(np.isfinite(cur).all() and np.array_equal(cur, fp16)
              and all(digest(fp16) == enc[s, w]['initial'] for w in WORLDS), 'current')
        for n in range(2):
            bf(folder/f'noise_{s}_{n}.npy', SHAPE, queries[s, 'O', 'left', n]['noise'])
        for w in WORLDS:
            bf(folder/f'vae_{s}_{w}.npy', SHAPE, enc[s, w]['z'])
            bf(folder/f'b33_{s}_{w}.npy', TOKENS, writes[s, w]['hidden'][3])
            for side in SIDES:
                for n in range(2):
                    ref = queries[s, w, side, n]
                    stem = f'{s}_{w}_{side}_{n}.npy'
                    bf(folder/('b27_'+stem), TOKENS, ref['hashes']['27'])
                    saved(folder/('pred_'+stem), ref)


def prepare(workspace, out, reference, expected_hash):
    track = workspace/'workspace/incoming'/SOURCE_TASK
    runs = list(map(Path, (track/'runs').read_text().splitlines()))
    check(len(runs) == 2 and (track/'exit').read_text().strip() == '1'
          and (track/'end').is_file() and
          (track/'log').read_text().strip().endswith('TimeoutError: capture'), 'source termination')
    head, source = runs
    for run, rc in zip(runs, ['0', '1'], strict=True):
        check(run.resolve().parent == (workspace/'E4 v2/outputs/E4_27_binding').resolve()
              and (run/'commit').read_text().strip() == SOURCE_COMMIT
              and (run/'exit').read_text().strip() == rc, 'source identity')
    events = [json.loads(line) for line in (head/'data/events.jsonl').read_bytes().splitlines()]
    check([r['case'] for r in events] == list(range(38)) and
          all(r['action'] and r['same'] == dict(logits=True, intent=True, risk=True)
              for r in events), 'source head')
    raw = (source/'data/events.jsonl').read_bytes()
    check(raw.endswith(b'\n') and sha256(raw).hexdigest() == expected_hash, 'source ledger')
    rows = [json.loads(line) for line in raw.splitlines()]
    start, stop, seeds = split_prefix(rows, reference)
    files = {}
    for seed in seeds:
        arrays = sorted((source/'data').glob(f'*_{seed}*.npy'))
        check(len(arrays) == 43, 'source file count')
        for path in arrays:
            check(not path.is_symlink() and path.is_file() and path.stat().st_size < 26000000,
                  'source array')
            file_hash = digest(path.read_bytes())
            with path.open('rb') as src, (out/path.name).open('xb') as dest:
                shutil.copyfileobj(src, dest)
            check(digest((out/path.name).read_bytes()) == file_hash, 'copy mismatch')
            files[path.name] = file_hash
    verify_files(out, seeds, reference)
    evidence = dict(source=source.name, revision=SOURCE_COMMIT, source_exit=1,
                    source_sha256=expected_hash, start=start, stop=stop, reused=seeds,
                    recomputed=list(SEEDS[len(seeds):]), files=files)
    with (out/'resume.json').open('x') as stream:
        json.dump(evidence, stream, indent=2)
    return seeds, start, rows[start:stop]


def publish(stage, out):
    """Only link verified local copies after the frozen predictor finishes."""
    check((out/'events.jsonl').is_file(), 'missing new prediction ledger')
    info = json.loads((stage/'resume.json').read_text())
    names = [*info['files'], 'resume.json']
    check(all(not (out/name).exists() and not (out/name).is_symlink() for name in names),
          'prefix collision')
    for name in names:
        (out/name).hardlink_to(stage/name)
