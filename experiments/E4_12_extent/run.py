"""E4.12-D01. All estimates precede evaluation of both candidate paths."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E2_13_delayed.run import fingerprint
from experiments.E4_02_history.analyze import check, digest, records
from experiments.E4_05_witness.probe import state
from experiments.E4_09_recheck.run import evidence
from . import readout, scene
from .audit import score


def run(root):
    public, private = root/'scored', root/'private'
    public.mkdir()
    private.mkdir()
    paths = scene.paths()
    for p in paths.values():
        p.setflags(write=False)
    with (public/'actions.jsonl').open('x') as actions, (public/'histories.jsonl').open('x') as histories:
        for seed in scene.SEEDS:
            for world in scene.WORLDS:
                meta = scene.generate(seed, world)
                frames = scene.render(meta)
                check(all(np.isfinite(v).all() for f in frames for v in f.values()), 'sensor')
                hashes = list(map(fingerprint, frames))
                file = private/f'{seed}_{world}.npz'
                with file.open('xb') as handle:
                    np.savez_compressed(handle, **{k: np.stack([f[k] for f in frames]) for k in frames[0]})
                with np.load(file, allow_pickle=False) as inputs:
                    copied = dict(inputs)
                check([fingerprint({k: v[i] for k, v in copied.items()}) for i in range(13)] == hashes,
                      'archive round trip')
                snap, costs = readout.write(frames)
                idx, costs['index_ns'] = readout.index(frames)
                before, inputs = snap.digest(), json.dumps(idx)
                preds = {k: readout.read(snap, idx, p) for k, p in paths.items()}
                for k in reversed(paths):
                    check(readout.read(snap, idx, paths[k])[0] == preds[k][0], 'candidate order')
                check(before == snap.digest() and inputs == json.dumps(idx)
                      and hashes == list(map(fingerprint, frames)), 'mutation')
                prefix = digest(''.join(hashes).encode())
                hist = dict(meta=meta, prefix=prefix, hashes=hashes, costs=costs, snapshot=before,
                            archive=file.name, sha256=digest(file.read_bytes()))
                print(json.dumps(hist, allow_nan=False), file=histories, flush=True)
                gaps = scene.truth(meta, paths)
                for cid, path in paths.items():
                    pred, times = preds[cid]
                    ev = evidence(frames, meta['solids'], pred['center'], pred['source'])
                    row = dict(seed=seed, world=world, cid=cid, prefix=prefix, path=path.tolist(),
                               evidence=ev, truth=state(gaps[cid]), true_gap=gaps[cid], **pred, **times)
                    print(json.dumps(row, allow_nan=False), file=actions, flush=True)
            print('completed', seed, flush=True)
    result = score(records(public/'histories.jsonl'), records(public/'actions.jsonl'))
    (public/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
