"""CPU gate. Bind C's native readings and compare the exact HY pixel inputs."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_66C_hy.capture import check, sha, store, read, tensor_sha

PANEL = '56f53e08c1b7f8569580e61ad5a4d2c4160ecf7205e910f31df0065c3d979375'
RECEIPTS = ('d6652f01b86fcc1af427048162c5cbe09f0f9d9dc837cbdcb0840afeacaffe1f',
            '701f4586294e1779c28cf3ccd225a5a3807a9ff73623cfd12892b1d9d86bdb19')


def main(out, root, aligned, pin, pilot, other):
    import world_models.hy_worldplay as hy
    torch.set_num_threads(2)
    check(sha(root/'panel.json') == PANEL and sha(aligned/'pairs.json') == pin, 'manifest')
    inputs = json.loads((root/'panel.json').read_bytes())['inputs']
    pairs = json.loads((aligned/'pairs.json').read_bytes())
    check([x['split'] for x in pairs] == ['train']*4 + ['dev']*4, 'scope')
    refs = {}
    for folder, expected in zip((pilot, other), RECEIPTS, strict=True):
        check(sha(folder/'done.json') == expected, 'native reference')
        refs.update(json.loads((folder/'done.json').read_bytes())['records'])
    checks = []
    for row in pairs:
        results, frames, paths = [], [], []
        for i in row['indices']:
            rgb, path, k = read(root, i, inputs[i])
            paths.append((path, k))
            t = hy.to_model_frames(rgb)
            frames.append(t)
            file = (pilot if i < 8 else other)/f'{i:03d}.json'
            check(sha(file) == refs[str(i)], 'C reference')
            record = json.loads(file.read_bytes())
            check(record['source'] == inputs[i]['file'] and len(rgb) == row['frames']
                  and record['slots'] == len(path), 'ID')
            results.append(dict(index=i, source=record['source'], pixels=tensor_sha(t),
                                visual=record['visual'], tail=record['tail']))
        check(all(np.array_equal(x,y) for x,y in zip(*paths, strict=True)), 'camera')
        diff = [i for i in range(row['frames']) if not torch.equal(frames[0][:,:,i], frames[1][:,:,i])]
        check(set(diff) <= set(row['diff']['rgb']), 'unexpected image difference')
        suffix = row['frames'] - 1 - max(diff, default=-1)
        checks.append(dict(sides=results, pixels_diff=diff, pixels_suffix=suffix,
                           suffix=row['suffix'], frames=row['frames']))
        print('model suffix', len(checks), suffix, flush=True)
    store(out/'ready.json', dict(pairs=checks, panel=PANEL, raw=pin))


if __name__ == '__main__':
    folder, root, aligned, pin, pilot, other = sys.argv[1:]
    main(Path(folder), Path(root), Path(aligned), pin, Path(pilot), Path(other))
