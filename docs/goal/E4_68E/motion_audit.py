"""Train-only motion controls. Never select coordinates from the privileged side."""
from collections import Counter, defaultdict
from itertools import combinations, permutations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from check_f3 import PIN, keyed, read, require
from experiments.E4_67C20_data.observe import grid


def measures(directory, item):
    folder = (directory / item['observation_path']).resolve()
    require(folder.parent == (directory / 'observations').resolve(), 'observation route')
    depth = np.load(folder / 'depth/frames.npy', mmap_mode='r', allow_pickle=False)
    old, new = grid(depth[47:49]).astype(float)
    valid = (old > 0) & (new > 0)
    require(np.array_equal(old > 0, new > 0), 'changing depth mask')
    nearer = int(np.count_nonzero(valid & (old - new > .02)))
    farther = int(np.count_nonzero(valid & (new - old > .02)))
    return {'changed': int(nearer + farther > 0), 'area': nearer + farther,
            'approach': nearer - farther}


def main(pack):
    require(hashlib.sha256((pack / 'SHA256SUMS').read_bytes()).hexdigest() == PIN, 'source')
    total = Counter()
    scores = defaultdict(Counter)
    details = []
    for directory in sorted(pack.glob('Sample_*')):
        histories = keyed(read(directory / 'metadata/lineage.json')['histories'], 'history_key')
        require(len(histories) == 3 and all(h['split'] == 'train' and h['family'] == 'F3'
                for h in histories.values()), 'scope')
        obs = {h: measures(directory, item) for h, item in histories.items()}
        truth = keyed(read(directory / 'scoring/physical_truth.json')['rows'], 'candidate_key')
        trios = keyed(read(directory / 'scoring/counterfactual.json')['pairs'], 'dispatch_idx')
        require(set(trios) == set(range(34)), 'action roster')
        edges = Counter()
        for a, b in combinations(histories, 2):
            for trio in trios.values():
                x, y = [truth[trio['by_history'][h]]['labels']['lecs'] for h in (a, b)]
                if (x == 'BLOCK') != (y == 'BLOCK'):
                    edges[(a, b) if x == 'BLOCK' else (b, a)] += 1
        parent = Counter(parents=1)
        for a, b in combinations(histories, 2):
            counts = (edges[a, b], edges[b, a])
            if not sum(counts):
                continue
            both = bool(obs[a]['changed'] and obs[b]['changed'])
            parent['both' if both else 'single'] += sum(counts)
            parent['unique_pairs'] += 1
            parent['both_pairs'] += int(both)
            parent['opposite_pairs'] += int(min(counts) > 0)
            for (i, j), n in zip(((a, b), (b, a)), counts, strict=True):
                for method in obs[i]:
                    d = obs[i][method] - obs[j][method]
                    kind = 'win' if d > 0 else 'loss' if d < 0 else 'tie'
                    scores[method][kind] += n
                    scores[method + ('_both' if both else '_single')][kind] += n
                    parent[method + '_' + kind] += n
        parent['max_order'] = max(sum(edges[k] for k in combinations(order, 2))
                                  for order in permutations(histories))
        total.update(parent)
        details.append(dict(parent=directory.name, counts=dict(+parent)))
    require((total['parents'], total['unique_pairs'], total['both'], total['single']) ==
            (13, 32, 43, 47), 'census')
    print(json.dumps(dict(pin=PIN, total=total, scores=scores, details=details),
                     sort_keys=True, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
