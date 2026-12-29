"""B7. Lock both speed proposals before any midpoint depth queries."""
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from .intake import dump, digest
from .foreground_score import read_blind, B3
from .pair_run import observation, ledger, B4
from .background_replay import ranks, BRIDGE, HEADS, TRAIN, _npz, check
from .interpolate import verify


def nominate(scores, donors):
    ids = {k: v.reshape(90, 12, 1560).argmax(2)+1560*np.arange(12)
           for k, v in scores.items()}
    pairs = {k: (p[:, 4:], p[:, 1:9]) for k, p in ids.items()}
    for k in HEADS:
        left, right = pairs[k]
        for j, peer in enumerate(donors, 1):
            pairs[k+f'_early{j}'] = left, right[peer]
            pairs[k+f'_both{j}'] = left[peer], right[peer]
        for tag in ('warp', 'mean'):
            pairs[k+'_'+tag] = left, pairs[tag][1]
    require(len(pairs) == 26, 'B7 roster')
    return pairs


def main(out, prep, writer, train, b6, pin, d3):
    frozen = read_blind(writer, B4, train)
    keys = ('fixed', 'prior', 'rgb_1051', 'rgb_2027', 'Z_1051', 'Z_2027', *HEADS)
    scores = {k: frozen[k] for k in keys}
    scores.update({k: v[TRAIN:] for k, v in ranks(b6, pin).items()})
    roster = _npz(d3/'roster.npz', check(d3, BRIDGE)['roster'], ('groups', 'donors', 'scenes', 'actions'))
    pairs = nominate(scores, roster['donors'])
    order = sorted(pairs)
    geo = ledger(prep)
    receipts = {}
    for i in range(90):
        key = str(TRAIN+i)
        obs = observation(prep, geo, key)
        a = obs['actions_m']
        require(np.array_equal(a, roster['actions'][i]), 'B7 actions')
        stack = []
        for name in order:
            left, right = pairs[name]
            d = verify(left[i], right[i], **obs)
            r = verify(left[i], right[i], **dict(obs, actions_m=a[::-1]))
            require(all(np.array_equal(x, r[k][::-1] if k == 'both' else r[k]) for k, x in d.items()),
                    'B7 reversal')
            stack.append(d)
        path = out/(key+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f, actions=a, **{k: np.stack([d[k] for d in stack]) for k in stack[0]})
        receipts[key] = digest(path)
        if (i+1) % 10 == 0:
            print('interpolation', i+1, flush=True)
    dump(out/'done.json', dict(order=order, records=receipts, b4=B4, b6=pin, d3=BRIDGE, train=B3))


if __name__ == '__main__':
    out, prep, writer, train, b6, pin, d3 = sys.argv[1:]
    main(*map(Path, (out, prep, writer, train, b6)), pin, Path(d3))
