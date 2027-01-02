"""C58 private rescoring from sealed purchases. No oracle feeds the policy."""
import hashlib
import json
from pathlib import Path
import sys

from .corridor import physical, series
from .t3_link import ARMS
from .window import require, write


def run(out, root, bank, paid):
    raw = json.loads((paid/'orders.json').read_bytes())
    baseline = json.loads(Path('docs/goal/E4_69/results/c54/panel.json').read_bytes())
    panel = []
    require(len(raw) == 16*len(ARMS)*2, 'cohort')
    for i, depth, poses, k, motion, _, note in series(root, bank):
        if not any(row['i'] == i for row in baseline):
            continue
        prior, = [row for row in baseline if row['i'] == i]
        require(note['label'] == prior['truth'], 'label')
        cache = {}

        def support(t, cols):
            key = t, tuple(cols)
            if key not in cache:
                z = depth[t][:, cols]
                d, _ = physical(z, cols, k, poses[t], poses[0, :3, 3], motion)
                cache[key] = (set(j for j in range(t+4, 25)
                                  if d[j]+.01+.1*(j-t)/24 < .199),
                              hashlib.sha256(z.tobytes()).hexdigest())
            return cache[key]

        for width in (40, 8):
            plans = {row['arm']:row['steps'] for row in raw
                     if row['i'] == i and row['width'] == width}
            require(set(plans) == set(ARMS), 'arms')
            metrics = {}
            for arm, steps in plans.items():
                previous, ticks = set(), []
                active = reversed_count = changes = diverged = 0
                for t, step in enumerate(steps, 1):
                    cols = step['cols']
                    require(len(set(cols)) == len(cols) == width, 'cost')
                    require(min(cols) >= 0 and max(cols) < 624, 'column domain')
                    if width == 40:
                        require(cols[:32] == plans['G_raw'][t-1]['cols'][:32], 'core')
                    window = set(range(t+4, 25))
                    a = previous & window
                    if arm.endswith(('_raw', '_all')):
                        require(set(step['target']) == window, 'open search')
                    flipped = {28+t-j for j in a}
                    if arm.endswith('_reverse'):
                        require(set(step['target']) == (flipped or window), 'mirror')
                    if arm.endswith('_pair'):
                        require(set(step['target']) == (a or window), 'demand')
                        active += int(bool(a) and a != window)
                        reversed_count += int(a != flipped)
                        diverged += int(step['target'] != plans[arm[0]+'_reverse'][t-1]['target'])
                        changes += int(set(cols) != set(plans[arm[0]+'_all'][t-1]['cols']))
                    curr, digest = support(t, cols)
                    require(sorted(curr) == step['support'] and step['digest'] == digest,
                            'support replay')
                    if curr & previous:
                        ticks.append(t)
                    require(sorted(curr & previous) == step['closed'], 'alignment')
                    previous = curr
                require(len(steps) == 17 and set(ticks) <= set(prior['full_pairs']), 'upper')
                first = ticks[0] if ticks else None
                if width == 40 and arm in ('G_raw','H_raw'):
                    require(prior['arms']['small_'+arm[0]]['tick'] == first, 'reference')
                require((first in prior['full_timely']) ==
                        (first is not None and first+4 in note['issue']), 'deadline')
                metrics[arm] = dict(tick=first, timely=first in prior['full_timely'],
                                    opportunities=ticks, active=active,
                                    reversed=reversed_count, diverged=diverged, changed=changes)
            swaps = {}
            t = metrics['H_pair']['tick']
            if t:
                for control in ('G_pair', 'H_all', 'H_reverse', 'X_pair'):
                    def pair(a, b):
                        return sorted(support(t-1, a)[0] & support(t, b)[0])
                    def cols(name):
                        return [plans[name][j-1]['cols'] for j in (t-1, t)]
                    a, b = cols('H_pair')
                    x, y = cols(control)
                    left, right = [sorted(set(l)&set(r)) for l, r in ((a, x), (b, y))]
                    swaps[control] = dict(original=pair(a,b), previous=pair(x,b),
                                          current=pair(a,y), both=pair(x,y),
                                          shared=pair(left,right), overlap=[len(left),len(right)])
            panel.append(dict(i=i, width=width, truth=prior['truth'], arms=metrics, swaps=swaps))
    require(len(panel)==32, 'incomplete')
    write(out/'link.json', panel)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

