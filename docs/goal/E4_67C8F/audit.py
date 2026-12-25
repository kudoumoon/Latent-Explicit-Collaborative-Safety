"""Recount paired changes and all discrepancies from sealed C8-F outcomes only."""
import hashlib
import json
from pathlib import Path
import sys


def read(folder, name):
    receipt = folder/'manifest.sha256'
    assert hashlib.sha256(receipt.read_bytes()).hexdigest() == 'abecf9fcbdab60b172bef172441cd3e5d633bf3f562005e5b0487e67c6d70322'
    hashes = {filename: h for h, filename in (x.split(maxsplit=1)
                                             for x in receipt.read_text().splitlines())}
    value = (folder/name).read_bytes()
    assert hashlib.sha256(value).hexdigest() == hashes[name]
    return json.loads(value)


def main(folder):
    panels = read(folder, 'outcomes.json')
    scores = {row['i']: row for row in read(folder, 'risk.json')}
    budget = [v for v in panels['two'] if v['label'] == 'BLOCK']
    groups = {g: j for j, g in enumerate(sorted({v['g'] for v in budget}), start=1)}
    by_group, paired = [], []
    for g in groups:
        rows = [v for v in budget if v['g'] == g]
        units = dict(group=groups[g], n=len(rows), support=sum(r['supported'] for r in rows))
        for m in rows[0]['methods']:
            units[m] = sum(r['methods'][m]['hit'] for r in rows)
        by_group.append(units)
    for v in budget:
        a, i = v['a'], v['i']
        x, y = (v['methods'][k] for k in ('joint', 'geom'))
        if x['hit'] != y['hit']:
            paired.append(dict(group=groups[v['g']], action=a, alarm=v['alarm'],
                               score=scores[i]['logits']['original'][a], joint=x['hit'],
                               geometry=y['hit'], joint_pool=x['any'], geometry_pool=y['any']))
    recent = {(x['i'], x['a']): x for x in panels['recent']}
    eviction = {}
    for k in budget[0]['methods']:
        gain = lost = absent = 0
        for x in budget:
            y = recent[x['i'], x['a']]
            first, last = x['methods'][k]['hit'], y['methods'][k]['hit']
            gain += int(not first and last)
            lost += int(first and not last)
            absent += int(first and not last and not y['remaining'])
        eviction[k] = dict(gain=gain, lost=lost, no_remaining_witness=absent)
    return dict(groups=by_group, paired=paired, eviction=eviction)


if __name__ == '__main__':
    print(json.dumps(main(Path(sys.argv[1])), indent=2, allow_nan=False))
