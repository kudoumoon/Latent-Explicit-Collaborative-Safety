"""Read-only snapshot of v1 split metadata. Does not grant or consume test access."""
from collections import Counter, defaultdict
import csv
import io
from pathlib import Path
import sys

from .window import require, write, checked

PINS = {
    'samples.csv': '63f047d3ac96b3790752fcc9eb7e183b7e2a170c16ac55d6dc3d3c6f5209fb05',
    'audit/split_manifest.csv': 'ef1be5cccdf62cd016ea603d5c86ac3033e1014ee4c3303a624d241052fbf12a',
    'bench.py': '83e37ebdb3d56e2e003e4042273a19979ac52f7ad629f08d672efb5e237199b0',
}


def audit(rows, inventory):
    blocks = defaultdict(set)
    group = {}
    require(len(rows) == len(inventory) == len({x['id'] for x in rows})
            and {x['id'] for x in rows} == set(inventory), 'registration')
    for r in rows:
        b, g = r['block_id'], r['related_group']
        require(b and g and b == group.setdefault(g, b), 'split related group')
        blocks[b].add(r['source_split'])
        require(r['direction'] == inventory[r['id']], 'direction')
    labels = {b: '|'.join(sorted(parts)) for b, parts in blocks.items()}
    require(all(labels[r['block_id']] == r['block_splits'] for r in rows), 'block')
    return dict(rows=len(rows), related=len(group), blocks=len(blocks),
                directions=Counter(inventory.values()),
                source=Counter(r['source_split'] for r in rows),
                by_block=Counter(labels.values()),
                by_row=Counter(r['block_splits'] for r in rows),
                release=Counter(r['test_release'] for r in rows))


def run(out, root):
    data = {key: checked((root/key).read_bytes(), pin) for key, pin in PINS.items()}
    def records(name):
        return list(csv.DictReader(io.StringIO(data[name].decode('utf-8-sig'))))
    inventory = records('samples.csv')
    require(len(inventory) == len({x['id'] for x in inventory}) == 1700, 'inventory')
    result = audit(records('audit/split_manifest.csv'), {r['id']: r['direction'] for r in inventory})
    require(result['release'] == {'未签发': 1700}, 'different release status')
    write(out/'metadata.json', dict(pins=PINS, summary=result))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
