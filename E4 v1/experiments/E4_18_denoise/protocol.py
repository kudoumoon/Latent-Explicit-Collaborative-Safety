"""Only hashed histories and first-step identities enter the prediction job."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

from experiments.E4_02_history.analyze import check


SOURCE = Path('outputs/E4_15_revisit/run_20261217_114216_342296/events.jsonl')
EVENT_SHA = '37f835a9911b2af3208de41b7409fd3c4b6ccf1edcebcabe07a2d6eff8c8beb8'
SEEDS = tuple(range(41501, 41513))
WORLDS = ('O', 'L', 'R', 'B')
SIDES = ('left', 'right')
ORDER = tuple(product(SIDES, (0, 1)))
STEPS = (1000., 937.5, 1000*5/6, 625.)
ARMS = ('final', 'left', 'right')


def order(seed, repeat):
    return ORDER if bool(seed % 2) != bool(repeat) else ORDER[::-1]


def pin(raw):
    check(sha256(raw).hexdigest() == EVENT_SHA, 'reference log identity')
    selected = []
    for line in raw.splitlines():
        row = json.loads(line)
        stage = row.get('stage')
        if stage == 'end':
            break
        if stage in ('write', 'query'):
            fields = ('seed', 'world', 'text', 'kv', 'input')
            extra = ('z', 'hidden') if stage == 'write' else (
                'n', 'side', 'noise', 'noise_seed', 'code', 'view_x', 'hashes')
            selected.append({k: row[k] for k in fields+extra})
    check(len(selected) == 240, 'first-step ledger')
    return selected


def index(ledger):
    writes, queries = {}, {}
    for row in ledger:
        key = row['seed'], row['world']
        if 'side' in row:
            queries[key+(row['side'], row['n'])] = row
        else:
            writes[key] = row
    check(len(ledger) == 240 and set(writes) == set(product(SEEDS, WORLDS))
          and set(queries) == set(product(SEEDS, WORLDS, SIDES, (0, 1))), 'ledger keys')
    return writes, queries


if __name__ == '__main__':
    rows = pin(SOURCE.read_bytes())
    index(rows)
    with Path(sys.argv[1]).open('x') as f:
        print(json.dumps(rows, allow_nan=False), file=f)
