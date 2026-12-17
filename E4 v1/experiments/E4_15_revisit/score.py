"""Score frozen HY predictions after successful reference encoding."""
from itertools import product
import json
from pathlib import Path
import sys

from experiments.E4_02_history.analyze import check, digest, records
from .metrics import aggregate, contrast
from .scene import SEEDS, SIDES
from .verify import load


def evaluate(root, out):
    pred, target, stats = load(root)
    rows = [contrast(pred, target, *key) for key in product(SEEDS, SIDES, (0, 1), (0, 1))]
    summary = aggregate(rows)
    public = out/'scored'
    public.mkdir()
    with (public/'contrasts.jsonl').open('x') as handle:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=handle)
    check(aggregate(records(public/'contrasts.jsonl')) == summary, 'recount')
    stats['private_sha256'] = digest((root/'private.sha256').read_bytes())
    for name, data in [('summary', summary), ('gpu', stats)]:
        with (public/f'{name}.json').open('x') as handle:
            print(json.dumps(data, indent=2, allow_nan=False), file=handle)


if __name__ == '__main__':
    evaluate(*map(Path, sys.argv[1:]))
