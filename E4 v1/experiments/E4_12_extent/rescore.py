"""Offline scoring only, using original recorded predictions and truth."""
import json
from pathlib import Path
import sys

from experiments.E4_02_history.analyze import records
from .audit import score, recount


def main(root):
    report = score(records(root/'histories.jsonl'), records(root/'actions.jsonl'))
    with (root/'summary.json').open('x') as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write('\n')
    recount(root)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
