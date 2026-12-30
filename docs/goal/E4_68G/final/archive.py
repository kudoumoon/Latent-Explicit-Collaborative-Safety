"""Extend the sealed first report with additional public receipts without rewriting it."""
import csv
import json
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'results'
DELTA = HERE/'results'
INDEX = {'runs.csv', 'commands.tsv', 'manifests.json'}


def check_prefix(merged):
    old = json.loads((BASE/'manifests.json').read_bytes())
    new = json.loads((merged/'manifests.json').read_bytes())
    if not old.items() <= new.items():
        raise ValueError('old manifest changed')
    for name, delimiter in [('runs.csv', ','), ('commands.tsv', '\t')]:
        def read(file):
            with file.open() as f:
                rows = list(csv.DictReader(f, delimiter=delimiter))
            if len({r['task'] for r in rows}) != len(rows):
                raise ValueError('duplicate task')
            return {r['task']: r for r in rows}
        if not read(BASE/name).items() <= read(merged/name).items():
            raise ValueError('old index changed')
    for p in BASE.iterdir():
        if p.name not in INDEX and p.read_bytes() != (merged/p.name).read_bytes():
            raise ValueError(p)
    runpy.run_path(str(HERE.parent/'verify.py'))['check'](merged)


def materialize(dest):
    shutil.copytree(BASE, dest)
    for file in DELTA.iterdir():
        if file.name not in INDEX and (dest/file.name).exists():
            raise ValueError('duplicate public receipt')
        shutil.copyfile(file, dest/file.name)
    check_prefix(dest)


def export(receipts, new):
    """Write to a fresh staging directory. Review the delta before publishing."""
    with TemporaryDirectory() as t:
        full = Path(t)/'full'
        runpy.run_path(str(HERE.parent/'export.py'))['export'](receipts, full)
        check_prefix(full)
        new.mkdir()
        for p in full.iterdir():
            if p.name in INDEX or not (BASE/p.name).exists():
                shutil.copyfile(p, new/p.name)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('require Python assertions')
    args = list(map(Path, sys.argv[1:]))
    if len(args) == 2:
        export(*args)
    elif args:
        materialize(*args)
    else:
        with TemporaryDirectory() as directory:
            materialize(Path(directory)/'merged')
