"""Rebuild the offline viewer from both verified CSV archives."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
runs = ['outputs/E2_15_cover/run_20261216_174937_748217', 'outputs/E2_15_directed/run_20261216_175600_247659']


def load(run):
    root = ROOT/run
    for line in (root/'records.sha256').read_text().splitlines():
        digest, name = line.split('  ')
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(name)
    data = {}

    def key(m):
        return '/'.join(str(m[k]) for k in ('seed','panel','world'))

    for m in json.loads((root/'inputs.json').read_text()):
        data[key(m)] = dict(box=m['solids'], paths=m['paths'], poses=m['poses'], values={}, states={})
    with (root/'results.csv').open() as f:
        for r in csv.DictReader(f):
            values = data[key(r)]['values'].setdefault(r['cid'], {})
            values[r['arm']] = [r['truth'],float(r['true_gap']),float(r['ref_gap']),
                                float(r['gap']),r['physical'],r['decision'],int(r['missing']),
                                int(r['required']),int(r['source_tick']),int(r['source_pixel'])]
    with (root/'events.csv').open() as f:
        for r in csv.DictReader(f):
            data[key(r)]['states'].setdefault(r['arm'],[]).append(
                [int(r[k]) for k in ('free_bytes','slots','surface','payload')])
    for d in data.values():
        assert len(d['values'])==8 and all(len(a)==14 for a in d['states'].values())
        assert all(set(v)==set(d['states']) for v in d['values'].values())
    return data


if __name__ == '__main__':
    template = Path(__file__).with_name('template.html').read_text()
    with Path(sys.argv[1]).open('x') as out:
        out.write(template.replace('__RAW__',json.dumps([load(r) for r in runs],separators=(',',':'))))
