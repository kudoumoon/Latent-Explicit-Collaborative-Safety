"""Public, read-only E4.27 event checks. Optional check of all 516 server tensors."""
from collections import Counter
import json
from pathlib import Path
import sys

from experiments.E4_27_binding.resume import exact, split_prefix, verify_files
from experiments.E4_29_increment.run import check, digest, ledgers, SEEDS

BASE = Path('docs/goal/E4_27')
ROOT = BASE/'complete/E4_27_binding'
CAP = ROOT/'run_20261220_112958_311718'
OFF = ROOT/'run_20261220_112939_508459'


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main(*folders):
    official = lines(OFF/'events.jsonl')
    check([r['case'] for r in official] == list(range(38)) and all(
        r['action'] and r['same'] == dict(logits=True, intent=True, risk=True)
        and max(r['max_abs_finite'].values()) == 0 for r in official), 'head')
    p = json.loads((CAP/'resume.json').read_bytes())
    ref, _ = ledgers()
    old = BASE/'original.jsonl'
    check(digest(old.read_bytes()) == p['source_sha256'], 'source')
    oldrows = lines(old)
    start, stop, seeds = split_prefix(oldrows, ref)
    check((start, stop, seeds) == (p['start'], p['stop'], p['reused'])
          and seeds+p['recomputed'] == list(SEEDS), 'seeds')
    record = json.loads((CAP/'record.json').read_bytes())
    check(digest((CAP/'events.jsonl').read_bytes()) == record['ledger_sha256'], 'capture')
    new = lines(CAP/'events.jsonl')
    rows = new[:start]+oldrows[start:stop]+new[start:]
    end = next(i for i, r in enumerate(ref) if r.get('stage') == 'end')
    exact(rows, ref[:end+1])
    joined, spread = lines(CAP/'joined.jsonl'), lines(CAP/'spread.jsonl')
    check(len(joined) == len(spread) == 48, 'bindings')
    print('official', len(official), Counter(r.get('stage') for r in rows))
    print('unique per snapshot, summed', sum(r['unique'] for r in joined))
    print('same > opposite', sum(r['same'] > r['opposite'] for r in spread))
    for arg in folders:
        folder = Path(arg)
        for fn, pin in p['files'].items():
            check(digest((folder/fn).read_bytes()) == pin, fn)
        verify_files(folder, SEEDS, ref)
        check(len(list(folder.glob('*.npy'))) == 43*len(SEEDS), 'file count')
        print('verified arrays', 43*len(SEEDS))


if __name__ == '__main__':
    main(*sys.argv[1:])
