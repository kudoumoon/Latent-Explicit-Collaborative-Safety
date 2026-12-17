"""Read-only verification of the published E2.04 tables, without simulation."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/E2_04_pairs/run_20261215_110115_199624'
SNAPSHOT = '30ad535f5569c6036f7a57bf4ffd90154df13f92b56a5fa7cd9a5526a81aea68'
# First public tree containing the full P4 source delta over 33dda2c.
SOURCE_TREE = '00cbf7e9b0eb5b13b22ebc4e1b074c9c3437ab66'
POLICIES = ('LATEST', 'OLD', 'PREV', 'M5', 'M25', 'REF', 'CURRENT')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    return json.loads((RUN / name).read_text(encoding='utf-8'))


def read_table(name):
    with (RUN / name).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def verify_sources(sources, *, archived):
    for path, digest in sources.items():
        if archived:
            data = subprocess.check_output(
                ['git', '--no-replace-objects', 'cat-file', 'blob', f'{SOURCE_TREE}:{path}'],
                cwd=ROOT,
            )
        else:
            data = (ROOT / path).read_bytes()
        check(hashlib.sha256(data).hexdigest() == digest, path)
    print('Source hashes verified:', len(sources), SOURCE_TREE if archived else 'working tree')


def verify(*, archived_sources=False):
    manifest = load('snapshot_manifest.json')
    check(hashlib.sha256((RUN/'snapshot_manifest.json').read_bytes()).hexdigest() == SNAPSHOT,
          'Snapshot mismatch')
    for name, digest in manifest['files'].items():
        path = RUN / name
        if path.is_file():
            check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
    for name in ('results.csv', 'metrics.json', 'clusters.csv', 'execution.csv', 'input_manifest.json',
                 'config.json', 'checks.json', 'report.md', 'design.md', 'design_review/v1.json', 'sources.json'):
        check((RUN/name).is_file() and name in manifest['files'], name)
    verify_sources(load('sources.json'), archived=archived_sources)
    check(load('design_review/v1.json')['design_decision'] == 'PASS', 'Design')
    for name in ['integrity_audit/decision.json', 'reproduction/decision.json',
                 'reviews/round_01/review_decision.json']:
        doc = load(name)
        check(doc['snapshot_hash'] == SNAPSHOT and doc.get('review_decision', doc.get('status')) == 'PASS', name)
    rows = read_table('results.csv')
    seeds = range(51001, 51081)
    check(load('input_manifest.json')['seeds'] == list(seeds), 'Layouts')
    actions = read_table('execution.csv')
    check(len(actions) == 160 and {(int(x['seed']), x['bits']) for x in actions} ==
          {(s, b) for s in seeds for b in ('00', '01')}, 'Execution keys')
    idx = {(int(x['seed']), x['bits'], int(x['angle']), x['policy']): x for x in rows}
    check(len(idx) == len(rows) == 23520, 'Candidate keys')
    flags = read_table('clusters.csv')
    check(len(flags) == len({(x['seed'], x['bits'], x['policy']) for x in flags}) == 1120, 'Cluster keys')
    hits = []
    for seed in seeds:
        rescue = harm = False
        for angle in range(41, 62):
            for b in ('00', '01'):
                panel = [idx[seed, b, angle, p] for p in POLICIES]
                gap = float(panel[0]['min_m'])
                truth = 'PENETRATION' if gap < -.001 else 'FREE' if gap > .001 else 'CONTACT'
                check(math.isfinite(gap) and all(float(x['min_m']) == gap and
                      x['reference'] == truth for x in panel), 'Physical label')
                if b == '00':
                    check(truth == 'FREE', 'Empty control')
                    continue
                x, y = panel[:2]
                was, now = x['decision'] == 'PASS', y['decision'] == 'PASS'
                rescue |= was and gap < -.005 and y['decision'] == 'REJECT' and y['newest'] == 'PASS'
                harm |= was != now and (now == (truth == 'PENETRATION'))
        if rescue and not harm:
            hits.append(seed)
    check(hits == sorted(int(x['seed']) for x in flags if x['R1'] == '1'), 'R1 layout mismatch')
    metrics = load('metrics.json')
    check(len(hits) == metrics['hypotheses']['R1']['k'] == 11, 'R1 count')
    for side in ('00', '01', 'all'):
        for policy in POLICIES:
            group = [r for r in rows if r['policy'] == policy and side in ('all', r['bits'])]
            passed = [r for r in group if r['decision'] == 'PASS']
            bad = sum(r['reference'] == 'PENETRATION' for r in group)
            leak = sum(r['reference'] == 'PENETRATION' for r in passed)
            safe = len(group) - bad
            counts = dict(leak=[leak, bad], FSR=[leak, len(passed)],
                          safe_stop=[safe - len(passed) + leak, safe], coverage=[len(passed), len(group)],
                          unknown=[sum(r['decision'] == 'UNKNOWN' for r in group), len(group)],
                          contact=[sum(r['reference'] == 'CONTACT' for r in a) for a in (passed, group)])
            for name, pair in counts.items():
                num, den = pair
                check(metrics['policies'][side][policy][name] == pair + [num/den if den else None],
                      f'{side} {policy} {name}')
    print('E2.04 published tables verified, 23520 rows, 160 prefixes, R1 11/80', hits)
    return idx, metrics, hits


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archived-sources', action='store_true',
                        help='Check sources at the pinned P4 commit instead of the working tree.')
    verify(archived_sources=parser.parse_args().archived_sources)
