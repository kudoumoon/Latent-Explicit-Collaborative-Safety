"""C49. Trace prior uses of existing IDs. Never issue a test split or open packets."""
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import sys

from .admission import PINS, audit
from .window import checked, require, write

DIGEST = {
    'samples': PINS['samples.csv'],
    'splits': PINS['audit/split_manifest.csv'],
    'coverage': '09834091d1801b39a540fb9f04f6f51d478bbd05c42fffa838c79cfc4ae6b104',
    'manager': '1c8b00d62e5c0378fd27b77d602974fd7760e3b7dea831a2dca54d03ae8e4f51',
    'compat': '7c6257253f3be9f14e158d10e73e6d46cf4f52ba3f12bc87c82c6b171cc4eb6e',
    'tier': 'a1e299b3e92860da9e65ab58d84e87d8f0610c518844877f6d3d93ae6b800272',
    'braking': 'cd7d949e2a8f2272fee4c64eea31cfd98d7cbb41eaa9597454f4c27cf7665bdb',
    'diverse': '9e41f983bc1943bcc3e9dffda0a01b61f412a0da8ec8fd0964be0915cd9668c8',
}


def unique(rows, key):
    index = {}
    for r in rows:
        require(r[key] and r[key] not in index, 'nonunique '+key)
        index[r[key]] = r
    return index


def braking_ids(samples, tiers, receipts):
    roster, actual = unique(tiers, 'sample'), unique(receipts, 'sample')
    require(roster.keys() == actual.keys(), 'receipt scope')
    a = set()
    for key, r in roster.items():
        receipt = actual[key]
        require(receipt['tier'] == r['tier'] and not receipt['independent_test']
                and r['independent_test'] == 'False' and receipt['purpose'] == 'internal_braking_audit',
                'tier changed')
        if r['tier'] != 'A':
            continue
        require(receipt['checked_cells'] == 4, 'braking receipt')
        uid = 'P1-'+key
        row = samples[uid]
        require(row['direction'] == 'P1' and row['source_id'] == key
                and r['mother'] == row['source']+'/'+row['scene'], 'identity mismatch')
        a.add(uid)
    return a


def trace(blocks, stages):
    direct, by_block = defaultdict(list), defaultdict(list)
    for stage, keys in stages.items():
        for key in sorted(keys):
            direct[key].append(stage)
        for block in {blocks[k] for k in keys}:
            by_block[block].append(stage)
    return {k: (direct[k], by_block[v]) for k, v in blocks.items()}


def run(out, root, bank, tier, braking, diverse):
    paths = dict(samples=root/'samples.csv', splits=root/'audit/split_manifest.csv',
                 coverage=root/'handoff/coverage.csv', tier=tier, braking=braking, diverse=diverse,
                 manager=bank/'archive_c914/e469natural1/manager.json',
                 compat=bank/'archive_c23/e469cache2/private.json')

    def load(name):
        return checked(paths[name].read_bytes(), DIGEST[name]).decode('utf-8-sig')

    def table(name):
        return csv.DictReader(io.StringIO(load(name)))

    samples = unique(table('samples'), 'id')
    split = unique(table('splits'), 'id')
    coverage = unique(table('coverage'), 'id')
    audit(list(split.values()), {k:r['direction'] for k,r in samples.items()})
    require(samples.keys() == coverage.keys() and all(r['test_release'] == '未签发'
            for r in split.values()), 'coverage or status')
    blocks = {k:r['block_id'] for k,r in split.items()}
    p0 = unique((r for r in samples.values() if r['direction'] == 'P0'
                 and r['subset'] == 'main'), 'source_id')
    roster = json.loads(load('manager'))
    require(len(roster) == 336 and len(p0) == 200 and all(
        (p0[r['source']]['lock'], p0[r['source']]['protocol']) == (r['lock'], r['protocol'])
        for r in roster), 'P0 identity')
    history = {p0[r['source']]['id'] for r in roster}
    require(len(history) == 200, 'P0 coverage')
    cache = json.loads(load('compat'))
    seen = {r[0] for r in cache}
    core = {k for k in seen if samples[k]['protocol'] == 'core'}
    require(len(cache) == 220 and len(seen) == 67 and len(core) == 10, 'compatibility')
    old = braking_ids(samples, table('tier'), map(json.loads, load('braking').splitlines()))
    people = json.loads(load('diverse'))['rows']
    scenes = {x['scene'] for x in people}
    require(len(old) == 42 and len(people) == 195, 'old registrations')
    matched = {k for k,r in samples.items() if r['source']+'/'+r['scene'] in scenes}
    stages = dict(development=history|core, compatibility=seen-core, braking=old,
                  scene_only=matched)
    panels = dict(all_ids=set(samples),
                  p1_main={k for k,r in samples.items() if r['direction']=='P1' and r['subset']=='main'},
                  eleven={k for k,r in coverage.items() if int(r['覆盖项数']) == 11})
    require(panels['eleven'] <= panels['p1_main'], 'coverage domain')

    def describe(ids):
        return dict(n=len(ids), blocks=len({blocks[k] for k in ids}),
                    sources=Counter(samples[k]['source'] for k in ids),
                    protocols=Counter(samples[k]['protocol'] for k in ids))

    def census(used):
        return {name: describe({k for k in ids if blocks[k] not in used})
                for name, ids in panels.items()}

    ledger = trace(blocks, stages)
    report = dict(digests=DIGEST, original=census(set()), stages=[], scene_count=len(scenes))
    direct, impacted = set(), set()
    for name, keys in stages.items():
        direct |= keys
        impacted |= {blocks[k] for k in keys}
        report['stages'].append(dict(name=name, matched=describe(keys), linked_ids=len(direct),
                                     blocks=len(impacted), remaining=census(impacted)))
    with (out/'restricted.csv').open('x', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id','block','protocol','coverage','links','block_links','scope','release'])
        for k in sorted(samples):
            w.writerow([k, blocks[k], samples[k]['protocol'], coverage[k]['覆盖项数'],
                        '|'.join(ledger[k][0]), '|'.join(ledger[k][1]), samples[k]['limit'],
                        split[k]['test_release']])
    write(out/'lineage.json', report)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
