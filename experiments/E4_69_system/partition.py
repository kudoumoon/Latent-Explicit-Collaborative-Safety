"""C50. Produce a versioned, management-only LECS allocation for SafeMoveBench v1."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
from pathlib import Path
import runpy
import sys

from .admission import PINS, audit
from .lineage import unique
from .window import checked, require, write

VERSION = 'LECS-v1.0'
HISTORY = 'da4997081d64737b125b4526fb5c474ae08d3a88067e36761b2c494eb17264d0'
REVIEW = '251baa10e5b3bfbf793286d0176a2d1f2f636a70c82bfc50f3e771eba6b1de99'
ROLES = ('train_source', 'original_dev', 'development', 'p2_diagnostic', 'external_diagnostic',
         'legacy_mixed', 'pending_review', 'test_id', 'test_ood')
FIELDS = ('id', 'role', 'block_id', 'related_group', 'source_split', 'source_warning',
          'source', 'direction', 'subset', 'protocol', 'prior_use', 'block_links',
          'usage', 'scope', 'test_release')


def records(path, pin):
    data = checked(path.read_bytes(), pin)
    return unique(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline='')), 'id')


def role_of(members, review):
    sources = {r['source_split'] for r in members}
    require(sources and sources <= {'train','development','dev','external','unassigned'},
            'unrecognized source')
    require(all(r['test_release'] == '未签发' for r in members), 'release changed')
    selected = [r['id'] in review for r in members]
    if any(selected):
        require(all(selected) and sources == {'development'} and
                all(r['direction']=='P1' and r['subset']=='main' for r in members),
                'incomplete or ineligible review block')
        return 'pending_review'
    if len(sources) > 1:
        return 'legacy_mixed'
    if sources == {'train'}:
        return 'train_source'
    if sources == {'external'}:
        return 'external_diagnostic'
    if sources == {'dev'}:
        return 'original_dev'
    require(sources == {'development'}, 'unassigned')
    media = [r['direction']=='P2' and r['protocol'] in ('controlled_action','observation')
             for r in members]
    require(all(media) or not any(media), 'unexpected mixed media block')
    return 'p2_diagnostic' if all(media) else 'development'


def usage(role, r):
    if role == 'train_source':
        if r['protocol'] in ('different_depth', 'paired_appearance'):
            return 'reference_only'
        require(r['protocol'] == 'main_train', 'unrecognized training protocol')
        return {'P0':'paired_regression', 'P1':'single_step_audit', 'P2':'simulation_only'}[r['direction']]
    if role == 'p2_diagnostic':
        return r['protocol']
    return {'original_dev':'original_dev_only', 'development':'development_only',
            'legacy_mixed':'legacy_only', 'pending_review':'metadata_only',
            'external_diagnostic':'external_diagnostic_only'}[role]


def check_links(rows):
    owners = {}
    for r in rows:
        for token in r['keys'].split(';'):
            require(token and owners.setdefault(token, r['block_id']) == r['block_id'],
                    'link crosses blocks')
    return len(owners)


def allocate(samples, split, history, review):
    require(samples.keys() == split.keys() == history.keys() and review.keys() <= split.keys(),
            'roster mismatch')
    groups = defaultdict(list)
    for uid, s in samples.items():
        r, h = split[uid], history[uid]
        require(all(s[k] == r[k] for k in ('source_id','direction','subset','protocol',
                                           'prior_split','lock','T05')), 'metadata mismatch')
        require(h['block'] == r['block_id'] and h['scope'] == s['limit']
                and h['release'] == r['test_release'], 'stale lineage')
        if uid in review:
            require(review[uid]['block'] == r['block_id'] and not h['block_links'],
                    'stale review list')
        groups[r['block_id']].append(r)
    roles = {b: role_of(rows, review) for b, rows in groups.items()}
    result = {m: [] for m in ROLES}
    for uid, s in samples.items():
        r, h = split[uid], history[uid]
        role = roles[r['block_id']]
        entry = dict(id=uid, role=role, usage=usage(role, r), source=s['source'], prior_use=h['links'],
                     block_links=h['block_links'], scope=s['limit'])
        entry.update({k:r[k] for k in FIELDS if k not in entry})
        result[role].append(entry)
    return result


def save(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(rows):
    return dict(groups=len(rows), blocks=len({r['block_id'] for r in rows}),
                warnings=sum(bool(r['source_warning']) for r in rows),
                uses=Counter(r['usage'] for r in rows),
                directions=Counter(r['direction'] for r in rows),
                original=Counter(r['source_split'] for r in rows),
                tasks=Counter(r['direction']+'/'+r['protocol'] for r in rows))


def run(out, root, ledger, pending):
    samples = records(root/'samples.csv', PINS['samples.csv'])
    split = records(root/'audit/split_manifest.csv', PINS['audit/split_manifest.csv'])
    history, review = records(ledger, HISTORY), records(pending, REVIEW)
    baseline = audit(list(split.values()), {k:s['direction'] for k,s in samples.items()})
    link_count = check_links(split.values())
    buckets = allocate(samples, split, history, review)
    require(not (buckets['test_id'] or buckets['test_ood']), 'no release')
    checked((root/'bench.py').read_bytes(), PINS['bench.py'])
    supplier = runpy.run_path(str(root/'bench.py'))
    ids = [[r['id'] for r in rows] for rows in buckets.values() if rows]
    blocks = supplier['check_split'](*ids)
    require(blocks == baseline['blocks'] == 128 and
            sum(len(part) for part in ids) == len(samples) == 1700, 'coverage')
    # Verify that the supplied checker catches the original train/development conflict.
    by_source = defaultdict(list)
    for r in split.values():
        by_source[r['source_split']].append(r['id'])
    try:
        supplier['check_split'](by_source['train'], by_source['dev']+by_source['development'])
    except ValueError as exc:
        if not str(exc).startswith('shared block '):
            raise
    else:
        raise ValueError('unexpected disjoint source labels')
    dest = out/'allocation'
    dest.mkdir(mode=0o700)
    pins = {m:save(dest/(m+'.csv'), rows) for m,rows in buckets.items()}
    write(out/'allocation.json', dict(version=VERSION, seed=None, inputs=dict(
          PINS, history=HISTORY, pending=REVIEW), baseline=baseline,
          raw_train_dev_disjoint=False, checked_blocks=blocks, link_keys=link_count,
          files=pins, roles={k:describe(v) for k,v in buckets.items()}))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
