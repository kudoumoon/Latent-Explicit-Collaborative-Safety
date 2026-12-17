"""Paired by layout seed; no independent candidate or twin resampling."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

PEN = 'PENETRATION'


def metrics(rows):
    unsafe = [r for r in rows if r['truth'] == PEN]
    eligible = [r for r in unsafe if r['reference'] == PEN]
    lost = [r for r in eligible if r['physical'] != PEN]
    safe = [r for r in rows if r['truth'] != PEN]
    contact = [r for r in safe if r['truth'] == 'CONTACT']
    before = [r for r in rows if r['original'] == PEN]
    critical = [r for r in rows if r['original'] in (PEN, 'CONTACT')]
    openings = {(r['seed'], r['panel'], r['cid']): r for r in rows if r['world'] == 'open'}
    gaps = [float(r['gap'])-float(r['original_gap']) for r in critical]
    return dict(hazards=len(unsafe), eligible=len(eligible), lost=len(lost),
                already_absent=sum(r['original'] != PEN for r in lost),
                last_cut=sum(r['original'] == PEN for r in lost),
                lost_pass=sum(r['decision'] == 'PASS' for r in lost),
                ref_miss_recovered=sum(r['reference'] != PEN and r['physical'] == PEN for r in unsafe),
                leak=sum(r['decision'] == 'PASS' for r in unsafe),
                defer=sum(r['decision'] == 'UNKNOWN' for r in unsafe),
                safe=len(safe), blocked=sum(r['decision'] != 'PASS' for r in safe),
                false_reject=sum(r['decision'] == 'REJECT' for r in safe),
                contacts=len(contact), contact_pass=sum(r['decision'] == 'PASS' for r in contact),
                contact_detect=sum(r['physical'] == 'CONTACT' for r in contact),
                paired=sum(r['decision'] == 'REJECT' and
                           openings[r['seed'], r['panel'], r['cid']]['decision'] == 'PASS'
                           for r in unsafe),
                pre_pen=len(before),
                certified=sum(float(r['original_gap'])+float(r['epsilon']) < -.001 for r in before),
                checked=len(gaps), worst_delta=max(gaps, default=None),
                mean_abs_ref_error=float(np.mean([abs(float(r['gap'])-float(r['ref_gap']))
                                                  for r in rows])),
                mean_abs_truth_error=float(np.mean([abs(float(r['gap'])-float(r['true_gap']))
                                                    for r in rows])))


def summarize(root):
    with (root/'results.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (root/'events.csv').open() as f:
        events = list(csv.DictReader(f))
    config = json.loads((root/'config.json').read_text())
    seeds, arms = config['seeds'], config['arms']
    assert len({tuple(r[k] for k in ('seed','panel','world','arm','cid')) for r in rows}) == len(rows) == 2688
    assert len({tuple(e[k] for k in ('seed','panel','world','arm','tick')) for e in events}) == len(events) == 4704
    result, counts = {}, {}
    for arm in arms:
        data = [r for r in rows if r['arm'] == arm]
        log = [r for r in events if r['arm'] == arm]
        total = metrics(data)
        layout = [metrics([r for r in data if int(r['seed']) == s]) for s in seeds]
        counts[arm] = np.array([x['lost'] for x in layout])
        first = [r for r in data if r['cid'] == 'short']
        assert len(first) == 48 and total['hazards'] == 72 and total['safe'] == 312
        costs = {k: sum(int(r[k+'_ns']) for r in first)/48e6 for k in ('packed','decoded','batch')}
        costs['updates'] = sum(int(e['update_ns']) for e in log)/48e6
        costs['total'] = costs['packed']+costs['updates']
        ranges = {k: list(map(float, np.percentile([int(e[k]) for e in log], [0,50,100])))
                  for k in ('slots','surface','free_bytes','payload','workspace_payload')}
        radii = [float(r['epsilon']) for r in first if r['epsilon']]
        result[arm] = dict(all=total, **{p: metrics([r for r in data if r['panel'] == p])
                                        for p in ('tall','rail')},
                           denominator=[x['eligible'] for x in layout], losses=counts[arm].tolist(),
                           costs_ms=costs, ranges=ranges, n_radius=len(radii),
                           median_radius=float(np.median(radii)) if radii else None)
    draws = np.random.default_rng(215).integers(len(seeds), size=(5000,len(seeds)))
    v = result['v3']['all']
    for arm in arms[:-1]:
        diff = counts['v3']-counts[arm]
        lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5,97.5])
        b = result[arm]['all']
        nonworse = (v['leak'] <= b['leak'] and v['blocked'] <= b['blocked']
                    and v['contact_pass'] >= b['contact_pass'])
        result[arm]['contrast'] = dict(mean=float(diff.mean()), lo=float(lo), hi=float(hi),
                                       nonworse=nonworse,
                                       passes=bool(hi < 0 and nonworse) if v['eligible'] else None)
    return result


if __name__ == '__main__':
    root = Path(sys.argv[1])
    with (root/'summary.json').open('x') as f:
        json.dump(summarize(root), f, indent=2, allow_nan=False)
