"""Controlled paired observations only. The scorer joins identical one-rail prefixes."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from .controlled import ACTIONS, RAILS, private, update

PIN = 'c83800c964fe6b419fb5e42e62ab8d9dc2365a43449b5dbdb07ad40ae81b36c3'


def join(left, right):
    if (left['history'] != right['history'] or left['current_s'] != right['current_s']
            or left['history_s'] != right['history_s']):
        raise ValueError('not synchronous')
    packet = dict(left, current={})
    for r in RAILS:
        seen = [p['current'][r] for p in (left, right) if p['current'][r]['status'] != 'unqueried']
        if len(seen) != 1:
            raise ValueError('one distinct return per rail')
        packet['current'][r] = seen[0]
    return packet


def indistinguishable(rows, packets, stage):
    classes = defaultdict(Counter)
    for r in rows:
        ix = r['index']
        obs = packets[ix]['first'] if stage == 'first' else packets[ix]
        # No scoring key, no hidden object states, no enumeration index in the input.
        key = (r['action'], json.dumps(obs, sort_keys=True))
        classes[key][r['danger']] += 1
    return dict(distinct=len(classes), ambiguous=sum(len(v) > 1 for v in classes.values()),
                min_errors=sum(min(v[True], v[False]) for v in classes.values()))


def stats(rows, packets, stage):
    counts = indistinguishable(rows, packets, stage)
    for key in ('keep', 'global', 'scoped'):
        pred = [(r['danger'], bool(r[stage]['warnings'][key])) for r in rows]
        counts[key] = dict(miss=sum(d and not p for d, p in pred),
                           false=sum(not d and p for d, p in pred))
    counts['unknown'] = sum('unknown' in r[stage]['current'].values() for r in rows)
    counts['rows'] = len(rows)
    return counts


def main(out, rail):
    out.mkdir(parents=True, exist_ok=True)
    body = (rail/'done.json').read_bytes()
    if sha256(body).hexdigest() != PIN:
        raise ValueError('wrong fixture')
    info = json.loads(body)

    def load(name):
        raw = (rail/name).read_bytes()
        if sha256(raw).hexdigest() != info['files'][name]['sha256']:
            raise ValueError('unsealed rail file')
        return [json.loads(line) for line in raw.splitlines()]

    obs, truth = load('observations.jsonl'), load('scores.jsonl')
    bank = {(tuple(r['moved']), r['query']): obs[r['observation_index']] for r in truth
            if r['view'] == 'visible' and r['action'] == 'a'}
    if len(bank) != 8:
        raise ValueError('incomplete synchronized coverage')
    rows, packets = [], []
    for i, first in enumerate(obs):
        actions = [r for r in truth if r['observation_index'] == i]
        if sorted(r['action'] for r in actions) != sorted(ACTIONS):
            raise ValueError('action coverage')
        world, q = tuple(actions[0]['moved']), actions[0]['query']
        second = bank[world, 'B' if q == 'A' else 'A']
        packet = join(first, second)
        packets.append(dict(first=first, next_scan=second['current']))
        for r in actions:
            if tuple(r['moved']) != world or r['query'] != q:
                raise ValueError('episode mismatch')
            end = ACTIONS[r['action']]
            before, after = update(first, end), update(packet, end)
            if before != r['shadow'] or after['authorized']:
                raise ValueError('warning replay')
            rows.append(dict(index=i, action=r['action'], view=r['view'], first=before, both=after,
                             danger=r['truth']['state'] == 'PENETRATION'))
    report = dict(pin=PIN, observations=private(out/'sensor.jsonl', packets),
                  outcomes=private(out/'paired_scores.jsonl', rows))
    for name in ('all', 'visible', 'occluded', 'missing'):
        group = [r for r in rows if name == 'all' or r['view'] == name]
        report[name] = {stage: stats(group, packets, stage) for stage in ('first', 'both')}
    with (out/'done.json').open('x') as f:
        json.dump(report, f, indent=2)
    print(report['visible'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
