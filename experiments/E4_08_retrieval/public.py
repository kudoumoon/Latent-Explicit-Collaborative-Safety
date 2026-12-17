"""Validate the public retrieval ledger. Re-rendering is a distinct operation."""
import argparse
import json
from pathlib import Path

from experiments.E4_02_history.analyze import check, records
from .run import ARMS, PEN, scene, state, summarize


def recount(root):
    rows = records(root/'actions.jsonl')
    histories = records(root/'histories.jsonl')
    lookup = {(r['meta']['seed'], r['meta']['world']): r for r in histories}
    check(len(histories) == len(lookup) == 80, 'history count')
    manifest = {name: h for h, name in
                (line.split() for line in (root/'private.sha256').read_text().splitlines())}
    paths = scene.paths()
    check(len(manifest) == 80, 'private archive count')
    for seed in scene.SEEDS:
        check(len({lookup[seed, w]['hashes'][-1] for w in scene.WORLDS}) == 1, 'pairing')
    for r in rows:
        history = lookup[r['seed'], r['world']]
        check(history['sha256'] == manifest[history['archive']], 'private reference')
        check(r['path'] == paths[r['cid']].tolist(), 'candidate')
        check(state(r['true_gap']) == r['truth'], 'true state')
        check([x['tick'] for x in r['trail']] == list(range(13)), 'ticks')
        for x in r['trail']:
            check(x['state'] == ('UNKNOWN' if x['gap'] is None else state(x['gap'])), 'state')
        count = sum(x['state'] == PEN for x in r['trail'])
        check(r['count'] == count and r['hits']['all'] == (count > 0), 'full archive')
        for k in ARMS:
            tick = r['ticks'][k]
            check(r['hits'][k] == (tick is not None and r['trail'][tick]['state'] == PEN),
                  'frame hit')
    report = summarize(rows)
    check(report == json.loads((root/'summary.json').read_text()), 'summary')
    print('Direct / replay / full archive')
    for k in ('one', 'four'):
        direct = [r[k] is not None and state(r[k]['gap']) == PEN for r in rows]
        replay = [r['hits'][k] for r in rows]
        full = [r['hits']['all'] for r in rows]
        print(k, sum(direct), sum(replay), sum(full), 'identical vectors', direct == replay == full)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    recount(parser.parse_args().folder)
