"""Frozen paired readout and public recount. No HY dependency."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, digest, records
from . import audit, compare, panel, verify_gpu


def raw_votes(rows):
    out = {}
    for group, bit in [('main', '0'), ('blind', '1')]:
        hist = [h for h in rows if h['world'][-1] == bit]
        out[group] = {}
        for name in hist[0]['votes']['scores']:
            counts = Counter()
            for h in hist:
                score = h['votes']['scores'][name]
                if score is None or abs(score) <= 1e-9:
                    counts['unknown'] += 1
                else:
                    counts['stay' if score > 0 else 'swap'] += 1
                    counts['correct' if int(score < 0) == int(h['world'][2]) else 'wrong'] += 1
            out[group][name] = dict(counts)
    return out


def recount(public, votes_file):
    histories = records(public/'histories.jsonl')
    votes = records(votes_file)
    actions = records(public/'actions.jsonl')
    check(len(votes) == len(histories) == 192, 'vote count')
    lookup = {}
    for h, v in zip(histories, votes, strict=True):
        key = (h['seed'], h['world'])
        check(key == (v['seed'], v['world']) and key not in lookup, 'vote keys')
        lookup[key] = v['votes']
        for field in ('scores', 'choices'):
            for name, value in h['votes'][field].items():
                check(v['votes'][field][name] == value, 'CPU method changed')
    for row in actions:
        choices = lookup[row['seed'], row['world']]['choices']
        pred = compare.predict(row['decisions'], choices)
        check(all(pred[k] == x for k, x in row['pred'].items()), 'CPU prediction changed')
        row['pred'] = pred
    stats = audit.score(actions)
    stats['raw'] = raw_votes(votes)
    return stats, actions


def run(root, gpu, out):
    folder = root/'scored'
    check(panel.summarize(folder) == json.loads((folder/'summary.json').read_text()), 'CPU recount')
    clips = records(folder/'clips.jsonl')
    features, stats = verify_gpu.load(gpu, {r['key'] for r in clips})
    check(stats["commit"] == (root/"commit").read_text().strip() and
          stats["scored_sha256"] == digest((root/"scored.sha256").read_bytes()), "CPU receipt")
    check(stats['panel_summary_sha256'] == digest((folder/'summary.json').read_bytes()) and
          stats['clips_sha256'] == digest((folder/'clips.sha256').read_bytes()), 'panel mismatch')
    public = out/'scored'
    public.mkdir()
    votes = public/'votes.jsonl'
    with votes.open('x') as f:
        for h in records(folder/'histories.jsonl'):
            keys = h['keys']
            pair = []
            for key in keys[:2]:
                with np.load(root/'private'/f'features_{key}.npz', allow_pickle=False) as a:
                    pair.append(dict(a))
            data = [features[k] for k in keys]
            v = compare.compare(*pair, h['votes']['mirrored'], data)
            check(v['choices'] == compare.compare(*pair, h['votes']['mirrored'], data)['choices'], 'repeat')
            panel.save(f, dict(seed=h['seed'], world=h['world'], votes=v))
    report, actions = recount(folder, votes)
    with (public/'predictions.jsonl').open('x') as f:
        for row in actions:
            panel.save(f, row)
    for name, data in [('comparison', report), ('gpu', stats)]:
        (public/f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
