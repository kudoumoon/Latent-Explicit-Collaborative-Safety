"""Recount published predictions without replaying the inaccessible tensor bank."""
import argparse
from itertools import product
import json
from pathlib import Path


from experiments.E4_02_history.analyze import SEEDS, SIDES, WORLDS, check, records
from experiments.E4_04_range.protocol import GRID
from .readout import summarize, label


def recount(folder):
    report = json.loads((folder/'summary.json').read_text())
    rows = records(folder/'predictions.jsonl')
    keys = [(r['seed'], r['world'], r['side'], r['cm']) for r in rows]
    check(len(keys) == 504 and set(keys) == set(product(SEEDS, WORLDS, SIDES, GRID)), 'panel')
    check(all(label(r['truth_gap']) == r['truth'] for r in rows), 'truth state')
    meta = records(folder/'histories.jsonl')
    lookup = {(r['seed'], r['world']): r for r in meta}
    check(len(meta) == 36 and set(lookup) == set(product(SEEDS, WORLDS)), 'source panel')
    for r in rows:
        h = lookup[r['seed'], r['world']]
        d = h['parallax']['distance_m']
        offset = r['cm']/100+.20
        check(h['rays_m'][r['side']] - offset == r['rays'], 'rays')
        check((None if d is None else d - offset) == r['parallax'], 'parallax')
    computed = summarize(rows)
    for k, v in computed.items():
        check(report[k] == v, ('aggregate mismatch', k))
    check(all(r["decision"] in ("PASS", "REJECT", "UNKNOWN") for r in rows), "decisions")
    delta = computed['same_delta_vs']['rgb_vae']
    print('paired change in mm', delta['mean_mm'], delta['ci95_mm'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    recount(parser.parse_args().folder)
