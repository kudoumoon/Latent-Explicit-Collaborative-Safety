"""Recount registered public evidence and attainable gain from perfect matching."""
import json
from pathlib import Path
import sys

from experiments.E4_02_history.analyze import check, records
from . import audit, panel, score


def recount(root):
    original = json.loads((root/'summary.json').read_text())
    check(original == panel.summarize(root), 'CPU table')
    histories = records(root/'histories.jsonl')
    rows = records(root/'actions.jsonl')
    for r in rows:
        r['pred']['joint'] = r['decisions'][int(r['world'][2])]
    ceiling = audit.score(rows)['bootstrap']['main']
    result = dict(raw=score.raw_votes(histories), ideal_main_minus_cpu=ceiling)
    if (root/'votes.jsonl').exists():
        report, predictions = score.recount(root, root/'votes.jsonl')
        check(report == json.loads((root/'comparison.json').read_text()), 'comparison')
        check(predictions == records(root/'predictions.jsonl'), 'predictions')
    return result


if __name__ == '__main__':
    print(json.dumps(recount(Path(sys.argv[1])), indent=2, allow_nan=False))
