"""Check the public E4.01 signatures. This cannot verify hidden values without the private files."""
import json
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def events(directory):
    return [json.loads(line) for line in (directory / 'events.jsonl').read_text().splitlines()]


def main():
    root = Path(__file__).resolve().parents[2] / 'outputs/E4_01_dit'
    first = root / 'run_20261217_075246_230496'
    second = root / 'run_20261217_075947_674762'
    require((first / 'exit_code').read_text().strip() == '1', 'missing failed attempt')
    require((second / 'exit_code').read_text().strip() == '0', 'not complete')
    before = events(first)
    after = events(second)
    require(after[-1]['complete'] and after[0]['layers'] == [0, 13, 27, 33, 40, 53], 'protocol')
    failed = [r for r in before if 'arm' in r]
    rows = [r for r in after if 'arm' in r]
    require([(r['chunk'], r['arm']) for r in rows] == [
        (0, 'plain'), (0, 'read'), (1, 'plain'), (1, 'read'), (1, 'repeat'), (1, 'swapped')
    ], 'missing, extra or reordered passes')
    require(len(failed) == 2 and failed[0]['prediction'] == failed[1]['prediction'], 'failed run k0')
    print('First run k0 records identical to second:', failed == rows[:2])
    for k in range(2):
        group = [r for r in rows if r['chunk'] == k]
        for r in group:
            order = [0, 2, 1, 3] if r['arm'] == 'swapped' else list(range(4*k))
            require(r['history'] == order and r['history_end_frame'] == 12*k, 'clock')
            require(len(r['kv']) == 108*k, 'KV count')
            for key in ['noise', 'view', 'action']:
                require(r[key] == group[0][key], key)
            if r['arm'] != 'swapped':
                require(all(r[key] == group[0][key] for key in ['kv', 'prediction']), 'tap mismatch')
            keys = {f'{p}_{i}' for p in (['write', 'query'] if k else ['query']) for i in after[0]['layers']}
            require(set(r['hidden']) == (set() if r['arm'] == 'plain' else keys), 'taps')
    require(rows[3]['hidden'] == rows[4]['hidden'], 'non-repeatable read')
    print('Predictions matched 2/2, visual KV matched 108/108, repeat matched 12/12.')
    print('Swapping older slots changed final prediction:', rows[3]['prediction'] != rows[5]['prediction'])


if __name__ == '__main__':
    main()
