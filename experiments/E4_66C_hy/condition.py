"""Post-hoc source check on recorded visual-condition hashes, independent of labels."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


def main(prep, pilot, rest, admission):
    old = {r['trial']:r for r in map(json.loads,(admission/'calls.jsonl').read_text().splitlines())}
    panel = json.loads((prep/'private.json').read_bytes())
    by_parent = defaultdict(list)
    for i,row in enumerate(panel):
        if row['primary'].startswith('F1.'):
            data = json.loads(((pilot if i<8 else rest)/f'{i:03d}.json').read_bytes())
            by_parent[row['id']].append((row['split'],old[row['trial']],data['visual']))
    out = defaultdict(Counter)
    for pair in by_parent.values():
        (split,a,x),(other,b,y) = pair
        if split != other or a['query'] != b['query']:
            raise ValueError('pair')
        if a['rgb13']==b['rgb13'] and a['depth13']==b['depth13']:
            out[split].update(pairs=1, same_condition=int(x[1]==y[1]),same_vision=int(x[2]==y[2]),
                              same_both=int(x[1:]==y[1:]))
    print(json.dumps(out,sort_keys=True,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
