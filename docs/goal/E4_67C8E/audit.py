"""Arithmetic audit on archived candidate records, without access to any model or raw frames."""
import json
import hashlib
import sys
from pathlib import Path


def aggregate(folder):
    manifest = folder/'manifest.sha256'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == '26c62cb1735d6da1237af13bc0d1625ae65d7ae5aaf90598c94fc3d11d5a465b'
    pins = {k: h for h, k in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}

    def get(key):
        data = (folder/key).read_bytes()
        assert pins[key] == hashlib.sha256(data).hexdigest()
        return json.loads(data)

    log = get('candidates.json')
    reviews, records = get('reviews.json'), {r['i']: r for r in get('private.json')}
    matches = [r for r in log['matched'] if r['result']['matched']]
    panel = []
    for g in sorted({r['g'] for r in matches}):
        rows = [r['result'] for r in matches if r['g'] == g]
        rates = {k: sum(r['stats'][k][0] for r in rows)/len(rows) for k in rows[0]['stats']}
        panel.append(dict(n=len(rows), addresses=sum(r['matched'] for r in rows), rates=rates))

    block = [x for x in log['reviews'] if x['label'] == 'BLOCK']
    checks = {}
    for name in ('c4', 'cg'):
        transitions = []
        for x in block:
            v = x['result'][name]['scores']['fine']
            if v['gain'] or v['loss']:
                i, a = x['i'], x['a']
                scores = reviews[i][str(a)][name]['fine']
                assert scores['pick'] == 1
                transitions.append(dict(action=a, alarm=x['alarm'], hit=v['hit'],
                                        logit=records[i]['logits']['original'][a],
                                        overlap=scores['values']))
        checks[name] = transitions
    return dict(match_groups=panel, transitions=checks)


if __name__ == '__main__':
    print(json.dumps(aggregate(Path(sys.argv[1])), indent=2, allow_nan=False))
