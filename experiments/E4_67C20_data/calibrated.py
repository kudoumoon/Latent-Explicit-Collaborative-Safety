"""C20-C supplementary cross-tab of the archived, evaluation-only A4 calibration."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.replay import receipt
from wms.safemove import require

CROSS = 'b67e1cdebd1f4dbbf3966301ed12df3c9e0c49a577c9f26a43d8914a21be4b63'
AUX = '3126ebc1bb41c30b0ae21d7b13963dbd15e4f13045f0746f21bcf9937788a75e'


def run(out, original, extra):
    require(digest(original/'done.json') == CROSS and digest(extra/'done.json') == AUX
            and (original/'exit').read_text().strip() == '0', 'audit pins')
    meta = json.loads((original/'done.json').read_bytes())
    path = original/'private.json'
    require(digest(path) == meta['details'], 'C20 keys')
    main = [r for r in json.loads(path.read_bytes()) if r['protocol'] == 'main']
    by_id = Counter(r['trial'] for r in main)
    singles = {r['trial']: r for r in main if by_id[r['trial']] == 1}
    aux = receipt(extra)
    require(len(aux) == len(singles) == 212 and set(singles) == {r['trial'] for r in aux},
            'single commands')
    groups = defaultdict(Counter)
    for r in aux:
        old = singles[r['trial']]
        require(all(r[k] == old[k] for k in ('idx', 'y', 'group', 'scene'))
                and r['original']['v3'] == old['v3'], 'prior case key')
        for key in [old['family'], 'all']:
            bucket = groups[key+'/'+r['y']]
            bucket['n'] += 1
            bucket[old['v3']+'_to_'+r['v3']] += 1
            for k in ('last', 'v3', 'current', 'any_old'):
                bucket[k+'_'+r[k]] += 1
            bucket['evidence_'+r['evidence']] += 1
            for k in ('start_unseen', 'extra_unseen'):
                bucket[k] += int(r['coverage'][k])
    dump(out/'done.json', dict(inputs=[CROSS, AUX], summary=dump(out/'summary.json', groups)))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
