"""Independent receipt checks for the two T3 development domains."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from . import corridor as c
from .window import require, write


def home(out, root, bank, old, new):
    groups = [json.loads((p/'orders.json').read_bytes()) for p in (old, new)]
    counts = Counter()
    for i, depth, poses, k, motion, _, _ in c.series(root, bank):
        memo = {}
        for g, rows in enumerate(groups, 54):
            for r in rows:
                if r['i'] != i:
                    continue
                previous = None
                for t, s in enumerate(r['steps'], 1):
                    cols = s['cols']
                    key = t, tuple(cols)
                    if key not in memo:
                        z = depth[t][:, cols]
                        memo[key] = (c.physical(z, cols, k, poses[t], poses[0,:3,3], motion),
                                     hashlib.sha256(z.tobytes()).hexdigest())
                    current, pin = memo[key]
                    require(s['depth_sha']==pin, 'paid packet')
                    hits = []
                    if previous is not None:
                        for j in range(t+4, 25):
                            if (previous[0][j]+.01+.1*(j-t+1)/24 < .199 and
                                    current[0][j]+.01+.1*(j-t)/24 < .199):
                                hits.append(j)
                    require(s['arrivals']==hits and
                            s['hit']==(c.paired(previous, current, t) if t>1 else None),
                            'support set or witness changed')
                    previous = current
                    counts[f'C{g}_paid'] += 1
                    counts[f'C{g}_pairs'] += bool(hits)
    for j, group in enumerate(groups, 54):
        require(len(group)==256 and counts[f'C{j}_paid']==sum(len(r['steps']) for r in group),
                'cohort')
    write(out/'home_check.json', counts)


def posts(out, run, folder, fresh):
    from . import permit as p
    sizes = json.loads((run/'sizes.json').read_bytes())
    logs = json.loads((run/'replay.json').read_bytes())
    _, plan, jobs, states = p.bridge.prepare(folder, fresh)
    require(plan['rows'].tolist()==sizes['keys'] and list(sorted(logs))==sorted(p.sim.BRANCHES),
            'C56 keys')
    early = [p.pulse.earlier(job) for job in jobs]
    ids, summary, lines = set(), {}, []
    for scene, modes in logs.items():
        require(modes.keys()==sizes['widths'].keys(), 'modes')
        for mode, cases in modes.items():
            count = summary.setdefault(mode, Counter())
            for i, (case, width) in enumerate(zip(cases, sizes['widths'][mode], strict=True)):
                q, lag = states[i][0], 0
                stage = 0 if width else 1
                scans = [(0., states[i][3])]
                closing = False
                paid = []
                for step, item in zip(case['trace'], case['paid'], strict=True):
                    token, _, _, z = item['raw']
                    require(not closing and tuple(token) not in ids and token[2]==item['stage']==stage
                            and item['armed']<=token[3]<=item['committed'], 'issuance')
                    ids.add(tuple(token))
                    t, window, n = p.slot(stage, q, lag)
                    if stage==0:
                        n = width
                    cols = states[i][4][:n]
                    require(cols.tolist()==item['cols'] and step['q']==q and item['t']==step['t']==t
                            and len(z)==step['count']==n and item['window']==window, 'order')
                    p.pulse.permit(paid, t, t+window/1000, cols)
                    paid.append(item)
                    if stage==1:
                        scans = [(0., states[i][3])]
                    physical, target = p.verify(jobs[i] if stage else early[i], states[i], scans,
                                                cols, np.asarray(z), stage, t, q)
                    raw = item['raw']
                    require(physical==raw[1] and target==raw[2], 'independent proof replay')
                    late = item['committed'] >= token[3]+window*p.NS-p.MARGIN
                    require(late==step['forced'] and step['state']==('UNKNOWN' if late else physical['state'])
                            and step['contact']==(not late and physical['contact'])
                            and step['next_q']==(None if late else target), 'late or mismatched reply')
                    expected = ('STOP' if late else 'BASE_SCAN' if stage==0 and physical['state']=='UNKNOWN'
                                else 'REVIEW' if target is not None else
                                'COMPLETE' if physical['state']=='PASS' else 'STOP')
                    ns = item['committed']-token[3]
                    require(step['action']==expected and step['more']==(step['next_q'] is not None)
                            and item['q']==t+window/1000 and item['past_brake']==(ns>=round((q-t)*1e9))
                            and ns/p.NS == step['ms'], 'receipt timing and action')
                    count.update(past_window=int(ns>=window*p.NS))
                    if stage==0 and not late:
                        base = p.c.infer(early[i], cols, np.asarray(z))
                        route = ('carry' if base['carry']!='UNKNOWN' else
                                 'single' if p.arc.f.combine(base, 'gentle')[0]!='UNKNOWN'
                                 else 'paired' if physical['state']!='UNKNOWN' else 'open')
                        count.update([route])
                    closing = late or physical['state']!='UNKNOWN' or (stage>0 and target is None)
                    count.update(calls=1, columns=n, expired=int(late), past_brake=int(item['past_brake']))
                    if stage==1:
                        lag = 10 if target==.735 else 25
                    if target is not None:
                        q = target
                    stage += 1
                require(closing, 'no terminal state')
                count.update(requests=1, probes=int(width>0))
                lines.append([scene, mode, i, width, len(paid), int(step['forced']),
                              int(paid[-1]['past_brake']), step['state'], int(step['contact']),
                              sum(len(a['cols']) for a in paid), step['q']])
    write(out/'posts_check.json', summary)
    with (out/'charges.csv').open('x') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('scene mode row probe calls expired past_brake state contact paid q'.split())
        w.writerows(lines)


if __name__ == '__main__':
    dest, root, bank, old, new, run, folder, fresh = map(Path, sys.argv[1:])
    home(dest, root, bank, old, new)
    posts(dest, run, folder, fresh)
