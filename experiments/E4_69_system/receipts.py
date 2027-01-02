"""Reconcile individual device calls with the aggregate decision timeline."""
from pathlib import Path
import json
import sys
import numpy as np
from .window import checked, write, require


def timing(record):
    probe,trace,paid = record['probe'], record['trace'], record['paid']
    steps = ([probe] if probe and trace[0]['t']!=probe['t'] else [])+trace
    require(sum(len(x['cols']) for x in paid)==sum(x['count'] for x in trace),'fees')
    for step, packet in zip(steps,paid,strict=True):
        require(step['t']==packet['t'] and
                step.get('received',step['q'])==packet['q'],'clock')
        ms = step['ms']
        overdue = ms>1000*(packet['q']-packet['t'])
        require(not overdue or step['state']=='UNKNOWN' and not step['more'],'late decision')
        yield ('probe' if 'received' in step else 'regular'),len(packet['cols']),ms,overdue


def summarize(logs):
    report = {}
    for scene,arms in logs.items():
        report[scene] = {}
        for arm,runs in arms.items():
            rows = [row for run in runs for row in timing(run)]
            totals = {}
            for kind in ('all','probe','regular'):
                selected = [x for x in rows if kind=='all' or x[0]==kind]
                if selected:
                    totals[kind] = dict(calls=len(selected),paid=sum(x[1] for x in selected),
                        ms=np.percentile([x[2] for x in selected],[50,95,100]).tolist(),
                        overdue=sum(int(x[3]) for x in selected))
            report[scene][arm] = totals
    return report


if __name__=='__main__':
    out,folder = map(Path,sys.argv[1:])
    logs = json.loads(checked((folder/'replay.json').read_bytes(),
        '872447355e1df8b4966a51f412a16e53ec18bc1045bf7b475c87352c228516e2'))
    write(out/'timing.json',summarize(logs))
