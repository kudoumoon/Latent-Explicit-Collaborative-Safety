"""Retrospective C12. Whole requests pay equally even if all queried depth is missing."""
from pathlib import Path
import json
import sys

import numpy as np
from .residential import archive, require
from .residential_score import quota, metrics


def queue(q, fold, danger, order, depth, tables, fee):
    loc = order[:,:fee]
    def expected(value):
        return quota(value,q,fold,.25)[1]
    slots, hits = quota(danger,q,fold,.25)
    result = dict(slots=slots, points=slots*fee*417, dangers=hits,
                  valid=expected((depth[:,:,:fee] > 0).sum(axis=(1,2,3))))
    for field in ('sync','source'):
        hit = np.take_along_axis(tables['novel_'+field],loc,axis=1).any(axis=1)
        require((~hit | danger).all(), 'non-block evidence')
        result[field] = expected(hit)
        result[field+'_new'] = expected(hit & ~tables['known_'+field].any(1))
    return result


def run(out, k, m):
    def at(root, job):
        p = Path((root/job/'run').read_text().strip())
        require((p/'exit').read_text().strip()=='0','parent')
        return p
    c = archive(at(k,'e469grade1')/'cases.npz',
                'ec9702d9c18f631768c94d47dd6e6455699e27e6156831cba2e367f8da3b05d3')
    n = archive(at(k,'e469native1')/'cases.npz',
                '80a8dd59d0c0756773c67ac61e478bb42a0c461241d1634df6631e3df01b4037')
    source = archive(at(m,'m68leverage1')/'cases.npz',
                '2ee9fbe3020b077c2f9c9db5114370f75ba63686fe89180248e21876da6d86a4')
    pay = at(k,'e469pay1')
    orders = archive(pay/'orders.npz',
                     'fc7ecc94166edbafdc47451f7db7756f31d396783483d66ebce9782fc633bc3f')
    receipts = archive(pay/'receipts.npz',
                       'c82fd685b66841920ebe2cd91adbf3e0f67c01f5cb548a6b4d2663ce8a1f606b')
    tables = archive(pay/'tables.npz',
                     '5c062de88e0e114a2da2c0d7dd806fab946c6731c50236ef1389e29d8fa593b5')
    ids = np.flatnonzero(c['matched'])
    require(np.array_equal(source['ids'],ids) and np.array_equal(ids[:39],np.arange(39))
            and np.array_equal(c['fold'],n['fold']) and np.array_equal(c['y'][:,0],n['y']),
            'misaligned')
    y, contact, folds, native = [n[a][ids] for a in ('y','contact','fold','directed')]
    report = {}
    cases = dict(ids=ids,y=y,contact=contact,folds=folds)
    for arm in ('geometry','hy','shifted'):
        base = c[arm+'_score'][ids,0]
        face = source[arm+'_face'][:,0].astype(bool)
        original = c[arm][ids,0].astype(bool)
        require(np.array_equal(original,(base >= .5) | face), 'frozen trigger')
        cases[arm+'_face'] = face
        group = {}
        for name, s in [('frozen',base),('native',native),
                        ('either',np.maximum(base,native)),('mean',(base+native)*.5)]:
            flag = (s >= .5) | face
            raw = metrics(y,contact,s,folds)
            with_source = metrics(y,contact,s,folds,flag)
            raw['with_source'] = {k:with_source[k] for k in ('miss','free_fp','contact_fp')}
            raw['transitions'] = {
                label: dict(added=int((flag & ~original & mask).sum()),
                            lost=int((~flag & original & mask).sum()))
                for label,mask in [('block',y),('free',~y & ~contact),('contact',contact)]}
            raw['f3'] = {fee:queue(s[:39],folds[:39],y[:39],orders[arm],
                                  receipts['novel_'+arm],tables,fee) for fee in (1,4)}
            group[name] = raw
            cases[arm+'_'+name] = s
        report[arm] = group
    with (out/'cases.npz').open('xb') as f:
        np.savez(f,**cases)
    with (out/'summary.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
