"""C22-A2. Evaluation only, after sealing all danger and queue scores."""
import numpy as np
from scipy.special import expit

from wms.safemove import require
from experiments.E4_67C17_intent import focus as e
from . import learn_score as base


def by_availability(rows, risk, hits, z, reverse):
    danger = rows[:, [0, 3]] if reverse else rows[:, :1]
    ceiling = z['proof'].any(-1).ravel()[danger].all(1)
    return {name: base.paired(rows[use], risk, hits, z['proof'], z['scene'], z['group'], reverse)
            for name, use in [('reachable', ceiling), ('missing', ~ceiling)]}


def errors(score, mask, alarm_ref, queue, hit):
    alarm = score >= 0
    return dict(n=int(mask.sum()), alarm=int((mask & alarm).sum()), miss=int((mask & ~alarm).sum()),
                gain_vs_A=int((mask & alarm & ~alarm_ref).sum()),
                loss_vs_A=int((mask & ~alarm & alarm_ref).sum()),
                selected=int((mask & queue).sum()),
                selected_verified=None if hit is None else int((mask & queue & hit).sum()))


def separate_queue(priority, risk, hit, z, masks):
    can = (z['v3'] == 'UNKNOWN') & z['actions'].any(-1)
    take = e.c16.queues(e.decision.triage(priority, can), can, e.K)
    require(take.sum() == 352 and can.sum() == 2348, 'proof priority budget')
    result = dict(eligible=int(can.sum()), selected=int(take.sum()), requests=int(take.sum()*e.K),
                  ties=e.c16.cutoff_ties(priority, can, e.K),
                  selected_by_label={k: int((take & (z['label'] == k)).sum()) for k in e.c16.LABELS},
                  selected_by_scope={k: int((take & v).sum()) for k, v in masks.items()}, sources={})
    for k, v in hit.items():
        found = take & v & (z['label'] == 'BLOCK')
        result['sources'][k] = dict(hit=int(found.sum()), without_alarm=int((found & (risk < 0)).sum()))
    return result, take


def evaluate(folder, x):
    metrics, z = base.evaluate(folder, x)
    risk = {k[6:]: v for k, v in x.items() if k.startswith('risk__')}
    risk.update(G=z['prior__risk__G'], X=z['prior__risk__X'])
    risk.update(C17=z['prior__risk__H'], C17_geo=z['prior__risk__geo'])
    hits = {k[5:]: v for k, v in z.items() if k.startswith('hit__')}
    require(set(risk) == set(metrics['budget']), 'strata coverage')
    danger, possible = z['label'] == 'BLOCK', z['proof'].any(-1)
    pending = danger & (z['v3'] == 'UNKNOWN')
    masks = dict(available=danger & possible, unavailable=danger & ~possible,
                 pending_available=pending & possible, pending_unavailable=pending & ~possible)
    require([int(masks[k].sum()) for k in ('available', 'unavailable')] == [91, 137],
            'development proof strata')
    partition = {k: by_availability(z['row__'+k], risk, hits, z, k == 'reverse')
                 for k in metrics['joint']}
    check = partition['reverse']
    require(check['reachable']['n'] == 8 and check['reachable']['A']['ordered'] == 0
            and check['missing']['A']['ordered'] == 2 and metrics['joint']['reverse']['A']['proof'] == 5,
            'A reversal replay')
    stratified = {k: {name: errors(score, mask, risk['A'] >= 0, z['queue__'+k], hits.get(k))
                      for name, mask in masks.items()} for k, score in risk.items()}
    queues, calibration = {}, {}
    valid = danger | (z['label'] == 'FREE')
    actual = np.where(danger, np.where(possible, 1, 2), 0)[valid]
    for key, scores in x.items():
        if not key.startswith('classes__'):
            continue
        k = key[9:]
        queues[k], z['proof_queue__'+k] = separate_queue(x['priority__'+k], risk[k], hits, z, masks)
        logits = np.column_stack([np.zeros(len(actual)), scores[valid]])
        logp = logits - np.logaddexp.reduce(logits, axis=1)[:, None]
        require(np.allclose(np.exp(logp[:, 1]), expit(x['priority__'+k][valid]), rtol=0, atol=1e-12)
                and np.allclose(np.exp(logp[:, 1:]).sum(1), expit(risk[k][valid]), rtol=0, atol=1e-12),
                'two danger marginals')
        confusion = np.bincount(3*actual+logp.argmax(1), minlength=9).reshape(3, 3)
        calibration[k] = dict(confusion=confusion.tolist(),
                              nll=float(-logp[np.arange(len(actual)), actual].mean()),
                              brier=float(np.square(np.exp(logp)-np.eye(3)[actual]).sum(1).mean()))
    metrics.update(by_availability=partition, danger=stratified, proof_queue=queues,
                   three_class=calibration)
    z.update({'mask__'+k: v for k, v in masks.items()})
    return metrics, z
