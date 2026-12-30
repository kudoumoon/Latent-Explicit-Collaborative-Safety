"""M11c. CPU interventions on held-out development rows. OUT MODEL SITE TARGET PREP."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import probe_edit as pe, signature_score as ss, site_edit as se
from .witness_edit import checkpoint

CONTROL = ('original', 'geometry', 'redirect', 'misplaced', 'broadcast', 'normal')


def calibration(model, meta, seed, fold):
    result = {k: {} for k in ('signature', *CONTROL)}
    for k in np.unique(fold):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        ck = checkpoint(model, meta, f'signature_{seed}_{k}', tr, te)
        check((ck['arm'], ck['seed'], ck['fold']) == ('signature', seed, k), 'fold identity')
        for arm in result:
            law = ck['readout'][arm]
            w, b = (law[key].numpy() for key in ('weight', 'bias'))
            check(w.shape == (2, 1) and b.shape == (2,) and np.isfinite(w).all()
                  and (w >= 0).all() and np.isfinite(b).all(), 'invalid law')
            result[arm][k] = law
    return result


def make_groups(panel, pairs):
    h, a = pe.swap_rows(pairs['swap'])
    local = panel['local']
    g = np.select([local == 1, local == 0, panel['masks_active'][:, None]],
                  [0, 1, 2], default=3)
    check((a[:, 0] == a[:, 1]).all() and (panel['fold'][h[:, 0]] ==
          panel['fold'][h[:, 1]]).all(), 'unaligned comparisons')
    pair = pe.paired_groups(g[h[:, 0], a[:, 0]], g[h[:, 1], a[:, 1]])
    return g, np.broadcast_to(pair[:, None], (*h.shape, pair.shape[-1]))


def intervention(before, after, fold, groups, pairs, laws, arm):
    check(all(np.array_equal(before[k], after[k]) for k in ('fixed', 'source')),
          'source identity or fixed margin differs')
    h, a = pe.swap_rows(pairs['swap'])
    x, y = before['support'], after['support']
    peak = pe.combinations(x, y, groups[0])
    paired = pe.combinations(x[h, a], y[h, a], groups[1])
    check(np.array_equal(peak[h, a][..., [0, 15]], paired[..., [0, 15]]), 'peak swap')
    row = {}
    for key, law in [('new', laws['signature']), ('base', laws[arm])]:
        row[key] = se.risk(peak, before['fixed'], fold, law)
        row[key+'_pair'] = se.risk(paired, before['fixed'][h, a], fold[h[:, 0]], law)
        pe.verify(row[key][h, a][..., [0, 15]], row[key+'_pair'][..., [0, 15]])
    drift = max(pe.verify(row['new'][..., 0], before['old_law']),
                pe.verify(row['new'][..., 15], after['risk']),
                pe.verify(row['base'][..., 0], before['risk']))
    return row, drift


def changed(x):
    win = pe.success(x)
    return (~win[:, 0] & win[:, 15]), (win[:, 0] & ~win[:, 15])


def counts(x, y, p, h):
    gain, loss = changed(x)
    risk = pe.success(x)
    failure = ~risk
    danger = p['code'] > 0
    free = ~danger & ~p['contact']
    alarm = y >= .5
    up, down = ~alarm[..., 0] & alarm[..., 15], alarm[..., 0] & ~alarm[..., 15]
    return dict(before=int(risk[:, 0].sum()), after=int(risk[:, 15].sum()),
                gain=int(gain.sum()), loss=int(loss.sum()),
                gain_components=len(np.unique(p['component'][h[gain, 0]])),
                additions=pe.credit(risk, gain), losses=pe.credit(failure, loss),
                danger_add=int((up & danger).sum()), danger_drop=int((down & danger).sum()),
                free_add=int((up & free).sum()), free_drop=int((down & free).sum()),
                contact_add=int((up & p['contact']).sum()), contact_drop=int((down & p['contact']).sum()),
                restored=pe.credit(alarm, up & danger), false_alarms=pe.credit(alarm, up & free))


def summarize(row, panel, pairs):
    h, a = pe.swap_rows(pairs['swap'])
    wins = [pe.success(row[key+'_pair']) for key in ('new', 'base')]
    gained = np.logical_and.reduce([~w[:, 0] & w[:, 15] for w in wins])
    lost = np.logical_and.reduce([w[:, 0] & ~w[:, 15] for w in wins])
    both = gained & np.logical_and.reduce([w[:, 1] & ~w[:, 14] for w in wins])
    out = {key:counts(row[key+'_pair'], row[key], panel, h) for key in ('new', 'base')}
    out['stable'] = dict(gains=int(gained.sum()), losses=int(lost.sum()),
                         endpoints=len(set(zip(h[gained, 0].tolist(), a[gained, 0].tolist()))),
                         components=len(np.unique(panel['component'][h[gained, 0]])),
                         sufficient=int((gained & wins[0][:, 1] & wins[1][:, 1]).sum()),
                         necessary=int((gained & ~wins[0][:, 14] & ~wins[1][:, 14]).sum()),
                         both=int(both.sum()), both_endpoints=len(set(zip(h[both, 0], a[both, 0]))))
    return out


def main(out, model, site, target, prep):
    pin, meta, panel, pairs = ss.inputs(out, model, site, target, prep)
    with np.load(prep / 'public.npz') as data:
        h, a = pe.swap_rows(pairs['swap'])
        for v in (data['z'][h, 48], data['k'][h], data['action'][h, a]):
            check(np.array_equal(v[:, 0], v[:, 1]), 'different current observation or action')
    g = make_groups(panel, pairs)
    reports, files = {}, {}
    for arm in CONTROL:
        rows, summary, drift = [], {}, []
        for seed in ss.SEEDS:
            before = pe.fields(model, meta, arm, seed, True)
            after = pe.fields(model, meta, 'signature', seed, True)
            laws = calibration(model, meta, seed, panel['fold'])
            row, err = intervention(before, after, panel['fold'], g, pairs, laws, arm)
            rows.append(row)
            drift.append(err)
            summary[str(seed)] = summarize(row, panel, pairs)
        full = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
        mean = {k:v.mean(0) for k, v in full.items()}
        summary['mean'] = summarize(mean, panel, pairs)
        reports[arm] = dict(drift=max(drift), **summary)
        path = out / (arm+'.npz')
        with path.open('xb') as stream:
            np.savez_compressed(stream, **full, swap=pairs['swap'], code=panel['code'])
        files[path.name] = digest(path)
        print(arm, summary['mean']['stable'], flush=True)
    seal(out, files=files, model=pin, site=pe.SITE, seeds=ss.SEEDS, controls=CONTROL,
         methods=reports, script=digest(Path(__file__)), groups=pe.GROUPS,
         scope='Post-hoc F3 development only. Fixed identity, substitute support at identical '
               'centres in each pair. Groups defined by truth, never used for inference. '
               'New and base denote separate fixed calibrations. No actions executed.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
