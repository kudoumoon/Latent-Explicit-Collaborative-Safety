"""G9. Frozen, prefix-by-prefix four-ticket replays. No use of scoring labels at inference."""
from pathlib import Path
import sys

import numpy as np
import torch

from .feedback import digest, seal
from .frozen import checkpoint
from .links import setup
from .surface import Surface, view
from .surface_fit import predict, read_service, OBSERVATIONS
from .surface_reply import POLICIES
from .surface_risk import (MODES, SEEDS, TRAINED, G4, STAGES, TARGETS, REPLIES,
                           aggregate, center, compact, count, f, flow_error, labels,
                           load_seals, report, score, sensitivity)


def replay(trained, files, obs, ids, purchased, arm, seed, device):
    """For the primary arm read the exact same past observations after each prefix."""
    name = f'{arm}_{seed}'
    path = trained/f'blind_{name}.npz'
    f.check(digest(path) == files[path.name], 'pre-query state')
    with np.load(path) as bank:
        input_state = {k: bank[k] for k in bank.files}
    result, errors = {}, []
    covered = np.zeros(len(ids), int)
    for fold in range(4):
        model, test = checkpoint(trained, dict(files=files), name, seed, arm, fold, device, Surface)
        frozen = {k: torch.as_tensor(x[test], device=device) for k, x in input_state.items()}
        for stop in (range(1, 5) if arm == 'surface' else [4]):
            index = torch.as_tensor(ids[test, :stop], device=device, dtype=torch.long)
            reply = torch.as_tensor(purchased[test, :stop], device=device, dtype=torch.float32)
            pred, err = predict(model, obs.subset(test), frozen, index, reply)
            errors.append(err)
            updates = compact(pred, ids[test]) if stop == 4 else {f't{stop}': pred['measured']}
            for k, v in updates.items():
                if k not in result:
                    result[k] = np.empty((len(ids), *v.shape[1:]), np.float32)
                result[k][test] = v
        covered[test] += 1
    f.check((covered == 1).all() and np.array_equal(result['risk'], input_state['risk']),
            'prediction coverage or drift')
    return result, max(errors)


def summarize_access(tables, actions, held, reply, private):
    methods = {}
    for arm, rows in tables.items():
        records = report(rows, actions, held, reply, private, arm)
        # The full seed-level decomposition is archived in the private replay arrays.
        methods[arm] = dict(mean=records['mean'],
                            seeds=[records[str(s)]['scores']['measured']['brier'] for s in SEEDS])
    main = tables['surface']
    base = aggregate(main)
    seq = [base['risk']]
    for k in range(1, 4):
        seq.append(np.mean([r[f't{k}'] for r in main], axis=0, dtype=float).astype(np.float32))
    seq.append(base['measured'])
    private['path'] = np.stack(seq)
    effects = []
    for i in range(1, 5):
        record = score(seq[i], seq[i-1], actions, held)
        effects.append({key: record[key] for key in
                        ('missed', 'recovered', 'new_miss', 'false_free', 'false_contact',
                         'new_false', 'cleared_false', 'brier', 'brier_change', 'abs_delta')})
    return methods, effects


def main(out, public, target, trained, observed, mapped, replies):
    device = setup()
    meta = load_seals(trained, public)
    with np.load(public) as data:
        obs = view(data, device)
        actions = data['action']
        choices = {k: read_service(observed, k) for k in POLICIES}
        controls = {k: center(data, ids) for k, (ids, _) in choices.items()}
    sealed, checksums, errors = {}, {}, []
    # Score-time reference data are only opened below, after ALL predictions are frozen.
    for k, (ids, purchase) in choices.items():
        block = {}
        for arm in MODES:
            rows = []
            for seed in SEEDS:
                row, gap = replay(trained, meta['files'], obs, ids, purchase, arm, seed, device)
                errors.append(gap)
                if k == 'geometry':
                    with np.load(trained/f'{arm}_{seed}.npz') as original:
                        f.check(all(np.array_equal(row[s], original[s]) for s in (*STAGES, 'q0', 'q1')),
                                'four-ticket replay mismatch')
                rows.append(row)
            block[arm] = rows
        sealed[k] = block
        path = out/f'blind_{k}.npz'
        flat = {f'{arm}_{seed}_{field}': value
                for arm, rows in block.items() for seed, row in zip(SEEDS, rows, strict=True)
                for field, value in row.items()}
        with path.open('xb') as fp:
            np.savez_compressed(fp, ids=ids, reply=purchase, **flat)
        checksums[path.name] = digest(path)
    print('frozen tickets and forecasts', checksums, flush=True)

    scored = {}
    for k, (ids, purchase) in choices.items():
        held = labels(target, replies, ids, mapped)
        private = dict(ids=ids, reply=purchase, **held)
        methods, changes = summarize_access(sealed[k], actions, held, purchase, private)
        control = controls[k]
        scored[k] = dict(counts=count(held), methods=methods, path=changes,
                         center_missing=int((control[..., 6] == 0).sum()),
                         center=flow_error(control, purchase), still=flow_error(
                             np.broadcast_to(np.array([0.]*6+[1.]), purchase.shape), purchase),
                         histories=len(ids), tickets=int(ids.size), noncenter_depths=int(ids.size*3*143))
        path = out/f'score_{k}.npz'
        with path.open('xb') as fp:
            np.savez_compressed(fp, **private)
        checksums[path.name] = digest(path)
    ref = scored['geometry']['methods']['surface']['mean']['scores']
    comparisons = {}
    for k in POLICIES:
        s = scored[k]['methods']['surface']['mean']['scores']
        f.check(s['risk']['parents'] == ref['risk']['parents'], 'pre-query differs by replay')
        comparisons[k] = sensitivity(s['measured']['parents'], ref['measured']['parents'])
    seal(out, trained=TRAINED, service=OBSERVATIONS, location=G4, replies=REPLIES,
         targets=TARGETS, policies=scored, comparisons=comparisons, files=checksums,
         max_mass_error=max(errors), geometry_exact=True, peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved(), scope='F3 warnings only. Same four paid tickets.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
