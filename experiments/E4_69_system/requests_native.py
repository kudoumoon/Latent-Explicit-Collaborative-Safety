"""C11 single request replay and grade. Load only our locally trained, verified models."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import joblib
import numpy as np

from .residential import archive, diverse, Profile, features, MODES, require
from .residential_score import metrics, paired


class Request:
    """One history, many independent motion queries. Output is only an alert score."""
    def __init__(self, z, k, pose, up, times):
        self.bank = Profile(z, k, pose, up, times)

    def score(self, model, path, clock, mode='directed'):
        vector = features(self.bank.read(path, clock), mode)
        require(len(vector) == model.n_features_in_ and np.isfinite(vector).all(), 'model inputs')
        return float(model.predict_proba(vector[None])[0,1])


def run(out, train, prior, m, k):
    data = archive(train/'sealed.npz',
                   'a3c233d59eafc03f16c906b48b3f142aaa2dc389bb7f8db64f9b2acb21cb26ac')
    with np.load(prior/'cases.npz') as f:
        old = dict(f)
    x, truth, fold = diverse(m, k)
    require(np.array_equal(truth,old['y']) and np.array_equal(fold,data['fold'])
            and np.array_equal(fold,old['fold']), 'same requests')
    scores = {key: data[key][:,0] for key in MODES}
    latency = np.full((len(fold),2), np.nan)
    paths = []
    for j, group in enumerate(np.unique(fold)):
        file = train/f'fold{j}/model/directed.joblib'
        paths.append(sha256(file.read_bytes()).hexdigest())
        model = joblib.load(file)
        for i in np.flatnonzero(fold == group):
            start = perf_counter_ns()
            bank = Request(*(x[n][i] for n in ('z','k','pose','up','times')))
            mid = perf_counter_ns()
            result = bank.score(model, x['path'][i,0], x['clock'][i])
            end = perf_counter_ns()
            require(result == scores['directed'][i], 'single vs sealed')
            latency[i] = [(mid-start)*1e-6,(end-mid)*1e-6]
    require(np.isfinite(latency).all(), 'missing timings')
    log = dict(model_sha256=paths,
               ms_cache_query=np.percentile(latency,[50,95],axis=0).tolist())
    for panel, idx in [('all', np.ones(len(fold), bool)), ('matched', old['matched']),
                       ('missing', ~old['matched'])]:
        y, c = old['y'][idx,0], old['contact'][idx,0]
        log[panel] = {}
        for name, s in scores.items():
            result = metrics(y, c, s[idx], fold[idx])
            result['change_vs_augmented'] = paired(y,s[idx],old[name][idx,0],old['component'][idx])
            log[panel][name] = result
    log['retrospective'] = {
        int(i): dict(y=int(old['y'][i,0]), contact=int(old['contact'][i,0]),
                     v3=str(old['v3'][i,0]), frozen=float(old['hy_score'][i,0]),
                     augmented=float(old['directed'][i,0]), native=float(scores['directed'][i]))
        for i in (10,90,101,115,134)}
    with (out/'cases.npz').open('xb') as file:
        np.savez(file, **scores, latency=latency, y=old['y'][:,0],
                 contact=old['contact'][:,0], fold=fold)
    with (out/'summary.json').open('x') as file:
        json.dump(log, file, indent=2, allow_nan=False)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
