"""Run within a restricted worker. No evaluation labels or administrative fields."""
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import joblib
from .core import require
from .profile import MODES

SEED = 6909


def main(data, out):
    scores = {}
    with np.load(data) as x:
        y = x['y']
        require(set(np.unique(y)) == {0, 1}, 'both classes required')
        for mode in MODES:
            train, query = x['train_'+mode], x['query_'+mode]
            require(np.isfinite(train).all() and np.isfinite(query).all(), 'invalid model input')
            model = ExtraTreesClassifier(n_estimators=192, min_samples_leaf=3,
                                         random_state=SEED, n_jobs=1, max_features='sqrt')
            model.fit(train, y)
            scores[mode] = model.predict_proba(query)[:, 1]
            require(np.array_equal(scores[mode], model.predict_proba(query[::-1])[::-1, 1]),
                    'score changed on reversal')
            joblib.dump(model, out/(mode+'.joblib'), compress=3)
    with (out/'scores.npz').open('xb') as stream:
        np.savez(stream, **scores)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
