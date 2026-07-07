import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import roc_auc_score, f1_score


def flatten_windows(w):
    return w.reshape(len(w), -1)


def fit_score_baselines(x_train, x_test, seed=42):
    xtr, xte = flatten_windows(x_train), flatten_windows(x_test)
    results = {}
    iso = IsolationForest(n_estimators=150, contamination='auto', random_state=seed, n_jobs=-1).fit(xtr)
    results['IsolationForest'] = -iso.score_samples(xte)
    try:
        oc = OneClassSVM(kernel='rbf', gamma='scale', nu=0.05).fit(xtr[:min(len(xtr),5000)])
        results['OneClassSVM'] = -oc.score_samples(xte)
    except Exception:
        pass
    try:
        lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(xtr[:min(len(xtr),5000)])
        results['LocalOutlierFactor'] = -lof.score_samples(xte)
    except Exception:
        pass
    return results
