import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix


def compute_metrics(y_true, scores, threshold):
    y_pred = (scores >= threshold).astype(int)
    out = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'false_alarm_rate': float(((y_pred==1)&(y_true==0)).sum()/max(1,(y_true==0).sum())),
        'threshold': float(threshold),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }
    if len(np.unique(y_true))>1:
        out['auroc'] = float(roc_auc_score(y_true, scores))
        out['auprc'] = float(average_precision_score(y_true, scores))
    else:
        out['auroc'] = None; out['auprc'] = None
    return out


def detection_delay(y_true, y_pred):
    # window-level first detection delay after first anomalous window
    inds = np.where(y_true==1)[0]
    if len(inds)==0: return None
    start = inds[0]
    dets = np.where((y_pred==1) & (np.arange(len(y_pred))>=start))[0]
    return None if len(dets)==0 else int(dets[0]-start)


def timed_call(fn, *args, repeats=3, **kwargs):
    times=[]; result=None
    for _ in range(repeats):
        t0=time.perf_counter(); result=fn(*args, **kwargs); times.append(time.perf_counter()-t0)
    return result, float(np.mean(times))
