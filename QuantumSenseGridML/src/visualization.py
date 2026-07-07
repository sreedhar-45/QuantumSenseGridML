from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay


def _save(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(path, dpi=600, bbox_inches='tight'); plt.close()


def plot_losses(train_losses, val_losses, path='figures/loss_curve.png'):
    plt.figure(figsize=(6,4)); plt.plot(train_losses, label='Train'); plt.plot(val_losses, label='Validation')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); _save(path)


def plot_scores(scores, labels, threshold, path='figures/anomaly_scores.png'):
    plt.figure(figsize=(9,4)); plt.plot(scores, label='Anomaly score'); plt.axhline(threshold, linestyle='--', label='Threshold')
    an = np.where(labels==1)[0]
    if len(an): plt.scatter(an, scores[an], s=8, label='True anomaly')
    plt.xlabel('Window index'); plt.ylabel('Score'); plt.legend(); _save(path)


def plot_roc_pr(y, scores, roc_path='figures/roc_curve.png', pr_path='figures/pr_curve.png'):
    if len(np.unique(y)) < 2: return
    fpr,tpr,_=roc_curve(y,scores); plt.figure(figsize=(5,4)); plt.plot(fpr,tpr); plt.xlabel('FPR'); plt.ylabel('TPR'); _save(roc_path)
    p,r,_=precision_recall_curve(y,scores); plt.figure(figsize=(5,4)); plt.plot(r,p); plt.xlabel('Recall'); plt.ylabel('Precision'); _save(pr_path)


def plot_confusion(y, pred, path='figures/confusion_matrix.png'):
    cm=confusion_matrix(y,pred); disp=ConfusionMatrixDisplay(cm)
    disp.plot(values_format='d'); _save(path)


def plot_ablation(names, values, path='figures/ablation_f1.png'):
    plt.figure(figsize=(8,4)); plt.bar(names, values); plt.ylabel('F1-score'); plt.xticks(rotation=25, ha='right'); _save(path)
