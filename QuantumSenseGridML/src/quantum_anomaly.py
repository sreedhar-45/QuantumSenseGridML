import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, roc_auc_score

class RBFKernelScorer:
    def __init__(self, n_prototypes=64, gamma=None, random_state=42):
        self.n_prototypes=n_prototypes; self.gamma=gamma; self.random_state=random_state
        self.prototypes=None
    def fit(self, normal_embeddings):
        x = np.asarray(normal_embeddings, dtype=np.float32)
        if len(x) > self.n_prototypes:
            km = KMeans(n_clusters=self.n_prototypes, random_state=self.random_state, n_init='auto')
            km.fit(x); self.prototypes = km.cluster_centers_.astype(np.float32)
        else:
            self.prototypes = x
        if self.gamma is None:
            sample = x[np.random.default_rng(self.random_state).choice(len(x), size=min(1000,len(x)), replace=False)]
            d = np.sum((sample[:,None,:]-sample[None,:,:])**2, axis=-1)
            med = np.median(d[d>0]) if np.any(d>0) else 1.0
            self.gamma = 1.0 / max(med, 1e-6)
        return self
    def score(self, embeddings):
        x = np.asarray(embeddings, dtype=np.float32)
        d = np.sum((x[:,None,:]-self.prototypes[None,:,:])**2, axis=-1)
        sim = np.exp(-self.gamma*d).mean(axis=1)
        return (1.0 - sim).astype(np.float32)


def reconstruction_scores(autoencoder, embeddings, device='cpu', batch_size=4096):
    autoencoder.eval(); scores=[]
    x = torch.tensor(embeddings, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            b = x[i:i+batch_size].to(device); rec = autoencoder(b)
            s = F.mse_loss(rec, b, reduction='none').mean(dim=1)
            scores.append(s.cpu().numpy())
    return np.concatenate(scores).astype(np.float32)


def minmax_fit(scores):
    scores=np.asarray(scores); return float(scores.min()), float(scores.max())

def minmax_transform(scores, mn, mx):
    return (np.asarray(scores)-mn)/(mx-mn+1e-8)


def calibrate_fusion(k_val, r_val, y_val=None, alpha_grid=None, percentile=95):
    if alpha_grid is None: alpha_grid=[0.2,0.3,0.4,0.5,0.6,0.7,0.8]
    best={'alpha':0.5,'threshold':None,'f1':-1,'auroc':None}
    for a in alpha_grid:
        s = a*k_val + (1-a)*r_val
        if y_val is not None and len(np.unique(y_val))>1:
            thresholds = np.quantile(s, np.linspace(0.70,0.995,80))
            for t in thresholds:
                f1 = f1_score(y_val, (s>=t).astype(int), zero_division=0)
                if f1 > best['f1']:
                    best.update(alpha=float(a), threshold=float(t), f1=float(f1))
        else:
            t = np.percentile(s, percentile)
            best.update(alpha=float(a), threshold=float(t), f1=None)
            break
    if y_val is not None and len(np.unique(y_val))>1:
        s = best['alpha']*k_val + (1-best['alpha'])*r_val
        try: best['auroc']=float(roc_auc_score(y_val, s))
        except Exception: best['auroc']=None
    return best
