import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def clean_and_resample(df, rule='15min'):
    df = df.copy().sort_index()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.ffill().bfill()
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.resample(rule).mean().ffill().bfill()
    return df


def split_dataframe(df, train_ratio=0.70, val_ratio=0.15):
    n = len(df); n_train = int(n*train_ratio); n_val = int(n*val_ratio)
    return df.iloc[:n_train], df.iloc[n_train:n_train+n_val], df.iloc[n_train+n_val:]


def standardize_splits(train, val, test):
    scaler = StandardScaler()
    train_s = pd.DataFrame(scaler.fit_transform(train), index=train.index, columns=train.columns)
    val_s = pd.DataFrame(scaler.transform(val), index=val.index, columns=val.columns)
    test_s = pd.DataFrame(scaler.transform(test), index=test.index, columns=test.columns)
    return train_s, val_s, test_s, scaler


def create_feature_node_windows(df, window_size=60, stride=10):
    arr = df.values.astype(np.float32)
    windows, end_indices = [], []
    for start in range(0, len(arr)-window_size+1, stride):
        w = arr[start:start+window_size]          # [L, features]
        windows.append(w.T[..., None])            # [nodes=features, L, node_features=1]
        end_indices.append(df.index[start+window_size-1] if hasattr(df, 'index') else start+window_size-1)
    return np.stack(windows).astype(np.float32), np.array(end_indices)


def create_node_windows_from_array(x, window_size=60, stride=10):
    # x: [time, nodes, features]
    windows=[]
    for start in range(0, x.shape[0]-window_size+1, stride):
        windows.append(np.transpose(x[start:start+window_size], (1,0,2))) # [nodes,L,F]
    return np.stack(windows).astype(np.float32)


def inject_window_anomalies(windows, ratio=0.12, seed=42):
    rng = np.random.default_rng(seed)
    x = windows.copy(); y = np.zeros(len(x), dtype=np.int64)
    n_anom = max(1, int(len(x)*ratio))
    ids = rng.choice(len(x), size=n_anom, replace=False)
    for idx in ids:
        y[idx] = 1
        typ = rng.choice(['spike','drop','ramp','flatline','noise','fdi'])
        node = rng.integers(0, x.shape[1])
        if typ == 'spike':
            pos = rng.integers(0, x.shape[2]); x[idx,node,pos:,:] += rng.uniform(3,6)
        elif typ == 'drop':
            pos = rng.integers(0, x.shape[2]); x[idx,node,pos:,:] -= rng.uniform(3,5)
        elif typ == 'ramp':
            ramp = np.linspace(0, rng.uniform(3,6), x.shape[2])[:,None]; x[idx,node,:,:] += ramp
        elif typ == 'flatline':
            x[idx,node,:,:] = x[idx,node,0:1,:]
        elif typ == 'noise':
            x[idx,node,:,:] += rng.normal(0, 2.0, size=x[idx,node,:,:].shape)
        elif typ == 'fdi':
            nodes = rng.choice(x.shape[1], size=max(1, x.shape[1]//3), replace=False)
            x[idx,nodes,:,:] += rng.uniform(-2.5, 2.5)
    return x.astype(np.float32), y


def make_node_labels_from_window_labels(y, n_nodes):
    return np.repeat(y[:,None], n_nodes, axis=1).astype(np.int64)
