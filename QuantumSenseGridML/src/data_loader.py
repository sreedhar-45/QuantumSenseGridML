from pathlib import Path
import zipfile, requests
import numpy as np
import pandas as pd

UCI_URL = 'https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip'


def download_uci_ihepc(data_dir='data/raw'):
    data_dir = Path(data_dir); data_dir.mkdir(parents=True, exist_ok=True)
    txt = data_dir / 'household_power_consumption.txt'
    if txt.exists(): return txt
    zpath = data_dir / 'uci_ihepc.zip'
    print('Downloading UCI IHEPC dataset...')
    r = requests.get(UCI_URL, timeout=30); r.raise_for_status()
    zpath.write_bytes(r.content)
    with zipfile.ZipFile(zpath, 'r') as zf: zf.extractall(data_dir)
    return txt


def load_uci_ihepc(data_dir='data/raw', nrows=None, allow_synthetic=True):
    try:
        path = download_uci_ihepc(data_dir)
        df = pd.read_csv(path, sep=';', na_values='?', nrows=nrows, low_memory=False)
        dt = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True, errors='coerce')
        df = df.drop(columns=['Date','Time'])
        df.index = dt
        df = df[~df.index.isna()].sort_index()
        for c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
        return df
    except Exception as e:
        if not allow_synthetic: raise
        print(f'Could not download/load UCI dataset ({e}). Using synthetic smart-grid data.')
        return generate_synthetic_smart_grid()


def generate_synthetic_smart_grid(n_steps=8000, n_features=7, seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.date_range('2022-01-01', periods=n_steps, freq='15min')
    t = np.arange(n_steps)
    daily = np.sin(2*np.pi*t/96); weekly = np.sin(2*np.pi*t/(96*7))
    base = 2.0 + 0.8*daily + 0.3*weekly + 0.15*rng.normal(size=n_steps)
    data = {
        'Global_active_power': base + 0.05*rng.normal(size=n_steps),
        'Global_reactive_power': 0.25 + 0.08*daily + 0.03*rng.normal(size=n_steps),
        'Voltage': 240 + 3*np.sin(2*np.pi*t/96 + 0.4) + rng.normal(size=n_steps),
        'Global_intensity': 8 + 2.5*daily + 0.4*rng.normal(size=n_steps),
        'Sub_metering_1': np.maximum(0, 1.1 + 0.9*daily + 0.4*rng.normal(size=n_steps)),
        'Sub_metering_2': np.maximum(0, 0.9 + 0.5*weekly + 0.3*rng.normal(size=n_steps)),
        'Sub_metering_3': np.maximum(0, 3.0 + 0.6*daily + 0.5*rng.normal(size=n_steps)),
    }
    return pd.DataFrame(data, index=idx)


def make_ieee118_synthetic(n_steps=5000, n_buses=118, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)
    daily = np.sin(2*np.pi*t/96)
    x = np.zeros((n_steps, n_buses, 4), dtype=np.float32)
    for b in range(n_buses):
        phase = rng.uniform(0, 2*np.pi); scale = rng.uniform(0.8, 1.2)
        x[:, b, 0] = 1.0 + 0.03*np.sin(2*np.pi*t/96 + phase) + 0.01*rng.normal(size=n_steps) # Vm
        x[:, b, 1] = 0.05*np.sin(2*np.pi*t/96 + phase) + 0.01*rng.normal(size=n_steps) # Va
        x[:, b, 2] = scale*(1.5 + 0.4*daily) + 0.05*rng.normal(size=n_steps) # Pd
        x[:, b, 3] = scale*(0.4 + 0.1*daily) + 0.02*rng.normal(size=n_steps) # Qd
    return x
