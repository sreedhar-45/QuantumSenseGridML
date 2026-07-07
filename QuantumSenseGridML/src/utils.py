import os, random, json, yaml
from pathlib import Path
import numpy as np
import torch


def set_seed(seed: int = 42):
    # Limit CPU threads to avoid excessive overhead on small graph batches.
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def load_config(path='configs/default.yaml'):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def ensure_dirs(*dirs):
    for d in dirs: Path(d).mkdir(parents=True, exist_ok=True)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f: json.dump(obj, f, indent=2)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
