import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from .models import STGNNReconstructionModel, VQCInspiredAutoencoder


def window_target(x):
    # reconstruct per-node window mean [B,N,F]
    return x.mean(dim=2)


def train_stgnn(x_train, x_val, adj_norm, cfg, device):
    in_features = x_train.shape[-1]
    model = STGNNReconstructionModel(in_features, cfg['hidden_dim'], cfg['embedding_dim'], cfg['dropout']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    adj = torch.tensor(adj_norm, dtype=torch.float32, device=device)
    train_loader = DataLoader(TensorDataset(torch.tensor(x_train, dtype=torch.float32)), batch_size=cfg['batch_size'], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(x_val, dtype=torch.float32)), batch_size=cfg['batch_size'], shuffle=False)
    best_loss = float('inf'); best_state = None; patience=8; wait=0
    tr_hist=[]; va_hist=[]
    for ep in range(cfg['encoder_epochs']):
        model.train(); losses=[]
        for (xb,) in train_loader:
            xb=xb.to(device); opt.zero_grad(); rec,_=model(xb,adj); loss=F.mse_loss(rec, window_target(xb)); loss.backward(); opt.step(); losses.append(loss.item())
        model.eval(); vloss=[]
        with torch.no_grad():
            for (xb,) in val_loader:
                xb=xb.to(device); rec,_=model(xb,adj); vloss.append(F.mse_loss(rec, window_target(xb)).item())
        tr_hist.append(float(np.mean(losses))); va=float(np.mean(vloss)); va_hist.append(va)
        if va < best_loss: best_loss=va; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; wait=0
        else: wait += 1
        if wait>=patience: break
    if best_state: model.load_state_dict(best_state)
    return model, tr_hist, va_hist


def extract_embeddings(model, x, adj_norm, device, batch_size=256):
    model.eval(); adj=torch.tensor(adj_norm,dtype=torch.float32,device=device); outs=[]
    loader=DataLoader(TensorDataset(torch.tensor(x,dtype=torch.float32)), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in loader:
            xb=xb.to(device); _,emb=model(xb,adj); outs.append(emb.cpu().numpy())
    return np.concatenate(outs,axis=0).astype(np.float32) # [W,N,E]


def train_vqc_autoencoder(normal_embeddings, val_embeddings, cfg, device):
    ae = VQCInspiredAutoencoder(cfg['embedding_dim'], cfg['latent_dim'], cfg['hidden_dim']).to(device)
    opt=torch.optim.Adam(ae.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    xtr=torch.tensor(normal_embeddings.reshape(-1, normal_embeddings.shape[-1]), dtype=torch.float32)
    xva=torch.tensor(val_embeddings.reshape(-1, val_embeddings.shape[-1]), dtype=torch.float32)
    tr_loader=DataLoader(TensorDataset(xtr), batch_size=4096, shuffle=True)
    va_loader=DataLoader(TensorDataset(xva), batch_size=4096, shuffle=False)
    best=float('inf'); state=None; wait=0; tr_hist=[]; va_hist=[]
    for ep in range(cfg['ae_epochs']):
        ae.train(); losses=[]
        for (xb,) in tr_loader:
            xb=xb.to(device); opt.zero_grad(); rec=ae(xb); loss=F.mse_loss(rec, xb); loss.backward(); opt.step(); losses.append(loss.item())
        ae.eval(); vals=[]
        with torch.no_grad():
            for (xb,) in va_loader:
                xb=xb.to(device); vals.append(F.mse_loss(ae(xb), xb).item())
        tr_hist.append(float(np.mean(losses))); va=float(np.mean(vals)); va_hist.append(va)
        if va<best: best=va; state={k:v.detach().cpu().clone() for k,v in ae.state_dict().items()}; wait=0
        else: wait+=1
        if wait>=8: break
    if state: ae.load_state_dict(state)
    return ae, tr_hist, va_hist
