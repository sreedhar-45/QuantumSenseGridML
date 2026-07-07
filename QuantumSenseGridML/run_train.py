import os, sys
from pathlib import Path
import pickle
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from src.utils import load_config, set_seed, get_device, ensure_dirs, save_json
from src.data_loader import load_uci_ihepc, make_ieee118_synthetic
from src.preprocessing import clean_and_resample, split_dataframe, standardize_splits, create_feature_node_windows, create_node_windows_from_array, inject_window_anomalies
from src.graph_builder import build_correlation_graph, build_ieee118_like_graph, normalize_adjacency
from src.training import train_stgnn, extract_embeddings, train_vqc_autoencoder
from src.quantum_anomaly import RBFKernelScorer, reconstruction_scores, minmax_fit, minmax_transform, calibrate_fusion
from src.visualization import plot_losses


def prepare_data(cfg):
    if cfg.get('dataset','uci') == 'ieee118':
        x = make_ieee118_synthetic(seed=cfg['random_seed'])
        n = len(x); ntr=int(n*cfg['train_ratio']); nva=int(n*cfg['val_ratio'])
        tr, va, te = x[:ntr], x[ntr:ntr+nva], x[ntr+nva:]
        mu, sig = tr.reshape(-1,tr.shape[-1]).mean(0), tr.reshape(-1,tr.shape[-1]).std(0)+1e-8
        tr=(tr-mu)/sig; va=(va-mu)/sig; te=(te-mu)/sig
        xtr=create_node_windows_from_array(tr,cfg['window_size'],cfg['stride'])
        xva=create_node_windows_from_array(va,cfg['window_size'],cfg['stride'])
        xte=create_node_windows_from_array(te,cfg['window_size'],cfg['stride'])
        adj=build_ieee118_like_graph(x.shape[1])
    else:
        df = load_uci_ihepc(nrows=60000)
        df = clean_and_resample(df, cfg['resample_rule'])
        tr, va, te = split_dataframe(df, cfg['train_ratio'], cfg['val_ratio'])
        tr, va, te, scaler = standardize_splits(tr, va, te)
        xtr,_=create_feature_node_windows(tr,cfg['window_size'],cfg['stride'])
        xva,_=create_feature_node_windows(va,cfg['window_size'],cfg['stride'])
        xte,_=create_feature_node_windows(te,cfg['window_size'],cfg['stride'])
        adj=build_correlation_graph(tr)
    xva_eval, yva = inject_window_anomalies(xva, ratio=max(0.05,cfg['anomaly_ratio']/2), seed=cfg['random_seed']+1)
    xte_eval, yte = inject_window_anomalies(xte, ratio=cfg['anomaly_ratio'], seed=cfg['random_seed']+2)
    return xtr, xva, xva_eval, yva, xte_eval, yte, normalize_adjacency(adj)


def main():
    cfg = load_config('configs/default.yaml')
    set_seed(cfg['random_seed']); device=get_device()
    ensure_dirs('saved_models','results','figures')
    xtr, xva_normal, xva_eval, yva, xte, yte, adj_norm = prepare_data(cfg)
    model, st_tr, st_va = train_stgnn(xtr, xva_normal, adj_norm, cfg, device)
    plot_losses(st_tr, st_va, 'figures/stgnn_loss.png')
    emb_tr = extract_embeddings(model, xtr, adj_norm, device)
    emb_va_norm = extract_embeddings(model, xva_normal, adj_norm, device)
    emb_va = extract_embeddings(model, xva_eval, adj_norm, device)
    ae, ae_tr, ae_va = train_vqc_autoencoder(emb_tr, emb_va_norm, cfg, device)
    plot_losses(ae_tr, ae_va, 'figures/vqc_autoencoder_loss.png')
    flat_tr = emb_tr.reshape(-1, emb_tr.shape[-1])
    kernel = RBFKernelScorer(cfg['kmeans_prototypes'], random_state=cfg['random_seed']).fit(flat_tr)
    flat_va = emb_va.reshape(-1, emb_va.shape[-1])
    kv_node = kernel.score(flat_va).reshape(emb_va.shape[:2]).mean(1)
    rv_node = reconstruction_scores(ae, flat_va, device).reshape(emb_va.shape[:2]).mean(1)
    kmn,kmx=minmax_fit(kv_node); rmn,rmx=minmax_fit(rv_node)
    kv=minmax_transform(kv_node,kmn,kmx); rv=minmax_transform(rv_node,rmn,rmx)
    calib = calibrate_fusion(kv, rv, yva, cfg['alpha_grid'], cfg['threshold_percentile'])
    torch.save(model.state_dict(), 'saved_models/stgnn_encoder.pt')
    torch.save(ae.state_dict(), 'saved_models/vqc_autoencoder.pt')
    with open('saved_models/kernel_scorer.pkl','wb') as f: pickle.dump(kernel,f)
    np.save('saved_models/adj_norm.npy', adj_norm)
    metadata={'config':cfg,'calibration':calib,'kernel_minmax':[kmn,kmx],'recon_minmax':[rmn,rmx], 'input_shape':list(xtr.shape[1:])}
    save_json(metadata, 'saved_models/metadata.json')
    print('Training completed. Saved models in saved_models/.')
    print(metadata)

if __name__ == '__main__': main()
