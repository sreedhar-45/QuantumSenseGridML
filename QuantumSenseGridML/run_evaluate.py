import sys, json, pickle
from pathlib import Path
import numpy as np
import torch
sys.path.append(str(Path(__file__).resolve().parent))
from src.utils import load_config, set_seed, get_device, save_json, ensure_dirs
from src.models import STGNNReconstructionModel, VQCInspiredAutoencoder
from src.training import extract_embeddings
from src.quantum_anomaly import reconstruction_scores, minmax_transform
from src.evaluation import compute_metrics, detection_delay
from src.visualization import plot_scores, plot_roc_pr, plot_confusion
from src.baselines import fit_score_baselines
from run_train import prepare_data


def main():
    cfg=load_config('configs/default.yaml'); set_seed(cfg['random_seed']); device=get_device(); ensure_dirs('results','figures')
    xtr, xva_normal, xva_eval, yva, xte, yte, adj_norm = prepare_data(cfg)
    meta=json.load(open('saved_models/metadata.json'))
    model=STGNNReconstructionModel(xte.shape[-1], cfg['hidden_dim'], cfg['embedding_dim'], cfg['dropout']).to(device)
    model.load_state_dict(torch.load('saved_models/stgnn_encoder.pt', map_location=device))
    ae=VQCInspiredAutoencoder(cfg['embedding_dim'], cfg['latent_dim'], cfg['hidden_dim']).to(device)
    ae.load_state_dict(torch.load('saved_models/vqc_autoencoder.pt', map_location=device))
    kernel=pickle.load(open('saved_models/kernel_scorer.pkl','rb'))
    emb=extract_embeddings(model,xte,adj_norm,device)
    flat=emb.reshape(-1,emb.shape[-1])
    k=kernel.score(flat).reshape(emb.shape[:2]).mean(1)
    r=reconstruction_scores(ae,flat,device).reshape(emb.shape[:2]).mean(1)
    k=minmax_transform(k,*meta['kernel_minmax']); r=minmax_transform(r,*meta['recon_minmax'])
    alpha=meta['calibration']['alpha']; threshold=meta['calibration']['threshold']
    scores=alpha*k+(1-alpha)*r
    metrics=compute_metrics(yte,scores,threshold)
    pred=(scores>=threshold).astype(int); metrics['detection_delay_windows']=detection_delay(yte,pred)
    save_json(metrics,'results/proposed_metrics.json')
    plot_scores(scores,yte,threshold,'figures/anomaly_scores.png'); plot_roc_pr(yte,scores); plot_confusion(yte,pred)
    # classical baselines
    baseline_scores=fit_score_baselines(xtr,xte,cfg['random_seed']); base_metrics={}
    for name,sc in baseline_scores.items():
        th=np.percentile(sc,95); base_metrics[name]=compute_metrics(yte,sc,th)
    save_json(base_metrics,'results/baseline_metrics.json')
    print('Proposed metrics:', metrics)
    print('Baseline metrics:', base_metrics)

if __name__=='__main__': main()
