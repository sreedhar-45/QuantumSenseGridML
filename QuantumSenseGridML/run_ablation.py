import json, pickle, sys
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1)
sys.path.append(str(Path(__file__).resolve().parent))
from src.utils import load_config, get_device, save_json
from src.models import STGNNReconstructionModel, VQCInspiredAutoencoder
from src.training import extract_embeddings
from src.quantum_anomaly import reconstruction_scores, minmax_transform
from src.evaluation import compute_metrics
from src.visualization import plot_ablation
from run_train import prepare_data


def main():
    cfg=load_config('configs/default.yaml'); device=get_device()
    _,_,_,_,xte,yte,adj=prepare_data(cfg); meta=json.load(open('saved_models/metadata.json'))
    model=STGNNReconstructionModel(xte.shape[-1], cfg['hidden_dim'], cfg['embedding_dim'], cfg['dropout']).to(device)
    model.load_state_dict(torch.load('saved_models/stgnn_encoder.pt', map_location=device))
    ae=VQCInspiredAutoencoder(cfg['embedding_dim'], cfg['latent_dim'], cfg['hidden_dim']).to(device)
    ae.load_state_dict(torch.load('saved_models/vqc_autoencoder.pt', map_location=device))
    kernel=pickle.load(open('saved_models/kernel_scorer.pkl','rb'))
    emb=extract_embeddings(model,xte,adj,device); flat=emb.reshape(-1,emb.shape[-1])
    k=minmax_transform(kernel.score(flat).reshape(emb.shape[:2]).mean(1), *meta['kernel_minmax'])
    r=minmax_transform(reconstruction_scores(ae,flat,device).reshape(emb.shape[:2]).mean(1), *meta['recon_minmax'])
    alpha=meta['calibration']['alpha']; th=meta['calibration']['threshold']
    variants={'Full':alpha*k+(1-alpha)*r, 'Kernel Only':k, 'Recon Only':r, 'Equal Fusion':0.5*k+0.5*r}
    out={}; names=[]; f1=[]
    for n,s in variants.items():
        out[n]=compute_metrics(yte,s,th if n=='Full' else np.percentile(s,95)); names.append(n); f1.append(out[n]['f1'])
    save_json(out,'results/ablation_metrics.json'); plot_ablation(names,f1,'figures/ablation_f1.png')
    print(out)
if __name__=='__main__': main()
