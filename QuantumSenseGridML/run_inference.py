import sys, json, pickle
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1)
sys.path.append(str(Path(__file__).resolve().parent))
from src.utils import load_config, get_device
from src.models import STGNNReconstructionModel, VQCInspiredAutoencoder
from src.training import extract_embeddings
from src.quantum_anomaly import reconstruction_scores, minmax_transform


def load_pipeline():
    cfg=load_config('configs/default.yaml'); device=get_device(); meta=json.load(open('saved_models/metadata.json'))
    adj=np.load('saved_models/adj_norm.npy')
    input_shape=meta['input_shape']
    model=STGNNReconstructionModel(input_shape[-1], cfg['hidden_dim'], cfg['embedding_dim'], cfg['dropout']).to(device)
    model.load_state_dict(torch.load('saved_models/stgnn_encoder.pt', map_location=device)); model.eval()
    ae=VQCInspiredAutoencoder(cfg['embedding_dim'], cfg['latent_dim'], cfg['hidden_dim']).to(device)
    ae.load_state_dict(torch.load('saved_models/vqc_autoencoder.pt', map_location=device)); ae.eval()
    kernel=pickle.load(open('saved_models/kernel_scorer.pkl','rb'))
    return cfg,meta,adj,model,ae,kernel,device


def infer(window_batch):
    # window_batch shape: [B,N,L,F]
    cfg,meta,adj,model,ae,kernel,device=load_pipeline()
    emb=extract_embeddings(model,window_batch.astype(np.float32),adj,device)
    flat=emb.reshape(-1,emb.shape[-1])
    k=kernel.score(flat).reshape(emb.shape[:2])
    r=reconstruction_scores(ae,flat,device).reshape(emb.shape[:2])
    kn=minmax_transform(k,*meta['kernel_minmax']); rn=minmax_transform(r,*meta['recon_minmax'])
    alpha=meta['calibration']['alpha']; node_scores=alpha*kn+(1-alpha)*rn
    global_scores=node_scores.mean(1); alerts=(global_scores>=meta['calibration']['threshold']).astype(int)
    return {'global_scores':global_scores.tolist(),'node_scores':node_scores.tolist(),'alerts':alerts.tolist()}

if __name__=='__main__':
    cfg,meta,_,_,_,_,_=load_pipeline(); shape=[1]+meta['input_shape']; dummy=np.random.normal(size=shape).astype(np.float32)
    print(infer(dummy))
