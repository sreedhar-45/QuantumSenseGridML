import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalEncoder(nn.Module):
    def __init__(self, in_features=1, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.conv = nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        # x [B,N,L,F]
        b,n,l,f = x.shape
        z = x.reshape(b*n, l, f).transpose(1,2)   # [B*N,F,L]
        z = F.relu(self.conv(z)).transpose(1,2)   # [B*N,L,H]
        z,_ = self.gru(z)
        z = self.drop(z[:,-1,:])                  # [B*N,H]
        return z.reshape(b,n,-1)

class GraphConv(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__(); self.lin=nn.Linear(in_dim,out_dim); self.drop=nn.Dropout(dropout)
    def forward(self, h, adj_norm):
        # h [B,N,F], adj [N,N]
        agg = torch.einsum('ij,bjf->bif', adj_norm, h)
        return self.drop(F.relu(self.lin(agg)))

class STGNNEncoder(nn.Module):
    def __init__(self, in_features=1, hidden_dim=64, embedding_dim=64, dropout=0.2):
        super().__init__()
        self.temporal = TemporalEncoder(in_features, hidden_dim, dropout)
        self.gcn1 = GraphConv(hidden_dim, hidden_dim, dropout)
        self.gcn2 = GraphConv(hidden_dim, embedding_dim, dropout)
    def forward(self, x, adj_norm):
        h = self.temporal(x)
        h = self.gcn1(h, adj_norm)
        h = self.gcn2(h, adj_norm)
        return h

class STGNNReconstructionModel(nn.Module):
    def __init__(self, in_features=1, hidden_dim=64, embedding_dim=64, dropout=0.2):
        super().__init__()
        self.encoder = STGNNEncoder(in_features, hidden_dim, embedding_dim, dropout)
        self.head = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, in_features))
    def forward(self, x, adj_norm):
        emb = self.encoder(x, adj_norm)
        rec = self.head(emb) # reconstruct window mean features [B,N,F]
        return rec, emb

class VQCInspiredAutoencoder(nn.Module):
    def __init__(self, embedding_dim=64, latent_dim=16, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim), nn.Tanh())
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, embedding_dim))
    def forward(self, h):
        z = self.encoder(h); return self.decoder(z)
