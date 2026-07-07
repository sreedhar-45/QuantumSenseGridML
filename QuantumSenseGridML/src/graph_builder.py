import numpy as np
import networkx as nx


def normalize_adjacency(adj, add_self_loops=True):
    a = np.asarray(adj, dtype=np.float32)
    if add_self_loops: a = a + np.eye(a.shape[0], dtype=np.float32)
    deg = a.sum(axis=1)
    deg_inv_sqrt = np.power(np.maximum(deg, 1e-8), -0.5)
    d = np.diag(deg_inv_sqrt)
    return (d @ a @ d).astype(np.float32)


def build_correlation_graph(df, threshold=0.25):
    corr = np.abs(np.corrcoef(df.values.T))
    corr[np.isnan(corr)] = 0
    adj = (corr >= threshold).astype(np.float32)
    np.fill_diagonal(adj, 0)
    if adj.sum() == 0: adj = build_chain_graph(df.shape[1])
    return adj


def build_chain_graph(n_nodes):
    adj = np.zeros((n_nodes,n_nodes), dtype=np.float32)
    for i in range(n_nodes-1): adj[i,i+1] = adj[i+1,i] = 1
    return adj


def build_ieee118_like_graph(n_buses=118):
    # connected small-world surrogate when MATPOWER branch data are unavailable
    g = nx.connected_watts_strogatz_graph(n_buses, k=4, p=0.08, seed=42)
    return nx.to_numpy_array(g, dtype=np.float32)


def group_nodes(n_nodes, group_size=10):
    groups = {}
    for i in range(n_nodes): groups.setdefault(f'group_{i//group_size}', []).append(i)
    return groups
