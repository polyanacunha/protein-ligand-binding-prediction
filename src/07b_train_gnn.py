import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, pandas as pd, pickle, torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data, DataLoader
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr

df = pd.read_csv("davis.csv")
graphs = pickle.load(open("graph_cache.pkl","rb"))   # fármacos (grafo)
prot   = pickle.load(open("esm_cache.pkl","rb"))      # proteínas (ESM), da Fase 3a

# monta uma lista de "amostras" PyG: cada uma tem o grafo do fármaco + embedding da proteína + alvo
def make_data(row):
    x_np, ei_np = graphs[row.smiles]
    return Data(
        x=torch.tensor(x_np),
        edge_index=torch.tensor(ei_np),
        prot=torch.tensor(prot[row.sequence]).unsqueeze(0),   # 1 x 480
        y=torch.tensor([row.pKd], dtype=torch.float32)
    )

dataset = [make_data(r) for _, r in df.iterrows()]
tr, te = train_test_split(dataset, test_size=0.2, random_state=42)
tr_loader = DataLoader(tr, batch_size=128, shuffle=True)
te_loader = DataLoader(te, batch_size=256)

# ---- a rede: GNN no fármaco + junta com ESM da proteína ----
class GraphDTA(nn.Module):
    def __init__(self, n_atom_feat=13, prot_dim=480):
        super().__init__()
        self.g1 = GCNConv(n_atom_feat, 128)
        self.g2 = GCNConv(128, 128)
        self.head = nn.Sequential(
            nn.Linear(128 + prot_dim, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )
    def forward(self, d):
        h = torch.relu(self.g1(d.x, d.edge_index))
        h = torch.relu(self.g2(h, d.edge_index))
        h = global_mean_pool(h, d.batch)          # 1 vetor por molécula
        h = torch.cat([h, d.prot], dim=1)         # junta fármaco + proteína
        return self.head(h).squeeze(-1)

model = GraphDTA()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for epoca in range(200):
    model.train()
    for batch in tr_loader:
        opt.zero_grad()
        pred = model(batch)
        loss = loss_fn(pred, batch.y)
        loss.backward()
        opt.step()
    if (epoca+1) % 10 == 0:
        print(f"época {epoca+1} -> loss treino {loss.item():.4f}")

# avaliar
model.eval()
preds, trues = [], []
with torch.no_grad():
    for batch in te_loader:
        preds += model(batch).tolist()
        trues += batch.y.tolist()
preds, trues = np.array(preds), np.array(trues)
rmse = float(np.sqrt(np.mean((preds-trues)**2)))
print("\nGNN + ESM -> RMSE:", round(rmse,3), "| Pearson:", round(pearsonr(preds,trues)[0],3))