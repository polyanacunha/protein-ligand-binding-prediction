import numpy as np, pandas as pd, torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr

# ---- mesma featurização das fases anteriores ----
df = pd.read_csv("davis.csv")
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
def fp(smi): return np.array(mfpgen.GetFingerprint(Chem.MolFromSmiles(smi)), dtype=np.float32)
AAS="ACDEFGHIKLMNPQRSTVWY"
def comp(seq): seq=seq.upper(); n=len(seq); return np.array([seq.count(a)/n for a in AAS],dtype=np.float32)
ud={s:fp(s) for s in df.smiles.unique()}; up={s:comp(s) for s in df.sequence.unique()}
X=np.array([np.concatenate([ud[s],up[q]]) for s,q in zip(df.smiles,df.sequence)],dtype=np.float32)
y=df.pKd.values.astype(np.float32)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42)

# ---- 1) virar tensores (o "tipo de dado" do PyTorch) ----
Xtr=torch.tensor(Xtr); ytr=torch.tensor(ytr).view(-1,1)
Xte=torch.tensor(Xte); yte=torch.tensor(yte).view(-1,1)

# ---- 2) definir a rede: 1044 entradas -> 256 -> 128 -> 1 saída ----
model = nn.Sequential(
    nn.Linear(1044, 256), nn.ReLU(),
    nn.Linear(256, 128),  nn.ReLU(),
    nn.Linear(128, 1)
)

# ---- 3) loss (erro) e optimizer (quem ajusta os pesos) ----
loss_fn   = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# ---- 4) o TREINO: o ciclo forward -> loss -> backward -> step ----
for epoca in range(100):
    model.train()
    pred = model(Xtr)              # forward: predição
    loss = loss_fn(pred, ytr)     # mede o erro
    optimizer.zero_grad()          # zera gradientes antigos
    loss.backward()                # backward: calcula os gradientes (backprop)
    optimizer.step()               # ajusta os pesos na direção que reduz o erro
    if (epoca+1) % 10 == 0:
        print(f"época {epoca+1:>3} -> loss treino = {loss.item():.4f}")

# ---- 5) avaliar no teste ----
model.eval()
with torch.no_grad():
    pte = model(Xte).numpy().ravel()
rmse = float(np.sqrt(np.mean((pte - yte.numpy().ravel())**2)))
print("\nRMSE teste:", round(rmse,3), "| Pearson:", round(pearsonr(pte, yte.numpy().ravel())[0],3))