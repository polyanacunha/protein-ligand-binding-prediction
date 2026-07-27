
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # evita o crash do MPS no Apple Silicon
import numpy as np, pandas as pd, torch, esm
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr
import xgboost as xgb

df = pd.read_csv("davis.csv")

# ---- FÁRMACO: Morgan fingerprint (igual antes) ----
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
def fp(smi): return np.array(mfpgen.GetFingerprint(Chem.MolFromSmiles(smi)), dtype=np.float32)
ud = {s: fp(s) for s in df.smiles.unique()}

# ---- PROTEÍNA: embedding ESM (o conceito novo) ----
# modelo pequeno (~150MB), roda em CPU. Baixa sozinho na 1a vez.

device = torch.device("cpu")   # força CPU, evita o bug do MPS no M3
esm_model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
esm_model = esm_model.to(device).eval()
batch_converter = alphabet.get_batch_converter()
LAYER = 12

def esm_embed(seq):
    seq = seq[:1022]
    _, _, toks = batch_converter([("p", seq)])
    toks = toks.to(device)                      # tokens na CPU também
    with torch.no_grad():
        out = esm_model(toks, repr_layers=[LAYER])
    rep = out["representations"][LAYER][0, 1:len(seq)+1]
    return rep.mean(0).cpu().numpy().astype(np.float32)

# calcula 1 vez por proteína única (442) e guarda em cache
print("Gerando embeddings ESM das proteínas (pode levar alguns minutos)...")
uniq = df.sequence.unique()
up = {}
for i, s in enumerate(uniq):
    up[s] = esm_embed(s)
    if (i+1) % 50 == 0: print(f"  {i+1}/{len(uniq)} proteínas")

# ---- montar X (fingerprint + embedding ESM) e treinar ----
X = np.array([np.concatenate([ud[s], up[q]]) for s, q in zip(df.smiles, df.sequence)])
y = df.pKd.values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.1, n_jobs=4)
model.fit(Xtr, ytr)
pte = model.predict(Xte)
rmse = float(np.sqrt(np.mean((pte-yte)**2)))
print("\nCom ESM -> RMSE teste:", round(rmse,3), "| Pearson:", round(pearsonr(pte,yte)[0],3))
print("Compare com o baseline da Fase 1 (RMSE 0.55): o ESM deve melhorar.")