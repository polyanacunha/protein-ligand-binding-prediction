import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr
import xgboost as xgb

df = pd.read_csv("davis.csv")

# ---- Featurizar FÁRMACO: Morgan fingerprint (vetor de 1024 bits) ----
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
def smiles_to_fp(smi):
    mol = Chem.MolFromSmiles(smi)
    return np.array(mfpgen.GetFingerprint(mol), dtype=np.float32)

# precomputa por fármaco único (mais rápido que refazer em cada linha)
uniq_drug = {s: smiles_to_fp(s) for s in df.smiles.unique()}

# ---- Featurizar PROTEÍNA: composição de aminoácidos (vetor de 20) ----
AAS = "ACDEFGHIKLMNPQRSTVWY"
def seq_to_comp(seq):
    seq = seq.upper(); n = len(seq)
    return np.array([seq.count(a)/n for a in AAS], dtype=np.float32)
uniq_prot = {s: seq_to_comp(s) for s in df.sequence.unique()}

# ---- Montar X (fármaco + proteína) e y (pKd) ----
X = np.array([np.concatenate([uniq_drug[s], uniq_prot[q]])
              for s, q in zip(df.smiles, df.sequence)])
y = df.pKd.values
print("Formato de X:", X.shape, "| y:", y.shape)

# ---- Dividir em treino e teste ----
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

# ---- Treinar o modelo ----
model = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.1, n_jobs=4)
model.fit(Xtr, ytr)

# ---- Avaliar ----
def concordance_index(y_true, y_pred, block=512):
    """CI: fracao dos pares com afinidade diferente cuja ordem foi prevista certa
    (empate na predicao conta 0.5). Metrica padrao da literatura de DTA."""
    conc = 0.0; total = 0
    for start in range(0, len(y_true), block):
        end = min(start + block, len(y_true))
        dt = y_true[start:end, None] - y_true[None, :]   # diferenca real
        dp = y_pred[start:end, None] - y_pred[None, :]   # diferenca prevista
        mask = dt > 0                                     # so pares ordenaveis, 1x cada
        total += int(mask.sum())
        conc  += float(((dp > 0)[mask]).sum() + 0.5 * ((dp == 0)[mask]).sum())
    return conc / total

pred = model.predict(Xte)
rmse = np.sqrt(np.mean((pred - yte)**2))
r, _ = pearsonr(pred, yte)
ci = concordance_index(yte, pred)
print(f"RMSE no teste: {rmse:.3f}")
print(f"Correlacao de Pearson: {r:.3f}")
print(f"Concordance Index (CI): {ci:.3f}")

# baseline "burro" pra comparar: prever sempre a média
base_rmse = np.sqrt(np.mean((yte - ytr.mean())**2))
print(f"RMSE do chute da media: {base_rmse:.3f}")