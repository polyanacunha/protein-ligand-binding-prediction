import pandas as pd, numpy as np, pickle
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr
import xgboost as xgb

df = pd.read_csv("davis.csv")
up = pickle.load(open("esm_cache.pkl","rb"))   # embeddings prontos

mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
def fp(smi): return np.array(mfpgen.GetFingerprint(Chem.MolFromSmiles(smi)), dtype=np.float32)
ud = {s: fp(s) for s in df.smiles.unique()}

X = np.array([np.concatenate([ud[s], up[q]]) for s,q in zip(df.smiles, df.sequence)])
y = df.pKd.values
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42)
model = xgb.XGBRegressor(n_estimators=400,max_depth=6,learning_rate=0.1,n_jobs=4)
model.fit(Xtr,ytr)
pte = model.predict(Xte)
print("Com ESM -> RMSE:", round(float(np.sqrt(np.mean((pte-yte)**2))),3),
      "| Pearson:", round(pearsonr(pte,yte)[0],3))