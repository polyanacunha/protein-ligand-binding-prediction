import urllib.request, json, pickle
import numpy as np, pandas as pd

base = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/davis/"

# fármacos (SMILES) e proteínas (sequência)
ligands  = json.loads(urllib.request.urlopen(base+"ligands_can.txt").read().decode())
proteins = json.loads(urllib.request.urlopen(base+"proteins.txt").read().decode())

# matriz de afinidade Y (Kd em nM): 68 fármacos x 442 proteínas
Y = np.asarray(pickle.load(urllib.request.urlopen(base+"Y"), encoding="latin1"), dtype=float)
print("Matriz Y (fármacos x proteínas):", Y.shape)

drug_ids = list(ligands.keys())
prot_ids = list(proteins.keys())

rows = []
for i, d in enumerate(drug_ids):
    for j, p in enumerate(prot_ids):
        if not np.isnan(Y[i, j]):
            rows.append((d, ligands[d], p, proteins[p], Y[i, j]))
df = pd.DataFrame(rows, columns=["drug_id","smiles","protein_id","sequence","Kd"])
df["pKd"] = -np.log10(df["Kd"]/1e9)

df.to_csv("davis.csv", index=False)   # salva pra próxima etapa reusar
print("Pares medidos:", len(df))
print(df.head())