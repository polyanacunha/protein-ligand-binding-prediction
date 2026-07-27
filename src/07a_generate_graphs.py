import numpy as np, pandas as pd, pickle
from rdkit import Chem

df = pd.read_csv("davis.csv")

ATOMS = ['C','N','O','S','F','Cl','Br','I','P','other']
def atom_features(atom):
    sym = atom.GetSymbol()
    onehot = [1 if sym==a else 0 for a in ATOMS[:-1]] + [1 if sym not in ATOMS[:-1] else 0]
    return np.array(onehot + [atom.GetDegree(), atom.GetTotalNumHs(),
                              int(atom.GetIsAromatic())], dtype=np.float32)

def smiles_to_graph(smi):
    mol = Chem.MolFromSmiles(smi)
    x = np.stack([atom_features(a) for a in mol.GetAtoms()])
    edges = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges += [[i,j],[j,i]]
    edge_index = np.array(edges, dtype=np.int64).T
    return x, edge_index

graphs = {s: smiles_to_graph(s) for s in df.smiles.unique()}
pickle.dump(graphs, open("graph_cache.pkl","wb"))
print(f"Grafos de {len(graphs)} fármacos salvos em graph_cache.pkl")