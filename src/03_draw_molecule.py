import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

df = pd.read_csv("davis.csv")
mol = Chem.MolFromSmiles(df.smiles.iloc[0])
Draw.MolToFile(mol, "molecula.png", size=(350,350))
print("Imagem salva em molecula.png — abra o arquivo pra ver")