import pandas as pd

df = pd.read_csv("davis.csv")

print("Fármacos únicos:", df.drug_id.nunique())
print("Proteínas únicas:", df.protein_id.nunique())
print("Faixa de pKd:", round(df.pKd.min(),2), "a", round(df.pKd.max(),2))
print(df.describe())