import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch, esm, pandas as pd, numpy as np, pickle

df = pd.read_csv("davis.csv")
device = torch.device("cpu")
esm_model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
esm_model = esm_model.to(device).eval()
bc = alphabet.get_batch_converter()

def esm_embed(seq):
    seq = seq[:1022]
    _, _, toks = bc([("p", seq)])
    with torch.no_grad():
        out = esm_model(toks.to(device), repr_layers=[12])
    return out["representations"][12][0,1:len(seq)+1].mean(0).cpu().numpy().astype(np.float32)

up = {}
uniq = df.sequence.unique()
for i, s in enumerate(uniq):
    up[s] = esm_embed(s)
    if (i+1) % 25 == 0:
        pickle.dump(up, open("esm_cache.pkl","wb"))
        print(f"{i+1}/{len(uniq)} proteínas salvas")
pickle.dump(up, open("esm_cache.pkl","wb"))
print("Pronto! embeddings salvos em esm_cache.pkl")