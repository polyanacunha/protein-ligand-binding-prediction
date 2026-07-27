import torch, esm
device = torch.device("cpu")
esm_model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
esm_model = esm_model.to(device).eval()
bc = alphabet.get_batch_converter()

seq = "MKTAYIAKQR"  # proteína curta de teste
_, _, toks = bc([("p", seq)])
with torch.no_grad():
    out = esm_model(toks, repr_layers=[12])
print("ESM funcionou! shape:", out["representations"][12].shape)