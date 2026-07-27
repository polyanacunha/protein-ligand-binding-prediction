# Drug–Target Affinity Prediction on the Davis Benchmark

Predicting drug–protein binding affinity (pKd) by comparing molecular and protein representations of increasing complexity — and measuring which ones actually help.

## Overview

Before a drug candidate reaches a lab bench, one question decides whether it is worth testing at all: how strongly does it bind to its target protein? Measuring that binding affinity experimentally is slow and expensive, so estimating it computationally is one of the highest-leverage problems in early drug discovery.

This project builds a supervised regression pipeline over the **Davis benchmark** — 30,056 measured drug–protein pairs covering 68 kinase inhibitors and 442 protein targets (379 unique sequences). Each pair has a dissociation constant *Kd*, converted to the log-scale target used throughout the drug–target affinity (DTA) literature:

```
pKd = -log10(Kd / 1e9)
```

The central question is not "can a model fit this data" but **which representation of the molecule and of the protein carries the most signal**. Every stage of the pipeline changes exactly one thing about how the data is represented, so the effect of each change is measurable in isolation.

## Approach

The pipeline is a sequence of experiments. Drug and protein are each encoded into a vector, the two are concatenated, and a regressor predicts pKd. The train/test split is fixed (80/20, `random_state=42`) across every experiment so the numbers are directly comparable.

**1 — Data loading and exploration.** The Davis affinity matrix, ligand SMILES and protein sequences are pulled from the DeepDTA reference repository and flattened into a tidy `drug × protein × pKd` table.

**2 — Baseline: classical cheminformatics features + gradient boosting.**
- *Drug*: Morgan fingerprint (ECFP4-style, radius 2, 1024 bits) via RDKit — a binary vector marking which circular substructures are present.
- *Protein*: amino-acid composition — a 20-dimensional vector of residue frequencies.
- *Model*: XGBoost regressor.

Amino-acid composition is deliberately a weak representation: it discards sequence order entirely, so two proteins with identical residue counts and completely different folds look the same. It is the control against which the next stage is measured.

**3 — Better protein representation: pretrained ESM-2 embeddings (transfer learning).** The protein side is replaced by a mean-pooled 480-dimensional embedding from ESM-2 (`esm2_t12_35M_UR50D`), a protein language model trained on tens of millions of sequences. Unlike composition, these embeddings encode sequence context and correlate with structural and functional properties. The drug side and the model are unchanged, so any gain is attributable to the protein representation alone.

**4 — Neural network (PyTorch).** A feed-forward MLP on the same baseline features, written explicitly around the forward → loss → backward → step loop. This stage exists to build the training-loop foundation needed for stage 5.

**5 — Graph neural network (PyTorch Geometric).** The final stage stops treating the molecule as a fixed fingerprint and models it as what it actually is — a graph. Atoms become nodes (element one-hot, degree, hydrogen count, aromaticity), bonds become edges. Two `GCNConv` layers with mean pooling produce a learned molecular vector, which is concatenated with the protein's ESM-2 embedding and passed to a regression head, trained end-to-end.

## Results

All metrics are on the held-out 20% test set (6,012 pairs). RMSE is in pKd units (lower is better); Pearson *r* and CI (concordance index — the fraction of pairs whose affinity ordering is predicted correctly) are higher-is-better.

| # | Drug representation | Protein representation | Model | RMSE ↓ | Pearson *r* ↑ | CI ↑ |
|---|---------------------|------------------------|-------|--------|---------------|------|
| — | *predict the mean* | — | *constant* | 0.869 | — | — |
| 1 | Morgan fingerprint (1024 bits) | Amino-acid composition (20-d) | XGBoost | 0.553 | 0.771 | 0.862 |
| 2 | Morgan fingerprint (1024 bits) | **ESM-2 embedding (480-d)** | XGBoost | **0.522** | **0.800** | — |
| 3 | **Molecular graph (GCN)** | ESM-2 embedding (480-d) | GNN (PyTorch Geometric) | 0.667 | 0.644 | — |

CI is computed by the baseline script; the ESM and GNN scripts currently report RMSE and Pearson only.

### The finding: model complexity did not pay off — representation quality did

The most sophisticated model in the pipeline is also the worst. That is worth stating plainly rather than hiding, because it is the most useful thing this project measured.

**Upgrading the protein representation worked.** Replacing amino-acid composition with ESM-2 embeddings cut RMSE from 0.553 to 0.522 and lifted Pearson *r* from 0.771 to 0.800 — with an identical drug representation, an identical model and an identical split. That gain is real and attributable: the pretrained language model contributes sequence context that residue frequencies throw away. This is transfer learning doing exactly what it should — a model trained on millions of protein sequences supplying knowledge that 30,000 affinity measurements could never produce on their own.

**Upgrading the model did not.** Swapping the fixed fingerprint for a graph learned end-to-end degraded RMSE to 0.667 — worse than the simple baseline. Several factors plausibly contribute:

- **Only 68 unique drugs.** The GNN has to learn molecular representations from scratch, and 68 distinct molecules is a very thin signal for that, no matter how many drug–protein pairs they appear in. The Morgan fingerprint does not need to learn anything — decades of cheminformatics are already encoded in it.
- **Gradient boosting suits this data shape.** With ~1,500 mostly sparse, largely independent tabular features and tens of thousands of rows, boosted trees are close to the ideal tool. Deep learning's advantage tends to appear with far more data, or where representations genuinely must be learned.
- **The GNN was trained without the tuning it would need to compete** — no learning-rate schedule, no early stopping on a validation split, no architecture search. A fairer comparison would require that work; the honest statement today is that the untuned GNN loses.

The practical takeaway generalizes beyond this dataset: **on small, tabular-shaped problems, a strong feature representation feeding a simple model routinely beats a complex model on weak features.** The instinct to reach for the most advanced architecture is often the wrong one, and the only way to know is to build both and measure them on the same split.

One note on interpretation: the Davis benchmark consists of kinase inhibitors, a target family where binding is dominated by conserved ATP-pocket chemistry. That is precisely the kind of structural regularity a pretrained protein language model can encode and a residue-frequency vector cannot — which makes the ESM-2 result a chemically coherent outcome, not merely a numerical one.

## Project Structure

```
.
├── src/
│   ├── 00_check_esm.py                   # Smoke test: verify fair-esm loads and runs
│   ├── 01_load_davis.py                  # Download Davis, build tidy table, write davis.csv
│   ├── 02_explore_data.py                # Dataset summary statistics
│   ├── 03_draw_molecule.py               # Render a ligand from SMILES (sanity check)
│   ├── 04_baseline_xgboost.py            # Stage 1: fingerprint + AA composition + XGBoost
│   ├── 05_neural_network.py              # Stage 4: PyTorch MLP on baseline features
│   ├── 06a_generate_esm_embeddings.py    # Stage 2a: ESM-2 embeddings → esm_cache.pkl
│   ├── 06b_train_with_esm.py             # Stage 2b: fingerprint + ESM-2 + XGBoost
│   ├── 06_esm_xgboost_single_file.py     # Original single-file version of 06a+06b (no cache)
│   ├── 07a_generate_graphs.py            # Stage 3a: SMILES → molecular graphs → graph_cache.pkl
│   └── 07b_train_gnn.py                  # Stage 3b: GCN on drug graph + ESM-2 protein → pKd
├── requirements.txt
├── .gitignore
└── README.md
```

> **Generated files are not versioned.** `davis.csv` (~27 MB), `esm_cache.pkl` (ESM-2 protein embeddings), `graph_cache.pkl` (molecular graphs) and `molecula.png` are all produced by the scripts and excluded via `.gitignore`. Run the pipeline in order and they are recreated.

## How to Run

Requires Python 3.10+. All scripts read and write paths relative to the current directory, so **run them from the repository root**.

```bash
# 1. Environment
python3 -m venv dta-env
source dta-env/bin/activate          # Windows: dta-env\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

`torch_geometric` may need a build matched to your PyTorch version — see the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) if `pip install` alone does not resolve it.

```bash
# 2. Data (writes davis.csv — run this first, everything else depends on it)
python src/01_load_davis.py
python src/02_explore_data.py
python src/03_draw_molecule.py

# 3. Baseline — fingerprint + amino-acid composition + XGBoost
python src/04_baseline_xgboost.py

# 4. ESM-2 protein embeddings (two steps, see note below)
python src/00_check_esm.py                    # optional: verify the ESM install
python src/06a_generate_esm_embeddings.py     # downloads the model on first run, minutes on CPU
python src/06b_train_with_esm.py

# 5. Neural network (training-loop study)
python src/05_neural_network.py

# 6. GNN — molecular graph + ESM-2 (requires esm_cache.pkl from step 4)
python src/07a_generate_graphs.py
python src/07b_train_gnn.py
```

**Why embedding generation and training are split into separate scripts.** On macOS (Apple Silicon), loading RDKit, PyTorch/ESM and XGBoost in the same process can trigger OpenMP runtime conflicts and MPS backend crashes. Splitting each stage into *generate features → cache to disk → train* avoids the conflict entirely, and has the useful side effect that the expensive ESM-2 forward pass runs once over the 379 unique sequences instead of on every training run. The scripts that touch PyTorch force CPU execution and set `KMP_DUPLICATE_LIB_OK` for the same reason.

Each XGBoost stage takes a few minutes; the GNN (200 epochs on CPU) is the longest step.

## Roadmap / Next Steps

None of the following is implemented yet — this is the intended direction of the project.

- **RAG layer for prediction explanations.** Retrieve relevant biomedical literature (PubMed / ChEMBL) for a given drug–target pair and generate a grounded, cited rationale alongside the numeric prediction, turning a bare pKd into evidence a chemist can evaluate.
- **Model serving.** A FastAPI service exposing a `/predict` endpoint that accepts a SMILES string and a protein sequence and returns a predicted affinity, containerized for reproducible deployment.
- **MLOps.** Experiment tracking (MLflow or Weights & Biases), versioned feature caches, and a CI pipeline that reruns the benchmark table on every change so regressions are caught automatically.
- **Stronger evaluation.** Cold-start splits (unseen drugs / unseen proteins), which are far harder and far more realistic than the random split used here, plus CI reported for every stage and confidence intervals over multiple seeds.
- **A fair rematch for the GNN.** Learning-rate scheduling, early stopping on a validation split, richer atom/bond features and attention-based pooling, to establish whether the architecture or the training budget was the limiting factor.

## Author

Built by Polyana Cunha — pharmacist transitioning into software and ML engineering, bringing a pharmacology background to the interpretation of molecular data.
