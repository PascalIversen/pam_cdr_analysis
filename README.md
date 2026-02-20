# PAM-CDR Reproducibility

Reproduction and baseline evaluation of **PAM-CDR** (Prompt-Augmented Multimodal Cancer Drug Response prediction).

We show that simple identity-only baselines (no molecular features whatsoever) match or exceed the 298M-parameter PAM-CDR model, and that the task as formulated is ill-defined: over 60% of drugs have constant labels across all cell lines.

## Changes to the original code

The [original PAM-CDR repository](https://github.com/catly/PAM-CDR) does not run as provided. The following issues had to be fixed:

**Missing data and dependencies:**
- No omics data files (`rna.npy`, `cnv.npy`) or index lists are provided. We wrote `build_data.py` to reconstruct them from GDSC source data and the paper's label CSVs.
- `collator_CDR.py` is imported but not included in the repository. It is never actually called, so we added a stub.
- No `drug_graphs.pt` file is provided. We reconstruct it in `build_data.py` using the paper's SMILES data, Morgan fingerprints, and SciBERT tokenization.

**Bugs in `model_0529.py`:**
- `from transformers import GraphormerModel` fails (unused import) — removed.
- `GCNEncoder` output dimension is set to 75, but the downstream `Graph_prompt_CrossEncoder` expects 72 (= `node_dim * 2`) — changed `out_dim` to 72.
- A single `lengths` tensor (sized for RNA, 17737 genes) is reused for CNV (20669 genes), causing a dimension mismatch — added a separate `lengths_cnv` tensor.
- Device is hardcoded to `cuda:0` in several places — replaced with dynamic device detection.

**Bugs in `main_0529.py`:**
- The model forward pass returns 4 values, but the training script only unpacks 3 — added the missing variable.
- `torch.load` for `drug_graphs.pt` uses `weights_only=True` by default in recent PyTorch, which fails on custom objects — set `weights_only=False`.

## Repository contents

| File | Description |
|---|---|
| `model_0529.py` | PAM-CDR model (patched to run) |
| `main_0529.py` | Train PAM-CDR with the original random 80/10/10 split |
| `main_lco.py` | Train PAM-CDR with a leave-cell-line-out split |
| `build_data.py` | Reconstruct all data files from GDSC downloads + paper CSVs |
| `baselines.py` | Identity-only baselines (drug-majority, logistic regression) |
| `plot_sensitivity.py` | Generate the drug sensitivity rate figure |
| `collator_CDR.py` | Stub required by model import |
| `cell_data/` | Paper's label CSVs (sensitivity/resistant) |
| `drug_process/` | Paper's drug feature processing code |

## Setup

### 1. Install dependencies

```bash
pip install torch numpy pandas scikit-learn rdkit-pypi transformers==4.44.0 matplotlib
```

### 2. Download GDSC data

Download `gene_expression.csv` and `copy_number_variation_gistic.csv` from the DrEval [Zenodo deposit](https://zenodo.org/records/17611663) (under GDSC1) and place in `cell_data/GDSC/`.

### 3. Download pretrained checkpoints

The model requires two pretrained checkpoints:

- **SciBERT**: download `allenai/scibert_scivocab_uncased` from HuggingFace and place in `all_checkpoints/bert_pretrained/allenai/scibert_scivocab_uncased/`
- **KV-PLM**: download `ckpt_KV_1.pt` from the [KV-PLM repository](https://github.com/thunlp/KV-PLM) and place in `all_checkpoints/kvplm_pretrained/ckpt_KV_1.pt`

### 4. Build data files

```bash
python build_data.py
```

This creates `data/rna.npy`, `data/cnv.npy`, `data/drug_graphs.pt`, index lists, and copies drug features to the root directory.

## Running

### Sensitivity figure

```bash
python plot_sensitivity.py
```

Produces `drug_sensitivity_rate.pdf` — shows that the vast majority of drugs are labelled 100% sensitive or 100% resistant across all cell lines, making drug identity alone highly predictive.

### Baselines

```bash
python baselines.py
```

Runs three identity-only baselines (no molecular features) under both the random split and a leave-cell-line-out split. Outputs results to `baseline_tables.tex`.

### PAM-CDR (random split)

```bash
python main_0529.py
```

### PAM-CDR (leave-cell-line-out)

```bash
python main_lco.py
```

Both scripts report overall AUC, AUPR, accuracy, and per-drug AUC at the end of training. A GPU is recommended.

