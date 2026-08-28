# Reproducing and re-evaluating PAM-CDR

Analysis code for the correspondence

> **On the Evaluation Methodology of "PAM-CDR: Property-Aware Multi-Modal Drug
> Representation Learning for Accurate Cancer Drug Response Prediction"**
> Pascal Iversen, Katharina Baum. IEEE Journal of Biomedical and Health Informatics.

on Li Y, Liu C, Cui H, Ma J,
[doi:10.1109/JBHI.2026.3658090](https://doi.org/10.1109/JBHI.2026.3658090).

The correspondence assesses the article **as published in January 2026** and the code
and data released with it. Re-processed data the authors released on 2 August 2026 is
outside its scope and is not analysed here.

## Reproducing every number in the correspondence

```sh
pip install numpy pandas scikit-learn
python analysis/reproduce_manuscript.py
```

No GPU and no retraining. The script recomputes every value the correspondence states,
in the order the correspondence states them, and prints the published value next to each
one so a disagreement is visible without opening the paper. It covers:

| section | what is recomputed |
|---|---|
| II  | label degeneracy: 173 of 263 constant drugs, the 90% purity counts, the 53 drugs with a minority class above 10%, the 311 compounds and the 48 without labels, and the figure's 144/29 |
| III | split composition over five re-drawn splits: entity overlap, the 51% of test pairs carrying a label-constant drug, and the 3.52% that duplicate a training record |
| IV  | Tables I and II in full, all five metrics for all models, with per-entry standard deviations; the null distribution of the per-drug AUC and its power; the counts and sizes of contributing drugs; and the restriction to the 90 non-constant drugs |

PAM-CDR's own numbers come from the saved test predictions in `predictions/`, ten runs
of the patched model over five re-drawn splits under each protocol. Seed 42 reproduces
the authors' partition.

## What had to be changed to run the released model

The released code does not run as published. Two defects are fatal:

- `GCNEncoder` is constructed with `out_dim=75` while the `Drug_CrossAttention` that
  consumes its output is declared with `dim1=72` (`model_0529.py`, adjacent lines).
- the model's `forward` returns four values, while the training loop unpacks three
  (`model_0529.py` against `main_0529.py`).

Two further mismatches had to be repaired: the gene-length vector used for TPM
normalisation is built for the expression matrix and reused for copy number, which has a
different number of genes; and `collator_CDR`, imported by the model, is absent from the
release. It is never called, so a placeholder suffices.

All four repairs are already applied in the tracked `model_0529.py`, `main_0529.py`,
`main_lco.py` and `collator_CDR.py`, so this repository runs as it stands. Beyond the code, the release contains
no processed omics, so the RNA and copy-number matrices are rebuilt from GDSC source data
by `build_data.py`, and the SciBERT and KV-PLM checkpoints have to be obtained separately.

The article specifies 2,000 training epochs where the released script defaults to 100,
which is the value used here with early stopping on validation AUC.

## Layout

```
analysis/reproduce_manuscript.py   recompute every reported number
analysis/run_random.py             PAM-CDR, random 80/10/10 split, five seeds
analysis/run_lco_pub.py            PAM-CDR, leave-cell-line-out, five seeds
analysis/patch_published.py        derives the seeded runners from the training scripts
predictions/preds_pub_*.npz        saved test predictions, ten runs
cell_data/                         the released label files, unmodified
drug_process/                      the released SMILES and drug graphs
build_data.py                      rebuilds the omics matrices from GDSC
model_0529.py, main_0529.py        the released model and training script, repaired
main_lco.py                        our leave-cell-line-out variant; the authors released none
baselines.py                       the original single-split baseline script
plot_sensitivity.py                the figure
```

`baselines.py` is the first-submission script and evaluates a single split without
grouped metrics. `analysis/reproduce_manuscript.py` supersedes it and is the script the
published numbers come from.

## Data

`cell_data/sensitivity_12571.csv` and `cell_data/resistant_7809.csv` are the authors'
released label files, unmodified: 20,380 rows over 263 drugs and 254 cell lines. Note
that 463 (cell line, drug) keys appear in more than one row, 277 of them with
contradictory labels.

The omics matrices are not redistributed here. `build_data.py` reconstructs them from the
GDSC1 deposit used by DrEval, [zenodo.org/records/17611663](https://zenodo.org/records/17611663);
place `gene_expression.csv` and `copy_number_variation_gistic.csv` under
`cell_data/GDSC/`.

## Citing

Please cite the correspondence. If you use the evaluation protocols or baselines, see
also [DrEval](https://doi.org/10.1038/s41467-026-72903-w), of which the authors of this
correspondence are co-authors.
