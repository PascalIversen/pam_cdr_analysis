# Reproducing and re-evaluating PAM-CDR

Analysis code for the correspondence

> **On the Evaluation Methodology of "PAM-CDR: Property-Aware Multi-Modal Drug
> Representation Learning for Accurate Cancer Drug Response Prediction"**
> Pascal Iversen, Katharina Baum. IEEE Journal of Biomedical and Health Informatics.

on Li Y, Liu C, Cui H, Ma J,
[doi:10.1109/JBHI.2026.3658090](https://doi.org/10.1109/JBHI.2026.3658090).

Scope: the article as published in January 2026 and the code and data released with it.
Re-processed data the authors released on 2 August 2026 is out of scope and not analysed.

## Reproduce every reported number

```sh
pip install numpy pandas scikit-learn
python analysis/reproduce_manuscript.py
```

- No GPU, no retraining. PAM-CDR's results come from the saved predictions in `predictions/`.
- Prints the published value beside each recomputed one, so disagreements are visible.
- 60 values: label degeneracy, split composition, Tables I and II with per-entry standard
  deviations, the null distribution and its power, and the restriction to the 90
  non-constant drugs.
- Seed 42 reproduces the authors' partition. All values are means over five re-drawn splits.

## What had to be repaired to run the released model

Two defects are fatal:

- `GCNEncoder` is built with `out_dim=75`, but the `Drug_CrossAttention` consuming it
  declares `dim1=72` (`model_0529.py`, adjacent lines).
- `forward` returns four values; the training loop unpacks three (`model_0529.py` against
  `main_0529.py`).

Two further mismatches:

- the gene-length vector for TPM normalisation is built for the expression matrix and
  reused for copy number, which has a different gene count.
- `collator_CDR` is imported but absent from the release. It is never called, so a
  placeholder suffices.

All four are already applied in the tracked files, so this repository runs as it stands.
Also needed:

- the omics matrices are not in the release; `build_data.py` rebuilds them.
- the SciBERT and KV-PLM checkpoints must be obtained separately.
- the article specifies 2,000 epochs where the released script defaults to 100, the value
  used here with early stopping on validation AUC.

## Layout

- `analysis/reproduce_manuscript.py` recomputes every reported number
- `analysis/run_random.py`, `analysis/run_lco_pub.py` PAM-CDR over five seeds
- `analysis/patch_published.py` derives those runners from the training scripts
- `predictions/preds_pub_*.npz` saved test predictions, ten runs
- `model_0529.py`, `main_0529.py` the released model and training script, repaired
- `main_lco.py` our leave-cell-line-out variant; the authors released none
- `build_data.py` rebuilds the omics matrices from GDSC
- `cell_data/`, `drug_process/` the released labels, SMILES and drug graphs
- `baselines.py` first-submission script, single split, no grouped metrics, superseded by
  `analysis/reproduce_manuscript.py`
- `plot_sensitivity.py` the figure

## Data

- `cell_data/sensitivity_12571.csv` and `cell_data/resistant_7809.csv` are the authors'
  released labels, unmodified: 20,380 rows, 263 drugs, 254 cell lines.
- 463 (cell line, drug) keys appear in more than one row, 277 of them with contradictory
  labels.
- The drug index in `predictions/` runs over the 311 rows of
  `drug_process/drugandsmile.csv`, not the 263 labelled drugs.
- Omics are not redistributed. `build_data.py` rebuilds them from the GDSC1 deposit used
  by DrEval, [zenodo.org/records/17611663](https://zenodo.org/records/17611663). Place
  `gene_expression.csv` and `copy_number_variation_gistic.csv` under `cell_data/GDSC/`.

## Citing

Please cite the correspondence. For the evaluation protocols and baselines see also
[DrEval](https://doi.org/10.1038/s41467-026-72903-w), of which the authors of this
correspondence are co-authors.
