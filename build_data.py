"""
Reconstruct PAM-CDR data/ directory from GDSC downloads + paper's CSV files.

Inputs required:
  cell_data/sensitivity_12571.csv
  cell_data/resistant_7809.csv
  cell_data/GDSC/gene_expression.csv
  cell_data/GDSC/copy_number_variation_gistic.csv
  cell_data/model_list_latest.csv  (Sanger Cell Model Passports)
  drug_process/drugandsmile.csv

Outputs:
  data/rna.npy                     (num_genes x num_cells) float
  data/cnv.npy                     (num_genes x num_cells) float
  data/sensitivity_index_list.npy  (N_sens x 3) int  [cell_idx, drug_idx, 1]
  data/resistant_index_list.npy    (N_res  x 3) int  [cell_idx, drug_idx, 0]
  data/drug_graphs.pt              list of Data objects with prompt_text, prompt_mask, drug_morgan
  drug_fea.npy                     (copied from drug_process/)
  dict.npy                         (copied from drug_process/)
  data/drugandsmile.csv            (copied — for reference)
  data/cell_order.csv              (SIDM, CVCL, cell_name — documents column ordering)
  data/drug_order.csv              (drug_idx, drug_name — documents drug ordering)

Usage:
    pip install pandas numpy rdkit-pypi transformers torch
    python build_data.py
"""

import os
import shutil
import numpy as np
import pandas as pd


from types import SimpleNamespace

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
OUTDIR = "data"
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs("save_model", exist_ok=True)


def main():
    # ══════════════════════════════════════════════════════════════════════════
    # 1. Build SIDM → CVCL mapping
    # ══════════════════════════════════════════════════════════════════════════
    print("=" * 70)
    print("1. Building SIDM → CVCL mapping")
    print("=" * 70)

    mapping = pd.read_csv("cell_data/model_list_latest.csv")
    mapping["CVCL"] = mapping["RRID"].str.extract(r"(CVCL_\w+)")
    sidm_to_cvcl = dict(zip(mapping["model_id"], mapping["CVCL"]))
    sidm_to_name = dict(zip(mapping["model_id"], mapping["model_name"]))

    # ══════════════════════════════════════════════════════════════════════════
    # 2. Load response data and determine cell/drug ordering
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("2. Loading response data, determining cell/drug ordering")
    print("=" * 70)

    sens = pd.read_csv("cell_data/sensitivity_12571.csv")
    res = pd.read_csv("cell_data/resistant_7809.csv")
    all_resp = pd.concat([sens, res], ignore_index=True)

    # Cell ordering: sorted unique SIDM IDs from response data
    cell_sidms = sorted(all_resp["cell_lines"].unique())
    cell_to_idx = {s: i for i, s in enumerate(cell_sidms)}
    n_cells = len(cell_sidms)
    print(f"  {n_cells} unique cell lines in response data")

    # Drug ordering: must match drugandsmile.csv (row order = index into drug_fea.npy)
    drug_df = pd.read_csv("drug_process/drugandsmile.csv")
    drug_names = drug_df["drug"].tolist()  # 311 drugs, ordered
    drug_to_idx = {d: i for i, d in enumerate(drug_names)}
    n_drugs = len(drug_names)
    print(f"  {n_drugs} drugs in drugandsmile.csv")

    # Verify all response drugs have a drug index
    resp_drugs = set(all_resp["drug"].unique())
    missing_drugs = resp_drugs - set(drug_to_idx.keys())
    assert len(missing_drugs) == 0, f"Drugs in response but not in drugandsmile: {missing_drugs}"
    print(f"  All {len(resp_drugs)} response drugs found in drug list ✓")

    # ══════════════════════════════════════════════════════════════════════════
    # 3. Build rna.npy from GDSC gene_expression.csv
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("3. Building rna.npy from GDSC gene_expression.csv")
    print("=" * 70)

    ge = pd.read_csv("cell_data/GDSC/gene_expression.csv")
    ge_cvcl_to_row = {row["cellosaurus_id"]: idx for idx, row in ge.iterrows()}
    gene_cols = [c for c in ge.columns if c not in ("cellosaurus_id", "cell_line_name")]
    n_genes_rna = len(gene_cols)
    print(f"  {len(ge)} cell lines, {n_genes_rna} genes in gene_expression.csv")

    # Map SIDM → CVCL → row in gene_expression
    rna_matrix = np.full((n_genes_rna, n_cells), np.nan, dtype=np.float64)
    matched_rna = 0
    missing_rna = []
    for sidm in cell_sidms:
        cidx = cell_to_idx[sidm]
        cvcl = sidm_to_cvcl.get(sidm)
        if cvcl is None:
            missing_rna.append((sidm, "no CVCL mapping"))
            continue
        ge_row = ge_cvcl_to_row.get(cvcl)
        if ge_row is None:
            missing_rna.append((sidm, f"CVCL={cvcl} not in GDSC"))
            continue
        rna_matrix[:, cidx] = ge.loc[ge_row, gene_cols].values.astype(float)
        matched_rna += 1

    print(f"  Matched: {matched_rna}/{n_cells}")
    if missing_rna:
        print(f"  Missing ({len(missing_rna)}):")
        for sidm, reason in missing_rna:
            name = sidm_to_name.get(sidm, "?")
            print(f"    {sidm} ({name}): {reason}")

    # Fill missing with column means (so they don't blow up normalization)
    col_means = np.nanmean(rna_matrix, axis=1, keepdims=True)
    nan_mask = np.isnan(rna_matrix)
    rna_matrix = np.where(nan_mask, col_means, rna_matrix)
    rna_matrix = np.nan_to_num(rna_matrix, nan=0.0)

    np.save(os.path.join(OUTDIR, "rna.npy"), rna_matrix)
    print(f"  Saved data/rna.npy: shape={rna_matrix.shape}")

    # ══════════════════════════════════════════════════════════════════════════
    # 4. Build cnv.npy from GDSC copy_number_variation_gistic.csv
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("4. Building cnv.npy from GDSC copy_number_variation_gistic.csv")
    print("=" * 70)

    cnv = pd.read_csv("cell_data/GDSC/copy_number_variation_gistic.csv")
    cnv_cvcl_to_row = {row["cellosaurus_id"]: idx for idx, row in cnv.iterrows()}
    cnv_gene_cols = [c for c in cnv.columns if c not in ("cellosaurus_id", "cell_line_name")]
    n_genes_cnv = len(cnv_gene_cols)
    print(f"  {len(cnv)} cell lines, {n_genes_cnv} genes in CNV file")

    cnv_matrix = np.full((n_genes_cnv, n_cells), np.nan, dtype=np.float64)
    matched_cnv = 0
    missing_cnv = []
    for sidm in cell_sidms:
        cidx = cell_to_idx[sidm]
        cvcl = sidm_to_cvcl.get(sidm)
        if cvcl is None:
            missing_cnv.append((sidm, "no CVCL mapping"))
            continue
        cnv_row = cnv_cvcl_to_row.get(cvcl)
        if cnv_row is None:
            missing_cnv.append((sidm, f"CVCL={cvcl} not in GDSC CNV"))
            continue
        cnv_matrix[:, cidx] = cnv.loc[cnv_row, cnv_gene_cols].values.astype(float)
        matched_cnv += 1

    print(f"  Matched: {matched_cnv}/{n_cells}")
    if missing_cnv:
        print(f"  Missing ({len(missing_cnv)}):")
        for sidm, reason in missing_cnv:
            name = sidm_to_name.get(sidm, "?")
            print(f"    {sidm} ({name}): {reason}")

    col_means_cnv = np.nanmean(cnv_matrix, axis=1, keepdims=True)
    nan_mask_cnv = np.isnan(cnv_matrix)
    cnv_matrix = np.where(nan_mask_cnv, col_means_cnv, cnv_matrix)
    cnv_matrix = np.nan_to_num(cnv_matrix, nan=0.0)

    np.save(os.path.join(OUTDIR, "cnv.npy"), cnv_matrix)
    print(f"  Saved data/cnv.npy: shape={cnv_matrix.shape}")

    # ══════════════════════════════════════════════════════════════════════════
    # 5. Build index lists
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("5. Building sensitivity/resistant index lists")
    print("=" * 70)

    def build_index_array(df):
        rows = []
        for _, row in df.iterrows():
            cidx = cell_to_idx[row["cell_lines"]]
            didx = drug_to_idx[row["drug"]]
            label = int(row["label"])
            rows.append([cidx, didx, label])
        return np.array(rows, dtype=int)

    sens_idx = build_index_array(sens)
    res_idx = build_index_array(res)

    np.save(os.path.join(OUTDIR, "sensitivity_index_list.npy"), sens_idx)
    np.save(os.path.join(OUTDIR, "resistant_index_list.npy"), res_idx)
    print(f"  sensitivity_index_list.npy: shape={sens_idx.shape}")
    print(f"  resistant_index_list.npy:   shape={res_idx.shape}")

    # ══════════════════════════════════════════════════════════════════════════
    # 6. Generate drug_graphs.pt (SciBERT prompts + Morgan FP)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("6. Generating drug_graphs.pt")
    print("=" * 70)

    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Descriptors
        from rdkit import DataStructs, RDLogger
        RDLogger.DisableLog("rdApp.*")
        import torch
        from transformers import BertTokenizer

        def cal_descriptors(smiles):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return ""
            names = [
                "MolWt", "MolLogP", "NumRotatableBonds", "TPSA", "NumHDonors",
                "NumHAcceptors", "RingCount", "NumAromaticRings", "FractionCSP3", "BalabanJ",
            ]
            parts = []
            for n in names:
                try:
                    v = getattr(Descriptors, n)(mol)
                    parts.append(f"{n}: {v:.1f}")
                except Exception:
                    parts.append(f"{n}: 0.0")
            return ", ".join(parts)

        def smiles2morgan(smiles):
            try:
                mol = Chem.MolFromSmiles(smiles)
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
                arr = np.zeros(2048, dtype=int)
                DataStructs.ConvertToNumpyArray(fp, arr)
            except Exception:
                arr = np.zeros(2048, dtype=int)
            return arr

        # Try to load SciBERT tokenizer — download if not cached locally
        scibert_path = "all_checkpoints/bert_pretrained/allenai/scibert_scivocab_uncased"
        if os.path.isdir(scibert_path):
            tokenizer = BertTokenizer.from_pretrained(scibert_path)
            print(f"  Loaded SciBERT tokenizer from {scibert_path}")
        else:
            print(f"  {scibert_path} not found, downloading SciBERT tokenizer...")
            tokenizer = BertTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
            os.makedirs(scibert_path, exist_ok=True)
            tokenizer.save_pretrained(scibert_path)
            print(f"  Saved SciBERT tokenizer to {scibert_path}")

        graphs = []
        failed = []
        for _, row in drug_df.iterrows():
            drug_name = row["drug"]
            smiles = row["smiles"]

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                print(f"  [FAIL] Cannot parse SMILES: {drug_name}")
                failed.append(drug_name)
                # Append a placeholder so indices stay aligned
                g = SimpleNamespace()
                g.prompt_text = torch.zeros(1, 32, dtype=torch.long)
                g.prompt_mask = torch.zeros(1, 32, dtype=torch.long)
                g.drug_morgan = np.zeros(2048, dtype=int)
                graphs.append(g)
                continue

            prompt = cal_descriptors(smiles)
            tokens = tokenizer(
                text=prompt,
                truncation=True,
                padding="max_length",
                add_special_tokens=False,
                max_length=32,
                return_tensors="pt",
                return_attention_mask=True,
            )
            morgan = smiles2morgan(smiles)

            g = DrugGraph()
            g.prompt_text = tokens["input_ids"]         # [1, 32]
            g.prompt_mask = tokens["attention_mask"]     # [1, 32]
            g.drug_morgan = morgan                       # (2048,)
            graphs.append(g)

        torch.save(graphs, os.path.join(OUTDIR, "drug_graphs.pt"))
        print(f"  Saved data/drug_graphs.pt: {len(graphs)} drugs ({len(failed)} failed)")

    except ImportError as e:
        print(f"  SKIPPED drug_graphs.pt generation (missing dependency: {e})")
        print("  Install: pip install rdkit-pypi transformers torch")

    # ══════════════════════════════════════════════════════════════════════════
    # 7. Copy drug feature files to project root
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("7. Copying drug feature files")
    print("=" * 70)

    for fname in ["drug_fea.npy", "dict.npy"]:
        src = os.path.join("drug_process", fname)
        if os.path.exists(src) and not os.path.exists(fname):
            shutil.copy2(src, fname)
            print(f"  Copied {src} → {fname}")
        elif os.path.exists(fname):
            print(f"  {fname} already exists at root")
        else:
            print(f"  WARNING: {src} not found!")

    # ══════════════════════════════════════════════════════════════════════════
    # 8. Save ordering docs
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("8. Saving ordering documentation")
    print("=" * 70)

    cell_order = pd.DataFrame({
        "cell_idx": range(n_cells),
        "SIDM": cell_sidms,
        "CVCL": [sidm_to_cvcl.get(s, "") for s in cell_sidms],
        "cell_name": [sidm_to_name.get(s, "") for s in cell_sidms],
    })
    cell_order.to_csv(os.path.join(OUTDIR, "cell_order.csv"), index=False)
    print(f"  Saved data/cell_order.csv ({n_cells} rows)")

    drug_order = pd.DataFrame({
        "drug_idx": range(n_drugs),
        "drug": drug_names,
    })
    drug_order.to_csv(os.path.join(OUTDIR, "drug_order.csv"), index=False)
    print(f"  Saved data/drug_order.csv ({n_drugs} rows)")

    # ══════════════════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for f in [
        "data/rna.npy", "data/cnv.npy",
        "data/sensitivity_index_list.npy", "data/resistant_index_list.npy",
        "data/drug_graphs.pt",
        "drug_fea.npy", "dict.npy",
        "data/cell_order.csv", "data/drug_order.csv",
    ]:
        if os.path.exists(f):
            sz = os.path.getsize(f) / 1024
            unit = "KB"
            if sz > 1024:
                sz /= 1024
                unit = "MB"
            print(f"  ✓ {f:45s} {sz:8.1f} {unit}")
        else:
            print(f"  ✗ {f:45s} MISSING")

    print("\nStill needed (not auto-generated):")
    if not os.path.exists("all_checkpoints/kvplm_pretrained/ckpt_KV_1.pt"):
        print("  - all_checkpoints/kvplm_pretrained/ckpt_KV_1.pt  (KV-PLM weights)")
    if not os.path.exists(os.path.join(scibert_path, "config.json") if 'scibert_path' in dir() else ""):
        print("  - all_checkpoints/bert_pretrained/allenai/scibert_scivocab_uncased/  (SciBERT model)")


if __name__ == "__main__":
    main()
