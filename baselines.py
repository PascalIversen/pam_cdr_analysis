"""
Identity-only baselines for PAM-CDR cancer drug response prediction.
No molecular features — just drug and cell line identity encodings.

Baselines:
  1. Naïve drug-majority (training sensitivity rate per drug)
  2. LogReg (drug identity only)
  3. LogReg (drug + cell identity)

Evaluation:
  A. Random split (80/10/10, seed 42) — replicates PAM-CDR setup
  B. Leave-cell-line-out split
  C. Per-drug AUC (only drugs with within-drug label variation)

Outputs:
  - baseline_tables.tex  (two LaTeX tables)

Usage:
    pip install scikit-learn pandas numpy
    python baselines.py
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_curve, accuracy_score
from sklearn.metrics import auc as sk_auc
import warnings
warnings.filterwarnings("ignore")

def evaluate(y_true, y_prob, name=""):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        acc = accuracy_score(y_true, (y_prob >= 0.5).astype(int))
        print(f"  {name:40s} | AUC:   n/a  | AUPR:   n/a  | Acc: {acc:.4f}")
        return None, None, acc
    auc_score = roc_auc_score(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    aupr = sk_auc(rec, prec)
    acc = accuracy_score(y_true, (y_prob >= 0.5).astype(int))
    print(f"  {name:40s} | AUC: {auc_score:.4f} | AUPR: {aupr:.4f} | Acc: {acc:.4f}")
    return auc_score, aupr, acc


def per_drug_auc(drugs, y_true, y_prob):
    """Compute mean AUC across drugs that have both labels."""
    buckets = defaultdict(lambda: ([], []))
    for d, yt, yp in zip(drugs, y_true, y_prob):
        buckets[d][0].append(yt)
        buckets[d][1].append(yp)

    aucs = []
    skipped = 0
    for drug, (ys, ps) in buckets.items():
        ys = np.array(ys, dtype=int)
        ps = np.array(ps, dtype=float)
        if len(np.unique(ys)) < 2:
            skipped += 1
            continue
        aucs.append(roc_auc_score(ys, ps))

    mean_auc = np.mean(aucs) if aucs else float('nan')
    print(f"    Per-drug AUC: {mean_auc:.4f}  "
          f"({len(aucs)} drugs with variation, {skipped} skipped)")
    return mean_auc


def split_data(data):
    n = len(data)
    return data[:int(n * 0.8)], data[int(n * 0.8):int(n * 0.9)], data[int(n * 0.9):]


def build_identity_features(data, drug_to_idx, cell_to_idx, use_cell=True):
    n_drugs = len(drug_to_idx)
    n_cells = len(cell_to_idx)
    dim = n_drugs + (n_cells if use_cell else 0)
    X = np.zeros((len(data), dim), dtype=np.float32)
    for i, row in enumerate(data):
        didx = drug_to_idx.get(row[0])
        if didx is not None:
            X[i, didx] = 1.0
        if use_cell:
            cidx = cell_to_idx.get(row[1])
            if cidx is not None:
                X[i, n_drugs + cidx] = 1.0
    y = data[:, 2].astype(int)
    return X, y


def naive_drug_majority_predict(data, drug_rates, global_rate):
    return np.array([drug_rates.get(row[0], global_rate) for row in data])


def fmt(val):
    if val is None:
        return "---"
    return f"{val:.3f}"


def write_latex_tables(results_random, results_lco, path="baseline_tables.tex"):
    with open(path, "w") as f:
        # ── Table 1: Random split ──
        f.write("% Table 1: Random split (replicates PAM-CDR setup)\n")
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{Test-set results under the random split (80/10/10, seed~42), "
                "replicating the PAM-CDR evaluation protocol. Per-drug AUC is the mean "
                "AUC computed within each drug that has both labels in the test set.}\n")
        f.write("\\label{tab:random_split}\n")
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\toprule\n")
        f.write("Model & AUC & AUPR & Acc & Per-drug AUC \\\\\n")
        f.write("\\midrule\n")
        for name, auc_v, aupr_v, acc_v, pd_auc in results_random[:-1]:
            f.write(f"{name} & {fmt(auc_v)} & {fmt(aupr_v)} & {fmt(acc_v)} & {fmt(pd_auc)} \\\\\n")
        name, auc_v, aupr_v, acc_v, pd_auc = results_random[-1]
        f.write("\\midrule\n")
        f.write(f"{name} & {fmt(auc_v)} & {fmt(aupr_v)} & {fmt(acc_v)} & {fmt(pd_auc)} \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n\n")

        # ── Table 2: Leave-cell-line-out ──
        f.write("% Table 2: Leave-cell-line-out split\n")
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{Test-set results under a leave-cell-line-out split "
                "(test cell lines are entirely absent from training).}\n")
        f.write("\\label{tab:lco_split}\n")
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\toprule\n")
        f.write("Model & AUC & AUPR & Acc & Per-drug AUC \\\\\n")
        f.write("\\midrule\n")
        for name, auc_v, aupr_v, acc_v, pd_auc in results_lco:
            f.write(f"{name} & {fmt(auc_v)} & {fmt(aupr_v)} & {fmt(acc_v)} & {fmt(pd_auc)} \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    print(f"\nLaTeX tables written to {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    results_random = []
    results_lco = []

    # ── Load ──
    print("Loading data...")
    sensitive = pd.read_csv('cell_data/sensitivity_12571.csv')
    resistant = pd.read_csv('cell_data/resistant_7809.csv')
    print(f"  Sensitive: {len(sensitive)} | Resistant: {len(resistant)}")

    sens_arr = sensitive[['drug', 'cell_lines', 'label']].values
    res_arr = resistant[['drug', 'cell_lines', 'label']].values

    # ── Index maps ──
    all_drugs = sorted(set(sens_arr[:, 0]) | set(res_arr[:, 0]))
    all_cells = sorted(set(sens_arr[:, 1]) | set(res_arr[:, 1]))
    drug_to_idx = {d: i for i, d in enumerate(all_drugs)}
    cell_to_idx = {c: i for i, c in enumerate(all_cells)}
    print(f"  {len(all_drugs)} drugs, {len(all_cells)} cell lines")

    model_names_tex = [
        "Na\\\"ive drug-majority",
        "LogReg (drug only)",
        "LogReg (drug+cell)",
    ]

    # ══════════════════════════════════════════════════════════════════════════
    # A. RANDOM SPLIT (replicates PAM-CDR)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("A. RANDOM SPLIT (80/10/10, seed 42)")
    print("=" * 80)

    np.random.seed(42)
    np.random.shuffle(sens_arr)
    np.random.shuffle(res_arr)

    s_train, s_val, s_test = split_data(sens_arr)
    r_train, r_val, r_test = split_data(res_arr)

    train = np.vstack((s_train, r_train))
    val = np.vstack((s_val, r_val))
    test = np.vstack((s_test, r_test))
    print(f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")

    # Drug-majority rates from training
    drug_counts = defaultdict(lambda: [0, 0])
    for row in train:
        drug_counts[row[0]][0] += 1
        drug_counts[row[0]][1] += int(row[2])
    drug_rates = {d: c[1] / c[0] for d, c in drug_counts.items() if c[0] > 0}
    global_rate = train[:, 2].astype(int).mean()

    # --- Naïve drug-majority ---
    print("\nNaïve drug-majority:")
    y_prob = naive_drug_majority_predict(test, drug_rates, global_rate)
    auc_v, aupr_v, acc_v = evaluate(test[:, 2].astype(int), y_prob, "Test")
    pd_auc = per_drug_auc(test[:, 0], test[:, 2].astype(int), y_prob)
    results_random.append((model_names_tex[0], auc_v, aupr_v, acc_v, pd_auc))

    # --- LogReg (drug only) ---
    print("\nLogReg (drug identity only):")
    X_train, y_train = build_identity_features(train, drug_to_idx, cell_to_idx, use_cell=False)
    X_test, y_test = build_identity_features(test, drug_to_idx, cell_to_idx, use_cell=False)
    lr_drug = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr_drug.fit(X_train, y_train)
    y_prob = lr_drug.predict_proba(X_test)[:, 1]
    auc_v, aupr_v, acc_v = evaluate(y_test, y_prob, "Test")
    pd_auc = per_drug_auc(test[:, 0], y_test, y_prob)
    results_random.append((model_names_tex[1], auc_v, aupr_v, acc_v, pd_auc))

    # --- LogReg (drug + cell) ---
    print("\nLogReg (drug + cell identity):")
    X_train, y_train = build_identity_features(train, drug_to_idx, cell_to_idx, use_cell=True)
    X_test, y_test = build_identity_features(test, drug_to_idx, cell_to_idx, use_cell=True)
    lr_both = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr_both.fit(X_train, y_train)
    y_prob = lr_both.predict_proba(X_test)[:, 1]
    auc_v, aupr_v, acc_v = evaluate(y_test, y_prob, "Test")
    pd_auc = per_drug_auc(test[:, 0], y_test, y_prob)
    results_random.append((model_names_tex[2], auc_v, aupr_v, acc_v, pd_auc))

    # B. LEAVE-CELL-LINE-OUT SPLIT
    print("\n" + "=" * 80)
    print("B. LEAVE-CELL-LINE-OUT SPLIT")
    print("=" * 80)

    all_data = np.vstack((sens_arr, res_arr))

    np.random.seed(42)
    unique_cells = np.array(sorted(set(all_data[:, 1])))
    np.random.shuffle(unique_cells)
    n_c = len(unique_cells)
    train_cells = set(unique_cells[:int(n_c * 0.8)])
    val_cells = set(unique_cells[int(n_c * 0.8):int(n_c * 0.9)])
    test_cells = set(unique_cells[int(n_c * 0.9):])

    train_lco = all_data[np.array([r[1] in train_cells for r in all_data])]
    val_lco = all_data[np.array([r[1] in val_cells for r in all_data])]
    test_lco = all_data[np.array([r[1] in test_cells for r in all_data])]

    print(f"  Train: {len(train_lco)} ({len(train_cells)} cell lines)")
    print(f"  Val:   {len(val_lco)} ({len(val_cells)} cell lines)")
    print(f"  Test:  {len(test_lco)} ({len(test_cells)} cell lines)")

    # Drug-majority rates from LCO training
    drug_counts_lco = defaultdict(lambda: [0, 0])
    for row in train_lco:
        drug_counts_lco[row[0]][0] += 1
        drug_counts_lco[row[0]][1] += int(row[2])
    drug_rates_lco = {d: c[1] / c[0] for d, c in drug_counts_lco.items() if c[0] > 0}
    global_rate_lco = train_lco[:, 2].astype(int).mean()

    # --- Naïve drug-majority ---
    print("\nNaïve drug-majority:")
    y_prob = naive_drug_majority_predict(test_lco, drug_rates_lco, global_rate_lco)
    auc_v, aupr_v, acc_v = evaluate(test_lco[:, 2].astype(int), y_prob, "Test (LCO)")
    pd_auc = per_drug_auc(test_lco[:, 0], test_lco[:, 2].astype(int), y_prob)
    results_lco.append((model_names_tex[0], auc_v, aupr_v, acc_v, pd_auc))

    # --- LogReg (drug only) ---
    print("\nLogReg (drug identity only):")
    X_train, y_train = build_identity_features(train_lco, drug_to_idx, cell_to_idx, use_cell=False)
    X_test, y_test = build_identity_features(test_lco, drug_to_idx, cell_to_idx, use_cell=False)
    lr_drug = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr_drug.fit(X_train, y_train)
    y_prob = lr_drug.predict_proba(X_test)[:, 1]
    auc_v, aupr_v, acc_v = evaluate(y_test, y_prob, "Test (LCO)")
    pd_auc = per_drug_auc(test_lco[:, 0], y_test, y_prob)
    results_lco.append((model_names_tex[1], auc_v, aupr_v, acc_v, pd_auc))

    # --- LogReg (drug + cell) ---
    print("\nLogReg (drug + cell identity):")
    X_train, y_train = build_identity_features(train_lco, drug_to_idx, cell_to_idx, use_cell=True)
    X_test, y_test = build_identity_features(test_lco, drug_to_idx, cell_to_idx, use_cell=True)
    lr_both = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr_both.fit(X_train, y_train)
    y_prob = lr_both.predict_proba(X_test)[:, 1]
    auc_v, aupr_v, acc_v = evaluate(y_test, y_prob, "Test (LCO)")
    pd_auc = per_drug_auc(test_lco[:, 0], y_test, y_prob)
    results_lco.append((model_names_tex[2], auc_v, aupr_v, acc_v, pd_auc))

    # ── Write LaTeX tables ──
    write_latex_tables(results_random, results_lco)


if __name__ == "__main__":
    main()