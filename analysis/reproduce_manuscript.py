#!/usr/bin/env python3
"""
Reproduce every number reported in

    "On the Evaluation Methodology of PAM-CDR: Property-Aware Multi-Modal Drug
     Representation Learning for Accurate Cancer Drug Response Prediction"
    (correspondence, IEEE J. Biomed. Health Inform.)

from the files released with Li et al., plus the saved PAM-CDR test predictions
in ../predictions/ so that no GPU or retraining is needed.

Run from the repository root:

    python analysis/reproduce_manuscript.py

Every printed line ends with the value stated in the manuscript, so a mismatch
is visible without consulting the paper.
"""

import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc as sk_auc,
                             precision_recall_curve, roc_auc_score)

SEEDS = [42, 0, 1, 2, 3]          # seed 42 reproduces the authors' partition
PRED_DIR = "predictions"


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

def load():
    sens = pd.read_csv("cell_data/sensitivity_12571.csv")
    res = pd.read_csv("cell_data/resistant_7809.csv")
    sens_arr = sens[["drug", "cell_lines", "label"]].values
    res_arr = res[["drug", "cell_lines", "label"]].values
    return sens_arr, res_arr


def random_split(sens_arr, res_arr, seed):
    """The authors' procedure: seed once, shuffle each class, cut 80/10/10."""
    s, r = sens_arr.copy(), res_arr.copy()
    np.random.seed(seed)
    np.random.shuffle(s)
    np.random.shuffle(r)
    cut = lambda a: (a[:int(len(a) * .8)], a[int(len(a) * .9):])
    s_tr, s_te = cut(s)
    r_tr, r_te = cut(r)
    return np.vstack((s_tr, r_tr)), np.vstack((s_te, r_te))


def lco_split(all_data, seed):
    np.random.seed(seed)
    cells = np.array(sorted(set(all_data[:, 1])))
    np.random.shuffle(cells)
    n = len(cells)
    train_cells = set(cells[:int(n * .8)])
    test_cells = set(cells[int(n * .9):])
    tr = all_data[np.array([r[1] in train_cells for r in all_data])]
    te = all_data[np.array([r[1] in test_cells for r in all_data])]
    return tr, te


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------

def aupr(y, p):
    prec, rec, _ = precision_recall_curve(y, p)
    return sk_auc(rec, prec)


def grouped_auc(keys, y, p):
    """Mean AUC within each group, over groups that are non-constant."""
    buckets = defaultdict(lambda: ([], []))
    for k, yt, yp in zip(keys, y, p):
        buckets[k][0].append(yt)
        buckets[k][1].append(yp)
    aucs, sizes, minority = [], [], []
    for ys, ps in buckets.values():
        ys = np.asarray(ys, dtype=int)
        if len(np.unique(ys)) < 2:
            continue
        aucs.append(roc_auc_score(ys, np.asarray(ps, dtype=float)))
        sizes.append(len(ys))
        minority.append(min(ys.sum(), len(ys) - ys.sum()))
    return float(np.mean(aucs)), len(aucs), sizes, minority


def all_metrics(test, scores):
    y = test[:, 2].astype(int)
    pd_auc, n_drugs, sizes, minority = grouped_auc(test[:, 0], y, scores)
    pc_auc, _, _, _ = grouped_auc(test[:, 1], y, scores)
    return dict(auc=roc_auc_score(y, scores), aupr=aupr(y, scores),
                acc=accuracy_score(y, (scores >= .5).astype(int)),
                per_drug=pd_auc, per_cell=pc_auc,
                n_drugs=n_drugs, sizes=sizes, minority=minority)


# ----------------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------------

def naive_scores(train, test):
    counts = defaultdict(lambda: [0, 0])
    for row in train:
        counts[row[0]][0] += 1
        counts[row[0]][1] += int(row[2])
    rates = {d: c[1] / c[0] for d, c in counts.items() if c[0]}
    fallback = train[:, 2].astype(int).mean()
    return np.array([rates.get(row[0], fallback) for row in test])


def logreg_scores(train, test, drugs, cells):
    d_idx = {d: i for i, d in enumerate(drugs)}
    c_idx = {c: i for i, c in enumerate(cells)}
    dim = len(drugs) + len(cells)

    def design(data):
        X = np.zeros((len(data), dim), dtype=np.float32)
        for i, row in enumerate(data):
            if row[0] in d_idx:
                X[i, d_idx[row[0]]] = 1.
            if row[1] in c_idx:
                X[i, len(drugs) + c_idx[row[1]]] = 1.
        return X

    m = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    m.fit(design(train), train[:, 2].astype(int))
    return m.predict_proba(design(test))[:, 1]


# ----------------------------------------------------------------------------
# saved PAM-CDR predictions
# ----------------------------------------------------------------------------

def pamcdr(protocol, seed, pred_drugs, cells):
    """Return (test rows as [drug, cell, label], scores) from a saved run.

    build_data.py indexes cell lines by sorted unique SIDM id, but drugs by the
    row order of drug_process/drugandsmile.csv, so `drugs` must be that list.
    """
    d = np.load(f"{PRED_DIR}/preds_pub_{protocol}_s{seed}.npz", allow_pickle=True)
    idx = d["test_index"]
    rows = np.array([[pred_drugs[i[1]], cells[i[0]], int(lbl)]
                     for i, lbl in zip(idx, d["y_true"])], dtype=object)
    return rows, d["y_score"].astype(float)


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------

def mstd(vals):
    return float(np.mean(vals)), float(np.std(vals))


def line(label, got, expected, digits=3):
    got_s = f"{got:.{digits}f}" if isinstance(got, float) else str(got)
    flag = "" if str(expected) in (got_s, str(got)) else "   <-- differs"
    print(f"  {label:<52s} {got_s:>10s}   manuscript: {expected}{flag}")


def main():
    sens_arr, res_arr = load()
    all_data = np.vstack((sens_arr, res_arr))
    drugs = sorted(set(all_data[:, 0]))
    cells = sorted(set(all_data[:, 1]))
    # drug index used by the saved predictions: row order of drugandsmile.csv
    pred_drugs = pd.read_csv("drug_process/drugandsmile.csv")["drug"].tolist()

    # ---------------------------------------------------------------- II ----
    print("\nSECTION II  Label degeneracy")
    g = pd.DataFrame(all_data, columns=["drug", "cell", "label"])
    g["label"] = g["label"].astype(int)
    per = g.groupby("drug")["label"].agg(["sum", "count"])
    per["neg"] = per["count"] - per["sum"]
    constant = per[(per["sum"] == 0) | (per["neg"] == 0)]
    all_sens = int((per["neg"] == 0).sum())
    all_res = int((per["sum"] == 0).sum())
    purity = per[["sum", "neg"]].max(axis=1) / per["count"]
    pure90 = per[purity >= .90]
    minority_frac = per[["sum", "neg"]].min(axis=1) / per["count"]

    line("drugs", len(per), 263, 0)
    line("cell lines", len(cells), 254, 0)
    line("label-constant drugs", len(constant), 173, 0)
    line("  as a percentage", 100 * len(constant) / len(per), 65.8, 1)
    line("  all-sensitive (figure)", all_sens, 144, 0)
    line("  all-resistant (figure)", all_res, 29, 0)
    line("drugs at >=90% label purity", len(pure90), 210, 0)
    line("  as a percentage", 100 * len(pure90) / len(per), 79.8, 1)
    line("  share of pairs they cover", 100 * pure90["count"].sum() / len(all_data), 70.4, 1)
    line("drugs with minority class >10%", int((minority_frac > .10).sum()), 53, 0)

    smiles = pd.read_csv("drug_process/drugandsmile.csv")
    line("compounds in the SMILES file", len(smiles), 311, 0)
    line("  of those without labels", len(set(smiles["drug"]) - set(per.index)), 48, 0)

    # --------------------------------------------------------------- III ----
    print("\nSECTION III  Entity overlap in the random split")
    cells_unseen, drugs_unseen, const_share, const_hit, dup_share = [], [], [], [], []
    for seed in SEEDS:
        tr, te = random_split(sens_arr, res_arr, seed)
        tr_cells, tr_drugs = set(tr[:, 1]), set(tr[:, 0])
        cells_unseen.append(sum(r[1] not in tr_cells for r in te))
        drugs_unseen.append(len(set(te[:, 0]) - tr_drugs))

        lab = defaultdict(set)
        for row in tr:
            lab[row[0]].add(int(row[2]))
        const = {d: next(iter(v)) for d, v in lab.items() if len(v) == 1}
        hits = [(int(r[2]) == const[r[0]]) for r in te if r[0] in const]
        const_share.append(len(hits) / len(te))
        const_hit.extend(hits)

        keys = defaultdict(set)
        for row in tr:
            keys[(row[1], row[0])].add(int(row[2]))
        dup_share.append(sum((r[1], r[0]) in keys for r in te) / len(te))

    line("test cell lines never seen in training", max(cells_unseen), 0, 0)
    line("splits where every test drug is in training", sum(d == 0 for d in drugs_unseen), 4, 0)
    line("  unseen test drugs in the remaining split", max(drugs_unseen), 1, 0)
    line("test pairs whose drug is label-constant, %", 100 * np.mean(const_share), 51, 0)
    line("  memorizing that one label is correct, %", 100 * np.mean(const_hit), 100, 0)
    line("test pairs also present in training, %", 100 * np.mean(dup_share), 3.52, 2)

    # ---------------------------------------------------------------- IV ----
    for protocol, tag, expect in (("rand", "TABLE I   random split", dict(
            naive=(.973, .985, .912, .500, .978), logreg=(.975, .986, .917, .732, .976),
            pam=(.952, .966, .911, .504, .964), sd_pam_pd=None)),
            ("lco", "TABLE II  leave-cell-line-out split", dict(
                naive=(.967, .982, .902, .500, .973), logreg=(.965, .980, .899, .500, .972),
                pam=(.948, .964, .903, .528, .957), sd_pam_pd=0.099))):
        print(f"\nSECTION IV  {tag}")
        rows = {"naive": [], "logreg": [], "pam": []}
        for seed in SEEDS:
            if protocol == "rand":
                tr, te = random_split(sens_arr, res_arr, seed)
            else:
                tr, te = lco_split(all_data, seed)
            rows["naive"].append(all_metrics(te, naive_scores(tr, te)))
            rows["logreg"].append(all_metrics(te, logreg_scores(tr, te, drugs, cells)))
            p_rows, p_scores = pamcdr(protocol, seed, pred_drugs, cells)
            rows["pam"].append(all_metrics(p_rows, p_scores))

        for model, label in (("naive", "Naive drug-majority"), ("logreg", "LogReg"),
                             ("pam", "PAM-CDR (reprod.)")):
            e = expect[model]
            for j, (metric, name) in enumerate((("auc", "AUC"), ("aupr", "AUPR"),
                                                ("acc", "Acc"), ("per_drug", "Per-drug AUC"),
                                                ("per_cell", "Per-cell AUC"))):
                m, s = mstd([r[metric] for r in rows[model]])
                line(f"{label:<22s} {name}", m, f"{e[j]:.3f}")
            sds = {k: np.std([r[k] for r in rows[model]], ddof=1) for k in
                   ("auc", "aupr", "acc", "per_drug", "per_cell")}
            print(f"  {'':<52s} {'sd':>10s}   " +
                  "  ".join(f"{k}={v:.3f}" for k, v in sds.items()))

        nd = [r["n_drugs"] for r in rows["naive"]]
        sizes = sum([r["sizes"] for r in rows["naive"]], [])
        minority = sum([r["minority"] for r in rows["naive"]], [])
        rng = f"{min(nd)} to {max(nd)}"
        line("drugs contributing to per-drug AUC", rng,
             "56 to 61" if protocol == "rand" else "53 to 71")
        line("  median test pairs per drug", int(np.median(sizes)), 11 if protocol == "rand" else 12, 0)
        line("  median minority class", int(np.median(minority)), 2, 0)
        q = lambda a: "/".join(str(int(v)) for v in
                               (np.min(a), np.percentile(a, 25), np.median(a),
                                np.percentile(a, 75), np.max(a)))
        line("  test pairs per drug, min/Q1/med/Q3/max", q(sizes),
             "2/7/11/17/34" if protocol == "rand" else "2/7/12/17/34")
        line("  minority class, min/Q1/med/Q3/max", q(minority), "1/1/2/4/12")

        if protocol == "rand":
            # null distribution of the macro per-drug AUC, and its power
            # averaged over the same five splits as every other value here
            per_split = []
            for seed in SEEDS:
                tr, te = random_split(sens_arr, res_arr, seed)
                _, _, sz, mn = grouped_auc(te[:, 0], te[:, 2].astype(int),
                                           naive_scores(tr, te) + 1e-9 * np.arange(len(te)))
                var = [(p + n + 1) / (12. * p * n) for p, n in
                       ((m, s - m) for s, m in zip(sz, mn))]
                per_split.append(float(np.sqrt(sum(var)) / len(var)))
            sd = float(np.mean(per_split))
            from math import erf, sqrt
            Phi = lambda z: .5 * (1 + erf(z / sqrt(2)))
            crit = .5 + 1.959964 * sd
            print()
            line("null standard deviation of per-drug AUC", sd, 0.034)
            line("  null 95% lower bound", .5 - 1.959964 * sd, 0.433)
            line("  null 95% upper bound", crit, 0.567)
            line("  power against a true value of 0.60", 1 - Phi((crit - .60) / sd), 0.83, 2)

            # restricted to the drugs that are not label-constant
            nonconst = set(per.index[(per["sum"] > 0) & (per["neg"] > 0)])
            nv, pv = [], []
            for seed in SEEDS:
                tr, te = random_split(sens_arr, res_arr, seed)
                sel = np.array([r[0] in nonconst for r in te])
                nv.append(roc_auc_score(te[sel][:, 2].astype(int), naive_scores(tr, te)[sel]))
                p_rows, p_scores = pamcdr("rand", seed, pred_drugs, cells)
                psel = np.array([r[0] in nonconst for r in p_rows])
                pv.append(roc_auc_score(p_rows[psel][:, 2].astype(int), p_scores[psel]))
            print()
            line(f"restricted to the {len(nonconst)} non-constant drugs, lookup", float(np.mean(nv)), "0.890")
            line(f"restricted to the {len(nonconst)} non-constant drugs, PAM-CDR", float(np.mean(pv)), "0.868")

    print("\nDone. Any line marked '<-- differs' disagrees with the manuscript.\n")


if __name__ == "__main__":
    sys.exit(main())
