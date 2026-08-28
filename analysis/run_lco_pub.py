"""
PAM-CDR training with leave-cell-line-out split.
Cell lines in test set are entirely absent from training.
"""
import argparse
import numpy as np
import random
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.metrics import auc as auc3
import os
import sklearn
import pandas as pd
from model_0529 import Drugcell

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--node_dim', type=int, default=36)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=1e-7)
    parser.add_argument('--early_stop_patience', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tag', type=str, default='run')
    args = parser.parse_args()

    def seed_torch(seed=42):
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = False
    seed_torch(args.seed)

    rna_seq = np.load('data/rna.npy', allow_pickle=True).astype(float)
    rna_seq = sklearn.preprocessing.scale(rna_seq, with_mean=True, with_std=True, axis=0)
    rna_seq = torch.as_tensor(rna_seq, dtype=torch.float32).to(device).transpose(0, 1)

    gene_cnv = np.load('data/cnv.npy', allow_pickle=True).astype(float)
    gene_cnv = torch.as_tensor(gene_cnv, dtype=torch.float32).to(device).transpose(0, 1)

    sensitive = np.load('data/sensitivity_index_list.npy', allow_pickle=True)
    resistant = np.load('data/resistant_index_list.npy', allow_pickle=True)
    all_data = np.vstack((sensitive, resistant)).astype(int)

    # ── Leave-cell-line-out split ──
    np.random.seed(args.seed)
    unique_cells = np.array(sorted(set(all_data[:, 0])))
    np.random.shuffle(unique_cells)
    n_c = len(unique_cells)
    train_cells = set(unique_cells[:int(n_c * 0.8)])
    val_cells = set(unique_cells[int(n_c * 0.8):int(n_c * 0.9)])
    test_cells = set(unique_cells[int(n_c * 0.9):])

    train_mask = np.array([r[0] in train_cells for r in all_data])
    val_mask = np.array([r[0] in val_cells for r in all_data])
    test_mask = np.array([r[0] in test_cells for r in all_data])

    train_index = all_data[train_mask]
    val_index = all_data[val_mask]
    test_index = all_data[test_mask]

    print(f"LCO split: Train={len(train_index)} ({len(train_cells)} cells) | "
          f"Val={len(val_index)} ({len(val_cells)} cells) | "
          f"Test={len(test_index)} ({len(test_cells)} cells)")

    train_target = torch.from_numpy(train_index[:, 2]).to(device)
    val_target = torch.from_numpy(val_index[:, 2]).to(device)
    test_target = torch.from_numpy(test_index[:, 2]).to(device)

    train_index = torch.from_numpy(train_index).to(device)
    val_index = torch.from_numpy(val_index).to(device)
    test_index = torch.from_numpy(test_index).to(device)

    drug_fea = np.load('drug_fea.npy', allow_pickle=True)
    drug_fea = [torch.as_tensor(df).to(device) for df in drug_fea]

    drug_adj = np.load('dict.npy', allow_pickle=True).item()
    drug_adj = {k: torch.from_numpy(v).to(device) for k, v in drug_adj.items()}

    drug_graphs = torch.load("data/drug_graphs.pt", weights_only=False)

    model = Drugcell(
        num_tpm=rna_seq.shape[1],
        num_genecnv=gene_cnv.shape[1],
        node_dim=args.node_dim,
        drug_feat=75
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch, eta_min=1e-6)
    logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.01)).to(device)

    best_val_auc = 0
    best_epoch = 0
    os.makedirs("save_model", exist_ok=True)
    save_path = f"save_model/best_model_lco_{args.tag}.pt"

    for epoch in range(args.epoch):
        print(f"Epoch: {epoch + 1:03d}")
        model.train()
        optimizer.zero_grad()

        loss, y, target, _ = model(rna_seq, gene_cnv, drug_fea, drug_adj, drug_graphs, train_index, train_target, logit_scale)
        loss.backward()
        optimizer.step()
        scheduler.step()

        acc = (y.argmax(dim=1) == target).float().mean()
        auc = roc_auc_score(target.cpu().numpy(), y[:, 1].detach().cpu().numpy())
        precision, recall, _ = precision_recall_curve(target.cpu().numpy(), y[:, 1].detach().cpu().numpy())
        aupr = auc3(recall, precision)
        print(f"Train loss: {loss.item():.4f} | AUC: {auc:.4f} | AUPR: {aupr:.4f} | Acc: {acc.item():.4f}")

        model.eval()
        with torch.no_grad():
            val_loss, y_val, val_target, _ = model(
                rna_seq, gene_cnv, drug_fea, drug_adj, drug_graphs, val_index, val_target, logit_scale
            )

            val_pred = y_val[:, 1].detach().cpu().numpy()
            val_true = val_target.cpu().numpy()

            val_auc = roc_auc_score(val_true, val_pred)
            precision, recall, _ = precision_recall_curve(val_true, val_pred)
            val_aupr = auc3(recall, precision)
            val_acc = (y_val.argmax(dim=1) == val_target).float().mean().item()

            print(f"Val loss: {val_loss.item():.4f} | AUC: {val_auc:.4f} | AUPR: {val_aupr:.4f} | Acc: {val_acc:.4f}")

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                torch.save(model.state_dict(), save_path)
                print("✅ Best model updated.")

    # Load best model and test
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    model.eval()
    with torch.no_grad():
        test_loss, y_test, test_target, _ = model(rna_seq, gene_cnv, drug_fea, drug_adj, drug_graphs, test_index, test_target, logit_scale)
        acc = (y_test.argmax(dim=1) == test_target).float().mean()
        auc = roc_auc_score(test_target.cpu().numpy(), y_test[:, 1].cpu().numpy())
        precision, recall, _ = precision_recall_curve(test_target.cpu().numpy(), y_test[:, 1].cpu().numpy())
        aupr = auc3(recall, precision)

        print(f"\n🧪 Final Test Results (Leave-Cell-Line-Out):")
        print(f"AUC: {auc:.4f} | AUPR: {aupr:.4f} | Accuracy: {acc.item():.4f}")

        # Per-drug AUC
        drug_ids = test_index[:, 1].cpu().numpy()
        y_true = test_target.cpu().numpy()
        y_prob = y_test[:, 1].cpu().numpy()
        from collections import defaultdict
        buckets = defaultdict(lambda: ([], []))
        for d, yt, yp in zip(drug_ids, y_true, y_prob):
            buckets[d][0].append(yt)
            buckets[d][1].append(yp)
        per_drug_aucs = []
        skipped = 0
        for drug, (ys, ps) in buckets.items():
            ys = np.array(ys, dtype=int)
            ps = np.array(ps, dtype=float)
            if len(np.unique(ys)) < 2:
                skipped += 1
                continue
            per_drug_aucs.append(roc_auc_score(ys, ps))
        mean_pd_auc = np.mean(per_drug_aucs) if per_drug_aucs else float('nan')
        print(f"Per-drug AUC: {mean_pd_auc:.4f} ({len(per_drug_aucs)} drugs with variation, {skipped} skipped)")
        _out = f"preds_{args.tag}.npz"
        np.savez_compressed(_out,
            test_index=test_index.cpu().numpy(), train_index=train_index.cpu().numpy(),
            y_true=y_true, y_score=y_prob, best_val_auc=float(best_val_auc),
            best_epoch=int(best_epoch), seed=int(args.seed))
        print(f"saved {_out}", flush=True)
