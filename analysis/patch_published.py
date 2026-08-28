"""Add --seed/--tag, a per-run checkpoint path, and prediction saving to the
published-data training scripts. Every replacement asserted to apply exactly once."""
import sys

def sub(src, old, new):
    assert src.count(old) == 1, f"{src.count(old)} occurrences of {old!r}"
    return src.replace(old, new)

for fn, out, ckpt in [("main_0529.py", "run_random.py", "best_model"),
                      ("main_lco.py",  "run_lco_pub.py", "best_model_lco")]:
    s = open(fn).read()
    s = sub(s, "    parser.add_argument('--early_stop_patience', type=int, default=20)",
               "    parser.add_argument('--early_stop_patience', type=int, default=20)\n"
               "    parser.add_argument('--seed', type=int, default=42)\n"
               "    parser.add_argument('--tag', type=str, default='run')")
    s = sub(s, "    seed_torch()", "    seed_torch(args.seed)")
    s = sub(s, "np.random.seed(42)", "np.random.seed(args.seed)")
    s = sub(s, f'save_path = "save_model/{ckpt}.pt"',
               f'os.makedirs("save_model", exist_ok=True)\n'
               f'    save_path = f"save_model/{ckpt}_{{args.tag}}.pt"')
    s = sub(s, '        print(f"Per-drug AUC: {mean_pd_auc:.4f} ({len(per_drug_aucs)} drugs with variation, {skipped} skipped)")',
               '        print(f"Per-drug AUC: {mean_pd_auc:.4f} ({len(per_drug_aucs)} drugs with variation, {skipped} skipped)")\n'
               '        _out = f"preds_{args.tag}.npz"\n'
               '        np.savez_compressed(_out,\n'
               '            test_index=test_index.cpu().numpy(), train_index=train_index.cpu().numpy(),\n'
               '            y_true=y_true, y_score=y_prob, best_val_auc=float(best_val_auc),\n'
               '            best_epoch=int(best_epoch), seed=int(args.seed))\n'
               '        print(f"saved {_out}", flush=True)')
    if "import os" not in s.split("if __name__")[0]:
        s = "import os\n" + s
    open(out, "w").write(s)
    print(f"{fn} -> {out}")
