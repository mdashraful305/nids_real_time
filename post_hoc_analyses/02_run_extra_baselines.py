"""
Item 2 (Post Hoc / Exploratory):
Extra Baselines (LightGBM, CatBoost, Isolation Forest, and Small 2-Layer MLP)
on the EXACT same leak-free official splits and preprocessing as Table 2:
  - NSL-KDD Official (5-class, SMOTE) — 5 seeds (42..46)
  - UNSW-NB15 Official (10-class, no SMOTE) — 5 seeds (42..46)
  - NSL-KDD Official (23-class native, SMOTE) — seed 42 (plus 5-seed compatible)
  - CICIDS2017 Chronological (60/15/25) — seed 42

Notes:
  - Isolation Forest is an unsupervised binary anomaly detector fitted strictly on
    BENIGN training rows (pre-SMOTE); we report Binary F1 (default & Val@1% calib),
    Binary Recall, Binary FPR, Binary PR-AUC, ROC-AUC, and TPR@1%FPR.
  - Small MLP is a 2-hidden-layer (128->64) PyTorch MLP trained with Adam + validation
    early stopping on train-only arcsinh/clipped standardized features so heavy-tailed
    RobustScaler outliers do not cause gradient explosion.
"""
import gc
import json
import os
import platform
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone

import catboost
from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "post_hoc_analyses"))
import importlib.util

# Import exact shared official loaders & leak-free preprocessor from 01_run_5seed_nslkdd_unsw.py
_spec = importlib.util.spec_from_file_location("item1_mod", os.path.join(ROOT, "post_hoc_analyses", "01_run_5seed_nslkdd_unsw.py"))
item1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(item1)

OUT_DIR = os.path.join(ROOT, "post_hoc_analyses", "results")
os.makedirs(OUT_DIR, exist_ok=True)
V1_DATA_DIR = os.path.join(ROOT, "colab_file", "data")
BENIGN_STRINGS = frozenset({"benign", "normal"})

CICIDS_CHRONO_FILES = [
    ("Monday",    "Monday-WorkingHours.pcap_ISCX.csv"),
    ("Tuesday",   "Tuesday-WorkingHours.pcap_ISCX.csv"),
    ("Wednesday", "Wednesday-workingHours.pcap_ISCX.csv"),
    ("Thursday",  "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"),
    ("Thursday",  "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"),
    ("Friday",    "Friday-WorkingHours-Morning.pcap_ISCX.csv"),
    ("Friday",    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"),
    ("Friday",    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"),
]


def load_cicids_chrono():
    raw_dir = os.path.join(V1_DATA_DIR, "CICIDS2017")
    avail = {f.lower(): os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.lower().endswith(".csv")}
    tr_p, va_p, te_p = [], [], []
    for _, fname in CICIDS_CHRONO_FILES:
        d = item1._clean_labels(item1._read_csv_clean(avail[fname.lower()]), "Label")
        n = len(d)
        i1, i2 = int(n * 0.60), int(n * 0.75)
        tr_p.append(d.iloc[:i1])
        va_p.append(d.iloc[i1:i2])
        te_p.append(d.iloc[i2:])
    return (
        pd.concat(tr_p, ignore_index=True),
        pd.concat(va_p, ignore_index=True),
        pd.concat(te_p, ignore_index=True),
        "Label",
    )


def _tpr_at_fpr(y_bin, scores, target_fpr):
    fpr, tpr, _ = roc_curve(y_bin, scores)
    idx = np.where(fpr <= target_fpr)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


def fit_predict_small_mlp(X_tr, y_tr, X_va, y_va, X_te, n_classes: int, seed: int, max_epochs: int = 30):
    """Compact 2-hidden-layer MLP (128 -> 64 -> K) with Adam, Dropout(0.1), and val early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    # Train-only arcsinh + StandardScaler stabilization for heavy-tailed flow features
    Xtr_s = np.arcsinh(np.clip(X_tr, -1e6, 1e6)).astype(np.float32)
    Xva_s = np.arcsinh(np.clip(X_va, -1e6, 1e6)).astype(np.float32)
    Xte_s = np.arcsinh(np.clip(X_te, -1e6, 1e6)).astype(np.float32)
    ss = StandardScaler()
    Xtr_s = np.clip(ss.fit_transform(Xtr_s), -10.0, 10.0).astype(np.float32)
    Xva_s = np.clip(ss.transform(Xva_s), -10.0, 10.0).astype(np.float32)
    Xte_s = np.clip(ss.transform(Xte_s), -10.0, 10.0).astype(np.float32)

    # Cap per-epoch steps on very large CICIDS2017 via stratified 400k train cap? No — use full train with batch 1024!
    bs = 1024 if len(Xtr_s) > 400_000 else 256
    if len(Xtr_s) > 400_000:
        max_epochs = 15

    in_dim = Xtr_s.shape[1]
    net = nn.Sequential(
        nn.Linear(in_dim, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Dropout(0.10),
        nn.Linear(64, n_classes),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    Xtr_t = torch.from_numpy(Xtr_s)
    ytr_t = torch.from_numpy(y_tr.astype(np.int64))
    Xva_t = torch.from_numpy(Xva_s)
    yva_t = torch.from_numpy(y_va.astype(np.int64))

    best_loss = float("inf")
    best_state = None
    patience = 5
    bad = 0
    n_tr = len(Xtr_s)

    for epoch in range(max_epochs):
        net.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            logits = net(Xtr_t[idx])
            loss = crit(logits, ytr_t[idx])
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            va_losses = []
            for s in range(0, len(Xva_s), 4096):
                vl = crit(net(Xva_t[s:s + 4096]), yva_t[s:s + 4096]).item()
                va_losses.append(vl * min(4096, len(Xva_s) - s))
            va_loss = sum(va_losses) / max(1, len(Xva_s))

        if va_loss < best_loss - 1e-4:
            best_loss = va_loss
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)

    net.eval()
    probs = np.empty((len(Xte_s), n_classes), dtype=np.float32)
    Xte_t = torch.from_numpy(Xte_s)
    with torch.no_grad():
        for s in range(0, len(Xte_s), 4096):
            logits = net(Xte_t[s:s + 4096])
            probs[s:s + 4096] = torch.softmax(logits, dim=1).numpy()
    return probs


def eval_isolation_forest(X_tr, y_tr, X_va, y_va, X_te, y_te_raw, le, seed: int):
    """Unsupervised Isolation Forest fitted strictly on BENIGN training rows."""
    benign_idx = [i for i, c in enumerate(le.classes_) if str(c).strip().lower() in BENIGN_STRINGS][0]
    X_ben_tr = X_tr[y_tr == benign_idx]
    X_ben_va = X_va[y_va == benign_idx]
    if len(X_ben_tr) > 200_000:
        idx = np.random.RandomState(seed).choice(len(X_ben_tr), 200_000, replace=False)
        X_ben_tr = X_ben_tr[idx]

    iso = IsolationForest(
        n_estimators=200,
        max_samples=min(2048, len(X_ben_tr)),
        contamination="auto",
        n_jobs=-1,
        random_state=seed,
    )
    iso.fit(X_ben_tr)

    # Higher anomaly_score = more likely attack
    te_scores = -iso.score_samples(X_te)
    va_ben_scores = -iso.score_samples(X_ben_va)
    y_te_bin = np.array([0 if str(l).strip().lower() in BENIGN_STRINGS else 1 for l in y_te_raw], dtype=np.int32)

    # Default IsolationForest boundary (decision_function < 0)
    y_pred_def = (iso.predict(X_te) == -1).astype(np.int32)
    # Also compute Val@1%-calibrated threshold for fair comparison with calibrated Role 1
    tau_1pct = float(np.quantile(va_ben_scores, 0.99))
    y_pred_cal = (te_scores >= tau_1pct).astype(np.int32)

    def _bin_stats(yp):
        tn = int(((y_te_bin == 0) & (yp == 0)).sum())
        fp = int(((y_te_bin == 0) & (yp == 1)).sum())
        fn = int(((y_te_bin == 1) & (yp == 0)).sum())
        tp = int(((y_te_bin == 1) & (yp == 1)).sum())
        return (
            100.0 * (tp + tn) / max(1, len(y_te_bin)),
            100.0 * (2 * tp) / max(1, 2 * tp + fp + fn),
            100.0 * tp / max(1, tp + fn),
            100.0 * fp / max(1, fp + tn),
        )

    b_acc, b_f1, b_rec, b_fpr = _bin_stats(y_pred_def)
    _, cal_f1, cal_rec, cal_fpr = _bin_stats(y_pred_cal)
    return {
        "acc_all_%": round(b_acc, 4),      # binary accuracy (multiclass n/a)
        "mf1_all_%": np.nan,
        "mf1_seen_%": np.nan,
        "mf1_ge500_%": np.nan,
        "bin_f1_%": round(b_f1, 4),
        "bin_rec_%": round(b_rec, 4),
        "bin_fpr_%": round(b_fpr, 4),
        "pr_auc_%": round(average_precision_score(y_te_bin, te_scores) * 100.0, 4),
        "roc_auc_%": round(roc_auc_score(y_te_bin, te_scores) * 100.0, 4),
        "tpr@1%fpr_%": round(_tpr_at_fpr(y_te_bin, te_scores, 0.01) * 100.0, 4),
        "val1pct_bin_f1_%": round(cal_f1, 4),
    }


def main():
    t_all = time.time()
    regimes = [
        ("nslkdd_official_5class_smote", "NSL-KDD Official (5-class, SMOTE)", lambda s: item1.load_raw_nslkdd("5class", s), True, [42, 43, 44, 45, 46]),
        ("unsw_official_all10_no_smote", "UNSW-NB15 Official (10-class, no SMOTE)", lambda s: item1.load_raw_unsw(s), False, [42, 43, 44, 45, 46]),
        ("nslkdd_official_native_all23_smote", "NSL-KDD Official (23-class native, SMOTE)", lambda s: item1.load_raw_nslkdd("native", s), True, [42]),
        ("cicids_chrono_60_15_25", "CICIDS2017 Chronological (60/15/25)", lambda s: load_cicids_chrono(), False, [42]),
    ]

    raw_rows = []
    for exp_id, label, loader_fn, use_smote, seeds in regimes:
        print(f"\n=== {label} ({exp_id}, seeds={seeds}) ===", flush=True)
        for seed in seeds:
            t0 = time.time()
            df_tr, df_va, df_te, lbl_col = loader_fn(seed)
            data = item1.prepare_leak_free(df_tr, df_va, df_te, lbl_col, use_smote=use_smote, random_state=seed)
            X_tr, y_tr = data["X_tr"], data["y_tr"]
            X_va, y_va = data["X_va"], data["y_va"]
            X_te, y_te_raw = data["X_te"], data["y_te_raw"]
            le = data["le"]
            n_classes = len(le.classes_)
            is_large = (len(X_tr) > 400_000)

            # 1. LightGBM
            t_m = time.time()
            m_lgb = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=n_classes,
                n_estimators=400 if is_large else 600,
                learning_rate=0.06,
                num_leaves=63,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=seed,
                verbosity=-1,
            )
            m_lgb.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            p_lgb = m_lgb.predict_proba(X_te)
            s_lgb = item1.score_proba(p_lgb, y_te_raw, le, data["tr_counts"])
            raw_rows.append({"exp_id": exp_id, "regime": label, "model": "LightGBM", "seed": seed, "train_s": round(time.time() - t_m, 1), **{k: round(v, 4) for k, v in s_lgb.items()}})
            print(f"  [seed={seed}] LightGBM   ({time.time()-t_m:5.1f}s): Acc={s_lgb['acc_all_%']:.2f} MF1={s_lgb['mf1_all_%']:.2f} BinF1={s_lgb['bin_f1_%']:.2f} PR={s_lgb['pr_auc_%']:.2f}", flush=True)
            del m_lgb, p_lgb

            # 2. CatBoost
            t_m = time.time()
            m_cb = CatBoostClassifier(
                loss_function="MultiClass",
                iterations=350 if is_large else 600,
                depth=6,
                learning_rate=0.12 if is_large else 0.10,
                random_seed=seed,
                thread_count=-1,
                verbose=False,
            )
            m_cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
            p_cb = m_cb.predict_proba(X_te)
            s_cb = item1.score_proba(p_cb, y_te_raw, le, data["tr_counts"])
            raw_rows.append({"exp_id": exp_id, "regime": label, "model": "CatBoost", "seed": seed, "train_s": round(time.time() - t_m, 1), **{k: round(v, 4) for k, v in s_cb.items()}})
            print(f"  [seed={seed}] CatBoost   ({time.time()-t_m:5.1f}s): Acc={s_cb['acc_all_%']:.2f} MF1={s_cb['mf1_all_%']:.2f} BinF1={s_cb['bin_f1_%']:.2f} PR={s_cb['pr_auc_%']:.2f}", flush=True)
            del m_cb, p_cb

            # 3. Small MLP (128 -> 64 -> K)
            t_m = time.time()
            p_mlp = fit_predict_small_mlp(X_tr, y_tr, X_va, y_va, X_te, n_classes=n_classes, seed=seed)
            s_mlp = item1.score_proba(p_mlp, y_te_raw, le, data["tr_counts"])
            raw_rows.append({"exp_id": exp_id, "regime": label, "model": "Small MLP (128-64)", "seed": seed, "train_s": round(time.time() - t_m, 1), **{k: round(v, 4) for k, v in s_mlp.items()}})
            print(f"  [seed={seed}] Small MLP  ({time.time()-t_m:5.1f}s): Acc={s_mlp['acc_all_%']:.2f} MF1={s_mlp['mf1_all_%']:.2f} BinF1={s_mlp['bin_f1_%']:.2f} PR={s_mlp['pr_auc_%']:.2f}", flush=True)
            del p_mlp

            # 4. Isolation Forest (unsupervised binary, benign-only fit)
            t_m = time.time()
            s_if = eval_isolation_forest(X_tr, y_tr, X_va, y_va, X_te, y_te_raw, le, seed=seed)
            raw_rows.append({"exp_id": exp_id, "regime": label, "model": "Isolation Forest (binary)", "seed": seed, "train_s": round(time.time() - t_m, 1), **s_if})
            print(f"  [seed={seed}] IsoForest  ({time.time()-t_m:5.1f}s): BinAcc={s_if['acc_all_%']:.2f} BinF1={s_if['bin_f1_%']:.2f} PR={s_if['pr_auc_%']:.2f} (Val@1%F1={s_if['val1pct_bin_f1_%']:.2f})", flush=True)

            del data, df_tr, df_va, df_te
            gc.collect()

    raw_df = pd.DataFrame(raw_rows)
    raw_path = os.path.join(OUT_DIR, "item2_extra_baselines_raw.csv")
    raw_df.to_csv(raw_path, index=False)

    metric_cols = ["acc_all_%", "mf1_all_%", "mf1_seen_%", "bin_f1_%", "bin_rec_%", "bin_fpr_%", "pr_auc_%", "roc_auc_%", "tpr@1%fpr_%"]
    sum_rows = []
    for (exp_id, regime, model), grp in raw_df.groupby(["exp_id", "regime", "model"], sort=False):
        srow = {"exp_id": exp_id, "regime": regime, "model": model, "n_seeds": len(grp)}
        for col in metric_cols:
            vals = grp[col].dropna()
            if len(vals) == 0:
                srow[f"{col}_mean"] = np.nan
                srow[f"{col}_sd"] = np.nan
                srow[f"{col}_fmt"] = "n/a"
            elif len(vals) == 1:
                mu = float(vals.iloc[0])
                srow[f"{col}_mean"] = round(mu, 2)
                srow[f"{col}_sd"] = np.nan
                srow[f"{col}_fmt"] = f"{mu:.2f}"
            else:
                mu = float(vals.mean())
                sd = float(vals.std(ddof=1))
                srow[f"{col}_mean"] = round(mu, 2)
                srow[f"{col}_sd"] = round(sd, 2)
                srow[f"{col}_fmt"] = f"{mu:.2f} ± {sd:.2f}"
        sum_rows.append(srow)

    sum_df = pd.DataFrame(sum_rows)
    sum_path = os.path.join(OUT_DIR, "item2_extra_baselines_summary.csv")
    sum_df.to_csv(sum_path, index=False)

    prov = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "post_hoc_exploratory": True,
        "elapsed_sec": round(time.time() - t_all, 1),
        "python": platform.python_version(),
        "lightgbm": lgb.__version__,
        "catboost": catboost.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
    }
    with open(os.path.join(OUT_DIR, "item2_provenance.json"), "w", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=2)

    print("\n=== ITEM 2 EXTRA BASELINES SUMMARY ===")
    for _, r in sum_df.iterrows():
        print(
            f"  {r['regime']:<42} | {r['model']:<25} | n={r['n_seeds']} | "
            f"Acc={r['acc_all_%_fmt']:<13} | MF1={r['mf1_all_%_fmt']:<13} | BinF1={r['bin_f1_%_fmt']:<13} | PR={r['pr_auc_%_fmt']}"
        )
    print(f"\nSaved -> {raw_path}\nSaved -> {sum_path}\nTotal elapsed: {prov['elapsed_sec']}s")


if __name__ == "__main__":
    main()
