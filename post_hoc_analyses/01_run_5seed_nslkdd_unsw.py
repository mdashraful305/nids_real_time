"""
Item 1 (Post Hoc / Exploratory):
Five-seed (42, 43, 44, 45, 46) official-split evaluation on NSL-KDD (5-class SMOTE,
23-class native SMOTE) and UNSW-NB15 (10-class no SMOTE) using the exact leak-free
preprocessing and saved Optuna hyperparameters from NIDS_Model_Train_v5_PathA.ipynb.
"""
import gc
import json
import os
import platform
import sys
import time
import warnings
import zipfile
from collections import Counter
from datetime import datetime, timezone
from functools import partial

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import LabelEncoder, RobustScaler

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
V1_DATA_DIR = os.path.join(ROOT, "colab_file", "data")
STEP2_ZIP = os.path.join(ROOT, "NIDS_Output_v5_PathA", "step2_reports.zip")
OUT_DIR = os.path.join(ROOT, "post_hoc_analyses", "results")
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
BENIGN_STRINGS = frozenset({"benign", "normal"})

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "class", "difficulty_level",
]

NSL_5CLASS_MAP = {
    "normal": "Normal",
    "apache2": "DoS", "back": "DoS", "land": "DoS", "mailbomb": "DoS",
    "neptune": "DoS", "pod": "DoS", "processtable": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "udpstorm": "DoS",
    "ipsweep": "Probe", "mscan": "Probe", "nmap": "Probe",
    "portsweep": "Probe", "saint": "Probe", "satan": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "named": "R2L", "phf": "R2L",
    "sendmail": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "worm": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    "buffer_overflow": "U2R", "httptunnel": "U2R", "loadmodule": "U2R",
    "perl": "U2R", "ps": "U2R", "rootkit": "U2R",
    "sqlattack": "U2R", "xterm": "U2R",
}


def _safe_stratified_split(df: pd.DataFrame, label_col: str, val_size: float = 0.10, random_state: int = 42):
    rng = np.random.RandomState(random_state)
    tr_idx, va_idx = [], []
    for _, grp in df.groupby(label_col, sort=True):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        if n == 1:
            tr_idx.append(idx)
        elif n < int(np.ceil(1.0 / val_size)):
            va_idx.append(idx[:1])
            tr_idx.append(idx[1:])
        else:
            n_val = max(1, int(round(n * val_size)))
            if n - n_val < 1:
                n_val = n - 1
            va_idx.append(idx[:n_val])
            tr_idx.append(idx[n_val:])
    return (
        df.loc[np.concatenate(tr_idx)].reset_index(drop=True),
        df.loc[np.concatenate(va_idx)].reset_index(drop=True),
    )


def _read_csv_clean(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            df = pd.read_csv(path, low_memory=False, encoding=enc, on_bad_lines="skip")
            df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not read CSV: {path}")


def _clean_labels(df: pd.DataFrame, expected_lbl: str) -> pd.DataFrame:
    found = next((c for c in df.columns if c.strip().lower() == expected_lbl.lower()), None)
    if found != expected_lbl:
        df = df.rename(columns={found: expected_lbl})
    df[expected_lbl] = df[expected_lbl].astype(str).str.strip()
    mask = df[expected_lbl].notna() & (~df[expected_lbl].isin(["", "nan", "NaN", "None"]))
    return df.loc[mask].reset_index(drop=True)


def load_raw_nslkdd(label_mode: str = "5class", random_state: int = 42):
    raw_dir = os.path.join(V1_DATA_DIR, "NSL-KDD")
    def _read_kdd(p):
        df = pd.read_csv(p, header=None, names=NSL_KDD_COLUMNS, sep=",", low_memory=False)
        df.dropna(how="all", inplace=True)
        for c in df.select_dtypes(include=[object, "string"]).columns:
            df[c] = df[c].astype(str).str.strip()
        if str(df.iloc[0].get("duration", "")).strip().lower() == "duration":
            df = df.iloc[1:].reset_index(drop=True)
        if "difficulty_level" in df.columns:
            df = df.drop(columns=["difficulty_level"])
        return _clean_labels(df, "class")

    df_train_full = _read_kdd(os.path.join(raw_dir, "KDDTrain+.txt"))
    df_test = _read_kdd(os.path.join(raw_dir, "KDDTest+.txt"))
    if label_mode == "5class":
        df_train_full["class"] = df_train_full["class"].map(NSL_5CLASS_MAP)
        df_test["class"] = df_test["class"].map(NSL_5CLASS_MAP)
    df_tr, df_va = _safe_stratified_split(df_train_full, "class", val_size=0.10, random_state=random_state)
    return df_tr, df_va, df_test, "class"


def load_raw_unsw(random_state: int = 42):
    raw_dir = os.path.join(V1_DATA_DIR, "UNSW-NB15")
    df_a = _read_csv_clean(os.path.join(raw_dir, "UNSW_NB15_testing-set.csv"))
    df_b = _read_csv_clean(os.path.join(raw_dir, "UNSW_NB15_training-set.csv"))
    df_train_full, df_test = (df_a, df_b) if len(df_a) > len(df_b) else (df_b, df_a)
    for d in (df_train_full, df_test):
        for col in ("id", "label"):
            if col in d.columns:
                d.drop(columns=[col], inplace=True)
    df_train_full = _clean_labels(df_train_full, "attack_cat")
    df_test = _clean_labels(df_test, "attack_cat")
    df_tr, df_va = _safe_stratified_split(df_train_full, "attack_cat", val_size=0.10, random_state=random_state)
    return df_tr, df_va, df_test, "attack_cat"


def _apply_smote_safe(X_train, y_train, random_state: int = 42):
    counts = Counter(y_train.tolist())
    majority = max(counts.values())
    eligible = [c for c, n in counts.items() if n < majority * 0.20 and n >= 6]
    if not eligible:
        return X_train, y_train
    target_size = max(int(majority * 0.30), 1000)
    sampling_strategy = {c: max(target_size, counts[c]) for c in eligible}
    k_nb = min(5, min(counts[c] for c in eligible) - 1)
    sm = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state, k_neighbors=k_nb)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    return X_res.astype(np.float32, copy=False), y_res


def prepare_leak_free(df_tr, df_va, df_te, label_col, use_smote: bool, random_state: int, max_features: int = 60):
    df_tr = df_tr.drop_duplicates(keep="first").reset_index(drop=True)
    y_tr_raw = df_tr[label_col].astype(str).to_numpy()
    y_va_raw = df_va[label_col].astype(str).to_numpy()
    y_te_raw = df_te[label_col].astype(str).to_numpy()
    tr_counts = Counter(y_tr_raw.tolist())

    le = LabelEncoder()
    y_tr = le.fit_transform(y_tr_raw)
    train_class_set = set(le.classes_.tolist())

    X_tr_df = df_tr.drop(columns=[label_col]).copy()
    X_va_df = df_va.drop(columns=[label_col]).copy()
    X_te_df = df_te.drop(columns=[label_col]).copy()

    cat_cols = [
        c for c in X_tr_df.columns
        if pd.api.types.is_object_dtype(X_tr_df[c])
        or pd.api.types.is_string_dtype(X_tr_df[c])
        or isinstance(X_tr_df[c].dtype, pd.CategoricalDtype)
    ]
    if cat_cols:
        X_tr_df = pd.get_dummies(X_tr_df, columns=cat_cols, drop_first=False, dtype=np.uint8)
        ohe_cols = list(X_tr_df.columns)
        X_va_df = pd.get_dummies(X_va_df, columns=cat_cols, drop_first=False, dtype=np.uint8).reindex(columns=ohe_cols, fill_value=0)
        X_te_df = pd.get_dummies(X_te_df, columns=cat_cols, drop_first=False, dtype=np.uint8).reindex(columns=ohe_cols, fill_value=0)

    feature_cols = list(X_tr_df.columns)
    for d in (X_tr_df, X_va_df, X_te_df):
        for c in feature_cols:
            if pd.api.types.is_bool_dtype(d[c]):
                d[c] = d[c].astype(np.uint8)
            elif not pd.api.types.is_numeric_dtype(d[c]):
                d[c] = pd.to_numeric(d[c], errors="coerce")
        d.replace([np.inf, -np.inf], np.nan, inplace=True)

    med = X_tr_df[feature_cols].median().fillna(0.0)
    X_tr_df = X_tr_df[feature_cols].fillna(med)
    X_va_df = X_va_df[feature_cols].fillna(med)
    X_te_df = X_te_df[feature_cols].fillna(med)

    tr_var = X_tr_df.var()
    const_cols = tr_var[tr_var <= 1e-9].index.tolist()
    if const_cols:
        feature_cols = [c for c in feature_cols if c not in const_cols]
        X_tr_df, X_va_df, X_te_df = X_tr_df[feature_cols], X_va_df[feature_cols], X_te_df[feature_cols]

    q_lo, q_hi = X_tr_df.quantile(0.001), X_tr_df.quantile(0.999)
    clip_cols = (q_lo < q_hi)[q_lo < q_hi].index.tolist()
    if clip_cols:
        X_tr_df[clip_cols] = X_tr_df[clip_cols].clip(lower=q_lo[clip_cols], upper=q_hi[clip_cols], axis=1)
        X_va_df[clip_cols] = X_va_df[clip_cols].clip(lower=q_lo[clip_cols], upper=q_hi[clip_cols], axis=1)
        X_te_df[clip_cols] = X_te_df[clip_cols].clip(lower=q_lo[clip_cols], upper=q_hi[clip_cols], axis=1)

    sample_corr = X_tr_df.sample(min(15_000, len(X_tr_df)), random_state=random_state)
    corr = sample_corr.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    corr_drop = [c for c in upper.columns if any(upper[c] > 0.98)]
    if corr_drop:
        feature_cols = [c for c in feature_cols if c not in corr_drop]
        X_tr_df, X_va_df, X_te_df = X_tr_df[feature_cols], X_va_df[feature_cols], X_te_df[feature_cols]

    X_tr = X_tr_df.to_numpy(dtype=np.float32)
    X_va = X_va_df.to_numpy(dtype=np.float32)
    X_te = X_te_df.to_numpy(dtype=np.float32)

    k_sel = min(max_features, X_tr.shape[1])
    if X_tr.shape[1] > k_sel:
        if len(X_tr) > 50_000:
            mi_idx = np.random.RandomState(random_state).choice(len(X_tr), 50_000, replace=False)
            X_mi, y_mi = X_tr[mi_idx], y_tr[mi_idx]
        else:
            X_mi, y_mi = X_tr, y_tr
        sel = SelectKBest(partial(mutual_info_classif, random_state=random_state), k=k_sel)
        sel.fit(X_mi, y_mi)
        mask = sel.get_support()
        feature_cols = [feature_cols[i] for i, m in enumerate(mask) if m]
        X_tr, X_va, X_te = X_tr[:, mask], X_va[:, mask], X_te[:, mask]

    scaler = RobustScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_va = scaler.transform(X_va).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)

    va_seen = np.isin(y_va_raw, list(train_class_set))
    X_va, y_va = X_va[va_seen], le.transform(y_va_raw[va_seen])

    if use_smote:
        X_tr, y_tr = _apply_smote_safe(X_tr, y_tr, random_state=random_state)

    return {
        "X_tr": X_tr, "y_tr": y_tr, "X_va": X_va, "y_va": y_va,
        "X_te": X_te, "y_te_raw": y_te_raw, "le": le,
        "tr_counts": tr_counts, "n_features": len(feature_cols),
    }


def _tpr_at_fpr(y_bin, p_attack, target_fpr):
    fpr, tpr, _ = roc_curve(y_bin, p_attack)
    idx = np.where(fpr <= target_fpr)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


def score_proba(proba, y_te_raw, le, tr_counts):
    train_classes = set(le.classes_.tolist())
    benign_idx = [i for i, c in enumerate(le.classes_) if str(c).strip().lower() in BENIGN_STRINGS][0]
    y_te_bin = np.array([0 if str(l).strip().lower() in BENIGN_STRINGS else 1 for l in y_te_raw], dtype=np.int32)
    seen_mask = np.isin(y_te_raw, list(train_classes))
    all_test_classes = sorted(set(y_te_raw.tolist()))
    seen_test_classes = sorted([c for c in all_test_classes if c in train_classes])
    ge500_classes = sorted([c for c, n in tr_counts.items() if n >= 500 and c in set(y_te_raw.tolist())])

    y_pred_raw = le.inverse_transform(np.argmax(proba, axis=1))
    p_attack = np.clip(1.0 - proba[:, benign_idx], 0.0, 1.0)
    y_pred_bin = np.array([0 if str(l).strip().lower() in BENIGN_STRINGS else 1 for l in y_pred_raw], dtype=np.int32)

    tn = int(((y_te_bin == 0) & (y_pred_bin == 0)).sum())
    fp = int(((y_te_bin == 0) & (y_pred_bin == 1)).sum())
    fn = int(((y_te_bin == 1) & (y_pred_bin == 0)).sum())
    tp = int(((y_te_bin == 1) & (y_pred_bin == 1)).sum())

    ge500_mask = np.isin(y_te_raw, ge500_classes)
    return {
        "acc_all_%": accuracy_score(y_te_raw, y_pred_raw) * 100.0,
        "mf1_all_%": f1_score(y_te_raw, y_pred_raw, labels=all_test_classes, average="macro", zero_division=0) * 100.0,
        "mf1_seen_%": f1_score(y_te_raw[seen_mask], y_pred_raw[seen_mask], labels=seen_test_classes, average="macro", zero_division=0) * 100.0,
        "mf1_ge500_%": f1_score(y_te_raw[ge500_mask], y_pred_raw[ge500_mask], labels=ge500_classes, average="macro", zero_division=0) * 100.0,
        "bin_f1_%": (2.0 * tp / max(1, 2 * tp + fp + fn)) * 100.0,
        "bin_rec_%": (tp / max(1, tp + fn)) * 100.0,
        "bin_fpr_%": (fp / max(1, fp + tn)) * 100.0,
        "pr_auc_%": average_precision_score(y_te_bin, p_attack) * 100.0,
        "roc_auc_%": roc_auc_score(y_te_bin, p_attack) * 100.0,
        "tpr@1%fpr_%": _tpr_at_fpr(y_te_bin, p_attack, 0.01) * 100.0,
    }


def load_saved_params(exp_id: str):
    with zipfile.ZipFile(STEP2_ZIP) as zf:
        d = json.loads(zf.read(f"experiments/{exp_id}/summary.json"))
    va = d["val_audit"]
    return dict(va["best_xgb_params"]), dict(va["best_rf_params"])


def main():
    t_all = time.time()
    regimes = [
        ("nslkdd_official_5class_smote", "NSL-KDD Official (5-class, SMOTE)", lambda s: load_raw_nslkdd("5class", s), True),
        ("nslkdd_official_native_all23_smote", "NSL-KDD Official (23-class native, SMOTE)", lambda s: load_raw_nslkdd("native", s), True),
        ("unsw_official_all10_no_smote", "UNSW-NB15 Official (10-class, no SMOTE)", lambda s: load_raw_unsw(s), False),
    ]

    raw_rows = []
    for exp_id, label, loader_fn, use_smote in regimes:
        xgb_base, rf_base = load_saved_params(exp_id)
        print(f"\n=== {label} ({exp_id}) ===", flush=True)
        for seed in SEEDS:
            t0 = time.time()
            df_tr, df_va, df_te, lbl_col = loader_fn(seed)
            data = prepare_leak_free(df_tr, df_va, df_te, lbl_col, use_smote=use_smote, random_state=seed)
            X_tr, y_tr = data["X_tr"], data["y_tr"]
            X_va, y_va = data["X_va"], data["y_va"]
            X_te, y_te_raw = data["X_te"], data["y_te_raw"]
            le = data["le"]
            n_classes = len(le.classes_)

            # 1. XGBoost
            xp = dict(xgb_base)
            xp["random_state"] = seed
            xp["tree_method"] = "hist"
            xp["device"] = "cpu"
            xp["n_jobs"] = -1
            xp["verbosity"] = 0
            xp["objective"] = "multi:softprob"
            xp["num_class"] = n_classes
            xp["eval_metric"] = "mlogloss"
            xp["early_stopping_rounds"] = 50
            m_xgb = xgb.XGBClassifier(**xp)
            m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

            # 2. Random Forest
            rp = dict(rf_base)
            rp["random_state"] = seed
            rp["n_jobs"] = -1
            m_rf = RandomForestClassifier(**rp)
            m_rf.fit(X_tr, y_tr)

            # 3. Validation-weighted Hybrid
            val_xgb = float(f1_score(y_va, m_xgb.predict(X_va), average="macro", zero_division=0))
            val_rf = float(f1_score(y_va, m_rf.predict(X_va), average="macro", zero_division=0))
            w_xgb = val_xgb / (val_xgb + val_rf) if (val_xgb + val_rf) > 0 else 0.5
            w_rf = 1.0 - w_xgb

            p_xgb = m_xgb.predict_proba(X_te)
            p_rf = m_rf.predict_proba(X_te)
            p_hyb = w_xgb * p_xgb + w_rf * p_rf

            for mname, proba in [("XGBoost", p_xgb), ("Random Forest", p_rf), ("Hybrid (Val-F1)", p_hyb)]:
                m = score_proba(proba, y_te_raw, le, data["tr_counts"])
                row = {
                    "exp_id": exp_id,
                    "regime": label,
                    "model": mname,
                    "seed": seed,
                    "w_xgb": round(w_xgb, 6),
                    "w_rf": round(w_rf, 6),
                    "n_features": data["n_features"],
                    **{k: round(v, 4) for k, v in m.items()},
                }
                raw_rows.append(row)

            dt = time.time() - t0
            x_row = raw_rows[-3]
            r_row = raw_rows[-2]
            h_row = raw_rows[-1]
            print(
                f"  seed={seed} ({dt:.1f}s) | "
                f"XGB Acc={x_row['acc_all_%']:.2f} MF1={x_row['mf1_all_%']:.2f} PR={x_row['pr_auc_%']:.2f} | "
                f"RF Acc={r_row['acc_all_%']:.2f} MF1={r_row['mf1_all_%']:.2f} | "
                f"HYB Acc={h_row['acc_all_%']:.2f} MF1={h_row['mf1_all_%']:.2f}",
                flush=True,
            )
            del data, m_xgb, m_rf
            gc.collect()

    raw_df = pd.DataFrame(raw_rows)
    raw_path = os.path.join(OUT_DIR, "item1_5seed_nslkdd_unsw_raw.csv")
    raw_df.to_csv(raw_path, index=False)

    # Summary (mean +/- sample SD, ddof=1)
    metric_cols = [
        "acc_all_%", "mf1_all_%", "mf1_seen_%", "mf1_ge500_%",
        "bin_f1_%", "bin_rec_%", "bin_fpr_%", "pr_auc_%", "roc_auc_%", "tpr@1%fpr_%"
    ]
    sum_rows = []
    for (exp_id, regime, model), grp in raw_df.groupby(["exp_id", "regime", "model"], sort=False):
        srow = {"exp_id": exp_id, "regime": regime, "model": model, "n_seeds": len(grp)}
        for col in metric_cols:
            mu = float(grp[col].mean())
            sd = float(grp[col].std(ddof=1))
            srow[f"{col}_mean"] = round(mu, 2)
            srow[f"{col}_sd"] = round(sd, 2)
            srow[f"{col}_fmt"] = f"{mu:.2f} ± {sd:.2f}"
        sum_rows.append(srow)

    sum_df = pd.DataFrame(sum_rows)
    sum_path = os.path.join(OUT_DIR, "item1_5seed_nslkdd_unsw_summary.csv")
    sum_df.to_csv(sum_path, index=False)

    prov = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "post_hoc_exploratory": True,
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t_all, 1),
        "python": platform.python_version(),
        "xgboost": xgb.__version__,
        "sklearn": sklearn.__version__,
        "cpu_count": os.cpu_count(),
        "note": "Reuses exact official-split leak-free preprocessing and seed-42 Optuna hyperparameters from NIDS_Model_Train_v5_PathA.ipynb across 5 seeds (42-46).",
    }
    with open(os.path.join(OUT_DIR, "item1_provenance.json"), "w", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=2)

    print("\n=== SUMMARY (Mean ± SD across 5 seeds) ===")
    for _, r in sum_df.iterrows():
        print(
            f"  {r['regime']:<42} | {r['model']:<15} | "
            f"Acc={r['acc_all_%_fmt']} | MF1_All={r['mf1_all_%_fmt']} | "
            f"BinF1={r['bin_f1_%_fmt']} | PR-AUC={r['pr_auc_%_fmt']}"
        )
    print(f"\nSaved -> {raw_path}\nSaved -> {sum_path}\nTotal elapsed: {prov['elapsed_sec']}s")


if __name__ == "__main__":
    main()
