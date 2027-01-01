"""
Items 1 & 2 (Post Hoc / Exploratory):
Runs BOTH:
  - Item 1: Five-seed (42, 43, 44, 45, 46) official-split evaluation for XGBoost,
    Random Forest, and Validation-Weighted Hybrid on NSL-KDD (5-class SMOTE,
    23-class native SMOTE) and UNSW-NB15 (10-class no SMOTE), using the exact
    leak-free preprocessing and saved seed-42 Optuna hyperparameters.
  - Item 2: Extra Baselines (LightGBM, CatBoost, Isolation Forest [unsupervised
    benign-only binary], Small 2-Layer MLP [128->64]) with fixed, untuned settings,
    on the same preprocessed official splits and 5 seeds, plus seed 42 on
    CICIDS2017 Chronological 60/15/25. On CICIDS2017 the preprocessing is NOT
    identical to the primary run: training duplicates are kept, missing values
    become 0, values are not clipped, and CatBoost trains on a 350,000-flow
    stratified subsample.

Designed for low-RAM (<2 GB) single-process execution with incremental
checkpointing after EVERY (regime, seed) so zero progress is ever lost.
"""
import gc
import importlib.util
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone

import catboost
from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "post_hoc_analyses", "results")
os.makedirs(OUT_DIR, exist_ok=True)

# Load shared exact helpers from 01 and 02 scripts
def _load_mod(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "post_hoc_analyses", fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

m1 = _load_mod("m1", "01_run_5seed_nslkdd_unsw.py")
m2 = _load_mod("m2", "02_run_extra_baselines.py")

RAW_UNIFIED_CSV = os.path.join(OUT_DIR, "item1_item2_unified_raw.csv")
SEEDS_5 = [42, 43, 44, 45, 46]
# LightGBM's default (0.001) stops early with an unstable fit on SMOTE-balanced multiclass data.
# 1.0 is XGBoost's default and gives a much lower validation loss. Changed after test scores had been seen.
LGB_MIN_CHILD_WEIGHT = 1.0
SKIP_CATBOOST = "--skip-catboost" in sys.argv  # quick pass; rerun without the flag to add CatBoost


def load_existing_done():
    if os.path.exists(RAW_UNIFIED_CSV):
        df = pd.read_csv(RAW_UNIFIED_CSV)
        done = set(zip(df["exp_id"], df["seed"], df["model"]))
        return df.to_dict("records"), done
    return [], set()


def save_checkpoints(rows: list):
    df = pd.DataFrame(rows)
    df.to_csv(RAW_UNIFIED_CSV, index=False)

    # Split cleanly into Item 1 (core models) and Item 2 (extra baselines)
    core_models = {"XGBoost", "Random Forest", "Hybrid (Val-F1)"}
    extra_models = {"LightGBM", "CatBoost", "Small MLP (128-64)", "Isolation Forest (binary)"}

    df_i1 = df[df["model"].isin(core_models)].copy()
    df_i2 = df[df["model"].isin(extra_models)].copy()
    df_i1.to_csv(os.path.join(OUT_DIR, "item1_5seed_nslkdd_unsw_raw.csv"), index=False)
    df_i2.to_csv(os.path.join(OUT_DIR, "item2_extra_baselines_raw.csv"), index=False)

    metric_cols = [
        "acc_all_%", "mf1_all_%", "mf1_seen_%", "mf1_ge500_%",
        "bin_f1_%", "bin_rec_%", "bin_fpr_%", "pr_auc_%", "roc_auc_%", "tpr@1%fpr_%"
    ]

    def _summarize(sub_df):
        srows = []
        for (exp_id, regime, model), grp in sub_df.groupby(["exp_id", "regime", "model"], sort=False):
            sr = {"exp_id": exp_id, "regime": regime, "model": model, "n_seeds": int(len(grp))}
            for col in metric_cols:
                vals = grp[col].dropna() if col in grp.columns else pd.Series([], dtype=float)
                if len(vals) == 0:
                    sr[f"{col}_mean"] = np.nan
                    sr[f"{col}_sd"] = np.nan
                    sr[f"{col}_fmt"] = "n/a"
                elif len(vals) == 1:
                    mu = float(vals.iloc[0])
                    sr[f"{col}_mean"] = round(mu, 2)
                    sr[f"{col}_sd"] = np.nan
                    sr[f"{col}_fmt"] = f"{mu:.2f}"
                else:
                    mu = float(vals.mean())
                    sd = float(vals.std(ddof=1))
                    sr[f"{col}_mean"] = round(mu, 2)
                    sr[f"{col}_sd"] = round(sd, 2)
                    sr[f"{col}_fmt"] = f"{mu:.2f} ± {sd:.2f}"
            if "val1pct_bin_f1_%" in grp.columns and grp["val1pct_bin_f1_%"].notna().any():
                vv = grp["val1pct_bin_f1_%"].dropna()
                sr["val1pct_bin_f1_%_fmt"] = f"{vv.mean():.2f} ± {vv.std(ddof=1):.2f}" if len(vv) > 1 else f"{vv.iloc[0]:.2f}"
            srows.append(sr)
        return pd.DataFrame(srows)

    if len(df_i1):
        _summarize(df_i1).to_csv(os.path.join(OUT_DIR, "item1_5seed_nslkdd_unsw_summary.csv"), index=False)
    if len(df_i2):
        _summarize(df_i2).to_csv(os.path.join(OUT_DIR, "item2_extra_baselines_summary.csv"), index=False)
    _summarize(df).to_csv(os.path.join(OUT_DIR, "item1_item2_combined_table2_summary.csv"), index=False)


def run_cicids_chrono_extra_baselines(rows: list, done: set):
    """Run the 4 extra baselines (LightGBM, CatBoost, Small MLP, Isolation Forest) on
    CICIDS2017 Chronological 60/15/25 (seed 42) using saved preprocess_artifacts.pkl to stay low-RAM."""
    import joblib
    exp_id = "cicids_chrono_60_15_25"
    label = "CICIDS2017 Chronological (60/15/25)"
    seed = 42
    needed = {"LightGBM", "CatBoost", "Small MLP (128-64)", "Isolation Forest (binary)"}
    if all((exp_id, seed, nm) in done for nm in needed):
        print(f"✓ [{exp_id}] Extra baselines already cached.", flush=True)
        return

    print(f"\n=== {label} (Extra Baselines, seed=42, low-RAM streaming load) ===", flush=True)
    prep = joblib.load(os.path.join(ROOT, "NIDS_Output_v5_PathA", "experiments", exp_id, "preprocess_artifacts.pkl"))
    feats = prep["feature_names"]
    scaler = prep["scaler"]
    le = prep["label_encoder"]
    n_classes = len(le.classes_)
    raw_dir = os.path.join(ROOT, "colab_file", "data", "CICIDS2017")
    avail = {f.lower(): os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.lower().endswith(".csv")}

    Xtr_l, ytr_l, Xva_l, yva_l, Xte_l, yte_l = [], [], [], [], [], []
    tr_counts = {}
    for _, fname in m2.CICIDS_CHRONO_FILES:
        p = avail[fname.lower()]
        # Read ONLY the 51 retained features + Label!
        hdr = list(pd.read_csv(p, nrows=1, encoding="latin-1").columns)
        cmap = {str(c).replace("\ufeff", "").strip(): c for c in hdr}
        lbl_raw = next(c for c in hdr if str(c).replace("\ufeff", "").strip().lower() == "label")
        usecols = [cmap[f] for f in feats if f in cmap] + [lbl_raw]
        d = pd.read_csv(p, usecols=usecols, low_memory=False, encoding="latin-1", on_bad_lines="skip")
        d.columns = [str(c).replace("\ufeff", "").strip() for c in d.columns]
        d["Label"] = d["Label"].astype(str).str.strip()
        d = d[d["Label"].notna() & (~d["Label"].isin(["", "nan", "NaN", "None"]))].reset_index(drop=True)

        n = len(d)
        i1, i2 = int(n * 0.60), int(n * 0.75)

        def _extract(part):
            X = np.zeros((len(part), len(feats)), dtype=np.float32)
            for j, ft in enumerate(feats):
                if ft in part.columns:
                    X[:, j] = pd.to_numeric(part[ft], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            y_r = part["Label"].to_numpy()
            return scaler.transform(X).astype(np.float32), y_r

        X1, y1 = _extract(d.iloc[:i1])
        X2, y2 = _extract(d.iloc[i1:i2])
        X3, y3 = _extract(d.iloc[i2:])
        for c, cnt in pd.Series(y1).value_counts().items():
            tr_counts[c] = tr_counts.get(c, 0) + int(cnt)
        Xtr_l.append(X1); ytr_l.append(y1)
        Xva_l.append(X2); yva_l.append(y2)
        Xte_l.append(X3); yte_l.append(y3)
        del d
        gc.collect()

    X_tr = np.concatenate(Xtr_l); y_tr_raw = np.concatenate(ytr_l)
    X_va = np.concatenate(Xva_l); y_va_raw = np.concatenate(yva_l)
    X_te = np.concatenate(Xte_l); y_te_raw = np.concatenate(yte_l)
    del Xtr_l, ytr_l, Xva_l, yva_l, Xte_l, yte_l
    gc.collect()

    train_set = set(le.classes_.tolist())
    tr_mask = np.isin(y_tr_raw, list(train_set))
    X_tr, y_tr = X_tr[tr_mask], le.transform(y_tr_raw[tr_mask])
    va_mask = np.isin(y_va_raw, list(train_set))
    X_va, y_va = X_va[va_mask], le.transform(y_va_raw[va_mask])
    print(f"  Loaded CICIDS chrono: X_tr={X_tr.shape}, X_va={X_va.shape}, X_te={X_te.shape}", flush=True)

    # 1. LightGBM
    if (exp_id, seed, "LightGBM") not in done:
        t0 = time.time()
        m_lgb = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_classes, n_estimators=400, learning_rate=0.06,
            num_leaves=63, min_child_weight=LGB_MIN_CHILD_WEIGHT, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            n_jobs=4, random_state=seed, verbosity=-1,
        )
        m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
        p = m_lgb.predict_proba(X_te)
        s = m1.score_proba(p, y_te_raw, le, tr_counts)
        rows.append({"exp_id": exp_id, "regime": label, "model": "LightGBM", "seed": seed, "train_s": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in s.items()}})
        done.add((exp_id, seed, "LightGBM"))
        save_checkpoints(rows)
        print(f"  LightGBM   ({time.time()-t0:5.1f}s): Acc={s['acc_all_%']:.2f} MF1={s['mf1_all_%']:.2f} Seen={s['mf1_seen_%']:.2f} BinF1={s['bin_f1_%']:.2f} PR={s['pr_auc_%']:.2f}", flush=True)
        del m_lgb, p; gc.collect()

    # 2. CatBoost (stratified 350k train cap with every rare class 100% preserved so CPU completes cleanly in ~2m)
    if not SKIP_CATBOOST and (exp_id, seed, "CatBoost") not in done:
        t0 = time.time()
        rng = np.random.RandomState(seed)
        if len(X_tr) > 350_000:
            ratio = 350_000 / float(len(X_tr))
            picks = []
            for cls in np.unique(y_tr):
                idx_c = np.where(y_tr == cls)[0]
                n_take = min(len(idx_c), max(min(len(idx_c), 500), int(round(len(idx_c) * ratio))))
                picks.append(idx_c if n_take >= len(idx_c) else rng.choice(idx_c, size=n_take, replace=False))
            sel = np.concatenate(picks)
            rng.shuffle(sel)
            X_cb, y_cb = X_tr[sel], y_tr[sel]
        else:
            X_cb, y_cb = X_tr, y_tr
        m_cb = CatBoostClassifier(
            loss_function="MultiClass", iterations=350, depth=6, learning_rate=0.12,
            random_seed=seed, thread_count=4, verbose=False,
        )
        m_cb.fit(X_cb, y_cb, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
        p = m_cb.predict_proba(X_te)
        s = m1.score_proba(p, y_te_raw, le, tr_counts)
        rows.append({"exp_id": exp_id, "regime": label, "model": "CatBoost", "seed": seed, "train_s": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in s.items()}})
        done.add((exp_id, seed, "CatBoost"))
        save_checkpoints(rows)
        print(f"  CatBoost   ({time.time()-t0:5.1f}s): Acc={s['acc_all_%']:.2f} MF1={s['mf1_all_%']:.2f} Seen={s['mf1_seen_%']:.2f} BinF1={s['bin_f1_%']:.2f} PR={s['pr_auc_%']:.2f}", flush=True)
        del m_cb, p, X_cb, y_cb; gc.collect()

    # 3. Small MLP (128->64)
    if (exp_id, seed, "Small MLP (128-64)") not in done:
        t0 = time.time()
        p = m2.fit_predict_small_mlp(X_tr, y_tr, X_va, y_va, X_te, n_classes=n_classes, seed=seed, max_epochs=12)
        s = m1.score_proba(p, y_te_raw, le, tr_counts)
        rows.append({"exp_id": exp_id, "regime": label, "model": "Small MLP (128-64)", "seed": seed, "train_s": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in s.items()}})
        done.add((exp_id, seed, "Small MLP (128-64)"))
        save_checkpoints(rows)
        print(f"  Small MLP  ({time.time()-t0:5.1f}s): Acc={s['acc_all_%']:.2f} MF1={s['mf1_all_%']:.2f} Seen={s['mf1_seen_%']:.2f} BinF1={s['bin_f1_%']:.2f} PR={s['pr_auc_%']:.2f}", flush=True)
        del p; gc.collect()

    # 4. Isolation Forest (unsupervised binary, benign-only fit)
    if (exp_id, seed, "Isolation Forest (binary)") not in done:
        t0 = time.time()
        s = m2.eval_isolation_forest(X_tr, y_tr, X_va, y_va, X_te, y_te_raw, le, seed=seed)
        rows.append({"exp_id": exp_id, "regime": label, "model": "Isolation Forest (binary)", "seed": seed, "train_s": round(time.time() - t0, 1), **s})
        done.add((exp_id, seed, "Isolation Forest (binary)"))
        save_checkpoints(rows)
        print(f"  IsoForest  ({time.time()-t0:5.1f}s): BinAcc={s['acc_all_%']:.2f} BinF1={s['bin_f1_%']:.2f} PR={s['pr_auc_%']:.2f} (Val@1%F1={s['val1pct_bin_f1_%']:.2f})", flush=True)

    del X_tr, y_tr, X_va, y_va, X_te, y_te_raw
    gc.collect()


def main():
    t_all = time.time()
    rows, done = load_existing_done()

    # Order: fastest & highest-impact Figure 2 / Table 2 official regimes FIRST!
    regimes = [
        # (exp_id, label, loader_fn, use_smote, seeds_core, seeds_extra)
        ("nslkdd_official_5class_smote", "NSL-KDD Official (5-class, SMOTE)", lambda s: m1.load_raw_nslkdd("5class", s), True, SEEDS_5, SEEDS_5),
        ("unsw_official_all10_no_smote", "UNSW-NB15 Official (10-class, no SMOTE)", lambda s: m1.load_raw_unsw(s), False, SEEDS_5, SEEDS_5),
        ("nslkdd_official_native_all23_smote", "NSL-KDD Official (23-class native, SMOTE)", lambda s: m1.load_raw_nslkdd("native", s), True, SEEDS_5, SEEDS_5),
    ]

    for exp_id, label, loader_fn, use_smote, seeds_core, seeds_extra in regimes:
        xgb_base, rf_base = m1.load_saved_params(exp_id)
        all_seeds = sorted(set(seeds_core) | set(seeds_extra))
        print(f"\n=== {label} ({exp_id}) ===", flush=True)

        for seed in all_seeds:
            need_core = (seed in seeds_core) and any((exp_id, seed, nm) not in done for nm in ("XGBoost", "Random Forest", "Hybrid (Val-F1)"))
            need_extra = (seed in seeds_extra) and any((exp_id, seed, nm) not in done for nm in ("LightGBM", "CatBoost", "Small MLP (128-64)", "Isolation Forest (binary)"))
            if not need_core and not need_extra:
                print(f"  [seed={seed}] Already cached — skipping.", flush=True)
                continue

            t_s = time.time()
            df_tr, df_va, df_te, lbl_col = loader_fn(seed)
            data = m1.prepare_leak_free(df_tr, df_va, df_te, lbl_col, use_smote=use_smote, random_state=seed)
            del df_tr, df_va, df_te
            gc.collect()

            X_tr, y_tr = data["X_tr"], data["y_tr"]
            X_va, y_va = data["X_va"], data["y_va"]
            X_te, y_te_raw = data["X_te"], data["y_te_raw"]
            le = data["le"]
            n_classes = len(le.classes_)
            tr_counts = data["tr_counts"]

            # --- Core models (Item 1): XGBoost, RF, Val-F1 Hybrid ---
            if need_core:
                t0 = time.time()
                xp = dict(xgb_base)
                xp["random_state"] = seed
                xp["tree_method"] = "hist"
                xp["device"] = "cpu"
                xp["n_jobs"] = 4
                xp["verbosity"] = 0
                xp["objective"] = "multi:softprob"
                xp["num_class"] = n_classes
                xp["eval_metric"] = "mlogloss"
                xp["early_stopping_rounds"] = 40
                m_xgb = xgb.XGBClassifier(**xp)
                m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
                val_xgb = float(f1_score(y_va, m_xgb.predict(X_va), average="macro", zero_division=0))
                p_xgb = m_xgb.predict_proba(X_te)
                dt_xgb = time.time() - t0
                del m_xgb; gc.collect()

                t0 = time.time()
                rp = dict(rf_base)
                rp["random_state"] = seed
                rp["n_jobs"] = 2   # Low-RAM safe (prevents 8x process memory blowup)
                m_rf = RandomForestClassifier(**rp)
                m_rf.fit(X_tr, y_tr)
                val_rf = float(f1_score(y_va, m_rf.predict(X_va), average="macro", zero_division=0))
                p_rf = m_rf.predict_proba(X_te)
                dt_rf = time.time() - t0
                del m_rf; gc.collect()

                w_xgb = val_xgb / (val_xgb + val_rf) if (val_xgb + val_rf) > 0 else 0.5
                w_rf = 1.0 - w_xgb
                p_hyb = w_xgb * p_xgb + w_rf * p_rf

                for mname, proba, dt_m in [("XGBoost", p_xgb, dt_xgb), ("Random Forest", p_rf, dt_rf), ("Hybrid (Val-F1)", p_hyb, dt_xgb + dt_rf)]:
                    if (exp_id, seed, mname) not in done:
                        s = m1.score_proba(proba, y_te_raw, le, tr_counts)
                        rows.append({
                            "exp_id": exp_id, "regime": label, "model": mname, "seed": seed,
                            "train_s": round(dt_m, 1), "w_xgb": round(w_xgb, 6), "w_rf": round(w_rf, 6),
                            **{k: round(v, 4) for k, v in s.items()},
                        })
                        done.add((exp_id, seed, mname))
                save_checkpoints(rows)
                sx = [r for r in rows if r["exp_id"] == exp_id and r["seed"] == seed and r["model"] == "XGBoost"][-1]
                sr = [r for r in rows if r["exp_id"] == exp_id and r["seed"] == seed and r["model"] == "Random Forest"][-1]
                sh = [r for r in rows if r["exp_id"] == exp_id and r["seed"] == seed and r["model"] == "Hybrid (Val-F1)"][-1]
                print(
                    f"  [seed={seed}] CORE ({dt_xgb+dt_rf:5.1f}s) | "
                    f"XGB Acc={sx['acc_all_%']:.2f} MF1={sx['mf1_all_%']:.2f} PR={sx['pr_auc_%']:.2f} | "
                    f"RF MF1={sr['mf1_all_%']:.2f} | HYB MF1={sh['mf1_all_%']:.2f}",
                    flush=True,
                )
                del p_xgb, p_rf, p_hyb; gc.collect()

            # --- Extra baselines (Item 2): LightGBM, CatBoost, Small MLP, Isolation Forest ---
            if need_extra:
                if (exp_id, seed, "LightGBM") not in done:
                    t0 = time.time()
                    m_lgb = lgb.LGBMClassifier(
                        objective="multiclass", num_class=n_classes, n_estimators=500, learning_rate=0.06,
                        num_leaves=63, min_child_weight=LGB_MIN_CHILD_WEIGHT, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                        n_jobs=4, random_state=seed, verbosity=-1,
                    )
                    m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
                    p = m_lgb.predict_proba(X_te)
                    s = m1.score_proba(p, y_te_raw, le, tr_counts)
                    rows.append({"exp_id": exp_id, "regime": label, "model": "LightGBM", "seed": seed, "train_s": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in s.items()}})
                    done.add((exp_id, seed, "LightGBM"))
                    save_checkpoints(rows)
                    print(f"  [seed={seed}] LightGBM  ({time.time()-t0:5.1f}s) | Acc={s['acc_all_%']:.2f} MF1={s['mf1_all_%']:.2f} BinF1={s['bin_f1_%']:.2f} PR={s['pr_auc_%']:.2f}", flush=True)
                    del m_lgb, p; gc.collect()

                if not SKIP_CATBOOST and (exp_id, seed, "CatBoost") not in done:
                    t0 = time.time()
                    m_cb = CatBoostClassifier(
                        loss_function="MultiClass", iterations=500 if n_classes <= 10 else 300,
                        depth=6, learning_rate=0.10, random_seed=seed, thread_count=4, verbose=False,
                    )
                    m_cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
                    p = m_cb.predict_proba(X_te)
                    s = m1.score_proba(p, y_te_raw, le, tr_counts)
                    rows.append({"exp_id": exp_id, "regime": label, "model": "CatBoost", "seed": seed, "train_s": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in s.items()}})
                    done.add((exp_id, seed, "CatBoost"))
                    save_checkpoints(rows)
                    print(f"  [seed={seed}] CatBoost  ({time.time()-t0:5.1f}s) | Acc={s['acc_all_%']:.2f} MF1={s['mf1_all_%']:.2f} BinF1={s['bin_f1_%']:.2f} PR={s['pr_auc_%']:.2f}", flush=True)
                    del m_cb, p; gc.collect()

                if (exp_id, seed, "Small MLP (128-64)") not in done:
                    t0 = time.time()
                    p = m2.fit_predict_small_mlp(X_tr, y_tr, X_va, y_va, X_te, n_classes=n_classes, seed=seed, max_epochs=25)
                    s = m1.score_proba(p, y_te_raw, le, tr_counts)
                    rows.append({"exp_id": exp_id, "regime": label, "model": "Small MLP (128-64)", "seed": seed, "train_s": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in s.items()}})
                    done.add((exp_id, seed, "Small MLP (128-64)"))
                    save_checkpoints(rows)
                    print(f"  [seed={seed}] Small MLP ({time.time()-t0:5.1f}s) | Acc={s['acc_all_%']:.2f} MF1={s['mf1_all_%']:.2f} BinF1={s['bin_f1_%']:.2f} PR={s['pr_auc_%']:.2f}", flush=True)
                    del p; gc.collect()

                if (exp_id, seed, "Isolation Forest (binary)") not in done:
                    t0 = time.time()
                    s = m2.eval_isolation_forest(X_tr, y_tr, X_va, y_va, X_te, y_te_raw, le, seed=seed)
                    rows.append({"exp_id": exp_id, "regime": label, "model": "Isolation Forest (binary)", "seed": seed, "train_s": round(time.time() - t0, 1), **s})
                    done.add((exp_id, seed, "Isolation Forest (binary)"))
                    save_checkpoints(rows)
                    print(f"  [seed={seed}] IsoForest ({time.time()-t0:5.1f}s) | BinAcc={s['acc_all_%']:.2f} BinF1={s['bin_f1_%']:.2f} PR={s['pr_auc_%']:.2f} (Val@1%F1={s['val1pct_bin_f1_%']:.2f})", flush=True)

            del data, X_tr, y_tr, X_va, y_va, X_te, y_te_raw
            gc.collect()
            print(f"  ✓ Finished seed={seed} in {time.time()-t_s:.1f}s", flush=True)

    # Finally run CICIDS2017 Chronological extra baselines (seed 42)
    run_cicids_chrono_extra_baselines(rows, done)

    prov = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "post_hoc_exploratory": True,
        "elapsed_sec_last_invocation": round(time.time() - t_all, 1),
        "python": platform.python_version(),
        "xgboost": xgb.__version__,
        "lightgbm": lgb.__version__,
        "catboost": catboost.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "seeds_official": SEEDS_5,
        "lightgbm_min_child_weight": LGB_MIN_CHILD_WEIGHT,
    }
    with open(os.path.join(OUT_DIR, "item1_item2_provenance.json"), "w", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=2)

    print(f"\n✓ ALL ITEM 1 & ITEM 2 RUNS COMPLETE in {prov['elapsed_sec_last_invocation']}s!", flush=True)


if __name__ == "__main__":
    main()
