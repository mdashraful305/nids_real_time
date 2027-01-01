"""Tuned LightGBM, CatBoost, MLP and Isolation Forest (post hoc). Rules: PROTOCOL.md.

Reads 01_run_5seed_nslkdd_unsw.py and 02_run_extra_baselines.py; changes neither.
  --phase check   rerun untuned seed-42 baselines and compare with the saved values
  --phase trial   3 search trials + 1 full fit per model, timing only, no test scores
  --phase full    tuning and final fits; finished steps are skipped on restart
"""
import argparse, gc, importlib.util, json, os, platform, sys, time, traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PARTB = os.path.dirname(HERE)


def _mod(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PARTB, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m1 = _mod("m1", "01_run_5seed_nslkdd_unsw.py")
m2 = _mod("m2", "02_run_extra_baselines.py")

import catboost, joblib, lightgbm as lgb, optuna, sklearn, torch
import torch.nn as nn
from catboost import CatBoostClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler

SCALERS = []  # keeps the scaler that prepare_leak_free fits, which it does not return


class _KeptScaler(m1.RobustScaler):
    def fit_transform(self, X, y=None):
        SCALERS.append(self)
        return super().fit_transform(X, y)


m1.RobustScaler = _KeptScaler
optuna.logging.set_verbosity(optuna.logging.WARNING)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NCPU = os.cpu_count()
SEARCH_CAP, TIMEOUT = 100_000, 3600
EXPS = {
    "nslkdd_official_5class_smote": (lambda s: m1.load_raw_nslkdd("5class", s), True, [42, 43, 44, 45, 46]),
    "unsw_official_all10_no_smote": (lambda s: m1.load_raw_unsw(s), False, [42, 43, 44, 45, 46]),
    "nslkdd_official_native_all23_smote": (lambda s: m1.load_raw_nslkdd("native", s), True, [42, 43, 44, 45, 46]),
    "cicids_chrono_60_15_25": (lambda s: m2.load_cicids_chrono(), False, [42]),
}
MODELS = ["LightGBM", "CatBoost", "MLP", "Isolation Forest"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get_data(exp, seed):
    cache = os.path.join("/content/cache", f"{exp}_{seed}.joblib")
    if os.path.exists(cache):
        return joblib.load(cache)
    loader, smote, _ = EXPS[exp]
    t = time.time()
    parts = loader(seed)
    d = m1.prepare_leak_free(*parts, use_smote=smote, random_state=seed)
    del parts
    gc.collect()
    if exp.startswith("cicids"):
        n, k = len(d["X_tr"]), d["n_features"]
        assert (n, k) == (1_543_322, 51), f"CICIDS2017 preprocessing differs from the main run: {n} rows, {k} features"
        # Same fitted medians as the main run's saved scaler: same features, same order, same training rows.
        ref = json.load(open(os.path.join(HERE, "reference.json"), encoding="utf-8"))["cicids_scaler_center"]
        assert np.allclose(SCALERS[-1].center_, ref, rtol=1e-4, atol=1e-6), "CICIDS2017 scaler differs from the main run"
    os.makedirs("/content/cache", exist_ok=True)
    joblib.dump(d, cache)
    log(f"data {exp} seed {seed}: train {d['X_tr'].shape} val {d['X_va'].shape} test {d['X_te'].shape} ({time.time()-t:.0f}s)")
    return d


def search_slice(X, y, cap=SEARCH_CAP, random_state=42):
    """Copy of _safe_search_slice in the main notebook."""
    if len(X) <= cap:
        return X, y
    rng = np.random.RandomState(random_state)
    ratio = cap / float(len(X))
    picked = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        k = min(len(idx), max(min(len(idx), 5), int(round(len(idx) * ratio))))
        picked.append(idx if k >= len(idx) else rng.choice(idx, size=k, replace=False))
    sel = np.concatenate(picked)
    rng.shuffle(sel)
    return X[sel], y[sel]


# ---------- models: each fit_* returns a function X -> class probabilities (or anomaly score) ----------
def fit_lgb(p, X, y, Xv, yv, k, seed, stop):
    m = lgb.LGBMClassifier(objective="multiclass", num_class=k, subsample_freq=1, n_jobs=NCPU,
                           random_state=seed, verbosity=-1, **p)
    m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(stop, verbose=False)])
    return m.predict_proba


def fit_cb(p, X, y, Xv, yv, k, seed, stop):
    kw = dict(task_type="GPU", devices="0", border_count=254) if DEV == "cuda" else dict(thread_count=NCPU)
    m = CatBoostClassifier(loss_function="MultiClass", random_seed=seed, verbose=False,
                           allow_writing_files=False, **kw, **p)
    m.fit(X, y, eval_set=(Xv, yv), early_stopping_rounds=stop, verbose=False)
    return m.predict_proba


def fit_mlp(p, X, y, Xv, yv, k, seed, stop):
    """Same input scaling, layers and stopping rule as fit_predict_small_mlp, with tunable settings."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    ss = StandardScaler()
    prep0 = lambda A: np.arcsinh(np.clip(A, -1e6, 1e6)).astype(np.float32)
    ss.fit(prep0(X))
    prep = lambda A: torch.from_numpy(np.clip(ss.transform(prep0(A)), -10, 10).astype(np.float32)).to(DEV)
    Xt, yt = prep(X), torch.from_numpy(y.astype(np.int64)).to(DEV)
    Xvt, yvt = prep(Xv), torch.from_numpy(yv.astype(np.int64)).to(DEV)
    h1, h2, dr, bs = p["hidden1"], p["hidden2"], p["dropout"], p["batch_size"]
    net = nn.Sequential(nn.Linear(X.shape[1], h1), nn.BatchNorm1d(h1), nn.ReLU(), nn.Dropout(dr),
                        nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.ReLU(), nn.Dropout(dr), nn.Linear(h2, k)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"])
    crit = nn.CrossEntropyLoss()
    best, state, bad = float("inf"), None, 0
    for _ in range(15 if len(X) > 400_000 else 25):
        net.train()
        perm = torch.randperm(len(Xt), device=DEV)
        for s in range(0, len(Xt), bs):
            i = perm[s:s + bs]
            if len(i) < 2:
                continue
            opt.zero_grad()
            crit(net(Xt[i]), yt[i]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = sum(crit(net(Xvt[s:s + 65536]), yvt[s:s + 65536]).item() * len(yvt[s:s + 65536])
                     for s in range(0, len(Xvt), 65536)) / len(Xvt)
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {a: b.clone() for a, b in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    if state:
        net.load_state_dict(state)
    net.eval()

    def proba(A):
        T = prep(A)
        with torch.no_grad():
            return np.concatenate([torch.softmax(net(T[s:s + 65536]), 1).cpu().numpy() for s in range(0, len(T), 65536)])
    return proba


def benign_index(le):
    return [i for i, c in enumerate(le.classes_) if str(c).strip().lower() in m1.BENIGN_STRINGS][0]


def fit_iso(p, X, y, b, seed):
    Xb = X[y == b]
    if len(Xb) > 200_000:
        Xb = Xb[np.random.RandomState(seed).choice(len(Xb), 200_000, replace=False)]
    p = dict(p, max_samples=min(p["max_samples"], len(Xb)))
    return IsolationForest(contamination="auto", n_jobs=-1, random_state=seed, **p).fit(Xb)


FITS = {"LightGBM": fit_lgb, "CatBoost": fit_cb, "MLP": fit_mlp}


def suggest(model, t):
    if model == "LightGBM":
        return dict(n_estimators=t.suggest_int("n_estimators", 300, 1000, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    num_leaves=t.suggest_int("num_leaves", 15, 255, log=True),
                    min_child_weight=t.suggest_int("min_child_weight", 1, 10),
                    min_child_samples=t.suggest_int("min_child_samples", 5, 100),
                    subsample=t.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.6, 1.0),
                    reg_alpha=t.suggest_float("reg_alpha", 0.0, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 0.0, 2.0))
    if model == "CatBoost":
        return dict(iterations=t.suggest_int("iterations", 300, 1000, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    depth=t.suggest_int("depth", 4, 10),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
                    random_strength=t.suggest_float("random_strength", 0.0, 2.0),
                    bagging_temperature=t.suggest_float("bagging_temperature", 0.0, 1.0))
    if model == "MLP":
        return dict(hidden1=t.suggest_categorical("hidden1", [64, 128, 256]),
                    hidden2=t.suggest_categorical("hidden2", [32, 64, 128]),
                    learning_rate=t.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                    weight_decay=t.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                    dropout=t.suggest_float("dropout", 0.0, 0.4),
                    batch_size=t.suggest_categorical("batch_size", [256, 512, 1024]))
    return dict(n_estimators=t.suggest_int("n_estimators", 100, 500, step=50),
                max_samples=t.suggest_int("max_samples", 256, 8192, log=True),
                max_features=t.suggest_float("max_features", 0.5, 1.0))


def fit_and_validate(model, p, X, y, d, seed, stop):
    """Fit on (X, y); return the model and its validation score."""
    Xv, yv, le = d["X_va"], d["y_va"], d["le"]
    if model == "Isolation Forest":
        b = benign_index(le)
        m = fit_iso(p, X, y, b, seed)
        return m, float(average_precision_score((yv != b).astype(int), -m.score_samples(Xv)))
    f = FITS[model](p, X, y, Xv, yv, len(le.classes_), seed, stop)
    return f, float(f1_score(yv, np.argmax(f(Xv), 1), average="macro", zero_division=0))


def tune(model, d, n_trials, trials_csv):
    Xs, ys = search_slice(d["X_tr"], d["y_tr"])
    hist = []

    def obj(t):
        t0 = time.time()
        p = suggest(model, t)
        _, v = fit_and_validate(model, p, Xs, ys, d, 42, 20)
        hist.append({"trial": t.number, "val_score": v, "seconds": round(time.time() - t0, 1), **p})
        pd.DataFrame(hist).to_csv(trials_csv, index=False)
        log(f"    {model} trial {t.number}: val {v*100:.2f} ({hist[-1]['seconds']}s)")
        return v

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(obj, n_trials=n_trials, timeout=TIMEOUT)
    return st.best_params, float(st.best_value), hist, len(Xs)


def test_scores(model, f, d):
    yr, le = d["y_te_raw"], d["le"]
    if model != "Isolation Forest":
        return m1.score_proba(f(d["X_te"]), yr, le, d["tr_counts"])
    b = benign_index(le)
    yb = np.array([0 if str(l).strip().lower() in m1.BENIGN_STRINGS else 1 for l in yr])
    sc = -f.score_samples(d["X_te"])
    tau = np.quantile(-f.score_samples(d["X_va"][d["y_va"] == b]), 0.99)

    def st(yp):
        tp, fp = ((yb == 1) & yp).sum(), ((yb == 0) & yp).sum()
        fn, tn = ((yb == 1) & ~yp).sum(), ((yb == 0) & ~yp).sum()
        return 100 * (tp + tn) / len(yb), 100 * 2 * tp / max(1, 2 * tp + fp + fn), 100 * tp / max(1, tp + fn), 100 * fp / max(1, fp + tn)
    a, f1, r, fpr = st(sc > -f.offset_)
    return {"acc_all_%": a, "mf1_all_%": np.nan, "mf1_seen_%": np.nan, "mf1_ge500_%": np.nan, "bin_f1_%": f1,
            "bin_rec_%": r, "bin_fpr_%": fpr, "pr_auc_%": average_precision_score(yb, sc) * 100,
            "roc_auc_%": m2.roc_auc_score(yb, sc) * 100, "tpr@1%fpr_%": m2._tpr_at_fpr(yb, sc, 0.01) * 100,
            "val1pct_bin_f1_%": st(sc >= tau)[1]}


def provenance(out):
    json.dump({"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
               "sklearn": sklearn.__version__, "lightgbm": lgb.__version__, "catboost": catboost.__version__,
               "optuna": optuna.__version__, "torch": torch.__version__, "cpus": NCPU,
               "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
               "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)},
              open(os.path.join(out, "provenance.json"), "w"), indent=2)


def phase_check(exps, out):
    ref = json.load(open(os.path.join(HERE, "reference.json"), encoding="utf-8"))["untuned"]
    rows = []
    for exp in exps:
        d = get_data(exp, 42)
        k = len(d["le"].classes_)
        args = (d["X_tr"], d["y_tr"], d["X_va"], d["y_va"])
        for model in MODELS:
            t = time.time()
            if model == "LightGBM":
                f = fit_lgb(dict(n_estimators=500, learning_rate=0.06, num_leaves=63, min_child_weight=1.0,
                                 subsample=0.8, colsample_bytree=0.8), *args, k, 42, 40)
                s = test_scores(model, f, d)
            elif model == "CatBoost":
                s = test_scores(model, fit_cb(dict(iterations=500, depth=6, learning_rate=0.10), *args, k, 42, 40), d)
            elif model == "MLP":
                f = m2.fit_predict_small_mlp(*args, d["X_te"], n_classes=k, seed=42, max_epochs=25)
                s = m1.score_proba(f, d["y_te_raw"], d["le"], d["tr_counts"])
            else:
                s = test_scores(model, fit_iso(dict(n_estimators=200, max_samples=2048), d["X_tr"], d["y_tr"], benign_index(d["le"]), 42), d)
            for met in ("acc_all_%", "mf1_all_%", "bin_f1_%", "pr_auc_%"):
                r = ref[exp][model].get(met)
                if r is None:
                    continue
                tol = max(1.0, 2 * r["sd"])
                rows.append({"exp_id": exp, "model": model, "metric": met, "laptop_seed42": r["seed42"], "colab": round(s[met], 4),
                             "diff": round(s[met] - r["seed42"], 4), "tolerance": round(tol, 2), "pass": bool(abs(s[met] - r["seed42"]) <= tol)})
            pd.DataFrame(rows).to_csv(os.path.join(out, "check_seed42.csv"), index=False)
            log(f"check {exp} {model} done ({time.time()-t:.0f}s)")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    log("CHECK", "PASSED" if all(r["pass"] for r in rows) else "FAILED")


def phase_trial(exps, out):
    rows = []
    for exp in exps:
        d = get_data(exp, 42)
        for model in MODELS:
            p, v, hist, n = tune(model, d, 3, os.path.join(out, f"{exp}_{model.replace(' ', '_')}.csv"))
            t = time.time()
            fit_and_validate(model, p, d["X_tr"], d["y_tr"], d, 42, 50 if exp.startswith("cicids") else 40)
            rows.append({"exp_id": exp, "model": model, "search_rows": n, "mean_trial_s": round(np.mean([h["seconds"] for h in hist]), 1),
                         "max_trial_s": max(h["seconds"] for h in hist), "full_fit_s": round(time.time() - t, 1), "full_fits": len(EXPS[exp][2])})
            pd.DataFrame(rows).to_csv(os.path.join(out, "timing.csv"), index=False)
            log("trial", rows[-1])
        del d
        gc.collect()
    log("TRIAL FINISHED")


def phase_full(exps, out):
    raw = os.path.join(out, "tuned_baselines_raw.csv")
    rows = pd.read_csv(raw).to_dict("records") if os.path.exists(raw) else []
    done = {(r["exp_id"], r["model"], r["seed"]) for r in rows}
    for exp in exps:
        for model in MODELS:
            tag = f"{exp}_{model.replace(' ', '_')}"
            pf = os.path.join(out, f"best_{tag}.json")
            if not os.path.exists(pf):
                p, v, hist, n = tune(model, get_data(exp, 42), 30, os.path.join(out, f"trials_{tag}.csv"))
                json.dump({"exp_id": exp, "model": model, "best_params": p, "best_val_score": v, "trials_finished": len(hist),
                           "search_rows": n, "search_seconds": round(sum(h["seconds"] for h in hist))}, open(pf, "w"), indent=2)
            p = json.load(open(pf))["best_params"]
            for seed in EXPS[exp][2]:
                if (exp, model, seed) in done:
                    continue
                d = get_data(exp, seed)
                t = time.time()
                f, v = fit_and_validate(model, p, d["X_tr"], d["y_tr"], d, seed, 50 if exp.startswith("cicids") else 40)
                s = test_scores(model, f, d)
                rows.append({"exp_id": exp, "model": model, "seed": seed, "train_s": round(time.time() - t, 1), "val_score": v,
                             **{a: round(float(b), 4) for a, b in s.items()}})
                pd.DataFrame(rows).to_csv(raw + ".tmp", index=False)
                os.replace(raw + ".tmp", raw)
                log(f"final {exp} {model} seed {seed} saved ({rows[-1]['train_s']}s)")
                del d, f
                gc.collect()
    log("FULL RUN FINISHED")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--phase", choices=["check", "trial", "full"], required=True)
    a.add_argument("--exps", default=",".join(EXPS))
    a = a.parse_args()
    out = os.path.join(HERE, "results", a.phase)
    os.makedirs(out, exist_ok=True)
    provenance(out)
    log(f"phase {a.phase} device {DEV} cpus {NCPU}")
    try:
        {"check": phase_check, "trial": phase_trial, "full": phase_full}[a.phase](a.exps.split(","), out)
    except Exception:
        traceback.print_exc()
        log("STOPPED WITH ERROR")
        sys.exit(1)
