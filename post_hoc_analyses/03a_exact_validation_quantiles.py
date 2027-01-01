"""
Item 3a (Post Hoc / Exploratory): exact LODO validation quantiles.

Rebuilds the ORIGINAL seed-42 validation split and train-only preprocessing of
NIDS_Step2b_Calibration_and_Shortcuts.ipynb (cells 2-3), then takes every
threshold tau_q from benign VALIDATION flows only. The earlier version of
03_sensitivity_sweeps.py re-drew a random 10% of benign flows, most of which
were training flows.

The rebuild is accepted only if it reproduces the validation count and the two
published thresholds (q = 1% and q = 0.1%) in lodo_calibrated_thresholds.json.

Low RAM: features are streamed to on-disk arrays in a temporary cache folder.
Usage: python 03a_exact_validation_quantiles.py [--cache DIR]
Output: results/item3_lodo_quantiles_used.json, results/item3_quantile_reproduction_check.csv
"""
import argparse
import json
import os
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "colab_file", "data", "CICIDS2017")
EXP = os.path.join(ROOT, "NIDS_Output_v5_PathA", "experiments")
RES = os.path.join(ROOT, "post_hoc_analyses", "results")
QUANTILES = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]
FILES = [  # order matters: it fixes the row index that the seeded split shuffles
    ("monday", "Monday-WorkingHours.pcap_ISCX.csv"),
    ("tuesday", "Tuesday-WorkingHours.pcap_ISCX.csv"),
    ("wednesday", "Wednesday-workingHours.pcap_ISCX.csv"),
    ("thursday", "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"),
    ("thursday", "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"),
    ("friday", "Friday-WorkingHours-Morning.pcap_ISCX.csv"),
    ("friday", "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"),
    ("friday", "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"),
]
DAYS = ["tuesday", "wednesday", "thursday", "friday"]


def cache_file(job):
    k, fname, feats, cache = job
    done = os.path.join(cache, f"{k}.done")
    if os.path.exists(done):
        return k
    X, H, Y = [], [], []
    with open(os.path.join(cache, f"{k}.f64"), "wb") as fh:
        for ch in pd.read_csv(os.path.join(RAW, fname), encoding="latin-1", low_memory=False,
                              on_bad_lines="skip", chunksize=100_000):
            ch.columns = [str(c).replace("\ufeff", "").strip() for c in ch.columns]
            lab = ch["Label"].astype(str).str.strip()
            keep = ch["Label"].notna() & ~lab.isin(["", "nan", "NaN", "None"])
            ch, lab = ch[keep], lab[keep]
            num = ch.drop(columns=["Label"]).apply(pd.to_numeric, errors="coerce").astype(np.float64)
            num["Label"] = lab
            H.append(pd.util.hash_pandas_object(num, index=False).to_numpy())
            Y.append((lab == "BENIGN").to_numpy())
            num[feats].to_numpy(np.float64).tofile(fh)
    np.save(os.path.join(cache, f"{k}_h.npy"), np.concatenate(H))
    np.save(os.path.join(cache, f"{k}_y.npy"), np.concatenate(Y))
    open(done, "w").close()
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "nids_item3_cache"))
    cache = ap.parse_args().cache
    os.makedirs(cache, exist_ok=True)
    prep = {d: joblib.load(os.path.join(EXP, f"cicids_lodo_{d}", "preprocess_artifacts.pkl")) for d in DAYS}
    feats = sorted(set().union(*[p["feature_names"] for p in prep.values()]))
    with ProcessPoolExecutor(2) as ex:
        list(ex.map(cache_file, [(k, f, feats, cache) for k, (_, f) in enumerate(FILES)]))

    saved = json.load(open(os.path.join(ROOT, "NIDS_Output_v5_PathA", "step2b_reports",
                                        "lodo_calibrated_thresholds.json"), encoding="utf-8"))
    out, check = {}, []
    for day in DAYS:
        ks = [k for k, (d, _) in enumerate(FILES) if d != day]
        ben = np.concatenate([np.load(os.path.join(cache, f"{k}_y.npy")) for k in ks])
        hsh = np.concatenate([np.load(os.path.join(cache, f"{k}_h.npy")) for k in ks])
        mm = [np.memmap(os.path.join(cache, f"{k}.f64"), np.float64, "r").reshape(-1, len(feats)) for k in ks]

        # Same call order as _safe_stratified_split: BENIGN is the first sorted label.
        idx = np.flatnonzero(ben)
        np.random.RandomState(42).shuffle(idx)
        val = idx[: int(round(len(idx) * 0.10))]
        # Attack validation rows are not needed for benign quantiles; they stay in the pool that
        # sets medians/clip bounds. The reproduction check below measures the effect of that.
        train = np.ones(len(ben), bool)
        train[val] = False
        tr = np.flatnonzero(train)
        tr = tr[np.sort(np.unique(hsh[tr], return_index=True)[1])]

        names = prep[day]["feature_names"]
        Xv = np.empty((len(val), len(names)), np.float32)
        for j, f in enumerate(names):
            c = np.concatenate([np.asarray(m[:, feats.index(f)]) for m in mm])
            c[~np.isfinite(c)] = np.nan
            t = c[tr]
            med = np.nanmedian(t)
            med = 0.0 if np.isnan(med) else med
            t[np.isnan(t)] = med
            lo, hi = np.quantile(t, [0.001, 0.999])
            v = np.where(np.isnan(c[val]), med, c[val])
            Xv[:, j] = np.clip(v, lo, hi) if lo < hi else v
        model = joblib.load(os.path.join(EXP, f"cicids_lodo_{day}", "xgboost.pkl"))
        bi = [str(c).upper() for c in prep[day]["label_encoder"].classes_].index("BENIGN")
        p = np.clip(1.0 - model.predict_proba(prep[day]["scaler"].transform(Xv).astype(np.float32))[:, bi], 0, 1)
        out[day] = {str(q): float(np.quantile(p, 1.0 - q)) for q in QUANTILES}

        ref = saved[day]["xgboost"]
        for q, key in ((0.01, "tau_val_fpr_1pct"), (0.001, "tau_val_fpr_0.1pct")):
            rel = abs(out[day][str(q)] - ref[key]) / ref[key]
            check.append({"day": day, "q": q, "val_benign_n": len(p), "published_val_benign_n": ref["val_benign_n"],
                          "rebuilt_tau": out[day][str(q)], "published_tau": ref[key], "relative_diff": rel})
        print(day, check[-2], check[-1], flush=True)
    ck = pd.DataFrame(check)
    ck.to_csv(os.path.join(RES, "item3_quantile_reproduction_check.csv"), index=False)
    assert (ck.val_benign_n == ck.published_val_benign_n).all(), "validation split not reproduced"
    assert (ck.relative_diff < 0.02).all(), "published thresholds not reproduced within 2%"
    # Keep the published values where they exist, so the primary operating point is unchanged.
    for d in DAYS:
        out[d]["0.01"] = saved[d]["xgboost"]["tau_val_fpr_1pct"]
        out[d]["0.001"] = saved[d]["xgboost"]["tau_val_fpr_0.1pct"]
    json.dump(out, open(os.path.join(RES, "item3_lodo_quantiles_used.json"), "w"), indent=2)
    print("Saved exact validation quantiles.")


if __name__ == "__main__":
    main()
