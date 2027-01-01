"""
Item 3 (Post Hoc / Exploratory):
Clean Four-Day Replay Sensitivity Sweep on the EXACT 1,964 60-second windows
(319 attack, 1,645 benign) from Table 5 (pooled_per_window_clean_knone_raw_1.5b.csv).

Reproduces Table 5 to the exact single window:
  - Universal-family argmax (r = 3%): TP = 76, FP = 1, FN = 243, TN = 1644
    (23.82% recall, 38.38% F1, 0.06% FPR)
  - Calibrated q = 1% (r = 3%):       TP = 265, FP = 231, FN = 54, TN = 1414
    (83.07% recall, 65.03% F1, 14.04% FPR)

Sweeps:
  - Validation-benign calibration quantile: q in {0.1%, 0.25%, 0.5%, 1.0%, 2.0%, 5.0%} + argmax
  - Detector window attack-fraction rule:   r in {1%, 2%, 3%, 4%, 5%, 7.5%, 10%}

Note on window size:
  The four-day CICIDS2017 flow CSVs carry 1-minute quantized timestamps, so sub-minute
  window sizing (10 s vs. 20 s vs. 60 s) is NOT fabricated from those CSVs and is
  omitted here. linux_testbed_scripts/09_export_live_window_scores.py runs the
  10/20/60 s sweep on the December captures, whose flow CSVs are not in this repository.

Run 03a_exact_validation_quantiles.py first: it writes the thresholds this script reads.

Outputs:
  - post_hoc_analyses/results/item3_trackb_60s_quantile_rule_sweep.csv
  - post_hoc_analyses/figures/Figure_B_Sensitivity_Recall_vs_FPH.{pdf,svg,png}
"""
import gc
import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "colab_file", "nids_role3"))
from src.ingestion.cicflow_reader import build_feature_lookup, resolve_feature
from src.engine.label_map import UNIVERSAL_LABEL_MAP, BENIGN_FAMILY

OUT_RES = os.path.join(ROOT, "post_hoc_analyses", "results")
OUT_FIG = os.path.join(ROOT, "post_hoc_analyses", "figures")
os.makedirs(OUT_RES, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

DAYS = ["tuesday", "wednesday", "thursday", "friday"]
CICIDS_RAW_DIR = os.path.join(ROOT, "colab_file", "data", "CICIDS2017")
TRACKB_FLOW_DIR = os.path.join(ROOT, "colab_file", "nids_role3", "data", "cicflow_csv_labelled")
EXP_DIR = os.path.join(ROOT, "NIDS_Output_v5_PathA", "experiments")
POOLED_WIN_CSV = os.path.join(ROOT, "NIDS_Output_v5_PathA", "step3_reports", "pooled_per_window_clean_knone_raw_1.5b.csv")

CICIDS_DAY_FILES = {
    "monday":    ["Monday-WorkingHours.pcap_ISCX.csv"],
    "tuesday":   ["Tuesday-WorkingHours.pcap_ISCX.csv"],
    "wednesday": ["Wednesday-workingHours.pcap_ISCX.csv"],
    "thursday":  ["Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
                  "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"],
    "friday":    ["Friday-WorkingHours-Morning.pcap_ISCX.csv",
                  "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
                  "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"],
}

QUANTILES = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]
WINDOW_RULES = [0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10]


def _read_header(path: str):
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            df0 = pd.read_csv(path, nrows=1, encoding=enc)
            return list(df0.columns), enc
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Failed to read header of {path}")


def _resolve_needed_cols(raw_cols: list, feature_names: list, extra_targets: list):
    stripped_map = {str(c).replace("\ufeff", "").strip(): c for c in raw_cols}
    lookup = build_feature_lookup(list(stripped_map.keys()))
    feat_to_raw = {}
    for feat in feature_names:
        s = resolve_feature(feat, lookup)
        if s is not None:
            feat_to_raw[feat] = stripped_map[s]
    extras = {}
    for t in extra_targets:
        found = next((c for c in raw_cols if str(c).replace("\ufeff", "").strip().lower() == t.lower()), None)
        if found is not None:
            extras[t] = found
    usecols = sorted(set(list(feat_to_raw.values()) + list(extras.values())))
    return usecols, feat_to_raw, extras


def _universal_argmax_is_attack(raw_proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Replicate UniversalEnsemble.predict_proba_from_dataset: sum sub-class probabilities
    within each universal family before argmax."""
    fam_names = []
    fam_map_idx = []
    for cls in classes:
        fam = UNIVERSAL_LABEL_MAP.get(str(cls), str(cls))
        if fam not in fam_names:
            fam_names.append(fam)
        fam_map_idx.append(fam_names.index(fam))
    benign_fam_idx = fam_names.index(BENIGN_FAMILY)
    uni_proba = np.zeros((len(raw_proba), len(fam_names)), dtype=np.float32)
    for j, fi in enumerate(fam_map_idx):
        uni_proba[:, fi] += raw_proba[:, j]
    return (np.argmax(uni_proba, axis=1) != benign_fam_idx).astype(np.int8)


def score_day_on_official_windows(day: str, model, prep: dict, benign_idx: int, win_df_day: pd.DataFrame):
    """Score every flow in CICIDS2017_{day}_flows.csv and assign to the EXACT official
    60-second windows [window_start, window_start + 60 s] from pooled_per_window."""
    p_csv = os.path.join(TRACKB_FLOW_DIR, f"CICIDS2017_{day}_flows.csv")
    feats = prep["feature_names"]
    scaler = prep["scaler"]
    classes = prep["label_encoder"].classes_
    raw_cols, enc = _read_header(p_csv)
    usecols, feat_to_raw, extras = _resolve_needed_cols(raw_cols, feats, ["Timestamp", "Label"])
    ts_raw = extras["Timestamp"]

    # Official sorted window start epochs and ground truth labels
    w_df = win_df_day.copy()
    w_df["w_ts"] = pd.to_datetime(w_df["window_start"], utc=True, format="ISO8601")
    w_df.sort_values("w_ts", inplace=True)
    w_starts = (w_df["w_ts"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    w_gt = w_df["y_true"].to_numpy(dtype=bool)
    n_w = len(w_starts)

    # Exact timestamp map: CICIDS2017_{day}_flows.csv timestamps equal w_starts exactly (within 1 ms)
    ts_list, p_list, arg_list = [], [], []
    for chunk in pd.read_csv(p_csv, usecols=usecols, chunksize=100_000, low_memory=False, encoding=enc, on_bad_lines="skip"):
        ts = pd.to_datetime(chunk[ts_raw], utc=True, format="ISO8601", errors="coerce")
        valid = ts.notna().to_numpy()
        if not valid.any():
            continue
        sub = chunk.loc[valid]
        ts_sec = (ts.loc[valid] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)

        X = np.zeros((len(sub), len(feats)), dtype=np.float32)
        for i, feat in enumerate(feats):
            rc = feat_to_raw.get(feat)
            if rc is not None:
                X[:, i] = pd.to_numeric(sub[rc], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        X_sc = scaler.transform(X).astype(np.float32)
        pr = model.predict_proba(X_sc)
        p_atk = np.clip(1.0 - pr[:, benign_idx], 0.0, 1.0).astype(np.float32)
        arg_atk = _universal_argmax_is_attack(pr, classes)

        ts_list.append(ts_sec)
        p_list.append(p_atk)
        arg_list.append(arg_atk)
        del sub, X, X_sc, pr

    ts_all = np.concatenate(ts_list)
    p_all = np.concatenate(p_list)
    arg_all = np.concatenate(arg_list)

    # Assign each flow to its official window [w_starts[k], w_starts[k] + 60.0)
    idx = np.searchsorted(w_starts, ts_all, side="right") - 1
    in_win = (idx >= 0) & (idx < n_w) & ((ts_all - w_starts[np.clip(idx, 0, n_w - 1)]) < 60.0)
    # Match exact pipeline behavior: inclusive upper bound when timestamp sits on window_start
    idx_v = idx[in_win]
    p_v = p_all[in_win]
    arg_v = arg_all[in_win]
    counts = np.bincount(idx_v, minlength=n_w).astype(np.float64)

    del ts_list, p_list, arg_list, ts_all, p_all, arg_all
    gc.collect()
    return {
        "day": day,
        "n_w": n_w,
        "w_gt": w_gt,
        "counts": counts,
        "idx_v": idx_v,
        "p_v": p_v,
        "arg_v": arg_v,
        "n_flows_matched": int(len(idx_v)),
        "official_r1_cal": w_df["r1_cal"].to_numpy(dtype=bool),
        "official_r1_argmax": w_df["r1_argmax"].to_numpy(dtype=bool),
    }


def make_figure(df_sweep, r_cal):
    # ── Publication-Grade Vector Figure (Recall vs. FP/h + F1 vs. Window Rule) ──
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.7), constrained_layout=True)

    q_styles = [
        ("argmax",   "#4B5563", "X", ":",  "Default universal argmax (no calib.)"),
        ("q=0.001",  "#7C3AED", "v", "-.", "Benign val $q = 0.1\\%$"),
        ("q=0.0025", "#2563EB", "^", "--", "Benign val $q = 0.25\\%$"),
        ("q=0.005",  "#0891B2", "s", "-",  "Benign val $q = 0.5\\%$"),
        ("q=0.01",   "#1F77B4", "D", "-",  "Benign val $q = 1.0\\%$ (primary)"),
        ("q=0.02",   "#EA580C", "o", "--", "Benign val $q = 2.0\\%$"),
        ("q=0.05",   "#DC2626", "P", ":",  "Benign val $q = 5.0\\%$"),
    ]

    # Panel (a): Attack-Window Recall (%) vs. False Positives per Benign Hour (FP/h)
    for qm, col, mk, ls, lbl in q_styles:
        sub = df_sweep[df_sweep["quantile_mode"] == qm].sort_values("window_rule_%")
        ax1.plot(sub["fp_per_benign_hour"], sub["recall_%"], color=col, marker=mk, linestyle=ls,
                 linewidth=1.75, markersize=5.0, label=lbl)

    op = r_cal
    best_row = df_sweep.loc[df_sweep["f1_%"].idxmax()]
    ax1.scatter([op["fp_per_benign_hour"]], [op["recall_%"]], color="#111111", marker="*", s=190, zorder=10,
                label=f"Primary ($q=1\\%, r=3\\%$): Rec={op['recall_%']:.1f}%, {op['fp_per_benign_hour']:.1f} FP/h")
    ax1.scatter([best_row["fp_per_benign_hour"]], [best_row["recall_%"]], color="#1D4ED8", marker="*", s=160,
                facecolors="white", linewidths=1.6, zorder=10,
                label=f"Highest F1, chosen on test data ($q={float(best_row['quantile_mode'][2:])*100:g}\\%$, $r={best_row['window_rule_%']:.0f}\\%$): F1={best_row['f1_%']:.1f}%")

    # Cleanly annotate r=1%, 3%, 10% along q=0.25% curve
    sub_best = df_sweep[df_sweep["quantile_mode"] == "q=0.0025"]
    for rv, dx, dy in [(1.0, -78, 8), (3.0, -84, 3), (10.0, -84, -3)]:
        rr = sub_best[sub_best["window_rule_%"] == rv].iloc[0]
        ax1.annotate(f"$q$=0.25%, $r$={rv:.0f}%", (rr["fp_per_benign_hour"], rr["recall_%"]),
                     textcoords="offset points", xytext=(dx, dy), fontsize=7.3, color="#2563EB", fontweight="bold")

    ax1.set_xscale("symlog", linthresh=1.0)
    ax1.set_xlabel("False-Positive Windows per Benign Hour (27.4 h, symlog scale)")
    ax1.set_ylabel("Pooled Out-of-Day Attack Window Recall (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) Attack-Window Recall vs. False Positives per Benign Hour\n(Sweeping Quantile $q$ and Window Rule $r = 1\\%\\to 10\\%$)", fontweight="bold")
    ax1.grid(True, which="both", linestyle=":", alpha=0.38)

    # Panel (b): Window-Level F1 (%) vs. Window Rule r (%) Across Quantiles
    for qm, col, mk, ls, lbl in q_styles:
        sub = df_sweep[df_sweep["quantile_mode"] == qm].sort_values("window_rule_%")
        ax2.plot(sub["window_rule_%"], sub["f1_%"], color=col, marker=mk, linestyle=ls,
                 linewidth=1.75, markersize=5.0, label=lbl)

    ax2.axvline(3.0, color="#6B7280", linestyle="--", linewidth=1.1, alpha=0.8, label="Primary window rule ($r = 3\\%$)")
    ax2.scatter([op["window_rule_%"]], [op["f1_%"]], color="#111111", marker="*", s=190, zorder=10)
    ax2.annotate(f"Primary: F1={op['f1_%']:.1f}%", (op["window_rule_%"], op["f1_%"]),
                 xytext=(0.75, 79.5), textcoords="data", fontsize=7.6, color="#111111", fontweight="bold",
                 bbox=dict(fc="white", ec="none", pad=1.0), arrowprops=dict(arrowstyle="-", color="#111111", lw=0.8))
    ax2.annotate(f"Highest (test-selected): F1={best_row['f1_%']:.1f}% (q={float(best_row['quantile_mode'][2:])*100:g}%)",
                 (best_row["window_rule_%"], best_row["f1_%"]),
                 textcoords="offset points", xytext=(8, 6), fontsize=7.6, color="#1D4ED8", fontweight="bold")

    ax2.set_xlabel("Detector Window Attack-Fraction Rule $r$ (%)")
    ax2.set_ylabel("Pooled Out-of-Day Attack Window F1 (%)")
    ax2.set_xlim(0.5, 10.5)
    ax2.set_ylim(0, 85)
    ax2.set_title("(b) Attack-Window F1 Sensitivity Across Window Rule $r$\n(Four-Day Out-of-Day Replay, $W = 60$ s, $1{,}964$ Windows)", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.38)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    extra = [(h, l) for h, l in zip(h2, l2) if l not in l1]
    fig.legend(h1 + [h for h, _ in extra], l1 + [l for _, l in extra], loc="outside lower center",
               ncol=4, frameon=False, fontsize=7.6)

    fig.suptitle(
        "Post-Hoc Sensitivity Sweeps on the Four-Day Out-of-Day Replay (1,964 Sixty-Second Windows; 319 Attack, 1,645 Benign)",
        fontsize=10.5, fontweight="bold"
    )

    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUT_FIG, f"Figure_B_Sensitivity_Recall_vs_FPH.{ext}"),
                    dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    t_start = time.time()
    p_cal_json = os.path.join(ROOT, "NIDS_Output_v5_PathA", "step2b_reports", "lodo_calibrated_thresholds.json")
    saved_cal = json.load(open(p_cal_json, encoding="utf-8"))
    df_pooled = pd.read_csv(POOLED_WIN_CSV)
    assert len(df_pooled) == 1964, f"Expected 1,964 official windows, got {len(df_pooled)}"

    day_data = {}
    # Exact seed-42 benign-validation thresholds, rebuilt and checked by 03a_exact_validation_quantiles.py
    taus_by_day = json.load(open(os.path.join(OUT_RES, "item3_lodo_quantiles_used.json"), encoding="utf-8"))
    for d in DAYS:
        assert taus_by_day[d]["0.01"] == saved_cal[d]["xgboost"]["tau_val_fpr_1pct"]

    for day in DAYS:
        t0 = time.time()
        d_dir = os.path.join(EXP_DIR, f"cicids_lodo_{day}")
        model = joblib.load(os.path.join(d_dir, "xgboost.pkl"))
        prep = joblib.load(os.path.join(d_dir, "preprocess_artifacts.pkl"))
        le = prep["label_encoder"]
        benign_idx = [i for i, c in enumerate(le.classes_) if str(c).strip().upper() == "BENIGN"][0]

        taus = taus_by_day[day]

        win_df_day = df_pooled[df_pooled["day"] == day]
        scored = score_day_on_official_windows(day, model, prep, benign_idx, win_df_day)
        day_data[day] = scored

        # Verify exact match against official r1_cal and r1_argmax at r=3%
        cal_frac = np.bincount(scored["idx_v"], weights=(scored["p_v"] >= taus["0.01"]).astype(np.int8), minlength=scored["n_w"]) / np.maximum(1.0, scored["counts"])
        arg_frac = np.bincount(scored["idx_v"], weights=scored["arg_v"], minlength=scored["n_w"]) / np.maximum(1.0, scored["counts"])
        cal_match = int(((cal_frac >= 0.03) == scored["official_r1_cal"]).sum())
        arg_match = int(((arg_frac >= 0.03) == scored["official_r1_argmax"]).sum())
        print(
            f"  ✓ {day:<10}: {scored['n_w']} windows ({scored['n_flows_matched']:>8,} flows) in {time.time()-t0:.1f}s | "
            f"match vs official: r1_cal={cal_match}/{scored['n_w']}, r1_argmax={arg_match}/{scored['n_w']}",
            flush=True,
        )
        del model, prep
        gc.collect()

    # ── Vectorized Sweep on the Exact 1,964 Official 60 s Windows ──
    W = 60
    benign_hours = 1645 * W / 3600.0  # 27.42 h, same definition as Section 3.5 of the paper
    sweep_rows = []
    q_modes = [(f"q={q}", q) for q in QUANTILES] + [("argmax", None)]

    for q_label, q_val in q_modes:
        day_det_fracs = {}
        for day in DAYS:
            sc = day_data[day]
            flag = sc["arg_v"] if q_val is None else (sc["p_v"] >= taus_by_day[day][str(q_val)]).astype(np.int8)
            day_det_fracs[day] = np.bincount(sc["idx_v"], weights=flag, minlength=sc["n_w"]) / np.maximum(1.0, sc["counts"])

        for r_det in WINDOW_RULES:
            tp = fp = fn = tn = 0
            for day in DAYS:
                gt_win = day_data[day]["w_gt"]
                pred_win = (day_det_fracs[day] >= r_det)
                tp += int((gt_win & pred_win).sum())
                fp += int((~gt_win & pred_win).sum())
                fn += int((gt_win & ~pred_win).sum())
                tn += int((~gt_win & ~pred_win).sum())

            prec = 100.0 * tp / max(1, tp + fp)
            rec = 100.0 * tp / max(1, tp + fn)
            f1 = 100.0 * (2 * tp) / max(1, 2 * tp + fp + fn)
            fpr = 100.0 * fp / max(1, fp + tn)
            fph = fp / benign_hours

            sweep_rows.append({
                "window_s": W,
                "quantile_mode": q_label,
                "q_val": q_val if q_val is not None else -1.0,
                "window_rule_%": round(r_det * 100.0, 2),
                "total_windows": tp + fp + fn + tn,
                "gt_attack_windows": tp + fn,
                "gt_benign_windows": fp + tn,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision_%": round(prec, 2),
                "recall_%": round(rec, 2),
                "f1_%": round(f1, 2),
                "fpr_%": round(fpr, 2),
                "fp_per_benign_hour": round(fph, 2),
            })

    df_sweep = pd.DataFrame(sweep_rows)
    out_csv = os.path.join(OUT_RES, "item3_trackb_60s_quantile_rule_sweep.csv")
    df_sweep.to_csv(out_csv, index=False)

    # Hard verification against Table 5
    r_cal = df_sweep[(df_sweep["quantile_mode"] == "q=0.01") & (df_sweep["window_rule_%"] == 3.0)].iloc[0]
    r_arg = df_sweep[(df_sweep["quantile_mode"] == "argmax") & (df_sweep["window_rule_%"] == 3.0)].iloc[0]
    assert (r_cal["tp"], r_cal["fp"], r_arg["tp"], r_arg["fp"]) == (265, 231, 76, 1), "Table 5 not reproduced"
    print("\n=== TABLE 5 EXACT MATCH VERIFICATION (1,964 windows, W=60 s, r=3%) ===")
    print(f"  q=1%   : TP={r_cal['tp']} FP={r_cal['fp']} FN={r_cal['fn']} TN={r_cal['tn']} | Rec={r_cal['recall_%']:.2f}% F1={r_cal['f1_%']:.2f}% FP/h={r_cal['fp_per_benign_hour']:.2f}")
    print(f"  argmax : TP={r_arg['tp']} FP={r_arg['fp']} FN={r_arg['fn']} TN={r_arg['tn']} | Rec={r_arg['recall_%']:.2f}% F1={r_arg['f1_%']:.2f}% FP/h={r_arg['fp_per_benign_hour']:.2f}")

    # Print r=3% summary across all quantiles
    print("\n=== SENSITIVITY ACROSS QUANTILES AT r = 3% ===")
    print(df_sweep[df_sweep["window_rule_%"] == 3.0][
        ["quantile_mode", "tp", "fp", "precision_%", "recall_%", "f1_%", "fpr_%", "fp_per_benign_hour"]
    ].to_string(index=False))

    make_figure(df_sweep, r_cal)
    print(f"\n✓ Finished clean 1,964-window Item 3 sweep in {time.time()-t_start:.1f}s -> {out_csv}")


if __name__ == "__main__":
    if "--figure-only" in sys.argv:  # redraw from the saved sweep
        saved = pd.read_csv(os.path.join(OUT_RES, "item3_trackb_60s_quantile_rule_sweep.csv"))
        make_figure(saved, saved[(saved["quantile_mode"] == "q=0.01") & (saved["window_rule_%"] == 3.0)].iloc[0])
    else:
        main()
