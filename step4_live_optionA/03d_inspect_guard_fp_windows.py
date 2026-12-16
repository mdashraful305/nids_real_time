#!/usr/bin/env python3
"""
step4_live_optionA/03d_inspect_guard_fp_windows.py
==================================================
5-second Ubuntu diagnostic on v2_attacks_20261209_rep3 (zero PCAPs exported):
  1. Dumps exact (window_idx, Src IP, Dst IP, Destination Port, Protocol)
     grouped flow counts for the 5 Behavioral Guard benign FP windows and their
     ramp-up neighbors (#229, #308-#310, #368-#370) ->
       guard_fp_windows_flow_breakdown.csv
  2. Dumps per-flow v2 p_attack quantiles & top-5 TreeSHAP features pushing
     DoS_SYN_Flood and PortScan_SYN flows toward Benign ->
       dos_and_portscan_pattack_diag.csv
"""
import argparse
import importlib.util
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import xgboost as xgb

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("eval02", os.path.join(SCRIPT_DIR, "02_eval_benign_v1_vs_v2.py"))
eval02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval02)


def main():
    ap = argparse.ArgumentParser(description="Inspect Guard FP windows (#229, #308-#310, #368-#370) & DoS/PortScan p_attack")
    ap.add_argument("--capture-dir", required=True)
    ap.add_argument("--v2-model-dir", default=os.path.join(SCRIPT_DIR, "v2_model"))
    ap.add_argument("--attacker-ip", default="192.168.1.191")
    ap.add_argument("--windows", default="229,308,309,310,368,369,370")
    ap.add_argument("--window-s", type=int, default=20)
    ap.add_argument("--utc-offset-hours", type=float, default=6.0)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.capture_dir, "eval_guard_fp_and_pattack_diag")
    os.makedirs(out_dir, exist_ok=True)

    df = eval02.load_captured_flows(os.path.join(args.capture_dir, "cicflow_csv"), utc_offset_hours=args.utc_offset_hours)
    epochs = df["_epoch"].to_numpy()
    t0 = float(epochs.min())
    df["_win_idx"] = ((epochs - t0) // args.window_s).astype(int)

    # 1. Flow breakdown for target Guard FP windows (+ ramp-up neighbors)
    target_ws = [int(x.strip()) for x in args.windows.split(",") if x.strip()]
    sub = df[df["_win_idx"].isin(target_ws)].copy()
    grp_cols = [c for c in ("_win_idx", "Src IP", "Dst IP", "Destination Port", "Protocol") if c in sub.columns]
    agg_dict = {"_epoch": "count"}
    if "SYN Flag Count" in sub.columns:
        agg_dict["SYN Flag Count"] = "sum"
    if "ACK Flag Count" in sub.columns:
        agg_dict["ACK Flag Count"] = "sum"
    if "Total Fwd Packets" in sub.columns:
        agg_dict["Total Fwd Packets"] = "sum"
    tbl = sub.groupby(grp_cols, dropna=False).agg(agg_dict).reset_index().rename(
        columns={"_win_idx": "window_idx", "_epoch": "flow_count"}
    ).sort_values(["window_idx", "flow_count"], ascending=[True, False])
    tbl_p = os.path.join(out_dir, "guard_fp_windows_flow_breakdown.csv")
    tbl.to_csv(tbl_p, index=False)

    print("=== 1. GUARD FP WINDOWS FLOW BREAKDOWN (top rows per window) ===")
    for wi in target_ws:
        g = tbl[tbl["window_idx"] == wi]
        print(f"\n-- Window #{wi} (total flows={int(g['flow_count'].sum())}, unique tuples={len(g)}) --")
        print(g.head(15).to_string(index=False))

    # 2. Per-flow p_attack & TreeSHAP diagnostic for DoS_SYN_Flood & PortScan_SYN
    meta = json.load(open(os.path.join(args.v2_model_dir, "v2_model_meta.json"), encoding="utf-8"))
    bst = xgb.Booster(); bst.load_model(os.path.join(args.v2_model_dir, meta["xgb_model_json"]))
    feats = meta["feature_names"]
    center = np.asarray(meta["scaler_center"], dtype=np.float32)
    scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
    ben_idx = int(meta["benign_idx"])
    best_iter = int(meta["best_iteration"])
    classes = meta["classes"]

    X_raw = eval02.align_feature_matrix(df, feats, center, min_cov_pct=100.0, force=False, tag="v2_diag")
    X_sc = ((X_raw - center) / scale).astype(np.float32)
    proba = bst.predict(xgb.DMatrix(X_sc), iteration_range=(0, best_iter + 1))
    p_atk = np.clip(1.0 - proba[:, ben_idx], 0.0, 1.0)

    sips = df["Src IP"].astype(str).to_numpy()
    dips = df["Dst IP"].astype(str).to_numpy()
    is_atk = (sips == args.attacker_ip) | (dips == args.attacker_ip)
    phases = [json.loads(l) for l in open(os.path.join(args.capture_dir, "attack_phases.jsonl"), encoding="utf-8") if l.strip()]

    diag_rows = []
    for ph in phases:
        pname, fam = ph["phase"], ph.get("family", "")
        if not any(k in pname.lower() for k in ("dos", "portscan", "web_nikto", "bruteforce", "web_slow")):
            continue
        m = (epochs >= float(ph["start_epoch"])) & (epochs <= float(ph["end_epoch"]) + 10.0) & is_atk
        n_f = int(m.sum())
        if n_f == 0:
            continue
        pa = p_atk[m]
        idx_m = np.where(m)[0]
        samp = idx_m[np.linspace(0, len(idx_m) - 1, min(300, len(idx_m)), dtype=int)]
        pc = bst.predict(xgb.DMatrix(X_sc[samp]), pred_contribs=True, iteration_range=(0, best_iter + 1))
        mean_phi = (-pc[:, ben_idx, :-1]).mean(axis=0)
        top5_shap = "; ".join(f"{feats[j]} ({mean_phi[j]:+.3f})" for j in np.argsort(-np.abs(mean_phi))[:5])
        med_f = np.median(X_raw[m], axis=0)
        z_sh = np.abs(med_f - center) / np.maximum(np.abs(scale), 1e-6)
        top5_drift = "; ".join(f"{feats[j]} (med={med_f[j]:.1f}, z={z_sh[j]:.2f})" for j in np.argsort(-z_sh)[:5])
        top_cls = Counter(classes[int(c)] for c in np.argmax(proba[m], axis=1)).most_common(3)
        diag_rows.append({
            "phase": pname, "family": fam, "attacker_flows": n_f,
            "p_attack_min": round(float(pa.min()), 6), "p_attack_p50": round(float(np.median(pa)), 6),
            "p_attack_p95": round(float(np.percentile(pa, 95)), 6), "p_attack_p99": round(float(np.percentile(pa, 99)), 6),
            "p_attack_max": round(float(pa.max()), 6),
            "frac_ge_0.008269_%": round(100.0 * float((pa >= 0.008268779143691063).mean()), 2),
            "top_pred_classes": str(top_cls),
            "mean_treeshap_top5_toward_atk": top5_shap,
            "top5_cicids_iqr_drifted_features": top5_drift,
        })
    df_d = pd.DataFrame(diag_rows)
    df_d.to_csv(os.path.join(out_dir, "dos_and_portscan_pattack_diag.csv"), index=False)
    print("\n=== 2. PER-FLOW p_attack & DRIFT DIAGNOSTIC ACROSS ACTIVE ATTACK PHASES ===")
    print(df_d[["phase", "attacker_flows", "p_attack_p50", "p_attack_p99", "p_attack_max", "frac_ge_0.008269_%"]].to_string(index=False))
    print(f"\n✅ Saved shareable tables to: {out_dir}")


if __name__ == "__main__":
    main()
