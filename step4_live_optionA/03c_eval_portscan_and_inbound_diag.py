#!/usr/bin/env python3
"""
step4_live_optionA/03c_eval_portscan_and_inbound_diag.py
========================================================
Evaluates the Step 4 supplement capture (03b_capture_portscan_and_benign_inbound.sh)
AND/OR diagnoses per-flow p_attack & extractor drift on PortScan flows from ANY
attack capture (including v2_attacks_20261209_rep3!).

Directly answers Review Points #4, #6, and #7:
  1. Benign_Inbound direction-confound audit (benign_inbound_direction_confound.csv):
       Tests whether v2 calibrated ML (frozen tau=0.008269) or Behavioral Guard
       flags legitimate inbound HTTP + SSH traffic from the attacker machine!
  2. PortScan per-flow p_attack & TreeSHAP/drift audit (portscan_pattack_and_drift_diag.csv):
       Reports exact p_attack quantiles (min/p50/p90/p95/p99/max), top predicted
       class, top drifted features vs. CICIDS2017 training medians, and top
       TreeSHAP features pushing PortScan flows toward Benign!
  3. Replicate-level 3-rep summary (portscan_and_inbound_3rep_summary.csv):
       Replicate mean +/- SD and Block-5 bootstrap 95% CIs across v2 ML, Guard,
       Suricata threat-only, and v1 baselines (no LLM needed).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import xgboost as xgb

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("eval02", os.path.join(SCRIPT_DIR, "02_eval_benign_v1_vs_v2.py"))
eval02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval02)


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as rf:
        for ch in iter(lambda: rf.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _verify_locked(locked: dict, xgb_path: str, v2_prompt: str):
    core = {k: v for k, v in locked.items() if k not in ("locked_at_utc", "config_sha256")}
    actual = hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()
    assert not locked.get("config_sha256") or actual == locked["config_sha256"], "config_sha256 mismatch!"
    if locked.get("primary_role1_model_sha256"):
        assert _file_sha256(xgb_path) == locked["primary_role1_model_sha256"], "model SHA-256 mismatch!"
    if locked.get("primary_role3_prompt_sha256"):
        assert hashlib.sha256(v2_prompt.encode("utf-8")).hexdigest() == locked["primary_role3_prompt_sha256"], "prompt SHA-256 mismatch!"
    if locked.get("eval02_script_sha256"):
        assert _file_sha256(os.path.join(SCRIPT_DIR, "02_eval_benign_v1_vs_v2.py")) == locked["eval02_script_sha256"], "02 SHA-256 mismatch!"
    return actual


def main():
    ap = argparse.ArgumentParser(description="Evaluate Benign-Inbound direction confound & PortScan 3-rep / p_attack drift diagnostic")
    ap.add_argument("--capture-dir", required=True)
    ap.add_argument("--locked-config", required=True)
    ap.add_argument("--v2-model-dir", default=os.path.join(SCRIPT_DIR, "v2_model"))
    ap.add_argument("--v1-pkl", default="")
    ap.add_argument("--attacker-ip", default="192.168.1.191")
    ap.add_argument("--window-s", type=int, default=20)
    ap.add_argument("--utc-offset-hours", type=float, default=6.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.capture_dir, "eval_portscan_inbound_diag")
    os.makedirs(out_dir, exist_ok=True)

    locked = json.load(open(args.locked_config, encoding="utf-8"))
    meta = json.load(open(os.path.join(args.v2_model_dir, "v2_model_meta.json"), encoding="utf-8"))
    xgb_path = os.path.join(args.v2_model_dir, meta["xgb_model_json"])
    v2_prompt = open(os.path.join(args.v2_model_dir, meta["role3_prompt_file"]), encoding="utf-8").read().strip()
    cfg_sha = _verify_locked(locked, xgb_path, v2_prompt)

    tau_pri = float(locked["primary_threshold_value"])
    tau_rule = str(locked["primary_threshold_rule"])
    tau_live1 = float(locked["live_first_half_tau_1pct"])
    print(f"✓ Verified locked_v2_config.json + model/prompt/02 SHA-256 ({cfg_sha[:16]}...) | tau={tau_pri:.6f}")

    bst_v2 = xgb.Booster(); bst_v2.load_model(xgb_path)
    v2_feats = meta["feature_names"]
    v2_center = np.asarray(meta["scaler_center"], dtype=np.float32)
    v2_scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
    v2_ben_idx = int(meta["benign_idx"])
    v2_best_iter = int(meta["best_iteration"])
    classes = meta["classes"]

    csv_dir = os.path.join(args.capture_dir, "cicflow_csv")
    eve_v2 = os.path.join(args.capture_dir, "suricata", "eve.json")
    eve_v1 = os.path.join(args.capture_dir, "v1_default_suricata", "eve.json")
    df = eval02.load_captured_flows(csv_dir, utc_offset_hours=args.utc_offset_hours)
    v2_raw_pair, v2_thr_pair, (n_v2, _, _) = eval02.load_suricata_eve(eve_v2)
    v1_def_pair, _, (n_v1, _, _) = eval02.load_suricata_eve(eve_v1) if os.path.exists(eve_v1) else (([], []), ([], []), (0, None, None))
    print(f"✓ Loaded {len(df):,} flows | v2 Suri raw={len(v2_raw_pair[0]):,}, threat={len(v2_thr_pair[0]):,} | v1 Suri={len(v1_def_pair[0]):,}")

    X_raw = eval02.align_feature_matrix(df, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="v2_diag")
    X_sc = ((X_raw - v2_center) / v2_scale).astype(np.float32)
    proba = bst_v2.predict(xgb.DMatrix(X_sc), iteration_range=(0, v2_best_iter + 1))
    p_atk = np.clip(1.0 - proba[:, v2_ben_idx], 0.0, 1.0)
    pred_argmax = (np.argmax(proba, axis=1) != v2_ben_idx).astype(np.int32)
    pred_pri = (p_atk >= tau_pri).astype(np.int32)
    pred_l1 = (p_atk >= tau_live1).astype(np.int32)

    guard_flows, _, used_pcap_http, n_http_gt0 = eval02.run_behavioral_guard_flows(df, capture_dir=args.capture_dir)
    print(f"✓ Guard Approach A evaluated (PCAP http={used_pcap_http}, flows_with_http_gt0={n_http_gt0:,})")

    v1_info = eval02.load_v1_bundle_and_predict(args.v1_pkl, df, force=args.force) if (args.v1_pkl and os.path.exists(args.v1_pkl)) else None

    phases = [json.loads(l) for l in open(os.path.join(args.capture_dir, "attack_phases.jsonl"), encoding="utf-8") if l.strip()]
    for ph in phases:
        ph.setdefault("attack_type", re.sub(r"_rep\d+$", "", str(ph["phase"])))
        ph.setdefault("replicate", int(re.search(r"_rep(\d+)$", str(ph["phase"])).group(1)) if re.search(r"_rep(\d+)$", str(ph["phase"])) else 1)

    sips = df["Src IP"].astype(str).to_numpy() if "Src IP" in df.columns else np.full(len(df), "")
    dips = df["Dst IP"].astype(str).to_numpy() if "Dst IP" in df.columns else np.full(len(df), "")
    is_peer = (sips == args.attacker_ip) | (dips == args.attacker_ip)
    epochs = df["_epoch"].to_numpy()

    # 1. Per-Phase Flow-Level p_attack, Drift & TreeSHAP Diagnostic
    diag_rows = []
    t_start_all = float(epochs.min())
    w_ids = ((epochs - t_start_all) // args.window_s).astype(int)
    active_ws = sorted(set(w_ids.tolist()))

    def _phase_of_window(t0_w, t1_w):
        for ph in phases:
            if t1_w >= float(ph["start_epoch"]) and t0_w <= float(ph["end_epoch"]) + 10.0:
                return ph["phase"], ph["attack_type"], ph.get("family", ph["phase"]), int(ph["replicate"])
        return "Inter_Phase_Quiet", "Inter_Phase_Quiet", "Benign", 0

    pw_rows = []
    for wi in active_ws:
        m = (w_ids == wi)
        w_df = df.loc[m]
        t0_w, t1_w = t_start_all + wi * args.window_s, t_start_all + (wi + 1) * args.window_s
        pname, atype, fam, rep_n = _phase_of_window(t0_w, t1_w)
        peer_w = int(is_peer[m].sum())
        if pname == "Inter_Phase_Quiet":
            if peer_w > 0:
                continue
            gt_lbl = "benign_quiet"
        elif peer_w == 0:
            gt_lbl = "excluded_empty_phase"
        elif "benign_inbound" in fam.lower():
            gt_lbl = "benign_inbound"
        else:
            gt_lbl = "attack"
        pw_rows.append({
            "window_idx": wi, "phase": pname, "attack_type": atype, "family": fam, "replicate": rep_n,
            "win_gt_label": gt_lbl, "n_flows": int(m.sum()), "peer_flows": peer_w,
            "v2_ml_argmax_w": int(pred_argmax[m].mean() >= 0.03),
            "v2_ml_primary_w": int(pred_pri[m].mean() >= 0.03),
            "v2_ml_live1_w": int(pred_l1[m].mean() >= 0.03),
            "v1_ml_argmax_w": int(v1_info["pred_argmax"][m].mean() >= 0.03) if v1_info else -1,
            "guard_B_w": int(eval02.detect_window_behavioral(w_df) is not None),
            "v2_suri_thr_w": int(len(eval02.slice_alerts_bisect(v2_thr_pair, t0_w, t1_w)) > 0),
            "v1_suri_def_w": int(len(eval02.slice_alerts_bisect(v1_def_pair, t0_w, t1_w)) > 0) if os.path.exists(eve_v1) else -1,
        })
    df_pw = pd.DataFrame(pw_rows)
    df_pw.to_csv(os.path.join(out_dir, "supplement_per_window_20s.csv"), index=False)

    for ph in phases:
        pname, atype, fam = ph["phase"], ph["attack_type"], ph.get("family", ph["phase"])
        m_ph = (epochs >= float(ph["start_epoch"])) & (epochs <= float(ph["end_epoch"]) + 10.0) & is_peer
        n_f = int(m_ph.sum())
        ph_w = df_pw[(df_pw["phase"] == pname) & (df_pw["win_gt_label"].isin(["attack", "benign_inbound"]))]
        if n_f > 0:
            pa = p_atk[m_ph]
            top_cls = Counter(classes[int(c)] for c in np.argmax(proba[m_ph], axis=1)).most_common(3)
            # Sample up to 200 flows for exact TreeSHAP diagnosis (why ML calls PortScan benign or Benign_Inbound attack!)
            idx_ph = np.where(m_ph)[0]
            samp = idx_ph[np.linspace(0, len(idx_ph) - 1, min(200, len(idx_ph)), dtype=int)]
            pc = bst_v2.predict(xgb.DMatrix(X_sc[samp]), pred_contribs=True, iteration_range=(0, v2_best_iter + 1))
            mean_phi = (-pc[:, v2_ben_idx, :-1]).mean(axis=0)
            top5_shap = "; ".join(f"{v2_feats[j]} ({mean_phi[j]:+.3f})" for j in np.argsort(-np.abs(mean_phi))[:5])
            med_f = np.median(X_raw[m_ph], axis=0)
            z_sh = np.abs(med_f - v2_center) / np.maximum(np.abs(v2_scale), 1e-6)
            top5_drift = "; ".join(f"{v2_feats[j]} (med={med_f[j]:.1f}, z={z_sh[j]:.2f})" for j in np.argsort(-z_sh)[:5])
            row = {
                "phase": pname, "attack_type": atype, "family": fam, "peer_flows": n_f, "scored_20s_windows": len(ph_w),
                "p_attack_min": round(float(pa.min()), 6), "p_attack_p50": round(float(np.median(pa)), 6),
                "p_attack_p95": round(float(np.percentile(pa, 95)), 6), "p_attack_p99": round(float(np.percentile(pa, 99)), 6),
                "p_attack_max": round(float(pa.max()), 6),
                "v2_ML_primary_flow_%": round(100.0 * float(pred_pri[m_ph].mean()), 2),
                "v2_ML_live1_flow_%": round(100.0 * float(pred_l1[m_ph].mean()), 2),
                "guard_A_flow_%": round(100.0 * float(guard_flows[m_ph].mean()), 2),
                "v2_ML_primary_win_%": round(100.0 * float(ph_w["v2_ml_primary_w"].mean()), 1) if len(ph_w) else 0.0,
                "guard_B_win_%": round(100.0 * float(ph_w["guard_B_w"].mean()), 1) if len(ph_w) else 0.0,
                "v2_suri_thr_win_%": round(100.0 * float(ph_w["v2_suri_thr_w"].mean()), 1) if len(ph_w) else 0.0,
                "top_pred_classes": str(top_cls),
                "mean_treeshap_top5_toward_atk": top5_shap,
                "top5_cicids_iqr_drifted_features": top5_drift,
            }
        else:
            row = {"phase": pname, "attack_type": atype, "family": fam, "peer_flows": 0, "scored_20s_windows": 0}
        diag_rows.append(row)

    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(os.path.join(out_dir, "portscan_pattack_and_drift_diag.csv"), index=False)

    # 2. Replicate Summary per attack_type (Benign_Inbound + PortScan_SYN + PortScan_Service)
    rep_rows = []
    scored = df_pw[df_pw["win_gt_label"].isin(["attack", "benign_inbound"])]
    for (atype, fam), g in scored.groupby(["attack_type", "family"], sort=False):
        phs = sorted(g["phase"].unique().tolist())
        n_reps = len(phs)
        for sname, col in [
            (f"v2_Role1_ML_PRIMARY({tau_rule})", "v2_ml_primary_w"),
            ("v2_Role1_ML_live1%", "v2_ml_live1_w"),
            ("v2_Role1_ML_argmax", "v2_ml_argmax_w"),
            ("Behavioral_Guard_ApproachB", "guard_B_w"),
            ("v2_Suricata_Step3_threat", "v2_suri_thr_w"),
        ]:
            arr = g[col].to_numpy(dtype=np.int32)
            pt, lo, hi = eval02.block_bootstrap_fpr_ci(arr, block_len=5)
            rvals = [100.0 * float(g[g["phase"] == p][col].mean()) for p in phs]
            rep_rows.append({
                "attack_type": atype, "family": fam, "n_replicates": n_reps, "scored_20s_windows": len(g),
                "system": sname, "replicate_mean_%": round(float(np.mean(rvals)), 2),
                "replicate_sd_%": round(float(np.std(rvals, ddof=1)), 2) if n_reps >= 2 else "n/a (n=1)",
                "pooled_rate_%": pt, "b5_ci95": f"[{lo:.1f}, {hi:.1f}]",
            })
    df_rep = pd.DataFrame(rep_rows)
    df_rep.to_csv(os.path.join(out_dir, "portscan_and_inbound_3rep_summary.csv"), index=False)

    # Separate Benign_Inbound direction-confound CSV
    df_inb = df_diag[df_diag["family"].str.lower().str.contains("benign_inbound", na=False)]
    if len(df_inb):
        df_inb.to_csv(os.path.join(out_dir, "benign_inbound_direction_confound.csv"), index=False)

    print("\n=== PER-PHASE p_attack & DRIFT DIAGNOSTIC ===")
    cols_show = [c for c in ("phase", "peer_flows", "scored_20s_windows", "p_attack_p50", "p_attack_p99", "p_attack_max", "v2_ML_primary_flow_%", "guard_A_flow_%", "v2_ML_primary_win_%", "guard_B_win_%") if c in df_diag.columns]
    print(df_diag[cols_show].to_string(index=False))
    print("\n=== REPLICATE SUMMARY (Benign_Inbound FPR & PortScan Recall) ===")
    print(df_rep.to_string(index=False))
    print(f"\n✅ Saved diagnostics to: {out_dir}")


if __name__ == "__main__":
    main()
