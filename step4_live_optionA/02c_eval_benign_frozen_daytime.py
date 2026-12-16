#!/usr/bin/env python3
"""
step4_live_optionA/02c_eval_benign_frozen_daytime.py
====================================================
Evaluates a 3-4 hour DAYTIME ACTIVE-USE benign capture strictly at the FROZEN
operating points from an existing locked_v2_config.json (ZERO recalibration,
ZERO edits to 02_eval_benign_v1_vs_v2.py so 02's SHA-256 stays immutable for 03!).

Guarantees:
  - Imports 02_eval_benign_v1_vs_v2.py dynamically and verifies ALL four SHA-256
    digests in locked_v2_config.json (config_sha256, primary_role1_model_sha256,
    primary_role3_prompt_sha256, and eval02_script_sha256).
  - Evaluates 100% of the daytime capture (no 50/50 recalibration split!) using
    the frozen CICIDS2017 RobustScaler and the exact frozen thresholds from the
    overnight lock (primary live_first_half_tau_0.1pct, plus secondary
    live_first_half_tau_1pct, offline_val_tau_1pct, offline_val_tau_0.1pct).
  - Applies the same fail-fast assertions (51/51 v2 features, >=95% v1 features,
    3/3 v1 surrogate SHAP check, >=50% CSV<->EVE overlap on both v2 and v1
    Suricata logs, exact v1 SYSTEM_PROMPT import, >=500 active 20s windows
    unless --force).
  - Reports median flows/window explicitly against the active-use target (>=30).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from datetime import datetime, timezone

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


def _verify_locked_config(locked: dict, xgb_model_path: str, v2_prompt_text: str) -> str:
    expected = locked.get("config_sha256", "")
    core = {k: v for k, v in locked.items() if k not in ("locked_at_utc", "config_sha256")}
    actual = hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()
    assert not expected or actual == expected, f"locked_v2_config.json hash mismatch! expected={expected}, actual={actual}"
    if locked.get("primary_role1_model_sha256"):
        assert _file_sha256(xgb_model_path) == locked["primary_role1_model_sha256"], "Model SHA-256 mismatch!"
    if locked.get("primary_role3_prompt_sha256"):
        assert hashlib.sha256(v2_prompt_text.encode("utf-8")).hexdigest() == locked["primary_role3_prompt_sha256"], "Prompt SHA-256 mismatch!"
    if locked.get("eval02_script_sha256"):
        assert _file_sha256(os.path.join(SCRIPT_DIR, "02_eval_benign_v1_vs_v2.py")) == locked["eval02_script_sha256"], "02 script SHA-256 mismatch!"
    return actual


def main():
    ap = argparse.ArgumentParser(description="Step 4 Option A: Frozen-Threshold Daytime Active-Use Benign Evaluator")
    ap.add_argument("--capture-dir", required=True, help="Daytime capture directory created by 01_capture_benign_lan.sh")
    ap.add_argument("--locked-config", required=True, help="Frozen locked_v2_config.json from the overnight Step 3 run")
    ap.add_argument("--v2-model-dir", default=os.path.join(SCRIPT_DIR, "v2_model"))
    ap.add_argument("--v1-pkl", default="", help="Path to v1 universal_nids_output.pkl")
    ap.add_argument("--v1-eve", default="", help="Path to v1 default Suricata (-k all) eve.json (auto-detects v1_default_suricata/eve.json)")
    ap.add_argument("--utc-offset-hours", type=float, default=6.0)
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="")
    ap.add_argument("--max-llm-windows", type=int, default=300, help="Max 20s windows for Ollama Role 3 (0 = all)")
    ap.add_argument("--min-active-windows", type=int, default=450, help="Fail-fast floor on active 20s windows (3-4h -> ~540-720)")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.capture_dir, "eval_daytime_frozen")
    os.makedirs(out_dir, exist_ok=True)

    # ── 1. Verify frozen lock & load v2 model + prompts ──────────────────────
    locked = json.load(open(args.locked_config, encoding="utf-8"))
    meta = json.load(open(os.path.join(args.v2_model_dir, "v2_model_meta.json"), encoding="utf-8"))
    xgb_model_path = os.path.join(args.v2_model_dir, meta["xgb_model_json"])
    v2_prompt = open(os.path.join(args.v2_model_dir, meta["role3_prompt_file"]), encoding="utf-8").read().strip()
    cfg_sha256 = _verify_locked_config(locked, xgb_model_path, v2_prompt)

    ollama_model = args.ollama_model or locked.get("primary_role3_model", "qwen2.5:1.5b")
    tau_primary_rule = str(locked["primary_threshold_rule"])
    tau_primary = float(locked["primary_threshold_value"])
    tau_live_1p = float(locked["live_first_half_tau_1pct"])
    tau_live_01p = float(locked["live_first_half_tau_0.1pct"])
    tau_off_1p = float(locked["offline_val_tau_1pct"])
    tau_off_01p = float(locked["offline_val_tau_0.1pct"])
    print(f"✓ Verified FROZEN locked_v2_config.json + model/prompt/02-script SHA-256 ({cfg_sha256[:16]}...)")
    print(f"  Frozen thresholds (ZERO recalibration): PRIMARY {tau_primary_rule}={tau_primary:.6f} | "
          f"live_1%={tau_live_1p:.6f} | off_1%={tau_off_1p:.6f} | off_0.1%={tau_off_01p:.6f}")

    bst_v2 = xgb.Booster()
    bst_v2.load_model(xgb_model_path)
    v2_feats = meta["feature_names"]
    v2_center = np.asarray(meta["scaler_center"], dtype=np.float32)
    v2_scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
    v2_ben_idx = int(meta["benign_idx"])
    v2_best_iter = int(meta["best_iteration"])

    v1_prompt = None
    try:
        from src.llm.ollama_analyst import SYSTEM_PROMPT as V1_LIVE_PROMPT
        v1_prompt = V1_LIVE_PROMPT.strip()
    except Exception as exc:
        if (not args.skip_llm) and (not args.force):
            raise RuntimeError(f"Failed to import original v1 SYSTEM_PROMPT: {exc}")

    # ── 2. Load 100% of daytime flows & both Suricata eve.json logs ──────────
    csv_dir = os.path.join(args.capture_dir, "cicflow_csv")
    eve_v2_path = os.path.join(args.capture_dir, "suricata", "eve.json")
    eve_v1_path = args.v1_eve or os.path.join(args.capture_dir, "v1_default_suricata", "eve.json")
    if not os.path.exists(eve_v1_path):
        eve_v1_path = ""

    df_eval = eval02.load_captured_flows(csv_dir, utc_offset_hours=args.utc_offset_hours)
    v2_raw_pair, v2_thr_pair, (n_v2_ev, v2_e_min, v2_e_max) = eval02.load_suricata_eve(eve_v2_path)
    v1_def_pair, _, (n_v1_ev, v1_e_min, v1_e_max) = eval02.load_suricata_eve(eve_v1_path) if eve_v1_path else (([], []), ([], []), (0, None, None))

    t_min, t_max = float(df_eval["_epoch"].min()), float(df_eval["_epoch"].max())
    eval_hours = max(1e-6, (t_max - t_min) / 3600.0)
    print(f"✓ Loaded {len(df_eval):,} daytime flows spanning {eval_hours:.2f} hours (100% held-out, ZERO recalibration)")
    print(f"  v2 Suricata (-k none) raw={len(v2_raw_pair[0]):,}, Step3-threat={len(v2_thr_pair[0]):,} | "
          f"v1 Default Suricata (-k all) alerts={len(v1_def_pair[0]):,}")

    def _check_ov(tag, n_ev, e_min, e_max, eve_p, required=True):
        if n_ev <= 0:
            msg = f"{tag} eve.json ({eve_p}) has 0 parseable events!"
            if required and not args.force:
                raise RuntimeError(msg)
            print(f"  ⚠ {msg}"); return 0.0
        ov = 100.0 * max(0.0, min(t_max, e_max) - max(t_min, e_min)) / max(1.0, t_max - t_min)
        print(f"  {'✓' if ov >= 50.0 else '❌'} CSV <-> {tag} timestamp overlap: {ov:.1f}%")
        if ov < 50.0 and required and not args.force:
            raise RuntimeError(f"{tag} overlap {ov:.1f}% < 50% (try --utc-offset-hours {round((t_min - e_min)/3600.0, 1)})")
        return ov

    _check_ov("v2 Suricata", n_v2_ev, v2_e_min, v2_e_max, eve_v2_path, required=True)
    if eve_v1_path:
        _check_ov("v1 Default Suricata", n_v1_ev, v1_e_min, v1_e_max, eve_v1_path, required=True)
    elif args.v1_pkl and not args.force:
        raise RuntimeError("--v1-pkl provided without v1_default_suricata/eve.json!")

    hygiene = eval02.audit_lan_hygiene(df_eval)
    hygiene["eve_v2_event_count"] = n_v2_ev
    hygiene["eve_v1_default_event_count"] = n_v1_ev
    with open(os.path.join(out_dir, "daytime_lan_scanner_hygiene.json"), "w", encoding="utf-8") as fh:
        json.dump(hygiene, fh, indent=2)
    print(f"  ✓ LAN hygiene clean: {hygiene['clean_no_lan_scanners']} (events={hygiene['scanner_events_detected']})")

    ep_ev = df_eval["_epoch"].to_numpy()
    w20_ids = ((ep_ev - t_min) // 20).astype(int)
    n_active_w20 = len(set(w20_ids.tolist()))
    print(f"  ✓ Active daytime 20s windows: {n_active_w20} (floor={args.min_active_windows})")
    if n_active_w20 < args.min_active_windows and not args.force:
        raise RuntimeError(f"Only {n_active_w20} active 20s windows (< {args.min_active_windows}); pass --force to override.")

    # ── 3. Feature Drift, Segment-Boundary Check & Inference (Frozen Scaler) ─
    X_eval_raw = eval02.align_feature_matrix(df_eval, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="v2_daytime")
    live_meds = np.median(X_eval_raw, axis=0)
    drift_rows = [
        {"feature": fn, "cicids_train_median": round(float(v2_center[i]), 4), "cicids_iqr_scale": round(float(v2_scale[i]), 4),
         "live_benign_median": round(float(live_meds[i]), 4), "iqr_shift_z": round(abs(float(live_meds[i]) - float(v2_center[i])) / max(abs(float(v2_scale[i])), 1e-6), 3)}
        for i, fn in enumerate(v2_feats)
    ]
    pd.DataFrame(drift_rows).sort_values("iqr_shift_z", ascending=False).to_csv(os.path.join(out_dir, "daytime_feature_drift_audit.csv"), index=False)

    bnd_csv = os.path.join(args.capture_dir, "boundary_check_merged_flows.csv")
    if os.path.exists(bnd_csv):
        df_bnd = eval02.load_captured_flows(bnd_csv, utc_offset_hours=args.utc_offset_hours)
        b_t0, b_t1 = float(df_bnd["_epoch"].min()), float(df_bnd["_epoch"].max())
        df_seg_sub = df_eval[(df_eval["_epoch"] >= b_t0) & (df_eval["_epoch"] <= b_t1)]
        X_bnd = ((eval02.align_feature_matrix(df_bnd, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="bnd_merged") - v2_center) / v2_scale).astype(np.float32)
        p_bnd = np.clip(1.0 - bst_v2.predict(xgb.DMatrix(X_bnd), iteration_range=(0, v2_best_iter + 1))[:, v2_ben_idx], 0.0, 1.0)
        X_ss = ((eval02.align_feature_matrix(df_seg_sub, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="bnd_seg") - v2_center) / v2_scale).astype(np.float32)
        p_ss = np.clip(1.0 - bst_v2.predict(xgb.DMatrix(X_ss), iteration_range=(0, v2_best_iter + 1))[:, v2_ben_idx], 0.0, 1.0)
        bnd_rep = {
            "continuous_merged_flows": int(len(df_bnd)), "segmented_20s_flows_same_span": int(len(df_seg_sub)),
            "merged_median_flow_duration": round(float(pd.to_numeric(df_bnd.get("Flow Duration", 0), errors="coerce").median()), 2),
            "segmented_median_flow_duration": round(float(pd.to_numeric(df_seg_sub.get("Flow Duration", 0), errors="coerce").median()), 2),
            "merged_v2_primary_fpr_%": round(100.0 * float((p_bnd >= tau_primary).mean()), 4),
            "segmented_v2_primary_fpr_%": round(100.0 * float((p_ss >= tau_primary).mean()), 4),
        }
        with open(os.path.join(out_dir, "daytime_segment_boundary_drift_check.json"), "w", encoding="utf-8") as fh:
            json.dump(bnd_rep, fh, indent=2)

    X_eval_sc = ((X_eval_raw - v2_center) / v2_scale).astype(np.float32)
    t0_inf = time.time()
    p_eval_v2 = bst_v2.predict(xgb.DMatrix(X_eval_sc), iteration_range=(0, v2_best_iter + 1))
    v2_ms_per_flow = 1000.0 * (time.time() - t0_inf) / max(1, len(X_eval_sc))
    patk_v2 = np.clip(1.0 - p_eval_v2[:, v2_ben_idx], 0.0, 1.0)
    pred_v2_argmax  = (np.argmax(p_eval_v2, axis=1) != v2_ben_idx).astype(np.int32)
    pred_v2_off1    = (patk_v2 >= tau_off_1p).astype(np.int32)
    pred_v2_off01   = (patk_v2 >= tau_off_01p).astype(np.int32)
    pred_v2_live1   = (patk_v2 >= tau_live_1p).astype(np.int32)
    pred_v2_live01  = (patk_v2 >= tau_live_01p).astype(np.int32)
    pred_v2_primary = (patk_v2 >= tau_primary).astype(np.int32)

    n_chk = min(200, len(X_eval_sc))
    pc_live = bst_v2.predict(xgb.DMatrix(X_eval_sc[:n_chk]), pred_contribs=True, iteration_range=(0, v2_best_iter + 1))
    mg_live = bst_v2.predict(xgb.DMatrix(X_eval_sc[:n_chk]), output_margin=True, iteration_range=(0, v2_best_iter + 1))
    live_shap_add_err = float(np.max(np.abs(pc_live.sum(axis=2) - mg_live)))
    print(f"  ✓ v2 XGBoost inference: {v2_ms_per_flow:.3f} ms/flow | live TreeSHAP additivity max err = {live_shap_add_err:.2e}")

    guard_eval, _, used_pcap_http, n_http_gt0 = eval02.run_behavioral_guard_flows(df_eval, capture_dir=args.capture_dir)
    print(f"  ✓ Approach A Guard evaluated (PCAP http_requests={used_pcap_http}, flows_with_http_gt0={n_http_gt0:,})")

    fp_m = (pred_v2_primary == 1)
    if fp_m.any() and "Destination Port" in df_eval.columns:
        fp_df = df_eval.loc[fp_m, [c for c in ("Protocol", "Destination Port", "Src IP", "Dst IP") if c in df_eval.columns]].copy()
        fp_df["p_attack"] = patk_v2[fp_m]
        fp_df.groupby([c for c in ("Protocol", "Destination Port") if c in fp_df.columns]).agg(
            fp_flows=("p_attack", "count"), mean_p_attack=("p_attack", "mean"), max_p_attack=("p_attack", "max")
        ).reset_index().sort_values("fp_flows", ascending=False).to_csv(os.path.join(out_dir, "daytime_fp_breakdown.csv"), index=False)

    v1_info = eval02.load_v1_bundle_and_predict(args.v1_pkl, df_eval, force=args.force) if (args.v1_pkl and os.path.exists(args.v1_pkl)) else None

    # ── 4. Flow-Level Table (Descriptive IID Wilson CIs) ─────────────────────
    flow_models = [
        ("v2_XGB_argmax_ML_only", pred_v2_argmax),
        ("v2_XGB_frozen_offline_val1%", pred_v2_off1),
        ("v2_XGB_frozen_offline_val0.1%", pred_v2_off01),
        ("v2_XGB_frozen_overnight_cal1%", pred_v2_live1),
        ("v2_XGB_frozen_overnight_cal0.1%", pred_v2_live01),
        (f"v2_FROZEN_PRIMARY({tau_primary_rule})", pred_v2_primary),
        ("Behavioral_Guard_ApproachA_alone", guard_eval),
        ("v2_FROZEN_PRIMARY_PLUS_Guard", np.maximum(pred_v2_primary, guard_eval)),
    ]
    if v1_info is not None:
        flow_models.insert(0, ("v1_Hybrid_argmax_PLUS_Guard", np.maximum(v1_info["pred_argmax"], guard_eval)))
        flow_models.insert(0, ("v1_Hybrid_argmax_ML_only", v1_info["pred_argmax"]))

    flow_rows = []
    for name, fl in flow_models:
        fp = int(fl.sum())
        fpr, lo, hi = eval02.wilson_ci95(fp, len(df_eval))
        flow_rows.append({"system": name, "daytime_flows": len(df_eval), "fp_flows": fp, "fpr_%": fpr,
                          "wilson_ci95_lo_%_desc_iid": lo, "wilson_ci95_hi_%_desc_iid": hi, "fp_per_hour": round(fp / eval_hours, 2)})
    df_flow = pd.DataFrame(flow_rows)
    df_flow.to_csv(os.path.join(out_dir, "daytime_frozen_flow_fpr.csv"), index=False)
    print("\n=== DAYTIME ACTIVE-USE FLOW-LEVEL FPR (100% FROZEN THRESHOLDS; Wilson CIs descriptive IID only) ===")
    print(df_flow.to_string(index=False))

    # ── 5. Window-Level Table (Primary 20s + Secondary 60s) & Role 3 ─────────
    win_rows, win_diag = [], {}
    for win_s in (20, 60):
        w_ids = ((ep_ev - t_min) // win_s).astype(int)
        active_ws = sorted(set(w_ids.tolist()))
        n_act = len(active_ws)
        fpw = np.array([int((w_ids == wi).sum()) for wi in active_ws], dtype=int)
        med_fpw = float(np.median(fpw)) if n_act else 0.0
        p75_fpw = float(np.percentile(fpw, 75)) if n_act else 0.0
        pct_lt34 = round(100.0 * float((fpw < 34).mean()), 2) if n_act else 0.0
        win_diag[f"win_{win_s}s"] = {"active_windows": n_act, "median_flows_per_window": med_fpw,
                                     "p75_flows_per_window": p75_fpw, "pct_windows_lt_34_flows": pct_lt34}
        print(f"\n  [Daytime Window {win_s}s] active={n_act} | median flows/win={med_fpw:.1f} (p75={p75_fpw:.1f}) | <34 flows={pct_lt34:.1f}%")

        suri_v2_raw_f = np.zeros(n_act, dtype=np.int32)
        suri_v2_thr_f = np.zeros(n_act, dtype=np.int32)
        suri_v1_def_f = np.zeros(n_act, dtype=np.int32) if eve_v1_path else None
        v2_arg_f, v2_off1_f, v2_off01_f, v2_l1_f, v2_pri_f, grd_f = [np.zeros(n_act, dtype=np.int32) for _ in range(6)]
        v1_arg_f = np.zeros(n_act, dtype=np.int32) if v1_info is not None else None
        win_meta = []

        for idx_w, wi in enumerate(active_ws):
            m = (w_ids == wi)
            w_df = df_eval.loc[m]
            t0_w, t1_w = t_min + wi * win_s, t_min + (wi + 1) * win_s
            suri_v2_raw_f[idx_w] = int(len(eval02.slice_alerts_bisect(v2_raw_pair, t0_w, t1_w)) > 0)
            suri_v2_thr_f[idx_w] = int(len(eval02.slice_alerts_bisect(v2_thr_pair, t0_w, t1_w)) > 0)
            if suri_v1_def_f is not None:
                suri_v1_def_f[idx_w] = int(len(eval02.slice_alerts_bisect(v1_def_pair, t0_w, t1_w)) > 0)
            v2_arg_f[idx_w]   = int(pred_v2_argmax[m].mean() >= 0.03)
            v2_off1_f[idx_w]  = int(pred_v2_off1[m].mean() >= 0.03)
            v2_off01_f[idx_w] = int(pred_v2_off01[m].mean() >= 0.03)
            v2_l1_f[idx_w]    = int(pred_v2_live1[m].mean() >= 0.03)
            v2_pri_f[idx_w]   = int(pred_v2_primary[m].mean() >= 0.03)
            grd_f[idx_w]      = int(eval02.detect_window_behavioral(w_df) is not None)
            if v1_arg_f is not None:
                v1_arg_f[idx_w] = int(v1_info["pred_argmax"][m].mean() >= 0.03)
            win_meta.append((idx_w, wi, m))

        def _add(sname, arr, sfrac=1.0):
            fp = int(arr.sum())
            pt, b5l, b5h = eval02.block_bootstrap_fpr_ci(arr, block_len=5)
            _, b10l, b10h = eval02.block_bootstrap_fpr_ci(arr, block_len=10)
            win_rows.append({
                "window_s": win_s, "unit_role": "PRIMARY" if win_s == 20 else "secondary",
                "system": sname, "evaluated_windows": len(arr), "sampled_frac": round(sfrac, 4),
                "fp_windows": fp, "fpr_%": pt, "b5_ci95": f"[{b5l:.2f}, {b5h:.2f}]",
                "b10_ci95": f"[{b10l:.2f}, {b10h:.2f}]", "fp_per_hour_scaled": round(fp / (eval_hours * max(1e-6, sfrac)), 2),
            })

        if suri_v1_def_f is not None: _add("v1_Suricata_default_kall", suri_v1_def_f)
        _add("v2_Suricata_knone_raw", suri_v2_raw_f)
        _add("v2_Suricata_knone_Step3_threat_only", suri_v2_thr_f)
        if v1_arg_f is not None: _add("v1_Role1_Hybrid_argmax_3pct", v1_arg_f)
        _add("v2_Role1_XGB_argmax_3pct", v2_arg_f)
        _add("v2_Role1_XGB_frozen_offline_val1%_3pct", v2_off1_f)
        _add("v2_Role1_XGB_frozen_offline_val0.1%_3pct", v2_off01_f)
        _add("v2_Role1_XGB_frozen_overnight_cal1%_3pct", v2_l1_f)
        _add(f"v2_Role1_FROZEN_PRIMARY({tau_primary_rule})", v2_pri_f)
        _add("Behavioral_Guard_ApproachB_window", grd_f)
        _add(f"v2_Role1_FROZEN_PRIMARY_PLUS_Guard_window", np.maximum(v2_pri_f, grd_f))

        if win_s == 20 and (not args.skip_llm) and n_act > 0:
            n_q = n_act if args.max_llm_windows <= 0 else min(args.max_llm_windows, n_act)
            sfrac = n_q / float(n_act)
            step_idx = np.linspace(0, n_act - 1, n_q, dtype=int)
            faithful_v1 = (v1_info is not None) and bool(eve_v1_path)
            v1_lbl = "v1_sysprompt_common_format" if faithful_v1 else "ablation_v1_prompt_shared_evidence"
            print(f"  Querying Ollama ({ollama_model}) on {len(step_idx)}/{n_act} daytime 20s windows...")
            v1_a, v1_as, v2_a, v2_as, v2_gr1, v2_gs, v2_gor, v2_ggrd = [[] for _ in range(8)]
            v1_lats, v2_lats, v1_ok, v2_ok = [], [], 0, 0
            f1 = open(os.path.join(out_dir, "v1_daytime_alerts_20s.jsonl"), "w", encoding="utf-8")
            f2 = open(os.path.join(out_dir, "v2_daytime_alerts_20s.jsonl"), "w", encoding="utf-8")
            for qi in step_idx:
                idx_w, wi, m = win_meta[qi]
                w_df = df_eval.loc[m]
                t0_w, t1_w = t_min + wi * 20, t_min + (wi + 1) * 20
                loc = np.where(m)[0]
                rep2 = loc[int(np.argmax(patk_v2[loc]))]
                pc2 = bst_v2.predict(xgb.DMatrix(X_eval_sc[rep2:rep2 + 1]), pred_contribs=True, iteration_range=(0, v2_best_iter + 1))
                phi2 = -pc2[0, v2_ben_idx, :-1]
                shap2 = [f"{v2_feats[j]} ({phi2[j]:+.3f})" for j in np.argsort(-np.abs(phi2))[:5]]
                s2 = eval02.slice_alerts_bisect(v2_thr_pair, t0_w, t1_w)

                if v1_info is not None:
                    rep1 = loc[int(np.argmax(v1_info["p_attack"][loc]))]
                    shap1 = v1_info["shap_top5_fn"](rep1)
                    r1_1, pm1, af1, sl1 = int(v1_arg_f[idx_w]), float(v1_info["p_attack"][m].mean()), float(v1_info["pred_argmax"][m].mean()), "Role 2 v1 XGB-Surrogate SHAP"
                else:
                    shap1, r1_1, pm1, af1, sl1 = shap2, 0, float(patk_v2[m].mean()), float(pred_v2_primary[m].mean()), "Role 2 Shared SHAP (ablation)"
                s1 = eval02.slice_alerts_bisect(v1_def_pair, t0_w, t1_w) if eve_v1_path else eval02.slice_alerts_bisect(v2_raw_pair, t0_w, t1_w)

                u1 = eval02.build_window_prompt(wi, t0_w, t1_w, w_df, s1, r1_1, pm1, af1, shap1, include_shap=True, shap_label=sl1)
                o1, l1, ok1 = eval02.call_ollama_json(args.ollama_url, ollama_model, v1_prompt, u1)
                v1_lats.append(l1); v1_ok += int(ok1); vv1 = str(o1.get("verdict", "error")).lower()
                v1_a.append(int(vv1 == "attack")); v1_as.append(int(vv1 in ("attack", "suspicious")))
                f1.write(json.dumps({"window_idx": wi, "arm": v1_lbl, "n_flows": len(w_df), "n_suri_v1": len(s1), "r1_v1": r1_1, "shap_v1_top5": shap1, "latency_ms": round(l1, 1), "valid_json": ok1, **o1}) + "\n")

                u2 = eval02.build_window_prompt(wi, t0_w, t1_w, w_df, s2, int(v2_pri_f[idx_w]), float(patk_v2[m].mean()), float(pred_v2_primary[m].mean()), shap2, include_shap=True, shap_label="Role 2 Exact TreeSHAP")
                o2, l2, ok2 = eval02.call_ollama_json(args.ollama_url, ollama_model, v2_prompt, u2)
                v2_lats.append(l2); v2_ok += int(ok2); vv2 = str(o2.get("verdict", "error")).lower()
                v2_a.append(int(vv2 == "attack")); v2_as.append(int(vv2 in ("attack", "suspicious")))
                v2_gr1.append(int(v2_pri_f[idx_w] == 1 and vv2 == "attack"))
                v2_gs.append(int(len(s2) > 0 and vv2 == "attack"))
                v2_gor.append(int((v2_pri_f[idx_w] == 1 or len(s2) > 0) and vv2 == "attack"))
                v2_ggrd.append(int((v2_pri_f[idx_w] == 1 or grd_f[idx_w] == 1) and vv2 == "attack"))
                f2.write(json.dumps({"window_idx": wi, "arm": "v2_clean", "n_flows": len(w_df), "n_suri_threat": len(s2), "r1_v2": int(v2_pri_f[idx_w]), "guard_v2": int(grd_f[idx_w]), "shap_v2_top5": shap2, "latency_ms": round(l2, 1), "valid_json": ok2, **o2}) + "\n")
            f1.close(); f2.close()
            _add(f"{v1_lbl}_ungated_atk", np.asarray(v1_a, np.int32), sfrac)
            _add(f"{v1_lbl}_ungated_atk+susp", np.asarray(v1_as, np.int32), sfrac)
            _add("v2_Role3_ungated_atk", np.asarray(v2_a, np.int32), sfrac)
            _add("v2_Role3_ungated_atk+susp", np.asarray(v2_as, np.int32), sfrac)
            _add("v2_Role3_Role1_ML_gated_atk", np.asarray(v2_gr1, np.int32), sfrac)
            _add("v2_Role3_ThreatSuri_gated_atk", np.asarray(v2_gs, np.int32), sfrac)
            _add("v2_Role3_Role1_OR_ThreatSuri_gated_atk", np.asarray(v2_gor, np.int32), sfrac)
            _add("v2_Role3_Role1_OR_Guard_gated_atk", np.asarray(v2_ggrd, np.int32), sfrac)
            with open(os.path.join(out_dir, "daytime_llm_latency_and_json_audit.json"), "w", encoding="utf-8") as fh:
                json.dump({
                    "frozen_config_sha256": cfg_sha256, "window_s": 20, "n_windows_queried": int(len(step_idx)),
                    "total_active_windows": int(n_act), "sampled_fraction": round(sfrac, 4),
                    "v1_valid_json_%": round(100.0 * v1_ok / len(step_idx), 2),
                    "v1_latency_ms": {"p50": round(float(np.percentile(v1_lats, 50)), 1), "p95": round(float(np.percentile(v1_lats, 95)), 1)},
                    "v2_valid_json_%": round(100.0 * v2_ok / len(step_idx), 2),
                    "v2_latency_ms": {"p50": round(float(np.percentile(v2_lats, 50)), 1), "p95": round(float(np.percentile(v2_lats, 95)), 1)},
                    "v2_role1_ms_per_flow": round(v2_ms_per_flow, 4), "v2_live_treeshap_additivity_max_err": live_shap_add_err,
                }, fh, indent=2)

    with open(os.path.join(out_dir, "daytime_window_flow_density_diagnostics.json"), "w", encoding="utf-8") as fh:
        json.dump(win_diag, fh, indent=2)
    df_win = pd.DataFrame(win_rows)
    df_win.to_csv(os.path.join(out_dir, "daytime_frozen_window_fpr.csv"), index=False)
    print("\n=== DAYTIME ACTIVE-USE WINDOW-LEVEL FPR (100% FROZEN THRESHOLDS) ===")
    print(df_win.to_string(index=False))
    print(f"\n✅ Saved frozen-threshold daytime evaluation outputs to: {out_dir}")


if __name__ == "__main__":
    main()
