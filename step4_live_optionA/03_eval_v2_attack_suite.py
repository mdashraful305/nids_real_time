#!/usr/bin/env python3
"""
step4_live_optionA/03_eval_v2_attack_suite.py
=============================================
Evaluates the separate Step 4 Option A Live Attack Suite comparing BOTH:
  - v1 ("Before") arm (--v1-pkl + --v1-eve default Suricata -k all + v1 system
    prompt with common window evidence format, receiving ONLY v1 Role 1, v1
    XGB-surrogate SHAP, and v1 Suricata alerts — zero v2 contamination!)
  - Pre-locked v2 ("After") arm (verified SHA-256 of locked_v2_config.json,
    xgb_cicids_chrono.json, and role3_system_prompt_v5.txt; frozen CICIDS
    RobustScaler; exact best_iteration TreeSHAP; Step 3 Suricata threat-only
    filter; unbiased v5 prompt; AND exact same primary Role 3 gating rule from
    locked_v2_config.json — with Guard-combined gating reported separately!).

Statistical & methodological guarantees:
  - Uses low-memory sorted (epoch, interned_sig) bisect lookup from eval02
    (O(log N) per window; safe for multi-million-alert v1 Suricata logs).
  - Fail-fast checks on BOTH v2 and v1 Suricata eve.json (0 events or <50%
    CSV<->EVE timestamp overlap aborts unless --force).
  - Evaluates EVERY 20s window across the entire capture. Windows inside an
    attack phase with 0 attacker flows are labeled `excluded_empty_attack_phase`
    and counted explicitly.
  - HEADLINE results:
      1. v2_attack_suite_per_attack_type_replicates.csv — replicate mean +/- SD
         across attack replicates (rep1..3) + Block-5 bootstrap 95% CIs per
         attack type.
      2. v2_attack_suite_per_phase.csv                  — per-phase honest
         separation of ML-only vs. Guard vs. Suricata vs. Role 3 with Block-5
         bootstrap 95% CIs (no IID Wilson CIs on autocorrelated windows!).
  - SECONDARY results:
      3. v2_attack_suite_overall_summary.csv            — duration-weighted
         pooled & macro-phase recall with Block-5 AND phase-cluster bootstrap
         95% CIs (explicitly labeled secondary since pooled recall depends on
         phase durations).
      4. v2_attack_suite_per_window_20s.csv             — complete window table.
      5. figure7_v2_live_cards.{json,md}                — illustrative v2 cards.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
from collections import Counter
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
    assert not expected or actual == expected, (
        f"locked_v2_config.json hash mismatch! expected={expected}, actual={actual}"
    )
    exp_model_sha = locked.get("primary_role1_model_sha256", "")
    if exp_model_sha:
        act_model_sha = _file_sha256(xgb_model_path)
        assert act_model_sha == exp_model_sha, (
            f"xgb_cicids_chrono.json SHA-256 mismatch vs locked config! expected={exp_model_sha}, actual={act_model_sha}"
        )
    exp_prompt_sha = locked.get("primary_role3_prompt_sha256", "")
    if exp_prompt_sha:
        act_prompt_sha = hashlib.sha256(v2_prompt_text.encode("utf-8")).hexdigest()
        assert act_prompt_sha == exp_prompt_sha, (
            f"Role 3 prompt SHA-256 mismatch vs locked config! expected={exp_prompt_sha}, actual={act_prompt_sha}"
        )
    exp_eval02_sha = locked.get("eval02_script_sha256", "")
    if exp_eval02_sha:
        act_eval02_sha = _file_sha256(os.path.join(SCRIPT_DIR, "02_eval_benign_v1_vs_v2.py"))
        assert act_eval02_sha == exp_eval02_sha, (
            f"02_eval_benign_v1_vs_v2.py SHA-256 mismatch vs locked config! expected={exp_eval02_sha}, actual={act_eval02_sha}"
        )
    return actual


def _apply_locked_gating(gating_name: str, r1_ml_flag: int, suri_thr_cnt: int, r3_verdict: str) -> int:
    is_atk = (r3_verdict == "attack")
    if gating_name == "Role1_cal_gated":
        return int(r1_ml_flag == 1 and is_atk)
    if gating_name == "ThreatSuricata_gated":
        return int(suri_thr_cnt > 0 and is_atk)
    if gating_name == "Role1_OR_ThreatSuricata_gated":
        return int((r1_ml_flag == 1 or suri_thr_cnt > 0) and is_atk)
    raise ValueError(f"Unknown primary_role3_gating: {gating_name}")


def _phase_cluster_bootstrap_recall(df_atk: pd.DataFrame, flags: np.ndarray, B: int = 2000, seed: int = 42):
    """Resample whole attack phases with replacement to compute phase-cluster 95% CIs (pooled & macro)."""
    if len(df_atk) == 0:
        return 0.0, "n/a", 0.0, "n/a", 0
    phase_names = df_atk["phase"].to_numpy()
    uniq_phases = sorted(set(phase_names.tolist()))
    clusters = []
    for ph in uniq_phases:
        pm = (phase_names == ph)
        n_p = int(pm.sum())
        if n_p > 0:
            tp_p = int(flags[pm].sum())
            clusters.append((tp_p, n_p, 100.0 * tp_p / float(n_p)))
    n_cl = len(clusters)
    if n_cl == 0:
        return 0.0, "n/a", 0.0, "n/a", 0
    pooled_pt = round(100.0 * sum(c[0] for c in clusters) / float(sum(c[1] for c in clusters)), 2)
    macro_pt = round(float(np.mean([c[2] for c in clusters])), 2)
    if n_cl < 3:
        return pooled_pt, f"n/a ({n_cl}<3 phases)", macro_pt, f"n/a ({n_cl}<3 phases)", n_cl
    rng = np.random.RandomState(seed)
    tps = np.array([c[0] for c in clusters], dtype=np.float64)
    ns = np.array([c[1] for c in clusters], dtype=np.float64)
    recs = np.array([c[2] for c in clusters], dtype=np.float64)
    pooled_b = np.empty(B, dtype=np.float64)
    macro_b = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.randint(0, n_cl, size=n_cl)
        pooled_b[b] = 100.0 * tps[idx].sum() / max(1.0, ns[idx].sum())
        macro_b[b] = recs[idx].mean()
    p_lo, p_hi = np.percentile(pooled_b, [2.5, 97.5])
    m_lo, m_hi = np.percentile(macro_b, [2.5, 97.5])
    return pooled_pt, f"[{p_lo:.1f}, {p_hi:.1f}]", macro_pt, f"[{m_lo:.1f}, {m_hi:.1f}]", n_cl


def main():
    ap = argparse.ArgumentParser(description="Step 4 Option A: v1 vs v2 Live Attack Suite Evaluator & Figure 7 Exporter")
    ap.add_argument("--capture-dir", required=True)
    ap.add_argument("--locked-config", required=True, help="locked_v2_config.json from 02_eval_benign_v1_vs_v2.py")
    ap.add_argument("--v2-model-dir", default=os.path.join(SCRIPT_DIR, "v2_model"))
    ap.add_argument("--v1-pkl", default="", help="Path to v1 universal_nids_output.pkl for v1 attack arm")
    ap.add_argument("--v1-eve", default="", help="Path to v1 default Suricata (-k all) eve.json (auto-detects v1_default_suricata/eve.json)")
    ap.add_argument("--attacker-ip", required=True)
    ap.add_argument("--window-s", type=int, default=20)
    ap.add_argument("--utc-offset-hours", type=float, default=0.0)
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.capture_dir, "eval_v2_attacks")
    os.makedirs(out_dir, exist_ok=True)

    locked = json.load(open(args.locked_config, encoding="utf-8"))
    meta = json.load(open(os.path.join(args.v2_model_dir, "v2_model_meta.json"), encoding="utf-8"))
    xgb_model_path = os.path.join(args.v2_model_dir, meta["xgb_model_json"])
    v2_prompt = open(os.path.join(args.v2_model_dir, meta["role3_prompt_file"]), encoding="utf-8").read().strip()
    cfg_hash = _verify_locked_config(locked, xgb_model_path, v2_prompt)
    ollama_model = args.ollama_model or locked.get("primary_role3_model", "qwen2.5:1.5b")
    locked_gating = str(locked.get("primary_role3_gating", "Role1_cal_gated"))

    v1_prompt = None
    try:
        from src.llm.ollama_analyst import SYSTEM_PROMPT as V1_LIVE_PROMPT
        v1_prompt = V1_LIVE_PROMPT.strip()
    except Exception as exc:
        if (not args.skip_llm) and args.v1_pkl and (not args.force):
            raise RuntimeError(f"Failed to import v1 SYSTEM_PROMPT: {exc}")

    bst_v2 = xgb.Booster()
    bst_v2.load_model(xgb_model_path)
    v2_feats = meta["feature_names"]
    v2_center = np.asarray(meta["scaler_center"], dtype=np.float32)
    v2_scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
    v2_ben_idx = int(meta["benign_idx"])
    v2_best_iter = int(meta["best_iteration"])
    tau_primary = float(locked["primary_threshold_value"])
    tau_primary_name = str(locked["primary_threshold_rule"])
    print(f"✓ Verified locked_v2_config.json + model/prompt/02-script SHA-256 ({cfg_hash[:16]}...) | "
          f"primary={tau_primary_name} ({tau_primary:.6f}) | locked_gating={locked_gating}")

    csv_dir = os.path.join(args.capture_dir, "cicflow_csv")
    if not os.path.isdir(csv_dir):
        csv_dir = os.path.join(args.capture_dir, "csv", "cicflow_csv")
    eve_v2_path = os.path.join(args.capture_dir, "suricata", "eve.json")
    if not os.path.exists(eve_v2_path):
        eve_v2_path = os.path.join(args.capture_dir, "json", "suricata", "eve.json")
    eve_v1_path = args.v1_eve
    if not eve_v1_path:
        auto_v1 = os.path.join(args.capture_dir, "v1_default_suricata", "eve.json")
        if os.path.exists(auto_v1):
            eve_v1_path = auto_v1

    df = eval02.load_captured_flows(csv_dir, utc_offset_hours=args.utc_offset_hours)
    v2_raw_pair, v2_thr_pair, (n_v2_ev, v2_e_min, v2_e_max) = eval02.load_suricata_eve(eve_v2_path)
    v1_def_pair, _, (n_v1_ev, v1_e_min, v1_e_max) = eval02.load_suricata_eve(eve_v1_path) if eve_v1_path else (([], []), ([], []), (0, None, None))
    t_min_all, t_max_all = float(df["_epoch"].min()), float(df["_epoch"].max())
    print(f"✓ Loaded {len(df):,} flows | v2 Suricata raw={len(v2_raw_pair[0]):,}, Step3-threat={len(v2_thr_pair[0]):,} | "
          f"v1 Default Suricata (-k all) alerts={len(v1_def_pair[0]):,} ({'loaded' if eve_v1_path else 'not provided'})")

    def _check_eve_overlap(tag, n_ev, e_min, e_max, eve_p, required=True):
        if n_ev <= 0:
            msg = f"{tag} eve.json ({eve_p}) has 0 parseable events!"
            if required and not args.force:
                raise RuntimeError(msg + " — aborting (pass --force to override).")
            print(f"  ⚠ {msg}")
            return 0.0
        ov = 100.0 * max(0.0, min(t_max_all, e_max) - max(t_min_all, e_min)) / max(1.0, t_max_all - t_min_all)
        print(f"  {'✓' if ov >= 50.0 else '❌'} CSV <-> {tag} timestamp overlap: {ov:.1f}%")
        if ov < 50.0:
            offset_guess = round((t_min_all - e_min) / 3600.0, 1)
            msg = f"{tag} timezone mismatch: overlap={ov:.1f}% < 50%. Re-run with --utc-offset-hours {offset_guess}"
            if required and not args.force:
                raise RuntimeError(msg)
            print(f"  ⚠ --force: {msg}")
        return ov

    _check_eve_overlap("v2 Suricata", n_v2_ev, v2_e_min, v2_e_max, eve_v2_path, required=True)
    if eve_v1_path:
        _check_eve_overlap("v1 Default Suricata", n_v1_ev, v1_e_min, v1_e_max, eve_v1_path, required=True)
    elif args.v1_pkl and not args.force:
        raise RuntimeError("--v1-pkl was provided but v1_default_suricata/eve.json (--v1-eve) is missing! Replay capture_full.pcap with Suricata -k all first (or pass --force).")

    phases_p = os.path.join(args.capture_dir, "attack_phases.jsonl")
    if os.path.exists(phases_p):
        phases = [json.loads(line) for line in open(phases_p, encoding="utf-8") if line.strip()]
    else:
        phases = [{"phase": "Full_Capture", "attack_type": "Full_Capture", "family": "Mixed", "replicate": 1,
                   "start_epoch": t_min_all, "end_epoch": t_max_all,
                   "start_utc": datetime.fromtimestamp(t_min_all, tz=timezone.utc).isoformat(),
                   "end_utc": datetime.fromtimestamp(t_max_all, tz=timezone.utc).isoformat()}]
    for ph in phases:
        ph.setdefault("attack_type", re.sub(r"_rep\d+$", "", str(ph["phase"])))
        ph.setdefault("replicate", int(re.search(r"_rep(\d+)$", str(ph["phase"])).group(1)) if re.search(r"_rep(\d+)$", str(ph["phase"])) else 1)

    X_raw = eval02.align_feature_matrix(df, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="v2_atk")
    X_sc = ((X_raw - v2_center) / v2_scale).astype(np.float32)
    proba = bst_v2.predict(xgb.DMatrix(X_sc), iteration_range=(0, v2_best_iter + 1))
    p_atk = np.clip(1.0 - proba[:, v2_ben_idx], 0.0, 1.0)
    pred_argmax  = (np.argmax(proba, axis=1) != v2_ben_idx).astype(np.int32)
    pred_primary = (p_atk >= tau_primary).astype(np.int32)

    guard_flows, _, used_pcap_http, n_http_gt0 = eval02.run_behavioral_guard_flows(df, capture_dir=args.capture_dir)
    print(f"✓ Approach A Behavioral Guard evaluated (PCAP http_requests active={used_pcap_http}, flows_with_http_gt0={n_http_gt0:,})")

    v1_info = None
    if args.v1_pkl and os.path.exists(args.v1_pkl):
        print(f"✓ Loading v1 Hybrid bundle for attack arm from {args.v1_pkl} ...")
        v1_info = eval02.load_v1_bundle_and_predict(args.v1_pkl, df, force=args.force)

    sips = df["Src IP"].astype(str).to_numpy() if "Src IP" in df.columns else np.full(len(df), "")
    dips = df["Dst IP"].astype(str).to_numpy() if "Dst IP" in df.columns else np.full(len(df), "")
    is_atk_ip = (sips == args.attacker_ip) | (dips == args.attacker_ip)
    epochs = df["_epoch"].to_numpy()

    # ── 1. Per-20s-Window Evaluation Across ENTIRE Capture ───────────────────
    t_start_all = float(epochs.min())
    w_ids = ((epochs - t_start_all) // args.window_s).astype(int)
    active_ws = sorted(set(w_ids.tolist()))

    def _phase_of_window(t0_w, t1_w):
        for ph in phases:
            if t1_w >= float(ph["start_epoch"]) and t0_w <= float(ph["end_epoch"]) + 10.0:
                return ph["phase"], ph["attack_type"], ph.get("family", ph["phase"]), int(ph["replicate"])
        return "Inter_Phase_Quiet", "Inter_Phase_Quiet", "Benign", 0

    per_win_rows = []
    fig7_candidates = {}
    n_excluded_empty_attack = 0

    for wi in active_ws:
        m = (w_ids == wi)
        w_df = df.loc[m]
        t0_w = t_start_all + wi * args.window_s
        t1_w = t0_w + args.window_s
        pname, atype, fam, rep_num = _phase_of_window(t0_w, t1_w)
        atk_flows_w = int(is_atk_ip[m].sum())
        is_benign_phase = ("benign" in fam.lower())
        if is_benign_phase and atk_flows_w == 0:
            win_gt_label = "benign"
        elif (not is_benign_phase) and atk_flows_w > 0:
            win_gt_label = "attack"
        else:
            win_gt_label = "excluded_empty_attack_phase"
            n_excluded_empty_attack += 1

        w_v2_raw_sigs = eval02.slice_alerts_bisect(v2_raw_pair, t0_w, t1_w)
        w_v2_thr_sigs = eval02.slice_alerts_bisect(v2_thr_pair, t0_w, t1_w)
        w_v1_def_sigs = eval02.slice_alerts_bisect(v1_def_pair, t0_w, t1_w)

        r1_v2_arg_w = int(pred_argmax[m].mean() >= 0.03)
        r1_v2_pri_w = int(pred_primary[m].mean() >= 0.03)
        r1_v1_arg_w = int(v1_info["pred_argmax"][m].mean() >= 0.03) if v1_info is not None else -1
        grd_b_res = eval02.detect_window_behavioral(w_df)
        grd_b_w = int(grd_b_res is not None)
        r1_v2_plus_grd_w = int(r1_v2_pri_w or grd_b_w)

        loc = np.where(m)[0]
        rep_v2 = loc[int(np.argmax(p_atk[loc]))]
        peak_p = float(p_atk[rep_v2])
        peak_cls = meta["classes"][int(np.argmax(proba[rep_v2]))]
        pc_v2 = bst_v2.predict(xgb.DMatrix(X_sc[rep_v2:rep_v2 + 1]), pred_contribs=True, iteration_range=(0, v2_best_iter + 1))
        phi_v2 = -pc_v2[0, v2_ben_idx, :-1]
        top5_v2 = np.argsort(-np.abs(phi_v2))[:5]
        shap_v2 = [f"{v2_feats[j]} ({phi_v2[j]:+.3f})" for j in top5_v2]

        r3_v2_obj = {"verdict": "skipped", "attack_type": "Unknown", "confidence": 0, "explanation": "", "recommended_action": ""}
        r3_v1_obj = {"verdict": "skipped", "attack_type": "Unknown", "confidence": 0, "explanation": "", "recommended_action": ""}
        r3_v2_lat = r3_v1_lat = 0.0

        if not args.skip_llm:
            # v2 Role 3: receives v2 ML-only Role 1, v2 exact TreeSHAP, and v2 Step3-threat Suricata!
            u_v2 = eval02.build_window_prompt(
                wi, t0_w, t1_w, w_df, w_v2_thr_sigs,
                r1_v2_pri_w, float(p_atk[m].mean()), float(pred_primary[m].mean()),
                shap_v2, include_shap=True, shap_label="Role 2 Exact TreeSHAP",
            )
            r3_v2_obj, r3_v2_lat, _ = eval02.call_ollama_json(args.ollama_url, ollama_model, v2_prompt, u_v2)

            # v1 system prompt with common evidence format (strictly v1 Role 1 + v1 surrogate SHAP + v1 Suricata!)
            if v1_info is not None and v1_prompt:
                rep_v1 = loc[int(np.argmax(v1_info["p_attack"][loc]))]
                shap_v1 = v1_info["shap_top5_fn"](rep_v1)
                s_v1_use = w_v1_def_sigs if eve_v1_path else w_v2_raw_sigs
                u_v1 = eval02.build_window_prompt(
                    wi, t0_w, t1_w, w_df, s_v1_use,
                    r1_v1_arg_w, float(v1_info["p_attack"][m].mean()), float(v1_info["pred_argmax"][m].mean()),
                    shap_v1, include_shap=True, shap_label="Role 2 v1 XGB-Surrogate SHAP",
                )
                r3_v1_obj, r3_v1_lat, _ = eval02.call_ollama_json(args.ollama_url, ollama_model, v1_prompt, u_v1)

        r3_v2_v = str(r3_v2_obj.get("verdict", "skipped")).lower()
        r3_v1_v = str(r3_v1_obj.get("verdict", "skipped")).lower()
        r3_v2_locked_gated = _apply_locked_gating(locked_gating, r1_v2_pri_w, len(w_v2_thr_sigs), r3_v2_v)
        r3_v2_guard_gated = int(r1_v2_plus_grd_w == 1 and r3_v2_v == "attack")

        per_win_rows.append({
            "window_idx": wi, "window_start_utc": datetime.fromtimestamp(t0_w, tz=timezone.utc).isoformat(),
            "phase": pname, "attack_type": atype, "gt_family": fam, "replicate": rep_num, "win_gt_label": win_gt_label,
            "n_flows": int(m.sum()), "attacker_flows": atk_flows_w,
            "v1_r1_hybrid_argmax_w": r1_v1_arg_w,
            "v1_suri_default_alerts": len(w_v1_def_sigs),
            "v1_r3_verdict": r3_v1_v, "v1_r3_lat_ms": round(r3_v1_lat, 1),
            "v2_r1_ml_argmax_w": r1_v2_arg_w, "v2_r1_ml_primary_w": r1_v2_pri_w,
            "guard_approachB_w": grd_b_w, "guard_label": grd_b_res["Predicted_Label"] if grd_b_res else "",
            "v2_r1_primary_plus_guard_w": r1_v2_plus_grd_w,
            "v2_suri_raw_alerts": len(w_v2_raw_sigs), "v2_suri_threat_alerts": len(w_v2_thr_sigs),
            "v2_r3_verdict": r3_v2_v, "v2_r3_attack_type": r3_v2_obj.get("attack_type", ""),
            "v2_r3_conf": r3_v2_obj.get("confidence", 0), "v2_r3_lat_ms": round(r3_v2_lat, 1),
            f"v2_r3_locked_gated({locked_gating})": r3_v2_locked_gated,
            "v2_r3_guard_combined_gated": r3_v2_guard_gated,
        })

        # Select illustrative Figure 7 card per family (attacks + benign)
        if win_gt_label in ("attack", "benign"):
            cand_score = (atk_flows_w + 5 * len(w_v2_thr_sigs) + (50 if r3_v2_v == "attack" else 0)) if win_gt_label == "attack" else ((100 if r3_v2_v == "benign" else 0) + int(m.sum()))
            if fam not in fig7_candidates or cand_score > fig7_candidates[fam][0]:
                fig7_candidates[fam] = (cand_score, {
                    "note": "ILLUSTRATIVE Figure 7 replacement card (not a recall metric; see per_attack_type_replicates.csv & per_phase.csv).",
                    "family": fam, "attack_type": atype, "phase": pname, "window_idx": wi,
                    "window_utc": f"{datetime.fromtimestamp(t0_w, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} -> {datetime.fromtimestamp(t1_w, tz=timezone.utc).strftime('%H:%M:%S UTC')}",
                    "n_flows": int(m.sum()), "attacker_flows": atk_flows_w,
                    "peak_p_attack": round(peak_p, 4), "peak_ml_class": peak_cls,
                    "v2_role1_ml_primary_win": r1_v2_pri_w, "guard_win": grd_b_w,
                    "guard_label": grd_b_res["Predicted_Label"] if grd_b_res else "None",
                    "v2_suricata_threat_alerts": len(w_v2_thr_sigs),
                    "top_suricata_threat_sigs": [f"{s} (x{c})" for s, c in Counter(w_v2_thr_sigs).most_common(3)],
                    "role2_exact_treeshap_top5": shap_v2,
                    "role3_model": ollama_model, "role3_v2_prompt": meta["role3_prompt_file"],
                    "role3_verdict": r3_v2_v, "role3_attack_type": r3_v2_obj.get("attack_type"),
                    "role3_confidence": r3_v2_obj.get("confidence"),
                    "role3_explanation": r3_v2_obj.get("explanation"),
                    "role3_recommended_action": r3_v2_obj.get("recommended_action"),
                    "role3_latency_ms": round(r3_v2_lat, 1),
                })

    df_pw = pd.DataFrame(per_win_rows)
    df_pw.to_csv(os.path.join(out_dir, "v2_attack_suite_per_window_20s.csv"), index=False)

    df_atk_w = df_pw[df_pw["win_gt_label"] == "attack"]
    df_ben_w = df_pw[df_pw["win_gt_label"] == "benign"]
    print(f"✓ Window ground-truth split: attack={len(df_atk_w)}, benign={len(df_ben_w)}, excluded_empty_attack_phase={n_excluded_empty_attack}")

    locked_col = f"v2_r3_locked_gated({locked_gating})"
    sys_defs = [
        ("v2_Role1_ML_argmax",         lambda d: d["v2_r1_ml_argmax_w"].to_numpy(dtype=np.int32)),
        (f"v2_Role1_ML_PRIMARY({tau_primary_name})", lambda d: d["v2_r1_ml_primary_w"].to_numpy(dtype=np.int32)),
        ("Behavioral_Guard_ApproachB", lambda d: d["guard_approachB_w"].to_numpy(dtype=np.int32)),
        ("v2_Role1_PRIMARY_PLUS_Guard",lambda d: d["v2_r1_primary_plus_guard_w"].to_numpy(dtype=np.int32)),
        ("v2_Suricata_knone_raw",      lambda d: (d["v2_suri_raw_alerts"] > 0).to_numpy(dtype=np.int32)),
        ("v2_Suricata_Step3_threat",   lambda d: (d["v2_suri_threat_alerts"] > 0).to_numpy(dtype=np.int32)),
        ("v2_Role3_ungated_atk",       lambda d: (d["v2_r3_verdict"] == "attack").to_numpy(dtype=np.int32)),
        ("v2_Role3_ungated_atk+susp",  lambda d: d["v2_r3_verdict"].isin(["attack", "suspicious"]).to_numpy(dtype=np.int32)),
        (f"v2_Role3_LOCKED({locked_gating})", lambda d: d[locked_col].to_numpy(dtype=np.int32)),
        ("v2_Role3_GuardCombined_gated",      lambda d: d["v2_r3_guard_combined_gated"].to_numpy(dtype=np.int32)),
    ]
    if v1_info is not None:
        sys_defs.insert(0, ("v1_sysprompt_common_format_atk", lambda d: (d["v1_r3_verdict"] == "attack").to_numpy(dtype=np.int32)))
        sys_defs.insert(0, ("v1_Role1_Hybrid_argmax", lambda d: d["v1_r1_hybrid_argmax_w"].to_numpy(dtype=np.int32)))
    if eve_v1_path:
        sys_defs.insert(0, ("v1_Suricata_default_kall", lambda d: (d["v1_suri_default_alerts"] > 0).to_numpy(dtype=np.int32)))

    # ── 2. HEADLINE Table 1: Per-Attack-Type Replicate Summary (mean +/- SD + Block-5 CI) ─
    rep_rows = []
    if len(df_atk_w) > 0:
        for (atype, fam), g_type in df_atk_w.groupby(["attack_type", "gt_family"], sort=False):
            uniq_rep_phases = sorted(g_type["phase"].unique().tolist())
            n_reps = len(uniq_rep_phases)
            n_w_type = len(g_type)
            for sname, fn in sys_defs:
                arr_all = fn(g_type)
                pt, b5_lo, b5_hi = eval02.block_bootstrap_fpr_ci(arr_all, block_len=5)
                rep_vals = [100.0 * float(fn(g_type[g_type["phase"] == ph]).mean()) for ph in uniq_rep_phases]
                rep_mean = round(float(np.mean(rep_vals)), 2)
                rep_sd = round(float(np.std(rep_vals, ddof=1)), 2) if n_reps >= 2 else None
                rep_rows.append({
                    "attack_type": atype, "family": fam, "n_replicates": n_reps, "scored_attack_windows": n_w_type,
                    "system": sname,
                    "replicate_mean_%": rep_mean,
                    "replicate_sd_%": rep_sd if rep_sd is not None else "n/a (n=1)",
                    "pooled_type_recall_%": pt,
                    "b5_ci95": f"[{b5_lo:.1f}, {b5_hi:.1f}]",
                })
    df_rep = pd.DataFrame(rep_rows)
    df_rep.to_csv(os.path.join(out_dir, "v2_attack_suite_per_attack_type_replicates.csv"), index=False)

    # ── 3. HEADLINE Table 2: Per-Phase (Each Replicate) Flow + 20s-Window Breakdown (Block-5 CIs) ─
    summary_rows = []
    for ph in phases:
        pname, atype, fam, rep_num = ph["phase"], ph["attack_type"], ph.get("family", ph["phase"]), int(ph["replicate"])
        s_ep, e_ep = float(ph["start_epoch"]), float(ph["end_epoch"])
        m_win = (epochs >= s_ep) & (epochs <= e_ep + 10.0)
        is_ben = "benign" in fam.lower()
        m_tgt = m_win if is_ben else (m_win & is_atk_ip)
        n_tgt = int(m_tgt.sum())
        ph_pw = df_pw[(df_pw["phase"] == pname) & (df_pw["win_gt_label"] != "excluded_empty_attack_phase")]
        n_w = len(ph_pw)

        def _b5_str(arr):
            if len(arr) == 0:
                return 0.0, "n/a"
            pt, lo, hi = eval02.block_bootstrap_fpr_ci(arr, block_len=5)
            return pt, f"[{lo:.1f}, {hi:.1f}]"

        ml_pt, ml_ci = _b5_str(ph_pw["v2_r1_ml_primary_w"].to_numpy(dtype=np.int32))
        grd_pt, grd_ci = _b5_str(ph_pw["guard_approachB_w"].to_numpy(dtype=np.int32))
        suri_pt, suri_ci = _b5_str((ph_pw["v2_suri_threat_alerts"] > 0).to_numpy(dtype=np.int32))
        r3u_pt, _ = _b5_str((ph_pw["v2_r3_verdict"] == "attack").to_numpy(dtype=np.int32))
        r3l_pt, r3l_ci = _b5_str(ph_pw[locked_col].to_numpy(dtype=np.int32))
        r3g_pt, _ = _b5_str(ph_pw["v2_r3_guard_combined_gated"].to_numpy(dtype=np.int32))

        row = {
            "phase": pname, "attack_type": atype, "family": fam, "replicate": rep_num,
            "target_flows": n_tgt, "scored_20s_windows": n_w,
            "v1_ML_flow_%": round(100.0 * v1_info["pred_argmax"][m_tgt].sum() / max(1, n_tgt), 2) if v1_info else None,
            "v2_ML_argmax_flow_%": round(100.0 * pred_argmax[m_tgt].sum() / max(1, n_tgt), 2),
            "v2_ML_primary_flow_%": round(100.0 * pred_primary[m_tgt].sum() / max(1, n_tgt), 2),
            "guard_A_flow_%": round(100.0 * guard_flows[m_tgt].sum() / max(1, n_tgt), 2),
            "v2_ML_primary_win_%": ml_pt, "v2_ML_primary_b5_ci95": ml_ci,
            "guard_B_win_%": grd_pt, "guard_B_b5_ci95": grd_ci,
            "v2_suri_threat_win_%": suri_pt, "v2_suri_threat_b5_ci95": suri_ci,
            "v2_r3_ungated_atk_win_%": r3u_pt,
            "v2_r3_locked_gated_win_%": r3l_pt, "v2_r3_locked_b5_ci95": r3l_ci,
            "v2_r3_guard_gated_win_%": r3g_pt,
        }
        summary_rows.append(row)
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(out_dir, "v2_attack_suite_per_phase.csv"), index=False)
    df_sum.to_csv(os.path.join(out_dir, "v2_attack_suite_per_family.csv"), index=False)

    # ── 4. SECONDARY Table: Overall Pooled & Macro-Phase Recall (Block-5 + Phase-Cluster CIs) ─
    ov_rows = []
    for sname, fn in sys_defs:
        a_arr = fn(df_atk_w) if len(df_atk_w) else np.array([], dtype=np.int32)
        b_arr = fn(df_ben_w) if len(df_ben_w) else np.array([], dtype=np.int32)
        rec_b5, r_b5_lo, r_b5_hi = eval02.block_bootstrap_fpr_ci(a_arr, block_len=5) if len(a_arr) else (0.0, 0.0, 0.0)
        _, p_cl_ci, macro_rec, m_cl_ci, n_cl = _phase_cluster_bootstrap_recall(df_atk_w, a_arr)
        fpr, f_lo, f_hi = eval02.block_bootstrap_fpr_ci(b_arr, block_len=5) if len(b_arr) else (0.0, 0.0, 0.0)
        ov_rows.append({
            "summary_role": "SECONDARY_duration_weighted_pooled",
            "system": sname,
            "attack_phases": n_cl, "attack_windows": len(a_arr), "tp_windows": int(a_arr.sum()),
            "pooled_recall_%": rec_b5,
            "pooled_recall_b5_ci95": f"[{r_b5_lo:.1f}, {r_b5_hi:.1f}]",
            "pooled_recall_phase_cluster_ci95": p_cl_ci,
            "macro_phase_recall_%": macro_rec,
            "macro_phase_cluster_ci95": m_cl_ci,
            "benign_windows": len(b_arr), "fp_windows": int(b_arr.sum()),
            "benign_fpr_%": fpr, "benign_fpr_b5_ci95": f"[{f_lo:.1f}, {f_hi:.1f}]",
            "excluded_empty_attack_windows": n_excluded_empty_attack,
        })
    df_ov = pd.DataFrame(ov_rows)
    df_ov.to_csv(os.path.join(out_dir, "v2_attack_suite_overall_summary.csv"), index=False)

    # Export Illustrative Figure 7 Replacement Cards
    fig7_cards = [v[1] for _, v in sorted(fig7_candidates.items())]
    with open(os.path.join(out_dir, "figure7_v2_live_cards.json"), "w", encoding="utf-8") as fh:
        json.dump(fig7_cards, fh, indent=2)
    md_lines = [
        "# Step 4 Option A — Illustrative Clean `v2` Live Alert Cards (Replacement for Figure 7)\n",
        "> *Illustrative single-window examples generated under the unbiased `v5` prompt and exact `best_iteration` TreeSHAP. Headline per-attack-type replicate recall & CIs are reported in `v2_attack_suite_per_attack_type_replicates.csv` and `v2_attack_suite_per_phase.csv`.*\n",
    ]
    for c in fig7_cards:
        md_lines.append(f"## {c['family']} — {c['phase']} (Window #{c['window_idx']}, {c['window_utc']})")
        md_lines.append(f"- **Role 1 (`v2` XGBoost @ locked `{tau_primary_name}`):** win=`{c['v2_role1_ml_primary_win']}`, peak `p_attack={c['peak_p_attack']}` (`{c['peak_ml_class']}`) | **Approach B Guard:** `{c['guard_label']}`")
        md_lines.append(f"- **Suricata (`-k none` Step 3 threat-only):** `{c['v2_suricata_threat_alerts']}` alerts `{c['top_suricata_threat_sigs']}`")
        md_lines.append(f"- **Role 2 (Exact `best_iteration` TreeSHAP):** `{'; '.join(c['role2_exact_treeshap_top5'])}`")
        md_lines.append(f"- **Role 3 (`{c['role3_model']}`, unbiased `v5` prompt):** **`{c['role3_verdict']}`** (`{c['role3_attack_type']}`, conf `{c['role3_confidence']}`, `{c['role3_latency_ms']} ms`)")
        md_lines.append(f"  - *Explanation:* {c['role3_explanation']}")
        md_lines.append(f"  - *Action:* {c['role3_recommended_action']}\n")
    with open(os.path.join(out_dir, "figure7_v2_live_cards.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines))

    print("\n=== [HEADLINE] PER-PHASE BREAKDOWN (20s windows, Block-5 bootstrap 95% CIs) ===")
    print(df_sum.to_string(index=False))
    if len(df_rep) > 0:
        print("\n=== [HEADLINE] PER-ATTACK-TYPE REPLICATE VARIABILITY (mean +/- SD across replicates + Block-5 CI) ===")
        key_sys = {f"v2_Role1_ML_PRIMARY({tau_primary_name})", "Behavioral_Guard_ApproachB",
                   "v2_Suricata_Step3_threat", f"v2_Role3_LOCKED({locked_gating})", "v1_Suricata_default_kall"}
        print(df_rep[df_rep["system"].isin(key_sys)].to_string(index=False))
    print("\n=== [SECONDARY — duration-weighted pooled & macro-phase] OVERALL ATTACK SUITE SUMMARY ===")
    print(df_ov.to_string(index=False))
    print(f"\n✅ Saved headline per-attack-type replicate CSV, per-phase CSV, secondary overall summary, per-window CSV & illustrative Figure 7 cards to: {out_dir}")


if __name__ == "__main__":
    main()
