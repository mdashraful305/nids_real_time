#!/usr/bin/env python3
"""
step4_live_optionA/04_role3_2x2_and_7b_ablation.py
==================================================
Runs the Step 4 Role 3 2x2 Prompt x Evidence Ablation + qwen2.5:7b Check on the
live attack suite (answering Review Points #3 and #9):

  1. Records Ollama model digests (/api/tags & /api/show) on BOTH the active
     GPU tunnel (--ollama-url) and optional local laptop (--laptop-ollama-url)
     to verify identical qwen2.5:1.5b weights across hardware.
  2. Evaluates all scored attack + benign windows (skipping empty attack-phase
     windows and dropping invalid phases like PortScan_Service_rep3 -> n=52
     attack + 61 benign = 113 windows, ~5-8 min on Colab GPU):
       Arm A: v1_prompt + v1_evidence  (qwen2.5:1.5b)
       Arm B: v1_prompt + v2_evidence  (qwen2.5:1.5b) -> isolates PROMPT effect
       Arm C: v2_prompt + v1_evidence  (qwen2.5:1.5b) -> isolates EVIDENCE/THRESHOLD effect
       Arm D: v2_prompt + v2_evidence  (qwen2.5:1.5b) -> full v2 (1.5B)
       Arm E: v2_prompt + v2_evidence  (qwen2.5:7b)   -> isolates MODEL-SIZE effect
  3. Reports strict `attack` recall/FPR, `atk+susp` recall/FPR, locked-gated
     recall/FPR, exact attack-type accuracy on TP windows, independent detections
     (where r1==0 & suri_threat==0), valid JSON %, and latency.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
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


def _verify_locked(locked: dict, xgb_path: str, v2_prompt: str) -> str:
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


def _query_ollama_digest(base_url: str, model_names: list) -> dict:
    info = {"url": base_url, "reachable": False, "tags": {}, "models": {}}
    if not base_url:
        return info
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=15)
        if r.status_code == 200:
            info["reachable"] = True
            for m in r.json().get("models", []):
                info["tags"][m.get("name", "")] = {
                    "digest": m.get("digest", ""),
                    "size_bytes": m.get("size", 0),
                    "details": m.get("details", {}),
                }
        for mn in model_names:
            if not mn:
                continue
            rs = requests.post(f"{base_url.rstrip('/')}/api/show", json={"name": mn}, timeout=15)
            if rs.status_code == 200:
                d = rs.json()
                info["models"][mn] = {
                    "details": d.get("details", {}),
                    "digest_from_tags": info["tags"].get(mn, {}).get("digest", ""),
                    "parameters": str(d.get("parameters", ""))[:200],
                }
    except Exception as exc:
        info["error"] = str(exc)
    return info


def _norm_family(s: str) -> str:
    t = str(s or "").strip().lower()
    if "web" in t: return "web attack"
    if "brute" in t or "ssh" in t or "pop3" in t: return "brute force"
    if "scan" in t: return "portscan"
    if "dos" in t or "flood" in t: return "dos"
    if "benign" in t or "normal" in t: return "benign"
    return t


def main():
    ap = argparse.ArgumentParser(description="Step 4 Role 3 2x2 Prompt x Evidence Ablation + 7B Check")
    ap.add_argument("--capture-dir", required=True)
    ap.add_argument("--locked-config", required=True)
    ap.add_argument("--v2-model-dir", default=os.path.join(SCRIPT_DIR, "v2_model"))
    ap.add_argument("--v1-pkl", required=True)
    ap.add_argument("--attacker-ip", default="192.168.1.191")
    ap.add_argument("--window-s", type=int, default=20)
    ap.add_argument("--utc-offset-hours", type=float, default=6.0)
    ap.add_argument("--ollama-url", required=True, help="GPU tunnel or local Ollama URL for ablation")
    ap.add_argument("--laptop-ollama-url", default="http://localhost:11434", help="Optional local Ollama URL to cross-check model digest")
    ap.add_argument("--model-15b", default="qwen2.5:1.5b")
    ap.add_argument("--model-7b", default="qwen2.5:7b", help="Set to '' to skip 7B arm")
    ap.add_argument("--drop-invalid-phases", default="PortScan_Service_rep3", help="Comma-separated invalid phases to drop (default: PortScan_Service_rep3 -> n=52)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.capture_dir, "eval_role3_2x2_and_7b")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Log exact Ollama model digests across GPU tunnel & local laptop (Point #9)
    digests = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_endpoint": _query_ollama_digest(args.ollama_url, [args.model_15b, args.model_7b]),
        "laptop_endpoint": _query_ollama_digest(args.laptop_ollama_url, [args.model_15b]),
    }
    d_gpu = digests["eval_endpoint"]["tags"].get(args.model_15b, {}).get("digest", "")
    d_lap = digests["laptop_endpoint"]["tags"].get(args.model_15b, {}).get("digest", "")
    digests["same_15b_digest_laptop_vs_eval"] = (bool(d_gpu) and d_gpu == d_lap)
    with open(os.path.join(out_dir, "role3_model_digests.json"), "w", encoding="utf-8") as fh:
        json.dump(digests, fh, indent=2)
    print(f"✓ Model digest check ({args.model_15b}): eval={d_gpu[:16] or 'n/a'} | laptop={d_lap[:16] or 'n/a'} | match={digests['same_15b_digest_laptop_vs_eval']}")

    has_7b = bool(args.model_7b) and (args.model_7b in digests["eval_endpoint"]["tags"] or args.model_7b in digests["eval_endpoint"]["models"])
    if args.model_7b and not has_7b:
        print(f"  ⚠ {args.model_7b} not found on {args.ollama_url} — will skip 7B arm (pull {args.model_7b} first to include it).")

    # 2. Verify locked config & load v1 + v2 prompts, models, flows, and Suricata logs
    locked = json.load(open(args.locked_config, encoding="utf-8"))
    meta = json.load(open(os.path.join(args.v2_model_dir, "v2_model_meta.json"), encoding="utf-8"))
    xgb_path = os.path.join(args.v2_model_dir, meta["xgb_model_json"])
    v2_prompt = open(os.path.join(args.v2_model_dir, meta["role3_prompt_file"]), encoding="utf-8").read().strip()
    cfg_sha = _verify_locked(locked, xgb_path, v2_prompt)
    tau_pri = float(locked["primary_threshold_value"])

    from src.llm.ollama_analyst import SYSTEM_PROMPT as V1_LIVE_PROMPT
    v1_prompt = V1_LIVE_PROMPT.strip()

    bst_v2 = xgb.Booster(); bst_v2.load_model(xgb_path)
    v2_feats = meta["feature_names"]
    v2_center = np.asarray(meta["scaler_center"], dtype=np.float32)
    v2_scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
    v2_ben_idx = int(meta["benign_idx"])
    v2_best_iter = int(meta["best_iteration"])

    csv_dir = os.path.join(args.capture_dir, "cicflow_csv")
    eve_v2 = os.path.join(args.capture_dir, "suricata", "eve.json")
    eve_v1 = os.path.join(args.capture_dir, "v1_default_suricata", "eve.json")
    df = eval02.load_captured_flows(csv_dir, utc_offset_hours=args.utc_offset_hours)
    v2_raw_pair, v2_thr_pair, _ = eval02.load_suricata_eve(eve_v2)
    v1_def_pair, _, _ = eval02.load_suricata_eve(eve_v1)

    X_raw = eval02.align_feature_matrix(df, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="v2_abl")
    X_sc = ((X_raw - v2_center) / v2_scale).astype(np.float32)
    proba = bst_v2.predict(xgb.DMatrix(X_sc), iteration_range=(0, v2_best_iter + 1))
    p_atk = np.clip(1.0 - proba[:, v2_ben_idx], 0.0, 1.0)
    pred_pri = (p_atk >= tau_pri).astype(np.int32)
    v1_info = eval02.load_v1_bundle_and_predict(args.v1_pkl, df, force=args.force)

    phases = [json.loads(l) for l in open(os.path.join(args.capture_dir, "attack_phases.jsonl"), encoding="utf-8") if l.strip()]
    drop_phases = {p.strip() for p in args.drop_invalid_phases.split(",") if p.strip()}
    sips = df["Src IP"].astype(str).to_numpy()
    dips = df["Dst IP"].astype(str).to_numpy()
    is_atk_ip = (sips == args.attacker_ip) | (dips == args.attacker_ip)
    epochs = df["_epoch"].to_numpy()
    t_start_all = float(epochs.min())
    w_ids = ((epochs - t_start_all) // args.window_s).astype(int)
    active_ws = sorted(set(w_ids.tolist()))

    def _phase_of_window(t0_w, t1_w):
        for ph in phases:
            if t1_w >= float(ph["start_epoch"]) and t0_w <= float(ph["end_epoch"]) + 10.0:
                return ph["phase"], ph.get("family", ph["phase"])
        return "Inter_Phase_Quiet", "Benign"

    # Build window evidence packets once for scored attack + benign windows only
    windows = []
    for wi in active_ws:
        m = (w_ids == wi)
        t0_w, t1_w = t_start_all + wi * args.window_s, t_start_all + (wi + 1) * args.window_s
        pname, fam = _phase_of_window(t0_w, t1_w)
        if pname in drop_phases:
            continue
        atk_f = int(is_atk_ip[m].sum())
        is_ben = ("benign" in fam.lower())
        if is_ben and atk_f == 0:
            gt = "benign"
        elif (not is_ben) and atk_f > 0:
            gt = "attack"
        else:
            continue  # skip empty attack-phase windows!

        w_df = df.loc[m]
        loc = np.where(m)[0]
        # v2 evidence
        r1_v2 = int(pred_pri[m].mean() >= 0.03)
        rep2 = loc[int(np.argmax(p_atk[loc]))]
        pc2 = bst_v2.predict(xgb.DMatrix(X_sc[rep2:rep2 + 1]), pred_contribs=True, iteration_range=(0, v2_best_iter + 1))
        phi2 = -pc2[0, v2_ben_idx, :-1]
        shap2 = [f"{v2_feats[j]} ({phi2[j]:+.3f})" for j in np.argsort(-np.abs(phi2))[:5]]
        s2 = eval02.slice_alerts_bisect(v2_thr_pair, t0_w, t1_w)
        u_v2 = eval02.build_window_prompt(wi, t0_w, t1_w, w_df, s2, r1_v2, float(p_atk[m].mean()), float(pred_pri[m].mean()), shap2, True, "Role 2 Exact TreeSHAP")

        # v1 evidence
        r1_v1 = int(v1_info["pred_argmax"][m].mean() >= 0.03)
        rep1 = loc[int(np.argmax(v1_info["p_attack"][loc]))]
        shap1 = v1_info["shap_top5_fn"](rep1)
        s1 = eval02.slice_alerts_bisect(v1_def_pair, t0_w, t1_w)
        u_v1 = eval02.build_window_prompt(wi, t0_w, t1_w, w_df, s1, r1_v1, float(v1_info["p_attack"][m].mean()), float(v1_info["pred_argmax"][m].mean()), shap1, True, "Role 2 v1 XGB-Surrogate SHAP")

        windows.append({
            "window_idx": wi, "phase": pname, "gt_family": fam, "gt": gt,
            "r1_v2": r1_v2, "n_suri_v2_thr": len(s2), "r1_v1": r1_v1, "n_suri_v1": len(s1),
            "u_v1": u_v1, "u_v2": u_v2,
        })

    n_atk = sum(1 for w in windows if w["gt"] == "attack")
    n_ben = sum(1 for w in windows if w["gt"] == "benign")
    print(f"✓ Prepared {len(windows)} scored windows (attack={n_atk}, benign={n_ben}; dropped={sorted(drop_phases)})")

    arms = [
        ("v1_prompt__v1_evidence__1.5b", v1_prompt, "u_v1", args.model_15b),
        ("v1_prompt__v2_evidence__1.5b", v1_prompt, "u_v2", args.model_15b),
        ("v2_prompt__v1_evidence__1.5b", v2_prompt, "u_v1", args.model_15b),
        ("v2_prompt__v2_evidence__1.5b", v2_prompt, "u_v2", args.model_15b),
    ]
    if has_7b:
        arms.append(("v2_prompt__v2_evidence__7b", v2_prompt, "u_v2", args.model_7b))

    pw_out = open(os.path.join(out_dir, "role3_2x2_per_window.jsonl"), "w", encoding="utf-8")
    summary_rows = []
    for arm_name, sys_p, u_key, mdl in arms:
        print(f"  ▶ Running arm: {arm_name} ({mdl}) on {len(windows)} windows...")
        atk_flags, atk_as_flags, atk_gated, ben_flags, ben_as_flags, ben_gated = [], [], [], [], [], []
        lats, ok_cnt = [], 0
        tp_type_ok = tp_total = indep_atk = 0
        for w in windows:
            obj, lat, ok = eval02.call_ollama_json(args.ollama_url, mdl, sys_p, w[u_key], timeout=120)
            lats.append(lat); ok_cnt += int(ok)
            v = str(obj.get("verdict", "error")).lower()
            is_a = int(v == "attack")
            is_as = int(v in ("attack", "suspicious"))
            r1_gate = w["r1_v2"] if u_key == "u_v2" else w["r1_v1"]
            g_a = int(r1_gate == 1 and is_a == 1)
            if w["gt"] == "attack":
                atk_flags.append(is_a); atk_as_flags.append(is_as); atk_gated.append(g_a)
                if is_a:
                    tp_total += 1
                    if _norm_family(obj.get("attack_type", "")) == _norm_family(w["gt_family"]):
                        tp_type_ok += 1
                    if u_key == "u_v2" and w["r1_v2"] == 0 and w["n_suri_v2_thr"] == 0:
                        indep_atk += 1
            else:
                ben_flags.append(is_a); ben_as_flags.append(is_as); ben_gated.append(g_a)
            pw_out.write(json.dumps({
                "arm": arm_name, "model": mdl, "window_idx": w["window_idx"],
                "phase": w["phase"], "gt_family": w["gt_family"], "gt": w["gt"],
                "r1_v2": w["r1_v2"], "n_suri_v2_thr": w["n_suri_v2_thr"],
                "latency_ms": round(lat, 1), "valid_json": ok, **obj,
            }) + "\n")
        pw_out.flush()

        a_pt, a_lo, a_hi = eval02.block_bootstrap_fpr_ci(np.asarray(atk_flags, np.int32), block_len=5)
        as_pt, _, _ = eval02.block_bootstrap_fpr_ci(np.asarray(atk_as_flags, np.int32), block_len=5)
        ag_pt, _, _ = eval02.block_bootstrap_fpr_ci(np.asarray(atk_gated, np.int32), block_len=5)
        b_pt, b_lo, b_hi = eval02.block_bootstrap_fpr_ci(np.asarray(ben_flags, np.int32), block_len=5)
        bas_pt, _, _ = eval02.block_bootstrap_fpr_ci(np.asarray(ben_as_flags, np.int32), block_len=5)
        bg_pt, _, _ = eval02.block_bootstrap_fpr_ci(np.asarray(ben_gated, np.int32), block_len=5)
        summary_rows.append({
            "arm": arm_name, "model": mdl, "n_attack": n_atk, "n_benign": n_ben,
            "strict_atk_recall_%": a_pt, "strict_atk_recall_b5_ci95": f"[{a_lo:.1f}, {a_hi:.1f}]",
            "strict_atk_benign_fpr_%": b_pt, "strict_atk_fpr_b5_ci95": f"[{b_lo:.1f}, {b_hi:.1f}]",
            "atk+susp_recall_%": as_pt, "atk+susp_benign_fpr_%": bas_pt,
            "r1_gated_recall_%": ag_pt, "r1_gated_benign_fpr_%": bg_pt,
            "tp_exact_type_acc": f"{tp_type_ok}/{tp_total} ({100*tp_type_ok/max(1,tp_total):.1f}%)" if tp_total else "n/a",
            "independent_tp_no_r1_no_suri": indep_atk,
            "valid_json_%": round(100.0 * ok_cnt / len(windows), 2),
            "p50_lat_ms": round(float(np.percentile(lats, 50)), 1),
            "p95_lat_ms": round(float(np.percentile(lats, 95)), 1),
        })
    pw_out.close()

    df_res = pd.DataFrame(summary_rows)
    df_res.to_csv(os.path.join(out_dir, "role3_2x2_and_7b_summary.csv"), index=False)
    print("\n=== ROLE 3 2x2 PROMPT x EVIDENCE ABLATION + 7B SUMMARY ===")
    print(df_res.to_string(index=False))
    print(f"\n✅ Saved 2x2 ablation, per-window JSONL & model digests to: {out_dir}")


if __name__ == "__main__":
    main()
