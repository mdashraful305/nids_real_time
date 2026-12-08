#!/usr/bin/env python3
"""
step4_live_optionA/02_eval_benign_v1_vs_v2.py
=============================================
Option A "Before (v1) vs. After (v2)" Benign-Only Live FPR Evaluator.

Validity guarantees (all 8 review fixes + statistical safeguards implemented):
  1. Faithful v1 ("Before") arm with ZERO v2 contamination:
       - Uses --v1-eve (default <capture-dir>/v1_default_suricata/eve.json from
         Suricata -k all with no threshold file) and --v1-pkl (v1 Hybrid argmax
         + v1 XGB-branch surrogate TreeSHAP) for v1 Role 1, Role 2, and Role 3.
       - Never passes v2 p_mean, a_frac, or v2 TreeSHAP to the v1 Role 3 prompt.
       - If --v1-pkl or --v1-eve is omitted, labels Role 3 comparison transparently
         as `ablation_v1_prompt_on_shared_evidence`, never as `v1_Role3`.
  2. Exact Step 3 Suricata threat-only filter (character-identical NOISE_PREFIXES).
  3. Primary 20s window unit (requires >=500 active held-out 20s windows unless
     --force is passed for the 10-min smoke test); 60s windows as secondary.
  4. Pre-declares ONE primary operating point + SHA-256 hash into
     locked_v2_config.json BEFORE scoring the held-out half (frozen CICIDS
     RobustScaler — NEVER refitted!).
  5. Exact Role 3 fp_per_hour scaling by sampled window fraction (n_q / n_total).
  6. Autocorrelation-safe zero-event CIs: when k == 0, uses block-effective-n
     Wilson CI (n_eff = max(1, round(n / L))) so B5 & B10 reflect block correlation;
     also reports median flows/window & % of windows with <34 flows (3% rule floor).
  7. Hard assertions (fail-fast unless --force): 51/51 v2 coverage, >=95% v1
     coverage, non-empty eve.json, >=50% CSV<->EVE timestamp overlap, v1 prompt
     import check, and >=500 active held-out 20s windows.
  8. Reports helper-excluded vs helper-only FPR (±2s timestamp matching against
     benign_helper_log.jsonl), benign FP breakdown by protocol & dst_port,
     exact PCAP http_requests > 0 flow count, and segment-boundary drift check.
"""
import argparse
import bisect
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import requests
import xgboost as xgb

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_CANDIDATES = [
    os.path.dirname(SCRIPT_DIR),
    os.path.join(os.path.dirname(SCRIPT_DIR), "realtime_file"),
]
for _cand in REPO_CANDIDATES:
    if os.path.isdir(os.path.join(_cand, "src", "live")) and _cand not in sys.path:
        sys.path.insert(0, _cand)
        break

from src.ingestion.cicflow_reader import COLUMN_ALIASES
from src.live.behavioral_guard import (
    StatefulBehavioralDetector,
    detect_window_behavioral,
    is_multicast_or_control,
    normalize_llm_verdict,
)

# ── EXACT Step 3 Pre-Committed Threat-Only Suricata Filter ───────────────────
NOISE_PREFIXES = (
    "SURICATA STREAM", "SURICATA HTTP", "SURICATA TLS", "SURICATA DNS",
    "SURICATA APPLAYER", "SURICATA PKT", "SURICATA TCP", "SURICATA UDP",
    "SURICATA ICMP", "SURICATA QUIC", "SURICATA SSH", "SURICATA SMB",
    "ET INFO", "ET POLICY", "GPL ICMP",
)

def is_precommitted_threat_alert(ev: dict) -> bool:
    al = ev.get("alert") or {}
    sig = str(al.get("signature", "")).strip()
    sig_up = sig.upper()
    if any(sig_up.startswith(p) for p in NOISE_PREFIXES):
        return False
    sev = al.get("severity", 3)
    try:
        sev = int(sev)
    except Exception:
        sev = 3
    return (sev in (1, 2)) or sig_up.startswith("ET ")

THREAT_FILTER_SPEC = "Step3_NOISE_PREFIXES_v1:drop(SURICATA_*,ET_INFO,ET_POLICY,GPL_ICMP);keep(sev in {1,2} or ET_*)"

# ── Wilson 95% CI, Block-Effective-n Wilson (for k=0) & Moving-Block Bootstrap ─
def wilson_ci95(k: int, n: int):
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(p * 100.0, 4), round(max(0.0, center - half) * 100.0, 4), round(min(1.0, center + half) * 100.0, 4)

def block_wilson_ci95(k: int, n: int, block_len: int):
    """Autocorrelation-adjusted Wilson 95% CI using continuous effective sample size n_eff = max(1, n / L)."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / float(n)
    n_eff = max(1.0, n / float(max(1, block_len)))
    denom = 1.0 + z * z / n_eff
    center = (p + z * z / (2.0 * n_eff)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n_eff)) / n_eff)) / denom
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    return round(p * 100.0, 2), round(lo, 2), round(hi, 2)

def block_bootstrap_fpr_ci(flags_01: np.ndarray, block_len: int = 10, B: int = 2000, seed: int = 42):
    n = len(flags_01)
    if n == 0:
        return 0.0, 0.0, 0.0
    k = int(flags_01.sum())
    pt = float(flags_01.mean() * 100.0)
    if k == 0:
        return block_wilson_ci95(0, n, block_len)
    if k == n:
        _, lo_b, _ = block_wilson_ci95(n, n, block_len)
        return round(pt, 2), round(lo_b, 2), 100.0
    rng = np.random.RandomState(seed + block_len)
    vals = np.empty(B, dtype=np.float64)
    L = min(block_len, n)
    nb = int(math.ceil(n / float(L)))
    for b in range(B):
        starts = rng.randint(0, max(1, n - L + 1), size=nb)
        idx = np.concatenate([np.arange(s, min(s + L, n)) for s in starts])[:n]
        vals[b] = flags_01[idx].mean() * 100.0
    lo, hi = np.percentile(vals, [2.5, 97.5])
    if k < 5:
        # Guard against overly tight bootstrap upper bounds on rare events (1 <= k <= 4)
        _, _, bw_hi = block_wilson_ci95(k, n, block_len)
        hi = max(float(hi), float(bw_hi))
    if (n - k) < 5:
        # Symmetric guard for near-ceiling rates (e.g. high attack recall with 1..4 misses)
        _, bw_lo, _ = block_wilson_ci95(k, n, block_len)
        lo = min(float(lo), float(bw_lo))
    return round(pt, 2), round(float(lo), 2), round(float(hi), 2)

# ── Load & Canonicalize CICFlowMeter CSVs & Suricata eve.json ────────────────
def load_captured_flows(csv_dir_or_file: str, utc_offset_hours: float = 0.0) -> pd.DataFrame:
    paths = [csv_dir_or_file] if os.path.isfile(csv_dir_or_file) else sorted(glob.glob(os.path.join(csv_dir_or_file, "*.csv")))
    assert paths, f"No CICFlowMeter CSVs found at {csv_dir_or_file}"
    parts = []
    for p in paths:
        try:
            d = pd.read_csv(p, low_memory=False)
            if len(d) > 0:
                parts.append(d)
        except Exception as exc:
            print(f"  ⚠ Skipping unreadable CSV {os.path.basename(p)}: {exc}")
    assert parts, f"All CSVs in {csv_dir_or_file} were empty!"
    df = pd.concat(parts, ignore_index=True)
    rename = {}
    for c in df.columns:
        canon = COLUMN_ALIASES.get(str(c).strip().lower())
        if canon and canon not in df.columns and canon not in rename.values():
            rename[c] = canon
    df = df.rename(columns=rename)
    ts_col = "Timestamp" if "Timestamp" in df.columns else next((c for c in df.columns if "time" in c.lower()), None)
    assert ts_col is not None, f"No Timestamp column found in {list(df.columns[:15])}"
    ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    if ts.isna().mean() > 0.5:
        ts = pd.to_datetime(df[ts_col], errors="coerce").dt.tz_localize("UTC")
    df["_epoch"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() - float(utc_offset_hours) * 3600.0
    df = df[ts.notna()].sort_values("_epoch", kind="mergesort").reset_index(drop=True)
    return df

def load_suricata_eve(eve_path: str):
    """Low-memory Eve alert loader: stores sorted (epoch, interned_sig) tuples for O(log N) bisect lookup."""
    raw_pairs, thr_pairs = [], []
    e_min, e_max, n_ev = float("inf"), float("-inf"), 0
    if not eve_path or not os.path.exists(eve_path):
        return ([], []), ([], []), (0, None, None)
    with open(eve_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            ts = ev.get("timestamp", "")
            try:
                ep = datetime.fromisoformat(ts.replace("+0000", "+00:00")).astimezone(timezone.utc).timestamp()
            except Exception:
                continue
            n_ev += 1
            if ep < e_min: e_min = ep
            if ep > e_max: e_max = ep
            if ev.get("event_type") != "alert":
                continue
            al = ev.get("alert") or {}
            sig = sys.intern(str(al.get("signature", "")))
            raw_pairs.append((ep, sig))
            if is_precommitted_threat_alert(ev):
                thr_pairs.append((ep, sig))
    raw_pairs.sort(key=lambda x: x[0])
    thr_pairs.sort(key=lambda x: x[0])
    raw_ep = [x[0] for x in raw_pairs]
    raw_sg = [x[1] for x in raw_pairs]
    thr_ep = [x[0] for x in thr_pairs]
    thr_sg = [x[1] for x in thr_pairs]
    span = (n_ev, e_min if n_ev else None, e_max if n_ev else None)
    return (raw_ep, raw_sg), (thr_ep, thr_sg), span

def slice_alerts_bisect(ep_sig_pair, t0: float, t1: float):
    """O(log N) window alert slice returning list of signature strings in [t0, t1)."""
    eps, sigs = ep_sig_pair
    if not eps:
        return []
    i0 = bisect.bisect_left(eps, t0)
    i1 = bisect.bisect_left(eps, t1)
    return sigs[i0:i1]

def align_feature_matrix(df: pd.DataFrame, feat_names: list, fill_centers: np.ndarray,
                         min_cov_pct: float = 100.0, force: bool = False, tag: str = "v2") -> np.ndarray:
    X = np.zeros((len(df), len(feat_names)), dtype=np.float32)
    col_map = {str(c).strip().lower(): c for c in df.columns}
    matched = 0
    missing = []
    for i, fn in enumerate(feat_names):
        col = fn if fn in df.columns else col_map.get(fn.strip().lower())
        if col is not None:
            matched += 1
            vals = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
            nan_m = np.isnan(vals)
            if nan_m.any():
                vals[nan_m] = fill_centers[i]
            X[:, i] = vals
        else:
            missing.append(fn)
            X[:, i] = fill_centers[i]
    cov = 100.0 * matched / max(1, len(feat_names))
    print(f"    [{tag}] Feature alignment coverage: {matched}/{len(feat_names)} ({cov:.1f}%)")
    if cov < min_cov_pct:
        msg = f"[{tag}] Feature coverage {cov:.1f}% < required {min_cov_pct:.1f}% (missing: {missing[:10]})"
        if not force:
            raise RuntimeError(msg + " — aborting (pass --force to override).")
        print(f"    ⚠ --force enabled: {msg}")
    return X

# ── Load v1 Hybrid Bundle + Native v1 XGB Surrogate TreeSHAP ─────────────────
def load_v1_bundle_and_predict(v1_pkl: str, df_eval: pd.DataFrame, force: bool = False):
    """Returns dict with v1 predictions, p_attack, and v1 XGB-component surrogate SHAP helper."""
    b1 = joblib.load(v1_pkl)
    ens1 = b1["ensemble"]
    f1 = b1["sub_features"]["CICIDS2017"]
    sc1 = b1.get("sub_scalers", {}).get("CICIDS2017") or b1.get("scaler")
    c1 = sc1.center_.astype(np.float32) if hasattr(sc1, "center_") else np.zeros(len(f1), dtype=np.float32)
    X1_raw = align_feature_matrix(df_eval, f1, c1, min_cov_pct=95.0, force=force, tag="v1")
    X1_sc = sc1.transform(X1_raw).astype(np.float32) if sc1 is not None else X1_raw
    pr1 = ens1.predict_proba_from_dataset(X1_sc, "CICIDS2017")
    le1 = b1["label_encoder"]
    ben1 = [i for i, c in enumerate(le1.classes_) if str(c).strip().lower() in ("benign", "normal")][0]
    patk1 = np.clip(1.0 - pr1[:, ben1], 0.0, 1.0)
    pred1 = (np.argmax(pr1, axis=1) != ben1).astype(np.int32)

    # Extract v1's XGBoost branch for v1's surrogate TreeSHAP (so v1 Role 3 NEVER sees v2 SHAP!)
    sub_m1 = b1["sub_models"]["CICIDS2017"]
    xgb_branch1 = getattr(sub_m1, "xgb_model", sub_m1)
    bst1 = xgb_branch1.get_booster() if hasattr(xgb_branch1, "get_booster") else None
    sub_le1 = ens1.sub_le["CICIDS2017"] if hasattr(ens1, "sub_le") else le1
    sub_ben1 = [i for i, c in enumerate(sub_le1.classes_) if str(c).strip().lower() in ("benign", "normal")][0]

    def _v1_shap_top5(row_idx: int):
        if bst1 is None:
            return []
        bi = getattr(xgb_branch1, "best_iteration", None)
        ir = (0, int(bi) + 1) if bi is not None else (0, 0)
        pc = bst1.predict(xgb.DMatrix(X1_sc[row_idx:row_idx + 1]), pred_contribs=True, iteration_range=ir)
        phi_atk = -pc[0, sub_ben1, :-1] if pc.ndim == 3 else pc[0, :-1]
        top5 = np.argsort(-np.abs(phi_atk))[:5]
        return [f"{f1[j]} ({phi_atk[j]:+.3f})" for j in top5]

    # Fail-fast smoke check across up to 3 rows: confirm v1 surrogate SHAP never silently returns []!
    n_chk_v1 = min(3, len(X1_sc))
    sample_v1_shaps = [_v1_shap_top5(r) for r in range(n_chk_v1)]
    if n_chk_v1 > 0 and any(len(s) == 0 for s in sample_v1_shaps):
        msg = f"[v1] Surrogate TreeSHAP returned empty on {v1_pkl} (sub_model={type(sub_m1).__name__}, xgb_branch={type(xgb_branch1).__name__})!"
        if not force:
            raise RuntimeError(msg + " — aborting (pass --force to override).")
        print(f"    ⚠ --force: {msg}")
    elif n_chk_v1 > 0:
        print(f"    [v1] Surrogate TreeSHAP self-check OK on {n_chk_v1}/{n_chk_v1} rows (row 0 top-2: {sample_v1_shaps[0][:2]})")

    return {
        "pred_argmax": pred1,
        "p_attack": patk1,
        "shap_top5_fn": _v1_shap_top5,
        "feature_names": f1,
    }

# ── Exact v1 Behavioral Guard Parity (Approach A per-flow + Approach B window) ─
def _canon_flow_key(sip: str, sp: int, dip: str, dp: int):
    """Bidirectional canonical endpoint pair so dpkt and cicflowmeter orientation differences still match."""
    a, b = (str(sip), int(sp)), (str(dip), int(dp))
    return (a, b) if a <= b else (b, a)

def _extract_pcap_http_counts(capture_dir: str):
    """Map (canonical_bidir_4tuple, 30s_utc_bucket) -> HTTP request count to avoid ephemeral-port collisions over 8h."""
    http_map = Counter()
    try:
        from src.live.fast_pcap_extractor import extract_flows_from_pcap
    except Exception:
        return http_map, False
    pcap_list = sorted(glob.glob(os.path.join(capture_dir, "pcaps", "seg_*.pcap")))
    if not pcap_list:
        for cand in (os.path.join(capture_dir, "capture_full.pcap"), os.path.join(capture_dir, "pcaps", "capture_full.pcap")):
            if os.path.exists(cand):
                pcap_list = [cand]
                break
    if not pcap_list:
        return http_map, False
    pcap_ok = pcap_err = non_epoch_warn = 0
    first_err = ""
    for p in pcap_list:
        if os.path.getsize(p) <= 24:
            continue
        try:
            for fl in extract_flows_from_pcap(p):
                hr = int(getattr(fl, "http_requests", 0) or 0)
                if hr > 0:
                    ck = _canon_flow_key(fl.src_ip, fl.src_port, fl.dst_ip, fl.dst_port)
                    t_ms = int(getattr(fl, "bidirectional_first_seen_ms", 0) or 0)
                    if t_ms < 1_000_000_000_000:
                        non_epoch_warn += 1
                    tb = int((t_ms // 1000) // 30)
                    http_map[(ck, tb)] += hr
            pcap_ok += 1
        except Exception as exc:
            pcap_err += 1
            if not first_err:
                first_err = f"{os.path.basename(p)}: {exc}"
    if pcap_err > 0:
        print(f"    ⚠ PCAP HTTP extraction: {pcap_ok} succeeded, {pcap_err} FAILED (first error: {first_err})")
    else:
        print(f"    ✓ PCAP HTTP extraction: {pcap_ok} PCAPs parsed (0 errors), {len(http_map)} HTTP flow-buckets indexed")
    if non_epoch_warn > 0:
        print(f"    ⚠ PCAP HTTP warning: {non_epoch_warn} HTTP flows had bidirectional_first_seen_ms < 1e12 (non-epoch ms!)")
    return http_map, True

def run_behavioral_guard_flows(df: pd.DataFrame, capture_dir: str = ""):
    http_map, used_pcap_http = _extract_pcap_http_counts(capture_dir) if capture_dir else (Counter(), False)
    guard = StatefulBehavioralDetector(window_sec=15.0, web_window_sec=30.0)
    flags = np.zeros(len(df), dtype=np.int32)
    labels_out = []
    n_http_gt0 = 0
    epochs = df["_epoch"].to_numpy()
    sips = df["Src IP"].astype(str).to_numpy() if "Src IP" in df.columns else np.full(len(df), "")
    dips = df["Dst IP"].astype(str).to_numpy() if "Dst IP" in df.columns else np.full(len(df), "")
    sports = pd.to_numeric(df["Src Port"], errors="coerce").fillna(0).astype(int).to_numpy() if "Src Port" in df.columns else np.zeros(len(df), int)
    dports = pd.to_numeric(df["Destination Port"], errors="coerce").fillna(0).astype(int).to_numpy() if "Destination Port" in df.columns else np.zeros(len(df), int)
    protos = df["Protocol"].astype(str).to_numpy() if "Protocol" in df.columns else np.full(len(df), "6")
    syn = pd.to_numeric(df["SYN Flag Count"], errors="coerce").fillna(0).astype(int).to_numpy() if "SYN Flag Count" in df.columns else np.zeros(len(df), int)
    ack = pd.to_numeric(df["ACK Flag Count"], errors="coerce").fillna(0).astype(int).to_numpy() if "ACK Flag Count" in df.columns else np.zeros(len(df), int)
    rst = pd.to_numeric(df["RST Flag Count"], errors="coerce").fillna(0).astype(int).to_numpy() if "RST Flag Count" in df.columns else np.zeros(len(df), int)
    tot_fwd = pd.to_numeric(df["Total Length of Fwd Packets"], errors="coerce").fillna(0).astype(int).to_numpy() if "Total Length of Fwd Packets" in df.columns else np.zeros(len(df), int)
    tot_bwd = pd.to_numeric(df["Total Length of Bwd Packets"], errors="coerce").fillna(0).astype(int).to_numpy() if "Total Length of Bwd Packets" in df.columns else np.zeros(len(df), int)

    for i in range(len(df)):
        if is_multicast_or_control(sips[i], dips[i], int(dports[i]), protos[i]):
            labels_out.append("")
            continue
        if used_pcap_http:
            ck = _canon_flow_key(sips[i], int(sports[i]), dips[i], int(dports[i]))
            tb = int(epochs[i] // 30)
            hr = int(max(http_map.get((ck, tb), 0), http_map.get((ck, tb - 1), 0), http_map.get((ck, tb + 1), 0)))
        else:
            hr = 0
        if hr > 0:
            n_http_gt0 += 1
        label, _ctx = guard.observe(
            src_ip=sips[i], dst_ip=dips[i], dst_port=int(dports[i]),
            protocol=protos[i], ts_s=float(epochs[i]), src_port=int(sports[i]),
            syn=int(syn[i]), ack=int(ack[i]), rst=int(rst[i]),
            payload_bytes=int(tot_fwd[i]), total_bytes=int(tot_fwd[i] + tot_bwd[i]),
            http_requests=hr,
        )
        if label:
            flags[i] = 1
            labels_out.append(str(label))
        else:
            labels_out.append("")
    return flags, labels_out, used_pcap_http, n_http_gt0

def audit_lan_hygiene(df: pd.DataFrame) -> dict:
    suspicious_hosts = []
    if "Src IP" in df.columns and "Destination Port" in df.columns:
        t0 = float(df["_epoch"].min())
        bins = ((df["_epoch"].to_numpy() - t0) // 60).astype(int)
        tmp = pd.DataFrame({"bin": bins, "sip": df["Src IP"].astype(str), "dp": df["Destination Port"].astype(str)})
        for (b, sip), g in tmp.groupby(["bin", "sip"]):
            ndp = g["dp"].nunique()
            if ndp >= 15:
                suspicious_hosts.append({"minute_bin": int(b), "src_ip": sip, "distinct_dst_ports": int(ndp), "flows": int(len(g))})
    return {
        "clean_no_lan_scanners": len(suspicious_hosts) == 0,
        "scanner_events_detected": len(suspicious_hosts),
        "sample_events": suspicious_hosts[:20],
    }

def match_helper_flows(epochs: np.ndarray, helper_log_path: str, tol_sec: float = 2.0):
    """Flag flows occurring within ±tol_sec of any benign_helper_log.jsonl timestamp."""
    if not helper_log_path or not os.path.exists(helper_log_path):
        return np.zeros(len(epochs), dtype=bool), 0
    h_eps = []
    for line in open(helper_log_path, encoding="utf-8", errors="ignore"):
        try:
            ts = json.loads(line).get("ts_utc", "")
            h_eps.append(datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
        except Exception:
            continue
    if not h_eps:
        return np.zeros(len(epochs), dtype=bool), 0
    h_arr = np.sort(np.asarray(h_eps, dtype=np.float64))
    idx = np.searchsorted(h_arr, epochs)
    d_right = np.where(idx < len(h_arr), np.abs(h_arr[np.minimum(idx, len(h_arr) - 1)] - epochs), np.inf)
    d_left = np.where(idx > 0, np.abs(epochs - h_arr[np.maximum(idx - 1, 0)]), np.inf)
    near = np.minimum(d_left, d_right) <= tol_sec
    return near, len(h_arr)

def call_ollama_json(ollama_url: str, model: str, system_prompt: str, user_prompt: str, timeout: int = 90):
    t0 = time.time()
    try:
        r = requests.post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json={
                "model": model,
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.1, "num_predict": 450},
            },
            timeout=timeout,
        )
        lat_ms = (time.time() - t0) * 1000.0
        if r.status_code != 200:
            return {"verdict": "error", "attack_type": "Unknown", "confidence": 0, "explanation": f"HTTP {r.status_code}"}, lat_ms, False
        raw_txt = r.json().get("response", "").strip()
        m = re.search(r"\{.*\}", raw_txt, re.S)
        obj = json.loads(m.group(0) if m else raw_txt)
        obj = normalize_llm_verdict(obj)
        return obj, lat_ms, True
    except Exception as exc:
        return {"verdict": "error", "attack_type": "Unknown", "confidence": 0, "explanation": str(exc)}, (time.time() - t0) * 1000.0, False

def build_window_prompt(win_idx: int, t_start: float, t_end: float, w_df: pd.DataFrame,
                        w_alert_sigs: list, r1_pred: int, r1_p_mean: float, r1_atk_frac: float,
                        top_shap_lines: list, include_shap: bool = True, shap_label: str = "Role 2 Exact TreeSHAP") -> str:
    ts0 = datetime.fromtimestamp(t_start, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    ts1 = datetime.fromtimestamp(t_end, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    dports = Counter(w_df["Destination Port"].astype(str).tolist()).most_common(6) if "Destination Port" in w_df.columns else []
    sips = w_df["Src IP"].nunique() if "Src IP" in w_df.columns else 0
    lines = [
        f"WINDOW #{win_idx:04d} | {ts0} -> {ts1}",
        f"Flows: {len(w_df)} | Unique Src IPs: {sips} | Top Dst Ports: {dports}",
        f"Role 1 ML Verdict: {'ATTACK' if r1_pred else 'Benign'} (mean p_attack={r1_p_mean:.4f}, attack_flow_fraction={r1_atk_frac:.3f})",
        f"Suricata Alerts: {len(w_alert_sigs)}",
    ]
    if w_alert_sigs:
        sig_c = Counter(w_alert_sigs).most_common(6)
        lines.append("Top Suricata Signatures: " + "; ".join(f"{s} (x{c})" for s, c in sig_c))
    if include_shap and top_shap_lines:
        lines.append(f"{shap_label} Top Features (signed log-odds toward attack): " + "; ".join(top_shap_lines))
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser(description="Step 4 Option A: Benign-Only v1 vs v2 Live Evaluator")
    ap.add_argument("--capture-dir", required=True, help="Directory created by 01_capture_benign_lan.sh")
    ap.add_argument("--v2-model-dir", default=os.path.join(SCRIPT_DIR, "v2_model"))
    ap.add_argument("--v1-pkl", default="", help="Path to v1 universal_nids_output.pkl (for faithful v1 arm)")
    ap.add_argument("--v1-eve", default="", help="Path to v1 default Suricata (-k all) eve.json (auto-detects v1_default_suricata/eve.json)")
    ap.add_argument("--primary-threshold-rule", default="live_first_half_tau_0.1pct",
                    choices=["live_first_half_tau_0.1pct", "live_first_half_tau_1pct", "offline_val_tau_0.1pct", "offline_val_tau_1pct"])
    ap.add_argument("--primary-role3-gating", default="Role1_cal_gated",
                    choices=["Role1_cal_gated", "ThreatSuricata_gated", "Role1_OR_ThreatSuricata_gated"])
    ap.add_argument("--utc-offset-hours", type=float, default=0.0)
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen2.5:1.5b")
    ap.add_argument("--max-llm-windows", type=int, default=300, help="Max held-out primary 20s windows for Ollama (0 = all)")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--force", action="store_true", help="Override fail-fast checks (use for 10-min smoke tests only!)")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.capture_dir, "eval_v1_vs_v2")
    os.makedirs(out_dir, exist_ok=True)

    # ── 1. Load pre-locked v2 model metadata & verify v1 prompt import ───────
    meta = json.load(open(os.path.join(args.v2_model_dir, "v2_model_meta.json"), encoding="utf-8"))
    v2_prompt = open(os.path.join(args.v2_model_dir, meta["role3_prompt_file"]), encoding="utf-8").read().strip()
    bst_v2 = xgb.Booster()
    bst_v2.load_model(os.path.join(args.v2_model_dir, meta["xgb_model_json"]))
    v2_feats = meta["feature_names"]
    v2_center = np.asarray(meta["scaler_center"], dtype=np.float32)
    v2_scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
    v2_ben_idx = int(meta["benign_idx"])
    v2_best_iter = int(meta["best_iteration"])
    tau_off_1p = float(meta["offline_val_thresholds"]["tau_val_1pct"])
    tau_off_01p = float(meta["offline_val_thresholds"]["tau_val_0.1pct"])

    v1_prompt = None
    try:
        from src.llm.ollama_analyst import SYSTEM_PROMPT as V1_LIVE_PROMPT
        v1_prompt = V1_LIVE_PROMPT.strip()
    except Exception as exc:
        if (not args.skip_llm) and (not args.force):
            raise RuntimeError(f"Failed to import original v1 SYSTEM_PROMPT from src.llm.ollama_analyst: {exc}")
        print(f"  ⚠ Could not import v1 SYSTEM_PROMPT ({exc}); continuing because --skip-llm or --force is set.")

    # ── 2. Load flows, v2 Suricata eve.json, and v1 default Suricata eve.json ─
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

    print(f"Loading captured single-host benign flows from {csv_dir} ...")
    df_all = load_captured_flows(csv_dir, utc_offset_hours=args.utc_offset_hours)
    v2_raw_pair, v2_thr_pair, (n_v2_ev, v2_e_min, v2_e_max) = load_suricata_eve(eve_v2_path)
    v1_def_pair, _, (n_v1_ev, v1_e_min, v1_e_max) = load_suricata_eve(eve_v1_path) if eve_v1_path else (([], []), ([], []), (0, None, None))

    t_min, t_max = float(df_all["_epoch"].min()), float(df_all["_epoch"].max())
    dur_hours = max(1e-6, (t_max - t_min) / 3600.0)
    print(f"  ✓ Loaded {len(df_all):,} flows spanning {dur_hours:.2f} hours | "
          f"v2 Suricata (-k none) raw={len(v2_raw_pair[0]):,}, Step3-threat={len(v2_thr_pair[0]):,} | "
          f"v1 Default Suricata (-k all) alerts={len(v1_def_pair[0]):,} ({'loaded' if eve_v1_path else 'not provided'})")

    def _check_eve_overlap(tag, n_ev, e_min, e_max, eve_p, required=True):
        if n_ev <= 0:
            msg = f"{tag} eve.json ({eve_p}) has 0 parseable events!"
            if required and not args.force:
                raise RuntimeError(msg + " — aborting (pass --force to override).")
            print(f"  ⚠ {msg}")
            return 0.0
        ov = 100.0 * max(0.0, min(t_max, e_max) - max(t_min, e_min)) / max(1.0, t_max - t_min)
        print(f"  {'✓' if ov >= 50.0 else '❌'} CSV <-> {tag} timestamp overlap: {ov:.1f}%")
        if ov < 50.0:
            offset_guess = round((t_min - e_min) / 3600.0, 1)
            msg = f"{tag} timezone mismatch: overlap={ov:.1f}% < 50%. Re-run with --utc-offset-hours {offset_guess}"
            if required and not args.force:
                raise RuntimeError(msg)
            print(f"  ⚠ --force: {msg}")
        return ov

    _check_eve_overlap("v2 Suricata", n_v2_ev, v2_e_min, v2_e_max, eve_v2_path, required=True)
    if eve_v1_path:
        _check_eve_overlap("v1 Default Suricata", n_v1_ev, v1_e_min, v1_e_max, eve_v1_path, required=True)
    elif args.v1_pkl and not args.force:
        raise RuntimeError("--v1-pkl was provided but v1_default_suricata/eve.json (--v1-eve) is missing! Replay capture_full.pcap with Suricata -k all first (or pass --force for ablation mode).")

    hygiene = audit_lan_hygiene(df_all)
    hygiene["eve_v2_event_count"] = n_v2_ev
    hygiene["eve_v1_default_event_count"] = n_v1_ev
    with open(os.path.join(out_dir, "lan_scanner_hygiene.json"), "w", encoding="utf-8") as fh:
        json.dump(hygiene, fh, indent=2)
    print(f"  ✓ LAN hygiene clean (no scanners >=15 ports/min): {hygiene['clean_no_lan_scanners']} (events={hygiene['scanner_events_detected']})")

    # ── 3. Strict chronological 50% calibration / 50% held-out FPR split ─────
    t_mid = t_min + 0.5 * (t_max - t_min)
    cal_mask = df_all["_epoch"].to_numpy() < t_mid
    eval_mask = ~cal_mask
    df_cal = df_all.loc[cal_mask].reset_index(drop=True)
    df_eval = df_all.loc[eval_mask].reset_index(drop=True)
    eval_hours = max(1e-6, (t_max - t_mid) / 3600.0)
    print(f"  ✓ Chronological 50/50 split: Calib={len(df_cal):,} flows | Held-Out Test={len(df_eval):,} flows ({eval_hours:.2f} h)")

    # Fail-fast check: require >= 500 active held-out 20s windows (unless --force for smoke test)
    ep_ev = df_eval["_epoch"].to_numpy()
    w20_ids = ((ep_ev - t_mid) // 20).astype(int)
    n_active_w20 = len(set(w20_ids.tolist()))
    print(f"  ✓ Active held-out primary 20s windows: {n_active_w20} (target >= 500)")
    if n_active_w20 < 500:
        msg = f"Only {n_active_w20} active held-out 20s windows (< 500 required for full capture)."
        if not args.force:
            raise RuntimeError(msg + " Pass --force ONLY for short smoke tests!")
        print(f"  ⚠ --force enabled (smoke-test mode): {msg}")

    # ── 4. Calibrate v2 strictly on First 50% (FROZEN SCALER) & HASH LOCKED CONFIG ─
    X_cal_raw = align_feature_matrix(df_cal, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="v2_cal")
    X_cal_sc = ((X_cal_raw - v2_center) / v2_scale).astype(np.float32)
    p_cal_v2 = bst_v2.predict(xgb.DMatrix(X_cal_sc), iteration_range=(0, v2_best_iter + 1))
    patk_cal_v2 = np.clip(1.0 - p_cal_v2[:, v2_ben_idx], 0.0, 1.0)
    tau_live_1pct = float(np.quantile(patk_cal_v2, 0.990))
    tau_live_01pct = float(np.quantile(patk_cal_v2, 0.999))

    tau_map = {
        "live_first_half_tau_0.1pct": tau_live_01pct,
        "live_first_half_tau_1pct": tau_live_1pct,
        "offline_val_tau_0.1pct": tau_off_01p,
        "offline_val_tau_1pct": tau_off_1p,
    }
    primary_tau_val = tau_map[args.primary_threshold_rule]

    xgb_model_path = os.path.join(args.v2_model_dir, meta["xgb_model_json"])
    def _file_sha256(p):
        h = hashlib.sha256()
        with open(p, "rb") as rf:
            for ch in iter(lambda: rf.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    locked_core = {
        "capture_scope": "single_host_wifi_plus_lan_broadcast",
        "scaler_policy": "FROZEN_CICIDS2017_RobustScaler_NEVER_REFITTED",
        "primary_window_seconds": 20,
        "secondary_window_seconds": 60,
        "primary_role1_model": meta["source_experiment"],
        "primary_role1_model_sha256": _file_sha256(xgb_model_path),
        "eval02_script_sha256": _file_sha256(os.path.abspath(__file__)),
        "primary_role1_best_iteration": v2_best_iter,
        "primary_threshold_rule": args.primary_threshold_rule,
        "primary_threshold_value": primary_tau_val,
        "primary_suricata_filter": THREAT_FILTER_SPEC,
        "primary_role3_model": args.ollama_model,
        "primary_role3_prompt_file": meta["role3_prompt_file"],
        "primary_role3_prompt_sha256": hashlib.sha256(v2_prompt.encode("utf-8")).hexdigest(),
        "primary_role3_gating": args.primary_role3_gating,
        "window_attack_fraction_rule": 0.03,
        "calib_half_flows": int(len(df_cal)),
        "heldout_half_flows": int(len(df_eval)),
        "heldout_active_20s_windows": int(n_active_w20),
        "offline_val_tau_1pct": tau_off_1p,
        "offline_val_tau_0.1pct": tau_off_01p,
        "live_first_half_tau_1pct": tau_live_1pct,
        "live_first_half_tau_0.1pct": tau_live_01pct,
        "reporting_commitment": (
            "All pre-declared results are reported even if recall at the 0.1% threshold is low; "
            "the primary rule is not switched afterwards; 1% and offline thresholds are secondary."
        ),
        "expected_live_drift_note": (
            "Prior extractor-drift audit (feature_drift.json) measured >=10x median shift on 4/52 features "
            "(python-cicflowmeter vs CICIDS2017 Java CICFlowMeter-V3); higher offline-threshold live FPR is "
            "expected as a benchmark-to-live drift finding."
        ),
        "stationarity_note": (
            "Held-out benign FPR under a first-half benign quantile measures temporal stationarity; "
            "the primary detection test is attack recall at this exact frozen threshold in 03_eval_v2_attack_suite.py."
        ),
    }
    cfg_sha256 = hashlib.sha256(json.dumps(locked_core, sort_keys=True).encode("utf-8")).hexdigest()
    locked_cfg = {"locked_at_utc": datetime.now(timezone.utc).isoformat(), "config_sha256": cfg_sha256, **locked_core}
    with open(os.path.join(out_dir, "locked_v2_config.json"), "w", encoding="utf-8") as fh:
        json.dump(locked_cfg, fh, indent=2)
    print(f"  ✓ LOCKED v2 primary operating point BEFORE held-out eval:")
    print(f"    Rule={args.primary_threshold_rule} (tau={primary_tau_val:.6f}) | Gating={args.primary_role3_gating} | SHA-256={cfg_sha256[:16]}...")

    # ── 5. Feature Drift & Segment-Boundary Splitting Check ──────────────────
    X_eval_raw = align_feature_matrix(df_eval, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="v2_eval")
    live_meds = np.median(X_eval_raw, axis=0)
    drift_rows = []
    for i, fn in enumerate(v2_feats):
        tr_m, sc_i, lv_m = float(v2_center[i]), float(v2_scale[i]), float(live_meds[i])
        drift_rows.append({"feature": fn, "cicids_train_median": round(tr_m, 4), "cicids_iqr_scale": round(sc_i, 4),
                           "live_benign_median": round(lv_m, 4), "iqr_shift_z": round(abs(lv_m - tr_m) / max(abs(sc_i), 1e-6), 3)})
    pd.DataFrame(drift_rows).sort_values("iqr_shift_z", ascending=False).to_csv(
        os.path.join(out_dir, "benign_feature_drift_audit.csv"), index=False
    )

    bnd_csv = os.path.join(args.capture_dir, "boundary_check_merged_flows.csv")
    if os.path.exists(bnd_csv):
        df_bnd = load_captured_flows(bnd_csv, utc_offset_hours=args.utc_offset_hours)
        b_t0, b_t1 = float(df_bnd["_epoch"].min()), float(df_bnd["_epoch"].max())
        df_seg_sub = df_all[(df_all["_epoch"] >= b_t0) & (df_all["_epoch"] <= b_t1)]
        X_bnd = ((align_feature_matrix(df_bnd, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="bnd_merged") - v2_center) / v2_scale).astype(np.float32)
        p_bnd = np.clip(1.0 - bst_v2.predict(xgb.DMatrix(X_bnd), iteration_range=(0, v2_best_iter + 1))[:, v2_ben_idx], 0.0, 1.0)
        X_ss = ((align_feature_matrix(df_seg_sub, v2_feats, v2_center, min_cov_pct=100.0, force=args.force, tag="bnd_seg") - v2_center) / v2_scale).astype(np.float32)
        p_ss = np.clip(1.0 - bst_v2.predict(xgb.DMatrix(X_ss), iteration_range=(0, v2_best_iter + 1))[:, v2_ben_idx], 0.0, 1.0)
        bnd_report = {
            "continuous_merged_flows": int(len(df_bnd)),
            "segmented_20s_flows_same_span": int(len(df_seg_sub)),
            "merged_median_flow_duration": round(float(pd.to_numeric(df_bnd.get("Flow Duration", 0), errors="coerce").median()), 2),
            "segmented_median_flow_duration": round(float(pd.to_numeric(df_seg_sub.get("Flow Duration", 0), errors="coerce").median()), 2),
            "merged_v2_primary_fpr_%": round(100.0 * float((p_bnd >= primary_tau_val).mean()), 4),
            "segmented_v2_primary_fpr_%": round(100.0 * float((p_ss >= primary_tau_val).mean()), 4),
        }
        with open(os.path.join(out_dir, "segment_boundary_drift_check.json"), "w", encoding="utf-8") as fh:
            json.dump(bnd_report, fh, indent=2)
        print(f"  ✓ Segment-boundary check: merged FPR={bnd_report['merged_v2_primary_fpr_%']}% vs 20s-seg FPR={bnd_report['segmented_v2_primary_fpr_%']}%")

    # ── 6. Score Held-Out Second Half: v2 XGBoost + Exact TreeSHAP + Guard + v1 ─
    X_eval_sc = ((X_eval_raw - v2_center) / v2_scale).astype(np.float32)
    t_inf0 = time.time()
    p_eval_v2 = bst_v2.predict(xgb.DMatrix(X_eval_sc), iteration_range=(0, v2_best_iter + 1))
    v2_ms_per_flow = 1000.0 * (time.time() - t_inf0) / max(1, len(X_eval_sc))
    patk_eval_v2 = np.clip(1.0 - p_eval_v2[:, v2_ben_idx], 0.0, 1.0)
    pred_v2_argmax  = (np.argmax(p_eval_v2, axis=1) != v2_ben_idx).astype(np.int32)
    pred_v2_off1    = (patk_eval_v2 >= tau_off_1p).astype(np.int32)
    pred_v2_off01   = (patk_eval_v2 >= tau_off_01p).astype(np.int32)
    pred_v2_live1   = (patk_eval_v2 >= tau_live_1pct).astype(np.int32)
    pred_v2_live01  = (patk_eval_v2 >= tau_live_01pct).astype(np.int32)
    pred_v2_primary = (patk_eval_v2 >= primary_tau_val).astype(np.int32)

    n_chk = min(200, len(X_eval_sc))
    pc_live = bst_v2.predict(xgb.DMatrix(X_eval_sc[:n_chk]), pred_contribs=True, iteration_range=(0, v2_best_iter + 1))
    mg_live = bst_v2.predict(xgb.DMatrix(X_eval_sc[:n_chk]), output_margin=True, iteration_range=(0, v2_best_iter + 1))
    live_shap_add_err = float(np.max(np.abs(pc_live.sum(axis=2) - mg_live)))
    print(f"  ✓ v2 XGBoost held-out inference: {v2_ms_per_flow:.3f} ms/flow | live TreeSHAP additivity max err = {live_shap_add_err:.2e}")

    guard_all, _, used_pcap_http, n_http_gt0 = run_behavioral_guard_flows(df_all, capture_dir=args.capture_dir)
    guard_eval = guard_all[eval_mask]
    print(f"  ✓ Approach A Behavioral Guard evaluated (PCAP http_requests active={used_pcap_http}, flows_with_http_gt0={n_http_gt0:,})")

    # Helper ±2s flow matching audit (FPR with vs without synthetic helper traffic)
    helper_log = os.path.join(args.capture_dir, "benign_helper_log.jsonl")
    near_helper, n_helper_reqs = match_helper_flows(ep_ev, helper_log, tol_sec=2.0)
    if n_helper_reqs > 0:
        non_h = ~near_helper
        helper_audit = {
            "helper_logged_requests": n_helper_reqs,
            "heldout_flows_total": int(len(df_eval)),
            "heldout_flows_within_2s_of_helper": int(near_helper.sum()),
            "heldout_helper_flow_share_%": round(100.0 * float(near_helper.mean()), 2),
            "v2_primary_fpr_all_%": round(100.0 * float(pred_v2_primary.mean()), 4),
            "v2_primary_fpr_helper_excluded_%": round(100.0 * float(pred_v2_primary[non_h].mean()), 4) if non_h.any() else None,
            "v2_primary_fpr_helper_only_%": round(100.0 * float(pred_v2_primary[near_helper].mean()), 4) if near_helper.any() else None,
        }
        with open(os.path.join(out_dir, "benign_helper_share_audit.json"), "w", encoding="utf-8") as fh:
            json.dump(helper_audit, fh, indent=2)
        print(f"  ✓ Helper share audit: {helper_audit['heldout_helper_flow_share_%']}% flows within ±2s | "
              f"FPR excl. helper={helper_audit['v2_primary_fpr_helper_excluded_%']}% vs helper-only={helper_audit['v2_primary_fpr_helper_only_%']}%")

    # Benign FP breakdown by Protocol & Destination Port (for paper discussion!)
    fp_mask_pri = (pred_v2_primary == 1)
    if fp_mask_pri.any() and "Destination Port" in df_eval.columns:
        fp_df = df_eval.loc[fp_mask_pri, [c for c in ("Protocol", "Destination Port", "Src IP", "Dst IP") if c in df_eval.columns]].copy()
        fp_df["p_attack"] = patk_eval_v2[fp_mask_pri]
        fp_grp = fp_df.groupby([c for c in ("Protocol", "Destination Port") if c in fp_df.columns]).agg(
            fp_flows=("p_attack", "count"), mean_p_attack=("p_attack", "mean"), max_p_attack=("p_attack", "max")
        ).reset_index().sort_values("fp_flows", ascending=False)
        fp_grp.to_csv(os.path.join(out_dir, "benign_fp_breakdown.csv"), index=False)

    # Load faithful v1 Hybrid model (independent v1 predictions + v1 XGB surrogate TreeSHAP!)
    v1_info = None
    if args.v1_pkl and os.path.exists(args.v1_pkl):
        print(f"  Loading faithful v1 Hybrid bundle from {args.v1_pkl} ...")
        v1_info = load_v1_bundle_and_predict(args.v1_pkl, df_eval, force=args.force)

    # ── 7. Flow-Level Benign FPR Table (Descriptive IID Wilson 95% CIs) ──────
    flow_models = [
        ("v2_XGB_argmax_ML_only",            pred_v2_argmax),
        ("v2_XGB_offline_val1%_ML_only",     pred_v2_off1),
        ("v2_XGB_offline_val0.1%_ML_only",   pred_v2_off01),
        ("v2_XGB_live_cal1%_ML_only",        pred_v2_live1),
        ("v2_XGB_live_cal0.1%_ML_only",      pred_v2_live01),
        (f"v2_PRIMARY_ML_only({args.primary_threshold_rule})", pred_v2_primary),
        ("Behavioral_Guard_ApproachA_alone", guard_eval),
        ("v2_PRIMARY_ML_PLUS_Guard",         np.maximum(pred_v2_primary, guard_eval)),
    ]
    if v1_info is not None:
        flow_models.insert(0, ("v1_Hybrid_argmax_PLUS_Guard", np.maximum(v1_info["pred_argmax"], guard_eval)))
        flow_models.insert(0, ("v1_Hybrid_argmax_ML_only", v1_info["pred_argmax"]))

    flow_rows = []
    N_ev = len(df_eval)
    for name, flags in flow_models:
        fp = int(flags.sum())
        fpr, lo, hi = wilson_ci95(fp, N_ev)
        flow_rows.append({
            "system": name, "heldout_flows": N_ev, "fp_flows": fp,
            "fpr_%": fpr, "wilson_ci95_lo_%_desc_iid": lo, "wilson_ci95_hi_%_desc_iid": hi,
            "fp_per_hour": round(fp / eval_hours, 2),
        })
    df_flow_res = pd.DataFrame(flow_rows)
    df_flow_res.to_csv(os.path.join(out_dir, "benign_v1_vs_v2_flow_fpr.csv"), index=False)
    print("\n=== HELD-OUT BENIGN FLOW-LEVEL FPR (STRICT SECOND 50% HALF; Wilson CIs descriptive IID only) ===")
    print(df_flow_res.to_string(index=False))

    # ── 8. Window-Level Benign FPR (Primary 20s + Secondary 60s) & Faithful v1 vs v2 Role 3 ─
    win_rows = []
    win_diag = {}
    for win_s in (20, 60):
        w_ids = ((ep_ev - t_mid) // win_s).astype(int)
        active_ws = sorted(set(w_ids.tolist()))
        n_active = len(active_ws)
        flows_per_w = np.array([int((w_ids == wi).sum()) for wi in active_ws], dtype=int)
        med_fpw = float(np.median(flows_per_w)) if n_active else 0.0
        pct_lt34 = round(100.0 * float((flows_per_w < 34).mean()), 2) if n_active else 0.0
        win_diag[f"win_{win_s}s"] = {"active_windows": n_active, "median_flows_per_window": med_fpw, "pct_windows_lt_34_flows": pct_lt34}
        print(f"\n  [Window {win_s}s] active={n_active} | median flows/win={med_fpw:.1f} | windows <34 flows (1 FP trips 3% rule)={pct_lt34:.1f}%")

        suri_v2_raw_f = np.zeros(n_active, dtype=np.int32)
        suri_v2_thr_f = np.zeros(n_active, dtype=np.int32)
        suri_v1_def_f = np.zeros(n_active, dtype=np.int32) if eve_v1_path else None
        v2_arg_f   = np.zeros(n_active, dtype=np.int32)
        v2_off1_f  = np.zeros(n_active, dtype=np.int32)
        v2_l1_f    = np.zeros(n_active, dtype=np.int32)
        v2_l01_f   = np.zeros(n_active, dtype=np.int32)
        v2_pri_f   = np.zeros(n_active, dtype=np.int32)
        grd_win_f  = np.zeros(n_active, dtype=np.int32)
        v1_arg_f   = np.zeros(n_active, dtype=np.int32) if v1_info is not None else None

        win_meta_list = []
        for idx_w, wi in enumerate(active_ws):
            m = (w_ids == wi)
            w_df = df_eval.loc[m]
            t0_w = t_mid + wi * win_s
            t1_w = t0_w + win_s
            suri_v2_raw_f[idx_w] = 1 if len(slice_alerts_bisect(v2_raw_pair, t0_w, t1_w)) > 0 else 0
            suri_v2_thr_f[idx_w] = 1 if len(slice_alerts_bisect(v2_thr_pair, t0_w, t1_w)) > 0 else 0
            if suri_v1_def_f is not None:
                suri_v1_def_f[idx_w] = 1 if len(slice_alerts_bisect(v1_def_pair, t0_w, t1_w)) > 0 else 0
            v2_arg_f[idx_w]   = 1 if (pred_v2_argmax[m].mean() >= 0.03) else 0
            v2_off1_f[idx_w]  = 1 if (pred_v2_off1[m].mean() >= 0.03) else 0
            v2_l1_f[idx_w]    = 1 if (pred_v2_live1[m].mean() >= 0.03) else 0
            v2_l01_f[idx_w]   = 1 if (pred_v2_live01[m].mean() >= 0.03) else 0
            v2_pri_f[idx_w]   = 1 if (pred_v2_primary[m].mean() >= 0.03) else 0
            grd_win_f[idx_w]  = 1 if (detect_window_behavioral(w_df) is not None) else 0
            if v1_arg_f is not None:
                v1_arg_f[idx_w] = 1 if (v1_info["pred_argmax"][m].mean() >= 0.03) else 0
            win_meta_list.append((idx_w, wi, m))

        def _add_win_row(sys_name, arr, sample_frac: float = 1.0):
            fp = int(arr.sum())
            n_tot = len(arr)
            pt, b5_lo, b5_hi = block_bootstrap_fpr_ci(arr, block_len=5)
            _, b10_lo, b10_hi = block_bootstrap_fpr_ci(arr, block_len=10)
            eff_hours = eval_hours * max(1e-6, sample_frac)
            win_rows.append({
                "window_s": win_s, "unit_role": "PRIMARY" if win_s == 20 else "secondary",
                "system": sys_name, "evaluated_windows": n_tot, "sampled_frac": round(sample_frac, 4),
                "fp_windows": fp, "fpr_%": pt,
                "b5_ci95": f"[{b5_lo:.2f}, {b5_hi:.2f}]", "b10_ci95": f"[{b10_lo:.2f}, {b10_hi:.2f}]",
                "fp_per_hour_scaled": round(fp / eff_hours, 2),
            })

        if suri_v1_def_f is not None:
            _add_win_row("v1_Suricata_default_kall", suri_v1_def_f)
        _add_win_row("v2_Suricata_knone_raw", suri_v2_raw_f)
        _add_win_row("v2_Suricata_knone_Step3_threat_only", suri_v2_thr_f)
        if v1_arg_f is not None:
            _add_win_row("v1_Role1_Hybrid_argmax_3pct", v1_arg_f)
        _add_win_row("v2_Role1_XGB_argmax_3pct", v2_arg_f)
        _add_win_row("v2_Role1_XGB_offline_val1%_3pct", v2_off1_f)
        _add_win_row("v2_Role1_XGB_live_cal1%_3pct", v2_l1_f)
        _add_win_row("v2_Role1_XGB_live_cal0.1%_3pct", v2_l01_f)
        _add_win_row(f"v2_Role1_PRIMARY({args.primary_threshold_rule})", v2_pri_f)
        _add_win_row("Behavioral_Guard_ApproachB_window", grd_win_f)

        # Query Ollama Role 3 on PRIMARY 20s held-out windows:
        #   - Faithful v1 arm (v1 Hybrid Role 1 + v1 surrogate SHAP + v1 default Suricata + v1 prompt)
        #   - Clean v2 arm (v2 XGB Role 1 + v2 exact TreeSHAP + v2 Step3-threat Suricata + v2 prompt)
        if win_s == 20 and (not args.skip_llm) and n_active > 0:
            n_q = n_active if args.max_llm_windows <= 0 else min(args.max_llm_windows, n_active)
            sample_frac = n_q / float(n_active)
            step_idx = np.linspace(0, n_active - 1, n_q, dtype=int)
            faithful_v1 = (v1_info is not None) and bool(eve_v1_path)
            v1_label_prefix = "v1_sysprompt_common_format" if faithful_v1 else "ablation_v1_prompt_shared_evidence"
            print(f"  Querying Ollama ({args.ollama_model}) on {len(step_idx)}/{n_active} held-out PRIMARY 20s windows (v1_mode={v1_label_prefix})...")

            v1_r3_atk, v1_r3_as, v2_r3_atk, v2_r3_as = [], [], [], []
            v2_g_r1_atk, v2_g_suri_atk, v2_g_or_atk, v2_g_grd_atk = [], [], [], []
            v1_lats, v2_lats = [], []
            v1_valid = v2_valid = 0
            f_v1_out = open(os.path.join(out_dir, "v1_benign_alerts_20s.jsonl"), "w", encoding="utf-8")
            f_v2_out = open(os.path.join(out_dir, "v2_benign_alerts_20s.jsonl"), "w", encoding="utf-8")

            for qi in step_idx:
                idx_w, wi, m = win_meta_list[qi]
                w_df = df_eval.loc[m]
                t0_w = t_mid + wi * win_s
                t1_w = t0_w + win_s
                loc_idx = np.where(m)[0]

                # v2 evidence (strictly v2!)
                rep_v2 = loc_idx[int(np.argmax(patk_eval_v2[loc_idx]))]
                pc_v2 = bst_v2.predict(xgb.DMatrix(X_eval_sc[rep_v2:rep_v2 + 1]), pred_contribs=True, iteration_range=(0, v2_best_iter + 1))
                phi_v2 = -pc_v2[0, v2_ben_idx, :-1]
                top5_v2 = np.argsort(-np.abs(phi_v2))[:5]
                shap_v2 = [f"{v2_feats[j]} ({phi_v2[j]:+.3f})" for j in top5_v2]
                r1_v2_flag = int(v2_pri_f[idx_w])
                p_mean_v2 = float(patk_eval_v2[m].mean())
                a_frac_v2 = float(pred_v2_primary[m].mean())
                s_thr_w = slice_alerts_bisect(v2_thr_pair, t0_w, t1_w)

                # v1 evidence (strictly v1 when available — ZERO v2 contamination!)
                if v1_info is not None:
                    rep_v1 = loc_idx[int(np.argmax(v1_info["p_attack"][loc_idx]))]
                    shap_v1 = v1_info["shap_top5_fn"](rep_v1)
                    r1_v1_flag = int(v1_arg_f[idx_w])
                    p_mean_v1 = float(v1_info["p_attack"][m].mean())
                    a_frac_v1 = float(v1_info["pred_argmax"][m].mean())
                    shap_v1_lbl = "Role 2 v1 XGB-Surrogate SHAP"
                else:
                    shap_v1, r1_v1_flag, p_mean_v1, a_frac_v1 = shap_v2, 0, p_mean_v2, a_frac_v2
                    shap_v1_lbl = "Role 2 Shared SHAP (ablation)"
                s_v1_w = slice_alerts_bisect(v1_def_pair, t0_w, t1_w) if eve_v1_path else slice_alerts_bisect(v2_raw_pair, t0_w, t1_w)

                # Call v1 Role 3
                u_v1 = build_window_prompt(wi, t0_w, t1_w, w_df, s_v1_w, r1_v1_flag, p_mean_v1, a_frac_v1, shap_v1, include_shap=True, shap_label=shap_v1_lbl)
                o1, l1, ok1 = call_ollama_json(args.ollama_url, args.ollama_model, v1_prompt, u_v1)
                v1_lats.append(l1); v1_valid += int(ok1)
                v1_v = str(o1.get("verdict", "error")).lower()
                v1_r3_atk.append(1 if v1_v == "attack" else 0)
                v1_r3_as.append(1 if v1_v in ("attack", "suspicious") else 0)
                f_v1_out.write(json.dumps({"window_idx": wi, "arm": v1_label_prefix, "n_flows": len(w_df), "n_suri_v1": len(s_v1_w), "r1_v1": r1_v1_flag, "shap_v1_top5": shap_v1, "latency_ms": round(l1, 1), "valid_json": ok1, **o1}) + "\n")

                # Call v2 Role 3
                u_v2 = build_window_prompt(wi, t0_w, t1_w, w_df, s_thr_w, r1_v2_flag, p_mean_v2, a_frac_v2, shap_v2, include_shap=True, shap_label="Role 2 Exact TreeSHAP")
                o2, l2, ok2 = call_ollama_json(args.ollama_url, args.ollama_model, v2_prompt, u_v2)
                v2_lats.append(l2); v2_valid += int(ok2)
                v2_v = str(o2.get("verdict", "error")).lower()
                v2_r3_atk.append(1 if v2_v == "attack" else 0)
                v2_r3_as.append(1 if v2_v in ("attack", "suspicious") else 0)
                v2_g_r1_atk.append(1 if (r1_v2_flag == 1 and v2_v == "attack") else 0)
                v2_g_suri_atk.append(1 if (len(s_thr_w) > 0 and v2_v == "attack") else 0)
                v2_g_or_atk.append(1 if ((r1_v2_flag == 1 or len(s_thr_w) > 0) and v2_v == "attack") else 0)
                v2_g_grd_atk.append(1 if ((r1_v2_flag == 1 or grd_win_f[idx_w] == 1) and v2_v == "attack") else 0)
                f_v2_out.write(json.dumps({"window_idx": wi, "arm": "v2_clean", "n_flows": len(w_df), "n_suri_threat": len(s_thr_w), "r1_v2": r1_v2_flag, "guard_v2": int(grd_win_f[idx_w]), "shap_v2_top5": shap_v2, "latency_ms": round(l2, 1), "valid_json": ok2, **o2}) + "\n")

            f_v1_out.close(); f_v2_out.close()
            _add_win_row(f"{v1_label_prefix}_ungated_atk", np.asarray(v1_r3_atk, dtype=np.int32), sample_frac)
            _add_win_row(f"{v1_label_prefix}_ungated_atk+susp", np.asarray(v1_r3_as, dtype=np.int32), sample_frac)
            _add_win_row("v2_Role3_ungated_atk", np.asarray(v2_r3_atk, dtype=np.int32), sample_frac)
            _add_win_row("v2_Role3_ungated_atk+susp", np.asarray(v2_r3_as, dtype=np.int32), sample_frac)
            _add_win_row("v2_Role3_Role1_ML_gated_atk", np.asarray(v2_g_r1_atk, dtype=np.int32), sample_frac)
            _add_win_row("v2_Role3_ThreatSuri_gated_atk", np.asarray(v2_g_suri_atk, dtype=np.int32), sample_frac)
            _add_win_row("v2_Role3_Role1_OR_ThreatSuri_gated_atk", np.asarray(v2_g_or_atk, dtype=np.int32), sample_frac)
            _add_win_row("v2_Role3_Role1_OR_Guard_gated_atk", np.asarray(v2_g_grd_atk, dtype=np.int32), sample_frac)

            lat_stats = {
                "window_s": 20, "n_windows_queried": int(len(step_idx)), "total_heldout_windows": int(n_active),
                "sampled_fraction": round(sample_frac, 4), "v1_arm_mode": v1_label_prefix, "config_sha256": cfg_sha256,
                "v1_valid_json_%": round(100.0 * v1_valid / len(step_idx), 2),
                "v1_latency_ms": {"p50": round(float(np.percentile(v1_lats, 50)), 1), "p95": round(float(np.percentile(v1_lats, 95)), 1), "p99": round(float(np.percentile(v1_lats, 99)), 1)},
                "v2_valid_json_%": round(100.0 * v2_valid / len(step_idx), 2),
                "v2_latency_ms": {"p50": round(float(np.percentile(v2_lats, 50)), 1), "p95": round(float(np.percentile(v2_lats, 95)), 1), "p99": round(float(np.percentile(v2_lats, 99)), 1)},
                "v2_role1_ms_per_flow": round(v2_ms_per_flow, 4),
                "v2_live_treeshap_additivity_max_err": live_shap_add_err,
            }
            with open(os.path.join(out_dir, "benign_llm_latency_and_json_audit.json"), "w", encoding="utf-8") as fh:
                json.dump(lat_stats, fh, indent=2)

    with open(os.path.join(out_dir, "window_flow_density_diagnostics.json"), "w", encoding="utf-8") as fh:
        json.dump(win_diag, fh, indent=2)
    df_win_res = pd.DataFrame(win_rows)
    df_win_res.to_csv(os.path.join(out_dir, "benign_v1_vs_v2_window_fpr.csv"), index=False)
    print("\n=== HELD-OUT BENIGN WINDOW-LEVEL FPR (PRIMARY 20s & SECONDARY 60s; zero-event CIs use block_wilson) ===")
    print(df_win_res.to_string(index=False))
    print(f"\n✅ Saved all Step 4 benign evaluation outputs to: {out_dir}")

if __name__ == "__main__":
    main()
