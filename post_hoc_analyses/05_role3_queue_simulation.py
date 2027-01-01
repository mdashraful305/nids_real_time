"""
Item 5 (Post Hoc / Exploratory):
Discrete-event G/G/c Role 3 LLM queueing simulation driven directly by measured
empirical service-time distributions and measured gating/alarm rates from the
workspace logs (zero new captures required).

Answers the queue-saturation gap in Sections 3.7 and 5.3 across:
  1. Single-host 20 s live window cadence (24h horizon = 4,320 windows)
  2. Four-day 60 s replay arrival traces (1,964 chronological windows)
  3. Multi-host sensor scaling sweep (N = 1..100 hosts at 20 s windows)
Comparing Ungated vs. Raw-Suricata-gated vs. Role1_cal_gated vs. Threat-Suricata-gated
across Local CPU (i3-1215U, qwen2.5:1.5b), Remote GPU (qwen2.5:1.5b), and Remote GPU (qwen2.5:7b).

Assumptions (state these with any result):
  - c = 4 is taken from the OLLAMA_NUM_PARALLEL=4 setting. Service times were measured with one
    request at a time, so c = 4 assumes four workers with no slowdown; this was not measured.
  - The 20 s cadence reuses the window-by-window trigger pattern of the 60 s replay (25.25% for
    Role 1). The trigger rate of real 20 s attack windows may differ.
  - Live benign traces use independent draws at the measured trigger rates, so bursts are not modeled.
  - Service times are resampled independently from the measured values.
"""
import heapq
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_RES = os.path.join(ROOT, "post_hoc_analyses", "results")
OUT_FIG = os.path.join(ROOT, "post_hoc_analyses", "figures")
os.makedirs(OUT_RES, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)


def load_empirical_latencies():
    """Extract actual per-request Role 3 latency samples (in seconds) from workspace logs."""
    # 1. Local CPU-only defender host (i3-1215U, 7.4 GiB RAM): overnight benign v2 clean JSONL
    p_cpu = os.path.join(
        ROOT, "step4_live_optionA", "results", "benign_20261208_full8h",
        "eval_v1_vs_v2", "v2_benign_alerts_20s.jsonl"
    )
    lat_cpu_15b = []
    with open(p_cpu, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("latency_ms") is not None and d["latency_ms"] > 0:
                lat_cpu_15b.append(float(d["latency_ms"]) / 1000.0)

    # 2. Remote GPU qwen2.5:1.5b (live active daytime + attack suite v2_prompt__v2_evidence__1.5b)
    p_day = os.path.join(
        ROOT, "step4_live_optionA", "results", "benign_daytime_active",
        "eval_daytime_frozen", "v2_daytime_alerts_20s.jsonl"
    )
    lat_gpu_15b = []
    with open(p_day, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("latency_ms") is not None and d["latency_ms"] > 0:
                lat_gpu_15b.append(float(d["latency_ms"]) / 1000.0)

    # 3. Remote GPU qwen2.5:7b (live attack suite 2x2 arm: v2_prompt__v2_evidence__7b)
    p_2x2 = os.path.join(
        ROOT, "step4_live_optionA", "results", "v2_attacks_20261209_rep3",
        "eval_role3_2x2_and_7b", "role3_2x2_per_window.jsonl"
    )
    lat_gpu_7b = []
    lat_gpu_15b_atk = []
    with open(p_2x2, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            arm = d.get("arm", "")
            lm = d.get("latency_ms")
            if lm is None or lm <= 0:
                continue
            if arm == "v2_prompt__v2_evidence__7b":
                lat_gpu_7b.append(float(lm) / 1000.0)
            elif arm == "v2_prompt__v2_evidence__1.5b":
                lat_gpu_15b_atk.append(float(lm) / 1000.0)

    # Pool daytime + attack 1.5b GPU latencies for full distribution (both ~1.43-1.48s p50)
    lat_gpu_15b_all = np.array(lat_gpu_15b + lat_gpu_15b_atk, dtype=np.float64)
    lat_cpu_15b_arr = np.array(lat_cpu_15b, dtype=np.float64)
    lat_gpu_7b_arr = np.array(lat_gpu_7b, dtype=np.float64)

    summary = {}
    for name, arr in [
        ("CPU_i3_1.5b", lat_cpu_15b_arr),
        ("GPU_remote_1.5b", lat_gpu_15b_all),
        ("GPU_remote_7b", lat_gpu_7b_arr),
    ]:
        summary[name] = {
            "n_samples": int(len(arr)),
            "mean_s": round(float(arr.mean()), 4),
            "std_s": round(float(arr.std(ddof=1)), 4),
            "p50_s": round(float(np.percentile(arr, 50)), 4),
            "p95_s": round(float(np.percentile(arr, 95)), 4),
            "p99_s": round(float(np.percentile(arr, 99)), 4),
            "max_s": round(float(arr.max()), 4),
        }
    return {
        "CPU_i3_1.5b": lat_cpu_15b_arr,
        "GPU_remote_1.5b": lat_gpu_15b_all,
        "GPU_remote_7b": lat_gpu_7b_arr,
    }, summary


def simulate_ggc_queue(arrival_times: np.ndarray, service_samples: np.ndarray,
                       n_workers: int = 1, queue_cap: int = 64, seed: int = 42):
    """
    Exact discrete-event FCFS G/G/c queue with optional finite waiting buffer `queue_cap`
    (queue_cap=None means unbounded waiting queue).
    Returns queueing wait times, total sojourn times, drop counts, max queue depth,
    and effective server utilization.
    """
    rng = np.random.default_rng(seed)
    n_arr = len(arrival_times)
    if n_arr == 0:
        return {
            "n_arrivals": 0, "n_served": 0, "n_dropped": 0, "drop_rate_%": 0.0,
            "wait_mean_s": 0.0, "wait_p50_s": 0.0, "wait_p95_s": 0.0, "wait_p99_s": 0.0, "wait_max_s": 0.0,
            "sojourn_p95_s": 0.0, "max_queue_depth": 0, "end_backlog": 0,
        }

    arr = np.sort(np.asarray(arrival_times, dtype=np.float64))
    svc = rng.choice(service_samples, size=n_arr, replace=True)

    # Min-heap of worker free times (size = n_workers)
    worker_free = [0.0] * n_workers
    heapq.heapify(worker_free)

    # Track active waiting jobs' service-start times so we know instantaneous queue length at time t
    pending_starts = []  # min-heap of scheduled start times for queued jobs
    waits = []
    sojourns = []
    dropped = 0
    max_q = 0

    for t, s in zip(arr, svc):
        # Remove queued jobs that have already entered service by time t
        while pending_starts and pending_starts[0] <= t:
            heapq.heappop(pending_starts)

        q_now = len(pending_starts)
        if queue_cap is not None and q_now >= queue_cap:
            dropped += 1
            continue

        earliest_free = heapq.heappop(worker_free)
        start = max(t, earliest_free)
        wait = start - t
        finish = start + s
        heapq.heappush(worker_free, finish)

        if start > t:
            heapq.heappush(pending_starts, start)
            q_after = len(pending_starts)
            if q_after > max_q:
                max_q = q_after

        waits.append(wait)
        sojourns.append(wait + s)

    # Remaining backlog at end of horizon t_end
    t_end = arr[-1]
    end_backlog = sum(1 for st in pending_starts if st > t_end)
    w_arr = np.array(waits, dtype=np.float64) if waits else np.array([0.0])
    sj_arr = np.array(sojourns, dtype=np.float64) if sojourns else np.array([0.0])

    return {
        "n_arrivals": int(n_arr),
        "n_served": int(len(waits)),
        "n_dropped": int(dropped),
        "drop_rate_%": round(100.0 * dropped / max(1, n_arr), 2),
        "wait_mean_s": round(float(w_arr.mean()), 3),
        "wait_p50_s": round(float(np.percentile(w_arr, 50)), 3),
        "wait_p95_s": round(float(np.percentile(w_arr, 95)), 3),
        "wait_p99_s": round(float(np.percentile(w_arr, 99)), 3),
        "wait_max_s": round(float(w_arr.max()), 3),
        "sojourn_p95_s": round(float(np.percentile(sj_arr, 95)), 3),
        "max_queue_depth": int(max_q),
        "end_backlog": int(end_backlog),
    }


def load_trackb_traces():
    """Load exact chronological 60 s window arrival traces from four-day replay clean Threat-Only & Raw runs."""
    p_raw = os.path.join(ROOT, "NIDS_Output_v5_PathA", "step3_reports", "pooled_per_window_clean_knone_raw_1.5b.csv")
    p_thr = os.path.join(ROOT, "NIDS_Output_v5_PathA", "step3_reports", "pooled_per_window_clean_knone_threat_1.5b.csv")
    df_raw = pd.read_csv(p_raw)
    df_thr = pd.read_csv(p_thr)

    # Sort chronologically within each day and stitch into continuous 1,964-minute (32.73h) trace
    day_order = {"tuesday": 0, "wednesday": 1, "thursday": 2, "friday": 3}
    for d in (df_raw, df_thr):
        d["day_ord"] = d["day"].str.lower().map(day_order)
        d["ts"] = pd.to_datetime(d["window_start"])
        d.sort_values(["day_ord", "ts"], inplace=True)
        d.reset_index(drop=True, inplace=True)

    # Window arrival times at 60 s cadence (t = 0, 60, 120, ...)
    t_60 = np.arange(len(df_thr), dtype=np.float64) * 60.0
    # Same chronological pattern compressed to 20 s live cadence (t = 0, 20, 40, ...)
    t_20 = np.arange(len(df_thr), dtype=np.float64) * 20.0

    masks = {
        "Ungated (100% windows)": np.ones(len(df_thr), dtype=bool),
        "Raw-Suricata gated (94.0%)": (df_raw["n_suricata_alerts"].to_numpy() > 0),
        "Role1_cal gated (25.3%)": (df_thr["r1_cal"].to_numpy() == 1),
        "Threat-Suricata gated (17.9%)": (df_thr["n_suricata_alerts"].to_numpy() > 0),
        "Role1 OR Threat-Suri gated": ((df_thr["r1_cal"].to_numpy() == 1) | (df_thr["n_suricata_alerts"].to_numpy() > 0)),
    }
    return t_60, t_20, masks


def main():
    lat_map, lat_summary = load_empirical_latencies()
    t_60, t_20, tb_masks = load_trackb_traces()

    print("=== Empirical Role 3 Service-Time Distributions ===")
    for k, v in lat_summary.items():
        print(f"  {k:<18}: n={v['n_samples']:>3}, mean={v['mean_s']:.2f}s, p50={v['p50_s']:.2f}s, p95={v['p95_s']:.2f}s, p99={v['p99_s']:.2f}s")

    # ── PART 1: Core Single-Host Scenarios (four-day replay real arrival traces + Live 24h benign/attack) ──
    scenario_rows = []

    # (A) Four-day chronological traces (both 60 s native replay and 20 s live-cadence stress)
    for cadence_label, t_vec, win_s in [("Replay_60s_cadence", t_60, 60.0), ("Replay_20s_cadence", t_20, 20.0)]:
        horizon_s = len(t_vec) * win_s
        for hw_name, workers in [("CPU_i3_1.5b", 1), ("GPU_remote_1.5b", 1), ("GPU_remote_1.5b", 4), ("GPU_remote_7b", 1), ("GPU_remote_7b", 4)]:
            svc = lat_map[hw_name]
            mean_s = float(svc.mean())
            for pol_name, mask in tb_masks.items():
                arr = t_vec[mask]
                lam_per_s = len(arr) / horizon_s
                rho = lam_per_s * mean_s / workers
                # Run both bounded (Q_max=64) and unbounded (to inspect true buildup)
                res_b = simulate_ggc_queue(arr, svc, n_workers=workers, queue_cap=64, seed=42)
                res_u = simulate_ggc_queue(arr, svc, n_workers=workers, queue_cap=None, seed=42)
                scenario_rows.append({
                    "trace": cadence_label,
                    "window_s": int(win_s),
                    "hardware": hw_name,
                    "workers_c": workers,
                    "gating_policy": pol_name,
                    "trigger_rate_%": round(100.0 * mask.mean(), 2),
                    "lambda_req_per_hr": round(lam_per_s * 3600.0, 2),
                    "mean_service_s": round(mean_s, 3),
                    "rho_utilization": round(rho, 4),
                    "stable_rho_lt_1": bool(rho < 1.0),
                    "bounded_Q64_drop_%": res_b["drop_rate_%"],
                    "bounded_Q64_wait_p50_s": res_b["wait_p50_s"],
                    "bounded_Q64_wait_p95_s": res_b["wait_p95_s"],
                    "bounded_Q64_wait_p99_s": res_b["wait_p99_s"],
                    "bounded_Q64_max_q": res_b["max_queue_depth"],
                    "unbounded_wait_p95_s": res_u["wait_p95_s"],
                    "unbounded_max_q": res_u["max_queue_depth"],
                    "unbounded_end_backlog": res_u["end_backlog"],
                })

    # (B) Live 24-hour benign active daytime regime (4,320 windows at 20 s)
    # Measured trigger rates from daytime_frozen_window_fpr.csv:
    #   Ungated = 100.0%, v1 Suricata default = 99.68%, Behavioral Guard = 16.77%,
    #   Role1_cal_gated (frozen primary tau=0.008269) = 0.48%, Threat-Suricata = 0.00%
    live_policies = [
        ("Ungated (100.0%)", 1.0000),
        ("Default Suricata gated (99.68%)", 0.9968),
        ("Behavioral Guard gated (16.77%)", 0.1677),
        ("Role1_cal_gated daytime (0.48%)", 0.0048),
        ("Role1_cal_gated overnight (0.17%)", 0.0017),
        ("Threat-Suricata gated (0.00%)", 0.0000),
    ]
    n_24h = 4320
    t_24h = np.arange(n_24h, dtype=np.float64) * 20.0
    rng_live = np.random.default_rng(42)
    for hw_name, workers in [("CPU_i3_1.5b", 1), ("GPU_remote_1.5b", 1), ("GPU_remote_7b", 1)]:
        svc = lat_map[hw_name]
        mean_s = float(svc.mean())
        for pol_name, rate in live_policies:
            # Independent per-window trigger (bursts are not modeled)
            mask = rng_live.random(n_24h) < rate
            arr = t_24h[mask]
            lam_per_s = rate / 20.0
            rho = lam_per_s * mean_s / workers
            res_b = simulate_ggc_queue(arr, svc, n_workers=workers, queue_cap=64, seed=42)
            res_u = simulate_ggc_queue(arr, svc, n_workers=workers, queue_cap=None, seed=42)
            scenario_rows.append({
                "trace": "Live_24h_Benign_20s",
                "window_s": 20,
                "hardware": hw_name,
                "workers_c": workers,
                "gating_policy": pol_name,
                "trigger_rate_%": round(rate * 100.0, 2),
                "lambda_req_per_hr": round(lam_per_s * 3600.0, 2),
                "mean_service_s": round(mean_s, 3),
                "rho_utilization": round(rho, 4),
                "stable_rho_lt_1": bool(rho < 1.0),
                "bounded_Q64_drop_%": res_b["drop_rate_%"],
                "bounded_Q64_wait_p50_s": res_b["wait_p50_s"],
                "bounded_Q64_wait_p95_s": res_b["wait_p95_s"],
                "bounded_Q64_wait_p99_s": res_b["wait_p99_s"],
                "bounded_Q64_max_q": res_b["max_queue_depth"],
                "unbounded_wait_p95_s": res_u["wait_p95_s"],
                "unbounded_max_q": res_u["max_queue_depth"],
                "unbounded_end_backlog": res_u["end_backlog"],
            })

    df_scen = pd.DataFrame(scenario_rows)
    scen_path = os.path.join(OUT_RES, "item5_queue_sim_scenarios.csv")
    df_scen.to_csv(scen_path, index=False)

    # ── PART 2: Multi-Host Scaling Sweep (N = 1..100 hosts, 20 s windows, 2-hour horizon = 360 wins/host) ──
    host_grid = [1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 75, 100]
    scaling_configs = [
        # (label, hw, workers, policy_rate, regime_note)
        ("CPU 1.5B (c=1) — Ungated (100%)", "CPU_i3_1.5b", 1, 1.00, "Ungated"),
        ("CPU 1.5B (c=1) — Role1 gated (Daytime 0.48%)", "CPU_i3_1.5b", 1, 0.0048, "Gated benign"),
        ("GPU 1.5B (c=1) — Ungated (100%)", "GPU_remote_1.5b", 1, 1.00, "Ungated"),
        ("GPU 1.5B (c=1) — Role1 gated (replay rate 25.3%)", "GPU_remote_1.5b", 1, 0.2525, "Gated attack-heavy"),
        ("GPU 1.5B (c=1) — Role1 gated (Daytime 0.48%)", "GPU_remote_1.5b", 1, 0.0048, "Gated benign"),
        ("GPU 1.5B (c=4) — Ungated (100%)", "GPU_remote_1.5b", 4, 1.00, "Ungated"),
        ("GPU 1.5B (c=4) — Role1 gated (replay rate 25.3%)", "GPU_remote_1.5b", 4, 0.2525, "Gated attack-heavy"),
        ("GPU 7B (c=1) — Ungated (100%)", "GPU_remote_7b", 1, 1.00, "Ungated"),
        ("GPU 7B (c=1) — Role1 gated (replay rate 25.3%)", "GPU_remote_7b", 1, 0.2525, "Gated attack-heavy"),
        ("GPU 7B (c=4) — Ungated (100%)", "GPU_remote_7b", 4, 1.00, "Ungated"),
        ("GPU 7B (c=4) — Role1 gated (replay rate 25.3%)", "GPU_remote_7b", 4, 0.2525, "Gated attack-heavy"),
    ]

    scale_rows = []
    horizon_scale_s = 7200.0  # 2 hours (360 twenty-second windows per host)
    n_win_h = int(horizon_scale_s / 20.0)
    n_reps = 20

    for cfg_idx, (cfg_label, hw_name, workers, rate, rnote) in enumerate(scaling_configs):
        svc = lat_map[hw_name]
        mean_s = float(svc.mean())
        for n_hosts in host_grid:
            rep_drops, rep_w50, rep_w95, rep_w99, rep_maxq = [], [], [], [], []
            for rep in range(n_reps):
                rng_sc = np.random.default_rng(10000 + cfg_idx * 500 + n_hosts * 31 + rep)
                phases = rng_sc.uniform(0.0, 20.0, size=n_hosts)
                all_arr = []
                for h_idx in range(n_hosts):
                    base_t = phases[h_idx] + np.arange(n_win_h) * 20.0
                    if rate >= 1.0:
                        all_arr.append(base_t)
                    else:
                        m = rng_sc.random(n_win_h) < rate
                        if m.any():
                            all_arr.append(base_t[m])
                arr = np.sort(np.concatenate(all_arr)) if all_arr else np.array([], dtype=np.float64)
                res_b = simulate_ggc_queue(arr, svc, n_workers=workers, queue_cap=64, seed=5000 + rep * 17 + n_hosts)
                rep_drops.append(res_b["drop_rate_%"])
                rep_w50.append(res_b["wait_p50_s"])
                rep_w95.append(res_b["wait_p95_s"])
                rep_w99.append(res_b["wait_p99_s"])
                rep_maxq.append(res_b["max_queue_depth"])
            lam_s = n_hosts * rate / 20.0
            rho = lam_s * mean_s / workers
            scale_rows.append({
                "config": cfg_label,
                "hardware": hw_name,
                "workers_c": workers,
                "trigger_rate_%": round(rate * 100.0, 2),
                "regime_note": rnote,
                "n_hosts": n_hosts,
                "n_mc_reps": n_reps,
                "lambda_req_per_s": round(lam_s, 4),
                "rho_utilization": round(rho, 4),
                "drop_rate_%_Q64": round(float(np.mean(rep_drops)), 2),
                "wait_p50_s_Q64": round(float(np.mean(rep_w50)), 3),
                "wait_p95_s_Q64": round(float(np.mean(rep_w95)), 3),
                "wait_p99_s_Q64": round(float(np.mean(rep_w99)), 3),
                "max_q_Q64": round(float(np.mean(rep_maxq)), 1),
            })

    df_scale = pd.DataFrame(scale_rows)
    scale_path = os.path.join(OUT_RES, "item5_queue_sim_scaling.csv")
    df_scale.to_csv(scale_path, index=False)

    with open(os.path.join(OUT_RES, "item5_queue_empirical_latencies.json"), "w", encoding="utf-8") as fh:
        json.dump(lat_summary, fh, indent=2)

    # ── Plot 2-Panel Publication Vector Figure ──
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    # Panel (a): Single-host 20 s live cadence — Utilization rho & Drop rate (CPU i3 vs GPU 1.5B vs GPU 7B)
    sub_20 = df_scen[
        (df_scen["trace"] == "Replay_20s_cadence") &
        (df_scen["workers_c"] == 1) &
        (df_scen["gating_policy"].isin([
            "Ungated (100% windows)",
            "Raw-Suricata gated (94.0%)",
            "Role1_cal gated (25.3%)",
            "Threat-Suricata gated (17.9%)",
        ]))
    ].copy()

    policies_short = [
        ("Ungated (100% windows)", "Ungated\n(100%)"),
        ("Raw-Suricata gated (94.0%)", "Raw Suri\n(94.0%)"),
        ("Role1_cal gated (25.3%)", "Role 1 Gated\n(25.3%)"),
        ("Threat-Suricata gated (17.9%)", "Threat Suri\n(17.9%)"),
    ]
    x = np.arange(len(policies_short))
    w = 0.25
    colors = {"CPU_i3_1.5b": "#D62728", "GPU_remote_1.5b": "#1F77B4", "GPU_remote_7b": "#FF7F0E"}
    labels_hw = {
        "CPU_i3_1.5b": f"Local CPU i3, 1.5B (mean {lat_summary['CPU_i3_1.5b']['mean_s']:.2f} s)",
        "GPU_remote_1.5b": f"Remote GPU, 1.5B (mean {lat_summary['GPU_remote_1.5b']['mean_s']:.2f} s)",
        "GPU_remote_7b": f"Remote GPU, 7B (mean {lat_summary['GPU_remote_7b']['mean_s']:.2f} s)",
    }

    for idx_h, hw in enumerate(["CPU_i3_1.5b", "GPU_remote_1.5b", "GPU_remote_7b"]):
        vals = []
        drops = []
        for pname, _ in policies_short:
            row = sub_20[(sub_20["hardware"] == hw) & (sub_20["gating_policy"] == pname)].iloc[0]
            vals.append(row["rho_utilization"])
            drops.append(row["bounded_Q64_drop_%"])
        bars = ax1.bar(x + (idx_h - 1) * w, vals, width=w, color=colors[hw], label=labels_hw[hw], alpha=0.9)
        for b, v, dr in zip(bars, vals, drops):
            txt = f"{v:.2f}" + (f"\n({dr:.0f}% drop)" if dr > 0 else "")
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.03, txt, ha="center", va="bottom", fontsize=7.0,
                     color="#990000" if dr > 0 else "#222222", fontweight="bold" if dr > 0 else "normal")

    ax1.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2, label="Saturation boundary ($\\rho = 1.0$)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s for _, s in policies_short])
    ax1.set_ylabel("Server Utilization $\\rho = \\lambda E[S] / c$ (single worker)")
    ax1.set_ylim(0, 2.05)
    ax1.set_title("(a) Single Host, 20 s Cadence (Four-Day Replay Trigger Pattern)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel (b): Multi-host scaling — p95 Queueing Wait Time vs Number of Monitored Hosts (Q_max = 64)
    plot_lines = [
        ("GPU 1.5B (c=1) — Ungated (100%)", "#1F77B4", "--", "o", "GPU 1.5B (c=1) Ungated (100%)"),
        ("GPU 1.5B (c=1) — Role1 gated (replay rate 25.3%)", "#1F77B4", "-", "s", "GPU 1.5B (c=1) Role1-Gated (25.3%)"),
        ("GPU 1.5B (c=4) — Ungated (100%)", "#2CA02C", "--", "^", "GPU 1.5B (c=4) Ungated (100%)"),
        ("GPU 1.5B (c=4) — Role1 gated (replay rate 25.3%)", "#2CA02C", "-", "D", "GPU 1.5B (c=4) Role1-Gated (25.3%)"),
        ("GPU 7B (c=1) — Ungated (100%)", "#FF7F0E", "--", "v", "GPU 7B (c=1) Ungated (100%)"),
        ("GPU 7B (c=4) — Role1 gated (replay rate 25.3%)", "#9467BD", "-", "P", "GPU 7B (c=4) Role1-Gated (25.3%)"),
    ]
    for cfg_name, col, ls, mk, lbl in plot_lines:
        sub = df_scale[df_scale["config"] == cfg_name].sort_values("n_hosts")
        ax2.plot(sub["n_hosts"], np.maximum(sub["wait_p95_s_Q64"], 0.05),
                 color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.7, label=lbl)

    ax2.axhline(20.0, color="#D62728", linestyle=":", linewidth=1.3, label="One window length (20 s)")
    ax2.set_yscale("log")
    ax2.set_xlabel("Concurrent Monitored Hosts (20 s windows, $Q_{\\max}=64$)")
    ax2.set_ylabel("Role 3 p95 Queue Wait Time (s, log scale)")
    ax2.set_ylim(0.04, 300)
    ax2.set_xlim(0, 103)
    ax2.set_title("(b) Multi-Host Scaling: Gated vs. Ungated Queue Wait")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7.6)

    fig_pdf = os.path.join(OUT_FIG, "Figure_B_Role3_Queue_Simulation.pdf")
    fig_png = os.path.join(OUT_FIG, "Figure_B_Role3_Queue_Simulation.png")
    fig.savefig(fig_pdf, bbox_inches="tight")
    fig.savefig(fig_png, dpi=300, bbox_inches="tight")
    fig.savefig(fig_png[:-4] + ".svg", bbox_inches="tight")
    plt.close(fig)

    print("\n=== Key Queue Simulation Takeaways (Single-Host 20 s Live Cadence, c=1) ===")
    key_view = df_scen[
        (df_scen["trace"].isin(["Replay_20s_cadence", "Live_24h_Benign_20s"])) &
        (df_scen["hardware"] == "CPU_i3_1.5b") &
        (df_scen["workers_c"] == 1)
    ]
    for _, r in key_view.iterrows():
        print(
            f"  {r['trace']:<23} | {r['gating_policy']:<36} | "
            f"rho={r['rho_utilization']:>6.3f} | drop={r['bounded_Q64_drop_%']:>5.1f}% | "
            f"p95_wait={r['bounded_Q64_wait_p95_s']:>7.1f}s | unb_maxQ={r['unbounded_max_q']:>4}"
        )

    print("\n=== Max Hosts Before Saturation (rho < 1.0, 20 s windows) ===")
    for cfg_label, hw_name, workers, rate, _ in scaling_configs:
        mean_s = float(lat_map[hw_name].mean())
        max_hosts = (workers * 20.0) / (rate * mean_s)
        print(f"  {cfg_label:<52} -> max N = {max_hosts:7.1f} hosts")

    print(f"\nSaved -> {scen_path}\nSaved -> {scale_path}\nSaved -> {fig_pdf}")


if __name__ == "__main__":
    main()
