#!/usr/bin/env python3
"""
Item 3 and 8 (Post Hoc / Exploratory).

Run on the host that holds the December attack capture (it needs cicflow_csv/ and
attack_phases.jsonl). Writes to post_hoc_analyses/results/:
  - item8_dec9_per_window_pattack.csv     p_attack per 20 s window (timeline figure)
  - item3_dec9_window_size_sweep.csv      10/20/60 s windows x 1-10% rules
No IP addresses are written.

  python3 09_export_live_window_scores.py --capture-dir step4_live_optionA/flows_anonymised/v2_attacks_20261209_rep3

At 20 s and 3% the result is compared with the published Table 10 counts, and the script
stops without writing anything if they differ.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from live_common import REPO, WINDOW_RULE, score_capture

ap = argparse.ArgumentParser()
ap.add_argument("--capture-dir", required=True)
ap.add_argument("--attacker-ip", default="192.168.1.191")
ap.add_argument("--utc-offset-hours", type=float, default=6.0)
ap.add_argument("--drop-phase", default="PortScan_Service_rep3")
ap.add_argument("--out", default=os.path.join(REPO, "post_hoc_analyses", "results"))
ap.add_argument("--no-table10-check", action="store_true", help="only for captures other than 9 December")
a = ap.parse_args()

_, df, p, tau = score_capture(a.capture_dir, a.utc_offset_hours)
phases = [json.loads(l) for l in open(os.path.join(a.capture_dir, "attack_phases.jsonl"), encoding="utf-8") if l.strip()]
atk = ((df["Src IP"].astype(str) == a.attacker_ip) | (df["Dst IP"].astype(str) == a.attacker_ip)).to_numpy()
ep = df["_epoch"].to_numpy()
t0 = float(ep.min())


def windows(W):
    """Same window grid and labels as 04_role3_2x2_and_7b_ablation.py."""
    wid = ((ep - t0) // W).astype(int)
    for w in np.unique(wid):
        a0, a1 = t0 + w * W, t0 + (w + 1) * W
        ph = next((q for q in phases if a1 >= float(q["start_epoch"]) and a0 <= float(q["end_epoch"]) + 10.0), None)
        name, fam = (ph["phase"], ph.get("family", ph["phase"])) if ph else ("Inter_Phase_Quiet", "Benign")
        m = wid == w
        benign, has = "benign" in fam.lower(), bool(atk[m].any())
        if name == a.drop_phase or benign == has:
            continue
        yield int(w), name, "benign" if benign else "attack", p[m]


rows = [{"window_idx": w, "phase": n, "win_gt_label": g, "n_flows": len(x), "p_attack_p50": float(np.median(x)),
         "p_attack_p95": float(np.percentile(x, 95)), "p_attack_max": float(x.max()),
         "attack_flow_fraction": float((x >= tau).mean())} for w, n, g, x in windows(20)]
pw = pd.DataFrame(rows)
hit, isa = pw["attack_flow_fraction"] >= WINDOW_RULE, pw["win_gt_label"] == "attack"
got = (int(isa.sum()), int((~isa).sum()), int((hit & isa).sum()), int((hit & ~isa).sum()))
print("20 s windows: attack %d, benign %d, detected %d, false positives %d" % got)
if not a.no_table10_check:
    assert got == (52, 61, 23, 0), "does not match Table 10 (52, 61, 23, 0); nothing written"

sweep = []
for W in (10, 20, 60):
    ws = [(g == "attack", float((x >= tau).mean())) for _, _, g, x in windows(W)]
    y, f = np.array([z[0] for z in ws]), np.array([z[1] for z in ws])
    for r in (0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10):
        h = f >= r
        tp, fp = int((h & y).sum()), int((h & ~y).sum())
        sweep.append({"window_s": W, "window_rule_%": 100 * r, "attack_windows": int(y.sum()), "benign_windows": int((~y).sum()),
                      "tp": tp, "fp": fp, "recall_%": round(100 * tp / max(1, y.sum()), 2),
                      "fp_per_benign_hour": round(fp / max(1e-9, (~y).sum() * W / 3600), 2)})
os.makedirs(a.out, exist_ok=True)
pw.to_csv(os.path.join(a.out, "item8_dec9_per_window_pattack.csv"), index=False)
sw = pd.DataFrame(sweep)
sw.to_csv(os.path.join(a.out, "item3_dec9_window_size_sweep.csv"), index=False)
print(sw.to_string(index=False))
