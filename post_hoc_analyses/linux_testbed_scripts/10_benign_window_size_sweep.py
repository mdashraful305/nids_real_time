#!/usr/bin/env python3
"""
Item 3 (Post Hoc / Exploratory): benign side of the 10/20/60 s window-size sweep.

Scores the held-out second half of the overnight capture and the full daytime capture with the
frozen model and threshold, on the same window grids as 02_eval_benign_v1_vs_v2.py and
02c_eval_benign_frozen_daytime.py. Stops without writing if the 20 s and 60 s counts at the 3%
rule differ from the saved results of those scripts. No IP addresses are written.

  python3 10_benign_window_size_sweep.py overnight|daytime
"""
import os
import sys

import numpy as np
import pandas as pd

from live_common import REPO, load_frozen

NAME = sys.argv[1]
CAP, SAVED = {"overnight": ("benign_20261208_full8h", {20: (587, 1), 60: (241, 1)}),
              "daytime": ("benign_daytime_active", {20: (626, 3), 60: (211, 2)})}[NAME]
ev, score, tau = load_frozen()
df = ev.load_captured_flows(os.path.join(REPO, "step4_live_optionA", "flows_anonymised", CAP, "cicflow_csv"), utc_offset_hours=6.0)
ep = df["_epoch"].to_numpy()
start, end = float(ep.min()), float(ep.max())
if NAME == "overnight":  # first half set the threshold, so only the second half is scored
    start += 0.5 * (end - start)
    keep = ep >= start
    df, ep = df.loc[keep].reset_index(drop=True), ep[keep]
hours = (end - start) / 3600
over = score(df) >= tau
rows = []
for W in (10, 20, 60):
    f = pd.Series(over).groupby(((ep - start) // W).astype(int)).mean().to_numpy()
    if W in SAVED:
        got = (len(f), int((f >= 0.03).sum()))
        assert got == SAVED[W], f"{NAME} {W} s: got {got}, saved {SAVED[W]}; nothing written"
    for r in (0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10):
        fp = int((f >= r).sum())
        rows.append({"capture": NAME, "window_s": W, "window_rule_%": 100 * r, "active_windows": len(f), "fp": fp,
                     "fpr_%": round(100 * fp / len(f), 2), "hours": round(hours, 3), "fp_per_hour": round(fp / hours, 2)})
d = pd.DataFrame(rows)
d.to_csv(os.path.join(REPO, "post_hoc_analyses", "results", f"item3_window_size_benign_{NAME}.csv"), index=False)
print(f"{NAME}: {len(df)} flows, {int(over.sum())} at or above the threshold, {hours:.2f} h; 20 s and 60 s counts match the saved results")
print(d.to_string(index=False))
