"""
Item 6 (Post Hoc / Exploratory): traffic rate of the live captures, from the
sizes of their 20 s segment files (packet record headers included, so slightly high).
"""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CAP = os.path.join(HERE, "..", "step4_live_optionA", "captures")
rows = []
for name, d in (("overnight idle", "benign_20261208_full8h"), ("active daytime", "benign_daytime_active"), ("attack suite", "v2_attacks_20261209_rep3")):
    mb = [os.path.getsize(p) / 1e6 for p in glob.glob(os.path.join(CAP, d, "pcaps", "*.pcap*"))]
    rows.append({"capture": name, "segments_20s": len(mb), "total_mb": round(sum(mb), 1),
                 "mean_mbps": round(sum(mb) * 8 / (20 * len(mb)), 2), "busiest_segment_mbps": round(max(mb) * 8 / 20, 1)})
d = pd.DataFrame(rows)
d.to_csv(os.path.join(HERE, "results", "live_capture_traffic_rates.csv"), index=False)
print(d.to_string(index=False))


# Estimated processing time of every recorded 20 s segment, from a linear fit (packets, flows) to
# the whole-capture replay at 10 Mbps. An estimate, not a measurement.
def packets(path):
    n = 0
    with open(path, "rb") as f:
        f.seek(24)
        while len(h := f.read(16)) == 16:
            f.seek(int.from_bytes(h[8:12], "little"), 1)
            n += 1
    return n


def flows(path):
    with open(path, "rb") as f:
        return max(0, sum(1 for _ in f) - 1)


import numpy as np  # noqa: E402

s = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(HERE, "results", "tcpreplay_stress_full_capture", "run_*", "segments.csv"))])
X, y = np.c_[np.ones(len(s)), s.packets, s.flows], (s.extract_s + s.role1_s).to_numpy()
w = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"fit: {w[0]:.2f} s + {1000*w[1]:.3f} ms/packet + {1000*w[2]:.3f} ms/flow; largest error {np.abs(X @ w - y).max():.1f} s")
out = []
for name, d in (("overnight idle", "benign_20261208_full8h"), ("active daytime", "benign_daytime_active"), ("attack suite", "v2_attacks_20261209_rep3")):
    for p in sorted(glob.glob(os.path.join(CAP, d, "pcaps", "*.pcap*"))):
        b = os.path.basename(p).split(".")[0]
        c = os.path.join(CAP, d, "cicflow_csv", b + "_flows.csv")
        out.append({"capture": name, "segment": b, "packets": packets(p), "flows": flows(c) if os.path.exists(c) else 0})
e = pd.DataFrame(out)
e["estimated_s"] = (w[0] + w[1] * e.packets + w[2] * e.flows).round(2)
wait = []
for _, g in e.groupby("capture", sort=False):  # one worker, one new segment every 20 s
    busy = 0.0
    for i, t in enumerate(g.estimated_s):
        busy = max(busy, 20.0 * i) + t
        wait.append(round(busy - 20.0 * i, 2))
e["estimated_delay_s"] = wait
e.to_csv(os.path.join(HERE, "results", "live_segment_processing_estimate.csv"), index=False)
print(e.groupby("capture", sort=False).agg(segments=("packets", "size"), packets=("packets", "sum"), max_packets=("packets", "max"), max_flows=("flows", "max"),
      over_20s=("estimated_s", lambda v: int((v > 20).sum())), max_s=("estimated_s", "max"), max_delay=("estimated_delay_s", "max")).to_string())
print(e.nlargest(12, "estimated_s").to_string(index=False))
