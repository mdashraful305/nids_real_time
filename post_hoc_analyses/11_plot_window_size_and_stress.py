"""
Item 3 and 6 (Post Hoc / Exploratory): figures from saved results only.
  Figure_B_Window_Size_Sweep   recall (attack suite) and benign false positives/h by window size
  Figure_B_Tcpreplay_Stress    packet loss, segment processing time and CPU by replay rate
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R, F = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42})
C = {10: "#2563EB", 20: "#111827", 60: "#D97706"}


def save(fig, name):
    for e in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(F, f"{name}.{e}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


a = pd.read_csv(os.path.join(R, "item3_dec9_window_size_sweep.csv"))
b = pd.concat([pd.read_csv(os.path.join(R, f"item3_window_size_benign_{n}.csv")) for n in ("overnight", "daytime")])
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), layout="constrained")
for W, off in ((10, -0.12), (20, 0), (60, 0.12)):
    s = a[a.window_s == W]
    ax[0].plot(s["window_rule_%"] + off, s["recall_%"], "o-", ms=3.5, lw=1.2, color=C[W], label=f"{W} s (n={int(s.attack_windows.iloc[0])})")
    for k, n in ((1, "daytime"), (2, "overnight")):
        s = b[(b.window_s == W) & (b.capture == n)]
        ax[k].plot(s["window_rule_%"] + off, s["fp_per_hour"], "o-", ms=3.5, lw=1.2, color=C[W])
for x, t, y in zip(ax, ("(a) Attack suite", "(b) Active daytime (3.50 h)", "(c) Overnight idle, held-out half (4.00 h)"),
                   ("Attack-window recall (%)", "False positives per hour", "False positives per hour")):
    x.axvline(3, color="#9CA3AF", lw=0.8, ls=":")
    x.set(xlabel="Window rule r (%)", ylabel=y); x.set_title(t, fontsize=8, loc="left"); x.grid(alpha=0.25, lw=0.5)
ax[0].set_ylim(0, 60); ax[1].set_ylim(0, 2); ax[2].set_ylim(0, 2)
ax[0].legend(title="Window size (attack windows)", frameon=False, loc="lower left", handlelength=1.2, title_fontsize=7, fontsize=7)
save(fig, "Figure_B_Window_Size_Sweep")

d = pd.read_csv(os.path.join(R, "tcpreplay_stress", "item6_runs.csv"))
assert d.valid.all() and len(d) == 21
seg = []
for p in glob.glob(os.path.join(R, "tcpreplay_stress", "run_*", "segments.csv")):
    if os.path.getsize(p) < 5:  # no segment finished in this run
        continue
    s = pd.read_csv(p)
    s["rate"] = int(os.path.basename(os.path.dirname(p)).split("mbps")[0][4:])
    seg.append(s)
seg = pd.concat(seg)
seg = seg[seg.extract_s.notna()]
rates = sorted(d.target_mbps.unique()); pos = {r: i for i, r in enumerate(rates)}
full = []
for p in sorted(glob.glob(os.path.join(R, "tcpreplay_stress_full_capture", "run_*", "segments.csv"))):
    s = pd.read_csv(p)
    s["rep"], s["n"] = p.split("rep")[-1][0], range(1, len(s) + 1)
    full.append(s)
full = pd.concat(full)
assert len(full) == 45
fig, ax = plt.subplots(2, 2, figsize=(7.4, 5.2), layout="constrained")
ax = ax.ravel()
g = d.groupby("target_mbps")
for col, lab, c, m, dx in (("capture_loss_pct", "dumpcap", "#2563EB", "o", -0.1), ("suricata_drop_pct", "Suricata", "#D97706", "s", 0.1)):
    ax[0].scatter([pos[r] + dx for r in d.target_mbps], d[col], s=14, color=c, marker=m, label=lab, zorder=3)
    ax[0].plot([pos[r] + dx for r in rates], g[col].median(), color=c, lw=1)
ax[0].set_ylabel("Packets lost (%)"); ax[0].legend(frameon=False, loc="upper left")
for r, c, m in ((10, "#2563EB", "o"), (25, "#D97706", "s"), (50, "#111827", "^")):
    q = seg[seg.rate == r]
    ax[1].scatter(q.flows, q.extract_s + q.role1_s, s=16, color=c, marker=m, label=f"{r} Mbps", zorder=3, alpha=0.8)
ax[1].scatter(full.flows, full.extract_s + full.role1_s, s=16, facecolors="none", edgecolors="#059669", marker="D", label="10 Mbps, whole capture", zorder=3)
ax[1].axhline(20, color="#DC2626", lw=1, ls="--"); ax[1].text(11, 21, "segment length (20 s)", color="#DC2626", va="bottom", fontsize=7)
ax[1].set_xscale("log"); ax[1].set_xlim(10, 70000); ax[1].legend(frameon=False, loc="upper left", fontsize=7)
ax[1].set_ylabel("Time to process one segment (s)"); ax[1].set_ylim(0, 75); ax[1].set_xlabel("Flows in the segment (log scale)")
for k, v in full.groupby("rep"):
    ax[2].plot(v.n, v.delay_s, "o-", ms=3, lw=1, color="#059669", alpha=0.7)
for n in full[full.flows > 20000].n.unique():
    ax[2].axvspan(n - 0.5, n + 0.5, color="#FCA5A5", alpha=0.35, lw=0, label="more than 20,000 flows" if n == 4 else None)
ax[2].axhline(20, color="#DC2626", lw=1, ls="--")
ax[2].set(xlabel="20 s segment, whole capture at 10 Mbps", ylabel="Delay to Role 1 result (s)", ylim=(0, 100), xlim=(0.5, 15.5))
ax[2].legend(frameon=False, loc="upper left", fontsize=7)
ax[3].errorbar(range(len(rates)), g.cpu_mean_pct.mean(), yerr=g.cpu_mean_pct.std(), fmt="o-", ms=3.5, lw=1.2, color="#111827", capsize=2)
ax[3].set_ylabel("Mean CPU load, all 8 threads (%)"); ax[3].set_ylim(0, 100)
for x, t in zip(ax, ("(a) Packet loss", "(b) Flow extraction + Role 1", "(c) Delay over the whole capture", "(d) CPU load, 60 s runs")):
    x.set_title(t, fontsize=8, loc="left"); x.grid(alpha=0.25, lw=0.5)
    if x in (ax[1], ax[2]):
        continue
    x.set_xticks(range(len(rates)), [str(r) for r in rates]); x.set_xlim(-0.5, 6.5)
    x.set_xlabel("Replay rate (Mbps)")
save(fig, "Figure_B_Tcpreplay_Stress")
