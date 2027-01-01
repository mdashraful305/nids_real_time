"""
Item 8 (Post Hoc / Exploratory):
Generates all three cleaned publication-grade vector figures (PDF + SVG + 300-DPI PNG):
  1. Vector redraw of Figure 6 (SHAP deletion faithfulness curves)
     from NIDS_Output_v5_PathA/step3b_reports/shap_faithfulness_curves.csv
     (legend renamed to "Hybrid surrogate explainer" matching manuscript).
  2. Vector Testbed Topology Diagram:
     - Private laboratory WLAN (not "isolated")
     - 20 s rolling PCAP segments (matching capture_meta.json & Section 3.3)
     - Benign_Inbound control correctly attributed to the attacker/peer host
     - December live arms sent structured window summaries only (no Layer 7 fields)
     - Zero internal jargon (no "v2", "Step-3", "Track B").
  3. Live timeline of the Dec 9 attack suite: p_attack (per window when the exported
     file is present, otherwise phase-level) above per-window detections checked
     against Table 10.
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_FIG = os.path.join(ROOT, "post_hoc_analyses", "figures")
OUT_RES = os.path.join(ROOT, "post_hoc_analyses", "results")
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_RES, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.8,
})


def build_figure6_vector():
    """Item 8c: Crisp vector redraw of Figure 6 from exact shap_faithfulness_curves.csv."""
    p_curv = os.path.join(ROOT, "NIDS_Output_v5_PathA", "step3b_reports", "shap_faithfulness_curves.csv")
    p_sum = os.path.join(ROOT, "NIDS_Output_v5_PathA", "step3b_reports", "shap_faithfulness_summary.csv")
    df_c = pd.read_csv(p_curv)
    df_s = pd.read_csv(p_sum)

    datasets = [
        ("CICIDS2017_Chrono", "(a) CICIDS2017 Chronological (51 features)"),
        ("CICIDS2017_LODO_Fri", "(b) CICIDS2017 LODO Friday (51 features)"),
        ("UNSW_NB15_Official", "(c) UNSW-NB15 Official (60 features)"),
        ("NSL_KDD_Official_5cls", "(d) NSL-KDD Official 5-Class (60 features)"),
    ]
    methods = [
        ("TreeSHAP_Standalone_XGB", "Exact TreeSHAP (Standalone XGB)", "#1F77B4", "-", "o", 2.1),
        ("v1_XGB_Surrogate_on_Hybrid", "Hybrid surrogate explainer", "#FF7F0E", "--", "s", 1.7),
        ("Global_Gain_on_XGB", "Global Split Gain (XGB)", "#2CA02C", "-.", "^", 1.6),
        ("Random_5seed_on_XGB", "Random Feature Order (5-seed)", "#7F7F7F", ":", "x", 1.4),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True, sharey=True, constrained_layout=True)
    for ax, (ds_key, ds_title) in zip(axes.flat, datasets):
        sub_c = df_c[df_c["dataset"] == ds_key]
        sub_s = df_s[df_s["dataset"] == ds_key].set_index("method")
        for m_key, m_lbl, col, ls, mk, lw in methods:
            mc = sub_c[sub_c["method"] == m_key].sort_values("frac_features")
            del_auc = sub_s.loc[m_key, "del_auc_norm"] if m_key in sub_s.index else np.nan
            lbl = f"{m_lbl} (Del-AUC={del_auc:.3f})"
            ax.plot(
                mc["frac_features"] * 100.0,
                mc["mean_p_attack_del"],
                color=col, linestyle=ls, marker=mk, markersize=4.2, linewidth=lw, label=lbl,
            )
        ax.set_title(ds_title, fontweight="bold")
        ax.set_xlim(-2, 102)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)

    for ax in axes[1, :]:
        ax.set_xlabel("Top-$k$ Features Masked to Benign Training Median (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean Predicted $p_{\\mathrm{attack}}$ (lower = more faithful)")

    fig.suptitle(
        "Deletion Faithfulness Curves Across Four Benchmarks ($n = 500$ Flagged Attack Flows Each; Lower Del-AUC Is Better)",
        fontsize=11.0, fontweight="bold", y=1.045
    )

    for ext in ("pdf", "svg", "png"):
        out_p = os.path.join(OUT_FIG, f"Figure_6_SHAP_Deletion_Faithfulness_Vector.{ext}")
        fig.savefig(out_p, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("✓ Generated cleaned Figure 6 vector redraw (PDF/SVG/PNG)")


def build_testbed_topology():
    """Item 8a: Clean vector Testbed Topology Diagram aligned strictly with manuscript."""
    fig, ax = plt.subplots(figsize=(14.8, 6.9))
    ax.set_xlim(0, 14.8)
    ax.set_ylim(0, 6.9)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#334155", title_fc="#1E293B", lw=1.4, fontsize=7.5, title_fs=8.3):
        rect = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(rect)
        hdr_h = 0.36
        hdr = FancyBboxPatch(
            (x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=title_fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
                color="white", fontweight="bold", fontsize=title_fs, zorder=4)
        ax.text(x + w / 2, y + (h - hdr_h) / 2, body, ha="center", va="center",
                color="#0F172A", fontsize=fontsize, linespacing=1.34, zorder=4)

    def arrow(x1, y1, x2, y2, label="", col="#334155", ls="-", rad=0.0, lshift=(0, 0.16)):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            color=col, linestyle=ls, linewidth=1.5, zorder=5
        )
        ax.add_patch(arr)
        if label:
            mx, my = (x1 + x2) / 2 + lshift[0], (y1 + y2) / 2 + lshift[1]
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.2, color=col,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#E2E8F0", alpha=0.95), zorder=6)

    # Outer zone shading: Private Lab WLAN
    lan_zone = FancyBboxPatch(
        (0.15, 0.25), 10.60, 6.15, boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#F1F5F9", edgecolor="#94A3B8", linestyle="--", linewidth=1.3, zorder=0
    )
    ax.add_patch(lan_zone)
    ax.text(0.35, 6.18, "Private Laboratory WLAN (192.168.1.0/24, Owner-Authorized Testbed)",
            fontsize=9.2, fontweight="bold", color="#334155")

    # Left column: Traffic sources
    box(0.35, 3.65, 3.00, 2.15, "Attacker / Inbound Peer Host",
        "Linux Peer (192.168.1.191)\n• Web Slow Probes & Nikto\n• Nmap SYN & Service Scans\n• SSH / POP3 Brute Force & SYN Flood\n• Also sourced Benign_Inbound control",
        fc="#FEF2F2", ec="#DC2626", title_fc="#B91C1C")

    box(0.35, 0.90, 3.00, 2.00, "Benign LAN Peers & WAN Traffic",
        "Other LAN hosts + gateway (.1.1)\n• Overnight idle (8 h, 587 windows)\n• Daytime browsing (3.5 h, 626 windows)\n• Routine mDNS / SSDP / DHCP / DNS",
        fc="#ECFDF5", ec="#059669", title_fc="#047857")

    # Wi-Fi AP / Router hub
    box(3.98, 2.55, 1.56, 1.75, "SOHO Wi-Fi AP",
        "192.168.1.1\n802.11 WLAN\nPrivate LAN\n(No Mirror Port)",
        fc="#EFF6FF", ec="#2563EB", title_fc="#1D4ED8")

    # Defender Host container
    def_zone = FancyBboxPatch(
        (6.15, 0.45), 4.40, 5.45, boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#FFFFFF", edgecolor="#0F172A", linewidth=1.7, zorder=1
    )
    ax.add_patch(def_zone)
    ax.text(8.35, 5.68, "Defender Host (192.168.1.169, Ubuntu 24.04)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.text(8.35, 5.42, "Intel Core i3-1215U (6C/8T) | 7.4 GiB RAM | CPU-only | wlp0s20f3",
            ha="center", va="center", fontsize=7.2, color="#475569")

    # Inside Defender Host: Capture + Dual Pipelines
    box(6.35, 4.22, 4.00, 0.94, "Unprivileged Packet Capture (dumpcap)",
        "20 s PCAP segments (loopback and control ports excluded)\nLocal services: HTTP :80, SSH :22, POP3 :110",
        fc="#FEFCE8", ec="#CA8A04", title_fc="#A16207", fontsize=7.2, title_fs=8.1)

    box(6.35, 2.42, 1.90, 1.42, "Role 1 & Role 2",
        "python-cicflowmeter\nXGBoost (51 feat.)\nFrozen $\\tau=0.008269$\nExact TreeSHAP",
        fc="#EFF6FF", ec="#2563EB", title_fc="#1E40AF", fontsize=7.2, title_fs=8.0)

    box(8.45, 2.42, 1.90, 1.42, "Suricata + Guard",
        "Suricata 7.0.3 (-k none)\n5-SID suppression\nThreat-Only Filter\n4-Rule Burst Guard",
        fc="#FFF7ED", ec="#EA580C", title_fc="#C2410C", fontsize=7.2, title_fs=8.0)

    box(6.35, 0.65, 4.00, 1.40, "Window Engine & Gated Fusion (20 s windows)",
        "3% attack-flow rule | Role1-gated & Threat-Suricata gating\nStructured window summary (no raw Layer 7 strings)\nRole 3 on local CPU (mean 32.3 s) or remote GPU",
        fc="#F5F3FF", ec="#7C3AED", title_fc="#5B21B6", fontsize=7.0, title_fs=7.9)

    # Right column: Remote GPU & Offline Cloud
    box(11.75, 3.65, 2.90, 2.25, "Remote GPU Ollama Endpoint",
        "HTTPS via Cloudflare Tunnel\n• qwen2.5:1.5b (mean 1.42 s)\n• qwen2.5:7b (mean 3.30 s)\n• Q4_K_M, JSON output, T = 0.1\n• Receives structured\nwindow summaries only",
        fc="#FAF5FF", ec="#9333EA", title_fc="#7E22CE", fontsize=7.2, title_fs=8.0)

    box(11.75, 0.65, 2.90, 2.20, "Offline Training & Replay Node",
        "Google Colab (Tesla T4, 15 GiB)\nIntel Xeon 8 vCPU | 51 GiB RAM\n• Official NSL-KDD & UNSW-NB15\n• CICIDS2017 Chrono & LODO\n• Four-day replay (60 s windows)\n• Frozen model -> Defender",
        fc="#F0FDF4", ec="#16A34A", title_fc="#15803D", fontsize=7.2, title_fs=8.0)

    # Arrows
    arrow(3.38, 4.65, 3.95, 3.70, "Attack &\ninbound", col="#DC2626", lshift=(-0.03, 0.36))
    arrow(3.38, 1.90, 3.95, 3.05, "Benign\nflows", col="#059669", lshift=(-0.03, -0.34))
    arrow(5.58, 3.55, 6.13, 4.60, "Wi-Fi\nframes", col="#2563EB", lshift=(-0.02, 0.30))

    arrow(7.30, 4.18, 7.30, 3.88, "", col="#334155")
    arrow(9.40, 4.18, 9.40, 3.88, "", col="#334155")
    arrow(7.30, 2.38, 7.30, 2.09, "", col="#1E40AF")
    arrow(9.40, 2.38, 9.40, 2.09, "", col="#C2410C")

    arrow(10.58, 1.65, 11.71, 4.60, "Structured\nsummaries", col="#7C3AED", rad=-0.08, lshift=(-0.04, 0.42))
    arrow(11.71, 4.18, 10.58, 1.25, "Role 3 verdict\n& triage", col="#9333EA", ls="--", rad=-0.08, lshift=(0.06, -0.45))
    arrow(11.71, 1.00, 10.58, 1.00, "Frozen\nmodel", col="#15803D", ls="--", lshift=(0.0, -0.32))

    ax.set_title("Experimental Testbed Topology and Dual-Pipeline Telemetry Flow", fontsize=12.0, fontweight="bold", pad=8)

    for ext in ("pdf", "svg", "png"):
        out_p = os.path.join(OUT_FIG, f"Figure_B_Testbed_Topology.{ext}")
        fig.savefig(out_p, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("✓ Generated cleaned Testbed Topology diagram (PDF/SVG/PNG)")


def build_live_pattack_timeline():
    """
    Item 8b: Dec 9 three-replicate attack suite (52 clean attack + 61 benign 20 s windows).

    Top panel: p_attack. If results/item8_dec9_per_window_pattack.csv exists (written by
    linux_testbed_scripts/09_export_live_window_scores.py on the host that holds the capture),
    true per-window values are drawn for attack and benign windows. Otherwise only the stored
    PHASE-level median and p95 are drawn, as phase-wide bars, and the axis says so. No p_attack
    value is ever drawn for windows that have none.
    Bottom panel: per-window detections, which are stored for every window.
    """
    base = os.path.join(ROOT, "step4_live_optionA", "results", "v2_attacks_20261209_rep3")
    df = pd.read_csv(os.path.join(base, "eval_v2_attacks", "v2_attack_suite_per_window_20s.csv"))
    df["ts"] = pd.to_datetime(df["window_start_utc"], utc=True)
    t0 = df["ts"].iloc[0]
    df["rel_min"] = (df["ts"] - t0).dt.total_seconds() / 60.0
    scored = df[df["win_gt_label"].isin(["attack", "benign"]) & (df["phase"] != "PortScan_Service_rep3")].copy()
    atk, ben = scored[scored["win_gt_label"] == "attack"], scored[scored["win_gt_label"] == "benign"]
    hit = {"ml": scored["v2_r1_ml_primary_w"] == 1, "guard": scored["guard_approachB_w"] == 1,
           "suri": scored["v2_suri_threat_alerts"] > 0}
    # Exact check against Table 10
    assert (len(atk), len(ben)) == (52, 61)
    for k, a, b in (("ml", 23, 0), ("guard", 24, 5), ("suri", 6, 0)):
        assert (int(hit[k][atk.index].sum()), int(hit[k][ben.index].sum())) == (a, b), k

    scored[["window_idx", "window_start_utc", "rel_min", "phase", "attack_type", "gt_family", "win_gt_label",
            "n_flows", "attacker_flows", "v2_r1_ml_primary_w", "guard_approachB_w", "v2_suri_threat_alerts"]].to_csv(
        os.path.join(OUT_RES, "item8_dec9_scored_113_windows.csv"), index=False)

    diag = pd.read_csv(os.path.join(base, "eval_guard_fp_and_pattack_diag", "dos_and_portscan_pattack_diag.csv")).set_index("phase")
    phases = {p["phase"]: p for p in map(json.loads, open(os.path.join(base, "attack_phases.jsonl"), encoding="utf-8"))}
    fam_col = {"Web Attack": "#F59E0B", "PortScan": "#3B82F6", "Brute Force": "#8B5CF6", "DoS": "#EF4444"}
    tau, floor = 0.008269, 5e-6

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12.2, 6.2), sharex=True, constrained_layout=True,
                                  gridspec_kw={"height_ratios": [3.0, 1.35]})
    seen = set()
    for ph in atk["phase"].unique():
        fam = phases[ph]["family"]
        a, b = [(pd.to_datetime(phases[ph][k], utc=True) - t0).total_seconds() / 60.0 for k in ("start_utc", "end_utc")]
        for i, x in enumerate((ax, ax2)):
            x.axvspan(a, b, color=fam_col[fam], alpha=0.18, lw=0, zorder=0,
                      label=f"{fam} phase" if i == 0 and fam not in seen else None)
        seen.add(fam)

    pw_path = os.path.join(OUT_RES, "item8_dec9_per_window_pattack.csv")
    if os.path.exists(pw_path):
        pw = scored.merge(pd.read_csv(pw_path)[["window_idx", "p_attack_p50", "p_attack_max"]],
                          on="window_idx", how="left", validate="one_to_one")
        assert pw["p_attack_max"].notna().all(), "per-window file does not cover all 113 scored windows"
        for lab, col, mk in (("benign", "#64748B", "o"), ("attack", "#1E3A8A", "^")):
            s = pw[pw["win_gt_label"] == lab]
            ax.vlines(s["rel_min"], s["p_attack_p50"].clip(lower=floor), s["p_attack_max"].clip(lower=floor), color=col, lw=1.1, alpha=0.6)
            ax.scatter(s["rel_min"], s["p_attack_max"].clip(lower=floor), color=col, s=18, marker=mk, zorder=4,
                       label=f"{lab.capitalize()} window: maximum (line down to median)")
        ylab, what = "Per-window $p_{\\mathrm{attack}}$ (log)", "Per-Window"
    else:
        first = True
        for ph in atk["phase"].unique():
            r = atk.loc[atk["phase"] == ph, "rel_min"]
            x0, x1 = r.min(), r.max() + 1 / 3
            lo, hi = max(diag.loc[ph, "p_attack_p50"], floor), max(diag.loc[ph, "p_attack_p95"], floor)
            ax.fill_between([x0, x1], lo, hi, color="#1E3A8A", alpha=0.25, lw=0, zorder=2,
                            label="Median to 95th percentile (whole phase)" if first else None)
            ax.hlines(hi, x0, x1, color="#1E3A8A", lw=1.2, ls=":", zorder=3, label="Phase 95th percentile (attacker flows)" if first else None)
            ax.hlines(lo, x0, x1, color="#1E3A8A", lw=2.8, zorder=3, label="Phase median (attacker flows)" if first else None)
            first = False
        ylab, what = "Phase-level $p_{\\mathrm{attack}}$ (log)", "Phase-Level"
    ax.axhline(tau, color="#DC2626", ls="--", lw=1.35, label=f"Frozen threshold $\\tau$ = {tau:.6f}")
    ax.set_yscale("log")
    ax.set_ylim(floor * 0.8, 1.2)
    ax.set_ylabel(ylab)
    ax.set_title(f"Live Attack Suite: {what} $p_{{\\mathrm{{attack}}}}$ and Per-Window Detections", fontweight="bold")
    ax.grid(True, which="major", ls=":", alpha=0.4)

    lanes = [("suri", "Suricata, threat-only (6/52; benign 0/61)", "#059669"),
             ("guard", "Behavioral guard (24/52; benign 5/61)", "#EA580C"),
             ("ml", "Role 1 at frozen threshold (23/52; benign 0/61)", "#DC2626")]
    ax2.scatter(atk["rel_min"], np.full(len(atk), 3), marker="|", s=90, color="#1E3A8A")
    ax2.scatter(ben["rel_min"], np.full(len(ben), 3), marker="|", s=90, color="#94A3B8")
    for y, (k, _, col) in enumerate(lanes):
        a, b = atk[hit[k][atk.index]], ben[hit[k][ben.index]]
        ax2.scatter(a["rel_min"], np.full(len(a), y), marker="s", s=24, color=col)
        ax2.scatter(b["rel_min"], np.full(len(b), y), marker="s", s=24, facecolors="white", edgecolors=col, lw=1.4)
    ax2.set_yticks(range(4))
    ax2.set_yticklabels([n for _, n, _ in lanes] + ["Scored windows (blue attack, gray benign)"], fontsize=7.8)
    ax2.set_ylim(-0.6, 3.6)
    ax2.set_xlim(-1.0, df["rel_min"].max() + 1.5)
    ax2.set_xlabel("Elapsed capture time (min). Hollow squares are false positives on benign windows.")
    ax2.grid(True, axis="x", ls=":", alpha=0.4)
    for x in (ax, ax2):
        x.spines["top"].set_visible(False)
        x.spines["right"].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=7.8, frameon=False)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUT_FIG, f"Figure_B_Live_pAttack_Timeline.{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated live timeline ({what}; Table 10 counts verified)")


if __name__ == "__main__":
    build_figure6_vector()
    build_testbed_topology()
    build_live_pattack_timeline()
