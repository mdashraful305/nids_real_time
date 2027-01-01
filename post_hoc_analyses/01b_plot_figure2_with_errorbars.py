"""
Items 1 & 2 Figure Updater (Post Hoc / Exploratory):
Regenerates Figure 2 with 5-seed Mean ± SD error bars on Official NSL-KDD
(5-Class, SMOTE) and Official UNSW-NB15 (10-Class, no SMOTE), plus a companion
panel comparing all 7 models (XGBoost, Random Forest, Hybrid, LightGBM, CatBoost,
Small MLP, and Isolation Forest [Binary PR-AUC]).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_RES = os.path.join(ROOT, "post_hoc_analyses", "results")
OUT_FIG = os.path.join(ROOT, "post_hoc_analyses", "figures")
os.makedirs(OUT_FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    p_comb = os.path.join(OUT_RES, "item1_item2_combined_table2_summary.csv")
    p_s2 = os.path.join(ROOT, "NIDS_Output_v5_PathA", "step2_reports", "step2_master_results.csv")
    df_c = pd.read_csv(p_comb)
    df_s2 = pd.read_csv(p_s2)

    # ── Figure 2 (Updated Core Panel with 5-Seed Error Bars on Official Splits) ──
    # Datasets matching original Figure 2:
    #   1. CICIDS2017 (Chronological 60/15/25) — seed 42 from step2_master_results.csv
    #   2. NSL-KDD (Official 5-Class, SMOTE) — 5-seed mean ± SD from item1_item2_combined
    #   3. UNSW-NB15 (Official 10-Class) — 5-seed mean ± SD from item1_item2_combined
    core_models = [
        ("XGBoost", "xgboost", "#1F4E79"),
        ("Random Forest", "random_forest", "#0F8B78"),
        ("Hybrid (Val-F1)", "hybrid", "#D9820B"),
    ]
    groups = [
        ("CICIDS2017\n(Chronological 60/15/25,\nseed 42)", "cicids_chrono_60_15_25", False),
        ("NSL-KDD\n(Official 5-Class, SMOTE,\n5 seeds: 42–46)", "nslkdd_official_5class_smote", True),
        ("UNSW-NB15\n(Official 10-Class,\n5 seeds: 42–46)", "unsw_official_all10_no_smote", True),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)
    x = np.arange(len(groups))
    w = 0.24

    for m_idx, (m_label, s2_key, col) in enumerate(core_models):
        mf1_means, mf1_sds, pr_means, pr_sds = [], [], [], []
        for _, eid, has_5s in groups:
            if has_5s:
                row = df_c[(df_c["exp_id"] == eid) & (df_c["model"] == m_label)].iloc[0]
                mf1_means.append(float(row["mf1_all_%_mean"]))
                mf1_sds.append(float(row["mf1_all_%_sd"]) if pd.notna(row["mf1_all_%_sd"]) else 0.0)
                pr_means.append(float(row["pr_auc_%_mean"]))
                pr_sds.append(float(row["pr_auc_%_sd"]) if pd.notna(row["pr_auc_%_sd"]) else 0.0)
            else:
                row = df_s2[(df_s2["exp_id"] == eid) & (df_s2["model"] == s2_key)].iloc[0]
                mf1_means.append(float(row["mf1_all_%"]))
                mf1_sds.append(0.0)
                pr_means.append(float(row["pr_auc_%"]))
                pr_sds.append(0.0)

        xpos = x + (m_idx - 1) * w
        bars = ax.bar(
            xpos, mf1_means, width=w, color=col, alpha=0.95,
            yerr=[sd if sd > 0 else np.nan for sd in mf1_sds],
            capsize=4, error_kw={"elinewidth": 1.3, "ecolor": "#111111"},
            label=f"{m_label} (Macro-F1)"
        )
        # Diamonds for Binary PR-AUC (+ error bars where 5-seed)
        ax.errorbar(
            xpos, pr_means,
            yerr=[sd if sd > 0 else np.nan for sd in pr_sds],
            fmt="D", color=col, markersize=6.5, ecolor="#111111", capsize=3, elinewidth=1.0,
            linestyle="none", label="Binary PR-AUC (diamonds)" if m_idx == 0 else None, zorder=5
        )
        for bx, mu, sd in zip(xpos, mf1_means, mf1_sds):
            lbl = f"{mu:.1f}±{sd:.1f}" if sd > 0 else f"{mu:.1f}"
            ax.text(bx, mu + sd + 1.6, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    # Top PR-AUC summary annotations per group (XGBoost value)
    for g_idx, (_, eid, has_5s) in enumerate(groups):
        if has_5s:
            r = df_c[(df_c["exp_id"] == eid) & (df_c["model"] == "XGBoost")].iloc[0]
            txt = f"XGBoost PR-AUC: {r['pr_auc_%_mean']:.2f}±{r['pr_auc_%_sd']:.2f}%"
        else:
            r = df_s2[(df_s2["exp_id"] == eid) & (df_s2["model"] == "xgboost")].iloc[0]
            txt = f"XGBoost PR-AUC: {r['pr_auc_%']:.2f}%"
        ax.text(g_idx, 103.0, txt, ha="center", va="bottom", fontsize=8.3, style="italic", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9.0)
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95)
    ax.set_title("All-Class Macro-F1 (Bars) and Binary PR-AUC (Diamonds) With 5-Seed Error Bars (±1 SD)", fontweight="bold", pad=8)

    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUT_FIG, f"Figure_2_Updated_5Seed_ErrorBars.{ext}"),
                    dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    # ── Companion Figure: All 7 Models Baseline Comparison (Item 2) ──
    all_models = [
        ("XGBoost", "#1F4E79"),
        ("LightGBM", "#2563EB"),
        ("CatBoost", "#7C3AED"),
        ("Random Forest", "#0F8B78"),
        ("Hybrid (Val-F1)", "#D9820B"),
        ("Small MLP (128-64)", "#DB2777"),
        ("Isolation Forest (binary)", "#64748B"),
    ]
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), constrained_layout=True)

    reg_list = [
        ("NSL-KDD Official\n(5-Class, 5 seeds)", "nslkdd_official_5class_smote", True),
        ("UNSW-NB15 Official\n(10-Class, 5 seeds)", "unsw_official_all10_no_smote", True),
        ("CICIDS2017 Chrono (60/15/25,\nseed 42; added baselines use\ndifferent preprocessing)", "cicids_chrono_60_15_25", False),
    ]
    x2 = np.arange(len(reg_list))

    # Panel (a): All-Class Macro-F1 (6 supervised models)
    sup_models = all_models[:6]
    bw = 0.13
    for i, (mlbl, col) in enumerate(sup_models):
        mus, sds = [], []
        for _, eid, has_5s in reg_list:
            sub = df_c[(df_c["exp_id"] == eid) & (df_c["model"] == mlbl)]
            if len(sub):
                r = sub.iloc[0]
                mus.append(float(r["mf1_all_%_mean"]))
                sds.append(float(r["mf1_all_%_sd"]) if pd.notna(r["mf1_all_%_sd"]) else 0.0)
            else:
                # Fallback to step2_master_results for CICIDS core models
                kmap = {"XGBoost": "xgboost", "Random Forest": "random_forest", "Hybrid (Val-F1)": "hybrid"}
                r = df_s2[(df_s2["exp_id"] == eid) & (df_s2["model"] == kmap[mlbl])].iloc[0]
                mus.append(float(r["mf1_all_%"]))
                sds.append(0.0)
        xp = x2 + (i - 2.5) * bw
        ax1.bar(xp, mus, width=bw, color=col, alpha=0.92,
                yerr=[s if s > 0 else np.nan for s in sds], capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": "#111"}, label=mlbl)

    ax1.set_xticks(x2)
    ax1.set_xticklabels([r[0] for r in reg_list])
    ax1.set_ylabel("All-Class Macro-F1 (%)")
    ax1.set_ylim(0, 78)
    ax1.set_title("(a) Multiclass Macro-F1 Across 6 Supervised Models", fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel (b): Binary PR-AUC (all 7 models including unsupervised Isolation Forest)
    bw7 = 0.115
    for i, (mlbl, col) in enumerate(all_models):
        mus, sds = [], []
        for _, eid, has_5s in reg_list:
            sub = df_c[(df_c["exp_id"] == eid) & (df_c["model"] == mlbl)]
            if len(sub):
                r = sub.iloc[0]
                mus.append(float(r["pr_auc_%_mean"]))
                sds.append(float(r["pr_auc_%_sd"]) if pd.notna(r["pr_auc_%_sd"]) else 0.0)
            else:
                kmap = {"XGBoost": "xgboost", "Random Forest": "random_forest", "Hybrid (Val-F1)": "hybrid"}
                r = df_s2[(df_s2["exp_id"] == eid) & (df_s2["model"] == kmap[mlbl])].iloc[0]
                mus.append(float(r["pr_auc_%"]))
                sds.append(0.0)
        xp = x2 + (i - 3.0) * bw7
        ax2.bar(xp, mus, width=bw7, color=col, alpha=0.92,
                yerr=[s if s > 0 else np.nan for s in sds], capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": "#111"}, label=mlbl)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([r[0] for r in reg_list])
    ax2.set_ylabel("Binary PR-AUC (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) Binary PR-AUC Across All 7 Models (Incl. Isolation Forest)", fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    handles, labels = ax2.get_legend_handles_labels()
    fig2.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09),
                ncol=4, frameon=True, framealpha=0.95, fontsize=8.2)

    for ext in ("pdf", "svg", "png"):
        fig2.savefig(os.path.join(OUT_FIG, f"Figure_B_Extra_Baselines_Comparison.{ext}"),
                     dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig2)
    print("✓ Generated Figure 2 (5-seed error bars) and Extra Baselines Comparison figures!")


if __name__ == "__main__":
    main()
