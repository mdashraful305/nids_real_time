"""Replacement Table S19 rows, new Table S24 and replacement Figure S4, with tuned baselines.
Writes only inside this folder."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "results"); F = os.path.join(H, "figures"); os.makedirs(F, exist_ok=True)
new = pd.read_csv(os.path.join(R, "full", "tuned_baselines_raw.csv"))
old = pd.read_csv(os.path.join(H, "..", "results", "item1_item2_combined_table2_summary.csv")).set_index(["exp_id", "model"])
EXPS = [("nslkdd_official_5class_smote", "NSL-KDD\n5 classes"), ("nslkdd_official_native_all23_smote", "NSL-KDD\n23 classes"),
        ("unsw_official_all10_no_smote", "UNSW-NB15\n10 classes"), ("cicids_chrono_60_15_25", "CICIDS2017\nchronological, one seed")]
COLS = ["acc_all_%", "mf1_all_%", "mf1_seen_%", "bin_f1_%", "pr_auc_%"]
BASE = ["LightGBM", "CatBoost", "MLP", "Isolation Forest"]
# CICIDS2017 primary-run values as printed in Table 2 (macro-F1, PR-AUC)
PRIM = {"XGBoost": (68.30, 99.44), "Random Forest": (59.64, 98.11), "Hybrid (Val-F1)": (59.92, 99.02)}

def cell(g, c):
    a, s = g[c].mean(), g[c].std()
    return "n/a" if pd.isna(a) else f"{a:.2f}" + ("" if pd.isna(s) else f" $\\pm$ {s:.2f}")
out = []
for e, l in EXPS:
    rows = []
    for b in BASE:
        g = new[(new.exp_id == e) & (new.model == b)]
        nm = "Isolation Forest (binary)$^{\\dagger}$" if b.startswith("Iso") else b
        rows.append(f"& {nm} & {len(g)} & " + " & ".join(cell(g, c) for c in COLS) + r" \\")
    out.append("\n".join(rows))
json.dump(out, open(os.path.join(R, "S19_rows.json"), "w"), indent=1)

esc = lambda s: s.replace("_", r"\_")
sh = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)
def num(v):
    s = sh(v)
    if "e-" in s: m, x = s.split("e-"); return f"${m} \\times 10^{{-{int(x)}}}$"
    return s
HEAD = r"\textbf{Dataset} & \textbf{Model} & \textbf{Selected values} \\"
L = [r"\clearpage", r"\begingroup", r"\footnotesize", r"\setlength{\LTcapwidth}{\linewidth}",
     r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.16\linewidth}>{\raggedright\arraybackslash}p{0.16\linewidth}>{\raggedright\arraybackslash}p{0.60\linewidth}@{}}",
     r"\caption*{\textbf{Supporting Table S24.} Hyperparameters selected for the four added baselines (Optuna, 30 trials per model and dataset, seed 42).}\\",
     r"\toprule", HEAD, r"\midrule", r"\endfirsthead",
     r"\multicolumn{3}{@{}l}{\emph{Supporting Table S24 (continued)}} \\", r"\toprule", HEAD, r"\midrule", r"\endhead",
     r"\bottomrule", r"\endfoot"]
for i, (e, l) in enumerate(EXPS):
    if i: L.append(r"\midrule")
    for k, b in enumerate(BASE):
        p = json.load(open(os.path.join(R, "full", f"best_{e}_{b.replace(' ', '_')}.json")))["best_params"]
        ds = ["NSL-KDD (5-class)", "NSL-KDD (23-class)", "UNSW-NB15", "CICIDS2017"][i] if k == 0 else ""
        L.append(f"{ds} & {b} & " + ", ".join(f"{esc(n)} = {num(v)}" for n, v in p.items()) + r" \\")
L += [r"\end{longtable}",
      r"\noindent\emph{Note: Search ranges. LightGBM: n\_estimators 300 to 1,000, learning\_rate 0.01 to 0.2, num\_leaves 15 to 255, min\_child\_weight 1 to 10, min\_child\_samples 5 to 100, subsample and colsample\_bytree 0.6 to 1, reg\_alpha 0 to 1, reg\_lambda 0 to 2. CatBoost: iterations 300 to 1,000, learning\_rate 0.01 to 0.2, depth 4 to 10, l2\_leaf\_reg 1 to 10, random\_strength 0 to 2, bagging\_temperature 0 to 1. MLP: hidden1 64, 128 or 256, hidden2 32, 64 or 128, learning\_rate $10^{-4}$ to $10^{-2}$, weight\_decay $10^{-6}$ to $10^{-2}$, dropout 0 to 0.4, batch\_size 256, 512 or 1,024. Isolation Forest: n\_estimators 100 to 500, max\_samples 256 to 8,192, max\_features 0.5 to 1. The estimator and iteration counts are upper limits for LightGBM and CatBoost, because early stopping on validation loss was used.}\par", r"\endgroup"]
open(os.path.join(R, "table_S24_settings.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")

M = [("XGBoost", "#1F4E79"), ("LightGBM", "#2563EB"), ("CatBoost", "#7C3AED"), ("Random Forest", "#0F8B78"),
     ("Hybrid (Val-F1)", "#D9820B"), ("MLP", "#DB2777"), ("Isolation Forest", "#64748B")]
plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
for ax, col, ms, yl, t, pi in ((axs[0], "mf1_all_%", M[:6], "All-class macro-F1 (%)", "(a) Macro-F1, six supervised models", 0),
                               (axs[1], "pr_auc_%", M, "Binary PR-AUC (%)", "(b) Binary PR-AUC, seven models", 1)):
    w = .8 / len(ms)
    for i, (m, c) in enumerate(ms):
        v = []
        for e, _ in EXPS:
            if m in BASE: g = new[(new.exp_id == e) & (new.model == m)][col]; v.append((g.mean(), g.std()))
            elif e.startswith("cicids"): v.append((PRIM[m][pi], np.nan))
            else: v.append((old.loc[(e, m), col + "_mean"], old.loc[(e, m), col + "_sd"]))
        ax.bar(np.arange(4) + (i - (len(ms) - 1) / 2) * w, [a for a, _ in v], w * .92, color=c, yerr=[s for _, s in v],
               capsize=2, error_kw={"elinewidth": 1, "ecolor": "#111"}, label=m)
    ax.set_xticks(range(4), [l for _, l in EXPS]); ax.set_ylabel(yl); ax.set_title(t, loc="left")
    ax.grid(axis="y", ls=":", alpha=.4); ax.set_axisbelow(True)
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncol=7, frameon=False)
for x in ("pdf", "svg", "png"): fig.savefig(os.path.join(F, "S4." + x), dpi=200)
