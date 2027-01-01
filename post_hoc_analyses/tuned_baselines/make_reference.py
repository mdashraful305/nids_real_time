"""Collect the saved untuned seed-42 scores and five-seed SDs for the Colab check (read only)."""
import json, os, joblib, pandas as pd
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
d = pd.read_csv(os.path.join(R, "post_hoc_analyses/results/item2_extra_baselines_raw.csv"))
short = {"Small MLP (128-64)": "MLP", "Isolation Forest (binary)": "Isolation Forest"}
u = {}
for (e, m), g in d.groupby(["exp_id", "model"]):
    for c in ("acc_all_%", "mf1_all_%", "bin_f1_%", "pr_auc_%"):
        v = g[g.seed == 42][c].iloc[0]
        if pd.notna(v):
            u.setdefault(e, {}).setdefault(short.get(m, m), {})[c] = {"seed42": float(v), "sd": float(g[c].std(ddof=1)) if len(g) > 1 else 0.0}
a = joblib.load(os.path.join(R, "NIDS_Output_v5_PathA/experiments/cicids_chrono_60_15_25/preprocess_artifacts.pkl"))
json.dump({"untuned": u, "cicids_scaler_center": [float(x) for x in a["scaler"].center_], "cicids_features": list(a["feature_names"])},
          open(os.path.join(os.path.dirname(__file__), "reference.json"), "w", encoding="utf-8"), indent=1)
print("features", len(a["feature_names"]), "tasks", list(u))
