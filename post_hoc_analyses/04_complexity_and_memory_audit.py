"""
Item 4 (Post Hoc / Exploratory):
Measures exact artifact sizes, tree/node/depth parameters (for O(.) complexity),
and peak loaded process RSS memory footprint per role using psutil + actual saved
artifacts. Distinguishes explicitly between:
  - "Measured (psutil subprocess)" for Role 1 XGBoost, Role 1 RF (both the
    chronological 100-tree comparator and the preliminary 450-tree RF cited in
    Section 3.4), Role 2 exact TreeSHAP, and the Behavioral Guard.
  - "Estimate (analytical/vendor)" for Suricata 7.0.3 and Role 3 Ollama Qwen2.5
    1.5B / 7B GGUF weights + KV cache, so no estimate is misrepresented as a live
    host measurement.
"""
import json
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_RES = os.path.join(ROOT, "post_hoc_analyses", "results")
os.makedirs(OUT_RES, exist_ok=True)


def measure_in_subprocess(code: str) -> dict:
    """Measure clean incremental RSS memory delta in an isolated Python subprocess."""
    out = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, text=True)
    return json.loads(out.strip().splitlines()[-1])


def main():
    rows = []

    # 1. Role 1 — Standalone XGBoost (live deployed chronological model: xgb_cicids_chrono.json)
    p_xgb_json = os.path.join(ROOT, "step4_live_optionA", "v2_model", "xgb_cicids_chrono.json")
    p_prep = os.path.join(ROOT, "NIDS_Output_v5_PathA", "experiments", "cicids_chrono_60_15_25", "preprocess_artifacts.pkl")
    r_xgb = measure_in_subprocess(f"""
import json, os, psutil, joblib, numpy as np, xgboost as xgb
proc = psutil.Process(os.getpid())
rss0 = proc.memory_info().rss
prep = joblib.load(r"{p_prep}")
b = xgb.Booster()
b.load_model(r"{p_xgb_json}")
X = np.zeros((1000, len(prep['feature_names'])), dtype=np.float32)
_ = b.predict(xgb.DMatrix(X), iteration_range=(0, 600))
rss1 = proc.memory_info().rss
trees_df = b.trees_to_dataframe()
n_trees = int(trees_df['Tree'].nunique())
n_nodes = int(len(trees_df))
n_leaves = int((trees_df['Feature'] == 'Leaf').sum())
print(json.dumps({{
    'rss_delta_mb': round((rss1 - rss0) / (1024**2), 2),
    'rss_total_mb': round(rss1 / (1024**2), 2),
    'disk_mb': round((os.path.getsize(r"{p_xgb_json}") + os.path.getsize(r"{p_prep}")) / (1024**2), 2),
    'n_trees_total': n_trees,
    'n_rounds': 600,
    'n_classes': len(prep['label_encoder'].classes_),
    'n_features': len(prep['feature_names']),
    'n_nodes': n_nodes,
    'n_leaves': n_leaves,
}}))
""")
    rows.append({
        "role": "Role 1 (Primary: Standalone XGBoost)",
        "artifact": "xgb_cicids_chrono.json + RobustScaler (51 feat, 14 cls)",
        "time_complexity": "O(K * T* * D) per flow; O(B * K * T* * D) per batch",
        "space_complexity": "O(K * T* * 2^D) tree nodes",
        "disk_mb": r_xgb["disk_mb"],
        "loaded_rss_mb": r_xgb["rss_delta_mb"],
        "measurement_type": "Measured (psutil subprocess)",
        "details": f"T*=600 rounds, K={r_xgb['n_classes']} classes, {r_xgb['n_trees_total']} trees, {r_xgb['n_nodes']:,} nodes, {r_xgb['n_leaves']:,} leaves",
    })

    # 2a. Role 1 Comparator — Chronological CICIDS2017 Random Forest (100 trees, Optuna-tuned)
    p_rf100 = os.path.join(ROOT, "NIDS_Output_v5_PathA", "experiments", "cicids_chrono_60_15_25", "random_forest.pkl")
    r_rf100 = measure_in_subprocess(f"""
import json, os, psutil, joblib, numpy as np, warnings
warnings.filterwarnings('ignore')
proc = psutil.Process(os.getpid())
rss0 = proc.memory_info().rss
rf = joblib.load(r"{p_rf100}")
X = np.zeros((1000, rf.n_features_in_), dtype=np.float32)
_ = rf.predict_proba(X)
rss1 = proc.memory_info().rss
depths = [e.tree_.max_depth for e in rf.estimators_]
nodes = sum(int(e.tree_.node_count) for e in rf.estimators_)
print(json.dumps({{
    'rss_delta_mb': round((rss1 - rss0) / (1024**2), 2),
    'disk_mb': round(os.path.getsize(r"{p_rf100}") / (1024**2), 2),
    'n_trees': len(rf.estimators_),
    'max_depth_mean': round(float(np.mean(depths)), 1),
    'max_depth_max': int(np.max(depths)),
    'n_nodes': int(nodes),
}}))
""")
    rows.append({
        "role": "Role 1 Comparator (Chrono RF, 100 trees)",
        "artifact": "Chronological CICIDS2017 RF (100 trees, inference only)",
        "time_complexity": "O(T_rf * D_rf) per flow",
        "space_complexity": "O(T_rf * L_rf) nodes",
        "disk_mb": r_rf100["disk_mb"],
        "loaded_rss_mb": r_rf100["rss_delta_mb"],
        "measurement_type": "Measured (psutil subprocess)",
        "details": f"T_rf={r_rf100['n_trees']} trees, mean depth={r_rf100['max_depth_mean']} (max {r_rf100['max_depth_max']}), {r_rf100['n_nodes']:,} nodes",
    })

    # 2b. Role 1 Preliminary Live RF (450 trees — the model referenced in Section 3.4 for TreeSHAP overhead)
    p_rf450 = os.path.join(ROOT, "colab_file", "models", "CICIDS2017", "random_forest_fixed.pkl")
    r_rf450 = measure_in_subprocess(f"""
import json, os, psutil, joblib, numpy as np, warnings
warnings.filterwarnings('ignore')
proc = psutil.Process(os.getpid())
rss0 = proc.memory_info().rss
rf = joblib.load(r"{p_rf450}")
X = np.zeros((1000, rf.n_features_in_), dtype=np.float32)
_ = rf.predict_proba(X)
rss1 = proc.memory_info().rss
depths = [e.tree_.max_depth for e in rf.estimators_]
nodes = sum(int(e.tree_.node_count) for e in rf.estimators_)
print(json.dumps({{
    'rss_delta_mb': round((rss1 - rss0) / (1024**2), 2),
    'disk_mb': round(os.path.getsize(r"{p_rf450}") / (1024**2), 2),
    'n_trees': len(rf.estimators_),
    'max_depth_mean': round(float(np.mean(depths)), 1),
    'max_depth_max': int(np.max(depths)),
    'n_nodes': int(nodes),
}}))
""")
    rows.append({
        "role": "Role 1 Preliminary Live RF (450 trees, Sec. 3.4)",
        "artifact": "Preliminary CICIDS2017 RF (450 trees, inference only; +~390 MB if wrapped in TreeSHAP)",
        "time_complexity": "O(T_rf * D_rf) per flow",
        "space_complexity": "O(T_rf * L_rf) nodes",
        "disk_mb": r_rf450["disk_mb"],
        "loaded_rss_mb": r_rf450["rss_delta_mb"],
        "measurement_type": "Measured (psutil subprocess)",
        "details": f"T_rf={r_rf450['n_trees']} trees, mean depth={r_rf450['max_depth_mean']} (max {r_rf450['max_depth_max']}), {r_rf450['n_nodes']:,} nodes",
    })

    # 3. Role 2 — Exact Per-Flow TreeSHAP (on XGBoost)
    r_shap = measure_in_subprocess(f"""
import json, os, psutil, joblib, numpy as np, xgboost as xgb
proc = psutil.Process(os.getpid())
prep = joblib.load(r"{p_prep}")
b = xgb.Booster()
b.load_model(r"{p_xgb_json}")
X = np.zeros((10, len(prep['feature_names'])), dtype=np.float32)
_ = b.predict(xgb.DMatrix(X), iteration_range=(0, 600))
rss0 = proc.memory_info().rss
contribs = b.predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, 600))
rss1 = proc.memory_info().rss
print(json.dumps({{
    'rss_delta_mb': round(max(0.0, (rss1 - rss0) / (1024**2)), 2),
    'contribs_shape': list(contribs.shape),
}}))
""")
    rows.append({
        "role": "Role 2 (Exact Per-Flow TreeSHAP)",
        "artifact": "XGBoost native pred_contribs (prefix [0, T*])",
        "time_complexity": "O(K * T* * L * D^2) per explained flow (flagged flows only)",
        "space_complexity": "O(B_flag * K * p + D^2) working buffer",
        "disk_mb": 0.0,
        "loaded_rss_mb": r_shap["rss_delta_mb"],
        "measurement_type": "Measured (psutil subprocess)",
        "details": f"Zero extra model weights on disk; incremental RSS {r_shap['rss_delta_mb']} MB for batch=10 ({r_shap['contribs_shape']})",
    })

    # 4. Behavioral Guard (StatefulBehavioralDetector) — measure directly in psutil subprocess
    p_guard = os.path.join(ROOT, "realtime_file", "src", "live", "behavioral_guard.py")
    guard_mb = round(os.path.getsize(p_guard) / (1024.0**2), 4) if os.path.exists(p_guard) else 0.0
    r_guard = measure_in_subprocess("""
import json, os, sys, psutil
sys.path.insert(0, os.path.abspath("realtime_file"))
from src.live.behavioral_guard import StatefulBehavioralDetector
proc = psutil.Process(os.getpid())
rss0 = proc.memory_info().rss
det = StatefulBehavioralDetector()
for i in range(10000):
    det.observe(
        src_ip=f"192.168.1.{10 + (i % 50)}",
        dst_ip="192.168.1.169",
        dst_port=1000 + (i % 500),
        protocol=6,
        ts_s=1000.0 + (i * 0.002),
        syn=1,
        ack=0,
    )
rss1 = proc.memory_info().rss
print(json.dumps({"rss_delta_mb": round(max(0.0, (rss1 - rss0) / (1024**2)), 2)}))
""")
    rows.append({
        "role": "Behavioral Guard (4-Rule Burst Heuristic)",
        "artifact": "Sliding 15 s / 30 s per-source deques (10,000 synthetic flows)",
        "time_complexity": "O(1) amortized per flow",
        "space_complexity": "O(M_active) active flows in 30 s window",
        "disk_mb": guard_mb,
        "loaded_rss_mb": r_guard["rss_delta_mb"],
        "measurement_type": "Measured (psutil subprocess)",
        "details": f"Pure Python sliding-window counters; {r_guard['rss_delta_mb']} MB incremental RSS at 10,000 flows/20 s",
    })

    # 5. Suricata 7.0.3 (Signature Engine — explicitly labeled analytical/literature estimate)
    rows.append({
        "role": "Signature Sensor (Suricata 7.0.3, -k none)",
        "artifact": "44,596 ET Open rules live (53,677 in the updated-ruleset replay)",
        "time_complexity": "O(B_pkt) multi-pattern scan per packet + O(1) flow-table hash",
        "space_complexity": "O(R_states + F_live * S_stream)",
        "disk_mb": 42.0,
        "loaded_rss_mb": 480.0,
        "measurement_type": "Estimate (typical RSS; not psutil-profiled on live host)",
        "details": "Rule-engine DFA + stream tables (~350-550 MB typical RSS for ~45k-54k ET Open rules)",
    })

    # 6. Role 3 — Quantized LLM (Qwen2.5 1.5B & 7B Q4_K_M — exact GGUF disk sizes from digests; RAM/VRAM analytical estimate)
    rows.append({
        "role": "Role 3 (LLM Triage: qwen2.5:1.5b Q4_K_M)",
        "artifact": "Ollama GGUF Q4_K_M (1.54B params, 28 layers, d=1536)",
        "time_complexity": "Prefill O(L_lay*(S*d^2 + S^2*d)); Decode O(N_gen*L_lay*(d^2 + (S+N_gen)*d))",
        "space_complexity": "O(W_q4 + c * L_lay * (S+N_gen) * d_kv)",
        "disk_mb": 940.4,
        "loaded_rss_mb": 1450.0,
        "measurement_type": "Disk exact from digest (986,061,892 B); RAM/VRAM analytical estimate",
        "details": "GGUF Q4_K_M 940 MiB (0.99 GB) on disk; ~1.4-1.6 GB estimated RAM/VRAM at ctx=4096 (c=1)",
    })
    rows.append({
        "role": "Role 3 (LLM Comparator: qwen2.5:7b Q4_K_M)",
        "artifact": "Ollama GGUF Q4_K_M (7.62B params, 28 layers, d=3584)",
        "time_complexity": "Same asymptotic form (d=3584)",
        "space_complexity": "O(W_q4 + c * L_lay * (S+N_gen) * d_kv)",
        "disk_mb": 4466.1,
        "loaded_rss_mb": 5500.0,
        "measurement_type": "Disk exact from digest (4,683,087,332 B); VRAM analytical estimate",
        "details": "GGUF Q4_K_M 4.47 GiB (4.68 GB) on disk; ~5.4-5.8 GB estimated VRAM (GPU required)",
    })

    df_comp = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_RES, "item4_complexity_and_memory.csv")
    df_comp.to_csv(out_csv, index=False)

    with open(os.path.join(OUT_RES, "item4_measured_artifacts.json"), "w", encoding="utf-8") as fh:
        json.dump({"xgb": r_xgb, "rf_chrono_100": r_rf100, "rf_prelim_450": r_rf450, "shap": r_shap, "guard": r_guard}, fh, indent=2)

    print("=== Item 4: Complexity & Memory Footprint (Measured vs. Estimate) ===")
    for _, r in df_comp.iterrows():
        print(f"  {r['role']:<48} | Disk={r['disk_mb']:>7.2f} MB | RSS={r['loaded_rss_mb']:>7.1f} MB | [{r['measurement_type']}]")
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
