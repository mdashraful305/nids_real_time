"""
Item 2 check (Post Hoc / Exploratory): why is LightGBM's binary PR-AUC low on
23-class NSL-KDD (87.32%, seed 42)?

Refits seed 42 with the settings used in Table 2 and with more conservative ones. Validation
log-loss is reported next to every test score so that no setting is judged on test data only.
Output: results/item2_lightgbm_23class_diagnostic.csv. Table 2 is not changed by this script.
"""
import importlib.util
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("m1", os.path.join(HERE, "01_run_5seed_nslkdd_unsw.py"))
m1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m1)

base = dict(objective="multiclass", n_estimators=500, learning_rate=0.06, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=4, random_state=42, verbosity=-1)

if "--other-splits-only" not in sys.argv:
    tr, va, te, lab = m1.load_raw_nslkdd("native", 42)
    d = m1.prepare_leak_free(tr, va, te, lab, use_smote=True, random_state=42)
    le, y_te = d["le"], d["y_te_raw"]
    ben = [i for i, c in enumerate(le.classes_) if str(c).strip().lower() in m1.BENIGN_STRINGS][0]
    y_bin = np.array([str(v).strip().lower() not in m1.BENIGN_STRINGS for v in y_te]).astype(int)
    print("train", d["X_tr"].shape, "smallest classes after SMOTE", sorted(np.bincount(d["y_tr"]))[:6], flush=True)

    variants = {
        "Table 2 settings": {},
        "31 leaves": {"num_leaves": 31},
        "learning rate 0.03": {"learning_rate": 0.03},
        "min child weight 1": {"min_child_weight": 1.0},
        "min child weight 1, L2 = 5, 31 leaves": {"min_child_weight": 1.0, "reg_lambda": 5.0, "num_leaves": 31},
    }
    rows = []
    for name, ch in variants.items():
        t = time.time()
        m = lgb.LGBMClassifier(**{**base, "num_class": len(le.classes_), **ch})
        m.fit(d["X_tr"], d["y_tr"], eval_set=[(d["X_va"], d["y_va"])], callbacks=[lgb.early_stopping(40, verbose=False)])
        p = m.predict_proba(d["X_te"])
        s = m1.score_proba(p, y_te, le, d["tr_counts"])
        pa = 1 - p[:, ben]
        # Attack flows given almost no attack probability pull PR-AUC down
        miss = float((pa[y_bin == 1] < 1e-6).mean() * 100)
        top = np.sort(pa[y_bin == 0])[-1]
        rows.append({"setting": name, "best_iteration": m.best_iteration_, "val_logloss": round(m.best_score_["valid_0"]["multi_logloss"], 5),
                     "acc_%": round(s["acc_all_%"], 2), "macro_f1_%": round(s["mf1_all_%"], 2), "pr_auc_%": round(s["pr_auc_%"], 2),
                     "binary_f1_%": round(s["bin_f1_%"], 2), "fpr_%": round(s["bin_fpr_%"], 2),
                     "attack_flows_p_below_1e-6_%": round(miss, 2),
                     "benign_flows_p_above_0.999_%": round(float((pa[y_bin == 0] > 0.999).mean() * 100), 3),
                     "seconds": round(time.time() - t, 1)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "item2_lightgbm_23class_diagnostic.csv"), index=False)

# The same two settings on the other official splits (validation loss decides; test scores for reference)
rows = []
for exp, load, smote in (("NSL-KDD 5-class", lambda: m1.load_raw_nslkdd("5class", 42), True),
                         ("UNSW-NB15 10-class", lambda: m1.load_raw_unsw(42), False)):
    d = m1.prepare_leak_free(*load(), use_smote=smote, random_state=42)
    for mcw in (0.001, 1.0):
        m = lgb.LGBMClassifier(**{**base, "num_class": len(d["le"].classes_), "min_child_weight": mcw})
        m.fit(d["X_tr"], d["y_tr"], eval_set=[(d["X_va"], d["y_va"])], callbacks=[lgb.early_stopping(40, verbose=False)])
        s = m1.score_proba(m.predict_proba(d["X_te"]), d["y_te_raw"], d["le"], d["tr_counts"])
        rows.append({"split": exp, "min_child_weight": mcw, "best_iteration": m.best_iteration_,
                     "val_logloss": round(m.best_score_["valid_0"]["multi_logloss"], 5), "macro_f1_%": round(s["mf1_all_%"], 2), "pr_auc_%": round(s["pr_auc_%"], 2)})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "item2_lightgbm_min_child_weight_other_splits.csv"), index=False)
