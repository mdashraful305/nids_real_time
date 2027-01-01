"""Shared loader for the post hoc live scripts: verified frozen model, flows and p_attack."""
import importlib.util
import json
import os

import numpy as np
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
STEP4 = os.path.join(REPO, "step4_live_optionA")
LOCKED = os.path.join(STEP4, "results", "benign_20261208_full8h", "eval_v1_vs_v2", "locked_v2_config.json")
WINDOW_RULE = 0.03


def load_step4(name):
    spec = importlib.util.spec_from_file_location("step4_" + name[:3], os.path.join(STEP4, name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_frozen():
    """Returns (eval02 module, score function, frozen tau) after verifying the locked model files."""
    m03c = load_step4("03c_eval_portscan_and_inbound_diag.py")
    ev = m03c.eval02
    mdir = os.path.join(STEP4, "v2_model")
    locked = json.load(open(LOCKED, encoding="utf-8"))
    meta = json.load(open(os.path.join(mdir, "v2_model_meta.json"), encoding="utf-8"))
    xgb_path = os.path.join(mdir, meta["xgb_model_json"])
    prompt = open(os.path.join(mdir, meta["role3_prompt_file"]), encoding="utf-8").read().strip()
    m03c._verify_locked(locked, xgb_path, prompt)  # stops if the model or config changed
    center = np.asarray(meta["scaler_center"], np.float32)
    scale = np.asarray(meta["scaler_scale"], np.float32)
    bst = xgb.Booster()
    bst.load_model(xgb_path)

    def score(df):
        X = ev.align_feature_matrix(df, meta["feature_names"], center, min_cov_pct=100.0, tag="frozen")
        pr = bst.predict(xgb.DMatrix(((X - center) / scale).astype(np.float32)),
                         iteration_range=(0, int(meta["best_iteration"]) + 1))
        return np.clip(1.0 - pr[:, int(meta["benign_idx"])], 0.0, 1.0)

    return ev, score, float(locked["primary_threshold_value"])


def score_capture(capture_dir, utc_offset_hours):
    """Returns (eval02 module, flows, p_attack, frozen tau) for a capture folder."""
    ev, score, tau = load_frozen()
    df = ev.load_captured_flows(os.path.join(capture_dir, "cicflow_csv"), utc_offset_hours=utc_offset_hours)
    return ev, df, score(df), tau
