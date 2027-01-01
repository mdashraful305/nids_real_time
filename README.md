# Tri-Role Machine Learning, Explainable AI, and Local LLM Architecture for Network Intrusion Detection

This repository contains the replication notebooks, evaluation scripts, pre-registration records, locked prompts, SHA-256 provenance manifests, and non-PCAP result artifacts accompanying the research manuscript:

> **A Tri-Role Machine Learning, Explainable AI, and Large Language Model Architecture for Network Intrusion Detection: Multi-Dataset and Real-Time Evaluation**

---

## 1. Overview

Intrusion detectors that score above 99% on closed-world static benchmarks often fail under live network operation, and adding explainable AI (XAI) and local large language models (LLMs) introduces additional failure modes. This repository provides a leak-free offline and pre-registered live evaluation of a tri-role architecture:

- **Role 1 (Detection):** Schema-routed standalone **XGBoost** classifier (benchmarked against Random Forest and a validation-weighted hybrid) with validation-only benign quantile threshold calibration ($\tau_q$).
- **Role 2 (Explanation):** Exact per-flow **TreeSHAP** restricted to the early-stopped boosting prefix (`iteration_range=(0, best_iteration+1)`), evaluated via deletion and perturbation faithfulness.
- **Role 3 (Contextual Triage):** Local **Qwen2.5** (`1.5B` and `7B`, `Q4_K_M` via Ollama `0.40.22`) consuming structured window summaries (zero raw Layer 7 strings) under **Role1-gated fusion** (Role 3 cannot create or cancel a binary alert) and **Role 1 call gating** (invoking Role 3 only on Role 1 positives).
- **Parallel Diagnostic Baseline:** A frozen four-rule stateful behavioral guard evaluated alongside Role 1 (not used as a fusion input).

![Two-Swimlane Leak-Free Tri-Role Architecture](docs/tri_role_architecture.png)

---

## 2. Verified Headline Results

### 2.1. Leak-Free Offline Benchmarks & Calibration (Zero Train-Test Overlap)

| Benchmark / Protocol | Model & Setting | Accuracy (%) | Macro-F1 All (%) | Binary PR-AUC (%) | Primary Artifact |
|---|---|---:|---:|---:|---|
| **NSL-KDD Official** (5-class, 17 unseen test attacks) | XGBoost (SMOTE) | 78.07 | 57.05 | 97.10 | [step2_master_results.csv](NIDS_Output_v5_PathA/step2_reports/step2_master_results.csv) |
| **NSL-KDD Official** (23-class native, 17 unseen) | XGBoost (SMOTE) | 72.29 | 22.34 | 96.71 | [step2_master_results.csv](NIDS_Output_v5_PathA/step2_reports/step2_master_results.csv) |
| **UNSW-NB15 Official** (all 10 classes incl. `Worms`, $n=44$) | XGBoost (no SMOTE) | 76.17 | 52.89 | 98.84 | [step2_master_results.csv](NIDS_Output_v5_PathA/step2_reports/step2_master_results.csv) |
| **CICIDS2017 Chronological** (60/15/25, incl. `Heartbleed` & `Infiltration`) | XGBoost | 99.48 | 68.30 *(78.05 seen)* | 99.44 | [step2_master_results.csv](NIDS_Output_v5_PathA/step2_reports/step2_master_results.csv) |
| **CICIDS2017 4-Day LODO** (3 seeds: 42, 43, 44) | XGBoost `Val@1%` | — | Tue `58.2 ± 8.5`, Wed `87.0 ± 12.5`, Thu `5.7 ± 0.04`, Fri `52.6 ± 5.2` (Bin. F1) | — | [lodo_all4_3seed_summary.csv](NIDS_Output_v5_PathA/step3b_reports/lodo_all4_3seed_summary.csv) |
| **Role 2 Exact TreeSHAP** (`iteration_range=(0, T*+1)`) | 4 datasets ($n=500$ flows each) | — | Max additivity error `≤ 4.2e-5`; Chrono Del-AUC `0.045` vs. `0.084` surrogate / `0.249` random | — | [shap_faithfulness_summary.csv](NIDS_Output_v5_PathA/step3b_reports/shap_faithfulness_summary.csv) |

### 2.2. Four-Day Replay Cleanup, Fusion & Gated Workload ($n = 1,964$ Windows)

- **Suricata Checksum Cleanup:** Disabling checksum validation (`-k none`) with a 5-SID threshold file and pre-committed threat-only filter cut pooled Tuesday–Friday alerts by **99.57%** (`6,887,112` -> `29,408`; `98.70%` of baseline alerts were SID `2200074`). See [v1_vs_v2_suricata_alert_audit.csv](NIDS_Output_v5_PathA/step3b_reports/v1_vs_v2_suricata_alert_audit.csv).
- **Autocorrelation-Aware Fusion (`10-min` moving-block bootstrap, $B=2,000$):** Calibrated Role 1 achieves **65.03% F1** (`14.04%` FPR). `Fusion AND` reduces FPR by `1.95 pp` (`[1.05, 3.01]`) with no significant F1 gain (`+0.77 pp`, `[-0.99, +2.47]`). See [trackb_paired_block_bootstrap.csv](NIDS_Output_v5_PathA/step3b_reports/trackb_paired_block_bootstrap.csv).
- **Role 1 Call Gating:** Reduces actionable SOC workload by **67.4%** (`1,520` -> `496` windows; `25.25%` LLM call rate). See [step3b_gated_soc_workload.csv](NIDS_Output_v5_PathA/step3b_reports/step3b_gated_soc_workload.csv).

### 2.3. Post Hoc Analyses (Exploratory, Not Pre-Registered)

- **Five seeds and tuned baselines (mean macro-F1, seeds 42 to 46):** XGBoost is best on UNSW-NB15 (`52.83%`), but tuned MLP (`60.24%`) and LightGBM (`58.20%`) exceed it on five-class NSL-KDD (`56.98%`). On chronological CICIDS2017 (seed 42) XGBoost has `68.30%` and CatBoost `68.13%`.
- **Live window size:** attack recall is `44.19%`, `44.23%` and `42.86%` with 10, 20 and 60 s windows.
- **Replay stress test:** no packets lost up to 250 Mbps on a virtual link, but flow extraction was the bottleneck. At 10 Mbps over the whole attack capture, results were delayed by up to 81 s.

### 2.4. Pre-Registered Live Wireless LAN Evaluation (`2,461,635` Packets, `0` Drops)

| Capture Regime (UTC) | Packets / Drops | Scored 20 s Windows | Frozen ML (`τ = 0.008269`) | Cleaned Suricata (Threat) | Behavioral Guard |
|---|---:|---:|---:|---:|---:|
| **Overnight Idle** (8 h, 2026-12-08) | 509,518 / 0 | 587 held-out | **0.17%** (`1/587`) | **0.00%** (`0/587`) | 0.00% (`0/587`) |
| **Daytime Active** (3.5 h, Amendment 2, 2026-12-10) | 1,083,911 / 0 | 626 | **0.48%** (`3/626`, `0.86 FP/h`) | **0.00%** (`0/626`) | **16.77%** (`105/626`; `59.72%` 60 s) |
| **Attack Suite** (3 reps, 2026-12-09) | 649,299 / 0 | 52 attack / 61 benign | **44.23%** recall (`23/52`), `0/61` FPR | **11.54%** (`6/52`), `0/61` FPR | 46.15% (`24/52`), `8.20%` (`5/61`) FPR |
| **Supplement: Scans & `Benign_Inbound`** (2026-12-13) | 218,907 / 0 | 26 scan / 14 inbound | `0%` SYN scan; `80%` service scan; **`85.71%` (`12/14`)** inbound FP | `0%` SYN; `80%` service; `0/14` inbound | `100%` SYN; `80%` service; `0/14` inbound |

- **Role 3 Triage, Grounding & Robustness:** `0/52` independent Role 3 detections across all 5 ablation arms; Qwen2.5 `7B` yields `0/61` benign actionable false positives (`95%` block-effective upper bound `23.95%`, `5.9%` if independent), `7/29` (`24.1%`) exact attack type (`0/29` spurious DoS), and `30/30` three-run unanimity (`κ = 1.000` at $T=0.1$). Under indirect prompt-injection stress testing, naive raw Layer 7 forwarding was hijacked in **82.5% to 87.5%** of cases (`33/40` on `1.5B`, `35/40` on `7B`), whereas the structured prompt avoided raw Layer 7 injection by construction (`0/40`).

---

## 3. Repository Layout

```text
.
├── README.md                                                     # Project overview & replication index
├── NIDS_Model_Train_v5_PathA_with_data.ipynb                     # Official/chronological multi-dataset training & evaluation
├── NIDS_Step2b_Calibration_and_Shortcuts_with_data.ipynb         # Validation calibration & shortcut-feature ablation
├── NIDS_Step3_Clean_Suricata_and_TrackB_with_data.ipynb          # Four-day replay cleanup, fusion & Role 3 ablation
├── NIDS_Step3b_Seeds_and_SHAP_Faithfulness_with_data.ipynb       # 3-seed LODO, TreeSHAP faithfulness, block bootstrap & workload
├── NIDS_Step4b_PromptInjection_and_LLM_Stability_with_data.ipynb # Indirect prompt-injection & 3-run LLM stability experiments
├── NIDS_Output_v5_PathA/                                         # Verified offline CSV/JSON reports & per-class metrics
│   ├── experiments/                                              # Per-experiment split counts, per-class reports & summaries
│   ├── step2_reports/                                            # Master benchmark tables, validation weights & provenance
│   ├── step3_reports/                                            # Replay fusion ablation & locked Role 3 prompt
│   └── step3b_reports/                                           # 3-seed LODO, SHAP faithfulness, bootstrap & author-verified audit
├── step4_live_optionA/                                           # Pre-registered live evaluation kit & non-PCAP results
│   ├── PRE_REGISTRATION_STEP4_V2.txt                             # Immutable pre-capture protocol (tagged v2-pre-step4)
│   ├── PRE_REGISTRATION_AMENDMENT_DAYTIME.txt                    # Pre-specified Amendment 1 & Amendment 2 log
│   ├── 01_capture_benign_lan.sh ... 05_replay_updated_suricata.sh# Live capture, evaluation & ruleset-sensitivity scripts
│   ├── v2_model/                                                 # Frozen XGBoost JSON model, scaler & locked prompt
│   └── results/                                                  # Non-PCAP CSV/JSON/JSONL results across all 4 live captures
├── colab_file/                                                   # Legacy offline orchestrators & baseline reference scripts
├── realtime_file/                                                # Deployed dual-pipeline runtime (dpkt, guard, dashboards, SSE)
├── post_hoc_analyses/                                            # Analyses added after the primary results (exploratory)
│   ├── results/, figures/                                        # Saved outputs for Supporting Tables S19-S23 and Figures S3-S7
│   ├── tuned_baselines/                                          # Optuna tuning of the four added baselines (Tables S19, S24)
│   └── linux_testbed_scripts/                                    # Replay stress test and live window-size sweep
├── RESULTS_INDEX.md                                              # Paper table or figure -> file and script
├── DATA.md                                                       # Dataset sources and what is not shared
└── docs/                                                         # Architecture diagram

Older files kept for reference: NIDS_Model_Train_FIXED_v4*.ipynb, README_evaluation.md, evaluate_nids.py
```

---

## 4. Reproducing the Results

1. **Offline Benchmarks, Calibration, Replay & Faithfulness:** Open and inspect (or re-run on Google Colab GPU) the five executed `*_with_data.ipynb` notebooks in sequence. The public datasets must be downloaded from these sources:
   - [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)
   - [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
   - [NSL-KDD](https://www.kaggle.com/datasets/kiranmahesh/nslkdd)
2. **Pre-Registration & Provenance Verification:** Check out tag `v2-pre-step4` (`commit 14b1632`) to inspect the pre-capture frozen scripts and SHA-256 hashes (`locked_v2_config.json`, `PRE_REGISTRATION_STEP4_V2.txt`, and `PRE_REGISTRATION_AMENDMENT_DAYTIME.txt`).
3. **Environment Provenance:** Offline experiments ran on Python `3.13.16`, XGBoost `3.4.1`, scikit-learn `1.6.1`, imbalanced-learn `0.14.2`, Optuna `5.1.0`, SHAP `0.54.1`, and Ollama `0.40.22` (`qwen2.5:1.5b` digest `65ec06548149b04c...`, `qwen2.5:7b` digest `845dbda0ea48ed74...`). Live captures ran on Ubuntu 24.04 LTS with Suricata `7.0.3`, `dumpcap`, and `python-cicflowmeter`.

4. **Post Hoc Analyses:** See [post_hoc_analyses/README.md](post_hoc_analyses/README.md). [RESULTS_INDEX.md](RESULTS_INDEX.md) links each table and figure to its file.

---

## 5. Privacy & Ethical Statement

All live packet captures were conducted exclusively on a private laboratory wireless LAN controlled and authorized by the authors. **Raw `.pcap` / `.pcapng` files of the December 2026 evaluation have never been published here and are retained offline** to protect host privacy, alongside large (>100 MB) model pickle checkpoints. Earlier commits of this repository do contain packet captures of a preliminary November 2026 run and a self-signed `localhost` test key. They were removed from the current version, remain visible in the Git history, and are not used for any result in the manuscript. [DATA.md](DATA.md) lists what is shared and what is not.
