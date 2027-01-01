# Data

## Public datasets (not redistributed here)

| Dataset | Source |
|---|---|
| CICIDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html |
| UNSW-NB15 | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| NSL-KDD | https://www.unb.ca/cic/datasets/nsl.html (also mirrored on Kaggle) |

The scripts expect them under `colab_file/data/`.

## Live captures (December 2026)

| Item | Shared | Reason |
|---|---|---|
| Per-window and per-phase results, alerts and summaries | Yes, `step4_live_optionA/results/` | |
| Attack schedule (`attack_phases.jsonl`) | Yes | |
| Frozen model, scaler, prompt and hashes | Yes, `step4_live_optionA/v2_model/` | |
| Flow records (CICFlowMeter CSV) | No | They hold private and visited addresses |
| Packet captures | No | They hold packet contents |
| Suricata event logs (`eve.json`) | No | They hold DNS and TLS server names |

Local addresses (192.168.1.x) remain in some results because they identify the defender and attacker. Other local addresses may appear in the guard breakdown. External addresses in `guard_fp_windows_flow_breakdown.csv` were replaced with codes from 198.18.0.0/15, apart from public DNS resolvers and multicast.

## Not included because of size

Model pickles and feature caches over 100 MB. The notebooks recreate them.
