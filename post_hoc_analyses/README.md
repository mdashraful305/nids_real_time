# Post hoc analyses (exploratory)

These analyses were added after the primary results and were not pre-registered. Item numbers in file names follow the review points that prompted them.

| Script | Purpose | Inputs not in this repository |
|---|---|---|
| `01_run_5seed_nslkdd_unsw.py`, `01_02_unified_5seed_and_baselines.py` | Five-seed runs | Public datasets; model pickles |
| `02_run_extra_baselines.py` | Added baselines with fixed settings (superseded) | Public datasets |
| `tuned_baselines/tune_baselines_colab.py` | The same baselines tuned with Optuna, used in the paper | Public datasets; run on Colab |
| `03_sensitivity_sweeps.py`, `03a_exact_validation_quantiles.py` | Quantile and window-rule sweep on the replay | CICIDS2017 flows; model pickles |
| `04_complexity_and_memory_audit.py` | Per-role memory and disk use | Model pickles |
| `05_role3_queue_simulation.py` | Role 3 queue simulation | None |
| `08_build_vector_figures.py`, `11_plot_window_size_and_stress.py`, `01b_plot_figure2_with_errorbars.py` | Figures | None |
| `12_live_traffic_rates.py` | Traffic rates of the live captures | Packet captures |
| `linux_testbed_scripts/06_tcpreplay_stress_test.py` | Replay stress test | Attack-suite packet capture |
| `linux_testbed_scripts/09_*.py`, `10_*.py` | Live window-size sweep and per-window scores | Live flow records |

`results/item2_*` holds the baseline runs with fixed settings. One LightGBM setting (`min_child_weight`) was changed after test scores had been seen, because the default was unstable on 23-class NSL-KDD. These runs were replaced in the paper by `tuned_baselines/results/full/` and are kept as a record. The tuning rules were written before the tuning run (`tuned_baselines/PROTOCOL.md`), but after the fixed-setting results had been seen.

Scripts 09 and 10 stop without writing if they do not reproduce the published window counts.

Tuning environment: Python 3.13.18, LightGBM 4.7.0, CatBoost 1.2.10, PyTorch 2.14.1, scikit-learn 1.9.0, Optuna 5.1.0. Five-seed runs: Python 3.13.0, XGBoost 3.3.0, scikit-learn 1.9.0.
