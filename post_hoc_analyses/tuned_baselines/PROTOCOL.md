# Tuned baselines on Colab: rules written before any run

Date: 2027-01-01. Status: post hoc / exploratory. The untuned results (Table S19, Figure S4) were
already known when these rules were written. They stay as they are. New results go to new items only.

## Same as the XGBoost / Random Forest tuning (NIDS_Model_Train_v5_PathA.ipynb)
- Optuna TPE sampler, seed 42; 30 trials per model per task; 3600 s limit per model per task
  (Optuna checks the limit after each trial).
- Search rows: the notebook's stratified slice of about 100,000 training rows (seed-42 split, after SMOTE
  where the task uses SMOTE). Each trial is scored on the full validation split.
- Objective: validation macro-F1 (LightGBM, CatBoost, MLP). Isolation Forest cannot predict attack types,
  so its objective is validation binary PR-AUC; it is still fitted on benign training rows only.
- No default configuration is added to the search, and no class weights are added.
- Early stopping on validation loss: 20 rounds in the search; in the final fit 40 rounds on NSL-KDD and
  UNSW-NB15 and 50 rounds on CICIDS2017, as for XGBoost in each case. MLP: patience 5 epochs.
- Best settings are found once with seed 42 and reused for every seed.

## Final fits
- NSL-KDD five-class, NSL-KDD 23-class, UNSW-NB15: seeds 42 to 46. CICIDS2017 chronological: seed 42.
- Preprocessing: `prepare_leak_free` of `01_run_5seed_nslkdd_unsw.py`. On CICIDS2017 this replaces the
  different preprocessing used for the untuned baselines and must give the main run's 1,543,322 training
  rows and the same 51 features, or the run stops. No CatBoost subsample.
- Every tuned result is reported, including any that is worse than its untuned version or better than XGBoost.

## Search ranges
| Model | Ranges |
|---|---|
| LightGBM | n_estimators 300-1000 (step 100); learning_rate 0.01-0.2 (log); num_leaves 15-255 (log); min_child_weight 1-10; min_child_samples 5-100; subsample 0.6-1.0; colsample_bytree 0.6-1.0; reg_alpha 0-1; reg_lambda 0-2 |
| CatBoost (GPU, 254 borders) | iterations 300-1000 (step 100); learning_rate 0.01-0.2 (log); depth 4-10; l2_leaf_reg 1-10 (log); random_strength 0-2; bagging_temperature 0-1 |
| MLP (two hidden layers) | hidden1 64/128/256; hidden2 32/64/128; learning_rate 1e-4 to 1e-2 (log); weight_decay 1e-6 to 1e-2 (log); dropout 0-0.4; batch size 256/512/1024 |
| Isolation Forest | n_estimators 100-500 (step 50); max_samples 256 to 8192 (log); max_features 0.5-1.0 |

## Check before the trial
The untuned seed-42 baselines are rerun on Colab on the two smaller tasks (NSL-KDD five-class, UNSW-NB15).
Pass: every one of accuracy, macro-F1, binary F1 and PR-AUC is within max(1.0 point, 2 x the five-seed SD)
of the saved seed-42 value. CatBoost is checked on the GPU, because the tuned runs use the GPU.
If a model fails, stop and find the cause before any tuning.

## Short trial
Three search trials per model and one full-size fit, for timing only. Test scores are not computed.
Trial output is kept apart (`results/trial/`) and is never used as a result.
