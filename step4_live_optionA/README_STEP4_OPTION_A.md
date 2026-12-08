# Step 4 — Option A Live Evaluation Runbook (Ubuntu)

> **Authorisation & Privacy Notice:** Run all captures and attacks **only** on hosts and a local network that you own or are explicitly authorised to test. Keep all raw `.pcap` files **strictly private** (never commit or upload raw PCAPs publicly; only aggregate CSVs/JSONs and redacted alert cards go into your research archive).

All pre-declared `v2` settings (threshold rule, reporting commitment, Role 3 model & gating, frozen CICIDS `RobustScaler`, pinned `HOME_NET=[192.168.1.0/24]`, and exact Step 3 Suricata threat filter) are committed in **[PRE_REGISTRATION_STEP4_V2.txt](PRE_REGISTRATION_STEP4_V2.txt)** before running any capture.

---

## 0. Timestamp Whole Kit & Pre-Flight Check

Before running the 8-hour capture, commit the **entire** `step4_live_optionA/` kit (all scripts + pre-registration, not only the text file) and create git tag `v2-pre-step4`:

```bash
sha256sum step4_live_optionA/PRE_REGISTRATION_STEP4_V2.txt
# In your git repo (after smoke test passes, before the 8-hour capture):
# git add step4_live_optionA/
# git commit -m "Lock Step 4 Option A kit and pre-registration before live capture"
# git tag v2-pre-step4
```

Then on the Ubuntu capture laptop:

```bash
cd ~/nids_realtime
chmod +x step4_live_optionA/*.sh
source .venv/bin/activate

# Verify disk space (~3x raw capture size: segments + capture_full.pcap + boundary copy; >= 25-30 GB free recommended),
# confirm IP is inside pinned HOME_NET ([192.168.1.0/24]), NTP sync, dumpcap, mergecap, and Ollama:
df -h .
ip -4 addr show wlp0s20f3
timedatectl status | grep -E "synchronized|Time zone"
dumpcap -D | grep wlp0s20f3
command -v mergecap suricata
curl -s http://localhost:11434/api/tags | head -c 200
```

> **Power & Lid Note:** Both capture scripts run under `systemd-inhibit --what=sleep:idle:handle-lid-switch`, but keep the laptop **lid open and AC charger connected** during the 8-hour capture.

---

## 1. Mandatory 10-Minute Smoke Test (Before Any Long Capture!)

Use `--force` **ONLY** on this short smoke test (the full run enforces `>= 500` active held-out `20 s` windows, `51/51` feature coverage, `>= 50%` CSV↔EVE overlap on **both** `v2` and `v1` Suricata logs, non-empty `v1` surrogate TreeSHAP across 3 rows, and exact `v1` prompt import):

```bash
# Terminal 1 — 10-min benign smoke capture
bash step4_live_optionA/01_capture_benign_lan.sh \
    --iface wlp0s20f3 \
    --home-net "[192.168.1.0/24]" \
    --duration-min 10 \
    --session benign_smoke \
    --ollama-url http://localhost:11434

# Terminal 2 (while smoke test is running!) — send ~50 plaintext HTTP requests
# to verify Approach A Behavioral Guard PCAP http_requests key alignment:
for i in $(seq 1 50); do
    curl -s http://neverssl.com/ >/dev/null || true
    sleep 0.5
done

# After the 10-min capture finishes, evaluate (use --force ONLY for this short smoke test):
python step4_live_optionA/02_eval_benign_v1_vs_v2.py \
    --capture-dir step4_live_optionA/captures/benign_smoke \
    --v1-pkl universal_nids_output.pkl \
    --skip-llm --force
```

**Verify ALL 8 smoke-test checks pass before starting the 8-hour capture:**
1. `[v2_eval] Feature alignment coverage: 51/51 (100.0%)` and `[v1] >= 95%`
2. `[v1] Surrogate TreeSHAP self-check OK on 3/3 rows` (prints non-empty top-2 SHAP features)
3. `PCAP HTTP extraction: ... (0 errors)` AND `Approach A Behavioral Guard evaluated (PCAP http_requests active=True, flows_with_http_gt0=...)` shows **`flows_with_http_gt0 > 0`** — **treat `flows_with_http_gt0 == 0` after the 50 `curl http://` requests as a smoke-test failure** (indicates a 4-tuple/timestamp mismatch with `fast_pcap_extractor`).
4. `ip -4 addr show wlp0s20f3` confirms the detector IP is inside `192.168.1.0/24` (if not, pass `--home-net "[<SUBNET>]"` identically to both capture scripts).
5. `CSV <-> v2 Suricata timestamp overlap >= 50%` **AND** `CSV <-> v1 Default Suricata timestamp overlap >= 50%` *(if timezone mismatch, pass `--utc-offset-hours 6`)*
6. `v1_default_suricata/eve.json` created with `> 0` events (`-k all`, `stream.checksum-validation=yes`, no threshold file)
7. `locked_v2_config.json` written with `config_sha256`, `primary_role1_model_sha256`, `eval02_script_sha256`, and `primary_threshold_rule`
8. `suricata_provenance.json` shows `rules_loaded_line` / `rules_loaded_count` near Step 3's **`53,607`** rules, ET rules file SHA-256, and pinned `HOME_NET=[192.168.1.0/24]`
9. `segment_boundary_drift_check.json` written (`20 s`-segmented vs. continuous merged PCAP)

---

## 2. Full Single-Host Benign Capture (`8 Hours`, NO Attacker!)

Runs automatically under `systemd-inhibit --what=sleep:idle:handle-lid-switch` (still keep the lid open and AC charger connected!). Use real everyday browsing, streaming, `apt update`, `git fetch`, and SSH for **most** of the capture; `01b_benign_workload_helper.sh` is only a light logged supplement.

> **End-of-Run Note:** After the 8 hours finish, the script merges `capture_full.pcap` and runs the `v1` default Suricata `-k all` replay with no live progress bar (and the `STOPPING` guard ignores a second `Ctrl-C`). **Let it finish cleanly** until `CAPTURE + v1 DEFAULT SURICATA REPLAY COMPLETE!` prints.

```bash
# Terminal 1 — Benign capture (8h -> ~720 active held-out 20s windows, >= 500 required)
bash step4_live_optionA/01_capture_benign_lan.sh \
    --iface wlp0s20f3 \
    --home-net "[192.168.1.0/24]" \
    --duration-min 480 \
    --ollama-url http://localhost:11434

# Terminal 2 (Optional light supplement — logs every synthetic request for ±2s share audit)
bash step4_live_optionA/01b_benign_workload_helper.sh \
    --duration-min 480 \
    --log-file step4_live_optionA/captures/<SESSION>/benign_helper_log.jsonl
```

---

## 3. Evaluate `v1` ("Before") vs. Locked `v2` ("After") on Identical Benign Capture

Notice `--v1-eve` auto-detects `v1_default_suricata/eve.json`, and `--v1-pkl` provides `v1`'s own Hybrid Role 1 + `v1` XGB-surrogate SHAP (labeled `v1_sysprompt_common_format`, receiving zero `v2` evidence!). Do **NOT** pass `--force` here — every assertion must pass cleanly:

```bash
python step4_live_optionA/02_eval_benign_v1_vs_v2.py \
    --capture-dir step4_live_optionA/captures/benign_YYYYMMDD_HHMMSS \
    --v1-pkl universal_nids_output.pkl \
    --utc-offset-hours 6 \
    --primary-threshold-rule live_first_half_tau_0.1pct \
    --primary-role3-gating Role1_cal_gated \
    --ollama-url http://localhost:11434 \
    --ollama-model qwen2.5:1.5b \
    --max-llm-windows 300
```

---

## 4. Separate `v1`-Comparable Attack Suite (3 Replicates per Attack Type + Illustrative Figure 7 Cards)

### Step 4a — Capture All `v1`-Comparable Attack Phases (`--replicates 3`, `>= 60 s` per Phase, Same Pinned `HOME_NET`)
Checks `ss -ltnp` upfront for listening ports (`22, 80, 110, 995`), runs 3 round-robin replicates of each attack type (`Web_Slow_Probes`, `Web_Nikto`, `PortScan_SYN`, `PortScan_Service`, `BruteForce_SSH_POP3`, `DoS_SYN_Flood`) targeting **`>= 60 s` per phase** (`45–60 s` rate-capped SYN flood for DoS so every replicate spans multiple `20 s` windows without choking Wi-Fi) with 40 s quiet buffers (`skip` or `quit` supported at any prompt), replays `capture_full.pcap` through `v1` default Suricata (`-k all`, `stream.checksum-validation=yes`), and prints `dumpcap` packet-drop counts:

```bash
bash step4_live_optionA/03_capture_v2_attacks.sh \
    --iface wlp0s20f3 \
    --home-net "[192.168.1.0/24]" \
    --attacker-ip 192.168.1.194 \
    --replicates 3 \
    --ollama-url http://localhost:11434
```

### Step 4b — Score Every `20 s` Window for BOTH `v1` and `v2` (Identical Locked Gating)
Reports **per-attack-type replicate variability (`mean ± SD` + Block-5 95% CIs)** and **per-phase recall** as HEADLINE tables, and duration-weighted pooled & macro-phase recall (**Block-5 + Phase-Cluster bootstrap 95% CIs**) as SECONDARY:

```bash
python step4_live_optionA/03_eval_v2_attack_suite.py \
    --capture-dir step4_live_optionA/captures/v2_attacks_YYYYMMDD_HHMMSS \
    --locked-config step4_live_optionA/captures/benign_YYYYMMDD_HHMMSS/eval_v1_vs_v2/locked_v2_config.json \
    --v1-pkl universal_nids_output.pkl \
    --utc-offset-hours 6 \
    --attacker-ip 192.168.1.194 \
    --ollama-url http://localhost:11434
```

---

## 5. Bring Results Back (Keep Raw `.pcap` Private!)
Copy ONLY the aggregate results (`eval_v1_vs_v2/`, `eval_v2_attacks/`, `capture_meta.json`, `suricata_provenance.json`, `attack_phases.jsonl`) into `E:\Research\research_last\step4_live_optionA\results\`.
