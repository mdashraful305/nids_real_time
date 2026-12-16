#!/usr/bin/env bash
# ==============================================================================
# step4_live_optionA/05_replay_updated_suricata.sh
# ==============================================================================
# Non-destructive sensitivity check (Review Point #8):
#   1. Backs up the locked 44,596-rule /var/lib/suricata/rules/suricata.rules
#      (SHA-256 54cad83d...) so the baseline ruleset is preserved.
#   2. Runs `sudo suricata-update` (unless --skip-update is passed).
#   3. Replays capture_full.pcap from BOTH the benign capture and attack suite
#      into NEW folders `<dir>/suricata_updated_rules/eve.json` (NEVER touches
#      the locked `suricata/eve.json` baseline!).
#   4. Compares 44,596-rule baseline vs. updated ET Open rules on raw & Step 3
#      threat-only benign FPR and attack window recall (n=52).
# ==============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
[ -f "${ROOT_DIR}/scripts/pcap_to_flow.py" ] || ROOT_DIR="${ROOT_DIR}/realtime_file"

BENIGN_DIR=""
ATTACK_DIR=""
ATTACKER_IP="192.168.1.191"
HOME_NET_PIN="[192.168.1.0/24]"
UTC_OFFSET_HOURS="6.0"
SKIP_UPDATE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --benign-dir)       BENIGN_DIR="$2"; shift 2 ;;
        --attack-dir)       ATTACK_DIR="$2"; shift 2 ;;
        --attacker-ip)      ATTACKER_IP="$2"; shift 2 ;;
        --home-net)         HOME_NET_PIN="$2"; shift 2 ;;
        --utc-offset-hours) UTC_OFFSET_HOURS="$2"; shift 2 ;;
        --skip-update)      SKIP_UPDATE=1; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [ -z "$BENIGN_DIR" ] && [ -z "$ATTACK_DIR" ]; then
    echo "Usage: bash $0 --benign-dir <benign_cap_dir> --attack-dir <attack_cap_dir> [--skip-update]" >&2
    exit 1
fi

PY_BIN="${ROOT_DIR}/.venv/bin/python"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3)"
SURICATA_BIN="$(command -v suricata)"
THRESH_CONF="${ROOT_DIR}/config/suricata_threshold.conf"
RULES_FILE="/var/lib/suricata/rules/suricata.rules"

if [ "$SKIP_UPDATE" -eq 0 ]; then
    if [ -f "$RULES_FILE" ]; then
        BAK="${SCRIPT_DIR}/suricata_rules_backup_$(date -u +%Y%m%d_%H%M%S).rules"
        cp -p "$RULES_FILE" "$BAK"
        echo "✓ Backed up original rules to: ${BAK} (SHA-256: $(sha256sum "$BAK" | awk '{print $1}'))"
    fi
    echo "⏳ Running sudo suricata-update to fetch latest ET Open rules..."
    sudo suricata-update
fi

replay_one() {
    local cap_dir="$1"
    local tag="$2"
    [ -z "$cap_dir" ] && return
    local out_dir="${cap_dir}/suricata_updated_rules"
    mkdir -p "$out_dir"
    rm -f "${out_dir}/eve.json" "${out_dir}/fast.log" "${out_dir}/stats.log" "${out_dir}/suricata.log"
    local src="${cap_dir}/capture_full.pcap"
    [ -f "$src" ] || src="${cap_dir}/pcaps"
    echo "⏳ Replaying ${tag} (${src}) with UPDATED ET Open rules (-k none, pcap-file.checksum-checks=no)..."
    local cmd=(
        "$SURICATA_BIN" -k none
        -c /etc/suricata/suricata.yaml
        -r "$src"
        -l "$out_dir"
        --set unix-command.enabled=no
        --set pcap-file.checksum-checks=no
        --set stream.checksum-validation=no
        --set "vars.address-groups.HOME_NET=${HOME_NET_PIN}"
    )
    [ -f "$THRESH_CONF" ] && cmd+=(--set "threshold-file=${THRESH_CONF}")
    "${cmd[@]}" >"${out_dir}/suricata_updated_stdout.log" 2>&1
    echo "  ✓ Replay complete: ${out_dir}/eve.json"
}

replay_one "$BENIGN_DIR" "BENIGN"
replay_one "$ATTACK_DIR" "ATTACK"

"$PY_BIN" - <<PYEOF
import hashlib, importlib.util, json, os, re
from datetime import datetime, timezone
import numpy as np
import pandas as pd

script_dir = "${SCRIPT_DIR}"
spec = importlib.util.spec_from_file_location("eval02", os.path.join(script_dir, "02_eval_benign_v1_vs_v2.py"))
eval02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(eval02)

ben_dir = "${BENIGN_DIR}"
atk_dir = "${ATTACK_DIR}"
utc_off = float("${UTC_OFFSET_HOURS}")
atk_ip = "${ATTACKER_IP}"
rules_f = "${RULES_FILE}"

# Record updated rules provenance
et_sha = et_mt = None
if os.path.exists(rules_f):
    h = hashlib.sha256()
    with open(rules_f, "rb") as rf:
        for ch in iter(lambda: rf.read(1 << 20), b""): h.update(ch)
    et_sha = h.hexdigest()
    et_mt = datetime.fromtimestamp(os.path.getmtime(rules_f), tz=timezone.utc).isoformat()

def _parse_rc(log_p):
    if not os.path.exists(log_p): return None, ""
    for l in open(log_p, encoding="utf-8", errors="ignore"):
        m = re.search(r"(\d+)\s+rules\s+successfully\s+loaded", l, re.I)
        if m: return int(m.group(1)), l.strip()
    return None, ""

rows = []
if ben_dir and os.path.isdir(ben_dir):
    df = eval02.load_captured_flows(os.path.join(ben_dir, "cicflow_csv"), utc_offset_hours=utc_off)
    t_min, t_max = float(df["_epoch"].min()), float(df["_epoch"].max())
    t_mid = t_min + 0.5 * (t_max - t_min)
    ep = df["_epoch"].to_numpy()
    ep_ev = ep[ep >= t_mid]
    w_ids = ((ep_ev - t_mid) // 20).astype(int)
    ws = sorted(set(w_ids.tolist()))
    for lbl, ep_path in [("baseline_44596_rules", os.path.join(ben_dir, "suricata", "eve.json")),
                         ("updated_ET_rules",      os.path.join(ben_dir, "suricata_updated_rules", "eve.json"))]:
        raw_p, thr_p, _ = eval02.load_suricata_eve(ep_path)
        rf = np.array([int(len(eval02.slice_alerts_bisect(raw_p, t_mid + wi*20, t_mid + (wi+1)*20)) > 0) for wi in ws], np.int32)
        tf = np.array([int(len(eval02.slice_alerts_bisect(thr_p, t_mid + wi*20, t_mid + (wi+1)*20)) > 0) for wi in ws], np.int32)
        rows.append({"dataset": os.path.basename(ben_dir), "ruleset": lbl, "metric": "heldout_benign_20s_fpr_%",
                     "raw_alerts": len(raw_p[0]), "threat_alerts": len(thr_p[0]),
                     "raw_win_rate_%": round(100*rf.mean(), 2), "threat_win_rate_%": round(100*tf.mean(), 2), "n_windows": len(ws)})

if atk_dir and os.path.isdir(atk_dir):
    df = eval02.load_captured_flows(os.path.join(atk_dir, "cicflow_csv"), utc_offset_hours=utc_off)
    phases = [json.loads(l) for l in open(os.path.join(atk_dir, "attack_phases.jsonl"), encoding="utf-8") if l.strip()]
    sips, dips = df["Src IP"].astype(str).to_numpy(), df["Dst IP"].astype(str).to_numpy()
    is_atk = (sips == atk_ip) | (dips == atk_ip)
    ep = df["_epoch"].to_numpy(); t0 = float(ep.min())
    w_ids = ((ep - t0) // 20).astype(int)
    ws = sorted(set(w_ids.tolist()))
    def _ph(tw0, tw1):
        for ph in phases:
            if tw1 >= float(ph["start_epoch"]) and tw0 <= float(ph["end_epoch"]) + 10.0:
                return ph["phase"], ph.get("family", ph["phase"])
        return "Inter_Phase_Quiet", "Benign"
    atk_ws, ben_ws = [], []
    for wi in ws:
        m = (w_ids == wi); tw0, tw1 = t0 + wi*20, t0 + (wi+1)*20
        pn, fm = _ph(tw0, tw1)
        if pn == "PortScan_Service_rep3": continue
        af = int(is_atk[m].sum())
        if "benign" in fm.lower() and af == 0: ben_ws.append((tw0, tw1))
        elif ("benign" not in fm.lower()) and af > 0: atk_ws.append((tw0, tw1))
    for lbl, ep_path in [("baseline_44596_rules", os.path.join(atk_dir, "suricata", "eve.json")),
                         ("updated_ET_rules",      os.path.join(atk_dir, "suricata_updated_rules", "eve.json"))]:
        raw_p, thr_p, _ = eval02.load_suricata_eve(ep_path)
        ar = np.array([int(len(eval02.slice_alerts_bisect(raw_p, a, b)) > 0) for a, b in atk_ws], np.int32)
        at = np.array([int(len(eval02.slice_alerts_bisect(thr_p, a, b)) > 0) for a, b in atk_ws], np.int32)
        bt = np.array([int(len(eval02.slice_alerts_bisect(thr_p, a, b)) > 0) for a, b in ben_ws], np.int32)
        rows.append({"dataset": os.path.basename(atk_dir), "ruleset": lbl, "metric": "attack_20s_recall_% (excl invalid PortScan_Service_rep3)",
                     "raw_alerts": len(raw_p[0]), "threat_alerts": len(thr_p[0]),
                     "raw_win_rate_%": round(100*ar.mean(), 2) if len(ar) else 0.0,
                     "threat_win_rate_%": round(100*at.mean(), 2) if len(at) else 0.0,
                     "n_windows": len(atk_ws), "benign_threat_fpr_%": round(100*bt.mean(), 2) if len(bt) else 0.0})

rc, rl = _parse_rc(os.path.join(atk_dir or ben_dir, "suricata_updated_rules", "suricata.log"))
if rc is None:
    rc, rl = _parse_rc(os.path.join(atk_dir or ben_dir, "suricata_updated_rules", "suricata_updated_stdout.log"))
out_base = atk_dir or ben_dir
df_cmp = pd.DataFrame(rows)
df_cmp.to_csv(os.path.join(out_base, "updated_suricata_sensitivity_check.csv"), index=False)
with open(os.path.join(out_base, "updated_suricata_provenance.json"), "w", encoding="utf-8") as fh:
    json.dump({"updated_rules_count": rc, "rules_loaded_line": rl, "rules_file_sha256": et_sha, "rules_file_mtime_utc": et_mt}, fh, indent=2)
print("\n=== UPDATED ET OPEN RULES SENSITIVITY CHECK ===")
print(f"Updated rules loaded: {rc} (SHA-256={et_sha}, mtime={et_mt})")
print(df_cmp.to_string(index=False))
PYEOF
echo "✅ Updated-rules Suricata sensitivity check complete!"
