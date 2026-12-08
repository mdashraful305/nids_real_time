#!/usr/bin/env bash
# ==============================================================================
# step4_live_optionA/03_capture_v2_attacks.sh
# ==============================================================================
# Separate capture for the Step 4 Option A v1-vs-v2 Live Attack Suite matching
# ALL v1 attack phases (slow HTTP probes, Nikto, Nmap SYN + service scan,
# SSH + POP3/POP3S brute force, DoS SYN flood) with 3 replicates per attack type
# by default (--replicates 3) for replicate variability (mean +/- SD).
#
# Safeguards:
#   - Pins IDENTICAL HOME_NET ([192.168.1.0/24]) to benign capture
#   - Checks listening services upfront via `ss -ltnp` (ports 22, 80, 110, 995)
#   - Runs under systemd-inhibit & checks dumpcap permissions upfront
#   - Uses INT/TERM trap so early stop still drains PCAPs/CSVs & runs v1 replay
#   - Replays capture_full.pcap (or PCAP dir fallback) through v1 default
#     Suricata (-k all, stream.checksum-validation=yes, NO threshold file) into
#     v1_default_suricata/ for the v1 ("before") attack arm
#   - Checks dumpcap.log for any dropped packets after hping3 SYN flood
#   - Records full suricata_provenance.json (rules SHA-256, rule count vs 53,607)
# ==============================================================================
set -uo pipefail

if [ -z "${NIDS_INHIBITED:-}" ] && command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --list >/dev/null 2>&1; then
    export NIDS_INHIBITED=1
    exec systemd-inhibit --what=sleep:idle:handle-lid-switch --who="NIDS_Step4_Attack" --why="Step 4 Option A attack suite" bash "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
[ -f "${ROOT_DIR}/scripts/pcap_to_flow.py" ] || ROOT_DIR="${ROOT_DIR}/realtime_file"

IFACE="wlp0s20f3"
ATTACKER_IP="192.168.1.194"
OLLAMA_URL="http://localhost:11434"
HOME_NET_PIN="[192.168.1.0/24]"
REPLICATES=3
QUIET_GAP_SEC=40
SESSION_NAME="v2_attacks_$(date -u +%Y%m%d_%H%M%S)"

while [ $# -gt 0 ]; do
    case "$1" in
        --iface)       IFACE="$2"; shift 2 ;;
        --attacker-ip) ATTACKER_IP="$2"; shift 2 ;;
        --ollama-url)  OLLAMA_URL="$2"; shift 2 ;;
        --home-net)    HOME_NET_PIN="$2"; shift 2 ;;
        --replicates)  REPLICATES="$2"; shift 2 ;;
        --quiet-gap)   QUIET_GAP_SEC="$2"; shift 2 ;;
        --session)     SESSION_NAME="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

PY_BIN="${ROOT_DIR}/.venv/bin/python"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3)"
SURICATA_BIN="$(command -v suricata || true)"
DUMPCAP_BIN="$(command -v dumpcap || true)"
MERGECAP_BIN="$(command -v mergecap || true)"

for req in "$DUMPCAP_BIN" "$SURICATA_BIN"; do
    if [ -z "$req" ]; then
        echo "ERROR: dumpcap and suricata must be installed on Ubuntu." >&2
        exit 1
    fi
done

if ! "$DUMPCAP_BIN" -D 2>/dev/null | grep -q "$IFACE"; then
    echo "ERROR: dumpcap cannot access interface '${IFACE}' (check wireshark group / setcap)." >&2
    "$DUMPCAP_BIN" -D 2>&1 || true
    exit 1
fi

echo "=== Pre-flight check: listening TCP ports on detector (expect 22, 80, 110, 995 as needed) ==="
ss -ltnp 2>/dev/null | grep -E ':(22|80|110|443|995|8080)\b' || echo "  (Warning: none of 22/80/110/443/995/8080 currently listening — start target services before attacking!)"
echo ""

CAP_DIR="${SCRIPT_DIR}/captures/${SESSION_NAME}"
PCAP_DIR="${CAP_DIR}/pcaps"
SURI_IN="${CAP_DIR}/suri_in"
SURI_OUT="${CAP_DIR}/suricata"
V1_SURI_OUT="${CAP_DIR}/v1_default_suricata"
CSV_DIR="${CAP_DIR}/cicflow_csv"
LOG_DIR="${CAP_DIR}/logs"
mkdir -p "$PCAP_DIR" "$SURI_IN" "$SURI_OUT" "$V1_SURI_OUT" "$CSV_DIR" "$LOG_DIR"

# Match benign capture BPF filter identically: exclude only loopback & local
# NIDS/Ollama control ports so both benign background and LAN attacks are captured.
BPF_FILTER="not (host 127.0.0.1 or port 5000 or port 5001 or port 11434)"
THRESH_CONF="${ROOT_DIR}/config/suricata_threshold.conf"

DUMPCAP_PID=""
WORKER_PID=""
SURI_PID=""
STOPPING=0

cleanup_and_finalize() {
    [ "$STOPPING" -eq 1 ] && return
    STOPPING=1
    echo ""
    echo "⏳ Stopping capture & draining final PCAPs/Suricata/CSVs..."
    [ -n "$DUMPCAP_PID" ] && kill -INT "$DUMPCAP_PID" 2>/dev/null || true
    sleep 2
    [ -n "$DUMPCAP_PID" ] && kill -TERM "$DUMPCAP_PID" 2>/dev/null || true
    [ -n "$DUMPCAP_PID" ] && wait "$DUMPCAP_PID" 2>/dev/null || true

    touch "${CAP_DIR}/.capture_stopped"
    [ -n "$WORKER_PID" ] && wait "$WORKER_PID" 2>/dev/null || true
    for _i in $(seq 1 40); do
        rem=$(find "$SURI_IN" -maxdepth 1 -name '*.pcap*' ! -name '*.tmp' 2>/dev/null | wc -l)
        [ "$rem" -eq 0 ] && break
        sleep 1
    done
    sleep 2
    [ -n "$SURI_PID" ] && kill -TERM "$SURI_PID" 2>/dev/null || true
    [ -n "$SURI_PID" ] && wait "$SURI_PID" 2>/dev/null || true

    shopt -s nullglob
    segs=("${PCAP_DIR}"/seg_*.pcap)
    if [ ${#segs[@]} -gt 0 ]; then
        if [ -n "$MERGECAP_BIN" ]; then
            echo "  Merging ${#segs[@]} PCAP segments into capture_full.pcap..."
            "$MERGECAP_BIN" -F pcap -w "${CAP_DIR}/capture_full.pcap" "${segs[@]}" 2>"${LOG_DIR}/mergecap.log" || true
        else
            echo "  ⚠ WARNING: mergecap not installed; replaying PCAP dir directly for v1 Suricata."
        fi
        V1_REPLAY_SRC="${PCAP_DIR}"
        [ -f "${CAP_DIR}/capture_full.pcap" ] && V1_REPLAY_SRC="${CAP_DIR}/capture_full.pcap"
        echo "  ⏳ Running v1 default Suricata replay (-k all, pcap-file.checksum-checks=yes, stream.checksum-validation=yes, NO threshold file) on ${V1_REPLAY_SRC}..."
        echo "     (No live progress bar; please wait for completion)"
        "$SURICATA_BIN" -k all -c /etc/suricata/suricata.yaml -r "$V1_REPLAY_SRC" \
            -l "$V1_SURI_OUT" --set unix-command.enabled=no \
            --set pcap-file.checksum-checks=yes \
            --set stream.checksum-validation=yes \
            --set "vars.address-groups.HOME_NET=${HOME_NET_PIN}" \
            >"${LOG_DIR}/v1_suricata_replay.log" 2>&1 || true
        echo "  ✓ v1 default Suricata replay finished."
    fi

    echo "=== dumpcap capture / packet-drop summary ==="
    grep -iE 'drop|captured' "${LOG_DIR}/dumpcap.log" || echo "  (no drop lines reported in dumpcap.log)"

    "$PY_BIN" - <<PYEOF
import hashlib, json, os, re, subprocess
from datetime import datetime, timezone
suri_bin, cap_dir = "${SURICATA_BIN}", "${CAP_DIR}"
suri_ver = subprocess.run([suri_bin, "-V"], capture_output=True, text=True).stdout.strip()
suri_bi  = subprocess.run([suri_bin, "--build-info"], capture_output=True, text=True).stdout.strip()
rl_line, rl_cnt = "", None
for lp in (os.path.join(cap_dir, "suricata", "suricata.log"), os.path.join(cap_dir, "logs", "suricata_stdout.log")):
    if os.path.exists(lp):
        for l in open(lp, encoding="utf-8", errors="ignore"):
            m = re.search(r"(\d+)\s+rules\s+successfully\s+loaded", l, re.I)
            if m:
                rl_line = l.strip()
                rl_cnt = int(m.group(1))
            elif (not rl_line) and ("rule files processed" in l.lower()):
                rl_line = l.strip()
et_f = et_h = et_m = None
for cand in ("/var/lib/suricata/rules/suricata.rules", "/etc/suricata/rules/suricata.rules", "/etc/suricata/rules/emerging-all.rules"):
    if os.path.exists(cand):
        et_f = cand; h = hashlib.sha256()
        with open(cand, "rb") as rf:
            for ch in iter(lambda: rf.read(1 << 20), b""): h.update(ch)
        et_h = h.hexdigest(); et_m = datetime.fromtimestamp(os.path.getmtime(cand), tz=timezone.utc).isoformat(); break
drops = [l.strip() for l in open(os.path.join(cap_dir, "logs", "dumpcap.log"), encoding="utf-8", errors="ignore") if "drop" in l.lower() or "captured" in l.lower()]
with open(os.path.join(cap_dir, "suricata_provenance.json"), "w", encoding="utf-8") as fh:
    json.dump({"suricata_version": suri_ver, "home_net_pinned": "${HOME_NET_PIN}",
               "target_replicates": ${REPLICATES},
               "rules_loaded_line": rl_line, "rules_loaded_count": rl_cnt, "step3_reference_rule_count": 53607,
               "rules_file_path": et_f, "rules_file_sha256": et_h, "rules_file_mtime_utc": et_m,
               "v2_flags": "-k none + pcap-file.checksum-checks=no + stream.checksum-validation=no + suricata_threshold.conf",
               "v1_replay_flags": "-k all + pcap-file.checksum-checks=yes + stream.checksum-validation=yes + NO threshold file",
               "dumpcap_drop_summary": drops[-5:], "build_info_excerpt": suri_bi[:1500]}, fh, indent=2)
PYEOF
    echo "✅ Attack capture + v1 default Suricata replay complete: ${CAP_DIR}"
    exit 0
}

trap cleanup_and_finalize INT TERM

DUMPCAP_CMD=("$DUMPCAP_BIN" -i "$IFACE" -P -b duration:20 -w "${PCAP_DIR}/seg.pcap")
[ -n "$BPF_FILTER" ] && DUMPCAP_CMD+=(-f "$BPF_FILTER")
"${DUMPCAP_CMD[@]}" >"${LOG_DIR}/dumpcap.log" 2>&1 &
DUMPCAP_PID=$!

"$PY_BIN" -u - <<PYEOF >"${LOG_DIR}/worker.log" 2>&1 &
import glob, os, shutil, subprocess, time
pcap_dir, suri_in, csv_dir, cap_dir = "${PCAP_DIR}", "${SURI_IN}", "${CSV_DIR}", "${CAP_DIR}"
py_bin, p2f = "${PY_BIN}", os.path.join("${ROOT_DIR}", "scripts", "pcap_to_flow.py")
seen = set()
while True:
    stopped = os.path.exists(os.path.join(cap_dir, ".capture_stopped"))
    files = sorted(glob.glob(os.path.join(pcap_dir, "seg_*.pcap")))
    ready = files if stopped else files[:-1]
    for p in ready:
        if p in seen or os.path.getsize(p) <= 24:
            continue
        seen.add(p)
        base = os.path.basename(p)
        tmp_s = os.path.join(suri_in, base + ".tmp")
        shutil.copy2(p, tmp_s); os.replace(tmp_s, os.path.join(suri_in, base))
        out_csv = os.path.join(csv_dir, base.replace(".pcap", "_flows.csv"))
        subprocess.run([py_bin, p2f, p, out_csv], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if stopped:
        break
    time.sleep(1.0)
PYEOF
WORKER_PID=$!

echo "⏳ Waiting for first 20s PCAP segment before launching Suricata..."
for _i in $(seq 1 35); do
    first=$(find "$SURI_IN" -maxdepth 1 -name 'seg_*.pcap' 2>/dev/null | head -n 1)
    [ -n "$first" ] && break
    sleep 1
done

SURI_CMD=("$SURICATA_BIN" -k none -c /etc/suricata/suricata.yaml -r "$SURI_IN" --pcap-file-continuous --pcap-file-delete -l "$SURI_OUT" --set unix-command.enabled=no --set pcap-file.checksum-checks=no --set stream.checksum-validation=no --set "vars.address-groups.HOME_NET=${HOME_NET_PIN}")
[ -f "$THRESH_CONF" ] && SURI_CMD+=(--set "threshold-file=${THRESH_CONF}")
"${SURI_CMD[@]}" >"${LOG_DIR}/suricata_stdout.log" 2>&1 &
SURI_PID=$!
sleep 3

PHASES_JSONL="${CAP_DIR}/attack_phases.jsonl"
: > "$PHASES_JSONL"
USER_QUIT=0

echo "========================================================================"
echo "  v1 vs v2 ATTACK SUITE CAPTURE LIVE (${SESSION_NAME})"
echo "  Attacker IP: ${ATTACKER_IP} | HOME_NET: ${HOME_NET_PIN} | Replicates: ${REPLICATES}"
echo "  Sleep Guard: ${NIDS_INHIBITED:+systemd-inhibit active}"
echo "  Tip: type 'skip' to skip a phase, or 'quit' to finalize cleanly."
echo "========================================================================"

record_phase() {
    local name="$1"
    local attack_type="$2"
    local family="$3"
    local rep_num="$4"
    local hint="$5"
    [ "$USER_QUIT" -eq 1 ] && return
    echo ""
    echo "── Phase: ${name} (attack_type=${attack_type}, family=${family}, replicate=${rep_num}) ──"
    echo "   Attacker command: ${hint}"
    read -r -p "   Press [ENTER] right BEFORE starting ${name} (or type 'skip' / 'quit'): " ans
    if [ "$ans" = "quit" ]; then
        USER_QUIT=1
        return
    fi
    [ "$ans" = "skip" ] && return
    local t0 e0 t1 e1
    t0="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; e0="$(date -u +%s)"
    echo "   ▶ RECORDING ${name} started at ${t0} ..."
    read -r -p "   Press [ENTER] right AFTER ${name} finishes: " _done
    t1="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; e1="$(date -u +%s)"
    local dur_s=$((e1 - e0))
    echo "{\"phase\":\"${name}\",\"attack_type\":\"${attack_type}\",\"family\":\"${family}\",\"replicate\":${rep_num},\"duration_s\":${dur_s},\"attacker_ip\":\"${ATTACKER_IP}\",\"start_utc\":\"${t0}\",\"end_utc\":\"${t1}\",\"start_epoch\":${e0},\"end_epoch\":${e1}}" >> "$PHASES_JSONL"
    echo "   ✓ Logged ${name} (${t0} -> ${t1}, duration=${dur_s}s)."
    if [ "$family" != "Benign" ] && [ "$dur_s" -lt 45 ]; then
        echo "   ⚠ NOTE: Phase lasted ${dur_s}s (< 45s); target >= 60s so each replicate spans multiple 20s windows!"
    fi
    echo "   Waiting ${QUIET_GAP_SEC}s quiet buffer..."
    sleep "$QUIET_GAP_SEC"
}

record_phase "Benign_Pre" "Benign_Pre" "Benign" 1 "(60s normal quiet/browsing — NO attack)"

for rep in $(seq 1 "$REPLICATES"); do
    [ "$USER_QUIT" -eq 1 ] && break
    echo ""
    echo "==================== REPLICATE ROUND ${rep} / ${REPLICATES} (target >= 60s per phase) ===================="
    record_phase "Web_Slow_Probes_rep${rep}"     "Web_Slow_Probes"     "Web Attack"  "$rep" "for i in \$(seq 1 90); do curl -s http://<TARGET>/?q=test\$i >/dev/null; sleep 1; done  (~90s)"
    record_phase "Web_Nikto_rep${rep}"           "Web_Nikto"           "Web Attack"  "$rep" "nikto -h http://<TARGET>  (run >= 60s; repeat once if finished early)"
    record_phase "PortScan_SYN_rep${rep}"        "PortScan_SYN"        "PortScan"    "$rep" "end=\$((SECONDS+60)); while [ \$SECONDS -lt \$end ]; do sudo nmap -sS -p 1-1000 <TARGET>; sleep 2; done  (>= 60s)"
    record_phase "PortScan_Service_rep${rep}"    "PortScan_Service"    "PortScan"    "$rep" "end=\$((SECONDS+60)); while [ \$SECONDS -lt \$end ]; do nmap -sV -sC -p 22,80,110,443,995 <TARGET>; sleep 2; done  (>= 60s)"
    record_phase "BruteForce_SSH_POP3_rep${rep}" "BruteForce_SSH_POP3" "Brute Force" "$rep" "timeout 60 hydra -l testuser -P /usr/share/wordlists/rockyou.txt -t 4 ssh://<TARGET> + POP3/POP3S probes on 110/995  (~60s)"
    record_phase "DoS_SYN_Flood_rep${rep}"       "DoS_SYN_Flood"       "DoS"         "$rep" "timeout 45 sudo hping3 -S -i u500 -p 80 <TARGET>  (45-60s sustained SYN flood, rate-capped to avoid Wi-Fi capture drops)"
done

record_phase "Benign_Post" "Benign_Post" "Benign" 1 "(60s normal quiet/browsing — NO attack)"

cleanup_and_finalize
