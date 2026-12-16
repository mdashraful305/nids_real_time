#!/usr/bin/env bash
# ==============================================================================
# step4_live_optionA/03b_capture_portscan_and_benign_inbound.sh
# ==============================================================================
# Focused ~25-min Ubuntu supplement capture addressing two Step 4 review checks:
#   1. Direction-confound test (Benign_Inbound, 3 reps >= 60s):
#        Legitimate inbound HTTP page loads + clean SSH login from the attacker
#        host -> detector to verify ML/Guard detect malice, not direction!
#   2. Complete 3-replicate PortScan capture (with explicit sudo & -Pn!):
#        - PortScan_SYN (sudo nmap -Pn -sS -p 1-1000, looped >= 60s)
#        - PortScan_Service (nmap -Pn -sV -sC -p 22,80,110,443,995, looped >= 60s)
#
# Built-in safety:
#   - Uses IDENTICAL BPF filter, pinned HOME_NET=[192.168.1.0/24], and Suricata
#     7.0.3 flags (--set pcap-file.checksum-checks={no,yes}) to 01 & 03.
#   - Live per-phase attacker-flow sanity check right after each phase so a
#     0-flow phase (e.g. nmap host-down / missing sudo) is caught immediately!
# ==============================================================================
set -uo pipefail

if [ -z "${NIDS_INHIBITED:-}" ] && command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --list >/dev/null 2>&1; then
    export NIDS_INHIBITED=1
    exec systemd-inhibit --what=sleep:idle:handle-lid-switch --who="NIDS_Step4_Supp" --why="Step 4 PortScan & Benign-Inbound supplement" bash "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
[ -f "${ROOT_DIR}/scripts/pcap_to_flow.py" ] || ROOT_DIR="${ROOT_DIR}/realtime_file"

IFACE="wlp0s20f3"
ATTACKER_IP="192.168.1.191"
OLLAMA_URL="http://localhost:11434"
HOME_NET_PIN="[192.168.1.0/24]"
REPLICATES=3
QUIET_GAP_SEC=40
SESSION_NAME="v2_portscan_inbound_$(date -u +%Y%m%d_%H%M%S)"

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
    echo "ERROR: dumpcap cannot access interface '${IFACE}'." >&2
    exit 1
fi

echo "=== Pre-flight check: detector IP & listening TCP ports (expect 22, 80, etc.) ==="
ip -4 addr show "$IFACE" | grep -E 'inet ' || true
ss -ltnp 2>/dev/null | grep -E ':(22|80|110|443|995|8080)\b' || echo "  (Warning: start HTTP/SSH target services first!)"
echo ""

CAP_DIR="${SCRIPT_DIR}/captures/${SESSION_NAME}"
PCAP_DIR="${CAP_DIR}/pcaps"
SURI_IN="${CAP_DIR}/suri_in"
SURI_OUT="${CAP_DIR}/suricata"
V1_SURI_OUT="${CAP_DIR}/v1_default_suricata"
CSV_DIR="${CAP_DIR}/cicflow_csv"
LOG_DIR="${CAP_DIR}/logs"
mkdir -p "$PCAP_DIR" "$SURI_IN" "$SURI_OUT" "$V1_SURI_OUT" "$CSV_DIR" "$LOG_DIR"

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
        fi
        V1_REPLAY_SRC="${PCAP_DIR}"
        [ -f "${CAP_DIR}/capture_full.pcap" ] && V1_REPLAY_SRC="${CAP_DIR}/capture_full.pcap"
        echo "  ⏳ Running v1 default Suricata replay (-k all, pcap-file.checksum-checks=yes) on ${V1_REPLAY_SRC}..."
        "$SURICATA_BIN" -k all -c /etc/suricata/suricata.yaml -r "$V1_REPLAY_SRC" \
            -l "$V1_SURI_OUT" --set unix-command.enabled=no \
            --set pcap-file.checksum-checks=yes \
            --set stream.checksum-validation=yes \
            --set "vars.address-groups.HOME_NET=${HOME_NET_PIN}" \
            >"${LOG_DIR}/v1_suricata_replay.log" 2>&1 || true
        echo "  ✓ v1 default Suricata replay finished."
    fi

    echo "=== dumpcap capture / packet-drop summary ==="
    grep -iE 'drop|captured' "${LOG_DIR}/dumpcap.log" || echo "  (no drop lines reported)"

    "$PY_BIN" - <<PYEOF
import hashlib, json, os, re, subprocess
from datetime import datetime, timezone
suri_bin, cap_dir = "${SURICATA_BIN}", "${CAP_DIR}"
suri_ver = subprocess.run([suri_bin, "-V"], capture_output=True, text=True).stdout.strip()
rl_line, rl_cnt = "", None
for lp in (os.path.join(cap_dir, "suricata", "suricata.log"), os.path.join(cap_dir, "logs", "suricata_stdout.log")):
    if os.path.exists(lp):
        for l in open(lp, encoding="utf-8", errors="ignore"):
            m = re.search(r"(\d+)\s+rules\s+successfully\s+loaded", l, re.I)
            if m: rl_line, rl_cnt = l.strip(), int(m.group(1))
et_f = et_h = et_m = None
for cand in ("/var/lib/suricata/rules/suricata.rules", "/etc/suricata/rules/suricata.rules"):
    if os.path.exists(cand):
        et_f = cand; h = hashlib.sha256()
        with open(cand, "rb") as rf:
            for ch in iter(lambda: rf.read(1 << 20), b""): h.update(ch)
        et_h = h.hexdigest(); et_m = datetime.fromtimestamp(os.path.getmtime(cand), tz=timezone.utc).isoformat(); break
drops = [l.strip() for l in open(os.path.join(cap_dir, "logs", "dumpcap.log"), encoding="utf-8", errors="ignore") if "drop" in l.lower() or "captured" in l.lower()]
with open(os.path.join(cap_dir, "suricata_provenance.json"), "w", encoding="utf-8") as fh:
    json.dump({"suricata_version": suri_ver, "home_net_pinned": "${HOME_NET_PIN}", "target_replicates": ${REPLICATES},
               "rules_loaded_line": rl_line, "rules_loaded_count": rl_cnt, "rules_file_path": et_f,
               "rules_file_sha256": et_h, "rules_file_mtime_utc": et_m, "dumpcap_drop_summary": drops[-5:]}, fh, indent=2)
PYEOF
    echo "✅ Supplement capture complete: ${CAP_DIR}"
    exit 0
}

trap cleanup_and_finalize INT TERM

"$DUMPCAP_BIN" -i "$IFACE" -P -b duration:20 -w "${PCAP_DIR}/seg.pcap" -f "$BPF_FILTER" >"${LOG_DIR}/dumpcap.log" 2>&1 &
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
echo "  STEP 4 SUPPLEMENT: BENIGN-INBOUND + PORTSCAN 3-REPLICATE CAPTURE"
echo "  Attacker/Client IP: ${ATTACKER_IP} | HOME_NET: ${HOME_NET_PIN}"
echo "  Tip: type 'skip' to skip a phase, or 'quit' to finalize cleanly."
echo "========================================================================"

count_attacker_csv_hits() {
    local c
    c=$(grep -hF "${ATTACKER_IP}" "${CSV_DIR}"/*.csv 2>/dev/null | wc -l || true)
    echo "${c:-0}"
}

record_phase() {
    local name="$1"
    local attack_type="$2"
    local family="$3"
    local rep_num="$4"
    local hint="$5"
    [ "$USER_QUIT" -eq 1 ] && return
    echo ""
    echo "── Phase: ${name} (type=${attack_type}, family=${family}, rep=${rep_num}) ──"
    echo "   Command on ${ATTACKER_IP}: ${hint}"
    read -r -p "   Press [ENTER] right BEFORE starting ${name} (or 'skip' / 'quit'): " ans
    if [ "$ans" = "quit" ]; then USER_QUIT=1; return; fi
    [ "$ans" = "skip" ] && return
    local before_hits t0 e0 t1 e1 after_hits delta_hits dur_s
    before_hits="$(count_attacker_csv_hits)"
    t0="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; e0="$(date -u +%s)"
    echo "   ▶ RECORDING ${name} started at ${t0} ..."
    read -r -p "   Press [ENTER] right AFTER ${name} finishes: " _done
    t1="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; e1="$(date -u +%s)"
    dur_s=$((e1 - e0))
    echo "{\"phase\":\"${name}\",\"attack_type\":\"${attack_type}\",\"family\":\"${family}\",\"replicate\":${rep_num},\"duration_s\":${dur_s},\"attacker_ip\":\"${ATTACKER_IP}\",\"start_utc\":\"${t0}\",\"end_utc\":\"${t1}\",\"start_epoch\":${e0},\"end_epoch\":${e1}}" >> "$PHASES_JSONL"
    echo "   ✓ Logged ${name} (${dur_s}s). Waiting 25s to check extracted flows..."
    sleep 25
    after_hits="$(count_attacker_csv_hits)"
    delta_hits=$((after_hits - before_hits))
    if [ "$delta_hits" -gt 0 ]; then
        echo "   ✓ LIVE FLOW CHECK OK: +${delta_hits} flows seen involving ${ATTACKER_IP}!"
    else
        echo "   ⚠ LIVE FLOW CHECK WARNING: 0 new CSV flows seen for ${ATTACKER_IP}! Verify sudo / -Pn / IP!"
    fi
    local rem_gap=$((QUIET_GAP_SEC - 25))
    [ "$rem_gap" -gt 0 ] && echo "   Waiting remaining ${rem_gap}s quiet buffer..." && sleep "$rem_gap"
}

for rep in $(seq 1 "$REPLICATES"); do
    [ "$USER_QUIT" -eq 1 ] && break
    echo ""
    echo "==================== SUPPLEMENT ROUND ${rep} / ${REPLICATES} ===================="
    record_phase "Benign_Inbound_rep${rep}"   "Benign_Inbound"   "Benign_Inbound" "$rep" "for i in 1 2 3 4 5 6; do curl -s http://<TARGET>/ >/dev/null; sleep 10; done; ssh <USER>@<TARGET> 'uname -a; uptime'  (~65s legitimate inbound!)"
    record_phase "PortScan_SYN_rep${rep}"     "PortScan_SYN"     "PortScan"       "$rep" "end=\$((SECONDS+65)); while [ \$SECONDS -lt \$end ]; do sudo nmap -Pn -sS -p 1-1000 <TARGET>; sleep 2; done  (>= 65s, MUST use sudo + -Pn!)"
    record_phase "PortScan_Service_rep${rep}" "PortScan_Service" "PortScan"       "$rep" "end=\$((SECONDS+65)); while [ \$SECONDS -lt \$end ]; do nmap -Pn -sV -sC -p 22,80,110,443,995 <TARGET>; sleep 2; done  (>= 65s, MUST use -Pn!)"
done

cleanup_and_finalize
