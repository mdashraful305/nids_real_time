#!/usr/bin/env bash
# ==============================================================================
# step4_live_optionA/01_capture_benign_lan.sh
# ==============================================================================
# Captures attack-free single-host benign traffic (+ LAN broadcast/multicast)
# ONCE under systemd-inhibit (preventing laptop sleep!) and saves:
#   1. Raw 20s PCAP segments (+ merged capture_full.pcap on clean stop)
#   2. v2 Suricata (-k none, checksum-validation=no, suricata_threshold.conf,
#      pinned HOME_NET) -> suricata/eve.json + suricata_provenance.json
#   3. v1 Default Suricata replay (-k all, NO threshold file, same HOME_NET)
#      on capture_full.pcap -> v1_default_suricata/eve.json (faithful v1 arm!)
#   4. CICFlowMeter 82-feature CSVs (per 20s segment + continuous merged-PCAP
#      boundary check -> boundary_check_merged_flows.csv)
#   5. Live progress + LAN-scanner hygiene alerts every 60s
#
# AUTHORISATION & PRIVACY:
#   Capture ONLY on a network/host you own or are explicitly authorised to monitor.
#   Keep raw PCAP files strictly private.
# ==============================================================================
set -uo pipefail

# Re-exec under systemd-inhibit if logind is available so laptop never sleeps mid-capture
if [ -z "${NIDS_INHIBITED:-}" ] && command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --list >/dev/null 2>&1; then
    export NIDS_INHIBITED=1
    exec systemd-inhibit --what=sleep:idle:handle-lid-switch --who="NIDS_Step4_Capture" --why="Step 4 Option A benign capture" bash "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [ ! -f "${ROOT_DIR}/scripts/pcap_to_flow.py" ]; then
    if [ -f "${ROOT_DIR}/realtime_file/scripts/pcap_to_flow.py" ]; then
        ROOT_DIR="${ROOT_DIR}/realtime_file"
    fi
fi

IFACE="wlp0s20f3"
DURATION_MIN=480                # 8h -> ~720 held-out 20s windows (>= 500 required!)
ROTATE_SEC=20                   # Primary Approach B window unit
OLLAMA_URL="http://localhost:11434"
HOME_NET_PIN="[192.168.1.0/24]" # Pinned live subnet (override with --home-net if different!)
SESSION_NAME="benign_$(date -u +%Y%m%d_%H%M%S)"
NO_FILTER=0

while [ $# -gt 0 ]; do
    case "$1" in
        --iface)        IFACE="$2"; shift 2 ;;
        --duration-min) DURATION_MIN="$2"; shift 2 ;;
        --rotate-sec)   ROTATE_SEC="$2"; shift 2 ;;
        --ollama-url)   OLLAMA_URL="$2"; shift 2 ;;
        --home-net)     HOME_NET_PIN="$2"; shift 2 ;;
        --session)      SESSION_NAME="$2"; shift 2 ;;
        --no-filter)    NO_FILTER=1; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

PY_BIN="${ROOT_DIR}/.venv/bin/python"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3)"
DUMPCAP_BIN="$(command -v dumpcap || true)"
SURICATA_BIN="$(command -v suricata || true)"
MERGECAP_BIN="$(command -v mergecap || true)"

for req in "$DUMPCAP_BIN" "$SURICATA_BIN"; do
    if [ -z "$req" ]; then
        echo "ERROR: dumpcap and suricata must be installed on Ubuntu." >&2
        exit 1
    fi
done

# Pre-flight permission check for dumpcap on IFACE
if ! "$DUMPCAP_BIN" -D 2>/dev/null | grep -q "$IFACE"; then
    echo "ERROR: dumpcap cannot access interface '${IFACE}' (check wireshark group / setcap)." >&2
    "$DUMPCAP_BIN" -D 2>&1 || true
    exit 1
fi

CAP_DIR="${SCRIPT_DIR}/captures/${SESSION_NAME}"
PCAP_DIR="${CAP_DIR}/pcaps"
SURI_IN="${CAP_DIR}/suri_in"
SURI_OUT="${CAP_DIR}/suricata"
V1_SURI_OUT="${CAP_DIR}/v1_default_suricata"
CSV_DIR="${CAP_DIR}/cicflow_csv"
LOG_DIR="${CAP_DIR}/logs"
mkdir -p "$PCAP_DIR" "$SURI_IN" "$SURI_OUT" "$V1_SURI_OUT" "$CSV_DIR" "$LOG_DIR"

# Exclude only loopback & local NIDS/Ollama control ports so real benign WAN + LAN
# traffic is captured (note: v1's print_capture_filter.py drops all WAN traffic for
# Cloudflare-tunnel Ollama and MUST NOT be used for benign single-host capture!).
BPF_FILTER=""
if [ "$NO_FILTER" -eq 0 ]; then
    BPF_FILTER="not (host 127.0.0.1 or port 5000 or port 5001 or port 11434)"
fi

THRESH_CONF="${ROOT_DIR}/config/suricata_threshold.conf"
START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
DURATION_SEC=$((DURATION_MIN * 60))

echo "========================================================================"
echo "  STEP 4 OPTION A — SINGLE-HOST BENIGN CAPTURE (v1 & v2 Shared Data)"
echo "========================================================================"
echo "  Session      : ${SESSION_NAME}"
echo "  Output dir   : ${CAP_DIR}"
echo "  Interface    : ${IFACE} (Wi-Fi single-host + LAN broadcast)"
echo "  Target time  : ${DURATION_MIN} min (~$((DURATION_MIN * 3 / 2)) held-out 20s windows)"
echo "  Pinned HOME  : ${HOME_NET_PIN}"
echo "  Sleep Guard  : ${NIDS_INHIBITED:+systemd-inhibit active}"
echo "  BPF filter   : ${BPF_FILTER:-<none>}"
echo "  Disk free    : $(df -h "$CAP_DIR" | awk 'NR==2 {print $4 " available on " $6}')"
echo "  HYGIENE RULE : Run NO attacker! Keep raw PCAPs strictly private."
echo "========================================================================"

DUMPCAP_PID=""
SURI_PID=""
WORKER_PID=""
STOPPING=0

cleanup_and_finalize() {
    [ "$STOPPING" -eq 1 ] && return
    STOPPING=1
    echo ""
    echo "[$(date -u +%H:%M:%SZ)] Stopping capture cleanly & draining final PCAPs..."
    [ -n "$DUMPCAP_PID" ] && kill -INT "$DUMPCAP_PID" 2>/dev/null || true
    sleep 2
    [ -n "$DUMPCAP_PID" ] && kill -TERM "$DUMPCAP_PID" 2>/dev/null || true
    [ -n "$DUMPCAP_PID" ] && wait "$DUMPCAP_PID" 2>/dev/null || true

    touch "${CAP_DIR}/.capture_stopped"
    if [ -n "$WORKER_PID" ]; then
        echo "  Waiting for flow extraction worker (PID $WORKER_PID) to finish..."
        wait "$WORKER_PID" 2>/dev/null || true
    fi

    for _i in $(seq 1 60); do
        rem=$(find "$SURI_IN" -maxdepth 1 -name '*.pcap*' ! -name '*.tmp' 2>/dev/null | wc -l)
        [ "$rem" -eq 0 ] && break
        sleep 1
    done
    sleep 2
    [ -n "$SURI_PID" ] && kill -TERM "$SURI_PID" 2>/dev/null || true
    wait "$SURI_PID" 2>/dev/null || true

    # Merge raw PCAPs -> capture_full.pcap, replay v1 default Suricata (-k all, stream.checksum-validation=yes,
    # NO threshold file), and extract continuous unsplit flows for segment-boundary check!
    shopt -s nullglob
    segs=("${PCAP_DIR}"/seg_*.pcap)
    if [ ${#segs[@]} -gt 0 ]; then
        if [ -n "$MERGECAP_BIN" ]; then
            echo "  Merging ${#segs[@]} PCAP segments into capture_full.pcap..."
            "$MERGECAP_BIN" -F pcap -w "${CAP_DIR}/capture_full.pcap" "${segs[@]}" 2>"${LOG_DIR}/mergecap.log" || true

            bnd_segs=("${segs[@]:0:60}")
            "$MERGECAP_BIN" -F pcap -w "${CAP_DIR}/boundary_check_continuous.pcap" "${bnd_segs[@]}" 2>>"${LOG_DIR}/mergecap.log" || true
            if [ -f "${CAP_DIR}/boundary_check_continuous.pcap" ]; then
                echo "  Extracting continuous unsplit flows for segment-boundary check (${#bnd_segs[@]} segs)..."
                "$PY_BIN" "${ROOT_DIR}/scripts/pcap_to_flow.py" "${CAP_DIR}/boundary_check_continuous.pcap" "${CAP_DIR}/boundary_check_merged_flows.csv" >/dev/null 2>&1 || true
            fi
        else
            echo "  ⚠ WARNING: mergecap not installed; skipping capture_full.pcap merge and replaying PCAP dir directly for v1 Suricata."
        fi

        V1_REPLAY_SRC="${PCAP_DIR}"
        [ -f "${CAP_DIR}/capture_full.pcap" ] && V1_REPLAY_SRC="${CAP_DIR}/capture_full.pcap"
        echo "  ⏳ Running v1 default Suricata replay (-k all, pcap-file.checksum-checks=yes, stream.checksum-validation=yes, NO threshold file) on ${V1_REPLAY_SRC}..."
        echo "     (No live progress bar; please wait for completion — Ctrl-C is ignored during finalization)"
        "$SURICATA_BIN" -k all \
            -c /etc/suricata/suricata.yaml \
            -r "$V1_REPLAY_SRC" \
            -l "$V1_SURI_OUT" \
            --set unix-command.enabled=no \
            --set pcap-file.checksum-checks=yes \
            --set stream.checksum-validation=yes \
            --set "vars.address-groups.HOME_NET=${HOME_NET_PIN}" \
            >"${LOG_DIR}/v1_suricata_replay.log" 2>&1 || true
        echo "  ✓ v1 default Suricata replay finished."
    fi

    echo "=== dumpcap capture / packet-drop summary ==="
    grep -iE 'drop|captured' "${LOG_DIR}/dumpcap.log" || echo "  (no drop lines reported in dumpcap.log)"

    END_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    "$PY_BIN" - <<PYEOF
import glob, hashlib, json, os, re, subprocess
from datetime import datetime, timezone

cap_dir = "${CAP_DIR}"
suri_bin = "${SURICATA_BIN}"
csvs = sorted(glob.glob(os.path.join(cap_dir, "cicflow_csv", "*.csv")))
n_flows = 0
for p in csvs:
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        n_flows += max(0, sum(1 for _ in f) - 1)

def _count_eve_alerts(p):
    n = 0
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if '"event_type":"alert"' in line or '"event_type": "alert"' in line:
                    n += 1
    return n

n_alerts_v2 = _count_eve_alerts(os.path.join(cap_dir, "suricata", "eve.json"))
n_alerts_v1 = _count_eve_alerts(os.path.join(cap_dir, "v1_default_suricata", "eve.json"))

# Record Suricata build-info, pinned HOME_NET, ET rules file hash/mtime, and loaded rule count
# (searching BOTH suricata/suricata.log AND logs/suricata_stdout.log!)
suri_ver = subprocess.run([suri_bin, "-V"], capture_output=True, text=True).stdout.strip()
suri_bi  = subprocess.run([suri_bin, "--build-info"], capture_output=True, text=True).stdout.strip()
rules_loaded_line = ""
rules_loaded_count = None
for lp in (os.path.join(cap_dir, "suricata", "suricata.log"), os.path.join(cap_dir, "logs", "suricata_stdout.log")):
    if os.path.exists(lp):
        for line in open(lp, encoding="utf-8", errors="ignore"):
            m = re.search(r"(\d+)\s+rules\s+successfully\s+loaded", line, re.I)
            if m:
                rules_loaded_line = line.strip()
                rules_loaded_count = int(m.group(1))
            elif (not rules_loaded_line) and ("rule files processed" in line.lower()):
                rules_loaded_line = line.strip()

et_rule_file = None
et_sha256 = None
et_mtime_utc = None
for cand in ("/var/lib/suricata/rules/suricata.rules", "/etc/suricata/rules/suricata.rules", "/etc/suricata/rules/emerging-all.rules"):
    if os.path.exists(cand):
        et_rule_file = cand
        h = hashlib.sha256()
        with open(cand, "rb") as rf:
            for chunk in iter(lambda: rf.read(1 << 20), b""):
                h.update(chunk)
        et_sha256 = h.hexdigest()
        et_mtime_utc = datetime.fromtimestamp(os.path.getmtime(cand), tz=timezone.utc).isoformat()
        break

drop_lines = []
dlog = os.path.join(cap_dir, "logs", "dumpcap.log")
if os.path.exists(dlog):
    for l in open(dlog, encoding="utf-8", errors="ignore"):
        if "drop" in l.lower() or "packets captured" in l.lower():
            drop_lines.append(l.strip())

prov = {
    "suricata_version": suri_ver,
    "home_net_pinned": "${HOME_NET_PIN}",
    "rules_loaded_line": rules_loaded_line,
    "rules_loaded_count": rules_loaded_count,
    "step3_reference_rule_count": 53607,
    "rules_file_path": et_rule_file,
    "rules_file_sha256": et_sha256,
    "rules_file_mtime_utc": et_mtime_utc,
    "v2_flags": "-k none + pcap-file.checksum-checks=no + stream.checksum-validation=no + suricata_threshold.conf",
    "v1_replay_flags": "-k all + pcap-file.checksum-checks=yes + stream.checksum-validation=yes + NO threshold file",
    "dumpcap_drop_summary": drop_lines[-5:],
    "build_info_excerpt": suri_bi[:1500],
}
with open(os.path.join(cap_dir, "suricata_provenance.json"), "w", encoding="utf-8") as fh:
    json.dump(prov, fh, indent=2)

meta = {
    "session": "${SESSION_NAME}",
    "mode": "single_host_benign_only_optionA",
    "interface": "${IFACE}",
    "home_net_pinned": "${HOME_NET_PIN}",
    "bpf_filter": "${BPF_FILTER}",
    "rotate_sec": ${ROTATE_SEC},
    "target_duration_min": ${DURATION_MIN},
    "start_utc": "${START_UTC}",
    "end_utc": "${END_UTC}",
    "pcap_segments": len(glob.glob(os.path.join(cap_dir, "pcaps", "seg_*.pcap"))),
    "cicflow_csv_files": len(csvs),
    "total_flows_extracted": n_flows,
    "suricata_v2_knone_raw_alerts": n_alerts_v2,
    "suricata_v1_default_kall_alerts": n_alerts_v1,
    "suricata_rules_loaded": rules_loaded_count,
    "boundary_check_csv_ready": os.path.exists(os.path.join(cap_dir, "boundary_check_merged_flows.csv")),
}
with open(os.path.join(cap_dir, "capture_meta.json"), "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
print("========================================================================")
print("  CAPTURE + v1 DEFAULT SURICATA REPLAY COMPLETE!")
print(json.dumps(meta, indent=2))
print("========================================================================")
PYEOF
    exit 0
}

trap cleanup_and_finalize INT TERM

DUMPCAP_CMD=("$DUMPCAP_BIN" -i "$IFACE" -P -b "duration:${ROTATE_SEC}" -w "${PCAP_DIR}/seg.pcap")
[ -n "$BPF_FILTER" ] && DUMPCAP_CMD+=(-f "$BPF_FILTER")
"${DUMPCAP_CMD[@]}" >"${LOG_DIR}/dumpcap.log" 2>&1 &
DUMPCAP_PID=$!
echo "  ▶ dumpcap started (PID $DUMPCAP_PID)"

"$PY_BIN" -u - <<PYEOF >"${LOG_DIR}/capture_worker.log" 2>&1 &
import csv, glob, os, shutil, subprocess, time
from collections import defaultdict

pcap_dir, suri_in, csv_dir, cap_dir = "${PCAP_DIR}", "${SURI_IN}", "${CSV_DIR}", "${CAP_DIR}"
py_bin = "${PY_BIN}"
p2f = os.path.join("${ROOT_DIR}", "scripts", "pcap_to_flow.py")
seen = set()
tot_flows = 0
n_segs = 0
t_last_stat = time.time()

def _process_seg(p):
    global tot_flows, n_segs
    if os.path.getsize(p) <= 24:
        return
    base = os.path.basename(p)
    tmp_s = os.path.join(suri_in, base + ".tmp")
    shutil.copy2(p, tmp_s); os.replace(tmp_s, os.path.join(suri_in, base))
    out_csv = os.path.join(csv_dir, base.replace(".pcap", "_flows.csv"))
    res = subprocess.run([py_bin, p2f, p, out_csv], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode == 0 and os.path.exists(out_csv):
        src_ports = defaultdict(set)
        rows = 0
        with open(out_csv, "r", encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f):
                rows += 1
                sip = r.get("src_ip") or r.get("Src IP") or ""
                dp  = r.get("dst_port") or r.get("Destination Port") or ""
                if sip and dp:
                    src_ports[sip].add(dp)
        tot_flows += rows
        n_segs += 1
        for sip, dpset in src_ports.items():
            if len(dpset) >= 15:
                print(f"  [HYGIENE WARN] {base}: host {sip} contacted {len(dpset)} distinct dst_ports!", flush=True)
    else:
        print(f"  [WARN] pcap_to_flow failed on {base}: {res.stderr.strip()[:200]}", flush=True)

while True:
    stopped = os.path.exists(os.path.join(cap_dir, ".capture_stopped"))
    files = sorted(glob.glob(os.path.join(pcap_dir, "seg_*.pcap")))
    ready = files if stopped else files[:-1]
    for p in ready:
        if p in seen:
            continue
        seen.add(p)
        _process_seg(p)
    if time.time() - t_last_stat >= 60:
        print(f"  [PROGRESS] active_segs={n_segs} | est_heldout_20s={n_segs//2} | total_flows={tot_flows:,}", flush=True)
        t_last_stat = time.time()
    if stopped:
        break
    time.sleep(1.0)
print(f"  [DONE] Final worker totals: active_segs={n_segs} | total_flows={tot_flows:,}", flush=True)
PYEOF
WORKER_PID=$!
echo "  ▶ flow+hygiene worker started (PID $WORKER_PID)"

echo "  ⏳ Waiting for first ${ROTATE_SEC}s PCAP segment before starting Suricata..."
for _i in $(seq 1 $((ROTATE_SEC + 15))); do
    first=$(find "$SURI_IN" -maxdepth 1 -name 'seg_*.pcap' 2>/dev/null | head -n 1)
    [ -n "$first" ] && break
    sleep 1
done

SURI_CMD=(
    "$SURICATA_BIN" -k none
    -c /etc/suricata/suricata.yaml
    -r "$SURI_IN"
    --pcap-file-continuous --pcap-file-delete
    -l "$SURI_OUT"
    --set unix-command.enabled=no
    --set pcap-file.checksum-checks=no
    --set stream.checksum-validation=no
    --set "vars.address-groups.HOME_NET=${HOME_NET_PIN}"
)
[ -f "$THRESH_CONF" ] && SURI_CMD+=(--set "threshold-file=${THRESH_CONF}")
"${SURI_CMD[@]}" >"${LOG_DIR}/suricata_stdout.log" 2>&1 &
SURI_PID=$!
echo "  ▶ v2 Suricata (-k none, HOME_NET=${HOME_NET_PIN}) started (PID $SURI_PID)"

START_EPOCH=$(date +%s)
while true; do
    NOW=$(date +%s)
    if [ $((NOW - START_EPOCH)) -ge "$DURATION_SEC" ]; then
        echo "  ✓ Reached target duration (${DURATION_MIN} min)."
        cleanup_and_finalize
    fi
    sleep 30
    tail -n 3 "${LOG_DIR}/capture_worker.log" 2>/dev/null | sed 's/^/    /' || true
done
