#!/usr/bin/env bash
# ==============================================================================
# step4_live_optionA/01b_benign_workload_helper.sh
# ==============================================================================
# LIGHT optional supplement for benign capture — NOT a replacement for real user
# activity! Use real browsing, video streaming, `apt update`, `git fetch`, and
# normal SSH for MOST of your 6–8 hour capture so traffic is genuinely diverse.
#
# This helper logs every synthetic request it makes into --log-file
# (benign_helper_log.jsonl) so 02_eval_benign_v1_vs_v2.py transparently reports
# the exact fraction of traffic attributable to this helper.
#
# Usage:
#   bash step4_live_optionA/01b_benign_workload_helper.sh \
#       --duration-min 480 \
#       --log-file step4_live_optionA/captures/<SESSION>/benign_helper_log.jsonl
# ==============================================================================
set -uo pipefail

DURATION_MIN=480
LOG_FILE="benign_helper_log.jsonl"
LOCAL_HTTP=""
while [ $# -gt 0 ]; do
    case "$1" in
        --duration-min) DURATION_MIN="$2"; shift 2 ;;
        --log-file)     LOG_FILE="$2"; shift 2 ;;
        --local-http)   LOCAL_HTTP="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

mkdir -p "$(dirname "$LOG_FILE")" 2>/dev/null || true
DOMAINS=(
    "www.wikipedia.org" "en.wikipedia.org" "www.github.com" "api.github.com"
    "www.python.org" "pypi.org" "ubuntu.com" "archive.ubuntu.com"
    "www.mozilla.org" "www.cloudflare.com" "www.bbc.com" "news.ycombinator.com"
    "www.kernel.org" "www.debian.org" "www.ietf.org" "www.w3.org"
    "docs.python.org" "www.stackoverflow.com" "www.arxiv.org" "scholar.google.com"
)

END_EPOCH=$(( $(date +%s) + DURATION_MIN * 60 ))
echo "▶ Light benign supplement running for ${DURATION_MIN} min (logging to ${LOG_FILE})..."
echo "  Reminder: please ALSO browse, stream video, run git/apt/SSH normally so real user traffic dominates!"
REQ_COUNT=0
while [ "$(date +%s)" -lt "$END_EPOCH" ]; do
    D="${DOMAINS[$((RANDOM % ${#DOMAINS[@]}))]}"
    TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    getent hosts "$D" >/dev/null 2>&1 || true
    # Mix full GET (small pages) and HEAD with realistic spacing (3–8s pause)
    if [ $((RANDOM % 2)) -eq 0 ]; then
        curl -sS -o /dev/null --max-time 8 "https://${D}/" >/dev/null 2>&1 || true
        METH="GET"
    else
        curl -sS -o /dev/null --max-time 6 -I "https://${D}/" >/dev/null 2>&1 || true
        METH="HEAD"
    fi
    REQ_COUNT=$((REQ_COUNT + 1))
    echo "{\"ts_utc\":\"${TS}\",\"method\":\"${METH}\",\"domain\":\"${D}\"}" >> "$LOG_FILE"
    if [ -n "$LOCAL_HTTP" ] && [ $((REQ_COUNT % 5)) -eq 0 ]; then
        curl -sS -o /dev/null --max-time 4 "${LOCAL_HTTP}" >/dev/null 2>&1 || true
        REQ_COUNT=$((REQ_COUNT + 1))
        echo "{\"ts_utc\":\"${TS}\",\"method\":\"GET\",\"domain\":\"local_http\"}" >> "$LOG_FILE"
    fi
    sleep $(( (RANDOM % 6) + 3 ))
done
echo "✓ Light benign supplement finished (${REQ_COUNT} logged requests -> ${LOG_FILE})."
