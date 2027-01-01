#!/usr/bin/env bash
# Item 6 (Post Hoc / Exploratory): tcpreplay throughput stress test.
# Checks the tools, picks the project's Python and starts 06_tcpreplay_stress_test.py.
#
#   sudo bash post_hoc_analyses/linux_testbed_scripts/06_tcpreplay_stress_test.sh --quick   # trial, about 5 min
#   sudo bash post_hoc_analyses/linux_testbed_scripts/06_tcpreplay_stress_test.sh           # full run, about 1 h
#   sudo bash post_hoc_analyses/linux_testbed_scripts/06_tcpreplay_stress_test.sh --full-capture   # whole capture once at 10 Mbps, 3 times
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"

[ "$(id -u)" -eq 0 ] || { echo "ERROR: run this with sudo (it creates a virtual network cable)." >&2; exit 1; }
missing=()
for c in tcpreplay dumpcap suricata ip; do command -v "$c" >/dev/null || missing+=("$c"); done
if [ ${#missing[@]} -gt 0 ]; then
  echo "ERROR: not installed: ${missing[*]}" >&2
  echo "Install with: sudo apt-get install -y tcpreplay wireshark-common suricata iproute2" >&2
  exit 1
fi
PY="${REPO}/realtime_file/.venv/bin/python"
[ -x "$PY" ] || PY="${REPO}/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
echo "Python: $PY"
"$PY" -c "import numpy, pandas, xgboost, joblib, psutil, cicflowmeter" \
  || { echo "ERROR: $PY lacks a package named above. Install it with: $PY -m pip install <package>" >&2; exit 1; }
exec "$PY" "${HERE}/06_tcpreplay_stress_test.py" "$@"
