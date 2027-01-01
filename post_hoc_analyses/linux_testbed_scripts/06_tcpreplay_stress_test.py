#!/usr/bin/env python3
"""
Item 6 (Post Hoc / Exploratory): throughput stress test on the defender laptop.

A recorded capture is replayed at increasing speeds through a virtual cable (veth pair) inside
its own network namespace, so no packet reaches the real network. During each replay these run
at the same time on the receiving end:
  - dumpcap, writing 20 s segments as in the live captures
  - Suricata 7 on the live interface, checksum validation off
  - flow extraction (scripts/pcap_to_flow.py) and frozen Role 1 scoring of each closed segment

Measured per run: packets sent, delivered and captured; packets dropped by Suricata; CPU and
memory; and the delay from the end of a 20 s segment to its Role 1 result.

Limits to state with the results:
  - tcpreplay runs on the same laptop and uses part of its CPU.
  - A virtual cable is not a Wi-Fi card, so this tests the host's processing, not the radio link.
  - Role 3 is not included.

Start it through 06_tcpreplay_stress_test.sh.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RT = os.path.join(REPO, "realtime_file")
if not os.path.exists(os.path.join(RT, "scripts", "pcap_to_flow.py")):
    RT = REPO  # layout where src/, scripts/ and config/ sit in the repository root
DEFAULT_PCAP = os.path.join(REPO, "step4_live_optionA", "captures", "v2_attacks_20261209_rep3", "capture_full.pcap")
THRESHOLD_CONF = os.path.join(RT, "config", "suricata_threshold.conf")
RULES = "/var/lib/suricata/rules/suricata.rules"
NS, TX, RX = "nids_stress", "veth_tx", "veth_rx"
NAN = float("nan")


# ---------------------------------------------------------------- parsing
def scan_pcap(path):
    """Packets, captured bytes and largest frame of a classic PCAP file."""
    with open(path, "rb") as f:
        head = f.read(24)
        magic = head[:4]
        if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
            end = "<"
        elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            end = ">"
        else:
            raise SystemExit(f"ERROR: {path} is not a classic PCAP. Convert it with: editcap -F pcap IN OUT")
        linktype = struct.unpack(end + "I", head[20:24])[0] & 0xFFFF
        n = total = biggest = 0
        rec = struct.Struct(end + "IIII")
        while True:
            h = f.read(16)
            if len(h) < 16:
                break
            caplen = rec.unpack(h)[2]
            f.seek(caplen, 1)
            n += 1
            total += caplen
            biggest = max(biggest, caplen)
    if n == 0:
        raise SystemExit(f"ERROR: {path} contains no packets")
    if linktype != 1:
        raise SystemExit(f"ERROR: {path} has link type {linktype}; an Ethernet capture (1) is needed")
    return n, total, biggest


def parse_tcpreplay(txt):
    def num(pat):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else NAN
    return {"sent": num(r"Successful packets:\s+(\d+)"), "failed": num(r"Failed packets:\s+(\d+)"),
            "mbps": num(r"Rated:\s+[\d.]+\s+Bps,\s+([\d.]+)\s+Mbps"),
            "pps": num(r"Rated:.*?([\d.]+)\s+pps")}


def parse_dumpcap(txt):
    cap = re.findall(r"Packets captured:\s*(\d+)", txt)
    drp = re.search(r"Packets received/dropped on interface[^\n]*?:\s*(\d+)/(\d+)", txt)
    captured = float(cap[-1]) if cap else (float(drp.group(1)) if drp else NAN)
    return captured, (float(drp.group(2)) if drp else NAN)


def parse_suricata(stats_txt, log_txt):
    """Final packets and drops seen by Suricata: stats.log first, then the shutdown line in suricata.log."""
    def last(counter):
        v = re.findall(rf"^{re.escape(counter)}\s*\|\s*Total\s*\|\s*(\d+)", stats_txt, re.M)
        return float(v[-1]) if v else NAN
    pkts, drops = last("capture.kernel_packets"), last("capture.kernel_drops")
    m = re.findall(r"packets:\s*(\d+),\s*drops:\s*(\d+)", log_txt)
    if m:
        return float(m[-1][0]), float(m[-1][1])
    if pkts == pkts and drops != drops:
        drops = 0.0  # Suricata omits counters that stayed at zero
    return pkts, drops


def read(path):
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read()
    except FileNotFoundError:
        return ""


# ---------------------------------------------------------------- system helpers
def ns_cmd(*cmd):
    return ["ip", "netns", "exec", NS, *cmd]


def remove_cable():
    subprocess.run(["ip", "netns", "del", NS], stderr=subprocess.DEVNULL)


def create_cable(mtu):
    remove_cable()
    subprocess.run(["ip", "netns", "add", NS], check=True)
    # No IPv6, so the kernel adds no packets of its own.
    subprocess.run(ns_cmd("sysctl", "-qw", "net.ipv6.conf.all.disable_ipv6=1", "net.ipv6.conf.default.disable_ipv6=1"), check=True)
    subprocess.run(["ip", "-n", NS, "link", "add", TX, "type", "veth", "peer", "name", RX], check=True)
    for i in (TX, RX):
        subprocess.run(["ip", "-n", NS, "link", "set", i, "mtu", str(mtu), "up"], check=True)


def rx_packets():
    out = subprocess.run(["ip", "-n", NS, "-j", "-s", "link", "show", RX], capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)[0]["stats64"]["rx"]["packets"])


def interrupt(proc, wait_s):
    """Ctrl+C, so the tool prints its final counters; kill only if it does not stop."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(wait_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def suricata_cmd(log_dir):
    return ns_cmd("suricata", "-k", "none", "-c", "/etc/suricata/suricata.yaml", "-i", RX, "-l", log_dir,
                  "--set", "unix-command.enabled=no", "--set", "stream.checksum-validation=no",
                  # wider than the lab LAN because --unique-ip shifts the addresses on every loop
                  "--set", "vars.address-groups.HOME_NET=[192.168.0.0/16]",
                  "--set", f"threshold-file={THRESHOLD_CONF}")


def dumpcap_cmd(seg_dir, seg_s):
    # Same options and default buffer as the live captures.
    return ns_cmd("dumpcap", "-i", RX, "-P", "-b", f"duration:{seg_s}", "-w", os.path.join(seg_dir, "seg.pcap"))


def tcpreplay_cmd(pcap, mbps, loops, duration, full=False):
    if full:  # exactly one pass from the first packet to the last
        return ns_cmd("tcpreplay", f"--intf1={TX}", f"--mbps={mbps}", "--loop=1", "--preload-pcap", pcap)
    # --unique-ip makes each loop a new set of flows instead of retransmissions of the first.
    return ns_cmd("tcpreplay", f"--intf1={TX}", f"--mbps={mbps}", f"--loop={loops}", f"--duration={duration}",
                  "--preload-pcap", "--unique-ip", pcap)


def extract_cmd(seg, csv):
    return [sys.executable, os.path.join(RT, "scripts", "pcap_to_flow.py"), seg, csv]


# ---------------------------------------------------------------- load monitor and segment worker
class Monitor(threading.Thread):
    """CPU of the whole laptop and CPU/RSS per tool, twice a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.procs, self.rows, self.halt = {}, [], threading.Event()

    def add(self, name, pid):
        try:
            p = psutil.Process(pid)
            p.cpu_percent(None)
            self.procs[name] = p
        except psutil.Error:
            pass

    def run(self):
        psutil.cpu_percent(None)
        while not self.halt.wait(0.5):
            row = {"t": time.time(), "cpu": psutil.cpu_percent(None), "ram_used_mb": psutil.virtual_memory().used / 2**20}
            for name, p in list(self.procs.items()):
                try:
                    row[name + "_cpu"], row[name + "_rss_mb"] = p.cpu_percent(None), p.memory_info().rss / 2**20
                except psutil.Error:
                    pass
            self.rows.append(row)


class SegmentWorker(threading.Thread):
    """Extracts and scores each closed segment in order, as a deployed pipeline would."""

    def __init__(self, seg_dir, ev, score, capture_alive):
        super().__init__(daemon=True)
        self.seg_dir, self.ev, self.score, self.capture_alive = seg_dir, ev, score, capture_alive
        self.closed, self.results, self.errors = {}, [], []
        self.halt, self.child = threading.Event(), None

    def note_closed(self):
        segs = sorted(glob.glob(os.path.join(self.seg_dir, "seg_*.pcap")))
        alive = self.capture_alive()
        for s in (segs[:-1] if alive else segs):  # the newest file is still being written
            self.closed.setdefault(s, time.time())
        return alive

    def run(self):
        done = set()
        watcher = threading.Thread(target=self._watch, daemon=True)
        watcher.start()
        while not self.halt.is_set():
            todo = [s for s in sorted(self.closed) if s not in done]
            if not todo:
                if not watcher.is_alive():
                    return
                time.sleep(0.1)
                continue
            seg = todo[0]
            done.add(seg)
            try:
                self._process(seg)
            except Exception as exc:  # recorded, and makes the run invalid
                if not self.halt.is_set():
                    self.errors.append(f"{os.path.basename(seg)}: {exc}")

    def _watch(self):
        while not self.halt.is_set():
            if not self.note_closed():
                self.note_closed()
                return
            time.sleep(0.1)

    def _process(self, seg):
        size = os.path.getsize(seg)
        if size <= 24:
            return
        t0 = time.time()
        csv = seg[:-5] + "_flows.csv"
        self.child = subprocess.Popen(extract_cmd(seg, csv), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out, _ = self.child.communicate()
        if self.halt.is_set():
            return
        if self.child.returncode != 0 or not os.path.exists(csv):
            raise RuntimeError("flow extraction failed: " + out.strip()[-200:])
        t1 = time.time()
        df = self.ev.load_captured_flows(csv)
        p = self.score(df)
        t2 = time.time()
        if len(p) != len(df) or not np.isfinite(p).all():
            raise RuntimeError("Role 1 returned missing scores")
        self.results.append({"segment": os.path.basename(seg), "mb": size / 1e6, "packets": scan_pcap(seg)[0], "flows": len(df),
                             "queue_wait_s": t0 - self.closed[seg],
                             "distinct_scores": int(len(np.unique(p))), "extract_s": t1 - t0, "role1_s": t2 - t1,
                             "delay_s": t2 - self.closed[seg]})

    def stop(self):
        self.halt.set()
        if self.child and self.child.poll() is None:
            self.child.kill()


# ---------------------------------------------------------------- one run
def one_run(a, mbps, rep, ev, score, pcap_bytes, run_dir):
    seg_dir, sur_dir = os.path.join(run_dir, "segments"), os.path.join(run_dir, "suricata")
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(seg_dir)
    os.makedirs(sur_dir)
    problems, procs, logs = [], [], []
    seconds = pcap_bytes * 8 / (mbps * 1e6) if a.full_capture else a.duration

    def start(cmd, log):
        fh = open(os.path.join(run_dir, log), "w")
        logs.append(fh)
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        procs.append(p)
        return p

    mon = worker = None
    try:
        sur = start(suricata_cmd(sur_dir), "suricata_stdout.log")
        t0 = time.time()
        while "ngine started" not in read(os.path.join(run_dir, "suricata_stdout.log")) + read(os.path.join(sur_dir, "suricata.log")):
            if sur.poll() is not None or time.time() - t0 > a.suricata_wait:
                raise SystemExit(f"ERROR: Suricata did not start. See {run_dir}/suricata_stdout.log")
            time.sleep(0.5)
        cap = start(dumpcap_cmd(seg_dir, a.segment), "dumpcap.log")
        time.sleep(2)
        if cap.poll() is not None:
            raise SystemExit(f"ERROR: dumpcap did not start. See {run_dir}/dumpcap.log")

        rx0 = rx_packets()
        mon = Monitor()
        mon.add("dumpcap", cap.pid)
        mon.add("suricata", sur.pid)
        worker = SegmentWorker(seg_dir, ev, score, lambda: cap.poll() is None)
        worker.start()
        loops = math.ceil(mbps * 1e6 * a.duration / 8 / pcap_bytes) + 1
        rep_p = start(tcpreplay_cmd(a.pcap, mbps, loops, a.duration, a.full_capture), "tcpreplay.log")
        mon.add("tcpreplay", rep_p.pid)
        mon.start()
        try:
            rep_p.wait(seconds * 3 + 60)
        except subprocess.TimeoutExpired:
            interrupt(rep_p, 10)
            problems.append("tcpreplay did not finish in time")
        mon.halt.set()
        mon.join()
        time.sleep(2)
        delivered = rx_packets() - rx0
        interrupt(cap, 30)
        interrupt(sur, 90)
        worker.join(a.drain)  # let the pipeline catch up, within a limit
        if worker.is_alive():
            worker.stop()
            worker.join(10)
    finally:
        if mon:
            mon.halt.set()
        if worker:
            worker.stop()
        for p in procs:
            interrupt(p, 10)
        for fh in logs:
            fh.close()

    t = parse_tcpreplay(read(os.path.join(run_dir, "tcpreplay.log")))
    captured, dc_drop = parse_dumpcap(read(os.path.join(run_dir, "dumpcap.log")))
    s_pkts, s_drop = parse_suricata(read(os.path.join(sur_dir, "stats.log")),
                                    read(os.path.join(sur_dir, "suricata.log")) + read(os.path.join(run_dir, "suricata_stdout.log")))
    load = pd.DataFrame(mon.rows)
    load.to_csv(os.path.join(run_dir, "load.csv"), index=False)
    seg = pd.DataFrame(worker.results)
    seg.to_csv(os.path.join(run_dir, "segments.csv"), index=False)

    # Anything missing makes the run invalid. It is never written as zero.
    if not t["sent"] > 0 or t["mbps"] != t["mbps"]:
        problems.append("tcpreplay counters missing")
    elif t["failed"] > 0:
        problems.append(f"tcpreplay failed to send {int(t['failed'])} packets")
    if a.full_capture and t["sent"] == t["sent"] and t["sent"] != a.capture_packets:
        problems.append(f"sent {int(t['sent'])} packets, but the capture has {a.capture_packets}")
    if captured != captured:
        problems.append("dumpcap counters missing")
    elif captured > t["sent"]:
        problems.append("more packets captured than sent")
    if not s_pkts > 0:
        problems.append("Suricata counters missing")
    if len(load) < 5:
        problems.append("too few load samples")
    problems += worker.errors
    n_closed = sum(os.path.getsize(s) > 24 for s in worker.closed if os.path.exists(s))
    if n_closed == 0:
        problems.append("no segment was captured")
    if len(seg) and seg["flows"].sum() > 50 and seg["distinct_scores"].max() < 2:
        problems.append("Role 1 gave one identical score for every flow")

    col = lambda c, f: float(getattr(load[c], f)()) if c in load else NAN
    med = lambda c, f="median": float(getattr(seg[c], f)()) if len(seg) else NAN
    row = {
        "target_mbps": mbps, "rep": rep, "valid": not problems, "actual_mbps": t["mbps"], "actual_pps": t["pps"],
        "rate_reached": bool(t["mbps"] >= 0.95 * mbps), "sent": t["sent"], "delivered_to_interface": delivered,
        "captured": captured, "capture_loss_pct": 100 * (t["sent"] - captured) / t["sent"] if t["sent"] > 0 else NAN,
        "dumpcap_reported_drops": dc_drop, "suricata_packets": s_pkts, "suricata_drops": s_drop,
        "suricata_drop_pct": 100 * s_drop / s_pkts if s_pkts > 0 else NAN,
        "cpu_mean_pct": col("cpu", "mean"), "cpu_max_pct": col("cpu", "max"),
        "ram_used_peak_mb": col("ram_used_mb", "max"),
        "suricata_rss_peak_mb": col("suricata_rss_mb", "max"), "dumpcap_rss_peak_mb": col("dumpcap_rss_mb", "max"),
        "suricata_cpu_mean_1core_pct": col("suricata_cpu", "mean"), "dumpcap_cpu_mean_1core_pct": col("dumpcap_cpu", "mean"),
        "tcpreplay_cpu_mean_1core_pct": col("tcpreplay_cpu", "mean"),
        "segments_closed": n_closed, "segments_scored": len(seg), "flows_scored": int(seg["flows"].sum()) if len(seg) else 0,
        "extract_s_median": med("extract_s"), "role1_s_median": med("role1_s"),
        "delay_s_median": med("delay_s"), "delay_s_max": med("delay_s", "max"),
        "all_segments_scored": bool(n_closed > 0 and len(seg) == n_closed), "problems": "; ".join(problems),
    }
    shutil.rmtree(seg_dir, ignore_errors=True)  # large; the source capture is untouched
    for big in ("eve.json", "fast.log"):
        if os.path.exists(os.path.join(sur_dir, big)):
            os.remove(os.path.join(sur_dir, big))
    return row


def summarize(df):
    out = []
    for r, g in df.groupby("target_mbps"):
        v = g[g["valid"]]
        row = {"target_mbps": r, "valid_runs": len(v), "invalid_runs": len(g) - len(v)}
        for c in ("actual_mbps", "actual_pps", "capture_loss_pct", "suricata_drop_pct", "cpu_mean_pct",
                  "ram_used_peak_mb", "suricata_rss_peak_mb", "extract_s_median", "role1_s_median", "delay_s_median"):
            row[c + "_mean"], row[c + "_sd"] = v[c].mean(), v[c].std(ddof=1)
        row["delay_s_max"] = v["delay_s_max"].max()
        row["segments_scored"], row["segments_closed"] = int(v["segments_scored"].sum()), int(v["segments_closed"].sum())
        out.append(row)
    return pd.DataFrame(out)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Item 6 throughput stress test")
    ap.add_argument("--pcap", default=DEFAULT_PCAP)
    ap.add_argument("--out", default="")
    ap.add_argument("--rates", default="10,25,50,100,250,500,1000", help="Mbps, comma separated")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--duration", type=int, default=60, help="replay seconds per run")
    ap.add_argument("--segment", type=int, default=20, help="capture segment seconds")
    ap.add_argument("--drain", type=int, default=60, help="seconds allowed after each replay to finish scoring")
    ap.add_argument("--suricata-wait", type=int, default=180)
    ap.add_argument("--quick", action="store_true", help="short trial: 10 and 100 Mbps, one repetition")
    ap.add_argument("--full-capture", action="store_true",
                    help="replay the whole capture once per run (default 10 Mbps, 15 min to finish scoring)")
    a = ap.parse_args(argv)
    if a.quick and a.full_capture:
        raise SystemExit("ERROR: use --quick or --full-capture, not both")
    if a.quick:
        a.rates, a.reps = "10,100", 1
    if a.full_capture:
        a.rates = "10" if a.rates == ap.get_default("rates") else a.rates
        a.drain = 900 if a.drain == ap.get_default("drain") else a.drain
    a.out = os.path.abspath(a.out or os.path.join(REPO, "post_hoc_analyses", "results", "tcpreplay_stress" + ("_trial" if a.quick else "_full_capture" if a.full_capture else "")))
    a.pcap = os.path.abspath(a.pcap)
    rates = [int(r) for r in a.rates.split(",")]

    if not os.path.isfile(a.pcap):
        found = [p for p in glob.glob(os.path.join(REPO, "**", "capture*.pcap"), recursive=True) if os.path.getsize(p) > 1e6]
        raise SystemExit(f"ERROR: capture not found: {a.pcap}\nChoose one with --pcap. Found here:\n  " + ("\n  ".join(found) or "none"))
    busy = [p.info["pid"] for p in psutil.process_iter(["pid", "name"]) if (p.info["name"] or "").lower().startswith("suricata")]
    if busy:
        raise SystemExit("ERROR: Suricata is already running and would distort the results. Stop it with: sudo systemctl stop suricata")
    if not os.path.exists(os.path.join(RT, "scripts", "pcap_to_flow.py")):
        raise SystemExit(f"ERROR: scripts/pcap_to_flow.py not found under {REPO}. Unpack the kit in the project folder.")
    if not os.path.exists(THRESHOLD_CONF):
        raise SystemExit(f"ERROR: missing {THRESHOLD_CONF}")
    result_csv = os.path.join(a.out, "item6_runs.csv")
    if os.path.exists(result_csv):
        raise SystemExit(f"ERROR: {result_csv} already exists. Choose another folder with --out, so earlier results are kept.")

    n, nbytes, biggest = scan_pcap(a.pcap)
    a.capture_packets = n
    mtu = min(65535, max(1500, biggest - 14))
    os.makedirs(a.out, exist_ok=True)
    need = (nbytes if a.full_capture else max(rates) * 1e6 * a.duration / 8) * 1.2 + 1e9
    free = shutil.disk_usage(a.out).free
    if free < need:
        raise SystemExit(f"ERROR: {free/1e9:.1f} GB free, about {need/1e9:.1f} GB needed for {max(rates)} Mbps. "
                         "Free some space or use lower --rates.")
    if psutil.virtual_memory().available < nbytes + 1.5e9:
        raise SystemExit("ERROR: not enough free RAM to preload the capture. Close other programs or use a smaller --pcap.")

    sys.path.insert(0, HERE)
    from live_common import load_frozen
    ev, score, tau = load_frozen()

    rules_n = sum(1 for l in read(RULES).splitlines() if l.strip() and not l.startswith("#"))
    meta = {"experiment": "tcpreplay_stress", "post_hoc_exploratory": True, "started_utc": datetime.now(timezone.utc).isoformat(),
            "capture": os.path.relpath(a.pcap, REPO), "capture_sha256": sha256(a.pcap), "capture_packets": n,
            "capture_mb": round(nbytes / 1e6, 2), "mean_frame_bytes": round(nbytes / n, 1), "largest_frame_bytes": biggest,
            "veth_mtu": mtu, "rates_mbps": rates, "repetitions": a.reps, "full_capture": a.full_capture,
            "replay_seconds": {r: round(nbytes * 8 / (r * 1e6), 1) for r in rates} if a.full_capture else a.duration,
            "segment_seconds": a.segment, "drain_seconds": a.drain, "suricata_rules_in_file": rules_n,
            "suricata_rules_sha256": sha256(RULES) if os.path.exists(RULES) else None, "frozen_threshold": tau,
            "kernel": platform.release(), "cpu_threads": psutil.cpu_count(),
            "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
            "cpu_governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").strip(),
            "idle_cpu_pct": psutil.cpu_percent(5)}
    with open(os.path.join(a.out, "item6_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Capture: {n:,} packets, {nbytes/1e6:.1f} MB, mean frame {nbytes/n:.0f} bytes; MTU {mtu}; idle CPU {meta['idle_cpu_pct']}%")

    # Each repetition visits the rates in its own fixed random order, so heating does not always hit the same rate.
    plan = []
    for rep in range(1, a.reps + 1):
        order = rates[:]
        random.Random(rep).shuffle(order)
        plan += [(rep, r) for r in order]
    rows = []
    try:
        create_cable(mtu)
        for i, (rep, r) in enumerate(plan, 1):
            print(f"[{i}/{len(plan)}] {r} Mbps, repetition {rep} ...", flush=True)
            row = one_run(a, r, rep, ev, score, nbytes, os.path.join(a.out, f"run_{r}mbps_rep{rep}"))
            rows.append(row)
            pd.DataFrame(rows).to_csv(result_csv, index=False)
            print(f"    {row['actual_mbps']:.1f} Mbps | capture loss {row['capture_loss_pct']:.3f}% | Suricata drops "
                  f"{row['suricata_drop_pct']:.3f}% | CPU {row['cpu_mean_pct']:.0f}% | scored {row['segments_scored']}/"
                  f"{row['segments_closed']} segments, median delay {row['delay_s_median']:.1f} s"
                  + ("" if row["valid"] else f"\n    INVALID: {row['problems']}"), flush=True)
    finally:
        remove_cable()
        if rows:
            summarize(pd.DataFrame(rows)).to_csv(os.path.join(a.out, "item6_summary.csv"), index=False)
        uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
        if uid:  # give the results back to the normal user
            for d, _, fs in os.walk(a.out):
                for p in [d] + [os.path.join(d, x) for x in fs]:
                    os.chown(p, int(uid), int(gid))
    bad = sum(not r["valid"] for r in rows)
    print(f"\nFinished: {len(rows) - bad} valid and {bad} invalid runs. Results: {a.out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
