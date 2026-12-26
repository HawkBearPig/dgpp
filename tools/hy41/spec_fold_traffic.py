"""Measure read-sector accounting for the two GB10 mixer load instructions."""

import argparse
from pathlib import Path
from statistics import mean
import subprocess
import time

NAMES = ("Idle", "Demand", "Prefetch", "TwoDemand", "PrefetchDemand")
KEYS = ("lts__t_sectors_op_read_realtime.sum", "lts__t_sectors_op_read_lookup_miss_realtime.sum")


def integrate(raw):
    # The first sample can extend back before collection was enabled.
    # The workload is bracketed by idle periods on both sides.
    lines = raw.splitlines()[1:-1]
    total = [0, 0]
    if len(lines) < 5000:
        raise ValueError("short counter window")
    previous = None
    for line in lines:
        lo, hi, *fields = line.split()
        if (previous and lo != previous) or not 0 < int(hi)-int(lo) <= 150000:
            raise ValueError("missing counter samples")
        previous = hi
        values = dict(field.split("=") for field in fields)
        for i, key in enumerate(KEYS):
            total[i] += int(values[key])*32
    return total


def measure(worker, collector, out):
    out.mkdir()
    results = {key: [] for key in NAMES}
    with subprocess.Popen([worker], text=True, stdout=subprocess.PIPE, stdin=subprocess.PIPE) as gpu:
        label, count = gpu.stdout.readline().split()
        if label != "READY" or int(count) != 4096*384*1024:
            raise ValueError("unexpected mixer workload")
        # Reverse the order on the second pass. Use a fresh counter
        # window each time, with all setup and allocation outside it.
        for repeat in range(2):
            for k in (range(5) if not repeat else reversed(range(5))):
                path = out/f"{repeat}-{NAMES[k]}.raw"
                with path.open("x") as raw, subprocess.Popen(
                        [*collector, "700", "100"], text=True, stdout=raw, stderr=subprocess.PIPE) as pm:
                    if pm.stderr.readline().strip() != "Sampling GPU 0 for 700 ms":
                        raise ValueError("counter collection did not start")
                    t = time.monotonic()
                    time.sleep(0.12)
                    print(k, file=gpu.stdin, flush=True)
                    if gpu.stdout.readline().strip() != f"COMPLETE {k}":
                        raise ValueError("GPU probe failed")
                    if time.monotonic()-t > 0.55 or pm.poll() is not None:
                        raise ValueError("unbracketed GPU work")
                    if pm.wait(timeout=10):
                        raise ValueError(pm.stderr.read())
                reads, misses = integrate(path.read_text())
                results[NAMES[k]].append((reads, misses))
                print(repeat, NAMES[k], reads, misses, flush=True)
        gpu.stdin.close()
        if gpu.wait(timeout=10):
            raise ValueError("GPU worker failed")
    idle = list(map(mean, zip(*results["Idle"])))
    for _, misses in results["Demand"]:
        if not 0.95 < (misses-idle[1])/int(count) < 1.05:
            raise ValueError("demand-only control did not account for the known input bytes")
    print("Read and read-miss bytes per input byte, idle subtracted")
    for name, data in results.items():
        print(name, *(f"{(mean(v)-z)/int(count):.4f}" for v, z in zip(zip(*data), idle)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("collector", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.collector:
        parser.error("supply the collect_l2 command after the output directory")
    measure(args.worker, args.collector, args.out)
