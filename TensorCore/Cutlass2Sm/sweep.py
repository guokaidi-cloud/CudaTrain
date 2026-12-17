#!/usr/bin/env python3
"""在相同的三种投影上对比静态 CUTLASS cluster，按轮次交错运行。"""

import argparse
import csv
import math
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "2x1x1"
CLUSTERS = ("2x1x1", "4x1x1", "8x1x1", "2x2x1", "4x2x1", "2x4x1")
SHAPES = {"QKV": (50, 2560, 1024), "Gate/Up": (50, 8192, 1024), "Down": (50, 1024, 4096)}


def run_one(binary, cluster, iterations):
    proc = subprocess.run([str(binary), "--csv", "--iterations", str(iterations)],
                          capture_output=True, text=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(f"{cluster} failed ({proc.returncode}) {proc.stderr.strip()}")
    times = {}
    for label, op, m, n, k, count, us in csv.reader(proc.stdout.splitlines()):
        if label != cluster or op in times or SHAPES.get(op) != (int(m), int(n), int(k)):
            raise ValueError(f"Unexpected benchmark output: {proc.stdout}")
        if int(count) != iterations or not math.isfinite(float(us)) or float(us) <= 0:
            raise ValueError(f"Invalid timing: {proc.stdout}")
        times[op] = float(us)
    if times.keys() != SHAPES.keys():
        raise ValueError(f"Missing projections for {cluster}")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", nargs="+", choices=CLUSTERS, default=CLUSTERS,
                        help="指定组合，始终保留 2x1x1 基线")
    parser.add_argument("--rounds", type=int, default=5, help="每个组合的测试轮数，默认 5")
    parser.add_argument("--iterations", type=int, default=200, help="每轮每个投影的重复次数，默认 200")
    parser.add_argument("--bin-dir", type=Path, default=ROOT / "build/bin")
    parser.add_argument("--csv", type=Path, help="保存逐轮数据，默认写入 build/ 下的新文件")
    args = parser.parse_args()
    if args.rounds < 1 or not 1 <= args.iterations <= 100000:
        parser.error("rounds >= 1, iterations in [1,100000]")
    selected = [c for c in CLUSTERS if c == BASELINE or c in args.clusters]
    binaries = {}
    for c in selected:
        suffix = "" if c == BASELINE else "_" + c
        binaries[c] = args.bin_dir.resolve() / ("cutlass_2sm_gemm" + suffix)
        if not binaries[c].is_file():
            parser.error(f"缺少 {binaries[c]}，请在仓库根目录运行 bash compile.sh --clusters -j 4")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = args.csv or ROOT / "build" / f"clusters-{stamp}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = {c: {op: [] for op in SHAPES} for c in selected}
    rng = random.Random(42)
    print(f"Tile=256x64x64   rounds={args.rounds}   iterations={args.iterations}   CSV={path}", flush=True)
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["round", "order", "cluster", "projection", "M", "N", "K", "iterations", "mean_us"])
        for r in range(1, args.rounds + 1):
            order = selected.copy()
            rng.shuffle(order)
            for i, c in enumerate(order, 1):
                row = run_one(binaries[c], c, args.iterations)
                for op, us in row.items():
                    samples[c][op].append(us)
                    writer.writerow([r, i, c, op, *SHAPES[op], args.iterations, us])
                file.flush()
            print(f"Round {r}/{args.rounds} PASS  " + " ".join(order), flush=True)

    print("\nMedian of round means (us); delta vs 2x1x1, negative = faster")
    print(f"{'Cluster':<10}" + "".join(f"{op:>10}{'delta':>9}" for op in SHAPES))
    for c in selected:
        line = f"{c:<10}"
        for op in SHAPES:
            us = median(samples[c][op])
            delta = us / median(samples[BASELINE][op]) - 1
            line += f"{us:10.3f}{delta:>+9.1%}"
        print(line)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        sys.exit(str(exc))
