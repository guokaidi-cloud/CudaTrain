#!/usr/bin/env python3
"""Screen 2-SM tile/cluster pairs, then remeasure finalists in random order."""
import argparse
import csv
import itertools
import math
import random
import statistics
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ("256x64x64", "2x1x1")
ALT = ("256x64x64", "4x1x1")
CLUSTERS = ("2x1x1", "4x1x1", "8x1x1", "2x2x1", "4x2x1", "2x4x1")
CASES = list(itertools.product(("single", "graph18"), ("QKV", "Gate/Up", "Down")))


def binary(pair):
    tile, cluster = pair
    suffix = "" if pair == BASE else "_" + cluster
    if tile != BASE[0]:
        suffix += "_tile_" + tile
    return ROOT / "build/bin" / ("cutlass_2sm_gemm" + suffix)


def measure(pair, batches, iterations):
    cmd = [binary(pair), "--tune-batches", str(batches), "--iterations", str(iterations)]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, timeout=120, text=True)
    remaining = {(m, p, i) for m, p in CASES for i in range(1, batches + 1)}
    rows = []
    for row in csv.reader(result.stdout.splitlines()):
        tile, cluster, proj, mode, batch, count, us = row
        key = (mode, proj, int(batch))
        if ((tile, cluster) != pair or key not in remaining or int(count) != iterations
                or not 0 < float(us) < math.inf):
            raise ValueError(f"Unexpected result for {pair}: {row}")
        remaining.remove(key)
        rows.append(row)
    if remaining:
        raise ValueError(f"Missing results for {pair}: {remaining}")
    return rows


def run_stage(args, rng, writer, file, stage, pairs, rounds, batches, iters):
    timings = defaultdict(list)
    order = sorted(pairs)
    for r in range(1, rounds + 1):
        rng.shuffle(order)
        for i, pair in enumerate(order, 1):
            print(f"{stage} {r}/{rounds} {i}/{len(order)}", *pair, flush=True)
            for row in measure(pair, batches, iters):
                writer.writerow([stage, r, i, *row])
                timings[row[3], row[2], pair].append(float(row[-1]))
            file.flush()

    finalists = {BASE, ALT}
    with (args.output / (stage + ".csv")).open("w", newline="") as out:
        summary = csv.writer(out)
        summary.writerow(["mode", "projection", "rank", "tile", "cluster", "samples",
                          "median_us", "min_us", "max_us", "reduction_vs_base_pct",
                          "reduction_vs_4x1x1_pct"])
        for mode, proj in CASES:
            data = {pair: timings[mode, proj, pair] for pair in pairs}
            med = {pair: statistics.median(values) for pair, values in data.items()}
            ranking = sorted(med, key=lambda pair: (med[pair], pair))
            finalists.update(ranking[:2])
            for rank, pair in enumerate(ranking, 1):
                values = data[pair]
                stats = (med[pair], min(values), max(values),
                         100 * (1 - med[pair] / med[BASE]), 100 * (1 - med[pair] / med[ALT]))
                summary.writerow([mode, proj, rank, *pair, len(values), *[f"{v:.6f}" for v in stats]])
            best = ranking[0]
            print(stage, mode, proj, *best, f"{med[best]:.3f} us vs {med[BASE]:.3f} us", flush=True)
    return finalists


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / datetime.now().strftime("tune-%Y%m%d-%H%M%S"))
    parser.add_argument("--iterations", type=int, default=540)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--confirm-rounds", type=int, default=5)
    parser.add_argument("--confirm-iterations", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if any(n % 18 or not 18 <= n <= 100000 for n in (args.iterations, args.confirm_iterations)):
        parser.error("Iterations must be multiples of 18 in [18, 100000]")
    if not 1 <= args.batches <= 1000 or args.confirm_rounds < 1:
        parser.error("Expected 1-1000 batches and at least one confirmation round")
    pairs = [(f"{m}x{n}x{k}", c) for m, n, k, c in
             itertools.product((128, 256), (32, 64), (64, 128), CLUSTERS)]
    for pair in pairs:
        if not binary(pair).is_file():
            parser.error(f"Missing {binary(pair)}. Run bash compile.sh --tune first.")
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    print(args, flush=True)
    with (args.output / "raw.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["stage", "round", "order", "tile", "cluster", "projection",
                         "mode", "batch", "iterations", "mean_us"])
        finalists = run_stage(args, rng, writer, file, "screen", pairs, 1, args.batches, args.iterations)
        run_stage(args, rng, writer, file, "confirm", finalists, args.confirm_rounds,
                  1, args.confirm_iterations)


if __name__ == "__main__":
    main()
