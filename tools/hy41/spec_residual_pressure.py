"""Summarize paired medians from hy41_residual_pair_check."""

import argparse
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

# Modes are shared with Pressure::condition in residual_pair_check.cpp.
MODES = ("Repeat", "Scan", "Packed", "All", "ShadowPacked", "ShadowAll",
         "Rows", "Escapes", "Activation", "Auxiliary")
SITES = ("Low", "Input")


def parse(lines):
    header, *records = lines
    prefix = "Layer Rank Site Width Delay_ns"
    tails = ("", " Native_us Relay_us Compact_us", " Data Wide Native_us Relay_us Compact_us")
    mode = (prefix + tails[0], prefix + tails[1], prefix + tails[2]).index(header.strip())
    layers, seen, results = set(), set(), defaultdict(list)
    for line in records:
        layer, rank, site, width, delay, *values = line.split()
        layer, rank, width, delay = map(int, (layer, rank, width, delay))
        layers.add(layer)
        state, wide = (map(int, values[:2]) if mode == 2 else (0, 0))
        key = layer, rank, site, width, delay, state, wide
        if key in seen:
            raise ValueError("duplicate sample")
        seen.add(key)
        values = values[2:] if mode == 2 else values
        if not mode and not values:
            continue
        measurements = tuple(map(float, values))
        if not mode or len(measurements) != 3 or not all(isfinite(x) and x > 0 for x in measurements):
            raise ValueError("invalid timing")
        native, relay, compact = measurements
        results[site, delay, state, wide].append((*measurements, relay-native, compact-native))
    states = range(len(MODES)) if mode == 2 else [0]
    footprints = [0, 1] if mode == 2 else [0]
    expected = set()
    for site in SITES:
        delays = ([14000], [0, 7000, 14000], [14000 if site == "Low" else 7000])[mode]
        expected.update(product(layers, range(4), [site], range(1, 5), delays, states, footprints))
    if not layers or seen != expected:
        raise ValueError("incomplete checkpoint comparison")
    return len(seen), results


def report(lines):
    count, results = parse(lines)
    print(count, "complete comparisons")
    if results:
        print("Medians in us. Last two columns are paired differences against the original.")
        print("Site Delay_ns Data Wide Count Original Relay Compact RelayChange CompactChange")
        for (site, delay, state, wide), group in sorted(results.items()):
            print(site, delay, MODES[state], wide, len(group),
                  *(f"{median(col):.3f}" for col in zip(*group, strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    report(parser.parse_args().samples.read_text().splitlines())
