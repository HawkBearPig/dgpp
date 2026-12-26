"""Inspect cuobjdump --dump-sass output for the private GB10 residual kernels."""

import argparse
from pathlib import Path
import re

# Template arguments are Dots, Early, Clock, Prepare. Only the kernels
# without clock instrumentation enter the paired sweeps and CUPTI runs.
KERNEL = re.compile(r"split_mixerILi(\d+)ELb([01])ELb([01])ELi(\d+)EE")
LABEL = {(1, 0, 0): "Late", (1, 1, 0): "Early", (2, 1, 0): "TwoDots",
         (1, 1, 1): "Gains", (1, 1, 2): "Streams", (1, 1, 3): "Gathered"}


def sections(text):
    kernels = {}
    for part in text.split("Function : ")[1:]:
        name, _, code = part.partition("\n")
        match = KERNEL.search(name)
        if not match:
            continue
        dots, early, clock, prep = map(int, match.groups())
        if clock:
            continue
        label = LABEL.get((dots, early, prep))
        if not label or label in kernels:
            raise ValueError("unknown or duplicate split mixer")
        # Retain the machine words, including the encoded scheduling fields.
        words = tuple(re.findall(r"/\* (0x[\da-fA-F]+) \*/", code))
        if not words:
            raise ValueError("missing encoded instructions")
        kernels[label] = counts(code), words
    if set(kernels) - {"Gathered"} != set(LABEL.values()) - {"Gathered"}:
        raise ValueError("incomplete split mixer family")
    return kernels


def counts(code):
    # A predicated instruction starts with @P or @!P. In particular,
    # the final block reads published gates after the ticket operation.
    ops = re.findall(r"^\s*/\*[\da-fA-F]+\*/\s+(\S+)", code, re.MULTILINE)
    if ops.count("ACQBULK") != 1:
        raise ValueError("expected one programmatic wait")
    wait = ops.index("ACQBULK")
    barrier = next((i for i, op in enumerate(ops) if op.startswith("BAR.SYNC")), -1)
    if barrier <= wait:
        raise ValueError("missing or reordered first block barrier")
    ranges = ops[:wait], ops[wait+1:barrier], ops[barrier+1:]
    return (*(sum(op.startswith("LDG.") for op in span) for span in ranges),
            sum(op.startswith(("LDL", "STL")) for op in ops))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    timed = sections(args.timing.read_text())
    if args.trace:
        if sections(args.trace.read_text()) != timed:
            raise ValueError("different machine code in the trace build")
        print("Identical encoded instructions in both builds")
    print("Unconditional loads before wait, before first block barrier, later, local loads/stores")
    for label in LABEL.values():
        if label in timed:
            print(label, *timed[label][0])
