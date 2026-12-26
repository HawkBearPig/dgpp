"""Check the instruction split of the two private GB10 projection kernels."""

import argparse
from pathlib import Path
import re

from spec_handoff_sass import instructions


def sections(text):
    result = {}
    for part in text.split("Function : ")[1:]:
        name, _, code = part.partition("\n")
        match = re.search("relay_(projection|standard)_kernelILb([01])E(?:Lb([01])E)?", name)
        if not match:
            continue
        label = ("Low", "Input")[int(match[2])]
        if match[1] == "standard":
            label = "Standard" + label
        elif match[3] == "1":
            label = "Compact" + label
        ops = instructions(code)
        if ops.count("ACQBULK") != 1:
            raise ValueError("unexpected projection wait")
        wait = ops.index("ACQBULK")
        before, after = ops[:wait], ops[wait+1:]
        # One warp expands 24 packed vectors or reads 32 raw vectors.
        # These are static instruction counts across both branches.
        if (before.count("LDG.E.128") != 56 or
                any(x.startswith(("STG", "ATOM", "RED.", "HMMA")) for x in before)):
            raise ValueError("unexpected weight preamble")
        if (after.count("LDG.E.128") != 32 or after.count("HMMA.16816.F32.BF16") != 64 or
                not any(x.startswith("STG") for x in after)):
            raise ValueError("unexpected activation or accumulation path")
        words = tuple(re.findall(r"/\* (0x[\da-fA-F]+) \*/", code))
        if not words or label in result:
            raise ValueError("missing instructions or duplicate projection")
        local = tuple(sum(x.startswith(op) for x in ops) for op in ("LDL", "STL"))
        result[label] = (len(ops), before.count("LDG.E"), *local), words
    labels = {"Low", "Input"}
    expanded = labels | {"CompactLow", "CompactInput"}
    if result.keys() not in (labels, expanded, expanded | {"StandardLow", "StandardInput"}):
        raise ValueError("incomplete projection family")
    for label in ("Low", "Input"):
        compact = result.get("Compact" + label)
        if compact and compact[0][0] >= result[label][0][0]:
            raise ValueError("expected shorter compiled decoder")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    timing = sections(args.timing.read_text())
    if args.trace and sections(args.trace.read_text()) != timing:
        raise ValueError("different timing and timeline projection instructions")
    for tag, (stats, _) in timing.items():
        print(tag, "56 weight vectors before wait, 32 activation vectors and 64 HMMA after,"
              " instructions, scalar preamble loads, local loads and stores", *stats)
