"""Check the GB10 instructions of the private expert and router readers."""

import argparse
from pathlib import Path
import re


def instructions(code):
    # Include predicated loads and stores. Some are the odd final stripe.
    return re.findall(r"^\s*/\*[\da-fA-F]+\*/\s+(?:@!?P\d+\s+)?([\w.]+)", code, re.MULTILINE)


def controlled_wait(code):
    # In this GB10 build a uniform branch jumps just past one 16-byte
    # instruction. Check the destination, not just the presence of a branch.
    lines = re.findall(r"^\s*/\*([\da-fA-F]+)\*/\s+([^;\n]+)", code, re.MULTILINE)
    for (src, branch), (addr, op) in zip(lines, lines[1:]):
        if op.strip() == "ACQBULK":
            skip = re.fullmatch(r"BRA\.U\s+!UP\d+,\s*(0x[\da-fA-F]+)", branch.strip())
            return bool(skip and int(src, 16)+16 == int(addr, 16) == int(skip[1], 16)-16)
    return False


def counts(label, ops):
    held = label == "Controlled"
    if ops.count("ACQBULK") != (2 if held else 1):
        raise ValueError("unexpected dependency wait count")
    wait = len(ops)-1-ops[::-1].index("ACQBULK")
    if held and any(op.startswith("LDG") for op in ops[:ops.index("ACQBULK")]):
        raise ValueError("router weight loads precede the optional wait")
    before, after = ops[:wait], ops[wait+1:]
    loads = [op for op in before if op.startswith("LDG")]
    if any(op.startswith(("STG", "ATOM", "RED.")) for op in before):
        raise ValueError("global write before dependency wait")
    if label == "Drain":
        # The native light reader uses the first and last word of a vector.
        # GB10 emits two scalar loads per vector, including the odd tail.
        if len(loads) != 6 or not all(op.startswith("LDG.E.STRONG.GPU") for op in loads):
            raise ValueError("expert reader no longer reads all three vectors before its wait")
    else:
        early = 12 if label in ("Early", "Controlled") else 0
        if (len(loads) != early or any(".128" not in op for op in loads) or
                sum(op.startswith("LDG") and ".128" in op for op in after) != 60-early):
            raise ValueError("unexpected router loads on either side of the wait")
        if sum(op.startswith("FFMA") for op in after) < 384:
            raise ValueError("missing router dot products")
    return (len(loads), sum(op.startswith("LDG") for op in after),
            sum(op.startswith(("LDL", "STL")) for op in ops),
            sum(op.startswith("FFMA") for op in ops))


def sections(text):
    result = {}
    for part in text.split("Function : ")[1:]:
        symbol, _, code = part.partition("\n")
        if "read_during_down" in symbol:
            label = "Drain"
        elif "hy41_router_study" in symbol and "controlled_router" in symbol:
            label = "Controlled"
            if not controlled_wait(code):
                raise ValueError("no conditional first wait")
        elif "hy41_router_study" in symbol and "register_router" in symbol:
            label = "Early" if "ILb1E" in symbol else "Late"
        else:
            continue
        words = tuple(re.findall(r"/\* (0x[\da-fA-F]+) \*/", code))
        if not words or label in result:
            raise ValueError("missing instructions or duplicate reader")
        ops = instructions(code)
        stats = counts(label, ops)
        # The two source loops appear identical, but loads can be
        # interleaved with arithmetic unless separated by a wait.
        lead = (sum(op.startswith("LDG") and ".128" in op for op in ops[:ops.index("FFMA")])
                if "FFMA" in ops else 0)
        result[label] = (*stats, lead), words
    if result.keys() not in ({"Drain"}, {"Drain", "Late", "Early"},
                             {"Drain", "Late", "Early", "Controlled"}):
        raise ValueError("incomplete expert reader family")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    timing = sections(args.timing.read_text())
    if timing != sections(args.trace.read_text()):
        raise ValueError("different timing and trace machine code")
    print("Identical encodings. Global loads before / after final wait, local loads and stores,"
          " FFMAs, 128-bit global loads before first FFMA")
    for name, (values, _) in timing.items():
        print(name, *values)
