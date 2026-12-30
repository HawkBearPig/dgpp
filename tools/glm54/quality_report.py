"""Compare two matched development runs without pooling overlapping panels."""

import argparse
import json
import math
from pathlib import Path

from batch_layout import check_observation


def summary(records):
    n, kl, top, teacher, candidate = map(
        sum, zip(*(r["sums"] for r in records), strict=True)
    )
    return {
        "tokens": int(n),
        "kl": kl / n,
        "agreement": top / n,
        "ppl_bf16": math.exp(teacher / n),
        "ppl": math.exp(candidate / n),
        "worst_window": max(r["sums"][1] / r["sums"][0] for r in records),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("--start", type=int, default=70)
    args = parser.parse_args()
    result = {}
    diagnostics = {}
    for group in ("common", "matched"):
        for role in ("observation", "assistant"):
            key = f"{group}-{role}"
            pair = {}
            (diagnostics if role == "observation" else result)[key] = pair
            reference = None
            for label, folder, name in [
                ("uniform", "streamed3", key),
                ("suffix", "broad", f"{args.start}-{key}"),
            ]:
                data = json.loads((args.audit / folder / f"{name}.json").read_text())
                records = data["rows"]
                if reference is not None:
                    for a, b in zip(reference, records, strict=True):
                        if (
                            any(a[k] != b[k] for k in ("kind", "length"))
                            or a["sums"][0] != b["sums"][0]
                            or not math.isclose(
                                a["sums"][3], b["sums"][3], abs_tol=1e-6
                            )
                        ):
                            raise ValueError(f"Different BF16 samples for {key}")
                reference = records
                totals = summary(records)
                if (
                    not math.isclose(totals["kl"], data["all"]["kl"][0])
                    or totals["tokens"] != data["all"]["tokens"]
                ):
                    raise ValueError(f"Invalid sums for {label} {key}")
                pair[label] = {
                    "all": totals,
                    "kl_interval": data["all"]["kl"][1:],
                    "swe": summary([r for r in records if r["kind"] == "swe"]),
                }
                if role == "observation":
                    check_observation(data)
    print(
        json.dumps(
            {"metrics": result, "diagnostics": diagnostics}, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
