"""Read upcoming shards into the Linux page cache during a layer-major replay."""

import concurrent.futures
import json
import re
import sys
import time
from pathlib import Path

source = Path("bf16")
mapping = json.loads((source / "model.safetensors.index.json").read_text())[
    "weight_map"
]
order = [*range(54), *range(26, 78)]


def warm(path):
    with path.open("rb", buffering=0) as file:
        buf = bytearray(4 << 20)
        while file.readinto(buf):
            pass


def follow(pid, log):
    seen = set()
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        while Path(f"/proc/{pid}").exists():
            done = re.findall(
                r"^(\d+) \d+ [0-9.]+ [0-9.]+$", log.read_text(), re.MULTILINE
            )
            step = int(done[-1]) + 1 if done else 0
            if step >= len(order):
                return
            for j in range(step + 1, min(step + 3, len(order))):
                if j in seen:
                    continue
                prefix = f"model.language_model.layers.{order[j]}."
                paths = {source / v for k, v in mapping.items() if k.startswith(prefix)}
                start = time.monotonic()
                list(pool.map(warm, paths))
                seen.add(j)
                print(j, round(time.monotonic() - start, 2), flush=True)
            time.sleep(0.3)


if __name__ == "__main__":
    follow(int(sys.argv[1]), Path(sys.argv[2]))
