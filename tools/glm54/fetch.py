"""Fetch bounded samples of the public corpora used by Ergo v2."""

import concurrent.futures
import json
import subprocess
from pathlib import Path


def fetch(item):
    name, source = item
    url = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}".format(**source)
    path = Path("data", name + ".jsonl")
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--range",
                "0-33554431",
                "--max-filesize",
                "33554432",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.rename(path)
    print(name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                fetch,
                json.loads(
                    Path(__file__).with_name("sources.json").read_text()
                ).items(),
            )
        )
