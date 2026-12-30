"""Screen bounded JSONL prefixes or HF rows API samples. Never execute calls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from native_calibration import template


def screen(row, tmpl):
    messages = row["messages"]
    names = {t["function"]["name"] for t in row["tools"]}
    pending = set()
    seen = set()
    thoughts = []
    for m in messages:
        if m["role"] == "tool":
            cid = m.get("tool_call_id")
            if cid not in pending or not m.get("content"):
                return "unlinked_or_empty_output"
            pending.remove(cid)
            continue
        if pending:
            return "missing_response"
        calls = m.get("tool_calls") or []
        if not calls:
            continue
        thought = (m.get("reasoning_content") or "").strip()
        if not thought:
            return "missing_reasoning"
        thoughts.append(thought)
        for call in calls:
            f = call["function"]
            if f["name"] not in names or not call.get("id") or call["id"] in seen:
                return "schema_or_id"
            seen.add(call["id"])
            pending.add(call["id"])
            args = f["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                return "arguments"
            f["arguments"] = args
    if pending or not seen:
        return "unfinished_or_no_calls"
    rendered = tmpl.render(
        messages=messages, tools=row["tools"], add_generation_prompt=False
    )
    if (
        any(s not in rendered for s in thoughts)
        or rendered.count("</tool_call>") != len(seen) + 1
        or rendered.count("</tool_response>") < len(seen)
    ):
        return "render"
    return "pass"


def audit(path, tmpl):
    c = Counter()
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            continue
        row = json.loads(line)
        calls = [m for m in row["messages"] if m.get("tool_calls")]
        c["rows"] += 1
        c["call_turns"] += len(calls)
        c["reasoned_turns"] += sum(
            bool((m.get("reasoning_content") or "").strip()) for m in calls
        )
        try:
            status = screen(row, tmpl)
        except (KeyError, TypeError, ValueError, AttributeError):
            status = "invalid"
        c[status] += 1
        if status == "pass":
            c["passing_calls"] += sum(len(m["tool_calls"]) for m in calls)
    return c


def pivots(path):
    c = Counter()
    ids = set()
    for entry in json.loads(path.read_text())["rows"]:
        c["rows"] += 1
        if entry["truncated_cells"]:
            continue
        r = entry["row"]
        ids.add(r["trajectory_id"])
        p = r["responses_create_params"]
        ref = r["ref_message"] or {}
        if (
            p["tools"]
            and (ref.get("reasoning_content") or "").strip()
            and ref.get("tool_calls")
        ):
            c["reasoned_call_with_tools"] += 1
            if any(m.get("type") == "function_call_output" for m in p["input"]):
                c["also_prior_output"] += 1
    c["unique_untruncated_trajectories"] = len(ids)
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("template", type=Path)
    p.add_argument("samples", nargs="+", type=Path)
    p.add_argument("--pivots", type=Path)
    args = p.parse_args()
    tmpl = template(args.template)
    for path in args.samples:
        print(path.name, audit(path, tmpl))
    if args.pivots:
        print(pivots(args.pivots))
