"""Build a separate, variable-length GLM calibration candidate for review."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import torch
from calibration import source_rows
from jinja2.sandbox import ImmutableSandboxedEnvironment
from preflight import audit
from tokenizers import Tokenizer

TEMPLATE_SHA = "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4"
TOKENIZER_SHA = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
ROLES = {
    "User": "user",
    "System": "system",
    "Assistant": "assistant",
    "CodeExecutor": "tool",
}
SCHEMA = "The tool definition is:\n\n```json\n"


def template(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA:
        raise ValueError("Unexpected GLM template")
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = json.dumps
    return env.from_string(raw.decode())


def parse(text, stats):
    messages = []
    tools = None
    suffix = ""
    parts = text.split("<ctrl100>")
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if i:
            part = part.removeprefix("\n")
        if not part and last:
            break
        tag, sep, body = part.partition("<ctrl0>")
        if not sep or tag not in ROLES:
            if last and any((t + "<ctrl0>").startswith(part) for t in ROLES):
                stats["partial_role_dropped"] += 1
                break
            raise ValueError(f"unexpected role at turn {i}")
        role = ROLES[tag]
        msg = {"role": role, "content": body}
        if role == "system" and SCHEMA in body:
            prompt, raw = body.rsplit(SCHEMA, 1)
            if not raw.rstrip().endswith("```"):
                if not last:
                    raise ValueError("broken tool schema")
                stats["partial_schema"] += 1
            else:
                tools = json.loads(raw.rstrip()[:-3])
                if not isinstance(tools, list) or not all(
                    isinstance(t.get("function"), dict) for t in tools
                ):
                    raise ValueError("unexpected tool definitions")
                msg["content"] = prompt.rstrip()
                stats["schema_rows"] += 1
        if role == "assistant":
            if not body.startswith("<ctrl1>"):
                if last and "<ctrl1>".startswith(body):
                    stats["partial_assistant_dropped"] += 1
                    break
                raise ValueError("missing reasoning marker")
            reasoning, end, rest = body[7:].partition("<ctrl2>")
            msg["reasoning_content"] = reasoning
            if not end:
                if not last:
                    raise ValueError("unclosed reasoning")
                suffix = "</think>"
                stats["partial_reasoning"] += 1
            chunks = rest.split("<ctrl3>")
            msg["content"] = chunks[0]
            calls = []
            for j, chunk in enumerate(chunks[1:], 1):
                payload, closed, tail = chunk.partition("<ctrl4>")
                if not closed:
                    if not last or j != len(chunks) - 1:
                        raise ValueError("incomplete interior call")
                    stats["partial_call_dropped"] += 1
                    break
                if tail.strip():
                    raise ValueError("text after call")
                call = json.loads(payload)
                if not isinstance(call["name"], str) or not isinstance(
                    call["arguments"], dict
                ):
                    raise TypeError("unexpected tool call")
                calls.append({"function": call})
                stats["calls"] += 1
            if calls:
                msg["tool_calls"] = calls
        if role == "tool":
            stats["responses"] += 1
            if last:
                stats["partial_response"] += 1
                suffix = "</tool_response>"
        messages.append(msg)
    return messages, tools, suffix


def render(text, tmpl, stats):
    if not text.startswith("System<ctrl0>"):
        if "<ctrl0>" in text:
            raise ValueError("unexpected role in plain text")
        stats["plain"] += 1
        return (
            text.replace("<ctrl100>", "")
            .replace("<bos>", "[gMASK]<sop>")
            .replace("<eos>", "<|endoftext|>")
        )
    messages, tools, suffix = parse(text, stats)
    result = tmpl.render(messages=messages, tools=tools, add_generation_prompt=False)
    if suffix:
        if not result.endswith(suffix):
            raise ValueError("unexpected renderer suffix")
        result = result[: -len(suffix)]
    if re.search(r"<ctrl\d+>", result):
        raise ValueError("Ergo control in chat")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    tmpl = template(args.model / "chat_template.jinja")
    path = args.model / "tokenizer.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("unexpected tokenizer")
    dst = Tokenizer.from_file(str(path))
    short, long, src = source_rows(args.archive)

    # Ergo's first panel ends in exllamav3's seeded random vocabulary rows.
    # Confirm their identity before regenerating them in the destination vocabulary.
    def random_panel(vocab):
        return torch.randint(
            vocab, (56, 2048), generator=torch.Generator().manual_seed(0)
        )

    if not torch.equal(short[664:720], random_panel(262144)):
        raise ValueError("random source panel changed")
    vocab = dst.get_vocab_size()
    if vocab != 154856 or any(dst.id_to_token(i) is None for i in range(vocab)):
        raise ValueError("unexpected GLM token range")
    payload = {"random_short": list(range(664, 720))}
    for name, ids in [("short", short), ("long", long["ids"])]:
        stats = Counter()
        texts = []
        for i, text in enumerate(
            src.decode_batch(ids.tolist(), skip_special_tokens=False)
        ):
            if name == "short" and i in payload["random_short"]:
                texts.append("")
                continue
            try:
                texts.append(render(text, tmpl, stats))
            except Exception as exc:
                raise ValueError(f"{name} row {i}") from exc
        rows = [
            torch.tensor(e.ids, dtype=torch.long)
            for e in dst.encode_batch(texts, add_special_tokens=False)
        ]
        if name == "short":
            rows[664:720] = list(random_panel(vocab))
            stats["random_positions"] = 56 * 2048
        assert all(len(t) > 0 for t in rows)
        info = audit(rows[:664] + rows[720:] if name == "short" else rows)
        print(name, stats, info, "range", min(map(len, rows)), max(map(len, rows)))
        if info["observation_wrong_prefix"] or info["assistant_wrong_prefix"]:
            raise ValueError("control sequence mismatch")
        payload[name] = rows
    with args.out.open("xb") as f:
        torch.save(payload, f)


if __name__ == "__main__":
    main()
