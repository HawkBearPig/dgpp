"""Self-contained report for verified 96-block output clocks from spec_staged."""

from math import ceil, floor

LABELS = {
    "Staged": ("Full staging", "Expand all 1,536 columns into 48 KiB of shared memory per block."),
    "Padded": ("Space only", "Run the original instructions with 48 KiB reserved per block. "
               "The additional space is never read or written."),
    "Hybrid": ("Register staging", "Keep 1,024 expanded columns in registers and stage the "
               "other 512 in 16 KiB of shared memory per block."),
}
PHASES = ("Prepare weights", "Wait for input", "Finish output", "Handoff")
STYLE = """
*{box-sizing:border-box}
body{font:16px/1.48 system-ui,sans-serif;color:#152638;background:#f3f6fa;margin:0}
main{max-width:980px;margin:auto;padding:24px}
h1{font-size:clamp(26px,4vw,40px);line-height:1.15;letter-spacing:-.03em;margin:6px 0 12px}
h2{font-size:21px;line-height:1.25;margin:0}
p{margin:6px 0 15px;max-width:80ch}
article{background:white;border-radius:14px;padding:22px;margin:14px 0;border:1px solid #d7e0eb}
b{font-variant-numeric:tabular-nums}
header,summary,label{font-weight:650}
header{color:#4a6174;font-size:14px}
input,summary,label{cursor:pointer}
input{accent-color:#066b65}
.legend{display:flex;gap:6px 18px;flex-wrap:wrap;margin-top:18px;font-size:14px}
i{background:#455;display:inline-block;height:11px;width:11px;margin-right:6px;border-radius:2px}
.c0{background:#2364ab}.c1{background:#d5dce6}.c2{background:#00836d}.c3{background:#dd8c35}
.axis,.bar{position:relative;height:24px;background:#f3f6fb;border-radius:4px}
.axis{background:none;color:#4a6174;font-size:12px;margin:18px 0 0}
.tick{position:absolute;transform:translateX(-50%);white-space:nowrap}
.zero{position:absolute;border-left:2px dashed #142131;top:-5px;bottom:-5px;z-index:2}
.bar span{position:absolute;top:0;bottom:0}
.row{display:flex;justify-content:space-between;font-size:14px;margin:10px 0 6px}
.delta{font-size:17px;color:#164e47;margin:18px 0 10px}
details{margin-top:12px}
summary{color:#314c67;font-size:14px}
.data{overflow:auto}
table{font-size:13px;width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #d8e0ed;padding:6px 5px;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
.note{font-size:14px;color:#455971}
.late,#late:checked~article .early{display:none}
#late:checked~article .late{display:block}
@media(max-width:550px){main{padding:12px} article{padding:14px}.row{font-size:13px}}
@media print{article{break-inside:avoid}*{print-color-adjust:exact}}
"""


def distribution(blocks, arm):
    """Fraction of grids where each group supplied the latest finisher."""
    counts = [0]*96
    for rank in blocks:
        for (_, a, j), v in rank.items():
            if a == arm:
                counts[j] += v[7]
    return [100*sum(counts[i:i+24])/sum(counts) for i in range(0, 96, 24)]


def table(columns, rows):
    header = "".join(f"<th>{col}</th>" for col in columns)
    data = "".join(f"<tr><td>{label}</td>" + "".join(f"<td>{v:.2f}</td>" for v in vals) +
                   "</tr>" for label, vals in rows)
    return f'<div class="data"><table><tr><th>Version</th>{header}</tr>{data}</table></div>'


def panel(title, means, blocks, index, left, right):
    def pct(value):
        return 100*value / (right-left)

    kind = "late" if index else "early"
    html = [f'<div class="{kind}"><div class="axis">']
    for v in range(left, right+1, 10):
        tick = "Input ready" if v == 0 else f"{v:+d}"
        html.append(f'<span class="tick" style="left:{pct(v-left):.2f}%">{tick}</span>')
    html.append('</div>')
    rows, groups = [], []
    for label, arm in (("Original", index), (title, index+2)):
        start, *parts, end = means[arm]
        if len(parts) != 4 or min(parts) < 0 or abs(start+sum(parts)-end) > 1e-6:
            raise ValueError("invalid phase decomposition")
        rows.append((label, means[arm]))
        groups.append((label, distribution(blocks, arm)))
        html.append(f'<div class="row"><b>{label}</b><b>{end:.2f} µs</b></div>'
                    f'<div class="bar"><div class="zero" style="left:{pct(-left):.2f}%"></div>')
        for j, width in enumerate(parts):
            html.append(f'<span class="c{j}" title="{PHASES[j]} · {width:.2f} µs" '
                        f'style="left:{pct(start-left):.3f}%;width:{pct(width):.3f}%"></span>')
            start += width
        html.append('</div>')
    difference = means[index+2][-1] - means[index][-1]
    direction = "later" if difference > 0 else "earlier"
    html.append(f'<p class="delta">Next exchange starts <b>{abs(difference):.2f} µs {direction}</b> '
                f'per layer ({41*abs(difference):.1f} µs across 41 layers).</p>')
    html.append('<details><summary>Phase times and which blocks finished last</summary>'
                '<p class="note">Times in microseconds. A negative start means work began before '
                'the previous exchange finished.</p>')
    html.append(table(("Start", "Prepare", "Wait", "Finish", "Handoff", "Next exchange"), rows))
    html.append('<p class="note">Share of last finishes by block number (%). '
                'Ties go to the lowest block number.</p>')
    html.append(table(("0–23", "24–47", "48–71", "72–95"), groups))
    html.append('</details></div>')
    return "".join(html)


def render(experiments):
    left = min(-10, 10*floor(min(m[0] for _, times, _ in experiments for m in times)/10))
    right = 10*ceil(max(m[-1] for _, times, _ in experiments for m in times)/10)
    legend = "".join(f'<span><i class="c{i}"></i>{label}</span>' for i, label in enumerate(PHASES))
    cards = []
    for variant, means, blocks in experiments:
        title, description = LABELS[variant]
        content = "".join(panel(title, means, blocks, i, left, right) for i in (0, 1))
        cards.append(f'<article><h2>{title}</h2><p>{description}</p>{content}</article>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hy4.1 Flash · Output timing</title><style>{STYLE}</style>
<main><header>Hy4.1 Flash &nbsp; / &nbsp; 4 × GB10 &nbsp; / &nbsp; 1 client &nbsp; / &nbsp; DFly</header>
<h1>What held up the next exchange?</h1>
<p>Each bar follows the last of 96 GPU blocks to finish its output. The dashed line marks
the end of the preceding exchange. The next exchange needs the complete result.</p>
<input type="checkbox" id="late"> <label for="late">Force both versions to wait before starting</label>
<div class="legend">{legend}</div>
{''.join(cards)}
<p class="note">Mean times per layer on the same 100-token code reply. Each experiment has its
own original control. Compare the two bars within each card. The timer follows one thread per
block, then measures the remaining handoff to the next exchange. It includes any unfinished
threads and timer overhead. The difference across 41 layers is specific to this interval.
Whole-step performance is measured separately with the block timers off.</p></main></html>"""
