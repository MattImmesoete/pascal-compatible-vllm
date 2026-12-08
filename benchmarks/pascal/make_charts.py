# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SVG charts, a CSV and markdown tables from serve_bench.sh results (stdlib only).

    python3 benchmarks/pascal/make_charts.py --results RUN_DIR [--mtp-results DIR] \
        --out docs/assets/pascal --setup "2x Tesla P40, ..." --reservation "Both ..."

Each chart carries the setup lines, light and dark colours (prefers-color-scheme),
direct labels and per-point tooltips. The CSV holds every plotted and tabulated
value. <name>_table.inc.md holds every measured number the docs quote, formatted as
in docs/features/pascal_performance.md, so the docs can be updated from one file.

Two decode metrics: "total output tokens/s" is vLLM's output_throughput (all
output tokens / run duration, so it includes the time to first token); "decode
speed per request" is 1000 / mean time per output token (TTFT excluded).
"""

import argparse
import json
import os
from html import escape

CONC = [1, 2, 4, 8, 16, 32]  # set from the results when they go further
MTP_CONC = [1, 2, 4, 8]
PREFILL = [
    ("1 × 2k", "prefill1_2048"),
    ("1 × 4k", "prefill1_4096"),
    ("1 × 8k", "prefill1_8192"),
    ("4 × 4k", "prefillc4_4096"),
    ("8 × 4k", "prefillc8_4096"),
]
STYLE = """<style>
.s{--surface:#ffffff;--t1:#191919;--t2:#666666;--grid:#e6e6e6;--axis:#bdbdbd;
--a:#257de0;--b:#f47230}
@media (prefers-color-scheme: dark){.s{--surface:#191919;--t1:#efefef;--t2:#9c9c9c;
--grid:#2e2e2e;--axis:#555555;--a:#338ced;--b:#e76624}}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,
sans-serif;fill:var(--t1)}
.t{font-size:17px;font-weight:600}.st{font-size:12.5px;fill:var(--t2)}
.ax{font-size:12px;fill:var(--t2)}.v{font-size:12px;font-weight:600}
.lg{font-size:13px}.g{stroke:var(--grid);stroke-width:1}
.bl{stroke:var(--axis);stroke-width:1}
.la{stroke:var(--a);stroke-width:2;fill:none}
.lb{stroke:var(--b);stroke-width:2;fill:none}
.ma{fill:var(--a);stroke:var(--surface);stroke-width:2}
.mb{fill:var(--b);stroke:var(--surface);stroke-width:2}
.fa{fill:var(--a)}.fb{fill:var(--b)}.bg{fill:var(--surface)}
</style>"""
W, H = 760, 450
L, R, T, B = 70, 150, 100, 78
NAMES = ("vLLM", "llama.cpp")
TOTAL_OUT = "total output tokens/s (including time to first token)"
TOTAL_OUT_LINE = (
    "Total output tokens/s: every request's output tokens / run time, "
    "including time to first token."
)
PER_REQ = "decode speed per request (1000 / time per output token)"


def load(d, name):
    with open(os.path.join(d, name + ".json")) as f:
        return json.load(f)


def prefill_rate(j, concurrent):
    if concurrent:
        return j["total_input_tokens"] / j["duration"]
    per_request = j["total_input_tokens"] / j["completed"]
    return per_request / (j["mean_ttft_ms"] / 1000)


def per_request(j):
    return 1000 / j["mean_tpot_ms"]


def plot_top(sub):
    """Top of the plot area: below the title and every subtitle line."""
    return max(T, 54 + 17 * len(sub) + 12)


def head(title, sub, h=H):
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" class="s" '
        f'viewBox="0 0 {W} {h}" '
        f'width="{W}" height="{h}" role="img" aria-label="{escape(title)}">',
        STYLE,
        f'<rect class="bg" width="{W}" height="{h}" rx="8"/>',
        f'<text class="t" x="20" y="32">{escape(title)}</text>',
    ]
    for i, line in enumerate(sub):
        s.append(f'<text class="st" x="20" y="{54 + 17 * i}">{escape(line)}</text>')
    return s


def footer(s, note, h=H):
    if note:
        s.append(f'<text class="st" x="20" y="{h - 12}">{escape(note)}</text>')
    s.append("</svg>")
    return "\n".join(s) + "\n"


def y_axis(s, ymax, step, unit, x0, x1, y0, y1):
    k = 0.0
    while k <= ymax + 1e-9:
        y = y1 - (y1 - y0) * k / ymax
        cls = "bl" if k == 0 else "g"
        s.append(f'<line class="{cls}" x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}"/>')
        s.append(
            f'<text class="ax" x="{x0 - 8}" y="{y + 4:.1f}" '
            f'text-anchor="end">{k:g}</text>'
        )
        k += step
    s.append(f'<text class="ax" x="{x0 - 50}" y="{y0 - 14}">{escape(unit)}</text>')


def line_chart(title, sub, xs, series, ymax, step, unit, xlabel, note):
    s = head(title, sub)
    x0, x1, y0, y1 = L, W - R, plot_top(sub) + 10, H - B
    y_axis(s, ymax, step, unit, x0, x1, y0, y1)
    n = len(xs)
    # concurrency doubles per step, so equal spacing is a log2 axis
    px = [x0 + 20 + (x1 - x0 - 40) * i / (n - 1) for i in range(n)]
    for i, x in enumerate(xs):
        s.append(
            f'<text class="ax" x="{px[i]:.1f}" y="{y1 + 20}" '
            f'text-anchor="middle">{x}</text>'
        )
    s.append(
        f'<text class="ax" x="{(x0 + x1) / 2:.1f}" y="{y1 + 42}" '
        f'text-anchor="middle">{escape(xlabel)}</text>'
    )
    pys = {}
    for (name, vals), (lc, mc) in zip(series.items(), (("la", "ma"), ("lb", "mb"))):
        py = [y1 - (y1 - y0) * v / ymax for v in vals]
        pys[name] = py
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{px[i]:.1f},{py[i]:.1f}" for i in range(n)
        )
        s.append(f'<path class="{lc}" d="{d}"><title>{name}</title></path>')
        for i in range(n):
            s.append(
                f'<circle class="{mc}" cx="{px[i]:.1f}" cy="{py[i]:.1f}" r="4.5">'
                f"<title>{name}, {xs[i]} concurrent: {vals[i]:.1f} tok/s</title>"
                "</circle>"
            )
    # values at the first and last point: the upper series above, the lower below
    names = list(series)
    for k, name in enumerate(names):
        other = pys[names[1 - k]]
        for i in (0, n - 1):
            dy = -11 if pys[name][i] <= other[i] else 20
            s.append(
                f'<text class="v" x="{px[i]:.1f}" y="{pys[name][i] + dy:.1f}" '
                f'text-anchor="middle">{series[name][i]:.0f}</text>'
            )
    # direct labels at the line ends, at least 18 px apart
    ends = sorted((pys[nm][-1], nm, cls) for nm, cls in zip(names, ("la", "lb")))
    if ends[1][0] - ends[0][0] < 18:
        mid = (ends[0][0] + ends[1][0]) / 2
        ends = [(mid - 9, *ends[0][1:]), (mid + 9, *ends[1][1:])]
    for y, name, cls in ends:
        s.append(
            f'<line class="{cls}" x1="{px[-1] + 12:.1f}" x2="{px[-1] + 30:.1f}" '
            f'y1="{y:.1f}" y2="{y:.1f}"/>'
        )
        s.append(
            f'<text class="lg" x="{px[-1] + 36:.1f}" y="{y + 4.5:.1f}">{name}</text>'
        )
    return footer(s, note)


def bar_path(x, y, w, h, cls, tip):
    r = min(4, h)
    return (
        f'<path class="{cls}" d="M{x:.1f},{y + h:.1f} V{y + r:.1f} '
        f"Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + w - r:.1f} "
        f'Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z">'
        f"<title>{escape(tip)}</title></path>"
    )


def bar_chart(title, sub, cats, series, ymax, step, unit, note, sep_after):
    s = head(title, sub)
    x0, x1, y0, y1 = L, W - R, T + 10, H - B
    y_axis(s, ymax, step, unit, x0, x1, y0, y1)
    slot = (x1 - x0) / len(cats)
    bw = min(46, (slot - 30) / 2)
    for i, cat in enumerate(cats):
        cx = x0 + slot * (i + 0.5)
        s.append(
            f'<text class="ax" x="{cx:.1f}" y="{y1 + 20}" '
            f'text-anchor="middle">{cat}</text>'
        )
        for k, (name, vals) in enumerate(series.items()):
            h = (y1 - y0) * vals[i] / ymax
            bx = cx - bw - 1 if k == 0 else cx + 1  # 2 px gap between the pair
            tip = f"{name}, {cat}: {vals[i]:.0f}"
            s.append(bar_path(bx, y1 - h, bw, h, ("fa", "fb")[k], tip))
            s.append(
                f'<text class="v" x="{bx + bw / 2:.1f}" y="{y1 - h - 7:.1f}" '
                f'text-anchor="middle">{vals[i]:.0f}</text>'
            )
    xs = x0 + slot * (sep_after + 1)
    s.append(
        f'<line class="g" x1="{xs:.1f}" x2="{xs:.1f}" y1="{y0}" y2="{y1 + 30}" '
        'stroke-dasharray="3 3"/>'
    )
    for k, name in enumerate(series):
        y = y0 + 10 + 24 * k
        s.append(
            f'<rect class="{("fa", "fb")[k]}" x="{x1 + 18}" y="{y - 10}" '
            'width="14" height="14" rx="3"/>'
        )
        s.append(f'<text class="lg" x="{x1 + 38}" y="{y + 2}">{name}</text>')
    return footer(s, note)


def mixed_chart(title, sub, mixed, note):
    h = 330
    s = head(title, sub, h)
    panels = [
        (
            "Total throughput (tok/s, higher is better)",
            {e: m["total_token_throughput"] for e, m in mixed.items()},
            axis(max(m["total_token_throughput"] for m in mixed.values()))[0],
            False,
        ),
        (
            "Mean time to first token (s, lower is better)",
            {e: m["mean_ttft_ms"] / 1000 for e, m in mixed.items()},
            axis(max(m["mean_ttft_ms"] for m in mixed.values()) / 1000)[0],
            True,
        ),
    ]
    for p, (ptitle, vals, vmax, secs) in enumerate(panels):
        px0, pw = 20 + p * 370, 340
        s.append(f'<text class="lg" x="{px0}" y="118">{ptitle}</text>')
        for k, (name, v) in enumerate(vals.items()):
            y = 140 + 62 * k
            w = (pw - 120) * v / vmax
            xe = px0 + 80 + w
            s.append(f'<text class="ax" x="{px0}" y="{y + 22}">{name}</text>')
            s.append(
                f'<path class="{("fa", "fb")[k]}" d="M{px0 + 80},{y + 4} '
                f"H{xe - 4:.1f} Q{xe:.1f},{y + 4} {xe:.1f},{y + 8} V{y + 28} "
                f'Q{xe:.1f},{y + 32} {xe - 4:.1f},{y + 32} H{px0 + 80} Z">'
                f"<title>{name}: {v:.1f}</title></path>"
            )
            label = f"{v:.1f} s" if secs else f"{v:.0f}"
            s.append(f'<text class="v" x="{xe + 8:.1f}" y="{y + 22}">{label}</text>')
    return footer(s, note, h)


def fmt_int(v):
    return f"{v:,.0f}"


def axis(vmax):
    """(top, step) of an axis from 0 that holds vmax with room for its label."""
    for step in (5, 10, 25, 50, 100, 200, 500, 1000):
        if vmax * 1.12 <= step * 6:
            break
    return step * (int(vmax * 1.12 / step) + 1), step


def pct_range(vals, refs):
    """'a-b %': the smallest and largest advantage of vals over refs."""
    d = [100 * (v / r - 1) for v, r in zip(vals, refs)]
    lo, hi = round(min(d)), round(max(d))
    return f"{lo} %" if lo == hi else f"{lo}-{hi} %"


def tables(run, prefixes, decode, decode1, prefill, mixed, mtp, mtp1):
    """Markdown with every measured number the docs quote, formatted as in the docs."""
    v, ll = NAMES
    ttft = {
        e: [load(run, f"{p}_{k}")["mean_ttft_ms"] / 1000 for _, k in PREFILL]
        for e, p in prefixes.items()
    }
    c32 = {
        e: load(run, f"{p}_decode_c32")["mean_ttft_ms"] / 1000
        for e, p in prefixes.items()
    }
    m1 = {e: load(run, f"{p}_mixed_c1_4096") for e, p in prefixes.items()}
    out = [
        "# Benchmark tables",
        "",
        "<!-- generated by benchmarks/pascal/make_charts.py; do not edit -->",
        "",
        "## Results table (docs/features/pascal_performance.md)",
        "",
        "| Workload | vLLM (this fork) | llama.cpp |",
        "| --- | --- | --- |",
    ]
    labels = [
        "Prefill, 1 request of 2,048 tokens: time to first token (prompt tokens/s)",
        "Prefill, 1 request of 4,096 tokens",
        "Prefill, 1 request of 8,192 tokens",
    ]
    for i, label in enumerate(labels):
        cells = [f"{ttft[e][i]:.2f} s ({fmt_int(prefill[e][i])})" for e in NAMES]
        out.append(f"| {label} | {cells[0]} | {cells[1]} |")
    for i, c in ((3, 4), (4, 8)):
        out.append(
            f"| Prefill, {c} concurrent requests of 4,096 tokens: prompt tokens/s | "
            f"{fmt_int(prefill[v][i])} | {fmt_int(prefill[ll][i])} |"
        )
    out.append(
        f"| Decode, 1 request (256 in, 512 out): {PER_REQ} | "
        f"{decode1[v]:.1f} | {decode1[ll]:.1f} |"
    )
    out.append(
        f"| Decode, 1 request: total output tokens/s | "
        f"{decode[v][0]:.1f} | {decode[ll][0]:.1f} |"
    )
    for i, c in enumerate(CONC[1:], 1):
        label = (
            "Decode, 2 concurrent (256 in, 256 out): total output tokens/s"
            if c == 2
            else f"Decode, {c} concurrent"
        )
        out.append(f"| {label} | {decode[v][i]:.1f} | {decode[ll][i]:.1f} |")
    out.append(
        f"| Decode, 32 concurrent: mean time to first token | "
        f"{c32[v]:.1f} s | {c32[ll]:.1f} s |"
    )
    cells = [
        f"{m1[e]['mean_ttft_ms'] / 1000:.1f} s, {per_request(m1[e]):.1f}" for e in NAMES
    ]
    out.append(
        "| Mixed, 1 request (4,096 in, 512 out): time to first token, "
        f"decode speed per request | {cells[0]} | {cells[1]} |"
    )
    out.append(
        "| Mixed, 16 concurrent (2,048 in, 256 out): total tokens/s | "
        f"{fmt_int(mixed[v]['total_token_throughput'])} | "
        f"{fmt_int(mixed[ll]['total_token_throughput'])} |"
    )
    out.append(
        "| Mixed, 16 concurrent: mean time to first token | "
        f"{mixed[v]['mean_ttft_ms'] / 1000:.1f} s | "
        f"{mixed[ll]['mean_ttft_ms'] / 1000:.1f} s |"
    )
    if mtp:
        out += [
            "",
            "## MTP table (docs/features/pascal_performance.md)",
            "",
            "| Decode | vLLM MTP | llama.cpp MTP | vLLM without MTP |",
            "| --- | --- | --- | --- |",
            f"| 1 request: {PER_REQ} | {mtp1[v]:.1f} | {mtp1[ll]:.1f} | "
            f"{decode1[v]:.1f} |",
            "| 1 request: total output tokens/s | "
            f"{mtp[v][0]:.1f} | {mtp[ll][0]:.1f} | {decode[v][0]:.1f} |",
        ]
        for i, c in enumerate(MTP_CONC[1:], 1):
            label = f"{c} concurrent" + (": total output tokens/s" if c == 2 else "")
            out.append(
                f"| {label} | {mtp[v][i]:.1f} | {mtp[ll][i]:.1f} | "
                f"{decode[v][CONC.index(c)]:.1f} |"
            )
    lo4 = CONC.index(4)
    p1 = [prefill[ll][i] / prefill[v][i] for i in range(3)]
    out += [
        "",
        "## Figures quoted in prose (summary, README, pascal_gguf_qwen4.md)",
        "",
        f"* Total output tokens/s at {CONC[-1]} concurrent: vLLM {decode[v][-1]:.0f}, "
        f"llama.cpp {decode[ll][-1]:.0f}",
        "* vLLM's total output tokens/s over llama.cpp's from 4 concurrent up: "
        + pct_range(decode[v][lo4:], decode[ll][lo4:]),
        "* Mixed, 16 concurrent: total tokens/s vLLM "
        f"{fmt_int(mixed[v]['total_token_throughput'])}, llama.cpp "
        f"{fmt_int(mixed[ll]['total_token_throughput'])}; mean time to first token "
        f"{mixed[v]['mean_ttft_ms'] / 1000:.1f} s vs "
        f"{mixed[ll]['mean_ttft_ms'] / 1000:.1f} s",
        f"* 1 request, {PER_REQ}: vLLM {decode1[v]:.1f}, llama.cpp {decode1[ll]:.1f}",
        f"* 1 request, total output tokens/s: vLLM {decode[v][0]:.1f}, "
        f"llama.cpp {decode[ll][0]:.1f}",
        f"* 1-request prefill, llama.cpp / vLLM: {min(p1):.2f}-{max(p1):.2f}x",
        "* Concurrent prefill (4 and 8 x 4,096), prompt tokens/s: vLLM "
        f"{fmt_int(prefill[v][3])} / {fmt_int(prefill[v][4])}, llama.cpp "
        f"{fmt_int(prefill[ll][3])} / {fmt_int(prefill[ll][4])}",
    ]
    if mtp:
        out.append(
            f"* MTP, 1 request, {PER_REQ}: vLLM {mtp1[v]:.1f}, llama.cpp {mtp1[ll]:.1f}"
        )
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, help="serve_bench.sh output directory")
    ap.add_argument("--mtp-results", help="output of the vllm_mtp/llama_mtp phases")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vllm-prefix", default="vllm")
    ap.add_argument("--llama-prefix", default="llama")
    ap.add_argument("--vllm-mtp-prefix", default="vllm_mtp")
    ap.add_argument("--llama-mtp-prefix", default="llama_mtp")
    ap.add_argument("--setup", required=True, help="hardware/model line")
    ap.add_argument("--reservation", required=True, help="slots/context/pool line")
    ap.add_argument("--mtp-reservation", default="")
    ap.add_argument("--name", default="pascal", help="output file prefix")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prefixes = dict(zip(NAMES, (a.vllm_prefix, a.llama_prefix)))
    run = a.results
    if all(
        os.path.exists(os.path.join(run, f"{p}_decode_c64.json"))
        for p in prefixes.values()
    ):
        CONC.append(64)

    # total output tokens/s (output_throughput, TTFT included) at every concurrency
    decode = {
        e: [load(run, f"{p}_decode_c{c}")["output_throughput"] for c in CONC]
        for e, p in prefixes.items()
    }
    # one request: also the decode speed per request (1000 / mean TPOT)
    decode1 = {e: per_request(load(run, f"{p}_decode_c1")) for e, p in prefixes.items()}
    prefill = {
        e: [
            prefill_rate(load(run, f"{p}_{k}"), k.startswith("prefillc"))
            for _, k in PREFILL
        ]
        for e, p in prefixes.items()
    }
    mixed = {e: load(run, f"{p}_mixed_c16_2048") for e, p in prefixes.items()}
    method = "vllm bench serve, random prompts, ignore_eos, temperature 0."
    charts = {
        "decode": line_chart(
            "Total decode throughput vs concurrent requests",
            [a.setup, a.reservation, TOTAL_OUT_LINE],
            CONC,
            decode,
            *axis(max(max(v) for v in decode.values())),
            "total output tok/s",
            "concurrent requests (256 in, 256 out; 1 request: 512 out)",
            f"Higher is better. {method} MTP off.",
        ),
        "prefill": bar_chart(
            "Prefill throughput",
            [a.setup, a.reservation + " One output token per request."],
            [c for c, _ in PREFILL],
            prefill,
            *axis(max(max(v) for v in prefill.values())),
            "prompt tok/s",
            "Higher is better. 1 × N: one request, N / time to first token. "
            "4 × 4k, 8 × 4k: concurrent requests, total prompt tokens / time.",
            2,
        ),
        "mixed": mixed_chart(
            "Mixed load: 16 concurrent requests "
            "(2,048 prompt + 256 output tokens each)",
            [a.setup, a.reservation],
            mixed,
            f"{method} MTP off.",
        ),
    }
    mtp = mtp1 = None
    if a.mtp_results:
        mprefixes = dict(zip(NAMES, (a.vllm_mtp_prefix, a.llama_mtp_prefix)))
        mtp = {
            e: [
                load(a.mtp_results, f"{p}_decode_c{c}")["output_throughput"]
                for c in MTP_CONC
            ]
            for e, p in mprefixes.items()
        }
        mtp1 = {
            e: per_request(load(a.mtp_results, f"{p}_decode_c1"))
            for e, p in mprefixes.items()
        }
        charts["mtp"] = line_chart(
            "Decode with MTP speculative decoding (1 draft token)",
            [a.setup, a.mtp_reservation or a.reservation, TOTAL_OUT_LINE],
            MTP_CONC,
            mtp,
            150,
            25,
            "total output tok/s",
            "concurrent requests",
            "Experimental. Upper bound: random prompts, 85-91 % draft acceptance. "
            "vLLM drafts at <= 4 concurrent, llama.cpp always.",
        )
    for key, svg in charts.items():
        with open(os.path.join(a.out, f"{a.name}_{key}.svg"), "w") as f:
            f.write(svg)

    rows = ["chart,metric,x,vllm,llama_cpp,unit"]
    for i, c in enumerate(CONC):
        v, ll = decode["vLLM"][i], decode["llama.cpp"][i]
        rows.append(f"decode,{TOTAL_OUT},{c},{v:.1f},{ll:.1f},tok/s")
    rows.append(
        f"decode,{PER_REQ},1,{decode1['vLLM']:.1f},{decode1['llama.cpp']:.1f},tok/s"
    )
    for i, (c, _) in enumerate(PREFILL):
        v, ll = prefill["vLLM"][i], prefill["llama.cpp"][i]
        rows.append(f"prefill,prompt throughput,{c},{v:.0f},{ll:.0f},tok/s")
    if mtp:
        for i, c in enumerate(MTP_CONC):
            v, ll = mtp["vLLM"][i], mtp["llama.cpp"][i]
            rows.append(f"mtp,{TOTAL_OUT},{c},{v:.1f},{ll:.1f},tok/s")
        rows.append(f"mtp,{PER_REQ},1,{mtp1['vLLM']:.1f},{mtp1['llama.cpp']:.1f},tok/s")
    mv, ml = mixed["vLLM"], mixed["llama.cpp"]
    rows.append(
        f"mixed,total throughput,16,{mv['total_token_throughput']:.0f},"
        f"{ml['total_token_throughput']:.0f},tok/s"
    )
    rows.append(
        f"mixed,mean TTFT,16,{mv['mean_ttft_ms'] / 1000:.1f},"
        f"{ml['mean_ttft_ms'] / 1000:.1f},s"
    )
    with open(os.path.join(a.out, f"{a.name}.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    md = tables(run, prefixes, decode, decode1, prefill, mixed, mtp, mtp1)
    with open(os.path.join(a.out, f"{a.name}_table.inc.md"), "w") as f:
        f.write(md)
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
