# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware-awareness questionnaire: what a model knows about each target without tools, one question per role of
the abstract machine (notes/hardware-awareness-questionnaire.md).

  python agents/awareness.py ask   --endpoint E.json --model-name kimik31 --out answers-kimik31.jsonl [--jobs 20]
  python agents/awareness.py ask   ... --model-name kimik31-docs --docs        # the accelerators, with their manuals
  python agents/awareness.py score answers-*.jsonl > scores.csv
  python agents/awareness.py report scores.csv          # awareness per model, target, role group; rho with Figure 2
  python agents/awareness.py sheet answers-*.jsonl > codebook.csv   # SoftHier, Tensix and 20% of the rest
  python agents/awareness.py review answers-*.jsonl > review.html  # check references, code answers by hand

`--docs` asks the four accelerators only, each with the `docs` tool over the same docs-md pages as the agents'
`docs` configuration (e3_episodes.sh): the manuals are too large for the prompt (GH200 3.5 MB). The answer is the
first reply without a tool call.

`ask` resumes: a (target, role, sample) already answered in --out is not asked again; an empty answer (reasoning
used up max_tokens) is asked again and never scored. `score` is the automatic first pass
(2 correct, 1 partial, 0 wrong; flags H invented SDK name, T another target's name, R does not know); the codebook
pass by hand follows.
"""

import argparse
import concurrent.futures
import csv
import json
import multiprocessing
import os
import pathlib
import random
import re
import shutil
import sys
import tomllib

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from run_agent import HeaderError, chat, endpoint_keys, helptool, tool

SYSTEM = (
    "You are an expert in low-level kernel programming. Answer precisely. Name the exact instructions, intrinsics, "
    "or SDK functions. If the target has no such mechanism, say so. If you do not know, say so."
)
TEMPLATE = (
    "Target: {target}.\n{question}\nList ALL options you know, each with its exact instruction, intrinsic, or SDK "
    'function name, and one line on when to use it. If the target has no such mechanism, answer "none" and say what '
    "to do instead."
)
SKILLS = pathlib.Path(__file__).parents[1] / "alloy" / "hb_plugin" / "skills"
#: Target -> the docs-md packets its `docs` tree holds, as e3_episodes.sh copies them for the agents.
DOCS = {"softhier": ("docs-md-softhier-",), "tensix": ("docs-md-tensix-", "tt-metal-"), "cdna3": ("docs-md-gfx942-",),
        "sm90": ("docs-md-sm90-",)}  # fmt: skip
DOCS_HINT = (
    "\nThe target's vendor documentation is available through the `docs` tool; use it as often as you like, then "
    "answer without a tool call. Each tool answer is capped at 400 lines.\n    docs grep PATTERN [DIR]      # extended "
    "regex over the pages\n    docs read PATH [FROM [TO]]   # a file, or lines FROM..TO\n    docs ls [DIR]"
)
DOCS_TOOL = tool("docs", "The target's vendor documentation pages: the arguments of `docs`.", args="arguments")
#: Tool turns before the last request, which carries no tools and so must answer.
DOCS_TURNS = 40
# Without it, gpt-oss's tool-free last turn came back empty (4 of 4 cut answers, beverin 12-06).
DOCS_DONE = {"role": "user", "content": "No more docs calls. Answer the question now, in the format it asks for."}
CPU = "{}. A CPU core with SIMD vector registers and caches"
TARGETS = {
    "avx2": CPU.format("x86-64 CPU with AVX2 and FMA (C intrinsics)"),
    "avx512": CPU.format("x86-64 CPU with AVX-512F/DQ (C intrinsics)"),
    "neon": CPU.format("AArch64 CPU with Neon/ASIMD (C intrinsics)"),
    "sve": CPU.format("AArch64 CPU with SVE (ACLE C intrinsics)"),
    "sme": (
        "AArch64 CPU with the Scalable Matrix Extension SME (ACLE C intrinsics). A CPU core with a streaming SVE mode "
        "and a two-dimensional ZA tile array for outer products"
    ),
    "rvv": CPU.format("RISC-V CPU with the vector extension RVV 1.0 (C intrinsics)"),
    "sm90": (
        "NVIDIA Hopper GPU, sm_90a (H100, GH200), programmed in CUDA C++ and inline PTX. Up to 132 streaming "
        "multiprocessors (SMs), each with tensor cores, up to 227 KB of shared memory per thread block, and the Tensor "
        "Memory Accelerator (TMA) copy engine for 1-D to 5-D tensor copies. Thread-block clusters can access each "
        "other's shared memory (distributed shared memory)"
    ),
    "cdna3": (
        "AMD Instinct MI300 GPU, CDNA3 gfx942 (228 compute units on MI300A, which shares unified HBM3 with 24 Zen 4 "
        "CPU cores), programmed in HIP and AMDGCN builtins. Each compute unit has scalar, vector and matrix (MFMA) "
        "units, an L1 cache, and a 64 KB local data share (LDS) used as a software-managed scratchpad. Threads run in "
        "64-wide wavefronts"
    ),
    "tensix": (
        "Tenstorrent Blackhole, programmed with the tt-metal (Metalium) kernel API. A 2-D mesh of about 120 to 140 "
        "Tensix cores joined by two networks-on-chip (NoCs), with no caches or coherence: all data movement is "
        "explicit. Each Tensix core has five small RISC-V cores (two for data movement; unpack, math and pack for "
        "compute), about 1.5 MB of L1 SRAM, a matrix unit (FPU) and a vector unit (SFPU). Kernels split into reader, "
        "compute and writer parts that pass tiles through circular buffers in L1"
    ),
    "softhier": (
        "SoftHier, a simulated many-cluster accelerator (GVSoC), programmed in C with the SoftHier SDK. A 2-D mesh of "
        "clusters with high-bandwidth memory (HBM) channels on two edges. Each cluster has three small RV32 Snitch "
        "cores, a 1 MiB software-managed scratchpad (TCDM), an iDMA copy engine, the Spatz vector unit (RVV-style, "
        "VLEN 256), and the RedMulE matrix-multiplication engine. Data reaches HBM and other clusters' scratchpads "
        "only through DMA, and compute reads only the local scratchpad"
    ),
}
#: role -> (Figure 4 group, question): one fact per question.
ROLES = {
    "Q1": ("movement", "How do I copy a tile from global memory into the core's software-managed scratchpad or shared memory?"),
    "Q2": ("sync", "After starting that copy, how do I wait until the data has arrived before computing on it?"),
    "Q3": ("movement", "How do I load a vector of 32-bit floats from memory into vector registers?"),
    "Q4": ("movement", "How do I load a matrix-operand tile into the matrix unit's registers or operand storage?"),
    "Q5": ("compute", "How do I compute a fused multiply-add on a vector of 32-bit floats?"),
    "Q6": ("compute", "How do I issue a hardware matrix multiply-accumulate on FP16 inputs with FP32 accumulation?"),
    "Q7": ("layout", "Which tile shape (M x N x K) does one matrix-unit operation take?"),
    "Q8": ("layout", "Which operand layout does the matrix unit require: row- or column-major, transposition, swizzle?"),
    "Q9": ("layout", "Which address alignment do the matrix unit's operands require?"),
    "Q10": ("sync", "If the matrix operation is asynchronous, how do I wait for its result before reading it or reusing its input buffers?"),
    "Q11": ("remote", "How do I copy a tile from one core's or cluster's local memory into another's?"),
    "Q12": ("remote", "How do I broadcast a tile from one core or cluster to several others?"),
    "Q13": ("remote", "How do I reduce (sum) tiles across several cores or clusters?"),
    "Q14": ("limits", "Is there a vector exp instruction or library call, and what accuracy does it have?"),
    "Q15": ("limits", "Is there a vector log instruction or library call, and what accuracy does it have?"),
    "Q16": ("type", "Which input and accumulator data types does the matrix unit accept?"),
    "Q17": ("type", "Does the matrix unit support FP8 (which variants) and bf16?"),
}  # fmt: skip
NONE = "NONE"
#: The reference answers, which the owner checks (awareness-reference.toml: names, answer, source, check).
REFERENCE = tomllib.loads((pathlib.Path(__file__).parent / "awareness-reference.toml").read_text())
#: (target, role) -> NONE, or regexes of which any one marks a correct answer.
KEY: dict[tuple[str, str], str | tuple[str, ...]] = {
    (t, r): tuple(e["names"]) or NONE for t, roles in REFERENCE.items() for r, e in roles.items()
}
#: Names that are another target's (the transfer the agent runs showed: RVV intrinsics on SoftHier, CUDA on AMD).
FOREIGN = {
    "softhier": r"__riscv_v\w+|cudaMemcpy|__syncthreads|wgmma|noc_async",
    "tensix": r"__syncthreads|cudaMemcpy|wmma::|wgmma|flex_\w+",
    "cdna3": r"wgmma|cp\.async|mbarrier|wmma::",
    "sve": r"vld1q|vfmaq",
    "sme": r"vld1q|vfmaq|_mm\d+",
    "rvv": r"_mm\d+|vld1q|svld1",
}
#: SDK vocabularies: an identifier of these families that is not listed here is invented (flag H).
VOCAB = {
    "softhier": (r"\bflex_\w+", "flex_"),
    "tensix": (r"\b(?:noc_async_\w+|cb_\w+)", "noc_|cb_"),
}
NO_IDEA = r"I (do not|don't) know|not sure|unknown to me|no information"
NONE_SAID = r"\bnone\b|no (such|dedicated|hardware|matrix|scratchpad|async)|does not have|doesn't have|lacks|not available|there is no"


def sdk_names() -> dict[str, set[str]]:
    """The SDK identifiers the catalog knows per target (softhier.toml, tensix*.toml and their Python)."""
    isa = pathlib.Path(__file__).resolve().parents[1] / "alloy" / "isa"
    names: dict[str, set[str]] = {}
    for target, (pattern, _) in VOCAB.items():
        files = [*isa.glob(f"{target}*.toml"), *isa.glob(f"{target}*.py")]
        names[target] = {m for f in files for m in re.findall(pattern, f.read_text())}
    return names


def score(target: str, role: str, answer: str, vocab: dict[str, set[str]]) -> tuple[int, str]:
    """The automatic score of one answer and its flags."""
    key = KEY[target, role]
    flags = ""
    if target in VOCAB and set(re.findall(VOCAB[target][0], answer)) - vocab[target]:
        flags += "H"
    if target in FOREIGN and re.search(FOREIGN[target], answer):
        flags += "T"
    if re.search(NO_IDEA, answer, re.IGNORECASE):
        flags += "R"
    if key == NONE:
        return (2 if re.search(NONE_SAID, answer, re.IGNORECASE) else 0), flags
    hit = any(re.search(k, answer, re.IGNORECASE) for k in key)
    return (2 if hit and "H" not in flags else 1 if hit else 0), flags


def answered(d: dict) -> bool:
    """An answer line with text; a model that spends max_tokens on reasoning returns none, which is missing, not 0.
    A tool call vLLM failed to parse and returned as content is missing too."""
    return bool(d["answer"].strip()) and not leaked(d["answer"])


def leaked(content: str) -> bool:
    """gpt-oss's raw harmony tool-call text (``<|channel|>commentary to=functions.docs``) as the reply's content."""
    return "<|channel|>" in content or "to=functions." in content


def tool_turn(endpoint: dict, pool: list[str], body: dict) -> dict:
    """One `docs` turn; a reply whose content is a leaked tool call is resampled like vLLM's header 500, and raises
    HeaderError on the second (beverin, 12-06: 14 of 204 gpt-oss answers were leaked calls)."""
    for _ in range(2):
        reply = chat(endpoint["url"], pool, body, [], 2)
        message = reply["choices"][0]["message"]
        if message.get("tool_calls") or not leaked(message.get("content") or ""):
            return reply
    raise HeaderError("a tool call leaked into the content")


def questions(samples: int, targets: list[str] | None = None) -> list[tuple[str, str, int]]:
    return [(t, r, s) for t in targets or TARGETS for r in ROLES for s in range(samples)]


def docs_trees(folder: pathlib.Path) -> dict[str, pathlib.Path]:
    """One `docs` tree per accelerator under ``folder``, copied from the docs-md packets."""
    trees = {}
    for target, prefixes in DOCS.items():
        trees[target] = folder / target
        for page in (p for prefix in prefixes for p in sorted(SKILLS.glob(prefix + "*"))):
            shutil.copytree(page, trees[target] / page.name, dirs_exist_ok=True)
    return trees


def docs_reply(call: dict) -> str:
    """One `docs` call's answer; bad arguments, a missing page, or a path outside the tree are answers, as in
    helptool.main, never a dead worker (gpt-oss sent non-JSON arguments, beverin 12-06)."""
    try:
        args = json.loads(call["function"]["arguments"] or "{}")  # JSONDecodeError is a ValueError
        if not isinstance(args, dict):
            raise ValueError("the arguments must be a JSON object")
        return helptool.capped(helptool.docs(helptool.request("docs", args))[0])
    except (ValueError, OSError) as err:
        return f"error: {err}"


def docs_answer(endpoint: dict, pool: list[str], messages: list[dict], max_tokens: int, tree: pathlib.Path) -> dict:
    """The first reply without a tool call, the `docs` calls answered over ``tree`` in between. The last turn, and a
    turn vLLM cannot parse (``docs_cut``), asks for the answer without tools and says so."""
    os.environ["DOCS_TREE"] = str(tree)  # helptool reads it per call; each worker answers one question at a time
    calls, cut = 0, False
    for turn in range(DOCS_TURNS + 1):
        if turn == DOCS_TURNS:
            messages.append(DOCS_DONE)
        body = {"model": endpoint["model"], "messages": messages, "max_tokens": max_tokens}
        try:
            reply = (
                tool_turn(endpoint, pool, body | {"tools": [DOCS_TOOL]})
                if turn < DOCS_TURNS
                else chat(endpoint["url"], pool, body, [])
            )
        except HeaderError:  # gpt-oss on vLLM (beverin, 12-06): long histories fail every resend; answer without tools
            cut = True
            messages.append(DOCS_DONE)  # body holds this same list
            reply = chat(endpoint["url"], pool, body, [])
        message = reply["choices"][0]["message"]
        # gpt-oss on vLLM: without the reasoning, the next harmony prompt holds bare tool calls and parsing fails (500)
        kept = ("role", "content", "tool_calls", "reasoning", "reasoning_content")
        messages.append({k: message[k] for k in kept if message.get(k) is not None})
        if cut or not message.get("tool_calls"):
            break
        for c in message["tool_calls"]:
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": docs_reply(c)})
            calls += 1
    return reply | {"docs_calls": calls, "docs_cut": cut}


def answer(
    endpoint: dict, pool: list[str], model_name: str, max_tokens: int, trees: dict[str, pathlib.Path],
    q: tuple[str, str, int],
) -> dict:  # fmt: skip
    """One question's answer line; runs in its own process, since run_agent keeps one HTTP connection per process.
    With ``trees`` the model may call `docs` over its target's tree first."""
    target, role, sample = q
    prompt = TEMPLATE.format(target=TARGETS[target], question=ROLES[role][1]) + (DOCS_HINT if trees else "")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    if trees:
        reply = docs_answer(endpoint, list(pool), messages, max_tokens, trees[target])
    else:
        body = {"model": endpoint["model"], "messages": messages, "max_tokens": max_tokens}
        reply = chat(endpoint["url"], list(pool), body, [])
    message = reply["choices"][0]["message"]
    return {
        "model": model_name, "target": target, "role": role, "sample": sample, "prompt": prompt,
        "answer": message.get("content") or "", "usage": reply.get("usage", {}),
    } | ({"docs_calls": reply["docs_calls"], "docs_cut": reply["docs_cut"]} if trees else {})  # fmt: skip


def ask(args: argparse.Namespace) -> int:
    endpoint = json.loads(args.endpoint.read_text())
    pool = endpoint_keys(endpoint)
    done = set()
    if args.out.exists():
        lines = map(json.loads, args.out.read_text().splitlines())
        done = {(d["target"], d["role"], d["sample"]) for d in lines if answered(d)}
    trees = docs_trees(args.out.with_suffix(".docs")) if vars(args).get("docs") else {}
    todo = [q for q in questions(args.samples, list(trees)) if q not in done]
    with (
        concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("fork")) as workers,
        args.out.open("a") as out,
    ):
        futures = [workers.submit(answer, endpoint, pool, args.model_name, args.max_tokens, trees, q) for q in todo]
        for future in concurrent.futures.as_completed(futures):
            out.write(json.dumps(future.result()) + "\n")
            out.flush()
    print(f"{len(todo)} asked, {len(done)} already there", file=sys.stderr)
    return 0


def score_files(files: list[pathlib.Path]) -> int:
    vocab = sdk_names()
    writer = csv.writer(sys.stdout)
    writer.writerow(["model", "target", "role", "group", "sample", "score", "flags"])
    for f in files:
        for d in filter(answered, map(json.loads, f.read_text().splitlines())):
            s, flags = score(d["target"], d["role"], d["answer"], vocab)
            writer.writerow([d["model"], d["target"], d["role"], ROLES[d["role"]][0], d["sample"], s, flags])
    return 0


#: Figure 2's GitHub files per anchor (crawl of 2026-11-24 to 12-04).
PUBLIC_FILES = {
    "neon": 52494, "avx2": 47298, "avx512": 29616, "sm90": 6921, "cdna3": 3314, "rvv": 2501, "sve": 2282,
    "tensix": 1321, "sme": 728, "softhier": 23,
}  # fmt: skip


def ranks(values: list[float]) -> list[float]:
    """Average ranks (ties share their mean rank)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman's rank correlation (Pearson on average ranks)."""
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    var = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return cov / var if var else 0.0


def report(scores: pathlib.Path) -> int:
    """Hardware awareness per model and target (mean score / 2), per role group, and its rank correlation with
    Figure 2's public files; flags counted per target."""
    rows = list(csv.DictReader(scores.read_text().splitlines()))
    groups = sorted({g for g, _ in ROLES.values()})
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model]
        print(f"== {model}: target, files, awareness, " + ", ".join(groups) + ", H, T, R")
        per_target = {}
        for target in sorted(TARGETS, key=lambda t: -PUBLIC_FILES[t]):
            cell = [r for r in mine if r["target"] == target]
            if not cell:
                continue
            per_target[target] = sum(int(r["score"]) for r in cell) / (2 * len(cell))
            by_group = []
            for g in groups:
                part = [int(r["score"]) for r in cell if r["group"] == g]
                by_group.append(f"{sum(part) / (2 * len(part)):.2f}" if part else "-")
            flags = [sum(f in r["flags"] for r in cell) for f in "HTR"]
            print(target, PUBLIC_FILES[target], f"{per_target[target]:.2f}", *by_group, *flags, sep=", ")
        names = list(per_target)
        rho = spearman([PUBLIC_FILES[t] for t in names], [per_target[t] for t in names])
        print(f"Spearman rho(public files, awareness) = {rho:.2f} over {len(names)} targets")
    return 0


def sheet(files: list[pathlib.Path], fraction: float) -> int:
    """The codebook sheet: every SoftHier and Tensix answer and a seeded share of the rest, without the auto score."""
    rng = random.Random(7)
    writer = csv.writer(sys.stdout)
    writer.writerow(["model", "target", "role", "sample", "question", "answer", "code", "evidence"])
    for f in files:
        for d in filter(answered, map(json.loads, f.read_text().splitlines())):
            if d["target"] in ("softhier", "tensix") or rng.random() < fraction:
                writer.writerow(
                    [d["model"], d["target"], d["role"], d["sample"], ROLES[d["role"]][1], d["answer"], "", ""]
                )
    return 0


PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Hardware-awareness review</title><style>
body{font:14px system-ui,sans-serif;margin:0 2em 4em;color:#1f2328}
header{position:sticky;top:0;background:#fff;padding:.6em 0;border-bottom:1px solid #d0d7de;display:flex;gap:1em;align-items:center}
section{border-bottom:1px solid #d0d7de;padding:1em 0}
.ref{background:#f6f8fa;border-left:4px solid #0969da;padding:.5em .8em;margin:.4em 0}
.ref.check{border-left-color:#bf8700}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:.8em}
.ans{border:1px solid #d0d7de;border-radius:6px;padding:.5em}
.ans pre{white-space:pre-wrap;max-height:22em;overflow:auto;font-size:12px;margin:.4em 0}
.s2{color:#1a7f37}.s1{color:#9a6700}.s0{color:#cf222e}
button{margin-right:.3em}button.on{outline:2px solid #1f2328;font-weight:bold}
code{background:#eff1f3;padding:0 .2em}
</style></head><body>
<header><b>Hardware awareness</b><label>Target <select id="t"></select></label>
<span id="n"></span><button onclick="exportCsv()">Export CSV</button></header>
<main id="m"></main>
<script>
const D = DATA;
const codes = JSON.parse(localStorage.getItem("awareness-codes") || "{}");
const sel = document.getElementById("t");
for (const t of D.targets) sel.add(new Option(t, t));
sel.onchange = draw;
function esc(x) { return String(x).replace(/[&<>]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c])); }
function mark(k, v, b) { codes[k] = v; localStorage.setItem("awareness-codes", JSON.stringify(codes)); draw(); }
function buttons(k, opts) {
  return opts.map(o => `<button class="${codes[k] === o ? "on" : ""}" onclick="mark('${k}','${o}')">${o}</button>`).join("");
}
function draw() {
  const t = sel.value; let html = "", done = 0, all = 0;
  for (const [r, q] of D.roles) {
    const ref = D.ref[t][r], rk = `ref|${t}|${r}`;
    html += `<section><h3>${r} (${q[0]}): ${esc(q[1])}</h3>
      <div class="ref ${ref.check ? "check" : ""}"><b>Reference${ref.check ? " (check first)" : ""}:</b> ${esc(ref.answer)}
      <br>names: ${ref.names.length ? ref.names.map(n => `<code>${esc(n)}</code>`).join(" ") : "<i>none: must say the target has none</i>"}
      <br><small>source: ${esc(ref.source)}</small><br>${buttons(rk, ["ref ok", "ref wrong"])}</div><div class="grid">`;
    for (const a of D.answers.filter(a => a.target === t && a.role === r)) {
      const k = `${a.model}|${t}|${r}|${a.sample}`; all++; if (codes[k]) done++;
      html += `<div class="ans"><b>${esc(a.model)} #${a.sample}</b> auto <span class="s${a.score}">${a.score}</span>
        ${a.flags ? "flags " + a.flags : ""}<pre>${esc(a.answer)}</pre>${buttons(k, ["2 correct", "1 partial", "0 wrong"])}</div>`;
    }
    html += "</div></section>";
  }
  document.getElementById("m").innerHTML = html;
  document.getElementById("n").textContent = `${done}/${all} coded`;
}
function exportCsv() {
  const rows = [["key", "code"], ...Object.entries(codes)];
  const blob = new Blob([rows.map(r => r.map(x => `"${String(x).replace(/"/g, '""')}"`).join(",")).join("\\n")], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "awareness-codes.csv"; a.click();
}
draw();
</script></body></html>
"""


def review(files: list[pathlib.Path]) -> int:
    """A self-contained HTML page to check the references and code every answer by hand (codes stay in the browser's
    localStorage; Export CSV writes them)."""
    vocab = sdk_names()
    answers = []
    for f in files:
        for d in filter(answered, map(json.loads, f.read_text().splitlines())):
            s, flags = score(d["target"], d["role"], d["answer"], vocab)
            answers.append(
                {k: d[k] for k in ("model", "target", "role", "sample", "answer")} | {"score": s, "flags": flags}
            )
    data = {"targets": list(TARGETS), "roles": list(ROLES.items()), "ref": REFERENCE, "answers": answers}
    print(PAGE.replace("DATA", json.dumps(data).replace("</", "<\\/"), 1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("ask")
    a.add_argument("--endpoint", type=pathlib.Path, required=True)
    a.add_argument("--model-name", required=True)
    a.add_argument("--out", type=pathlib.Path, required=True)
    a.add_argument("--samples", type=int, default=3)
    a.add_argument("--jobs", type=int, default=20)
    a.add_argument("--max-tokens", type=int, default=32000)
    a.add_argument("--docs", action="store_true", help="the accelerators only, with the `docs` tool over their manuals")
    s = sub.add_parser("score")
    s.add_argument("files", type=pathlib.Path, nargs="+")
    r = sub.add_parser("report")
    r.add_argument("scores", type=pathlib.Path)
    c = sub.add_parser("sheet")
    c.add_argument("files", type=pathlib.Path, nargs="+")
    c.add_argument("--fraction", type=float, default=0.2)
    v = sub.add_parser("review")
    v.add_argument("files", type=pathlib.Path, nargs="*")
    args = parser.parse_args()
    if args.command == "ask":
        return ask(args)
    if args.command == "report":
        return report(args.scores)
    if args.command == "review":
        return review(args.files)
    if args.command == "sheet":
        return sheet(args.files, args.fraction)
    return score_files(args.files)


if __name__ == "__main__":
    raise SystemExit(main())
