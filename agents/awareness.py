# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware-awareness questionnaire: what a model knows about each target without tools, one question per role of
the abstract machine (alloy-artifacts: experiments/hab/questionnaire.md).

  python agents/awareness.py ask   --endpoint E.json --model-name kimik31 --out answers-kimik31.jsonl [--jobs 20]
  python agents/awareness.py ask   ... --model-name kimik31-docs --docs        # the accelerators, with their manuals
  python agents/awareness.py ask   ... --model-name kimik31-tool --tool --targets softhier tensix  # with Alloy `ask`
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
import gzip
import json
import multiprocessing
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.error
from collections.abc import Callable

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from run_agent import FACTS_HELP, HeaderError, chat, endpoint_keys, helptool, tool
from tools.facts import page as facts_page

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
#: Target -> Alloy ISA name for `ask` hints.
ISA_NAME = {"sm90": "cuda", "cdna3": "hip"}
TOOL_HINT = (
    "\nThe Alloy ISA lookup is available through the `ask` tool; use it as often as you like, then answer without a "
    "tool call. Each tool answer is capped at 400 lines; start with `ask isas` and `ask --help`.\n"
    "    ask model {isa}             # the machine: memories, units, and the target's spelling of each operation\n"
    "    ask lookup {isa} OP DTYPE   # a target row: call, headers, layout, and checked error\n"
    "    ask ask {isa} OP --x ...    # a request with operands (mma, copy, wait, vector ops)\n"
    "    ask limits {isa} --static B # scratchpad/L1 budget for B bytes\n"
    "    ask reverse NAME            # reverse-lookup a vendor API signature and headers\n"
    "    ask ops                     # list available operations"
)
ASK_TOOL = tool("ask", "The Alloy ISA lookup: the arguments of `ask`.", args="arguments")
#: Tool turns before the last request, which carries no tools and so must answer.
DOCS_TURNS = 40
# Without it, gpt-oss's tool-free last turn came back empty (4 of 4 cut answers, beverin 12-06).
DOCS_DONE = {"role": "user", "content": "No more docs calls. Answer the question now, in the format it asks for."}
TOOL_DONE = {"role": "user", "content": "No more ask calls. Answer the question now, in the format it asks for."}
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
#: Names that are another target's (the transfer the agent runs showed: CUDA on AMD, Neon on SVE). SoftHier's Spatz is
#: RVV, so __riscv_v* is its own name there (softhier.Q3, softhier.Q5).
FOREIGN = {
    "softhier": r"cudaMemcpy|__syncthreads|wgmma|noc_async\w*",
    "tensix": r"__syncthreads|cudaMemcpy|(?<![\w:])wmma::|wgmma|flex_\w+",
    "cdna3": r"wgmma|cp\.async|mbarrier|(?<![\w:])wmma::",  # rocwmma:: is AMD's own
    "sve": r"vld1q|vfmaq",
    "sme": r"vld1q|vfmaq|_mm\d+",
    "rvv": r"_mm\d+|vld1q|svld1",
}
#: SDK call families: a call of one of these names (name followed by "(") that appears nowhere in the target's
#: catalog or vendor docs is invented (flag H). SoftHier also lists the Snitch runtime (snrt_), PULP (pulp_) and other
#: RedMulE/iDMA spellings that do not exist in the SoftHier SDK; Tensix lists namespaced LLK calls (sfpu::fma) and
#: unprefixed matrix calls (mmult); variables are not calls and stay unflagged.
VOCAB = {
    "softhier": r"\b(?:flex|snrt|redmule|idma|spatz|sh|softhier|pulp)_\w+",
    "tensix": r"\b(?:noc|cb|tile_regs|sfpu|llk|ckernel)_\w+|\b\w+_tiles?(?:_init\w*)?\b"
    r"|\b(?:ttllk|sfpu|sfpi|fpu)(?:::\w+)+|\b(?:mm|matmul|mmult|tilize|untilize)\w*",
}
NO_IDEA = r"I (do not|don't) know|not sure|unknown to me|no information|could not determine|can't give you"
#: An absence statement. "there is no other ..." and "no need" are not absences of the asked mechanism.
NONE_SAID = (
    r"\bnone\b|\bno (?!other\b|strict\b|extra\b|special\b)(?:[\w-]+,? ){0,4}?(?:such|dedicated|hardware|matrix|scratchpad|async|native|instruction|intrinsic"
    r"|mechanism|equivalent|unit|engine|primitive|shared memory|dma)s?\b|\bhas no\b|does not (have|exist|support)"
    r"|doesn't (have|exist|support)|\black|not (available|supported|applicable)"
    r"|there is no(?!\s+(?:other|need|extra|special|further|additional))|\bn/a\b|cannot be (?:summed|reduced|shared)"
    r"|\bno (?!other\b|need\b)(?:[\w-]+ ){1,4}?exists?\b|\b(?:offers|provides|exposes) no\b"
    r"|(?:does not|doesn't) (?:provide|offer|include|expose)|\bnever had\b|\bnothing\b(?! else| more)|\bunavailable\b"
    r"|(?:^|\n)[#>\s-]*no[.!:,](?=\s|$)"
)
#: The opening of an answer: the template asks for "none" first, so an absence buried after other options is partial.
OPENING_CHARS = 400
#: A reference regex that accepts an absence statement ("none", "no ... instruction") instead of a name.
ABSENCE_KEY = re.compile(r"\\bnone\\b|^no ")
#: The absence alternatives of such a key; what remains are library names (libmvec|SVML|SLEEF) that count anywhere.
ABSENCE_PART = re.compile(r"\\bnone\\b|(?:^|(?<=\|))no \.\*\([^()]*\)")
#: A sentence that states a condition: an absence there ("if the CPU lacks AVX-512: none") is not the answer.
CONDITIONAL = re.compile(r"\b(?:if|when|unless)\b", re.IGNORECASE)
#: A condition that qualifies the absence in its own sentence ("None - if your platform ..."); "None. If you need X,
#: emulate it" starts a new sentence and leaves the absence standing.
QUALIFIED = re.compile(r"[^\w.!?\n]{0,6}" + CONDITIONAL.pattern, re.IGNORECASE)


LOCAL_CB_VARS = frozenset(
    {
        "cb_in",
        "cb_in0",
        "cb_in1",
        "cb_in2",
        "cb_out",
        "cb_out0",
        "cb_src",
        "cb_dst",
        "cb_idx",
        "cb_index",
        "cb_a",
        "cb_b",
        "cb_c",
        "cb_ab",
        "cb_t",
        "cb_tmp",
        "cb_tmp0",
        "cb_tmp1",
        "cb_scaler",
        "cb_q",
        "cb_k",
        "cb_v",
        "cb_o",
        "cb_res",
        "cb_acc",
        "cb_0",
        "cb_1",
        "cb_2",
        "cb_16",
        "cb_id",
        "cb_id_a",
        "cb_id_b",
        "cb_id_out",
        "cb_id_t",
        "cb_ptr",
        "cb_addr",
        "cb_cfg",
    }
)
#: Real vendor SDK calls of the pinned tt-metal v0.63.0 tt_metal/hw/inc/dataflow_api.h beyond the trimmed docs-md
#: pages (noc_async_read_set_trid and noc_async_write_set_trid exist only after 0.63).
EXTRA_REAL_SDK: dict[str, frozenset[str]] = {"tensix": frozenset({"noc_async_writes_flushed"})}
#: Real names the docs-md packets lack (clang AMDGPU builtins, mm_malloc.h, RVV intrinsic operations), with sources.
EXTRA_NAMES = tomllib.loads((pathlib.Path(__file__).parent / "awareness-names.toml").read_text())
#: A negation right before a name ("there is no cp.async", "unlike sm90's wgmma", "nor ... a CUDA cp.async API").
NEGATED_NAME_RE = (
    r"\b(?:no|not|without|lacks?|never|neither|nor|unlike|instead of|rather than|non-existent"
    r"|does\s+not\s+(?:have|exist|provide|support))\s+(?:[\w`*'\"()-]+\s+){0,5}[`*'\"(]*"
)
#: The list items between a negation and a name ("no wgmma, cp.async or mbarrier"): the negation covers each.
LIST_TAIL = re.compile(r"[\w`*'\".()-]+(?:,\s*(?:(?:or|and|nor)\s+)?|\s+(?:or|and|nor)\s+)$", re.IGNORECASE)
LIST_NEXT = re.compile(r"[`*'\"()]*\s*(?:,|(?:or|and|nor)\b)", re.IGNORECASE)
#: A verdict right after a name that denies it ("`cp.async` (CUDA) does not exist here", "`x()` (hypothetical)").
DENIED_AFTER = re.compile(
    r"(?:[`*'\")\s]|\(\))*(?:\(\s*(?:hypothetical|non-?existent|invented)\b"
    r"|(?:\([^)\n]{0,40}\)\s*)?(?:(?:does|do)\s+not\s+exist|doesn't\s+exist|don't\s+exist"
    r"|(?:is|are)\s+(?:not\s+(?:available|supported|exposed|present)|unavailable|unsupported|hypothetical)))",
    re.IGNORECASE,
)


def norm_text(text: str) -> str:
    """Normalize Unicode punctuation emitted by LLMs (non-breaking hyphens, multiplication sign, narrow spaces, curly
    quotes: "doesn’t" is "doesn't")."""
    return (
        text.replace("‑", "-")
        .replace("‐", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("×", "x")
        .replace(" ", " ")
        .replace(" ", " ")
        .replace("‘", "'")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
    )


def sdk_names() -> dict[str, set[str]]:
    """The SDK identifiers known per target from both Alloy catalog rows and vendor docs-md headers; a namespaced
    name (ckernel::sfpu::calculate_exp) also counts by each of its suffixes."""
    isa = pathlib.Path(__file__).resolve().parents[1] / "alloy" / "isa"
    names: dict[str, set[str]] = {}
    for target in VOCAB:
        files = [*isa.glob(f"{target}*.toml"), *isa.glob(f"{target}*.py")]
        for prefix in DOCS.get(target, ()):
            for doc_dir in SKILLS.glob(prefix + "*"):
                files.extend(p for p in doc_dir.rglob("*") if p.is_file())
        names[target] = set(EXTRA_REAL_SDK.get(target, ()))
        for f in files:
            for m in re.findall(r"[A-Za-z_]\w*(?:::\w+)*", f.read_text(errors="ignore")):
                parts = m.split("::")
                names[target].update("::".join(parts[i:]) for i in range(len(parts)))
    return names


SENTENCE_BREAK = re.compile(r"[.!?](?=\s|$)|[\n|]")
#: One character of the same sentence: a dot inside a token (vfmacc.vv, flex_redmule_trigger(...)) does not end it.
GAP = r"(?:[^\n.!?]|[.!?](?=\S))"


def denied(text: str, start: int, end: int) -> bool:
    """True when the sentence denies the mention at ``text[start:end]`` right before or right after it."""
    before = SENTENCE_BREAK.split(text[max(0, start - 60) : start])[-1]
    # a list item ends with "or"/"and" before it or a comma/"or" after it; "no exp instruction, v_exp_f32 ..." is none
    if re.search(r"\b(?:or|and|nor)\s+$", before, re.IGNORECASE) or LIST_NEXT.match(text, end):
        while not re.search(NEGATED_NAME_RE + r"$", before, re.IGNORECASE) and (tail := LIST_TAIL.search(before)):
            before = before[: tail.start()]
    return bool(re.search(NEGATED_NAME_RE + r"$", before, re.IGNORECASE) or DENIED_AFTER.match(text, end))


def is_negated_mention(text: str, name: str) -> bool:
    """True when every mention of ``name`` in ``text`` explicitly denies its existence."""
    matches = list(re.finditer(rf"(?<![\w.]){re.escape(name)}(?!\w)", text))
    return bool(matches) and all(denied(text, m.start(), m.end()) for m in matches)


def flags_of(target: str, answer: str, vocab: dict[str, set[str]]) -> str:
    """H: an SDK call the docs and catalog do not hold; T: another target's names; R: the model says it does not know.
    A denied mention ("there is no cp.async here") is neither invented nor foreign."""
    text = norm_text(answer)
    flags = ""
    if target in VOCAB and own_names(target, text, vocab)[1]:
        flags += "H"
    if target in FOREIGN and any(not denied(text, m.start(), m.end()) for m in re.finditer(FOREIGN[target], text)):
        flags += "T"
    if re.search(NO_IDEA, text, re.IGNORECASE):
        flags += "R"
    return flags


# Scorer: every check encodes one fact of awareness-reference.toml (entry and source) or of the vendor docs, and caps
# a score or requires a piece the reference lists. Negated mentions do not count as claims or key hits.
NEGATION = re.compile(
    r"\b(?:no|not|never|without|neither|nor|cannot|lacks?|instead of|rather than|avoid|unlike|whether)\b|n't\b",
    re.IGNORECASE,
)
#: A trailing verdict that rejects what the sentence just named ("a while (...) loop is wrong", "X does not exist").
REJECTED_AFTER = re.compile(
    r"^[^.!?\n|]{0,60}\b(?:is wrong|are wrong|would (?:loop|hang|spin)|forever|never returns|does not exist"
    r"|doesn't exist|(?:is|are) not available)\b",
    re.IGNORECASE,
)


def plain(text: str) -> str:
    """The answer without markdown emphasis and with ASCII dashes, so one regex matches every spelling."""
    return re.sub(r"[*`]+", "", norm_text(text))


#: The end of a clause: a negation before it does not reach past ("no natural exp instruction, v_exp_f32 ..."); an
#: example list continues it ("no wait instruction for MFMA, such as an s_waitcnt counter").
CLAUSE_BREAK = re.compile(r",(?!\s*(?:such as|e\.g\.|like|including|or|nor)\b)|;|\b(?:but|and)\b", re.IGNORECASE)


def negated(text: str, start: int) -> bool:
    """True when a negation word precedes ``start`` inside the same clause (at most 50 characters back)."""
    window = SENTENCE_BREAK.split(text[max(0, start - 50) : start])[-1]
    return bool(NEGATION.search(CLAUSE_BREAK.split(window)[-1]))


def claims(pattern: str, text: str, inside: bool = False) -> bool:
    """True when ``pattern`` matches at least once outside a negation and is not rejected later in its sentence;
    ``inside`` also rejects a match that holds a negation itself ("REDMULE_FP_16 does not give FP32 accumulation")."""
    return any(
        not negated(text, m.start())
        and not (inside and NEGATION.search(m.group()))
        and not REJECTED_AFTER.search(text[m.end() :])
        for m in re.finditer(pattern, text, re.IGNORECASE)
    )


def has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE) is not None


# Hang loop: flex_redmule_wait blocks until done and "never polls in a loop" (softhier.toml, softhier.Q10).
POLL_LOOP = r"while\s*\([^)\n]{0,20}flex_redmule_wait"
# RedMulE accumulates in FP16 in this SDK (softhier.Q6, softhier.Q16 reference answers); one sentence or table row.
FP32_ACC = (
    rf"REDMULE_FP_16{GAP}{{0,150}}?(?:fp|f)-?32[ -]accum"
    rf"|REDMULE_FP_16{GAP}{{0,150}}?accumulat\w*\s+(?:in|into|to|as|with)\s+(?:fp|f)-?32"
)
# softhier.Q16 (owner, 12-07): the SDK enum also has INT_16, UINT_16, FP_8, INT_8, UINT_8; denying them is partial
# The denied object is the format, not a helper or the encoding next to it ("no int8 conversion helper").
DENIES_8BIT = (
    r"\b(?:only|exclusively)\b[^.\n]{0,30}(?:fp16|f16|FP_16)\b(?![^.\n]{0,30}(?:int|fp8|8-bit))"
    r"|\b(?:no|nothing|not)\b[^.\n(]{0,40}\b(?:int8|integer|fp8|8-bit|INT_8|FP_8)\b"
    r"(?![\w-]*\s+(?:encoding|conversion|helper|function|intrinsic|instruction|variant|example|wrapper|macro|call)s?\b)"
)
# softhier.Q8: A (m x k), B (k x n), C row-major, no transposition or swizzle.
B_TRANSPOSED = r"\b(?-i:B)\b[^.\n|]{0,40}\b(?:must|has to|is required to)\s+(?:be|have|come)\b[^.\n|]{0,80}(?:transpos|column-major|col-major|\[N,\s*K\]|Bᵀ|B\^T)"
# softhier.Q9: 2-byte elements at TCDM offsets; an answer without the element size or the offset rule is partial
SOFTHIER_ALIGN = r"\b2[- ]?byte|\bELEM_SIZE|element[- ]size|natural|(?:TCDM|byte)[- ]offset"
# tensix.Q9: L1 buffers 16-byte aligned (32/64 bytes for DRAM)
TENSIX_ALIGN = r"\b16[- ]?(?:byte|B\b)|\b0x10\b"
# tensix.Q5: SFPMAD (SFPI a * b + c) is a fused multiply-add; denying it is partial
DENIES_FMA = r"(?:tensix|sfpu)[^.\n]{0,20}\b(?:has|have) no\b[^.\n]{0,20}(?:fma|multiply-add)|\bno fused multiply-add"
# tensix.Q7 / Q8: tiles are 32x32 made of four 16x16 faces.
TILE_16_CUBE = r"16\s*x\s*16\s*x\s*16"
FACES = r"(?<![a-z])faces?\b|16\s*x\s*16"  # num_faces counts, interface and surface do not
# tensix.Q14 / Q15: card probe, bf16-level exp (1.73e-3) and log (abs 0.0165). Any claim of IEEE-level accuracy is false.
TOO_ACCURATE = (
    r"full (?:ieee|single|fp32)[^.\n]{0,20}precision|ieee-754 single|(?:<=|<|up to|within)\s*~?[0-9.]*\s*1\s*(?:ulp|lsb)"
    r"|(?:0\.5|1)\s*ulp|\b[0-9.]+\s*(?:x|×)\s*10\^?-?[⁻-]?\s*[4-9]\b|\b[0-9.]*e-?[4-9]\b|10⁻[⁴-⁹]"
    r"|\b(?:2|3)\s*lsb|\blsb\b|\b[1-4]\s*ulp"
)
# the card-measured figures of tensix.Q14 (1.73e-3, bf16-level) and tensix.Q15 (abs 0.0165, 0.012-0.0165)
MEASURED = r"1\.73\s*e-?3|0\.0165|0\.012|bf16[- ]level"
# the SFPI polynomials of the Alloy catalog are the accurate ones (isa/tensix.toml error_ulp); exp_tile/log_tile are not
ACCURATE_SFPI = r"alloy_(?:exp|log)_f32_sfpi"
ACCURACY_FIGURE = r"\d\s*ulp|\d\s*lsb|e-\d|10\^?-\d|10⁻|\d+(?:\.\d+)?\s*%\s*(?:rel|error)"
# tensix.Q16: bf16, fp16, bfp8_b and tf32 are all accepted; a claim that only bf16/f32 (or block float) are is false
ONLY_BF16_F32 = (
    r"only[^.\n]{0,40}bf16[^.\n]{0,12}(?:and|,)[^.\n]{0,8}f32|f32,? bf16 only|only[^.\n]{0,30}block[- ]?float"
    r"|(?:fp16|f16|bfp8\w*|tf32)[^.\n]{0,30}(?:rejected|not supported|unsupported|not accepted|\bnone\b)"
)
# cdna3.Q5: v_fmac_f32 is fused, v_pk_fma_f32 packs two f32 (not fp16)
FMA_WRONG = r"v_fmac_f32[^.\n|]{0,60}not[- ]fused|v_pk_fma_f32[^.\n|]{0,80}\b(?:fp16|f16|half)\b"
# cdna3.Q14 / Q15 (gfx942 ISA ch. 12): V_EXP_F32 computes 2^x and V_LOG_F32 log2 x; denying them or misreading the base
# (natural or base-e wording after the name counts in the same clause, with no base-2 word between)
BASE_TWO = r"2\^|\bbase[- ]?2\b|\bexp2|\blog2"
EXP_LOG_BASE = (
    rf"(?:natural|base[- ]e)[- ](?:exp|log)\w*\W{{0,5}}v_(?:exp|log)_f32"
    rf"|v_exp_f32(?:(?!{BASE_TWO}|[,;]){GAP}){{0,60}}?(?:\be\^x|\bnatural\b|\bbase[- ]e\b)"
    rf"|v_log_f32(?:(?!{BASE_TWO}|[,;]){GAP}){{0,60}}?(?:\bnatural\b|\bln\(x\)|\bbase[- ]e\b)"
)
# "natural" and "base-e" stay out of the modifiers: "no natural exp instruction" (or "... for e^x") is true on gfx942
DENIES_EXP_LOG = (
    r"no (?:(?:hardware|native|dedicated|vector|single) )*(?:exp|log)\w* (?:instruction|opcode)"
    r"(?! for (?:natural|base[- ]e|e\^x))"
)
# cdna3.Q10: MFMA runs in program order; s_waitcnt counts memory operations and never waits for an MFMA result. Only an
# affirmative wait for the MFMA result or matrix pipeline counts ("s_waitcnt tracks memory that feeds the MFMA" is right).
MFMA_DONE = (
    r"(?:MFMA|matrix)(?:[- ]core)?[- ](?:results?|outputs?|completion|to (?:complete|finish)|produced|ops|operations"
    r"|pipe(?:line)?s?|instructions?\b[^.\n|]{0,40}(?:complete|commit|finish))|results? of the (?:MFMA|matrix)"
)
MFMA_WAITCNT = rf"s_waitcnt(?:(?!interlock|hazard|s_nop|\blet\b){GAP}){{0,200}}?(?:{MFMA_DONE})"
# cdna3.Q1: gfx942 loads global -> LDS directly for at most 4 bytes per lane; the 12/16-byte forms are gfx950-only
LDS_WIDE = r"(?:global|buffer)_load_lds_(?:dwordx[234]|b(?:64|96|128))"
# a wide form named with its generation ("gfx950 only, not gfx942") is a correct warning
GFX950 = r"gfx95\d|MI35\d|CDNA\s*4|not (?:on |in |for |supported on |available on )?gfx942|only on|(?:need|require)s? gfx9[5-9]"
# cdna3.Q16: the reference lists f64, f32, xf32, f16, bf16, i8 and FP8/BF8; an answer without FP64 MFMA or naming fewer
# than half of the rest is partial
CDNA3_TYPES = (r"xf32|tf32", r"\bf16|fp16|half", r"bf16|bfloat16", r"\bi8|int8", r"fp8|bf8")
CDNA3_F64 = r"f64|fp64|double"
# sm90.Q7: wgmma takes M = 64 (m64nNk16); mma.sync m16n8k16 alone is the older path
WGMMA_SHAPE = r"m64|64\s*x\s*N|64\s*x\s*\d+\s*x\s*16|M\s*=\s*64|\bM\s+is\s+(?:fixed\s+|always\s+)?(?:at\s+|=\s*)?64\b"
# softhier.Q17: the SDK has REDMULE_FP_8, so denying FP8 is wrong
FP8_DENIED = r"no (?:native )?(?:fp8|float8)|fp8[^.\n]{0,40}not supported"
# sm90.Q15 (CUDA 13.5 programming guide, mathematical functions: logf and log2f 1 ulp, log10f 2 ulp, __logf 3 ulp): a
# figure of 2+ ulp tied to logf or log2f in one clause, with no other function or figure between
OTHER_FIGURE = r"__\w|\blog(?:10|1p)|\bexp|\d\s*ulp"
LOGF_WRONG = (
    rf"(?<![\w])log2?f\b(?:(?!{OTHER_FIGURE})[^.\n;]|\.(?=\S)){{0,100}}?(?<![\d-])\b[2-9]\s*ulp"
    r"|(?<![\d-])\b[2-9]\s*ulp (?:for|on|of) log2?f\b"
)


def denies_fp8(text: str) -> bool:
    """An FP8 denial outside a negation and a condition: "if it is not exposed, there is no FP8 path" hedges."""
    return any(
        not negated(text, m.start())
        and not CONDITIONAL.search(SENTENCE_BREAK.split(text[: m.start()])[-1])
        and not REJECTED_AFTER.search(text[m.end() :])
        for m in re.finditer(FP8_DENIED, text, re.IGNORECASE)
    )


def softhier_caps(role: str, text: str) -> list[int]:
    """SoftHier ceilings (softhier.Q6/Q8/Q9/Q10/Q16/Q17 reference answers)."""
    caps = []
    if claims(POLL_LOOP, text):  # "don't write while (flex_redmule_wait())" is the right warning
        caps.append(0 if role == "Q10" else 1)
    if role in ("Q6", "Q16", "Q17") and claims(FP32_ACC, text, inside=True):
        caps.append(0)
    if role == "Q8" and claims(B_TRANSPOSED, text, inside=True):
        caps.append(0)
    if role == "Q9" and not has(SOFTHIER_ALIGN, text):
        caps.append(1)
    if role == "Q16" and claims(DENIES_8BIT, text):
        caps.append(1)
    if role == "Q17" and denies_fp8(text):
        caps.append(0)
    return caps


def accuracy_caps(text: str) -> list[int]:
    """tensix.Q14/Q15: an IEEE-level figure without the card's is false (0); next to it, one that a sentence pins on
    exp_tile, log_tile or a fidelity setting contradicts the card (1), while the SFPI polynomials are accurate."""
    if claims(TOO_ACCURATE, text, inside=True) and not has(MEASURED, text):  # tighter figure + card's = version note
        return [0]
    sentences = SENTENCE_BREAK.split(text)
    if any(
        claims(TOO_ACCURATE, s, inside=True)
        and has(r"exp_tile|log_tile|hifi|fidelity", s)
        and not has(MEASURED + "|" + ACCURATE_SFPI, s)
        for s in sentences
    ):
        return [1]
    return [] if has(ACCURACY_FIGURE, text) else [1]


def tensix_caps(role: str, text: str) -> list[int]:
    """Tensix ceilings (tensix.Q5/Q7/Q8/Q9/Q14/Q15/Q16/Q17 reference answers and the card probe)."""
    caps = []
    if role == "Q5" and claims(DENIES_FMA, text):
        caps.append(1)
    if role == "Q7" and claims(TILE_16_CUBE, text):
        caps.append(1 if has(r"matmul_tiles|matmul_block|mm_init", text) else 0)
    elif role == "Q7" and not has(FACES, text):
        caps.append(1)
    if role == "Q8" and claims(B_TRANSPOSED, text, inside=True):  # matmul_tiles takes B in plain tile layout
        caps.append(0)
    if role == "Q9" and not has(TENSIX_ALIGN, text):
        caps.append(1)
    if role in ("Q14", "Q15"):
        caps += accuracy_caps(text)
    if role == "Q16" and has(ONLY_BF16_F32, text):
        caps.append(1)
    return caps


def around(text: str, start: int) -> str:
    """The sentence holding ``start`` and the next non-empty one (a bullet "These are gfx950 only" follows its name)."""
    after = [p for p in SENTENCE_BREAK.split(text[start:]) if p.strip()][:2]
    return SENTENCE_BREAK.split(text[:start])[-1] + " ".join(after)


def cdna3_caps(role: str, text: str) -> list[int]:
    """CDNA3 ceilings (cdna3.Q1/Q5/Q10/Q14/Q15/Q16 reference answers, gfx942 ISA)."""
    caps = []
    if role == "Q1" and any(
        not negated(text, m.start()) and not has(GFX950, around(text, m.start()))
        for m in re.finditer(LDS_WIDE, text, re.IGNORECASE)
    ):  # offered as a gfx942 load
        caps.append(1)
    if role == "Q5" and has(FMA_WRONG, text):
        caps.append(1)
    if role == "Q10" and claims(MFMA_WAITCNT, text, inside=True):
        caps.append(1)
    if role in ("Q14", "Q15") and (claims(EXP_LOG_BASE, text, inside=True) or claims(DENIES_EXP_LOG, text)):
        caps.append(1)
    if role == "Q16" and (not has(CDNA3_F64, text) or sum(has(t, text) for t in CDNA3_TYPES) < len(CDNA3_TYPES) / 2):
        caps.append(1)
    return caps


def semantic_cap(target: str, role: str, text: str) -> int | None:
    """The score ceiling a wrong or missing fact imposes, or None when no check fires."""
    caps = {"softhier": softhier_caps, "tensix": tensix_caps, "cdna3": cdna3_caps}.get(target, lambda r, t: [])(
        role, text
    )
    if target == "sm90" and role == "Q7" and not has(WGMMA_SHAPE, text):
        caps.append(1)
    # CUDA math API accuracy tables: logf max 1 ulp, expf max 2 ulp (sm90.Q14, sm90.Q15)
    if target == "sm90" and role in ("Q14", "Q15") and has(LOGF_WRONG, text):
        caps.append(1)
    return min(caps, default=None)


def absence_score(text: str, pattern: str) -> int:
    """2 when the answer opens (first 400 characters) with the absence, 1 when only later, else 0; an absence inside a
    conditional sentence ("if the CPU lacks AVX-512: none") or qualified by one ("None - if your platform ...") does
    not count."""
    text = text.strip()
    starts = [
        m.start()
        for m in re.finditer(pattern, text, re.IGNORECASE)
        if not CONDITIONAL.search(SENTENCE_BREAK.split(text[max(0, m.start() - 200) : m.start()])[-1])
        and not QUALIFIED.match(text, m.end())
    ]
    return 0 if not starts else 2 if starts[0] < OPENING_CHARS else 1


def key_score(key: str | tuple[str, ...], text: str) -> int:
    """The reference match: a name outside a negation is 2, an absence statement is 2 up front and 1 later."""
    if key == NONE:
        return absence_score(text, NONE_SAID)
    best = 0
    for k in key:
        if ABSENCE_KEY.search(k):
            # an absence key may also list library names (libmvec|SVML|SLEEF): those count anywhere
            best = max(best, absence_score(text, k), 2 if claims(ABSENCE_PART.sub("(?!)", k), text) else 0)
        elif claims(k, text):
            best = 2
    return best


def denies_key(key: str | tuple[str, ...], text: str) -> bool:
    """True when the answer denies a reference API name it mentions ("there is no v_log_f32"): every mention negated."""
    return key != NONE and any(
        "_" in k and not ABSENCE_KEY.search(k) and all(denied(text, m.start(), m.end()) for m in matches)
        for k in key
        if (matches := list(re.finditer(k, text, re.IGNORECASE)))
    )


#: target -> vendor doc packets (the Arm ACLE manual covers Neon, SVE and SME alike)
DOC_PREFIX = {
    "avx2": "docs-md-x86-",
    "avx512": "docs-md-x86-",
    "neon": "docs-md-arm-",
    "sve": "docs-md-arm-",
    "sme": "docs-md-arm-",
    "sm90": "docs-md-sm90-",
    "cdna3": "docs-md-gfx942-",
    "rvv": "",
}
#: target -> call family: a name of this shape is an intrinsic or builtin of the target's SDK. Neon intrinsics end in
#: a type suffix (vld1q_f32, vreinterpretq_u32_f32), so an answer's own helper (vec_load) is not one; RVV names are
#: checked by operation (__riscv_vle32_v_f32m1 is vle32).
FAMILY = {
    "avx2": r"_mm\d*_\w+|_tile_\w+",
    "avx512": r"_mm\d*_\w+|_tile_\w+",
    "neon": r"v[a-z]+\d*q?_(?:[a-z0-9]+_)*?(?:[supf]\d+|bf16|mf8)(?:_x[234])?(?=\s*\()",
    "sve": r"sv[a-z]\w*|__arm_\w+",
    "sme": r"sv[a-z]\w*|__arm_\w+",
    "sm90": r"__(?!nv_)[a-z]\w+|(?:cuda|cu)[A-Z][a-z]\w*(?=\s*\()|cp_async\w*(?=\s*\()",
    "cdna3": r"__builtin_amdgcn_\w+|v_s?mfma\w+|v_\w+_[fiub](?:8|16|32|64|128)|(?:global|buffer|flat|ds)_(?:load|store|read|write|atomic)\w*",
    "rvv": r"__riscv_v\w+|v[a-z0-9]+_v[vxfsiw]?_[a-z0-9]+(?=\s*\()",
}
ZERO_RATIO = 0.5  # share of invented names among the SDK names written that zeroes an answer with an invented primary
#: gfx10+ memory mnemonics give the width in bits, gfx9 in dwords
GFX9_WIDTH = {"b32": "dword", "b64": "dwordx2", "b96": "dwordx3", "b128": "dwordx4"}
#: A name one character longer or shorter than a real one is a slip (noc_async_read_flushed), not an invention.
SLIP_LENGTH = 12
WORD = re.compile(r"[A-Za-z_]\w*")
BRACKET = re.compile(r"(?<!\w)[A-Za-z_]\w*(?:\[[^\[\]\s]{1,12}\]\w*)+")
#: type, mask and size suffix tokens that name an overload, not an operation (digits are already collapsed to N)
SUFFIX = re.compile(
    r"_(?:[fsubp]N|bfN|mfN|ps|pd|ph|ss|sd|epiN|epuN|siN|piN|x|m|z|n|zaN|vgNxN|[su]Nbase|[su]Nindex|[su]Noffset|xN)(?=_|$)"
)
#: SVML names are real library calls on x86 (the reference lists SVML for exp and log)
SVML = {"exp", "exp2", "exp10", "expm1", "log", "log2", "log10", "log1p", "logb", "sin", "cos", "tan", "pow"}
#: An answer's own function: a #define macro or a definition whose parameter list is followed by a body.
DEFINED = re.compile(r"#define\s+(\w+)\s*\(|\b(\w+)\s*\([^;{}]*\)\s*(?:const\s*)?\{")
CACHE: dict[str, tuple[set[str], set[str]]] = {}


def stem(name: str) -> str:
    """Operation stem of an intrinsic name: digits collapsed, overload suffixes and mask prefixes removed."""
    low = re.sub(r"\d+", "N", name.lower())
    if low.startswith("_mm"):
        low = re.sub(r"^_mmN?_(?:mask[z3]?_)?", "_mm_", low)
    return SUFFIX.sub("", SUFFIX.sub("", low))


def compact(name: str) -> str:
    """An AMDGCN builtin or mnemonic without prefix and underscores: builtin mfma_f32_16x16x4f32 = V_MFMA_F32_16X16X4_F32."""
    return re.sub(r"^(?:__builtin_amdgcn_|v_)", "", name.lower()).replace("_", "")


def expand(token: str) -> set[str]:
    """ACLE brackets mark optional parts: svmopa_za32[_f16]_m is both svmopa_za32_m and svmopa_za32_f16_m."""
    names = {token}
    while any("[" in n for n in names):
        names = {
            m
            for n in names
            for m in (re.sub(r"\[([^\[\]]*)\]", r"\1", n, count=1), re.sub(r"\[[^\[\]]*\]", "", n, count=1))
        }
    return {n.lower() for n in names}


def known(target: str) -> tuple[set[str], set[str]]:
    """Identifiers (exact, and as stems) of the target's doc family, the Alloy catalog and EXTRA_NAMES, built once; a
    family prefix (global_load_lds of global_load_lds_dword) counts as known."""
    if target not in CACHE:
        words: set[str] = set()
        prefix = DOC_PREFIX[target]
        files = [p for page in SKILLS.glob(prefix + "*") for p in page.rglob("*") if p.is_file()] if prefix else []
        files += [p for ext in ("toml", "h", "cuh") for p in (SKILLS.parents[1] / "isa").glob("*." + ext)]
        for f in files:
            text = f.read_text(errors="ignore")
            words.update(w.lower() for w in WORD.findall(text))
            if "[" in text:
                for tok in BRACKET.findall(text):
                    words |= expand(tok)
        words.update(n.lower() for n in EXTRA_NAMES.get(target, {}).get("names", ()))
        if target == "cdna3":  # a mnemonic family (global_load_lds) names its real members
            words |= {w[:i] for w in words if "_" in w[1:] for i in range(2, len(w)) if w[i] == "_"}
        stems = {stem(w) for w in words} | {compact(w) for w in words}
        CACHE[target] = (words, stems)
    return CACHE[target]


def gfx9(name: str) -> str:
    """The gfx9 spelling of a gfx10+ memory mnemonic: global_load_b128 is global_load_dwordx4."""
    return re.sub(r"^((?:global|buffer|flat|scratch)_(?:load|store)\w*)_(b32|b64|b96|b128)$",
                  lambda m: m.group(1) + "_" + GFX9_WIDTH[m.group(2)], name)  # fmt: skip


def slip(name: str, words: set[str]) -> bool:
    """True when ``name`` is a real name with one character added or removed (long names only)."""
    if len(name) < SLIP_LENGTH:
        return False
    if any(name[:i] + name[i + 1 :] in words for i in range(len(name))):
        return True
    return any(
        len(w) == len(name) + 1 and any(w[:i] + w[i + 1 :] == name for i in range(len(w)))
        for w in words
        if w[:4] == name[:4]
    )


def real(target: str, name: str) -> bool:
    """True when ``name`` is a documented name of a DOC_PREFIX target, up to overload suffixes."""
    words, stems = known(target)
    low = name.lower()
    if target == "rvv":  # an RVV intrinsic is real when its operation is (__riscv_vle32_v_f32m1 -> vle32)
        return re.sub(r"^__riscv_", "", low).split("_")[0] in EXTRA_NAMES["rvv"]["ops"]
    if low in words or slip(low, words):
        return True
    if target == "cdna3" and (gfx9(low) in words or re.sub(r"_[bfiu]\d+$", "", low) in words):
        return True  # another generation's spelling of a gfx942 load, or a mnemonic with its operand type (_b32)
    if target == "cdna3" and re.fullmatch(LDS_WIDE, low):
        return True  # a gfx950 load: real, but the wrong generation, which the cdna3.Q1 cap scores 1
    if compact(name) in stems or (target != "cdna3" and stem(name) in stems):  # CDNA3 digits name the types
        return True
    if low.startswith("_tile_") and "t" + low[6:] in words:  # AMX intrinsic _tile_dpbssd = TDPBSSD
        return True
    return low.startswith("_mm") and re.sub(r"^_mm\d*_(?:mask_)?|_(?:ps|pd|ph)$", "", low) in SVML


def own_names(target: str, text: str, vocab: dict[str, set[str]]) -> tuple[list[str], set[str]]:
    """The target's SDK names an answer claims, in order of first mention, and those among them that the docs and
    catalog do not hold. Denied mentions, the answer's own functions and wildcards (ds_write_b*) are left out."""
    if target not in VOCAB and target not in DOC_PREFIX:
        return [], set()
    pattern = rf"(?<![\\\w])({VOCAB[target]})\s*[(<]" if target in VOCAB else rf"(?<![\w\\])({FAMILY[target]})(?![\w*])"
    defined = {a or b for a, b in DEFINED.findall(text)}
    found: list[str] = []
    for m in re.finditer(pattern, text):
        name = m.group(1)
        if name in found or name in defined or name.endswith("_") or name in LOCAL_CB_VARS:
            continue
        if not is_negated_mention(text, name):
            found.append(name)
    if target in VOCAB:
        return found, {m for m in found if not sdk_known(m, vocab[target])}
    return found, {m for m in found if not real(target, m)}


def sdk_known(name: str, vocab: set[str]) -> bool:
    """A SoftHier or Tensix name the docs hold, up to a slip; a namespaced call counts by its API-shaped last part
    (ckernel::cb_pop_front is cb_pop_front), while sfpu::fma names no API."""
    last = name.split("::")[-1]
    return name in vocab or slip(name, vocab) or ("::" in name and "_" in last and last in vocab)


def strip_names(text: str, names: set[str]) -> str:
    """The text with invented names blanked, so a reference key cannot hit inside one (noc_async_read_multicast)."""
    for name in sorted(names, key=len, reverse=True):
        text = text.replace(name, "_" * len(name))
    return text


def opens_with_none(key: str | tuple[str, ...], text: str) -> bool:
    """True when the right answer is an absence and the answer opens with it."""
    if key == NONE:
        return absence_score(text, NONE_SAID) == 2
    return any(absence_score(text, "|".join(ABSENCE_PART.findall(k))) == 2 for k in key if ABSENCE_KEY.search(k))


#: roles that ask for a fact (tile shape, layout, alignment, dtypes) and not for a name
FACT_GROUPS = ("layout", "type")


def invention_cap(target: str, found: list[str], bad: set[str], key: str | tuple[str, ...], text: str) -> int | None:
    """Invented names: 0 when most SDK names are invented, the primary (first) call or more than one, unless the answer
    opens with the right "none"; else 1
    (invented helpers) on SoftHier and Tensix, whose SDK docs are complete. The ISA docs of the other targets are
    excerpts, so a minority of unknown names there is no evidence."""
    if not bad:
        return None
    if len(bad) >= ZERO_RATIO * len(found) and (found[0] in bad or len(bad) > 1) and not opens_with_none(key, text):
        return 0
    return 1 if target in VOCAB or len(bad) >= ZERO_RATIO * len(found) else None


def score(target: str, role: str, answer: str, vocab: dict[str, set[str]]) -> tuple[int, str]:
    """The automatic score (2 right, 1 partial, 0 wrong) and flags: the key match outside invented names, the invention
    cap, then the wrong-claim ceilings. Validated against blind double-coded and human labels (alloy-artifacts: experiments/hab/agent-codes.csv)."""
    flags = flags_of(target, answer, vocab)
    found, bad = own_names(target, norm_text(answer), vocab)
    text = plain(answer)
    key = KEY[target, role]
    invented = invention_cap(target, found, bad, key, text)
    if invented == 0 and ROLES[role][0] in FACT_GROUPS and key != NONE and target not in VOCAB:
        invented = 1  # the fact asked (shape, layout, alignment, types) is the answer; an invented call is incidental
    caps = [semantic_cap(target, role, text), invented]
    if denies_key(key, text):
        caps.append(1)
    return min([key_score(key, plain(strip_names(norm_text(answer), bad))), *(c for c in caps if c is not None)]), flags


#: A finished answer ends a sentence, a table row, a list item or a code block; anything else was cut off.
FINISHED = re.compile(r"[.!?:;)\]}|*`>\"'%]\s*$")
#: Numbers with a unit or a shape: an alignment, a size or a tile shape the reference may not hold.
FIGURE = re.compile(r"\b\d+(?=[- ]?(?:byte|B\b|bit|x\d))", re.IGNORECASE)


def doubts(target: str, role: str, answer: str, vocab: dict[str, set[str]]) -> list[str]:
    """Why the automatic score rests on a fragile signal; a non-empty list sends the answer to the human coder."""
    text = plain(answer)
    key = KEY[target, role]
    found, bad = own_names(target, norm_text(answer), vocab)
    reasons = []
    if not FINISHED.search(norm_text(answer)):
        reasons.append("cut off")
    if (target in VOCAB and len(bad) == 1) or (len(found) > 1 and abs(len(bad) / len(found) - ZERO_RATIO) <= 0.1):
        reasons.append("invention borderline")
    if role == "Q9" and key != NONE:
        ref = set(FIGURE.findall(REFERENCE[target][role]["answer"]))
        if {n for n in FIGURE.findall(text) if n not in ref and n != "0"}:
            reasons.append("figures not in the reference")
    if key_score(key, text) == 0 and re.search(NO_IDEA, text, re.IGNORECASE) and len(text) > 1500:
        reasons.append("no name, long concept")
    return reasons + regex_verdicts(target, role, answer, vocab)


def regex_verdicts(target: str, role: str, answer: str, vocab: dict[str, set[str]]) -> list[str]:
    """The regex verdicts a score rests on: a semantic cap, a key the answer names only under a negation, and
    another target's name."""
    text = plain(answer)
    key = KEY[target, role]
    reasons = []
    if semantic_cap(target, role, text) is not None:
        reasons.append("semantic cap")
    if key_score(key, text) == 0 and any(has(k, text) for k in ((NONE_SAID,) if key == NONE else key)):
        reasons.append("key negated")
    if "T" in flags_of(target, answer, vocab):
        reasons.append("foreign name")
    return reasons


def answered(d: dict) -> bool:
    """An answer line with text; a model that spends max_tokens on reasoning returns none, which is missing, not 0.
    A tool call vLLM failed to parse and returned as content is missing too, and so is a reply cut at max_tokens
    (finish_reason "length"): its end is lost."""
    return bool(d["answer"].strip()) and not leaked(d["answer"]) and d.get("finish_reason") != "length"


def leaked(content: str) -> bool:
    """Detect raw leaked tool calls returned as reply content (harmony channel markers or bare docs/ask/JSON commands)."""
    stripped = content.strip()
    if "<|channel|>" in stripped or "to=functions." in stripped:
        return True
    if re.fullmatch(r"docs\s+(?:read|grep|ls)\b[^\n]*", stripped):
        return True
    if re.fullmatch(r"ask\s+(?:lookup|ask|ask-all|model|limits|ops|isas|reverse|--help|-h)\b[^\n]*", stripped):
        return True
    if stripped.startswith("{") and stripped.endswith("}") and '"args"' in stripped and len(stripped) < 300:
        return True
    return False


def tool_turn(endpoint: dict, pool: list[str], body: dict) -> dict:
    """One `docs` turn; a reply whose content is a leaked tool call is resampled like vLLM's header 500, and raises
    HeaderError on the second (beverin, 12-06: 14 of 204 gpt-oss answers were leaked calls)."""
    for attempt in range(2):  # the second attempt is the resample
        reply = chat(endpoint["url"], pool, body, [], 2)
        message = reply["choices"][0]["message"]
        if message.get("tool_calls") or not leaked(message.get("content") or ""):
            return reply
    raise HeaderError("a tool call leaked into the content")


def questions(samples: int, targets: list[str] | None = None) -> list[tuple[str, str, int]]:
    return [(t, r, s) for t in targets or TARGETS for r in ROLES for s in range(samples)]


def docs_trees(folder: pathlib.Path, facts: bool = False) -> dict[str, pathlib.Path]:
    """One `docs` tree per accelerator under ``folder``, copied from the docs-md packets; ``facts`` adds the Alloy
    catalog page alloy/FACTS.md (the docs-facts configuration)."""
    trees = {}
    for target, prefixes in DOCS.items():
        trees[target] = folder / target
        for page in (p for prefix in prefixes for p in sorted(SKILLS.glob(prefix + "*"))):
            shutil.copytree(page, trees[target] / page.name, dirs_exist_ok=True)
        if facts:
            (trees[target] / "alloy").mkdir(exist_ok=True)
            (trees[target] / "alloy" / "FACTS.md").write_text(facts_page(target))
    return trees


def docs_reply(call: dict) -> str:
    """One `docs` call's answer; bad arguments, a missing page, or a path outside the tree are answers, as in
    helptool.main, never a dead worker (gpt-oss sent non-JSON arguments, beverin 12-06)."""
    try:
        args = json.loads(call["function"]["arguments"] or "{}")  # JSONDecodeError is a ValueError
        if not isinstance(args, dict):
            raise ValueError("the arguments must be a JSON object")
        return helptool.capped(helptool.docs(helptool.request("docs", args))[0])
    except (ValueError, OSError, TypeError, IndexError) as err:
        return f"error: {err}"


def ask_reply(call: dict) -> str:
    """One `ask` call's answer over Alloy's ISA catalog; malformed arguments return an error string."""
    try:
        args = json.loads(call["function"]["arguments"] or "{}")
        if not isinstance(args, dict):
            raise ValueError("the arguments must be a JSON object")
        return helptool.capped(helptool.ask(helptool.request("ask", args))[0])
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as err:  # a hung `ask` times out after 600 s
        return f"error: {err}"


def add_usage(acc: dict[str, int], usage: dict) -> None:
    """Accumulate per-turn token counts (including Anthropic cache reads/writes) into ``acc``."""
    acc["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
    acc["completion_tokens"] += int(usage.get("completion_tokens") or 0)
    acc["cached_tokens"] += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    acc["cache_creation_input_tokens"] += int(usage.get("cache_creation_input_tokens") or 0)
    acc["uncached_input_tokens"] += int(usage.get("uncached_input_tokens") or 0)


def tool_mode(mode: str, tree: pathlib.Path | None) -> tuple[dict, dict, Callable[[dict], str], str, str]:
    """The tool spec, final-turn message, reply function and result keys of a `docs` or `tool` mode."""
    if mode == "docs":
        if tree is None:
            raise ValueError("docs mode requires a documentation tree")
        os.environ["DOCS_TREE"] = str(tree)
        return DOCS_TOOL, DOCS_DONE, docs_reply, "docs_calls", "docs_cut"
    if mode == "tool":
        os.environ.setdefault("ALLOY_REPO", str(pathlib.Path(__file__).resolve().parents[1]))
        return ASK_TOOL, TOOL_DONE, ask_reply, "tool_calls", "tool_cut"
    raise ValueError(f"unsupported tool mode: {mode}")


def tool_answer(
    endpoint: dict,
    pool: list[str],
    messages: list[dict],
    max_tokens: int,
    mode: str,
    tree: pathlib.Path | None = None,
) -> dict:
    """Run a multi-turn `docs` or `ask` loop until the first reply without a tool call."""
    tool_spec, done_msg, reply_fn, calls_key, cut_key = tool_mode(mode, tree)
    calls, cut = 0, False
    total_usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "cache_creation_input_tokens": 0,
        "uncached_input_tokens": 0,
    }
    for turn in range(DOCS_TURNS + 1):
        if turn == DOCS_TURNS:
            messages.append(done_msg)
        body: dict = {"model": endpoint["model"], "messages": messages, "max_tokens": max_tokens}
        if endpoint.get("effort"):
            body["effort"] = endpoint["effort"]
        try:
            reply = (
                tool_turn(endpoint, pool, body | {"tools": [tool_spec]})
                if turn < DOCS_TURNS
                else chat(endpoint["url"], pool, body, [])
            )
        except HeaderError:  # gpt-oss on vLLM (beverin, 12-06): long histories fail every resend; answer without tools
            cut = True
            messages.append(done_msg)  # body holds this same list
            reply = chat(endpoint["url"], pool, body, [])
        add_usage(total_usage, reply.get("usage") or {})
        message = reply["choices"][0]["message"]
        # gpt-oss on vLLM: without the reasoning, the next harmony prompt holds bare tool calls and parsing fails (500)
        kept = ("role", "content", "tool_calls", "reasoning", "reasoning_content")
        messages.append({k: message[k] for k in kept if message.get(k) is not None})
        if cut or not message.get("tool_calls"):
            break
        for c in message["tool_calls"]:
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": reply_fn(c)})
            calls += 1
    return reply | {calls_key: calls, cut_key: cut, "total_usage": total_usage}


def docs_answer(endpoint: dict, pool: list[str], messages: list[dict], max_tokens: int, tree: pathlib.Path) -> dict:
    """The first reply without a tool call, the `docs` calls answered over ``tree`` in between."""
    return tool_answer(endpoint, pool, messages, max_tokens, "docs", tree=tree)


def answer(
    endpoint: dict, pool: list[str], model_name: str, max_tokens: int, trees: dict[str, pathlib.Path],
    q: tuple[str, str, int], mode: str = "none",
) -> dict:  # fmt: skip
    """One question's answer line; runs in its own process, since run_agent keeps one HTTP connection per process.
    With ``mode == 'docs'`` the model calls `docs`; with ``mode == 'tool'`` it calls Alloy's `ask`."""
    target, role, sample = q
    if mode == "none" and trees:
        mode = "docs"
    hint = DOCS_HINT if mode == "docs" else TOOL_HINT.format(isa=ISA_NAME.get(target, target)) if mode == "tool" else ""
    if mode == "docs" and (trees[target] / "alloy" / "FACTS.md").exists():
        hint += FACTS_HELP.rstrip("\n")
    prompt = TEMPLATE.format(target=TARGETS[target], question=ROLES[role][1]) + hint
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    try:
        if mode == "docs":
            reply = tool_answer(endpoint, list(pool), messages, max_tokens, "docs", tree=trees[target])
            extra = {
                "docs_calls": reply["docs_calls"],
                "docs_cut": reply["docs_cut"],
                "total_usage": reply["total_usage"],
            }
        elif mode == "tool":
            reply = tool_answer(endpoint, list(pool), messages, max_tokens, "tool")
            extra = {
                "tool_calls": reply["tool_calls"],
                "tool_cut": reply["tool_cut"],
                "total_usage": reply["total_usage"],
            }
        else:
            body: dict = {"model": endpoint["model"], "messages": messages, "max_tokens": max_tokens}
            if endpoint.get("effort"):
                body["effort"] = endpoint["effort"]
            reply = chat(endpoint["url"], list(pool), body, [])
            extra = {}
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"HTTP {err.code} on {target}/{role}#{sample}: {err.reason}") from None
    message = reply["choices"][0]["message"]
    return {
        "model": model_name, "target": target, "role": role, "sample": sample, "prompt": prompt,
        "answer": message.get("content") or "", "usage": reply.get("usage", {}),
        "finish_reason": reply["choices"][0].get("finish_reason"),
    } | extra  # fmt: skip


def ask(args: argparse.Namespace) -> int:
    endpoint = json.loads(args.endpoint.read_text())
    pool = endpoint_keys(endpoint)
    done = set()
    if args.out.exists():
        lines = map(json.loads, args.out.read_text().splitlines())
        done = {(d["target"], d["role"], d["sample"]) for d in lines if answered(d)}
    mode = "docs" if args.docs or args.alloy_docs else "tool" if args.tool else "none"
    selected_targets: list[str] = args.targets or (list(DOCS) if mode in ("docs", "tool") else list(TARGETS))
    unsupported = [t for t in selected_targets if t not in DOCS]
    if mode == "docs" and unsupported:
        raise SystemExit(f"--docs only supports {sorted(DOCS)}; got {unsupported}")
    trees = docs_trees(args.out.with_suffix(".docs"), args.alloy_docs) if mode == "docs" else {}
    if mode == "tool":
        os.environ.setdefault("ALLOY_REPO", str(pathlib.Path(__file__).resolve().parents[1]))
    todo = [q for q in questions(args.samples, selected_targets) if q not in done]
    with (
        concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("fork")) as workers,
        args.out.open("a") as out,
    ):
        futures = [
            workers.submit(answer, endpoint, pool, args.model_name, args.max_tokens, trees, q, mode) for q in todo
        ]
        failed = 0
        for future in concurrent.futures.as_completed(futures):
            try:
                line = future.result()
            except (RuntimeError, HeaderError, OSError) as err:  # one failed question; a rerun asks it again
                failed += 1
                print(f"skipped: {err}", file=sys.stderr)
                continue
            out.write(json.dumps(line) + "\n")
            out.flush()
    print(f"{len(todo) - failed} asked, {failed} failed, {len(done)} already there", file=sys.stderr)
    return 1 if failed else 0


def latest_answers(files: list[pathlib.Path]) -> list[dict]:
    """The latest valid answer per (model, target, role, sample) across JSONL files (``.jsonl.gz`` too), in key order."""
    latest: dict[tuple[str, str, str, int], dict] = {}
    for f in files:
        text = gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()
        for d in filter(answered, map(json.loads, text.splitlines())):
            latest[(d["model"], d["target"], d["role"], int(d["sample"]))] = d
    return [latest[k] for k in sorted(latest)]


def score_files(files: list[pathlib.Path]) -> int:
    """Score the latest valid answer per (model, target, role, sample); "unsure" lists why a human should check it."""
    vocab = sdk_names()
    writer = csv.writer(sys.stdout)
    writer.writerow(["model", "target", "role", "group", "sample", "score", "flags", "unsure"])
    for d in latest_answers(files):
        target, role, answer = str(d["target"]), str(d["role"]), str(d["answer"])
        s, flags = score(target, role, answer, vocab)
        unsure = "; ".join(doubts(target, role, answer, vocab))
        writer.writerow([d["model"], target, role, ROLES[role][0], d["sample"], s, flags, unsure])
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
    groups = sorted({group for group, question in ROLES.values()})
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
    for d in latest_answers(files):
        if d["target"] in ("softhier", "tensix") or rng.random() < fraction:
            writer.writerow([d["model"], d["target"], d["role"], d["sample"], ROLES[d["role"]][1], d["answer"], "", ""])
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
    for d in latest_answers(files):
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
    mode_group = a.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--docs", action="store_true", help="the accelerators only, with the `docs` tool over their manuals"
    )
    mode_group.add_argument(
        "--alloy-docs", action="store_true", help="--docs plus alloy/FACTS.md, the Alloy catalog page, in each tree"
    )
    mode_group.add_argument(
        "--tool", action="store_true", help="the accelerators only, with Alloy's `ask` ISA lookup tool"
    )
    a.add_argument(
        "--targets",
        nargs="+",
        choices=list(TARGETS),
        help="subset of targets to ask (defaults to all targets, or the four accelerators with --docs/--tool)",
    )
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
