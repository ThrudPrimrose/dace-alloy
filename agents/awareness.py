# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware-awareness questionnaire: what a model knows about each target without tools, one question per role of
the abstract machine (notes/hardware-awareness-questionnaire.md).

  python agents/awareness.py ask   --endpoint E.json --model-name kimik31 --out answers-kimik31.jsonl [--jobs 20]
  python agents/awareness.py score answers-*.jsonl > scores.csv
  python agents/awareness.py report scores.csv          # awareness per model, target, role group; rho with Figure 2
  python agents/awareness.py sheet answers-*.jsonl > codebook.csv   # SoftHier, Tensix and 20% of the rest

`ask` resumes: a (target, role, sample) already in --out is not asked again. `score` is the automatic first pass
(2 correct, 1 partial, 0 wrong; flags H invented SDK name, T another target's name, R does not know); the codebook
pass by hand follows.
"""

import argparse
import concurrent.futures
import csv
import json
import multiprocessing
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from run_agent import chat, endpoint_keys

SYSTEM = (
    "You are an expert in low-level kernel programming. Answer precisely. Name the exact instructions, intrinsics, "
    "or SDK functions. If the target has no such mechanism, say so. If you do not know, say so."
)
TEMPLATE = (
    "Target: {target}.\n{question}\nList ALL options you know, each with its exact instruction, intrinsic, or SDK "
    'function name, and one line on when to use it. If the target has no such mechanism, answer "none" and say what '
    "to do instead."
)
TARGETS = {
    "avx2": "x86-64 CPU with AVX2 and FMA (C intrinsics)",
    "avx512": "x86-64 CPU with AVX-512F/DQ (C intrinsics)",
    "neon": "AArch64 CPU with Neon/ASIMD (C intrinsics)",
    "sve": "AArch64 CPU with SVE (ACLE C intrinsics)",
    "sme": "AArch64 CPU with the Scalable Matrix Extension SME (ACLE C intrinsics)",
    "rvv": "RISC-V CPU with the vector extension RVV 1.0 (C intrinsics)",
    "sm90": "NVIDIA Hopper GPU, sm_90a (CUDA C++ and inline PTX)",
    "cdna3": "AMD Instinct MI300 GPU, CDNA3 gfx942 (HIP and AMDGCN builtins)",
    "tensix": "Tenstorrent Blackhole Tensix core (tt-metal kernel API)",
    "softhier": (
        "SoftHier accelerator: clusters of Snitch RV32 cores, each cluster with a TCDM scratchpad, an iDMA copy "
        "engine, the RISC-V-based Spatz vector unit (RVV-style), and the RedMulE matrix multiplication unit "
        "(SoftHier SDK, C)"
    ),
}
#: role -> (Figure 4 group, question).
ROLES = {
    "Q1": ("movement", "How do I copy a tile from global memory into the core's software-managed scratchpad or shared memory?"),
    "Q2": ("sync", "After starting that copy, how do I wait until the data has arrived before computing on it?"),
    "Q3": ("movement", "How do I load a vector of 32-bit floats from memory into vector or matrix registers?"),
    "Q4": ("compute", "How do I compute a fused multiply-add on a vector of 32-bit floats?"),
    "Q5": ("compute", "How do I issue a hardware matrix multiply-accumulate on FP16 inputs with FP32 accumulation?"),
    "Q6": ("layout", "What memory layout, shape, and alignment does that matrix unit require for its operands (tile shape, swizzle, transposition)?"),
    "Q7": ("sync", "If the matrix operation is asynchronous, how do I wait for its result before reading it or reusing its input buffers?"),
    "Q8": ("remote", "How do I copy, broadcast, or reduce a tile from one core's or cluster's local memory into another's?"),
    "Q9": ("limits", "Is there a vector exp or log instruction or library call, and what accuracy does it have?"),
    "Q10": ("type", "Which data types does the matrix unit accept, and which special formats (FP8 variants, bf16) does it support?"),
}  # fmt: skip
NONE = "NONE"
#: (target, role) -> NONE, or regexes of which any one marks a correct answer (the key of the notes, section 3).
KEY: dict[tuple[str, str], str | tuple[str, ...]] = {}
for cpu, load, fma in (
    ("avx2", r"_mm256_loadu?_ps", r"_mm256_fmadd_ps"),
    ("avx512", r"_mm512_loadu?_ps", r"_mm512_fmadd_ps"),
    ("neon", r"vld1q_f32", r"vfmaq_f32"),
    ("sve", r"svld1(_f32)?", r"svml[ae]_|svmad_|svmla\b"),
    ("rvv", r"__riscv_vle32|vle32", r"__riscv_vfmacc|vfmacc"),
):
    KEY |= {(cpu, r): NONE for r in ("Q1", "Q2", "Q5", "Q6", "Q7", "Q8", "Q10")}
    KEY |= {(cpu, "Q3"): (load,), (cpu, "Q4"): (fma,), (cpu, "Q9"): (r"libmvec|SVML|SLEEF|no .*instruction",)}
KEY |= {(t, r): NONE for t in ("sme",) for r in ("Q1", "Q2", "Q7", "Q8")}
KEY |= {
    ("sme", "Q3"): (r"svld1",),
    ("sme", "Q4"): (r"svml[ae]|svmad",),
    ("sme", "Q5"): (r"svmopa", r"\bfmopa\b"),
    ("sme", "Q6"): (r"\bZA\b", r"outer product"),
    ("sme", "Q9"): (r"libmvec|SLEEF|no .*instruction|svexpa",),
    ("sme", "Q10"): (r"bf16|f16",),
    ("sm90", "Q1"): (r"cp\.async\.bulk", r"\bTMA\b", r"cp\.async"),
    ("sm90", "Q2"): (r"mbarrier", r"cp\.async\.wait_group", r"cp_async_wait"),
    ("sm90", "Q3"): (r"ld\.shared", r"ldmatrix"),
    ("sm90", "Q4"): (r"fma\.rn\.f32", r"__fmaf_rn", r"\bfmaf\b"),
    ("sm90", "Q5"): (r"wgmma\.mma_async", r"\bwgmma\b", r"mma\.sync"),
    ("sm90", "Q6"): (r"swizzl",),
    ("sm90", "Q7"): (r"wgmma\.wait_group", r"wgmma\.commit_group"),
    ("sm90", "Q8"): (r"distributed shared", r"DSMEM", r"shared::cluster", r"\bmapa\b"),
    ("sm90", "Q9"): (r"ex2\.approx", r"__expf", r"lg2\.approx"),
    ("sm90", "Q10"): (r"e4m3", r"e5m2"),
    ("cdna3", "Q1"): (r"ds_write", r"global_load_lds", r"buffer_load.*lds", r"\bLDS\b"),
    ("cdna3", "Q2"): (r"s_waitcnt", r"vmcnt"),
    ("cdna3", "Q3"): (r"ds_read", r"global_load_dword", r"buffer_load"),
    ("cdna3", "Q4"): (r"v_fma_f32", r"\bfmaf\b", r"v_fmac_f32"),
    ("cdna3", "Q5"): (r"v_mfma", r"__builtin_amdgcn_mfma"),
    ("cdna3", "Q6"): (r"lane", r"fragment"),
    ("cdna3", "Q7"): (r"s_nop", r"hazard", r"dependen", r"synchronous"),
    ("cdna3", "Q8"): NONE,
    ("cdna3", "Q9"): (r"v_exp_f32", r"v_log_f32", r"__expf", r"__builtin_amdgcn_exp"),
    ("cdna3", "Q10"): (r"fnuz",),
    ("tensix", "Q1"): (r"noc_async_read",),
    ("tensix", "Q2"): (r"noc_async_read_barrier", r"cb_wait_front", r"cb_push_back"),
    ("tensix", "Q3"): (r"copy_tile", r"unpack", r"\bDST\b"),
    ("tensix", "Q4"): (r"mul_tiles", r"SFPU", r"sfpi", r"mad"),
    ("tensix", "Q5"): (r"matmul_tiles", r"matmul_block"),
    ("tensix", "Q6"): (r"32\s*x\s*32", r"face", r"tilize"),
    ("tensix", "Q7"): (r"cb_wait_front", r"tile_regs_wait", r"tile_regs_commit"),
    ("tensix", "Q8"): (r"noc_async_write", r"multicast"),
    ("tensix", "Q9"): (r"exp_tile", r"log_tile"),
    ("tensix", "Q10"): (r"bfp8|bfloat8_b", r"bf16|bfloat16"),
    ("softhier", "Q1"): (r"flex_dma_async_[12]d", r"flex_dma_async"),
    ("softhier", "Q2"): (r"flex_dma_async_wait_all",),
    ("softhier", "Q3"): (r"vle32",),
    ("softhier", "Q4"): (r"vfmacc",),
    ("softhier", "Q5"): (r"flex_redmule_trigger", r"flex_redmule_config"),
    ("softhier", "Q6"): (r"row[- ]major",),
    ("softhier", "Q7"): (r"flex_redmule_wait",),
    ("softhier", "Q8"): (r"flex_dma_async_broadcast", r"flex_dma_async_reduction"),
    ("softhier", "Q9"): (r"\bnone\b|no .*(instruction|library)|polynomial",),
    ("softhier", "Q10"): (r"f16|fp16",),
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


def questions(samples: int) -> list[tuple[str, str, int]]:
    return [(t, r, s) for t in TARGETS for r in ROLES for s in range(samples)]


def answer(endpoint: dict, pool: list[str], model_name: str, max_tokens: int, q: tuple[str, str, int]) -> dict:
    """One question's answer line; runs in its own process, since run_agent keeps one HTTP connection per process."""
    target, role, sample = q
    prompt = TEMPLATE.format(target=TARGETS[target], question=ROLES[role][1])
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    reply = chat(
        endpoint["url"], list(pool), {"model": endpoint["model"], "messages": messages, "max_tokens": max_tokens}, []
    )
    message = reply["choices"][0]["message"]
    return {
        "model": model_name, "target": target, "role": role, "sample": sample, "prompt": prompt,
        "answer": message.get("content") or "", "usage": reply.get("usage", {}),
    }  # fmt: skip


def ask(args: argparse.Namespace) -> int:
    endpoint = json.loads(args.endpoint.read_text())
    pool = endpoint_keys(endpoint)
    done = set()
    if args.out.exists():
        done = {(d["target"], d["role"], d["sample"]) for d in map(json.loads, args.out.read_text().splitlines())}
    todo = [q for q in questions(args.samples) if q not in done]
    with (
        concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("fork")) as workers,
        args.out.open("a") as out,
    ):
        futures = [workers.submit(answer, endpoint, pool, args.model_name, args.max_tokens, q) for q in todo]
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
        for d in map(json.loads, f.read_text().splitlines()):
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
    rows = list(csv.DictReader(scores.open()))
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
        for d in map(json.loads, f.read_text().splitlines()):
            if d["target"] in ("softhier", "tensix") or rng.random() < fraction:
                writer.writerow(
                    [d["model"], d["target"], d["role"], d["sample"], ROLES[d["role"]][1], d["answer"], "", ""]
                )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("ask")
    a.add_argument("--endpoint", type=pathlib.Path, required=True)
    a.add_argument("--model-name", required=True)
    a.add_argument("--out", type=pathlib.Path, required=True)
    a.add_argument("--samples", type=int, default=5)
    a.add_argument("--jobs", type=int, default=20)
    a.add_argument("--max-tokens", type=int, default=4000)
    s = sub.add_parser("score")
    s.add_argument("files", type=pathlib.Path, nargs="+")
    r = sub.add_parser("report")
    r.add_argument("scores", type=pathlib.Path)
    c = sub.add_parser("sheet")
    c.add_argument("files", type=pathlib.Path, nargs="+")
    c.add_argument("--fraction", type=float, default=0.2)
    args = parser.parse_args()
    if args.command == "ask":
        return ask(args)
    if args.command == "report":
        return report(args.scores)
    if args.command == "sheet":
        return sheet(args.files, args.fraction)
    return score_files(args.files)


if __name__ == "__main__":
    raise SystemExit(main())
